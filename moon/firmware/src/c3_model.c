#include "c3_model.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

static int round_away(float x) {
    if (x >= 0.0f) {
        return (int)floorf(x + 0.5f);
    }
    return (int)ceilf(x - 0.5f);
}

static int clamp_i8(int v) {
    if (v > 127) {
        return 127;
    }
    if (v < -127) {
        return -127;
    }
    return v;
}

static void rmsnorm(float *out, const float *x, const float *weight, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) {
        ss += x[i] * x[i];
    }
    ss /= (float)n;
    float inv = 1.0f / sqrtf(ss + C3_RMS_EPS);
    for (int i = 0; i < n; ++i) {
        out[i] = x[i] * inv * weight[i];
    }
}

static float gelu_tanh(float x) {
    const float k = 0.7978845608028654f; /* sqrt(2/pi) */
    float u = k * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(u));
}

static void softmax(float *x, int n) {
    float m = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] > m) {
            m = x[i];
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = expf(x[i] - m);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; ++i) {
        x[i] *= inv;
    }
}

#ifdef ESP_PLATFORM
#include "esp_task_wdt.h"
#endif

static float g_rope_freq[C3_HEAD_DIM / 2];
static int g_rope_ready = 0;

static void rope(float *vec, int pos, int n_heads) {
    if (!g_rope_ready) {
        for (int i = 0; i < C3_HEAD_DIM; i += 2) {
            g_rope_freq[i / 2] = 1.0f / powf(C3_ROPE_THETA, (float)i / (float)C3_HEAD_DIM);
        }
        g_rope_ready = 1;
    }
    float cs[C3_HEAD_DIM / 2];
    float sn[C3_HEAD_DIM / 2];
    for (int i = 0; i < C3_HEAD_DIM / 2; ++i) {
        float ang = (float)pos * g_rope_freq[i];
        cs[i] = cosf(ang);
        sn[i] = sinf(ang);
    }
    for (int h = 0; h < n_heads; ++h) {
        int base = h * C3_HEAD_DIM;
        for (int i = 0; i < C3_HEAD_DIM; i += 2) {
            float c = cs[i / 2];
            float s = sn[i / 2];
            float v0 = vec[base + i];
            float v1 = vec[base + i + 1];
            vec[base + i] = v0 * c - v1 * s;
            vec[base + i + 1] = v0 * s + v1 * c;
        }
    }
}

static void quantize_input_groups(int8_t *xq, float *xs, const float *x, int n) {
    int n_groups = n / C3_QGROUP;
    for (int g = 0; g < n_groups; ++g) {
        const float *xg = x + g * C3_QGROUP;
        int8_t *qg = xq + g * C3_QGROUP;
        float maxabs = 0.0f;
        for (int i = 0; i < C3_QGROUP; ++i) {
            float a = fabsf(xg[i]);
            if (a > maxabs) maxabs = a;
        }
        if (maxabs == 0.0f) {
            xs[g] = 0.0f;
            memset(qg, 0, C3_QGROUP);
        } else {
            float inv = 127.0f / maxabs;
            xs[g] = maxabs / 127.0f;
            for (int i = 0; i < C3_QGROUP; ++i) {
                float v = xg[i] * inv;
                int iv = (v >= 0.0f) ? (int)(v + 0.5f) : (int)(v - 0.5f);
                if (iv > 127) iv = 127;
                if (iv < -127) iv = -127;
                qg[i] = (int8_t)iv;
            }
        }
    }
}

static void dequant_row_q8(float *out, const C3Q8Matrix *w, int row) {
    int n_groups = w->in / C3_QGROUP;
    const int8_t *q = w->q + row * w->in;
    const float *scales = w->scales + row * n_groups;
    for (int g = 0; g < n_groups; ++g) {
        float scale = scales[g];
        int base = g * C3_QGROUP;
        for (int i = 0; i < C3_QGROUP; ++i) {
            out[base + i] = (float)q[base + i] * scale;
        }
    }
}

static void matvec_q8(float *out, const C3Q8Matrix *w, const float *x) {
    int8_t xq[C3_HIDDEN];
    float xs[C3_HIDDEN / C3_QGROUP];
    int n_groups = w->in / C3_QGROUP;
    quantize_input_groups(xq, xs, x, w->in);

    for (int r = 0; r < w->out; ++r) {
        const int8_t *q = w->q + r * w->in;
        const float *scales = w->scales + r * n_groups;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const int8_t *qg = q + g * C3_QGROUP;
            const int8_t *xg = xq + g * C3_QGROUP;
            int32_t sum = 0;
            for (int i = 0; i < C3_QGROUP; i += 4) {
                sum += (int32_t)qg[i]     * (int32_t)xg[i]
                     + (int32_t)qg[i + 1] * (int32_t)xg[i + 1]
                     + (int32_t)qg[i + 2] * (int32_t)xg[i + 2]
                     + (int32_t)qg[i + 3] * (int32_t)xg[i + 3];
            }
            acc += (float)sum * (scales[g] * xs[g]);
        }
        out[r] = acc;
    }
}

static void matvec(float *out, const C3QMatrix *w, const float *x) {
    int8_t xq[C3_HIDDEN];
    float xs[C3_HIDDEN / C3_QGROUP];
    int n_groups = w->in / C3_QGROUP;
    quantize_input_groups(xq, xs, x, w->in);

    for (int r = 0; r < w->out; ++r) {
        const uint8_t *qs = w->qs + r * (w->in / 2);
        const float *scales = w->scales + r * n_groups;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t *qsg = qs + g * (C3_QGROUP / 2);
            const int8_t *xg = xq + g * C3_QGROUP;
            int32_t sum = 0;
            for (int i = 0; i < C3_QGROUP / 2; ++i) {
                uint8_t b = qsg[i];
                sum += ((int32_t)(b & 0x0F) - 8) * (int32_t)xg[2 * i]
                     + ((int32_t)(b >> 4)   - 8) * (int32_t)xg[2 * i + 1];
            }
            acc += (float)sum * (scales[g] * xs[g]);
        }
        out[r] = acc;
    }
}

static void quantize_kv(int8_t *q, float *scale_out, const float *vec, int n) {
    float maxabs = 0.0f;
    for (int i = 0; i < n; ++i) {
        float a = fabsf(vec[i]);
        if (a > maxabs) {
            maxabs = a;
        }
    }
    float scale = (maxabs > 0.0f) ? (maxabs / 127.0f) : 1.0f;
    *scale_out = scale;
    for (int i = 0; i < n; ++i) {
        q[i] = (int8_t)clamp_i8(round_away(vec[i] / scale));
    }
}

static uint32_t read_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int c3_model_load(C3Model *model, const uint8_t *blob, size_t blob_size) {
    if (blob_size < 52) {
        return -1;
    }
    if (blob[0] != C3_MAGIC0 || blob[1] != C3_MAGIC1 || blob[2] != C3_MAGIC2 || blob[3] != C3_MAGIC3) {
        return -2;
    }
    uint32_t version = read_u32(blob + 4);
    uint32_t vocab = read_u32(blob + 8);
    uint32_t dim = read_u32(blob + 12);
    uint32_t layers = read_u32(blob + 16);
    uint32_t heads = read_u32(blob + 20);
    uint32_t kv_heads = read_u32(blob + 24);
    uint32_t hidden = read_u32(blob + 28);
    uint32_t seq = read_u32(blob + 32);
    uint32_t group = read_u32(blob + 36);
    uint32_t n_params = read_u32(blob + 40);
    uint32_t tok_bytes = read_u32(blob + 44);
    uint32_t weight_bytes = read_u32(blob + 48);
    if (version != C3_FORMAT_VERSION || vocab != C3_VOCAB_SIZE || dim != C3_DIM ||
        layers != C3_N_LAYERS || heads != C3_N_HEADS || kv_heads != C3_N_KV_HEADS ||
        hidden != C3_HIDDEN || seq != C3_SEQ_LEN || group != C3_QGROUP) {
        return -3;
    }
    if (52u + tok_bytes + weight_bytes > blob_size) {
        return -4;
    }

    memset(model, 0, sizeof(*model));
    model->vocab_size = (int)vocab;
    model->dim = (int)dim;
    model->n_layers = (int)layers;
    model->n_heads = (int)heads;
    model->n_kv_heads = (int)kv_heads;
    model->hidden = (int)hidden;
    model->seq_len = (int)seq;
    model->group = (int)group;
    model->n_params = (int)n_params;
    model->blob = blob;
    model->blob_size = blob_size;
    model->tok_blob = blob + 52;
    model->tok_bytes = tok_bytes;

    const uint8_t *p = blob + 52 + tok_bytes;
    while (((uintptr_t)p) & 3u) {
        p++;
    }
    const uint8_t *end = p + weight_bytes;

#define BIND_Q8(mat, out_f, in_f)                                                      \
    do {                                                                               \
        int _out = (out_f);                                                            \
        int _in = (in_f);                                                              \
        int _ng = _in / C3_QGROUP;                                                     \
        size_t _sb = (size_t)_out * (size_t)_ng * sizeof(float);                       \
        size_t _qb = (size_t)_out * (size_t)_in;                                       \
        if (p + _sb + _qb > end) {                                                     \
            return -5;                                                                 \
        }                                                                              \
        (mat).scales = (const float *)p;                                               \
        p += _sb;                                                                      \
        (mat).q = (const int8_t *)p;                                                   \
        p += _qb;                                                                      \
        (mat).out = _out;                                                              \
        (mat).in = _in;                                                                \
    } while (0)

#define BIND_Q(mat, out_f, in_f)                                                       \
    do {                                                                               \
        int _out = (out_f);                                                            \
        int _in = (in_f);                                                              \
        int _ng = _in / C3_QGROUP;                                                     \
        size_t _sb = (size_t)_out * (size_t)_ng * sizeof(float);                       \
        size_t _qb = (size_t)_out * (size_t)(_in / 2);                                 \
        if (p + _sb + _qb > end) {                                                     \
            return -5;                                                                 \
        }                                                                              \
        (mat).scales = (const float *)p;                                               \
        p += _sb;                                                                      \
        (mat).qs = p;                                                                  \
        p += _qb;                                                                      \
        (mat).out = _out;                                                              \
        (mat).in = _in;                                                                \
    } while (0)

#define BIND_F(ptr, n)                                                                 \
    do {                                                                               \
        size_t _nb = (size_t)(n) * sizeof(float);                                      \
        if (p + _nb > end) {                                                           \
            return -6;                                                                 \
        }                                                                              \
        (ptr) = (const float *)p;                                                      \
        p += _nb;                                                                      \
    } while (0)

    {
        int _out = C3_VOCAB_SIZE;
        int _in = C3_DIM;
        int _ng = _in / C3_QGROUP;
        size_t _sb = (size_t)_out * (size_t)_ng * sizeof(float);
        size_t _qb = (size_t)_out * (size_t)_in;
        if (p + _sb + _qb > end) {
            return -5;
        }
        model->tok_emb.scales = (const float *)p;
        p += _sb;
        model->tok_emb.q = (const int8_t *)p;
        p += _qb;
        model->tok_emb.out = _out;
        model->tok_emb.in = _in;
    }
    for (int l = 0; l < C3_N_LAYERS; ++l) {
        BIND_F(model->rms_att[l], C3_DIM);
        BIND_Q8(model->wq[l], C3_DIM, C3_DIM);
        BIND_Q8(model->wk[l], C3_KV_DIM, C3_DIM);
        BIND_Q8(model->wv[l], C3_KV_DIM, C3_DIM);
        BIND_Q8(model->wo[l], C3_DIM, C3_DIM);
        BIND_F(model->rms_ffn[l], C3_DIM);
        BIND_Q(model->w1[l], C3_HIDDEN, C3_DIM);
        BIND_Q(model->w2[l], C3_DIM, C3_HIDDEN);
    }
    BIND_F(model->rms_final, C3_DIM);
    if (p != end) {
        return -7;
    }
    return 0;
#undef BIND_Q
#undef BIND_Q8
#undef BIND_F
}

void c3_state_reset(C3State *state) {
    memset(state, 0, sizeof(*state));
}

void c3_forward(const C3Model *model, C3State *state, int token, int pos) {
    dequant_row_q8(state->x, &model->tok_emb, token);

    for (int l = 0; l < C3_N_LAYERS; ++l) {
        rmsnorm(state->xb, state->x, model->rms_att[l], C3_DIM);
        matvec_q8(state->q, &model->wq[l], state->xb);
        matvec_q8(state->k, &model->wk[l], state->xb);
        matvec_q8(state->v, &model->wv[l], state->xb);
        rope(state->q, pos, C3_N_HEADS);
        rope(state->k, pos, C3_N_KV_HEADS);

        int kv_index = (l * C3_SEQ_LEN + pos);
        quantize_kv(state->k_cache + kv_index * C3_KV_DIM, &state->k_scale[kv_index], state->k, C3_KV_DIM);
        quantize_kv(state->v_cache + kv_index * C3_KV_DIM, &state->v_scale[kv_index], state->v, C3_KV_DIM);

        float attn_out[C3_DIM];
        float scale = 1.0f / sqrtf((float)C3_HEAD_DIM);
        for (int h = 0; h < C3_N_HEADS; ++h) {
            int hs = h * C3_HEAD_DIM;
            int kvs = (h / C3_KV_MUL) * C3_HEAD_DIM;
            float *scores = state->att + h * C3_SEQ_LEN;
            for (int t = 0; t <= pos; ++t) {
                int idx = l * C3_SEQ_LEN + t;
                const int8_t *kq = state->k_cache + idx * C3_KV_DIM + kvs;
                float ks = state->k_scale[idx];
                float dot = 0.0f;
                for (int i = 0; i < C3_HEAD_DIM; ++i) {
                    dot += state->q[hs + i] * ((float)kq[i] * ks);
                }
                scores[t] = dot * scale;
            }
            softmax(scores, pos + 1);
            for (int i = 0; i < C3_HEAD_DIM; ++i) {
                float acc = 0.0f;
                for (int t = 0; t <= pos; ++t) {
                    int idx = l * C3_SEQ_LEN + t;
                    const int8_t *vq = state->v_cache + idx * C3_KV_DIM + kvs;
                    float vs = state->v_scale[idx];
                    acc += scores[t] * ((float)vq[i] * vs);
                }
                attn_out[hs + i] = acc;
            }
        }

        matvec_q8(state->xb, &model->wo[l], attn_out);
        for (int i = 0; i < C3_DIM; ++i) {
            state->x[i] += state->xb[i];
        }

        rmsnorm(state->xb, state->x, model->rms_ffn[l], C3_DIM);
        matvec(state->hb, &model->w1[l], state->xb);
        for (int i = 0; i < C3_HIDDEN; ++i) {
            state->hb[i] = gelu_tanh(state->hb[i]);
        }
        matvec(state->xb, &model->w2[l], state->hb);
        for (int i = 0; i < C3_DIM; ++i) {
            state->x[i] += state->xb[i];
        }
#ifdef ESP_PLATFORM
        esp_task_wdt_reset();
#endif
    }

    rmsnorm(state->xb, state->x, model->rms_final, C3_DIM);
    matvec_q8(state->logits, &model->tok_emb, state->xb);
}

int c3_argmax(const float *logits, int n) {
    int best = 2;
    float best_v = -1.0e30f;
    for (int i = 0; i < n; ++i) {
        if (i == C3_PAD_ID || i == C3_BOS_ID) {
            continue;
        }
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    if (x == 0) {
        x = 1;
    }
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

int c3_sample(const float *logits, int n, float temperature, uint32_t *rng_state) {
    if (temperature <= 1.0e-5f) {
        return c3_argmax(logits, n);
    }
    float tmp[C3_VOCAB_SIZE];
    float m = -1.0e30f;
    for (int i = 0; i < n; ++i) {
        float v = logits[i] / temperature;
        if (i == C3_PAD_ID || i == C3_BOS_ID) {
            v = -1.0e9f;
        }
        tmp[i] = v;
        if (v > m) {
            m = v;
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        tmp[i] = expf(tmp[i] - m);
        sum += tmp[i];
    }
    float r = ((xorshift32(rng_state) >> 8) / 16777216.0f) * sum;
    float cdf = 0.0f;
    for (int i = 0; i < n; ++i) {
        cdf += tmp[i];
        if (r <= cdf) {
            return i;
        }
    }
    return n - 1;
}

size_t c3_state_bytes(void) {
    return sizeof(C3State);
}

size_t c3_kv_bytes(void) {
    return sizeof(((C3State *)0)->k_cache) + sizeof(((C3State *)0)->v_cache) +
           sizeof(((C3State *)0)->k_scale) + sizeof(((C3State *)0)->v_scale);
}
