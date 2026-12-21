#include "c3_chess_model.h"
#include "vocab.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef ARDUINO
#include <esp_task_wdt.h>
#define C3_WDT_RESET() esp_task_wdt_reset()
#else
#define C3_WDT_RESET() ((void)0)
#endif

typedef struct {
    int rows, cols, groups;
    const float *scales; /* rows * groups, but stored interleaved in blob; we keep pointers per row via packed layout */
    const uint8_t *base;
    size_t row_stride;
} Q8Mat;

typedef struct {
    const float *rms_att;
    Q8Mat wq, wk, wv, wo;
    const float *rms_ffn;
    Q8Mat w_gate, w_up, w_down;
} LayerW;

struct C3Model {
    C3Config cfg;
    const uint8_t *blob;
    size_t nbytes;
    Q8Mat tok_emb;
    LayerW layers[C3_MAX_LAYERS];
    const float *rms_final;
    int pos;
    float logits[C3_MAX_VOCAB];
    float rope_cos[C3_MAX_SEQ_LEN][C3_HEAD_DIM / 2];
    float rope_sin[C3_MAX_SEQ_LEN][C3_HEAD_DIM / 2];
    /* int8 KV cache: [layer][pos][kv_dim] — ~96 KB total */
    int8_t k_cache[C3_N_LAYERS][C3_MAX_SEQ_LEN][C3_KV_DIM];
    int8_t v_cache[C3_N_LAYERS][C3_MAX_SEQ_LEN][C3_KV_DIM];
    float k_scale[C3_N_LAYERS][C3_MAX_SEQ_LEN];
    float v_scale[C3_N_LAYERS][C3_MAX_SEQ_LEN];
};

static uint32_t rd_u32(const uint8_t **p) {
    uint32_t v;
    memcpy(&v, *p, 4);
    *p += 4;
    return v;
}
static float rd_f32(const uint8_t **p) {
    float v;
    memcpy(&v, *p, 4);
    *p += 4;
    return v;
}

static int parse_q8(const uint8_t **p, const uint8_t *end, Q8Mat *m) {
    if (*p + 8 > end) return -1;
    m->rows = (int)rd_u32(p);
    m->cols = (int)rd_u32(p);
    if (m->rows <= 0 || m->cols <= 0 || (m->cols % C3_QK) != 0) return -2;
    m->groups = m->cols / C3_QK;
    m->row_stride = (size_t)m->groups * (4 + C3_QK);
    size_t need = (size_t)m->rows * m->row_stride;
    if (*p + need > end) return -3;
    m->base = *p;
    *p += need;
    return 0;
}

static const float *parse_f32_vec(const uint8_t **p, const uint8_t *end, int expect) {
    if (*p + 4 > end) return NULL;
    int n = (int)rd_u32(p);
    if (n != expect) return NULL;
    if (*p + (size_t)n * 4 > end) return NULL;
    const float *v = (const float *)(*p);
    *p += (size_t)n * 4;
    return v;
}

static void q8_row_ptr(const Q8Mat *m, int row, const uint8_t **ptr) {
    *ptr = m->base + (size_t)row * m->row_stride;
}

/* Quantize activation once, then int32 inner products. */
static void matmul_q8(const Q8Mat *w, const float *x, float *y) {
    int cols = w->cols;
    int groups = w->groups;
    int8_t xq[C3_MAX_FFN];
    float amax = 0.f;
    for (int i = 0; i < cols; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    float sx = amax / 127.f;
    float inv = (sx > 0.f) ? (1.f / sx) : 0.f;
    for (int i = 0; i < cols; i++) {
        int q = (int)lrintf(x[i] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        xq[i] = (int8_t)q;
    }

    for (int r = 0; r < w->rows; r++) {
        const uint8_t *rp;
        q8_row_ptr(w, r, &rp);
        float acc = 0.f;
        for (int g = 0; g < groups; g++) {
            float ws;
            memcpy(&ws, rp, 4);
            rp += 4;
            const int8_t *wq = (const int8_t *)rp;
            rp += C3_QK;
            const int8_t *xv = xq + g * C3_QK;
            int32_t sum = 0;
            /* Pure integer inner loop — no software-float MAC. */
            for (int i = 0; i < C3_QK; i++) {
                sum += (int32_t)wq[i] * (int32_t)xv[i];
            }
            acc += ws * (float)sum;
        }
        y[r] = acc * sx;
    }
}

static void rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    float ss = 0.f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
}

static void rope_apply(float *x, int n_heads, int head_dim, const float *cos, const float *sin) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float *v = x + h * head_dim;
        for (int i = 0; i < half; i++) {
            float x1 = v[i];
            float x2 = v[i + half];
            v[i] = x1 * cos[i] - x2 * sin[i];
            v[i + half] = x2 * cos[i] + x1 * sin[i];
        }
    }
}

static void quantize_vec(const float *x, int n, int8_t *q, float *scale) {
    float amax = 0.f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    float s = amax / 127.f;
    float inv = (s > 0.f) ? 1.f / s : 0.f;
    for (int i = 0; i < n; i++) {
        int v = (int)lrintf(x[i] * inv);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        q[i] = (int8_t)v;
    }
    *scale = s;
}

static void dequant_dot_prepare(void) {}

#ifdef ARDUINO
static C3Model g_static_model;
C3Model *c3_model_create(void) {
    memset(&g_static_model, 0, sizeof(g_static_model));
    return &g_static_model;
}
void c3_model_destroy(C3Model *m) { (void)m; }
#else
C3Model *c3_model_create(void) {
    C3Model *m = (C3Model *)calloc(1, sizeof(C3Model));
    return m;
}
void c3_model_destroy(C3Model *m) { free(m); }
#endif

int c3_model_load(C3Model *m, const uint8_t *blob, size_t nbytes) {
    if (!m || !blob || nbytes < 64) return -1;
    if (memcmp(blob, "C3LM", 4) != 0) return -2;
    const uint8_t *p = blob + 4;
    const uint8_t *end = blob + nbytes;
    uint32_t ver = rd_u32(&p);
    if (ver != 1) return -3;
    m->cfg.vocab_size = (int)rd_u32(&p);
    m->cfg.n_layers = (int)rd_u32(&p);
    m->cfg.d_model = (int)rd_u32(&p);
    m->cfg.n_heads = (int)rd_u32(&p);
    m->cfg.n_kv_heads = (int)rd_u32(&p);
    m->cfg.ffn_hidden = (int)rd_u32(&p);
    m->cfg.max_seq_len = (int)rd_u32(&p);
    m->cfg.head_dim = (int)rd_u32(&p);
    m->cfg.rope_theta = rd_f32(&p);
    m->cfg.tie_embeddings = (int)rd_u32(&p);
    m->cfg.flash_bytes = (int)nbytes;

    if (m->cfg.n_layers != C3_N_LAYERS || m->cfg.d_model != C3_D_MODEL ||
        m->cfg.ffn_hidden != C3_FFN || m->cfg.max_seq_len > C3_MAX_SEQ_LEN ||
        m->cfg.vocab_size > C3_MAX_VOCAB || m->cfg.n_heads != C3_N_HEADS ||
        m->cfg.n_kv_heads != C3_N_KV_HEADS || m->cfg.head_dim != C3_HEAD_DIM)
        return -4;

    if (parse_q8(&p, end, &m->tok_emb) != 0) return -5;
    for (int i = 0; i < m->cfg.n_layers; i++) {
        LayerW *L = &m->layers[i];
        L->rms_att = parse_f32_vec(&p, end, m->cfg.d_model);
        if (!L->rms_att) return -6;
        if (parse_q8(&p, end, &L->wq) || parse_q8(&p, end, &L->wk) ||
            parse_q8(&p, end, &L->wv) || parse_q8(&p, end, &L->wo))
            return -7;
        L->rms_ffn = parse_f32_vec(&p, end, m->cfg.d_model);
        if (!L->rms_ffn) return -8;
        if (parse_q8(&p, end, &L->w_gate) || parse_q8(&p, end, &L->w_up) || parse_q8(&p, end, &L->w_down))
            return -9;
    }
    m->rms_final = parse_f32_vec(&p, end, m->cfg.d_model);
    if (!m->rms_final) return -10;

    /* Precompute RoPE tables — never call powf/sinf/cosf in the token loop. */
    int half = m->cfg.head_dim / 2;
    for (int i = 0; i < half; i++) {
        float inv = 1.f / powf(m->cfg.rope_theta, (float)i / (float)half);
        for (int t = 0; t < m->cfg.max_seq_len; t++) {
            float a = (float)t * inv;
            m->rope_cos[t][i] = cosf(a);
            m->rope_sin[t][i] = sinf(a);
        }
    }

    /* Parameter count estimate */
    int d = m->cfg.d_model;
    int kv = m->cfg.n_kv_heads * m->cfg.head_dim;
    int params = m->cfg.vocab_size * d;
    for (int i = 0; i < m->cfg.n_layers; i++) {
        params += d; /* rms_att */
        params += d * d; /* wq */
        params += kv * d; /* wk */
        params += kv * d; /* wv */
        params += d * d; /* wo */
        params += d;
        params += m->cfg.ffn_hidden * d * 3;
    }
    params += d;
    if (!m->cfg.tie_embeddings) params += m->cfg.vocab_size * d;
    m->cfg.params = params;

    m->blob = blob;
    m->nbytes = nbytes;
    c3_model_reset(m);
    (void)dequant_dot_prepare;
    return 0;
}

void c3_model_reset(C3Model *m) {
    m->pos = 0;
    memset(m->logits, 0, sizeof(m->logits));
}

static void embed_token(const C3Model *m, int token, float *x) {
    if (token < 0 || token >= m->tok_emb.rows) token = C3_UNK;
    const uint8_t *rp;
    q8_row_ptr(&m->tok_emb, token, &rp);
    int d = m->cfg.d_model;
    int groups = d / C3_QK;
    for (int g = 0; g < groups; g++) {
        float s;
        memcpy(&s, rp, 4);
        rp += 4;
        const int8_t *q = (const int8_t *)rp;
        rp += C3_QK;
        for (int i = 0; i < C3_QK; i++) x[g * C3_QK + i] = s * (float)q[i];
    }
}

int c3_model_feed(C3Model *m, int token) {
    if (m->pos >= m->cfg.max_seq_len) return -1;
    const int d = m->cfg.d_model;
    const int hd = m->cfg.head_dim;
    const int nh = m->cfg.n_heads;
    const int nkv = m->cfg.n_kv_heads;
    const int kv_dim = nkv * hd;
    const int n_rep = nh / nkv;
    const int pos = m->pos;

    float x[C3_MAX_DMODEL];
    float xb[C3_MAX_DMODEL];
    float q[C3_MAX_DMODEL];
    float k[C3_MAX_DMODEL];
    float v[C3_MAX_DMODEL];
    float att[C3_MAX_SEQ_LEN];
    float hb[C3_MAX_FFN];
    float hb2[C3_MAX_FFN];
    float y[C3_MAX_DMODEL];

    embed_token(m, token, x);

    for (int l = 0; l < m->cfg.n_layers; l++) {
        C3_WDT_RESET();
        LayerW *L = &m->layers[l];
        rmsnorm(x, L->rms_att, xb, d, 1e-5f);
        matmul_q8(&L->wq, xb, q);
        matmul_q8(&L->wk, xb, k);
        matmul_q8(&L->wv, xb, v);
        rope_apply(q, nh, hd, m->rope_cos[pos], m->rope_sin[pos]);
        rope_apply(k, nkv, hd, m->rope_cos[pos], m->rope_sin[pos]);

        quantize_vec(k, kv_dim, m->k_cache[l][pos], &m->k_scale[l][pos]);
        quantize_vec(v, kv_dim, m->v_cache[l][pos], &m->v_scale[l][pos]);

        memset(y, 0, sizeof(float) * (size_t)d);
        float scale_att = 1.f / sqrtf((float)hd);
        for (int h = 0; h < nh; h++) {
            int kvh = h / n_rep;
            const float *qh = q + h * hd;
            float maxs = -1e30f;
            for (int t = 0; t <= pos; t++) {
                const int8_t *kt = m->k_cache[l][t] + kvh * hd;
                float ks = m->k_scale[l][t];
                float dot = 0.f;
                for (int i = 0; i < hd; i++) dot += qh[i] * (ks * (float)kt[i]);
                att[t] = dot * scale_att;
                if (att[t] > maxs) maxs = att[t];
            }
            float sum = 0.f;
            for (int t = 0; t <= pos; t++) {
                att[t] = expf(att[t] - maxs);
                sum += att[t];
            }
            float inv = 1.f / sum;
            float *yh = y + h * hd;
            for (int t = 0; t <= pos; t++) {
                float a = att[t] * inv;
                const int8_t *vt = m->v_cache[l][t] + kvh * hd;
                float vs = m->v_scale[l][t];
                for (int i = 0; i < hd; i++) yh[i] += a * (vs * (float)vt[i]);
            }
        }

        matmul_q8(&L->wo, y, xb);
        for (int i = 0; i < d; i++) x[i] += xb[i];

        rmsnorm(x, L->rms_ffn, xb, d, 1e-5f);
        matmul_q8(&L->w_gate, xb, hb);
        matmul_q8(&L->w_up, xb, hb2);
        for (int i = 0; i < m->cfg.ffn_hidden; i++) {
            float g = hb[i];
            float silu = g / (1.f + expf(-g));
            hb[i] = silu * hb2[i];
        }
        matmul_q8(&L->w_down, hb, xb);
        for (int i = 0; i < d; i++) x[i] += xb[i];
    }

    rmsnorm(x, m->rms_final, xb, d, 1e-5f);
    matmul_q8(&m->tok_emb, xb, m->logits); /* tied lm_head: same matrix, rows=vocab */
    m->pos++;
    return 0;
}

const float *c3_model_logits(const C3Model *m) { return m->logits; }
const C3Config *c3_model_config(const C3Model *m) { return &m->cfg; }
int c3_model_pos(const C3Model *m) { return m->pos; }

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x ? x : 0xA341316Cu;
    return *s;
}

int c3_pick_move(C3Model *m, const uint8_t *legal_mask, float temperature, uint32_t *rng,
                 int *raw_top1, C3TopMove top5[5]) {
    const int V = m->cfg.vocab_size;
    const float *logits = m->logits;

    /* Raw top-1 among move tokens only (ignore PAD/BOS/EOS/UNK). */
    int best = C3_MOVE_BEGIN;
    float bestv = -1e30f;
    for (int i = C3_MOVE_BEGIN; i < V; i++) {
        if (logits[i] > bestv) {
            bestv = logits[i];
            best = i;
        }
    }
    if (raw_top1) *raw_top1 = best;

    /* Report true T=1 Transformer probabilities. Sampling uses `temperature`. */
    static float probs[C3_MAX_VOCAB];
    static float sample[C3_MAX_VOCAB];
    for (int i = 0; i < V; i++) {
        probs[i] = 0.f;
        sample[i] = 0.f;
    }
    float maxl = -1e30f;
    for (int i = C3_MOVE_BEGIN; i < V; i++) if (logits[i] > maxl) maxl = logits[i];
    float sum = 0.f;
    for (int i = C3_MOVE_BEGIN; i < V; i++) {
        probs[i] = expf(logits[i] - maxl);
        sum += probs[i];
    }
    float inv = 1.f / sum;
    for (int i = C3_MOVE_BEGIN; i < V; i++) probs[i] *= inv;

    float temp = temperature < 1e-4f ? 1e-4f : temperature;
    float smax = -1e30f;
    for (int i = C3_MOVE_BEGIN; i < V; i++) {
        sample[i] = logits[i] / temp;
        if (sample[i] > smax) smax = sample[i];
    }
    float ssum = 0.f;
    for (int i = C3_MOVE_BEGIN; i < V; i++) {
        sample[i] = expf(sample[i] - smax);
        ssum += sample[i];
    }
    float sinv = 1.f / ssum;
    for (int i = C3_MOVE_BEGIN; i < V; i++) sample[i] *= sinv;

    /* Top-5 by probability (raw transformer distribution). */
    int used[5] = {-1, -1, -1, -1, -1};
    for (int k = 0; k < 5; k++) {
        int bi = C3_MOVE_BEGIN;
        float bp = -1.f;
        for (int i = C3_MOVE_BEGIN; i < V; i++) {
            int skip = 0;
            for (int u = 0; u < k; u++) if (used[u] == i) skip = 1;
            if (skip) continue;
            if (probs[i] > bp) {
                bp = probs[i];
                bi = i;
            }
        }
        used[k] = bi;
        if (top5) {
            top5[k].token = bi;
            top5[k].prob = bp;
            strncpy(top5[k].move, C3_ITOS[bi], 7);
            top5[k].move[7] = 0;
        }
    }

    int pick = best;
    if (legal_mask) {
        /* Mask illegal logits from the transformer's own distribution. */
        float msum = 0.f;
        float bestm = -1.f;
        int besti = -1;
        for (int i = C3_MOVE_BEGIN; i < V; i++) {
            if (!legal_mask[i]) {
                sample[i] = 0.f;
            } else {
                msum += sample[i];
                if (sample[i] > bestm) {
                    bestm = sample[i];
                    besti = i;
                }
            }
        }
        if (besti < 0) {
            /* No legal mass — fall back to first legal token if any. */
            for (int i = C3_MOVE_BEGIN; i < V; i++) if (legal_mask[i]) { besti = i; break; }
        }
        if (temperature < 1e-3f || msum <= 0.f) {
            pick = besti >= 0 ? besti : best;
        } else {
            float r = (xorshift32(rng) / 4294967295.f) * msum;
            float c = 0.f;
            pick = besti;
            for (int i = C3_MOVE_BEGIN; i < V; i++) {
                if (!legal_mask[i]) continue;
                c += sample[i];
                if (r <= c) {
                    pick = i;
                    break;
                }
            }
        }
    } else {
        if (temperature < 1e-3f) {
            pick = best;
        } else {
            float r = xorshift32(rng) / 4294967295.f;
            float c = 0.f;
            pick = best;
            for (int i = C3_MOVE_BEGIN; i < V; i++) {
                c += sample[i];
                if (r <= c) {
                    pick = i;
                    break;
                }
            }
        }
    }
    return pick;
}
