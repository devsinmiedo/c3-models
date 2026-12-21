#include "c3_model.h"

#include <string.h>

typedef struct {
    const uint8_t *ptr[C3_VOCAB_SIZE];
    uint16_t len[C3_VOCAB_SIZE];
    uint16_t merge_a[C3_VOCAB_SIZE];
    uint16_t merge_b[C3_VOCAB_SIZE];
    uint16_t merge_new[C3_VOCAB_SIZE];
    int n_merges;
    int ready;
} C3TokTables;

static C3TokTables g_tok;

static uint16_t read_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t read_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int tok_init(const C3Model *model) {
    if (g_tok.ready && model->tok_blob) {
        return 0;
    }
    const uint8_t *p = model->tok_blob;
    const uint8_t *end = model->tok_blob + model->tok_bytes;
    if (p + 4 > end) {
        return -1;
    }
    uint32_t vocab_n = read_u32(p);
    p += 4;
    if (vocab_n != C3_VOCAB_SIZE) {
        return -2;
    }
    for (uint32_t i = 0; i < vocab_n; ++i) {
        if (p + 2 > end) {
            return -3;
        }
        uint16_t n = read_u16(p);
        p += 2;
        if (p + n > end) {
            return -4;
        }
        g_tok.ptr[i] = p;
        g_tok.len[i] = n;
        p += n;
    }
    if (p + 4 > end) {
        return -5;
    }
    uint32_t n_merges = read_u32(p);
    p += 4;
    if (n_merges > C3_VOCAB_SIZE) {
        return -6;
    }
    g_tok.n_merges = (int)n_merges;
    for (uint32_t i = 0; i < n_merges; ++i) {
        if (p + 6 > end) {
            return -7;
        }
        g_tok.merge_a[i] = read_u16(p);
        g_tok.merge_b[i] = read_u16(p + 2);
        g_tok.merge_new[i] = read_u16(p + 4);
        p += 6;
    }
    g_tok.ready = 1;
    return 0;
}

static int is_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static int merge_rank(int a, int b) {
    for (int i = 0; i < g_tok.n_merges; ++i) {
        if (g_tok.merge_a[i] == a && g_tok.merge_b[i] == b) {
            return i;
        }
    }
    return -1;
}

static int merge_new_id(int a, int b) {
    for (int i = 0; i < g_tok.n_merges; ++i) {
        if (g_tok.merge_a[i] == a && g_tok.merge_b[i] == b) {
            return g_tok.merge_new[i];
        }
    }
    return -1;
}

static int encode_piece(const char *s, int n, int *out, int max_ids) {
    int ids[256];
    int len = 0;
    if (n > 200) {
        n = 200;
    }
    for (int i = 0; i < n; ++i) {
        ids[len++] = ((unsigned char)s[i]) + C3_BYTE_OFFSET;
    }
    while (len >= 2) {
        int best_rank = 1000000000;
        int best_i = -1;
        for (int i = 0; i < len - 1; ++i) {
            int r = merge_rank(ids[i], ids[i + 1]);
            if (r >= 0 && r < best_rank) {
                best_rank = r;
                best_i = i;
            }
        }
        if (best_i < 0) {
            break;
        }
        int new_id = merge_new_id(ids[best_i], ids[best_i + 1]);
        ids[best_i] = new_id;
        for (int j = best_i + 1; j < len - 1; ++j) {
            ids[j] = ids[j + 1];
        }
        len -= 1;
    }
    if (len > max_ids) {
        return -1;
    }
    for (int i = 0; i < len; ++i) {
        out[i] = ids[i];
    }
    return len;
}

int c3_encode(const C3Model *model, const char *text, int *out_ids, int max_ids, int add_bos) {
    if (tok_init(model) != 0) {
        return -1;
    }
    int n = 0;
    if (add_bos) {
        if (max_ids < 1) {
            return -1;
        }
        out_ids[n++] = C3_BOS_ID;
    }
    const unsigned char *p = (const unsigned char *)text;
    while (*p) {
        const unsigned char *start = p;
        int space = is_space(*p);
        p++;
        while (*p && is_space(*p) == space) {
            p++;
        }
        int piece_len = (int)(p - start);
        int tmp[256];
        int got = encode_piece((const char *)start, piece_len, tmp, 256);
        if (got < 0 || n + got > max_ids) {
            return -1;
        }
        for (int i = 0; i < got; ++i) {
            out_ids[n++] = tmp[i];
        }
    }
    return n;
}

int c3_decode_token(const C3Model *model, int token, char *out, int out_cap) {
    if (tok_init(model) != 0) {
        return -1;
    }
    if (token < 0 || token >= C3_VOCAB_SIZE || out_cap <= 0) {
        return -1;
    }
    if (token == C3_PAD_ID || token == C3_BOS_ID || token == C3_EOS_ID) {
        out[0] = '\0';
        return 0;
    }
    int n = g_tok.len[token];
    if (n + 1 > out_cap) {
        n = out_cap - 1;
    }
    /* Hide unused placeholder tokens. */
    if (n >= 7 && memcmp(g_tok.ptr[token], "<unused", 7) == 0) {
        out[0] = '\0';
        return 0;
    }
    memcpy(out, g_tok.ptr[token], (size_t)n);
    out[n] = '\0';
    return n;
}
