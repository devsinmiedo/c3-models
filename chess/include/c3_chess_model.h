#ifndef C3_CHESS_MODEL_H
#define C3_CHESS_MODEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define C3_N_LAYERS 6
#define C3_D_MODEL 192
#define C3_N_HEADS 6
#define C3_N_KV_HEADS 2
#define C3_HEAD_DIM 32
#define C3_KV_DIM 64
#define C3_FFN 512
#define C3_MAX_SEQ_LEN 128
#define C3_MAX_VOCAB 2048
#define C3_QK 32
#define C3_MAX_LAYERS C3_N_LAYERS
#define C3_MAX_DMODEL C3_D_MODEL
#define C3_MAX_FFN C3_FFN

typedef struct {
    int vocab_size;
    int n_layers;
    int d_model;
    int n_heads;
    int n_kv_heads;
    int ffn_hidden;
    int max_seq_len;
    int head_dim;
    float rope_theta;
    int tie_embeddings;
    int params;
    int flash_bytes;
} C3Config;

typedef struct {
    char move[8];
    float prob;
    int token;
} C3TopMove;

typedef struct C3Model C3Model;

C3Model *c3_model_create(void);
void c3_model_destroy(C3Model *m);
int c3_model_load(C3Model *m, const uint8_t *blob, size_t nbytes);
void c3_model_reset(C3Model *m);
int c3_model_feed(C3Model *m, int token); /* run one token, update KV; returns 0 ok */
const float *c3_model_logits(const C3Model *m);
const C3Config *c3_model_config(const C3Model *m);
int c3_model_pos(const C3Model *m);

/* Sample / rank next-move tokens. legal_mask optional: if non-NULL, length vocab, 1=legal. */
int c3_pick_move(C3Model *m, const uint8_t *legal_mask, float temperature, uint32_t *rng,
                 int *raw_top1, C3TopMove top5[5]);

#ifdef __cplusplus
}
#endif

#endif
