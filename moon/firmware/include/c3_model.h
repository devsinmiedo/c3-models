#ifndef C3_MODEL_H
#define C3_MODEL_H

#include <stddef.h>
#include <stdint.h>

#include "c3_config.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const uint8_t *qs;     /* packed Q4_0, 2 values per byte */
    const float *scales;   /* [out * (in / C3_QGROUP)] */
    int out;
    int in;
} C3QMatrix;

typedef struct {
    const int8_t *q;       /* Q8_0 embeddings / tied LM head */
    const float *scales;
    int out;
    int in;
} C3Q8Matrix;

typedef struct {
    int vocab_size;
    int dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int hidden;
    int seq_len;
    int group;
    int n_params;
    const uint8_t *blob;
    size_t blob_size;

    C3Q8Matrix tok_emb;
    const float *rms_att[C3_N_LAYERS];
    C3Q8Matrix wq[C3_N_LAYERS];
    C3Q8Matrix wk[C3_N_LAYERS];
    C3Q8Matrix wv[C3_N_LAYERS];
    C3Q8Matrix wo[C3_N_LAYERS];
    const float *rms_ffn[C3_N_LAYERS];
    C3QMatrix w1[C3_N_LAYERS];
    C3QMatrix w2[C3_N_LAYERS];
    const float *rms_final;

    const uint8_t *tok_blob;
    uint32_t tok_bytes;
} C3Model;

typedef struct {
    float x[C3_DIM];
    float xb[C3_DIM];
    float q[C3_DIM];
    float k[C3_KV_DIM];
    float v[C3_KV_DIM];
    float att[C3_N_HEADS * C3_SEQ_LEN];
    float hb[C3_HIDDEN];
    float logits[C3_VOCAB_SIZE];
    int8_t k_cache[C3_N_LAYERS * C3_SEQ_LEN * C3_KV_DIM];
    int8_t v_cache[C3_N_LAYERS * C3_SEQ_LEN * C3_KV_DIM];
    float k_scale[C3_N_LAYERS * C3_SEQ_LEN];
    float v_scale[C3_N_LAYERS * C3_SEQ_LEN];
} C3State;

int c3_model_load(C3Model *model, const uint8_t *blob, size_t blob_size);
void c3_state_reset(C3State *state);
void c3_forward(const C3Model *model, C3State *state, int token, int pos);
int c3_argmax(const float *logits, int n);
int c3_sample(const float *logits, int n, float temperature, uint32_t *rng_state);

int c3_encode(const C3Model *model, const char *text, int *out_ids, int max_ids, int add_bos);
int c3_decode_token(const C3Model *model, int token, char *out, int out_cap);

size_t c3_state_bytes(void);
size_t c3_kv_bytes(void);

#ifdef __cplusplus
}
#endif

#endif /* C3_MODEL_H */
