#include "c3_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *read_file(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)n);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_n = (size_t)n;
    return buf;
}

static int load_ref_tokens(const char *path, int *ids, int max_ids) {
    FILE *f = fopen(path, "r");
    if (!f) {
        return -1;
    }
    int n = 0;
    while (n < max_ids && fscanf(f, "%d", &ids[n]) == 1) {
        n++;
    }
    fclose(f);
    return n;
}

static int fail(const char *msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

int main(int argc, char **argv) {
    const char *model_path = argc > 1 ? argv[1] : "artifacts/model.bin";
    const char *ref_path = argc > 2 ? argv[2] : "artifacts/ref_tokens.txt";
    const char *user = argc > 3 ? argv[3] : "2+2 nedir";
    char prompt[256];
    if (strncmp(user, "S:", 2) == 0) {
        snprintf(prompt, sizeof(prompt), "%s", user);
    } else {
        snprintf(prompt, sizeof(prompt), "S: %s\nC:", user);
    }

    size_t blob_n = 0;
    uint8_t *blob = read_file(model_path, &blob_n);
    if (!blob) {
        return fail("cannot read model.bin");
    }

    C3Model model;
    int rc = c3_model_load(&model, blob, blob_n);
    if (rc != 0) {
        fprintf(stderr, "load rc=%d\n", rc);
        return fail("c3_model_load");
    }

    /* Turkish UTF-8 roundtrip through the C tokenizer. */
    const char *tr = "Çilek, ığdır, ördek, şeker, üzüm.";
    int ids[C3_SEQ_LEN];
    int n = c3_encode(&model, tr, ids, C3_SEQ_LEN, 0);
    if (n <= 0) {
        return fail("encode turkish");
    }
    char recon[256];
    recon[0] = '\0';
    for (int i = 0; i < n; ++i) {
        char piece[64];
        c3_decode_token(&model, ids[i], piece, sizeof(piece));
        strncat(recon, piece, sizeof(recon) - strlen(recon) - 1);
    }
    if (strcmp(recon, tr) != 0) {
        fprintf(stderr, "roundtrip got: %s\n", recon);
        return fail("turkish utf-8 roundtrip");
    }

    C3State state;
    c3_state_reset(&state);
    n = c3_encode(&model, prompt, ids, C3_SEQ_LEN, 1);
    if (n <= 0) {
        return fail("encode prompt");
    }
    int pos = 0;
    for (int i = 0; i < n; ++i) {
        c3_forward(&model, &state, ids[i], pos++);
    }

    int gen[128];
    int gen_n = 0;
    for (int step = 0; step < 48 && pos < C3_SEQ_LEN; ++step) {
        int next = c3_argmax(state.logits, C3_VOCAB_SIZE);
        gen[gen_n++] = next;
        if (next == C3_EOS_ID) {
            break;
        }
        c3_forward(&model, &state, next, pos++);
    }

    char story[1024];
    story[0] = '\0';
    strncat(story, prompt, sizeof(story) - 1);
    for (int i = 0; i < gen_n; ++i) {
        if (gen[i] == C3_EOS_ID) {
            break;
        }
        char piece[64];
        c3_decode_token(&model, gen[i], piece, sizeof(piece));
        strncat(story, piece, sizeof(story) - strlen(story) - 1);
    }
    printf("C greedy reply: %s\n", story);
    if (strlen(story) < strlen(prompt) + 1) {
        return fail("generated reply too short");
    }

    int ref[128];
    int ref_n = load_ref_tokens(ref_path, ref, 128);
    if (ref_n <= 0) {
        return fail("cannot read reference tokens");
    }
    int cmp_n = gen_n < ref_n ? gen_n : ref_n;
    int mismatch = 0;
    for (int i = 0; i < cmp_n; ++i) {
        if (gen[i] != ref[i]) {
            fprintf(stderr, "token mismatch at %d: c=%d py=%d\n", i, gen[i], ref[i]);
            mismatch++;
            if (mismatch > 4) {
                break;
            }
        }
    }
    if (mismatch) {
        return fail("C tokens do not match Python quantized reference");
    }
    if (gen_n != ref_n) {
        fprintf(stderr, "length c=%d py=%d\n", gen_n, ref_n);
        return fail("token length mismatch");
    }

    /* A story prompt must produce a readable multi-sentence continuation. */
    snprintf(prompt, sizeof(prompt), "S: kedi masalı anlat\nC:");
    n = c3_encode(&model, prompt, ids, C3_SEQ_LEN, 1);
    c3_state_reset(&state);
    pos = 0;
    for (int i = 0; i < n; ++i) {
        c3_forward(&model, &state, ids[i], pos++);
    }
    story[0] = '\0';
    int story_tokens = 0;
    for (int step = 0; step < 80 && pos < C3_SEQ_LEN; ++step) {
        int next = c3_argmax(state.logits, C3_VOCAB_SIZE);
        if (next == C3_EOS_ID) {
            break;
        }
        char piece[64];
        c3_decode_token(&model, next, piece, sizeof(piece));
        strncat(story, piece, sizeof(story) - strlen(story) - 1);
        story_tokens++;
        c3_forward(&model, &state, next, pos++);
    }
    printf("C greedy story: %s\n", story);
    if (strlen(story) < 60 || story_tokens < 12) {
        return fail("generated story too short");
    }

    printf("PASS: tokenizer + quantized greedy match (%d tokens)\n", gen_n);
    printf("params=%d blob=%zu state=%zu kv=%zu\n", model.n_params, blob_n, c3_state_bytes(), c3_kv_bytes());
    free(blob);
    return 0;
}
