#include "c3_model.h"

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
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_n = (size_t)n;
    return buf;
}

int main(int argc, char **argv) {
    const char *model_path = "artifacts/model.bin";
    const char *user = argc > 1 ? argv[1] : "merhaba";
    float temp = argc > 2 ? strtof(argv[2], NULL) : 0.0f;
    uint32_t seed = argc > 3 ? (uint32_t)strtoul(argv[3], NULL, 10) : 1;

    size_t n = 0;
    uint8_t *blob = read_file(model_path, &n);
    if (!blob) {
        fprintf(stderr, "cannot read %s\n", model_path);
        return 1;
    }
    C3Model model;
    if (c3_model_load(&model, blob, n) != 0) {
        fprintf(stderr, "load failed\n");
        return 1;
    }

    char prompt[256];
    if (strncmp(user, "S:", 2) == 0) {
        snprintf(prompt, sizeof(prompt), "%s", user);
    } else {
        snprintf(prompt, sizeof(prompt), "S: %s\nC:", user);
    }

    C3State state;
    int ids[C3_SEQ_LEN];
    int n_ids = c3_encode(&model, prompt, ids, C3_SEQ_LEN, 1);
    c3_state_reset(&state);
    int pos = 0;
    for (int i = 0; i < n_ids; ++i) {
        c3_forward(&model, &state, ids[i], pos++);
    }
    uint32_t rng = seed ? seed : 1;
    int started = 0;
    for (int step = 0; step < 96 && pos < C3_SEQ_LEN; ++step) {
        int next = (temp <= 1e-5f) ? c3_argmax(state.logits, C3_VOCAB_SIZE)
                                   : c3_sample(state.logits, C3_VOCAB_SIZE, temp, &rng);
        if (next == C3_EOS_ID) {
            break;
        }
        char piece[64];
        int plen = c3_decode_token(&model, next, piece, sizeof(piece));
        if (!started && plen == 1 && piece[0] == ' ') {
            started = 1;
            c3_forward(&model, &state, next, pos++);
            continue;
        }
        started = 1;
        fputs(piece, stdout);
        c3_forward(&model, &state, next, pos++);
    }
    printf("\n");
    free(blob);
    return 0;
}
