#ifndef DAMA_H
#define DAMA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DAMA_MAX_HOPS 64
#define DAMA_HOP_LEN 8

typedef struct {
    uint8_t sq[64];
    int side;
    int chain[16];
    int chain_n;
    int pending[96][16];
    int pending_len[96];
    int pending_n;
    int pending_capture;
} DamaBoard;

void dama_reset(DamaBoard *b);
int dama_legal_hops(DamaBoard *b, char hops[][DAMA_HOP_LEN], int max_hops);
int dama_apply_hop(DamaBoard *b, const char *hop);
int dama_winner(DamaBoard *b);

#ifdef __cplusplus
}
#endif

#endif
