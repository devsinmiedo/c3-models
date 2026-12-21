#ifndef C3_CHESS_H
#define C3_CHESS_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define C3_MAX_MOVES 256

typedef struct {
    uint8_t sq[64];
    uint8_t side;       /* 0 white, 1 black */
    uint8_t castle;     /* bit0 WK, bit1 WQ, bit2 BK, bit3 BQ */
    int8_t ep;          /* 0-63 or -1 */
    uint8_t halfmove;
    uint16_t fullmove;
    uint16_t ply;
} ChessBoard;

void chess_reset(ChessBoard *b);
bool chess_in_check(const ChessBoard *b, int side);
int chess_gen_legal(const ChessBoard *b, char out[][6], int max_out);
bool chess_is_legal_uci(const ChessBoard *b, const char *uci);
bool chess_make_uci(ChessBoard *b, const char *uci);
int chess_token_from_uci(const char *uci);
const char *chess_uci_from_token(int tok);
bool chess_game_over(const ChessBoard *b);
int chess_side(const ChessBoard *b);

#ifdef __cplusplus
}
#endif

#endif
