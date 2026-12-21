#include "chess.h"
#include "vocab.h"

#include <stdio.h>
#include <string.h>

static int fail = 0;

static void expect(int cond, const char *msg) {
    if (!cond) {
        printf("FAIL %s\n", msg);
        fail++;
    }
}

int main(void) {
    ChessBoard b;
    chess_reset(&b);
    char moves[C3_MAX_MOVES][6];
    int n = chess_gen_legal(&b, moves, C3_MAX_MOVES);
    expect(n == 20, "startpos 20 moves");
    expect(chess_is_legal_uci(&b, "e2e4"), "e2e4 legal");
    expect(!chess_is_legal_uci(&b, "e2e5"), "e2e5 illegal");
    expect(chess_make_uci(&b, "e2e4"), "make e2e4");
    expect(chess_make_uci(&b, "e7e5"), "make e7e5");
    expect(chess_make_uci(&b, "g1f3"), "make g1f3");
    expect(chess_token_from_uci("e2e4") >= 4, "token e2e4");

    /* Fool's mate */
    chess_reset(&b);
    expect(chess_make_uci(&b, "f2f3"), "f3");
    expect(chess_make_uci(&b, "e7e5"), "e5");
    expect(chess_make_uci(&b, "g2g4"), "g4");
    expect(chess_make_uci(&b, "d8h4"), "Qh4");
    expect(chess_game_over(&b), "fool mate game over");
    expect(chess_in_check(&b, 0), "white in check");

    /* Castling rights */
    chess_reset(&b);
    const char *seq[] = {"e2e4","e7e5","g1f3","b8c6","f1c4","f8c5","e1g1"};
    for (int i = 0; i < 7; i++) expect(chess_make_uci(&b, seq[i]), seq[i]);

    /* Promotion */
    chess_reset(&b);
    /* Not a full promo setup; just vocab presence */
    expect(chess_token_from_uci("e7e8q") >= 4, "promo token");

    if (fail) {
        printf("%d failures\n", fail);
        return 1;
    }
    printf("chess tests ok, vocab=%d start_moves=%d\n", C3_VOCAB_SIZE, n);
    return 0;
}
