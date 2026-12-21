#include "chess.h"
#include "vocab.h"

#include <stdio.h>
#include <string.h>

enum {
    EMPTY = 0,
    WP = 1, WN, WB, WR, WQ, WK,
    BP = 9, BN, BB, BR, BQ, BK
};

static int file_of(int sq) { return sq & 7; }
static int rank_of(int sq) { return sq >> 3; }
static int sq_of(int f, int r) { return (r << 3) | f; }
static int is_white(int p) { return p >= WP && p <= WK; }
static int is_black(int p) { return p >= BP && p <= BK; }
static int color_of(int p) {
    if (is_white(p)) return 0;
    if (is_black(p)) return 1;
    return -1;
}
static int type_of(int p) {
    if (p == EMPTY) return 0;
    return is_white(p) ? p : (p - 8);
}

static const int KN_D[8] = { 17, 15, 10, 6, -17, -15, -10, -6 };
static const int KG_D[8] = { 1, -1, 8, -8, 9, 7, -9, -7 };
static const int BI_D[4] = { 9, 7, -9, -7 };
static const int RK_D[4] = { 1, -1, 8, -8 };

void chess_reset(ChessBoard *b) {
    static const uint8_t start[64] = {
        WR, WN, WB, WQ, WK, WB, WN, WR,
        WP, WP, WP, WP, WP, WP, WP, WP,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        BP, BP, BP, BP, BP, BP, BP, BP,
        BR, BN, BB, BQ, BK, BB, BN, BR
    };
    memcpy(b->sq, start, 64);
    b->side = 0;
    b->castle = 0x0F;
    b->ep = -1;
    b->halfmove = 0;
    b->fullmove = 1;
    b->ply = 0;
}

static int find_king(const ChessBoard *b, int side) {
    int k = side ? BK : WK;
    for (int i = 0; i < 64; i++) if (b->sq[i] == k) return i;
    return -1;
}

static int attacked_by(const ChessBoard *b, int sq, int by_side) {
    int f = file_of(sq), r = rank_of(sq);

    /* Pawns */
    if (by_side == 0) {
        if (r > 0) {
            if (f > 0 && b->sq[sq - 9] == WP) return 1;
            if (f < 7 && b->sq[sq - 7] == WP) return 1;
        }
    } else {
        if (r < 7) {
            if (f > 0 && b->sq[sq + 7] == BP) return 1;
            if (f < 7 && b->sq[sq + 9] == BP) return 1;
        }
    }

    /* Knights */
    int n = by_side ? BN : WN;
    for (int i = 0; i < 8; i++) {
        int t = sq + KN_D[i];
        if (t < 0 || t > 63) continue;
        int df = file_of(t) - f;
        if (df < -2 || df > 2) continue;
        if (b->sq[t] == n) return 1;
    }

    /* King */
    int k = by_side ? BK : WK;
    for (int i = 0; i < 8; i++) {
        int t = sq + KG_D[i];
        if (t < 0 || t > 63) continue;
        int df = file_of(t) - f;
        if (df < -1 || df > 1) continue;
        if (b->sq[t] == k) return 1;
    }

    /* Bishops / queens */
    int bishop = by_side ? BB : WB;
    int queen = by_side ? BQ : WQ;
    for (int i = 0; i < 4; i++) {
        int t = sq;
        int df = (BI_D[i] == 9 || BI_D[i] == -7) ? 1 : -1;
        for (;;) {
            int nf = file_of(t) + df;
            t += BI_D[i];
            if (t < 0 || t > 63 || nf < 0 || nf > 7) break;
            int p = b->sq[t];
            if (p) {
                if (p == bishop || p == queen) return 1;
                break;
            }
        }
    }

    /* Rooks / queens */
    int rook = by_side ? BR : WR;
    for (int i = 0; i < 4; i++) {
        int t = sq;
        int step = RK_D[i];
        for (;;) {
            int pf = file_of(t);
            t += step;
            if (t < 0 || t > 63) break;
            if ((step == 1 || step == -1) && file_of(t) != pf + step) break;
            int p = b->sq[t];
            if (p) {
                if (p == rook || p == queen) return 1;
                break;
            }
        }
    }
    return 0;
}

bool chess_in_check(const ChessBoard *b, int side) {
    int k = find_king(b, side);
    if (k < 0) return true;
    return attacked_by(b, k, side ^ 1);
}

static void sq_to_uci(int sq, char *o) {
    o[0] = (char)('a' + file_of(sq));
    o[1] = (char)('1' + rank_of(sq));
}

static int uci_to_sq(char f, char r) {
    if (f < 'a' || f > 'h' || r < '1' || r > '8') return -1;
    return sq_of(f - 'a', r - '1');
}

static void add_move(char out[][6], int *n, int max_out, int from, int to, char promo) {
    if (*n >= max_out) return;
    sq_to_uci(from, out[*n]);
    sq_to_uci(to, out[*n] + 2);
    if (promo) {
        out[*n][4] = promo;
        out[*n][5] = 0;
    } else {
        out[*n][4] = 0;
    }
    (*n)++;
}

static void gen_pseudo(const ChessBoard *b, char out[][6], int *n, int max_out) {
    int us = b->side;
    int them = us ^ 1;
    for (int from = 0; from < 64; from++) {
        int p = b->sq[from];
        if (!p || color_of(p) != us) continue;
        int t = type_of(p);
        int f = file_of(from), r = rank_of(from);

        if (t == WP || t == BP) {
            int dir = us ? -8 : 8;
            int start_rank = us ? 6 : 1;
            int promo_rank = us ? 0 : 7;
            int to = from + dir;
            if (to >= 0 && to < 64 && b->sq[to] == EMPTY) {
                if (rank_of(to) == promo_rank) {
                    add_move(out, n, max_out, from, to, 'q');
                    add_move(out, n, max_out, from, to, 'r');
                    add_move(out, n, max_out, from, to, 'b');
                    add_move(out, n, max_out, from, to, 'n');
                } else {
                    add_move(out, n, max_out, from, to, 0);
                    if (r == start_rank) {
                        int to2 = from + 2 * dir;
                        if (b->sq[to2] == EMPTY) add_move(out, n, max_out, from, to2, 0);
                    }
                }
            }
            for (int df = -1; df <= 1; df += 2) {
                int ff = f + df;
                if (ff < 0 || ff > 7) continue;
                to = from + dir + df;
                if (to < 0 || to > 63) continue;
                int cap = b->sq[to];
                int is_ep = (b->ep == to);
                if ((cap && color_of(cap) == them) || is_ep) {
                    if (rank_of(to) == promo_rank) {
                        add_move(out, n, max_out, from, to, 'q');
                        add_move(out, n, max_out, from, to, 'r');
                        add_move(out, n, max_out, from, to, 'b');
                        add_move(out, n, max_out, from, to, 'n');
                    } else {
                        add_move(out, n, max_out, from, to, 0);
                    }
                }
            }
            continue;
        }

        if (t == WN) {
            for (int i = 0; i < 8; i++) {
                int to = from + KN_D[i];
                if (to < 0 || to > 63) continue;
                int df = file_of(to) - f;
                if (df < -2 || df > 2) continue;
                int cap = b->sq[to];
                if (!cap || color_of(cap) == them) add_move(out, n, max_out, from, to, 0);
            }
            continue;
        }

        if (t == WK) {
            for (int i = 0; i < 8; i++) {
                int to = from + KG_D[i];
                if (to < 0 || to > 63) continue;
                int df = file_of(to) - f;
                if (df < -1 || df > 1) continue;
                int cap = b->sq[to];
                if (!cap || color_of(cap) == them) add_move(out, n, max_out, from, to, 0);
            }
            /* Castling */
            if (!chess_in_check(b, us)) {
                if (us == 0 && from == 4) {
                    if ((b->castle & 1) && b->sq[5] == EMPTY && b->sq[6] == EMPTY &&
                        !attacked_by(b, 5, 1) && !attacked_by(b, 6, 1) && b->sq[7] == WR)
                        add_move(out, n, max_out, 4, 6, 0);
                    if ((b->castle & 2) && b->sq[3] == EMPTY && b->sq[2] == EMPTY && b->sq[1] == EMPTY &&
                        !attacked_by(b, 3, 1) && !attacked_by(b, 2, 1) && b->sq[0] == WR)
                        add_move(out, n, max_out, 4, 2, 0);
                }
                if (us == 1 && from == 60) {
                    if ((b->castle & 4) && b->sq[61] == EMPTY && b->sq[62] == EMPTY &&
                        !attacked_by(b, 61, 0) && !attacked_by(b, 62, 0) && b->sq[63] == BR)
                        add_move(out, n, max_out, 60, 62, 0);
                    if ((b->castle & 8) && b->sq[59] == EMPTY && b->sq[58] == EMPTY && b->sq[57] == EMPTY &&
                        !attacked_by(b, 59, 0) && !attacked_by(b, 58, 0) && b->sq[56] == BR)
                        add_move(out, n, max_out, 60, 58, 0);
                }
            }
            continue;
        }

        const int *dirs = NULL;
        int nd = 0;
        if (t == WB) { dirs = BI_D; nd = 4; }
        else if (t == WR) { dirs = RK_D; nd = 4; }
        else if (t == WQ) { dirs = KG_D; nd = 8; }
        if (!dirs) continue;
        for (int i = 0; i < nd; i++) {
            int to = from;
            int step = dirs[i];
            for (;;) {
                int pf = file_of(to);
                int pr = rank_of(to);
                to += step;
                if (to < 0 || to > 63) break;
                int df = file_of(to) - pf;
                int dr = rank_of(to) - pr;
                if (df < -1 || df > 1 || dr < -1 || dr > 1) break;
                int cap = b->sq[to];
                if (!cap) {
                    add_move(out, n, max_out, from, to, 0);
                } else {
                    if (color_of(cap) == them) add_move(out, n, max_out, from, to, 0);
                    break;
                }
            }
        }
    }
}

static void apply_move_raw(ChessBoard *b, int from, int to, char promo) {
    int p = b->sq[from];
    int cap = b->sq[to];
    int us = b->side;
    b->ep = -1;
    b->halfmove++;
    if (type_of(p) == WP || cap) b->halfmove = 0;

    /* En passant capture */
    if ((type_of(p) == WP) && cap == EMPTY && file_of(from) != file_of(to)) {
        int cap_sq = us ? to + 8 : to - 8;
        b->sq[cap_sq] = EMPTY;
        b->halfmove = 0;
    }

    b->sq[to] = p;
    b->sq[from] = EMPTY;

    /* Double pawn push sets ep */
    if (type_of(p) == WP && (to - from == 16 || from - to == 16)) {
        b->ep = (int8_t)((from + to) / 2);
    }

    /* Promotion */
    if (promo) {
        int base = us ? BP : WP;
        int pt = WP;
        if (promo == 'n') pt = WN;
        else if (promo == 'b') pt = WB;
        else if (promo == 'r') pt = WR;
        else pt = WQ;
        b->sq[to] = (uint8_t)(us ? (pt + 8) : pt);
        (void)base;
    }

    /* Castling rook move */
    if (type_of(p) == WK) {
        if (from == 4 && to == 6) { b->sq[5] = WR; b->sq[7] = EMPTY; }
        if (from == 4 && to == 2) { b->sq[3] = WR; b->sq[0] = EMPTY; }
        if (from == 60 && to == 62) { b->sq[61] = BR; b->sq[63] = EMPTY; }
        if (from == 60 && to == 58) { b->sq[59] = BR; b->sq[56] = EMPTY; }
        if (us == 0) b->castle &= (uint8_t)~0x03;
        else b->castle &= (uint8_t)~0x0C;
    }
    if (from == 0 || to == 0) b->castle &= (uint8_t)~0x02;
    if (from == 7 || to == 7) b->castle &= (uint8_t)~0x01;
    if (from == 56 || to == 56) b->castle &= (uint8_t)~0x08;
    if (from == 63 || to == 63) b->castle &= (uint8_t)~0x04;

    if (us == 1) b->fullmove++;
    b->side ^= 1;
    b->ply++;
}

static int parse_uci(const char *uci, int *from, int *to, char *promo) {
    *from = -1;
    *to = -1;
    *promo = 0;
    if (!uci || !uci[0] || !uci[1] || !uci[2] || !uci[3]) return 0;
    *from = uci_to_sq(uci[0], uci[1]);
    *to = uci_to_sq(uci[2], uci[3]);
    *promo = uci[4] ? uci[4] : 0;
    return *from >= 0 && *to >= 0;
}

int chess_gen_legal(const ChessBoard *b, char out[][6], int max_out) {
    char pseudo[C3_MAX_MOVES][6];
    int np = 0;
    gen_pseudo(b, pseudo, &np, C3_MAX_MOVES);
    int n = 0;
    for (int i = 0; i < np; i++) {
        ChessBoard tmp = *b;
        int from, to;
        char promo;
        parse_uci(pseudo[i], &from, &to, &promo);
        apply_move_raw(&tmp, from, to, promo);
        if (!chess_in_check(&tmp, b->side)) {
            if (n < max_out) {
                memcpy(out[n], pseudo[i], 6);
                n++;
            }
        }
    }
    return n;
}

bool chess_is_legal_uci(const ChessBoard *b, const char *uci) {
    char moves[C3_MAX_MOVES][6];
    int n = chess_gen_legal(b, moves, C3_MAX_MOVES);
    for (int i = 0; i < n; i++) {
        if (strcmp(moves[i], uci) == 0) return true;
    }
    return false;
}

bool chess_make_uci(ChessBoard *b, const char *uci) {
    if (!chess_is_legal_uci(b, uci)) return false;
    int from, to;
    char promo;
    parse_uci(uci, &from, &to, &promo);
    apply_move_raw(b, from, to, promo);
    return true;
}

bool chess_game_over(const ChessBoard *b) {
    char moves[C3_MAX_MOVES][6];
    return chess_gen_legal(b, moves, C3_MAX_MOVES) == 0;
}

int chess_side(const ChessBoard *b) { return b->side; }

int chess_token_from_uci(const char *uci) {
    if (!uci) return C3_UNK;
    for (int i = C3_MOVE_BEGIN; i < C3_VOCAB_SIZE; i++) {
        if (strcmp(C3_ITOS[i], uci) == 0) return i;
    }
    return C3_UNK;
}

const char *chess_uci_from_token(int tok) {
    if (tok >= 0 && tok < C3_VOCAB_SIZE) return C3_ITOS[tok];
    return "<UNK>";
}
