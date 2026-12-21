#include "dama.h"

#include <stdio.h>
#include <string.h>

enum { EMPTY = 0, WM = 1, WK = 2, BM = 3, BK = 4, WHITE = 0, BLACK = 1 };

static const int ORTHO[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

static int color_of(int piece) {
    if (piece == WM || piece == WK) return WHITE;
    if (piece == BM || piece == BK) return BLACK;
    return -1;
}

static int is_king(int piece) { return piece == WK || piece == BK; }
static int is_man(int piece) { return piece == WM || piece == BM; }

static int on_board(int file, int rank) {
    return file >= 0 && file < 8 && rank >= 0 && rank < 8;
}

static void sq_name(int sq, char out[3]) {
    out[0] = (char)('a' + (sq & 7));
    out[1] = (char)('1' + (sq >> 3));
    out[2] = 0;
}

static int parse_sq(const char *name) {
    return (name[1] - '1') * 8 + (name[0] - 'a');
}

static void encode_hop(int src, int dst, int capture, char out[DAMA_HOP_LEN]) {
    char a[3], b[3];
    sq_name(src, a);
    sq_name(dst, b);
    snprintf(out, DAMA_HOP_LEN, "%s%c%s", a, capture ? 'x' : '-', b);
}

static int man_dirs(int side, int dirs[3][2]) {
    int forward = side == WHITE ? 1 : -1;
    dirs[0][0] = 0; dirs[0][1] = forward;
    dirs[1][0] = 1; dirs[1][1] = 0;
    dirs[2][0] = -1; dirs[2][1] = 0;
    return 3;
}

static int victim_between(const uint8_t *sq, int a, int b) {
    int af = a & 7, ar = a >> 3, bf = b & 7, br = b >> 3;
    int df = bf == af ? 0 : (bf > af ? 1 : -1);
    int dr = br == ar ? 0 : (br > ar ? 1 : -1);
    int ff = af + df, rr = ar + dr;
    while (ff != bf || rr != br) {
        if (sq[rr * 8 + ff] != EMPTY) return 1;
        ff += df;
        rr += dr;
    }
    return 0;
}

static void add_path(DamaBoard *b, const int *path, int n) {
    if (b->pending_n >= 96 || n > 16) return;
    memcpy(b->pending[b->pending_n], path, (size_t)n * sizeof(int));
    b->pending_len[b->pending_n] = n;
    b->pending_n++;
}

static void walk_capture(DamaBoard *board, uint8_t *cells, int *path, int n, int last_df, int last_dr, int has_last, int king, int piece) {
    int sq = path[n - 1];
    int file = sq & 7, rank = sq >> 3;
    int extended = 0;
    int dirs[4][2];
    int nd;
    if (king) {
        memcpy(dirs, ORTHO, sizeof(dirs));
        nd = 4;
    } else {
        nd = man_dirs(color_of(piece), dirs);
    }
    for (int d = 0; d < nd; d++) {
        int df = dirs[d][0], dr = dirs[d][1];
        if (has_last && df == -last_df && dr == -last_dr) continue;
        if (king) {
            int ff = file + df, rr = rank + dr;
            int seen = -1;
            while (on_board(ff, rr)) {
                int target = rr * 8 + ff;
                int occ = cells[target];
                if (occ == EMPTY) {
                    if (seen >= 0) {
                        uint8_t next[64];
                        memcpy(next, cells, 64);
                        next[seen] = EMPTY;
                        next[sq] = EMPTY;
                        next[target] = (uint8_t)piece;
                        int npath[16];
                        memcpy(npath, path, (size_t)n * sizeof(int));
                        npath[n] = target;
                        walk_capture(board, next, npath, n + 1, df, dr, 1, 1, piece);
                        extended = 1;
                    }
                    ff += df;
                    rr += dr;
                    continue;
                }
                if (color_of(occ) == board->side || seen >= 0) break;
                seen = target;
                ff += df;
                rr += dr;
            }
        } else {
            int mid_f = file + df, mid_r = rank + dr;
            int land_f = file + 2 * df, land_r = rank + 2 * dr;
            if (!on_board(land_f, land_r)) continue;
            int mid = mid_r * 8 + mid_f;
            int land = land_r * 8 + land_f;
            if (cells[land] != EMPTY) continue;
            int victim = cells[mid];
            if (victim == EMPTY || color_of(victim) == board->side) continue;
            uint8_t next[64];
            memcpy(next, cells, 64);
            next[mid] = EMPTY;
            next[sq] = EMPTY;
            next[land] = (uint8_t)piece;
            int npath[16];
            memcpy(npath, path, (size_t)n * sizeof(int));
            npath[n] = land;
            walk_capture(board, next, npath, n + 1, df, dr, 1, 0, piece);
            extended = 1;
        }
    }
    if (!extended && n > 1) add_path(board, path, n);
}

static void quiet_from(DamaBoard *b, int sq) {
    int piece = b->sq[sq];
    if (piece == EMPTY || color_of(piece) != b->side) return;
    int file = sq & 7, rank = sq >> 3;
    if (is_man(piece)) {
        int dirs[3][2];
        int nd = man_dirs(b->side, dirs);
        for (int d = 0; d < nd; d++) {
            int ff = file + dirs[d][0], rr = rank + dirs[d][1];
            if (on_board(ff, rr) && b->sq[rr * 8 + ff] == EMPTY) {
                int path[2] = {sq, rr * 8 + ff};
                add_path(b, path, 2);
            }
        }
        return;
    }
    for (int d = 0; d < 4; d++) {
        int ff = file + ORTHO[d][0], rr = rank + ORTHO[d][1];
        while (on_board(ff, rr) && b->sq[rr * 8 + ff] == EMPTY) {
            int path[2] = {sq, rr * 8 + ff};
            add_path(b, path, 2);
            ff += ORTHO[d][0];
            rr += ORTHO[d][1];
        }
    }
}

static void rebuild_pending(DamaBoard *b) {
    if (b->chain_n) return;
    b->pending_n = 0;
    int captures = 0;
    for (int sq = 0; sq < 64; sq++) {
        int piece = b->sq[sq];
        if (piece == EMPTY || color_of(piece) != b->side) continue;
        int path[1] = {sq};
        uint8_t cells[64];
        memcpy(cells, b->sq, 64);
        int before = b->pending_n;
        walk_capture(b, cells, path, 1, 0, 0, 0, is_king(piece), piece);
        if (b->pending_n > before) captures = 1;
    }
    if (captures) {
        int best = 0;
        for (int i = 0; i < b->pending_n; i++) {
            if (b->pending_len[i] > best) best = b->pending_len[i];
        }
        int w = 0;
        for (int i = 0; i < b->pending_n; i++) {
            if (b->pending_len[i] == best) {
                if (w != i) {
                    memcpy(b->pending[w], b->pending[i], sizeof(b->pending[i]));
                    b->pending_len[w] = b->pending_len[i];
                }
                w++;
            }
        }
        b->pending_n = w;
        b->pending_capture = 1;
        return;
    }
    b->pending_n = 0;
    for (int sq = 0; sq < 64; sq++) quiet_from(b, sq);
    b->pending_capture = 0;
}

void dama_reset(DamaBoard *b) {
    memset(b, 0, sizeof(*b));
    for (int file = 0; file < 8; file++) {
        b->sq[1 * 8 + file] = WM;
        b->sq[2 * 8 + file] = WM;
        b->sq[5 * 8 + file] = BM;
        b->sq[6 * 8 + file] = BM;
    }
    b->side = WHITE;
}

int dama_legal_hops(DamaBoard *b, char hops[][DAMA_HOP_LEN], int max_hops) {
    rebuild_pending(b);
    int n = 0;
    for (int i = 0; i < b->pending_n; i++) {
        char hop[DAMA_HOP_LEN];
        if (b->chain_n) {
            int len = b->pending_len[i];
            if (len <= b->chain_n) continue;
            int same = 1;
            for (int k = 0; k < b->chain_n; k++) {
                if (b->pending[i][k] != b->chain[k]) same = 0;
            }
            if (!same) continue;
            encode_hop(b->pending[i][b->chain_n - 1], b->pending[i][b->chain_n], 1, hop);
        } else {
            encode_hop(b->pending[i][0], b->pending[i][1], b->pending_capture, hop);
        }
        int seen = 0;
        for (int k = 0; k < n; k++) {
            if (strcmp(hops[k], hop) == 0) seen = 1;
        }
        if (!seen && n < max_hops) {
            memcpy(hops[n], hop, DAMA_HOP_LEN);
            n++;
        }
    }
    return n;
}

int dama_apply_hop(DamaBoard *b, const char *hop) {
    char legal[DAMA_MAX_HOPS][DAMA_HOP_LEN];
    int n = dama_legal_hops(b, legal, DAMA_MAX_HOPS);
    int ok = 0;
    for (int i = 0; i < n; i++) {
        if (strcmp(legal[i], hop) == 0) ok = 1;
    }
    if (!ok) return 0;
    int capture = strchr(hop, 'x') != NULL;
    int src = parse_sq(hop);
    int dst = parse_sq(hop + 3);
    if (!b->chain_n) {
        b->chain[0] = src;
        b->chain_n = 1;
    }
    int piece = b->sq[src];
    b->sq[src] = EMPTY;
    if (capture) {
        int af = src & 7, ar = src >> 3, bf = dst & 7, br = dst >> 3;
        int df = bf == af ? 0 : (bf > af ? 1 : -1);
        int dr = br == ar ? 0 : (br > ar ? 1 : -1);
        int ff = af + df, rr = ar + dr;
        while (ff != bf || rr != br) {
            int victim = rr * 8 + ff;
            if (b->sq[victim] != EMPTY && color_of(b->sq[victim]) != b->side) b->sq[victim] = EMPTY;
            ff += df;
            rr += dr;
        }
    }
    b->sq[dst] = (uint8_t)piece;
    b->chain[b->chain_n++] = dst;
    int w = 0;
    for (int i = 0; i < b->pending_n; i++) {
        if (b->pending_len[i] < b->chain_n) continue;
        int same = 1;
        for (int k = 0; k < b->chain_n; k++) {
            if (b->pending[i][k] != b->chain[k]) same = 0;
        }
        if (!same) continue;
        if (w != i) {
            memcpy(b->pending[w], b->pending[i], sizeof(b->pending[i]));
            b->pending_len[w] = b->pending_len[i];
        }
        w++;
    }
    b->pending_n = w;
    int continues = 0;
    for (int i = 0; i < b->pending_n; i++) {
        if (b->pending_len[i] > b->chain_n) continues = 1;
    }
    if (continues) return 1;
    int rank = dst >> 3;
    if (piece == WM && rank == 7) piece = WK;
    else if (piece == BM && rank == 0) piece = BK;
    b->sq[dst] = (uint8_t)piece;
    b->chain_n = 0;
    b->pending_n = 0;
    b->pending_capture = 0;
    b->side ^= 1;
    return 1;
}

int dama_winner(DamaBoard *b) {
    char hops[DAMA_MAX_HOPS][DAMA_HOP_LEN];
    if (b->chain_n || dama_legal_hops(b, hops, DAMA_MAX_HOPS) > 0) return -1;
    return b->side ^ 1;
}
