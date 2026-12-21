/* Host evaluator sharing the exact ESP32 inference + movegen sources. */
#include "c3_chess_model.h"
#include "chess.h"
#include "vocab.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint8_t *read_file(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *n = (size_t)sz;
    return buf;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void fill_mask(const ChessBoard *b, uint8_t *mask) {
    memset(mask, 0, C3_VOCAB_SIZE);
    char moves[C3_MAX_MOVES][6];
    int n = chess_gen_legal(b, moves, C3_MAX_MOVES);
    for (int i = 0; i < n; i++) {
        int tok = chess_token_from_uci(moves[i]);
        if (tok >= 0 && tok < C3_VOCAB_SIZE) mask[tok] = 1;
    }
}

static int play_ai(C3Model *m, ChessBoard *b, int masked, float temp, uint32_t *rng,
                   char *out_move, int *raw_legal, double *ms) {
    uint8_t legal[C3_VOCAB_SIZE];
    fill_mask(b, legal);
    int raw_top1 = 0;
    C3TopMove top5[5];
    double t0 = now_ms();
    /* logits already correspond to current position (after last feed) */
    int pick = c3_pick_move(m, masked ? legal : NULL, temp, rng, &raw_top1, top5);
    *ms = now_ms() - t0;
    const char *raw = chess_uci_from_token(raw_top1);
    *raw_legal = chess_is_legal_uci(b, raw);
    const char *mv = chess_uci_from_token(pick);
    if (!chess_is_legal_uci(b, mv)) {
        /* pure illegal: still report raw, do not invent a move */
        strncpy(out_move, raw, 7);
        out_move[7] = 0;
        return 0;
    }
    strncpy(out_move, mv, 7);
    out_move[7] = 0;
    chess_make_uci(b, mv);
    c3_model_feed(m, pick);
    return 1;
}

static void start_game(C3Model *m, ChessBoard *b) {
    chess_reset(b);
    c3_model_reset(m);
    c3_model_feed(m, C3_BOS);
}

static int feed_uci(C3Model *m, ChessBoard *b, const char *uci) {
    if (!chess_make_uci(b, uci)) return 0;
    c3_model_feed(m, chess_token_from_uci(uci));
    return 1;
}

static void probe_opening(C3Model *m, const char *name, const char **prefix, int npref) {
    ChessBoard b;
    start_game(m, &b);
    for (int i = 0; i < npref; i++) {
        if (!feed_uci(m, &b, prefix[i])) {
            printf("  {\"opening\":\"%s\",\"error\":\"bad prefix %s\"}\n", name, prefix[i]);
            return;
        }
    }
    int raw = 0;
    C3TopMove top5[5];
    uint32_t rng = 1;
    c3_pick_move(m, NULL, 0.0f, &rng, &raw, top5);
    const char *r = chess_uci_from_token(raw);
    printf("  {\"opening\":\"%s\",\"raw_top1\":\"%s\",\"raw_legal\":%s,\"top5\":[",
           name, r, chess_is_legal_uci(&b, r) ? "true" : "false");
    for (int i = 0; i < 5; i++) {
        printf("%s{\"move\":\"%s\",\"prob\":%.4f}", i ? "," : "", top5[i].move, top5[i].prob);
    }
    printf("]}\n");
}

int main(int argc, char **argv) {
    const char *wpath = argc > 1 ? argv[1] : "model/weights.bin";
    size_t nbytes = 0;
    uint8_t *blob = read_file(wpath, &nbytes);
    if (!blob) {
        fprintf(stderr, "failed to read %s\n", wpath);
        return 1;
    }
    C3Model *m = c3_model_create();
    int rc = c3_model_load(m, blob, nbytes);
    if (rc != 0) {
        fprintf(stderr, "model load failed %d\n", rc);
        return 1;
    }
    const C3Config *cfg = c3_model_config(m);
    printf("{\"event\":\"loaded\",\"params\":%d,\"flash_bytes\":%d,\"quant\":\"Q8_0\",\"layers\":%d,\"d_model\":%d,\"vocab\":%d}\n",
           cfg->params, cfg->flash_bytes, cfg->n_layers, cfg->d_model, cfg->vocab_size);

    /* Timing: one game of greedy self-play, measure feed+pick */
    {
        ChessBoard b;
        start_game(m, &b);
        uint32_t rng = 123;
        double sum_feed = 0, sum_pick = 0;
        int n = 0;
        for (int ply = 0; ply < 40 && !chess_game_over(&b); ply++) {
            char mv[8];
            int raw_legal = 0;
            double pick_ms = 0;
            double t0 = now_ms();
            int ok = play_ai(m, &b, 1, 0.0f, &rng, mv, &raw_legal, &pick_ms);
            double dt = now_ms() - t0;
            sum_feed += dt;
            sum_pick += pick_ms;
            n++;
            if (!ok) break;
        }
        printf("{\"event\":\"timing\",\"moves\":%d,\"ms_per_move\":%.3f,\"pick_ms\":%.3f}\n",
               n, n ? sum_feed / n : 0.0, n ? sum_pick / n : 0.0);
    }

    /* Raw legal-move rate over 24 self-play / probe games, NO mask. */
    int games = 24;
    int raw_total = 0, raw_ok = 0;
    int finished = 0;
    uint32_t rng = 42;
    for (int g = 0; g < games; g++) {
        ChessBoard b;
        start_game(m, &b);
        int illegal_stop = 0;
        for (int ply = 0; ply < 80 && !chess_game_over(&b); ply++) {
            int raw = 0;
            C3TopMove top5[5];
            c3_pick_move(m, NULL, 0.0f, &rng, &raw, top5);
            const char *uci = chess_uci_from_token(raw);
            raw_total++;
            int legal = chess_is_legal_uci(&b, uci);
            if (legal) raw_ok++;
            /* Continue the game with masked pick so we still traverse real positions,
               but the reported metric is strictly raw unmasked top-1. */
            uint8_t mask[C3_VOCAB_SIZE];
            fill_mask(&b, mask);
            int pick = c3_pick_move(m, mask, (g % 3 == 0) ? 0.0f : 0.3f, &rng, &raw, top5);
            const char *mv = chess_uci_from_token(pick);
            if (!chess_make_uci(&b, mv)) { illegal_stop = 1; break; }
            c3_model_feed(m, pick);
        }
        if (!illegal_stop) finished++;
    }
    printf("{\"event\":\"raw_legal\",\"games\":%d,\"finished\":%d,\"raw_moves\":%d,\"raw_legal\":%d,\"raw_legal_pct\":%.2f}\n",
           games, finished, raw_total, raw_ok, raw_total ? 100.0 * raw_ok / raw_total : 0.0);

    printf("{\"event\":\"openings\"}\n");
    {
        const char *ital[] = {"e2e4", "e7e5", "g1f3", "b8c6"};
        probe_opening(m, "Italian", ital, 4);
        const char *sic[] = {"e2e4"};
        probe_opening(m, "Sicilian-root", sic, 1);
        const char *qg[] = {"d2d4", "d7d5"};
        probe_opening(m, "QueensGambit-root", qg, 2);
        const char *ruy[] = {"e2e4", "e7e5", "g1f3", "b8c6", "f1b5"};
        probe_opening(m, "RuyLopez", ruy, 5);
        const char *fr[] = {"e2e4", "e7e6"};
        probe_opening(m, "French", fr, 2);
        const char *ck[] = {"e2e4", "c7c6"};
        probe_opening(m, "CaroKann", ck, 2);
        const char *start[] = {NULL};
        (void)start;
        probe_opening(m, "Start", NULL, 0);
    }

    /* Tactical sanity: hanging queen on d5, white to move after 1.e4 d5 2.exd5 Qxd5 3.Nc3 */
    {
        ChessBoard b;
        start_game(m, &b);
        const char *seq[] = {"e2e4", "d7d5", "e4d5", "d8d5", "b1c3"};
        for (int i = 0; i < 5; i++) feed_uci(m, &b, seq[i]);
        int raw = 0;
        C3TopMove top5[5];
        uint32_t r = 1;
        c3_pick_move(m, NULL, 0.f, &r, &raw, top5);
        printf("{\"event\":\"tactic_hanging_queen\",\"raw_top1\":\"%s\",\"top5\":[", chess_uci_from_token(raw));
        for (int i = 0; i < 5; i++) printf("%s{\"move\":\"%s\",\"prob\":%.4f}", i ? "," : "", top5[i].move, top5[i].prob);
        printf("]}\n");
    }

    /* Castling opportunity: Italian-like position after 1.e4 e5 2.Nf3 Nc6 3.Bc4 Bc5 4.d3 Nf6 */
    {
        ChessBoard b;
        start_game(m, &b);
        const char *seq[] = {"e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "d2d3", "g8f6"};
        for (int i = 0; i < 8; i++) feed_uci(m, &b, seq[i]);
        int raw = 0;
        C3TopMove top5[5];
        uint32_t r = 1;
        c3_pick_move(m, NULL, 0.f, &r, &raw, top5);
        printf("{\"event\":\"castle_probe\",\"raw_top1\":\"%s\",\"e1g1_legal\":%s,\"top5\":[",
               chess_uci_from_token(raw), chess_is_legal_uci(&b, "e1g1") ? "true" : "false");
        for (int i = 0; i < 5; i++) printf("%s{\"move\":\"%s\",\"prob\":%.4f}", i ? "," : "", top5[i].move, top5[i].prob);
        printf("]}\n");
    }

    /* Optional validation token file: int32 n_games, then for each game int32 len + uint16 tokens */
    if (argc > 2) {
        FILE *f = fopen(argv[2], "rb");
        if (f) {
            int n_games = 0;
            fread(&n_games, 4, 1, f);
            long long ntok = 0, top1 = 0, top5h = 0;
            double nll = 0;
            int max_games = n_games < 400 ? n_games : 400;
            for (int g = 0; g < max_games; g++) {
                int len = 0;
                if (fread(&len, 4, 1, f) != 1) break;
                uint16_t tok[128];
                fread(tok, 2, (size_t)len, f);
                c3_model_reset(m);
                for (int t = 0; t < len - 1; t++) {
                    c3_model_feed(m, tok[t]);
                    int target = tok[t + 1];
                    const float *logits = c3_model_logits(m);
                    /* softmax nll over full vocab */
                    float mx = logits[0];
                    for (int i = 1; i < cfg->vocab_size; i++) if (logits[i] > mx) mx = logits[i];
                    double sum = 0;
                    for (int i = 0; i < cfg->vocab_size; i++) sum += exp((double)(logits[i] - mx));
                    double p = exp((double)(logits[target] - mx)) / sum;
                    if (p < 1e-12) p = 1e-12;
                    nll -= log(p);
                    int best = 0;
                    for (int i = 1; i < cfg->vocab_size; i++) if (logits[i] > logits[best]) best = i;
                    if (best == target) top1++;
                    /* top5 */
                    int idx[5] = {-1, -1, -1, -1, -1};
                    for (int k = 0; k < 5; k++) {
                        int bi = 0;
                        float bv = -1e30f;
                        for (int i = 0; i < cfg->vocab_size; i++) {
                            int skip = 0;
                            for (int u = 0; u < k; u++) if (idx[u] == i) skip = 1;
                            if (!skip && logits[i] > bv) { bv = logits[i]; bi = i; }
                        }
                        idx[k] = bi;
                    }
                    for (int k = 0; k < 5; k++) if (idx[k] == target) top5h++;
                    ntok++;
                }
            }
            fclose(f);
            printf("{\"event\":\"val_c\",\"games\":%d,\"tokens\":%lld,\"loss\":%.4f,\"top1\":%.4f,\"top5\":%.4f}\n",
                   max_games, ntok, ntok ? nll / ntok : 0.0,
                   ntok ? (double)top1 / ntok : 0.0, ntok ? (double)top5h / ntok : 0.0);
        }
    }

    c3_model_destroy(m);
    free(blob);
    return 0;
}
