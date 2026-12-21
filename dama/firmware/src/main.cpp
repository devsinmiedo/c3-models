#include <Arduino.h>
#include <stdio.h>
#include <string.h>

#include "c3_model.h"
#include "dama.h"
#include "vocab.h"

SET_LOOP_TASK_STACK_SIZE(24 * 1024);

extern "C" {
extern const uint8_t c3_weights[];
extern const unsigned int c3_weights_len;
}

static C3Model *g_model = nullptr;
static DamaBoard g_board;
static int g_hist[176];
static int g_ply = 0;
static char g_line[64];
static int g_line_n = 0;

static int token_of(const char *hop) {
    for (int i = C3_MOVE_BEGIN; i < C3_VOCAB_SIZE; i++) {
        if (strcmp(C3_ITOS[i], hop) == 0) return i;
    }
    return C3_UNK;
}

static void fill_mask(uint8_t *mask) {
    memset(mask, 0, C3_VOCAB_SIZE);
    char hops[DAMA_MAX_HOPS][DAMA_HOP_LEN];
    int n = dama_legal_hops(&g_board, hops, DAMA_MAX_HOPS);
    for (int i = 0; i < n; i++) {
        int tok = token_of(hops[i]);
        if (tok >= 0 && tok < C3_VOCAB_SIZE) mask[tok] = 1;
    }
}

static void print_board(void) {
    static const char *glyph = ".wWbB";
    Serial.println();
    for (int rank = 7; rank >= 0; rank--) {
        Serial.print(rank + 1);
        Serial.print(' ');
        for (int file = 0; file < 8; file++) {
            Serial.print(glyph[g_board.sq[rank * 8 + file]]);
            Serial.print(' ');
        }
        Serial.println();
    }
    Serial.println("  a b c d e f g h");
}

static void rebuild(void) {
    dama_reset(&g_board);
    c3_model_reset(g_model);
    c3_model_feed(g_model, C3_BOS);
    for (int i = 0; i < g_ply; i++) {
        dama_apply_hop(&g_board, C3_ITOS[g_hist[i]]);
        c3_model_feed(g_model, g_hist[i]);
    }
}

static void model_reply(uint32_t t0) {
    if (dama_winner(&g_board) >= 0) {
        Serial.println("oyun bitti");
        return;
    }
    uint8_t mask[C3_VOCAB_SIZE];
    fill_mask(mask);
    int raw = C3_UNK;
    C3TopMove top5[5];
    uint32_t rng = 1;
    int pick = c3_pick_move(g_model, mask, 0.0f, &rng, &raw, top5);
    const char *hop = C3_ITOS[pick];
    const char *raw_hop = C3_ITOS[raw];
    int raw_legal = 0;
    char hops[DAMA_MAX_HOPS][DAMA_HOP_LEN];
    int n = dama_legal_hops(&g_board, hops, DAMA_MAX_HOPS);
    for (int i = 0; i < n; i++) if (strcmp(hops[i], raw_hop) == 0) raw_legal = 1;

    Serial.print("model ");
    Serial.println(hop);
    Serial.print("ham ");
    Serial.print(raw_hop);
    Serial.print(raw_legal ? " yasal" : " yasadisi");
    Serial.println();
    Serial.print("ham top5");
    for (int i = 0; i < 5; i++) {
        Serial.print(' ');
        Serial.print(top5[i].move);
    }
    Serial.println();

    if (!dama_apply_hop(&g_board, hop)) {
        Serial.println("model yasal hamle bulamadi");
        return;
    }
    if (g_ply < 174) g_hist[g_ply++] = pick;
    c3_model_feed(g_model, pick);
    uint32_t ms = millis() - t0;
    Serial.print("sure ");
    Serial.print(ms);
    Serial.println(" ms");
    print_board();
    int winner = dama_winner(&g_board);
    if (winner >= 0) {
        Serial.print("kazanan ");
        Serial.println(winner == 0 ? "beyaz" : "siyah");
    } else {
        Serial.println(g_board.side == 0 ? "sira beyaz" : "sira siyah");
    }
    Serial.print("heap ");
    Serial.println(ESP.getFreeHeap());
}

static void handle_line(char *line) {
    while (*line == ' ') line++;
    if (!*line) return;
    if (!strcmp(line, "HELP") || !strcmp(line, "?")) {
        Serial.println("NEW | BOARD | GEN | MOVE b3-b4 | INFO");
        return;
    }
    if (!strcmp(line, "INFO")) {
        const C3Config *c = c3_model_config(g_model);
        Serial.print("model c3-dama-lm params ");
        Serial.print(c->params);
        Serial.print(" vocab ");
        Serial.print(c->vocab_size);
        Serial.print(" flash ");
        Serial.print(c3_weights_len);
        Serial.print(" heap ");
        Serial.print(ESP.getFreeHeap());
        Serial.println(" wifi OFF search NONE");
        return;
    }
    if (!strcmp(line, "NEW")) {
        g_ply = 0;
        rebuild();
        print_board();
        Serial.println("sira beyaz");
        return;
    }
    if (!strcmp(line, "BOARD")) {
        print_board();
        return;
    }
    if (!strcmp(line, "GEN")) {
        model_reply(millis());
        while (g_board.chain_n) model_reply(millis());
        return;
    }
    if (!strncmp(line, "MOVE ", 5)) {
        const char *hop = line + 5;
        if (!dama_apply_hop(&g_board, hop)) {
            Serial.print("yasadisi ");
            Serial.println(hop);
            return;
        }
        int tok = token_of(hop);
        uint32_t t0 = millis();
        if (g_ply < 174) g_hist[g_ply++] = tok;
        c3_model_feed(g_model, tok);
        Serial.print("sen ");
        Serial.println(hop);
        print_board();
        if (g_board.chain_n) {
            Serial.println("alma devam");
            return;
        }
        model_reply(t0);
        while (g_board.chain_n) model_reply(millis());
        return;
    }
    Serial.println("bilinmeyen komut. HELP");
}

void setup() {
    Serial.begin(115200);
    delay(200);
    g_model = c3_model_create();
    if (!g_model || c3_model_load(g_model, c3_weights, c3_weights_len) != 0) {
        Serial.println("model yuklenemedi");
        return;
    }
    rebuild();
    Serial.println("c3-dama-lm hazir. HELP yaz.");
    print_board();
}

void loop() {
    while (Serial.available()) {
        char c = (char)Serial.read();
        if (c == '\n' || c == '\r') {
            if (g_line_n > 0) {
                g_line[g_line_n] = 0;
                handle_line(g_line);
                g_line_n = 0;
            }
        } else if (g_line_n < (int)sizeof(g_line) - 1) {
            g_line[g_line_n++] = c;
        }
    }
}
