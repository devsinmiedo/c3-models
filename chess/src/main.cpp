#include <Arduino.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "c3_chess_model.h"
#include "chess.h"
#include "vocab.h"

/* c3_model_feed() uses ~9.5 KB of stack (forward activations); the default 8 KB Arduino loop stack overflowed. */
SET_LOOP_TASK_STACK_SIZE(24 * 1024);

extern "C" {
extern const uint8_t c3_weights[];
extern const unsigned int c3_weights_len;
}

static C3Model *g_model = nullptr;
static ChessBoard g_board;
static char g_hist[C3_MAX_SEQ_LEN][6];
static int g_ply = 0;
static float g_temp = 0.15f;
static bool g_masked = true;
static uint32_t g_rng = 0xC3C0FFEE;
static char g_line[1024];
static int g_line_n = 0;

static void json_escape_move(const char *m, char *out) {
    if (!m) {
        strcpy(out, "null");
        return;
    }
    snprintf(out, 16, "\"%s\"", m);
}

static void fill_legal_mask(uint8_t *mask) {
    memset(mask, 0, C3_VOCAB_SIZE);
    char moves[C3_MAX_MOVES][6];
    int n = chess_gen_legal(&g_board, moves, C3_MAX_MOVES);
    for (int i = 0; i < n; i++) {
        int tok = chess_token_from_uci(moves[i]);
        if (tok >= 0 && tok < C3_VOCAB_SIZE) mask[tok] = 1;
    }
}

static void rebuild_from_history(void) {
    chess_reset(&g_board);
    c3_model_reset(g_model);
    c3_model_feed(g_model, C3_BOS);
    for (int i = 0; i < g_ply; i++) {
        chess_make_uci(&g_board, g_hist[i]);
        int tok = chess_token_from_uci(g_hist[i]);
        c3_model_feed(g_model, tok);
    }
}

static void emit_move_json(const char *user_move, uint32_t t0) {
    uint8_t legal[C3_VOCAB_SIZE];
    fill_legal_mask(legal);

    int raw_top1 = C3_UNK;
    C3TopMove top5[5];
    uint8_t *mask = g_masked ? legal : nullptr;
    int pick = c3_pick_move(g_model, mask, g_temp, &g_rng, &raw_top1, top5);
    const char *ai = chess_uci_from_token(pick);
    const char *raw = chess_uci_from_token(raw_top1);
    bool raw_legal = chess_is_legal_uci(&g_board, raw);

    /* If pure mode produced an illegal / unknown token, still report it honestly.
       The host UI can decide whether to apply it. Firmware only auto-applies legal AI moves. */
    bool applied = false;
    if (chess_is_legal_uci(&g_board, ai)) {
        chess_make_uci(&g_board, ai);
        if (g_ply < C3_MAX_SEQ_LEN - 2) {
            strncpy(g_hist[g_ply], ai, 5);
            g_hist[g_ply][5] = 0;
            g_ply++;
        }
        int tok = chess_token_from_uci(ai);
        c3_model_feed(g_model, tok);
        applied = true;
    }

    uint32_t ms = millis() - t0;
    Serial.print("{\"type\":\"move\",\"user_move\":");
    if (user_move) {
        Serial.print("\"");
        Serial.print(user_move);
        Serial.print("\"");
    } else {
        Serial.print("null");
    }
    Serial.print(",\"ai_move\":");
    if (applied) {
        Serial.print("\"");
        Serial.print(ai);
        Serial.print("\"");
    } else {
        Serial.print("null");
    }
    Serial.print(",\"raw_top1\":\"");
    Serial.print(raw);
    Serial.print("\",\"raw_legal\":");
    Serial.print(raw_legal ? "true" : "false");
    Serial.print(",\"ms\":");
    Serial.print(ms);
    Serial.print(",\"free_heap\":");
    Serial.print(ESP.getFreeHeap());
    Serial.print(",\"ply\":");
    Serial.print(g_ply);
    Serial.print(",\"mode\":\"");
    Serial.print(g_masked ? "masked" : "pure");
    Serial.print("\",\"top5\":[");
    for (int i = 0; i < 5; i++) {
        if (i) Serial.print(",");
        Serial.print("{\"move\":\"");
        Serial.print(top5[i].move);
        Serial.print("\",\"prob\":");
        Serial.print(top5[i].prob, 4);
        Serial.print("}");
    }
    Serial.println("]}");
    (void)json_escape_move;
}

static void handle_line(char *line) {
    while (*line == ' ' || *line == '\t') line++;
    size_t n = strlen(line);
    while (n && (line[n - 1] == '\r' || line[n - 1] == '\n' || line[n - 1] == ' ')) {
        line[--n] = 0;
    }
    if (!n) return;

    if (!strcmp(line, "PING") || !strcmp(line, "INFO")) {
        const C3Config *c = c3_model_config(g_model);
        Serial.print("{\"type\":\"");
        Serial.print(!strcmp(line, "PING") ? "pong" : "info");
        Serial.print("\",\"model\":\"c3-chess-lm\",\"params\":");
        Serial.print(c->params);
        Serial.print(",\"quant\":\"Q8_0\",\"layers\":");
        Serial.print(c->n_layers);
        Serial.print(",\"d_model\":");
        Serial.print(c->d_model);
        Serial.print(",\"vocab\":");
        Serial.print(c->vocab_size);
        Serial.print(",\"flash_bytes\":");
        Serial.print(c3_weights_len);
        Serial.print(",\"free_heap\":");
        Serial.print(ESP.getFreeHeap());
        Serial.print(",\"wifi\":\"OFF\",\"search\":\"NONE\",\"temp\":");
        Serial.print(g_temp, 2);
        Serial.print(",\"mode\":\"");
        Serial.print(g_masked ? "masked" : "pure");
        Serial.println("\"}");
        return;
    }

    if (!strcmp(line, "NEW")) {
        g_ply = 0;
        chess_reset(&g_board);
        c3_model_reset(g_model);
        c3_model_feed(g_model, C3_BOS);
        Serial.print("{\"type\":\"ready\",\"ply\":0,\"free_heap\":");
        Serial.print(ESP.getFreeHeap());
        Serial.println("}");
        return;
    }

    if (!strncmp(line, "SET temp ", 9)) {
        g_temp = strtof(line + 9, nullptr);
        if (g_temp < 0.f) g_temp = 0.f;
        if (g_temp > 1.5f) g_temp = 1.5f;
        Serial.print("{\"type\":\"ok\",\"temp\":");
        Serial.print(g_temp, 2);
        Serial.println("}");
        return;
    }
    if (!strcmp(line, "SET mode pure")) {
        g_masked = false;
        Serial.println("{\"type\":\"ok\",\"mode\":\"pure\"}");
        return;
    }
    if (!strcmp(line, "SET mode masked")) {
        g_masked = true;
        Serial.println("{\"type\":\"ok\",\"mode\":\"masked\"}");
        return;
    }

    if (!strncmp(line, "MOVE ", 5)) {
        const char *uci = line + 5;
        if (!chess_is_legal_uci(&g_board, uci)) {
            Serial.print("{\"type\":\"error\",\"msg\":\"illegal user move\",\"move\":\"");
            Serial.print(uci);
            Serial.println("\"}");
            return;
        }
        uint32_t t0 = millis();
        chess_make_uci(&g_board, uci);
        if (g_ply < C3_MAX_SEQ_LEN - 2) {
            strncpy(g_hist[g_ply], uci, 5);
            g_hist[g_ply][5] = 0;
            g_ply++;
        }
        c3_model_feed(g_model, chess_token_from_uci(uci));
        if (chess_game_over(&g_board)) {
            Serial.print("{\"type\":\"gameover\",\"ply\":");
            Serial.print(g_ply);
            Serial.println("}");
            return;
        }
        emit_move_json(uci, t0);
        return;
    }

    if (!strcmp(line, "GEN")) {
        if (chess_game_over(&g_board)) {
            Serial.println("{\"type\":\"gameover\"}");
            return;
        }
        uint32_t t0 = millis();
        emit_move_json(nullptr, t0);
        return;
    }

    if (!strcmp(line, "UNDO")) {
        if (g_ply >= 2) g_ply -= 2;
        else if (g_ply >= 1) g_ply -= 1;
        rebuild_from_history();
        Serial.print("{\"type\":\"ready\",\"ply\":");
        Serial.print(g_ply);
        Serial.print(",\"free_heap\":");
        Serial.print(ESP.getFreeHeap());
        Serial.println("}");
        return;
    }

    if (!strncmp(line, "LOAD", 4)) {
        g_ply = 0;
        chess_reset(&g_board);
        const char *p = line + 4;
        while (*p) {
            while (*p == ' ') p++;
            if (!*p) break;
            char mv[6] = {0};
            int k = 0;
            while (*p && *p != ' ' && k < 5) mv[k++] = *p++;
            mv[k] = 0;
            if (!chess_make_uci(&g_board, mv)) {
                Serial.print("{\"type\":\"error\",\"msg\":\"illegal load move\",\"move\":\"");
                Serial.print(mv);
                Serial.println("\"}");
                rebuild_from_history();
                return;
            }
            if (g_ply < C3_MAX_SEQ_LEN - 2) {
                strncpy(g_hist[g_ply], mv, 5);
                g_hist[g_ply][5] = 0;
                g_ply++;
            }
        }
        rebuild_from_history();
        Serial.print("{\"type\":\"ready\",\"ply\":");
        Serial.print(g_ply);
        Serial.print(",\"free_heap\":");
        Serial.print(ESP.getFreeHeap());
        Serial.println("}");
        return;
    }

    Serial.println("{\"type\":\"error\",\"msg\":\"unknown command\"}");
}

void setup() {
    Serial.begin(115200);
    delay(200);
    g_model = c3_model_create();
    if (!g_model || c3_model_load(g_model, c3_weights, c3_weights_len) != 0) {
        Serial.println("{\"type\":\"error\",\"msg\":\"model load failed\"}");
        return;
    }
    g_ply = 0;
    chess_reset(&g_board);
    c3_model_reset(g_model);
    c3_model_feed(g_model, C3_BOS);
    Serial.print("{\"type\":\"boot\",\"model\":\"c3-chess-lm\",\"wifi\":\"OFF\",\"search\":\"NONE\",\"free_heap\":");
    Serial.print(ESP.getFreeHeap());
    Serial.println("}");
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
