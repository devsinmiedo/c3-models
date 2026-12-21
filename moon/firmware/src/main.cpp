#include <Arduino.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

extern "C" {
#include "c3_model.h"
}

extern "C" {
extern const uint8_t c3_weights[];
extern const unsigned int c3_weights_len;
}

static C3Model g_model;
static C3State g_state;
static float g_temperature = 0.35f;
static uint32_t g_seed = 1;
static char g_line[192];
static int g_line_len = 0;

static const char *THEME_PROMPTS[4] = {
    "kedi masalı anlat",
    "uzay masalı anlat",
    "orman masalı anlat",
    "robot masalı anlat",
};

static void print_help(void) {
    Serial.println();
    Serial.println("ahmet-c3-llm  |  ESP32-C3 cevrimdisi mini asistan");
    Serial.println("Dogrudan yaz: 2+2 nedir | merhaba | kedi masali anlat");
    Serial.println("1/2/3/4   kedi / uzay / orman / robot masali");
    Serial.println("/t <sicaklik>   /s <tohum>   /b benchmark   /i bilgi   /h yardim");
    Serial.println();
}

static void print_info(void) {
    Serial.println();
    Serial.printf("params      %d\n", g_model.n_params);
    Serial.printf("layers      %d\n", g_model.n_layers);
    Serial.printf("d_model     %d\n", g_model.dim);
    Serial.printf("heads       %d\n", g_model.n_heads);
    Serial.printf("kv_heads    %d\n", g_model.n_kv_heads);
    Serial.printf("hidden      %d\n", g_model.hidden);
    Serial.printf("vocab       %d\n", g_model.vocab_size);
    Serial.printf("context     %d\n", g_model.seq_len);
    Serial.printf("quant       Q8_0 attn/embed + Q4_0 FFN, group=%d, int8 KV, GQA\n", g_model.group);
    Serial.printf("blob        %u bytes flash\n", (unsigned)g_model.blob_size);
    Serial.printf("state/sram  %u bytes\n", (unsigned)c3_state_bytes());
    Serial.printf("kv cache    %u bytes\n", (unsigned)c3_kv_bytes());
    Serial.printf("free heap   %u bytes\n", (unsigned)ESP.getFreeHeap());
    Serial.printf("temp/seed   %.2f / %lu\n", g_temperature, (unsigned long)g_seed);
    Serial.println();
}

static void wrap_prompt(const char *user, char *out, int cap) {
    if (strncmp(user, "S:", 2) == 0) {
        snprintf(out, cap, "%s", user);
        return;
    }
    snprintf(out, cap, "S: %s\nC:", user);
}

static int generate_from_user(const char *user, int max_new, int greedy) {
    char prompt[220];
    wrap_prompt(user, prompt, sizeof(prompt));

    int ids[C3_SEQ_LEN];
    int n = c3_encode(&g_model, prompt, ids, C3_SEQ_LEN, 1);
    if (n <= 0) {
        Serial.println("tokenize error");
        return -1;
    }
    c3_state_reset(&g_state);
    int pos = 0;
    for (int i = 0; i < n; ++i) {
        if (pos >= C3_SEQ_LEN) {
            break;
        }
        c3_forward(&g_model, &g_state, ids[i], pos);
        pos++;
    }

    uint32_t rng = g_seed ? g_seed : 1;
    int produced = 0;
    int started = 0;
    uint32_t t0 = millis();
    char recent[8] = {0};
    int recent_n = 0;

    for (int step = 0; step < max_new && pos < C3_SEQ_LEN; ++step) {
        int next = greedy ? c3_argmax(g_state.logits, C3_VOCAB_SIZE)
                          : c3_sample(g_state.logits, C3_VOCAB_SIZE, g_temperature, &rng);
        if (next == C3_EOS_ID) {
            break;
        }
        char piece[64];
        int plen = c3_decode_token(&g_model, next, piece, sizeof(piece));
        if (plen < 0) {
            break;
        }
        /* Skip a single leading space after "C:". */
        const char *show = piece;
        if (!started && plen == 1 && piece[0] == ' ') {
            started = 1;
            c3_forward(&g_model, &g_state, next, pos);
            pos++;
            continue;
        }
        started = 1;
        Serial.print(show);
        produced++;

        for (int i = 0; i < plen; ++i) {
            if (recent_n < 7) {
                recent[recent_n++] = piece[i];
            } else {
                memmove(recent, recent + 1, 6);
                recent[6] = piece[i];
            }
            recent[recent_n < 7 ? recent_n : 7] = '\0';
        }
        if (strstr(recent, "\nS:") != NULL) {
            break;
        }

        c3_forward(&g_model, &g_state, next, pos);
        pos++;
    }
    uint32_t dt = millis() - t0;
    Serial.println();
    if (produced > 0 && dt > 0) {
        Serial.printf("[%d tok, %.2f tok/s]\n", produced, produced * 1000.0f / (float)dt);
    }
    return produced;
}

static void run_benchmark(void) {
    const char *prompt = "S: merhaba\nC:";
    int ids[C3_SEQ_LEN];
    int n = c3_encode(&g_model, prompt, ids, C3_SEQ_LEN, 1);
    c3_state_reset(&g_state);
    int pos = 0;
    for (int i = 0; i < n; ++i) {
        c3_forward(&g_model, &g_state, ids[i], pos++);
    }
    const int steps = 32;
    uint32_t t0 = millis();
    for (int i = 0; i < steps && pos < C3_SEQ_LEN; ++i) {
        int next = c3_argmax(g_state.logits, C3_VOCAB_SIZE);
        c3_forward(&g_model, &g_state, next, pos++);
    }
    uint32_t dt = millis() - t0;
    float tok_s = dt > 0 ? (steps * 1000.0f / (float)dt) : 0.0f;
    float ms_tok = steps > 0 ? ((float)dt / (float)steps) : 0.0f;
    Serial.println();
    Serial.println("benchmark (greedy, 32 tokens)");
    Serial.printf("tok/s       %.3f\n", tok_s);
    Serial.printf("ms/token    %.2f\n", ms_tok);
    Serial.printf("elapsed_ms  %lu\n", (unsigned long)dt);
    Serial.printf("free heap   %u\n", (unsigned)ESP.getFreeHeap());
    Serial.printf("state bytes %u\n", (unsigned)c3_state_bytes());
    Serial.println();
}

static void handle_line(char *line) {
    while (*line == ' ') {
        line++;
    }
    if (*line == '\0') {
        return;
    }
    if (line[0] >= '1' && line[0] <= '4' && line[1] == '\0') {
        generate_from_user(THEME_PROMPTS[line[0] - '1'], 96, 0);
        return;
    }
    if (strcmp(line, "/h") == 0 || strcmp(line, "h") == 0 || strcmp(line, "?") == 0) {
        print_help();
        return;
    }
    if (strcmp(line, "/i") == 0) {
        print_info();
        return;
    }
    if (strcmp(line, "/b") == 0) {
        run_benchmark();
        return;
    }
    if (strncmp(line, "/t ", 3) == 0) {
        g_temperature = strtof(line + 3, NULL);
        if (g_temperature < 0.0f) {
            g_temperature = 0.0f;
        }
        Serial.printf("temperature = %.3f\n", g_temperature);
        return;
    }
    if (strncmp(line, "/s ", 3) == 0) {
        g_seed = (uint32_t)strtoul(line + 3, NULL, 10);
        if (g_seed == 0) {
            g_seed = 1;
        }
        Serial.printf("seed = %lu\n", (unsigned long)g_seed);
        return;
    }
    generate_from_user(line, 96, 0);
}

void setup() {
    Serial.begin(115200);
    delay(400);
    int rc = c3_model_load(&g_model, c3_weights, c3_weights_len);
    if (rc != 0) {
        Serial.printf("model load failed: %d\n", rc);
        return;
    }
    print_help();
    print_info();
    Serial.print("> ");
}

void loop() {
    while (Serial.available() > 0) {
        char c = (char)Serial.read();
        if (c == '\r' || c == '\n') {
            if (g_line_len == 0) {
                continue;
            }
            g_line[g_line_len] = '\0';
            handle_line(g_line);
            g_line_len = 0;
            Serial.print("> ");
            continue;
        }
        if (c == '\b' || c == 127) {
            if (g_line_len > 0) {
                g_line_len--;
            }
            continue;
        }
        if (g_line_len + 1 < (int)sizeof(g_line)) {
            g_line[g_line_len++] = c;
        }
    }
}
