CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -I../include
LDFLAGS ?= -lm
PYTHON ?= python3

ROOT := ../..
BUILD := build

.PHONY: all test clean host-cli

all: $(BUILD)/test_engine $(BUILD)/c3_cli

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/test_engine: test_engine.c ../src/c3_model.c ../src/c3_tokenizer.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ test_engine.c ../src/c3_model.c ../src/c3_tokenizer.c $(LDFLAGS)

$(BUILD)/c3_cli: host_cli.c ../src/c3_model.c ../src/c3_tokenizer.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ host_cli.c ../src/c3_model.c ../src/c3_tokenizer.c $(LDFLAGS)

test: $(BUILD)/test_engine $(BUILD)/c3_cli
	$(BUILD)/test_engine $(ROOT)/artifacts/model.bin $(ROOT)/artifacts/ref_tokens.txt "2+2 nedir"
	$(PYTHON) $(ROOT)/tools/eval_skills.py

host-cli: $(BUILD)/c3_cli

clean:
	rm -rf $(BUILD)
