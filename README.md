# c3-models

Three separate models running on an ESP32-C3 SuperMini:

- chess
- Turkish draughts
- a small Turkish language model

All three were trained on a computer. The board only runs inference. Wi-Fi is unused.

## Why one firmware at a time

The board has 4 MB of flash. The weight files are:

| Model | File | Size |
| --- | --- | ---: |
| Chess | `chess/model/weights.bin` | 3,090,588 bytes |
| Turkish draughts | `dama/model/weights.bin` | 3,004,188 bytes |
| Turkish model | `moon/artifacts/model.bin` | 3,348,688 bytes |
| Total | | 9,443,464 bytes |

The total is about 9.4 MB. The three models do not fit together in 4 MB of flash. One firmware is written to the board at a time. Uploading a new model replaces the previous firmware and weights.

## Models

All three are decoder-only Transformers.

| | Chess | Turkish draughts | Turkish model |
| --- | ---: | ---: | ---: |
| Parameters | 2,740,416 | 2,663,616 | 4,002,048 |
| Layers | 6 | 6 | 8 |
| `d_model` | 192 | 192 | 256 |
| Heads | 6 query / 2 KV | 6 query / 2 KV | 8 query / 2 KV |
| FFN | SwiGLU 512 | SwiGLU 512 | GELU 576 |
| Vocab | 1,972 | 1,572 | 1,280 BPE |
| Context | 128 | 175 | 128 |
| Quantization | Q8_0, group 32 | Q8_0, group 32 | Q8 attention and embeddings, Q4 FFN |

The chess vocabulary is UCI moves. The draughts vocabulary is hops such as `b3-b4` and `c3xc5`. The draughts weights use a context of 175. The firmware buffer holds 176.

Chess and draughts do not search. The model produces a move. A legal-move mask removes invalid suggestions. The user plays White.

The Turkish model has a closed skill set: short arithmetic, a few questions, and short stories. It is not a general chat model. It does not solve every operation correctly. Prompts need Turkish characters.

## Requirements

- ESP32-C3 SuperMini, 4 MB flash
- PlatformIO
- Python 3
- Chrome or Edge
- USB cable

Serial speed is 115200.

## Flash the board

Close any open serial connection first. Only one model is installed at a time.

Chess:

```bash
pio run -d chess -e esp32-c3-devkitm-1 -t upload
```

Turkish draughts:

```bash
pio run -d dama/firmware -e esp32-c3-devkitm-1 -t upload
```

Turkish model:

```bash
pio run -d moon/firmware -e esp32-c3-supermini -t upload
```

## Web interface

Start a local server from the repository root:

```bash
python3 -m http.server 8080
```

- chess: http://127.0.0.1:8080/chess/web/
- Turkish draughts: http://127.0.0.1:8080/dama/web/
- Turkish model: http://127.0.0.1:8080/moon/web/

The pages use Web Serial. The button is **Connect board**. The board view and the question box open after the board connects.

1. Plug in the board over USB.
2. Open the matching page in Chrome or Edge.
3. Click **Connect board** and select the port.
4. Play a chess or draughts move, or type a question for the Turkish model.

## Serial

Chess uses JSON lines:

```text
PING
NEW
MOVE e2e4
GEN
```

Turkish draughts uses plain text:

```text
INFO
NEW
MOVE b3-b4
```

The Turkish model expects a question directly. Turkish characters are required.

```text
2+2 nedir
Türkiye'nin başkenti nedir
6*7 nedir
```

## Host tests

Host tests do not need the board. They run on the computer. The purpose is to check the rule engine and the exported weights before flashing. They do not measure board latency.

Chess rules:

```bash
make -C chess/tools test
```

This checks the opening moves and the vocabulary.

Chess inference:

```bash
make -C chess/tools host_eval
./chess/tools/host_eval chess/model/weights.bin
```

This loads the same C inference used on the board and checks whether the raw prediction is legal.

Turkish draughts rules:

```bash
cc -I dama/firmware/include -o /tmp/test_dama dama/firmware/test_dama.c dama/firmware/src/dama.c
/tmp/test_dama
```

This checks the opening moves and a capture. It does not run the model.

Turkish model:

```bash
make -C moon/firmware/test test
```

This runs the tokenizer, a greedy reply, and a short question list through the same C inference used on the board. Example: `2+2 nedir`.

## Repository layout

```text
chess/              chess firmware, weights, web UI, host tests
dama/               draughts firmware, weights, web UI, rule tests
moon/               Turkish model firmware, weights, web UI, host tests
partitions_c3.csv   chess and draughts flash partition
```

Chess firmware files live under `chess/`. Draughts firmware lives under `dama/firmware/`. Turkish model firmware lives under `moon/firmware/`.

Training scripts are not in this repository. Training does not run on the board.
