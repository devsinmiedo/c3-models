#ifndef C3_CONFIG_H
#define C3_CONFIG_H

/* v2 Beast Mode decoder for ESP32-C3.
 * Keep these macros in lock-step with tools/model.py and the exported blob. */

#define C3_MAGIC0 'C'
#define C3_MAGIC1 '3'
#define C3_MAGIC2 'L'
#define C3_MAGIC3 'M'
#define C3_FORMAT_VERSION 2

#define C3_VOCAB_SIZE 1280
#define C3_DIM 256
#define C3_N_LAYERS 8
#define C3_N_HEADS 8
#define C3_N_KV_HEADS 2
#define C3_HEAD_DIM (C3_DIM / C3_N_HEADS)
#define C3_KV_DIM (C3_N_KV_HEADS * C3_HEAD_DIM)
#define C3_KV_MUL (C3_N_HEADS / C3_N_KV_HEADS)
#define C3_HIDDEN 576
#define C3_SEQ_LEN 128
#define C3_QGROUP 32

#define C3_PAD_ID 0
#define C3_BOS_ID 1
#define C3_EOS_ID 2
#define C3_BYTE_OFFSET 3 /* token id = byte + 3 for raw bytes 0..255 */

#define C3_RMS_EPS 1.0e-5f
#define C3_ROPE_THETA 10000.0f

#endif /* C3_CONFIG_H */
