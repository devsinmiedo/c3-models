    .section .rodata
    .align  4
    .global c3_weights
    .global c3_weights_end
    .global c3_weights_len
    .type   c3_weights, @object
c3_weights:
    .incbin "model/weights.bin"
c3_weights_end:
    .align  4
    .type   c3_weights_len, @object
c3_weights_len:
    .int    c3_weights_end - c3_weights
