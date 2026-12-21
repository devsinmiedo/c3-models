#include "dama.h"

#include <stdio.h>
#include <string.h>

static int fail(const char *msg) {
    fprintf(stderr, "FAIL %s\n", msg);
    return 1;
}

int main(void) {
    DamaBoard b;
    char hops[DAMA_MAX_HOPS][DAMA_HOP_LEN];
    dama_reset(&b);
    int n = dama_legal_hops(&b, hops, DAMA_MAX_HOPS);
    if (n != 8) return fail("start count");
    if (strcmp(hops[0], "a3-a4") != 0) return fail("start first");
    if (!dama_apply_hop(&b, "b3-b4")) return fail("b3-b4");
    n = dama_legal_hops(&b, hops, DAMA_MAX_HOPS);
    if (n != 8 || strcmp(hops[1], "b6-b5") != 0) return fail("black reply");

    memset(&b, 0, sizeof(b));
    b.sq[2 * 8 + 2] = 1;
    b.sq[3 * 8 + 2] = 3;
    b.side = 0;
    n = dama_legal_hops(&b, hops, DAMA_MAX_HOPS);
    if (n != 1 || strcmp(hops[0], "c3xc5") != 0) return fail("capture");
    if (!dama_apply_hop(&b, "c3xc5")) return fail("apply capture");
    if (b.sq[3 * 8 + 2] != 0 || b.sq[4 * 8 + 2] != 1 || b.side != 1) return fail("capture result");

    printf("PASS dama rules\n");
    return 0;
}
