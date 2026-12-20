// core/one_layer_sweep.hpp - PORT-PARA lever SWEEP (Mo's paradigm idea R2 of 27 Nov 2026: one sweep over the layers for the prompt). ASD-STE100.
// One core implementation (host code, C++). Design: batch57/PARADIGM.md section D / R2 (layered prefill, arXiv 2510.08055; Neon rank 3).
// The parent read runs chunk by chunk: each chunk visits all layers, so each layer's weights are read one time a chunk. A sweep of
// w chunks visits a layer for all w chunks before the next layer: one weight read a layer for w chunks.
// The memory rule (the c1024 fault: the larger chunk buffers took the card room of the KV, "32768 mapped host tokens", verify
// 230-243 ms): the width is the largest w <= the asked width with w x (buffer bytes a chunk) + (KV bytes) <= the card room. The KV
// plan comes first; the sweep takes only the room that stays.
// Switch STRATA_ONE_SWEEP=<w> (2..64): the asked width. Unset, empty, 0 or 1: the parent (width 1 = chunk by chunk, the same visits).
// Another value: one [one-sweep] FAULT line, then the parent.
// Order of visits (strata_sweep_visit): groups of w chunks; in a group, layer by layer, and in a layer chunk by chunk (causal: chunk c
// at layer l needs layer l of the chunks before c, which the order gives first). The math of each position does not change (class A
// by the order; the host test shows equal bits).
// FOLD (REDACTED 22:4x, INVENTORY-ALL B7): DeepSeek has the existing form, the layer-major run (ds4_model.cu lm_begin, DS4_LAYER_MAJOR).
// Its pay rule moves here as strata_sweep_lm_pays (same math): a layer-major run pays when the chunks after the first would read more
// expert bytes from the files again than the chunk states moved to host and back at each layer. DeepSeek calls it with the switch set.
// Callers: DeepSeek ds4_model.cu lm_begin (the pay rule). Inkling2: strata_sweep_chunk in cuda/ink_cuda_backend.cu (the runner chunk at
// load) and strata_sweep_run_w in ink_serve.h (the chunk that the serve loop feeds): the read of w chunks as one forward.
#ifndef STRATA_ONE_LAYER_SWEEP_HPP
#define STRATA_ONE_LAYER_SWEEP_HPP

#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "one_core.hpp"

static inline int strata_sweep_asked(void) {
    static int v = -1;
    if (v < 0) {
        const char* s = strata_one_env("STRATA_ONE_SWEEP");
        long x = 0;
        const char* p;
        v = 1;
        if (s != NULL && *s != '\0') {
            for (p = s; *p != '\0' && x <= 64; ++p) {
                if (*p < '0' || *p > '9') { x = -1; break; }
                x = x * 10 + (*p - '0');
            }
            if (x < 0 || x > 64) fprintf(stderr, "[one-sweep] FAULT: STRATA_ONE_SWEEP=\"%.64s\" is not 0..64: the parent read is used\n", s);
            else if (x >= 2) { v = (int) x; fprintf(stderr, "[one-sweep] {\"v\":1,\"tp\":\"ON\",\"w\":%d}\n", v); }
        }
    }
    return v;
}

/* The width of the sweep. Off: 1. On: the largest w <= asked and <= n_chunks with w * buf_chunk + kv_bytes <= room (at least 1). */
static inline int strata_sweep_width(int n_chunks, unsigned long long room, unsigned long long buf_chunk, unsigned long long kv_bytes) {
    int w = strata_sweep_asked();
    if (w <= 1) return 1;
    if (w > n_chunks) w = n_chunks;
    while (w > 1 && ((unsigned long long) w * buf_chunk + kv_bytes > room)) --w;
    return w < 1 ? 1 : w;
}

/* Visit idx (0 .. n_chunks x n_layers - 1) of a read with width w: its chunk and its layer. w = 1: chunk by chunk (the parent). */
static inline void strata_sweep_visit(int idx, int n_chunks, int n_layers, int w, int* chunk, int* layer) {
    const int group = idx / (w * n_layers);
    const int g0 = group * w;
    const int gw = (g0 + w <= n_chunks) ? w : (n_chunks - g0);
    const int r = idx - g0 * n_layers;
    *layer = r / gw;
    *chunk = g0 + r % gw;
}

/* The pay rule of a layer-major run (DeepSeek lm_begin, folded): 1 when (n_chunks - 1) x file_bytes > moved_bytes. */
static inline int strata_sweep_lm_pays(size_t n_chunks, double file_bytes, double moved_bytes) {
    return n_chunks >= 2 && (double) (n_chunks - 1) * file_bytes > moved_bytes;
}

/* 1 when the switch is set to a width (the core rules act); 0: the parent lines. */
static inline int strata_sweep_folded(void) { return strata_sweep_asked() >= 2; }

#ifdef __cplusplus
/* The width of THIS run, shared by all units of the program (C++ inline: one object). 1 until strata_sweep_chunk sets it. */
inline int& strata_sweep_run_w() { static int w = 1; return w; }

/* Inkling2 width rule (the read chunk of a run). Off: chunk (the same int); the run width stays 1.
 * On: the room is DATA, read from the trace of the parent run (the c1024 fault: never guess the room):
 *   STRATA_ONE_SWEEP_ROOM_MIB = card MiB that stay free after the weights AND the full KV plan (T1 / T6 of the parent);
 *   STRATA_ONE_SWEEP_BUF_MIB  = card MiB of the read buffers for one more chunk.
 * A value unset or 0: width 1 and one [one-sweep] STATE line (the parent chunk). Then w = strata_sweep_width(max_ctx / chunk, room, buf, 0).
 * The read then feeds chunk x w rows a forward: each layer reads its weights one time for w chunks. Class B (a larger M in the read kernels). */
inline int strata_sweep_chunk(int chunk, int max_ctx) {
    if (!strata_sweep_folded() || chunk <= 0) return chunk;
    const char* r = strata_one_env("STRATA_ONE_SWEEP_ROOM_MIB");
    const char* b = strata_one_env("STRATA_ONE_SWEEP_BUF_MIB");
    const unsigned long long room = r ? strtoull(r, NULL, 10) << 20 : 0ULL, buf = b ? strtoull(b, NULL, 10) << 20 : 0ULL;
    int w = 1;
    if (room == 0ULL || buf == 0ULL) fprintf(stderr, "[one-sweep] {\"v\":1,\"tp\":\"STATE\",\"w\":1,\"why\":\"STRATA_ONE_SWEEP_ROOM_MIB or _BUF_MIB not set: the parent chunk\"}\n");
    else w = strata_sweep_width(max_ctx / chunk > 0 ? max_ctx / chunk : 1, room, buf, 0ULL);
    strata_sweep_run_w() = w;
    fprintf(stderr, "[one-sweep] {\"v\":1,\"tp\":\"RUN\",\"chunk\":%d,\"w\":%d,\"rows\":%d}\n", chunk, w, chunk * w);
    return chunk * w;
}
#endif

#endif /* STRATA_ONE_LAYER_SWEEP_HPP */
