// core/one_flat_verify.hpp - PORT-PARA lever FLATV (Mo's paradigm idea 2 of 27 Nov 2026: a flat verify cost in the tree rows). ASD-STE100.
// One core implementation (host code, C++). Design: batch57/PARADIGM.md section B, part B1, and its fix "R1V2".
// The parent tree verify attention (k_ink_flash_gqa_splitk, grid kv head x n_sp x M) reads the committed KV one time for EACH tree row.
// The existing lever R1V (INK_R1V=1, k_ink_flash_gqa_splitk_g4) reads a committed key one time for 4 rows, but its grid has M/4 of the
// parent blocks (the only record: 64K 59.3 -> 49.8 tok/s, NIGHT-LOG-27NOV.md:55). This lever is R1V2: the g4 path with the split count
// times min(4, M), so the block count is again about the parent count (kv head x 4 n_sp x ceil(M / 4) >= kv head x n_sp x M).
// Switch STRATA_ONE_FLATV=1: on. Unset, empty or 0: off; strata_fv_nsp returns its first argument and strata_fv_on() is false, so the
// call sites run the parent lines (same values). Another value: one [one-fv] FAULT line, then the parent (off).
// Class B: more splits change the order of the float sums in the merge (not the math). The greedy answers are tested on a host model.
// Callers: Inkling2 cuda/ink_runner.cuh (the tree verify split count, the g4 choice, the size of the split buffers).
// DeepSeek: N/A (src/dsv41 has no tree verify with a per-row split-K grid; its drafter is the lookup chain).
#ifndef STRATA_ONE_FLAT_VERIFY_HPP
#define STRATA_ONE_FLAT_VERIFY_HPP

#include <stdio.h>
#include <string.h>
#include "../core/one_core.hpp"   /* strata_one_env: the environment, then the profile overlay */
#include "../core/one_place.hpp"

static inline int strata_fv_rows(void) {
    return (int) one_row("pair.flat_verify.rows_per_block");
}

/* 1 = on, 0 = off. Read one time. */
static inline int strata_fv_on(void) {
    static int v = -1;
    if (v < 0) {
        const char* s = strata_one_env("STRATA_ONE_FLATV");
        if (s == NULL || *s == '\0' || strcmp(s, "0") == 0) v = 0;
        else if (strcmp(s, "1") == 0) {
            v = 1;
            fprintf(stderr, "[one-fv] {\"v\":1,\"tp\":\"ON\",\"rows_a_block\":%d}\n", strata_fv_rows());
        } else {
            fprintf(stderr, "[one-fv] FAULT: STRATA_ONE_FLATV=\"%.64s\" is not 0 or 1: the parent verify is used\n", s);
            v = 0;
        }
    }
    return v;
}

/* The split count of a tree verify of M rows. Off, or M < 2 or rows < 2: parent_nsp (the same int). On: parent_nsp x min(rows, M), at most max_sp. */
static inline int strata_fv_nsp(int parent_nsp, int tree_m, int max_sp) {
    const int r = strata_fv_rows();
    int k;
    if (!strata_fv_on() || tree_m < 2 || r < 2) return parent_nsp;
    k = tree_m < r ? tree_m : r;
    return parent_nsp * k > max_sp ? (max_sp > parent_nsp ? max_sp : parent_nsp) : parent_nsp * k;
}

/* The blocks of a verify launch: the parent grid and the g4 grid (for the record and the test). */
static inline long strata_fv_blocks_parent(int kv_heads, int nsp, int m) { return (long) kv_heads * nsp * m; }
static inline long strata_fv_blocks_g4(int kv_heads, int nsp, int m) {
    const int r = strata_fv_rows();
    if (r < 1) return strata_fv_blocks_parent(kv_heads, nsp, m);
    return (long) kv_heads * nsp * ((m + r - 1) / r);
}

#endif /* STRATA_ONE_FLAT_VERIFY_HPP */
