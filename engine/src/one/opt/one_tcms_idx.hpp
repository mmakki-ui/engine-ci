// engine/src/one/core/one_tcms_idx.hpp - GAP-TCMS (29 Nov 2026): the row-group index math of the multi-slot TC attention. ASD-STE100.
// One core file for both engines. No env read, no __device__ global. Plain C++ and CUDA (host + device).
#pragma once
#include <cstdint>
#include "../core/one_place.hpp"
#if defined(__CUDACC__)
#define ONE_TCMS_HD __host__ __device__
#else
#define ONE_TCMS_HD
#endif

namespace strata { namespace one {

inline int one_tcms_rows() {
    return static_cast<int>(one_row("pair.tcms.rows"));
}

// Forest verify: the M rows hold the trees of N sessions. slots[m] is the KV slot of row m.
// A chunk is a run of at most `cap` rows with the same slot. Row m is a chunk start when its offset in its run is a multiple of `cap`.
// Return 1 and the row count of the chunk (1..cap) when row m starts a chunk, else 0. A run of any length is covered, row by row, once.
ONE_TCMS_HD inline int one_tcms_chunk(const int32_t* slots, int m, int M, int cap, int* nrows) {
    if (m < 0 || m >= M || cap < 1) return 0;
    int rs = m;
    while (rs > 0 && slots[rs - 1] == slots[m]) --rs;
    if ((m - rs) % cap != 0) return 0;
    int n = 1;
    while (n < cap && m + n < M && slots[m + n] == slots[m]) ++n;
    *nrows = n;
    return 1;
}

// The root position of the tree of row m (the committed key count of its session): the parent forest verify rule (ink_attn.cuh, qp - dep).
ONE_TCMS_HD inline int one_tcms_root(const int32_t* q_pos, const uint8_t* dep, int m) {
    return q_pos[m] - (int)dep[m];
}

} }  // namespace strata::one
