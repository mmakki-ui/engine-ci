// core/one_stage_ring.hpp - WP4e: the stage PLAN of the one core, two shapes as data (FOLD-G1, 29 Nov 2026). ASD-STE100.
// Pure host C++17, no CUDA. Model sizes come in as arguments: no model constant here.
// One stage object, two shapes:
//   SHAPE_FIXED: nslots fixed buffers of slot_bytes (the T1STAGE shape of Inkling2: 2 buffers, filled by the pick rule and the chunk rule of one_stage_plan.hpp).
//   SHAPE_RING:  nslots slots of slot_bytes in `parts` batches (the DeepSeek prompt ring, ds4_model.cu).
// The copy call is common: one_dev_copy_h2d and one_dev_copy_h2d_in (core/one_dev_stage.cuh). This file holds the SIZES and the SLOT RULES only.
// Each function is the same text as the parent expression (the parent lines are named at each function). Unset = parent: same values.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "one_stage_plan.hpp"

namespace one_stage {

enum Shape : int { SHAPE_FIXED = 1, SHAPE_RING = 2 };

struct Plan {
    int shape = SHAPE_FIXED;
    int nslots = 0;
    size_t slot_bytes = 0;
    int parts = 1;
    size_t bytes() const { return static_cast<size_t>(nslots) * slot_bytes; }
    size_t slot_off(size_t i) const { return i * slot_bytes; }
    // A copy of n bytes at offset off inside slot i must end inside the slot (no size_t wrap). Same rule as one_dev_copy_h2d_in.
    bool fits(size_t i, size_t off, size_t n) const {
        return i < static_cast<size_t>(nslots) && off <= slot_bytes && n <= slot_bytes - off;
    }
};

// One slot size from the largest item: pad256, and not below floor_bytes.
// Parent text (Inkling2): ink_hybrid.cuh t1s_size: std::max<size_t>((max_exp_bytes + 255ull) & ~255ull, 16ull << 20) = slot_bytes(max_exp_bytes, 16 MiB).
// Parent text (DeepSeek): ds4_model.cu: stride = std::max(stride, align256(unit(...))) over the layers = ring_stride_acc, floor 0.
inline size_t slot_bytes(size_t max_item_bytes, size_t floor_bytes) { return std::max<size_t>(pad256(max_item_bytes), floor_bytes); }
inline size_t ring_stride_acc(size_t cur, size_t item_bytes) { return std::max(cur, pad256(item_bytes)); }

// The 2 ping-pong buffers of the prefill read (unit U9; the parent text is InkHybridEngine::pf_stage_size, alloc_pf_stage and alloc_staging of ink_hybrid.cuh).
// The core holds the rule; the family gives the numbers (a data row: a model or a PC number is not in the core). One buffer holds `bodies` bodies, from floor_bytes up to
// top_bytes, and at least one body (pad256). min_bytes: the size of the second try. cap_each: the room of one buffer when the card has less (alloc_staging).
struct PfPolicy {
    size_t floor_bytes = 0, top_bytes = 0, bodies = 1, min_bytes = 0;
};
inline size_t pf_slot_bytes(size_t max_item_bytes, const PfPolicy& p, size_t cap_each = SIZE_MAX) {
    const size_t a = pad256(max_item_bytes);
    return std::max(a, std::min<size_t>(p.top_bytes, std::min(cap_each, std::max<size_t>(p.bodies * a, p.floor_bytes))));
}
// The sizes to try, in order (alloc_pf_stage): the full size, then min_bytes or one body when that is more. Gives the count (2).
inline int pf_tries(size_t max_item_bytes, const PfPolicy& p, size_t out[2]) {
    out[0] = pf_slot_bytes(max_item_bytes, p);
    out[1] = std::max(pad256(max_item_bytes), p.min_bytes);
    return 2;
}

// The shape of T1STAGE: nbuf buffers of slot_bytes(max_item, floor).
inline Plan fixed_plan(int nbuf, size_t max_item_bytes, size_t floor_bytes) {
    Plan p;
    p.shape = SHAPE_FIXED;
    p.nslots = nbuf;
    p.slot_bytes = slot_bytes(max_item_bytes, floor_bytes);
    p.parts = 1;
    return p;
}

// The ring of mb MiB: slots a multiple of parts, at least parts.
// Parent text (ds4_model.cu): c.ring_n = std::max(Chunk::kParts, (int) ((mb << 20) / stride) / Chunk::kParts * Chunk::kParts);
inline Plan ring_plan_mb(size_t mb, size_t stride, int parts) {
    Plan p;
    p.shape = SHAPE_RING;
    p.slot_bytes = stride;
    p.parts = parts;
    p.nslots = stride == 0 ? 0 : std::max(parts, static_cast<int>((mb << 20) / stride) / parts * parts);
    return p;
}

// The batch of the ring: items i0 .. end-1. At most bmax items, never across the end of the ring, never past le.
// Parent text (ds4_model.cu flow_layer): bmax = std::max<size_t>(1, R / 2); i1 = std::min({le, i0 + bmax, (i0 / R + 1) * R});
inline size_t ring_batch_max(size_t ring_slots) { return std::max<size_t>(1, ring_slots / 2); }
inline size_t ring_batch_end(size_t le, size_t i0, size_t bmax, size_t ring_slots) { return std::min({le, i0 + bmax, (i0 / ring_slots + 1) * ring_slots}); }

// ---- The pick stage (unit DS-STAGE-CORE, row E5-R3-DS-002): a card kernel copies the RAM-store bodies that the picks of a token need into stage slots, and the plan then
// points at the copy. The source is chosen ON THE CARD (tab[idx[i]]: the device address of a mapped store slot, 0: none), because the picks are known only there and the
// call can sit in a captured graph; so it cannot be a host cudaMemcpyAsync (the reason is the same as in one_pxc.cuh). The slot layout (stride, count) is a family
// datum; the core holds the gate, the slot address and the copy. Same text for the kernel (nvcc, __host__ __device__) and for the host test (g++).
// Parent text: zc_copy_kernel and zc_fix_kernel of ds4_kernels.cu (a pick that the VRAM table left at 0 and whose expert the store holds is copied to stage slot i).
#if defined(__CUDACC__)
#define ONE_STAGE_HD __host__ __device__
#else
#define ONE_STAGE_HD
#endif
// The copy word: 16 bytes, 16-byte aligned, 4 x 32-bit fields = the layout of CUDA uint4 (the word of the parent zc_copy_kernel). This header uses no CUDA type, so
// a host build and a stub build see the same text. The card kernel (opt/one_stage_pick.cuh) gives W = uint4 itself (unit DS-ZC-FIX): the 128-bit load and store of
// the parent by type, not by the choice of the optimizer. The host form and the test use this struct; the bytes copied are the same.
struct alignas(16) PickWord { unsigned int x, y, z, w; };
static_assert(sizeof(PickWord) == 16 && alignof(PickWord) == 16, "PickWord must be the 16-byte, 16-aligned word of uint4");

// A pick is copied when the VRAM table left it at 0 and the store holds the expert (tab_p != 0).
ONE_STAGE_HD inline bool pick_wants(unsigned long long plan_i, unsigned long long tab_p) { return plan_i == 0 && tab_p != 0; }
// The address of stage slot i.
ONE_STAGE_HD inline unsigned char* pick_slot(unsigned char* stage, int i, size_t stride) { return stage + static_cast<size_t>(i) * stride; }
// The share of one thread (tid of nthr) of block `part` (of nparts) for pick i: whole 16-byte words only (bytes / 16), as the parent. W = the copy word (16 bytes).
template <class W = PickWord>
ONE_STAGE_HD inline void pick_copy_part(const unsigned long long* plan, const int* idx, const unsigned long long* tab, unsigned char* stage, size_t stride, size_t bytes,
                                        int i, int part, int nparts, int tid, int nthr) {
    if (plan[i] != 0) return;
    const unsigned long long p = tab[idx[i]];
    if (!pick_wants(plan[i], p)) return;
    static_assert(sizeof(W) == 16 && alignof(W) == 16, "the copy word must be 16 bytes, 16-aligned");
    const W* src = reinterpret_cast<const W*>(p);
    W* dst = reinterpret_cast<W*>(pick_slot(stage, i, stride));
    const size_t n = bytes / 16;
    for (size_t o = static_cast<size_t>(part) * static_cast<size_t>(nthr) + static_cast<size_t>(tid); o < n; o += static_cast<size_t>(nparts) * static_cast<size_t>(nthr)) dst[o] = src[o];
}
// Pick i (one thread each, i < k): the plan points at the stage slot, when the copy ran for it. The copy part of ALL blocks must be done first (a second launch).
ONE_STAGE_HD inline void pick_fix(unsigned long long* plan, const int* idx, const unsigned long long* tab, int k, unsigned char* stage, size_t stride, int i) {
    if (i >= k || plan[i] != 0) return;
    if (tab[idx[i]] != 0) plan[i] = reinterpret_cast<unsigned long long>(pick_slot(stage, i, stride));
}

}  // namespace one_stage
