// core/one_stage_plan.hpp - WP4b: the stage pick rule and the chunk rule of T1STAGE, one host implementation (29 Nov 2026). ASD-STE100.
// Pure host C++17, no CUDA. Source of the rules (moved, same text): ink_hybrid.cuh:2215-2227 (the pick rule) and :2236-2253 (the chunk rule).
// Model data comes in as arguments (tier flags, body bytes, pick counts, stage size): no model constant here.
#pragma once
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>
#include "one_state.hpp"   // U-B3a-2 (B0-09): the STATE group "stage"

namespace one_stage {

// The tallies of the group "stage": the select calls, the experts and the picks that went to the stage, the chunk calls and the chunks.
// The first count puts stage_state_sync on the sync list of one_state.hpp. No model constant.
struct Ct { long long sel_calls, staged, picks, chunk_calls, chunks; };
inline Ct& ct() { static Ct c{}; return c; }
inline void state_sync() {
    const Ct& c = ct();
    if (c.sel_calls == 0 && c.chunk_calls == 0) return;
    strata_one_state_group_via("stage");
    strata_one_state_num("stage", "select_calls", c.sel_calls);
    strata_one_state_num("stage", "staged", c.staged);
    strata_one_state_num("stage", "picks", c.picks);
    strata_one_state_num("stage", "chunk_calls", c.chunk_calls);
    strata_one_state_num("stage", "chunks", c.chunks);
}
inline void note(long long* calls, long long* a, long long da, long long* b, long long db) {
    if (STRATA_ONE_CT_ADD(calls, 1) == 0) strata_one_sync_add(state_sync);
    STRATA_ONE_CT_ADD(a, da);
    if (b != nullptr) STRATA_ONE_CT_ADD(b, db);
}

struct Chunk {
    std::vector<int> eids;
    std::vector<size_t> offs;
};

inline size_t pad256(size_t b) { return (b + 255ull) & ~255ull; }

// The experts of one call that go to the card stage. ok[e]: the expert is tier 1 on the host table and in the E2 tier, and has a body.
// cnt[e]: the picks of e in the call. Returns the sum of the picks of the staged experts; staged holds the expert ids in id order.
inline long long select(const int* cnt, const unsigned char* ok, const size_t* body, int n, int minp, size_t stage_bytes, std::vector<int>& staged) {
    long long picks = 0;
    const size_t n0 = staged.size();
    for (int e = 0; e < n; ++e) {
        if (!ok[e] || cnt[e] < minp) continue;
        if (pad256(body[e]) > stage_bytes) continue;
        staged.push_back(e);
        picks += cnt[e];
    }
    note(&ct().sel_calls, &ct().staged, (long long) (staged.size() - n0), &ct().picks, picks);
    return picks;
}

// The chunks: the staged experts in order, each chunk inside one stage buffer of stage_bytes; offs are the byte offsets in the buffer.
// max_items: at most that many bodies in a chunk (unit U9: the ping-pong prefill path of Inkling2 cuts a chunk at the cold-store slots / 2 - 2; the T1STAGE and T1R1 form has no cap).
inline void chunk(const std::vector<int>& staged, const size_t* body, size_t stage_bytes, std::vector<Chunk>& out, size_t max_items = SIZE_MAX) {
    Chunk cur;
    size_t used = 0;
    const size_t n0 = out.size();
    for (const int e : staged) {
        const size_t b = pad256(body[e]);
        if (!cur.eids.empty() && (used + b > stage_bytes || cur.eids.size() >= max_items)) {
            out.push_back(std::move(cur));
            cur = Chunk{};
            used = 0;
        }
        cur.eids.push_back(e);
        cur.offs.push_back(used);
        used += b;
    }
    if (!cur.eids.empty()) out.push_back(std::move(cur));
    note(&ct().chunk_calls, &ct().chunks, (long long) (out.size() - n0), nullptr, 0);
}

}  // namespace one_stage
