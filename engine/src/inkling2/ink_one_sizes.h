// ink_one_sizes.h - WP3 (consolidation, 29 Nov 2026). ASD-STE100. The size guard of the Inkling2 adapter (X1 of the plan).
// guard(mf) compares each size of the manifest that InkModelFile::open() read with the size that is compiled in the card module
// (ink_sizes.gen.h). A difference writes ONE "[one-fault] STRATA_ONE_GUARD" line and returns false: the engine stops with exit 2.
// A manifest size that the file does not give is not checked. No file is read, no variable is set.
// The function is a template over the manifest type, so the host self-test can use a plain struct with the same field names.
#pragma once

#include <cstdio>

#include "../one/core/one_facts.hpp"

namespace ink_one_sizes {

#define INK_SIZES_GUARD
#include "ink_sizes.gen.h"
#undef INK_SIZES_GUARD

// HS-3: the rows of the manifest of a model file, the keys of the guard (m.<name>), written into *out. The ONE place of that list: guard() below checks them, and the probe of the wrap (probe_file in
// ink_one_port.h) gives them to the swap of the one main, which checks them again with the same guard rows (accepts) before it drains. No file is read, no variable is set.
template <class MF>
inline void rows(const MF& mf, strata_one_facts* out) {
    const auto& c = mf.m.c;
    char b[64];
    strata_one_set_num(out, "m.num_hidden_layers", (long long) c.n_phys);
    strata_one_set_num(out, "m.n_routed_experts", (long long) c.n_experts);
    strata_one_set_num(out, "m.num_experts_per_tok", (long long) c.top_k);
    strata_one_set_num(out, "m.hidden_size", (long long) c.hidden);
    strata_one_set_num(out, "m.intermediate_size", (long long) c.inter);
    strata_one_set_num(out, "m.vocab", (long long) c.vocab_padded);
    strata_one_set_num(out, "m.vocab_unpadded", (long long) c.vocab_unpadded);
    strata_one_set_num(out, "m.loop.start", (long long) c.core_start);
    strata_one_set_num(out, "m.loop.end", (long long) c.core_end);
    strata_one_set_num(out, "m.loop.count", (long long) c.num_passes);
    strata_one_set_num(out, "m.loop.gate_rank", (long long) c.gate_rank);
    strata_one_set_num(out, "m.attn.heads", (long long) c.n_head);
    strata_one_set_num(out, "m.attn.kv_heads", (long long) c.n_kv);
    strata_one_set_num(out, "m.attn.head_dim", (long long) c.head_dim);
    strata_one_set_num(out, "m.attn.d_rel", (long long) c.d_rel);
    strata_one_set_num(out, "m.attn.rel_extent", (long long) c.rel_extent);
    strata_one_set_num(out, "m.attn.swa_window", (long long) c.swa_win);
    strata_one_set_num(out, "m.attn.res_block", (long long) c.block_size);
    strata_one_set_num(out, "m.log_scale_floor", (long long) c.log_scale_floor);
    std::snprintf(b, sizeof(b), "%.9g", (double) c.rms_eps);          strata_one_set(out, "m.rms_eps", b);
    std::snprintf(b, sizeof(b), "%.9g", (double) c.situ_beta);        strata_one_set(out, "m.mlp_gate_softcap", b);
    std::snprintf(b, sizeof(b), "%.9g", (double) c.situ_lb);          strata_one_set(out, "m.mlp_up_softcap", b);
    std::snprintf(b, sizeof(b), "%.9g", (double) c.qk_l2_clip);       strata_one_set(out, "m.qk_l2_clip", b);
    std::snprintf(b, sizeof(b), "%.9g", (double) c.rel_l2_clip);      strata_one_set(out, "m.rel_l2_clip", b);
    std::snprintf(b, sizeof(b), "%.9g", (double) c.route_scale);      strata_one_set(out, "m.route_scale", b);
    std::snprintf(b, sizeof(b), "%.9g", (double) c.log_scale_alpha);  strata_one_set(out, "m.log_scale_alpha", b);
    std::snprintf(b, sizeof(b), "%.9g", (double) c.logit_softcap);    strata_one_set(out, "m.logit_softcap", b);
    if (mf.m.dspark.present) {   // the DSpark sizes are checked only when the file holds a DSpark head
        strata_one_set_num(out, "m.drafter.layers", (long long) mf.m.dspark.n_layers);
        strata_one_set_num(out, "m.drafter.block", (long long) mf.m.dspark.block_size);
        strata_one_set_num(out, "m.drafter.inter", (long long) mf.m.dspark.inter);
        strata_one_set_num(out, "m.drafter.markov_rank", (long long) mf.m.dspark.markov_rank);
    }
}

template <class MF>
inline bool guard(const MF& mf, std::FILE* log = stderr) {
    strata_one_facts f = {nullptr, 0, 0};
    rows(mf, &f);
    const int bad = strata_one_guard(&f, kInkSizesGuard, INK_SIZES_GUARD_COUNT, log);
    strata_one_facts_free(&f);
    return bad == 0;
}

}  // namespace ink_one_sizes
