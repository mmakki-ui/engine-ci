// ink_flow.hpp - unit U9 INK-FLOW (desk/qwen4/plan/rulings/CORE-REDESIGN-14dec.md row U9). ASD-STE100. Host header, C++17, no device type.
// The visit of the staged chunks of Inkling2: the experts that go to the card through the 2 stage buffers (the ping-pong prefill path of
// launch_ink_moe_hybrid, and T1STAGE). It is driver B of the core (core/one_tier.hpp, tier::FlowState) with the slot form BUFFERS: the bodies of
// a chunk go into one buffer at the offsets of one_stage::chunk, the chunk c goes to buffer c % 2, the batch is the chunk, the copy window is the
// chunk that computes and the next one. This file holds no rule of its own: the slot, the offset, the batch and the window are the core's.
// The card (ink_hybrid.cuh) gives 5 calls; each returns false (with err) for a fault of the card:
//   head(ci, buf, ch)              first body of chunk ci: the buffer buf is free (wait for the last compute that read it), the table of the buffer is cleared,
//                                  and the reads that the chunk needs (the cold store) are started
//   body(ci, buf, j, e, off)       body j of the chunk (expert e) into the buffer at the byte offset off, and its row of the table
//   tail(ci, buf, ch)              last body of chunk ci: the table and the event of the copy are sent
//   resident()                     the experts that are already on the card (once, after the first chunk is copied and before the first compute)
//   compute(ci, buf)               the dispatch of the chunk from its buffer, after the event of its copy; the event of its end is recorded
// The order is the order of the parent loop (ink_hybrid.cuh at 7236b851, launch_ink_moe_t1stage and launch_ink_moe_hybrid): chunk 0, resident, then for each
// chunk ci: the copy of chunk ci + 1 (into the other buffer), then compute(ci). Test: tests/one/e4/INK-FLOW.sh (the call log equals the parent loop).
#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "../one/core/one_stage_plan.hpp"
#include "../one/core/one_tier.hpp"

namespace ink_flow {

struct Item : strata::one::tier::FlowItem {};

namespace detail {
using State = strata::one::tier::FlowState<Item>;

// The port of driver B: the copy hook (hook "copy form of a matrix": the card copies a body) and the batch hook (the compute of a chunk). The other calls do nothing.
template <class Card>
struct Port : strata::one::tier::FlowPortNop {
    Port(Card& c, State& s, const std::vector<one_stage::Chunk>& ch) : card(c), st_(s), chunks(ch) {}
    Card& card;
    State& st_;
    const std::vector<one_stage::Chunk>& chunks;

    bool copy_in(Item&, size_t, std::string& err) {
        const size_t i = st_.n_dma;   // the body that is copied now
        const size_t ci = st_.chunk_at(i);
        const int buf = static_cast<int>(st_.slot(i));
        const one_stage::Chunk& ch = chunks[ci];
        const size_t j = i - (ci == 0 ? 0 : st_.buf_end[ci - 1]);
        if (st_.chunk_head(i) && !card.head(ci, buf, ch, err)) return false;
        if (!card.body(ci, buf, j, ch.eids[j], st_.offset(i), err)) return false;
        if (st_.chunk_tail(i) && !card.tail(ci, buf, ch, err)) return false;
        return true;
    }
    bool batch(size_t i0, size_t, std::string& err) {
        return card.compute(st_.chunk_at(i0), static_cast<int>(st_.slot(i0)), err);
    }
};
}  // namespace detail

// A card made of 5 lambdas (the family keeps the text of its parent loop in them). Each lambda returns bool, and takes the arguments of the call of the same name.
template <class H, class B, class T, class R, class C>
struct LambdaCard {
    H h;
    B b;
    T t;
    R r;
    C c;
    bool head(size_t ci, int buf, const one_stage::Chunk& ch, std::string& err) { return h(ci, buf, ch, err); }
    bool body(size_t ci, int buf, size_t j, int e, size_t off, std::string& err) { return b(ci, buf, j, e, off, err); }
    bool tail(size_t ci, int buf, const one_stage::Chunk& ch, std::string& err) { return t(ci, buf, ch, err); }
    bool resident(std::string& err) { return r(err); }
    bool compute(size_t ci, int buf, std::string& err) { return c(ci, buf, err); }
};
template <class H, class B, class T, class R, class C>
inline LambdaCard<H, B, T, R, C> make_card(H h, B b, T t, R r, C c) {
    return LambdaCard<H, B, T, R, C>{std::move(h), std::move(b), std::move(t), std::move(r), std::move(c)};
}

// One visit of layer il: the chunks (one_stage::chunk) in order. No chunk: only the resident call. err: the text of the first fault.
template <class Card>
inline bool run(Card& card, int il, const std::vector<one_stage::Chunk>& chunks, std::string& err) {
    if (chunks.empty()) return card.resident(err);
    detail::State st;
    for (const one_stage::Chunk& ch : chunks)
        for (const int e : ch.eids) st.push_item(il, 0, 0, e, 0);
    st.set_buffers(2, chunks);
    st.spec_k = 0;
    st.spec_il = il;
    st.spec_begin = 0;
    detail::Port<Card> pt(card, st, chunks);
    st.ring_n = 1;   // the first copy is chunk 0 only: the parent copies chunk 1 after the resident call
    const bool first = st.pump(pt, err);
    st.ring_n = 2;
    if (!first) return false;
    if (!card.resident(err)) return false;
    const std::vector<int> none;
    return st.layer(pt, 0, il, 0, none, err);
}

}  // namespace ink_flow
