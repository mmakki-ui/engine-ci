// toy_family.hpp - the test family of the host build of unit MAIN (engine/tests/one/e2/MAIN.sh). ASD-STE100. C++17. Test code only: it is not in the engine.
// It is ONE family for the build, as the design says (no registry): the 3 symbols that src/one/one_main.cpp needs are defined here.
// The toy model: V tokens, the next token of the toy is (token + 1) % V. Its KV is paged (kind "kv", bytes_slot 0, 1024 bytes for one position of the format 0);
// it has one more state kind of 64 bytes. It needs the row m.toy.width in the facts (the start check of its accepts call).
// The test reads TOY_ROOM_B (the pool room in bytes) from the environment: the engine reads no variable of that kind (it has no such switch).
#ifndef STRATA_ONE_TOY_FAMILY_HPP
#define STRATA_ONE_TOY_FAMILY_HPP

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/one_admit.hpp"
#include "core/one_family.hpp"
#include "core/one_facts.hpp"
#include "core/one_serve_draft.hpp"   // U2b: the types behind the void* of serve_bind
#include "core/one_serve_keep.hpp"
#include "core/one_trace.hpp"         // TRACE-CORE: TOY_COST feeds the launch counter and the wait clock of the core
#include "../stub/hold_input.hpp"   // the wait for the input lines (the order of the slots must not depend on the load of the host)

namespace toy {

struct Fam {
    strata_family f;
    int V = 0;
    int W = 0;   // the width of one logits row that step writes (TOY_V; unset = V). W < V is a family with a padded vocabulary (m.vocab) and a smaller row (m.vocab_unpadded).
    int opened = 0;
    int slots_opened = 0;
    int commits = 0;
    int binds = 0;       // U2b: the count of the calls of serve_bind
    int fused_calls = 0, forest_calls = 0;   // ID3 U-FUSED: the calls of the working fused_step (TOY_FUSED=2) and of fused_forest (TOY_FUSED_FOREST=1)
    int bind_mode = 0;   // U2b: TOY_BIND: 0 = the member is NULL; 1 = a bind that returns 0; 2 = returns -1 with a text; 3 = returns -1 with no text
    // U13 CORE-SER: TOY_SER = 0 (unset): the toy of before. 1 = the card form "P sessions on one card slot" (the refusals of ink_cuda_backend.cu:1254-1255: a step with 2 sessions, and a step for a slot that
    // is not the bound slot); serve_bind sets the bind hook of the drafter (the bound slot moves, one TOYSER line each). 2 = as 1, but serve_bind sets NO bind hook. 3 = the bind hook, NO refusal (a family that takes 2 sessions in a step).
    // TOY_ADOPT = 1: serve_bind sets Keep::share.adopt to a call that prints TOYADOPT <slot> and takes nothing (the test of the order: slice first, then first_step).
    int ser = 0;
    int adopt = 0;
    // TRACE-CORE TOY_COST = 0 (unset): the toy of before. 1: step feeds the core counters: strata_ot_launch_add(7) and 2 times strata_ot_wait (the host waits of a card family).
    // 2: step writes its OWN LB record with strata_ot_step (the call of ink_trace.h:143; no S field). 3: open starts the trace ring itself with the value of STRATA_ONE_TRACE (a family hub, the form
    // of inkling2/ink_one_hub.h:67), so the call init_main of the one main must return and start no second writer.
    int cost = 0;
    int fail_at = 0;     // TRACE-FIX: TOY_FAIL_STEP = k (unset = 0 = never): the call k of step returns -1 (a fatal fault of the family: the loop ends with exit 1)
    int n_step = 0;      // the count of the calls of step, only with fail_at
    int work = 0;        // ID3 U-WORK: TOY_WORK = 0 (unset): the member work is NULL (the family of before). 1 = the recorder: work prints TOYWORK <slot> <on> <depth>, slot_reset prints TOYRESET <slot>. 2 = as 1, and serve_bind waits for the input lines (the depth of the admits then does not depend on the load of the host).
    int bound = 0;       // the slot that the card holds (the card starts with the session 0, dps2_bound_ = 0 at ink_cuda_backend.cu:2425)
    std::vector<float> lg;
    std::vector<strata_fam_state> spec_rows;
};
inline Fam& fam() { static Fam g; return g; }

inline int accepts(strata_family*, const strata_one_facts* facts, char* why, size_t nwhy) {
    if (strata_one_get_any(facts, "m.toy.width") == nullptr) { std::snprintf(why, nwhy, "m.toy.width"); return 1; }
    return 0;
}
inline int open(strata_family* f, const strata_reader* file, char*, size_t) {
    Fam* g = static_cast<Fam*>(f->self);
    if (file == nullptr || std::strcmp(file->container, "toy") != 0) return -1;
    g->opened = 1;
    if (g->cost == 3) {   // a family hub: the ring starts here, before the one main calls init_main
        const char* tv = std::getenv("STRATA_ONE_TRACE");
        if (strata_ot_init_state(strata_ot_global(), tv, nullptr, nullptr, nullptr, stderr) != 0) return -1;
    }
    return 0;
}
inline void close(strata_family* f) { static_cast<Fam*>(f->self)->opened = 0; }
inline const strata_fam_state* spec(strata_family* f, int* n) {
    Fam* g = static_cast<Fam*>(f->self);
    g->spec_rows.clear();
    strata_fam_state a = {"kv", 0, STRATA_FAM_RB_LENGTH, 0};
    strata_fam_state b = {"toy_state", 64, STRATA_FAM_RB_SNAPSHOT_PER_TOKEN, 1};
    g->spec_rows.push_back(a);
    g->spec_rows.push_back(b);
    *n = (int) g->spec_rows.size();
    return g->spec_rows.data();
}
inline int slot_open(strata_family* f, int) { ++static_cast<Fam*>(f->self)->slots_opened; return 0; }
inline void slot_reset(strata_family* f, int slot) {
    if (static_cast<Fam*>(f->self)->work > 0) { std::printf("TOYRESET %d\n", slot); std::fflush(stdout); }   // ID3 U-WORK: the order of the work call against the slot reset
}
// ID3 U-WORK (ESC-ID3-HOLES section 2, change 1): the optional port call work. The recorder prints one line on stdout (the same stream as the protocol lines: the order of the lines is the order of the calls).
inline void work_rec(strata_family*, int slot, int on, int depth) { std::printf("TOYWORK %d %d %d\n", slot, on, depth); std::fflush(stdout); }
inline int step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
    Fam* g = static_cast<Fam*>(f->self);
    if (g->fail_at > 0 && ++g->n_step == g->fail_at) return -1;
    if ((g->ser == 1 || g->ser == 2) && b->n > 0) {   // the card refusals, with the texts of ink_cuda_backend.cu:1254-1255 (the wrap adds the prefix "forward_batch: ")
        for (int i = 1; i < b->n; ++i)
            if (b->rows[i].slot != b->rows[0].slot) { std::fprintf(stderr, "[ink-one-port] forward_batch: DPS-SER v2: a step with two sessions\n"); return -1; }
        if (b->rows[0].slot != g->bound) { std::fprintf(stderr, "[ink-one-port] forward_batch: DPS-SER v2: no slice change for slot %d\n", b->rows[0].slot); return -1; }
    }
#ifdef STRATA_OT_HAS_STEP_ONE   // a test that builds an OLD main (git archive) with this toy gets an old core with no launch counter and no wait clock: TOY_COST does nothing there
    if (g->cost == 1) {   // TRACE-CORE: 7 device calls and 2 host waits in each step
        strata_ot_launch_add(7);
        strata_ot_wait([] { return 0; });
        strata_ot_wait([] { return 0; });
    } else if (g->cost == 2) {   // TRACE-CORE: a family that writes its own LB record
        strata_ot_step(0, b->n, 0, 1000, 1, 0);
    }
#endif
    int nw = 0;
    for (int i = 0; i < b->n; ++i) if (b->rows[i].want_logits != 0) ++nw;
    g->lg.assign((size_t) nw * (size_t) g->W + 64, 0.0f);   // 64 floats of tail: a core that reads a row at a wrong width reads wrong numbers, not memory that is not there
    int k = 0;
    for (int i = 0; i < b->n; ++i) {
        if (b->rows[i].want_logits == 0) continue;
        g->lg[(size_t) k * (size_t) g->W + (size_t) ((b->rows[i].tok + 1) % g->W)] = 1.0f;
        ++k;
    }
    std::memset(out, 0, sizeof(*out));
    out->logits = g->lg.data();
    out->n_logits = nw;
    return 0;
}
inline int commit(strata_family* f, int, int) { ++static_cast<Fam*>(f->self)->commits; return 0; }
// TOY_SAVE=1 (the test sets it): save and restore work on the 64 byte image of toy_state; unset: they refuse, as before.
inline bool save_on() { const char* v = std::getenv("TOY_SAVE"); return v != nullptr && v[0] == '1'; }
inline int save(strata_family*, int, int64_t, void* image) { if (!save_on()) return -1; if (image != nullptr) std::memset(image, 7, 64); return 0; }
inline int restore(strata_family*, int, int64_t, const void*) { return save_on() ? 0 : -1; }
// TOY_FUSED=1: the family has a fused_step (a stub that is never called: MAIN must refuse it with a paged KV).
inline int fused_step(strata_family*, int, int32_t, int64_t, const strata_dr_budget*, int32_t*, int, int*, int*) { return -1; }
// ID3 U-FUSED (RULING-ID3-UNITS section 3, unit U-FUSED): TOY_FUSED=2 is a WORKING fused_step (the toy model: the next token is (token + 1) % V); TOY_FUSED=1 stays the stub above.
// It emits the anchor chain: max_depth + 1 tokens (at most cap), n_drafted = n_emit - 1. TOY_FUSED_FOREST=1 sets the optional port call fused_forest: the same rule for each row (at most 4 tokens),
// every row runs. The toy has NO chain calls (chain_head, chain_observe, chain_catch_up are NULL): it is the form of a family that has a fused call and no port drafter.
inline int fused_step_work(strata_family* f, int, int32_t anchor_tok, int64_t, const strata_dr_budget* b, int32_t* emit, int cap, int* n_emit, int* n_drafted) {
    Fam* g = static_cast<Fam*>(f->self);
    ++g->fused_calls;
    int n = b != nullptr ? b->max_depth + 1 : 1;
    if (n > cap) n = cap;
    if (n < 0) n = 0;
    for (int i = 0; i < n; ++i) emit[i] = (anchor_tok + 1 + i) % g->V;
    *n_emit = n;
    *n_drafted = n > 0 ? n - 1 : 0;
    return 0;
}
#ifdef STRATA_FAM_FUSED_EMIT   // INT-1: a test that builds an OLD main (git archive) with this toy gets an old core with no fused_forest and no work: the 2 recorders do nothing there
inline int fused_forest(strata_family* f, strata_fam_fused* rows, int n, int* n_run) {
    Fam* g = static_cast<Fam*>(f->self);
    ++g->forest_calls;
    for (int i = 0; i < n; ++i) {
        strata_fam_fused& x = rows[i];
        int k = x.max_emit < 4 ? x.max_emit : 4;
        if (k < 1) k = 1;
        for (int j = 0; j < k; ++j) x.emit[j] = (x.anchor_tok + 1 + j) % g->V;
        x.n_emit = k;
        x.n_drafted = k - 1;
    }
    *n_run = n;
    return 0;
}
#endif
inline int64_t kv_pos_bytes(strata_family*, int fmt, char* why, size_t nwhy) {
    if (fmt == 0) return 1024;
    std::snprintf(why, nwhy, "toy serves the KV format 0 only");
    return -1;
}

// U2b PORT-BIND (RULING-ISEAM-HOLES 1.2): the optional port call serve_bind. The core calls it ONE time, after keep.init and draft.add, before the serve loop starts.
// The toy prints ONE line on stdout (TOYBIND n pfx_step=.. drafters=..) so that the test sees the count, the order against the READY line, and that Keep::cfg is set (keep.init ran before).
inline int serve_bind(strata_family* f, void* keep, void* draft, char* why, size_t nwhy) {
    Fam& g = *static_cast<Fam*>(f->self);
    ++g.binds;
    // U13 FLAKE-FIX: the intake thread has started (one_main.cpp:458) and the loop has not read a line. A toy of the serial form waits until each line of the input is in the queue,
    // so the first step sees all the sessions that the test wrote (no order of slots by the load of the host). Other toy forms (TOY_BIND only) are as before.
    if (g.ser > 0 || g.work == 2) holdin::hold_input();
    if (keep == nullptr || draft == nullptr) { std::snprintf(why, nwhy, "toy: keep or draft is NULL"); return -1; }
    const strata::one::serve::Keep* k = static_cast<const strata::one::serve::Keep*>(keep);
    const strata::one::serve::Draft* d = static_cast<const strata::one::serve::Draft*>(draft);
    std::printf("TOYBIND %d pfx_step=%d drafters=%d\n", g.binds, k->cfg.pfx_step, d->n_drafters());
    std::fflush(stdout);
    if (g.ser == 1 || g.ser == 3) {   // U13: the bind call of the family: the card holds the session of the slot after it (dpsser_bind)
        Fam* gp = &g;
        static_cast<strata::one::serve::Draft*>(draft)->hooks.bind = [gp](int slot) { gp->bound = slot; std::printf("TOYSER bind %d\n", slot); std::fflush(stdout); };
    }
    if (g.adopt != 0) {
        static_cast<strata::one::serve::Keep*>(keep)->share.adopt = [](int slot, const int32_t*, size_t) -> int64_t { std::printf("TOYADOPT %d\n", slot); std::fflush(stdout); return 0; };
    }
    if (g.bind_mode == 2) { std::snprintf(why, nwhy, "toy refuses the bind"); return -1; }
    if (g.bind_mode == 3) return -1;   // no text: the core says "refused"
    return 0;
}

// The family of the build: the V of the toy is the row m.vocab that the test writes (the toy reads it at the first call of accepts through the vocabulary 16).
inline strata_family* make() {
    Fam& g = fam();
    std::memset(&g.f, 0, sizeof(g.f));
    g.V = 16;
    const char* tv = std::getenv("TOY_V");   // the width of one logits row; unset = 16 = the row m.vocab of the test facts
    g.W = tv != nullptr && tv[0] != 0 ? std::atoi(tv) : g.V;
    g.f.accepts = accepts; g.f.open = open; g.f.close = close; g.f.spec = spec; g.f.slot_open = slot_open; g.f.slot_reset = slot_reset;
    g.f.step = step; g.f.commit = commit; g.f.save = save; g.f.restore = restore; g.f.kv_pos_bytes = kv_pos_bytes;
    g.fused_calls = 0; g.forest_calls = 0;
#ifndef TOY_LEGACY_NO_DRAFTER_KIND
    g.f.drafter_kind = "toyd";
#endif
    if (const char* tf = std::getenv("TOY_FUSED")) g.f.fused_step = (tf[0] == '2') ? fused_step_work : fused_step;   // ID3 U-FUSED: "1" (and any other value) = the stub of before; "2" = a working call
#ifdef STRATA_FAM_FUSED_EMIT
    if (std::getenv("TOY_FUSED_FOREST") != nullptr) g.f.fused_forest = fused_forest;
#endif
    const char* tb = std::getenv("TOY_BIND");   // U2b: unset = the member stays NULL (the family of the parent)
    g.bind_mode = tb != nullptr && tb[0] != 0 ? std::atoi(tb) : 0;
    const char* ts = std::getenv("TOY_SER");   // U13: unset = the toy of before
    g.ser = ts != nullptr && ts[0] != 0 ? std::atoi(ts) : 0;
    const char* tc = std::getenv("TOY_COST");   // TRACE-CORE: unset = the toy of before
    g.cost = tc != nullptr && tc[0] != 0 ? std::atoi(tc) : 0;
    const char* tf = std::getenv("TOY_FAIL_STEP");   // TRACE-FIX: unset = no step fails
    g.fail_at = tf != nullptr && tf[0] != 0 ? std::atoi(tf) : 0;
    g.n_step = 0;
    const char* ta = std::getenv("TOY_ADOPT");
    g.adopt = ta != nullptr && ta[0] != 0 ? std::atoi(ta) : 0;
    g.bound = 0;
    const char* tw = std::getenv("TOY_WORK");   // ID3 U-WORK: unset = work stays NULL
    g.work = tw != nullptr && tw[0] != 0 ? std::atoi(tw) : 0;
#ifdef STRATA_FAM_FUSED_EMIT
    if (g.work > 0) g.f.work = work_rec;
#endif
    if (g.bind_mode > 0 || g.ser > 0 || g.adopt > 0 || g.work == 2) g.f.serve_bind = serve_bind;
    g.f.self = &g;
    return &g.f;
}

}  // namespace toy

strata_family* strata_one_family(void) { return toy::make(); }

int strata_one_open_reader(const std::vector<std::string>&, strata_reader* out, std::string*) {
    std::memset(out, 0, sizeof(*out));
    out->container = "toy";
    out->close = [](strata_reader*) {};
    return 0;
}

bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string*) {
    const int64_t MiB = 1048576;
    in->v_clean_b = 15000 * MiB;
    in->free_b = 15000 * MiB;
    const char* room = std::getenv("TOY_ROOM_B");
    *pool_room_b = room != nullptr && room[0] != 0 ? (int64_t) std::strtoll(room, nullptr, 10) : 4 * MiB;
    return true;
}

#endif  // STRATA_ONE_TOY_FAMILY_HPP
