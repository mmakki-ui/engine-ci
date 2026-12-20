#!/bin/bash
# Q4CHAIN.sh - E2 unit Q4CHAIN: host test of the room of the draft chain at a KV block edge (cause table D2-CAUSE-TABLE-r0.md row 10B). ASD-STE100.
# Fault on the card: Qwen4 MTP stops with exit 2 when the prompt length equals a block edge: "[one-fault] QWEN4_FAMILY: chain_head: the head row at position 8192 of slot 0 has no block ...".
# Cause: one_serve_draft.hpp round() proposed (chain_head) BEFORE hooks.prepare grew the slot blocks for the verify window. Fix: round() calls hooks.prepare for anchor .. anchor + depth before the propose.
# The test uses the REAL strata::one::SessionMem (block table), the REAL hooks.prepare = prepare_write, the REAL one_chain and the REAL kind row mtp-q4. The toy family copies the check of qwen4_family_mem.hpp:264-266.
# Cases: 1 prompt length = one block: no fault, drafts offered. 2 prompt length = 2 blocks. 3 no pool room for the chain: no fault, no draft, the log line; the plain pass then stops with 'kv:' as the real plain pass does (one_serve_step.hpp:340).
#  4 prompt inside a block. 5 the pool holds a shorter chain but not depth + 1 rows: the depth goes down and the round still drafts (review minor 2).
# Needs g++ only. Prints PASS Q4CHAIN.
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
O=$(mktemp -d "${TMPDIR:-$HOME}/e2_q4chain.XXXXXX")
trap 'rm -rf "$O"' EXIT
F="-std=c++17 -O1 -Wall -Wextra -Werror -pthread"
INC="-I$S/src/one -I$S/src -I$S/include"
ALIAS="$S/data/one/one-alias.txt"
[ -f "$ALIAS" ] || { echo "FAIL Q4CHAIN: $ALIAS does not exist"; exit 1; }
cat > "$O/profile.txt" <<'EOF'
FORM|one-profile-1
FAMILY|flat-moe|m.n_routed_experts>0
SET|STRATA_ONE_DRAFT_NODES|4|m.drafter.layers>0,m.arch=qwen4exp,r.parallel<=2,r.ctx<=8192|two slots
EOF
cat > "$O/q4chain.cpp" <<'CPP'
#include "core/one_serve_draft.hpp"
#include "core/one_session_mem.hpp"
#include "core/one_sample.hpp"
#include "opt/one_chain.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace sv = strata::one::serve;
namespace sm = strata::one::sample;

static const int kV = 16;
static const int kStop = 15;
static const int kTapShift = 1000;

struct MultiFam {
    strata_family fam;
    int verify_max = 8;
    int max_slots = 4;
    int step_calls = 0;
    int max_batch_n = 0;
    int tap_clobbers = 0;
    int kv_clobbers = 0;
    int head_calls = 0;
    int head_max_n = 0;
    int head_faults = 0;
    strata::one::SessionMem* mem = nullptr;
    int kv_stops = 0;
    int observe_calls = 0;
    int catch_calls = 0;
    std::map<int, std::map<int64_t, int32_t>> kv_tok;
    std::map<int, int64_t> kv_keep;
    std::vector<float> lg;
    std::vector<float> tapbuf;
    const void* tp[1] = {nullptr};

    MultiFam();
};

static MultiFam* mf_of(strata_family* f) { return static_cast<MultiFam*>(f->self); }
static int mf_accepts(strata_family*, const strata_one_facts*, char*, size_t) { return 0; }
static int mf_open(strata_family*, const strata_reader*, char*, size_t) { return 0; }
static void mf_close(strata_family*) {}
static const strata_fam_state* mf_spec(strata_family*, int* n) { *n = 0; return nullptr; }
static int mf_slot_open(strata_family* f, int slot) {
    MultiFam* m = mf_of(f);
    m->kv_tok[slot].clear();
    m->kv_keep[slot] = 0;
    return 0;
}
static void mf_slot_reset(strata_family* f, int slot) {
    MultiFam* m = mf_of(f);
    m->kv_tok[slot].clear();
    m->kv_keep[slot] = 0;
}
static int mf_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
    MultiFam* m = mf_of(f);
    ++m->step_calls;
    if (b->n > m->max_batch_n) m->max_batch_n = b->n;
    // the room of the pass, as the real step does (one_serve_step.hpp:340): prepare_write for each row; a pool that is short stops the pass with 'kv: ...'
    if (m->mem != nullptr) {
        for (int i = 0; i < b->n; ++i) {
            std::string w;
            if (!m->mem->prepare_write(b->rows[i].slot, b->rows[i].pos, 1, nullptr, &w)) { ++m->kv_stops; std::fprintf(stderr, "kv: %s\n", w.c_str()); return -1; }
        }
    }
    int nw = 0;
    for (int i = 0; i < b->n; ++i) {
        const strata_fam_row& r = b->rows[i];
        if (r.slot < 0 || r.slot >= m->max_slots || r.pos < 0) ++m->kv_clobbers;
        if (r.pos < m->kv_keep[r.slot]) ++m->kv_clobbers;
        m->kv_tok[r.slot][r.pos] = r.tok;
        if (r.want_logits) ++nw;
    }
    m->lg.assign(static_cast<size_t>(nw) * kV, 0.0f);
    int k = 0;
    for (int i = 0; i < b->n; ++i) {
        if (!b->rows[i].want_logits) continue;
        float* row = &m->lg[static_cast<size_t>(k) * kV];
        for (int v = 0; v < kV; ++v) row[v] = 0.0f;
        row[(b->rows[i].tok + 1) % kV] = 50.0f;
        ++k;
    }
    m->tapbuf.assign(static_cast<size_t>(b->n), 0.0f);
    for (int i = 0; i < b->n; ++i) {
        m->tapbuf[static_cast<size_t>(i)] = static_cast<float>(b->rows[i].slot * kTapShift + b->rows[i].pos);
    }
    m->tp[0] = m->tapbuf.data();
    std::memset(out, 0, sizeof *out);
    out->logits = m->lg.data();
    out->n_logits = nw;
    if (b->want_taps) {
        out->taps.n_taps = 1;
        out->taps.tap_width = 1;
        out->taps.ptrs = m->tp;
    }
    return 0;
}
static int mf_commit(strata_family* f, int slot, int n_keep) {
    MultiFam* m = mf_of(f);
    if (n_keep < 1) return -1;
    const int64_t keep0 = m->kv_keep[slot];
    for (int k = 0; k < n_keep; ++k) {
        if (m->kv_tok[slot].find(keep0 + k) == m->kv_tok[slot].end()) ++m->kv_clobbers;
    }
    m->kv_keep[slot] = keep0 + n_keep;
    return 0;
}
static int mf_save(strata_family*, int, int64_t, void*) { return -1; }
static int mf_restore(strata_family*, int, int64_t, const void*) { return -1; }
static int mf_head(strata_family* f, const int* slots, const int64_t* pos, const int32_t* tok, int n, int step, int32_t* next) {
    MultiFam* m = mf_of(f);
    ++m->head_calls;
    for (int i = 0; i < n; ++i) {
        // the check of qwen4_family_mem.hpp:264-266: anchor_pos + step > capacity (the blocks of the slot, SessionMem::capacity)
        if (pos[i] + step > m->mem->capacity(slots[i])) {
            ++m->head_faults;
            std::fprintf(stderr, "[one-fault] QWEN4_FAMILY: chain_head: the head row at position %lld of slot %d has no block (the slot holds %lld positions): the verify window is prepared after the propose\n",
                         (long long) (pos[i] + step - 1), slots[i], (long long) m->mem->capacity(slots[i]));
            return -1;
        }
        next[i] = (tok[i] + 1) % kV;
    }
    return 0;
}
static int mf_observe(strata_family* f, int slot, const strata_dr_taps* taps, int64_t p0, int n) {
    MultiFam* m = mf_of(f);
    ++m->observe_calls;
    if (taps == nullptr || taps->n_taps < 1 || taps->ptrs == nullptr || taps->ptrs[0] == nullptr) {
        ++m->tap_clobbers;
        return -1;
    }
    const float* p = static_cast<const float*>(taps->ptrs[0]);
    for (int i = 0; i < n; ++i) {
        const float want = static_cast<float>(slot * kTapShift + (p0 + i));
        if (p[i] != want) ++m->tap_clobbers;
    }
    return 0;
}
static int mf_catch_up(strata_family* f, int, int64_t) {
    ++mf_of(f)->catch_calls;
    return 0;
}

MultiFam::MultiFam() {
    std::memset(&fam, 0, sizeof fam);
    fam.verify_max = verify_max;
    fam.accepts = &mf_accepts;
    fam.open = &mf_open;
    fam.close = &mf_close;
    fam.spec = &mf_spec;
    fam.slot_open = &mf_slot_open;
    fam.slot_reset = &mf_slot_reset;
    fam.step = &mf_step;
    fam.commit = &mf_commit;
    fam.save = &mf_save;
    fam.restore = &mf_restore;
    fam.chain_head = &mf_head;
    fam.chain_observe = &mf_observe;
    fam.chain_catch_up = &mf_catch_up;
    fam.self = this;
}



struct Facts {
    strata_oc_facts f;
    Facts() { strata_oc_facts_init(&f); }
    ~Facts() { strata_oc_facts_free(&f); }
    void s(const char* k, const char* v) { strata_oc_set(&f, k, v); }
};
static int fails = 0;
#define CHECK(c, m) do { if (c) std::printf("ok   %s\n", m); else { std::printf("FAIL %s (line %d)\n", m, __LINE__); ++fails; } } while (0)
static std::string slurp(std::FILE* f) { std::fflush(f); std::rewind(f); std::string s; char b[512]; size_t n; while ((n = std::fread(b, 1, sizeof b, f)) > 0) s.append(b, n); return s; }

struct Result { long long offered = 0, depth_lowerings = 0; int head_faults = 0; int head_calls = 0; int kv_stops = 0; int max_batch = 0; std::string log; bool fatal = false; };

// Match the whole fallback line and reject duplicate fallback reports.
static bool one_fallback(const Result& r, const char* line) {
    const std::string prefix = "[one-drafter] no room for the draft chain";
    const auto pos = r.log.find(prefix);
    return pos != std::string::npos && (pos == 0 || r.log[pos - 1] == '\n') &&
           r.log.find(line, pos) == pos && r.log.find(prefix, pos + 1) == std::string::npos;
}

// One slot, a prompt of prompt_len tokens, blocks of `align` positions, a pool of pool_blocks blocks. The slot holds exactly the blocks of the prompt after the read (as the admit does).
static Result run_case(int prompt_len, int align, int pool_blocks) {
    Result res;
    MultiFam mf;
    mf.max_slots = 1;
    strata::one::SessionMem mem;
    strata::one::SessionMem::Cfg mc;
    mc.align = align; mc.max_slots = 1; mc.fmt = 0;
    for (int f = 0; f < strata::one::kMemFmts; ++f) mc.pos_b[f] = 16;
    mc.room_b = (int64_t) pool_blocks * align * 16;
    std::string why;
    if (!mem.init(mc, &why) || !mem.open_slot(0, 1024, &why) || !mem.ensure(0, prompt_len, &why)) { std::printf("FAIL Q4CHAIN: mem setup: %s\n", why.c_str()); std::exit(1); }
    mf.mem = &mem;
    std::FILE* out = std::tmpfile();
    std::FILE* log = std::tmpfile();
    sv::Slots slots(1, 42);
    sv::StepConfig sc;
    sc.vocab = kV; sc.max_ctx = 1024; sc.chunk = 8; sc.admit_min = 0; sc.anti_loop = false; sc.stop_ids = {kStop};
    sv::Commands cmd(slots, &mf.fam, out, log, 1024);
    sv::Step step(&mf.fam, out, log, sc);
    sv::Draft draft(step, &mf.fam, out, log);
    draft.cfg.max_draft = 3; draft.cfg.head_tree = 8; draft.cfg.head_fused = 8; draft.cfg.forest = 0;
    draft.cfg.tap_elem_bytes = (int) sizeof(float);
    draft.on = true;
    draft.hooks.prepare = [&mem](int slot, int64_t pos0, int n) { std::string w; return mem.prepare_write(slot, pos0, n, nullptr, &w); };   // the hook of one_main.cpp:1083
    Facts fx;
    fx.s("m.n_routed_experts", "256"); fx.s("m.drafter.layers", "1"); fx.s("m.arch", "qwen4exp"); fx.s("m.reserve.m_forest_cap", "8"); fx.s("pair.draft.verify_tok_b", "1024000");
    one_chain::cfg cc;
    cc.max_slots = 1; cc.win_cap = 8; cc.profile_path = getenv("Q4CHAIN_PROFILE"); cc.engine = "toy"; cc.kind = "mtp-q4"; cc.rows_default = 8; cc.per_tok_default = 1000;
    one_chain::chain ch(&mf.fam, &fx.f, cc, log);
    strata_dr_needs fn;
    std::memset(&fn, 0, sizeof fn);
    fn.n_taps = 1; fn.tap_ids[0] = -1; fn.tap_width = 1; fn.tap_positions = STRATA_DR_TAP_STEP;
    fn.kv_kind = STRATA_DR_KV_GROW; fn.kv_bytes_pos = 1024; fn.vocab_size = kV; fn.hidden_size = 64;
    if (ch.open(fn, nullptr) != 0 || ch.on_regime(1, 4096, 1LL << 30) < 0) { std::printf("FAIL Q4CHAIN: chain open\n"); std::exit(1); }
    draft.add(ch.port());
    std::string line = "BGEN 0 8 ";
    for (int i = 0; i < prompt_len; ++i) { line += std::to_string(1 + i % 10); if (i + 1 < prompt_len) line += ","; }
    if (!cmd.handle(line.c_str())) { std::printf("FAIL Q4CHAIN: BGEN\n"); std::exit(1); }
    sv::SchedPlan sched;
    sched.keep = 1;
    for (int iter = 0; iter < 64; ++iter) {
        slots.unpark_all();
        int sole = -1;
        int n = slots.count_active(&sole);
        if (n == 0) break;
        sched.keep_k(slots, n, sole);
        const int r = draft.run(slots, n, sole);
        if (r == sv::kDraftFatal) { res.fatal = true; break; }
        if (r == sv::kDraftNo) {
            if (step.run_pass(slots, n) != 0) { res.fatal = true; break; }
            draft.after_pass(slots, step.last_slots());
        }
    }
    res.depth_lowerings = draft.depth_lowerings;
    res.offered = draft.offered; res.head_faults = mf.head_faults; res.head_calls = mf.head_calls; res.kv_stops = mf.kv_stops; res.max_batch = mf.max_batch_n; res.log = slurp(log);
    std::fclose(out); std::fclose(log);
    return res;
}

int main() {
    setenv("STRATA_ONE_DRAFTER", "mtp-q4", 1);
    { const int sr[sm::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64}; sm::serve_rows_set(sr); }
    // 1 the prompt ends on the block edge (16 tokens, blocks of 16): the head row at position 16 has no block before the fix
    { const Result r = run_case(16, 16, 64);
      CHECK(!r.fatal, "case 1: no fatal");
      CHECK(r.depth_lowerings == 0, "case 1: full room and the request limit do not count as KV depth reductions");
      CHECK(r.log.find("chain_head failed") == std::string::npos && r.log.find("[one-drafter] FAULT") == std::string::npos, "case 1: no [one-drafter] FAULT line (the base has: chain_head failed at step 1)");
      CHECK(r.head_faults == 0, "case 1: the family check anchor_pos + step > capacity never fires");
      CHECK(r.head_calls > 0 && r.offered > 0, "case 1: the chain ran and drafts were offered"); }
    // 2 two blocks
    { const Result r = run_case(32, 16, 64);
      CHECK(r.head_faults == 0 && r.log.find("[one-drafter] FAULT") == std::string::npos && r.offered > 0, "case 2: prompt of 2 blocks: no fault, drafts offered"); }
    // 3 no pool room (the pool holds exactly the blocks of the prompt): no fault, no draft, one log line, the request still ends
    { const Result r = run_case(16, 16, 1);
      CHECK(r.head_faults == 0 && r.log.find("[one-drafter] FAULT") == std::string::npos, "case 3: no pool room: no draft fault");
      CHECK(r.fatal && r.kv_stops == 1, "case 3: the plain pass stops with the kv error, as the real plain pass does (the draft path does not hide it)");
      CHECK(r.offered == 0 && r.head_calls == 0, "case 3: no draft was offered, chain_head was not called");
      CHECK(one_fallback(r, "[one-drafter] no room for the draft chain of slot 0 (pos 16, first depth 3, last depth tried 1): a plain pass\n"),
            "case 3: exactly one plain pass at pos 16, first depth 3, last depth tried 1");
      CHECK(r.depth_lowerings == 0, "case 3: failed retries do not count as a depth reduction"); }
    // 4 a prompt inside a block (10 of 16): unchanged
    { const Result r = run_case(10, 16, 64);
      CHECK(r.head_faults == 0 && r.offered > 0, "case 4: prompt inside a block: drafts offered"); }
    // 5 the prompt of 30 tokens, blocks of 16, a pool of 2 blocks: the rows 30..31 fit (depth 1), the rows 30..33 (depth + 1 = 4) do not. Before review minor 2 the round was a plain pass; now it drafts with a shorter chain.
    { const Result r = run_case(30, 16, 2);
      CHECK(r.head_faults == 0 && r.log.find("[one-drafter] FAULT") == std::string::npos, "case 5: the shorter chain: no fault");
      CHECK(r.offered > 0 && r.head_calls > 0, "case 5: the round drafts with a shorter chain, not a plain pass");
      CHECK(r.depth_lowerings == 1 && r.offered == 1, "case 5: depth 3 to 1 counts once and offers one token");
      CHECK(one_fallback(r, "[one-drafter] no room for the draft chain of slot 0 (pos 32, first depth 3, last depth tried 1): a plain pass\n"),
            "case 5: only the later round at pos 32 falls back, first depth 3, last depth tried 1"); }
    if (fails != 0) { std::printf("FAIL Q4CHAIN: %d checks\n", fails); return 1; }
    return 0;
}
CPP
g++ $F $INC "$O/q4chain.cpp" -o "$O/q4chain" || { echo "FAIL Q4CHAIN: build"; exit 1; }
Q4CHAIN_PROFILE="$O/profile.txt" STRATA_ONE_ALIAS="$ALIAS" "$O/q4chain" 2>"$O/stderr.txt" || { cat "$O/stderr.txt"; exit 1; }
echo "PASS Q4CHAIN"
