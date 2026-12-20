#!/bin/bash
# G4A-E1E2.sh - targeted host tests for E1 (one_serve_draft fused_handles_room1) and E2 (one_trace/one_serve_step prefill vs decode store/lane separation). ASD-STE100.
# Needs g++, gcc, python3 (no CUDA card, no box). Scratch stays under TMPDIR (set by caller, never /tmp).
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
C="$S/src/one/core"
O=$(mktemp -d "${TMPDIR:-$HOME}/g4a_e1e2_test.XXXXXX") || exit 2
trap 'rm -rf "$O"' EXIT
N=0
bad() { echo "G4A-E1E2: $*"; N=$((N + 1)); }

# ---- T1: C11 compile check of one_trace.hpp with strata_ot_prefill_set ----
cat > "$O/c11_prefill.c" <<'C'
#define _POSIX_C_SOURCE 200809L
#include "one_trace.hpp"
int main(void) {
    if (strata_ot_on()) {
        int prev = strata_ot_prefill_set(1);
        strata_ot_store_add(1000LL, 4096LL, 1LL, 2LL);
        strata_ot_lane_wait_add(5000LL);
        (void) strata_ot_prefill_set(prev);
    }
    return 0;
}
C
if ! gcc -std=c11 -Wall -Wextra -Werror -Wc++-compat -I "$C" "$O/c11_prefill.c" -o "$O/c11_prefill" > "$O/c11.err" 2>&1; then
    bad "T1 C11 compile failed: $(tr '\n' ' ' < "$O/c11.err" | cut -c1-240)"
else
    "$O/c11_prefill" || bad "T1 C11 run failed"
fi

# ---- T2: E1 Draft::run fused_handles_room1 (default false vs true, greedy vs non-greedy) ----
cat > "$O/e1_test.cpp" <<'CPP'
#include "one_serve_draft.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

namespace sv = strata::one::serve;

struct Mock {
    int fused_calls = 0;
    int last_depth = -1;
    int last_nodes = -1;
    int room1_fused_calls = 0;
    int step_calls = 0;
    std::vector<float> lg;
    std::vector<uint8_t> fin;
    int32_t tok = 5;
};

static int m_ok(strata_family*, const strata_one_facts*, char*, size_t) { return 0; }
static int m_open(strata_family*, const strata_reader*, char*, size_t) { return 0; }
static void m_close(strata_family*) {}
static const strata_fam_state* m_spec(strata_family*, int* n) { *n = 0; return nullptr; }
static int m_slot_open(strata_family*, int) { return 0; }
static void m_slot_reset(strata_family*, int) {}
static int m_commit(strata_family*, int, int) { return 0; }
static int m_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
    Mock* m = static_cast<Mock*>(f->self);
    ++m->step_calls;
    m->lg.assign(static_cast<size_t>(b->n) * 16, 0.0f);
    m->fin.assign(static_cast<size_t>(b->n), 1);
    for (int i = 0; i < b->n; ++i) m->lg[static_cast<size_t>(i) * 16 + 5] = 10.0f;
    out->logits = m->lg.data();
    out->finite = m->fin.data();
    out->tok = nullptr;
    out->taps.n_taps = 0;
    return 0;
}
static int m_fused(strata_family* f, int, int32_t, int64_t, const strata_dr_budget* b, int32_t* emit, int cap, int* n_emit, int* n_drafted) {
    Mock* m = static_cast<Mock*>(f->self);
    ++m->fused_calls;
    m->last_depth = b->max_depth;
    m->last_nodes = b->max_nodes;
    if (b->max_depth == 0) ++m->room1_fused_calls;
    if (cap < 1) return -1;
    emit[0] = m->tok;
    *n_emit = 1;
    *n_drafted = 0;
    return 0;
}

static void run_case(bool handles_room1, float temp, int want_room1_fused, int want_draft_rc) {
    Mock mk;
    strata_family fam;
    std::memset(&fam, 0, sizeof fam);
    fam.self = &mk;
    fam.accepts = m_ok; fam.open = m_open; fam.close = m_close; fam.spec = m_spec;
    fam.slot_open = m_slot_open; fam.slot_reset = m_slot_reset; fam.step = m_step;
    fam.commit = m_commit; fam.fused_step = m_fused;

    sv::StepConfig sc;
    sc.vocab = 16; sc.max_ctx = 128; sc.chunk = 8; sc.stop_ids = {15};
    FILE* sink = std::fopen("/dev/null", "wb");
    sv::Step step(&fam, sink, sink, sc);
    sv::Draft draft(step, &fam, sink, sink);
    draft.on = true;
    draft.cfg.max_draft = 4;
    draft.cfg.head_tree = 8;
    draft.cfg.head_fused = 8;
    draft.cfg.forest = 0;
    draft.cfg.allow_fused = true;
    draft.cfg.fused_handles_room1 = handles_room1;

    sv::Slots slots(1, 0ULL);
    sv::Req& rq = slots[0];
    rq.active = true;
    rq.slot = 0;
    rq.is_solo = true;
    rq.prompt_ids = {1, 2, 3};
    rq.prompt_len = 3;
    rq.prefill_pos = 3;
    rq.cur_pos = 3;
    rq.next_tok = 4;
    rq.max_new = 5;
    rq.generated = 4;   // room() == 1
    rq.s.temperature = temp;
    assert(rq.decoding() && rq.room() == 1);

    const int rc = draft.run(slots, 1, 0);
    assert(rc == want_draft_rc);
    assert(mk.room1_fused_calls == want_room1_fused);
    if (want_room1_fused) {
        assert(mk.last_depth == 0 && mk.last_nodes == 1);
        assert(!rq.active && rq.generated == 5);
    } else {
        assert(mk.fused_calls == 0);
        assert(rq.active && rq.generated == 4);
    }
    std::fclose(sink);
}

int main() {
    run_case(false, 0.0f, 0, sv::kDraftNo);    // default preserves kRoundMin=2 (TQ-HOLD contract)
    run_case(true,  0.0f, 1, sv::kDraftDone);  // opt-in enters fused_step at room==1 with max_depth=0
    run_case(true,  0.7f, 0, sv::kDraftNo);    // non-greedy still falls back to plain
    std::puts("T2 ok: E1 fused_handles_room1 verified (default=0, opt-in greedy=1 max_depth=0, non-greedy=0)");
    return 0;
}
CPP
if ! g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -I "$S/src" -I "$C" -I "$S/include" "$O/e1_test.cpp" -o "$O/e1_test" > "$O/e1.err" 2>&1; then
    bad "T2 e1_test compile failed: $(tr '\n' ' ' < "$O/e1.err" | cut -c1-240)"
else
    "$O/e1_test" || bad "T2 e1_test run failed"
fi

# ---- T3: E2 prefill vs decode separation in one_trace.hpp + real ExpertStoreT + Step::run_pass ----
cat > "$O/e2_test.cpp" <<'CPP'
#include "one_serve.hpp"
#include "one_store.hpp"
#include "one_trace.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace sv = strata::one::serve;
using Store = strata::one::ExpertStoreT<strata::one::os::StoreOs, strata::one::IoQueueT<>>;

struct StepProbe {
    int last_in_prefill = -1;
    std::vector<float> lg;
    std::vector<uint8_t> fin;
};
static int p_ok(strata_family*, const strata_one_facts*, char*, size_t) { return 0; }
static int p_open(strata_family*, const strata_reader*, char*, size_t) { return 0; }
static void p_close(strata_family*) {}
static const strata_fam_state* p_spec(strata_family*, int* n) { *n = 0; return nullptr; }
static int p_slot_open(strata_family*, int) { return 0; }
static void p_slot_reset(strata_family*, int) {}
static int p_commit(strata_family*, int, int) { return 0; }
static int p_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
    StepProbe* p = static_cast<StepProbe*>(f->self);
    p->last_in_prefill = strata_ot_global()->in_prefill;
    int nw = 0;
    for (int i = 0; i < b->n; ++i) if (b->rows[i].want_logits) ++nw;
    p->lg.assign(static_cast<size_t>(nw) * 16, 0.0f);
    p->fin.assign(static_cast<size_t>(nw), 1);
    for (int i = 0; i < nw; ++i) p->lg[static_cast<size_t>(i) * 16 + 3] = 9.0f;
    out->n_logits = nw;
    out->logits = p->lg.data();
    out->finite = p->fin.data();
    out->tok = nullptr;
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const std::string bin_path = argv[1];
    const std::string trace_base = argv[2];
    assert(strata_ot_init_state(strata_ot_global(), trace_base.c_str(), "2", "1024", "0", stderr) == 0);

    const size_t mat_b = 4096;
    const int n_exp = 4;
    {
        FILE* fp = std::fopen(bin_path.c_str(), "wb");
        assert(fp != nullptr);
        std::vector<uint8_t> buf((size_t) n_exp * 3 * mat_b, 0x33u);
        std::fwrite(buf.data(), 1, buf.size(), fp);
        std::fclose(fp);
    }
    auto pfd = strata::one::os::open_par(bin_path);
    auto dfd = strata::one::os::open_direct(bin_path);
    if (dfd == strata::one::os::kBadFd) dfd = strata::one::os::open_par(bin_path);

    Store::LayerGeo g;
    g.n_exp = n_exp;
    for (int r = 0; r < 3; ++r) {
        g.file[r] = 0;
        g.off[r] = (uint64_t) r * (uint64_t) n_exp * mat_b;
        g.stride[r] = mat_b; g.bytes[r] = mat_b;
        g.tr[r] = (uint64_t) r * (mat_b + Store::kSlack);
    }
    g.blob = g.tr[2] + mat_b;
    Store::Cfg cfg;
    cfg.threads = 2; cfg.budget_bytes = 256ull << 20; cfg.floor_bytes = 0; cfg.reserve = 2;
    Store st;
    assert(st.init(cfg, {g}, {dfd}, {pfd}));

    // Req 1: pure prefill -> prefill_store_* & prefill_lane_wait_* ONLY (decode fields omitted).
    {
        int prev = strata_ot_prefill_set(1);
        std::vector<char> ok; std::vector<int> sl;
        int e0 = 0;
        st.begin(0, &e0, 1, ok, sl);
        assert(st.wait_slots(sl, ok, 0, 1) && ok[0]);
        st.release(0, &e0, 1, ok);
        strata_ot_lane_wait_add(33000000LL);
        strata_ot_prefill_set(prev);
        strata_ot_request_end(1, 31);
    }

    // Req 2: prefill + decode separated in the same request.
    {
        int prev = strata_ot_prefill_set(1);
        std::vector<char> ok; std::vector<int> sl;
        int e1 = 1;
        st.begin(0, &e1, 1, ok, sl);
        assert(st.wait_slots(sl, ok, 0, 1) && ok[0]);
        st.release(0, &e1, 1, ok);
        strata_ot_lane_wait_add(25000000LL);
        strata_ot_prefill_set(prev);

        int e0 = 0;
        st.begin(0, &e0, 1, ok, sl);
        assert(st.wait_slots(sl, ok, 0, 1) && ok[0]);
        st.release(0, &e0, 1, ok);
        strata_ot_lane_wait_add(14000000LL);
        strata_ot_request_end(10, 50);
    }

    // Req 3: decode only -> byte-compatible LS (no prefill_* fields).
    {
        strata_ot_lane_wait_add(7000000LL);
        strata_ot_request_end(5, 10);
    }

    // Req 4: Step::run_pass with wave_on=false marks pure prefill as in_prefill=1 and decode as in_prefill=0.
    {
        const int sr[strata::one::sample::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64};
        strata::one::sample::serve_rows_set(sr);
        StepProbe pr;
        strata_family fam;
        std::memset(&fam, 0, sizeof fam);
        fam.self = &pr;
        fam.accepts = p_ok; fam.open = p_open; fam.close = p_close; fam.spec = p_spec;
        fam.slot_open = p_slot_open; fam.slot_reset = p_slot_reset; fam.step = p_step; fam.commit = p_commit;
        sv::StepConfig sc;
        sc.vocab = 16; sc.max_ctx = 128; sc.chunk = 8; sc.stop_ids = {15};
        FILE* sink = std::fopen("/dev/null", "wb");
        sv::Step step(&fam, sink, sink, sc);
        sv::Slots slots(1, 0ULL);
        sv::Req& rq = slots[0];
        rq.active = true; rq.slot = 0; rq.is_solo = true;
        rq.prompt_ids = {1, 2, 3, 4}; rq.prompt_len = 4; rq.prefill_pos = 0; rq.max_new = 4;
        assert(step.run_pass(slots, 1) == 0);
        assert(pr.last_in_prefill == 1);
        assert(strata_ot_global()->in_prefill == 0);
        assert(rq.decoding());
        assert(step.run_pass(slots, 1) == 0);
        assert(pr.last_in_prefill == 0);
        assert(strata_ot_global()->in_prefill == 0);
        std::fclose(sink);
    }

    strata_ot_close(strata_ot_global());
    strata::one::os::close_fd(dfd);
    strata::one::os::close_fd(pfd);
    return 0;
}
CPP
if ! g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I "$S/src" -I "$C" -I "$S/include" "$O/e2_test.cpp" -o "$O/e2_test" > "$O/e2.err" 2>&1; then
    bad "T3 e2_test compile failed: $(tr '\n' ' ' < "$O/e2.err" | cut -c1-240)"
else
    mkdir -p "$O/run"
    ( cd "$O/run" && "$O/e2_test" "$O/exp.bin" "$O/run/1" > "$O/run/out.txt" 2> "$O/run/err.txt" ) || bad "T3 e2_test run failed: $(cat "$O/run/err.txt")"
    python3 -I -B - "$O/run" "$S/.." <<'PY' || bad "T3 assertions failed"
import glob, json, sys
run_dir, repo = sys.argv[1], sys.argv[2]
sys.path.insert(0, f"{repo}/tools/one/gates/KITAB")
import kitab_score

ls = [json.loads(l) for f in glob.glob(f"{run_dir}/*.jsonl") for l in open(f) if json.loads(l).get("tp") == "LS"]
assert len(ls) == 3, f"expected 3 LS lines, got {len(ls)}"
r1, r2, r3 = ls
# Req 1: pure prefill -> decode fields omitted, prefill fields present
for k in ("store_wait_ms", "store_misses", "lane_wait_ms"):
    assert k not in r1, f"Req 1 must omit decode field {k}: {r1}"
assert r1["prefill_store_misses"] == 1 and abs(r1["prefill_lane_wait_ms"] - 33.0) < 0.01, r1
# Req 2: both present and strictly separated
assert r2["prefill_store_misses"] == 1 and r2["store_hits"] == 1 and r2["store_misses"] == 0, r2
assert abs(r2["prefill_lane_wait_ms"] - 25.0) < 0.01 and abs(r2["lane_wait_ms"] - 14.0) < 0.01, r2
# Req 3: decode only -> no prefill fields
assert "prefill_store_wait_ms" not in r3 and "prefill_lane_wait_ms" not in r3, r3
assert abs(r3["lane_wait_ms"] - 7.0) < 0.01 and r3["lane_wait_n"] == 1, r3
# Verify kitab_score.ls_store_values skips Req 1 prefill store_wait_ms
sv = kitab_score.ls_store_values(run_dir, [])
assert sv["store_words"] == 10, f"expected store_words=10 (Req 1 excluded), got {sv}"
print(f"T3 ok: Req1 prefill-only, Req2 split (pf_m=1 dec_h=1), Req3 byte-compat, kitab store_words={sv['store_words']}")
PY
fi

[ "$N" = 0 ] || { echo "FAIL G4A-E1E2 $N"; exit 1; }
echo "PASS G4A-E1E2"
