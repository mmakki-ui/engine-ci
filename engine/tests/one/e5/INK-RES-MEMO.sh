#!/bin/bash
# INK-RES-MEMO.sh - host test for FIX-INK-RESERVE-MEMO (merge review 18 Dec 2026, rank 15, round 3; Fable ruling INKRESTORE section 2). ASD-STE100.
# ONE memo and ONE test (reserve_covered) serve the step entry (reserve_checkpoint) and the restore entry (reserve_before_restore). res_ck_last is gone.
# RED then GREEN: 2 sessions in 2 buckets, a step between the restores, 40 slice changes. Base: 40 plans or more. Branch: at most 2.
# The test drives the two real entries of ink_kv_ops.cuh and counts the plans. It does not need the new symbols, so it runs on the base file and fails there by behavior.
# S2 ITEM ink: t3.cpp drives the REAL ensure_reserve_before_step and reserve_presize_logits (extracted from the file) with the REAL memo functions. Only the inputs are stubs:
#   reserve_state, one_plan::plan_reserve_rise, demote_chunks, live_reserve_row, reserve_live_set, the card read and the logit rows. The demote guard (res_plan_vf = -1 after a demote) and the dyn check of the covered-restore presize now fail by behavior.
# Needs g++ and python3 only (no CUDA, no card). INK_KVOPS=<file> tests another copy of the file (use the file of one/cfix-base for the red run).
# Prints PASS INK-RES-MEMO and exits 0.
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../../.." && pwd)
KVOPS="${INK_KVOPS:-$E/src/inkling2/cuda/ink_kv_ops.cuh}"
SCRATCH="${INK_RES_TMP:-$HOME}"
case "$SCRATCH" in /tmp|/tmp/*) echo "FAIL INK-RES-MEMO: INK_RES_TMP must not be under /tmp"; exit 2 ;; esac
T=$(mktemp -d "$SCRATCH/.ink-res-memo.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL INK-RES-MEMO: $*"; exit 1; }
[ -f "$KVOPS" ] || fail "missing $KVOPS"

python3 -I -B - "$KVOPS" "$T/fn.inc" "$T/members.inc" "$T/events.txt" "$T/real.inc" <<'PY' || fail "extract failed"
import sys, re
lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
def fn(sig):
    i0 = next((i for i, l in enumerate(lines) if sig in l and "{" in l), None)
    if i0 is None:
        raise RuntimeError("missing " + sig)
    depth = 0; started = False; out = []
    for j in range(i0, len(lines)):
        out.append(lines[j])
        for ch in lines[j]:
            if ch == "{": depth += 1; started = True
            elif ch == "}": depth -= 1
        if started and depth == 0:
            return "\n".join(out)
    raise RuntimeError("unterminated " + sig)
def fn_opt(sig):
    try:
        return fn(sig)
    except RuntimeError:
        return ""
opt = [fn_opt(s) for s in ("int reserve_target(", "bool reserve_covered(", "void reserve_memo_set(")]
clear = fn_opt("void reserve_memo_clear(") or "    void reserve_memo_clear() {}   // the base file has no memo"
open(sys.argv[2], "w").write("\n".join(opt) + "\n" + clear + "\n" + fn("void reserve_checkpoint(") + "\n" + fn("int reserve_before_restore(") + "\n")
open(sys.argv[5], "w").write(fn("int ensure_reserve_before_step(") + "\n" + fn("void reserve_presize_logits(") + "\n")
mem = [l for l in lines if re.match(r"\s+(int|int64_t|bool)\s+res_(?:(?:n|ck|held)_last|m_\w+|plan_vf)\b", l)]
if not any("res_plan_vf" in l for l in mem):
    mem.append("    int64_t res_plan_vf = -1;   // the base file and the first branch commit have no such member")
mem.append(fn_opt("enum class ReserveEntry") or "    enum class ReserveEntry { Step, Restore, Rise };")
open(sys.argv[3], "w").write("\n".join(mem) + "\n")
# TEXT CHECK ONLY: each event that changes the card room calls reserve_memo_clear (the body of the function holds the call).
ev = []
for sig in ("bool kv_move(", "int demote_chunks(", "int promote_chunks(", "int promote_within_budget(", "bool tm1_reset(", "void reserve_anchor(", "void reserve_session_change(", "void on_reset("):
    ev.append(("%-30s %s" % (sig, "CLEARS" if "reserve_memo_clear()" in fn(sig) else "NO-CLEAR")))
open(sys.argv[4], "w").write("\n".join(ev) + "\n")
PY

cat > "$T/t.cpp" <<'EOF'
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstddef>
typedef int cudaError_t;
static const cudaError_t cudaSuccess = 0;
static size_t g_vfree = 1000000;
static int g_mem_calls = 0;
[[maybe_unused]] static cudaError_t ink_cuda_mem_info(size_t* vf, size_t* vt, int) { ++g_mem_calls; *vf = g_vfree; *vt = 1u << 30; return 0; }
namespace one_admit { struct WorkReserveRow { int64_t row_b = 0; bool is_data = false; bool dyn = false; }; }
namespace ink_one_rows {
inline int e2_align_tokens() { return 512; }
inline int e2_reserve_tokens() { return 256; }
inline one_admit::WorkReserveRow live_reserve_row() { one_admit::WorkReserveRow r; r.dyn = true; return r; }   // t.cpp: the reserve is dynamic. t3.cpp covers dyn false.
}
static int g_fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fails; std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } else { std::printf("ok   "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)
struct Ops {
    bool res_ready = true; int state = 2; struct { int mode = 0; } test;
    int max_ctx = 1 << 20;
    struct { int primary_gpu = 0; int64_t chunks = 4; int64_t e2_res_chunks() const { return chunks; } } m;
    struct { int kv_dev_ctx = 4096; } r;
    int plans = 0; int last_s = -1; int64_t last_c = -1;
    int live_sets = 0;
    int presizes = 0; int last_pre = -1;
    bool g_demote = false;   // the stub plan demotes slabs: it returns done > 0
#include "members.inc"
    // The stub plan does what the real ensure_reserve_before_step does for the memo: it writes the live state, it presizes the logits, and it keeps the free bytes of its own read (no mem_info call).
    int ensure_reserve_before_step(int s, int64_t c, int64_t = 0, ReserveEntry = ReserveEntry::Step) {
        ++plans; last_s = s; last_c = c;
        res_plan_vf = -1;
        reserve_live_set(s, c);
        reserve_presize_logits(s);
        if (g_demote) return 1;
        res_plan_vf = static_cast<int64_t>(g_vfree);
        return 0;
    }
    void reserve_live_set(int, int64_t) { ++live_sets; }
    void reserve_presize_logits(int s) { ++presizes; last_pre = s; }
#include "fn.inc"
};
int main() {
    { // THE CASE OF THE REVIEWER: 2 sessions in 2 buckets, a step between the restores, 40 slice changes.
      g_vfree = 1000000;
      Ops o; o.res_n_last = 2;
      for (int i = 0; i < 20; ++i) {
          o.reserve_before_restore(2, 8842);     // session A
          o.reserve_checkpoint(12000);           // a decode step between the restores
          o.reserve_before_restore(2, 12000);    // session B (a larger bucket)
          o.reserve_checkpoint(12000);
      }
      std::printf("INFO 40 slice changes, 40 steps: %d plans\n", o.plans);
      CHECK(o.plans <= 2, "2 sessions, a step between the restores, 40 slice changes: at most 2 plans (plans=%d; the base gives 40 or more)", o.plans);
    }
    { // after a reset to 1 session, the next plan uses 1 session
      g_vfree = 1000000;
      Ops o; o.res_n_last = 2;
      o.reserve_before_restore(2, 8842);
      CHECK(o.plans == 1 && o.last_s == 2, "2 sessions: first plan uses 2 (plans=%d s=%d)", o.plans, o.last_s);
      o.reserve_memo_clear();   // the reset of a session
      o.res_n_last = 1;         // the live count that reserve_session_change gives
      o.reserve_before_restore(1, 8842);
      CHECK(o.plans == 2 && o.last_s == 1, "after the reset to 1 session the next plan uses 1 session (plans=%d s=%d)", o.plans, o.last_s);
      o.reserve_checkpoint(8842);
      CHECK(o.last_s == 1, "the step entry plans with 1 session (s=%d)", o.last_s);
      // control: without the clear, the memo of 2 sessions covers a call with 1 session, so the next plan would keep the stale count of 2.
      Ops c; c.res_n_last = 2;
      c.reserve_before_restore(2, 8842);
      c.res_n_last = 1;
      c.reserve_before_restore(1, 8842);
      CHECK(c.plans == 1 && c.last_s == 2, "control: no clear after the reset: no new plan, the stale count stays (plans=%d s=%d)", c.plans, c.last_s);
    }
    { // the max stays: a restore for more sessions than res_n_last plans with the larger count
      g_vfree = 1000000;
      Ops o; o.res_n_last = 1;
      o.reserve_before_restore(3, 8842);
      CHECK(o.last_s == 3, "restore S_new 3 above res_n_last 1: the plan uses 3 (s=%d)", o.last_s);
    }
    { // the rounding minor: the same bucket (need / align) but a target above the last target must plan
      g_vfree = 1000000;
      Ops o; o.res_n_last = 1;
      o.reserve_before_restore(1, 8576);   // need 8832, target 9216, bucket 17
      o.reserve_before_restore(1, 8844);   // need 9100, target 9728, bucket 17
      CHECK(o.plans == 2, "same bucket, target above the last target: plan (plans=%d)", o.plans);
      o.reserve_before_restore(1, 8700);   // need 8956, target 9216: below the last target
      CHECK(o.plans == 2, "target below the last target: no plan (plans=%d)", o.plans);
    }
    { // what makes the memo invalid
      g_vfree = 1000000;
      Ops o; o.res_n_last = 2;
      o.reserve_before_restore(2, 8842);
      o.reserve_before_restore(3, 8842);
      CHECK(o.plans == 2, "more sessions: plan (plans=%d)", o.plans);
      o.r.kv_dev_ctx = 8192;
      o.reserve_before_restore(3, 8842);
      CHECK(o.plans == 3, "KV length changed: plan (plans=%d)", o.plans);
      o.m.chunks = 3;
      o.reserve_before_restore(3, 8842);
      CHECK(o.plans == 4, "slab chunks changed: plan (plans=%d)", o.plans);
      o.reserve_checkpoint(8842);
      CHECK(o.plans == 4, "the step entry shares the memo of the restore: no plan (plans=%d)", o.plans);
      o.m.chunks = 2;
      o.reserve_checkpoint(8842);
      CHECK(o.plans == 5, "the step entry plans when the slab chunks changed (plans=%d)", o.plans);
      g_vfree -= 4096;
      o.reserve_before_restore(3, 8842);
      CHECK(o.plans == 6, "restore: the free card bytes fell below the value after the last plan: plan (plans=%d)", o.plans);
    }
    { // the step entry makes no device call; the restore reads the card one time for each call
      g_vfree = 1000000;
      Ops o; o.res_n_last = 1;
      o.reserve_checkpoint(8842);
      g_mem_calls = 0;
      for (int i = 0; i < 1000; ++i) o.reserve_checkpoint(8842);
      CHECK(g_mem_calls == 0, "1000 covered steps make no device call (calls=%d)", g_mem_calls);
      CHECK(o.plans == 1, "1000 covered steps do not plan again (plans=%d)", o.plans);
    }
    { // the covered restore writes the live state again
      g_vfree = 1000000;
      Ops o; o.res_n_last = 2;
      o.reserve_before_restore(2, 8842);
      const int before = o.live_sets;
      o.reserve_before_restore(2, 8842);
      CHECK(o.plans == 1 && o.live_sets == before + 1, "covered restore: no plan, one live-state write (plans=%d writes=%d)", o.plans, o.live_sets - before);
    }
    { // the covered restore presizes the logits like each restore of the old binary (review minor: reserve_presize_logits is inside the plan)
      g_vfree = 1000000;
      Ops o; o.res_n_last = 2;
      o.reserve_before_restore(2, 8842);
      const int p0 = o.presizes;
      o.reserve_before_restore(2, 8842);
      CHECK(o.plans == 1 && o.presizes == p0 + 1 && o.last_pre == 2, "covered restore: no plan, one presize of the logits with 2 sessions (plans=%d presizes=%d s=%d)", o.plans, o.presizes - p0, o.last_pre);
      o.reserve_before_restore(3, 8842);
      CHECK(o.plans == 2 && o.last_pre == 3, "restore with 3 sessions: plan, presize with 3 (plans=%d s=%d)", o.plans, o.last_pre);
    }
    { // ruling 2.3, review minor: the STEP plan writes the memo with no new device call; its free-bytes value is the one that the plan read itself
      g_vfree = 1000000;
      Ops o; o.res_n_last = 2;
      g_mem_calls = 0;
      o.reserve_checkpoint(8842);
      CHECK(o.plans == 1 && g_mem_calls == 0, "step plan: no device call in the entry or in the memo write (plans=%d calls=%d)", o.plans, g_mem_calls);
      o.reserve_before_restore(2, 8842);   // the restore reads the card one time and is covered by the memo of the step plan
      CHECK(o.plans == 1, "restore after a step plan: covered, no second plan (plans=%d)", o.plans);
      g_vfree -= 4096;
      o.reserve_before_restore(2, 8842);
      CHECK(o.plans == 2, "restore after a step plan: the free bytes fell: plan (plans=%d)", o.plans);
    }
    { // a step plan that demoted slabs: the value of its read is stale, so the memo does not carry it and the next restore plans
      g_vfree = 1000000;
      Ops o; o.res_n_last = 2;
      o.g_demote = true;
      o.reserve_checkpoint(8842);
      o.g_demote = false;
      o.reserve_before_restore(2, 8842);
      CHECK(o.plans == 2, "step plan with a demote, then a restore: the restore plans (plans=%d)", o.plans);
      o.reserve_before_restore(2, 8842);
      CHECK(o.plans == 2, "after that restore plan the memo is exact: covered (plans=%d)", o.plans);
    }
    std::printf("SUMMARY: %d fail(s)\n", g_fails);
    return g_fails ? 1 : 0;
}
EOF
# t3.cpp: the REAL ensure_reserve_before_step, reserve_presize_logits and memo functions. Stubs only for the inputs (S2 ITEM ink items a and b).
cat > "$T/t3.cpp" <<'EOF'
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
typedef int cudaError_t;
static const cudaError_t cudaSuccess = 0;
static size_t g_vfree = 1000000;
namespace ink_trace { static bool enabled = false; inline bool on() { return enabled; } }
static int g_mem_calls = 0;
[[maybe_unused]] static cudaError_t ink_cuda_mem_info(size_t* vf, size_t* vt, int) { ++g_mem_calls; *vf = g_vfree; *vt = 1u << 30; return 0; }
namespace one_admit { struct WorkReserveRow { int64_t row_b = 0; bool is_data = false; bool dyn = false; }; }
namespace one_plan {
struct ReserveState { int64_t step_inc_b = 0; };
struct ReserveOut { int n_demote = 0; bool short_ = false; };
static int g_rise_calls = 0, g_n_demote = 0; static bool g_short = false; static int64_t g_last_inc = -1;
inline ReserveOut plan_reserve_rise(const ReserveState& rs) { ++g_rise_calls; g_last_inc = rs.step_inc_b; ReserveOut o; o.n_demote = g_n_demote; o.short_ = g_short; return o; }
}
static bool g_dyn = true;
namespace ink_one_rows {
inline int e2_align_tokens() { return 512; }
inline int e2_reserve_tokens() { return 256; }
inline one_admit::WorkReserveRow live_reserve_row() { one_admit::WorkReserveRow r; r.row_b = 700ll << 20; r.is_data = true; r.dyn = g_dyn; return r; }
}
struct strata_oc_facts { int unused = 0; };
static const strata_oc_facts* strata_one_params_facts() { return nullptr; }
static int g_place_rc = 0;
static int one_place_logit_rows(const strata_oc_facts*, int S, int* rows, FILE*) { *rows = 64 * S; return g_place_rc; }
static void strata_one_fatal_exit(int) {}
static int g_fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fails; std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } else { std::printf("ok   "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)
struct Ops {
    bool res_ready = true; int state = 2; struct { int mode = 0; } test;
    int max_ctx = 1 << 20;
    struct { int primary_gpu = 0; int64_t chunks = 4; int64_t e2_res_chunks() const { return chunks; } } m;
    struct Rt { int kv_dev_ctx = 4096; int logits_calls = 0; int logits_rows = 0; void ensure_logits(int rows) { ++logits_calls; logits_rows = rows; } } r;
    mutable int64_t res_last_vf = -1;   // the raw free card bytes of the last make_in read (the stub of reserve_state sets it like make_in)
    // stubs for the inputs of the real functions
    int live_sets = 0, demote_calls = 0, demote_n = -1; int g_done = 0; size_t g_gain = 0; int reads = 0;
    long long off_card() const { return 0; }
    void reserve_live_set(int, int64_t) { ++live_sets; }
    one_plan::ReserveState reserve_state(int64_t, int64_t) const {   // the real one calls make_in once: it reads the card once and keeps the value in res_last_vf
        one_plan::ReserveState rs; res_last_vf = static_cast<int64_t>(g_vfree); rs.step_inc_b = 100; return rs;
    }
    int demote_chunks(int n, const char*) { ++demote_calls; demote_n = n; g_vfree += g_gain; return g_done; }   // a demote gives card memory back after the read
#include "members.inc"
#include "fn.inc"
#include "real.inc"
};
static void reset_world() { g_vfree = 1000000; g_dyn = true; g_place_rc = 0; one_plan::g_rise_calls = 0; one_plan::g_n_demote = 0; one_plan::g_short = false; one_plan::g_last_inc = -1; }
int main() {
    { // dyn, no demote: the plan keeps the value that it read; the restore after it is covered
      reset_world(); Ops o; o.res_n_last = 2;
      o.reserve_checkpoint(8842);
      CHECK(one_plan::g_rise_calls == 1 && o.demote_calls == 0, "step plan, no demote: one plan, no demote call (plans=%d demotes=%d)", one_plan::g_rise_calls, o.demote_calls);
      CHECK(o.res_plan_vf == 1000000 && o.res_m_vf == 1000000, "no demote: the memo holds the value that the plan read (plan_vf=%lld memo_vf=%lld)", (long long)o.res_plan_vf, (long long)o.res_m_vf);
      CHECK(o.r.logits_calls == 1 && o.r.logits_rows == 128, "dyn: the plan presizes the logits for 2 sessions (calls=%d rows=%d)", o.r.logits_calls, o.r.logits_rows);
      o.reserve_before_restore(2, 8842);
      CHECK(one_plan::g_rise_calls == 1, "restore after that plan: covered, no second plan (plans=%d)", one_plan::g_rise_calls);
    }
    { // THE DEMOTE GUARD: a plan that demoted slabs gave memory back after its read. The value is stale (low), so the next restore must plan again.
      reset_world(); Ops o; o.res_n_last = 2;
      one_plan::g_n_demote = 2; o.g_done = 2; o.g_gain = 400000;
      const int d = o.ensure_reserve_before_step(2, 9099);   // 9099 = the need that reserve_checkpoint(8842) passes (pos_max + 1 + 256): the memo target covers the restore below
      CHECK(d == 2 && o.demote_calls == 1 && o.demote_n == 2, "demote: the real function calls demote_chunks(2) and returns done (ret=%d calls=%d n=%d)", d, o.demote_calls, o.demote_n);
      CHECK(o.res_plan_vf == -1, "demote: res_plan_vf is -1, not the stale read (res_plan_vf=%lld)", (long long)o.res_plan_vf);
      o.reserve_memo_set(2, 9099, /*read_free=*/false);
      CHECK(o.res_m_vf == -1, "demote: the memo of the step plan holds no free-bytes value (res_m_vf=%lld)", (long long)o.res_m_vf);
      o.reserve_before_restore(2, 8842);
      CHECK(one_plan::g_rise_calls == 2, "demote, then a restore: the restore plans again, it is not covered by a stale low value (plans=%d)", one_plan::g_rise_calls);
      CHECK(o.res_m_vf == static_cast<int64_t>(g_vfree), "after that restore plan the memo is exact (res_m_vf=%lld vfree=%lld)", (long long)o.res_m_vf, (long long)g_vfree);
      o.reserve_before_restore(2, 8842);
      CHECK(one_plan::g_rise_calls == 2, "then the next restore is covered (plans=%d)", one_plan::g_rise_calls);
    }
    { // the plan asks for a demote, but demote_chunks moves nothing (done 0): memory did not move, the value of the read is valid
      reset_world(); Ops o; o.res_n_last = 2;
      one_plan::g_n_demote = 3; o.g_done = 0; o.g_gain = 0;
      const int d = o.ensure_reserve_before_step(2, 8842);
      CHECK(d == 0 && o.demote_calls == 1 && o.res_plan_vf == 1000000, "n_demote 3 but done 0: the value of the read stays (ret=%d calls=%d plan_vf=%lld)", d, o.demote_calls, (long long)o.res_plan_vf);
    }
    { // the ring_back_b of the caller is added to the step increase of the state
      reset_world(); Ops o; o.res_n_last = 2;
      o.ensure_reserve_before_step(2, 8842, 50);
      CHECK(one_plan::g_last_inc == 150, "ring_back_b 50 is added to the step increase 100 of the state (inc=%lld)", (long long)one_plan::g_last_inc);
    }
    { // the guards at the start: no plan when the reserve is not ready, the state is not 2, or a test mode is on
      reset_world(); Ops a; a.res_ready = false; a.ensure_reserve_before_step(2, 8842);
      Ops b; b.state = 1; b.ensure_reserve_before_step(2, 8842);
      Ops c; c.test.mode = 1; c.ensure_reserve_before_step(2, 8842);
      CHECK(one_plan::g_rise_calls == 0 && a.live_sets + b.live_sets + c.live_sets == 0 && a.r.logits_calls + b.r.logits_calls + c.r.logits_calls == 0, "not ready / state 1 / test mode: no plan, no live write, no presize (plans=%d)", one_plan::g_rise_calls);
    }
    { // the reserve is not dynamic (a user STRATA_ONE_RESERVE_MIB): the plan does nothing, but it writes the live state and clears the plan value
      reset_world(); g_dyn = false; Ops o; o.res_n_last = 2; o.res_plan_vf = 777;
      const int d = o.ensure_reserve_before_step(2, 8842);
      CHECK(d == 0 && one_plan::g_rise_calls == 0 && o.r.logits_calls == 0 && o.live_sets == 1 && o.res_plan_vf == -1, "dyn false: no plan, no presize, one live write, plan_vf -1 (ret=%d plans=%d presizes=%d writes=%d vf=%lld)", d, one_plan::g_rise_calls, o.r.logits_calls, o.live_sets, (long long)o.res_plan_vf);
    }
    { // ITEM b: the covered restore presizes the logits only if the reserve is dynamic
      reset_world(); g_dyn = false; Ops o; o.res_n_last = 2;
      o.reserve_before_restore(2, 8842);   // no plan result: the memo is set
      const int p0 = o.r.logits_calls, w0 = o.live_sets;
      o.reserve_before_restore(2, 8842);   // covered
      CHECK(one_plan::g_rise_calls == 0 && o.live_sets == w0 + 1, "dyn false, covered restore: one live-state write as before (writes=%d)", o.live_sets - w0);
      CHECK(o.r.logits_calls == p0 && o.r.logits_calls == 0, "dyn false, covered restore: NO presize of the logits (presizes=%d)", o.r.logits_calls);
      g_dyn = true; Ops q; q.res_n_last = 2;
      q.reserve_before_restore(2, 8842);   // plan: presize 1
      const int pq = q.r.logits_calls;
      q.reserve_before_restore(2, 8842);   // covered
      CHECK(q.r.logits_calls == pq + 1 && q.r.logits_rows == 128, "dyn true, covered restore: one presize with 2 sessions (presizes=%d rows=%d)", q.r.logits_calls - pq, q.r.logits_rows);
    }
    // INKRES15: count actual dynamic plans, including zero moves, across the shared memo.
    reset_world(); Ops trace; trace.res_n_last = 2;
    std::fprintf(stderr, "BEGIN INKRES15\n");
    trace.reserve_checkpoint(8842);   // tracing off
    std::fprintf(stderr, "TRACE ON\n");
    ink_trace::enabled = true;
    trace.reserve_memo_clear();
    g_mem_calls = 0;
    for (int i = 0; i < 20; ++i) {
        trace.reserve_before_restore(2, 8842);
        trace.reserve_checkpoint(12000);
        trace.reserve_before_restore(2, 12000);
        trace.reserve_checkpoint(12000);
    }
    CHECK(one_plan::g_rise_calls == 3 && g_mem_calls == 40, "40 restores and steps: two traced plans, only restore reads (plans incl. off=%d reads=%d)", one_plan::g_rise_calls, g_mem_calls);
    reset_world(); Ops pressure; pressure.res_n_last = 4;
    one_plan::g_n_demote = 2; pressure.g_done = 1;
    g_mem_calls = 0;
    pressure.reserve_checkpoint(8842);
    pressure.reserve_checkpoint(8842);   // covered step keeps the marker
    CHECK(g_mem_calls == 0 && pressure.res_m_vf == -1, "traced step demotion: no extra device read and stale memo");
    one_plan::g_n_demote = 0;
    pressure.reserve_before_restore(4, 8842);   // first replan, no demotion
    pressure.reserve_before_restore(4, 8842);   // covered
    --g_vfree;
    pressure.reserve_before_restore(4, 8842);   // new plan, marker consumed
    CHECK(one_plan::g_rise_calls == 3 && g_mem_calls == 4, "one post-demotion replan then one free-byte miss (plans=%d reads=%d)", one_plan::g_rise_calls, g_mem_calls);
    pressure.reserve_memo_clear();
    one_plan::g_n_demote = 2; pressure.g_done = 0;
    pressure.reserve_checkpoint(8842);   // request refused
    --g_vfree;
    pressure.g_done = 2;
    pressure.reserve_before_restore(4, 8842);   // restore demotion
    --g_vfree;
    one_plan::g_n_demote = 0;
    pressure.reserve_before_restore(4, 8842);   // neither case marks a step demotion
    one_plan::g_n_demote = 2;
    pressure.reserve_checkpoint(14000);
    one_plan::g_n_demote = 0;
    pressure.reserve_checkpoint(16000);   // a step can be the first replan
    pressure.reserve_before_restore(4, 18000);
    g_vfree = static_cast<size_t>(-1);   // make_in records -1 on a failed read, too
    pressure.reserve_checkpoint(20000);
    g_vfree = 1000000;
    pressure.reserve_before_restore(4, 20000);
    g_dyn = false;
    pressure.reserve_checkpoint(22000);   // no dynamic plan
    std::printf("SUMMARY t3: %d fail(s)\n", g_fails);
    return g_fails ? 1 : 0;
}
EOF
nice -n 19 g++ -std=c++17 -Wall -Wextra -I"$T" "$T/t.cpp" -o "$T/t" || fail "compile failed"
"$T/t"; rc=$?
nice -n 19 g++ -std=c++17 -Wall -Wextra -I"$T" "$T/t3.cpp" -o "$T/t3" || fail "compile t3 failed (the real ensure_reserve_before_step and its inputs)"
"$T/t3" 2>"$T/reserve.log" || rc=1
cat "$T/reserve.log"
# The existing untraced demotion diagnostics can precede the trace. Match every plan in order.
python3 -I -B - "$T/reserve.log" <<'PY' || rc=1
import sys
log = open(sys.argv[1]).read().splitlines()
if log.index("TRACE ON") != log.index("BEGIN INKRES15") + 1:
    sys.exit("FAIL INKRES15 unexpected diagnostic with tracing off")
plans = [line.split()[3:8] for line in log if line.startswith("[ink-e2] reserve: plan ")]
expected = [
    ("restore", 2, 0, 0, 0), ("step", 2, 0, 0, 0),
    ("step", 4, 2, 1, 0), ("restore", 4, 0, 0, 1), ("restore", 4, 0, 0, 0),
    ("step", 4, 2, 0, 0), ("restore", 4, 2, 2, 0), ("restore", 4, 0, 0, 0),
    ("step", 4, 2, 2, 0), ("step", 4, 0, 0, 1), ("restore", 4, 0, 0, 0),
    ("step", 4, 0, 0, 0), ("restore", 4, 0, 0, 0),
]
want = [[f"entry={e}", f"N={n}", f"requested={r}", f"done={d}", f"after_step_demote={a}"] for e,n,r,d,a in expected]
if plans != want:
    sys.exit(f"FAIL INKRES15 expected {want}, got {plans}")
print("ok   INKRES15 step/restore plan counts and first replan after actual step demotion")
PY
echo "TEXT CHECK ONLY (events that change the card room call reserve_memo_clear):"
cat "$T/events.txt"
[ $rc -eq 0 ] || fail "host test failed"
grep -q "NO-CLEAR" "$T/events.txt" && fail "an event does not clear the memo (text check)"
grep -q "res_ck_last" "$KVOPS" && fail "res_ck_last is still in $KVOPS"
echo "PASS INK-RES-MEMO"
