#!/bin/bash
# INK-POOL17.sh - host test for INKPOOL17 (rank 17 of the merge review 18 Dec 2026, round 3; Fable ruling FABLE-INKRESTORE-0700-RULING.md section 3). ASD-STE100.
# Item 1:  the family totals (chunks, chunk bytes) are compared with the hook values 0 and 2 of the core pool. Not equal = a fault.
# Item 2:  the hot staging is freed only when the pool floor in chunks (hook value 3) is at or above the hot chunks. The present row (1536 MiB) = the staging stays.
# Item 2b: a pick of tier 2 with no card slot, no host body and no disk source gives a FAULT (one_pxc::fault_note), not a silent skip.
# Item 2c: node_route (host route M = 2..16 of the graph host) gives the fault and the stop for a lost pick (the real function text runs in t2.cpp, in a child process).
# Item 3:  the core takes the idle promote back when the family E2 is not armed (pool_hooks_held = 0).
# Item 4:  the heat order is a register row (CANDIDATE, scope D); the message stays.
# Item 5:  a promote that the core pool refuses is not a failed move (kMaxFails).
# Items 1 and 3 in the backend (S2 ITEM ink, item c): t4.cpp runs the real set_pool_hooks lambda of ink_cuda_backend.cu and checks the exact state line, the FAULT line and the hook set-up.
# Needs g++ and python3 only (no CUDA, no card). It extracts the real code from the sources.
# INK_RUNNER, INK_KVOPS, INK_MAIN, INK_HYBRID, INK_BACKEND = other copies of the files (the test must FAIL on the files of cfix-base).
# A part that needs a symbol that the base does not have is "text check only" in its line below, not a red test.
# Prints PASS INK-POOL17 and exits 0.
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../../.." && pwd)
RUNNER="${INK_RUNNER:-$E/src/inkling2/cuda/ink_runner.cuh}"
KVOPS="${INK_KVOPS:-$E/src/inkling2/cuda/ink_kv_ops.cuh}"
MAIN="${INK_MAIN:-$E/src/one/one_main.cpp}"
HYBRID="${INK_HYBRID:-$E/src/inkling2/cuda/ink_hybrid.cuh}"
BACKEND="${INK_BACKEND:-$E/src/inkling2/cuda/ink_cuda_backend.cu}"
GH="${INK_GH:-$E/src/inkling2/cuda/ink_hybrid_gh.cuh}"
ROWS="${INK_LEVER_ROWS:-$E/data/one/one-levers.inkpool17.rows.txt}"
SCRATCH="${INK_RES_TMP:-$HOME}"
case "$SCRATCH" in /tmp|/tmp/*) echo "FAIL INK-POOL17: INK_RES_TMP must not be under /tmp"; exit 2 ;; esac
T=$(mktemp -d "$SCRATCH/.ink-pool17.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL INK-POOL17: $*"; exit 1; }
for f in "$RUNNER" "$KVOPS" "$MAIN" "$HYBRID" "$BACKEND" "$GH"; do [ -f "$f" ] || fail "missing $f"; done

python3 -I -B - "$RUNNER" "$KVOPS" "$MAIN" "$HYBRID" "$BACKEND" "$ROWS" "$T" "$GH" <<'PY' || fail "extract or source check failed"
import sys, re
runner, kvops, main, hybrid, backend, rows, T, gh = sys.argv[1:9]
def rd(p): return open(p, encoding="utf-8").read().splitlines()
def fn_at(lines, i0):
    depth = 0; started = False; out = []
    for j in range(i0, len(lines)):
        out.append(lines[j])
        for ch in lines[j]:
            if ch == "{": depth += 1; started = True
            elif ch == "}": depth -= 1
        if started and depth == 0:
            return j, "\n".join(out)
    raise RuntimeError("unterminated")
def fn(lines, sig):
    i0 = next((i for i, l in enumerate(lines) if sig in l and "{" in l), None)
    if i0 is None: raise RuntimeError("the source has no: " + sig)
    return fn_at(lines, i0)[1]
rl = rd(runner)
a = next((i for i, l in enumerate(rl) if "int64_t (*core_stat_cb)(void* ctx, int what)" in l), None)
if a is None: raise RuntimeError("the runner has no core_stat_cb: the core pool view is not in the file")
b = next(i for i, l in enumerate(rl) if "size_t e2_free_hot_staging() {" in l)
end, _ = fn_at(rl, b)
open(T + "/runner.inc", "w").write("\n".join(rl[a:end + 1]) + "\n")
if "bool e2_core_totals_match(" not in "\n".join(rl[a:end + 1]): raise RuntimeError("the runner has no e2_core_totals_match (item 1)")
kl = rd(kvops)
open(T + "/promote.inc", "w").write(fn(kl, "int promote_chunks(int want_chunks") + "\n")
open(T + "/lost.inc", "w").write(fn(rd(hybrid), "inline bool ink_pick_lost(") + "\n")
open(T + "/lostm.inc", "w").write(fn(rd(hybrid), "bool pick_lost(int key) const {") + "\n")
open(T + "/route.inc", "w").write(fn(rd(gh), "inline void CUDART_CB node_route(void* p) {") + "\n")
ml = rd(main)
open(T + "/holds.inc", "w").write(fn(ml, "bool pool_hooks_family_holds(Engine& e, strata_family* fam)") + "\n")
# text checks (a symbol check, not a behavior check): the call sites
ms = "\n".join(ml)
i = ms.index("serve.hooks.idle"); j = ms.index("serve.hooks.at_end", i)
if "pool_hooks_family_holds(e, fam)" not in ms[i:j]: raise RuntimeError("item 3 (text check only): the idle hook does not ask who owns the idle promote")
if not re.search(r"set_pool_hooks\(fam, &main_kv_reclaim_cb, &main_kv_promote_cb, &main_kv_stat_cb, &e\) != 0\)\s*\n\s*fault\(", ms): raise RuntimeError("item 1 (text check only): a refused hook is not a fault of the core")
if "if (what == 3) return ep->pools.experts->floor_chunks();" not in ms: raise RuntimeError("item 2 (text check only): the core stat hook has no floor value")
hs = "\n".join(rd(hybrid))
for site in ("hyb.pick_lost(key)", "hyb.pick_lost(ip * kInkExperts + e)"):
    if site not in hs: raise RuntimeError("item 2b (text check only): no fault call at " + site)
gs = "\n".join(rd(gh))
if "hyb.pick_lost(base + e)" not in gs: raise RuntimeError("item 2b (text check only): no fault call in node_route (hyb.pick_lost(base + e))")
bs = "\n".join(rd(backend))
if "e2_core_totals_match(stat, ctx, &why)" not in bs or "out.armed =" not in bs: raise RuntimeError("items 1, 3 (text check only): the backend does not compare the totals or does not give the armed state")
bl = rd(backend)
i0 = next((i for i, l in enumerate(bl) if "out.set_pool_hooks = [this](" in l), None)
if i0 is None: raise RuntimeError("item c: the backend has no out.set_pool_hooks lambda")
open(T + "/backend.inc", "w").write(fn_at(bl, i0)[1] + "\n")
# item 4: the register row
try:
    rs = open(rows, encoding="utf-8").read()
except OSError:
    raise RuntimeError("item 4: the register row file is missing: " + rows)
row = [l for l in rs.splitlines() if l.startswith("LEVER|")]
if len(row) != 1: raise RuntimeError("item 4: the row file must hold one LEVER row")
f = row[0].split("|")
if len(f) != 13 or f[2] != "D" or f[12] != "CANDIDATE": raise RuntimeError("item 4: the LEVER row is not scope D, state CANDIDATE: " + row[0])
if "heat order: not applied in the core pool" not in "\n".join(rl): raise RuntimeError("item 4: the message of the heat order is gone")
# round 5 (minor item 1, use site; text check only: the base has no e2_core_total_bytes): the 4 KiB pad at the use site is gone, the hot cap stays.
rt = "\n".join(rl)
m1 = [l for l in rl if "const uint64_t total_b =" in l]
if len(m1) != 1: raise RuntimeError("minor item 1 (text check only): the runner must hold one total_b line, found %d" % len(m1))
if "e2_core_pool ? std::max<uint64_t>(256, e2_core_total_bytes(pack_slots)) :" not in m1[0]: raise RuntimeError("minor item 1 (text check only): with the core pool total_b is not max(256, e2_core_total_bytes(pack_slots)): " + m1[0].strip())
if "e2_hot_chunks = std::min<size_t>(core_b_al / (size_t)gran, (size_t)total_chunks);" not in rt: raise RuntimeError("minor item 1 (text check only): the hot chunks are not capped by the total chunks (min of core_b_al / gran and total_chunks)")
PY

cat > "$T/t.cpp" <<'EOF'
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstddef>
#include <string>
#include <vector>
#include "one/core/one_family.hpp"
static int g_fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fails; std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } else { std::printf("ok   "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// ---- items 1, 2: the core pool view of the model (the real code) ----
struct Pool {
    bool on = false; int64_t tot = 0, map = 0; uint64_t g = 2u << 20;
    bool active() const { return on; }
    int64_t total_chunks() const { return tot; }
    int64_t mapped_chunks() const { return map; }
    uint64_t granularity() const { return g; }
};
struct HostMeta { uint8_t* body = nullptr; };
struct Hybrid { std::vector<HostMeta> host_meta; };
struct Model {
    bool e2_core_pool = false;
    size_t e2_hot_chunks = 0;
    std::vector<uint8_t> e2_hot_host_bodies;
    Pool elastic_sec4;
    Hybrid hybrid;
#include "runner.inc"
};
// the core pool as the stat hook shows it: 0 total, 1 mapped, 2 chunk bytes, 3 floor
static int64_t g_total = 100, g_mapped = 100, g_floor = 0, g_gran = 2 << 20;
static int64_t stat_cb(void*, int what) { return what == 0 ? g_total : (what == 1 ? g_mapped : (what == 2 ? g_gran : (what == 3 ? g_floor : 0))); }

// ---- item 2b: the pick that cannot run ----
namespace one_pxc { static int g_faults = 0; static std::string g_last; inline void fault_note(const char* why) { ++g_faults; g_last = why; } }
#include "lost.inc"

// ---- item 3: the owner of the idle promote (the real code of one_main) ----
struct Engine { bool fam_pool_hooks = false; };
static int g_held = 1, g_held_calls = 0, g_set_calls = 0, g_set_null = 0;
static int held_fn(strata_family*) { ++g_held_calls; return g_held; }
static int set_fn(strata_family*, int64_t (*r)(void*, int64_t), int64_t (*p)(void*, uint64_t), int64_t (*s)(void*, int), void*) { ++g_set_calls; if (!r && !p && !s) ++g_set_null; return 0; }
#include "holds.inc"

// ---- item 5: promote_chunks ----
namespace strata { namespace one { namespace mover { struct Mover { bool bound() const { return false; } };
template <class P> int64_t return_to_pool(P&, Mover&, int64_t, bool) { return 0; } } } }
namespace ink_trace { inline bool on() { return false; } template <class... A> void t9x_set(A&&...) {} template <class... A> void t9(A&&...) {} }
struct Runner { struct { int dummy = 0; } *x = nullptr; void d2pf_flush(bool) {} int st = 0; int max_ctx = 4096; int kv_dev_ctx = 4096; };
struct PModel {
    int64_t off = 8; int n_host_experts = 0; Pool elastic_sec4;
    int64_t e2_off_card_chunks() const { return off; }
    uint64_t e2_chunk_bytes() const { return 2u << 20; }
};
struct Bind { int st = 0, evict_tier = 0, max_ctx = 0; };
struct Ops {
    static constexpr int kMaxFails = 3;
    PModel m; Runner r; int fails = 0; int promote_refused = 0; int tier = 2; int cst = 0; int max_ctx = 4096;
    strata::one::mover::Mover mover_; Bind e2_bind_;
    int64_t (*pool_promote_cb)(void*, uint64_t) = nullptr; void* pool_cb_ctx = nullptr;
    double ms_now() { return 0.0; }
    long long off_card() { return m.off; }
    int hyb_layers() { return 0; }
    int vfree_mib() { return 0; }
    void reserve_memo_clear() {}   // S2pre: INKRES15 added the call in promote_chunks; the stub Ops has no memo
#include "promote.inc"
};
static int64_t prom_refuse(void*, uint64_t) { return 0; }
static int64_t prom_ok(void*, uint64_t b) { return (int64_t) (b >> 21); }

int main() {
    { // item 1: the totals of the family and of the core pool
      Model m; m.e2_core_pool = true; m.e2_core_total_chunks = 100; m.e2_core_gran = 2u << 20;
      g_total = 100; g_gran = 2 << 20;
      std::string why;
      CHECK(m.e2_core_totals_match(&stat_cb, nullptr, &why), "same chunks and same chunk bytes: no fault");
      g_total = 101;
      CHECK(!m.e2_core_totals_match(&stat_cb, nullptr, &why) && why.find("100 chunks") != std::string::npos && why.find("101 chunks") != std::string::npos, "the core pool has 1 chunk more: fault (%s)", why.c_str());
      g_total = 100; g_gran = 4 << 20; why.clear();
      CHECK(!m.e2_core_totals_match(&stat_cb, nullptr, &why) && !why.empty(), "the chunk bytes differ: fault (%s)", why.c_str());
      g_gran = 2 << 20;
      Model sa;   // the standalone pool: nothing to compare
      CHECK(sa.e2_core_totals_match(&stat_cb, nullptr, nullptr), "standalone pool (no core pool in E2): no check");
      CHECK(m.e2_core_totals_match(nullptr, nullptr, nullptr), "no hook (the hooks are taken back): no check");
    }
    { // round 4: the total is the core rule (end of the last body, no pad); the staging reason is the real one
      struct S { uint64_t body_off; uint32_t body_bytes; };
      const uint64_t g = 2u << 20;
      // the last body ends 100 bytes below the chunk edge; its al() pad of 4 KiB would cross it: the padded total is 1 chunk more
      std::vector<S> sl = {{0, 1000}, {g - 5000, 4900}, {g - 100 - 4900, 4900}};
      const uint64_t exact = Model::e2_core_total_bytes(sl);
      const uint64_t padded = exact + 4096;
      CHECK(exact == g - 100 && (exact + g - 1) / g == 1 && (padded + g - 1) / g == 2, "the pad crosses a chunk edge: exact %llu bytes = 1 chunk, padded = 2 chunks (the old total would fault)", (unsigned long long) exact);
      CHECK(Model::e2_core_total_bytes(std::vector<S>{}) == 0, "no slot: total 0");
      Model m; m.e2_core_pool = true; m.e2_hot_chunks = 10; m.core_stat_cb = &stat_cb; g_floor = 3; g_mapped = 100;
      CHECK(std::string(m.e2_staging_kept_why()).find("there is no hot staging") == 0, "no staging: the reason is that there is none (%s)", m.e2_staging_kept_why());
      m.e2_hot_host_bodies.resize(16);
      CHECK(std::string(m.e2_staging_kept_why()).find("floor is below") != std::string::npos, "floor below the hot prefix: the floor reason (%s)", m.e2_staging_kept_why());
      g_floor = 10;
      CHECK(std::string(m.e2_staging_kept_why()).find("not mapped") != std::string::npos, "floor ok, hot chunk not mapped: that reason (%s)", m.e2_staging_kept_why());
      m.core_stat_cb = nullptr;
      CHECK(std::string(m.e2_staging_kept_why()).find("no stat hook") != std::string::npos, "no hook: that reason (%s)", m.e2_staging_kept_why());
      Model sa; sa.e2_hot_host_bodies.resize(16);
      CHECK(std::string(sa.e2_staging_kept_why()).find("standalone") != std::string::npos, "standalone pool: that reason (%s)", sa.e2_staging_kept_why());
    }
    { // the core pool view
      Model m; m.e2_core_pool = true; m.e2_hot_chunks = 10; m.e2_core_total_chunks = 100; m.e2_core_gran = 2u << 20;
      CHECK(m.e2_cold_chunks() == 90 && m.e2_off_card_chunks() == 0 && m.e2_res_chunks() == 90, "core pool, no hook yet: cold 90, off 0, resident 90");
      m.core_stat_cb = &stat_cb; g_mapped = 40;
      CHECK(m.e2_off_card_chunks() == 60 && m.e2_res_chunks() == 30, "with the hook: off %lld (60) res %lld (30)", (long long) m.e2_off_card_chunks(), (long long) m.e2_res_chunks());
      Model s; s.e2_hot_chunks = 10; s.elastic_sec4.on = true; s.elastic_sec4.tot = 50; s.elastic_sec4.map = 30;
      CHECK(s.e2_cold_chunks() == 40 && s.e2_off_card_chunks() == 20 && s.e2_res_chunks() == 20, "standalone pool as before");
    }
    { // item 2: the staging goes only when the floor of the pool is at or above the hot chunks
      auto make = [](Model& m) {
          m.e2_core_pool = true; m.e2_hot_chunks = 10; m.e2_core_total_chunks = 100; m.core_stat_cb = &stat_cb;
          m.e2_hot_host_bodies.resize(4096);
          m.hybrid.host_meta.assign(3, HostMeta{});
          m.hybrid.host_meta[0].body = m.e2_hot_host_bodies.data();
          m.hybrid.host_meta[1].body = m.e2_hot_host_bodies.data() + 2048;
      };
      { Model m; make(m); g_mapped = 100; g_floor = 3;   // the present row: 1536 MiB = 768 chunks of 2 MiB against the hot prefix of 2800 chunks; scaled: floor 3 < hot 10
        CHECK(m.e2_free_hot_staging() == 0 && !m.e2_hot_host_bodies.empty() && m.hybrid.host_meta[0].body != nullptr, "floor 3 < hot 10 (all mapped): the staging STAYS (the pool can take a hot key off the card)"); }
      { Model m; make(m); g_mapped = 100; g_floor = 9;
        CHECK(m.e2_free_hot_staging() == 0 && !m.e2_hot_host_bodies.empty(), "floor 9 < hot 10: the staging stays"); }
      { Model m; make(m); g_mapped = 5; g_floor = 10;
        CHECK(m.e2_free_hot_staging() == 0 && !m.e2_hot_host_bodies.empty(), "floor 10 but a hot chunk is not mapped: the staging stays"); }
      { Model m; make(m); g_mapped = 100; g_floor = 10;
        const size_t freed = m.e2_free_hot_staging();
        CHECK(freed >= 4096 && m.hybrid.host_meta[0].body == nullptr && m.hybrid.host_meta[1].body == nullptr && m.e2_hot_host_bodies.capacity() == 0, "floor 10 = hot 10, all mapped: the staging is freed (%zu bytes)", freed); }
      { Model m; make(m); m.core_stat_cb = nullptr; g_floor = 99; g_mapped = 100;
        CHECK(m.e2_free_hot_staging() == 0, "no hook: the staging stays"); }
    }
    { // item 2b: the pick that cannot run
      one_pxc::g_faults = 0;
      CHECK(ink_pick_lost(7, 2, -1, false, false) && one_pxc::g_faults == 1 && one_pxc::g_last.find("key 7") != std::string::npos, "tier 2, no slot, no body, no disk source: a FAULT (%s)", one_pxc::g_last.c_str());
      CHECK(!ink_pick_lost(7, 2, -1, true, false) && !ink_pick_lost(7, 2, -1, false, true) && !ink_pick_lost(7, 2, 3, false, false), "a body, a disk source or a card slot: no fault");
      CHECK(!ink_pick_lost(7, 1, -1, false, false) && !ink_pick_lost(7, 0, -1, false, false) && !ink_pick_lost(7, -1, -1, false, false) && one_pxc::g_faults == 1, "tier 1, tier 0, no E2 mirror: no decision here, no new fault");
    }
    { // item 3: who owns the idle promote
      strata_fam_kv_ops k{}; k.set_pool_hooks = &set_fn; k.pool_hooks_held = &held_fn;
      strata_family f{}; f.kv_ops = &k;
      Engine e; e.fam_pool_hooks = false;
      CHECK(!pool_hooks_family_holds(e, &f) && g_held_calls == 0, "the core holds the hooks (no family hooks): the core promotes");
      e.fam_pool_hooks = true; g_held = 1;
      CHECK(pool_hooks_family_holds(e, &f) && e.fam_pool_hooks && g_set_calls == 0, "E2 armed: the family owns the idle promote, the core does not");
      g_held = 0;
      CHECK(!pool_hooks_family_holds(e, &f) && !e.fam_pool_hooks && g_set_calls == 1 && g_set_null == 1, "E2 left the armed state: the hooks go back (one call with null hooks), the core promotes");
      CHECK(!pool_hooks_family_holds(e, &f) && g_set_calls == 1, "a second idle: no second give back");
      strata_fam_kv_ops k2{}; k2.set_pool_hooks = &set_fn;   // a family with no query: it holds the hooks as in the old code
      strata_family f2{}; f2.kv_ops = &k2;
      Engine e2; e2.fam_pool_hooks = true;
      CHECK(pool_hooks_family_holds(e2, &f2), "no pool_hooks_held call: the family keeps the hooks (as before)");
    }
    { // item 5: a refused promote of the core pool is not a failed move
      Ops o; o.pool_promote_cb = &prom_refuse;
      for (int i = 0; i < 10; ++i) (void) o.promote_chunks(2, "t");
      CHECK(o.fails == 0 && o.promote_refused == 10, "10 refused promotes: fails %d (0), refused %d (10)", o.fails, o.promote_refused);
      Ops p; p.pool_promote_cb = &prom_ok;
      CHECK(p.promote_chunks(2, "t") == 2 && p.fails == 0, "a promote that works returns the chunks");
      Ops q;   // no hook and no mover: the old count stays
      for (int i = 0; i < 3; ++i) (void) q.promote_chunks(2, "t");
      CHECK(q.fails == 3, "standalone path with no pool: the old count of failed moves (%d)", q.fails);
    }
    std::printf("SUMMARY: %d fail(s)\n", g_fails);
    return g_fails ? 1 : 0;
}
EOF
cat > "$T/t2.cpp" <<'EOF'
// item 2c: the real text of node_route (host route, M = 2..16) with the real route_by_table, ink_pick_lost and pick_lost.
#include <sys/wait.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "cuda_runtime.h"
#include "one_graph_host.hpp"
namespace one_pxc { inline void fault_note(const char* why) { std::fprintf(stderr, "NOTE %s\n", why); } }
constexpr int kInkExperts = 32, kInkTopK = 8;
#include "lost.inc"
struct HM { uint8_t* body = nullptr; bool cold_ssd = false; };
struct InkHybridEngine {
    std::vector<HM> host_meta; std::vector<uint8_t> e2_tier; std::vector<int> key_to_slot; std::vector<uint8_t> b1_route;
    int32_t h_v_idx[16 * kInkTopK] = {}; one_graph_host::State gh; long long b1_visits = 0, b1_cpu = 0, b1_link = 0;
#include "lostm.inc"
};
namespace ink_one_rows { inline void route_note(size_t, size_t) {} }
namespace ink_gh {
using one_graph_host::VisitCtx;
inline InkHybridEngine& eng(void* p) { return *static_cast<InkHybridEngine*>(static_cast<VisitCtx*>(p)->owner); }
#include "route.inc"
}
static int g_fail = 0;
static void expect(bool c, const char* what) { std::printf("%s %s\n", c ? "ok  " : "FAIL", what); if (!c) ++g_fail; }
// run node_route in a child (the fault ends the process); give the exit code and the stderr text
static int run_case(bool lost, bool cold, std::string& err) {
    char f[] = "t2err.XXXXXX"; int fd = mkstemp(f); close(fd);
    const pid_t pid = fork();
    if (pid == 0) {
        if (!std::freopen(f, "w", stderr)) _exit(98);
        InkHybridEngine hyb; hyb.host_meta.assign(2 * kInkExperts, HM{}); hyb.e2_tier.assign(2 * kInkExperts, 0);
        hyb.key_to_slot.assign(2 * kInkExperts, 0); hyb.b1_route.assign(2 * kInkExperts, 0);
        one_graph_host::Ctl ctl; hyb.gh.ctl = &ctl;
        const int ip = 1, M = 4, e_lost = 5, key = ip * kInkExperts + e_lost;
        if (lost || cold) { hyb.e2_tier[key] = 2; hyb.key_to_slot[key] = -1; hyb.host_meta[key].cold_ssd = cold; }   // tier 2, no card slot, no body
        for (int i = 0; i < M * kInkTopK; ++i) hyb.h_v_idx[i] = (i % 7 == 0) ? e_lost : (8 + i % 16);
        one_graph_host::VisitCtx ctx{&hyb, ip, M};
        ink_gh::node_route(&ctx);
        std::fflush(stderr); _exit(0);
    }
    int st = 0; waitpid(pid, &st, 0);
    FILE* r = std::fopen(f, "r"); err.clear(); char b[512]; while (r && std::fgets(b, sizeof b, r)) err += b; if (r) std::fclose(r); std::remove(f);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 99;
}
int main() {
    std::string e;
    int rc = run_case(true, false, e);
    expect(rc == 2 && e.find("NOTE expert key 37") != std::string::npos, "M = 4, one lost pick (tier 2, no slot, no body, no disk source): the fault and the stop (exit 2)");
    expect(e.find("[one-fault] STRATA_ONE_GRAPH_HOST") != std::string::npos && e.find("stop (exit 2)") != std::string::npos, "the stop comes from one_graph_host::fault (the [one-fault] line with exit 2)");
    std::printf("     exit %d, stderr: %s", rc, e.c_str());
    rc = run_case(false, true, e);
    expect(rc == 0 && e.find("NOTE") == std::string::npos, "the same pick with a disk source: no fault, the visit runs");
    rc = run_case(false, false, e);
    expect(rc == 0 && e.find("NOTE") == std::string::npos, "no lost pick (all picks on the card): no fault, the visit runs");
    std::printf("SUMMARY t2: %d fail(s)\n", g_fail);
    return g_fail ? 1 : 0;
}
EOF
nice -n 19 g++ -std=c++17 -Wall -Wextra -I"$T" -I"$D/../stub" -I"$E/src/one/core" -I"$E/src/one/opt" -I"$E/src" -I"$E/include" "$T/t2.cpp" -o "$T/t2" || fail "compile t2 failed"
(cd "$T" && ./t2) || fail "host test t2 (node_route lost pick) failed"
# t4.cpp (S2 ITEM ink item c): the REAL set_pool_hooks lambda of ink_cuda_backend.cu, with stubs for its inputs. It checks the exact backend state line, the FAULT line and the hook set-up.
cat > "$T/t4.cpp" <<'EOF'
#include <cstdint>
#include <cstdio>
#include <cstddef>
#include <functional>
#include <string>
static int g_fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fails; std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } else { std::printf("ok   "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)
struct E2 { int64_t (*pool_reclaim_cb)(void*, int64_t) = nullptr; int64_t (*pool_promote_cb)(void*, uint64_t) = nullptr; void* pool_cb_ctx = nullptr; };
struct Model {
    bool e2_core_pool = false; size_t e2_hot_chunks = 0;
    int64_t (*core_stat_cb)(void*, int) = nullptr; void* core_stat_ctx = nullptr;
    bool totals_ok = true; size_t freed = 0; int64_t mapped = 0, total = 0; std::string kept_why;
    bool e2_core_totals_match(int64_t (*)(void*, int), void*, std::string* why) { if (!totals_ok) { *why = "chunks 7 != 8"; return false; } return true; }
    size_t e2_free_hot_staging() { return freed; }
    std::string e2_staging_kept_why() { return kept_why; }
    int64_t e2_pool_mapped_chunks() { return mapped; }
    int64_t e2_pool_total_chunks() { return total; }
};
struct Out { std::function<int(int64_t (*)(void*, int64_t), int64_t (*)(void*, uint64_t), int64_t (*)(void*, int), void*)> set_pool_hooks; };
struct Backend {
    Model model_; E2* e2_ = nullptr;
    void install(Out& out) {
#include "backend.inc"
    }
};
static int64_t rec_cb(void*, int64_t) { return 0; }
static int64_t prom_cb(void*, uint64_t) { return 0; }
static int64_t stat_cb(void*, int what) { return what == 3 ? 40 : 0; }   // the floor in chunks (hook value 3)
static const char* kErr = "t4err.txt";
static std::string run(Backend& b, bool with_stat, int* rc) {
    Out out; b.install(out);
    std::fflush(stderr);
    if (!std::freopen(kErr, "w", stderr)) { std::printf("FAIL cannot redirect stderr\n"); std::exit(98); }
    *rc = out.set_pool_hooks(&rec_cb, &prom_cb, with_stat ? &stat_cb : nullptr, nullptr);
    std::fflush(stderr);
    std::string s; if (FILE* f = std::fopen(kErr, "r")) { char c[512]; while (std::fgets(c, sizeof c, f)) s += c; std::fclose(f); }
    return s;
}
int main() {
    int rc = -1; std::string e;
    { E2 e2; Backend b; b.e2_ = &e2; b.model_.e2_core_pool = true; b.model_.mapped = 90; b.model_.total = 100; b.model_.freed = 536870912; b.model_.e2_hot_chunks = 30;
      e = run(b, true, &rc);
      CHECK(rc == 0, "core pool: the hooks are accepted (rc=%d)", rc);
      CHECK(e == "[ink-e2] core pool: 90 of 100 chunks mapped; hot staging freed 0.50 GiB (pool floor 40 chunks, hot prefix 30 chunks)\n", "core pool: the exact backend state line (got: %s)", e.c_str());
      CHECK(e2.pool_reclaim_cb == &rec_cb && e2.pool_promote_cb == &prom_cb && b.model_.core_stat_cb == &stat_cb, "core pool: the family keeps the 3 hooks of the core pool");
    }
    { E2 e2; Backend b; b.e2_ = &e2; b.model_.e2_core_pool = false; b.model_.mapped = 10; b.model_.total = 20; b.model_.freed = 0; b.model_.e2_hot_chunks = 12; b.model_.kept_why = "the pool floor is below the hot prefix";
      e = run(b, true, &rc);
      CHECK(rc == 0 && e == "[ink-e2] standalone pool: 10 of 20 chunks mapped; hot staging kept 0.00 GiB (pool floor 40 chunks, hot prefix 12 chunks: the pool floor is below the hot prefix)\n", "standalone pool, staging kept: the exact state line with the reason (rc=%d, got: %s)", rc, e.c_str());
    }
    { E2 e2; Backend b; b.e2_ = &e2; b.model_.totals_ok = false;
      e = run(b, true, &rc);
      CHECK(rc == 1 && e == "[ink-e2] FAULT pool totals: chunks 7 != 8\n", "totals differ: rc 1 and the FAULT line, no state line (rc=%d, got: %s)", rc, e.c_str());
      CHECK(e2.pool_reclaim_cb == nullptr && e2.pool_promote_cb == nullptr && b.model_.core_stat_cb == nullptr, "totals differ: no hook is set");
    }
    { E2 e2; Backend b; b.e2_ = &e2;
      e = run(b, false, &rc);
      CHECK(rc == 0 && e.empty() && e2.pool_reclaim_cb == &rec_cb && b.model_.core_stat_cb == nullptr, "no stat hook: the 2 hooks are set, no state line, no fault (rc=%d, got: %s)", rc, e.c_str());
    }
    { Backend b; b.e2_ = nullptr;
      e = run(b, true, &rc);
      CHECK(rc == 0 && e.empty() && b.model_.core_stat_cb == nullptr, "no E2: nothing is set, no line (rc=%d)", rc);
    }
    std::printf("SUMMARY t4: %d fail(s)\n", g_fails);
    return g_fails ? 1 : 0;
}
EOF
nice -n 19 g++ -std=c++17 -Wall -Wextra -I"$T" "$T/t4.cpp" -o "$T/t4" || fail "compile t4 failed (the real set_pool_hooks lambda of the backend)"
(cd "$T" && ./t4) || fail "host test t4 (backend state line) failed"
nice -n 19 g++ -std=c++17 -Wall -Wextra -I"$T" -I"$E/src" -I"$E/include" "$T/t.cpp" -o "$T/t" || fail "compile failed"
"$T/t" || fail "host test failed"
echo "PASS INK-POOL17"
