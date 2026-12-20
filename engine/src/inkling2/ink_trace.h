// engine/src/inkling2/ink_trace.h - the ink/trace fork of strata-inkling (pilot 2, stage 1): the one owner of the fork's switches and
// of every trace record. Host code only (no CUDA types). ink_serve.h and the CUDA backend (through cuda/ink_runner.cuh) include it.
//
// Switches, each read once (unset = the engine as shipped):
//   INK_TRACE=1       light trace: records T1, T3, T5, T6, T7, T8 and the T2 marker kernel. CUDA graphs stay on. No added sync.
//   INK_TRACE=2       heavy trace: also T4 (stage ms by visit class). CUDA graphs off and one sync for each profiler mark: use it for
//                     structure only, never for timing.
//   INK_TRACE_SEED=n  tests only, with INK_TRACE: trace point Tn writes nothing (a seeded silent path that the gate must catch).
//   INK_LOOPS=n       1 <= n < num_passes: n core passes for the whole process, drafts off. Unset, or num_passes: the shipped passes.
// ink/h1 (PLAN-STEPS S2t, trace H1): T10, the C1 byte ledger with the groups that its "groups" field names (C1-X13: expert_picks,
// placement, expert_moves, pcie_bytes, host_ram_bytes, cpu), one record after each T3 and each tree T6 while any expert is off the
// card (H1Acc and t10h1 at the end of this file; H1-NOTES.md). INK_TRACE_SEED=10 makes T10 silent.
// ink/h2 (PLAN-STEPS S2t, trace H2; engine-patches/h2/NOTES.md): T12, the expert union of a step (C1-X14), one record after the T10
// point of each batched step, each verify step and each step that captured a CUDA graph; T3 also carries cap / ms_cap (the graph
// captures of the step); T9 also carries ms_free / ms_alloc / ms_copy / exp_b / copy (ink_e2.h). INK_TRACE_SEED=12 makes T12 silent.
// Record: one line on stderr, "[ink-trace] " and one JSON object: v (format version), seq (record number from 0; a gap = a lost line),
// tp ("T1".."T8"), t_ms (steady-clock ms from the first time call), req (requests started; 0 outside --serve), then the fields of that
// trace point (below). Stdout is not used: it carries the serve protocol.
// ink/e2 fork: T9 (the E2 events) is written by ink_e2.h through rec(); T1 also carries pin_new_mib (the pinned bytes the levers
// added, ink_e2::pin_ledger), drv_map_mib (this process's mappings of /dev/nvidia*), e2 (0 off, 1 standby, 2 active), exp_t1 (experts
// read by the GPU from pinned host memory, tier 1) and t1_lay (tier-1 experts by layer).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include "../one/core/one_params.hpp"   // one/core5: unified parameter registry (unset = no effect)
#include "../one/core/one_cache.hpp"   // one/inv-cache: STRATA_ONE_HOST_TIER
#include "../one/core/one_huge.hpp"    // one/place: the ONE pin ledger

#include "../one/core/one_trace.hpp"   // one/wp10: unified host trace ring + byte ledger (unset = no effect)
#include "../one/core/one_kv.hpp"   // one/wp10: the WP7 KV functions (kvt: STRATA_ONE_KV_FIRST)
#include "../one/opt/one_ser_state.hpp"   // HOST-I: the one slice state of the serial slice
#include "ink_tcattn_rule.h"   // one/b8 UB-T8: the host rule of the TC attention (selector value 2, fact pair.tcattn_min_ctx)
#include "ink_one_rows.hpp"    // U-ADAPT-INK: CARRIED policy rows

namespace ink_trace {

constexpr int kVersion = 1;

// An integer switch: unset or empty = dflt. Not a whole number in lo..hi = dflt, with one stderr line (never silent).
inline int env_int(const char* key, int lo, int hi, int dflt) {
    const char* v = strata_one_params_active() ? strata_one_params_get(key) : std::getenv(key);   // one/core5
    if (v == nullptr || *v == '\0') return dflt;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < lo || n > hi) {
        std::fprintf(stderr, "[ink-trace] %s=%s is not a whole number %d..%d: ignored\n", key, v, lo, hi);
        return dflt;
    }
    return static_cast<int>(n);
}

inline int level() { static const int l = env_int("INK_TRACE", 0, 2, 0); return l; }
inline bool on() { return level() > 0; }
inline int seed() { static const int s = on() ? env_int("INK_TRACE_SEED", 1, 13, 0) : 0; return s; }
inline bool tiles_on() { static const bool t = on() && env_int("INK_TRACE_TILES", 0, 1, 0) == 1; return t; }   // ink/t13 (T12 tiles)   // ink/e2: 9 = T9; ink/h1: 10 = T10; ink/h2: 12 = T12
inline bool emits(int tp) { return on() && seed() != tp; }
inline int loops_raw() { static const int n = env_int("INK_LOOPS", 1, 64, 0); return n; }
// INK_LOOPS as max_passes_override: 0 = the shipped path (unset, or num_passes or more).
inline int loops(int num_passes) { const int n = loops_raw(); return (n > 0 && n < num_passes) ? n : 0; }

inline double now_ms() {
    static const auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
inline double epoch_ms() {
    return static_cast<double>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
}
inline std::atomic<long long>& seq_counter() { static std::atomic<long long> c{0}; return c; }
inline std::atomic<long long>& req_counter() { static std::atomic<long long> c{0}; return c; }
inline void next_req() { if (on()) req_counter().fetch_add(1); }

#if defined(__GNUC__)
inline void rec(int tp, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
#endif
// One record: the whole line is formatted first and written with one fwrite (stderr is unbuffered).
inline void rec(int tp, const char* fmt, ...) {
    if (!emits(tp)) return;
    char body[4096];   // ink/h2: T12 carries per-visit lists (was 2048)
    va_list ap;
    va_start(ap, fmt);
    const int nb = std::vsnprintf(body, sizeof body, fmt, ap);
    va_end(ap);
    if (nb < 0 || nb >= static_cast<int>(sizeof body)) {
        if (std::snprintf(body, sizeof body, "\"err\":\"record of %d bytes cut\"", nb) < 0) body[0] = '\0';
    }
    char line[4352];   // ink/h2: the body buffer + the header (was 2304)
    const int n = std::snprintf(line, sizeof line, "[ink-trace] {\"v\":%d,\"seq\":%lld,\"tp\":\"T%d\",\"t_ms\":%.3f,\"req\":%lld,%s}\n",
                                kVersion, seq_counter().fetch_add(1), tp, now_ms(), req_counter().load(), body);
    if (n > 0) std::fwrite(line, 1, static_cast<size_t>(std::min(n, static_cast<int>(sizeof line) - 1)), stderr);
}

// T1, one at the end of backend init: the memory ledger and the settings in effect.
struct T1 {
    int L = 0, loops_env = 0, level = 0;
    double vf0_mib = 0, vf_load_mib = 0, vf_runner_mib = 0, vf_dsp_mib = 0, vt_mib = 0;
    long long exp_card = 0, exp_peer = 0, exp_host = 0;
    int screen = 0, swa_ring = 0, max_batch = 0, tree_cap = 0, pf_kv_cap = 0;
    long long kvpos_b = 0;
    int kv_fmt = 0, kv_dev = 0, kv_host = 0, max_ctx = 0, slots = 0, chunk = 0, offload = 0;
    int dsp = 0, dsp_cap0 = 0, dsp_cap1 = 0, dsp_cap2 = 0, dsp_pool = 0, dsp_forced_off = 0, graph = 0, prof = 0;
    double pin_new_mib = 0, drv_map_mib = 0;   // ink/e2: the levers' pinned MiB; the /dev/nvidia* mappings in MiB
    int e2 = 0;                                // ink/e2: 0 off, 1 standby, 2 active
    long long exp_t1 = 0;                      // ink/e2 (HT): tier-1 experts
    int t1_lay[24] = {};                       // ink/e2 (HT): tier-1 experts by layer
};
inline void t1(const T1& x) {
    if (strata_ot_on()) strata_ot_mem(x.vf_runner_mib, x.pin_new_mib, x.exp_card, x.exp_t1, x.exp_host, x.kv_dev, x.kv_host);   // one/wp10
    char tl[128] = "";   // ink/e2: t1_lay as a JSON list
    size_t tp = 0;
    for (int i = 0; i < 24; ++i) {
        const int w = std::snprintf(tl + tp, sizeof tl - tp, "%s%d", i ? "," : "", x.t1_lay[i]);
        if (w < 0) break;
        tp = std::min(sizeof tl - 1, tp + static_cast<size_t>(w));
    }
    rec(1, "\"L\":%d,\"loops_env\":%d,\"level\":%d,\"seed\":%d,\"epoch_ms\":%.0f,\"vf0_mib\":%.1f,\"vf_load_mib\":%.1f,"
           "\"vf_runner_mib\":%.1f,\"vf_dsp_mib\":%.1f,\"vt_mib\":%.1f,\"exp_card\":%lld,\"exp_peer\":%lld,\"exp_host\":%lld,"
           "\"screen\":%d,\"swa_ring\":%d,\"max_batch\":%d,\"tree_cap\":%d,\"pf_kv_cap\":%d,\"kvpos_b\":%lld,\"kv_fmt\":%d,"
           "\"kv_dev\":%d,\"kv_host\":%d,\"max_ctx\":%d,\"slots\":%d,\"chunk\":%d,\"offload\":%d,\"dsp\":%d,\"dsp_cap\":[%d,%d,%d],"
           "\"dsp_pool\":%d,\"dsp_forced_off\":%d,\"graph\":%d,\"prof\":%d,\"pin_new_mib\":%.1f,\"drv_map_mib\":%.1f,\"e2\":%d,"
           "\"exp_t1\":%lld,\"t1_lay\":[%s]",
        x.L, x.loops_env, x.level, seed(), epoch_ms(), x.vf0_mib, x.vf_load_mib,
        x.vf_runner_mib, x.vf_dsp_mib, x.vt_mib, x.exp_card, x.exp_peer, x.exp_host,
        x.screen, x.swa_ring, x.max_batch, x.tree_cap, x.pf_kv_cap, x.kvpos_b, x.kv_fmt,
        x.kv_dev, x.kv_host, x.max_ctx, x.slots, x.chunk, x.offload, x.dsp, x.dsp_cap0, x.dsp_cap1, x.dsp_cap2,
        x.dsp_pool, x.dsp_forced_off, x.graph, x.prof, x.pin_new_mib, x.drv_map_mib, x.e2, x.exp_t1, tl);
}

// T3, one for each forward_batch, after its sync. kind: dec (1 token), read (a chunk), blk (block-draft verify), bat (several slots).
// ms = the whole call (wall); ms_lg = inside emit_selected_logits (its sync waits for the step's kernels).
// ink/h2: the next T3 also carries cap = the CUDA graphs captured in its step (0 = every graph replayed, or no graph) and ms_cap =
// the host wall from cudaStreamBeginCapture to the end of cudaGraphInstantiate, summed over those captures (S1H-G27), and
// ms_h2d_wait = the host wall of the token-id copy call (cudaMemcpyAsync to d_tok_ids, the per-step mark; lane R: a stall of the
// driver by a card-row query shows here). The caller sets them (t3_cap) just before t3(); t3() writes them and resets them.
struct T3Cap { int cap = 0; double ms_cap = 0.0, ms_h2d = 0.0; };
inline T3Cap& t3_cap() { static T3Cap c; return c; }
inline void t3(const char* kind, int M, int p0, int L, int graph, double ms, double ms_lg, int lg, int kv_dev, int kv_host, int mk,
               int slots) {
    const T3Cap c = t3_cap();
    t3_cap() = T3Cap{};
    rec(3, "\"kind\":\"%s\",\"M\":%d,\"p0\":%d,\"L\":%d,\"g\":%d,\"ms\":%.3f,\"ms_lg\":%.3f,\"lg\":%d,\"kv_dev\":%d,\"kv_host\":%d,"
           "\"mk\":%d,\"slots\":%d,\"cap\":%d,\"ms_cap\":%.3f,\"ms_h2d_wait\":%.3f",
        kind, M, p0, L, graph, ms, ms_lg, lg, kv_dev, kv_host, mk, slots, c.cap, c.ms_cap, c.ms_h2d);
}

// T4 (INK_TRACE=2), after each T3 or T6: GPU ms since the last T4 by visit class (0 local without message, 1 local with message,
// 2 global) and stage (0 mix and control, 1 projections, 2 ShortConv and KV write, 3 attention, 4 output projection, 5 MoE,
// 6 MoE reduce and ShortConv, 7 head). Stage 7 is outside the visits: read it as the sum over the classes.
inline void t4(const char* src, const double (&ms)[3][8]) {
    if (!emits(4)) return;
    char c[3][224];
    for (int k = 0; k < 3; ++k) {
        const int w = std::snprintf(c[k], sizeof c[k], "[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f]",
                                    ms[k][0], ms[k][1], ms[k][2], ms[k][3], ms[k][4], ms[k][5], ms[k][6], ms[k][7]);
        if (w < 0 || w >= static_cast<int>(sizeof c[k])) std::snprintf(c[k], sizeof c[k], "[-1,-1,-1,-1,-1,-1,-1,-1]");
    }
    rec(4, "\"src\":\"%s\",\"cls\":[%s,%s,%s]", src, c[0], c[1], c[2]);
}

// T5, one for each KV size event: grow / spill (target global KV), dsp_grow / dsp_off (drafter global layer il).
// ms = host wall of the event (it syncs); bytes = device bytes copied; graphs = CUDA graphs it destroys.
inline void t5(const char* ev, int il, int old_cap, int new_cap, int dev, int host, double ms, long long bytes, int graphs) {
    rec(5, "\"ev\":\"%s\",\"il\":%d,\"old\":%d,\"new\":%d,\"dev\":%d,\"host\":%d,\"ms\":%.3f,\"bytes\":%lld,\"graphs\":%d",
        ev, il, old_cap, new_cap, dev, host, ms, bytes, graphs);
}

// T6, one for each draft step. tree: dspark_spec_step_greedy (M nodes, emit tokens; ms_verify = verify + head, which ends with a
// sync; ms_commit = enqueue time only, its GPU time lands in the next sync). blk: dspark_draft (M = drafts + 1; the verify is the
// next T3 with kind blk).
inline void t6(const char* kind, int M, int emit, int pos, double ms_draft, double ms_verify, double ms_commit, int kv_dev, int kv_host,
               int mk, int graph) {
    rec(6, "\"kind\":\"%s\",\"M\":%d,\"emit\":%d,\"pos\":%d,\"ms_draft\":%.3f,\"ms_verify\":%.3f,\"ms_commit\":%.3f,\"kv_dev\":%d,"
           "\"kv_host\":%d,\"mk\":%d,\"g\":%d",
        kind, M, emit, pos, ms_draft, ms_verify, ms_commit, kv_dev, kv_host, mk, graph);
}

// T7, the cache events: req (the serve loop's reuse decision: kind none / full / ckpt, tokens reused and to read), ckpt_save,
// ckpt_restore (ms, bytes), reset (a slot reset).
inline void t7(const char* ev, int slot, const char* kind, int prompt, int reuse, int read, int seq_len, double ms, long long bytes) {
    rec(7, "\"ev\":\"%s\",\"slot\":%d,\"kind\":\"%s\",\"prompt\":%d,\"reuse\":%d,\"read\":%d,\"seq_len\":%d,\"ms\":%.3f,\"bytes\":%lld",
        ev, slot, kind, prompt, reuse, read, seq_len, ms, bytes);
}

// T8, after each T3 and each tree T6: GPU ms of the last 48-visit body from events recorded inside it (inside the CUDA graph when
// one runs): body, prelude (embed and visits 0-5), each core pass (with its state copies), coda (visits 42-47 and the output norm),
// and each global visit [visit, ms]. -1 = not measured. The KV bytes a global visit reads follow from M, mode, p0, kv_dev,
// kv_host and kvpos_b (closed form in ink_trace_tool.py, the one owner of that formula).
struct T8 {
    const char* src = "-";
    int M = 0, mode = 0, p0 = 0, L = 0, kv_dev = 0, kv_host = 0, n_glob = 0, bad = 0;
    long long kvpos_b = 0;
    double ms_body = -1.0, ms_pre = -1.0, ms_coda = -1.0;
    int n_pass = 0;
    double ms_pass[8] = {};
    int n_g = 0;
    int g_visit[16] = {};
    double g_ms[16] = {};
};
inline void t8(const T8& x) {
    if (!emits(8)) return;
    char ps[192] = "";
    size_t pl = 0;
    for (int i = 0; i < x.n_pass && i < 8; ++i) {
        const int w = std::snprintf(ps + pl, sizeof ps - pl, "%s%.3f", i ? "," : "", x.ms_pass[i]);
        if (w < 0) break;
        pl = std::min(sizeof ps - 1, pl + static_cast<size_t>(w));
    }
    char gs[640] = "";
    size_t gl = 0;
    for (int i = 0; i < x.n_g && i < 16; ++i) {
        const int w = std::snprintf(gs + gl, sizeof gs - gl, "%s[%d,%.3f]", i ? "," : "", x.g_visit[i], x.g_ms[i]);
        if (w < 0) break;
        gl = std::min(sizeof gs - 1, gl + static_cast<size_t>(w));
    }
    rec(8, "\"src\":\"%s\",\"M\":%d,\"mode\":%d,\"p0\":%d,\"L\":%d,\"ms_body\":%.3f,\"ms_pre\":%.3f,\"ms_pass\":[%s],\"ms_coda\":%.3f,"
           "\"glob\":[%s],\"kv_dev\":%d,\"kv_host\":%d,\"kvpos_b\":%lld,\"n_glob\":%d,\"bad\":%d",
        x.src, x.M, x.mode, x.p0, x.L, x.ms_body, x.ms_pre, ps, x.ms_coda, gs, x.kv_dev, x.kv_host, x.kvpos_b, x.n_glob, x.bad);
}

}  // namespace ink_trace

// ==== ink/b1 fork (MAYA-PORT-PLAN.md section 4, commit 1a): the switches and the records of VC, VSPLIT, T9, RT, LM and CTL =========
// This section owns the b1 switches. Each switch is read one time. Unset or 0 = the path of the fork below b1, byte for byte.
//   INK_VC=1      VC: each greedy tree verify (its accepted path) is checked against plain one-token decode on the same positions.
//                 A host-side check; the shipped commit runs after it, so the tokens and the state do not change. One VC record a
//                 check (at most kB1VcMax). Each row costs about one plain word: not for timing.
//   INK_VSPLIT=1  VSPLIT: the tree verify uses the split count of the one-token path (16 local, 32 global visits), so each node has
//                 the key-to-split map of the one-token path (k_ink_flash_gqa_splitk). Class B against the shipped verify.
//   INK_RT=1      RT: at M = 1 the top-8 pick and the M = 1 bin tables in one launch (k_ink_b1_route_bin_m1). Class A.
//   INK_LM=1      LM: at M = 1 the stage-1 projections of a visit in one launch; each CTA quantizes its matrix's input
//                 (k_ink_b1_gemv_q8row_m1x). Class A.
//   INK_LM=2      LM with the inputs quantized one time a visit (k_ink_b1_quant_x3), then one launch (k_ink_b1_gemv_q8row_m1xq). Class A.
//   INK_CTL=1     CTL: B1Ctl below chooses a plain word or a tree step at each greedy draft step. Class A only when VC shows an
//                 exact verify, else class B.
//   T9 (with INK_TRACE): pick counts by plane, visit and expert; one RC record at each serve request end and one at the run end.
// Records: one line on stderr, "[ink-b1] " and one JSON object: v, seq (b1 record number from 0), tp (SW, FMT, VC, RC, CTL),
// t_ms (the clock of now_ms), req (requests started), then the fields. The prefix is not "[ink-trace] ", so the readers of the
// trace records do not see these lines. Item T9 writes record RC: the record name T9 belongs to the ink/e2 fork.
#include <cmath>
#include <cstdint>
#include <string>

namespace ink_trace {

inline bool b1_vc() { static const bool v = env_int("INK_VC", 0, 1, 0) == 1; return v; }
inline bool b1_vsplit() { static const bool v = env_int("INK_VSPLIT", 0, 1, 0) == 1; return v; }
inline bool b1_rt() { static const bool v = env_int("INK_RT", 0, 1, 0) == 1; return v; }
inline int b1_lm() { static const int v = env_int("INK_LM", 0, 2, 0); return v; }
inline bool b1_ctl() { static const bool v = env_int("INK_CTL", 0, 1, 0) == 1; return v; }
// ---- ink/taps (S8-D v5, C1-X9): INK_TAP_VISITS = the tap list (comma list of visit indices; unset = the manifest list);
// INK_DRAFT_LOOPS=1 = the drafter runs with INK_LOOPS (taps at the loop rule of ink_tap_visit_at). Each is read once.
inline const std::string& tap_visits_env() {
    static const std::string s = [] { const char* v = strata_one_env("INK_TAP_VISITS"); return std::string(v ? v : ""); }();   // one/inv-b13
    return s;
}
inline bool draft_loops() { static const bool v = env_int("INK_DRAFT_LOOPS", 0, 1, 0) == 1; return v; }
// ---- ink/lkp (lane LKP): INK_LKP=1 = the host lookup drafter as a branch of the drafted tree (ink_lkp.h). Read once.
inline bool lkp() { static const bool v = env_int("INK_LKP", 0, 1, 0) == 1; return v; }
// ---- ink/d2p (S8-D v5): INK_D2P=1 = the drafter BF16 pool from the VRAM plan; INK_DSP_POOL_RESERVE_MIB = the card reserve
// of the plan (unset = INK_E2_FLOOR_MIB); INK_CTX_NEED = the task context of the plan (unset = max_ctx). Each is read once.
inline bool d2p() { static const bool v = env_int("INK_D2P", 0, 1, 0) == 1; return v; }
inline int d2p_reserve_mib() { static const int v = env_int("INK_DSP_POOL_RESERVE_MIB", 0, 65536, -1); return v; }
inline int ctx_need() { static const int v = env_int("INK_CTX_NEED", 1, 1 << 24, 0); return v; }
// ---- ink/r3 (S8-D): INK_R3=1 = the tree-size cap from the measured verify cost of this run. Unset = the RC rule. Read once.
inline bool r3() { static const bool v = env_int("INK_R3", 0, 1, 0) == 1; return v; }
// ---- ink/pln (S8 PLN, DRAFTERS-26NOV rank 1; pln26/patch_ink_pln.py has the rule): INK_PLN=1 = the tree size from the measured
// cost and the calibrated survival; INK_PLN_CAL = the calibration file; INK_TREE_M=n = a forced tree size (the sweep legs);
// INK_PLN_T13=1 = the T13 row with no other PLN switch. Unset = the shipped rule. Each is read once.
inline bool pln() { static const bool v = env_int("INK_PLN", 0, 1, 0) == 1; return v; }
inline int tree_m() { static const int v = env_int("INK_TREE_M", 1, 1 << 16, 0); return v; }
inline bool pln_t13() { static const bool v = env_int("INK_PLN_T13", 0, 1, 0) == 1; return v; }
inline bool pln_any() { return pln() || tree_m() > 0 || pln_t13(); }
inline const char* pln_cal_path() { static const char* v = std::getenv("INK_PLN_CAL"); return (v != nullptr && *v != '\0') ? v : nullptr; }
// ---- ink/dsr (S8-D): INK_DSR=1 = the drafter cap (no latch); INK_DSR_TEST=stale = the gate seed. Read once.
inline bool dsr() { static const bool v = env_int("INK_DSR", 0, 1, 0) == 1; return v; }
inline bool dsr_test_stale() {
    static const bool v = [] { const char* s = std::getenv("INK_DSR_TEST"); return s != nullptr && std::string(s) == "stale"; }();
    return v;
}
struct DsrHook { void (*fn)(void*) = nullptr; void* ctx = nullptr; };
inline DsrHook& dsr_req_end_hook() { static DsrHook h; return h; }
inline void dsr_req_end() { const DsrHook& h = dsr_req_end_hook(); if (h.fn != nullptr) h.fn(h.ctx); if (strata_ot_on()) strata_ot_request_end_ring(); }   // the serve loop, each request end; one/wp10
// ---- ink/drc (S8-D): INK_DRC=1 = drafted or plain by measured rates; INK_DRC_TEST=always_plain|always_spec = the gate seeds.
inline bool drc() { static const bool v = env_int("INK_DRC", 0, 1, 0) == 1; return v; }
inline int drc_test() {   // 0 none, 1 always_plain, 2 always_spec
    static const int v = [] {
        const char* s = std::getenv("INK_DRC_TEST");
        if (s == nullptr) return 0;
        const std::string t(s);
        return (t == "always_plain") ? 1 : (t == "always_spec") ? 2 : 0;
    }();
    return v;
}
struct DrcHook { void (*fn)(void*) = nullptr; void* ctx = nullptr; };
inline DrcHook& drc_req_end_hook() { static DrcHook h; return h; }
inline void drc_req_end() { const DrcHook& h = drc_req_end_hook(); if (h.fn != nullptr) h.fn(h.ctx); }   // the serve loop, each request end
// ---- ink/adl (TB1-A): INK_ADL=1 = the adaptive loop count at the request boundary (patch_ink_adl.py has the rule).
inline bool adl() { static const bool v = env_int("INK_ADL", 0, 1, 0) == 1; return v; }
inline int adl_lo_env() { static const int v = adl() ? env_int("INK_ADL_LO", 1, 64, 0) : 0; return v; }
inline double adl_margin() {   // < 0: the margin signal is off
    static const double v = [] {
        const char* s = adl() ? std::getenv("INK_ADL_MARGIN") : nullptr;
        if (s == nullptr || *s == '\0') return -1.0;
        char* e = nullptr;
        const double d = std::strtod(s, &e);
        if (e == s || *e != '\0' || !(d >= 0.0 && d <= 1.0)) {
            std::fprintf(stderr, "[ink-adl] INK_ADL_MARGIN=%s is not a number 0..1: ignored\n", s);
            return -1.0;
        }
        return d;
    }();
    return v;
}
inline int adl_test() {   // 0 none, 1 always_lo, 2 always_hi
    static const int v = [] {
        const char* s = adl() ? std::getenv("INK_ADL_TEST") : nullptr;
        if (s == nullptr) return 0;
        const std::string t(s);
        return (t == "always_lo") ? 1 : (t == "always_hi") ? 2 : 0;
    }();
    return v;
}
// ---- ink/adl2 (TB1-A, form ADL2): the L of a slot changes only at a session start (patch_ink_adl2.py has the rule).
inline bool adl2() { static const bool v = adl() && env_int("INK_ADL2", 0, 1, 0) == 1; return v; }
inline int adl2_now() { static const int v = adl2() ? env_int("INK_ADL2_NOW", 0, 1 << 30, 0) : 0; return v; }
inline bool adl2_length() { static const bool v = adl2() && env_int("INK_ADL2_LENGTH", 0, 1, 0) == 1; return v; }
inline bool adl2_bad_each() {
    static const bool v = [] {
        const char* s = adl2() ? std::getenv("INK_ADL2_TEST") : nullptr;
        return s != nullptr && std::string(s) == "bad_each";
    }();
    return v;
}
struct Adl2State {
    bool pending = false;   // a bad end at lo: the next session (or the next short re-read) runs at hi
    int sessions = 0, at_start = 0, now = 0, waited = 0;
};
inline Adl2State& adl2_state() { static Adl2State s; return s; }
struct AdlState {
    bool on = false;
    int lo = 0, hi = 0, cur = 0, kv = 0;   // kv: the L of the KV in the slot (0 = none)
    int reqs = 0, reqs_lo = 0, esc = 0, rereads = 0;
    bool loop_seen = false;
    double m_sum = 0.0;
    int m_n = 0;
    void (*set_passes)(void*, int) = nullptr;
    void* ctx = nullptr;
};
inline AdlState& adl_state() { static AdlState s; return s; }
inline void adl_disable(const char* why) {
    AdlState& s = adl_state();
    if (s.on && s.set_passes != nullptr) s.set_passes(s.ctx, s.hi);   // back to the shipped pass count
    s.on = false;
    std::fprintf(stderr, "[ink-adl] {\"tp\":\"OFF\",\"why\":\"%s\"}\n", why);
}
// The backend, after the runner init: hi = num_passes (the manifest), lo = INK_ADL_LO or hi - 1; fn sets the pass count.
inline void adl_init(int num_passes, void (*fn)(void*, int), void* ctx) {
    AdlState& s = adl_state();
    if (!adl()) return;
    if (num_passes < 2) { adl_disable("the model has one pass"); return; }
    s.hi = num_passes;
    s.lo = (adl_lo_env() >= 1 && adl_lo_env() < num_passes) ? adl_lo_env() : num_passes - 1;
    s.cur = (adl_test() == 2) ? s.hi : s.lo;
    s.set_passes = fn; s.ctx = ctx; s.on = true;
    std::fprintf(stderr, "[ink] INK_ADL=1: adaptive loop count, lo %d, hi %d of %d passes; signals loop,nonfinite,length%s; seed %d\n",
                 s.lo, s.hi, num_passes, adl_margin() >= 0.0 ? ",margin" : "", adl_test());
    if (adl2()) {   // ink/adl2
        std::fprintf(stderr, "[ink] INK_ADL2=1: the L changes at a session start; at once when the reuse is %d tokens or less; "
                     "signals loop,nonfinite%s%s; seed %s\n", adl2_now(), adl2_length() ? ",length" : "",
                     adl_margin() >= 0.0 ? ",margin" : "", adl2_bad_each() ? "bad_each" : "none");
    }
}
inline bool adl3() { static const bool v = env_int("INK_ADL3", 0, 1, 0) == 1; return v; }
inline bool adl_drafts_ok() {   // ink/drl + ink/adl3: INK_DRAFT_LOOPS=1 or INK_ADL3=1 keeps drafts at L < hi
    if (adl3()) return true;
    const AdlState& s = adl_state(); return !s.on || s.cur >= s.hi || draft_loops();
}
// The serve loop, at the request start, after the reuse check: returns the reuse to apply (0 = a full re-read).
inline int adl_begin(int reuse) {
    AdlState& s = adl_state();
    if (!s.on) return reuse;
    if (adl2()) {   // ink/adl2: no L change inside a session, except a short re-read (INK_ADL2_NOW)
        Adl2State& t = adl2_state();
        if (reuse == 0) {
            ++t.sessions;
            s.cur = t.pending ? s.hi : s.lo;
            if (t.pending) ++t.at_start;
            t.pending = false;
        } else if (t.pending && reuse <= adl2_now()) {
            s.cur = s.hi;   // the ADL rule below makes this request a re-read (reuse 0)
            t.pending = false;
            ++t.now;
        } else if (t.pending) {
            ++t.waited;
        }
    } else if (reuse == 0) {
        s.cur = s.lo;   // a new session starts at lo
    }
    if (adl_test() == 1) s.cur = s.lo;
    if (adl_test() == 2) s.cur = s.hi;
    int out = reuse;
    if (reuse > 0 && s.kv != 0 && s.kv != s.cur) { out = 0; ++s.rereads; }   // each pass has its own KV
    s.kv = s.cur;
    ++s.reqs;
    if (s.cur < s.hi) ++s.reqs_lo;
    s.loop_seen = false; s.m_sum = 0.0; s.m_n = 0;
    if (s.set_passes != nullptr) s.set_passes(s.ctx, s.cur);
    return out;
}
inline void adl_note_loop() { AdlState& s = adl_state(); if (s.on) s.loop_seen = true; }
// The plain decode step, before the sample: the top-1 margin p1 - p2 (only at L < hi and with INK_ADL_MARGIN set).
inline void adl_note_logits(const float* lg, int V) {
    AdlState& s = adl_state();
    if (!s.on || s.cur >= s.hi || adl_margin() < 0.0 || lg == nullptr || V < 2) return;
    float a = lg[0], b = lg[1];
    if (b > a) std::swap(a, b);
    for (int i = 2; i < V; ++i) { const float x = lg[i]; if (x > a) { b = a; a = x; } else if (x > b) { b = x; } }
    double z = 0.0;
    for (int i = 0; i < V; ++i) z += std::exp(static_cast<double>(lg[i]) - a);
    s.m_sum += (1.0 - std::exp(static_cast<double>(b) - a)) / z;
    ++s.m_n;
}
// The serve loop, at each request end: the bad-answer rule and the RUN record.
inline void adl_req_end(const char* reason, int generated) {
    AdlState& s = adl_state();
    if (!s.on) return;
    const std::string r = (reason != nullptr) ? reason : "";
    const double mg = (s.m_n > 0) ? s.m_sum / s.m_n : -1.0;
    const bool low_margin = adl_margin() >= 0.0 && s.m_n > 0 && mg < adl_margin();
    const bool len_bad = r == "length" && generated > 1 && (!adl2() || adl2_length());   // ink/adl2: length is off by default
    const bool bad = s.cur < s.hi && (s.loop_seen || r == "nonfinite" || len_bad || low_margin || adl2_bad_each());
    const int L = s.cur;
    if (bad && adl_test() == 0) {
        if (adl2()) adl2_state().pending = true; else s.cur = s.hi;   // ink/adl2: the L of the session stays
        ++s.esc;
    }
    std::fprintf(stderr, "[ink-adl] {\"tp\":\"RUN\",\"req\":%d,\"L\":%d,\"next_L\":%d,\"reason\":\"%s\",\"loop\":%d,"
                 "\"margin\":%.4f,\"margin_n\":%d,\"bad\":%d,\"escalations\":%d,\"rereads\":%d,\"reqs_lo\":%d,\"lo\":%d,\"hi\":%d}\n",
                 s.reqs, L, s.cur, r.c_str(), s.loop_seen ? 1 : 0, mg, s.m_n, bad ? 1 : 0, s.esc, s.rereads, s.reqs_lo, s.lo, s.hi);
    if (adl2()) {   // ink/adl2
        const Adl2State& t = adl2_state();
        std::fprintf(stderr, "[ink-adl2] {\"tp\":\"RUN2\",\"req\":%d,\"L\":%d,\"pending\":%d,\"sessions\":%d,\"at_start\":%d,"
                     "\"now\":%d,\"waited\":%d,\"now_max\":%d,\"rereads\":%d}\n",
                     s.reqs, L, t.pending ? 1 : 0, t.sessions, t.at_start, t.now, t.waited, adl2_now(), s.rereads);
    }
    s.loop_seen = false; s.m_sum = 0.0; s.m_n = 0;
}
// ---- ink/dsg (S8-D v5): INK_DSG=1 = the drafter grow degrade (tight grow, suspend, resume). Unset = the RC hard off. Read once.
inline bool dsg() { static const bool v = env_int("INK_DSG", 0, 1, 0) == 1; return v; }
inline bool b1_any() { return b1_vc() || b1_vsplit() || b1_rt() || b1_lm() > 0 || b1_ctl(); }
constexpr int kB1VcMax = 4096;   // VC checks a process at most

inline std::atomic<long long>& b1_seq() { static std::atomic<long long> c{0}; return c; }
inline double b1_num(double x) { return std::isfinite(x) ? x : -1.0; }   // JSON has no inf or nan: -1

#if defined(__GNUC__)
inline void b1_cat(std::string& s, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
#endif
inline void b1_cat(std::string& s, const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n > 0) s.append(buf, static_cast<size_t>(std::min(n, static_cast<int>(sizeof buf) - 1)));
}
// One b1 record of any length: the whole line is made first and written with one fwrite (stderr is unbuffered).
inline void b1_rec(const char* tp, const std::string& body) {
    std::string line;
    b1_cat(line, "[ink-b1] {\"v\":1,\"seq\":%lld,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,", b1_seq().fetch_add(1), tp, now_ms(),
           req_counter().load());
    line += body;
    line += "}\n";
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// SW, one at init when a b1 switch or INK_TRACE is set: the switches as read, and what makes them act on this run.
inline void b1_sw_rec(int rc_ready, int lm_main, int lm_dyn, int graph, int ls) {
    std::string s;
    b1_cat(s, "\"vc\":%d,\"vsplit\":%d,\"rt\":%d,\"lm\":%d,\"ctl\":%d,\"trace\":%d,\"rc\":%d,\"lm_main\":%d,\"lm_dyn\":%d,\"graph\":%d,"
              "\"ls\":%d",
           b1_vc() ? 1 : 0, b1_vsplit() ? 1 : 0, b1_rt() ? 1 : 0, b1_lm(), b1_ctl() ? 1 : 0, level(), rc_ready, lm_main, lm_dyn,
           graph, ls);
    b1_rec("SW", s);
}

// VC, one a check: rows = the accepted path; h_same = rows whose final hidden row is equal to the bit; tok_same = rows where the
// tree's token (screened argmax) = the plain word's token (host argmax of its logits, first maximum: bench and serve greedy);
// tok_body = argmax of the tree row's logits = the plain token (the body alone); tok_head = the tree's token = argmax of the tree
// row's logits (the head method alone); tok_scr = the tree's token = the screened argmax of the plain row; min_margin = the
// smallest top-1 minus top-2 logit of the plain rows.
struct B1Vc {
    int n = 0, rows = 0, h_same = 0, tok_same = 0, tok_body = 0, tok_head = 0, tok_scr = 0, first_bad = -1;
    int M = 0, p0 = 0, kv_fmt = 0, kv_host = 0, vsplit = 0;
    double max_dh = 0.0, max_dlg = 0.0, min_margin = 0.0;
};
inline void b1_vc_rec(const B1Vc& x) {
    std::string s;
    b1_cat(s, "\"n\":%d,\"rows\":%d,\"h_same\":%d,\"tok_same\":%d,\"tok_body\":%d,\"tok_head\":%d,\"tok_scr\":%d,\"first_bad\":%d,"
              "\"max_dh\":%.6g,\"max_dlg\":%.6g,\"min_margin\":%.6g,\"M\":%d,\"p0\":%d,\"kv_fmt\":%d,\"kv_host\":%d,\"vsplit\":%d",
           x.n, x.rows, x.h_same, x.tok_same, x.tok_body, x.tok_head, x.tok_scr, x.first_bad, b1_num(x.max_dh), b1_num(x.max_dlg),
           b1_num(x.min_margin), x.M, x.p0, x.kv_fmt, x.kv_host, x.vsplit);
    b1_rec("VC", s);
}

// RC (item T9): the pick counts cnt[plane][visit][expert]; plane 0 decode rows, 1 verify rows, 2 read rows. final = 1 at the run end.
inline void b1_rc_rec(const uint32_t* cnt, int planes, int visits, int experts, int final_rec) {
    std::string s;
    s.reserve(static_cast<size_t>(planes) * static_cast<size_t>(visits) * static_cast<size_t>(experts) * 4u + 256u);
    unsigned long long sum[4] = {};
    const size_t pv = static_cast<size_t>(visits) * static_cast<size_t>(experts);
    for (int p = 0; p < planes && p < 4; ++p)
        for (size_t i = 0; i < pv; ++i) sum[p] += cnt[static_cast<size_t>(p) * pv + i];
    b1_cat(s, "\"final\":%d,\"planes\":%d,\"visits\":%d,\"experts\":%d,\"sum\":[", final_rec, planes, visits, experts);
    for (int p = 0; p < planes && p < 4; ++p) b1_cat(s, "%s%llu", p ? "," : "", sum[p]);
    s += "],\"cnt\":[";
    for (int p = 0; p < planes; ++p) {
        s += p ? ",[" : "[";
        for (int v = 0; v < visits; ++v) {
            s += v ? ",[" : "[";
            for (int e = 0; e < experts; ++e) {
                char b[16];
                const int n = std::snprintf(b, sizeof b, "%s%u", e ? "," : "",
                                            static_cast<unsigned>(cnt[static_cast<size_t>(p) * pv + static_cast<size_t>(v) * experts + e]));
                if (n > 0) s.append(b, static_cast<size_t>(n));
            }
            s += "]";
        }
        s += "]";
    }
    s += "]";
    b1_rec("RC", s);
}

// The CTL rule (host only). The backend calls choose() at the start of each greedy draft step and tree_done() after a tree step.
// A sample is the host time from one step's start to the next step's start, when the next step follows it (its anchor is the
// last step's end): a plain word and a tree step then pay the same serve-loop costs. Gain = emit x c_plain / c_tree (tokens a
// second with drafts against plain). Named constants, with their source:
struct B1Ctl {
    static constexpr double kPriorPlainMs = 19.2;  // plain word at 8K [measured: REDACTED brief, 23 Nov]
    static constexpr double kPriorTreeMs = 30.2;   // tree step at 8K: kPriorEmit tokens at 63 tok/s [63 measured; the split estimate]
    static constexpr double kPriorEmit = 1.9;      // tokens a tree step [estimate]
    static constexpr double kKeepPlain = 0.9;      // c_plain = 0.9 old + 0.1 new (Maya SpecCtl took_plain)
    static constexpr double kKeepTree = 0.8;       // c_tree = 0.8 old + 0.2 new (Maya SpecCtl took_spec)
    static constexpr double kKeepEmit = 0.85;      // emit = 0.85 old + 0.15 new (Maya SpecCtl decay of the acceptance counts)
    static constexpr double kGainMin = 1.0;        // a tree step only when the gain is at least this
    static constexpr int kLookEvery = 8;           // after this many plain words in a row, one tree step (Maya SpecCtl probe)
    static constexpr double kGapFactor = 4.0;      // a step time above kGapFactor x its mean is a gap (a new request), not a sample
    static constexpr int kHostKeysMax = 0;         // a plain word when the step reads more host KV positions than this [measured:
                                                   // drafts with host KV about 2x slower, 32K ladder 4.4 against 9.0 tok/s]
    static constexpr int kPlain = 0, kTree = 1;
    static constexpr int kWhyHost = 0, kWhyLook = 1, kWhyGain = 2;
    double c_plain = kPriorPlainMs, c_tree = kPriorTreeMs, emit = kPriorEmit;
    int plain_run = 0;
    int last = -1, last_anchor = -1, last_end = -1;
    double last_t = 0.0, last_dt = -1.0;
    long long n_plain = 0, n_tree = 0, n_host = 0, n_look = 0, n_samples = 0;
    double gain() const { return c_tree > 0.0 ? emit * c_plain / c_tree : 0.0; }
    int choose(int anchor, double t_ms, int host_keys, int& why) {
        last_dt = -1.0;
        if (last >= 0 && anchor == last_end) {
            const double dt = t_ms - last_t;
            if (last == kPlain && dt > 0.0 && dt < kGapFactor * c_plain) {
                c_plain = kKeepPlain * c_plain + (1.0 - kKeepPlain) * dt;
                last_dt = dt;
                ++n_samples;
            } else if (last == kTree && dt > 0.0 && dt < kGapFactor * c_tree) {
                c_tree = kKeepTree * c_tree + (1.0 - kKeepTree) * dt;
                last_dt = dt;
                ++n_samples;
            }
        }
        int c = kTree;
        if (host_keys > kHostKeysMax) { c = kPlain; why = kWhyHost; ++n_host; }
        else if (plain_run >= kLookEvery) { c = kTree; why = kWhyLook; ++n_look; }
        else { c = (gain() >= kGainMin) ? kTree : kPlain; why = kWhyGain; }
        if (c == kPlain) { ++plain_run; ++n_plain; last_end = anchor + 1; }
        else { plain_run = 0; ++n_tree; last_end = -1; }
        last = c;
        last_anchor = anchor;
        last_t = t_ms;
        return c;
    }
    void tree_done(int anchor, int emitted) {
        if (last != kTree || anchor != last_anchor || emitted < 1) return;
        emit = kKeepEmit * emit + (1.0 - kKeepEmit) * emitted;
        last_end = anchor + emitted;
    }
};
inline void b1_ctl_rec(const B1Ctl& c, int anchor, int choice, int why, int host_keys) {
    static const char* const kWhy[3] = {"host", "look", "gain"};
    std::string s;
    b1_cat(s, "\"pos\":%d,\"choice\":\"%s\",\"why\":\"%s\",\"host_keys\":%d,\"c_plain\":%.3f,\"c_tree\":%.3f,\"emit\":%.4f,"
              "\"gain\":%.4f,\"run\":%d,\"dt\":%.3f,\"n_plain\":%lld,\"n_tree\":%lld,\"n_samples\":%lld",
           anchor, choice == B1Ctl::kPlain ? "plain" : "tree", (why >= 0 && why < 3) ? kWhy[why] : "-", host_keys, c.c_plain, c.c_tree,
           c.emit, c.gain(), c.plain_run, c.last_dt, c.n_plain, c.n_tree, c.n_samples);
    b1_rec("CTL", s);
}

// T9: the serve loop calls b1_req_end() at each request end (with INK_TRACE); the CUDA backend registers the flush of the counts.
struct B1Hook { void (*fn)(void*) = nullptr; void* ctx = nullptr; };
inline B1Hook& b1_req_end_hook() { static B1Hook h; return h; }
inline void b1_req_end() { const B1Hook& h = b1_req_end_hook(); if (h.fn != nullptr) h.fn(h.ctx); }

// ==== ink/sf4mma-v3 (lever SF4-MMA v3, class B, BT-NOTES R5; lane S8-K) ===========================================================
// INK_SF4V3=1: the v3 gate+up kernel (32 features a block, one x stage a block) + the v2 down kernel, where the SF4-MMA rule holds.
// Unset or 0: the parent path, byte for byte.
inline bool sf4_v3() { static const bool v = env_int("INK_SF4V3", 0, 1, 0) == 1; return v; }
inline void sf4v3_ran() {   // RUN: one a process (also when the launch goes into a CUDA graph)
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-sf4v3] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"k\":\"gu3\"}\n", now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/skpf (lever SK-PF, class A; lane S8-K, SF4-DECIDE.md 4) ================================================================
// INK_SKPF=1: the S_K expert launchers (mask != 0) run the _pf copies of the shipped per-format kernels: the superblock loop of a
// lane unrolled by 3 (the shipped text has "#pragma unroll 1"), a lower min-blocks hint; the same arithmetic in the same order.
// Unset or 0: the parent path, byte for byte.
inline bool skpf() { static const bool v = env_int("INK_SKPF", 0, 1, 0) == 1; return v; }
inline void skpf_ran() {   // RUN: one a process, at the first decode launch (also when it goes into a CUDA graph)
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-skpf] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\"}\n", now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/h1 (lever H1, class A; lane KFIX, batch19/NOTES-H1.md) =================================================================
// INK_H1=1: a greedy logits row with no penalties takes its first-max argmax and its finite flag from the card (8 B a row to the
// host, not 800 KB); the logits values are the parent's. Unset or 0: the parent path.
inline bool h1() { static const bool v = env_int("INK_H1", 0, 1, 0) == 1; return v; }
inline void h1_ran(int rows) {   // RUN: one a process, at the first H1 head
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-h1] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"rows\":%d}\n", now_ms(), req_counter().load(), rows);
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/mcliff (lever MCLIFF, class A; lane KFIX, batch11/kfix/NOTES.md) =====================================================
// INK_MCLIFF=1: the Q8L BF16 GEMV at M 9..16 runs as 2 passes of k_ink_q8l_bf16_mc<8> (KT 256, the KT of <16>): bit-identical.
// Only when 4 x the weight bytes <= the L2 size of the device. Unset or 0: the parent path.
inline bool mcliff() { static const bool v = env_int("INK_MCLIFF", 0, 1, 0) == 1; return v; }
inline void mcliff_ran(int m, int grid) {   // RUN: one a process, at the first two-pass launch
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-mcliff] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"m\":%d,\"grid\":%d}\n",
           now_ms(), req_counter().load(), m, grid);
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/f32t (lever B8-2 F32-T, class A; lane B8, s8b8/B8-BATCH.md) ============================================================
// INK_F32T=1: the F32 GEMV at 2 <= M <= 16 with one warp a (row, token) pair and 6 rounds of loads in flight; the fmaf chain and
// the warp sum of each pair are the shipped ones (bit-identical). Unset or 0: the parent path, byte for byte.
inline bool f32t() { static const bool v = env_int("INK_F32T", 0, 1, 0) == 1; return v; }
inline void f32t_ran() {   // RUN: one a process, at the first decode launch (also when it goes into a CUDA graph)
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-f32t] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\"}\n", now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/f32split (lever F32SPLIT, class A; lane KFIX, batch11/kfix/NOTES.md) =================================================
// INK_F32SPLIT=1: the F32 GEMV at 1 <= M <= 16 runs k_ink_gemv_f32_tw<WPB> (the F32-T pair map, WPB warps a CTA from the SM
// count): bit-identical. Unset or 0: the parent path.
inline bool f32split() { static const bool v = env_int("INK_F32SPLIT", 0, 1, 0) == 1; return v; }
inline void f32split_ran(int m, int wpb, int grid) {   // RUN: one a process, at the first launch
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-f32split] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"m\":%d,\"wpb\":%d,\"grid\":%d}\n",
           now_ms(), req_counter().load(), m, wpb, grid);
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/rtr (lever ROUTER, class A; lane S8-K, B5-S8K.md 4) ===================================================================
// INK_RTR=1: the router GEMV with one barrier for all tokens, and the F32 GEMV with 3 rounds of loads in flight; the same sums in the
// same order (bit-identical). Unset or 0: the parent path, byte for byte.
inline bool rtr() { static const bool v = env_int("INK_RTR", 0, 1, 0) == 1; return v; }
inline void rtr_ran(int form) {   // RUN: one a form a process (1 router, 2 f32), at the first decode launch
    static std::atomic<int> seen{0};
    if (form < 1 || form > 2) return;
    const int bit = 1 << form;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    std::string line;
    b1_cat(line, "[ink-rtr] {\"v\":1,\"seq\":%d,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"form\":\"%s\"}\n",
           form - 1, now_ms(), req_counter().load(), form == 1 ? "router" : "f32");
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/mxg (lever B8-1 MXG, class A; lane B8, s8b8/B8-BATCH.md) ===============================================================
// INK_MXG=1: a linear_multi() group with BF16 and Q8_ROW matrices and one x runs as one launch a format (one x quant for the
// Q8_ROW part), with the kernels that linear() runs for one matrix; each row is bit-identical. Unset or 0: the parent path.
inline bool mxg() { static const bool v = env_int("INK_MXG", 0, 1, 0) == 1; return v; }
inline void mxg_ran(int nq, int nb) {   // RUN: one a process, at the first split (also when it goes into a CUDA graph)
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-mxg] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"q8row\":%d,\"bf16\":%d}\n",
           now_ms(), req_counter().load(), nq, nb);
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/sf4xs (lever SF4-XS, class A; lane S8-K, B5-S8K.md 7.4) =================================================================
// INK_SF4XS=1: the M < 24 SF4/MX8 decode branch converts x (and later h) to FP16 one time a step with the shipped expression, and
// copies of the shipped kernels copy those FP16 rows into shared memory with no per-CTA conversion: the same s_x / s_h values, the
// same arithmetic, bit-identical. Unset or 0: the parent path, byte for byte.
inline bool sf4xs() { static const bool v = env_int("INK_SF4XS", 0, 1, 0) == 1; return v; }
inline void sf4xs_ran() {   // RUN: one a process, at the first decode launch (also when it goes into a CUDA graph)
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-sf4xs] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\"}\n", now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/dense-t (lever DENSE-T, class A; lane S8-K, PF-S8K.md 6) ===============================================================
// INK_DENSET=1 (with INK_Q8L=1): the Q8L dense GEMVs at M 2..16 with 4 rows a 16-lane group (one x load for 4 rows); the same sum
// order a row as Q8L (bit-identical). Unset or 0: the parent path, byte for byte.
inline bool denset() { static const bool v = env_int("INK_DENSET", 0, 1, 0) == 1; return v; }
// ink/dense-t2: the BF16 form of DENSE-T only with INK_DENSET_BF16=1 (ink-b5-1: the BF16 form loses at M <= 8).
inline bool denset_bf16() { static const bool v = denset() && env_int("INK_DENSET_BF16", 0, 1, 0) == 1; return v; }
inline void denset_ran(int form) {   // RUN: one a form a process (1 q8row, 2 bf16), at the first decode launch
    static std::atomic<int> seen{0};
    if (form < 1 || form > 2) return;
    const int bit = 1 << form;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    std::string line;
    b1_cat(line, "[ink-denset] {\"v\":1,\"seq\":%d,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"form\":\"%s\"}\n",
           form - 1, now_ms(), req_counter().load(), form == 1 ? "q8row" : "bf16");
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/dt3b (lever DT3-B, class A; lane B10, batch10/B10-BUDGET.md) =========================================================
// INK_DT3B=1 (with INK_Q8L=1): the BF16 multi-projection GEMVs at 2 <= M <= 16 run the DENSE-T form k_ink_dt_bf16 (one x load for
// 4 rows; bit-identical to Q8L) only when its grid gives each SM of the device at least one CTA. Unset or 0: the parent path.
inline bool dt3b() { static const bool v = env_int("INK_DT3B", 0, 1, 0) == 1; return v; }
inline void dt3b_ran(int grid, int sms) {   // RUN: one a process, at the first gated launch
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-dt3b] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"grid\":%d,\"sms\":%d}\n",
           now_ms(), req_counter().load(), grid, sms);
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/dntc (lever DN-TC, class B; lane B11, batch11/NOTES.md) ===============================================================
// INK_DNTC=1: the BF16 dense GEMVs at 2 <= M <= 16 run k_ink_dntc_bf16 (mma m16n8k16 bf16, x as hi + lo BF16, FP32 sums).
// Unset or 0: the parent path.
inline bool dntc() { static const bool v = env_int("INK_DNTC", 0, 1, 0) == 1; return v; }
// ink/dntc2: INK_DNTC_VERIFY=1 (with INK_DNTC=1): DN-TC also under exact_fp32_x (the tree verify; class C). Unset or 0: DN-TC as is.
inline bool dntc_verify() { static const bool v = dntc() && env_int("INK_DNTC_VERIFY", 0, 1, 0) == 1; return v; }
inline void dntc_ran(int site, int m, int grid) {   // RUN: one a process, at the first DN-TC launch (site 1 linear_multi, 0 linear)
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-dntc] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"site\":%d,\"m\":%d,\"grid\":%d}\n",
           now_ms(), req_counter().load(), site, m, grid);
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/nact (trace only; lane S8-K, PF-S8K.md 5) ==============================================================================
// INK_NACT=1: the active-expert histogram of the MoE calls by format and M (ink_moe_cuda.cuh, [ink-nact] lines at exit).
// Unset or 0: the parent path, byte for byte.
inline bool nact_on() { static const bool v = env_int("INK_NACT", 0, 1, 0) == 1; return v; }

// ==== ink/sf4pd (lever MOE-1 SF4-PD, class A; lane MOE, moe26/MOE26-RANK.md) ===================================================
// INK_SF4PD=1: the M < 24 decode branch runs k_ink_moe_gu_sf4_mx8_pd / k_ink_moe_dn_sf4_mx8_pd: copies of the shipped kernels with
// the FP4 decode by byte permutes (the same half2 bits); the same arithmetic in the same order (bit-exact).
// Unset or 0: the parent path, byte for byte.
inline bool sf4pd() { static const bool v = env_int("INK_SF4PD", 0, 1, 0) == 1; return v; }
inline void sf4pd_ran() {   // RUN: one a process, at the first decode launch (also when it goes into a CUDA graph)
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-sf4pd] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\"}\n", now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/sf4m8 (lever SF4M8, class A; unit sf4, wf28; needs the ink/sf4zs kernels) ================================================
// INK_SF4M8=1 (with the RL1 FP16 workspace, INK_RL1=1): for 5 <= M < 24 the M < 24 decode branch runs the SF4ZS kernels at
// MAX_M = 8 (k_ink_moe_gu_sf4_mx8_zs<8> / k_ink_moe_dn_sf4_mx8_zs<8>): one read of each expert body for up to 8 rows (parent:
// one read a chunk of 4 rows). The same arithmetic for each row in the same order (bit-exact). Unset or 0: the parent path.
inline bool sf4m8_on() { static const bool v = env_int("INK_SF4M8", 0, 1, 0) == 1; return v; }
inline void sf4m8_ran(int M, int occ_gu_pd4, int occ_gu_zs8, int occ_dn_pd4, int occ_dn_zs8) {   // RUN: one a process (the caller)
    std::string line;
    b1_cat(line, "[ink-sf4m8] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"k\":\"sf4_mx8_zs8\",\"M\":%d,\"occ\":[%d,%d,%d,%d],\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\"}\n",
           M, occ_gu_pd4, occ_gu_zs8, occ_dn_pd4, occ_dn_zs8, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void sf4m8_skip(int why) {   // SKIP: one a process; why 1 = no RL1 FP16 workspace (INK_RL1 is not 1)
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-sf4m8] {\"v\":1,\"seq\":0,\"tp\":\"SKIP\",\"why\":%d,\"t_ms\":%.3f,\"req\":%lld}\n", why, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/sf4zs (lever SF4ZS, class A; lane SF4ZS, batch64; Neon WRITE-MOE.md rank 1) ==========================================
// INK_SF4ZS=1 (with the RL1 FP16 workspace, INK_RL1=1): the M < 24 decode branch converts x and h to FP16 one time a visit
// (k_ink_sf4xs_cvt, the expression of the s_x / s_h stage) and runs k_ink_moe_gu_sf4_mx8_zs / k_ink_moe_dn_sf4_mx8_zs: the SF4PD
// kernels with no shared memory (the FP16 rows through __ldg); the same arithmetic in the same order (bit-exact).
// Unset or 0: the parent path, byte for byte. Read one time.
inline bool sf4zs_on() { static const bool v = env_int("INK_SF4ZS", 0, 1, 0) == 1; return v; }
inline void sf4zs_ran(int M, int occ_gu_pd, int occ_gu_zs, int occ_dn_pd, int occ_dn_zs) {   // RUN: one a process (the caller)
    std::string line;
    b1_cat(line, "[ink-sf4zs] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"k\":\"sf4_mx8_zs\",\"M\":%d,\"occ\":[%d,%d,%d,%d],\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\"}\n",
           M, occ_gu_pd, occ_gu_zs, occ_dn_pd, occ_dn_zs, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void sf4zs_skip(int why) {   // SKIP: one a process; why 1 = no RL1 FP16 workspace (INK_RL1 is not 1)
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-sf4zs] {\"v\":1,\"seq\":0,\"tp\":\"SKIP\",\"why\":%d,\"t_ms\":%.3f,\"req\":%lld}\n", why, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/sf4m8v2 (lever SF4M8V2 v2, class A; unit sf4, wf28b; K-tiled SMEM MAX_M 8) ===============================================
// INK_SF4M8V2=1: for 5 <= M < 24 the M < 24 decode branch runs k_ink_moe_gu_sf4_mx8_m8<8> / k_ink_moe_dn_sf4_mx8_m8<8>: one read
// of each expert body for up to 8 rows, K-tiled SMEM (12,288 B GU / 10,240 B DN), 0 cvt launches, 0 L1 activation thrash, and
// __launch_bounds__(128, 6). The same arithmetic for each row in the same order (bit-exact). Unset or 0: the parent path.
inline bool sf4m8v2_on() { static const bool v = env_int("INK_SF4M8V2", 0, 1, 0) == 1; return v; }
inline void sf4m8v2_ran(int M, const int* o, const int* rg, const int* lc, const int* sm) {   // RUN: one a process (the caller)
    std::string line;
    b1_cat(line, "[ink-sf4m8v2] {\"v\":2,\"seq\":0,\"tp\":\"RUN\",\"k\":\"sf4_mx8_m8\",\"M\":%d,"
           "\"occ\":[%d,%d,%d,%d],\"regs\":[%d,%d,%d,%d],\"local\":[%d,%d,%d,%d],\"smem\":[%d,%d,%d,%d],"
           "\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\"}\n",
           M, o[0], o[1], o[2], o[3], rg[0], rg[1], rg[2], rg[3], lc[0], lc[1], lc[2], lc[3],
           sm[0], sm[1], sm[2], sm[3], now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/moebin (lever MOEBIN, class A; lane MOEBIN, batch65; Neon WRITE-MOE.md rank 3) =========================================
// INK_MOEBIN=1: the M < 24 decode branch runs k_ink_moebin_lists after k_ink_moe_bin (compact per-format lists); the SF4PD
// and the S_K mask launches read the list of their format; h is quantized only on the rows of the S_K experts. The same
// kernels, the same arithmetic (bit-exact). Unset or 0: the parent path, byte for byte. Read one time.
inline bool moebin_on() { static const bool v = env_int("INK_MOEBIN", 0, 1, 0) == 1; return v; }
inline void moebin_ran(int part, int M, int max_act, int grid, int launches) {   // RUN: one a part a process (1 SF4, 2 S_K)
    static std::atomic<int> seen{0};
    if (((seen.fetch_or(1 << part) >> part) & 1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-moebin] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"part\":%d,\"M\":%d,\"max_act\":%d,\"grid\":%d,\"launches\":%d,\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\"}\n",
           part, M, max_act, grid, launches, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void moebin_cta(int M, int P, int nact, int sf4_gu, int sf4_dn, int sk_gu, int sk_dn, int rows_sk, int cta_sf4_grid,
                       int cta_sf4_live, int cta_sk_grid, int cta_sk_live, int q_warps_parent, int q_warps_live) {   // CTA: one a process
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-moebin] {\"v\":1,\"seq\":1,\"tp\":\"CTA\",\"M\":%d,\"P\":%d,\"nact\":%d,\"sf4_gu\":%d,\"sf4_dn\":%d,\"sk_gu\":%d,\"sk_dn\":%d,\"rows_sk\":%d,"
           "\"cta_sf4_grid\":%d,\"cta_sf4_live\":%d,\"cta_sk_grid\":%d,\"cta_sk_live\":%d,\"q_warps_parent\":%d,\"q_warps_live\":%d,\"t_ms\":%.3f}\n",
           M, P, nact, sf4_gu, sf4_dn, sk_gu, sk_dn, rows_sk, cta_sf4_grid, cta_sf4_live, cta_sk_grid, cta_sk_live, q_warps_parent, q_warps_live, now_ms());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void moebin_skip(int why) {   // SKIP: one a process; why 1 = no lists in the workspace, 2 = the INK_RT M = 1 tables
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-moebin] {\"v\":1,\"seq\":0,\"tp\":\"SKIP\",\"why\":%d,\"t_ms\":%.3f,\"req\":%lld}\n", why, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/sf4w2 (lever SF4W2, class A; unit sf4, SF4-NEON.md) ==================================================================
// INK_SF4W2=1: the M < 24 decode branch runs k_ink_moe_gu_sf4_w2 / k_ink_moe_dn_sf4_w2: wide 256-thread CTAs (32 features/CTA,
// grid.x=36 for M>=2; 128-thread grid.x=72 for M==1), float4 staging, bit-equal fast 16-PRMT FP4 decode, and depth-2 __ldg
// weight prefetch; the same arithmetic in the same order (bit-exact). Unset or 0: the parent path, byte for byte. Read one time.
inline bool sf4w2_on() { static const bool v = env_int("INK_SF4W2", 0, 1, 0) == 1; return v; }
inline void sf4w2_ran(int M, const int* o, const int* rg, const int* lc, const int* sm) {   // RUN: one a process (the caller)
    std::string line;
    b1_cat(line, "[ink-sf4w2] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"k\":\"sf4_w2\",\"M\":%d,"
           "\"occ\":[%d,%d,%d,%d],\"regs\":[%d,%d,%d,%d],\"local\":[%d,%d,%d,%d],\"smem\":[%d,%d,%d,%d],"
           "\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\"}\n",
           M, o[0], o[1], o[2], o[3], rg[0], rg[1], rg[2], rg[3], lc[0], lc[1], lc[2], lc[3],
           sm[0], sm[1], sm[2], sm[3], now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/sf4q8x (lever MOE-4 SF4Q8X, class B; lane MOE4, batch10/moe4/patch_ink_MOE4.py) =======================================
// INK_SF4Q8X=1: the M < 24 decode branch runs the SF4 experts on dp4a with Q8_1_G32 x and h (k_ink_moe_gu_sf4_q8x,
// k_ink_sf4q8x_quant_h, k_ink_moe_dn_sf4_q8x) in a layer with no MX8 and no GGUF experts. Class B (x / h int8 rounding).
// Unset or 0: the parent path, byte for byte.
inline bool sf4q8x() { static const bool v = env_int("INK_SF4Q8X", 0, 1, 0) == 1; return v; }
inline void sf4q8x_ran() {   // RUN: one a process, at the first decode launch (also when it goes into a CUDA graph)
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-sf4q8x] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"x\":\"q8_1_g32\",\"h\":\"q8_1_g32\"}\n", now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/sf4pdxs (lever SF4-PDXS, class A; lane KFIX, batch11/kfix/NOTES.md) ==================================================
// INK_SF4PDXS=1: the M < 24 decode branch runs k_ink_moe_gu_sf4_mx8_pd_xs / k_ink_moe_dn_sf4_mx8_pd_xs: the XS kernels with the
// PD decode (the same half2 bits) and the FP16 x / h of the step (the same bits); bit-exact. Unset or 0: the parent path.
inline bool sf4pdxs() { static const bool v = env_int("INK_SF4PDXS", 0, 1, 0) == 1; return v; }
inline void sf4pdxs_ran() {   // RUN: one a process, at the first decode launch (also when it goes into a CUDA graph)
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-sf4pdxs] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\"}\n", now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/sf4pf (lever SF4-PF, class A; lane S8-K, SF4-DECIDE.md 4) ==============================================================
// INK_SF4PF=1: the M < 24 decode branch runs k_ink_moe_gu_sf4_mx8_pf / k_ink_moe_dn_sf4_mx8_pf: copies of the shipped kernels
// with the SF4 weight and scale loads of a lane issued before its first FMA; the same arithmetic in the same order (bit-exact).
// Unset or 0: the parent path, byte for byte.
inline bool sf4pf() { static const bool v = env_int("INK_SF4PF", 0, 1, 0) == 1; return v; }
inline void sf4pf_ran() {   // RUN: one a process, at the first decode launch (also when it goes into a CUDA graph)
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-sf4pf] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\"}\n", now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/hc2d (lever HC2-D, BT-NOTES R1; lane S8-K) =============================================================================
// INK_HC2D=1: the drafter's base logits (emit_dspark_backbone, the S6_K head, no screen, no FP16 copy) through the HC2 GEMV.
// Unset or 0: the parent path, byte for byte.
inline bool hc2d() { static const bool v = env_int("INK_HC2D", 0, 1, 0) == 1; return v; }
// ---- ink/hc2dl (lever B8-3 HC2-DL, class B; lane B8, s8b8/B8-8K.md): INK_HC2DL=1 = the unpooled S5_K / S6_K drafter matrices
// through hc2dl_sk_gemv_kernel (no BF16 conversion pass, no cuBLAS). Unset or 0: the parent path, byte for byte.
inline bool hc2dl() { static const bool v = env_int("INK_HC2DL", 0, 1, 0) == 1; return v; }
inline void hc2dl_ran(int fmt, int rows, int K) {   // RUN: one a process, at the first launch (also inside a CUDA graph capture)
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-hc2dl] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"draft\",\"fmt\":%d,\"rows\":%d,\"K\":%d}\n",
           now_ms(), req_counter().load(), fmt, rows, K);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ---- ink/hc2dl2 (lever HC2-DL2, class A; lane KFIX, batch15/NOTES-HC2DL2.md): INK_HC2DL2=1 = the HC2-DL drafter matrices with
// fewer rows a CTA (64 / 32 / 16 / 8 by the SM count), the same chain a output (bit-exact to HC2-DL). Unset or 0: the parent path.
inline bool hc2dl2() { static const bool v = env_int("INK_HC2DL2", 0, 1, 0) == 1; return v; }
inline void hc2dl2_ran(int fmt, int rows, int K, int V, int rb, int sms) {   // RUN: one a process, at the first launch
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-hc2dl2] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"draft\",\"fmt\":%d,\"rows\":%d,\"K\":%d,\"V\":%d,\"rb\":%d,\"sms\":%d}\n",
           now_ms(), req_counter().load(), fmt, rows, K, V, rb, sms);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void hc2d_rec(const char* tp, const std::string& body) {
    static std::atomic<long long> seq{0};
    std::string line;
    b1_cat(line, "[ink-hc2d] {\"v\":1,\"seq\":%lld,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,", seq.fetch_add(1), tp, now_ms(),
           req_counter().load());
    line += body;
    line += "}\n";
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void hc2d_ran(int rows, int fmt, int vocab, int one_pass) {   // RUN: one a process (at the graph capture or the first launch)
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string s;
    b1_cat(s, "\"rows\":%d,\"fmt\":%d,\"vocab\":%d,\"one_pass\":%d", rows, fmt, vocab, one_pass);
    hc2d_rec("RUN", s);
}
inline void hc2d_skip(int why, int fmt) {   // SKIP: 1 layer_split, 2 fmt, 3 shape; one a reason a process
    static std::atomic<int> seen{0};
    if (why < 1 || why > 3) return;
    const int bit = 1 << why;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    static const char* const kWhy[4] = {"-", "layer_split", "fmt", "shape"};
    std::string s;
    b1_cat(s, "\"why\":\"%s\",\"fmt\":%d", kWhy[why], fmt);
    hc2d_rec("SKIP", s);
}

// ==== ink/hc2p (lever HC2P, BT-NOTES R2; lane S8-K) ==============================================================================
// INK_HC2P=1: the HC2 head GEMV in one pass for 1..16 rows (hc2::hc2_v4_rows), wherever HC2 v3 or HC2-D runs. The rows are
// bit-identical to HC2 v3 (the same sum order). Unset or 0: the parent path, byte for byte.
// ==== ink/m12 (lever M12, class A; lane KFIX, batch25/NOTES-B25.md) =============================================================
// INK_M12=1: the verify head at 9..16 rows in one pass of hc2dl_sk_gemv_kernel<16, S6> (no 73.7 KB x stage); the same logits.
// Unset or 0: the parent path.
inline bool m12() { static const bool v = env_int("INK_M12", 0, 1, 0) == 1; return v; }
inline void m12_ran(int rows) {   // RUN: one a process, at the first launch
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-m12] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"rows\":%d,\"part\":\"head\"}\n",
           now_ms(), req_counter().load(), rows);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline bool hc2p() { static const bool v = env_int("INK_HC2P", 0, 1, 0) == 1; return v; }
// ==== ink/hc2pocc (lever HC2P-OCC, class A; lane B10): the head at n <= 8 rows on the hc2dl S6_K kernel (no shared x stage) ====
inline bool hc2pocc() { static const bool v = env_int("INK_HC2POCC", 0, 1, 0) == 1; return v; }
inline void hc2pocc_ran(int rows) {   // RUN: one a process, at the first verify head call it routes
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-hc2pocc] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"head\",\"rows\":%d}\n",
           now_ms(), req_counter().load(), rows);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void hc2p_ran(int m, int mr_max, int optin_kb) {   // RUN: one a process
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-hc2p] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"m\":%d,\"mr_max\":%d,\"optin_kb\":%d}\n",
           now_ms(), req_counter().load(), m, mr_max, optin_kb);
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/q8l (lever Q8L, class A; lane B2D, b2design/B2-DESIGN.md) ==========================================================
// INK_Q8L=1: the multi-projection dense GEMVs with 2 <= M <= 16 run k_ink_q8l_q8row / k_ink_q8l_bf16 (the x through L1, no shared
// stage, 4 weight loads in flight a lane). Each lane keeps the shipped sum order, so the outputs are the shipped outputs bit for bit.
// Unset or 0: the parent path, byte for byte.
// ==== ink/q8dn (lever Q8-DN, class C; lane KFIX, batch25/NOTES-B25.md) ========================================================
// INK_Q8DN=1: the Q8_ROW dense GEMV at 2 <= M <= 16 (cc >= 80) in the DN-TC2 form: int8 mma, exact int32 sums a 64-value group, one
// fmaf a group, a fixed-order 4-warp sum. The float order changes (class C). Unset or 0: the parent path.
inline bool q8dn() { static const bool v = env_int("INK_Q8DN", 0, 1, 0) == 1; return v; }
inline void q8dn_ran(int m, int grid) {   // RUN: one a process, at the first launch
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-q8dn] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"m\":%d,\"grid\":%d}\n",
           now_ms(), req_counter().load(), m, grid);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/q8tc (lever Q8-TC, class A; lane KFIX, batch20/base/NOTES-Q8TC.md) ===================================================
// INK_Q8TC=1: the Q8_ROW dense GEMV at 2 <= M <= 16 (cc >= 80) on int8 mma m16n8k32 with one 16-value chunk a step (exact int32
// chunk sums), then the parent's fmaf order and shuffle: bit-identical to Q8L / DENSE-T. Unset or 0: the parent path.
inline bool q8tc() { static const bool v = env_int("INK_Q8TC", 0, 1, 0) == 1; return v; }
inline void q8tc_ran(int m, int grid) {   // RUN: one a process, at the first launch
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-q8tc] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"m\":%d,\"grid\":%d}\n",
           now_ms(), req_counter().load(), m, grid);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline bool q8l_on() { static const bool v = env_int("INK_Q8L", 0, 1, 0) == 1; return v; }
// ==== ink/ctrlf (lever CTRLF, class A; lane WREST, batch72; Neon WRITE-REST.md part 4 rank 4) =================================
// INK_CTRLF=1: the controller down kernels of the M <= 16 path (k_ink_ctrl_3x_down_smallM, k_ink_ctrl_down_smallM) run as
// copies with one barrier for all tokens (k_ink_ctrl_3x_down_sb, k_ink_ctrl_down_sb); the same sums in the same order
// (bit-identical). Unset or 0: the parent path, byte for byte. Read one time.
inline bool ctrlf_on() { static const bool v = env_int("INK_CTRLF", 0, 1, 0) == 1; return v; }
inline void ctrlf_ran(int form, int M) {   // RUN: one a form a process (1 = 3x down, 2 = single down), at the first launch
    static std::atomic<int> seen{0};
    if (form < 1 || form > 2) return;
    const int bit = 1 << form;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    std::string line;
    b1_cat(line, "[ink-ctrlf] {\"v\":1,\"seq\":%d,\"tp\":\"RUN\",\"form\":%d,\"M\":%d,\"t_ms\":%.3f,\"req\":%lld,\"path\":\"ctrl\"}\n",
           form - 1, form, M, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/rmf (lever RMF form 1, class A; lane B10): ctrl apply + rms norm 3x in one launch (the last block does the norm) =====
inline bool rmf() { static const bool v = env_int("INK_RMF", 0, 1, 0) == 1; return v; }
inline void rmf_ran() {   // RUN: one a process
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-rmf] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"ctrl\"}\n", now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline std::atomic<long long>& q8l_seq() { static std::atomic<long long> c{0}; return c; }
inline void q8l_ran(int kind) {   // RUN: kind 1 q8row, 2 bf16; one a kind a process (also when the launch goes into a CUDA graph)
    static std::atomic<int> seen{0};
    if (kind < 1 || kind > 2) return;
    const int bit = 1 << kind;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    static const char* const kName[3] = {"-", "q8row", "bf16"};
    std::string line;
    b1_cat(line, "[ink-q8l] {\"v\":1,\"seq\":%lld,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"k\":\"%s\"}\n", q8l_seq().fetch_add(1),
           now_ms(), req_counter().load(), kName[kind]);
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/skc (lever SKC, class A; lane B2D, b2design/B2-DESIGN.md) ==========================================================
// INK_SKC=1: in a layer with S_K and SF4 / MX8 experts, the S_K launches of the M < 24 decode path run on a side stream beside the
// SF4 launches (fork / join on two events). No kernel changes and no new sum: the outputs are the shipped outputs bit for bit.
// Unset or 0: the parent path, byte for byte.
inline bool skc_on() { static const bool v = env_int("INK_SKC", 0, 1, 0) == 1; return v; }
// ==== ink/sk2 (lever SK-2, class A; lane KFIX, batch14/NOTES-SK2.md) ==========================================================
// INK_SK2=1: the S_K decode kernels (M <= 32) run the copy with the min-blocks that gives the most blocks an SM with no spill
// (read from the compiled kernels at the first launch); the same body text, bit-exact. Unset or 0: the parent path.
inline bool sk2() { static const bool v = env_int("INK_SK2", 0, 1, 0) == 1; return v; }
inline void sk2_ran(const char* kind, int fmt, int maxm, int pick, const int* nb, const int* regs, const int* loc) {   // RUN: one a choice
    std::string line;
    b1_cat(line, "[ink-sk2] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"kind\":\"%s\",\"fmt\":%d,\"maxm\":%d,\"pick\":%d,"
           "\"blocks\":[%d,%d,%d,%d],\"regs\":[%d,%d,%d,%d],\"local\":[%d,%d,%d,%d]}\n", now_ms(), req_counter().load(), kind, fmt, maxm, pick,
           nb[0], nb[1], nb[2], nb[3], regs[0], regs[1], regs[2], regs[3], loc[0], loc[1], loc[2], loc[3]);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/skm8 (lever SK-M8, class A; unit sk3, wf28/sk3/DESIGN.md) ===========================================================
// INK_SKM8=1: the S_K decode kernels at MAX_M 8 for 5 <= M <= 32 (one pass over the rows for up to 8 tokens of an expert);
// the same arithmetic text, bit-exact. Unset or 0: the parent path.
inline bool skm8() { static const bool v = env_int("INK_SKM8", 0, 1, 0) == 1; return v; }
inline void skm8_ran(const char* kind, int fmt, int pick, const int* nb, const int* regs, const int* loc) {   // RUN: one a choice
    std::string line;
    b1_cat(line, "[ink-skm8] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"kind\":\"%s\",\"fmt\":%d,\"maxm\":8,\"pick\":%d,"
           "\"blocks\":[%d,%d,%d],\"regs\":[%d,%d,%d],\"local\":[%d,%d,%d]}\n", now_ms(), req_counter().load(), kind, fmt, pick,
           nb[0], nb[1], nb[2], regs[0], regs[1], regs[2], loc[0], loc[1], loc[2]);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/sk3 (lever SK-3, class A; lane KFIX, batch16/NOTES-SK3.md) ==========================================================
// INK_SK3=1: the S_K decode kernels (M <= 32) with an L2 prefetch of super-block s + 2 (no register result); the same arithmetic
// text, bit-exact; 6 blocks an SM (the parent's). Unset or 0: the parent path.
inline bool sk3() { static const bool v = env_int("INK_SK3", 0, 1, 0) == 1; return v; }
inline void sk3_ran(int pd) {   // RUN: one a process, at the first launch
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-sk3] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"pd\":%d}\n", now_ms(), req_counter().load(), pd);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/dpsser (lever DPS-SER; lane MS, batch20/ms/NOTES-MS.md) ===========================================================
// INK_DPSSER=1: serial slices (one slot a step at 2+ active slots) and a drafter state for each slot (a host copy of the drafter
// context, swapped at a slice change). INK_DPSSER_SLICE = steps a slice; 0 or unset = auto (the slice ends at the request end).
// Unset or 0: the parent path.
inline bool dpsser() { static const bool v = env_int("INK_DPSSER", 0, 1, 0) == 1; return v; }
inline int dpsser_slice() { static const int v = env_int("INK_DPSSER_SLICE", 0, 1 << 30, 0); return v; }
// HOST-I: the slice state (lead, slice_steps, steps, slices, parked) is the core one, strata::one::one_ser_st(). Here: only the counts of the record.
struct DpsSerCounts {
    long long binds = 0, bind_bytes = 0, nomem = 0, store_bytes_max = 0, seq = 0;
    long long kv_moves = 0, kv_bytes = 0, lazy_resets = 0, lazy_restores = 0, sessions = 0;   // ink/dpsser2: the slice changes
    double kv_ms = 0.0, kv_ms_max = 0.0;
    double bind_ms = 0.0;
};
inline DpsSerCounts& dpsser_state() { static DpsSerCounts s; return s; }
inline void dpsser_req_end(int slot, const char* reason) {   // RUN: at each request end
    strata::one::one_ser_state& st = strata::one::one_ser_st();
    if (st.lead_id == slot) { st.lead_id = -1; st.slice_steps = 0; }
    DpsSerCounts& s = dpsser_state();
    std::string line;
    b1_cat(line, "[ink-dpsser] {\"v\":2,\"seq\":%lld,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"slot\":%d,\"reason\":\"%s\","   // ink/dpsser2
           "\"sessions\":%lld,\"slice\":%d,\"steps\":%lld,\"slices\":%lld,\"parked\":%lld,\"kv_moves\":%lld,\"kv_mb\":%.1f,\"kv_ms\":%.1f,"
           "\"kv_ms_max\":%.1f,\"kv_mb_a_move\":%.1f,\"lazy_resets\":%lld,\"lazy_restores\":%lld,\"store_mb_max\":%.1f,\"nomem\":%lld}\n",
           s.seq++, now_ms(), req_counter().load(), slot, reason != nullptr ? reason : "", s.sessions, dpsser_slice(), st.steps, st.slices,
           st.parked, s.kv_moves, (double)s.kv_bytes / 1048576.0, s.kv_ms, s.kv_ms_max,
           s.kv_moves > 0 ? (double)s.kv_bytes / 1048576.0 / (double)s.kv_moves : 0.0, s.lazy_resets, s.lazy_restores,
           (double)s.store_bytes_max / 1048576.0, s.nomem);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/pfx (lever PFX, class A; lane MS-3a, batch35/b35stk-1.levers) =======================================================
// INK_PFX=1: the shared prefix KV. The first read from position 0 leaves an image of card slot 0 at each chunk limit; the next
// read from position 0 chooses the longest image inside the common prefix; each later read from position 0 that starts with
// these tokens loads the image and reads only its tail. One card slot only (--parallel 1 or DPS-SER v2). Unset or 0: the parent path.
inline bool pfx() { static const bool v = env_int("INK_PFX", 0, 1, 0) == 1; return v; }
inline int pfx_rungs() { static const int v = env_int("INK_PFX_RUNGS", 1, 64, static_cast<int>(ink_one_rows::rowi("pair.keep.pfx_rungs"))); return v; }
inline void pfx_rec(const char* ev, int slot, int pos, long long bytes, double ms, long long count) {   // RUN: one a PFX event
    static std::atomic<long long> seq{0};
    std::string line;
    b1_cat(line, "[ink-pfx] {\"v\":1,\"seq\":%lld,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"ev\":\"%s\",\"slot\":%d,\"pos\":%d,"
           "\"mb\":%.1f,\"ms\":%.1f,\"n\":%lld}\n",
           seq.fetch_add(1), now_ms(), req_counter().load(), ev != nullptr ? ev : "", slot, pos, (double)bytes / 1048576.0, ms, count);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/lbx (lever LBX, class C against the SF4 repack path; lane LBX, batch43) ====
// INK_LBX=1: the GGUF expert types IQ3_S (21), IQ2_S (22), IQ2_XS (17), IQ2_XXS (16), IQ1_S (19), IQ1_M (29), Q2_0 (42) run in
// the card kernels from the file bytes (cuda/ink_lbx.cuh); a layer of these types is not repacked to SF4 at load.
// Unset or 0: the parent path (the repack).
inline bool lbx() { static const bool v = env_int("INK_LBX", 0, 1, 0) == 1 || [] { const char* s = strata_one_env("STRATA_ONE_UQK"); return s != nullptr && s[0] == '1' && s[1] == '\0'; }(); return v; }   // ink/lbx; one/gap-lowbit M5: STRATA_ONE_UQK=1 (the one decode switch) or the old name INK_LBX
// ==== ink/lbxtc (lever LBXTC, class C against the dp4a path; lane LBX3, batch58) ===========================================
// INK_LBX_TC=1 with INK_LBX=1: the calls with M > 16 (read chunks) on sm_80+ run the GGUF experts of the types of
// cuda/ink_lbxtc.cuh in the tensor-core kernel k_ink_lbxtc_t64 (FP16 integers of the file grid, the RL1 FP16 activations);
// the dp4a kernels skip those experts. M <= 16: the dp4a kernels. Unset or 0, or INK_LBX unset: the parent path. Read one time.
inline bool lbx_tc_env() { static const bool v = env_int("INK_LBX_TC", 0, 1, 0) == 1 || [] { const char* s = strata_one_env("STRATA_ONE_UQK"); return s != nullptr && s[0] == '1' && s[1] == '\0'; }(); return v; }   // ink/lbxtc; one/gap-lowbit M5: STRATA_ONE_UQK=1 or the old name INK_LBX_TC
inline bool lbx_tc() { static const bool v = lbx_tc_env() && lbx(); return v; }   // ink/lbxtc
// ==== ink/uqk (lever UQK, class A against LBXTC on its 9 types, class C on the new types; unit uqk, wf28) ===================
// INK_UQK=1 with INK_LBX_TC=1 and INK_LBX=1: the read chunks (M > 16, sm_80+) run k_ink_uqk_t64 in place of k_ink_lbxtc_t64:
// the 9 LBXTC types and the integer types of cuda/ink_uqk.cuh. Unset or 0, or INK_LBX_TC unset: the parent path. Read one time.
inline bool uqk_env() { static const bool v = env_int("INK_UQK", 0, 1, 0) == 1 || [] { const char* s = strata_one_env("STRATA_ONE_UQK"); return s != nullptr && s[0] == '1' && s[1] == '\0'; }(); return v; }   // ink/uqk; one/univ-uqk: STRATA_ONE_UQK=1 (the one name) or INK_UQK=1
inline bool uqk() { static const bool v = uqk_env() && lbx_tc(); return v; }   // ink/uqk
inline void uqk_ran(int part, int M) {   // ink/uqk RUN: one a part a process (part 1 GU, part 2 DN)
    static std::atomic<int> seen{0};
    const int bit = 1 << part;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    std::string line;
    b1_cat(line, "[ink-uqk] {\"v\":1,\"tp\":\"RUN\",\"part\":%d,\"k\":\"%s\",\"M\":%d,\"t_ms\":%.3f,\"req\":%lld}\n",
           part, part == 1 ? "uqk_t64_gu" : "uqk_t64_dn", M, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void uqk_skip(int why) {   // ink/uqk SKIP: one a process; why 1 = INK_LBX_TC or INK_LBX unset, 2 = the LBXTC rule is false
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-uqk] {\"v\":1,\"tp\":\"SKIP\",\"why\":%d,\"t_ms\":%.3f,\"req\":%lld}\n", why, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void lbxtc_ran(int part, int M) {   // ink/lbxtc RUN: one a part a process (part 1 GU, part 2 DN)
    static std::atomic<int> seen{0};
    const int bit = 1 << part;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    std::string line;
    b1_cat(line, "[ink-lbxtc] {\"v\":1,\"tp\":\"RUN\",\"part\":%d,\"k\":\"%s\",\"M\":%d,\"t_ms\":%.3f,\"req\":%lld}\n",
           part, part == 1 ? "lbxtc_t64_gu" : "lbxtc_t64_dn", M, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void lbxtc_skip(int why) {   // ink/lbxtc SKIP: one a process; why 1 = no sm_80 card, 2 = no FP16 activation buffers, 3 = INK_LBX unset
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-lbxtc] {\"v\":1,\"tp\":\"SKIP\",\"why\":%d,\"t_ms\":%.3f,\"req\":%lld}\n", why, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline int* lbx_cnt() { static int c[2][64] = {}; return &c[0][0]; }   // ink/lbx: layers by type: [0] gate / up, [1] down
inline void lbx_layer(unsigned gu_type, unsigned dn_type) {   // ink/lbx: one layer that stays native (the loader, one thread)
    if (gu_type < 64u) ++lbx_cnt()[gu_type];
    if (dn_type < 64u) ++lbx_cnt()[64 + dn_type];
}
inline void lbx_run(int layers, int repacked) {   // ink/lbx RUN: one record a new type after the repack rule, then one SUM record
    static const int ty[7] = {21, 22, 17, 16, 19, 29, 42};
    static const char* nm[7] = {"IQ3_S", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_S", "IQ1_M", "Q2_0"};
    int acts = 0;
    for (int i = 0; i < 7; ++i) {
        const int g = lbx_cnt()[ty[i]], d = lbx_cnt()[64 + ty[i]];
        if (g + d == 0) continue;
        ++acts;
        std::fprintf(stderr, "[ink-lbx] {\"v\":1,\"tp\":\"RUN\",\"type\":%d,\"name\":\"%s\",\"gu_layers\":%d,\"dn_layers\":%d}\n", ty[i], nm[i], g, d);
    }
    std::fprintf(stderr, "[ink-lbx] {\"v\":1,\"tp\":\"SUM\",\"types\":%d,\"layers\":%d,\"repacked\":%d}\n", acts, layers, repacked);
    for (int i = 0; i < 128; ++i) lbx_cnt()[i] = 0;
}
// ==== ink/pfm2 (lever MACRO v2, E7 rank 1; batch144 on v16 + e2arena2) ======================================================
// INK_PF_MACRO=1: visit-major read windows of max_batch micro chunks (FP32 states, parent kernels) with a long-read-only E2
// VRAM reserve floor in InkE2::on_reset() (INK_PF_MACRO_RESERVE_MIB, default 290 MiB). Unset or 0: exact parent path. Read once.
inline int pf_macro_val() { static const int v = env_int("INK_PF_MACRO", 0, 2, 0); return v; }   // ink/pfm2: 0 parent, 1 = v1, 2 = v2 (one read)
inline bool pf_macro() { return pf_macro_val() >= 1; }   // ink/pfm: the macro path (values 1 and 2)
inline bool pf_macro_v2() { return pf_macro_val() == 2; }   // ink/pfm2: the v2 fixes (value 2 only)
inline int pf_macro_w() { static const int v = env_int("INK_PF_MACRO_W", 1024, 8192, static_cast<int>(ink_one_rows::rowi("pair.pf_macro.w"))); return v; }
inline int pf_macro_reserve_mib() { static const int v = env_int("INK_PF_MACRO_RESERVE_MIB", 0, 2048, static_cast<int>(ink_one_rows::rowi("pair.pf_macro.reserve_mib"))); return v; }
inline int pfm_kvc1_bound() {
    static const int v = (env_int("INK_KVC1", 0, 3, 0) > 0) ? std::max(0, env_int("INK_KVC1_MIN_CTX", 0, 1048576, static_cast<int>(ink_one_rows::rowi("pair.kv_fmt_min_ctx"))) - 1) : 0;
    return v;
}
inline void pfm_run(int n, int nch, int p0, double need_mib, double free_mib, double ms) {   // RUN: one a window, the first 64
    static std::atomic<int> cnt{0};
    const int k = cnt.fetch_add(1);
    if (k >= 64) return;
    std::string line;
    b1_cat(line, "[ink-pfm] {\"v\":1,\"tp\":\"RUN\",\"k\":%d,\"n\":%d,\"chunks\":%d,\"p0\":%d,\"need_mib\":%.1f,\"free_mib\":%.1f,"
           "\"ms\":%.2f,\"t_ms\":%.3f,\"req\":%lld}\n", k, n, nch, p0, need_mib, free_mib, ms, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void pfm_run(int n, int nch, int p0, double need_mib, double free_mib, double ms, int arena_kind, int arena_short) {
    static std::atomic<int> cnt{0};
    const int k = cnt.fetch_add(1);
    if (k >= 64) return;
    std::string line;
    b1_cat(line, "[ink-pfm] {\"v\":2,\"tp\":\"RUN\",\"k\":%d,\"n\":%d,\"chunks\":%d,\"p0\":%d,\"need_mib\":%.1f,\"free_mib\":%.1f,"
           "\"ms\":%.2f,\"arena_kind\":%d,\"arena_short\":%d,\"t_ms\":%.3f,\"req\":%lld}\n",
           k, n, nch, p0, need_mib, free_mib, ms, arena_kind, arena_short, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void pfm_skip_v2(int why) {   // SKIP: one a reason a process; why 1 gate, 2 shape, 3 no room, 4 no attn scratch, 5 host, 6 dev
    static std::atomic<int> seen{0};
    const int bit = 1 << (why & 15);
    if ((seen.fetch_or(bit) & bit) != 0) return;
    std::string line;
    b1_cat(line, "[ink-pfm] {\"v\":2,\"tp\":\"SKIP\",\"why\":%d,\"t_ms\":%.3f,\"req\":%lld}\n", why, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void pfm_skip(int why) {
    if (pf_macro_v2()) { pfm_skip_v2(why); return; }   // ink/pfm2: the v2 SKIP record   // SKIP: one a reason a process; why 1 gate, 2 shape, 3 no room, 4 no attention scratch, 5 host, 6 device
    static std::atomic<int> seen{0};
    const int bit = 1 << (why & 15);
    if ((seen.fetch_or(bit) & bit) != 0) return;
    std::string line;
    b1_cat(line, "[ink-pfm] {\"v\":1,\"tp\":\"SKIP\",\"why\":%d,\"t_ms\":%.3f,\"req\":%lld}\n", why, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void pfm_room(const char* act, double reserve_mib, double free_mib, int demoted, int promoted, int arena_kind, int arena_short) {
    static std::atomic<int> cnt{0};
    const int k = cnt.fetch_add(1);
    if (k >= 64) return;
    std::string line;
    b1_cat(line, "[ink-pfm] {\"v\":2,\"tp\":\"ROOM\",\"act\":\"%s\",\"reserve_mib\":%.1f,\"free_mib\":%.1f,"
           "\"demoted\":%d,\"promoted\":%d,\"arena_kind\":%d,\"arena_short\":%d,\"t_ms\":%.3f,\"req\":%lld}\n",
           act, reserve_mib, free_mib, demoted, promoted, arena_kind, arena_short, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/kvt (lever KVT, class A; lane CTX, batch20/ctx/NOTES-CTX.md) ==========================================================
// INK_KVT=1: the E2 plan treats a step of 17..127 tokens (a read tail on the per-query gqa3 path) as a decode step, so the KV card
// part grows before the tail and not at the next decode step. The same kernels and values. Unset or 0: the parent path.
inline bool kvt() { static const bool v = [] { const int o = strata_kv_first(strata_one_env("STRATA_ONE_KV_FIRST"), stderr); return o >= 0 ? o >= 1 : env_int("INK_KVT", 0, 1, 0) == 1; }(); return v; }   // one/wp10: o = -1 (unset) = the parent value
// ==== ink/kvsim (a probe, class A: it reads; lane KVS, batch36) ====
// INK_KVSIM=1 with INK_TRACE=1: KVSIM records ([ink-b1], one a core layer at each request end and at the run end): the cosine and
// the relative error between the K (and V) rows of the same layer and position at the core passes, and the expert ids that a
// token picks in common in two passes. INK_KVSIM_N = positions to compare (default 1024). Unset or 0: the parent path.
inline bool kvsim() { static const bool v = env_int("INK_KVSIM", 0, 1, 0) == 1; return v; }   // ink/kvsim
inline int kvsim_n() { static const int v = env_int("INK_KVSIM_N", 16, 65536, 1024); return v; }   // ink/kvsim
inline void kvt_ran(int M, int pos_max, int kv_dev) {   // ink/kvt2 RUN: one a process, at the first step with host rows to gain
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    strata_one_state_group_via("kv"); strata_one_state_num("kv", "first", strata_kv_first(strata_one_env("STRATA_ONE_KV_FIRST"), stderr) == 2 ? 2 : 1); strata_one_state_num("kv", "kv_dev", kv_dev);   /* one/kvoc (WP7c): the core value 2 keeps first = 2 */   // one/wp10: the STATE group kv
    b1_cat(line, "[ink-kvt] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"e2-plan\",\"form\":\"v2\",\"M\":%d,\"pos_max\":%d,\"kv_dev\":%d}\n", now_ms(), req_counter().load(), M, pos_max, kv_dev);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/kvoc (STRATA_ONE_KV_FIRST=2 or INK_KVOC=1; class A; one/kvoc WP7c): global KV stays on the card first; coldest expert slabs demote when KV grows.
// RUN at each KVOC KV move (at most once per 1,024 positions); STOP once per process (0 resident slabs or VRAM floor).
inline void kvoc_ran(int kv_dev, int demoted, int M, int pos_max, long long n_off) {
    static std::atomic<long long> seq{0};
    std::string line;
    b1_cat(line, "[ink-kvoc] {\"v\":3,\"seq\":%lld,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"kv_dev\":%d,\"demoted\":%d,\"M\":%d,\"pos_max\":%d,\"n_off\":%lld}\n",
           seq.fetch_add(1), now_ms(), req_counter().load(), kv_dev, demoted, M, pos_max, n_off);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void kvoc_stop(int kv_dev, int pos_max, int res_slabs, long long free_mib, long long floor_mib) {
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-kvoc] {\"v\":3,\"seq\":0,\"tp\":\"STOP\",\"t_ms\":%.3f,\"req\":%lld,\"kv_dev\":%d,\"pos_max\":%d,\"resident_slabs\":%d,\"free_mib\":%lld,\"floor_mib\":%lld}\n",
           now_ms(), req_counter().load(), kv_dev, pos_max, res_slabs, free_mib, floor_mib);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/kvoc kvseen (INK_KVSEEN=1; record only, class A): logs [ink-kvseen] HOST whenever a step touches host KV.
inline bool kvseen() { static const bool v = env_int("INK_KVSEEN", 0, 1, 0) == 1; return v; }
template <class R> inline void kvseen_step(const R& r, int pos_max, int M, const char* site) {
    if (r.kv_host_ctx <= 0 || pos_max < r.kv_dev_ctx) return;
    static std::atomic<long long> seq{0}, steps{0}, rows_max{0}, last_req{-1};
    const long long rows = static_cast<long long>(std::min(r.max_ctx, pos_max + 1) - r.kv_dev_ctx);
    const long long n = steps.fetch_add(1) + 1;
    const long long rq = req_counter().load();
    const bool new_max = rows > rows_max.load();
    if (rq == last_req.load() && !new_max) return;
    last_req.store(rq);
    if (new_max) rows_max.store(rows);
    std::string line;
    b1_cat(line, "[ink-kvseen] {\"v\":1,\"seq\":%lld,\"tp\":\"HOST\",\"t_ms\":%.3f,\"req\":%lld,\"site\":\"%s\",\"M\":%d,\"pos_max\":%d,\"kv_dev\":%d,\"kv_host\":%d,\"host_rows\":%lld,\"steps\":%lld,\"rows_max\":%lld}\n",
           seq.fetch_add(1), now_ms(), rq, site, M, pos_max, r.kv_dev_ctx, r.kv_host_ctx, rows, n, rows_max.load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/ska (lever SK-A, class A; lane KFIX, batch18/NOTES-SKA.md) ==========================================================
// INK_SKA=1: the S_K decode kernels (M <= 32) read the S3_K / S4_K lane bytes by 4-byte aligned loads and a funnel shift (the
// same u32 values); the arithmetic text is the parent text, bit-exact; 6 blocks an SM. Unset or 0: the parent path.
inline bool ska() { static const bool v = env_int("INK_SKA", 0, 1, 0) == 1; return v; }
// ==== ink/skrp (lever SKRP, class A; PORT-MOEK; batch66/NOTES-SKRP.md section 5) =================================================
// INK_SKRP=1: the hot-block load writes each S_K region as a payload plane + a header plane (one/core/one_skrp.hpp; the same bytes,
// card-room term 0 MiB), and the S_K fmt / sk_tc kernels read the plane copies (_pl). Needs a build with -DINK_SKRP_BUILD=1.
// Unset or 0, or a build without the guard: the parent path, byte for byte. Read one time.
#ifndef INK_SKRP_BUILD
#define INK_SKRP_BUILD 0
#endif
inline bool skrp_on() { static const bool v = env_int("INK_SKRP", 0, 1, 0) == 1; return v; }
inline std::atomic<int>& skrp_live_flag() { static std::atomic<int> v{0}; return v; }   // 1 = the load wrote the plane layout
inline bool skrp_live() { return skrp_live_flag().load(std::memory_order_relaxed) == 1; }
inline void skrp_ran(int n_bodies, int n_regions) {   // RUN: one a load
    std::string line;
    b1_cat(line, "[ink-skrp] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"bodies\":%d,\"regions\":%d,\"t_ms\":%.3f,\"req\":%lld,\"path\":\"load\"}\n",
           n_bodies, n_regions, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void skrp_skip(int why) {   // SKIP: one a process; 1 = no build guard, 2 = host arena (e2_host_n > 0), 3 = SKA/SK2/SK3/SKST/PFWS set
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-skrp] {\"v\":1,\"seq\":0,\"tp\":\"SKIP\",\"why\":%d,\"t_ms\":%.3f,\"req\":%lld}\n", why, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void ska_ran() {   // RUN: one a process, at the first launch
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-ska] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"fmts\":\"S3_K,S4_K\"}\n", now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/tcap (lever TCAP, class B; lane DTR, batch21/NOTES-DTR.md) ==========================================================
// INK_TCAP=n (n >= 3): the shipped tree planner takes at most n nodes (the verify cost has a step above 8 rows on this PC; the shipped
// cost form has no step). The tree is the first n nodes of the same keep order. Not with INK_PLN / INK_TREE_M. Unset or 0: parent.
inline int tcap() { static const int v = env_int("INK_TCAP", 0, 1 << 16, 0); return v; }
inline void tcap_ran(int cap, int max_nodes_in) {   // RUN: one a process, at the first step where the cap acts
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-tcap] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"tree\",\"cap\":%d,\"max_nodes_in\":%d}\n",
           now_ms(), req_counter().load(), cap, max_nodes_in);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/tapx (a data tool, no output change; lane DTR, batch21/NOTES-DTR0.md) ==============================================
// INK_TAPX=<dir>: the drafter inputs of a normal run to <dir>/tapx-<stamp>.bin and the drafter weights to <dir>/tapw-<stamp>.bin
// (the format: batch21/dtr0_train.py). INK_TAPX_TAPS = 1 (default) / 2 / 0. Unset or empty: the parent path, byte for byte.
inline const std::string& tapx_dir() {
    static const std::string v = [] { const char* e = strata_one_env("INK_TAPX"); return std::string((e != nullptr) ? e : ""); }();   // one/inv-b13
    return v;
}
inline bool tapx_on() { return !tapx_dir().empty(); }
inline int tapx_taps() { static const int v = env_int("INK_TAPX_TAPS", 0, 2, 1); return v; }
inline std::string tapx_path(const char* stem) {   // one stamp a process (the epoch ms at the first call)
    static const long long st = (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    return tapx_dir() + "/" + stem + "-" + std::to_string(st) + ".bin";
}
inline void tapx_ran(int taps) {   // RUN: one a process, when the files open
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-tapx] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"dir\":\"%s\",\"taps\":%d}\n",
           now_ms(), req_counter().load(), tapx_dir().c_str(), taps);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/dspw (lever DSPW, class B; lane DTR, batch21/NOTES-DTR0.md section 2.4) ==============================================
// INK_DSPW=<file>: a fine-tuned drafter head (the TAPW entry form) over the pack tensors before the drafter init. Unset: parent.
inline const std::string& dspw_path() {
    static const std::string v = [] { const char* e = strata_one_env("INK_DSPW"); return std::string((e != nullptr) ? e : ""); }();   // one/inv-b13
    return v;
}
inline bool dspw_on() { return !dspw_path().empty(); }
// ==== ink/df2 (lever DF2, class B; batch46/DF2-ENG-PLAN.md): the DFlash2 drafter with a tree, beside DSpark =====================
// INK_DF2=1 + INK_DF2_FILE=<safetensors>: on. Unset: the parent path (no object, no launch). One function a switch, read once.
inline bool df2() { static const bool v = env_int("INK_DF2", 0, 1, 0) == 1; return v; }
inline const std::string& df2_file() {
    static const std::string v = [] { const char* e = strata_one_params_active() ? strata_one_params_get("INK_DF2_FILE") : std::getenv("INK_DF2_FILE"); return std::string((e != nullptr) ? e : ""); }();   // one/core5
    return v;
}
inline const std::string& df2_dump() {
    static const std::string v = [] { const char* e = std::getenv("INK_DF2_DUMP"); return std::string((e != nullptr) ? e : ""); }();
    return v;
}
inline int df2_dump_n() { static const int v = env_int("INK_DF2_DUMP_N", 1, 100000, 64); return v; }
inline bool df2_tree() { static const bool v = env_int("INK_DF2_TREE", 0, 1, 1) == 1; return v; }
inline int df2_mcap() { static const int v = env_int("INK_DF2_MCAP", 2, 16, static_cast<int>(ink_one_rows::rowi("pair.draft.mcap"))); return v; }
inline int df2_tfix_us() { static const int v = env_int("INK_DF2_TFIX_US", 0, 1000000, static_cast<int>(ink_one_rows::rowi("pair.draft.fixed_us"))); return v; }
inline int df2_vfix_us() { static const int v = env_int("INK_DF2_VFIX_US", 0, 1000000, static_cast<int>(ink_one_rows::rowi("pair.verify.fixed_us"))); return v; }   // the verify line of the planner: fixed part
inline int df2_vnode_us() { static const int v = env_int("INK_DF2_VNODE_US", 1, 1000000, static_cast<int>(ink_one_rows::rowi("pair.verify.node_us"))); return v; }   // and the part a tree row
inline bool df2_cbhost() { static const bool v = env_int("INK_DF2_CB_HOST", 0, 1, 1) == 1; return v; }   // the codebooks in mapped host memory
inline bool df2_win() { static const bool v = env_int("INK_DF2_WIN", 0, 1, 1) == 1; return v; }   // ink/df2w: the read ingest takes the last window only (0: each row)
inline bool df2_fast_ingest() { static const bool v = df2() && env_int("INK_DF2_FAST_INGEST", 0, 1, 0) == 1; return v; }   // ink/df2r4 (Neon rank 4a): the read ingest on cuBLAS BF16 GEMMs
inline bool df2_no_dspark() { static const bool v = df2() && env_int("INK_DF2_NO_DSPARK", 0, 1, 0) == 1; return v; }   // ink/df2r4 (Neon rank 4b): no DSpark weights or buffers on the card
inline int df2_sl() { static const int v = df2() ? env_int("INK_DF2_SL", 0, []() { const int mv = static_cast<int>(ink_one_rows::rowi("m.vocab_unpadded")); return mv > 0 ? mv : 1048576; }(), 0) : 0; return v; }   // ink/df2sl (class B): draft-head shortlist base size (0 = full vocab)
inline const std::string& df2_sl_file() {   // ink/df2sl: optional newline-separated frequency-ranked token IDs
    static const std::string v = [] { const char* e = std::getenv("INK_DF2_SL_FILE"); return std::string((e != nullptr) ? e : ""); }();
    return v;
}
inline void df2_sl_rec(const char* tp, int base_n, int dyn_n, int cap_n, int full_v, const char* src) {   // ink/df2sl: SW/RUN record
    std::string line;
    b1_cat(line, "[ink-df2sl] {\"v\":1,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,\"base\":%d,\"dyn\":%d,\"active\":%d,\"cap\":%d,\"vocab\":%d,\"src\":\"%s\"}\n",
           tp, now_ms(), req_counter().load(), base_n, dyn_n, base_n + dyn_n, cap_n, full_v, src ? src : "");
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline bool df2_gemv() { static const bool v = df2() && env_int("INK_DF2_GEMV", 0, 1, 0) == 1; return v; }   // ink/df2gemv (class B): fast fused SF4 + Q8OCC + BF16-TC drafter GEMVs
inline void df2_gemv_ran(const char* path, int M, int N, int K) {   // ink/df2gemv: one RUN record a path
    static std::atomic<int> seen{0};
    const int bit = (path[0] == 's') ? 1 : ((path[0] == 'q') ? 2 : 4);
    if ((seen.fetch_or(bit) & bit) != 0) return;
    std::string line;
    b1_cat(line, "[ink-df2gemv] {\"v\":1,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d}\n",
           now_ms(), req_counter().load(), path, M, N, K);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/df2gv (lever DF2GV, class A; unit dense, wf28b/dense/DESIGN.md): the DFlash2 Q8_ROW / SF4 GEMVs (cuda/ink_df2gv.cuh) ====
// INK_DF2GV=1 (with INK_DF2=1): no shared-memory bank conflict, 2 rows a warp; the same float32 operations in the same order. Unset: parent.
inline bool df2gv() { static const bool v = df2() && env_int("INK_DF2GV", 0, 1, 0) == 1; return v; }
inline void df2gv_ran(const char* fmt, int vec, int M, int N, int K, int regs, int local) {   // RUN: one a format a process
    std::string line;
    b1_cat(line, "[ink-df2gv] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"draft\",\"fmt\":\"%s\",\"vec\":%d,"
           "\"rows_a_warp\":2,\"M\":%d,\"N\":%d,\"K\":%d,\"regs\":%d,\"local\":%d}\n", now_ms(), req_counter().load(), fmt, vec, M, N, K, regs, local);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/pfattn (lever PFATTN, class B; wf29-read): GQA-native L2-resident kt-outer prefill attention (cuda/ink_pfattn.cuh) ====
// INK_PFATTN=1: batch=8 GQA pack_kv (no 3x bloat), kt-outer loop, Q_CH=128 (44 MiB < 64 MiB L2, -50.45 MiB VRAM), M>=32 TC. Unset: parent.
inline bool pfattn() { static const bool v = env_int("INK_PFATTN", 0, 1, 0) == 1; return v; }
inline void pfattn_ran(int M, int K_len, int q_ch, double ws_mib, int tiled) {   // RUN: one a process
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-pfattn] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"read\",\"M\":%d,\"K_len\":%d,\"q_ch\":%d,\"ws_mib\":%.2f,\"tiled\":%d}\n",
           now_ms(), req_counter().load(), M, K_len, q_ch, ws_mib, tiled);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/df2tc (lever DF2TC, class B; DRAFTS5K.md rank 1): Tensor Core m16n8k16 BF16 hi+lo for DFlash2 SF4 / Q8_ROW ====
// INK_DF2TC=1 (with INK_DF2=1, sm_80+): 16 rows/CTA, 8 warps, 0 SMEM X stage, exact BF16 E2M1/int8 weights + hi+lo F32 X. Unset: v13.
inline bool df2tc() { static const bool v = df2() && env_int("INK_DF2TC", 0, 1, 0) == 1; return v; }
inline void df2tc_ran(const char* fmt, int vec, int M, int N, int K, int regs, int local) {   // RUN: one a format a process
    std::string line;
    b1_cat(line, "[ink-df2tc] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"draft\",\"fmt\":\"%s\",\"vec\":%d,"
           "\"rows_a_cta\":16,\"warps\":8,\"M\":%d,\"N\":%d,\"K\":%d,\"regs\":%d,\"local\":%d}\n",
           now_ms(), req_counter().load(), fmt, vec, M, N, K, regs, local);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline bool df2ms() { static const bool v = df2() && env_int("INK_DF2MS", 0, 1, 0) == 1; return v; }   // ink/df2ms: DFlash2 ring state across DPS-SER v2 slices and PFX images (default off = parent path)
struct Df2MsStats {
    long long saves = 0, loads = 0, loads_skip_ckpt = 0, resets = 0, pfx_saves = 0, pfx_loads = 0, read_ends = 0, nomem = 0;
    long long bytes = 0;
    double ms = 0.0;
};
inline Df2MsStats& df2ms_stats() { static Df2MsStats s; return s; }
inline void df2ms_run() {   // ink/df2ms: one JSON log record line [ink-df2ms] at teardown (when INK_DF2MS=1)
    if (!df2ms()) return;
    const Df2MsStats& s = df2ms_stats();
    std::string line;
    b1_cat(line, "[ink-df2ms] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,"
           "\"saves\":%lld,\"loads\":%lld,\"loads_skip_ckpt\":%lld,\"resets\":%lld,"
           "\"pfx_saves\":%lld,\"pfx_loads\":%lld,\"read_ends\":%lld,\"nomem\":%lld,"
           "\"mb\":%.1f,\"ms\":%.1f}\n",
           now_ms(), req_counter().load(), s.saves, s.loads, s.loads_skip_ckpt, s.resets,
           s.pfx_saves, s.pfx_loads, s.read_ends, s.nomem, (double)s.bytes / 1048576.0, s.ms);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/df2bftc (lever DF2BFTC, class B; DRAFTS5K.md rank 2): Tensor Core m16n8k16 BF16 hi+lo for DFlash2 BF16 GEMVs ====
// INK_DF2BFTC=1 (with INK_DF2=1, sm_80+): 8 rows/CTA, 8 warps, 2-stage prefetch, 0 SMEM X stage, M = 1..16. Unset: v13.
inline bool df2bftc() { static const bool v = df2() && env_int("INK_DF2BFTC", 0, 1, 0) == 1; return v; }
inline void df2bftc_ran(int nt, int M, int N, int K, int regs, int local) {   // RUN: one an NT a process
    std::string line;
    b1_cat(line, "[ink-df2bftc] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"draft\",\"nt\":%d,"
           "\"rows_a_cta\":8,\"warps\":8,\"M\":%d,\"N\":%d,\"K\":%d,\"regs\":%d,\"local\":%d}\n",
           now_ms(), req_counter().load(), nt, M, N, K, regs, local);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/swapdr (lever SWAPDR, class A; wf29-swap/HOTSWAP.md): live DFlash2 drafter swap (INK_SWAP=1). Unset: parent. ====
inline bool swap() { static const bool v = env_int("INK_SWAP", 0, 1, 0) == 1; return v; }
inline std::atomic<long long>& swap_seq() { static std::atomic<long long> c{0}; return c; }
inline std::string swap_json_esc(const char* s) {
    std::string out;
    if (!s) return out;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        if (*p == '"' || *p == '\\') { out.push_back('\\'); out.push_back(static_cast<char>(*p)); }
        else if (*p < 0x20u) { out.push_back(' '); }
        else { out.push_back(static_cast<char>(*p)); }
    }
    return out;
}
inline void swap_rec(const char* tp, const char* kind, const char* file, const char* sha, const char* file_id,
                     double swap_ms, double drain_ms, double sha_ms, double free_ms, double load_ms,
                     unsigned long long w_bytes, double vf_before_mib, double vf_mid_mib, double vf_after_mib,
                     int room_slabs, int ok, const char* why) {
    const std::string ef = swap_json_esc(file);
    const std::string ew = swap_json_esc(why);
    std::string line;
    b1_cat(line, "[ink-swap] {\"v\":1,\"seq\":%lld,\"tp\":\"%s\",\"kind\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,"
           "\"file\":\"%s\",\"sha256\":\"%s\",\"file_id\":\"%s\",\"swap_ms\":%.3f,\"drain_ms\":%.3f,"
           "\"sha_ms\":%.3f,\"free_ms\":%.3f,\"load_ms\":%.3f,\"w_bytes\":%llu,"
           "\"vram_free_before_mib\":%.1f,\"vram_free_mid_mib\":%.1f,\"vram_free_after_mib\":%.1f,"
           "\"room_slabs\":%d,\"ok\":%d,\"why\":\"%s\"}\n",
           swap_seq().fetch_add(1), tp ? tp : "", kind ? kind : "", now_ms(), req_counter().load(),
           ef.c_str(), sha ? sha : "", file_id ? file_id : "",
           swap_ms, drain_ms, sha_ms, free_ms, load_ms, w_bytes,
           vf_before_mib, vf_mid_mib, vf_after_mib, room_slabs, ok, ew.c_str());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ink/df2r4: the bytes at the end of section 1 that INK_DF2_NO_DSPARK keeps off the card: the dspark.* tensors when they are the tail (no trunk byte
// at or above the first dspark byte, the last dspark byte inside the section, at most 4096 bytes after it). Else 0 and the reason.
inline unsigned long long df2r4_cut(bool any, unsigned long long ds_lo, unsigned long long ds_hi, unsigned long long tr_hi, unsigned long long sec1, const char** why) {
    if (!any) { *why = "no dspark tensors"; return 0; }
    if (tr_hi > ds_lo) { *why = "a trunk tensor lies above the first dspark byte"; return 0; }
    if (ds_lo >= sec1 || ds_hi > sec1) { *why = "a dspark tensor lies outside section 1"; return 0; }
    if (sec1 - ds_hi > 4096) { *why = "bytes of no known tensor after the last dspark tensor"; return 0; }
    *why = "cut";
    return sec1 - ds_lo;
}
inline void df2r4_nods(unsigned long long cut, unsigned long long sec1, unsigned long long ds_lo, unsigned long long ds_hi, unsigned long long tr_hi, const char* why) {   // ink/df2r4 NODS: one a load
    std::string line;
    b1_cat(line, "[ink-df2r4] {\"v\":1,\"tp\":\"NODS\",\"t_ms\":%.3f,\"cut_mib\":%.1f,\"sec1_mib\":%.1f,\"ds_lo\":%llu,\"ds_hi\":%llu,\"trunk_hi\":%llu,\"why\":\"%s\"}\n",
           now_ms(), (double)cut / 1048576.0, (double)sec1 / 1048576.0, ds_lo, ds_hi, tr_hi, why ? why : "");
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void df2r4_nodraft(const char* why) {   // ink/df2r4 NODRAFT: DSpark has no buffers and DFlash2 did not load: no drafter
    std::string line;
    b1_cat(line, "[ink-df2r4] {\"v\":1,\"tp\":\"NODRAFT\",\"t_ms\":%.3f,\"why\":\"%s\"}\n", now_ms(), why ? why : "");
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void df2r4_run(long long gemm_rows, long long gemm_calls, long long ingest_rows) {   // ink/df2r4 RUN: with each [ink-df2] RUN (totals of the process)
    std::string line;
    b1_cat(line, "[ink-df2r4] {\"v\":1,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"gemm_rows\":%lld,\"gemm_calls\":%lld,\"ingest_rows\":%lld}\n",
           now_ms(), req_counter().load(), gemm_rows, gemm_calls, ingest_rows);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void df2_rec(const char* tp, const char* file, int tensors, unsigned long long bytes, int tree, const char* why) {   // SW or REFUSED: one a process
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-df2] {\"v\":1,\"seq\":0,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,\"file\":\"%s\",\"tensors\":%d,\"card_bytes\":%llu,"
           "\"tree\":%d,\"mcap\":%d,\"tfix_us\":%d,\"why\":\"%s\"}\n",
           tp, now_ms(), req_counter().load(), file, tensors, bytes, tree, df2_mcap(), df2_tfix_us(), why ? why : "");
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void df2_run(long long steps, long long fallback, long long short_win, long long sel_ne, long long epochs, long long emit, const char* m_hist,
                    double draft_ms, double ingest_host_ms, long long ingest_rows, long long ck_save, long long ck_restore, long long ck_miss) {   // RUN: each 256 DFlash2 steps and at the end (totals of the process)
    std::string line;
    b1_cat(line, "[ink-df2] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"steps\":%lld,\"fallback\":%lld,\"short\":%lld,"
           "\"sel_ne\":%lld,\"epochs\":%lld,\"emit\":%lld,\"emit_a_step\":%.4f,\"m\":[%s],\"draft_ms\":%.3f,\"draft_ms_a_step\":%.4f,"
           "\"ingest_host_ms\":%.3f,\"ingest_rows\":%lld,\"ck_save\":%lld,\"ck_restore\":%lld,\"ck_miss\":%lld}\n",
           now_ms(), req_counter().load(), steps, fallback, short_win, sel_ne, epochs, emit, steps > 0 ? (double)emit / (double)steps : 0.0, m_hist,
           draft_ms, steps > 0 ? draft_ms / (double)steps : 0.0, ingest_host_ms, ingest_rows, ck_save, ck_restore, ck_miss);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/df2gr (lever DF2GR, class A; unit gaps, GAPS.md rank 3): DFlash2 draft_tree CUDA Graph + SMEM lattice + 1 D2H ====
// INK_DF2GR=1 (with INK_DF2=1): device-ptr iota, SMEM-staged bit-exact lattice, skip dead df2_select, 1 packed D2H, CUDA Graph.
// Unset or 0: parent path, byte for byte.
inline bool df2gr() { static const bool v = df2() && env_int("INK_DF2GR", 0, 1, 0) == 1; return v; }
inline void df2gr_ran(int graph, int nodes, int pack_bytes) {   // RUN: one a process, when graph captures or eager fallback settles
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-df2gr] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"draft\",\"graph\":%d,\"nodes\":%d,\"skip_sel\":1,\"pack_bytes\":%d}\n",
           now_ms(), req_counter().load(), graph, nodes, pack_bytes);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void dspw_rec(const char* tp, const std::string& sha, int n, unsigned long long bytes, const char* why) {   // one a process
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-dspw] {\"v\":1,\"seq\":0,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,\"file\":\"%s\",\"sha256\":\"%s\",\"tensors\":%d,\"bytes\":%llu,\"why\":\"%s\"}\n",
           tp, now_ms(), req_counter().load(), dspw_path().c_str(), sha.c_str(), n, bytes, why ? why : "");
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/topk (lever TOPK, class B; lane DTR, batch38/NOTES-TOPK.md) ===========================================================
// INK_TOPK=1 or 8: the drafter candidate pick keeps the top 8 of each warp group in stage 1 (8192 values to stage 2); 4: the top 4.
// Unset or 0: the parent pick (top 2 a group), byte for byte.
inline int topk() { static const int v = env_int("INK_TOPK", 0, 8, 0); return (v == 1 || v == 8) ? 8 : (v == 4 ? 4 : 0); }
inline void topk_ran(int g) {   // RUN: one a process, at the first launch
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-topk] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"draft\",\"g\":%d,\"n2\":%d}\n",
           now_ms(), req_counter().load(), g, 1024 * g);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/skcp (lever SKC-P, class A; lane KFIX, batch19/NOTES-B19.md) =========================================================
// INK_SKCP=1: the SKC side stream (the S_K experts) gets the greatest stream priority of the device; the order of the blocks
// changes, not the sums. Unset or 0: the parent stream (default priority).
inline bool skcp() { static const bool v = env_int("INK_SKCP", 0, 1, 0) == 1; return v; }
inline void skcp_ran(int prio, int least, int greatest) {   // RUN: one a process, when the side stream is made
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-skcp] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"prio\":%d,\"least\":%d,\"greatest\":%d}\n",
           now_ms(), req_counter().load(), prio, least, greatest);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/relf (lever AT-1 RELF, class A; unit wf29-attn, ATTN.md) ===========================================================
// INK_RELF=1: on the split-K branch (M <= 16 || mode == 2, R1V off), k_ink_flash_gqa_splitk_relf (cuda/ink_relf.cuh) computes
// the split's active rel bias [d_lo..d_hi] into shared memory (exact c=0..15 fmaf chain of k_ink_rel_table) and skips the
// k_ink_rel_table launch. Default 0 = parent path byte-for-byte. Record: RUN if runnable at 512 blocks, else SKIP (one/dev).
inline bool relf() { static const bool v = env_int("INK_RELF", 0, 1, 0) == 1; return v; }
inline void relf_ran(int dev, int run_swa, int run_glob, int nb_par, int nb_swa, int nb_glob, int reg_par, int reg_new,
                     int loc_par, int loc_new, int sms) {   // RUN or SKIP: one a device
    std::string line;
    b1_cat(line, "[ink-relf] {\"v\":1,\"seq\":0,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"split-k\",\"dev\":%d,"
           "\"run_swa\":%d,\"run_glob\":%d,\"blocks\":[%d,%d,%d],\"regs\":[%d,%d],\"local\":[%d,%d],\"sms\":%d}\n",
           (run_swa || run_glob) ? "RUN" : "SKIP", now_ms(), req_counter().load(), dev, run_swa, run_glob,
           nb_par, nb_swa, nb_glob, reg_par, reg_new, loc_par, loc_new, sms);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/atpf (lever ATPF, class A; unit attn, wf28b/attn/DESIGN.md) =========================================================
// INK_ATPF=1: the split-K attention (M <= 16 or a tree verify, R1V off) runs k_ink_flash_gqa_splitk_atpf (cuda/ink_atpf.cuh): the
// parent key loop with the raw FP16 words of the next key of a warp in flight; the same keys, order and arithmetic text.
// Unset or 0: the parent. Record: RUN when a copy can run for the 512-block tree grid, else SKIP; one a device.
inline bool atpf() { static const bool v = env_int("INK_ATPF", 0, 1, 0) == 1; return v; }
inline void atpf_ran(int dev, int pick, const int* nb, const int* regs, const int* loc, int sms) {   // RUN or SKIP: one a device
    std::string line;
    b1_cat(line, "[ink-atpf] {\"v\":1,\"seq\":0,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"split-k\",\"dev\":%d,\"pick\":%d,"
           "\"blocks\":[%d,%d,%d,%d],\"regs\":[%d,%d,%d,%d],\"local\":[%d,%d,%d,%d],\"sms\":%d}\n", pick > 0 ? "RUN" : "SKIP",
           now_ms(), req_counter().load(), dev, pick, nb[0], nb[1], nb[2], nb[3], regs[0], regs[1], regs[2], regs[3],
           loc[0], loc[1], loc[2], loc[3], sms);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/r1v (lever R1 verify form, class A; lane CTX, batch20/ctx/NOTES-CTX.md) ==============================================
// INK_R1V=1: a tree verify (mode 2, M >= 2) runs k_ink_flash_gqa_splitk_g4: 4 nodes a block share the committed key loads; each
// node keeps the parent key order, split bounds and arithmetic text. Unset or 0: the parent launch.
inline bool r1v() { static const bool v = env_int("INK_R1V", 0, 1, 0) == 1; return v; }
inline void r1v_ran(int M, int n_sp) {   // RUN: one a process, at the first launch
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-r1v] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"tree-verify\",\"M\":%d,\"n_sp\":%d,\"g\":4}\n", now_ms(), req_counter().load(), M, n_sp);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/skva (lever SKVA, class A; port of upstream Strata 0.1.71 ink_attn_shared.cuh, MIT) ===============================
// INK_SKVA=1: all global verify visits read each KV cell once per RG rows (default RG=4 via INK_SKVA_ROWS=1|2|4|6|8).
// INK_SKVA=2: host-tail global verify visits only (kv.host_cap > 0). Unset or 0: exact v16 parent path.
// v4 (v16): the hook sits in the TCATTN fallback branch; READY = self-check passed at init, RUN = first SKVA launch.
inline int skva_mode() { static const int v = env_int("INK_SKVA", 0, 2, 0); return v; }
inline int skva_rows() {
    static const int v = [] {
        const int r = env_int("INK_SKVA_ROWS", 1, 8, 4);
        return (r == 1 || r == 2 || r == 4 || r == 6 || r == 8) ? r : 4;
    }();
    return v;
}
inline void skva_rec(const char* tp, int mode, int rg, int M, int n_sp, int regs, int local, int smem, const char* why = "ok") {
    std::string line;
    b1_cat(line, "[ink-skva] {\"v\":1,\"seq\":0,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,\"mode\":%d,\"rg\":%d,"
           "\"M\":%d,\"n_sp\":%d,\"regs\":%d,\"local\":%d,\"smem\":%d,\"why\":\"%s\"}\n",
           tp, now_ms(), req_counter().load(), mode, rg, M, n_sp, regs, local, smem, why ? why : "");
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/ctrl16 (lever CTRL16, CLASS B; unit gaps, GAPS.md rank 2): FP16 loop-controller weights in place (cuda/ink_ctrl16.cuh) ====
// INK_CTRL16=1: converts *.controllers.*.{down,gain,forget}_weight F32 -> IEEE FP16 in place at load (0 extra VRAM, 2x less DRAM).
// Class B: 10-bit mantissa weight rounding changes F32 gate/gain/forget by ~1e-4..1e-3. Unset or 0: parent path.
inline bool ctrl16() { static const bool v = env_int("INK_CTRL16", 0, 1, 0) == 1; return v; }
inline void ctrl16_ran(int n_tensors, double f32_mb, double fp16_mb, int M, int regs, int local) {   // RUN: one a process
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-ctrl16] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"class\":\"B\",\"path\":\"ctrl-fp16\","
           "\"n_tensors\":%d,\"f32_mb\":%.2f,\"fp16_mb\":%.2f,\"M\":%d,\"regs\":%d,\"local\":%d}\n",
           now_ms(), req_counter().load(), n_tensors, f32_mb, fp16_mb, M, regs, local);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/hc2tc (lever HC2TC, class B; LEVERS-BASE-29NOV.md rank 1): Tensor Core m16n8k16 BF16 for S6_K unembed head ====
// INK_HC2TC: 0 off (v14 parent), 1 both verify+draft heads, 2 verify only, 3 draft only. 0 MiB new VRAM, sm_80+.
inline int hc2tc_mode() { static const int v = env_int("INK_HC2TC", 0, 3, 0); return v; }
inline bool hc2tc_verify() { const int m = hc2tc_mode(); return m == 1 || m == 2; }
inline bool hc2tc_draft()  { const int m = hc2tc_mode(); return m == 1 || m == 3; }
inline void hc2tc_ran(const char* site, int nt, int n, int V, int K, int regs, int local) {   // RUN: one a (site, nt) a process
    std::string line;
    b1_cat(line, "[ink-hc2tc] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"site\":\"%s\",\"nt\":%d,"
           "\"rows_a_cta\":16,\"warps\":4,\"n\":%d,\"V\":%d,\"K\":%d,\"regs\":%d,\"local\":%d}\n",
           now_ms(), req_counter().load(), site, nt, n, V, K, regs, local);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/attilp3 (lever AT-2 ATT-ILP3, class A; unit wf29-attn, ATTN.md) =====================================================
// INK_ATTILP3=1: split-K attention runs k_ink_flash_gqa_splitk_ilp3 (cuda/ink_attilp3.cuh): 3 warp sums interleaved by level,
// hoisted rt[1024] load for global splits with s_end - 1 <= qp - 1024, and 3-warp 1-barrier epilogue; no raw-word prefetch.
// Default 0 = parent path byte-for-byte. Record: RUN if runnable at 512 blocks, else SKIP (one/dev).
inline bool attilp3() { static const bool v = env_int("INK_ATTILP3", 0, 1, 0) == 1; return v; }
inline void attilp3_ran(int dev, int run, int nb_par, int nb_new, int reg_par, int reg_new,
                        int loc_par, int loc_new, int sms) {   // RUN or SKIP: one a device
    std::string line;
    b1_cat(line, "[ink-attilp3] {\"v\":1,\"seq\":0,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"split-k\",\"dev\":%d,"
           "\"run\":%d,\"blocks\":[%d,%d],\"regs\":[%d,%d],\"local\":[%d,%d],\"sms\":%d}\n",
           run ? "RUN" : "SKIP", now_ms(), req_counter().load(), dev, run,
           nb_par, nb_new, reg_par, reg_new, loc_par, loc_new, sms);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/q8occ (lever Q8OCC, Neon prompt 007 WRITE-REST.md rank 2; lane NEON007; class A): the Q8_ROW dense GEMV, 2 rows a
// 16-lane group (16 rows a CTA), x in shared memory, the parent arithmetic text. Unset or 0: the parent (INK_DENSET) launch.
inline bool q8occ() { static const bool v = env_int("INK_Q8OCC", 0, 1, 0) == 1; return v; }
inline void q8occ_ran(int M, int K, int N, int grid) {   // RUN: one a process, at the first launch
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-q8occ] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"dense-q8row\",\"M\":%d,\"K\":%d,\"N\":%d,\"grid\":%d}\n", now_ms(), req_counter().load(), M, K, N, grid);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/normq8 (lever NORMQ8, class A; unit gaps, GAPS.md rank 1): fused RMSNorm + Q8_1_G64 emission (cuda/ink_normq8.cuh) ====
// INK_NORMQ8=1: pre-attn and pre-MLP RMSNorm kernels emit InkQ8_1_G64 beside F32, skipping standalone k_ink_quant_q8_1 launches.
// Exact parent Pass 1 and exact k_ink_quant_q8_1 warp statements: bit-identical. Unset or 0: parent path.
inline bool normq8() { static const bool v = env_int("INK_NORMQ8", 0, 1, 0) == 1; return v; }
inline void normq8_ran(int M, int regs, int local) {   // RUN: one a process, at the first fused launch
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-normq8] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"verify\",\"M\":%d,\"q8_slots\":3,\"regs\":%d,\"local\":%d}\n",
           now_ms(), req_counter().load(), M, regs, local);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/tcattn (lever TCATTN, CLASS B; port of upstream Strata 0.1.71 ink_attn_tc.cuh, MIT) =============================
// INK_TCATTN=1: tensor-core split-K decode/verify attention for the 8 global visits (FP16 & FP8 KV, sm_80+).
// Optional: INK_TCATTN_SPLITS (0=auto 2 full waves, or 16..96), INK_TCATTN_NBUF (1..2, def 2), INK_TCATTN_DEPTH (1..3, def 2).
// Class B: FP16 Q and FP16 P*2^15 on mma.m16n8k16.f32.f16.f16.f32. Unset or 0: exact v14 parent path.
// one/b8 UB-T8: INK_TCATTN=2 = also K8V8 and K8V4 KV (selector value tc8, alias STRATA_ONE_KERN_VATT); the fact pair.tcattn_min_ctx gates by KV capacity (ink_tcattn_rule.h). A value other than 0, 1, 2: exit 2.
inline int tcattn_mode() { static const int v = ::strata::ink::tcattn_rule::mode_from_text(strata_one_params_active() ? strata_one_params_get("INK_TCATTN") : std::getenv("INK_TCATTN")); return v; }
inline bool tcattn() { return tcattn_mode() >= 1; }
inline int tcattn_splits() { static const int v = env_int("INK_TCATTN_SPLITS", 0, 96, 0); return v; }
inline int tcattn_nbuf() { static const int v = env_int("INK_TCATTN_NBUF", 1, 2, 2); return v; }
inline int tcattn_depth() { static const int v = env_int("INK_TCATTN_DEPTH", 1, 3, 2); return v; }
inline bool tcms() { static const bool v = env_int("STRATA_ONE_TCMS", 0, 1, 0) == 1; return v; }   // one/gap-tcms (class B): TC attention for the forest verify (needs INK_TCATTN=1); unset = the parent
inline void tcattn_rec(int fmt, int nsp, int nbuf, int depth, int M, int mode, int regs, int local, int smem) {
    std::string line;
    b1_cat(line, "[ink-tcattn] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"class\":\"B\","
           "\"fmt\":%d,\"nsp\":%d,\"nbuf\":%d,\"depth\":%d,\"M\":%d,\"mode\":%d,\"regs\":%d,\"local\":%d,\"smem\":%d}\n",
           now_ms(), req_counter().load(), fmt, nsp, nbuf, depth, M, mode, regs, local, smem);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/attsh (lever ATTSH, Neon prompt 007 WRITE-REST.md rank 1; lane NEON007): tree-shared split-K attention ===============
// INK_ATTSH=1: a tree verify (mode 2, 2 <= M <= 16) runs k_ink_flash_gqa_splitk_sh8 (8 nodes a block, one shared load of each
// committed key; class exact-reordered), and each step with 2 <= M <= 16 runs k_ink_rel_table_sh (class A). Unset or 0: the parent.
inline bool attsh() { static const bool v = env_int("INK_ATTSH", 0, 1, 0) == 1; return v; }
inline void attsh_ran(int M, int n_sp, int swa, int cap) {   // RUN: one a process for each kind (swa 0 / 1), at the first launch of that kind
    static std::atomic<bool> seen[2];
    if (seen[swa ? 1 : 0].exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-attsh] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"tree-verify\",\"M\":%d,\"n_sp\":%d,\"swa\":%d,\"cap\":%d}\n", now_ms(), req_counter().load(), M, n_sp, swa, cap);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/dspa (lever DSPA, Neon prompt 007 WRITE-REST.md rank 3; lane NEON007; class exact-reordered): DSpark block attention
// with one shared load of each context key for the 3 GQA heads and the 8 block queries, split-K + merge. Unset or 0: the parent.
inline bool dspa() { static const bool v = env_int("INK_DSPA", 0, 1, 0) == 1; return v; }
inline void dspa_ran(int B, int n_sp, int swa, int cap) {   // RUN: one a process for each kind (swa 0 / 1), at the first launch of that kind
    static std::atomic<bool> seen[2];
    if (seen[swa ? 1 : 0].exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-dspa] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"dspark-block\",\"B\":%d,\"n_sp\":%d,\"swa\":%d,\"cap\":%d}\n", now_ms(), req_counter().load(), B, n_sp, swa, cap);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/skp (lever SK-P, class A; lane KFIX, batch19/NOTES-B19.md) ==========================================================
// INK_SKP=1: the S_K decode kernels (M <= 32) decode S3_K / S4_K in the cheap order and stage x / h in the same order; the int
// sums are exact, so the outputs are bit-identical. Unset or 0: the parent path.
inline bool skp() { static const bool v = env_int("INK_SKP", 0, 1, 0) == 1; return v; }
inline void skp_ran() {   // RUN: one a process, at the first launch
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-skp] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\",\"fmts\":\"S3_K,S4_K\"}\n", now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/skst (lever SK-ST = MOE-2, class A; lane B10): the S_K expert kernels with 3 super-blocks of loads in flight =========
inline bool skst() { static const bool v = env_int("INK_SKST", 0, 1, 0) == 1; return v; }
// ==== ink/t1r1 v2 (lever T1R1, class A; lane wf29-lr LONG-READ-V16.md): early tier-1 DMA + staged-first order ============
// INK_T1R1=1 (needs INK_E2=1 and INK_T1STAGE=1): copies tier-1 stage chunks 0..1 on t1s_st at run_visit entry, runs them
// before the resident call so that chunks 2..3 copy during it, has no host sync on the path (stream waits, a 64-slot pinned
// descriptor ring, 0 B card memory) and skips the second k_ink_rl1_f2h. Unset or 0: the parent path.
inline bool t1r1_on() {
    static const bool v = (env_int("INK_E2", 0, 1, 0) == 1) && (env_int("INK_T1STAGE", 0, 512, 0) == 1) &&
                          (env_int("INK_T1R1", 0, 1, 0) == 1);
    return v;
}
inline int t1r1_minm() { static const int v = env_int("INK_T1R1_MINM", 128, 4096, static_cast<int>(ink_one_rows::rowi("pair.t1r1.min_m"))); return v; }
inline void t1r1_rec(int minm, int layer, int M, int staged, int chunks, int early_chunks, int ring_slots, double stage_mib) {
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-t1r1] {\"v\":2,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"read\",\"order\":\"staged_first\",\"minm\":%d,\"layer\":%d,\"M\":%d,\"staged\":%d,\"chunks\":%d,\"early_chunks\":%d,\"ring_slots\":%d,\"stage_mib\":%.1f}\n",
           now_ms(), req_counter().load(), minm, layer, M, staged, chunks, early_chunks, ring_slots, stage_mib);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void skst_ran() {   // RUN: one a process, at the first launch
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-skst] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"decode\"}\n", now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline std::atomic<long long>& skc_seq() { static std::atomic<long long> c{0}; return c; }
inline void skc_rec(const char* tp, const char* body) {
    std::string line;
    b1_cat(line, "[ink-skc] {\"v\":1,\"seq\":%lld,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld%s}\n", skc_seq().fetch_add(1), tp, now_ms(),
           req_counter().load(), body);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void skc_ran() {   // RUN: one a process (also when the fork goes into a CUDA graph)
    static std::atomic<int> seen{0};
    if (seen.exchange(1) != 0) return;
    skc_rec("RUN", "");
}
inline void skc_skip(int why) {   // SKIP: 1 cap, 2 err, 3 no_mix; one a reason a process
    static std::atomic<int> seen{0};
    if (why < 1 || why > 3) return;
    const int bit = 1 << why;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    static const char* const kWhy[4] = {"", ",\"why\":\"cap\"", ",\"why\":\"err\"", ",\"why\":\"no_mix\""};
    skc_rec("SKIP", kWhy[why]);
}
// ==== ink/xpf (lever MO-1 XPF, class A; MOE.md): pass-to-pass L2 prefetch of core experts in DRAM-idle windows ============
// INK_XPF=1: on pass-2 and pass-3 visits of core layers, prefetch previous-pass experts into L2 on a low-priority side stream
// before MoE dispatch, then reorder tb.active so prefetched experts run first (bit-exact). Default 0 = parent path.
inline bool xpf_on() { static const bool v = env_int("INK_XPF", 0, 1, 0) == 1; return v; }
inline int xpf_mb() { static const int v = env_int("INK_XPF_MB", 0, 64, 0); return v; }          // 0 = auto (L2 / 2)
inline int xpf_ctas() { static const int v = env_int("INK_XPF_CTAS", 0, 64, 0); return v; }      // 0 = auto clamp(SM/5, 4, 24)
inline int xpf_glob() { static const int v = env_int("INK_XPF_GLOB", 0, 2, 1); return v; }       // 0 skip, 1 post-attn, 2 pre-attn
inline int xpf_part() { static const int v = env_int("INK_XPF_PART", 0, 2, 0); return v; }       // 0 gu-first, 1 gu+dn, 2 gu-only
inline int xpf_mode() { static const int v = env_int("INK_XPF_MODE", 0, 1, 0); return v; }       // 0 uint4 ldcg, 1 prefetch.L2
inline void xpf_ran(double l2_mib, double cap_mib, int ctas, int glob, int part, int mode, int sm, int prio) {   // RUN: one a process
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-xpf] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,"
           "\"l2_mib\":%.1f,\"cap_mib\":%.1f,\"ctas\":%d,\"glob\":%d,\"part\":%d,\"mode\":%d,\"sm\":%d,\"prio\":%d}\n",
           now_ms(), req_counter().load(), l2_mib, cap_mib, ctas, glob, part, mode, sm, prio);
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/pk1 (lever PK1, class A; lane READ, read26/READ-SPLIT-RANK.md) =======================================================
// INK_PK1=1: the long prefill attention path packs a KV tile one time for all Q sub-chunks that use it (same kt, same K_t);
// each sub-chunk keeps its own online-softmax state. Same call arguments and tile bytes a sub-chunk: same bits. Unset or 0: parent.
inline bool pk1() { static const bool v = env_int("INK_PK1", 0, 1, 0) == 1; return v; }
inline void pk1_rec(const char* tp, const std::string& body) {   // RUN, ALLOC, SKIP: one each a process
    static std::atomic<int> seen{0};
    const int bit = (tp[0] == 'R') ? 1 : (tp[0] == 'A') ? 2 : 4;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    std::string line;
    b1_cat(line, "[ink-pk1] {\"v\":1,\"seq\":0,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,", tp, now_ms(), req_counter().load());
    line += body;
    line += "}\n";
    std::fwrite(line.data(), 1, line.size(), stderr);
}

// ==== ink/ot5 (lever OT5-T64, class A; switch CHK, class B; lane RD, readlever/OT5-DESIGN.md) ====================================
// INK_OT5=1: a MoE step of M > 128 rows on the FP16-TC path (sm_80-89) bins 64-row tiles: S_K experts run k_ink_moe_sk_tc<., 64>,
// SF4 / MX8 experts run k_ink_ot5_fp16tc_t64. Same MMA inputs and the same sum order an element as the 16-row tiles: same bits.
// INK_CHK=1: the 2,200 MiB cap of max_batch does not act (--chunk > 512), and the planner reserves the extra max_batch buffers.
// Unset or 0: the parent path, byte for byte. Each switch is read one time.
inline bool ot5_on() { static const bool v = env_int("INK_OT5", 0, 1, 0) == 1; return v; }
inline bool chk_on() { static const bool v = env_int("INK_CHK", 0, 1, 0) == 1; return v; }
// ==== ink/rl1 (lever RL1, class A; lane READ2, batch50/READ-LEVERS.md) ====================================================
// INK_RL1=1: on the OT5 path (read chunks, M > 128, sm_80-89) the SF4 / MX8 experts run k_ink_rl1_fp16tc_t64 with FP16
// activations (k_ink_rl1_f2h one time a visit). Unset or 0: the parent path, byte for byte. Read one time.
inline bool rl1_on() { static const bool v = env_int("INK_RL1", 0, 1, 0) == 1; return v; }
inline void rl1_ran(int M, double ws_mib) {   // RUN: one a process
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-rl1] {\"v\":1,\"tp\":\"RUN\",\"k\":\"rl1_fp16tc_t64\",\"M\":%d,\"ws_mib\":%.2f,\"t_ms\":%.3f,\"req\":%lld}\n",
           M, ws_mib, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/rl2 (lever RL2, class A; wf29-read): double-buffered 256-thread byte-perm SF4 + S_K prefill MoE (cuda/ink_rl2.cuh) ====
// INK_RL2=1: keeps (N_WF=2, N_WN=4) MMA order (class A, bit-identical); 0 MiB extra VRAM. Unset or 0: parent path.
inline bool rl2_on() { static const bool v = env_int("INK_RL2", 0, 1, 0) == 1; return v; }
inline void rl2_ran(const char* kind, int M, int tr, int regs, int local) {   // RUN: one a kind a process
    std::string line;
    b1_cat(line, "[ink-rl2] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"req\":%lld,\"path\":\"read\",\"kind\":\"%s\",\"M\":%d,\"tr\":%d,\"regs\":%d,\"local\":%d}\n",
           now_ms(), req_counter().load(), kind, M, tr, regs, local);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/pfdet (lever PFDET v3, class A; unit wf29-attn, package b143): deterministic init paths (no free-VRAM drift) =======
// INK_PFDET=1: (1) prefill attention tc or gqa3 fixed at init from static config (INK_MSF2_PF_GQA3=1 gives gqa3), (2) D1-standby:
// a tier-1 E2 arena stays past the DFlash2 init in standby for Tier-1 slab room, (3) D2: a refused DFlash2 stops the init
// with a DF2_FAIL record (no silent M=1 decode), (4) static tree_cap / max_batch and unembed_screen (INK_PFDET_SCREEN 0=off,
// 1=on, 2=parent). INK_PFDET_A4=1 (default 0): a mixed ink/e2arena2 arena (kind 4) stays in D1-standby. The arena pin belongs
// to ink/e2arena2 (STABLE API in ink_e2.h); PFDET only reads it. Default 0 = the parent path. Test fillers (default 0, also
// with INK_PFDET=0): INK_PFDET_FILL_MIB, INK_PFDET_TARGET_FREE_MIB.
inline bool pfdet() { static const bool v = env_int("INK_PFDET", 0, 1, 0) == 1; return v; }
inline int pfdet_path_env() { static const int v = env_int("INK_PFDET_PATH", 0, 2, 0); return v; }       // 0=auto(config), 1=tc, 2=gqa3
inline int pfdet_screen_env() { static const int v = env_int("INK_PFDET_SCREEN", 0, 2, 0); return v; }   // 0=off(box), 1=on, 2=parent
inline bool pfdet_a4() { static const bool v = pfdet() && env_int("INK_PFDET_A4", 0, 1, 0) == 1; return v; }   // kind 4 stays standby
inline int pfdet_fill_mib() { static const int v = env_int("INK_PFDET_FILL_MIB", 0, 8192, 0); return v; }
inline int pfdet_target_free_mib() { static const int v = env_int("INK_PFDET_TARGET_FREE_MIB", 0, 8192, 0); return v; }
inline void pfdet_rec(const char* tp, const char* body) {
    static std::atomic<long long> seq{0};
    std::string line;
    b1_cat(line, "[ink-pfdet] {\"v\":3,\"seq\":%lld,\"tp\":\"%s\",%s,\"t_ms\":%.3f,\"req\":%lld}\n",
           seq.fetch_add(1), tp, body, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
    std::fflush(stderr);
}
// ==== ink/freemem (lever FREEMEM, class A; lane FREEMEM, batch78) ===========================================================
// INK_FREEMEM=1: at init the card does not keep the buffers that the running path never reads: the MoE workspace rows of the
// sm_120 tensor-core path (no sm120::available()), the G32 rows (no INK_SF4Q8X=1 and no GGUF layer), the unembed screen rows
// (no screen at load) and the image rows (allocated at the first image step). A reader of a skipped buffer refuses to run.
// Unset or 0: the parent path, byte for byte. Read one time.
}  // namespace ink_trace
#include "../one/core/one_lend.hpp"   // one/place: the lend ledger and the switch form (a file-scope include)
namespace ink_trace {
inline bool freemem_on() { static const bool v = one_lend_flag_int(env_int("INK_FREEMEM", 0, 1, 0)) != 0; return v; }   // one/place: the core switch form (1 = on)
// one/place: the ledger of the card buffers that init did not keep (core/one_lend.hpp). grant = a buffer not kept, return = it is allocated
// now (LAZY), lent = a reader of it must refuse. One ledger a process. A refused grant (a name held, 0 bytes) changes nothing.
inline OneLendLedger& freemem_ledger() { static OneLendLedger l = [] { OneLendLedger x; one_lend_init(&x); return x; }(); return l; }
inline void freemem_grant(const char* owner, size_t bytes) { (void) one_lend_grant(&freemem_ledger(), owner, bytes); }
inline void freemem_return(const char* owner) { (void) one_lend_return(&freemem_ledger(), owner); }
inline bool freemem_lent(const char* owner) { return one_lend_reader_check(&freemem_ledger(), owner) == 2; }
inline void freemem_rec(const char* tp, const char* body) {   // RUN (one a process, runner init), LAZY, REFUSE
    std::string line;
    b1_cat(line, "[ink-freemem] {\"v\":1,\"tp\":\"%s\",%s,\"t_ms\":%.3f,\"req\":%lld}\n", tp, body, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
[[noreturn]] inline void freemem_refuse(const char* what) {
    char b[192];
    std::snprintf(b, sizeof(b), "\"what\":\"%s\",\"why\":\"a reader of a buffer that INK_FREEMEM=1 did not allocate\"", what);
    freemem_rec("REFUSE", b);
    std::fflush(stderr);
    std::abort();
}
// ==== ink/pfws (lever PFWS, Neon rank 1; lane N1, batch51) ================================================================
// INK_PF_MOE_WS=1: on the OT5 path (read chunks, M > 128, sm_80-89, tile 64) the read-chunk experts run the weight-split
// kernels (8 warps x 16 weight rows; each warp loops over the 8-token n-tiles): SF4 / MX8 k_ink_pfws_sf4_t64 (only with
// INK_RL1=1: the FP16 activations), S_K k_ink_pfws_sk_tc. Unset or 0: the parent path, byte for byte. Read one time.
inline bool pfws_on() { static const bool v = env_int("INK_PF_MOE_WS", 0, 1, 0) == 1; return v; }
inline void pfws_ran(int part, int M) {   // RUN: one a part a process (part 1 SF4 / MX8, part 2 S_K)
    static std::atomic<int> seen{0};
    const int bit = 1 << part;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    std::string line;
    b1_cat(line, "[ink-pfws] {\"v\":1,\"tp\":\"RUN\",\"part\":%d,\"k\":\"%s\",\"M\":%d,\"t_ms\":%.3f,\"req\":%lld}\n",
           part, part == 1 ? "pfws_sf4_t64" : "pfws_sk_tc", M, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void pfws_skip(int why) {   // SKIP: one a process; why 1 = the SF4 part needs INK_RL1=1
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-pfws] {\"v\":1,\"tp\":\"SKIP\",\"why\":%d,\"t_ms\":%.3f,\"req\":%lld}\n", why, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/fg (lever FG, class C; lane N2, batch52; Neon rank 2) ==============================================================
// INK_PF_FLASH_GQA=1: a read chunk (mode 0, M >= 128, sm_80+) runs its attention in inkfg::k_ink_fg_pf_mma (upstream v0.2.23
// k_ink_flash_pf_mma, FP32 accumulate); =2 (APPROXIMATE): inkfg::k_ink_fg_pf_fp16acc<64> (FP16 accumulate). Init then does not
// allocate d_pf_*. Unset or 0: the parent path, byte for byte. Read one time.
// ink/fg3 (lane N2b, batch52b): INK_PF_FLASH_GQA=3 = inkfg::k_ink_fg_pf_bf16, the BF16 form (the rounding and the softmax order
// of the parent read-chunk branch). Modes 0, 1 and 2 do not change.
// ink/fgpf8 (unit T6b, UB-T6, class B): INK_PF_FLASH_GQA=4 = inkfg::k_ink_fg_pf_pf8 (cuda/ink_fg_pf8.cuh): the FP16-accumulate form of mode 2
// with the upstream 9eb92bda5 FP8-KV register-prefetch loader, SWA tile 32 and global tile 64. Modes 0 to 3 do not change.
inline int fg_mode() { static const int v = env_int("INK_PF_FLASH_GQA", 0, 4, 0); return v; }
inline void fg_ran(int mode, int M, int p0, int pf_alloc) {   // RUN: one a process
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-pffg] {\"v\":1,\"tp\":\"RUN\",\"k\":\"%s\",\"mode\":%d,\"M\":%d,\"p0\":%d,\"pf_alloc\":%d,\"t_ms\":%.3f,\"req\":%lld}\n",
           mode == 4 ? "fg_pf_pf8" : mode == 3 ? "fg_pf_bf16" : mode == 2 ? "fg_pf_fp16acc" : "fg_pf_mma", mode, M, p0, pf_alloc, now_ms(), req_counter().load());   // ink/fg3
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void fg_fb(int M, int p0, int dev_cap) {   // FB: a visit with host KV rows kept the parent path; one a process
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) != 0) return;
    std::string line;
    b1_cat(line, "[ink-pffg] {\"v\":1,\"tp\":\"FB\",\"M\":%d,\"p0\":%d,\"dev_cap\":%d,\"t_ms\":%.3f,\"req\":%lld}\n",
           M, p0, dev_cap, now_ms(), req_counter().load());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline std::atomic<long long>& ot5_seq() { static std::atomic<long long> c{0}; return c; }
inline void ot5_rec(const char* tp, const std::string& body) {
    std::string line;
    b1_cat(line, "[ink-ot5] {\"v\":1,\"seq\":%lld,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,", ot5_seq().fetch_add(1), tp, now_ms(),
           req_counter().load());
    line += body;
    line += "}\n";
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void ot5_ran(int kind) {   // RUN: kind 1 fp16tc_t64, 2 sk_tc64; one a kind a process
    static std::atomic<int> seen{0};
    if (kind < 1 || kind > 2) return;
    const int bit = 1 << kind;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    static const char* const kName[3] = {"-", "fp16tc_t64", "sk_tc64"};
    std::string s;
    b1_cat(s, "\"k\":\"%s\"", kName[kind]);
    ot5_rec("RUN", s);
}
inline void ot5_skip(int why) {   // SKIP: 1 sm120, 2 wmma, 3 no_tc, 4 gguf; one a reason a process
    static std::atomic<int> seen{0};
    if (why < 1 || why > 4) return;
    const int bit = 1 << why;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    static const char* const kWhy[5] = {"-", "sm120", "wmma", "no_tc", "gguf"};
    std::string s;
    b1_cat(s, "\"why\":\"%s\"", kWhy[why]);
    ot5_rec("SKIP", s);
}
inline void ot5_chk(int max_batch, int extra_mib) {   // CHK: the max_batch and the reserve of the planner; one a process
    static std::atomic<int> seen{0};
    if (seen.exchange(1) != 0) return;
    std::string s;
    b1_cat(s, "\"max_batch\":%d,\"extra_mib\":%d", max_batch, extra_mib);
    ot5_rec("CHK", s);
}

// ==== ink/dq8 (lever DQ8, class B; lane S8-K, S8K-REVIEW.md) =====================================================================
// INK_DQ8=1: at load, the BF16 dense matrices of the layers become Q8_ROW rows in place (cuda/ink_dq8.cuh); every shipped
// consumer then takes its Q8_ROW branch. A layer split or cc < 7.5 keeps BF16 and records SKIP. Unset or 0: the parent path.
inline int dq8_mode() { static const int v = env_int("INK_DQ8", 0, 2, 0); return v; }   // 0 off; 1 the v2 rule; 2 the v1 rule (cause test)
inline bool dq8() { return dq8_mode() != 0; }
inline void dq8_rec(const char* tp, const std::string& body) {
    static std::atomic<long long> seq{0};
    std::string line;
    b1_cat(line, "[ink-dq8] {\"v\":1,\"seq\":%lld,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,", seq.fetch_add(1), tp, now_ms(),
           req_counter().load());
    line += body;
    line += "}\n";
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void dq8_done(int n, double bf16_mb, double q8_mb, int skipped, int why, int mode, int kept_kind) {   // one record a load
    static const char* const kWhy[4] = {"none", "layer_split", "sm", "alloc"};
    std::string s;
    if (n > 0) {
        b1_cat(s, "\"mode\":%d,\"n\":%d,\"bf16_mb\":%.1f,\"q8_mb\":%.1f,\"skipped\":%d,\"kept_kind\":%d", mode, n, bf16_mb, q8_mb, skipped, kept_kind);
        dq8_rec("RUN", s);
    } else {
        b1_cat(s, "\"mode\":%d,\"why\":\"%s\",\"skipped\":%d,\"kept_kind\":%d", mode, kWhy[(why >= 0 && why <= 3) ? why : 0], skipped, kept_kind);
        dq8_rec("SKIP", s);
    }
}

// ==== ink/sf4mma-v2 (lever SF4-MMA, class B; lane S8-K, S8K-REVIEW.md) ===========================================================
// INK_SF4MMA=1: the auto rule of launch_ink_moe_dispatch_only: a layer whose experts are all SF4 and a step of M < 24 rows run
// k_ink_sf4mma_gu / k_ink_sf4mma_dn (mma.m16n8k16 f16/f32, the input as two FP16 limbs) on cc >= 8.0. Any other layer or PC keeps
// the shipped kernels and records SKIP. Class B: another sum order and another input rounding; deterministic (no atomics).
// Unset or 0: the parent path, byte for byte.
inline bool sf4_on() { static const bool v = env_int("INK_SF4MMA", 0, 1, 0) == 1; return v; }
inline std::atomic<long long>& sf4_seq() { static std::atomic<long long> c{0}; return c; }
inline void sf4_rec(const char* tp, const std::string& body) {
    std::string line;
    b1_cat(line, "[ink-sf4] {\"v\":2,\"seq\":%lld,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,", sf4_seq().fetch_add(1), tp, now_ms(),
           req_counter().load());
    line += body;
    line += "}\n";
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void sf4_ran(int kind) {   // RUN: kind 1 gu, 2 dn; one a kind a process (also when the launch goes into a CUDA graph)
    static std::atomic<int> seen{0};
    if (kind < 1 || kind > 2) return;
    const int bit = 1 << kind;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    static const char* const kName[3] = {"-", "gu", "dn"};
    std::string s;
    b1_cat(s, "\"k\":\"%s\"", kName[kind]);
    sf4_rec("RUN", s);
}
inline void sf4_skip(int why) {   // SKIP: 1 gguf, 2 no_sf4, 3 mixed, 4 sm; one a reason a process
    static std::atomic<int> seen{0};
    if (why < 1 || why > 4) return;
    const int bit = 1 << why;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    static const char* const kWhy[5] = {"-", "gguf", "no_sf4", "mixed", "sm"};
    std::string s;
    b1_cat(s, "\"why\":\"%s\"", kWhy[why]);
    sf4_rec("SKIP", s);
}

// ==== ink/hc2-v3 (lever HC2, class B; lane S8-K, S8K-REVIEW.md) ===================================================================
// INK_HC2=1: the auto rule of head_logits_from (the one owner of the fallback head): the head GEMV on the stored S6_K blocks for a
// call of 1..cap rows (cap from the head shape, hc2::hc2_row_cap). Other calls (another head format, a K the stage cannot hold, a
// layer split, more rows than the cap) take the shipped tile route and record SKIP. Unset or 0: the parent path, byte for byte.
inline bool hc2() { static const bool v = env_int("INK_HC2", 0, 1, 0) == 1; return v; }
inline std::atomic<long long>& hc2_seq() { static std::atomic<long long> c{0}; return c; }
inline void hc2_rec(const char* tp, const std::string& body) {
    std::string line;
    b1_cat(line, "[ink-hc2] {\"v\":3,\"seq\":%lld,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,", hc2_seq().fetch_add(1), tp, now_ms(),
           req_counter().load());
    line += body;
    line += "}\n";
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void hc2_ran(int m, int fmt, int vocab, int cap_rows) {   // RUN: one a process
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string s;
    b1_cat(s, "\"m\":%d,\"fmt\":%d,\"vocab\":%d,\"cap_rows\":%d", m, fmt, vocab, cap_rows);
    hc2_rec("RUN", s);
}
inline void hc2_skip(int why, int fmt, int m) {   // SKIP: one a reason a process; why 1 layer_split, 2 fmt, 3 shape, 4 rows
    static std::atomic<int> seen{0};
    if (why < 1 || why > 4) return;
    const int bit = 1 << why;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    static const char* const kWhy[5] = {"-", "layer_split", "fmt", "shape", "rows"};
    std::string s;
    b1_cat(s, "\"why\":\"%s\",\"fmt\":%d,\"m\":%d", kWhy[why], fmt, m);
    hc2_rec("SKIP", s);
}

// ---- ink/h1 (PLAN-STEPS S2t, trace H1): T10 with the C1-X13 groups (H1-NOTES.md section 2)
// H1Acc: the host-tier counters of one step. Writers: the doorbell master thread (rings: the M = 1 host picks that the CPU pool
// serves) and the main thread (verify groups, streamed chunks, promotion checks). The reader (InkCudaRunner::ink_h1_emit) takes and
// clears them after the step's own sync: the master thread writes before its ack and the step's kernels wait for that ack, so the
// sync orders the writes before the read. Relaxed atomics are enough. Written only with INK_TRACE (each writer is behind on()).
struct H1Acc {
    std::atomic<long long> t2{0}, t2_uniq{0}, t2_unmeasured{0}, stream_n{0};
    std::atomic<long long> rings{0}, groups{0}, cpu_ns{0}, cpu_ns_max{0}, cpu_body_b{0};
    std::atomic<long long> stream_b{0}, ctl_b{0}, act_b{0}, promo_b{0}, copyback_b{0};
    std::atomic<long long> checks{0}, want{0}, promote{0}, demote{0}, move_ns{0};
    std::atomic<long long> link_wait_ns{0};   // one/wp10e: the host wait for a copy over the link in the step (ink_hybrid.cuh, with INK_TRACE only)
    static void add(std::atomic<long long>& a, long long v) { a.fetch_add(v, std::memory_order_relaxed); }
    static void hi(std::atomic<long long>& a, long long v) {
        long long c = a.load(std::memory_order_relaxed);
        while (v > c && !a.compare_exchange_weak(c, v, std::memory_order_relaxed)) {
        }
    }
    static long long take(std::atomic<long long>& a) { return a.exchange(0, std::memory_order_relaxed); }
    static long long ns_since(double t0_ms) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double, std::milli>(now_ms() - t0_ms)).count();
    }
    static double ms_of(long long ns) { return std::chrono::duration<double, std::milli>(std::chrono::nanoseconds(ns)).count(); }
};

// T10 (C1-X13 groups), one after each T3 and each tree T6 while any expert is off the card. src / M / mode / p0: the step (as T8).
// expert_picks: top_k, n_vis (MoE visits of the body), hyb_vis (visits on the hybrid path); t0 / t1 / t2: the picks of the step by
//   the tier of the expert at record time (0 card, 1 read by the card from host memory, 2 CPU or streamed), from the b1 pick counts
//   on the card (rc = 1; all M, all paths); -1 with rc = 0 (no count buffer). t2_host: the tier-2 picks that the host code saw (exact;
//   -1 = a hybrid visit with M > 16, which does not copy its picks). t2_uniq: distinct tier-2 experts summed over the visits (-1 as
//   t2_host). t2_stream: tier-2 experts copied over the link in chunks.
// placement: exp_card, exp_peer (second card, EP2), exp_host_t1, exp_host_t2 (the host set now, after the ring), exp_host (host
//   experts at load), promo_slots, promo_used (the VRAM promotion ring).
// expert_moves: checks, want (candidates read), promote, demote, ms (host wall of the checks after their first sync; that sync waits
//   for the step's kernels, so its wait stays in the T3 time).
// pcie_bytes: expert_t2_stream_h2d, expert_promote_h2d, expert_ctl (descriptors and counters, both directions), expert_act (activations
//   and pick lists of the tier-2 experts, both directions; the doorbell's mapped reads and writes included), expert_copyback_d2h.
//   Tier-1 body reads by the kernels are not counted here (Q2 of H1-NOTES.md).
// host_ram_bytes: expert_body_cpu_doorbell (expert bodies that the CPU pool read).
// cpu: rings (doorbell jobs, M = 1), groups (verify groups, M = 2..16), ms (CPU-pool wall summed), ms_max (the longest one).
struct T10H1 {
    const char* src = "-";
    int M = 0, mode = 0, p0 = 0, top_k = 0, n_vis = 0, hyb_vis = 0, rc = 0, promo_slots = 0, promo_used = 0;
    long long t0 = 0, t1 = 0, t2 = 0, t2_host = 0, t2_uniq = 0, t2_stream = 0;
    long long exp_card = 0, exp_peer = 0, exp_host_t1 = 0, exp_host_t2 = 0, exp_host = 0;
    long long checks = 0, want = 0, promote = 0, demote = 0;
    long long stream_b = 0, promo_b = 0, ctl_b = 0, act_b = 0, copyback_b = 0, cpu_body_b = 0, rings = 0, groups = 0;
    double ms_move = 0.0, ms_cpu = 0.0, ms_cpu_max = 0.0;
    long long t1_b = 0;      // one/wp10e: tier-1 picks of the step x the body bytes of the expert (what the card kernels read over the link)
    double ms_link = 0.0;    // one/wp10e: the host wait for copies over the link in the step
    int link_on = 0;         // one/wp10e: 1 = the engine filled t1_b and ms_link; the group "link" is printed only with the one trace (STRATA_ONE_TRACE) on
};
inline void t10h1(const T10H1& x) {
    if (strata_ot_on()) strata_ot_event(0, -1, -1, 1, 0, x.stream_b + x.promo_b + x.ctl_b + x.act_b + x.copyback_b, (long long) (x.ms_move * 1e6));   // one/wp10
    char lk[128] = "";   // one/wp10e: the link group; empty (the old record) unless the one trace is on and the engine filled the fields
    if (x.link_on && strata_ot_on()) {
        std::snprintf(lk, sizeof lk, ",\"link\":{\"t1_b\":%lld,\"ms_wait\":%.3f}", x.t1_b, x.ms_link);
        strata_ot_link_add((long long) (x.ms_link * 1e6), x.t1_b);
    }
    rec(10, "\"t10v\":1,\"groups\":[\"expert_picks\",\"placement\",\"expert_moves\",\"pcie_bytes\",\"host_ram_bytes\",\"cpu\"],"
            "\"src\":\"%s\",\"M\":%d,\"mode\":%d,\"p0\":%d,"
            "\"expert_picks\":{\"top_k\":%d,\"n_vis\":%d,\"hyb_vis\":%d,\"rc\":%d,\"t0\":%lld,\"t1\":%lld,\"t2\":%lld,\"t2_host\":%lld,"
            "\"t2_uniq\":%lld,\"t2_stream\":%lld},"
            "\"placement\":{\"exp_card\":%lld,\"exp_peer\":%lld,\"exp_host_t1\":%lld,\"exp_host_t2\":%lld,\"exp_host\":%lld,"
            "\"promo_slots\":%d,\"promo_used\":%d},"
            "\"expert_moves\":{\"checks\":%lld,\"want\":%lld,\"promote\":%lld,\"demote\":%lld,\"ms\":%.3f},"
            "\"pcie_bytes\":{\"expert_t2_stream_h2d\":%lld,\"expert_promote_h2d\":%lld,\"expert_ctl\":%lld,\"expert_act\":%lld,"
            "\"expert_copyback_d2h\":%lld},"
            "\"host_ram_bytes\":{\"expert_body_cpu_doorbell\":%lld},"
            "\"cpu\":{\"rings\":%lld,\"groups\":%lld,\"ms\":%.3f,\"ms_max\":%.3f}%s",
        x.src, x.M, x.mode, x.p0,
        x.top_k, x.n_vis, x.hyb_vis, x.rc, x.t0, x.t1, x.t2, x.t2_host,
        x.t2_uniq, x.t2_stream,
        x.exp_card, x.exp_peer, x.exp_host_t1, x.exp_host_t2, x.exp_host,
        x.promo_slots, x.promo_used,
        x.checks, x.want, x.promote, x.demote, x.ms_move,
        x.stream_b, x.promo_b, x.ctl_b, x.act_b,
        x.copyback_b,
        x.cpu_body_b,
        x.rings, x.groups, x.ms_cpu, x.ms_cpu_max, lk);
}

// ---- ink/h2 (PLAN-STEPS S2t, trace H2): T12, the expert union of a step (C1-X14; engine-patches/h2/NOTES.md section 2)
// A list of integers as "a,b,c" in buf (cap bytes). A list that does not fit gives "" (the reader then sees a wrong list length).
inline const char* ints_csv(char* buf, size_t cap, const int* v, int n) {
    size_t p = 0;
    if (cap == 0) return "";
    buf[0] = '\0';
    for (int i = 0; i < n; ++i) {
        const int w = std::snprintf(buf + p, cap - p, "%s%d", i ? "," : "", v[i]);
        if (w < 0 || p + static_cast<size_t>(w) >= cap) { buf[0] = '\0'; return buf; }
        p += static_cast<size_t>(w);
    }
    return buf;
}
// T12, one after the T10 point of a batched step (T3 kind bat or mode 1), a verify step (T3 mode 2, tree T6) or a step with a graph
// capture. src / M / mode / p0: the step (as T8); step_seq: the seq of its T3 / T6; rows: B (mode 1) or the nodes M (mode 2);
// slot_pos: [slot, position] of each row (slot_pos_n rows written; a list cut by its buffer has slot_pos_n < rows).
// rc = 1: the counts exist (else every count below is -1 or an empty list). picks: the picks of the step (all planes; a check:
// rows x top_k x n_vis); picks_plane: the same by plane (0 decode and batched, 1 verify, 2 read); n_vis: the MoE visits of the body;
// exp_union_n[v]: the different experts that the rows pick in visit v (run order of the visits: prelude, passes, coda);
// exp_union_tier.card / t1 / t2 [v]: the same split by the tier of the expert at record time (0 card, 1 read by the card from host
// memory, 2 CPU or streamed); vis_out: union entries in visits at or above n_vis (0 in a clean record);
// exp_union_b / _t1 / _t2: the body bytes of the union experts summed over the visits, by tier (-1 = no body size table);
// kv_dev / kv_host: the KV rows on the card / on the host; cap / ms_cap / ms_h2d_wait: as T3 (since the last T3 / T6 point).
// fmt: the gate/up format codes (the pack's gu_code_id, ink_manifest.h WFmt: 4 S4_K, 15 SF4, 16 MX8, 100 Q8_ROW, ...) of the experts that
// the step picks, at most kInkH2FmtMax codes (fmt_cut = 1: more codes, the rest not split); picks_fmt[v]: the picks of visit v by
// those codes, in the order of fmt (the layer map joins the expert bytes of each visit by format).
struct T12 {
    const char* src = "-";
    const char* slot_pos = "";
    const char* u_n = "";
    const char* u_card = "";
    const char* u_t1 = "";
    const char* u_t2 = "";
    const char* fmt = "";
    const char* picks_fmt = "";
    int fmt_cut = 0;
    const char* tail = "";   // ink/t13: ,"exp_tiles":[..],"exp_tile_b":N with INK_TRACE_TILES=1, else "" (the H2 record)
    int M = 0, mode = 0, p0 = 0, rows = 0, slot_pos_n = 0, top_k = 0, n_vis = 0, rc = 0, vis_out = 0, kv_dev = 0, kv_host = 0, cap = 0;
    long long step_seq = -1, picks = -1, picks_p0 = -1, picks_p1 = -1, picks_p2 = -1, ub = -1, ub_t1 = -1, ub_t2 = -1;
    double ms_cap = 0.0, ms_h2d = 0.0;
};
inline void t12(const T12& x) {
    rec(12, "\"t12v\":1,\"src\":\"%s\",\"M\":%d,\"mode\":%d,\"p0\":%d,\"step_seq\":%lld,\"rows\":%d,\"slot_pos\":[%s],\"slot_pos_n\":%d,"
            "\"top_k\":%d,\"n_vis\":%d,\"rc\":%d,\"picks\":%lld,\"picks_plane\":[%lld,%lld,%lld],\"vis_out\":%d,"
            "\"exp_union_n\":[%s],\"exp_union_tier\":{\"card\":[%s],\"t1\":[%s],\"t2\":[%s]},"
            "\"exp_union_b\":%lld,\"exp_union_b_t1\":%lld,\"exp_union_b_t2\":%lld,\"kv_dev\":%d,\"kv_host\":%d,\"cap\":%d,\"ms_cap\":%.3f,\"ms_h2d_wait\":%.3f,\"fmt\":[%s],\"picks_fmt\":[%s],\"fmt_cut\":%d%s",
        x.src, x.M, x.mode, x.p0, x.step_seq, x.rows, x.slot_pos, x.slot_pos_n,
        x.top_k, x.n_vis, x.rc, x.picks, x.picks_p0, x.picks_p1, x.picks_p2, x.vis_out,
        x.u_n, x.u_card, x.u_t1, x.u_t2,
        x.ub, x.ub_t1, x.ub_t2, x.kv_dev, x.kv_host, x.cap, x.ms_cap, x.ms_h2d, x.fmt, x.picks_fmt, x.fmt_cut, x.tail);
}

// ==== ink/msf (lever MSF, class A): multisession forest verify with DFlash2 ================================================
// INK_MSF=1: verify K = 2..4 DFlash2 draft trees in one 48-visit step while keeping each session bit-exact to N = 1.
// INK_MSF_K=n: max resident card slots in 2..4 (default 2).
// INK_MSF_FAULT=n: test-only fault seed 0..5 (0 = normal; 1 = drop slot id in forest attn; 2 = scalar tp0;
//                  3 = allow MoE TC on M >= 24; 4 = skip DF2 ring bind; 5 = skip mid-forest rollback restore).
inline bool msf() { static const bool v = env_int("INK_MSF", 0, 1, 0) == 1; return v; }
inline bool msf2_raw() { static const bool v = env_int("INK_MSF2", 0, 1, 0) == 1; return v; }   // ink/msf2: raw env for msf_k() range
inline int msf_k() { static const int v = msf2_raw() ? env_int("INK_MSF_K", 2, 4, 2) : env_int("INK_MSF_K", 2, 2, 2); return v; }   // ink/msf2: K = 2..4 (default 2: 0-off + P>K host-park) when INK_MSF2=1; else parent 2..2
// INK_MSF_STEPLOG=1: the [ink-msf] RUN record of EVERY forest step (mask 0). Unset or 0 = the sample of 1 step in 32 (ink7d, byte for byte).
inline bool msf_steplog() { static const bool v = env_int("INK_MSF_STEPLOG", 0, 1, 0) == 1; return v; }
inline int msf_fault() { static const int v = msf() ? env_int("INK_MSF_FAULT", 0, 5, 0) : 0; return v; }
// ==== ink/msfe2 (lever MSFE2, class A by design; unit msfe2, wf28) ============================================================
// INK_MSFE2=1 (needs INK_MSF=1 and INK_DF2=1): InkE2::activate accepts 2 <= max_slots <= INK_MSF_K, so the DF2 + MSF room loop
// demotes cold expert slabs to tier 1 and E2 keeps the KV of all slots on the card; the backend checks the room after the demotes
// and refuses the init cleanly (no CUDA out of memory) when the room is short. Unset or 0: the parent path.
inline bool msfe2() { static const bool v = msf() && df2() && env_int("INK_MSFE2", 0, 1, 0) == 1; return v; }
inline bool msfe2_slots(int n) { return msfe2() && n >= 2 && n <= msf_k(); }   // ink/msfe2: the slot counts E2 accepts
// ==== one/portms-ms3 (lever MS3 = the parent-policy FORM of 'E2 on K card slots'; the forest form is MSFE2) ====================
// INK_MS3=1 (needs INK_E2; not with INK_MSF): E2 accepts P > 1 card slots with plain batched rows (STRATA_ONE_SCHED=parent), and a slot
// reset keeps the E2 state while another slot is live (the MSF other_live rule). Unset or 0: the parent.
inline bool ms3() { static const bool v = !msf() && env_int("INK_MS3", 0, 1, 0) == 1; return v; }
inline void ms3_rec(int slots, int e2_want) {   // one/portms-ms3: the RUN record, one a process
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::fprintf(stderr, "[ink-ms3] {\"v\":2,\"seq\":0,\"tp\":\"RUN\",\"slots\":%d,\"e2_want\":%d}\n", slots, e2_want);
}
inline void msfe2_rec(const char* tp, const char* why, int slots, int e2_state, size_t free_b, size_t need_b, long long floor_b,
                      int demoted, long long demoted_b) {   // ink/msfe2: the [ink-msfe2] record, one a process
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::fprintf(stderr, "[ink-msfe2] {\"v\":1,\"seq\":0,\"tp\":\"%s\",\"why\":\"%s\",\"slots\":%d,\"e2_state\":%d,\"free_mib\":%lld,"
                         "\"need_mib\":%lld,\"floor_mib\":%lld,\"demoted\":%d,\"demoted_mib\":%lld}\n",
                 tp, why, slots, e2_state, (long long)(free_b >> 20), (long long)((need_b + 1048575) >> 20), floor_b >> 20,
                 demoted, demoted_b >> 20);
}
// ==== ink/msf2 (lever MSF2 v2, class B default / strict class A with INK_MSF2_KV=0 INK_MSF2_MAXM=8): Compact Batched Forest v2 ==
// Fixes ink-b102msf2-1: default chunk=512 (pinned 512 when KV=0), pf_gqa3=0 default (matches v13 n1/m-n2 BF16 TC; =1 skips :3050+:4208),
// strict head1=0 when KV=0, fast 2-CTA/SM RWW=2 DF2GV tiling + 1-pass unembed, per-key graph OOM fallback, K=2 default + P>K park.
inline bool msf2() { static const bool v = msfe2() && msf2_raw(); return v; }
inline bool msf2_kv() { static const bool v = msf2() && env_int("INK_MSF2_KV", 0, 1, 1) == 1; return v; }
inline int msf2_chunk() { static const int c = static_cast<int>(ink_one_rows::rowi("pair.msf2.chunk")); static const int v = msf2() ? (msf2_kv() ? env_int("INK_MSF2_CHUNK", 64, 512, c) : c) : c; return v; }
inline bool msf2_pf_gqa3() { static const bool v = msf2() && env_int("INK_MSF2_PF_GQA3", 0, 1, 0) == 1; return v; }
inline int msf2_maxm() { static const int v = msf2() ? env_int("INK_MSF2_MAXM", 4, 16, static_cast<int>(ink_one_rows::rowi("pair.msf2.max_m"))) : static_cast<int>(ink_one_rows::rowi("pair.msf2.max_m")); return v; }
inline bool msf2_batch_draft() { static const bool v = msf2() && env_int("INK_MSF2_BATCH_DRAFT", 0, 1, 1) == 1; return v; }
inline bool msf2_head1() { static const bool v = msf2() && env_int("INK_MSF2_HEAD1", 0, 1, msf2_kv() ? 1 : 0) == 1; return v; }
// ==== ink/swapmod (lever SWAPMOD, class A; wf29-swap/HOTSWAP-MODEL.md): live quant swap (one loop swaps through core SWAP_MODEL). ====
inline bool swap_model() { return true; }
inline std::atomic<long long>& swap_model_seq() { static std::atomic<long long> c{0}; return c; }
inline std::string swap_model_json_esc(const char* s) {
    std::string out;
    if (!s) return out;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        if (*p == '"' || *p == '\\') { out.push_back('\\'); out.push_back(static_cast<char>(*p)); }
        else if (*p < 0x20u) { out.push_back(' '); }
        else { out.push_back(static_cast<char>(*p)); }
    }
    return out;
}
inline void swap_model_rec(const char* tp, const char* file, const char* sha, const char* file_id, const char* src_kind,
                           double swap_ms, double drain_ms, double sha_ms, double free_ms, double open_ms,
                           double load_ms, double alloc_ms, unsigned long long file_bytes,
                           double vf_before_mib, double vf_mid_mib, double vf_after_mib,
                           double rss_before_mib, double rss_mid_mib, double rss_after_mib,
                           long long exp_card, long long exp_host, int eff_max_ctx, int drafter, int ok, const char* why) {
    const std::string ef = swap_model_json_esc(file);
    const std::string ew = swap_model_json_esc(why);
    std::string line;
    b1_cat(line, "[ink-swap] {\"v\":1,\"seq\":%lld,\"tp\":\"%s\",\"kind\":\"model\",\"t_ms\":%.3f,\"req\":%lld,"
           "\"file\":\"%s\",\"sha256\":\"%s\",\"file_id\":\"%s\",\"src_kind\":\"%s\","
           "\"swap_ms\":%.3f,\"drain_ms\":%.3f,\"sha_ms\":%.3f,\"free_ms\":%.3f,\"open_ms\":%.3f,"
           "\"load_ms\":%.3f,\"alloc_ms\":%.3f,\"file_bytes\":%llu,"
           "\"vram_free_before_mib\":%.1f,\"vram_free_mid_mib\":%.1f,\"vram_free_after_mib\":%.1f,"
           "\"rss_before_mib\":%.1f,\"rss_mid_mib\":%.1f,\"rss_after_mib\":%.1f,"
           "\"exp_card\":%lld,\"exp_host\":%lld,\"eff_max_ctx\":%d,\"drafter\":%d,\"ok\":%d,\"why\":\"%s\"}\n",
           swap_model_seq().fetch_add(1), tp ? tp : "", now_ms(), req_counter().load(),
           ef.c_str(), sha ? sha : "", file_id ? file_id : "", src_kind ? src_kind : "",
           swap_ms, drain_ms, sha_ms, free_ms, open_ms, load_ms, alloc_ms, file_bytes,
           vf_before_mib, vf_mid_mib, vf_after_mib, rss_before_mib, rss_mid_mib, rss_after_mib,
           exp_card, exp_host, eff_max_ctx, drafter, ok, ew.c_str());
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ---- ink/adl3 v2 (batch152, v16): per-slot adaptive loop driven by DFlash2 acceptance + tree confidence; lf context gate ----
// Every slot argument of the adl3_* calls is the LOGICAL slot (rq.slot of ink_serve.h), never a card slot (C2-2).
// v2: INK_ADL3_LF_MIN_CTX=N > 0: a new session runs at L = lo only when its first read (prompt_len) >= N; else L = hi (PFX kept).
inline double adl3_env_dbl(const char* k, double lo, double hi, double def) {
    if (!adl3()) return def;
    const char* s = std::getenv(k);
    if (s == nullptr || *s == '\0') return def;
    char* e = nullptr;
    const double d = std::strtod(s, &e);
    return (e != s && *e == '\0' && d >= lo && d <= hi) ? d : def;
}
inline int adl3_policy() {   // 0 = hi_first (3-loop standard default), 1 = lo_first (2-loop probe)
    static const int v = [] {
        const char* s = adl3() ? std::getenv("INK_ADL3_POLICY") : nullptr;
        return (s != nullptr && std::string(s) == "lo_first") ? 1 : 0;
    }();
    return v;
}
inline int adl3_lo_env() { static const int v = adl3() ? env_int("INK_ADL3_LO", 1, 64, 0) : 0; return v; }
inline double adl3_emit_lo() { static const double v = adl3_env_dbl("INK_ADL3_EMIT_LO", 1.0, 8.0, ink_one_rows::row("pair.adl3.emit_lo")); return v; }
inline double adl3_emit_hi() { static const double v = adl3_env_dbl("INK_ADL3_EMIT_HI", 1.0, 8.0, ink_one_rows::row("pair.adl3.emit_hi")); return v; }
inline double adl3_conf_lo() { static const double v = adl3_env_dbl("INK_ADL3_CONF_LO", 1.0, 8.0, ink_one_rows::row("pair.adl3.conf_lo")); return v; }
inline int adl3_min_steps() { static const int v = adl3() ? env_int("INK_ADL3_MIN_STEPS", 1, 10000, static_cast<int>(ink_one_rows::rowi("pair.adl3.min_steps"))) : static_cast<int>(ink_one_rows::rowi("pair.adl3.min_steps")); return v; }
inline int adl3_now() { static const int v = adl3() ? env_int("INK_ADL3_NOW", 0, 1 << 30, 0) : 0; return v; }
inline int adl3_lf_min_ctx() { static const int v = adl3() ? env_int("INK_ADL3_LF_MIN_CTX", 0, 1 << 30, 0) : 0; return v; }   // v2: 0 = off
inline const char* adl3_pname() { return adl3_lf_min_ctx() > 0 ? "lf_ctx" : (adl3_policy() == 1 ? "lo_first" : "hi_first"); }
inline int adl3_test() {   // 0 none, 1 always_lo, 2 always_hi
    static const int v = [] {
        const char* s = adl3() ? std::getenv("INK_ADL3_TEST") : nullptr;
        if (s == nullptr) return 0;
        const std::string t(s);
        return (t == "always_lo") ? 1 : (t == "always_hi") ? 2 : 0;
    }();
    return v;
}
struct Adl3State {
    static constexpr int kMaxSlots = 64;
    bool on = false;
    int lo = 2, hi = 3;
    int slot_L[kMaxSlots]{};
    int slot_kv[kMaxSlots]{};
    int slot_steps[kMaxSlots]{};
    int slot_reuse[kMaxSlots]{};
    bool slot_loop[kMaxSlots]{};
    double slot_emit_ema[kMaxSlots]{};
    double slot_conf_ema[kMaxSlots]{};
    int slot_lf[kMaxSlots]{};    // v2: 1 = the lf gate chose L = lo for the session of this slot
    int slot_ctx[kMaxSlots]{};   // v2: the first read (prompt_len) of the session of this slot
    int lf_fires = 0, lf_below = 0;
    double proc_emit_ema = 0.0;
    double proc_conf_ema = 0.0;
    int proc_steps = 0;
    bool pending_hi = false;
    int reqs = 0, reqs_lo = 0, reqs_hi = 0, esc = 0, drops = 0, rereads = 0;
    void (*set_passes)(void*, int) = nullptr;
    void* ctx = nullptr;
};
inline Adl3State& adl3_state() { static Adl3State s; return s; }
inline int adl3_hi() { return adl3_state().hi; }
inline int adl3_slot_L(int slot) {
    const Adl3State& s = adl3_state();
    if (!s.on || slot < 0 || slot >= Adl3State::kMaxSlots) return s.hi;
    return s.slot_L[slot] > 0 ? s.slot_L[slot] : s.hi;
}
inline void adl3_disable(const char* why) {
    Adl3State& s = adl3_state();
    if (s.on && s.set_passes != nullptr) s.set_passes(s.ctx, s.hi);
    s.on = false;
    std::fprintf(stderr, "[ink-adl3] {\"tp\":\"OFF\",\"why\":\"%s\"}\n", why);
}
inline void adl3_init(int num_passes, void (*fn)(void*, int), void* ctx) {
    Adl3State& s = adl3_state();
    if (!adl3()) return;
    if (num_passes < 2) { adl3_disable("the model has one pass"); return; }
    s.hi = num_passes;
    s.lo = (adl3_lo_env() >= 1 && adl3_lo_env() < num_passes) ? adl3_lo_env() : num_passes - 1;
    const int init_L = (adl3_test() == 1) ? s.lo : ((adl3_test() == 2) ? s.hi :
                       (adl3_lf_min_ctx() > 0 ? s.hi : (adl3_policy() == 1 ? s.lo : s.hi)));   // v2: the lf gate starts at hi
    for (int i = 0; i < Adl3State::kMaxSlots; ++i) {
        s.slot_L[i] = init_L; s.slot_kv[i] = 0; s.slot_steps[i] = 0; s.slot_reuse[i] = 0;
        s.slot_loop[i] = false; s.slot_emit_ema[i] = 0.0; s.slot_conf_ema[i] = 0.0; s.slot_lf[i] = 0; s.slot_ctx[i] = 0;
    }
    s.set_passes = fn; s.ctx = ctx; s.on = true;
    const char* tstr = adl3_test() == 1 ? "always_lo" : (adl3_test() == 2 ? "always_hi" : "none");
    std::fprintf(stderr, "[ink-adl3] {\"tp\":\"INIT\",\"v\":2,\"policy\":\"%s\",\"lo\":%d,\"hi\":%d,\"emit_lo\":%.2f,"
                 "\"emit_hi\":%.2f,\"conf_lo\":%.2f,\"min_steps\":%d,\"now\":%d,\"test\":\"%s\",\"lf_min_ctx\":%d}\n",
                 adl3_pname(), s.lo, s.hi, adl3_emit_lo(), adl3_emit_hi(),
                 adl3_conf_lo(), adl3_min_steps(), adl3_now(), tstr, adl3_lf_min_ctx());
}
inline void adl3_bind_slot(int slot) {
    Adl3State& s = adl3_state();
    if (!s.on || s.set_passes == nullptr) return;
    const int L = (slot >= 0 && slot < Adl3State::kMaxSlots && s.slot_L[slot] > 0) ? s.slot_L[slot] : s.hi;
    s.set_passes(s.ctx, L);
}
inline int adl3_begin(int slot, int reuse, int ctx) {   // v2: ctx = rq.prompt_len (the first read when reuse == 0)
    Adl3State& s = adl3_state();
    if (!s.on || slot < 0 || slot >= Adl3State::kMaxSlots) return reuse;
    int L = s.slot_L[slot] > 0 ? s.slot_L[slot] : s.hi;
    if (reuse == 0) {
        s.slot_lf[slot] = 0; s.slot_ctx[slot] = ctx;
        if (adl3_lf_min_ctx() > 0) {   // v2 lf gate (hf off): lo only for a long first read; a short read keeps L = hi and PFX
            const bool lf = !s.pending_hi && ctx >= adl3_lf_min_ctx();
            L = lf ? s.lo : s.hi;
            if (lf) { ++s.lf_fires; s.slot_lf[slot] = 1; } else ++s.lf_below;
            s.pending_hi = false;
        } else if (adl3_policy() == 0) {   // hi_first: 3-loop standard; drop to lo only on warm easy signal
            const bool easy = !s.pending_hi && s.proc_steps >= adl3_min_steps() &&
                              s.proc_emit_ema >= adl3_emit_lo() && s.proc_conf_ema >= adl3_conf_lo();
            L = easy ? s.lo : s.hi;
            if (easy) ++s.drops;
            s.pending_hi = false;
        } else {   // lo_first: start at lo unless prior session escalated
            L = s.pending_hi ? s.hi : s.lo;
            s.pending_hi = false;
        }
    } else if (s.pending_hi && reuse <= adl3_now() && L < s.hi) {
        L = s.hi;
        s.pending_hi = false;
    }
    if (adl3_test() == 1) L = s.lo;
    if (adl3_test() == 2) L = s.hi;
    int out = reuse;
    if (reuse > 0 && s.slot_kv[slot] != 0 && s.slot_kv[slot] != L) { out = 0; ++s.rereads; }
    s.slot_L[slot] = L;
    s.slot_kv[slot] = L;
    s.slot_reuse[slot] = out;
    s.slot_steps[slot] = 0;
    s.slot_loop[slot] = false;
    s.slot_emit_ema[slot] = 0.0;
    s.slot_conf_ema[slot] = 0.0;
    ++s.reqs;
    if (L < s.hi) ++s.reqs_lo; else ++s.reqs_hi;
    adl3_bind_slot(slot);
    return out;
}
inline void adl3_note_step(int slot, int n_emit, double exp_emit) {
    Adl3State& s = adl3_state();
    if (!s.on || slot < 0 || slot >= Adl3State::kMaxSlots || n_emit <= 0) return;
    constexpr double kAlpha = 0.25;
    const double em = (double)n_emit;
    const double cf = (exp_emit > 0.0) ? exp_emit : em;
    if (s.slot_steps[slot] == 0) { s.slot_emit_ema[slot] = em; s.slot_conf_ema[slot] = cf; }
    else { s.slot_emit_ema[slot] = (1.0 - kAlpha) * s.slot_emit_ema[slot] + kAlpha * em;
           s.slot_conf_ema[slot] = (1.0 - kAlpha) * s.slot_conf_ema[slot] + kAlpha * cf; }
    ++s.slot_steps[slot];
    if (s.proc_steps == 0) { s.proc_emit_ema = em; s.proc_conf_ema = cf; }
    else { s.proc_emit_ema = (1.0 - kAlpha) * s.proc_emit_ema + kAlpha * em;
           s.proc_conf_ema = (1.0 - kAlpha) * s.proc_conf_ema + kAlpha * cf; }
    ++s.proc_steps;
}
inline void adl3_note_loop(int slot) {
    Adl3State& s = adl3_state();
    if (s.on && slot >= 0 && slot < Adl3State::kMaxSlots) s.slot_loop[slot] = true;
}
inline void adl3_req_end(int slot, const char* reason, int generated) {
    Adl3State& s = adl3_state();
    if (!s.on || slot < 0 || slot >= Adl3State::kMaxSlots) return;
    (void)generated;
    const std::string r = (reason != nullptr) ? reason : "";
    const int L = s.slot_L[slot] > 0 ? s.slot_L[slot] : s.hi;
    const bool acc_bad = (L < s.hi) && (s.slot_steps[slot] >= 8) && (s.slot_emit_ema[slot] < adl3_emit_hi());
    const bool bad = (L < s.hi) && (s.slot_loop[slot] || r == "nonfinite" || acc_bad);
    if (bad && adl3_test() == 0) {
        s.pending_hi = true;
        s.proc_emit_ema = 0.0; s.proc_conf_ema = 0.0; s.proc_steps = 0;
        ++s.esc;
    }
    std::fprintf(stderr, "[ink-adl3] {\"tp\":\"RUN\",\"req\":%d,\"slot\":%d,\"L\":%d,\"policy\":\"%s\",\"reason\":\"%s\","
                 "\"reuse\":%d,\"rereads\":%d,\"steps\":%d,\"emit_ema\":%.3f,\"conf_ema\":%.3f,"
                 "\"proc_emit\":%.3f,\"proc_conf\":%.3f,\"loop\":%d,\"acc_bad\":%d,\"bad\":%d,"
                 "\"esc\":%d,\"drops\":%d,\"reqs_lo\":%d,\"reqs_hi\":%d,\"pending_hi\":%d,\"lo\":%d,\"hi\":%d,"
                 "\"lf\":%d,\"ctx0\":%d,\"lf_min_ctx\":%d,\"lf_fires\":%d,\"lf_below\":%d}\n",
                 s.reqs, slot, L, adl3_pname(), r.c_str(), s.slot_reuse[slot],
                 s.rereads, s.slot_steps[slot], s.slot_emit_ema[slot], s.slot_conf_ema[slot],
                 s.proc_emit_ema, s.proc_conf_ema, s.slot_loop[slot] ? 1 : 0, acc_bad ? 1 : 0, bad ? 1 : 0,
                 s.esc, s.drops, s.reqs_lo, s.reqs_hi, s.pending_hi ? 1 : 0, s.lo, s.hi,
                 s.slot_lf[slot], s.slot_ctx[slot], adl3_lf_min_ctx(), s.lf_fires, s.lf_below);
    s.slot_loop[slot] = false;
}
inline void msf2_rec(int slots, int park_n, int kv_fp8, int chunk, int pf_gqa3, int maxm, int batch_d, int head1, int pfx_ok) {   // ink/msf2: one RUN record
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-msf2] {\"v\":2,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"slots\":%d,\"park_n\":%d,\"kv_fp8\":%d,"
                 "\"chunk\":%d,\"pf_gqa3\":%d,\"maxm\":%d,\"batch_draft\":%d,\"head1\":%d,\"pfx_multi\":%d}\n",
           now_ms(), slots, park_n, kv_fp8, chunk, pf_gqa3, maxm, batch_d, head1, pfx_ok);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// ==== ink/msf2-e2zero (lever MSF2_E2ZERO, class B at N>=2 / dormant at N=1): 0-off E2 resident experts ====================
inline bool msf2_e2zero() { static const bool v = msf2() && env_int("INK_MSF2_E2ZERO", 0, 1, 0) == 1; return v; }
inline void msf2_e2zero_rec(int slots, int park_n, int chunk, int card_part, int promoted, long long off_after, long long free_mib) {
    static std::atomic<bool> seen{false};
    if (seen.exchange(true)) return;
    std::string line;
    b1_cat(line, "[ink-msf2-e2zero] {\"v\":1,\"seq\":0,\"tp\":\"RUN\",\"t_ms\":%.3f,\"slots\":%d,\"park_n\":%d,"
                 "\"chunk\":%d,\"card_part\":%d,\"promoted\":%d,\"off_after\":%lld,\"free_mib\":%lld}\n",
           now_ms(), slots, park_n, chunk, card_part, promoted, off_after, free_mib);
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void msf_rec(const char* tp, int k, int m, int emit_sum, double ms_draft, double ms_ver, double ms_com) {
    static std::atomic<long long> seq{0};
    std::string line;
    b1_cat(line, "[ink-msf] {\"v\":1,\"seq\":%lld,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,"
                 "\"K\":%d,\"M\":%d,\"emit\":%d,\"ms_draft\":%.3f,\"ms_ver\":%.3f,\"ms_com\":%.3f}\n",
           seq.fetch_add(1), tp, now_ms(), req_counter().load(), k, m, emit_sum, ms_draft, ms_ver, ms_com);
    std::fwrite(line.data(), 1, line.size(), stderr);
}

}  // namespace ink_trace

// ==== ink/RTSNK fork (desk 2026-11-23: the route/reduce path and the small F32 GEMVs; RTSNK-DESIGN.md) ============================
// This section owns the RTSNK switch. It is read one time. Unset or 0 = the path of the forks below, byte for byte.
//   INK_RTSNK=1  RT: at M = 1 the top-8 pick, the M = 1 bin tables and the S_K input quantize in one launch
//                (k_ink_rt_snk_route_m1; the router GEMV keeps its launch). Contains the fusion of INK_RT: with both set,
//                the RTSNK launch runs. Class A.
//                SNK: the small F32 GEMVs of a visit (the attention sinks; on a global layer the dynamic K/V tap rows) in one
//                launch (k_ink_snk_f32_m1), FP32 kept. Class A.
//                M = 1 only; single-GPU resident MoE only. The batched (N > 1), hybrid and Dual-GPU EP paths keep the shipped
//                kernels, byte for byte.
// Records: one line on stderr, "[ink-rtsnk] " and one JSON object: v, seq (rtsnk record number from 0), tp (SW, RUN), t_ms,
// req.
//   SW   one at init when the switch is set: snk, graph, ls.
//   RUN  one a kind at the first launch of that kind (also when the launch goes into a CUDA graph): k = "rt" or "snk".
namespace ink_trace {

inline bool rt_snk() { static const bool v = env_int("INK_RTSNK", 0, 1, 0) == 1; return v; }
inline bool rtsnk_any() { return rt_snk(); }

inline std::atomic<long long>& rtsnk_seq() { static std::atomic<long long> c{0}; return c; }
inline void rtsnk_rec(const char* tp, const std::string& body) {
    std::string line;
    b1_cat(line, "[ink-rtsnk] {\"v\":1,\"seq\":%lld,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,", rtsnk_seq().fetch_add(1), tp,
           now_ms(), req_counter().load());
    line += body;
    line += "}\n";
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void rtsnk_sw_rec(int graph, int ls) {
    std::string s;
    b1_cat(s, "\"snk\":%d,\"graph\":%d,\"ls\":%d", rt_snk() ? 1 : 0, graph, ls);
    rtsnk_rec("SW", s);
}
// RUN: kind 1 = rt, 2 = snk. One record a kind a process.
inline void rtsnk_ran(int kind) {
    static std::atomic<int> seen{0};
    if (kind < 1 || kind > 2) return;
    const int bit = 1 << kind;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    static const char* const kName[3] = {"-", "rt", "snk"};
    std::string s;
    b1_cat(s, "\"k\":\"%s\"", kName[kind]);
    rtsnk_rec("RUN", s);
}

}  // namespace ink_trace

// ==== ink/ATTMMA fork (lever ATT-MMA, class B; ATTMMA-DESIGN.md) =============================================================
// This section owns the ATTMMA switch. It is read one time. Unset or 0 = the path of ink/b2, byte for byte.
//   INK_ATTMMA=1  the split-K decode attention of an FP16 cache (no tree keys) as k_ink_attmma_splitk: the Maya
//                 attn_decode_mma form (mma.sync Q K^T and P V, FP16 fragments, log2 online softmax, 16-key steps a
//                 warp); the part_m / part_l / part_o layout, the sink fold and k_ink_flash_gqa_merge are the shipped
//                 ones. Class B.
// Records: one line on stderr, "[ink-attmma] " and one JSON object: v, seq (the record number from 0), tp (SW, RUN),
// t_ms, req. One SW and one RUN a process, at the first MMA launch (also when the launch goes into a CUDA graph):
//   SW   attmma, kv (the KV format of that visit), M, n_sp.
//   RUN  k = "attmma".
namespace ink_trace {

inline bool attmma() { static const bool v = env_int("INK_ATTMMA", 0, 1, 0) == 1; return v; }

inline std::atomic<long long>& attmma_seq() { static std::atomic<long long> c{0}; return c; }
inline void attmma_rec(const char* tp, const std::string& body) {
    std::string line;
    b1_cat(line, "[ink-attmma] {\"v\":1,\"seq\":%lld,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,", attmma_seq().fetch_add(1), tp,
           now_ms(), req_counter().load());
    line += body;
    line += "}\n";
    std::fwrite(line.data(), 1, line.size(), stderr);
}
// One SW and one RUN record a process, at the first launch of the MMA path (kind 1).
inline void attmma_ran(int kv, int M, int n_sp) {
    static std::atomic<int> seen{0};
    if (seen.fetch_or(1) != 0) return;
    std::string s;
    b1_cat(s, "\"attmma\":1,\"kv\":%d,\"M\":%d,\"n_sp\":%d", kv, M, n_sp);
    attmma_rec("SW", s);
    std::string r;
    b1_cat(r, "\"k\":\"attmma\"");
    attmma_rec("RUN", r);
}

}  // namespace ink_trace

// ==== ink/rm fork (lever RM: the norm / mix / message launch fusion; RM-DESIGN.md) =================================================
// This section owns the rm switch. It is read one time. Unset or 0 = the path of ink/b2, byte for byte.
//   INK_RM=1   RM: the MLP chain of run_loop_control_norm's smallM path (k_ink_ctrl_down_smallM + k_ink_ctrl_apply_smallM +
//              k_ink_rms_norm) as k_ink_rm_ctrl_smallM, and the visit's attention chain (k_ink_ctrl_3x_down_smallM +
//              k_ink_ctrl_3x_apply_smallM + k_ink_rms_norm_3x) as k_ink_rm_ctrl_3x_smallM: one launch per row, the rank dots in
//              packs of 8 with one barrier a pack, the same statements, thread maps and reduction trees. Class A. M <= 16.
// Records: one line on stderr, "[ink-rm] " and one JSON object: v, seq (rm record number from 0), tp (SW, RUN), t_ms, req.
//   SW   one at init when INK_RM is set: rm, graph, ls.
//   RUN  one a kind at the first launch of that kind (also when the launch goes into a CUDA graph): k = "ctl" (the MLP chain)
//        or "attn3x" (the attention chain).
namespace ink_trace {

inline bool rm_ctl() { static const bool v = env_int("INK_RM", 0, 1, 0) == 1; return v; }

inline std::atomic<long long>& rm_seq() { static std::atomic<long long> c{0}; return c; }
inline void rm_rec(const char* tp, const std::string& body) {
    std::string line;
    b1_cat(line, "[ink-rm] {\"v\":1,\"seq\":%lld,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,", rm_seq().fetch_add(1), tp, now_ms(),
           req_counter().load());
    line += body;
    line += "}\n";
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void rm_sw_rec(int graph, int ls) {
    std::string s;
    b1_cat(s, "\"rm\":%d,\"graph\":%d,\"ls\":%d", rm_ctl() ? 1 : 0, graph, ls);
    rm_rec("SW", s);
}
// RUN: kind 1 = ctl (the MLP chain), 2 = attn3x (the attention chain). One record a kind a process.
inline void rm_ran(int kind) {
    static std::atomic<int> seen{0};
    if (kind < 1 || kind > 2) return;
    const int bit = 1 << kind;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    static const char* const kName[3] = {"-", "ctl", "attn3x"};
    std::string s;
    b1_cat(s, "\"k\":\"%s\"", kName[kind]);
    rm_rec("RUN", s);
}

}  // namespace ink_trace

// ==== ink/hdq fork (lever HDQ: the dense GEMVs with more loads in flight; HDQ-DESIGN.md) ============================================
// This section owns the hdq switches. Each switch is read one time. Unset or 0 = the path of ink/b2, byte for byte.
//   INK_HDQ=1  HDQ: the dense GEMVs k_ink_gemv_multi_bf16 (every M form) and k_ink_gemv_multi_q8row_m1 (M = 1) as
//              k_ink_hdq_gemv_bf16 and k_ink_hdq_gemv_q8row_m1: 16 output rows a CTA (the shipped 8) and the W words of the
//              next PIPE - 1 k steps in flight (the shipped loop has one), the same per-row values and the same FP32/integer
//              sum order, so each output word is the word of the shipped kernel. Class A.
// Records: one line on stderr, "[ink-hdq] " and one JSON object: v, seq (hdq record number from 0), tp (SW, RUN), t_ms, req.
//   SW   one at init when the switch is set: hdq, graph, ls.
//   RUN  one a kind at the first launch of that kind (also when the launch goes into a CUDA graph): k = "bf16" or "q8row".
namespace ink_trace {

inline bool hdq() { static const bool v = env_int("INK_HDQ", 0, 1, 0) == 1; return v; }
inline bool hdq_any() { return hdq(); }

inline std::atomic<long long>& hdq_seq() { static std::atomic<long long> c{0}; return c; }
inline void hdq_rec(const char* tp, const std::string& body) {
    std::string line;
    b1_cat(line, "[ink-hdq] {\"v\":1,\"seq\":%lld,\"tp\":\"%s\",\"t_ms\":%.3f,\"req\":%lld,", hdq_seq().fetch_add(1), tp, now_ms(),
           req_counter().load());
    line += body;
    line += "}\n";
    std::fwrite(line.data(), 1, line.size(), stderr);
}
inline void hdq_sw_rec(int graph, int ls) {
    std::string s;
    b1_cat(s, "\"hdq\":%d,\"graph\":%d,\"ls\":%d", hdq() ? 1 : 0, graph, ls);
    hdq_rec("SW", s);
}
// RUN: kind 1 = bf16, 2 = q8row. One record a kind a process.
inline void hdq_ran(int kind) {
    static std::atomic<int> seen{0};
    if (kind < 1 || kind > 2) return;
    const int bit = 1 << kind;
    if ((seen.fetch_or(bit) & bit) != 0) return;
    static const char* const kName[3] = {"-", "bf16", "q8row"};
    std::string s;
    b1_cat(s, "\"k\":\"%s\"", kName[kind]);
    hdq_rec("RUN", s);
}

// ---- E2 switches, pin ledger, kvc1/d2pf/arena/test/T9 (migrated cleanly from ink_e2.h) ----
inline bool kvoc() { static const bool v = [] { const int o = strata_kv_first(strata_one_env("STRATA_ONE_KV_FIRST"), stderr); return o >= 0 ? o == 2 : env_int("INK_KVOC", 0, 1, 0) == 1; }(); return v; }
inline bool e2_on() { static const bool v = (env_int("INK_E2", 0, 1, 0) == 1) || kvoc(); return v; }
inline bool promo_off() { static const bool v = env_int("INK_PROMO", 0, 1, 1) == 0; return v; }
inline bool tm1() { static const bool v = e2_on() && msfe2() && env_int("INK_TM1", 0, 1, 0) == 1; return v; }
inline int tm1_hold(const one_plan::PlanIn& in, int keep) {
    if (keep <= 0) return in.kv_base;
    const long long al = in.align_tokens > 0 ? in.align_tokens : 1;
    const long long need = static_cast<long long>(keep) + in.reserve_tokens + in.grow_quantum;
    const long long hold = std::min<long long>(in.max_ctx, (need + al - 1) / al * al);
    return std::max(in.kv_base, static_cast<int>(hold));
}
inline bool auto_on() { static const bool v = e2_on() && env_int("INK_E2AUTO", 0, 1, 0) == 1; return v; }
inline bool pin_wanted() { static const bool v = env_int("INK_E2_PIN", 0, 1, kvoc() ? 1 : 0) == 1; return v; }
inline bool arena_on() {
    static const bool v = e2_on() && [] {
        const char* s = strata_one_env("STRATA_ONE_PLACE_ARENA");
        if (s == nullptr || *s == '\0') return env_int("INK_E2_ARENA", 0, 1, 0) == 1;
        if (std::strcmp(s, "1") == 0) return true;
        if (std::strcmp(s, "0") != 0) std::fprintf(stderr, "[one-place] FAULT STRATA_ONE_PLACE_ARENA=%s is not 0 or 1: off\n", s);
        return false;
    }();
    return v;
}
inline int short_mode() { static const int v = env_int("INK_E2_SHORT", 0, 2, 1); return v; }
inline int thp_cap() { static const int v = env_int("INK_E2_THP_CAP", 0, 65536, 0); return v; }
constexpr int kArenaNone = 0, kArenaPageable = 1, kArenaHugetlb = 2, kArenaThp = 3, kArenaMixed = 4;
inline void e2arena_run(const char* mode, int ctx, int slots, int host_n, int host_max_n, size_t need_2mb, size_t got_2mb,
                        size_t col_2mb, int col_rc, size_t need2_2mb, size_t got2_2mb, int kind, int cap) {
    std::fprintf(stderr, "[ink-e2arena] {\"v\":2,\"seq\":0,\"tp\":\"RUN\",\"mode\":\"%s\",\"ctx\":%d,\"slots\":%d,\"host_n\":%d,"
                 "\"host_max\":%d,\"need_2mb\":%zu,\"got_2mb\":%zu,\"collapsed_2mb\":%zu,\"collapse_rc\":%d,\"need2_2mb\":%zu,"
                 "\"got2_2mb\":%zu,\"kind\":%d,\"cap\":%d,\"short_mode\":%d}\n",
                 mode, ctx, slots, host_n, host_max_n, need_2mb, got_2mb, col_2mb, col_rc, need2_2mb, got2_2mb, kind, cap, short_mode());
}
inline bool host_tier() { static const bool v = one_host_tier_ink(env_int("INK_HOST_TIER", 0, 1, 0) == 1 ? 1 : 0) == 1; return v; }
inline int t1stage() { static const int v = e2_on() ? env_int("INK_T1STAGE", 0, 512, 0) : 0; return v; }
inline bool d2pf_on() { static const bool v = e2_on() && env_int("INK_D2PF", 0, 1, 0) == 1; return v; }
inline int d2pf_mb() { static const int v = env_int("INK_D2PF_MB", 16, 512, static_cast<int>(ink_one_rows::rowi("pair.d2pf.pool_mib"))); return v; }
inline int d2pf_step() { static const int v = env_int("INK_D2PF_STEP", 1, 32, static_cast<int>(ink_one_rows::rowi("pair.d2pf.max_step"))); return v; }
inline int d2pf_keys() { static const int v = d2pf_on() ? env_int("INK_D2PF_KEYS", 0, 2, 0) : 0; return v; }
inline bool d2pf_check() { static const bool v = d2pf_on() && env_int("INK_D2PF_CHECK", 0, 1, 0) == 1; return v; }
#if defined(INK_TEST_BUILD)
inline int d2pf_seed() { static const int v = d2pf_on() ? env_int("INK_D2PF_SEED", 0, 3, 0) : 0; return v; }
#else
inline int d2pf_seed() { return 0; }
#endif
inline bool kv_set() { static const bool v = strata_kv_is_set(strata_kv_fmt(strata_one_env("STRATA_ONE_KV_FMT"), stderr)) != 0; return v; }
inline one_kv_out kv_decide(int slots, long long vram_bytes, const strata_kv_layer* layers, int n_layers, long long room_bytes, int type_now, int quiet) {
    one_kv_in in;
    one_kv_out out;
    std::memset(&in, 0, sizeof in);
    in.engine = "ink"; in.backend = "cuda";
    in.core_fmt = strata_kv_fmt(strata_one_env("STRATA_ONE_KV_FMT"), stderr);
    in.parent_fmt = env_int("INK_KVC1", 0, 3, 0);
    in.auto_in.has_fp8 = 1; in.auto_in.fp8_by_default = 1; in.auto_in.parallel = slots; in.auto_in.vram_bytes = vram_bytes;
    in.layers = layers; in.n_layers = n_layers; in.room_bytes = room_bytes; in.type_now = type_now; in.quiet = quiet;
    one_kv_decide(&in, &out, stderr);
    return out;
}
inline int kvc1() { static const int v = strata_kv_pick(strata_kv_fmt(strata_one_env("STRATA_ONE_KV_FMT"), stderr), env_int("INK_KVC1", 0, 3, 0)); return v; }
inline int kvc1_min_ctx() { static const int v = static_cast<int>(strata_kv_min_ctx(nullptr, env_int("INK_KVC1_MIN_CTX", 0, 1048576, static_cast<int>(ink_one_rows::rowi("pair.kv_fmt_min_ctx"))), stderr)); return v; }
inline void kvc1_place(int kv_dev, int kv_host) { if (strata_kv_is_set(strata_kv_first(strata_one_env("STRATA_ONE_KV_FIRST"), stderr)) || kv_set()) strata_kv_place(kv_dev, kv_host); }
inline void kvc1_run(int mode, int pos_max, int min_ctx, int hw, int n_quant, int n_glob, size_t per_pos_b, int kv_dev, int kv_host, double conv_ms) {
    std::fprintf(stderr, "[ink-kvc1] {\"v\":3,\"seq\":0,\"tp\":\"RUN\",\"trigger\":\"real_ctx\",\"mode\":%d,\"pos_max\":%d,"
                 "\"min_ctx\":%d,\"hiwater\":%d,\"quant_visits\":%d,\"glob_visits\":%d,\"per_pos_b\":%zu,\"kv_dev\":%d,\"kv_host\":%d,"
                 "\"convert_ms\":%.2f}\n",
                 mode, pos_max, min_ctx, hw, n_quant, n_glob, per_pos_b, kv_dev, kv_host, conv_ms);
}
struct TestMode { int mode = 0; int k = 0; };
inline TestMode e2_test_mode() {
    static const TestMode t = [] {
        TestMode r;
        const char* s = ink_one_rows::str_env("INK_E2_TEST");
        if (s == nullptr) return r;
        if (std::strcmp(s, "kv") == 0) { r.mode = 1; return r; }
        if (std::strncmp(s, "demote:", 7) == 0) {
            char* end = nullptr;
            const long n = std::strtol(s + 7, &end, 10);
            if (end != s + 7 && *end == '\0' && n >= 1 && n <= 4096) { r.mode = 2; r.k = static_cast<int>(n); return r; }
        }
        std::fprintf(stderr, "[ink-e2] INK_E2_TEST=%s is not kv or demote:K (K 1..4096): ignored\n", s);
        return r;
    }();
    return t;
}
constexpr long long kPinCapBytes = 8000000000LL;
inline long long limits_pin_cap_b() {
    static const long long v = [] {
        const char* e = strata_one_env("INK_PIN_CAP_MB");
        if (e == nullptr || *e == '\0') return 0LL;
        char* end = nullptr;
        const long long mb = std::strtoll(e, &end, 10);
        if (end == e || *end != '\0' || mb <= 0) return 0LL;
        return mb < kPinCapBytes / 1000000LL ? mb * 1000000LL : kPinCapBytes;
    }();
    return v;
}
inline std::mutex& pin_mu() { static std::mutex m; return m; }
inline long long pin_ledger() { std::lock_guard<std::mutex> g(pin_mu()); return one_pin_total(); }
inline bool pin_core_arena() { static const bool v = one_huge_mode_parse(strata_one_env("STRATA_ONE_HUGE")) >= 0; return v; }
inline long long pin_cap_bytes() {
    if (!strata_one_params_active() && limits_pin_cap_b() > 0) return limits_pin_cap_b();
    if (!strata_one_params_active()) return kPinCapBytes;
    const char* s = strata_one_params_get("STRATA_ONE_PIN_CAP_BYTES");
    if (s == nullptr || *s == '\0') return kPinCapBytes;
    char* end = nullptr;
    const long long n = std::strtoll(s, &end, 10);
    if (end == s || *end != '\0' || n <= 0) return kPinCapBytes;
    return n;   // ROWGUARD (rank 25): the row owner.pin_cap_gb is the cap of the PC; the code adds no upper limit (U-ADAPT-CORE)
}
// ROWGUARD (round 2, M5): the cap that the arena admit and the arena fit use. With a profile (params active) it is the cap of pin_reserve, so both books use the one row owner.pin_cap_gb.
// With no profile it is the old constant (the old binary keeps its value).
inline long long arena_cap_bytes() { return strata_one_params_active() ? pin_cap_bytes() : kPinCapBytes; }
inline bool pin_reserve(long long bytes) {
    const long long cap = pin_cap_bytes();
    std::lock_guard<std::mutex> g(pin_mu());
    one_huge_st* st = one_huge_state();
    if (cap > 0 && cap < st->cap) st->cap = cap;
    if (pin_core_arena()) return bytes >= 0 && one_pin_total() + bytes <= st->cap;
    return one_pin_reserve("ink_e2", bytes) != 0;
}
inline void pin_release(long long bytes) {
    if (pin_core_arena()) return;
    std::lock_guard<std::mutex> g(pin_mu());
    one_pin_release("ink_e2", bytes);
}
inline bool pin_arena_check(long long bytes) {
    const long long cap = pin_cap_bytes();
    std::lock_guard<std::mutex> g(pin_mu());
    one_huge_st* st = one_huge_state();
    if (cap > 0 && cap < st->cap) st->cap = cap;
    return bytes >= 0 && one_pin_total() + bytes <= st->cap;
}
inline long long drv_map_bytes() {
#ifdef __linux__
    FILE* f = std::fopen("/proc/self/maps", "r");
    if (f == nullptr) return 0;
    long long sum = 0;
    char line[1024];
    while (std::fgets(line, sizeof line, f) != nullptr) {
        unsigned long long a = 0, b = 0;
        if (std::sscanf(line, "%llx-%llx", &a, &b) != 2 || b < a) continue;
        if (std::strstr(line, " /dev/nvidia") != nullptr) sum += static_cast<long long>(b - a);
    }
    std::fclose(f);
    return sum;
#else
    return 0;
#endif
}
inline long long anon_huge_kb(const void* p, size_t len) {
#ifdef __linux__
    FILE* f = std::fopen("/proc/self/smaps", "r");
    if (f == nullptr) return -1;
    const unsigned long long lo = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p));
    const unsigned long long hi = lo + static_cast<unsigned long long>(len);
    long long kb = 0;
    bool in = false;
    char line[1024];
    while (std::fgets(line, sizeof line, f) != nullptr) {
        unsigned long long a = 0, b = 0;
        if (std::sscanf(line, "%llx-%llx ", &a, &b) == 2) { in = (a < hi && b > lo); continue; }
        long long v = 0;
        if (in && std::sscanf(line, "AnonHugePages: %lld kB", &v) == 1) kb += v;
    }
    std::fclose(f);
    return kb;
#else
    (void)p; (void)len;
    return -1;
#endif
}
inline unsigned long long hash_seed() { return 1469598103934665603ULL; }
inline unsigned long long hash_bytes(unsigned long long h, const void* data, size_t n) {
    const unsigned char* q = static_cast<const unsigned char*>(data);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        unsigned long long w = 0;
        std::memcpy(&w, q + i, 8);
        h ^= w;
        h *= 1099511628211ULL;
    }
    for (; i < n; ++i) {
        h ^= q[i];
        h *= 1099511628211ULL;
    }
    return h;
}
struct T9X { double ms_free = -1.0, ms_alloc = -1.0, ms_copy = -1.0; long long exp_b = -1; const char* copy = "-"; };
inline T9X& t9x() { static T9X x; return x; }
inline void t9x_set(double ms_free, double ms_alloc, double ms_copy, long long exp_b, const char* copy) {
    T9X& x = t9x();
    x.ms_free = ms_free; x.ms_alloc = ms_alloc; x.ms_copy = ms_copy; x.exp_b = exp_b; x.copy = copy;
}
inline void t9(const char* ev, int slab, int layer, int tier, int kv_old, int kv_new, double ms, long long bytes, long long n_host,
               int hyb, double vfree_mib, unsigned long long h0, unsigned long long h1, const char* why) {
    const T9X x = t9x();
    t9x() = T9X{};
    rec(9, "\"ev\":\"%s\",\"slab\":%d,\"layer\":%d,\"tier\":%d,\"kv_old\":%d,\"kv_new\":%d,\"ms\":%.3f,\"bytes\":%lld,"
           "\"n_host\":%lld,\"hyb\":%d,\"vfree_mib\":%.1f,\"h0\":\"%016llx\",\"h1\":\"%016llx\",\"why\":\"%s\","
           "\"ms_free\":%.3f,\"ms_alloc\":%.3f,\"ms_copy\":%.3f,\"exp_b\":%lld,\"copy\":\"%s\"",
        ev, slab, layer, tier, kv_old, kv_new, ms, bytes, n_host, hyb, vfree_mib, h0, h1, why,
        x.ms_free, x.ms_alloc, x.ms_copy, x.exp_b, x.copy != nullptr ? x.copy : "-");
}

}  // namespace ink_trace
