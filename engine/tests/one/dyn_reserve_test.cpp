// dyn_reserve_test.cpp - U-B3a-4 (B0-59): the dynamic card reserve reserve = f(N, C, pc, model) and the live re-plan of the slabs. ASD-STE100.
// Build: g++ -std=c++17 -Wall -Wextra -Werror -pthread -I src -I src/inkling2 -I src/one/core -I include -I tests/one/stub dyn_reserve_test.cpp -o t
// Run:   t <scratch dir> <tree> <qwen4.model-facts.txt>
// Case 1  the closed form: the anchor values of DYNRES-DESIGN.md 2.2, then N x C x (I_t1, I_grow, I_swap) against a second computation, then a change of each data row changes the answer.
// Case 2  the order of the rows (user, dynamic, scalar, boot row, none) and the faults of a bad row (a [one-fault] line, rc -1, and exit 2 for a site that calls one_reserve_or).
// Case 3  live: ONE process, no fork; (N, C) changes and ink_e2::e2_reserve_row() follows at once; the resolve gives no table row in the dynamic mode.
// Case 4  the planner: the r1j table of 26 slabs, N = 1 -> 2 -> 1: demote before the step, prune the graphs and promote at the close, queue_depth > 0 holds.
// Case 5  the real data files (ink, ds): the five plan sizes read the v16 values; the user name wins; a missing row is a fault under STRATA_ONE_STRICT=1; the profile resolve.
// Case 6  the three adapters (ink, ds4, qwen4) call the same core function.
// Legacy parity (h7_reserve_test.cpp, cases A, B, C) stays in that test: it must stay green with only the scalar row pair.reserve_mib.
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "inkling2/ink_one_rows.hpp"

static int fails = 0;
#define CHECK(c, m) do { if (c) std::printf("ok   %s\n", m); else { std::printf("FAIL %s (line %d)\n", m, __LINE__); ++fails; } } while (0)
static void wr(const std::string& p, const std::string& t) { FILE* f = std::fopen(p.c_str(), "wb"); if (f) { std::fputs(t.c_str(), f); std::fclose(f); } }
static std::string slurp_file(const std::string& p) {
    std::string s; char b[4096]; size_t n;
    FILE* f = std::fopen(p.c_str(), "rb");
    if (f == nullptr) return s;
    while ((n = std::fread(b, 1, sizeof(b), f)) > 0) s.append(b, n);
    std::fclose(f);
    return s;
}
static std::string slurp(FILE* f) {
    std::string s; char b[512]; size_t n;
    std::rewind(f);
    while ((n = std::fread(b, 1, sizeof(b), f)) > 0) s.append(b, n);
    return s;
}
static bool has(const std::string& s, const char* x) { return s.find(x) != std::string::npos; }
static const char* val(const strata_op_table* t, const char* k) { for (int i = 0; i < t->n; ++i) if (!std::strcmp(t->a[i].name, k)) return t->a[i].val; return nullptr; }
static const int64_t MiB = 1048576;

// The rows of the r1j Inkling2 pair as the design lists them (DYNRES-DESIGN.md 2.2): base 88, slot 160, graph_cap_slots 2, ctx_base_tok 32768, ctx_step 0, swap_guard 16, quantum 8.
struct Rows {
    double base = 88, slot = 160, cap = 2, ctx_tok = 32768, ctx_step = 0, swap = 16, gran = 8;
    double t1_stage = 33, move_kb = 3.0, dr_slot = 0, dr_kv_step = 0, boot = 64;
    bool with_mod_floor = false; double mod_floor = 0;
};
static void put(strata_oc_facts* f, const char* k, double v) { strata_oc_set_dbl(f, k, v); }
static void fill(strata_oc_facts* f, const Rows& r) {
    put(f, "pair.reserve.base_mib", r.base); put(f, "pair.reserve.slot_mib", r.slot); put(f, "pair.reserve.graph_cap_slots", r.cap);
    put(f, "pair.reserve.ctx_base_tok", r.ctx_tok); put(f, "pair.reserve.ctx_step_mib", r.ctx_step); put(f, "pair.reserve.swap_guard_mib", r.swap);
    put(f, "pc.gpu.alloc_gran_mib", r.gran); put(f, "pc.gpu.reserve_boot_mib", r.boot);
    put(f, "m.reserve.t1_stage_mib", r.t1_stage); put(f, "m.reserve.kv_move_visit_kb", r.move_kb);
    put(f, "m.reserve.drafter_slot_mib", r.dr_slot); put(f, "m.reserve.drafter_kv_step_mib", r.dr_kv_step);
    if (r.with_mod_floor) put(f, "pair.reserve.base_mib_mod_floor", r.mod_floor);
}
// The second computation of the closed form (a different shape: integer steps, the maximum written out).
static double model_mib(const Rows& r, int N, long long Cmax, long long Calloc, int it1, int igrow, int iswap, int scap) {
    int S = N < 1 ? 1 : N;
    if (scap > 0 && S > scap) S = scap;
    const double seff = std::min<double>(S, r.cap);
    const double G = r.base + (seff - 1) * r.slot;
    const double floor_m = r.with_mod_floor ? r.mod_floor : std::min(r.base, r.boot);
    const double moveoverlap = std::max(S * (double) Calloc * r.move_kb / 1024.0, r.dr_kv_step);
    const double M = floor_m + moveoverlap;
    long long steps = 0;
    if (Cmax > r.ctx_tok) { steps = (long long) ((Cmax - (long long) r.ctx_tok + (long long) r.ctx_tok - 1) / (long long) r.ctx_tok); }
    double raw = (igrow ? std::max(G, M) : G) + (S - 1) * r.dr_slot + (it1 ? r.t1_stage : 0.0) + steps * r.ctx_step + (iswap ? r.swap : 0.0);
    long long q = (long long) std::ceil(raw / r.gran - 1e-9);
    return (double) q * r.gran;
}
static long long rmib(const strata_oc_facts* f, int N, long long C, long long Ca, int t1, int gr, int sw, int cap, int* rc, std::string* log, const char** src = nullptr) {
    FILE* lg = std::tmpfile();
    long long b = -1; const char* s = nullptr;
    *rc = one_reserve_bytes(f, N, C, Ca, t1, gr, sw, cap, &b, &s, lg);
    if (log != nullptr) *log = slurp(lg);
    std::fclose(lg);
    if (src != nullptr) *src = s;
    return *rc == 0 ? (b >> 20) : -1;
}
static void clear_env() {
    unsetenv("STRATA_ONE_RESERVE_MIB"); unsetenv("STRATA_ONE_STRICT"); unsetenv("STRATA_ONE_LANE");
    unsetenv("STRATA_ONE_E2_ALIGN_TOKENS"); unsetenv("STRATA_ONE_E2_RESERVE_TOKENS"); unsetenv("STRATA_ONE_E2_GROW_QUANTUM");
    unsetenv("STRATA_ONE_E2_READ_M"); unsetenv("STRATA_ONE_E2_DRAFTER_STEP"); unsetenv("INK_E2_FLOOR_MIB");
}

// ---------------------------------------------------------------------------------------------------------------------------- case 1
static void case1() {
    strata_oc_facts f; strata_oc_facts_init(&f);
    Rows r; fill(&f, r);
    int rc = 0; std::string lg;
    // the anchors of the design (r1j): N=1 C=8K swap on 104 MiB; swap off 88; N=2 264; N=4 with 2 card slots 264; N=2 with the tier-1 stage 88+160+16+33 = 297 -> 304
    CHECK(rmib(&f, 1, 8192, 0, 0, 0, 1, 2, &rc, &lg) == 104 && rc == 0, "r1j N=1 C=8K swap: 104 MiB (88 + 16)");
    CHECK(rmib(&f, 1, 8192, 0, 0, 0, 0, 2, &rc, &lg) == 88, "r1j N=1 C=8K swap off: 88 MiB");
    CHECK(rmib(&f, 2, 18176, 0, 0, 0, 1, 2, &rc, &lg) == 264, "r1j N=2 C=18176 swap: 264 MiB (88 + 160 + 16) = Carbon ruling K2");
    CHECK(rmib(&f, 4, 18176, 0, 0, 0, 1, 2, &rc, &lg) == 264, "r1j N=4 with 2 card slots: 264 MiB");
    CHECK(rmib(&f, 4, 18176, 0, 0, 0, 1, 0, &rc, &lg) == 264, "r1j N=4 no cap of card slots: graph_cap_slots 2 gives 264 MiB");
    CHECK(rmib(&f, 2, 18176, 0, 1, 0, 1, 2, &rc, &lg) == 304, "r1j N=2 before the tier-1 stage: 297 rounded up to 8 = 304 MiB");
    // N x C x flags against the second computation (200 cases)
    const int Ns[] = {1, 2, 4, 8, 9};
    const long long Cs[] = {8192, 18176, 32768, 65536, 131072};
    int bad = 0, n = 0;
    for (int N : Ns) for (long long C : Cs) for (int fl = 0; fl < 8; ++fl) for (int cap : {0, 2}) {
        const int t1 = fl & 1, gr = (fl >> 1) & 1, sw = (fl >> 2) & 1;
        const long long ca = gr ? C : 0;
        const long long got = rmib(&f, N, C, ca, t1, gr, sw, cap, &rc, &lg);
        const double want = model_mib(r, N, C, ca, t1, gr, sw, cap);
        ++n;
        if (rc != 0 || got != (long long) want) { ++bad; std::printf("  case N=%d C=%lld t1=%d grow=%d swap=%d cap=%d: got %lld want %.1f\n", N, C, t1, gr, sw, cap, got, want); }
    }
    std::printf("  formula cases %d, bad %d\n", n, bad);
    CHECK(bad == 0, "N{1,2,4,8,9} x C{8K..128K} x I_t1,I_grow,I_swap x cap{0,2}: the closed form matches");
    // a change of each data row changes the answer by the expected amount: zero compiled constants
    { Rows q = r; q.gran = 16; strata_oc_facts g; strata_oc_facts_init(&g); fill(&g, q);
      CHECK(rmib(&g, 1, 8192, 0, 0, 0, 1, 2, &rc, &lg) == 112, "pc.gpu.alloc_gran_mib 16: 104 -> 112"); strata_oc_facts_free(&g); }
    { Rows q = r; q.gran = 1; strata_oc_facts g; strata_oc_facts_init(&g); fill(&g, q);
      CHECK(rmib(&g, 2, 18176, 0, 1, 0, 1, 2, &rc, &lg) == 297, "pc.gpu.alloc_gran_mib 1: 297 MiB, no rounding"); strata_oc_facts_free(&g); }
    { Rows q = r; q.base = 100; strata_oc_facts g; strata_oc_facts_init(&g); fill(&g, q);
      CHECK(rmib(&g, 1, 8192, 0, 0, 0, 1, 2, &rc, &lg) == 120, "pair.reserve.base_mib 100: (100 + 16 = 116) -> 120"); strata_oc_facts_free(&g); }
    { Rows q = r; q.slot = 200; strata_oc_facts g; strata_oc_facts_init(&g); fill(&g, q);
      CHECK(rmib(&g, 2, 18176, 0, 0, 0, 1, 2, &rc, &lg) == 304, "pair.reserve.slot_mib 200: N=2 gives 88 + 200 + 16 = 304"); strata_oc_facts_free(&g); }
    { Rows q = r; q.swap = 0; strata_oc_facts g; strata_oc_facts_init(&g); fill(&g, q);
      CHECK(rmib(&g, 1, 8192, 0, 0, 0, 1, 2, &rc, &lg) == 88, "pair.reserve.swap_guard_mib 0: 88"); strata_oc_facts_free(&g); }
    { Rows q = r; q.ctx_step = 24; strata_oc_facts g; strata_oc_facts_init(&g); fill(&g, q);
      CHECK(rmib(&g, 1, 65536, 0, 0, 0, 0, 2, &rc, &lg) == 112 && rmib(&g, 1, 131072, 0, 0, 0, 0, 2, &rc, &lg) == 160,
            "pair.reserve.ctx_step_mib 24: one step above 32768 (64K) = 112, three steps (128K) = 160"); strata_oc_facts_free(&g); }
    { Rows q = r; q.t1_stage = 40; strata_oc_facts g; strata_oc_facts_init(&g); fill(&g, q);
      CHECK(rmib(&g, 1, 8192, 0, 1, 0, 0, 2, &rc, &lg) == 128, "m.reserve.t1_stage_mib 40: 88 + 40 = 128"); strata_oc_facts_free(&g); }
    { Rows q = r; q.dr_slot = 12; strata_oc_facts g; strata_oc_facts_init(&g); fill(&g, q);
      CHECK(rmib(&g, 2, 18176, 0, 0, 0, 0, 2, &rc, &lg) == 264, "m.reserve.drafter_slot_mib 12: (88 + 160 + 12 = 260) -> 264"); strata_oc_facts_free(&g); }
    { Rows q = r; q.move_kb = 1.5; q.boot = 0; q.with_mod_floor = true; q.mod_floor = 40; strata_oc_facts g; strata_oc_facts_init(&g); fill(&g, q);
      // N=1, C_alloc 65536, kv_move 1.5 KiB: overlap 96, mod floor 40: M = 136 > G = 88: 136 + 16 = 152
      CHECK(rmib(&g, 1, 65536, 65536, 0, 1, 1, 2, &rc, &lg) == 152, "I_grow: kv_move overlap wins over the graph pool (mod floor 40 + 96 + 16 = 152)"); strata_oc_facts_free(&g); }
    // mod floor default: min(base, boot)
    { Rows q = r; q.boot = 20; q.move_kb = 0; q.dr_kv_step = 30; strata_oc_facts g; strata_oc_facts_init(&g); fill(&g, q);
      CHECK(rmib(&g, 1, 65536, 65536, 0, 1, 0, 2, &rc, &lg) == 88, "mod floor default min(base, boot) = 20: M = 20 + 30 = 50 < G = 88"); strata_oc_facts_free(&g); }
    strata_oc_facts_free(&f);
}

// ---------------------------------------------------------------------------------------------------------------------------- case 2
static void case2() {
    clear_env();
    int rc = 0; std::string lg; const char* src = nullptr;
    Rows r;
    // order: dynamic, scalar, boot row, none
    { strata_oc_facts f; strata_oc_facts_init(&f); fill(&f, r); put(&f, "pair.reserve_mib", 264);
      CHECK(rmib(&f, 1, 8192, 0, 0, 0, 1, 2, &rc, &lg, &src) == 104 && src != nullptr && !std::strcmp(src, "auto:pair.reserve.dyn"), "the dynamic rule wins over the scalar row pair.reserve_mib");
      strata_oc_facts_free(&f); }
    { strata_oc_facts f; strata_oc_facts_init(&f); put(&f, "pair.reserve_mib", 264); put(&f, "pc.gpu.reserve_boot_mib", 128);
      CHECK(rmib(&f, 1, 8192, 0, 0, 0, 1, 2, &rc, &lg, &src) == 264 && !std::strcmp(src, "auto:pair.reserve_mib"), "only the scalar row: 264 MiB, source auto:pair.reserve_mib (legacy parity)");
      strata_oc_facts_free(&f); }
    { strata_oc_facts f; strata_oc_facts_init(&f); put(&f, "pc.gpu.reserve_boot_mib", 128);
      CHECK(rmib(&f, 1, 8192, 0, 0, 0, 1, 2, &rc, &lg, &src) == 128 && !std::strcmp(src, "auto:pc.gpu.reserve_boot_mib"), "only the boot row: 128 MiB, source auto:pc.gpu.reserve_boot_mib");
      strata_oc_facts_free(&f); }
    { strata_oc_facts f; strata_oc_facts_init(&f); put(&f, "pc.gpu.vram_mib", 16000);
      rmib(&f, 1, 8192, 0, 0, 0, 1, 2, &rc, &lg, &src);
      CHECK(rc == 1 && !std::strcmp(src, "none"), "no reserve row: rc 1, source none (the caller keeps the parent value)"); strata_oc_facts_free(&f); }
    // the user environment wins over the dynamic rule (OS environment only)
    { strata_oc_facts f; strata_oc_facts_init(&f); fill(&f, r);
      setenv("STRATA_ONE_RESERVE_MIB", "300", 1);
      CHECK(rmib(&f, 2, 8192, 0, 0, 0, 1, 2, &rc, &lg, &src) == 300 && !std::strcmp(src, "user"), "STRATA_ONE_RESERVE_MIB=300 (user): 300 MiB, source user");
      setenv("STRATA_ONE_RESERVE_MIB", "abc", 1);
      rmib(&f, 2, 8192, 0, 0, 0, 1, 2, &rc, &lg, &src);
      CHECK(rc == -1 && has(lg, "[one-fault] one-place: missing or invalid STRATA_ONE_RESERVE_MIB"), "STRATA_ONE_RESERVE_MIB=abc: a fault line, rc -1");
      unsetenv("STRATA_ONE_RESERVE_MIB"); strata_oc_facts_free(&f); }
    // the faults of a bad row: missing, negative, not finite, overflow
    const char* keys[] = {"pair.reserve.slot_mib", "pair.reserve.graph_cap_slots", "pair.reserve.ctx_base_tok", "pair.reserve.ctx_step_mib", "pair.reserve.swap_guard_mib",
                          "pc.gpu.alloc_gran_mib", "m.reserve.t1_stage_mib", "m.reserve.kv_move_visit_kb", "m.reserve.drafter_slot_mib", "m.reserve.drafter_kv_step_mib"};
    int badm = 0, badn = 0, badi = 0, bado = 0;
    for (const char* k : keys) {
        { strata_oc_facts f; strata_oc_facts_init(&f); fill(&f, r); strata_oc_facts f2; strata_oc_facts_init(&f2);
          for (int i = 0; i < f.n; ++i) if (std::strcmp(f.a[i].k, k) != 0) strata_oc_set(&f2, f.a[i].k, f.a[i].v);
          rmib(&f2, 1, 8192, 0, 0, 0, 1, 2, &rc, &lg); if (rc != -1 || !has(lg, "[one-fault]") || !has(lg, k)) ++badm; strata_oc_facts_free(&f); strata_oc_facts_free(&f2); }
        { strata_oc_facts f; strata_oc_facts_init(&f); fill(&f, r); strata_oc_set(&f, k, "-5");
          rmib(&f, 1, 8192, 0, 0, 0, 1, 2, &rc, &lg); if (rc != -1 || !has(lg, "[one-fault]") || !has(lg, k)) ++badn; strata_oc_facts_free(&f); }
        { strata_oc_facts f; strata_oc_facts_init(&f); fill(&f, r); strata_oc_set(&f, k, "nan");
          rmib(&f, 1, 8192, 0, 0, 0, 1, 2, &rc, &lg); if (rc != -1 || !has(lg, "[one-fault]") || !has(lg, k)) ++badi; strata_oc_facts_free(&f); }
        { strata_oc_facts f; strata_oc_facts_init(&f); fill(&f, r); strata_oc_set(&f, k, "1e30");
          rmib(&f, 1, 8192, 0, 0, 0, 1, 2, &rc, &lg); if (rc != -1 || !has(lg, "[one-fault]") || !has(lg, k)) ++bado; strata_oc_facts_free(&f); }
    }
    CHECK(badm == 0, "a missing m.reserve.* / pair.reserve.* / pc.gpu.alloc_gran_mib row: [one-fault] line naming the key, rc -1 (10 rows)");
    CHECK(badn == 0, "a negative row: [one-fault], rc -1 (10 rows)");
    CHECK(badi == 0, "a row that is not finite (nan): [one-fault], rc -1 (10 rows)");
    CHECK(bado == 0, "an overflow row (1e30): [one-fault], rc -1 (10 rows)");
    // exit 2: the site that calls one_reserve_or stops the process
    {
        std::fflush(stdout); std::fflush(stderr);   // the child must not write the buffer again
        const pid_t pid = fork();
        if (pid == 0) {
            clear_env();
            strata_oc_facts f; strata_oc_facts_init(&f); fill(&f, r); strata_oc_set(&f, "pair.reserve.slot_mib", "-1");
            FILE* nul = std::freopen("/dev/null", "w", stderr); (void) nul;
            (void) one_reserve_or(&f, 600.0 * MiB);
            _exit(0);
        }
        int st = 0; waitpid(pid, &st, 0);
        CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 2, "one_reserve_or with a bad row: exit 2");
    }
    { strata_oc_facts f; strata_oc_facts_init(&f); fill(&f, r);
      CHECK(one_reserve_or(&f, 600.0 * MiB) == (double) (rmib(&f, 1, 0, 0, 0, 0, 0, 0, &rc, &lg) * MiB) && rmib(&f, 1, 0, 0, 0, 0, 0, 0, &rc, &lg) == 88, "one_reserve_or gives the dynamic value (88 MiB at N=1, swap off) when the rows exist");
      strata_oc_facts f2; strata_oc_facts_init(&f2); put(&f2, "pc.gpu.vram_mib", 16000);
      CHECK(one_reserve_or(&f2, 600.0 * MiB) == 600.0 * MiB, "one_reserve_or keeps the parent value (600 MiB) when no row exists");
      strata_oc_facts_free(&f); strata_oc_facts_free(&f2); }
}

// ---------------------------------------------------------------------------------------------------------------------------- case 3
static int resolve_files(const std::string& d, const char* pair, const char* model, const char* pc, strata_op_table* out, FILE* log) {
    wr(d + "/prof3.txt", "FORM|one-profile-1\nFAMILY|any|m.n_layers>0\n");
    wr(d + "/pc3.txt", pc); wr(d + "/model3.txt", model); wr(d + "/pair3.txt", pair);
    strata_oc_facts f; strata_oc_facts_init(&f);
    strata_oc_set(&f, "engine", "ink");
    const int rc = strata_op_resolve((d + "/prof3.txt").c_str(), (d + "/pc3.txt").c_str(), (d + "/model3.txt").c_str(), (d + "/pair3.txt").c_str(), "B", &f, out, log);
    strata_oc_facts_free(&f);
    return rc;
}
static const char* kDynPair = "reserve.base_mib 88\nreserve.slot_mib 160\nreserve.graph_cap_slots 2\nreserve.ctx_base_tok 32768\nreserve.ctx_step_mib 0\nreserve.swap_guard_mib 16\n";
static const char* kDynModel = "n_layers 4\nreserve.t1_stage_mib 33\nreserve.kv_move_visit_kb 3.0\nreserve.drafter_slot_mib 0\nreserve.drafter_kv_step_mib 0\n";
static const char* kDynPc = "pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n";
static void case3(const std::string& d) {
    clear_env();
    one_admit::WorkLiveState& l = one_admit::work_live_state();
    FILE* lg = std::tmpfile();
    strata_op_table* g = strata_op_global();
    const int rc = resolve_files(d, kDynPair, kDynModel, kDynPc, g, lg);
    CHECK(rc == 0, "resolve with the dynamic rows: rc 0");
    CHECK(val(g, "STRATA_ONE_RESERVE_MIB") == nullptr, "the dynamic mode makes no table row STRATA_ONE_RESERVE_MIB (the value depends on N and C)");
    CHECK(strata_one_params_facts() != nullptr && strata_oc_get(strata_one_params_facts(), "pair.reserve.base_mib") != nullptr, "the resolved facts are kept for the live readers");
    // one process, no fork: (N, C) changes, the answer follows at once
    l.n_active = 1; l.c_max = 8192; l.c_alloc = 8192; l.i_t1 = 0; l.i_grow = 0; l.i_swap = 1; l.s_cap = 2;
    const one_admit::WorkReserveRow a = ink_one_rows::live_reserve_row();
    l.n_active = 2; l.c_max = 18176; l.c_alloc = 18176;
    const one_admit::WorkReserveRow b = ink_one_rows::live_reserve_row();
    l.n_active = 1; l.c_max = 8192; l.c_alloc = 8192;
    const one_admit::WorkReserveRow c = ink_one_rows::live_reserve_row();
    std::printf("  live: N=1 %lld MiB, N=2 %lld MiB, N=1 again %lld MiB\n", (long long) (a.row_b >> 20), (long long) (b.row_b >> 20), (long long) (c.row_b >> 20));
    CHECK(a.row_b == 104 * MiB && a.dyn && a.is_data, "live N=1 C=8K: 104 MiB");
    CHECK(b.row_b == 264 * MiB, "live N=2: 264 MiB, in the same process");
    CHECK(c.row_b == 104 * MiB, "live N=1 again: 104 MiB (no static cache)");
    CHECK(ink_one_rows::e2_promo_margin_b() == 104 * MiB && ink_one_rows::e2_msf2_promo_margin_b() == 104 * MiB, "both promote sites keep the live reserve (no site floor with a data rule)");
    l.n_active = 2; l.c_max = 18176; l.c_alloc = 18176;
    CHECK(ink_one_rows::e2_promo_margin_b() == 264 * MiB, "the promote margin follows N at once");
    CHECK(ink_one_rows::plan_floor_bytes() == 264 * MiB, "the plan floor is the live reserve when INK_E2_FLOOR_MIB is not set");
    l.n_active = 1; l.c_max = 131072; l.c_alloc = 131072; l.i_grow = 1;
    CHECK(ink_one_rows::live_reserve_row().row_b == model_mib(Rows(), 1, 131072, 131072, 0, 1, 1, 2) * MiB, "live N=1 C=128K with a KV move due: the move overlap enters the answer");
    // the STATE group reserve{via,src,reserve_mib,s,ctx} of the live rule (DYNRES-DESIGN.md section 4: the engine guard)
    { l.n_active = 2; l.c_max = 18176; l.c_alloc = 18176; (void) ink_one_rows::live_reserve_row();
      FILE* so = std::tmpfile(); strata_one_state_emit(so); const std::string st = slurp(so); std::fclose(so);
      const size_t g0 = st.find("\"reserve\":{"); const std::string grp = g0 == std::string::npos ? std::string() : st.substr(g0, 200);
      std::printf("  state: %s\n", grp.c_str());
      CHECK(has(grp, "\"via\":\"one\"") && has(grp, "\"src\":\"auto:pair.reserve.dyn\"") && has(grp, "\"reserve_mib\":\"264\"") && has(grp, "\"s\":\"2\"") && has(grp, "\"ctx\":\"18176\""),
            "STATE group reserve{via:one, src:auto:pair.reserve.dyn, reserve_mib:264, s:2, ctx:18176}"); }
    // the user name wins
    setenv("STRATA_ONE_RESERVE_MIB", "300", 1);
    { const one_admit::WorkReserveRow u = ink_one_rows::live_reserve_row(); CHECK(u.row_b == 300 * MiB && !u.dyn, "the user name STRATA_ONE_RESERVE_MIB wins over the dynamic rule"); }
    unsetenv("STRATA_ONE_RESERVE_MIB");
    // a bad row in the resolve: rc -1 and a line (the caller exits 2)
    { strata_op_table t = {0, NULL, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0}; FILE* l2 = std::tmpfile();
      const int r2 = resolve_files(d, "reserve.base_mib 88\nreserve.slot_mib -4\nreserve.graph_cap_slots 2\nreserve.ctx_base_tok 32768\nreserve.ctx_step_mib 0\nreserve.swap_guard_mib 16\n", kDynModel, kDynPc, &t, l2);
      CHECK(r2 == -1 && has(slurp(l2), "[one-fault] one-place: missing or invalid pair.reserve.slot_mib"), "resolve with a negative pair.reserve.slot_mib: rc -1 and the [one-fault] line");
      strata_op_table_free(&t); std::fclose(l2); }
    // the scalar row alone still makes the table row (legacy parity), and the boot row makes it with its own source
    { strata_op_table t = {0, NULL, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0};
      resolve_files(d, "reserve_mib 48\n", "n_layers 4\n", "pc.gpu.vram_mib 16000\n", &t, lg);
      CHECK(val(&t, "STRATA_ONE_RESERVE_MIB") && !std::strcmp(val(&t, "STRATA_ONE_RESERVE_MIB"), "48") && !std::strcmp(strata_op_table_src(&t, "STRATA_ONE_RESERVE_MIB"), "auto:pair.reserve_mib"), "the scalar row: table row 48, source auto:pair.reserve_mib");
      strata_op_table_free(&t); }
    { strata_op_table t = {0, NULL, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0};
      resolve_files(d, "verify.fixed_us 1\n", "n_layers 4\n", "pc.gpu.vram_mib 16000\ngpu.reserve_boot_mib 96\n", &t, lg);
      CHECK(val(&t, "STRATA_ONE_RESERVE_MIB") && !std::strcmp(val(&t, "STRATA_ONE_RESERVE_MIB"), "96") && !std::strcmp(strata_op_table_src(&t, "STRATA_ONE_RESERVE_MIB"), "auto:pc.gpu.reserve_boot_mib"), "the boot row: table row 96, source auto:pc.gpu.reserve_boot_mib");
      strata_op_table_free(&t); }
    std::fclose(lg);
    l.i_grow = 0; l.n_active = 1; l.c_max = 0; l.c_alloc = 0; l.i_swap = 0; l.s_cap = 0;
    strata_op_table_free(g);
}

// ---------------------------------------------------------------------------------------------------------------------------- case 4
static int64_t mib_b(double m) { return (int64_t) std::llround(m * (double) MiB); }
static void case4() {
    using namespace one_plan;
    // the r1j table: 26 slabs; slab 0 is the 236.0 MiB slab; the clean budget at T1 is 395.8 MiB (DYNRES-DESIGN.md 2.2, 3.2)
    const int64_t V_T1 = mib_b(395.8), SLAB0 = mib_b(236.0);
    auto slabs = [&](int s0state) { std::vector<SlabIn> v; for (int i = 0; i < 26; ++i) { SlabIn x; x.bytes = i == 0 ? SLAB0 : mib_b(150.0); x.state = (i == 0) ? s0state : kResident; v.push_back(x); } return v; };
    // sizes of the rule for the two points, from the rows (not typed here)
    strata_oc_facts f; strata_oc_facts_init(&f); Rows r; fill(&f, r);
    int rc = 0; std::string lg;
    const int64_t res1 = rmib(&f, 1, 8192, 0, 0, 0, 1, 2, &rc, &lg) * MiB;   // N=1: 104
    const int64_t res2 = rmib(&f, 2, 18176, 0, 0, 0, 1, 2, &rc, &lg) * MiB;  // N=2: 264
    // (a) T1 at N=1, 8K: slab 0 is off the card, free = V_T1: the promote fits (395.8 - 236.0 = 159.8 >= 104)
    { ReserveState s; s.v_clean_b = V_T1; s.free_b = V_T1; s.reserve_b = res1; s.g_swap_b = 16 * MiB; s.t1stage_b = mib_b(32.8); s.queue_depth = 0; s.slabs = slabs(kDemoted);
      const ReserveOut o = plan_reserve_fall(s, 1, 1);
      CHECK(o.n_promote == 1 && o.free_t1stage && !o.prune_graphs, "r1j N=1 8K at T1: slab 0 promotes onto the card; the tier-1 stage buffer is freed");
      ReserveState s2 = s; s2.reserve_b = 264 * MiB;   // the fixed 264 of HEAD7: the promote does not fit (159.8 < 264)
      const ReserveOut o2 = plan_reserve_fall(s2, 1, 1);
      CHECK(o2.n_promote == 0, "control: the fixed reserve 264 MiB blocks the slab-0 promote (the HEAD7 cost)"); }
    // (b) N: 1 -> 2 with slab 0 on the card (clean budget 159.8, free 72): demote slab 0 before the step
    { ReserveState s; s.v_clean_b = V_T1 - SLAB0; s.free_b = mib_b(72.0); s.reserve_b = res2; s.g_swap_b = 16 * MiB; s.slabs = slabs(kResident);
      const ReserveOut o = plan_reserve_rise(s);
      CHECK(o.n_demote == 1 && !o.short_, "r1j N: 1 -> 2: slab 0 (the coldest) demotes before the step; the budget then holds");
      // the same rise with the order of the slabs: the coldest is the first resident one
      ReserveState s2 = s; s2.slabs[0].state = kDemoted; s2.v_clean_b = V_T1; s2.free_b = mib_b(308.0);
      CHECK(plan_reserve_rise(s2).n_demote == 0, "after the demote no second slab is asked (0 more demotes)"); }
    // (c) N: 2 -> 1 at the close: the graphs of S > 1 go (about 154 MiB), slab 0 promotes again, queue_depth 0
    { ReserveState s; s.v_clean_b = V_T1; s.free_b = mib_b(308.0); s.reserve_b = res1; s.g_swap_b = 16 * MiB; s.graph_back_b = mib_b(154.0); s.t1stage_b = mib_b(32.8); s.slabs = slabs(kDemoted);
      const ReserveOut o = plan_reserve_fall(s, 2, 1);
      CHECK(o.prune_graphs && o.n_promote == 1 && o.free_t1stage && !o.held, "r1j N: 2 -> 1 at the close: prune the graphs of S > 1, promote slab 0, free the stage buffer");
      ReserveState sq = s; sq.queue_depth = 3;
      const ReserveOut oq = plan_reserve_fall(sq, 2, 1);
      CHECK(oq.held && oq.n_promote == 0 && !oq.prune_graphs && !oq.free_t1stage, "queue_depth > 0: no promote, no prune (no mid-burst copy)");
      ReserveState ss = s; ss.free_b = mib_b(120.0); ss.graph_back_b = 0;   // the card is still short: the physical test holds the promote back
      CHECK(plan_reserve_fall(ss, 2, 1).n_promote == 0, "free VRAM short (120 MiB, no graph give-back): the promote waits"); }
    // (d) the whole path in one chain with the numbers of the rows, and a short rise
    { std::vector<SlabIn> v = slabs(kDemoted);
      ReserveState s; s.v_clean_b = V_T1; s.free_b = V_T1; s.reserve_b = res1; s.g_swap_b = 16 * MiB; s.slabs = v;
      int n1 = plan_reserve_fall(s, 1, 1).n_promote;
      v[0].state = kResident;
      ReserveState s2; s2.v_clean_b = V_T1 - SLAB0; s2.free_b = mib_b(72.0); s2.reserve_b = res2; s2.g_swap_b = 16 * MiB; s2.slabs = v;
      int d2 = plan_reserve_rise(s2).n_demote;
      v[0].state = kDemoted;
      ReserveState s3; s3.v_clean_b = V_T1; s3.free_b = mib_b(308.0); s3.reserve_b = res1; s3.g_swap_b = 16 * MiB; s3.graph_back_b = mib_b(154.0); s3.slabs = v;
      int p3 = plan_reserve_fall(s3, 2, 1).n_promote;
      std::printf("  chain N=1 -> 2 -> 1: promote %d, demote %d, promote %d\n", n1, d2, p3);
      CHECK(n1 == 1 && d2 == 1 && p3 == 1, "DYN-TRANS chain N=1 -> N=2 -> N=1: promote(0), demote(0, reserve), promote(0), one process, no restart");
      ReserveState sh; sh.v_clean_b = mib_b(100.0); sh.free_b = mib_b(20.0); sh.reserve_b = mib_b(1000.0); sh.slabs = slabs(kResident); for (auto& x : sh.slabs) x.bytes = mib_b(10.0);
      const ReserveOut oh = plan_reserve_rise(sh);
      CHECK(oh.short_ && oh.n_demote == 26, "all 26 slabs demoted and the budget still short: short_ is set (no endless loop)"); }
    strata_oc_facts_free(&f);
}

// ---------------------------------------------------------------------------------------------------------------------------- case 5
static std::string drop_line(const std::string& txt, const char* key) {
    std::string out; size_t pos = 0; const size_t kl = std::strlen(key);
    while (pos < txt.size()) {
        size_t e = txt.find('\n', pos); if (e == std::string::npos) e = txt.size(); else ++e;
        const std::string ln = txt.substr(pos, e - pos);
        if (!(ln.compare(0, kl, key) == 0 && (ln.size() == kl || ln[kl] == ' '))) out += ln;
        pos = e;
    }
    return out;
}
static void case5(const std::string& d, const std::string& tree) {
    clear_env();
    const std::string D = tree + "/engine/data/one/";
    struct Ad { const char* name; const char* model; const char* pair; };
    const Ad ads[] = {{"ink", "gen/ink.model-facts.txt", "pair-msi-stealth16-a1vig-ink.txt"}, {"ds", "gen/ds.model-facts.txt", "pair-msi-stealth16-a1vig-ds.txt"}};
    wr(d + "/pc5.txt", "pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\n");   // U-B3a-4d (RULING-B3A-GATE3.md 3c): the real ink pair now holds pair.reserve.* rows, so the resolve needs the PC row pc.gpu.alloc_gran_mib
    for (const Ad& a : ads) {
        setenv("STRATA_ONE_STRICT", "1", 1);
        strata_oc_facts f; strata_oc_facts_init(&f);
        const int lrc = strata_oc_load_three(&f, (d + "/pc5.txt").c_str(), (D + a.model).c_str(), (D + a.pair).c_str(), stderr);
        int al = 0, rt = 0, gq = 0, rm = 0, ds = 0;
        const int r1 = one_place_align_tokens(&f, &al, stderr), r2 = one_place_reserve_tokens(&f, &rt, stderr), r3 = one_place_grow_quantum(&f, &gq, stderr);
        const int r4 = one_place_read_m(&f, &rm, stderr), r5 = one_place_drafter_step(&f, &ds, stderr);
        std::printf("  %s: load %d, align %d reserve %d grow %d read_m %d drafter_step %d\n", a.name, lrc, al, rt, gq, rm, ds);
        const std::string tag = std::string(a.name) + ": ";
        CHECK(lrc == 0 && r1 == 0 && r2 == 0 && r3 == 0 && r4 == 0 && r5 == 0, (tag + "the five readers give a value under STRATA_ONE_STRICT=1").c_str());
        CHECK(al == 256 && rt == 256 && gq == 1024 && rm == 16 && ds == 8192, (tag + "the values are the HEAD7 v16 values (256, 256, 1024, 16, 8192)").c_str());
        // the user name wins over the data row
        setenv("STRATA_ONE_E2_ALIGN_TOKENS", "512", 1); setenv("STRATA_ONE_E2_READ_M", "8", 1); setenv("STRATA_ONE_E2_GROW_QUANTUM", "2048", 1);
        int a2 = 0, m2 = 0, g2 = 0;
        one_place_align_tokens(&f, &a2, stderr); one_place_read_m(&f, &m2, stderr); one_place_grow_quantum(&f, &g2, stderr);
        CHECK(a2 == 512 && m2 == 8 && g2 == 2048, (tag + "the user name STRATA_ONE_E2_* wins over the data row").c_str());
        setenv("STRATA_ONE_E2_READ_M", "0", 1);
        { FILE* lg = std::tmpfile(); int x = 0; const int rr = one_place_read_m(&f, &x, lg);
          CHECK(rr == -1 && has(slurp(lg), "[one-fault]"), (tag + "a user name out of range (READ_M=0) is a fault").c_str()); std::fclose(lg); }
        unsetenv("STRATA_ONE_E2_ALIGN_TOKENS"); unsetenv("STRATA_ONE_E2_READ_M"); unsetenv("STRATA_ONE_E2_GROW_QUANTUM");
        strata_oc_facts_free(&f);
        // remove each row in turn: a fault under STRICT
        struct Rm { const char* key; bool model; int which; };
        const Rm rms[] = {{"pair.kv.align_tokens", false, 0}, {"pair.kv.reserve_tokens", false, 1}, {"pair.kv.grow_quantum_tokens", false, 2}, {"pair.kv.read_m_max", false, 3}, {"drafter.kv_step_tokens", true, 4}};
        int bad = 0;
        for (const Rm& m : rms) {
            std::string mt = slurp_file(D + a.model), pt = slurp_file(D + a.pair);
            if (m.model) mt = drop_line(mt, m.key); else pt = drop_line(pt, m.key);   // the pair file holds the key with its prefix
            wr(d + "/m5.txt", mt); wr(d + "/p5.txt", pt);
            strata_oc_facts g; strata_oc_facts_init(&g);
            strata_oc_load_three(&g, (d + "/pc5.txt").c_str(), (d + "/m5.txt").c_str(), (d + "/p5.txt").c_str(), stderr);
            FILE* lg = std::tmpfile(); int x = 0, rr = 0;
            switch (m.which) { case 0: rr = one_place_align_tokens(&g, &x, lg); break; case 1: rr = one_place_reserve_tokens(&g, &x, lg); break; case 2: rr = one_place_grow_quantum(&g, &x, lg); break;
                               case 3: rr = one_place_read_m(&g, &x, lg); break; default: rr = one_place_drafter_step(&g, &x, lg); break; }
            const std::string out = slurp(lg);
            const std::string want = std::string("[one-fault] one-place: missing or invalid ") + (m.model ? "m.drafter.kv_step_tokens" : m.key) + ": stop (exit 2)";
            if (rr != -1 || !has(out, want.c_str())) { ++bad; std::printf("  row %s: rr %d out [%s]\n", m.key, rr, out.c_str()); }
            std::fclose(lg); strata_oc_facts_free(&g);
        }
        CHECK(bad == 0, (tag + "removing any pair.kv.* row or m.drafter.kv_step_tokens: rc -1 and the [one-fault] line").c_str());
        // the same removal without the hard lane: rc 1 (no data: the parent), no line
        unsetenv("STRATA_ONE_STRICT");
        { strata_oc_facts g; strata_oc_facts_init(&g); FILE* lg = std::tmpfile(); int x = 0;
          const int rr = one_place_align_tokens(&g, &x, lg);
          CHECK(rr == 1 && slurp(lg).empty(), (tag + "no row and no hard lane: rc 1 and no line").c_str()); std::fclose(lg); strata_oc_facts_free(&g); }
    }
    // the profile resolve under STRICT with the real profile and the ink pair: the three E2 rows come from the pair file; with a row removed: rc -1
    {
        setenv("STRATA_ONE_STRICT", "1", 1);
        strata_op_table t = {0, NULL, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0};
        strata_oc_facts f; strata_oc_facts_init(&f); strata_oc_set(&f, "engine", "ink");
        FILE* lg = std::tmpfile();
        const int rc = strata_op_resolve((D + "one-profile.txt").c_str(), (d + "/pc5.txt").c_str(), (D + "gen/ink.model-facts.txt").c_str(), (D + "pair-msi-stealth16-a1vig-ink.txt").c_str(), "A", &f, &t, lg);
        CHECK(rc == 0 && val(&t, "STRATA_ONE_E2_READ_M") && !std::strcmp(val(&t, "STRATA_ONE_E2_READ_M"), "16") && val(&t, "STRATA_ONE_E2_ALIGN_TOKENS") && !std::strcmp(val(&t, "STRATA_ONE_E2_ALIGN_TOKENS"), "256")
              && val(&t, "STRATA_ONE_E2_RESERVE_TOKENS") && !std::strcmp(val(&t, "STRATA_ONE_E2_RESERVE_TOKENS"), "256"), "real profile + ink data: rows READ_M 16, ALIGN_TOKENS 256, RESERVE_TOKENS 256 from @pair.kv.*");
        strata_op_table_free(&t); strata_oc_facts_free(&f); std::fclose(lg);
        wr(d + "/p6.txt", drop_line(slurp_file(D + "pair-msi-stealth16-a1vig-ink.txt"), "pair.kv.read_m_max"));
        strata_op_table t2 = {0, NULL, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0};
        strata_oc_facts f2; strata_oc_facts_init(&f2); strata_oc_set(&f2, "engine", "ink");
        FILE* lg2 = std::tmpfile();
        const int rc2 = strata_op_resolve((D + "one-profile.txt").c_str(), (d + "/pc5.txt").c_str(), (D + "gen/ink.model-facts.txt").c_str(), (d + "/p6.txt").c_str(), "A", &f2, &t2, lg2);
        CHECK(rc2 == -1 && has(slurp(lg2), "@pair.kv.read_m_max missing for row STRATA_ONE_E2_READ_M"), "real profile with pair.kv.read_m_max removed under STRICT: rc -1 and the fault line");
        strata_op_table_free(&t2); strata_oc_facts_free(&f2); std::fclose(lg2);
        unsetenv("STRATA_ONE_STRICT");
    }
}

// ---------------------------------------------------------------------------------------------------------------------------- case 6
static void case6(const std::string& d, const std::string& q4facts) {
    clear_env();
    Rows r;
    // the same pair rows on three adapters: the answer is the same core function; the adapter only gives the facts
    const char* eng[] = {"ink", "ds4", "qwen4"};
    long long v[3] = {0, 0, 0}; double room[3] = {0, 0, 0};
    for (int i = 0; i < 3; ++i) {
        strata_oc_facts f; strata_oc_facts_init(&f);
        if (i == 2) strata_oc_load_kv(&f, q4facts.c_str(), "m.", "m.");
        strata_oc_set(&f, "engine", eng[i]);
        fill(&f, r);
        int rc = 0; std::string lg;
        v[i] = rmib(&f, 2, 18176, 0, 0, 0, 1, 2, &rc, &lg);
        room[i] = one_card_room_bytes((double) (2000 * MiB), one_reserve_or(&f, 600.0 * MiB), 0.0, 1.0);   // the ds4 site form: free - reserve, times the share
        strata_oc_facts_free(&f);
    }
    CHECK(v[0] == 264 && v[1] == 264 && v[2] == 264, "ink, ds4 and qwen4 facts: one rule, 264 MiB at N=2");
    CHECK(room[0] == room[1] && room[1] == room[2] && room[0] == (double) ((2000 - 88) * MiB), "the card room at the ds4 site form reads the same reserve (free 2000 MiB - 88 MiB at N=1)");
    // the model-neutral hub: the engine files of the three adapters call one_reserve_or / one_reserve_bytes; the old literal site of ds4 keeps its parent value with no rows
    strata_oc_facts f; strata_oc_facts_init(&f); strata_oc_set(&f, "engine", "ds4");
    CHECK(one_reserve_or(&f, 600.0 * MiB) == 600.0 * MiB, "ds4 with no dynamic rows: the parent 600 MiB, bytes unchanged (S13B key stays)");
    strata_oc_facts_free(&f);
    (void) d;
}

// ---------------------------------------------------------------------------------------------------------------------------- case 7 (fix turn of U-B3a-4: gran row, logit rows, fall plan with the lend and the KV shrink)
static void case7() {
    clear_env();
    FILE* lg = std::tmpfile();
    long long gb = -1; int rows = -1;
    { strata_oc_facts f; strata_oc_facts_init(&f);   // the rule is off: no data, rc 1, the parent keeps
      CHECK(one_place_slab_gran_bytes(&f, &gb, lg) == 1 && one_place_logit_rows(&f, 2, &rows, lg) == 1, "no pair.reserve.base_mib: the granule and the logit rows give rc 1 (the parent keeps)");
      CHECK(one_place_slab_gran_bytes(nullptr, &gb, lg) == 1, "no facts at all: rc 1");
      strata_oc_facts_free(&f); }
    { strata_oc_facts f; strata_oc_facts_init(&f); Rows r; fill(&f, r);
      put(&f, "m.reserve.m_solo", 8); put(&f, "m.reserve.m_forest_cap", 32);
      put(&f, "pc.gpu.slab_gran_mib", 2);   // U-B3a-4e (RULING-B3A-GATE4.md 2.2): the slab cut has its own row; the reserve sum keeps pc.gpu.alloc_gran_mib (8)
      CHECK(one_place_slab_gran_bytes(&f, &gb, lg) == 0 && gb == 2 * MiB, "the rule is on: the slab granule is the row pc.gpu.slab_gran_mib (2 MiB), not pc.gpu.alloc_gran_mib (8 MiB)");
      put(&f, "pc.gpu.slab_gran_mib", 4);
      CHECK(one_place_slab_gran_bytes(&f, &gb, lg) == 0 && gb == 4 * MiB, "the slab granule follows its row (4 MiB)");
      put(&f, "pc.gpu.slab_gran_mib", 2);
      { one_reserve_rows rr; std::memset(&rr, 0, sizeof rr);
        CHECK(one_reserve_rows_load(&f, &rr, lg) == 0 && rr.gran == 8.0, "the reserve sum keeps the row pc.gpu.alloc_gran_mib (8): the slab row does not change it"); }
      CHECK(one_place_logit_rows(&f, 1, &rows, lg) == 0 && rows == 8, "logit rows for S = 1: m.reserve.m_solo (8)");
      CHECK(one_place_logit_rows(&f, 2, &rows, lg) == 0 && rows == 32, "logit rows for S = 2: m.reserve.m_forest_cap (32)");
      strata_oc_facts_free(&f); }
    { strata_oc_facts f; strata_oc_facts_init(&f); Rows r; fill(&f, r);   // the rule is on and a row is missing or bad: a fault line
      std::rewind(lg);
      CHECK(one_place_logit_rows(&f, 2, &rows, lg) == -1, "the rule is on and m.reserve.m_forest_cap is missing: rc -1");
      put(&f, "m.reserve.m_solo", -3);
      CHECK(one_place_logit_rows(&f, 1, &rows, lg) == -1, "a negative m.reserve.m_solo: rc -1");
      put(&f, "pc.gpu.slab_gran_mib", 0);
      CHECK(one_place_slab_gran_bytes(&f, &gb, lg) == -1, "pc.gpu.slab_gran_mib 0: rc -1");
      { strata_oc_facts g; strata_oc_facts_init(&g); Rows r2; fill(&g, r2);   // the rule is on and the row is absent: rc -1 (no silent fall back to alloc_gran_mib)
        CHECK(one_place_slab_gran_bytes(&g, &gb, lg) == -1, "the rule is on and pc.gpu.slab_gran_mib is missing: rc -1 (the 8 MiB reserve quantum is not a fallback)"); strata_oc_facts_free(&g); }
      std::fflush(lg); std::rewind(lg);
      const std::string t = slurp(lg);
      CHECK(has(t, "[one-fault] one-place: missing or invalid m.reserve.m_forest_cap") && has(t, "missing or invalid m.reserve.m_solo") && has(t, "missing or invalid pc.gpu.slab_gran_mib"), "each fault names its key");
      strata_oc_facts_free(&f); }
    std::fclose(lg);
    // the fall plan with the lend and the KV shrink: the planner sees the real free VRAM after the prune, the lend and the shrink; queue_depth > 0 holds the whole step
    { one_plan::ReserveState s;
      s.v_clean_b = 400 * MiB; s.free_b = 100 * MiB; s.reserve_b = 104 * MiB; s.queue_depth = 0;
      one_plan::SlabIn a; a.bytes = 236 * MiB; a.state = one_plan::kDemoted; s.slabs.push_back(a);
      const one_plan::ReserveOut before = one_plan::plan_reserve_fall(s, 2, 1);
      s.free_b += 20 * MiB + 160 * MiB + 100 * MiB; s.v_clean_b += 100 * MiB;   // 20 MiB graphs, 160 MiB lent ring, 100 MiB of kv_dev freed: the second plan reads the new free VRAM
      const one_plan::ReserveOut after = one_plan::plan_reserve_fall(s, 1, 1);
      CHECK(before.n_promote == 0 && after.n_promote == 1, "the lend and the KV shrink give the room for the promote: 0 slabs before, 1 after");
      s.queue_depth = 2;
      CHECK(one_plan::plan_reserve_fall(s, 2, 1).held, "queue_depth 2: the fall step is held (no prune, no lend, no promote)"); }
}

// ---------------------------------------------------------------------------------------------------------------------------- case 8 (U-B3a-4g, ESC-REH5-FAULT.md 1 and 3.1 changes C and D: the promote of slab 0 in rehearsal 5)
// The numbers of the raw log R5/r-dyn/dyn.err: slab 0 = 236 MiB, free VRAM 289 MiB at the anchor, one lent ring = 80 MiB, reserve 136 MiB (i_t1 = 1) or 96 MiB (i_t1 = 0).
static void case8() {
    clear_env();
    one_plan::ReserveState s;
    one_plan::SlabIn a; a.bytes = 236 * MiB; a.state = one_plan::kDemoted; s.slabs.push_back(a);
    s.queue_depth = 0;
    // the planner itself (unchanged): the 3 cases of the ruling
    s.v_clean_b = 289 * MiB; s.free_b = 289 * MiB; s.reserve_b = 96 * MiB;
    CHECK(one_plan::plan_reserve_fall(s, 1, 1).n_promote == 0, "v_clean 289, slab 0 236, reserve 96: 0 promotes (289 - 236 = 53 is below 96)");
    s.v_clean_b = 369 * MiB; s.free_b = 369 * MiB; s.reserve_b = 136 * MiB;
    CHECK(one_plan::plan_reserve_fall(s, 1, 1).n_promote == 0, "v_clean 369, slab 0 236, reserve 136: 0 promotes (133 is below 136)");
    s.reserve_b = 96 * MiB;
    CHECK(one_plan::plan_reserve_fall(s, 1, 1).n_promote == 1, "v_clean 369, slab 0 236, reserve 96, free 369: 1 promote (133 is not below 96)");
    // change C: the budget counts the lent rings (a lent ring is free VRAM that the clean budget must hold)
    CHECK(one_admit::v_clean_b(289 * MiB, 0, 0, 0, 0) == 289 * MiB, "no ring lent: v_clean = V_T1 - delta_slabs - delta_kv (the old formula)");
    CHECK(one_admit::v_clean_b(289 * MiB, 0, 0, 0, 80 * MiB) == 369 * MiB, "one ring of 80 MiB lent: v_clean 369");
    CHECK(one_admit::v_clean_b(289 * MiB, 236 * MiB, 0, 10 * MiB, 80 * MiB) == (289 - 236 - 10 + 80) * MiB, "slabs and KV taken off, the lent ring added");
    // change D: the fall plan uses the reserve of the state after the promote (i_t1 = 0: no tier-1 expert stays, so the stage buffer never exists)
    s.v_clean_b = 369 * MiB; s.free_b = 369 * MiB; s.reserve_b = 136 * MiB;
    bool used = false;
    one_plan::ReserveOut o = one_admit::fall_plan(s, 96 * MiB, 1, &used);
    CHECK(o.n_promote == 1 && used, "reserve 136 now, 96 after the promote: the plan with 96 brings back the only demoted slab and is used");
    o = one_admit::fall_plan(s, -1, 1, &used);
    CHECK(o.n_promote == 0 && !used, "no reserve after the promote given: the plan of now (136): 0 promotes");
    s.v_clean_b = 289 * MiB; s.free_b = 289 * MiB;
    o = one_admit::fall_plan(s, 96 * MiB, 1, &used);
    CHECK(o.n_promote == 0 && !used, "v_clean 289 (no lent ring counted): the plan with 96 brings back 0 slabs: the plan of now is used");
    // 2 demoted slabs: the plan with the later reserve brings back only 1 of 2, so it does not hold (the stage buffer stays): the plan of now is used
    one_plan::SlabIn b; b.bytes = 184 * MiB; b.state = one_plan::kDemoted; s.slabs.insert(s.slabs.begin(), b);
    s.v_clean_b = 369 * MiB; s.free_b = 369 * MiB;
    o = one_admit::fall_plan(s, 96 * MiB, 1, &used);
    CHECK(o.n_promote == 0 && !used, "2 demoted slabs, the plan with 96 brings back 1 of 2: not all: the plan of now (136) is used");
    s.slabs[0].state = one_plan::kResident;   // only 1 demoted slab left
    o = one_admit::fall_plan(s, 96 * MiB, 1, &used);
    CHECK(o.n_promote == 1 && used, "one demoted slab and one resident: the plan with 96 brings back the only demoted slab");
    s.queue_depth = 2;
    o = one_admit::fall_plan(s, 96 * MiB, 1, &used);
    CHECK(o.held && !used, "queue_depth 2: held, the plan of now is returned");
}


// ---------------------------------------------------------------------------------------------------------------------------- case 9 (U-B3a-4h, ESC-REH6-P3.md 3.2 changes 1 to 4: the promote of slab 0 in rehearsal 6)
// The numbers of the raw log R6/r-dyn/dyn.err:1917: v_clean 554, free 277, slab 0 = 236.0 MiB, slab 1 = 183.8 MiB, reserve 96, swap guard 16, step_move 57 (rem 73), stage buffer 32 MiB.
static one_plan::ReserveState r6_state(double free_mib, double step_move_mib, double stage_mib) {
    one_plan::ReserveState s;
    one_plan::SlabIn s0; s0.bytes = mib_b(236.0); s0.state = one_plan::kDemoted;   // the coldest slab (the first of the list)
    one_plan::SlabIn s1; s1.bytes = mib_b(183.8); s1.state = one_plan::kDemoted;
    s.slabs.push_back(s0); s.slabs.push_back(s1);
    s.v_clean_b = 554 * MiB; s.free_b = mib_b(free_mib); s.reserve_b = 96 * MiB; s.g_swap_b = 16 * MiB;
    s.step_move_b = mib_b(step_move_mib); s.t1stage_b = mib_b(stage_mib); s.queue_depth = 0;
    return s;
}
static void case9() {
    clear_env();
    // change 1: the stage buffer counts for the last slab (it goes back before that promote)
    CHECK(one_plan::plan_reserve_fall(r6_state(277, 57, 32), 1, 1).n_promote == 1, "rehearsal 6: free 277, step_move 57, stage 32: 1 promote (slab 1 only)");
    CHECK(one_plan::plan_reserve_fall(r6_state(404, 0, 32), 1, 1).n_promote == 2, "free 404, step_move 0, stage 32: 2 promotes (the stage credit gives the last slab its room)");
    CHECK(one_plan::plan_reserve_fall(r6_state(404, 0, 0), 1, 1).n_promote == 1, "free 404, step_move 0, no stage buffer: 1 promote (no credit)");
    CHECK(one_plan::plan_reserve_fall(r6_state(436, 0, 0), 1, 1).n_promote == 2, "free 436, step_move 0, no stage buffer: 2 promotes");
    CHECK(one_plan::plan_reserve_fall(r6_state(403.7, 0, 32), 1, 1).n_promote == 1, "free 403.7 (0.1 below 403.8), stage 32: 1 promote (the edge of the rule)");
    CHECK(one_plan::plan_reserve_fall(r6_state(198.8, 0, 32), 1, 1).n_promote == 0, "free 198.8, stage 32: 0 promotes (the credit does not go to a slab that is not the last)");
    const one_plan::ReserveOut oc = one_plan::plan_reserve_fall(r6_state(404, 0, 32), 1, 1);
    CHECK(oc.free_t1stage, "the plan that brings back all slabs frees the stage buffer");
    // change 2: no KV move term at a fall (the fall plans with hiwater; the rise keeps max(hiwater, base))
    CHECK(one_admit::session_ctx(1, 2, 9942, 18176) == 9942, "fall (N 2 -> 1): C = hiwater 9942 (below the init card part 18176: no move is due)");
    CHECK(one_admit::session_ctx(2, 1, 9942, 18176) == 18176, "rise (N 1 -> 2): C = max(hiwater, base) = 18176 (as before)");
    CHECK(one_admit::session_ctx(1, 2, 20000, 18176) == 20000, "fall with hiwater above base: C = hiwater 20000 (a real move can be due)");
    CHECK(one_admit::session_ctx(2, 2, 100, 18176) == 18176, "no change of N: C = max(hiwater, base) (as before)");
    // change 3: release the stale runtime memory when only the free rule stops a promote that the budget rule allows; plan again; use the plan that promotes more slabs
    {   one_plan::ReserveState s = r6_state(277, 57, 32);
        const one_plan::ReserveOut o = one_plan::plan_reserve_fall(s, 1, 1);
        CHECK(one_admit::release_due(s, o), "rehearsal 6 (free 277, 1 promote): the budget rule allows slab 0, the free rule stops it: release due");
        s = r6_state(404, 0, 32);
        CHECK(!one_admit::release_due(s, one_plan::plan_reserve_fall(s, 1, 1)), "free 404, stage 32: all slabs promoted: no release");
        s = r6_state(436, 0, 0);
        CHECK(!one_admit::release_due(s, one_plan::plan_reserve_fall(s, 1, 1)), "free 436, no stage: all slabs promoted: no release");
        s = r6_state(277, 57, 32);
        s.v_clean_b = 400 * MiB;   // 400 - 183.8 = 216.2 passes the budget rule; 216.2 - 236.0 = -19.8 is below the reserve 96: the BUDGET rule stops slab 0
        CHECK(!one_admit::release_due(s, one_plan::plan_reserve_fall(s, 1, 1)), "the budget rule stops slab 0 (v_clean 400): no release (it would not help)");
        s = r6_state(277, 57, 32); s.queue_depth = 2;
        CHECK(!one_admit::release_due(s, one_plan::plan_reserve_fall(s, 1, 1)), "queue_depth 2 (held): no release");
        s = r6_state(277, 57, 32);
        for (auto& x : s.slabs) x.state = one_plan::kResident;
        CHECK(!one_admit::release_due(s, one_plan::plan_reserve_fall(s, 1, 1)), "no demoted slab: no release"); }
    {   one_plan::ReserveOut a, b;
        a.n_promote = 1; b.n_promote = 2;
        CHECK(one_admit::more_promotes(a, b).n_promote == 2, "the second plan promotes 2, the first 1: the second");
        b.n_promote = 1;
        CHECK(one_admit::more_promotes(a, b).n_promote == 1 && !one_admit::more_promotes(a, b).free_t1stage, "equal: the first plan");
        b.n_promote = 0;
        CHECK(one_admit::more_promotes(a, b).n_promote == 1, "the second plan promotes less: the first");
        b.n_promote = 2; b.held = true;
        CHECK(one_admit::more_promotes(a, b).n_promote == 1, "the second plan is held: the first"); }
    // the plan after the release: the numbers of change 3 against the card of rehearsal 6 (free 277 before, 404 after a release that gives 127 MiB)
    {   one_plan::ReserveState s = r6_state(277, 0, 32);   // step_move 0 (change 2)
        const one_plan::ReserveOut first = one_plan::plan_reserve_fall(s, 1, 1);
        s.free_b = mib_b(404);   // the card after the release gave 127 MiB back
        const one_plan::ReserveOut second = one_plan::plan_reserve_fall(s, 1, 1);
        CHECK(first.n_promote == 1 && second.n_promote == 2 && one_admit::more_promotes(first, second).n_promote == 2, "free 277 then 404 after the release: the plan after it brings back both slabs"); }
    // change 4: the numbers that decide (new fields at the end of the fall line)
    {   const std::string t = one_admit::fall_trace_tail(404.5, 277.0, 281.2, 405.0, 14, 0, 1);
        CHECK(t == "; free_before_prune 404.5 MiB free_after_prune 277.0 MiB free_after_shrink 281.2 MiB free_after_release 405.0 MiB graphs_before 14 graphs_after 0 stage_credit 1", "the trace tail: the 3 free values, the release value, the graph counts and the stage credit");
        const std::string u = one_admit::fall_trace_tail(1.0, 2.0, 3.0, -1.0, 5, 4, 0);
        CHECK(u.find("free_after_release -") != std::string::npos && u.find("stage_credit 0") != std::string::npos, "no release: the value is a dash"); }
}

// ---------------------------------------------------------------------------------------------------------------------------- case 10 (FIX-DSPARK-RES Part A: kind helper, uniform rows, STATE/log visibility, equal bytes on DS & Q4)
static void case10(const std::string& d, const std::string& tree) {
    clear_env();
    // 1. Direct helper tests: absent, empty, none, off -> plain; set -> <key>.<kind>; strict invalid suffixed key -> full key name
    {
        strata_oc_facts f; strata_oc_facts_init(&f);
        put(&f, "pair.reserve.base_mib", 96);
        put(&f, "pair.reserve.base_mib.dspark", 136);
        put(&f, "pair.reserve.slot_mib.lookup", 224);
        put(&f, "pair.reserve.slot_mib", 208);
        double v = 0.0; char used[128] = {0};
        CHECK(strata_oc_get_dbl_for_drafter(&f, "pair.reserve.base_mib", &v, used, sizeof used) == 1 && v == 96.0 && !std::strcmp(used, "pair.reserve.base_mib"), "helper absent m.drafter.kind -> plain key");
        strata_oc_set(&f, "m.drafter.kind", "");
        CHECK(strata_oc_get_dbl_for_drafter(&f, "pair.reserve.base_mib", &v, used, sizeof used) == 1 && v == 96.0 && !std::strcmp(used, "pair.reserve.base_mib"), "helper empty m.drafter.kind -> plain key");
        strata_oc_set(&f, "m.drafter.kind", "none");
        CHECK(strata_oc_get_dbl_for_drafter(&f, "pair.reserve.base_mib", &v, used, sizeof used) == 1 && v == 96.0 && !std::strcmp(used, "pair.reserve.base_mib"), "helper none m.drafter.kind -> plain key");
        strata_oc_set(&f, "m.drafter.kind", "off");
        CHECK(strata_oc_get_dbl_for_drafter(&f, "pair.reserve.base_mib", &v, used, sizeof used) == 1 && v == 96.0 && !std::strcmp(used, "pair.reserve.base_mib"), "helper off m.drafter.kind -> plain key");
        strata_oc_set(&f, "m.drafter.kind", "dflash2");
        CHECK(strata_oc_get_dbl_for_drafter(&f, "pair.reserve.base_mib", &v, used, sizeof used) == 1 && v == 96.0 && !std::strcmp(used, "pair.reserve.base_mib"), "helper dflash2 without suffix -> plain key");
        strata_oc_set(&f, "m.drafter.kind", "dspark");
        CHECK(strata_oc_get_dbl_for_drafter(&f, "pair.reserve.base_mib", &v, used, sizeof used) == 1 && v == 136.0 && !std::strcmp(used, "pair.reserve.base_mib.dspark"), "helper dspark -> pair.reserve.base_mib.dspark");
        CHECK(strata_oc_get_dbl_for_drafter(&f, "pair.reserve.slot_mib", &v, used, sizeof used) == 1 && v == 208.0 && !std::strcmp(used, "pair.reserve.slot_mib"), "helper dspark falls back cleanly when suffix absent");
        strata_oc_set(&f, "pair.reserve.base_mib.dspark", "bad_nan");
        CHECK(strata_oc_get_dbl_for_drafter(&f, "pair.reserve.base_mib", &v, used, sizeof used) == -1 && !std::strcmp(used, "pair.reserve.base_mib.dspark"), "helper invalid suffixed row returns -1 and full key name");
        strata_oc_facts_free(&f);
    }

    // 2. Uniformity across pair.reserve.* & m.reserve.* (not pc.gpu.alloc_gran_mib) + strict fault names <key>.<kind>
    {
        strata_oc_facts f; strata_oc_facts_init(&f);
        Rows r; r.base = 96; r.slot = 208; fill(&f, r);
        strata_oc_set(&f, "m.drafter.kind", "dspark");
        put(&f, "pair.reserve.slot_mib.dspark", 240);
        put(&f, "m.reserve.t1_stage_mib.dspark", 40);
        put(&f, "pair.reserve.base_mib_mod_floor.dspark", 64);
        put(&f, "pc.gpu.alloc_gran_mib.dspark", 64);   // PC fact must NOT use drafter kind suffix
        one_reserve_rows rr; std::memset(&rr, 0, sizeof rr);
        FILE* lg = std::tmpfile();
        const int rc = one_reserve_rows_load(&f, &rr, lg);
        CHECK(rc == 0 && rr.slot == 240 && rr.t1_stage == 40 && rr.mod_floor == 64 && rr.gran == 8,
              "uniform reserve load reads suffixed pair.reserve.* and m.reserve.*, keeps pc.gpu.alloc_gran_mib plain");
        CHECK(has(rr.kind_rows, "pair.reserve.slot_mib.dspark") && has(rr.kind_rows, "m.reserve.t1_stage_mib.dspark") &&
              has(rr.kind_rows, "pair.reserve.base_mib_mod_floor.dspark"),
              "kind_rows lists all active suffixed reserve rows");
        strata_oc_set(&f, "m.reserve.drafter_kv_step_mib.dspark", "-5");
        FILE* lg2 = std::tmpfile();
        const int badrc = one_reserve_rows_load(&f, &rr, lg2);
        const std::string err = slurp(lg2);
        std::fclose(lg); std::fclose(lg2);
        CHECK(badrc == -1 && has(err, "m.reserve.drafter_kv_step_mib.dspark"),
              "invalid suffixed row faults with full key m.reserve.drafter_kv_step_mib.dspark");
        strata_oc_facts_free(&f);
    }

    // 3. Real DS and Q4 data files with no kind row: print before/after reserve values (equal with no kind row)
    {
        const std::string D = tree + "/engine/data/one/";
        const std::string Q4M = tree + "/engine/src/qwen4/gen/qwen4.model-facts.txt";
        struct Fam { const char* name; std::string model; std::string pair; const char* want_src; long long want_mib; };
        const Fam fams[] = {
            {"ds", D + "gen/ds.model-facts.txt", D + "pair-msi-stealth16-a1vig-ds.txt", "auto:pc.gpu.reserve_boot_mib", 64},
            {"q4", Q4M, D + "pair-msi-stealth16-a1vig-q4.txt", "auto:pc.gpu.reserve_boot_mib", 64}
        };
        wr(d + "/pc10.txt", "pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n");
        for (const Fam& fm : fams) {
            long long mib[2] = {-1, -1};
            const char* kinds[2] = {"none", "dspark"};
            for (int i = 0; i < 2; ++i) {
                strata_oc_facts f; strata_oc_facts_init(&f);
                strata_oc_load_three(&f, (d + "/pc10.txt").c_str(), fm.model.c_str(), fm.pair.c_str(), stderr);
                strata_oc_set(&f, "m.drafter.kind", kinds[i]);
                long long b = 0; const char* src = nullptr;
                const int r = one_reserve_bytes(&f, 1, 32768, 0, 0, 0, 1, 0, &b, &src, stderr);
                mib[i] = (r == 0) ? (b >> 20) : -1;
                CHECK(r == 0 && src != nullptr && !std::strcmp(src, fm.want_src) && mib[i] == fm.want_mib,
                      (std::string("real ") + fm.name + " (" + kinds[i] + ") keeps equal reserve without kind rows").c_str());
                strata_oc_facts_free(&f);
            }
            std::printf("  family=%s reserve none=%lld MiB dspark=%lld MiB (equal with no kind row)\n", fm.name, mib[0], mib[1]);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 4) return 64;
    const std::string d = argv[1], tree = argv[2];
    ::mkdir(d.c_str(), 0755);
    case1();
    case2();
    case3(d);
    case4();
    case5(d, tree);
    case6(d, argv[3]);
    case7();
    case8();
    case9();
    case10(d, tree);
    std::printf(fails == 0 ? "PASS dyn_reserve_test: 0 fault(s)\n" : "FAIL dyn_reserve_test: %d fault(s)\n", fails);
    return fails == 0 ? 0 : 1;
}
