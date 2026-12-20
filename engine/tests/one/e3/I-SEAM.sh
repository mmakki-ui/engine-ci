#!/bin/bash
# I-SEAM.sh - unit U2 I-SEAM (RULING-GENERATE-ILOOP.md 2.2 and 2.3 row U2): host test of engine/src/inkling2/ink_one_seam.h, the seam between the Inkling2 main and the ONE main. ASD-STE100.
# Needs g++ only (no CUDA, no model, no card, no box; a stub header stands in for cuda_runtime.h; the build defines INK_ONE_LOOP). Prints PASS I-SEAM and exits 0, or prints the failed check and exits 1.
# Part 1 (the driver, a stub backend behind the seam): the h1 truth table (row 0/1 x adaptive 0/1, no row, a bad row); the Cfg fill (kv_slot_bytes = bytes per position x context, the spec row kv above 0,
#   max_verify_slots 1, one init only); a missing serve row stops the start with its name before the backend init, and the start form exits 2 (a second process); loader_rows reach the facts file;
#   the argument list of strata_one_main; the rows 25, 26, 27 reach the backend through the REAL core Keep (each once: read_fed, first_step, reuse, a swap); the swap calls; the draft hooks; dev_read; open_reader.
# Part 2 (failing first): ONE_SEAM_SRC with a path that does not exist fails at once; each mutation of a scratch copy of the header must make the driver fail (at most ISEAM_JOBS = 2 builds at one time).
# Part 3: the REAL one main (src/one/one_main.cpp) is built with the 3 symbols of the seam (INK_ONE_SEAM_SYMBOLS) and the stub backend, and runs --check on the REAL Inkling2 data files:
#   the logits row is 200058 wide, stop_ids is 2 (the loader rows eos and eot are in the facts), card_tok comes from the row.
# U2b PORT-BIND (RULING-ISEAM-HOLES.md): the binds of the rows 24 to 27 go through the port call serve_bind of the family (T6, T7, T9: no Seam::bind by hand); T9 also checks the wrong calls, the adaptive rule and the 4 data
#   rows of the real pair file; T8 checks the 4 reading calls of the inert reader; part 3 runs a GEN request of 600 tokens on the real one main (ONE pfx_rung(0,512) reaches the backend) and one mutation
#   (the seam does not set serve_bind); the last rules check the 4 rows and the pin of DATA.SHA256.
# U14 I-SER (RULING-L-DPSSER.md 3 U14): the driver runs with INK_DPSSER=1, so each start of the driver (stub backend, MSF off, 2 sessions) is a start in the one-slot form. T12 checks the 2 rows of the serial slice: the truth table of
#   sched_rows_from (the old test of ink_serve.h:1090: switch, backend MSF, P above 1; the policy row; the slice switch over the row; bad rows), the rows that Seam::start computes after init, and the pair file copy that run_main
#   writes (the original rows + the 2 effective rows; STRATA_ONE_PAIR names it). Part 3 runs the REAL one main on it (STATE group sched). The last rules check the 2 rows in the real pair file and the pins.
# U-WRAP (ID-3, RULING-ID3-UNITS.md 4.2): T7 and T9 check the hooks bind, ready, resident, read_end (no forest_pick); T18 checks S1 (the effective rows pair.sched.keep and pair.draft.forest in the pair file copy, only with MSF on)
#   and S2 (Cfg::draft_ok = draft_on, dspark.present, dspark_ready, adl_drafts_ok); the last rules check the 4 rows pair.draft.* of the real pair file.
# U8-B: T10 and T10b check the read chunk of the core against the chunk that the runner gave the core at init (else opts.chunk); the last rules check that the card backend still gives it.
# ONE_SEAM_SRC (default src/inkling2/ink_one_seam.h): the file under test.
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
SRC=${ONE_SEAM_SRC:-$S/src/inkling2/ink_one_seam.h}
W=$(mktemp -d "${TMPDIR:-/tmp}/i_seam.XXXXXX")
trap 'rm -rf "$W"' EXIT
fail() { echo "FAIL I-SEAM: $*"; exit 1; }
[ -f "$SRC" ] || fail "$SRC does not exist"
INC="-I$S/src/inkling2 -I$S/src -I$S/include -I$S/tests/one/stub"
FL="-std=c++17 -O0 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-format-truncation -pthread -DINK_ONE_LOOP"

# ---------------------------------------------------------------- the stub backend (a header for both drivers)
cat > "$W/stub.h" <<'EOT'
#pragma once
#include "ink_one_seam.h"
#include <cstdio>
#include <cstring>
#include <regex>
#include <string>
#include <unistd.h>
#include <vector>
struct Stub : ink2::InkBackend {
    mutable std::vector<std::string> log;
    bool init_ok = true, rung_ok = true, can_unpark_ok = true, restore_ok = true, swap_ok = true, vram_ok = true;
    size_t bpp = 1000;
    int eff_after_init = 0;           // effective_max_ctx(): 0 before init (as the CUDA backend), this value after init (0 = the backend gives none)
    bool inited = false;
    int run_chunk = 0;                // U8-B: the chunk that the runner gives the core at init, as ink_runner.cuh "one_sched_run_chunk_ref() = chunk" (0 = a backend with no such runner)
    int image_pos = 4;                // the position of the one image that pfx_rung left
    double vfree = 12000.0, vtot = 16000.0;
    bool msf = false;                 // U14: msf_active() of the backend
    ink2::BackendStats bst;
    void note(const std::string& s) const { log.push_back(s); }
    int count(const std::string& pre) const { int c = 0; for (const auto& s : log) if (s.compare(0, pre.size(), pre) == 0) ++c; return c; }
    std::string find(const std::string& pre) const { for (const auto& s : log) if (s.compare(0, pre.size(), pre) == 0) return s; return ""; }
    const char* backend_name() const noexcept override { return "stub"; }
    std::string device_info() const override { return "stub"; }
    ink2::BackendStats stats() const override { return bst; }
    bool init(const ink2::InkModelFile&, const ink2::BackendOpts&, std::string& err) override { note("init"); if (!init_ok) err = "init-failed"; else { inited = true; one_sched_run_chunk_ref() = run_chunk; } return init_ok; }
    int effective_max_ctx() const override { return inited ? eff_after_init : 0; }
    bool msf_active() const override { return msf; }
    bool alloc_slot(int slot, int ctx, ink2::KvDtype, std::string&) override { note("alloc(" + std::to_string(slot) + "," + std::to_string(ctx) + ")"); return true; }
    void free_slot(int) override {}
    void reset_slot(int slot) override { note("reset(" + std::to_string(slot) + ")"); }
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}
    bool forward_batch(const ink2::StepBatch&, float*, ink2::TapCapture*, std::string&) override { return false; }
    void h1_set(bool) override {}
    bool h1_get(int, int32_t*, bool*) const override { return false; }
    void unload_model() override { note("unload"); }
    bool selfcheck(std::string&) override { return true; }
    size_t kv_bytes_per_position() const override { return bpp; }
    bool vram_free_mib(double* f, double* t) const override { if (!vram_ok) return false; *f = vfree; *t = vtot; return true; }
    void dpsser_bind(int slot) override { note("dpsser_bind(" + std::to_string(slot) + ")"); }
    bool ds_ready = false;            // U-WRAP: dspark_ready() of the backend
    bool dspark_ready() const override { return ds_ready; }
    void df2_bind_slot(int slot) override { note("df2_bind_slot(" + std::to_string(slot) + ")"); }
    void df2_read_end(int slot, int end) override { note("df2_read_end(" + std::to_string(slot) + "," + std::to_string(end) + ")"); }
    bool msf_is_resident(int slot) const override { note("msf_is_resident(" + std::to_string(slot) + ")"); return slot != 1; }
    struct FakePark : ink2::InkBackend::ParkedState {
        int pos = 0;
        explicit FakePark(int p) : pos(p) {}
        size_t bytes() const override { return static_cast<size_t>(std::max(1, pos)) * 16; }
    };
    bool can_park() const override { return true; }
    std::unique_ptr<ParkedState> park_slot(int slot, int pos) override {
        note("park_slot(" + std::to_string(slot) + "," + std::to_string(pos) + ")");
        return rung_ok ? std::unique_ptr<ParkedState>(new FakePark(pos)) : nullptr;
    }
    bool can_unpark_slot(int slot, int pos, const ParkedState& st) const override {
        auto* fp = dynamic_cast<const FakePark*>(&st);
        return can_unpark_ok && slot >= 0 && fp != nullptr && fp->pos == pos;
    }
    bool unpark_slot(int slot, int pos, ParkedState& st) override {
        note("unpark_slot(" + std::to_string(slot) + "," + std::to_string(pos) + ")");
        auto* fp = dynamic_cast<FakePark*>(&st);
        return restore_ok && fp != nullptr && fp->pos == pos;
    }
    bool swap_drafter(const std::string& path, const std::string&, double, double, std::string& out_id, std::string& err) override {
        note("swap_drafter(" + path + ")"); out_id = "fid1"; if (!swap_ok) err = "swap-failed"; return swap_ok;
    }
};
EOT

# ---------------------------------------------------------------- the driver of part 1
cat > "$W/drv.cpp" <<'EOT'
#include "stub.h"
#include <fstream>
#include <sstream>

void strata::artifact::StrataFileReader::close() {}   // link stub: the test never opens a model file
namespace strata::core { bool vmm_available() { return false; } }   // link stub: gap 4 checks vmm_available in Seam::start

static std::vector<std::string> g_main_args;
int g_main_rc = 0;
int strata_one_main(int argc, char** argv) { g_main_args.clear(); for (int i = 0; i < argc; ++i) g_main_args.push_back(argv[i]); return g_main_rc; }

static int g_fail = 0, g_ok = 0;
#define CHECK(c, m) do { if (!(c)) { ++g_fail; std::printf("FAIL %s (line %d)\n", (m), __LINE__); } else { ++g_ok; } } while (0)
#define SAY(m) std::printf("ok   %s\n", (m))
namespace sv = strata::one::serve;
using ink_one_seam::Seam;
using ink_one_seam::Start;

static std::string g_dir;
static std::string P(const char* n) { return g_dir + "/" + n; }
static bool has(const std::string& a, const std::string& b) { return a.find(b) != std::string::npos; }
static std::string slurp(const std::string& f) { std::ifstream i(f.c_str(), std::ios::binary); std::stringstream b; b << i.rdbuf(); return b.str(); }

// U2b (RULING-ISEAM-HOLES 1.2 item 7): the bind goes through the port call serve_bind of the family, as the one main calls it (no Seam::bind by hand). 0 = bound; -2 = the member is not set.
static int bind_via_port(Seam& sm, sv::Keep& k, sv::Draft& d, std::string* why = nullptr) {
    strata_family* f = sm.family();
    if (f == nullptr || f->serve_bind == nullptr) return -2;
    char w[256]; w[0] = '\0';
    const int rc = f->serve_bind(f, &k, &d, w, sizeof w);
    if (why != nullptr) *why = w;
    return rc;
}

static int call_bind(strata_family* f, void* k, void* d, char* w, size_t nw) { return f != nullptr && f->serve_bind != nullptr ? f->serve_bind(f, k, d, w, nw) : -2; }

static ink2::InkModelFile* make_model() {
    ink2::InkModelFile* mf = new ink2::InkModelFile();
    mf->m.c.vocab_unpadded = 7; mf->m.c.vocab_padded = 9; mf->m.c.eos_token_id = 11; mf->m.c.eot_token_id = 12;
    return mf;
}
static Start mk(Stub* be, ink2::InkModelFile* mf, const char* pair) {
    Start s;
    s.be = be; s.mf = mf;
    s.opts.parallel = 2; s.opts.max_ctx = 4096;
    s.profile = (new std::string(P("profile.txt")))->c_str();
    s.pair = (new std::string(P(pair)))->c_str();
    s.model_facts_base = P("base.txt");
    return s;
}

int main(int argc, char** argv) {
    g_dir = argc > 1 ? argv[1] : ".";
    const bool plain = argc > 2 && std::strcmp(argv[2], "plain") == 0;   // U-SCAP T13b: a second process with the switch unset
    if (plain) unsetenv("INK_DPSSER"); else setenv("INK_DPSSER", "1", 1);   // U14: before the first call of ink_trace::dpsser() (it is cached): each start of the driver is a start in the one-slot form (stub MSF off, 2 sessions)
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // a crash of the driver must not lose the lines before it
    if (argc > 4 && std::strcmp(argv[2], "rows") == 0) {
        std::string why;
        strata_one_facts pf;
        std::memset(&pf, 0, sizeof pf);
        if (ink_one_seam::load_pair_rows(argv[3], argv[4], &pf, &why) == 0) {
            const int rc = ink_one_port::serve_rows_from_pair(&pf, &why);
            strata_one_facts_free(&pf);
            if (rc == 0) { std::printf("ROWS_OK\n"); return 0; }
        }
        strata_one_fault(stderr, "INK_SEAM", why.c_str());
        return 2;
    }
    std::unique_ptr<ink2::InkModelFile> mf(make_model());
    if (plain) {   // T13b U-SCAP: INK_DPSSER unset: the plain case: s_cap = P; with MSF on, min(P, msf_k)
        auto scap = [&](int p, bool msf) {
            Stub be; be.msf = msf; Seam sm; std::string w; Start s = mk(&be, mf.get(), "pair_card1.txt"); s.opts.parallel = p;
            one_admit::AdmitIn x; int64_t room = 0;
            return sm.start(s, &w) == 0 && sm.dev_read(&x, &room, &w) ? x.s_cap : -1;
        };
        CHECK(scap(4, false) == 4, "T13b the switch unset, P 4: s_cap 4 (= P)");
        CHECK(scap(2, false) == 2, "T13b the switch unset, P 2: s_cap 2");
        CHECK(scap(1, false) == 1, "T13b the switch unset, P 1: s_cap 1");
        CHECK(scap(4, true) == 2, "T13b the switch unset, MSF on, K 2, P 4: s_cap 2");
        std::printf("ok   T13b plain case: s_cap = P\nDRIVER-PLAIN %d checks ok, %d failed\n", g_ok, g_fail);
        return g_fail == 0 ? 0 : 1;
    }

    // ---- T1 the h1 truth table: the row pair.serve.card_tok and the adaptive loop
    for (int card = 0; card <= 1; ++card)
        for (int adl = 0; adl <= 1; ++adl) {
            Stub be; Seam sm; std::string why;
            Start s = mk(&be, mf.get(), card ? "pair_card1.txt" : "pair_card0.txt"); s.adl = adl != 0;
            CHECK(sm.start(s, &why) == 0, "T1 start");
            CHECK(sm.cfg().h1 == (card == 1 && adl == 0), "T1 h1 = row 1 and not adaptive");
        }
    SAY("T1 h1 truth table: row 0/1 x adaptive 0/1");
    for (int adl = 0; adl <= 1; ++adl) {
        Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_ok.txt"); s.adl = adl != 0;
        CHECK(sm.start(s, &why) == 0 && !sm.cfg().h1, "T1 no row: h1 off");
    }
    {
        Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card2.txt");
        CHECK(sm.start(s, &why) == -1 && has(why, "pair.serve.card_tok") && be.count("init") == 0, "T1 a bad card_tok row names the row and stops before init");
    }
    SAY("T1 no row = off; a bad row is a start fault with its name");

    // ---- T2 the Cfg fill
    {
        Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt");
        CHECK(sm.start(s, &why) == 0, "T2 start");
        CHECK(sm.cfg().kv_slot_bytes == 4096000ull, "T2 kv_slot_bytes = bytes per position (1000) x context (4096)");
        CHECK(sm.cfg().max_verify_slots == 1, "T2 max_verify_slots 1 (one shared sconv snapshot buffer, cu:1152-1160)");
        CHECK(sm.cfg().be_ready && sm.cfg().max_ctx == 0 && sm.cfg().opts.parallel == 2, "T2 be_ready and the opts of the caller");
        CHECK(be.count("init") == 1, "T2 backend.init ran one time");
        int n = 0; strata_family* f = sm.family(); const strata_fam_state* sp = f->spec(f, &n);
        CHECK(n == 2 && std::strcmp(sp[0].name, "kv") == 0 && sp[0].bytes_slot == 4096000ull && sp[0].bytes_slot > 0, "T2 the spec row kv has the bytes of one slot, above 0");
        CHECK(sp[0].rollback == STRATA_FAM_RB_LENGTH && std::strcmp(sp[1].name, "shortconv") == 0, "T2 the spec rows kv and shortconv");
        char w[128]; strata_reader rd; std::memset(&rd, 0, sizeof rd);
        CHECK(f->open(f, &rd, w, sizeof w) == 0 && be.count("init") == 1, "T2 the port call open does not call init a second time");
        f->close(f);
        CHECK(be.count("unload") == 1, "T2 close unloads");
        CHECK(f->open(f, &rd, w, sizeof w) == 0 && be.count("init") == 2, "T2 an open after close starts the backend again");
        Stub be2; Seam sm2; Start s2 = mk(&be2, mf.get(), "pair_card1.txt"); s2.max_ctx = 1000; s2.max_verify_slots = 2; be2.bpp = 7;
        CHECK(sm2.start(s2, &why) == 0 && sm2.cfg().kv_slot_bytes == 7000ull && sm2.cfg().max_verify_slots == 2 && sm2.cfg().max_ctx == 1000, "T2 the context of the caller and a verify limit of the caller");
        Stub be3; Seam sm3; Start s3 = mk(&be3, mf.get(), "pair_card1.txt"); be3.bpp = 0;
        CHECK(sm3.start(s3, &why) == 0 && sm3.cfg().kv_slot_bytes == 0ull, "T2 a backend with no value gives 0 (not known)");
    }
    SAY("T2 Cfg fill: kv_slot_bytes, the spec row kv, max_verify_slots 1, one init, be_ready");

    // ---- T2b the effective context is read AFTER init (report ILOOP-U4-r0.md finding 2): the stub gives 0 before init and 3000 after it (cfg 4096)
    {
        Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt"); be.eff_after_init = 3000; s.max_ctx = 4096;
        CHECK(be.effective_max_ctx() == 0, "T2b the stub gives 0 before init");
        CHECK(sm.start(s, &why) == 0, "T2b start");
        CHECK(be.effective_max_ctx() == 3000, "T2b the stub gives 3000 after init");
        CHECK(sm.cfg().kv_slot_bytes == 3000000ull, "T2b kv_slot_bytes = bytes per position (1000) x the effective context after init (3000), not the cfg value (4096)");
        CHECK(sm.cfg().max_ctx == 3000, "T2b Cfg::max_ctx is the effective context (3000)");
        const std::vector<std::string> a = sm.main_args({"a.gguf"}, "F.txt");
        CHECK(a.size() == 9 && a[7] == "--max-context" && a[8] == "3000", "T2b --max-context is 3000");
        Stub bz; Seam sz; Start sz0 = mk(&bz, mf.get(), "pair_card1.txt"); sz0.max_ctx = 0; bz.eff_after_init = 3000;
        CHECK(sz.start(sz0, &why) == 0 && sz.cfg().kv_slot_bytes == 3000000ull && sz.cfg().max_ctx == 3000, "T2b the effective context also wins when the caller gives no context (0)");
        Stub bn; Seam sn; Start sn0 = mk(&bn, mf.get(), "pair_card1.txt"); sn0.max_ctx = 1000; bn.eff_after_init = 0;
        CHECK(sn.start(sn0, &why) == 0 && sn.cfg().kv_slot_bytes == 1000000ull && sn.cfg().max_ctx == 1000, "T2b a backend with no effective context (0 after init) keeps the value of the caller (1000)");
    }
    SAY("T2b the effective context is read after init: kv_slot_bytes, Cfg::max_ctx and --max-context use 3000 (cfg 4096)");

    // ---- T10 (U8 SEAM-ROWS, ILOOP-GROUP-r0-opus 1 (c)): the read chunk of the core (the switch STRATA_ONE_READ_CHUNK, else the row pair.serve.read_chunk) must not be above the chunk of the backend.
    // U8-B: the chunk of the backend is the chunk that its runner gave the core at init, else opts.chunk (the stub gives 0 here). A start fault with the name of both values, after init and before the wrap.
    {
        unsetenv("STRATA_ONE_READ_CHUNK");
        { Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt"); CHECK(s.opts.chunk == 512, "T10 the default chunk of the backend is 512"); CHECK(sm.start(s, &why) == 0, "T10 row 512 and chunk 512 (the border) start"); }
        { Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt"); s.opts.chunk = 511;
          CHECK(sm.start(s, &why) == -1 && has(why, "read chunk") && has(why, "512") && has(why, "511") && has(why, "pair.serve.read_chunk") && be.count("init") == 1 && sm.family() == nullptr, "T10 row 512 above the backend chunk 511: a start fault that names both values and the row, no wrap"); }
        { Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_chunk1024.txt");
          CHECK(sm.start(s, &why) == -1 && has(why, "1024") && has(why, "512") && be.count("init") == 1 && sm.family() == nullptr, "T10 row 1024 above the backend chunk 512: a start fault, no wrap"); }
        { Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_nochunk.txt"); s.opts.chunk = 64; CHECK(sm.start(s, &why) == 0, "T10 no row and no switch: no check here (the core reads m.reserve.m_forest_cap)"); }
        setenv("STRATA_ONE_READ_CHUNK", "1024", 1);
        { Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt");
          CHECK(sm.start(s, &why) == -1 && has(why, "STRATA_ONE_READ_CHUNK") && has(why, "1024") && be.count("init") == 1 && sm.family() == nullptr, "T10 the switch 1024 wins over the row 512 and is above the backend chunk: a start fault that names the switch"); }
        setenv("STRATA_ONE_READ_CHUNK", "64", 1);
        { Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_chunk1024.txt"); CHECK(sm.start(s, &why) == 0, "T10 the switch 64 wins over the row 1024: it fits the backend chunk 512"); }
        unsetenv("STRATA_ONE_READ_CHUNK");
    }
    SAY("T10 the read chunk of the core (switch, else row) above the chunk of the backend is a start fault before the wrap; at the border it starts");

    // ---- T10b (U8-B, KITG2-r0-opus 1.2 LIMIT): the check reads the EFFECTIVE chunk, not opts.chunk. The values are real forms of ink_cuda_backend.cu "eff_chunk", which runner_->init gets:
    // 256 = e2z_chunk (MSF2, INK_MSF2_E2ZERO=1, FP8 KV), 512 = BackendOpts::chunk (ink_backend.h:21), 1024 = chunk x run width 2 (strata_sweep_chunk, one/core/one_layer_sweep.hpp:83-97).
    {
        unsetenv("STRATA_ONE_READ_CHUNK");
        one_sched_run_chunk_ref() = 0;   // as a fresh process: no runner gave a value
        { Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt"); be.run_chunk = 256;
          CHECK(one_sched_run_chunk_ref() == 0 && s.opts.chunk == 512, "T10b before init: no chunk of a runner; opts.chunk is 512");
          CHECK(sm.start(s, &why) == -1 && has(why, "read chunk") && has(why, "512") && has(why, "256") && has(why, "pair.serve.read_chunk") && be.count("init") == 1 && sm.family() == nullptr, "T10b row 512, opts.chunk 512, chunk of the runner 256: a start fault that names both values"); }
        { Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt"); be.run_chunk = 512; CHECK(sm.start(s, &why) == 0, "T10b row 512 and chunk of the runner 512 (the border) start"); }
        { Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_chunk1024.txt"); be.run_chunk = 1024; CHECK(sm.start(s, &why) == 0, "T10b row 1024, opts.chunk 512, chunk of the runner 1024: the buffers hold it, start"); }
        setenv("STRATA_ONE_READ_CHUNK", "256", 1);
        { Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt"); be.run_chunk = 256; CHECK(sm.start(s, &why) == 0, "T10b the switch 256 and chunk of the runner 256: start"); }
        unsetenv("STRATA_ONE_READ_CHUNK");
        one_sched_run_chunk_ref() = 0;
    }
    SAY("T10b the check reads the chunk that the runner got at init (256, 512, 1024), not opts.chunk");

    // ---- T11 (U8 SEAM-ROWS, ILOOP-GROUP-r0-opus 1 (h)): ONE stderr line "[ink-seam] kv_dtype=<fp16|fp8|k8v8|k8v4>" after init. The kit (b3a_gate.py pair_info) reads it with re.search(r"kv_dtype=(\w+)", the .err files).
    {
        const ink2::KvDtype kd[4] = {ink2::KvDtype::FP16, ink2::KvDtype::FP8_E4M3, ink2::KvDtype::K8V8, ink2::KvDtype::K8V4};
        const char* nm[4] = {"fp16", "fp8", "k8v8", "k8v4"};
        for (int i = 0; i < 4; ++i) {
            Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt"); be.bst.kv_dtype = kd[i];
            std::fflush(stderr); const int saved = dup(2); std::FILE* tf = std::tmpfile(); dup2(fileno(tf), 2);
            const int rc = sm.start(s, &why);
            std::fflush(stderr); dup2(saved, 2); close(saved);
            std::rewind(tf); std::string cap; char buf[512]; size_t n; while ((n = std::fread(buf, 1, sizeof buf, tf)) > 0) cap.append(buf, n); std::fclose(tf);
            size_t lines = 0, pos = 0; while ((pos = cap.find("[ink-seam] kv_dtype=", pos)) != std::string::npos) { ++lines; ++pos; }
            std::smatch m; const bool found = std::regex_search(cap, m, std::regex("kv_dtype=(\\w+)"));
            CHECK(rc == 0 && lines == 1 && found && m[1].str() == nm[i] && has(cap, std::string("[ink-seam] kv_dtype=") + nm[i] + "\n"), "T11 one stderr line [ink-seam] kv_dtype=<value> that the pattern of pair_info reads");
        }
        Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt"); be.init_ok = false;
        std::fflush(stderr); const int saved = dup(2); std::FILE* tf = std::tmpfile(); dup2(fileno(tf), 2);
        const int rc = sm.start(s, &why);
        std::fflush(stderr); dup2(saved, 2); close(saved);
        std::rewind(tf); std::string cap; char buf[512]; size_t n; while ((n = std::fread(buf, 1, sizeof buf, tf)) > 0) cap.append(buf, n); std::fclose(tf);
        CHECK(rc == -1 && !has(cap, "[ink-seam] kv_dtype="), "T11 a failed init prints no kv_dtype line (the value is read after init)");
    }
    SAY("T11 ONE stderr line [ink-seam] kv_dtype=<fp16|fp8|k8v8|k8v4> after init; the pattern of pair_info reads the value; a failed init prints none");

    // ---- T3 a missing serve row: the start stops with the name of the row, before the backend init
    {
        const char* rows[9] = {"top_k_cap", "finite_stride", "loop_min_len", "loop_max_period", "loop_short_period", "loop_short_reps", "loop_long_reps", "top_k_default", "last_n_default"};
        for (int i = 0; i < 9; ++i) {
            Stub be; Seam sm; std::string why;
            const std::string f = std::string("pair_no_") + rows[i] + ".txt";
            Start s = mk(&be, mf.get(), f.c_str());
            CHECK(sm.start(s, &why) == -1, "T3 the start fails");
            CHECK(has(why, std::string("pair.serve.") + rows[i]), "T3 the fault names the missing row");
            CHECK(be.count("init") == 0, "T3 no backend init before the rows");
        }
        Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "no_such_pair.txt");
        CHECK(sm.start(s, &why) == -1 && has(why, "pair file") && be.count("init") == 0, "T3 an unreadable pair file is a start fault");
        strata_one_facts pf;
        CHECK(ink_one_seam::load_pair_rows("", "", &pf, &why) == -1 && has(why, "STRATA_ONE_PAIR"), "T3 no file names: the fault names the variable");
    }
    SAY("T3 a missing serve row stops the start with its name (9 cases), before init");

    // ---- T4 the loader rows (eos, eot) go into boot_facts in memory for the one main
    {
        Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt");
        CHECK(sm.start(s, &why) == 0, "T4 start for boot_facts");
        const char* veos = strata_one_get_any(sm.boot_facts(), "m.eos_token_id");
        const char* veot = strata_one_get_any(sm.boot_facts(), "m.eot_token_id");
        CHECK(veos != nullptr && std::string(veos) == "11" && veot != nullptr && std::string(veot) == "12",
              "T4 boot_facts holds m.eos_token_id 11 and m.eot_token_id 12");
        CHECK(sm.family() != nullptr && sm.family()->boot_facts == sm.boot_facts(), "T4 strata_family::boot_facts points to boot_facts");
    }
    SAY("T4 loader_rows: m.eos_token_id and m.eot_token_id go in memory through strata_family::boot_facts");

    // ---- T5 the argument list of strata_one_main
    {
        Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt");
        CHECK(sm.start(s, &why) == 0, "T5 start");
        const std::vector<std::string> a = sm.main_args({"a.gguf", "b.gguf"}, "F.txt", {"--check"});
        const char* want[] = {"strata-one", "--model", "a.gguf", "--model", "b.gguf", "--model-facts", "F.txt", "--max-slots", "2", "--max-context", "4096", "--check"};
        bool eq = a.size() == sizeof(want) / sizeof(want[0]);
        for (size_t i = 0; eq && i < a.size(); ++i) eq = a[i] == want[i];
        CHECK(eq, "T5 the argument list");
        g_main_rc = 5;
        CHECK(sm.run_main({"a.gguf"}) == 5, "T5 run_main returns the exit code of the one main");
        CHECK(g_main_args.size() == 9 && g_main_args[2] == "a.gguf" && g_main_args[4] == P("base.txt"), "T5 the main got the list with model_facts_base");
        g_main_args.clear(); g_main_rc = 0;
    }
    SAY("T5 the argument list and run_main");

    // ---- T6 rows 25, 26, 27 on the KEEP calls, with the REAL core Keep
    {
        Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt");
        s.swap_drafter_on = true;
        s.model_open = [](const std::string&, std::string&) { return true; }; s.model_close = [] {};
        CHECK(sm.start(s, &why) == 0, "T6 start");
        strata_family* fam = sm.family();
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = 7; sc.max_ctx = 4096; sc.chunk = 8; sc.hidden = 4;
        sv::Step step(fam, out, lg, sc);
        sv::Commands cmds(slots, fam, out, lg, 4096);
        sv::Draft draft(step, fam, out, lg);
        sv::Keep keep(slots, fam, out, lg);
        sv::KeepConfig kc; kc.pfx_step = 4; kc.pfx_rungs = 3; kc.pfx_tail = 2; kc.pfx_keep_max = 3; kc.pfx_budget_b = 64ull << 20; kc.max_defer = 2;
        CHECK(keep.init(kc, &why), "T6 keep init");
        CHECK(bind_via_port(sm, keep, draft) == 0, "T6 serve_bind (the port call of the family) binds the Keep and the Draft");
        CHECK(keep.park.port_ready(), "T6 serve_bind binds Wrap::park_port() into core ParkStore");
        keep.bind_park_share(keep.cfg.pfx_keep_max, keep.cfg.pfx_budget_b);
        CHECK(static_cast<bool>(keep.share.keep) && static_cast<bool>(keep.share.adopt) && static_cast<bool>(keep.share.reset) && static_cast<bool>(keep.share.drop), "T6 the 4 Share calls are set via core bind_park_share");
        // request A on slot 0: the first chunk limit saves the rung via ParkPort::park (InkBackend::park_slot)
        sv::Req& a = slots[0];
        a.slot = 0; a.active = true; a.prompt_len = 20; a.prompt_ids.clear();
        for (int i = 0; i < 20; ++i) a.prompt_ids.push_back(i);
        keep.started(a, 0);
        CHECK(a.pfx_pending, "T6 started: the shared start is pending");
        keep.first_step(slots, 1, 0);
        CHECK(be.count("park_slot") == 0 && be.count("unpark_slot") == 0 && keep.park.shared_count() == 0, "T6 first read has no stored shared start yet");
        a.prefill_pos = 4;
        keep.read_fed(a, 4, 1);
        CHECK(be.count("park_slot") == 1 && be.find("park_slot") == "park_slot(0,4)" && keep.park.shared_count() == 1, "T6 KEEP-ONE stage 4: park_slot(0,4) once, on the KEEP call keep");
        a.prefill_pos = 5;   // not a chunk limit: no second rung
        keep.read_fed(a, 1, 1);
        CHECK(be.count("park_slot") == 1, "T6 no rung off the chunk limit (the core rule)");
        a.active = false;
        // request B on slot 1: the same first 8 tokens: core strata_pfx_find chooses 4 and calls ParkPort::unpark (InkBackend::unpark_slot)
        sv::Req& b = slots[1];
        b.slot = 1; b.active = true; b.prompt_len = 12; b.prompt_ids.clear();
        for (int i = 0; i < 8; ++i) b.prompt_ids.push_back(i);
        for (int i = 0; i < 4; ++i) b.prompt_ids.push_back(900 + i);
        keep.started(b, 0);
        keep.first_step(slots, 1, 1);
        CHECK(be.count("unpark_slot") == 1 && be.find("unpark_slot") == "unpark_slot(1,4)", "T6 KEEP-ONE stage 4: unpark_slot(1,4) once, on the KEEP call adopt");
        CHECK(b.prefill_pos == 4 && b.cur_pos == 4 && b.pfx_tokens == 4 && b.cached_prefix.size() == 4, "T6 the request starts at the position of the image");
        CHECK(be.count("park_slot") == 1 && be.count("unpark_slot") == 1, "T6 park_slot and unpark_slot each hit once");
        b.active = false;
        // reset: the core resets a slot that starts again (reuse -> reset_slot -> share.reset); core shared starts stay intact across slot resets
        {
            Stub be2; Seam sm2; Start s2 = mk(&be2, mf.get(), "pair_card1.txt");
            CHECK(sm2.start(s2, &why) == 0, "T6 start 2");
            sv::Slots sl2(2, 42); sv::Keep k2(sl2, sm2.family(), out, lg); CHECK(k2.init(kc, &why), "T6 keep init 2");
            sv::Step st2(sm2.family(), out, lg, sc); sv::Draft dr2(st2, sm2.family(), out, lg);
            CHECK(bind_via_port(sm2, k2, dr2) == 0, "T6 serve_bind 2");
            k2.bind_park_share(k2.cfg.pfx_keep_max, k2.cfg.pfx_budget_b);
            sv::Req& r = sl2[0]; r.slot = 0; r.active = true; r.prompt_len = 20; for (int i = 0; i < 20; ++i) r.prompt_ids.push_back(i);
            k2.started(r, 0); k2.first_step(sl2, 1, 0);
            r.cached_prefix.clear();
            CHECK(k2.reuse(r) == 0, "T6 reuse gives 0 (nothing to reuse)");
            CHECK(be2.count("reset(0)") >= 1, "T6 the family slot reset ran");
        }
        // HS-3: the swap of the MODEL is the one main's (e2/SWAP-INK.sh runs it end to end with the real main: A -> B -> A, the 3 refusals, the rollback, the second serve_bind and the shared start after it).
        // Here: the 3 things that the seam gives the family for it. probe_file stands only when the Start has model_probe; the open after a close opens the file that open_reader got; the Keep has no model swap call.
        CHECK(keep.park.shared_count() == 1, "T6 the kept shared start stands before drop");
        CHECK(sm.family()->probe_file == nullptr, "T6 a Start with no model_probe: the family has no probe_file");
        int model_opens = 0, model_closes = 0, probes = 0; std::string opened, probed;
        Stub be4; Seam sm4; Start s4 = mk(&be4, mf.get(), "pair_card1.txt"); s4.swap_drafter_on = true;
        s4.model_open = [&](const std::string& p, std::string& e) { ++model_opens; opened = p; if (p == "fail.gguf") { e = "open-failed"; return false; } return true; };
        s4.model_close = [&] { ++model_closes; };
        s4.model_probe = [&](const std::string& p, ink2::InkModelFile&, std::string& e) { ++probes; probed = p; if (p == "nofile.gguf") { e = "probe-cannot-read"; return false; } return true; };
        CHECK(sm4.start(s4, &why) == 0, "T6 start 4");
        strata_family* f4 = sm4.family();
        CHECK(f4->probe_file != nullptr, "T6 a Start with model_probe: the family has probe_file");
        {
            strata_reader rd; std::string rwhy; char w[200] = ""; strata_one_facts of = {nullptr, 0, 0};
            const char* sh1[1] = {"nofile.gguf"};
            CHECK(f4->probe_file(f4, sh1, 1, &of, w, sizeof w) == -1 && std::strcmp(w, "probe-cannot-read") == 0 && probes == 1 && be4.count("unload") == 0 && model_opens == 0, "T6 probe_file: a file that cannot be read is refused with its text, and the model that runs is not touched");
            strata_one_facts_free(&of);
            CHECK(Seam::open_reader({"m2.gguf"}, &rd, &rwhy) == 0, "T6 open_reader names the file of the next open");
            f4->close(f4);
            CHECK(be4.count("unload") == 1 && model_opens == 0, "T6 close: the backend unloads");
            w[0] = '\0';
            CHECK(f4->open(f4, &rd, w, sizeof w) == 0 && model_closes == 1 && model_opens == 1 && opened == "m2.gguf" && be4.count("init") == 2, "T6 open after a close: the old file closes, m2.gguf opens, the backend inits again");
            Seam::open_reader({"fail.gguf"}, &rd, &rwhy);
            f4->close(f4);
            CHECK(f4->open(f4, &rd, w, sizeof w) == -1 && has(std::string(w), "open-failed") && model_opens == 2 && be4.count("init") == 2, "T6 open after a close: a file that does not open gives its text and no init");
        }
        keep.share.drop();   // the one main calls this at a model swap (the old private swap reached it through the idle hook)
        CHECK(keep.park.shared_count() == 0, "T6 the KEEP call drop empties the core shared-start store (the one main calls it at a swap)");
        // the drafter swap and the busy answer; and the commands are OFF when the switch is off
        std::string text, err;
        CHECK(static_cast<bool>(keep.swap.run_drafter) && keep.swap.run_drafter(9.0, text) && text == "drafter fid1" && be.count("swap_drafter(") == 1, "T6 run_drafter calls swap_drafter (row 32): drafter <id>");
        be.swap_ok = false;
        CHECK(keep.swap.run_drafter(9.0, text) == false && text == "swap-failed", "T6 a failed drafter swap gives the text of the backend");
        CHECK(keep.swap.begin_drafter("SWAP_DRAFTER x y", true, err) == false && has(err, "busy"), "T6 begin_drafter with a swap pending: busy");
        CHECK(keep.swap.begin_drafter("SWAP_DRAFTER off", false, err) == false && has(err, "bad_args"), "T6 begin_drafter: off is refused (HS-3: the drafter of Inkling2 is not switched off by a swap)");
        CHECK(keep.swap.begin_drafter("SWAP_DRAFTER " + P("m2.gguf") + " id=t1", false, err) == false && has(err, "bad_file"), "T6 begin_drafter: a file that is no DFlash2 file is refused before the drain (the wire form of the core: path and id)");
        CHECK(keep.swap.begin_drafter("SWAP_DRAFTER", false, err) == false && has(err, "bad_args"), "T6 begin_drafter: no path is refused");
        CHECK(keep.swap.begin_drafter("SWAP_DRAFTER " + P("m2.gguf") + " junk=1", false, err) == false && has(err, "unknown key junk"), "T6 begin_drafter: an unknown key is refused before the file is read (HS3-N1, as one_main.cpp begin_model)");
        CHECK(keep.swap.begin_drafter("SWAP_DRAFTER " + P("m2.gguf") + " kind=mtp", false, err) == false && has(err, "kind=mtp"), "T6 begin_drafter: another kind than dspark is refused before the file is read (HS3-N1)");
        CHECK(keep.swap.begin_drafter("SWAP_DRAFTER " + P("m2.gguf") + " kind=dspark id=t1", false, err) == false && has(err, "bad_file"), "T6 begin_drafter: kind=dspark is the one key and goes on to the file check (HS3-N1)");
        {
            Stub be6; Seam sm6; Start s6 = mk(&be6, mf.get(), "pair_card1.txt");   // the switch of the drafter swap is off; the seam never sets the calls of the model swap (the one main sets them)
            CHECK(sm6.start(s6, &why) == 0, "T6 start 6");
            sv::Slots sl6(1, 42); sv::Keep k6(sl6, sm6.family(), out, lg); sv::Step st6(sm6.family(), out, lg, sc); sv::Draft dr6(st6, sm6.family(), out, lg); CHECK(bind_via_port(sm6, k6, dr6) == 0, "T6 serve_bind 6");
            CHECK(!k6.swap.begin_drafter && !k6.swap.run_drafter && !k6.swap.begin_model && !k6.swap.run_model, "T6 the swap calls stay unset when the switch is off (the line is unknown command), and the seam sets no model swap call");
        }
        std::fclose(out); std::fclose(lg);
    }
    SAY("T6 rows 25, 26, 27 on keep, adopt, reset, drop (real core Keep); the swap calls; each hit once");

    // ---- T7 the draft hooks (rows 24, 34, 36 of unit U3) are bound on the Draft object
    {
        Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt");
        CHECK(sm.start(s, &why) == 0, "T7 start");
        std::FILE* out = std::tmpfile();
        sv::StepConfig sc; sc.vocab = 7; sc.max_ctx = 4096; sc.chunk = 8;
        sv::Step step(sm.family(), out, out, sc); sv::Draft draft(step, sm.family(), out, out);
        sv::Slots sl7(1, 42); sv::Keep k7(sl7, sm.family(), out, out);
        CHECK(bind_via_port(sm, k7, draft) == 0, "T7 serve_bind");
        CHECK(static_cast<bool>(draft.hooks.bind) && static_cast<bool>(draft.hooks.ready) && static_cast<bool>(draft.hooks.resident) && static_cast<bool>(draft.hooks.read_end), "T7 bind, ready, resident, read_end are set");
        CHECK(!static_cast<bool>(draft.hooks.forest_pick), "T7 forest_pick is not set (U-WRAP W8: the core default)");
        draft.hooks.bind(3);
        CHECK(be.count("dpsser_bind(3)") == 1 && be.count("df2_bind_slot") == 0, "T7 MSF off: the hook bind calls dpsser_bind (row 24)");
        be.msf = true; be.log.clear();
        draft.hooks.bind(3);
        CHECK(be.count("df2_bind_slot(3)") == 1 && be.count("dpsser_bind") == 0, "T7 W1 MSF on: the hook bind calls df2_bind_slot (U-WRAP)");
        be.log.clear();
        CHECK(draft.hooks.resident(1) == false && draft.hooks.resident(0) == true && be.count("msf_is_resident(1)") == 1, "T7 W5 the hook resident gives msf_is_resident");
        be.log.clear();
        draft.hooks.read_end(0, 77);
        CHECK(be.count("df2_read_end(0,77)") == 1, "T7 W5 the hook read_end calls df2_read_end(slot, end)");
        be.msf = false;
        std::fclose(out);
    }
    SAY("T7 the draft hooks are bound");

    // ---- T8 the card read and the reader handle
    {
        Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt");
        CHECK(sm.start(s, &why) == 0, "T8 start");
        one_admit::AdmitIn in; int64_t room = 0;
        CHECK(sm.dev_read(&in, &room, &why) && in.free_b == 12000ll * 1048576 && in.v_clean_b == in.free_b && room == in.free_b, "T8 dev_read: the free video memory of the backend");
        be.vram_ok = false; be.bst.vram_total_bytes = 1000; be.bst.vram_used_bytes = 400;
        CHECK(sm.dev_read(&in, &room, &why) && in.free_b == 600, "T8 dev_read: BackendStats when vram_free_mib gives none");
        be.bst.vram_total_bytes = 0;
        CHECK(!sm.dev_read(&in, &room, &why) && has(why, "free video memory"), "T8 dev_read: no value = false with the reason");
        strata_reader rd;
        CHECK(Seam::open_reader({"a.gguf"}, &rd, &why) == 0 && std::strcmp(rd.container, "gguf") == 0 && rd.count(&rd) == 0 && rd.close != nullptr, "T8 open_reader: an inert handle with the container name");
        CHECK(Seam::open_reader({}, &rd, &why) == -1, "T8 open_reader: no file is refused");
        // U2b (RULING-ISEAM-HOLES 2.2 item 2): the 4 reading calls of the inert handle are SET and fail safely: meta, at and find give NULL, read gives -1. A later core read gives a fault and no crash.
        CHECK(rd.meta != nullptr && rd.at != nullptr && rd.find != nullptr && rd.read != nullptr, "T8 the 4 calls meta, at, find, read are set");
        if (rd.meta != nullptr && rd.at != nullptr && rd.find != nullptr && rd.read != nullptr) {
            char buf[16];
            CHECK(rd.meta(&rd, "general.architecture") == nullptr && rd.meta(&rd, nullptr) == nullptr, "T8 meta gives NULL (also for a NULL key)");
            CHECK(rd.at(&rd, 0) == nullptr && rd.at(&rd, -1) == nullptr && rd.at(&rd, 1000000) == nullptr, "T8 at gives NULL for each index");
            CHECK(rd.find(&rd, "blk.0.attn_q.weight") == nullptr && rd.find(&rd, nullptr) == nullptr, "T8 find gives NULL (also for a NULL name)");
            CHECK(rd.read(&rd, nullptr, 0, buf, sizeof buf) == -1 && rd.read(&rd, nullptr, 8, nullptr, 0) == -1, "T8 read gives -1 (an error, no crash)");
        }
        rd.close(&rd);
    }
    SAY("T8 dev_read and open_reader (the 4 reading calls are set and fail safely)");

    // ---- T9 U2b: the port call serve_bind (RULING-ISEAM-HOLES 1.2), the adaptive rule (3.2 item 4), and the 4 data rows of the real pair file (3.2)
    {
        Stub be; Seam sm; std::string why; Start s = mk(&be, mf.get(), "pair_card1.txt");
        CHECK(sm.start(s, &why) == 0, "T9 start");
        strata_family* f = sm.family();
        CHECK(f != nullptr && f->serve_bind != nullptr, "T9 Seam::start sets the member serve_bind of the family");
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::StepConfig sc; sc.vocab = 7; sc.max_ctx = 4096; sc.chunk = 8;
        sv::Slots sl(2, 42); sv::Step st(f, out, lg, sc); sv::Draft dr(st, f, out, lg); sv::Keep k(sl, f, out, lg);
        char w[128]; w[0] = '\0';
        CHECK(call_bind(f, nullptr, &dr, w, sizeof w) == -1 && has(w, "NULL"), "T9 serve_bind with no Keep: -1 and a text");
        CHECK(call_bind(f, &k, nullptr, w, sizeof w) == -1, "T9 serve_bind with no Draft: -1");
        Stub beb; Seam smb; Start sb = mk(&beb, mf.get(), "pair_card1.txt");   // a later seam is the active one: the family of the first seam is not its family
        CHECK(smb.start(sb, &why) == 0, "T9 start b");
        w[0] = '\0';
        CHECK(call_bind(f, &k, &dr, w, sizeof w) == -1 && has(w, "active seam") && !k.park.port_ready(), "T9 a call for a family that is not the family of the active seam: -1 and nothing is bound");
        CHECK(call_bind(smb.family(), &k, &dr, w, sizeof w) == 0 && k.park.port_ready() && static_cast<bool>(dr.hooks.bind) && static_cast<bool>(dr.hooks.ready) && static_cast<bool>(dr.hooks.resident) && static_cast<bool>(dr.hooks.read_end), "T9 the call of the active seam binds ParkPort and the 4 draft hooks");
        CHECK(!static_cast<bool>(dr.hooks.prepare) && !static_cast<bool>(dr.hooks.commit), "T9 the bind does not set draft hooks prepare and commit (the core sets them)");
        // the adaptive loop: zeroes pfx_* in KeepConfig so one_main does not bind shared starts (KEEPREVIEW H5); the draft hooks are set
        Stub bea; Seam sma; Start sa = mk(&bea, mf.get(), "pair_card1.txt"); sa.adl = true;
        CHECK(sma.start(sa, &why) == 0, "T9 start adl");
        sv::Slots sla(2, 42); sv::Step sta(sma.family(), out, lg, sc); sv::Draft dra(sta, sma.family(), out, lg); sv::Keep ka(sla, sma.family(), out, lg);
        ka.cfg.pfx_step = 512; ka.cfg.pfx_keep_max = 16; ka.cfg.pfx_budget_b = 64ull << 20;
        CHECK(bind_via_port(sma, ka, dra) == 0, "T9 serve_bind with adl");
        CHECK(ka.cfg.pfx_step == 0 && ka.cfg.pfx_keep_max == 0 && ka.cfg.pfx_budget_b == 0 && !static_cast<bool>(ka.share.keep) && !static_cast<bool>(ka.share.adopt), "T9 with the adaptive loop pfx config is zeroed and Share stays unset");
        CHECK(static_cast<bool>(dra.hooks.bind) && static_cast<bool>(dra.hooks.ready) && static_cast<bool>(dra.hooks.resident) && static_cast<bool>(dra.hooks.read_end), "T9 with the adaptive loop the draft hooks are set");
        std::fclose(out); std::fclose(lg);
        // the 4 rows of the REAL pair file (RULING-ISEAM-HOLES 3.2), read by the core reader: one value each
        strata_one_facts rf; std::string rw;
        CHECK(ink_one_seam::load_pair_rows(P("profile.txt").c_str(), P("pair_real.txt").c_str(), &rf, &rw) == 0, "T9 load the real pair file");
        double v = -1.0;
        CHECK(strata_one_fact_dbl(&rf, "pair.serve.card_tok", &v) && v == 0.0, "T9 row pair.serve.card_tok 0");
        v = -1.0; CHECK(strata_one_fact_dbl(&rf, "pair.keep.pfx_step", &v) && v == 512.0, "T9 row pair.keep.pfx_step 512");
        v = -1.0; CHECK(strata_one_fact_dbl(&rf, "pair.keep.pfx_rungs", &v) && v == 16.0, "T9 row pair.keep.pfx_rungs 16");
        v = -1.0; CHECK(strata_one_fact_dbl(&rf, "pair.keep.pfx_tail", &v) && v == 2.0, "T9 row pair.keep.pfx_tail 2");
        strata_one_facts_free(&rf);
    }
    SAY("T9 serve_bind: set by start, refuses a wrong call, the adaptive rule, the 4 data rows of the real pair file");

    // ---- T12 U14 I-SER: the 2 rows of the serial slice (RULING-L-DPSSER.md 3 U14)
    {
        using ink_one_seam::SchedRows;
        using ink_one_seam::sched_rows_from;
        strata_one_facts f;
        std::memset(&f, 0, sizeof f);
        strata_one_set(&f, "pair.sched.ser", "1");
        strata_one_set(&f, "pair.sched.ser_slice", "0");
        SchedRows r; std::string why;
        // the old test (ink_serve.h:1090): the switch, the backend MSF off, P above 1
        CHECK(sched_rows_from(&f, true, 0, false, 2, false, 2, &r, &why) == 0 && r.ser == 1 && r.slice == 0, "T12 switch on, MSF off, P 2: ser 1, slice 0");
        CHECK(sched_rows_from(&f, false, 0, false, 2, false, 2, &r, &why) == 0 && r.ser == 0 && r.slice == 0, "T12 switch off: ser 0");
        CHECK(sched_rows_from(&f, true, 0, true, 2, false, 2, &r, &why) == 0 && r.ser == 0 && r.slice == 0, "T12 backend MSF active: ser 0");
        CHECK(sched_rows_from(&f, true, 0, false, 1, false, 2, &r, &why) == 0 && r.ser == 0 && r.slice == 0, "T12 P 1: ser 0");
        CHECK(sched_rows_from(&f, true, 0, false, 4, false, 2, &r, &why) == 0 && r.ser == 1, "T12 P 4: ser 1");
        // the slice: the switch above 0 wins; else the row; else 0
        CHECK(sched_rows_from(&f, true, 4, false, 2, false, 2, &r, &why) == 0 && r.ser == 1 && r.slice == 4, "T12 the slice switch 4 gives slice 4");
        strata_one_set(&f, "pair.sched.ser_slice", "7");
        CHECK(sched_rows_from(&f, true, 0, false, 2, false, 2, &r, &why) == 0 && r.slice == 7, "T12 the row ser_slice 7 gives slice 7 (no switch)");
        CHECK(sched_rows_from(&f, true, 4, false, 2, false, 2, &r, &why) == 0 && r.slice == 4, "T12 the slice switch 4 wins over the row 7");
        CHECK(sched_rows_from(&f, false, 4, false, 2, false, 2, &r, &why) == 0 && r.ser == 0 && r.slice == 0, "T12 switch off: slice 0 too");
        // the policy row: a backend in the one-slot form needs it to be 1
        strata_one_facts g;
        std::memset(&g, 0, sizeof g);
        CHECK(sched_rows_from(&g, true, 0, false, 2, false, 2, &r, &why) == -1 && has(why, "pair.sched.ser") && has(why, "not there"), "T12 no policy row with the one-slot form: refused with the row name");
        CHECK(sched_rows_from(&g, false, 0, false, 2, false, 2, &r, &why) == 0 && r.ser == 0, "T12 no policy row, the form is off: ok, ser 0");
        strata_one_set(&g, "pair.sched.ser", "0");
        CHECK(sched_rows_from(&g, true, 0, false, 2, false, 2, &r, &why) == -1 && has(why, "pair.sched.ser") && has(why, "\"0\""), "T12 policy row 0 with the one-slot form: refused");
        CHECK(sched_rows_from(&g, true, 0, true, 2, false, 2, &r, &why) == 0 && r.ser == 0, "T12 policy row 0 with MSF active: ok (the form is off)");
        strata_one_set(&g, "pair.sched.ser", "2");
        CHECK(sched_rows_from(&g, false, 0, false, 2, false, 2, &r, &why) == -1 && has(why, "not 0 or 1"), "T12 policy row 2: refused also when the form is off");
        strata_one_set(&g, "pair.sched.ser", "1"); strata_one_set(&g, "pair.sched.ser_slice", "1.5");
        CHECK(sched_rows_from(&g, true, 0, false, 2, false, 2, &r, &why) == -1 && has(why, "pair.sched.ser_slice"), "T12 ser_slice 1.5: refused with the row name");
        strata_one_set(&g, "pair.sched.ser_slice", "-1");
        CHECK(sched_rows_from(&g, true, 0, false, 2, false, 2, &r, &why) == -1 && has(why, "pair.sched.ser_slice"), "T12 ser_slice -1: refused");
        strata_one_facts_free(&f); strata_one_facts_free(&g);
        // the rows that Seam::start computes after init (the driver runs with INK_DPSSER=1)
        {
            Stub be; Seam sm; std::string w; Start s = mk(&be, mf.get(), "pair_card1.txt");
            CHECK(sm.start(s, &w) == 0 && sm.sched_rows().ser == 1 && sm.sched_rows().slice == 0, "T12 start: switch on, MSF off, 2 sessions: ser 1, slice 0");
        }
        {
            Stub be; be.msf = true; Seam sm; std::string w; Start s = mk(&be, mf.get(), "pair_card1.txt");
            CHECK(sm.start(s, &w) == 0 && sm.sched_rows().ser == 0, "T12 start: the backend says MSF active (after init): ser 0");
        }
        {
            Stub be; Seam sm; std::string w; Start s = mk(&be, mf.get(), "pair_card1.txt"); s.opts.parallel = 1;
            CHECK(sm.start(s, &w) == 0 && sm.sched_rows().ser == 0, "T12 start: 1 session: ser 0");
        }
        {
            Stub be; Seam sm; std::string w; Start s = mk(&be, mf.get(), "pair_nosched.txt");
            CHECK(sm.start(s, &w) == -1 && has(w, "pair.sched.ser") && be.count("init") == 1, "T12 start: no policy row with the one-slot form: refused with the row name (after init: the backend knows MSF only then)");
        }
        {
            Stub be; Seam sm; std::string w; Start s = mk(&be, mf.get(), "pair_slice15.txt");
            CHECK(sm.start(s, &w) == -1 && has(w, "pair.sched.ser_slice"), "T12 start: ser_slice 1.5: refused with the row name");
        }
        // run_main: the 2 effective rows go into boot_facts in memory (no scratch .facts or .pair files on disk)
        {
            Stub be; Seam sm; std::string w; Start s = mk(&be, mf.get(), "pair_card1.txt");
            CHECK(sm.start(s, &w) == 0, "T12 start for run_main");
            g_main_rc = 0;
            CHECK(sm.run_main({"a.gguf"}) == 0, "T12 run_main");
            CHECK(sm.family() != nullptr && sm.family()->boot_facts == sm.boot_facts(), "T12 strata_family::boot_facts is wired");
            double v = -1.0;
            CHECK(strata_one_fact_dbl(sm.boot_facts(), "pair.sched.ser", &v) && v == 1.0, "T12 boot_facts holds pair.sched.ser 1");
            v = -1.0; CHECK(strata_one_fact_dbl(sm.boot_facts(), "pair.sched.ser_slice", &v) && v == 0.0, "T12 boot_facts holds pair.sched.ser_slice 0");
            const char* pe = std::getenv("STRATA_ONE_PAIR");
            CHECK(pe != nullptr && P("pair_card1.txt") == pe, "T12 STRATA_ONE_PAIR names the real pair file (no .pair temp copy)");
        }
        {   // a start with MSF active: boot_facts holds ser 0 although the file row says 1
            Stub be; be.msf = true; Seam sm; std::string w; Start s = mk(&be, mf.get(), "pair_card1.txt");
            CHECK(sm.start(s, &w) == 0 && sm.run_main({"a.gguf"}) == 0, "T12 run_main with MSF active");
            double v = -1.0;
            CHECK(strata_one_fact_dbl(sm.boot_facts(), "pair.sched.ser", &v) && v == 0.0, "T12 MSF active: boot_facts holds pair.sched.ser 0");
        }
        CHECK(sched_rows_from(nullptr, true, 0, false, 2, false, 2, &r, &why) == -1, "T12 no facts: the one-slot form is refused");
    }
    SAY("T12 the serial slice rows: truth table, start, in-memory boot_facts for the main");

    // ---- T18 U-WRAP S1, S2 (RULING-ID3-UNITS.md 4.2): the effective rows pair.sched.keep and pair.draft.forest (only with MSF on), and Cfg::draft_ok
    {
        using ink_one_seam::SchedRows;
        using ink_one_seam::sched_rows_from;
        strata_one_facts f;
        std::memset(&f, 0, sizeof f);
        strata_one_set(&f, "pair.sched.ser", "1");
        strata_one_set(&f, "pair.sched.ser_slice", "0");
        SchedRows r; std::string why;
        // S1: the truth table: (msf, msf2, K, P). MSF on and MSF2 on: keep = K; MSF2 off: keep = P; the forest = min(P, K) in both
        CHECK(sched_rows_from(&f, true, 0, true, 4, true, 2, &r, &why) == 0 && r.msf && r.keep == 2 && r.forest == 2, "T18 S1 MSF on, MSF2 on, K 2, P 4: keep 2, forest 2");
        CHECK(sched_rows_from(&f, true, 0, true, 4, false, 2, &r, &why) == 0 && r.msf && r.keep == 4 && r.forest == 2, "T18 S1 MSF on, MSF2 off, K 2, P 4: keep 4 (P), forest 2");
        CHECK(sched_rows_from(&f, true, 0, true, 2, false, 4, &r, &why) == 0 && r.keep == 2 && r.forest == 2, "T18 S1 MSF on, MSF2 off, K 4, P 2: keep 2, forest min(P, K) = 2");
        CHECK(sched_rows_from(&f, true, 0, true, 4, true, 3, &r, &why) == 0 && r.keep == 3 && r.forest == 3, "T18 S1 MSF2 on, K 3, P 4: keep 3, forest 3");
        CHECK(sched_rows_from(&f, true, 0, false, 4, true, 2, &r, &why) == 0 && !r.msf && r.keep == 0 && r.forest == 0, "T18 S1 MSF off: keep 0, forest 0, msf false (no row is written)");
        // Seam::start with the MSF stub on: the process has no INK_MSF2, so MSF2 is off (ink_trace::msf2()) and keep = P; forest = min(P, msf_k()) = 2
        {
            Stub be; be.msf = true; Seam sm; std::string w; Start s = mk(&be, mf.get(), "pair_card1.txt");
            CHECK(sm.start(s, &w) == 0 && sm.sched_rows().msf && sm.sched_rows().keep == 2 && sm.sched_rows().forest == 2, "T18 S1 start with MSF on, P 2: keep P = 2, forest min(P, msf_k()) = 2");
            CHECK(sm.cfg().forest_slots == 2 && static_cast<bool>(sm.cfg().draft_ok), "T18 S1 the Cfg gets forest_slots 2 and draft_ok");
            CHECK(sm.family()->fused_step != nullptr && sm.family()->fused_forest != nullptr, "T18 W2 W3 the wrap of the seam has fused_step and fused_forest with MSF on");
            CHECK(sm.run_main({"a.gguf"}) == 0, "T18 S1 run_main with MSF on");
            double v = -1.0;
            CHECK(strata_one_fact_dbl(sm.boot_facts(), "pair.sched.ser", &v) && v == 0.0, "T18 S1 MSF on: boot_facts holds pair.sched.ser 0");
            v = -1.0; CHECK(strata_one_fact_dbl(sm.boot_facts(), "pair.sched.keep", &v) && v == 2.0, "T18 S1 MSF on: boot_facts holds pair.sched.keep 2");
            v = -1.0; CHECK(strata_one_fact_dbl(sm.boot_facts(), "pair.draft.forest", &v) && v == 2.0, "T18 S1 MSF on: boot_facts holds pair.draft.forest 2");
        }
        // MSF off: boot_facts holds ser/ser_slice and no keep or forest override row
        {
            Stub be; Seam sm; std::string w; Start s = mk(&be, mf.get(), "pair_card1.txt");
            CHECK(sm.start(s, &w) == 0 && !sm.sched_rows().msf && sm.sched_rows().keep == 0 && sm.sched_rows().forest == 0, "T18 S1 start with MSF off: msf false, keep 0, forest 0");
            CHECK(sm.cfg().forest_slots == 0, "T18 S1 MSF off: forest_slots 0 (no fused forest)");
            CHECK(sm.run_main({"a.gguf"}) == 0, "T18 S1 run_main with MSF off");
            CHECK(strata_one_get_any(sm.boot_facts(), "pair.sched.keep") == nullptr && strata_one_get_any(sm.boot_facts(), "pair.draft.forest") == nullptr, "T18 S1 MSF off: no keep row and no forest row in boot_facts");
        }
        // S2: draft_ok = draft_on && dspark.present && dspark_ready() && adl_drafts_ok(): the 3 inputs of the stub and the global state of the adaptive loop (the 4th)
        {
            int bad = 0;
            for (int m = 0; m < 8; ++m) {
                ink2::InkModelFile mfx; mfx.m.c.vocab_unpadded = 7; mfx.m.c.vocab_padded = 9; mfx.m.c.eos_token_id = 11; mfx.m.c.eot_token_id = 12;
                Stub be; Seam sm; std::string w; Start s = mk(&be, &mfx, "pair_card1.txt");
                s.draft_on = (m & 1) != 0; mfx.m.dspark.present = (m & 2) != 0; be.ds_ready = (m & 4) != 0;
                if (sm.start(s, &w) != 0) { ++bad; continue; }
                const bool want = m == 7;
                if (!sm.cfg().draft_ok || sm.cfg().draft_ok() != want) { ++bad; std::printf("FAIL T18 S2 draft_on/present/ready mask %d: draft_ok is not %d\n", m, want ? 1 : 0); }
            }
            CHECK(bad == 0, "T18 S2 draft_ok is true only with draft_on, dspark.present and dspark_ready (8 cases)");
            ink2::InkModelFile mfy; mfy.m.c.vocab_unpadded = 7; mfy.m.c.vocab_padded = 9; mfy.m.c.eos_token_id = 11; mfy.m.c.eot_token_id = 12; mfy.m.dspark.present = true;
            Stub be; be.ds_ready = true; Seam sm; std::string w; Start s = mk(&be, &mfy, "pair_card1.txt"); s.draft_on = true;
            CHECK(sm.start(s, &w) == 0 && sm.cfg().draft_ok(), "T18 S2 the 3 inputs true and the adaptive loop with no L change: draft_ok true");
            ink_trace::AdlState& as = ink_trace::adl_state();
            const ink_trace::AdlState keep_state = as;
            as.on = true; as.lo = 1; as.hi = 2; as.cur = 1;   // the adaptive loop is at a low L: adl_drafts_ok() is false (INK_DRAFT_LOOPS and INK_ADL3 are off in this process)
            CHECK(!ink_trace::adl_drafts_ok() && !sm.cfg().draft_ok(), "T18 S2 adl_drafts_ok() false (L below hi): draft_ok false (read when it is called, not at the start)");
            as.cur = 2;
            CHECK(ink_trace::adl_drafts_ok() && sm.cfg().draft_ok(), "T18 S2 the loop is at hi again: draft_ok true");
            as = keep_state;
        }
        strata_one_facts_free(&f);
    }
    SAY("T18 U-WRAP: the effective rows keep and forest (MSF on only), draft_ok");
    // ---- T13 U-SCAP (ESC-ID3-HOLES.md H3): dev_read sets AdmitIn::s_cap = the card slots of the backend (ink_cuda_backend.cu:195-216), from the facts that the seam holds (sched_rows_from, msf_active, opts.parallel).
    // Here INK_DPSSER=1 (set at the top of main). The case with the switch unset is the second process "plain" (T13b).
    {
        auto scap = [&](int p, bool msf, one_admit::AdmitIn* in) {
            Stub be; be.msf = msf; Seam sm; std::string w; Start s = mk(&be, mf.get(), "pair_card1.txt"); s.opts.parallel = p;
            one_admit::AdmitIn x; int64_t room = 0; be.vfree = 200.0;
            const bool ok = sm.start(s, &w) == 0 && sm.dev_read(&x, &room, &w);
            if (in != nullptr) *in = x;
            return ok ? x.s_cap : -1;
        };
        CHECK(scap(2, false, nullptr) == 1, "T13 DPSSER on, MSF off, P 2: s_cap 1 (the serial slice: one card slot)");
        CHECK(scap(4, false, nullptr) == 1, "T13 DPSSER on, MSF off, P 4: s_cap 1");
        CHECK(scap(1, false, nullptr) == 1, "T13 P 1: s_cap 1 (= P)");
        CHECK(scap(4, true, nullptr) == 2, "T13 MSF on, K 2, P 4: s_cap min(P, msf_k) = 2");
        CHECK(scap(1, true, nullptr) == 1, "T13 MSF on, P 1: s_cap min(1, 2) = 1");
        // the real rule, the real pair rows (the reserve rows of the real pair file): free 200 MiB, 1 other active slot (CARRIED: ID-2 legs n2 and n4, one card slot)
        strata_one_facts cf = {};   // zeroed: strata_op_pair_facts (one_params.hpp:797-807) appends to *out
        CHECK(strata_op_pair_facts(&cf, P("profile.txt").c_str(), P("pair_real.txt").c_str(), stderr) == 0, "T13 the core reader reads the real pair file");
        one_admit::AdmitIn in;
        CHECK(scap(2, false, &in) == 1 && in.free_b == 200ll * 1048576, "T13 dev_read: free 200 MiB, s_cap 1");
        strata_oc_facts of; strata_oc_facts_init(&of);   // the admit reads the resolver form (strata_oc_facts) of the same rows; one_main.cpp:185 to_one_facts copies the other way
        for (int i = 0; i < cf.n; ++i) strata_oc_set(&of, cf.a[i].k, cf.a[i].v);
        {   // the m.* rows = the lines of the real model facts file (ink.model-facts.txt, copied to base.txt) with the prefix "m." (core/one_calib.hpp:245); pc.gpu.alloc_gran_mib 8 as the pc file of part 3 (mk3: gpu.alloc_gran_mib 8)
            std::istringstream mfl(slurp(P("base.txt"))); std::string ln;
            while (std::getline(mfl, ln)) {
                if (ln.empty() || ln[0] == '#') continue;
                const size_t sp = ln.find(' ');
                if (sp != std::string::npos) strata_oc_set(&of, ("m." + ln.substr(0, sp)).c_str(), ln.substr(sp + 1).c_str());
            }
            strata_oc_set(&of, "pc.gpu.alloc_gran_mib", "8");
        }
        in.facts = &of; in.active_slots = 1; in.req_ctx = 1024; in.max_active_ctx = 1024; in.v_clean_b = in.free_b; in.log = stderr;
        const one_admit::AdmitOut a1 = one_admit::admit_request(in);
        CHECK(a1.rc == 0 && a1.admitted, "T13 admit with s_cap 1 (free 200 MiB, 1 other active slot): admitted");
        in.s_cap = 0;
        const one_admit::AdmitOut a0 = one_admit::admit_request(in);
        CHECK(a0.rc == 0 && !a0.admitted && a0.why == one_admit::Refuse::kVram, "T13 the same admit with s_cap 0 (the fault of today): refused, vram_reserve_short");
        strata_oc_facts_free(&of); strata_one_facts_free(&cf);
    }
    SAY("T13 dev_read gives s_cap: serial slice 1, MSF min(P, msf_k), else P; the admit passes with s_cap 1 and refuses with s_cap 0");

    std::printf("DRIVER %d checks ok, %d failed\n", g_ok, g_fail);
    return g_fail == 0 ? 0 : 1;
}
EOT

# ---------------------------------------------------------------- the data files of the driver
T="$W/data"; mkdir -p "$T"
printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$T/profile.txt"
PAIR="$S/data/one/pair-msi-stealth16-a1vig-ink.txt"
[ -f "$PAIR" ] || fail "the pair file $PAIR is not there"
cp "$PAIR" "$T/pair_real.txt"   # the REAL pair file (T9 reads its 4 lever rows)
# U2b: the real file holds the rows card_tok, pfx_step, pfx_rungs, pfx_tail now; the driver files take them out and add their own values (no double row)
grep -v '^pair\.serve\.card_tok \|^pair\.keep\.pfx_' "$PAIR" > "$T/pair_ok.txt"; printf 'pair.keep.pfx_step 4\npair.keep.pfx_rungs 3\n' >> "$T/pair_ok.txt"
grep -v '^pair\.serve\.read_chunk ' "$T/pair_ok.txt" > "$T/pair_nochunk.txt"                                                     # U8: no read chunk row
{ cat "$T/pair_nochunk.txt"; printf 'pair.serve.read_chunk 1024\n'; } > "$T/pair_chunk1024.txt"                                     # U8: a row above the chunk of the backend (512)
grep -v '^pair\.sched\.ser ' "$T/pair_ok.txt" > "$T/pair_nosched.txt"                                                          # U14: no policy row
{ cat "$T/pair_ok.txt"; printf 'pair.sched.ser_slice 1.5\n'; } > "$T/pair_slice15.txt"                                           # U14: a bad slice row (the later row replaces the first)
cp "$T/pair_ok.txt" "$T/pair_card0.txt"; printf 'pair.serve.card_tok 0\n' >> "$T/pair_card0.txt"
cp "$T/pair_ok.txt" "$T/pair_card1.txt"; printf 'pair.serve.card_tok 1\n' >> "$T/pair_card1.txt"
cp "$T/pair_ok.txt" "$T/pair_card2.txt"; printf 'pair.serve.card_tok 2\n' >> "$T/pair_card2.txt"
for r in top_k_cap finite_stride loop_min_len loop_max_period loop_short_period loop_short_reps loop_long_reps top_k_default last_n_default; do
    grep -v "^pair\.serve\.$r " "$T/pair_ok.txt" > "$T/pair_no_$r.txt"
    cmp -s "$T/pair_ok.txt" "$T/pair_no_$r.txt" && fail "the pair file still holds no row pair.serve.$r to remove"
done
cp "$S/data/one/gen/ink.model-facts.txt" "$T/base.txt"
{ cat "$T/base.txt"; printf 'eos_token_id 3\n'; } > "$T/base_dup.txt"
{ printf 'GGUF'; head -c 200 /dev/zero | tr '\0' 'x'; } > "$T/m2.gguf"

g++ $FL -I"$(dirname "$SRC")" -I"$W" $INC "$W/drv.cpp" -o "$W/drv" 2> "$W/build.txt" || { head -40 "$W/build.txt"; fail "the build of the driver with $SRC"; }
"$W/drv" "$T" > "$W/run.txt" 2>"$W/run_err.txt" || { cat "$W/run.txt"; tail -20 "$W/run_err.txt"; fail "the driver"; }
cat "$W/run.txt"
"$W/drv" "$T" plain > "$W/run_plain.txt" 2>"$W/run_plain_err.txt" || { cat "$W/run_plain.txt"; head -20 "$W/run_plain_err.txt"; fail "the driver, plain case (INK_DPSSER unset, U-SCAP T13b)"; }
cat "$W/run_plain.txt"
# the start form: exit 2 and the name of the row (a second process, the exit is real)
for r in top_k_cap finite_stride loop_min_len loop_max_period loop_short_period loop_short_reps loop_long_reps top_k_default last_n_default; do
    RC=0; "$W/drv" "$T" rows "$T/profile.txt" "$T/pair_no_$r.txt" > "$W/rows.txt" 2> "$W/rows_err.txt" || RC=$?
    [ "$RC" = 2 ] || fail "serve_rows_start with the pair file without pair.serve.$r: exit $RC must be 2"
    grep -q "pair.serve.$r" "$W/rows_err.txt" || fail "serve_rows_start: the fault line does not name pair.serve.$r: $(cat "$W/rows_err.txt")"
    grep -q ROWS_OK "$W/rows.txt" && fail "serve_rows_start went on after a missing row"
done
RC=0; "$W/drv" "$T" rows "$T/profile.txt" "$T/pair_ok.txt" > "$W/rows.txt" 2> "$W/rows_err.txt" || RC=$?
[ "$RC" = 0 ] && grep -q ROWS_OK "$W/rows.txt" || fail "serve_rows_start with the full pair file: exit $RC: $(cat "$W/rows_err.txt")"
RC=0; "$W/drv" "$T" rows "" "" > "$W/rows.txt" 2> "$W/rows_err.txt" || RC=$?
[ "$RC" = 2 ] && grep -q "STRATA_ONE_PAIR" "$W/rows_err.txt" || fail "serve_rows_start with no file names: exit $RC must be 2 and name STRATA_ONE_PAIR: $(cat "$W/rows_err.txt")"
echo "RUN  serve_rows_from_files: a missing serve row = exit 2 and the row name (9 cases); the full file = exit 0; no file names = exit 2"
# ink_one_seam.h compiles unconditionally (one loop always active) and defines class Seam + the 3 build symbols without any switch.
printf '#define INK_ONE_SEAM_SYMBOLS 1\n#include "ink_one_seam.h"\n' > "$W/seam_sym.cpp"
g++ $FL -fsyntax-only -I"$(dirname "$SRC")" $INC "$W/seam_sym.cpp" 2> "$W/seam_sym.txt" || { head -20 "$W/seam_sym.txt"; fail "ink_one_seam.h with INK_ONE_SEAM_SYMBOLS does not compile without INK_ONE_LOOP"; }
echo "RUN  ink_one_seam.h compiles unconditionally with class Seam and INK_ONE_SEAM_SYMBOLS"

# ---------------------------------------------------------------- part 2: the mutation proof (each mutation must make the driver fail)
MT="$W/mt"; mkdir -p "$MT"
mutate() {   # $1 = name; $2 = the file that is changed (ink_one_seam.h is the file under test); $3 = the sed script. The other files of the folder are links to the real ones.
    local name=$1 file=$2 script=$3 base f
    mkdir -p "$MT/$name/inkling2"; ln -s "$S/src/one" "$MT/$name/one"
    for f in "$S"/src/inkling2/*; do [ "$(basename "$f")" = "$file" ] || ln -s "$f" "$MT/$name/inkling2/$(basename "$f")"; done
    base="$S/src/inkling2/$file"; [ "$file" = ink_one_seam.h ] && base="$SRC"
    sed -e "$script" "$base" > "$MT/$name/inkling2/$file"
    if cmp -s "$base" "$MT/$name/inkling2/$file"; then echo "FAIL I-SEAM: the mutation $name did not change $file"; touch "$W/mut_bad"; return; fi
    if g++ $FL -I"$MT/$name/inkling2" -I"$W" $INC "$W/drv.cpp" -o "$MT/$name/drv" > "$MT/$name/build.txt" 2>&1; then
        if "$MT/$name/drv" "$T" > "$MT/$name/run.txt" 2>&1 && "$MT/$name/drv" "$T" plain >> "$MT/$name/run.txt" 2>&1; then echo "MUT  NOT caught: $name"; touch "$W/mut_bad"
        else echo "MUT  caught: $name: $(grep -m1 '^FAIL' "$MT/$name/run.txt" | cut -c1-110)"; fi
    else echo "MUT  caught: $name (the build fails)"; fi
}
if [ "${ISEAM_SKIP_MUTATION:-0}" != 1 ]; then
    JOBS=${ISEAM_JOBS:-2}
    mutate_s() { local n=$1; shift; mutate "$n" ink_one_seam.h "$@"; }
    bg() { while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 1; done; "$@" & }   # at most ISEAM_JOBS builds at one time
    bg mutate_s "h1-ignores-adl" 's/\*h1 = (d == 1\.0) \&\& !adl;/*h1 = (d == 1.0) \&\& !(adl \&\& false);/' > "$W/m1.txt"
    bg mutate_s "h1-ignores-row" 's/\*h1 = (d == 1\.0) \&\& !adl;/*h1 = !adl;/' > "$W/m2.txt"
    bg mutate_s "kv-without-context" 's/static_cast<uint64_t>(std::max(ctx, 0))/static_cast<uint64_t>(std::max(ctx * 0 + 1, 1))/' > "$W/m3.txt"
    bg mutate_s "verify-slots-2" 's/: static_cast<int>(ink_one_port::kMaxVerifySlots);/: 2;/' > "$W/m4.txt"
    bg mutate_s "no-be-ready" 's/c\.be_ready = true;/c.be_ready = false;/' > "$W/m5.txt"
    bg mutate_s "serve-rows-skipped" 's/if (ink_one_port::serve_rows_from_pair(\&rows_, why) != 0) return -1;/(void) 0;/' > "$W/m6.txt"
    bg mutate_s "init-before-rows" 's/if (load_pair_rows(st_\.profile, st_\.pair, \&rows_, why) != 0) return -1;/{ std::string e0; (void) st_.be->init(*st_.mf, st_.opts, e0); if (load_pair_rows(st_.profile, st_.pair, \&rows_, why) != 0) return -1; }/' > "$W/m7.txt"
    bg mutate_s "eot-not-written" 's/ink_one_port::loader_rows(mf, out);/(void) mf;/' > "$W/m8.txt"
    bg mutate_s "no-park-bind" 's/(void) keep\.park\.start(wrap_->park_port(), pcfg, nullptr, stderr);/(void) pcfg;/' > "$W/m9.txt"
    bg mutate_s "adl-no-zero-step" 's/keep\.cfg\.pfx_step = 0;/keep.cfg.pfx_step = 1;/' > "$W/m10.txt"
    bg mutate_s "swap-drafter-call" 's/const bool ok = st_\.be->swap_drafter(sd_path_, sd_id_, drain_ms, 0\.0, fid, serr);/const bool ok = true; (void) drain_ms; (void) fid; (void) serr;/' > "$W/m14.txt"
    bg mutate_s "args-slots" 's/a\.push_back(std::to_string(std::max(1, st_\.opts\.parallel)));/a.push_back("1");/' > "$W/m15.txt"
    bg mutate_s "reopen-no-open" 's/return st_\.model_open(next_path_, err);/return true;/' > "$W/m16.txt"   # HS-3: the open after a close opens the file that open_reader got
    bg mutate_s "reopen-no-close" 's/^        st_\.model_close();$/        (void) 0;/' > "$W/m16b.txt"
    bg mutate_s "probe-not-given" 's/c\.probe = st_\.model_probe;/(void) 0;/' > "$W/m16c.txt"
    bg mutate_s "bind-draft-skipped" 's/draft\.hooks\.bind = h\.bind;/draft.hooks.bind = [](int) {};/' > "$W/m17.txt"
    bg mutate "port-no-be-ready" ink_one_port.h 's/if (c_\.be_ready) return 0;/(void) 0;/' > "$W/m18.txt"
    bg mutate "port-close-keeps-ready" ink_one_port.h 's/W(f)->c_\.be_ready = false; //' > "$W/m19.txt"
    bg mutate "backend-call-not-virtual" ink_backend.h 's/virtual size_t kv_bytes_per_position() const { return 0; }/size_t kv_bytes_per_position() const { return 0; }/' > "$W/m20.txt"
    # U2b: the port call serve_bind, the adaptive rule and the 4 reading calls of the inert handle
    bg mutate_s "serve-bind-not-set" 's/wrap_->family()->serve_bind = &Seam::serve_bind;/(void) 0;/' > "$W/m21.txt"
    bg mutate_s "serve-bind-no-bind" 's/s->bind(\*static_cast<sv::Keep\*>(keep), \*static_cast<sv::Draft\*>(draft));/(void) s;/' > "$W/m22.txt"
    bg mutate_s "serve-bind-any-family" 's/else if (s->family() != f) e =/else if (s->family() == nullptr) e =/' > "$W/m23.txt"
    bg mutate_s "adl-keeps-share" 's/if (st_\.adl) {/if (false) {/' > "$W/m24.txt"
    bg mutate_s "reader-meta-unset" '/out->meta = /d' > "$W/m25.txt"
    bg mutate_s "reader-read-ok" 's/uint64_t, void\*, uint64_t) -> int { return -1; };/uint64_t, void*, uint64_t) -> int { return 0; };/' > "$W/m26.txt"
    bg mutate_s "reader-at-unset" '/out->at = /d' > "$W/m27.txt"
    # ILOOP-FIX12: the effective context is read after init
    bg mutate_s "eff-ignored" 's/const int eff = st_\.be->effective_max_ctx();/const int eff = 0;/' > "$W/m28.txt"
    bg mutate_s "eff-before-init" '/const int eff = st_\.be->effective_max_ctx();/d;s/^        std::string e;$/        std::string e; const int eff = st_.be->effective_max_ctx();/' > "$W/m29.txt"
    bg mutate_s "eff-not-in-args" 's/c\.max_ctx = eff > 0 ? eff : st_\.max_ctx;/c.max_ctx = st_.max_ctx;/' > "$W/m30.txt"
    # U8 SEAM-ROWS: the read chunk check (T10) and the kv_dtype line (T11)
    bg mutate_s "chunk-check-removed" 's/if (core_chunk > be_chunk) {/if (false) {/' > "$W/m31.txt"
    bg mutate_s "chunk-check-border" 's/core_chunk > be_chunk/core_chunk >= be_chunk/' > "$W/m32.txt"
    bg mutate_s "chunk-switch-ignored" 's/const char\* v = strata_one_env("STRATA_ONE_READ_CHUNK");/const char* v = nullptr;/' > "$W/m33.txt"
    bg mutate_s "chunk-row-ignored" 's/if (f != nullptr \&\& strata_one_fact_dbl(f, "pair\.serve\.read_chunk", \&d)/if (false \&\& f != nullptr \&\& strata_one_fact_dbl(f, "pair.serve.read_chunk", \&d)/' > "$W/m34.txt"
    bg mutate_s "kv-line-removed" '/\[ink-seam\] kv_dtype=%s/d' > "$W/m35.txt"
    bg mutate_s "kv-line-wrong-name" 's/\[ink-seam\] kv_dtype=%s/[ink-seam] kv=%s/' > "$W/m36.txt"
    bg mutate_s "kv-line-constant" 's/ink2::kv_dtype_name(st_\.be->stats()\.kv_dtype)/"fp16"/' > "$W/m37.txt"
    # U14 I-SER: the rows of the serial slice (T12)
    bg mutate_s "sched-ser-always" 's/if (!(dpsser_on \&\& !msf_active \&\& parallel > 1)) return 0;/if (!(dpsser_on \&\& !msf_active \&\& parallel > 1) \&\& false) return 0;/' > "$W/m38.txt"
    bg mutate_s "sched-ignores-msf" 's/dpsser_on \&\& !msf_active \&\& parallel > 1/dpsser_on \&\& (!msf_active || true) \&\& parallel > 1/' > "$W/m39.txt"
    bg mutate_s "sched-ignores-p" 's/dpsser_on \&\& !msf_active \&\& parallel > 1/dpsser_on \&\& !msf_active/' > "$W/m40.txt"
    bg mutate_s "sched-policy-unchecked" 's/if (pol != 1\.0) {/if (false) {/' > "$W/m41.txt"
    bg mutate_s "sched-slice-switch-ignored" 's/out->slice = slice_switch > 0 ? slice_switch : static_cast<int>(sl);/out->slice = static_cast<int>(sl) + 0 * slice_switch;/' > "$W/m42.txt"
    bg mutate_s "sched-slice-row-ignored" 's/out->slice = slice_switch > 0 ? slice_switch : static_cast<int>(sl);/out->slice = slice_switch;/' > "$W/m43.txt"
    bg mutate_s "sched-overlay-no-ser" 's/strata_one_set_num(out, "pair\.sched\.ser", r\.ser);/(void) 0;/' > "$W/m44.txt"
    bg mutate_s "sched-start-skipped" 's/if (sched_rows_from(\&rows_, ink_trace::dpsser(), ink_trace::dpsser_slice(), st_\.be->msf_active(), st_\.opts\.parallel, ink_trace::msf2(), ink_trace::msf_k(), \&sched_, why) != 0) return -1;/(void) 0;/' > "$W/m45.txt"
    bg mutate_s "sched-msf-read-before-init" 's/st_\.be->msf_active(), st_\.opts\.parallel/false, st_.opts.parallel/' > "$W/m46.txt"
    bg mutate_s "sched-env-not-set" 's/wrap_->family()->boot_facts = \&boot_facts_;/(void) 0;/' > "$W/m47.txt"
    bg mutate_s "sched-bad-ser-row-accepted" 's/(pol != 0\.0 \&\& pol != 1\.0)/false/' > "$W/m48.txt"
    # U-WRAP (ID-3): the effective rows, draft_ok, the hooks of the seam
    bg mutate_s "keep-msf-k-with-msf2-off" 's/out->keep = msf2_on ? msf_k : parallel;/out->keep = msf_k + 0 * (msf2_on ? 1 : 0);/' > "$W/m49.txt"
    bg mutate_s "forest-ignores-p" 's/out->forest = std::min(parallel, msf_k);/out->forest = msf_k;/' > "$W/m50.txt"
    bg mutate_s "rows-written-without-msf" 's/if (r\.msf) {/if (true) {/' > "$W/m51.txt"
    bg mutate_s "msf-flag-not-set" 's/out->msf = msf_active;/out->msf = false;/' > "$W/m52.txt"
    bg mutate_s "draft-ok-adl-not-read" 's/ \&\& ink_trace::adl_drafts_ok(); };/; };/' > "$W/m53.txt"
    bg mutate_s "draft-ok-ready-not-read" 's/ \&\& st_\.be->dspark_ready() \&\& ink_trace::adl_drafts_ok()/ \&\& ink_trace::adl_drafts_ok()/' > "$W/m54.txt"
    bg mutate_s "draft-ok-present-not-read" 's/ \&\& st_\.mf->m\.dspark\.present \&\& st_\.be->dspark_ready()/ \&\& st_.be->dspark_ready()/' > "$W/m55.txt"
    bg mutate_s "draft-ok-draft-on-not-read" 's/return st_\.draft_on \&\& /return /' > "$W/m56.txt"
    bg mutate_s "forest-slots-not-set" 's/c\.forest_slots = sched_\.forest;/(void) 0;/' > "$W/m57.txt"
    bg mutate_s "hook-resident-not-bound" 's/draft\.hooks\.resident = h\.resident;/(void) h;/' > "$W/m58.txt"
    bg mutate_s "hook-read-end-not-bound" 's/draft\.hooks\.read_end = h\.read_end;/(void) h;/' > "$W/m59.txt"
    bg mutate_s "hook-ready-not-bound" 's/draft\.hooks\.ready = h\.ready;/(void) h;/' > "$W/m60.txt"
    bg mutate "port-bind-always-dpsser" ink_one_port.h 's/if (be->msf_active()) be->df2_bind_slot(slot); else be->dpsser_bind(slot);/be->dpsser_bind(slot);/' > "$W/m61.txt"
    # U-SCAP (ESC-ID3-HOLES H3): the card slots that dev_read gives to the admit (T13, T13b)
    bg mutate_s "scap-zero" 's/in->s_cap = sched_\.ser == 1 ? 1 : .*;$/in->s_cap = 0; (void) P;/' > "$W/m62.txt"
    bg mutate_s "scap-p-under-dpsser" 's/sched_\.ser == 1 ? 1 : //' > "$W/m63.txt"
    bg mutate_s "scap-ignores-msf" 's/(st_\.be->msf_active() ? std::min(P, ink_trace::msf_k()) : P)/P/' > "$W/m64.txt"
    bg mutate_s "scap-msf-without-k" 's/std::min(P, ink_trace::msf_k())/P/' > "$W/m65.txt"
    # U8-B: the check reads the chunk that the runner gave the core (T10, T10b)
    bg mutate_s "chunk-run-ignored" 's/const int be_chunk = run_chunk > 0 ? run_chunk : st_\.opts\.chunk;/const int be_chunk = st_.opts.chunk + 0 * run_chunk;/' > "$W/m66.txt"
    bg mutate_s "chunk-run-no-fallback" 's/const int be_chunk = run_chunk > 0 ? run_chunk : st_\.opts\.chunk;/const int be_chunk = run_chunk;/' > "$W/m67.txt"
    bg mutate_s "chunk-run-before-init" '/const int run_chunk = one_sched_run_chunk_ref();/d;s/^        std::string e;$/        std::string e; const int run_chunk = one_sched_run_chunk_ref();/' > "$W/m68.txt"
    wait
    cat "$W"/m[1-9].txt "$W"/m1[0-9].txt "$W"/m2[0-9].txt "$W"/m3[0-9].txt "$W"/m4[0-9].txt "$W"/m5[0-9].txt "$W"/m6[0-8].txt
    [ ! -f "$W/mut_bad" ] || fail "a mutation was not caught"
fi

# ---------------------------------------------------------------- part 3: the REAL one main with the seam symbols, on the real data files of Inkling2
M3="$W/m3"; mkdir -p "$M3"
cat > "$M3/seamfam.cpp" <<'EOT'
#define INK_ONE_SEAM_SYMBOLS 1
#include "stub.h"
#include "strata/core/vmm.hpp"
void strata::artifact::StrataFileReader::close() {}
namespace strata::core {   // a host build has no card (the same stubs as I-WRAP.sh part 4)
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool vmm_copy_d2d(void*, const void*, uint64_t) { return false; }
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
VmmChunk VmmRange::unmap(int64_t) { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
}  // namespace strata::core
// U2b: a stub that answers a forward pass: each logits row has ONE high value at the token 100 (never the end token), so a GEN request runs with the real core loop.
struct GStub : Stub {
    bool forward_batch(const ink2::StepBatch& b, float* lg, ink2::TapCapture*, std::string&) override {
        const size_t V = 200058;
        const int n = b.count_logits();
        for (int k = 0; k < n; ++k) { float* r = lg + static_cast<size_t>(k) * V; std::memset(r, 0, V * sizeof(float)); r[100] = 30.0f; }
        return true;
    }
};
int main(int argc, char** argv) {
    // argv: dir base-facts flags...  (the pair file and the profile come from the environment, as in ink_main.cpp)
    ink2::InkModelFile mf;
    mf.m.c.vocab_unpadded = 200058; mf.m.c.vocab_padded = 201024; mf.m.c.eos_token_id = 11; mf.m.c.eot_token_id = 12;
    GStub be;
    if (std::getenv("STUB_CAN_UNPARK") != nullptr && std::strcmp(std::getenv("STUB_CAN_UNPARK"), "0") == 0) be.can_unpark_ok = false;
    if (std::getenv("STUB_FAIL_UNPARK") != nullptr && std::strcmp(std::getenv("STUB_FAIL_UNPARK"), "1") == 0) be.restore_ok = false;
    ink_one_seam::Seam sm;
    ink_one_seam::Start s;
    s.be = &be; s.mf = &mf; s.opts.parallel = 2; s.opts.max_ctx = 4096; s.model_facts_base = argv[2];
    s.adl = (std::getenv("INK_ADL") != nullptr && std::strcmp(std::getenv("INK_ADL"), "1") == 0);
    std::string why;
    if (sm.start(s, &why) != 0) { std::fprintf(stderr, "[one-fault] INK_SEAM: %s\n", why.c_str()); return 2; }
    std::vector<std::string> extra;
    for (int i = 3; i < argc; ++i) extra.push_back(argv[i]);
    const int rc = sm.run_main(std::vector<std::string>(1, "x.gguf"), extra);
    for (const std::string& l : be.log) if (l.compare(0, 10, "park_slot(") == 0 || l.compare(0, 12, "unpark_slot(") == 0) std::fprintf(stderr, "[stublog] %s\n", l.c_str());
    return rc;
}
EOT
g++ $FL -DSTRATA_ONE_NO_MAIN -I"$(dirname "$SRC")" -I"$W" $INC -I"$S/src/one" "$S/src/one/one_main.cpp" "$M3/seamfam.cpp" -o "$M3/main_seam" 2> "$M3/build.txt" || { head -30 "$M3/build.txt"; fail "the build of one_main.cpp with the seam symbols"; }
mk3() {   # $1 = folder; $2 = the card_tok row (or "")
    mkdir -p "$1"
    printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$1/profile.txt"
    printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$1/pc.txt"
    cp "$S/data/one/pair-msi-stealth16-a1vig-ink.txt" "$1/pair.txt"
    if [ -n "$2" ]; then grep -v '^pair\.serve\.card_tok ' "$1/pair.txt" > "$1/p0.tmp"; mv "$1/p0.tmp" "$1/pair.txt"; printf 'pair.serve.card_tok %s\n' "$2" >> "$1/pair.txt"; fi   # U2b: the real file holds the row; one value only
}
run3() {   # $1 = folder; the rest = the flags of the main. Sets RC, OUT, ERR.
    local f=$1; shift
    RC=0
    env -i STRATA_ONE_PROFILE="$f/profile.txt" STRATA_ONE_PC="$f/pc.txt" STRATA_ONE_PAIR="$f/pair.txt" "$M3/main_seam" "$f" "$S/data/one/gen/ink.model-facts.txt" "$@" > "$f/out.txt" 2> "$f/err.txt" < /dev/null || RC=$?
    OUT=$(cat "$f/out.txt"); ERR=$(cat "$f/err.txt")
}
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }
mk3 "$M3/a" 1; run3 "$M3/a" --check
[ "$RC" = 0 ] || fail "part 3: the real data with the seam: --check exit $RC: $OUT $ERR"
has "$OUT" '"vocab":"200058"' || fail "part 3: the width of the logits row is not 200058: $OUT"
has "$OUT" '"stop_ids":"2"' || fail "part 3: stop_ids is not 2 (the loader rows eos and eot must be in the facts): $OUT"
has "$OUT" '"card_tok":"1"' || fail "part 3: card_tok does not come from the row pair.serve.card_tok 1: $OUT"
has "$OUT" '"max_slots":"2"' && has "$OUT" '"max_ctx":"4096"' || fail "part 3: the slots and the context of the argument list: $OUT"
mk3 "$M3/b" 0; run3 "$M3/b" --check
[ "$RC" = 0 ] && has "$OUT" '"card_tok":"0"' || fail "part 3: card_tok 0: exit $RC: $OUT $ERR"
echo "RUN  part 3: the one main with the seam symbols on the real Inkling2 data: --check ok, the row is 200058 wide, stop_ids 2 (eos + eot), card_tok from the row, the slots and the context from the argument list"
mk3 "$M3/c" 1; grep -v '^pair\.serve\.top_k_cap ' "$M3/c/pair.txt" > "$M3/c/p.tmp"; mv "$M3/c/p.tmp" "$M3/c/pair.txt"
run3 "$M3/c" --check
if [ "$RC" != 2 ] || ! has "$ERR" "pair.serve.top_k_cap"; then fail "part 3: no serve row: exit $RC must be 2 and name pair.serve.top_k_cap: $ERR"; fi
echo "RUN  part 3: a pair file without a serve row: exit 2 and the row name"
# U14 I-SER: the REAL one main reads the pair file copy of the seam. With INK_DPSSER=1 (a 2-slot start, stub MSF off) the main gets ser 1 and the STATE group sched shows it; with the switch unset the group shows ser 0
# although the real pair file holds the policy row 1 (the later row of the copy wins).
run3e() {   # $1 = folder; $2 = the environment settings (one word NAME=value or "-"); the rest = the flags of the main. Sets RC, OUT, ERR.
    local f=$1 e=$2; shift 2; [ "$e" = "-" ] && e="X_NONE=1"
    RC=0
    env -i STRATA_ONE_PROFILE="$f/profile.txt" STRATA_ONE_PC="$f/pc.txt" STRATA_ONE_PAIR="$f/pair.txt" "$e" "$M3/main_seam" "$f" "$S/data/one/gen/ink.model-facts.txt" "$@" > "$f/out.txt" 2> "$f/err.txt" < "${F_IN:-/dev/null}" || RC=$?
    OUT=$(cat "$f/out.txt"); ERR=$(cat "$f/err.txt")
}
mk3 "$M3/s1" ""; printf 'GEN 3 5,6\nQUIT\n' > "$M3/s1/in.txt"; F_IN="$M3/s1/in.txt" run3e "$M3/s1" INK_DPSSER=1
[ "$RC" = 0 ] && has "$ERR" '"sched":{"via":"one","ser":"1","steps":"' || fail "part 3 U14: INK_DPSSER=1, 2 slots: the STATE group sched must show ser 1: rc $RC $ERR"
mk3 "$M3/s0" ""; printf 'GEN 3 5,6\nQUIT\n' > "$M3/s0/in.txt"; F_IN="$M3/s0/in.txt" run3e "$M3/s0" -
[ "$RC" = 0 ] && has "$ERR" '"sched":{"via":"one","ser":"0","steps":"0"' || fail "part 3 U14: the switch unset: the STATE group sched must show ser 0 although the file row is 1: rc $RC $ERR"
echo "RUN  part 3: the real one main on the pair file copy of the seam: INK_DPSSER=1 gives the STATE group sched ser 1; the switch unset gives ser 0 (the policy row 1 of the file is replaced by the later row of the copy)"
# U2b (RULING-ISEAM-HOLES 1.3): a GEN request of 600 tokens through the REAL one main (the real core loop, Keep and Draft) with the stub backend. The one main calls serve_bind one time; the 4 real pair rows
# (pfx_step 512, pfx_rungs 16, pfx_tail 2) switch the shared start on: the backend gets ONE pfx_rung call at the position 512 (row 25). With no serve_bind there is no bind and no call.
gen3() {   # $1 = the binary; $2 = the folder (the real pair file as it is). Sets RC, OUT, ERR.
    local bin=$1 f=$2
    mk3 "$f" ""
    printf 'GEN 3 %s\nQUIT\n' "$(seq -s, 1 600)" > "$f/in.txt"
    RC=0
    env -i STRATA_ONE_PROFILE="$f/profile.txt" STRATA_ONE_PC="$f/pc.txt" STRATA_ONE_PAIR="$f/pair.txt" "$bin" "$f" "$S/data/one/gen/ink.model-facts.txt" > "$f/out.txt" 2> "$f/err.txt" < "$f/in.txt" || RC=$?
    OUT=$(cat "$f/out.txt"); ERR=$(cat "$f/err.txt")
}
gen3 "$M3/main_seam" "$M3/g"
[ "$RC" = 0 ] || fail "part 3 GEN: the one main with the seam: exit $RC: $OUT $ERR"
[ "$(printf '%s\n' "$OUT" | grep -c '^T 100$')" = 3 ] && has "$OUT" "DONE" || fail "part 3 GEN: the request must answer 3 tokens (T 100) and DONE: $OUT"
[ "$(printf '%s\n' "$ERR" | grep -c '^\[stublog\] park_slot(')" = 1 ] && has "$ERR" "[stublog] park_slot(0,512)" || fail "part 3 GEN: the backend must get ONE park_slot(0,512) call through serve_bind + core bind_park_share: $(printf '%s\n' "$ERR" | grep stublog)"
echo "RUN  part 3: a GEN request of 600 tokens on the real one main: serve_bind binds Wrap::park_port() + core Keep, ONE park_slot(0,512) reaches the backend"
# KEEPREVIEW H5: with INK_ADL=1, serve_bind zeroes keep.cfg.pfx_* and one_main must NOT override it with bind_park_share (zero park_slot calls)
mk3 "$M3/g_adl" ""
printf 'GEN 3 %s\nQUIT\n' "$(seq -s, 1 600)" > "$M3/g_adl/in.txt"
RC=0
env -i INK_ADL=1 STRATA_ONE_PROFILE="$M3/g_adl/profile.txt" STRATA_ONE_PC="$M3/g_adl/pc.txt" STRATA_ONE_PAIR="$M3/g_adl/pair.txt" "$M3/main_seam" "$M3/g_adl" "$S/data/one/gen/ink.model-facts.txt" > "$M3/g_adl/out.txt" 2> "$M3/g_adl/err.txt" < "$M3/g_adl/in.txt" || RC=$?
[ "$RC" = 0 ] || fail "part 3 H5 (INK_ADL=1): exit $RC: $(cat "$M3/g_adl/err.txt")"
[ "$(grep -c '^\[stublog\] park_slot(' "$M3/g_adl/err.txt")" = 0 ] || fail "part 3 H5 (INK_ADL=1): one_main overrode INK_ADL disablement: $(grep stublog "$M3/g_adl/err.txt")"
echo "RUN  part 3 H5: INK_ADL=1 disables shared starts end to end in real one_main (0 park_slot calls)"
# ESC T3: real seam + real one_main.cpp with stub can_unpark_slot switch (Case 1: says no -> local reuse kept, 0 unpark_slot; Case 2: says yes, unpark_slot returns false -> 1 unpark_slot, DONE reuse 0).
# Request 1 seeds shared rungs 512 and 1024; Request 2 puts 400 local tokens into slot 0; Request 3 matches both 400 local and 1024 shared.
run_t3_case() {   # $1 = folder; $2 = extra env VAR=VAL
    local f=$1 ev=$2
    mk3 "$f" ""
    python3 - "$M3/main_seam" "$f" "$S/data/one/gen/ink.model-facts.txt" "$ev" <<'PY' || return 1
import os, subprocess, sys
exe, folder, mf, ev = sys.argv[1:5]
k, v = ev.split("=", 1)
env = {
    "STRATA_ONE_PROFILE": folder + "/profile.txt",
    "STRATA_ONE_PC": folder + "/pc.txt",
    "STRATA_ONE_PAIR": folder + "/pair.txt",
    k: v,
}
p1 = list(range(1, 1101))
p2 = list(range(1, 401))
p3 = list(range(1, 1201))
reqs = [
    "GEN 1 " + ",".join(map(str, p1)) + "\n",
    "GEN 1 " + ",".join(map(str, p2)) + "\n",
    "GEN 1 " + ",".join(map(str, p3)) + "\n",
]
proc = subprocess.Popen([exe, folder, mf], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True)
out_lines = []
while True:
    line = proc.stdout.readline()
    if not line:
        break
    out_lines.append(line)
    if line.startswith("READY"):
        break
for rq in reqs:
    proc.stdin.write(rq)
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line:
            break
        out_lines.append(line)
        if line.startswith("DONE ") or line.startswith("ERR "):
            break
proc.stdin.write("QUIT\n")
proc.stdin.flush()
rem_out, err_txt = proc.communicate(timeout=30)
if rem_out:
    out_lines.append(rem_out)
open(folder + "/out.txt", "w").write("".join(out_lines))
open(folder + "/err.txt", "w").write(err_txt)
sys.exit(proc.returncode)
PY
}
run_t3_case "$M3/t3_c1" "STUB_CAN_UNPARK=0" || fail "part 3 T3 case 1 (can_unpark=0): failed: $(cat "$M3/t3_c1/err.txt")"
t3_c1_unp=$(grep -c '^\[stublog\] unpark_slot(' "$M3/t3_c1/err.txt" || true)
t3_c1_r3=$(grep '^DONE ' "$M3/t3_c1/out.txt" | sed -n '3p' | awk '{print $9}')
[ "$t3_c1_unp" = 0 ] || fail "part 3 T3 case 1: expected 0 unpark_slot lines, got $t3_c1_unp"
[ "$t3_c1_r3" = 400 ] || fail "part 3 T3 case 1: expected local reuse 400 on req 3, got '$t3_c1_r3' ($(grep '^DONE ' "$M3/t3_c1/out.txt"))"
echo "RUN  part 3 T3 case 1: can_unpark_slot=false keeps local reuse 400 with 0 unpark_slot calls"
run_t3_case "$M3/t3_c2" "STUB_FAIL_UNPARK=1" || fail "part 3 T3 case 2 (unpark fails): failed: $(cat "$M3/t3_c2/err.txt")"
t3_c2_unp=$(grep -c '^\[stublog\] unpark_slot(' "$M3/t3_c2/err.txt" || true)
t3_c2_r3=$(grep '^DONE ' "$M3/t3_c2/out.txt" | sed -n '3p' | awk '{print $9}')
[ "$t3_c2_unp" = 1 ] || fail "part 3 T3 case 2: expected 1 unpark_slot line, got $t3_c2_unp"
[ "$t3_c2_r3" = 0 ] || fail "part 3 T3 case 2: expected DONE reuse 0 on req 3 after failed unpark, got '$t3_c2_r3' ($(grep '^DONE ' "$M3/t3_c2/out.txt"))"
echo "RUN  part 3 T3 case 2: unpark_slot=false makes 1 unpark_slot call and resets DONE reuse to 0"
# the mutation: the seam does not set serve_bind -> no bind -> no park_slot -> the same check must fail
MS="$M3/mut"; mkdir -p "$MS/inkling2"; ln -s "$S/src/one" "$MS/one"
for f in "$S"/src/inkling2/*; do [ "$(basename "$f")" = ink_one_seam.h ] || ln -s "$f" "$MS/inkling2/$(basename "$f")"; done
sed -e '/wrap_->family()->serve_bind = &Seam::serve_bind;/d' "$SRC" > "$MS/inkling2/ink_one_seam.h"
cmp -s "$SRC" "$MS/inkling2/ink_one_seam.h" && fail "part 3 mutation: the line that sets serve_bind was not found in the seam"
g++ $FL -DSTRATA_ONE_NO_MAIN -I"$MS/inkling2" -I"$W" $INC -I"$S/src/one" "$S/src/one/one_main.cpp" "$M3/seamfam.cpp" -o "$M3/main_seam_nobind" 2> "$M3/build_mut.txt" || { head -30 "$M3/build_mut.txt"; fail "the build of the part 3 mutation"; }
gen3 "$M3/main_seam_nobind" "$M3/gm"
if [ "$RC" = 0 ] && [ "$(printf '%s\n' "$ERR" | grep -c '^\[stublog\] park_slot(')" = 1 ]; then fail "part 3 mutation NOT caught: the seam does not set serve_bind, but the backend still got the park_slot call"; fi
echo "MUT  caught: part 3: the seam does not set serve_bind: no park_slot call reaches the backend"

# ---------------------------------------------------------------- the source rules (the header holds no loop, no sampler, no parser and no table)
for pat in 'std::mt19937' 'softmax' 'getenv' 'strata_one_env("STRATA_ONE_PFX' 'class Slots' 'struct Slots'; do
    grep -q "$pat" "$SRC" && fail "the seam holds $pat (no second wiring: ruling 2.4 item 2)"
done
echo "SRC  the seam holds no sampler, no slot table, no environment read of a lever switch"
# U8-B: no host build compiles the card backend: the 2 lines that give the seam its value are checked here (eff_chunk goes to runner_->init; the runner gives it to the core)
grep -q 'runner_->init(max_slots_, std::max(256, opts.max_ctx), eff_chunk, ' "$S/src/inkling2/cuda/ink_cuda_backend.cu" || fail "U8-B: the CUDA runner no longer gets eff_chunk: check the chunk of the backend in Seam::start again"
grep -q '^            one_sched_run_chunk_ref() = chunk; ' "$S/src/inkling2/cuda/ink_runner.cuh" || fail "U8-B: the CUDA runner no longer gives its chunk to the core (one_sched_run_chunk_ref): Seam::start would read opts.chunk"
echo "SRC  the CUDA backend gives eff_chunk to its runner, and the runner gives it to the core (one_sched_run_chunk_ref)"
# U2b: the 4 rows stand one time each in the real pair file, and the pin of the file and of the inventory is right (sha256sum -b, as E34-FIX wrote it)
for r in 'pair.serve.card_tok 0' 'pair.keep.pfx_step 512' 'pair.keep.pfx_rungs 16' 'pair.keep.pfx_tail 2' 'pair.keep.pfx_keep_max 16' 'pair.keep.pfx_budget_mib 6080' 'pair.keep.pfx_pin_min 1' 'pair.keep.ckpt_slots 1'; do
    [ "$(grep -c "^$r\$" "$PAIR")" = 1 ] || fail "the pair file must hold the row '$r' one time"
done
[ "$(grep -c '^pair\.keep\.pfx_\|^pair\.serve\.card_tok ' "$PAIR")" = 7 ] || fail "the pair file holds a double row of the 7 lever rows"
for r in 'pair.keep.ckpt_min_prompt 16' 'pair.keep.max_defer 64'; do   # U8 SEAM-ROWS
    [ "$(grep -c "^$r\$" "$PAIR")" = 1 ] || fail "the pair file must hold the row '$r' one time (ILOOP-GROUP-r0-opus F1, F2)"
done
for r in 'pair.sched.ser 1' 'pair.sched.ser_slice 0'; do   # U14 I-SER
    [ "$(grep -c "^$r\$" "$PAIR")" = 1 ] || fail "the pair file must hold the row '$r' one time (RULING-L-DPSSER.md 3 U14)"
done
for r in 'pair.draft.max_draft 11' 'pair.draft.head_tree 12' 'pair.draft.head_fused 12' 'pair.draft.forest 0'; do   # U-WRAP: the 4 drafter rows of the Inkling2 pair file (CARRIED: RULING-ID3-UNITS.md 3)
    [ "$(grep -c "^$r\$" "$PAIR")" = 1 ] || fail "the pair file must hold the row '$r' one time (U-WRAP)"
done
for f in pair-msi-stealth16-a1vig-ink.txt INVENTORY.txt; do
    (cd "$S/data/one" && grep " \*$f\$" DATA.SHA256 | sha256sum -c - > /dev/null 2>&1) || fail "the pin of $f in DATA.SHA256 is not right (sha256sum -b $f)"
done
echo "SRC  the 4 lever rows of the Inkling2 pair file stand one time each; the pin of the pair file and of INVENTORY.txt is right"

echo "PASS I-SEAM"
