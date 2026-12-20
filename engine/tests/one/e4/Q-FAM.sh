#!/bin/bash
# Q-FAM.sh - E4 unit Q-FAM: host test of engine/src/qwen4/qwen4_family.hpp, the Qwen4 family of the ONE engine. ASD-STE100.
# Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 6 row Q-FAM; form of engine/tests/one/e2/MAIN.sh (the real one_main.cpp with ONE family in the build).
# Needs g++ and Python 3 (no CUDA, no model, no box). The trunk calls are stubs (class Stub, written below): the seam FamilyOps of the header.
# Cases:
#   A (unit, famtest.cpp): the adapter fills each required call and leaves fused_step and experts NULL; the 3 chain calls are set;
#      accepts: the real facts file of Qwen4 (src/qwen4/gen/qwen4.model-facts.txt) + the 2 rows that Q-DATA adds -> accepted; each removed row and a changed compiled size
#      -> a refusal that names the row; spec rows (names, rollback, the paged kind with 0 bytes, the bytes from the trunk plan); kv_pos_bytes of the formats;
#      step: the batch contract (n_pass, image rows, closed slot, too many rows, two verify values, a bad out row); commit (n_keep >= 1); the chain calls take 0 drafted tokens.
#   B (MAIN, the real src/one/one_main.cpp + the Qwen4 family + the stub): --check = STATE line (paged, chain, kv_pos_b, state_slot_b), a removed row = exit 2 and its name,
#      a changed size = exit 2 and its name, a serve run, and a paged KV family gets NO ParkPort (B1 fix of ef73efe) also when the family can save an image.
#   C (source rules): no getenv, no fused_step set, no experts set, no literal number of 3 digits in the code, no second scheduler, pool or parser.
# It prints PASS Q-FAM and exits 0, or it prints the failed check and exits 1. Run from any folder in WSL or Linux.
# ONE_QFAM_SRC (default src/qwen4/qwen4_family.hpp): the file under test; a path that does not exist gives the failing-first run.
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
SRC=${ONE_QFAM_SRC:-$S/src/qwen4/qwen4_family.hpp}
O=${TMPDIR:-/tmp}/q_fam_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
F="-std=c++17 -Wall -Wextra -Werror -pthread"
INC="-I $S/src/one -I $S/src -I $S/src/qwen4 -I $S/include"
fail() { echo "FAIL Q-FAM: $*"; exit 1; }

[ -f "$SRC" ] || fail "$SRC does not exist"
GENFACTS=$S/src/qwen4/gen/qwen4.model-facts.txt
[ -f "$GENFACTS" ] || fail "$GENFACTS does not exist"

# ---- the stub of the trunk calls (the seam FamilyOps) -------------------------------------------------------------------------------------------------------
cat > "$O/stub.hpp" <<'CPP'
#pragma once
#include QFAM_HDR
#include <chrono>
#include <cstdlib>
#include <thread>
struct Stub : qwen4::FamilyOps {
    int opens = 0, closes = 0, steps = 0, commits = 0, resets = 0, slot_opens = 0, heads = 0, observes = 0, catchups = 0, binds = 0, saves = 0;
    int last_commit_slot = -1, last_commit_keep = -1, last_rows = 0, last_head_n = 0, last_head_step = 0;
    int64_t last_observe_p0 = -1; int last_observe_n = 0; int64_t last_catch_end = -1;
    int mode = 0;          // 0 host logits; 1 card token for a row with want 2; 2 BROKEN: a card token for a row that asked for logits; 3 BROKEN: a wrong n_logits
    int image = -1;        // -1: the env TOY_SAVE decides; 0 / 1: forced
    int head_bad_tok = 0;  // nonzero: replace the last result
    bool trace_offers = false;  // main protocol only, keep A's width diagnostics
    int last_catch_slot = -1, last_observe_slot = -1;
    const void* last_tap = nullptr;
    int tap_clobbers = 0;
    int max_verify_batch = 0;
    const void* kv = nullptr;
    int V = 0;
    std::vector<float> lg, tapbuf; std::vector<int32_t> tk; std::vector<uint8_t> fin; const void* tap0[1] = {nullptr};
    bool open(const strata_reader*, const qwen4::TrunkDims& d, std::string*) override { ++opens; V = (int) d.vocab; return true; }
    void close() override { ++closes; }
    void bind_kv(const void* t) override { ++binds; kv = t; }
    int64_t idx_state_bytes(const qwen4::TrunkDims&, int) override { return 1000; }
    int64_t head_state_bytes(const qwen4::TrunkDims&, int) override { return 500; }
    bool can_image() override { if (image >= 0) return image == 1; const char* v = std::getenv("TOY_SAVE"); return v != nullptr && v[0] == '1'; }
    bool slot_open(int, std::string*) override { ++slot_opens; return true; }
    void slot_reset(int) override { ++resets; }
    bool step(const strata_fam_batch& b, strata_fam_out* out, std::string*) override {
        ++steps; last_rows = b.n;
        if (steps <= 2) {
            const char* ms = std::getenv("TOY_STEP_MS");
            if (ms != nullptr && ms[0] != 0) std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(ms)));
        }
        int nw = 0, nv = 0;
        for (int i = 0; i < b.n; ++i) {
            if (b.rows[i].want_logits != 0) ++nw;
            if (b.rows[i].verify != 0) ++nv;
        }
        if (nv > max_verify_batch) max_verify_batch = nv;
        if (nv) std::fprintf(stderr, "Q4_VERIFY %d\n", nv);
        if (nv > 8) return false;
        lg.assign((size_t) nw * (size_t) V, 0.0f); tk.assign((size_t) nw, -1); fin.assign((size_t) nw, 1);
        tapbuf.assign((size_t) b.n, 0.0f);
        int k = 0; bool any = false;
        for (int i = 0; i < b.n; ++i) {
            tapbuf[(size_t) i] = (float) (b.rows[i].slot * 1000 + b.rows[i].pos);
            if (b.rows[i].want_logits == 0) continue;
            const int nxt = (b.rows[i].tok + 1) % V;
            lg[(size_t) k * (size_t) V + (size_t) nxt] = 1.0f;
            if ((mode == 1 && b.rows[i].want_logits == 2) || mode == 2) { tk[(size_t) k] = nxt; any = true; }
            ++k;
        }
        out->logits = lg.data(); out->n_logits = mode == 3 ? nw + 1 : nw;
        if (any) { out->tok = tk.data(); out->finite = fin.data(); }
        tap0[0] = tapbuf.data(); out->taps.n_taps = 1; out->taps.tap_width = 1; out->taps.ptrs = tap0;
        return true;
    }
    bool commit(int slot, int n_keep, std::string*) override { ++commits; last_commit_slot = slot; last_commit_keep = n_keep; return true; }
    int save(int, int64_t, void* image_p) override { ++saves; if (image_p != nullptr) static_cast<unsigned char*>(image_p)[0] = 7; return 0; }
    int restore(int, int64_t, const void*) override { return 0; }
    bool chain_head(const int* slots, const int64_t*, const int32_t* tok, int n, int step, int32_t* next_tok, std::string*) override {
        ++heads; last_head_n = n; last_head_step = step;
        for (int i = 0; i < n; ++i) next_tok[i] = (tok[i] + 1) % V;
        if (head_bad_tok && n > 0) next_tok[n - 1] = head_bad_tok;
        std::string batch = "Q4_HEAD " + std::to_string(n);
        if (trace_offers) {
            for (int i = 0; i < n; ++i)
                batch += " " + std::to_string(slots[i]) + ":" + std::to_string(next_tok[i]);
        }
        std::fprintf(stderr, "%s\n", batch.c_str());
        return true;
    }
    bool chain_observe(int slot, const strata_dr_taps* taps, int64_t p0, int n, std::string* why) override {
        ++observes; last_observe_p0 = p0; last_observe_n = n;
        if (taps != nullptr && taps->n_taps > 0 && taps->ptrs != nullptr && taps->ptrs[0] != nullptr && !tapbuf.empty()) {
            last_observe_slot = slot; last_tap = taps->ptrs[0];
            const float* p = static_cast<const float*>(taps->ptrs[0]);
            if (p >= tapbuf.data() && p < tapbuf.data() + tapbuf.size()) {
                for (int i = 0; i < n; ++i) {
                    if (p[i] != (float) (slot * 1000 + (p0 + i))) {
                        ++tap_clobbers;
                        if (why) *why = "cross-slot tap clobber";
                        return false;
                    }
                }
            }
        }
        return true;
    }
    bool chain_catch_up(int slot, int64_t end, std::string*) override { ++catchups; last_catch_slot = slot; last_catch_end = end; return true; }
};
CPP

# ---- case A: the unit test ----------------------------------------------------------------------------------------------------------------------------------
cat > "$O/famtest.cpp" <<'CPP'
#include "stub.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>
static int bad = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL Q-FAM A: %s (line %d)\n", msg, __LINE__); ++bad; } } while (0)
static std::string slurp(std::FILE* f) { std::rewind(f); std::string s; char b[512]; size_t n; while ((n = std::fread(b, 1, sizeof b, f)) > 0) s.append(b, n); return s; }
static const char* kBase = FACTS_FILE;          // the real facts + the 2 rows of Q-DATA
static const char* kTmp = FACTS_TMP;
// the facts of kBase without the row `skip` (key without "m."), and with a row `set` replaced (key, value)
static strata_one_facts load(const char* skip, const char* setk = nullptr, const char* setv = nullptr) {
    std::ifstream in(kBase); std::ofstream out(kTmp); std::string line;
    while (std::getline(in, line)) {
        if (skip != nullptr && line.compare(0, std::strlen(skip) + 1, std::string(skip) + " ") == 0) continue;
        if (setk != nullptr && line.compare(0, std::strlen(setk) + 1, std::string(setk) + " ") == 0) { out << setk << " " << setv << "\n"; continue; }
        out << line << "\n";
    }
    out.close();
    strata_one_facts f; std::memset(&f, 0, sizeof f);
    if (strata_one_load_kv(&f, kTmp, "m.") < 0) std::printf("FAIL Q-FAM A: facts do not load\n");
    return f;
}
static strata_fam_row row(int slot, long long pos, int tok, int want, int verify = 0, int embed = 0) {
    strata_fam_row r; std::memset(&r, 0, sizeof r); r.slot = slot; r.pos = pos; r.tok = tok; r.want_logits = want; r.verify = verify; r.embed_row1 = embed; return r;
}
static strata_fam_batch batch(const std::vector<strata_fam_row>& v, int n_pass = 1, int taps = 0) {
    strata_fam_batch b; std::memset(&b, 0, sizeof b); b.n = (int) v.size(); b.rows = v.data(); b.n_pass = n_pass; b.want_taps = taps; return b;
}

int main() {
    std::FILE* lg = std::tmpfile();
    Stub st;
    qwen4::Family fam(&st, lg);
    strata_family* f = fam.port();
    // 1. the port: each required call is set, the optional ones are as the design says
    CHECK(strata_fam_valid(f) == 1, "each required call is set");
    CHECK(strata_fam_chain_valid(f) == 1, "the 3 chain calls are set");
    CHECK(f->fused_step == nullptr, "fused_step is NULL");
    CHECK(f->experts == nullptr, "experts is NULL (unit Q-MEM sets it)");
    CHECK(f->kv_pos_bytes != nullptr, "kv_pos_bytes is set (the KV is paged)");
    CHECK(f->kv_table == nullptr, "kv_table is set by the core, not by the family");
    // 2. accepts: the real facts pass; each removed row and a changed size are refused with the row name
    strata_one_facts ok = load(nullptr);
    char why[400] = "";
    CHECK(f->accepts(f, &ok, why, sizeof why) == 0, "the real facts of Qwen4 are accepted");
    CHECK(f->verify_max == 8, "accepts sets verify_max to m_forest_cap (8)");
    CHECK(fam.accepted() && fam.dims().n_trunk == 40, "the dims are read (n_trunk = layers - drafter layers)");
    CHECK(fam.idx_block() == 4, "the row m.indexer.block is read");
    const char* gone[] = {"hidden_size", "vocab_size", "ssm.state_size", "attn.key_length", "n_routed_experts", "drafter.layers", "hc.count", "ple.dim", "indexer.top_k",
                          "reserve.m_forest_cap", "indexer.block", "rope.dim", "ssm.conv_kernel", "num_hidden_layers", "full_attn_interval"};
    for (const char* g : gone) {
        strata_one_facts x = load(g);
        why[0] = '\0';
        const int rc = f->accepts(f, &x, why, sizeof why);
        const std::string need = std::string("m.") + g;
        CHECK(rc != 0, ("accepts must refuse without " + need).c_str());
        CHECK(std::string(why).find(need) != std::string::npos, ("the refusal must name " + need + ", it says: " + why).c_str());
        CHECK(!fam.accepted(), "a refused check leaves accepted false");
        CHECK(f->verify_max == 0, "a refused accepts clears verify_max to 0");
        strata_one_facts_free(&x);
    }
    {   // a compiled size that differs
        strata_one_facts x = load(nullptr, "hidden_size", "4096");
        why[0] = '\0';
        CHECK(f->accepts(f, &x, why, sizeof why) != 0 && std::string(why).find("m.hidden_size") != std::string::npos, "hidden_size 4096 is refused with the row name");
        strata_one_facts_free(&x);
        strata_one_facts y = load(nullptr, "indexer.block", "0");
        why[0] = '\0';
        CHECK(f->accepts(f, &y, why, sizeof why) != 0 && std::string(why).find("m.indexer.block") != std::string::npos, "indexer.block 0 is refused with the row name");
        strata_one_facts_free(&y);
    }
    CHECK(f->accepts(f, &ok, why, sizeof why) == 0 && fam.accepted(), "the real facts are accepted again");
    // 3. before accepts-and-open the state calls are refused
    {
        strata_one_facts x = load("hidden_size");
        Stub s2; qwen4::Family f2(&s2, lg);
        int n = -1;
        CHECK(f2.port()->spec(f2.port(), &n) == nullptr && n == 0, "spec before accepts gives NULL");
        char w[100] = "";
        CHECK(f2.port()->kv_pos_bytes(f2.port(), 0, w, sizeof w) == -1 && w[0] != '\0', "kv_pos_bytes before accepts is -1 with a reason");
        CHECK(f2.port()->open(f2.port(), nullptr, w, sizeof w) == -1, "open before accepts is -1");
        strata_one_facts_free(&x);
    }
    // 3b. LENS-CARDROOM Fault 1: step_cap caps read_chunk by max_slots * read_slot_rows (q4-t3 1 slot: 9, not 33; q4-msq 4 slots: 36)
    {
        strata_one_facts x = load(nullptr);
        strata_one_set_num(&x, "pair.serve.read_chunk", 32);
        strata_one_set_num(&x, "pair.serve.read_slot_rows", 8);
        strata_one_set_num(&x, "pair.max_slots", 4);
        char w[200] = "";
        Stub s1; qwen4::Family f1(&s1, lg);
        f1.port()->max_slots = 1;
        CHECK(f1.port()->accepts(f1.port(), &x, w, sizeof w) == 0, "step_cap 1-slot accepts");
        const strata_reader rd1 = {};
        CHECK(f1.port()->open(f1.port(), &rd1, w, sizeof w) == 0, "step_cap 1-slot open");
        CHECK(f1.dims().batch_cap() == 9, "1-slot read_chunk=32 read_slot_rows=8 caps batch_cap at 9 (not 33)");
        f1.port()->close(f1.port());
        Stub s4; qwen4::Family f4(&s4, lg);
        f4.port()->max_slots = 4;
        CHECK(f4.port()->accepts(f4.port(), &x, w, sizeof w) == 0, "step_cap 4-slot accepts");
        CHECK(f4.port()->open(f4.port(), &rd1, w, sizeof w) == 0, "step_cap 4-slot open");
        CHECK(f4.dims().batch_cap() == 36, "4-slot read_chunk=32 read_slot_rows=8 keeps batch_cap at 36");
        f4.port()->close(f4.port());
        strata_one_facts_free(&x);
    }
    // 3c. Q4READ (sweep legs 8/16/32/64): step_cap follows the rows. read_chunk = read_slot_rows = R at 1 slot gives batch_cap R + 1; no fault.
    for (int R : {16, 32, 64}) {
        strata_one_facts x = load(nullptr);
        strata_one_set_num(&x, "pair.serve.read_chunk", R);
        strata_one_set_num(&x, "pair.serve.read_slot_rows", R);
        strata_one_set_num(&x, "pair.max_slots", 1);
        char w[200] = "";
        Stub s1; qwen4::Family f1(&s1, lg);
        f1.port()->max_slots = 1;
        CHECK(f1.port()->accepts(f1.port(), &x, w, sizeof w) == 0, "sweep 1-slot accepts");
        const strata_reader rd1 = {};
        CHECK(f1.port()->open(f1.port(), &rd1, w, sizeof w) == 0, "sweep 1-slot open");
        CHECK(f1.dims().batch_cap() == R + 1, "1-slot read_chunk = read_slot_rows = R: batch_cap = R + 1");
        f1.port()->close(f1.port());
        strata_one_facts_free(&x);
    }
    // 4. spec: the kinds, the rollback methods, the bytes (the arithmetic here is of the test: it is not read from the header)
    int n = 0;
    const strata_fam_state* sp = f->spec(f, &n);
    CHECK(sp != nullptr && n == 5, "5 state kinds: kv, gdn, ple_history, index_keys, mtp_head");
    if (sp != nullptr && n == 5) {
        CHECK(std::string(sp[0].name) == "kv" && sp[0].bytes_slot == 0 && sp[0].rollback == STRATA_FAM_RB_LENGTH, "kv: paged (0 bytes), rollback length");
        CHECK(std::string(sp[1].name) == "gdn" && sp[1].rollback == STRATA_FAM_RB_REPLAY_FROM_KEEP, "gdn: replay from keep");
        // 30 GDN layers; conv channels 2*128*16+4096 = 8192; history 8192*3*4; state 32*128*128*4; keep buffers 8*(2*8192+2*32)*4
        CHECK(sp[1].bytes_slot == 30ull * (8192ull * 3 * 4 + 32ull * 128 * 128 * 4 + 8ull * (2 * 8192 + 2 * 32) * 4), "gdn bytes = 30 layers of history + state + keep");
        CHECK(std::string(sp[2].name) == "ple_history" && sp[2].rollback == STRATA_FAM_RB_SNAPSHOT_PER_TOKEN, "ple_history: snapshot per token");
        // 1 PLE layer; history 3*3 rows of 4*2048 floats; snapshots 8 windows rows
        CHECK(sp[2].bytes_slot == 1ull * (9ull * 8192 * 4 + 8ull * 9 * 8192 * 4), "ple bytes = history + the snapshot of each window row");
        CHECK(std::string(sp[3].name) == "index_keys" && sp[3].rollback == STRATA_FAM_RB_SNAPSHOT_PER_TOKEN && sp[3].bytes_slot == 1000, "index_keys: the bytes of the backend");
        CHECK(std::string(sp[4].name) == "mtp_head" && sp[4].rollback == STRATA_FAM_RB_LENGTH && sp[4].bytes_slot == 500, "mtp_head: the bytes of the backend");
        for (int i = 0; i < n; ++i) CHECK(sp[i].in_image == 0, "no kind is in the image while the backend cannot image");
    }
    st.image = 1;
    sp = f->spec(f, &n);
    CHECK(sp != nullptr && n == 5 && sp[0].in_image == 0 && sp[1].in_image == 1 && sp[2].in_image == 1 && sp[3].in_image == 1 && sp[4].in_image == 1, "with can_image the non-paged kinds are in the image, the paged one is not");
    st.image = 0;
    // 5. kv_pos_bytes: 11 layers (10 QSA of the trunk + the MTP block); format 0: 2 arrays of 2*256*2 bytes = 2048. The indexer keys are not paged (ESC-Q-MEM fact 6): they are in the row index_keys.
    //    The formats 1 to 3 are not served on the KV range of the core (their arrays have different cell bytes; unit KV-PITCH): -1 with a reason.
    char w[200] = "";
    CHECK(f->kv_pos_bytes(f, 0, w, sizeof w) == 11 * 2048, "kv_pos_bytes format 0 = 11 layers of 2048 (K and V only)");
    for (int fm = 1; fm <= 3; ++fm) {
        w[0] = '\0';
        CHECK(f->kv_pos_bytes(f, fm, w, sizeof w) == -1 && std::string(w).find("not served on the KV range of the core") != std::string::npos, "a quantised format is -1 with the reason of kv_range_serves");
    }
    w[0] = '\0';
    CHECK(f->kv_pos_bytes(f, 4, w, sizeof w) == -1 && w[0] != '\0', "format 4 is -1 with a reason");
    CHECK(f->kv_pos_bytes(f, -1, w, sizeof w) == -1, "format -1 is -1");
    // 6. open, the slots, the kv table
    const strata_reader rd = {};
    CHECK(f->open(f, &rd, w, sizeof w) == 0 && st.opens == 1, "open reaches the backend with the dims");
    CHECK(st.V == 248320, "the backend got m.vocab of the file");
    int dummy_table = 0;
    f->kv_table = &dummy_table;
    CHECK(f->slot_open(f, 0) == 0 && f->slot_open(f, 1) == 0 && st.slot_opens == 2, "2 slots open");
    CHECK(st.kv == &dummy_table && st.binds == 1, "the core block table is bound once, before the first slot");
    CHECK(f->slot_open(f, -1) == -1, "a negative slot is refused");
    f->slot_reset(f, 0); f->slot_reset(f, 9);
    CHECK(st.resets == 1, "slot_reset reaches the backend for an open slot only");
    // 7. step: the contract of the batch
    {
        std::vector<strata_fam_row> v = {row(0, 0, 3, 0), row(0, 1, 4, 0), row(0, 2, 5, 1)};
        strata_fam_out out; strata_fam_batch b = batch(v, 1, 0);
        CHECK(f->step(f, &b, &out) == 0 && out.n_logits == 1 && st.steps == 1 && st.last_rows == 3, "a good batch runs");
        CHECK(out.taps.n_taps == 0, "want_taps 0: the taps are cleared");
        b = batch(v, 1, 1);
        CHECK(f->step(f, &b, &out) == 0 && out.taps.n_taps == 1, "want_taps 1: the taps of the backend stay");
        const int before = st.steps;
        b = batch(v, 2, 0);
        CHECK(f->step(f, &b, &out) == -1 && st.steps == before, "n_pass 2 is refused before the backend");
        std::vector<strata_fam_row> e = {row(0, 0, 3, 0, 0, 1)};
        b = batch(e);
        CHECK(f->step(f, &b, &out) == -1 && st.steps == before, "an image row is refused");
        std::vector<strata_fam_row> c = {row(7, 0, 3, 1)};
        b = batch(c);
        CHECK(f->step(f, &b, &out) == -1 && st.steps == before, "a slot that is not open is refused");
        std::vector<strata_fam_row> big;
        for (int i = 0; i < 9; ++i) big.push_back(row(0, i, 3, 0));   // m.reserve.m_forest_cap is 8 in the test facts
        b = batch(big);
        CHECK(f->step(f, &b, &out) == -1 && st.steps == before, "more rows than m.reserve.m_forest_cap are refused");
        std::vector<strata_fam_row> mv = {row(0, 0, 3, 0, 1), row(0, 1, 4, 1, 0)};
        b = batch(mv);
        CHECK(f->step(f, &b, &out) == -1 && st.steps == before, "two values of verify for one slot are refused");
        std::vector<strata_fam_row> wv = {row(0, 0, 3, 3)};
        b = batch(wv);
        CHECK(f->step(f, &b, &out) == -1 && st.steps == before, "want_logits 3 is refused");
        std::vector<strata_fam_row> two = {row(0, 0, 3, 1, 1), row(1, 0, 4, 1, 0)};
        b = batch(two);
        CHECK(f->step(f, &b, &out) == 0 && out.n_logits == 2, "two slots with different verify values run");
        std::vector<strata_fam_row> tokrow = {row(0, 0, 3, 2)};
        b = batch(tokrow);
        st.mode = 1;
        CHECK(f->step(f, &b, &out) == 0 && out.tok != nullptr && out.tok[0] == 4 && out.finite != nullptr, "a card token for a row that asked for it passes");
        st.mode = 2;
        std::vector<strata_fam_row> lrow = {row(0, 0, 3, 1)};
        b = batch(lrow);
        CHECK(f->step(f, &b, &out) == -1, "a card token for a row that asked for logits is a fault");
        st.mode = 3;
        CHECK(f->step(f, &b, &out) == -1, "a wrong n_logits is a fault");
        st.mode = 0;
        CHECK(f->step(f, nullptr, &out) == -1, "no batch is refused");
    }
    // 8. commit
    {
        CHECK(f->commit(f, 0, 0) == -1 && st.commits == 0, "n_keep 0 is refused before the backend");
        CHECK(f->commit(f, 0, 3) == 0 && st.commits == 1 && st.last_commit_slot == 0 && st.last_commit_keep == 3, "n_keep 3 reaches the backend");
        CHECK(f->commit(f, 6, 1) == -1 && st.commits == 1, "a slot that is not open is refused");
    }
    // 9. save and restore decline when the backend cannot image
    {
        unsigned char img[16] = {0};
        CHECK(f->save(f, 0, 4, img) == -1 && f->restore(f, 0, 4, img) == -1 && st.saves == 0, "save and restore decline (-1) while can_image is false");
        st.image = 1;
        CHECK(f->save(f, 0, 4, img) == 0 && st.saves == 1 && img[0] == 7 && f->restore(f, 0, 4, img) == 0, "with can_image they reach the backend");
        st.image = 0;
    }
    // 10. the chain calls take 0 drafted tokens
    {
        int slots[2] = {0, 1}; int64_t apos[2] = {5, 9}; int32_t tok[2] = {10, 20}, nt[2] = {-1, -1};
        const int h0 = st.heads, o0 = st.observes, c0 = st.catchups;
        CHECK(f->chain_head(f, nullptr, nullptr, nullptr, 0, 1, nullptr) == 0 && st.heads == h0, "chain_head with 0 slots answers 0 and calls no backend");
        CHECK(f->chain_observe(f, 0, nullptr, 0, 0) == 0 && st.observes == o0, "chain_observe with 0 rows answers 0");
        CHECK(f->chain_catch_up(f, 0, 0) == 0 && st.catchups == c0, "chain_catch_up with nothing to fill answers 0");
        CHECK(f->chain_head(f, slots, apos, tok, 2, 1, nt) == 0 && st.heads == h0 + 1 && st.last_head_n == 2 && nt[0] == 11 && nt[1] == 21, "chain_head with 2 slots runs");
        CHECK(f->chain_head(f, slots, apos, tok, -1, 1, nt) == -1 && f->chain_head(f, slots, apos, tok, 1, 0, nt) == -1, "a negative n and a step below 1 are refused");
        CHECK(st.last_head_step == 1, "chain_head forwards step 1");
        st.head_bad_tok = -5;
        CHECK(f->chain_head(f, slots, apos, tok, 1, 2, nt) == -1, "a token out of the vocabulary is a fault");
        st.head_bad_tok = -1;
        CHECK(f->chain_head(f, slots, apos, tok, 2, 2, nt) == -1 && st.last_head_step == 2, "reject token -1 at step 2");
        st.head_bad_tok = st.V - 1;
        CHECK(f->chain_head(f, slots, apos, tok, 2, 2, nt) == 0 && nt[0] == 11 && nt[1] == st.V - 1, "accept token V-1");
        st.head_bad_tok = st.V;
        CHECK(f->chain_head(f, slots, apos, tok, 2, 2, nt) == -1, "reject token V in second slot");
        st.head_bad_tok = 0;
        float a[4] = {16,17,18,19}, b[2] = {1007,1008};
        const void* pp[1] = {a}; strata_dr_taps taps = {1, 1, pp};
        CHECK(f->chain_observe(f, 0, &taps, -1, 1) == -1 && st.observes == o0, "reject negative p0 before observe");
        CHECK(f->chain_observe(f, 0, &taps, 16, 4) == 0 && st.last_observe_p0 == 16 && st.last_observe_n == 4, "chain_observe runs");
        CHECK(st.last_observe_slot == 0 && st.last_tap == a, "slot 0 tap buffer");
        pp[0] = b;
        CHECK(f->chain_observe(f, 1, &taps, 7, 2) == 0 && st.last_observe_slot == 1 && st.last_observe_p0 == 7 &&
              st.last_observe_n == 2 && st.last_tap == b, "slot 1 tap buffer and position");
        CHECK(f->chain_observe(f, 0, nullptr, 16, 4) == -1, "chain_observe with no tap rows is refused");
        CHECK(f->chain_observe(f, 5, &taps, 16, 4) == -1, "chain_observe for a slot that is not open is refused");
        CHECK(f->chain_catch_up(f, 1, 20) == 0 && st.last_catch_slot == 1 && st.last_catch_end == 20, "catch-up slot 1 end 20");
        CHECK(f->chain_catch_up(f, 1, -3) == -1, "a negative end is refused");
    }
    // 11. close
    f->close(f);
    CHECK(st.closes == 1, "close reaches the backend");
    CHECK(f->verify_max == 0, "close clears verify_max to 0");
    CHECK(f->step(f, nullptr, nullptr) == -1, "after close a step is refused");
    // 12. MS-CORE: plain prefill batch > 8 accepted via pair.serve.read_chunk + max_slots, while verify forest > 8 (m.reserve.m_forest_cap) is still refused
    {
        strata_one_facts ok2 = load(nullptr);
        strata_one_set(&ok2, "pair.serve.read_chunk", "32");
        CHECK(f->accepts(f, &ok2, why, sizeof why) == 0, "accepts with pair.serve.read_chunk 32 passes");
        f->max_slots = 4;
        CHECK(f->open(f, &rd, why, sizeof why) == 0, "open with read_chunk 32 and max_slots 4 passes");
        CHECK(fam.dims().batch_cap() == 36, "batch_cap() holds read_chunk + max_slots (32 + 4 = 36)");
        f->kv_table = &dummy_table;
        CHECK(f->slot_open(f, 0) == 0 && f->slot_open(f, 1) == 0 && f->slot_open(f, 2) == 0 && f->slot_open(f, 3) == 0, "4 slots open for plain prefill");
        std::vector<strata_fam_row> pf24;
        for (int s = 0; s < 4; ++s) for (int r = 0; r < 6; ++r) pf24.push_back(row(s, r, 3 + r, r == 5 ? 1 : 0, 0));
        strata_fam_out out2;
        strata_fam_batch b2 = batch(pf24);
        CHECK(f->step(f, &b2, &out2) == 0 && out2.n_logits == 4 && st.last_rows == 24, "4-slot plain prefill batch of 24 rows (> 8) passes");
        // Wavefront 3 slots read + 1 slot writes: 35 rows (within read_chunk + max_slots = 36) passes; 37 (> 36) is refused.
        std::vector<strata_fam_row> w35;
        for (int s = 0; s < 3; ++s) for (int r = 0; r < 11; ++r) w35.push_back(row(s, 6 + r, 3 + r, r == 10 ? 1 : 0, 0));
        w35.push_back(row(3, 6, 9, 1, 0));
        w35.push_back(row(3, 7, 10, 1, 0));
        b2 = batch(w35);
        CHECK(f->step(f, &b2, &out2) == 0 && st.last_rows == 35, "3 slots read + 1 slot write (35 <= 32 + 4) passes");
        std::vector<strata_fam_row> w37;
        for (int s = 0; s < 3; ++s) for (int r = 0; r < 12; ++r) w37.push_back(row(s, 17 + r, 3 + r, r == 11 ? 1 : 0, 0));
        w37.push_back(row(3, 8, 11, 1, 0));
        b2 = batch(w37);
        CHECK(f->step(f, &b2, &out2) == -1, "37 rows (> read_chunk + max_slots = 36) is refused");
        std::vector<strata_fam_row> vf9;
        for (int r = 0; r < 9; ++r) vf9.push_back(row(0, 6 + r, 3 + r, 1, 1));
        b2 = batch(vf9);
        CHECK(f->step(f, &b2, &out2) == -1, "verify window of 9 rows (> m.reserve.m_forest_cap 8) is still refused");
        f->close(f);
        f->max_slots = 0;
        strata_one_facts_free(&ok2);
    }
    const std::string log = slurp(lg);
    CHECK(log.find("[one-fault] QWEN4_FAMILY: step:") != std::string::npos, "a step fault is one [one-fault] line with the call name");
    CHECK(log.find("[one-fault] QWEN4_FAMILY: commit:") != std::string::npos, "a commit fault is one [one-fault] line");
    strata_one_facts_free(&ok);
    if (bad != 0) { std::printf("FAIL Q-FAM A: %d checks failed\n", bad); return 1; }
    std::printf("A ok\n");
    return 0;
}
CPP

# the facts of the test: the real Qwen4 facts file + the rows m.reserve.m_forest_cap and m.indexer.block (Q-DATA adds them; the test sets its own values) + the 4 reserve rows of MAIN
grep -v -E "^(reserve\.m_forest_cap|indexer\.block|reserve\.t1_stage_mib|reserve\.kv_move_visit_kb|reserve\.drafter_slot_mib|reserve\.drafter_kv_step_mib) " "$GENFACTS" > "$O/facts_base.txt" || true   # the rows of Q-DATA, if present, are replaced by the values of this test
printf 'reserve.m_forest_cap 8\nindexer.block 4\nreserve.t1_stage_mib 33\nreserve.kv_move_visit_kb 3.0\nreserve.drafter_slot_mib 0\nreserve.drafter_kv_step_mib 0\n' >> "$O/facts_base.txt"

g++ $F $INC -DQFAM_HDR="\"$SRC\"" -DFACTS_FILE="\"$O/facts_base.txt\"" -DFACTS_TMP="\"$O/facts_tmp.txt\"" -I "$O" "$O/famtest.cpp" -o "$O/famtest" || fail "the build of the unit test (A)"
"$O/famtest" || fail "case A: the unit test failed (the lines above)"

# C03: share the device doubles and SessionMem rig without running Q-STEP.
awk '/^#include QSTEP_HDR$/ {copy=1} /^static void case_a\(/ {exit} copy' "$D/Q-STEP.sh" > "$O/q4_rig.hpp"
g++ $F $INC -DQSTEP_HDR='"qwen4_family_step.hpp"' -DFACTS_FILE="\"$O/facts_base.txt\"" -I "$O" \
    "$D/../battery/q4_catch.cpp" -o "$O/catch" || fail "C03 build"
"$O/catch" || fail "C03 MTP page and head state"
echo "CASE Q-FAM-C03 PASS"

# ---- case B: the real one_main.cpp with the Qwen4 family and the stub ----------------------------------------------------------------------------------------
cat > "$O/main_tu.cpp" <<'CPP'
#include "stub.hpp"
#include "core/one_admit.hpp"
#include "strata/core/vmm.hpp"
// A host build has no card: the virtual memory calls that VmmPool needs link here and say "not available" (the family has no experts, so no pool is made).
namespace strata::core {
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
static Stub g_stub;
strata_family* strata_one_family(void) {
    g_stub.trace_offers = true;
    static qwen4::Family fam(&g_stub);
    return fam.port();
}
int strata_one_open_reader(const std::vector<std::string>&, strata_reader* out, std::string*) {
    std::memset(out, 0, sizeof(*out));
    out->container = "gguf";
    out->close = [](strata_reader*) {};
    return 0;
}
bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string*) {
    const int64_t MiB = 1048576;
    in->v_clean_b = 15000 * MiB;
    in->free_b = 15000 * MiB;
    const char* room = std::getenv("TOY_ROOM_B");
    *pool_room_b = room != nullptr && room[0] != 0 ? (int64_t) std::strtoll(room, nullptr, 10) : 64 * MiB;
    return true;
}
CPP
g++ $F $INC -DQFAM_HDR="\"$SRC\"" -I "$O" "$S/src/one/one_main.cpp" "$O/main_tu.cpp" -o "$O/one_main_q4" || fail "the build of one_main.cpp with the Qwen4 family (B)"

mk() {   # $1 = folder; $2 = a key to remove from the facts ("" = none); $3 = a key whose value is replaced; $4 = the new value
    mkdir -p "$1"
    printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$1/profile.txt"
    printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$1/pc.txt"
    printf 'reserve.base_mib 88\nreserve.slot_mib 160\nreserve.graph_cap_slots 2\nreserve.ctx_base_tok 32768\nreserve.ctx_step_mib 0\nreserve.swap_guard_mib 16\nmax_slots 2\nserve.max_ctx 256\nserve.seed 42\nkv.align_tokens 16\nkv_fmt_min_ctx 100000\n' > "$1/pair.txt"
    printf 'pair.serve.top_k_cap 128\npair.serve.finite_stride 67\npair.serve.loop_min_len 96\npair.serve.loop_max_period 32\npair.serve.loop_short_period 4\npair.serve.loop_short_reps 24\npair.serve.loop_long_reps 10\npair.serve.top_k_default 64\npair.serve.last_n_default 64\n' >> "$1/pair.txt"   # E34-FIX F1: MAIN requires the 9 serve rows
    cp "$O/facts_base.txt" "$1/facts.txt"
    if [ -n "$2" ]; then grep -v "^$2 " "$1/facts.txt" > "$1/f.tmp" || true; mv "$1/f.tmp" "$1/facts.txt"; fi
    if [ -n "$3" ]; then sed -i "s/^$3 .*/$3 $4/" "$1/facts.txt"; fi
}
run() {   # $1 = folder; the rest = the arguments; stdin = the lines. Sets RC, OUT, ERR.
    local dir=$1; shift
    RC=0
    env -i STRATA_ONE_PROFILE="$dir/profile.txt" STRATA_ONE_PC="$dir/pc.txt" STRATA_ONE_PAIR="$dir/pair.txt" STRATA_ONE_ALIAS="${STRATA_ONE_ALIAS:-}" STRATA_ONE_DRAFTER="${STRATA_ONE_DRAFTER:-}" TOY_ROOM_B="${TOY_ROOM_B:-}" TOY_SAVE="${TOY_SAVE:-}" TOY_STEP_MS="${TOY_STEP_MS:-}" "$O/one_main_q4" --model "$dir/m.bin" --model-facts "$dir/facts.txt" "$@" > "$dir/out.txt" 2> "$dir/err.txt" || RC=$?
    OUT=$(cat "$dir/out.txt"); ERR=$(cat "$dir/err.txt")
}
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }

# B1 --check: a STATE line and exit 0. kv_pos_b = 11 layers x 2048 = 22528 (K and V only); state_slot_b = gdn + ple + the 2 stub rows
mk "$O/a" "" ""
run "$O/a" --check < /dev/null
[ "$RC" = 0 ] || fail "B --check exit $RC: $ERR $OUT"
has "$OUT" "[one-core] STATE" || fail "B --check printed no STATE line: $OUT"
GDN=$((30 * (8192 * 3 * 4 + 32 * 128 * 128 * 4 + 8 * (2 * 8192 + 2 * 32) * 4))); PLE=$((9 * 8192 * 4 + 8 * 9 * 8192 * 4)); SLOT=$((GDN + PLE + 1000 + 500))
for kv in '"paged":"1"' '"chain":"1"' '"experts":"0"' '"kv_pos_b":"22528"' "\"state_slot_b\":\"$SLOT\"" '"image_b":"0"' '"vocab":"248320"' '"max_slots":"2"'; do
    has "$OUT" "$kv" || fail "B the STATE line lacks $kv: $OUT"
done
# B2 each missing row: exit 2 and the NAME of the row (the family rows and the MAIN rows)
for row in hidden_size vocab_size ssm.state_size num_hidden_layers reserve.m_forest_cap indexer.block rope.dim eos_token_id; do
    mk "$O/r_$row" "$row" ""
    run "$O/r_$row" --check < /dev/null
    [ "$RC" = 2 ] || fail "B row m.$row removed: exit $RC, not 2: $OUT $ERR"
    has "$ERR" "[one-fault]" || fail "B row m.$row removed: no [one-fault] line: $ERR"
    has "$ERR" "m.$row" || fail "B row m.$row removed: the fault line does not name the row: $ERR"
    if has "$OUT" "STATE"; then fail "B row m.$row removed: a STATE line was printed"; fi
done
# B3 a compiled size that differs: exit 2 and the row name
mk "$O/b" "" "hidden_size" "4096"
run "$O/b" --check < /dev/null
if [ "$RC" != 2 ] || ! has "$ERR" "m.hidden_size"; then fail "B m.hidden_size=4096: exit $RC, $ERR"; fi
# B4 the serve run: the next token of the stub is token + 1
mk "$O/s" "" ""
printf 'GEN 3 5,6\nQUIT\n' > "$O/s/in.txt"
run "$O/s" < "$O/s/in.txt"
[ "$RC" = 0 ] || fail "B the serve run exit $RC: $OUT $ERR"
has "$OUT" "READY 256" || fail "B no READY line: $OUT"
for t in "T 7" "T 8" "T 9"; do has "$OUT" "$t" || fail "B the serve run gave no line '$t': $OUT"; done
has "$OUT" "DONE" || fail "B the serve run gave no DONE line: $OUT"
has "$ERR" '"kv_blocks":"1"' || fail "B the block table holds no block after the run: $ERR"
has "$ERR" '"kv_used_b":"360448"' || fail "B the bytes of the block table are not one block of 16 positions of 22528 bytes: $ERR"
# B5 the B1 fix of ef73efe: a family with a paged KV gets NO park store, also when it can make an image and a data row asks for the park
mk "$O/pk" "" ""
sed -i '/^max_slots 2$/d' "$O/pk/pair.txt"
printf 'max_slots 1\nkeep.ckpt_min_prompt 2\npark.ram_mib 64\npark.min_tokens 1\n' >> "$O/pk/pair.txt"
TOY_SAVE=1 run "$O/pk" < <(printf 'GEN 2 3,4,5\n'; sleep 0.4; printf 'GEN 2 6,7,8\n'; sleep 0.4; printf 'GEN 2 3,4,5,6\n'; sleep 0.4; printf 'QUIT\n')
[ "$RC" = 0 ] || fail "B the park run exit $RC: $OUT $ERR"
has "$ERR" "conversation cache: the family pages its KV" || fail "B a paged family with the row pair.park.ram_mib must log that the park store is not used: $ERR"
if has "$ERR" "parked in host RAM" || has "$ERR" "put back"; then fail "B a paged family must not park a conversation: $ERR"; fi
if [ "$(printf '%s\n' "$OUT" | grep -c '^DONE')" != 3 ]; then fail "B the park run must end 3 requests with DONE: $OUT"; fi
tl=$(printf '%s\n' "$OUT" | grep '^T ' | tr '\n' ';')
[ "$tl" = "T 6;T 7;T 9;T 10;T 7;T 8;" ] || fail "B the park run gave the tokens '$tl', not 'T 6;T 7;T 9;T 10;T 7;T 8;': $OUT"
if has "$OUT" "RESUME"; then fail "B a paged family must read the whole prompt again: no RESUME line: $OUT"; fi
# B6 KV-SHARE: when TOY_SAVE=1, image_b equals state_slot_b (all non-paged kinds are in the image)
mk "$O/sh1" "" ""
TOY_SAVE=1 run "$O/sh1" --check < /dev/null
[ "$RC" = 0 ] || fail "B6 --check with TOY_SAVE=1 exit $RC: $ERR $OUT"
has "$OUT" "\"image_b\":\"$SLOT\"" || fail "B6: with can_image() true, image_b must equal state_slot_b ($SLOT): $OUT"

# B6 (MS-CORE Defect 2, X.2): pair.serve.read_chunk 32 + pair.serve.read_slot_rows 8 keep n=1 at <= 8 rows/pass while lifting n=4 to 32 rows/pass
mk "$O/rc" "" ""
printf 'pair.serve.read_chunk 32\npair.serve.read_slot_rows 8\n' >> "$O/rc/pair.txt"
run "$O/rc" --check < /dev/null
[ "$RC" = 0 ] || fail "B6 --check with read_chunk 32 / read_slot_rows 8 exit $RC: $ERR $OUT"
has "$OUT" '"chunk":"32"' && has "$OUT" '"read_slot_rows":"8"' || fail "B6 STATE must hold \"chunk\":\"32\" and \"read_slot_rows\":\"8\": $OUT"
printf 'GEN 2 1,2,3,4,5,6,7,8,9,10,11,12\nQUIT\n' > "$O/rc/in.txt"
run "$O/rc" < "$O/rc/in.txt"
[ "$RC" = 0 ] || fail "B6 serve run with 12-token prompt exit $RC: $ERR $OUT"
has "$OUT" "PP 8 12" && has "$OUT" "PP 12 12" || fail "B6 n=1 12-token prompt with read_slot_rows 8 must prefill as PP 8 12 then PP 12 12: $OUT"
has "$OUT" "T 13" && has "$OUT" "T 14" || fail "B6 generated tokens after PP missing: $OUT"
# B7 (MS-CORE O-08): real Qwen4 pair file gives read_chunk 32 and read_slot_rows 8 (not fallback 8 from m.reserve.m_forest_cap)
RC=0
env -i STRATA_ONE_LANE=off STRATA_ONE_PROFILE="$S/data/one/one-profile.txt" STRATA_ONE_PC="$O/a/pc.txt" STRATA_ONE_PAIR="$S/data/one/pair-msi-stealth16-a1vig-q4.txt" \
    "$O/one_main_q4" --model "$O/a/m.bin" --model-facts "$GENFACTS" --max-slots 4 --max-context 32768 --check > "$O/rc_real.out" 2> "$O/rc_real.err" || RC=$?
[ "$RC" = 0 ] || fail "B7 --check on real Qwen4 pair exit $RC: $(cat "$O/rc_real.err") $(cat "$O/rc_real.out")"
if grep -q '"chunk":"8"' "$O/rc_real.out"; then fail "B7 real Qwen4 pair must not fall back to chunk=8: $(cat "$O/rc_real.out")"; fi
grep -q '"chunk":"32"' "$O/rc_real.out" && grep -q '"read_slot_rows":"8"' "$O/rc_real.out" || fail "B7 real Qwen4 pair must report \"chunk\":\"32\" and \"read_slot_rows\":\"8\": $(cat "$O/rc_real.out")"

# B6 multi-slot MTP drafting (n = 2 and n = 4) through real one_main_q4 + qwen4::Family + Stub; AB.3: default pair.draft.forest is 0 (OFF by default), explicit 4 enables forest rounds
PAIR_Q4=$S/data/one/pair-msi-stealth16-a1vig-q4.txt
ALIAS_ONE=$S/data/one/one-alias.txt
[ -f "$PAIR_Q4" ] || fail "B6 $PAIR_Q4 does not exist"
[ -f "$ALIAS_ONE" ] || fail "B6 $ALIAS_ONE does not exist"
REAL_FOREST=$(awk '$1 == "pair.draft.forest" { print $2; exit }' "$PAIR_Q4")
REAL_MAX_DRAFT=$(awk '$1 == "pair.draft.max_draft" { print $2; exit }' "$PAIR_Q4")
[ -n "$REAL_FOREST" ] && [ -n "$REAL_MAX_DRAFT" ] || fail "B6 missing pair.draft.forest or pair.draft.max_draft in $PAIR_Q4"
[ "$REAL_FOREST" = 0 ] || fail "B6 AB.3: pair.draft.forest in $PAIR_Q4 must default to 0, got $REAL_FOREST"

# C04. Fresh process per mode. Read all prompts in the same pass so the
# default (no multi-slot drafting) cannot acquire a single-slot tail.
for NS in 2 4 1; do
    for LENGTH in 32 2; do
        INPUT="$O/b6_${NS}_${LENGTH}.in"
        for ((i=0; i<NS; ++i)); do
            printf 'BGEN %d %d %d,%d,%d\n' "$i" "$LENGTH" $((i + 5)) $((i + 6)) $((i + 7))
        done > "$INPUT"
        printf 'QUIT\n' >> "$INPUT"
        for MODE in off forest default; do
            if [ "$NS" = 1 ] && [ "$MODE" = forest ]; then continue; fi
            DIR="$O/b6_${NS}_${LENGTH}_$MODE"
            mk "$DIR" "" ""
            sed -i '/^max_slots /d; /^reserve\.graph_cap_slots /d' "$DIR/pair.txt"
            printf 'max_slots %s\nreserve.graph_cap_slots %s\n' "$NS" "$NS" >> "$DIR/pair.txt"
            awk '/^pair\.draft\./ || /^pair\.serve\.read_(chunk|slot_rows) /' "$PAIR_Q4" >> "$DIR/pair.txt"
            if [ "$MODE" != default ]; then
                sed -i 's/^pair\.draft\.forest .*/pair.draft.forest 4/' "$DIR/pair.txt"
            fi
            printf 'drafter.tap_n 1\ndrafter.tap_width 8192\ndrafter.tap_elem_bytes 4\n' >> "$DIR/facts.txt"
            printf 'SET|STRATA_ONE_DRAFT_NODES|4|m.drafter.layers>0,r.parallel<=2,r.ctx<=8192|two\nSET|STRATA_ONE_DRAFT_NODES|2|m.drafter.layers>0,r.parallel<=4,r.ctx<=8192|four\n' >> "$DIR/profile.txt"
            KIND=mtp-q4
            if [ "$MODE" = off ]; then KIND=; fi
            TOY_STEP_MS=10 STRATA_ONE_ALIAS="$ALIAS_ONE" STRATA_ONE_DRAFTER="$KIND" run "$DIR" < "$INPUT"
            [ "$RC" = 0 ] || fail "B6 $DIR exit $RC: $OUT $ERR"
            ! has "$ERR" "[one-fault]" || fail "B6 $DIR unexpected fault: $ERR"
            python3 -IB "$D/../battery/q4_draft.py" "$DIR" "$NS" "$LENGTH" "$MODE" || fail "B6 $DIR: $OUT $ERR"
            toks=$(grep -E '^(T|BT) ' "$DIR/out.txt" | LC_ALL=C sort -s -k1,2)
            if [ "$MODE" = off ]; then toks_off=$toks; fi
            [ "$toks" = "$toks_off" ] || fail "B6 $DIR token mismatch vs drafter-off baseline"
        done
    done
done

# B8 (Q4 DRAFT, read_first): PAIR_Q4 sets forest 0 and read_first 1. Use synthetic forest 4 to compare read_first 1 and 0 with a long prompt in slot 0 and a short one in slot 1.
# The core rule (core/one_serve_draft.hpp, "if (cfg.read_first)"): row 1 = ONE plain pass while a slot reads; row 0 = the old rule (park the reading slots). The tokens must not change.
REAL_RF=$(awk '$1 == "pair.draft.read_first" { print $2; exit }' "$PAIR_Q4")
[ "$REAL_RF" = 1 ] || fail "B8 pair.draft.read_first in $PAIR_Q4 must be 1 for Qwen4, got $REAL_RF"
declare -A FR
for RF in 1 0; do
    mk "$O/b8_$RF" "" ""
    sed -i "/^max_slots /d; /^reserve\.graph_cap_slots /d" "$O/b8_$RF/pair.txt"
    printf 'max_slots 2\nreserve.graph_cap_slots 2\n' >> "$O/b8_$RF/pair.txt"
    printf 'pair.draft.win_cap 8\npair.draft.max_draft %s\npair.draft.head_tree 8\npair.draft.head_fused 8\npair.draft.forest 4\npair.draft.verify_tok_b 1026048\npair.draft.read_first %s\n' "$REAL_MAX_DRAFT" "$RF" >> "$O/b8_$RF/pair.txt"
    printf 'drafter.tap_n 1\ndrafter.tap_width 8192\ndrafter.tap_elem_bytes 4\n' >> "$O/b8_$RF/facts.txt"
    printf 'SET|STRATA_ONE_DRAFT_NODES|4|m.drafter.layers>0,r.parallel<=2,r.ctx<=8192|two\n' >> "$O/b8_$RF/profile.txt"
    (
        printf 'BGEN 0 24 %s\n' "$(seq -s, 5 60)"
        printf 'BGEN 1 24 7,8,9\n'
        sleep 0.3
        printf 'QUIT\n'
    ) > "$O/b8_${RF}_in.txt"
    TOY_STEP_MS=10 STRATA_ONE_ALIAS="$ALIAS_ONE" STRATA_ONE_DRAFTER="mtp-q4" run "$O/b8_$RF" < "$O/b8_${RF}_in.txt"
    [ "$RC" = 0 ] || fail "B8 read_first=$RF exit $RC: $OUT $ERR"
    FR[$RF]=$(printf '%s\n' "$ERR" | sed -n 's/.*"forest_rounds":"\([0-9]*\)".*/\1/p' | head -1)
    [ -n "${FR[$RF]}" ] && [ "${FR[$RF]}" -gt 0 ] || fail "B8 read_first=$RF: forest_rounds is not above 0: $ERR"
    [ "$(printf '%s\n' "$OUT" | grep -c '^BDONE ')" = 2 ] || fail "B8 read_first=$RF must finish 2 slots with BDONE: $OUT"
    ! has "$ERR" "[one-fault]" || fail "B8 read_first=$RF unexpected fault: $ERR"
done
# read_first 1 puts a plain pass before each forest round while a slot reads: fewer forest rounds than the old rule 0 (host run: 4 against 6). The old rule must not apply when the row is 1, nor the new one when it is 0.
[ "${FR[1]}" -lt "${FR[0]}" ] || fail "B8 read_first 1 must give fewer forest rounds than read_first 0 (got ${FR[1]} and ${FR[0]})"
t1=$(grep -E '^(T|BT) ' "$O/b8_1/out.txt" | LC_ALL=C sort -s -k1,2); t0=$(grep -E '^(T|BT) ' "$O/b8_0/out.txt" | LC_ALL=C sort -s -k1,2)
[ "$t1" = "$t0" ] || fail "B8 the tokens differ between read_first 1 and 0"

# ---- case D: direct HeadState multi-slot batch verification and guard test -----------------------------------------------------------------------------------
cat > "$O/headtest.cpp" <<'CPP'
#include "qwen4_family_mem.hpp"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int hbad = 0;
#define HCHK(c, m) do { if (!(c)) { std::printf("FAIL Q-FAM D: %s (line %d)\n", m, __LINE__); ++hbad; } } while (0)

struct MockMtp : qwen4::MtpEngine {
    int slots, win, dim;
    std::vector<float> tap_win, prev;
    std::vector<int> last_slots;
    int last_step = 0, clobbers = 0;
    MockMtp(int s, int w, int d) : slots(s), win(w), dim(d), tap_win((size_t) s * w * d, -1.f), prev((size_t) s * d, -1.f) {}
    bool store_taps(int slot, const float* taps, int n, std::string* why) override {
        if (slot < 0 || slot >= slots || n < 1 || n > win || taps == nullptr) { if (why) *why = "bad store"; return false; }
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < dim; ++c) tap_win[((size_t) slot * win + r) * dim + c] = taps[(size_t) r * dim + c];
        }
        return true;
    }
    bool keep_prev_tap(int slot, int row, std::string* why) override {
        if (slot < 0 || slot >= slots || row < 0 || row >= win) { if (why) *why = "bad keep"; return false; }
        for (int c = 0; c < dim; ++c) prev[(size_t) slot * dim + c] = tap_win[((size_t) slot * win + row) * dim + c];
        return true;
    }
    bool run_batch(const std::vector<qwen4::MtpSeg>& segs, std::vector<int32_t>* next_tok, std::string* why) override {
        last_slots.clear();
        next_tok->assign(segs.size(), -1);
        for (size_t i = 0; i < segs.size(); ++i) {
            const auto& sg = segs[i];
            last_slots.push_back(sg.slot);
            if (!sg.rows.empty()) last_step = (int) sg.rows.size();
            for (const auto& rw : sg.rows) {
                if (rw.tap_row >= 0) {
                    const float got = tap_win[((size_t) sg.slot * win + rw.tap_row) * dim];
                    const float want = (float) (sg.slot * 1000 + (rw.pos - 1));
                    if (got != want) { ++clobbers; if (why) *why = "tap_win cross-slot clobber"; return false; }
                } else if (rw.tap_row == qwen4::kTapPrev) {
                    const float got = prev[(size_t) sg.slot * dim];
                    const float want = (float) (sg.slot * 1000 + (rw.pos - 1));
                    if (got != want) { ++clobbers; if (why) *why = "prev cross-slot clobber"; return false; }
                }
            }
            if (sg.need_tok && !sg.rows.empty()) (*next_tok)[i] = (sg.rows.back().tok + 1) % 100;
        }
        return true;
    }
};

int main() {
    const int kSlots = 4, kWin = 8, kDim = 4;
    MockMtp eng(kSlots, kWin, kDim);
    qwen4::HeadState hs(eng, kSlots, kWin, kDim);
    std::string why;

    // Interleave 4 slots with different lengths and tap windows, then batch draft head step 1.
    int32_t tok_s[4][4] = {{10, 11, 12, 0}, {20, 21, 0, 0}, {30, 31, 32, 33}, {40, 0, 0, 0}};
    int n_rows[4] = {3, 2, 4, 1};
    for (int s = 0; s < 4; ++s) {
        std::vector<float> tbuf((size_t) n_rows[s] * kDim);
        for (int r = 0; r < n_rows[s]; ++r)
            for (int c = 0; c < kDim; ++c) tbuf[(size_t) r * kDim + c] = (float) (s * 1000 + r);
        hs.note_rows(s, 0, tok_s[s], n_rows[s]);
        HCHK(hs.observe(s, tbuf.data(), 0, n_rows[s], 64, &why), "observe multi-slot initial");
    }
    int32_t nt[4] = {-1, -1, -1, -1};
    int slots_b[4] = {0, 1, 2, 3};
    int64_t apos_b[4] = {2, 1, 3, 0};
    int64_t cap_b[4] = {64, 64, 64, 64};
    int32_t htok_b[4] = {12, 21, 33, 40};
    HCHK(hs.head(slots_b, apos_b, htok_b, cap_b, 4, 1, nt, &why), "head batch across 4 slots");
    HCHK(eng.clobbers == 0, "zero cross-slot clobbers in 4-slot HeadState batch");
    HCHK(nt[0] == 13 && nt[1] == 22 && nt[2] == 34 && nt[3] == 41, "greedy tokens match per-slot tokens");

    // Step 2: rewind slot 1 to len 1 (tap_n shrinks to 1 at p0=0) and slot 2 to len 2 (tap_n shrinks to 2 at p0=0), then observe contiguous rows with kTapPrev.
    hs.rewind(1, 1);
    hs.rewind(2, 2);
    std::vector<float> t1(2 * kDim), t2(2 * kDim);
    for (int r = 0; r < 2; ++r) for (int c = 0; c < kDim; ++c) { t1[(size_t) r * kDim + c] = (float) (1000 + 1 + r); t2[(size_t) r * kDim + c] = (float) (2000 + 2 + r); }
    int32_t t1_id[2] = {22, 23}, t2_id[2] = {34, 35};
    hs.note_rows(1, 1, t1_id, 2);
    hs.note_rows(2, 2, t2_id, 2);
    HCHK(hs.observe(1, t1.data(), 1, 2, 64, &why), "observe slot 1 after rewind");
    HCHK(hs.observe(2, t2.data(), 2, 2, 64, &why), "observe slot 2 after rewind");
    int s2[2] = {1, 2}; int64_t a2[2] = {2, 3}; int64_t c2[2] = {64, 64}; int32_t k2[2] = {23, 35}, out2[2] = {-1, -1};
    HCHK(hs.head(s2, a2, k2, c2, 2, 1, out2, &why), "head batch across 2 rewound slots");
    HCHK(eng.clobbers == 0 && out2[0] == 24 && out2[1] == 36, "rewound 2-slot batch clean");

    // Block edge (Q4CHAIN review minor 4): the head row at anchor + step - 1 needs a block. The check anchor + step > capacity is the same one that chain_head() reads from the core table after sync_chain.
    { int64_t edge_ok[2] = {3, 4}, edge_bad[2] = {2, 4};
      HCHK(hs.head(s2, a2, k2, edge_ok, 2, 1, out2, &why), "head: capacity = anchor + step (the block edge) passes");
      HCHK(!hs.head(s2, a2, k2, edge_bad, 2, 1, out2, &why) && why.find("has no block") != std::string::npos, "head: capacity = anchor + step - 1 fails with the no-block text");
      int64_t edge2[2] = {3, 5};
      HCHK(!hs.head(s2, a2, k2, edge2, 2, 2, out2, &why), "head: step 2 needs one position more than step 1");
      int64_t edge3[2] = {4, 5};
      HCHK(hs.head(s2, a2, k2, edge3, 2, 2, out2, &why), "head: step 2 with the position added passes"); }

    // Guard tests: null pointer or duplicate slot in HeadState::head must fail cleanly without UB.
    int dup[2] = {1, 1};
    HCHK(!hs.head(nullptr, a2, k2, c2, 2, 1, out2, &why), "head rejects null slots pointer");
    HCHK(!hs.head(s2, nullptr, k2, c2, 2, 1, out2, &why), "head rejects null anchor_pos pointer");
    HCHK(!hs.head(s2, a2, nullptr, c2, 2, 1, out2, &why), "head rejects null tok pointer");
    HCHK(!hs.head(s2, a2, k2, nullptr, 2, 1, out2, &why), "head rejects null capacity pointer");
    HCHK(!hs.head(s2, a2, k2, c2, 2, 1, nullptr, &why), "head rejects null next_tok pointer");
    HCHK(!hs.head(dup, a2, k2, c2, 2, 1, out2, &why), "head rejects duplicate slot in batch");
    if (hbad != 0) return 1;
    std::printf("D ok\n");
    return 0;
}
CPP
g++ $F $INC -I "$O" "$O/headtest.cpp" -o "$O/headtest" || fail "the build of HeadState multi-slot test (D)"
"$O/headtest" || fail "case D: HeadState multi-slot test failed"

# ---- case C: the source rules of the unit --------------------------------------------------------------------------------------------------------------------
CODE="$O/code_only.txt"
sed 's#//.*$##' "$SRC" > "$CODE"
[ "$(grep -c 'getenv' "$CODE")" = 0 ] || fail "C the header reads the environment with getenv"
if grep -qE 'fused_step *=|f_\.experts *=|\.experts *= *&' "$CODE"; then fail "C the header sets fused_step or experts (Qwen4 gives neither here)"; fi
if grep -qE '[^A-Za-z_0-9.][0-9]{3,}[^0-9A-Za-z_]' "$CODE"; then fail "C the header holds a literal number of 3 digits: $(grep -nE '[^A-Za-z_0-9.][0-9]{3,}[^0-9A-Za-z_]' "$CODE" | head -3)"; fi
for w in 'class [A-Za-z0-9_]*Sched' 'class [A-Za-z0-9_]*KvPool' 'class [A-Za-z0-9_]*Loader' 'sample_logits' 'strata_pfx_find' 'int main('; do
    if grep -q -- "$w" "$CODE"; then fail "C the header holds the form '$w' (a second scheduler, pool, loader, sampler or main)"; fi
done
for w in 'trunk_dims_from_facts' 'kv_bytes_per_pos' 'trunk_plan' 'strata_one_guard' 'kQwen4SizesGuard' 'strata_one_fault'; do
    grep -q -- "$w" "$CODE" || fail "C the header does not call the existing part '$w'"
done
echo "PASS Q-FAM"
