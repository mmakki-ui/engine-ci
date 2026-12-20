#!/bin/bash
# I-WRAP.sh - unit I-WRAP (step E3): host test of engine/src/inkling2/ink_one_port.h, the Inkling2 backend as a family of the one engine. ASD-STE100.
# Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 1 and section 6 row I-WRAP; the calls with owner K1 and K3 are in desk/qwen4/plan/e1/C11.md table A.
# Needs g++ only (no CUDA, no model, no card, no box; a stub header stands in for cuda_runtime.h). Prints PASS I-WRAP and exits 0, or prints the failed check and exits 1.
# What it does: a stub backend (a class of ink2::InkBackend that writes each call to a list) stands behind the wrap. The driver calls the port (strata_family) and checks:
#   the required calls and the optional calls that stay NULL; accepts (the core guard, the name of the first row that differs, each row of the table);
#   open and close; the spec rows; slot_open and slot_reset; the batch that the backend gets (rows, image rows, taps, want flags); the logits rows that the core gets;
#   the card token (ink/h1) lever; the verify window (snapshot before the pass, rollback after it, no call when all rows stay); save and restore of the checkpoint;
#   the park port; the refusals; the stop rows; and with the core loop pieces: strata_fam_check, mem_state_from_spec.
# Part 2: the source rules (no switch, no environment variable, no body of a core mechanism; including the header changes nothing: no symbol, no static initializer).
# Part 3 (failing first): ONE_PORT_SRC with a path that does not exist fails at once (the absent-adapter run); 10 mutations of a scratch copy of the header must each make the driver fail
#   (at most IWRAP_JOBS = 2 builds at one time).
# Part 4 (E34-FIX items R1, F1, 6): the ONE MAIN (src/one/one_main.cpp) is built with the wrap as its family (the stub backend behind it) and runs --check on the REAL Inkling2 data files
#   (gen/ink.model-facts.txt, pair-msi-stealth16-a1vig-ink.txt): the width of the logits row is m.vocab_unpadded (200058), the 9 serve rows are required, pair.draft.forest 2 exits 2 with the row name.
# U3 (RULING-GENERATE-ILOOP.md row U3) also checks here: T9b one snapshot for each verify slot (Cfg::max_verify_slots), T13b the forest row against max_verify_slots.
# U-WRAP (ID-3, RULING-ID3-UNITS.md sections 3 and 4.2) also checks here: T15 the draft hooks bind (W1: df2_bind_slot under MSF, else dpsser_bind), ready (W4), resident and read_end (W5), no forest_pick (W8);
#   T16 the port call fused_step (W2) and the tap rule capture_taps = want_taps and draft_ok (W6); T17 the port call fused_forest (W3); T13c the forest row against forest_slots (W7); part 2 W8: no forest_pick in the wrap and the seam.
# ID3 U-WORK (ESC-ID3-HOLES.md section 2, change 3) also checks here: T18 the port call work (WP1 to WP4): the flag and the queue depth go in ONE call to ink_e2::e2_work_set and the probe of the backend;
#   the construction sets the probe of the backend one time and the destruction clears it; 3 more mutations (on inverted, the probe not set, the depth always 0).
# E34-FIX also checks here: the width of the logits row (W2), one read of the tap rows for each step (item 5), the forest row at accepts (item 6), serve_rows_from_pair (F1), the gate contract (item 4).
# ONE_PORT_SRC (default src/inkling2/ink_one_port.h): the file under test; a path that does not exist gives the failing-first run.
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
SRC=${ONE_PORT_SRC:-$S/src/inkling2/ink_one_port.h}
W=$(mktemp -d "${TMPDIR:-/tmp}/i_wrap.XXXXXX")
trap 'rm -rf "$W"' EXIT
fail() { echo "FAIL I-WRAP: $*"; exit 1; }
[ -f "$SRC" ] || fail "$SRC does not exist"
INC="-I$S/src/inkling2 -I$S/src -I$S/include -I$S/tests/one/stub"
FL="-std=c++17 -O0 -Wall -Wextra -Werror -Wno-unknown-pragmas -pthread"

# ---------------------------------------------------------------- the driver
cat > "$W/drv.cpp" <<'EOT'
#include "ink_one_port.h"
#include "../one/core/one_admit.hpp"   // ID3 U-WORK: the recorder in one_admit::work_tracker()
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// link stub: the test never opens a model file (the form of tests/one/h7_drafter_record_test.cpp:12)
void strata::artifact::StrataFileReader::close() {}

static const int NR = (int) (sizeof(ink_one_sizes::kInkSizesGuard) / sizeof(ink_one_sizes::kInkSizesGuard[0]));
static int g_fail = 0;
static int g_ok = 0;
#define CHECK(c, m) do { if (!(c)) { ++g_fail; std::printf("FAIL %s (line %d)\n", (m), __LINE__); } else { ++g_ok; } } while (0)
#define SAY(m) std::printf("ok   %s\n", (m))

struct FakePark : ink2::InkBackend::ParkedState {
    size_t n; bool ser;
    FakePark(size_t b, bool s) : n(b), ser(s) {}
    size_t bytes() const override { return n; }
    bool serialize(std::vector<uint8_t>& out) const override { if (!ser) return false; out.assign(n, 9); return true; }
};

// The stub backend: each call goes to the list `log`; the answers are set by the test.
struct Stub : ink2::InkBackend {
    std::vector<std::string> log;
    bool init_ok = true, alloc_ok = true, fwd_ok = true, ckpt_ok = true, can = true;
    std::string init_err = "init-failed";
    std::vector<ink2::StepBatch> batches;
    std::vector<int> h1_have; std::vector<int32_t> h1_tok; std::vector<int> h1_fin;
    int vocab = 7;
    bool msf_on = false; std::vector<int> resident;   // U3: the forest lever (msf_active) and the residency of each slot (an absent slot is resident)
    int n_tap_reads = 0;   // E34-FIX item 5: the backend is the ONE reader of the tap rows: one read for each forward_batch with capture_taps (ink_cuda_backend.cu:1412-1414, :1508-1510)
    void note(const std::string& s) { log.push_back(s); }
    const char* backend_name() const noexcept override { return "stub"; }
    std::string device_info() const override { return "stub"; }
    ink2::BackendStats stats() const override { return ink2::BackendStats(); }
    bool init(const ink2::InkModelFile&, const ink2::BackendOpts& o, std::string& err) override {
        note("init(par=" + std::to_string(o.parallel) + ",ctx=" + std::to_string(o.max_ctx) + ")");
        if (!init_ok) err = init_err;
        return init_ok;
    }
    bool alloc_slot(int slot, int ctx, ink2::KvDtype kd, std::string& err) override {
        note("alloc(" + std::to_string(slot) + "," + std::to_string(ctx) + "," + std::to_string((int) kd) + ")");
        if (!alloc_ok) err = "alloc-failed";
        return alloc_ok;
    }
    void free_slot(int slot) override { note("free(" + std::to_string(slot) + ")"); }
    void reset_slot(int slot) override { note("reset(" + std::to_string(slot) + ")"); }
    void snapshot_slot(int slot) override { note("snap(" + std::to_string(slot) + ")"); }
    void rollback_slot(int slot, int keep) override { note("rollback(" + std::to_string(slot) + "," + std::to_string(keep) + ")"); }
    bool save_prompt_checkpoint(int slot, int n) override { note("ckpt_save(" + std::to_string(slot) + "," + std::to_string(n) + ")"); return ckpt_ok; }
    bool restore_prompt_checkpoint(int slot, int n) override { note("ckpt_restore(" + std::to_string(slot) + "," + std::to_string(n) + ")"); return ckpt_ok; }
    bool can_park() const override { return can; }
    std::string conversation_identity() const override { return can ? "ident-1;" : ""; }
    std::unique_ptr<ParkedState> park_slot(int slot, int n) override {
        const_cast<Stub*>(this)->note("park(" + std::to_string(slot) + "," + std::to_string(n) + ")");
        if (!can) return nullptr;
        return std::unique_ptr<ParkedState>(new FakePark(100 + (size_t) n, true));
    }
    std::unique_ptr<ParkedState> parked_from_bytes(const uint8_t*, size_t n) override {
        note("from_bytes(" + std::to_string(n) + ")");
        if (n == 0) return nullptr;
        return std::unique_ptr<ParkedState>(new FakePark(n, true));
    }
    // HOST-I: the guard of the real backend (cuda/ink_cuda_backend.cu:1149 dynamic_cast<ImageParked*>): a state that is not its own is refused.
    bool unpark_slot(int slot, int n, ParkedState& st) override { if (dynamic_cast<FakePark*>(&st) == nullptr) return false; note("unpark(" + std::to_string(slot) + "," + std::to_string(n) + "," + std::to_string(st.bytes()) + ")"); return n > 0; }
    bool forward_batch(const ink2::StepBatch& b, float* lg, ink2::TapCapture* taps, std::string& err) override {
        note("fwd(n=" + std::to_string(b.n_tokens) + ")");
        if (b.capture_taps) ++n_tap_reads;
        batches.push_back(b);
        if (taps != nullptr) err = "taps pointer must be null";
        if (!fwd_ok) { err = "fwd-failed"; return false; }
        const int nw = b.count_logits();
        for (int k = 0; k < nw; ++k) for (int j = 0; j < vocab; ++j) lg[(size_t) k * vocab + j] = (float) (k * 100 + j);
        return true;
    }
    void h1_set(bool on) override { note(std::string("h1_set(") + (on ? "1" : "0") + ")"); }
    bool h1_get(int i, int32_t* tok, bool* fin) const override {
        const_cast<Stub*>(this)->note("h1_get(" + std::to_string(i) + ")");
        if (i < 0 || (size_t) i >= h1_have.size() || !h1_have[(size_t) i]) return false;
        *tok = h1_tok[(size_t) i]; *fin = h1_fin[(size_t) i] != 0; return true;
    }
    void unload_model() override { note("unload"); }
    void dpsser_bind(int slot) override { note("dpsser_bind(" + std::to_string(slot) + ")"); }
    bool msf_active() const override { return msf_on; }
    // U-WRAP: the MSF and DFlash2 calls of the backend (ink_backend.h:145, :174, :208-210) as the stub of the test
    bool df2_ready_ans = true;
    void df2_bind_slot(int slot) override { note("df2_bind_slot(" + std::to_string(slot) + ")"); }
    bool df2_slot_ready(int slot, int pos) override { note("df2_slot_ready(" + std::to_string(slot) + "," + std::to_string(pos) + ")"); return df2_ready_ans; }
    void df2_read_end(int slot, int end) override { note("df2_read_end(" + std::to_string(slot) + "," + std::to_string(end) + ")"); }
    int sp_n = 3, sp_drafted = 4;   // dspark_spec_step_greedy: the answer (n_emit, or -1 = error) and the drafted count
    int dspark_spec_step_greedy(int slot, int32_t tok, int pos, int max_emit, int32_t* out, int* drafted, std::string& err) override {
        note("dspark(" + std::to_string(slot) + "," + std::to_string(tok) + "," + std::to_string(pos) + "," + std::to_string(max_emit) + ")");
        if (sp_n < 0) { err = "sp-failed"; return -1; }
        for (int i = 0; i < sp_n && i < 16; ++i) out[i] = 100 + i;
        *drafted = sp_drafted;
        return sp_n;
    }
    int fo_k = 2; std::vector<int> fo_emit = {3, 2}; bool fo_reverse = false; int fo_force_slot = -1;   // msf_forest_step_greedy: the count of rows that ran, n_emit of out row j, the order of the out rows, a wrong slot for out row 0
    int msf_forest_step_greedy(const InkForestReq* rq, int n, InkForestOut* out, std::string& err) override {
        std::string t = "forest(";
        for (int i = 0; i < n; ++i) t += (i ? "," : "") + std::to_string(rq[i].slot) + "@" + std::to_string(rq[i].anchor_pos) + "+" + std::to_string(rq[i].max_emit);
        note(t + ")");
        if (fo_k < 0) { err = "fo-failed"; return -1; }
        for (int j = 0; j < fo_k && j < n; ++j) {
            const InkForestReq& q = rq[fo_reverse ? fo_k - 1 - j : j];
            out[j].slot = (j == 0 && fo_force_slot >= 0) ? fo_force_slot : q.slot;
            out[j].n_emit = j < (int) fo_emit.size() ? fo_emit[(size_t) j] : 1;
            out[j].drafted = out[j].n_emit + 1;
            for (int i = 0; i < 16; ++i) out[j].emitted[i] = 1000 * q.slot + i;
        }
        return fo_k;
    }
    bool msf_is_resident(int slot) const override { return slot >= 0 && (size_t) slot < resident.size() ? resident[(size_t) slot] != 0 : true; }
    // ID3 U-WORK: the stub keeps the probe function (ink_backend.h:199: set_queue_probe). probe_sets counts the calls with a function, probe_clears the calls with an empty function.
    std::function<int()> probe; int probe_sets = 0, probe_clears = 0;
    void set_queue_probe(std::function<int()> p) override { if (p) ++probe_sets; else ++probe_clears; probe = std::move(p); }
    bool selfcheck(std::string&) override { note("selfcheck"); return true; }
    int count(const std::string& pre) const { int c = 0; for (const auto& s : log) if (s.compare(0, pre.size(), pre) == 0) ++c; return c; }
    int idx(const std::string& pre) const { for (size_t i = 0; i < log.size(); ++i) if (log[i].compare(0, pre.size(), pre) == 0) return (int) i; return -1; }
    std::string joined() const { std::string r; for (const auto& s : log) r += s + " "; return r; }
};

static ink2::InkModelFile* make_model() {
    ink2::InkModelFile* mf = new ink2::InkModelFile();
    mf->m.c.vocab_unpadded = 7;     // a small vocabulary: the logits rows of the stub are 7 floats wide
    mf->m.c.vocab_padded = 9;       // W2: the padded vocabulary is wider than the rows; a wrap that sizes the rows by it is wrong
    mf->m.c.eos_token_id = 11; mf->m.c.eot_token_id = 12;
    return mf;
}

static strata_fam_row mkrow(int slot, int64_t pos, int32_t tok, int want, int embed = 0, int verify = 0) {
    strata_fam_row r; std::memset(&r, 0, sizeof r);
    r.slot = slot; r.pos = pos; r.tok = tok; r.want_logits = want; r.embed_row1 = embed; r.verify = verify;
    return r;
}

// the gate contract (E34-FIX item 4): a type that declares all guards, and one that lacks the guard pln
struct GoodGate { static constexpr unsigned kGateGuards = ink_one_gate::kAll; };
struct BadGate { static constexpr unsigned kGateGuards = ink_one_gate::kAll & ~ink_one_gate::kPln; };
static_assert(ink_one_port::gate_contract_met<GoodGate>(), "a type with all guards meets the gate contract");
static_assert(!ink_one_port::gate_contract_met<BadGate>(), "a type that lacks one guard does not meet the gate contract");

int main() {
    ink2::InkModelFile* mf = make_model();
    Stub be;
    ink_one_port::Cfg c;
    c.be = &be; c.model = mf; c.opts.parallel = 4; c.opts.max_ctx = 512; c.opts.kv_dtype = ink2::KvDtype::FP8_E4M3; c.max_ctx = 300; c.kv_slot_bytes = 4096; c.h1 = false;
    ink_one_port::Wrap w(c);
    strata_family* f = w.family();

    // T1 the shape of the port
    CHECK(strata_fam_valid(f) == 1, "T1 all required calls are set");
    CHECK(f->experts == nullptr, "T1 experts stays NULL");
    CHECK(f->chain_head == nullptr && f->chain_observe == nullptr && f->chain_catch_up == nullptr, "T1 the 3 chain calls stay NULL");
    CHECK(strata_fam_chain_valid(f) == 0, "T1 chain_valid is 0");
    CHECK(f->fused_step == nullptr && f->fused_forest == nullptr, "T1 fused_step and fused_forest stay NULL when the Cfg gives no draft_ok (the bytes of today)");
    CHECK(f->kv_pos_bytes == nullptr && f->kv_table == nullptr, "T1 the KV is not paged: kv_pos_bytes and kv_table stay NULL");
    SAY("T1 port shape: 10 required calls set, 7 optional fields NULL");

    // T2 accepts: the core guard, one row at a time
    {
        strata_one_facts fx = {nullptr, 0, 0};
        char b[64];
        for (int i = 0; i < NR; ++i) {
            const strata_one_size& r = ink_one_sizes::kInkSizesGuard[i];
            if (r.kind == 1) { std::snprintf(b, sizeof b, "%.9g", r.compiled); strata_one_set(&fx, r.key, b); }
            else strata_one_set_num(&fx, r.key, (long long) r.compiled);
        }
        char why[128]; why[0] = 0;
        CHECK(f->accepts(f, &fx, why, sizeof why) == 0, "T2 facts that equal the compiled sizes are accepted");
        int named = 0;
        for (int i = 0; i < NR; ++i) {
            const strata_one_size& r = ink_one_sizes::kInkSizesGuard[i];
            strata_one_facts g = {nullptr, 0, 0};
            for (int j = 0; j < NR; ++j) {
                const strata_one_size& q = ink_one_sizes::kInkSizesGuard[j];
                const double v = (j == i) ? q.compiled + (q.kind == 1 ? std::max(1.0, q.compiled * 0.01) : 1.0) : q.compiled;
                if (q.kind == 1) { std::snprintf(b, sizeof b, "%.9g", v); strata_one_set(&g, q.key, b); }
                else strata_one_set_num(&g, q.key, (long long) v);
            }
            why[0] = 0;
            const int rc = f->accepts(f, &g, why, sizeof why);
            if (rc == 1 && std::strcmp(why, r.key) == 0) ++named; else std::printf("FAIL T2 row %s: rc %d why '%s'\n", r.key, rc, why);
            strata_one_facts_free(&g);
        }
        CHECK(named == NR, "T2 each row of the guard table is named when it differs");
        // a row that the facts do not give is not checked (the rule of the guard)
        strata_one_facts e = {nullptr, 0, 0};
        CHECK(f->accepts(f, &e, why, sizeof why) == 0, "T2 empty facts are accepted (an absent row is not checked)");
        strata_one_facts_free(&e);
        // the start check of the core: exit code 2 and one fault line with the row
        strata_one_set_num(&fx, "m.hidden_size", 4096);
        std::FILE* tf = std::tmpfile();
        const int rc = strata_fam_check(f, &fx, tf);
        std::rewind(tf);
        char line[400]; line[0] = 0;
        if (std::fgets(line, sizeof line, tf) == nullptr) line[0] = 0;
        std::fclose(tf);
        CHECK(rc == 2 && std::strstr(line, "row m.hidden_size") != nullptr, "T2 strata_fam_check gives exit 2 and the row name");
        strata_one_facts_free(&fx);
        CHECK(f->accepts(f, nullptr, why, sizeof why) == 1, "T2 NULL facts are refused");
        SAY("T2 accepts: the core guard; each of the rows of the table is named");
    }

    // T3 the stop rows (the writer that the E2 review asked for)
    {
        strata_one_facts fx = {nullptr, 0, 0};
        ink_one_port::loader_rows(*mf, &fx);
        const char* a = strata_one_get(&fx, "m.eos_token_id");
        const char* z = strata_one_get(&fx, "m.eot_token_id");
        CHECK(a != nullptr && std::strcmp(a, "11") == 0 && z != nullptr && std::strcmp(z, "12") == 0, "T3 loader_rows writes m.eos_token_id and m.eot_token_id");
        strata_one_facts_free(&fx);
        SAY("T3 loader_rows: eos and eot rows");
    }

    // T4 open and close
    {
        char why[128] = "";
        be.log.clear();
        CHECK(f->open(f, nullptr, why, sizeof why) == 0, "T4 open ok");
        CHECK(be.log.size() == 1 && be.log[0] == "init(par=4,ctx=512)", "T4 open calls init with the options of the Cfg");
        CHECK(f->open(f, nullptr, why, sizeof why) == 0 && be.log.size() == 1, "T4 a second open with no close between does not start the backend again (HS3-N1: the open sets be_ready)");
        f->close(f);   // HS3-N1: the failed init below needs a closed family (the open before it set be_ready)
        be.init_ok = false;
        CHECK(f->open(f, nullptr, why, sizeof why) == -1 && std::strcmp(why, "init-failed") == 0, "T4 a failed init gives -1 and the text");
        be.init_ok = true;
        be.log.clear();
        f->close(f);
        CHECK(be.log.size() == 1 && be.log[0] == "unload", "T4 close calls unload_model");
        SAY("T4 open and close");
    }

    // T5 spec
    {
        int n = 0;
        const strata_fam_state* sp = f->spec(f, &n);
        CHECK(n == 2 && sp != nullptr, "T5 two rows");
        CHECK(std::strcmp(sp[0].name, "kv") == 0 && sp[0].bytes_slot == 4096 && sp[0].rollback == STRATA_FAM_RB_LENGTH && sp[0].in_image == 0, "T5 row kv");
        ink2::SlotShortConvState sc; sc.init(48, 1024, 2304);
        CHECK(std::strcmp(sp[1].name, "shortconv") == 0 && sp[1].bytes_slot == (uint64_t) sc.bytes() && sp[1].rollback == STRATA_FAM_RB_SNAPSHOT_THEN_REPLAY && sp[1].in_image == 0,
              "T5 row shortconv has the bytes of SlotShortConvState and the method snapshot_then_replay");
        strata::one::MemState ms; std::string why;
        CHECK(strata::one::mem_state_from_spec(f, &ms, &why) && ms.slot_b == 4096 + (uint64_t) sc.bytes() && ms.image_b == 0, "T5 the core reads the spec: slot_b is the sum, image_b is 0");
        SAY("T5 spec rows");
    }

    // T6 slot_open and slot_reset
    {
        be.log.clear();
        CHECK(f->slot_open(f, 2) == 0 && be.log.size() == 1 && be.log[0] == "alloc(2,300,1)", "T6 slot_open calls alloc_slot with max_ctx of the Cfg and the KV dtype");
        be.alloc_ok = false;
        CHECK(f->slot_open(f, 1) == -1 && w.last_error().find("alloc-failed") != std::string::npos, "T6 a failed alloc gives -1 and the text");
        be.alloc_ok = true;
        CHECK(f->slot_open(f, 4) == -1 && f->slot_open(f, -1) == -1, "T6 a slot out of range is refused");
        be.log.clear();
        f->slot_reset(f, 3);
        CHECK(be.log.size() == 1 && be.log[0] == "reset(3)", "T6 slot_reset calls reset_slot");
        f->slot_reset(f, 9);
        CHECK(be.log.size() == 1, "T6 a reset of a slot out of range makes no call");
        SAY("T6 slot_open and slot_reset");
    }

    // T7 step: the batch that the backend gets, and the logits rows
    {
        float emb[4] = {1, 2, 3, 4};
        strata_fam_row rows[5] = { mkrow(0, 10, 100, STRATA_FAM_WANT_NONE), mkrow(0, 11, 101, STRATA_FAM_WANT_LOGITS), mkrow(1, 5, 7, STRATA_FAM_WANT_NONE, 2),
                                   mkrow(1, 6, 8, STRATA_FAM_WANT_LOGITS, 1), mkrow(2, 0, 9, STRATA_FAM_WANT_TOKEN) };
        strata_fam_batch b; std::memset(&b, 0, sizeof b);
        b.n = 5; b.rows = rows; b.n_pass = 3; b.embeds = emb; b.want_taps = 1;
        strata_fam_out out; std::memset(&out, 0x55, sizeof out);
        be.log.clear(); be.batches.clear();
        CHECK(f->step(f, &b, &out) == 0, "T7 step ok");
        CHECK(be.log.size() == 1 && be.log[0] == "fwd(n=5)", "T7 one forward_batch call, no h1 call, no snapshot (h1 is off, no verify row)");
        const ink2::StepBatch& sb = be.batches[0];
        CHECK(sb.n_tokens == 5 && sb.slot_ids == std::vector<int32_t>({0, 0, 1, 1, 2}), "T7 slots");
        CHECK(sb.pos == std::vector<int32_t>({10, 11, 5, 6, 0}), "T7 positions");
        CHECK(sb.token_ids == std::vector<int32_t>({100, 101, 7, 8, 9}), "T7 tokens");
        CHECK(sb.img_embed_idx == std::vector<int32_t>({-1, -1, 1, 0, -1}), "T7 image rows: embed_row1 k gives the backend index k - 1");
        CHECK(sb.want_logits == std::vector<uint8_t>({0, 1, 0, 1, 1}), "T7 want flags (a TOKEN row asks for logits too)");
        CHECK(sb.img_embeds == emb && sb.capture_taps, "T7 the embeds pointer and the tap switch");
        CHECK(out.n_logits == 3 && out.logits != nullptr && out.tok == nullptr && out.finite == nullptr, "T7 3 logits rows; no card token");
        CHECK(out.taps.n_taps == 1 && out.taps.tap_width == 0 && out.taps.ptrs != nullptr && out.taps.ptrs[0] == nullptr, "T7 (item 5) want_taps 1: the core gets the presence handle (n_taps 1, width 0, a nullptr row), no tap row");
        CHECK(out.logits[0] == 0.f && out.logits[6] == 6.f && out.logits[7] == 100.f && out.logits[14] == 200.f, "T7 the logits rows are 7 floats wide (vocab_unpadded) and in batch order");
        CHECK(w.logits_width() == 7 && mf->m.c.vocab_padded == 9, "T7 (W2) the width of one logits row is vocab_unpadded (7), not vocab_padded (9)");
        CHECK(be.n_tap_reads == 1, "T7 (item 5) one step with want_taps = one read of the tap rows, by the backend; the wrap reads none (n_taps 0)");
        // no taps wanted, empty batch, errors
        b.want_taps = 0; b.embeds = nullptr; rows[2].embed_row1 = 0; rows[3].embed_row1 = 0;
        be.batches.clear();
        CHECK(f->step(f, &b, &out) == 0 && !be.batches[0].capture_taps && be.batches[0].img_embeds == nullptr, "T7 want_taps 0 gives capture_taps false");
        CHECK(be.n_tap_reads == 1 && out.taps.n_taps == 0 && out.taps.ptrs == nullptr, "T7 (item 5) a step with want_taps 0 reads no tap row and gives no handle");
        strata_fam_batch eb; std::memset(&eb, 0, sizeof eb);
        be.log.clear();
        CHECK(f->step(f, &eb, &out) == 0 && out.n_logits == 0 && be.log.size() == 1, "T7 an empty batch is one call with no logits row");
        strata_fam_row bad = mkrow(9, 0, 1, 1);
        strata_fam_batch bb = eb; bb.n = 1; bb.rows = &bad;
        be.log.clear();
        CHECK(f->step(f, &bb, &out) == -1 && be.log.empty(), "T7 a slot out of range: -1 and no backend call");
        bad = mkrow(0, (int64_t) 1 << 40, 1, 1);
        CHECK(f->step(f, &bb, &out) == -1 && be.log.empty(), "T7 a position above 32 bits: -1");
        bad = mkrow(0, 0, 1, 1, 1);
        CHECK(f->step(f, &bb, &out) == -1 && be.log.empty(), "T7 an image row with no embeds: -1");
        bad = mkrow(0, 0, 1, 1);
        be.fwd_ok = false;
        CHECK(f->step(f, &bb, &out) == -1 && w.last_error() == "forward_batch: fwd-failed", "T7 a failed forward_batch: -1 and the text");
        be.fwd_ok = true;
        CHECK(f->step(f, nullptr, &out) == -1 && f->step(f, &bb, nullptr) == -1, "T7 NULL arguments are refused");
        SAY("T7 step: batch, image rows, taps, logits, refusals");
    }

    // T8 the card token lever (ink/h1) is a data row of the Cfg
    {
        ink_one_port::Cfg c2 = c; c2.h1 = true;
        Stub be2; c2.be = &be2;
        ink_one_port::Wrap w2(c2);
        strata_family* g = w2.family();
        strata_fam_row rows[3] = { mkrow(0, 3, 1, STRATA_FAM_WANT_TOKEN), mkrow(1, 3, 2, STRATA_FAM_WANT_TOKEN), mkrow(2, 3, 3, STRATA_FAM_WANT_TOKEN) };
        strata_fam_batch b; std::memset(&b, 0, sizeof b); b.n = 3; b.rows = rows; b.n_pass = 1;
        strata_fam_out out;
        be2.h1_have = {1, 0, 1}; be2.h1_tok = {42, 0, 43}; be2.h1_fin = {1, 1, 0};
        CHECK(g->step(g, &b, &out) == 0, "T8 step ok");
        CHECK(be2.idx("h1_set(1)") >= 0 && be2.idx("h1_set(1)") < be2.idx("fwd("), "T8 h1_set(1) runs before forward_batch");
        CHECK(be2.count("h1_get(") == 3 && be2.idx("h1_get(0)") > be2.idx("fwd("), "T8 h1_get runs for each out row after the forward");
        CHECK(out.tok != nullptr && out.finite != nullptr && out.tok[0] == 42 && out.tok[1] == -1 && out.tok[2] == 43, "T8 tok: the card token, -1 where the backend has none");
        CHECK(out.finite[0] == 1 && out.finite[2] == 0, "T8 finite flags");
        CHECK(out.n_logits == 3 && out.logits != nullptr, "T8 the logits rows stay valid for the rows with tok -1");
        // a mixed batch: a LOGITS row turns h1 off
        rows[1].want_logits = STRATA_FAM_WANT_LOGITS;
        be2.log.clear();
        CHECK(g->step(g, &b, &out) == 0 && be2.idx("h1_set(0)") >= 0 && be2.count("h1_get(") == 0 && out.tok == nullptr, "T8 a LOGITS row: h1_set(0), no h1_get, tok is NULL");
        // a batch with no out row
        rows[0].want_logits = rows[1].want_logits = rows[2].want_logits = STRATA_FAM_WANT_NONE;
        be2.log.clear();
        CHECK(g->step(g, &b, &out) == 0 && be2.idx("h1_set(0)") >= 0 && out.n_logits == 0 && out.tok == nullptr, "T8 no out row: h1_set(0)");
        // the lever off (the default): the main Cfg never calls h1_set
        rows[0].want_logits = rows[1].want_logits = rows[2].want_logits = STRATA_FAM_WANT_TOKEN;
        be.log.clear();
        CHECK(f->step(f, &b, &out) == 0 && be.count("h1_") == 0 && out.tok == nullptr, "T8 the lever off: no h1 call and no tok");
        SAY("T8 the card token lever");
    }

    // T9 the verify window: snapshot before the pass, rollback by length after it
    {
        strata_fam_row rows[4] = { mkrow(1, 20, 5, STRATA_FAM_WANT_LOGITS, 0, 1), mkrow(1, 21, 6, STRATA_FAM_WANT_LOGITS, 0, 1),
                                   mkrow(1, 22, 7, STRATA_FAM_WANT_LOGITS, 0, 1), mkrow(1, 23, 8, STRATA_FAM_WANT_LOGITS, 0, 1) };
        strata_fam_batch b; std::memset(&b, 0, sizeof b); b.n = 4; b.rows = rows; b.n_pass = 1; b.want_taps = 1;
        strata_fam_out out;
        be.log.clear();
        CHECK(f->commit(f, 1, 2) == -1, "T9 a commit with no window is refused");
        be.log.clear();
        const int reads0 = be.n_tap_reads;
        CHECK(f->step(f, &b, &out) == 0, "T9 verify step ok");
        CHECK(be.n_tap_reads == reads0 + 1 && out.taps.n_taps == 1 && out.taps.ptrs != nullptr && out.taps.ptrs[0] == nullptr, "T9 (item 5) a verify window = ONE read of its tap rows (the backend); the core gets the presence handle only");
        CHECK(be.idx("snap(1)") >= 0 && be.idx("snap(1)") < be.idx("fwd(n=4)"), "T9 snapshot_slot(1) runs before the forward pass");
        CHECK(be.count("snap(") == 1, "T9 one snapshot");
        be.log.clear();
        CHECK(f->commit(f, 1, 2) == 0 && be.log.size() == 1 && be.log[0] == "rollback(1,22)", "T9 commit(1, 2) of rows 20..23 rolls back to length 22");
        CHECK(be.n_tap_reads == reads0 + 1, "T9 (item 5) the commit reads no tap row");
        CHECK(f->commit(f, 1, 2) == -1, "T9 the window is closed after the commit");
        be.log.clear();
        CHECK(f->step(f, &b, &out) == 0, "T9 second verify step");
        be.log.clear();
        CHECK(f->commit(f, 1, 4) == 0 && be.log.empty(), "T9 commit with all rows kept makes no rollback call (the old loop: ink_serve.h:1442, :1515)");
        CHECK(f->step(f, &b, &out) == 0, "T9 third verify step");
        be.log.clear();
        CHECK(f->commit(f, 1, 5) == -1 && f->commit(f, 1, -1) == -1 && be.log.empty(), "T9 n_keep above the window or below 0 is refused with no call");
        CHECK(f->commit(f, 1, 0) == 0 && be.log.size() == 1 && be.log[0] == "rollback(1,20)", "T9 n_keep 0 rolls back to the start of the window");
        // 2 verify slots in one batch: refused
        strata_fam_row two[2] = { mkrow(0, 1, 5, STRATA_FAM_WANT_LOGITS, 0, 1), mkrow(2, 1, 6, STRATA_FAM_WANT_LOGITS, 0, 1) };
        strata_fam_batch tb = b; tb.n = 2; tb.rows = two;
        be.log.clear();
        CHECK(f->step(f, &tb, &out) == -1 && be.log.empty(), "T9 2 verify slots in one batch: -1 and no backend call");
        // a reset closes the window
        CHECK(f->step(f, &b, &out) == 0, "T9 verify step before the reset");
        f->slot_reset(f, 1);
        be.log.clear();
        CHECK(f->commit(f, 1, 1) == -1 && be.log.empty(), "T9 slot_reset closes the window");
        // a plain row (verify 0) opens no window
        strata_fam_row pl = mkrow(3, 4, 1, STRATA_FAM_WANT_LOGITS);
        strata_fam_batch pb = b; pb.n = 1; pb.rows = &pl;
        be.log.clear();
        CHECK(f->step(f, &pb, &out) == 0 && be.count("snap(") == 0 && f->commit(f, 3, 1) == -1, "T9 a plain row makes no snapshot and no window");
        SAY("T9 verify window");
    }

    // T9b (U3, OPUS item 5 form b): ONE snapshot for each verify slot, one window for each slot, ONE read of the tap rows for the pass
    {
        Stub be3; ink_one_port::Cfg c3 = c; c3.be = &be3; c3.max_verify_slots = 2;
        ink_one_port::Wrap w3(c3);
        strata_family* g = w3.family();
        strata_fam_row rows[5] = { mkrow(0, 10, 1, STRATA_FAM_WANT_LOGITS, 0, 1), mkrow(0, 11, 2, STRATA_FAM_WANT_LOGITS, 0, 1),
                                   mkrow(2, 30, 3, STRATA_FAM_WANT_LOGITS, 0, 1), mkrow(2, 31, 4, STRATA_FAM_WANT_LOGITS, 0, 1), mkrow(2, 32, 5, STRATA_FAM_WANT_LOGITS, 0, 1) };
        strata_fam_batch b; std::memset(&b, 0, sizeof b); b.n = 5; b.rows = rows; b.n_pass = 1; b.want_taps = 1;
        strata_fam_out out;
        CHECK(g->step(g, &b, &out) == 0, "T9b 2 verify slots pass with max_verify_slots 2");
        CHECK(be3.count("snap(") == 2 && be3.idx("snap(0)") >= 0 && be3.idx("snap(2)") >= 0, "T9b one snapshot for each verify slot (slots 0 and 2)");
        CHECK(be3.idx("snap(0)") < be3.idx("fwd(") && be3.idx("snap(2)") < be3.idx("fwd("), "T9b both snapshots run before the forward pass");
        CHECK(be3.n_tap_reads == 1 && out.taps.n_taps == 1, "T9b one pass of 2 verify slots = ONE read of the tap rows");
        be3.log.clear();
        CHECK(g->commit(g, 0, 1) == 0 && be3.log.size() == 1 && be3.log[0] == "rollback(0,11)", "T9b commit of slot 0 rolls back to the start of its own window + 1");
        CHECK(g->commit(g, 2, 3) == 0 && be3.log.size() == 1, "T9b slot 2 keeps all 3 rows: no rollback call");
        CHECK(g->commit(g, 0, 1) == -1 && g->commit(g, 2, 1) == -1, "T9b each window is closed by its own commit");
        strata_fam_row three[3] = { mkrow(0, 1, 5, STRATA_FAM_WANT_LOGITS, 0, 1), mkrow(1, 1, 6, STRATA_FAM_WANT_LOGITS, 0, 1), mkrow(2, 1, 7, STRATA_FAM_WANT_LOGITS, 0, 1) };
        strata_fam_batch tb = b; tb.n = 3; tb.rows = three;
        be3.log.clear();
        CHECK(g->step(g, &tb, &out) == -1 && be3.log.empty(), "T9b 3 verify slots with max_verify_slots 2: -1 and no backend call");
        // the default (1) keeps the old backend rule: 2 verify slots are refused (T9 above)
        SAY("T9b one snapshot for each verify slot");
    }

    // T10 save and restore of the checkpoint
    {
        be.log.clear();
        CHECK(f->save(f, 2, 77, nullptr) == 0 && be.log.size() == 1 && be.log[0] == "ckpt_save(2,77)", "T10 save calls save_prompt_checkpoint(slot, pos)");
        CHECK(f->restore(f, 2, 77, nullptr) == 0 && be.log.size() == 2 && be.log[1] == "ckpt_restore(2,77)", "T10 restore calls restore_prompt_checkpoint(slot, pos)");
        be.ckpt_ok = false;
        CHECK(f->save(f, 2, 77, nullptr) == -1 && f->restore(f, 2, 77, nullptr) == -1, "T10 the backend says no: -1");
        be.ckpt_ok = true;
        be.log.clear();
        CHECK(f->save(f, 9, 1, nullptr) == -1 && f->save(f, 0, -1, nullptr) == -1 && f->restore(f, 0, (int64_t) 1 << 40, nullptr) == -1 && be.log.empty(), "T10 a bad slot or position: -1 and no call");
        SAY("T10 checkpoint save and restore");
    }

    // T11 the park port
    {
        strata::one::serve::ParkPort pp = w.park_port();
        CHECK(pp.can_park && pp.layout_identity && pp.park && pp.from_bytes && pp.unpark, "T11 the 5 calls of the ParkPort are set");
        be.log.clear();
        CHECK(pp.can_park() && pp.layout_identity() == "ident-1;", "T11 can_park and identity come from the backend");
        auto st = pp.park(1, 40);
        CHECK(st != nullptr && st->bytes() == 140 && be.log.back() == "park(1,40)", "T11 park gives the backend state as the core type");
        std::vector<uint8_t> by;
        CHECK(st->serialize(by) && by.size() == 140, "T11 serialize goes to the backend state");
        CHECK(pp.unpark(1, 40, *st) && be.log.back() == "unpark(1,40,140)", "T11 unpark gives the backend state back to the backend");
        CHECK(!pp.unpark(1, 0, *st), "T11 the answer of unpark_slot is the answer of the port");
        auto st2 = pp.from_bytes(by.data(), by.size());
        CHECK(st2 != nullptr && st2->bytes() == 140 && be.log.back() == "from_bytes(140)", "T11 from_bytes");
        CHECK(pp.from_bytes(by.data(), 0) == nullptr, "T11 a null state from the backend is a null state");
        struct Foreign : strata::one::serve::ParkedState { size_t bytes() const override { return 1; } } fo;
        be.log.clear();
        CHECK(!pp.unpark(1, 40, fo) && be.log.empty(), "T11 a state that is not from this backend is refused by the backend (HOST-I: one type, no wrap box)");
        be.can = false;
        CHECK(!pp.can_park() && pp.layout_identity().empty() && pp.park(1, 5) == nullptr, "T11 a backend that cannot park: the port says cannot");
        be.can = true;
        std::string e;
        be.log.clear();
        CHECK(w.selfcheck(e) && be.log.size() == 1 && be.log[0] == "selfcheck", "T11 selfcheck goes to the backend (row 43)");
        SAY("T11 park port and selfcheck");
    }

    // T12 the wrap with the pieces of the core: the family of the build is the wrap, and the main start check accepts the port
    {
        strata_one_facts fx = {nullptr, 0, 0};
        std::FILE* tf = std::tmpfile();
        CHECK(strata_fam_check(f, &fx, tf) == 0, "T12 strata_fam_check passes for facts with no wrong row");
        std::fclose(tf);
        strata_one_facts_free(&fx);
        SAY("T12 start check");
    }

    // T13 (item 6): the row pair.draft.forest above kMaxVerifySlots is refused at accepts, with the name of the row; 0 and 1 are accepted
    {
        char why[128];
        for (int v = 0; v <= 4; ++v) {
            strata_one_facts fx = {nullptr, 0, 0};
            strata_one_set_num(&fx, "pair.draft.forest", v);
            why[0] = 0;
            const int rc = f->accepts(f, &fx, why, sizeof why);
            if (v <= ink_one_port::kMaxVerifySlots) CHECK(rc == 0, "T13 forest 0 and 1 are accepted");
            else CHECK(rc == 1 && std::strcmp(why, "pair.draft.forest") == 0, "T13 forest 2 and more: refused with the row name");
            strata_one_facts_free(&fx);
        }
        strata_one_facts fy = {nullptr, 0, 0};
        strata_one_set_num(&fy, "pair.draft.forest", 2);
        std::FILE* tf = std::tmpfile();
        const int rc = strata_fam_check(f, &fy, tf);
        std::rewind(tf);
        char line[400]; line[0] = 0;
        if (std::fgets(line, sizeof line, tf) == nullptr) line[0] = 0;
        std::fclose(tf);
        CHECK(rc == 2 && std::strstr(line, "row pair.draft.forest") != nullptr, "T13 strata_fam_check: exit 2 and the row name");
        strata_one_facts_free(&fy);
        SAY("T13 the forest row is refused at the start");
    }

    // T14 (F1): serve_rows_from_pair sets the 9 rows of the core table; a missing or bad row is a fault with its name and the table stays as it was
    {
        namespace sm = strata::one::sample;
        const int vals[sm::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64};
        strata_one_facts fx = {nullptr, 0, 0};
        for (int i = 0; i < sm::kServeRowN; ++i) strata_one_set_num(&fx, sm::serve_row_key(i), vals[i]);
        strata_one_facts few = {nullptr, 0, 0};
        for (int i = 1; i < sm::kServeRowN; ++i) strata_one_set_num(&few, sm::serve_row_key(i), vals[i]);
        std::string why;
        CHECK(ink_one_port::serve_rows_from_pair(&few, &why) == -1 && why.find(sm::serve_row_key(0)) != std::string::npos && why.find("missing") != std::string::npos, "T14 a missing row: -1 and its name");
        strata_one_facts bad = {nullptr, 0, 0};
        for (int i = 0; i < sm::kServeRowN; ++i) strata_one_set_num(&bad, sm::serve_row_key(i), i == 3 ? 0 : vals[i]);
        CHECK(ink_one_port::serve_rows_from_pair(&bad, &why) == -1 && why.find(sm::serve_row_key(3)) != std::string::npos, "T14 a row 0: -1 and its name");
        strata_one_facts frac = {nullptr, 0, 0};
        for (int i = 0; i < sm::kServeRowN; ++i) { if (i == 2) strata_one_set(&frac, sm::serve_row_key(i), "1.5"); else strata_one_set_num(&frac, sm::serve_row_key(i), vals[i]); }
        CHECK(ink_one_port::serve_rows_from_pair(&frac, &why) == -1 && why.find(sm::serve_row_key(2)) != std::string::npos, "T14 a fraction: -1 and its name");
        CHECK(ink_one_port::serve_rows_from_pair(nullptr, &why) == -1, "T14 NULL facts: -1");
        CHECK(ink_one_port::serve_rows_from_pair(&fx, &why) == 0, "T14 the 9 rows are set");
        CHECK(sm::serve_rows().v[sm::kRowTopKCap] == 128 && sm::serve_rows().v[sm::kRowLoopLongReps] == 10, "T14 the core table holds the values of the rows");
        strata_one_facts_free(&fx); strata_one_facts_free(&few); strata_one_facts_free(&bad); strata_one_facts_free(&frac);
        SAY("T14 serve_rows_from_pair");
    }

    // T13b (U3): the forest row is compared with Cfg::max_verify_slots
    {
        Stub be5; ink_one_port::Cfg c5 = c; c5.be = &be5; c5.max_verify_slots = 2;
        ink_one_port::Wrap w5(c5);
        char why[128];
        strata_one_facts fx = {nullptr, 0, 0};
        strata_one_set_num(&fx, "pair.draft.forest", 2);
        CHECK(w5.family()->accepts(w5.family(), &fx, why, sizeof why) == 0, "T13b forest 2 is accepted with max_verify_slots 2");
        strata_one_set_num(&fx, "pair.draft.forest", 3);
        why[0] = 0;
        CHECK(w5.family()->accepts(w5.family(), &fx, why, sizeof why) == 1 && std::strcmp(why, "pair.draft.forest") == 0, "T13b forest 3 is refused with the row name");
        strata_one_facts_free(&fx);
        SAY("T13b forest row against max_verify_slots");
    }

    // T13c (W7): the forest row is compared with Cfg::forest_slots too: forest 2 passes with forest_slots 2, 3 is refused with the row name; forest 2 with forest_slots 0 is refused as before
    {
        Stub bf; ink_one_port::Cfg cf = c; cf.be = &bf; cf.draft_ok = [] { return true; }; cf.forest_slots = 2;
        ink_one_port::Wrap wf(cf);
        char why[128];
        strata_one_facts fx = {nullptr, 0, 0};
        strata_one_set_num(&fx, "pair.draft.forest", 2);
        CHECK(wf.family()->accepts(wf.family(), &fx, why, sizeof why) == 0, "T13c forest 2 is accepted with forest_slots 2");
        strata_one_set_num(&fx, "pair.draft.forest", 3);
        why[0] = 0;
        CHECK(wf.family()->accepts(wf.family(), &fx, why, sizeof why) == 1 && std::strcmp(why, "pair.draft.forest") == 0, "T13c forest 3 is refused with the row name");
        strata_one_set_num(&fx, "pair.draft.forest", 2);
        why[0] = 0;
        CHECK(f->accepts(f, &fx, why, sizeof why) == 1 && std::strcmp(why, "pair.draft.forest") == 0, "T13c forest 2 with forest_slots 0 is refused (as today)");
        strata_one_facts_free(&fx);
        SAY("T13c forest row against forest_slots");
    }

    // T15 (U3, U-WRAP W1, W4, W5, W8): the draft hooks of the core: bind, ready, resident, read_end; no forest_pick
    {
        Stub be4; ink_one_port::Cfg c4 = c; c4.be = &be4;
        ink_one_port::Wrap w4(c4);
        strata::one::serve::DraftHooks h;
        w4.draft_hooks(h);
        CHECK(static_cast<bool>(h.bind) && static_cast<bool>(h.ready) && static_cast<bool>(h.resident) && static_cast<bool>(h.read_end), "T15 the 4 hooks bind, ready, resident, read_end are set");
        CHECK(!static_cast<bool>(h.forest_pick), "T15 W8 the wrap sets no forest_pick (the core default: the first k_cap slots in slot order)");
        CHECK(!static_cast<bool>(h.prepare) && !static_cast<bool>(h.commit), "T15 the wrap sets no other hook (prepare, commit are the memory part of the core)");
        // W1: the bind: MSF off = dpsser_bind, MSF on = df2_bind_slot (dpsser_bind returns at once under MSF: ink_cuda_backend.cu:2845)
        h.bind(3);
        CHECK(be4.count("dpsser_bind(3)") == 1 && be4.count("df2_bind_slot") == 0 && be4.log.size() == 1, "T15 W1 MSF off: bind calls dpsser_bind(slot), nothing else (row 24)");
        be4.msf_on = true; be4.log.clear();
        h.bind(3);
        CHECK(be4.count("df2_bind_slot(3)") == 1 && be4.count("dpsser_bind") == 0 && be4.log.size() == 1, "T15 W1 MSF on: bind calls df2_bind_slot(slot) and no dpsser_bind");
        // W4: ready: MSF off = true with no call; MSF on = df2_slot_ready(slot, pos), the position goes to the backend
        be4.msf_on = false; be4.log.clear(); be4.df2_ready_ans = false;
        CHECK(h.ready(1, 50) == true && be4.log.empty(), "T15 W4 MSF off: ready is true and makes no backend call");
        be4.msf_on = true; be4.df2_ready_ans = true;
        CHECK(h.ready(1, 50) == true && be4.log.size() == 1 && be4.log[0] == "df2_slot_ready(1,50)", "T15 W4 MSF on: ready calls df2_slot_ready(slot, pos) with the position");
        be4.df2_ready_ans = false; be4.log.clear();
        CHECK(h.ready(2, 77) == false && be4.log.size() == 1 && be4.log[0] == "df2_slot_ready(2,77)", "T15 W4 MSF on: the answer of the backend is the answer (false, other slot and position)");
        // W5: resident = msf_is_resident; read_end = df2_read_end
        be4.resident = {1, 0, 1, 1};
        CHECK(h.resident(0) && !h.resident(1) && h.resident(2), "T15 W5 resident gives msf_is_resident");
        be4.log.clear();
        h.read_end(2, 300);
        CHECK(be4.log.size() == 1 && be4.log[0] == "df2_read_end(2,300)", "T15 W5 read_end calls df2_read_end(slot, end)");
        SAY("T15 draft hooks bind, ready, resident, read_end");
    }

    // T16 (U-WRAP W2, W6): the port call fused_step on dspark_spec_step_greedy, and the tap rule
    {
        Stub be7; bool dflag = true;
        ink_one_port::Cfg c7 = c; c7.be = &be7; c7.draft_ok = [&dflag] { return dflag; };
        ink_one_port::Wrap w7(c7);
        strata_family* g = w7.family();
        CHECK(strata_fam_valid(g) == 1 && g->fused_step != nullptr, "T16 W2 draft_ok set: fused_step is set and the port is valid");
        CHECK(g->fused_forest == nullptr, "T16 W3 forest_slots 0: fused_forest is NULL");
        strata_dr_budget bud; std::memset(&bud, 0, sizeof bud); bud.max_nodes = 12; bud.max_depth = 4;
        int32_t emit[16]; int ne = -1, nd = -1;
        be7.sp_n = 3; be7.sp_drafted = 4;
        CHECK(g->fused_step(g, 2, 77, 40, &bud, emit, 8, &ne, &nd) == 0 && ne == 3 && nd == 4 && emit[0] == 100 && emit[2] == 102, "T16 W2 the backend answer: n_emit 3, n_drafted 4, the tokens");
        CHECK(be7.log.size() == 1 && be7.log[0] == "dspark(2,77,40,5)", "T16 W2 one call dspark_spec_step_greedy(slot, tok, pos, max_emit) with max_emit = min(cap 8, max_depth 4 + 1) = 5");
        be7.log.clear();
        CHECK(g->commit(g, 2, 2) == 0 && be7.log.size() == 1 && be7.log[0] == "rollback(2,42)", "T16 W2 commit(2, 2) after 3 tokens at position 40: rollback_slot(2, 42) (the window is set)");
        CHECK(g->commit(g, 2, 2) == -1, "T16 W2 the window is closed by its commit");
        bud.max_depth = 11; be7.log.clear();
        CHECK(g->fused_step(g, 2, 77, 40, &bud, emit, 3, &ne, &nd) == 0 && be7.log.size() == 1 && be7.log[0] == "dspark(2,77,40,3)", "T16 W2 max_emit = min(cap 3, max_depth 11 + 1) = 3");
        be7.log.clear();
        CHECK(g->commit(g, 2, 3) == 0 && be7.log.empty(), "T16 W2 commit with all tokens kept: no rollback call");
        // draft_ok false: no backend call, n_emit 0, the core runs the plain pass
        dflag = false; be7.log.clear(); ne = 9; nd = 9;
        CHECK(g->fused_step(g, 2, 77, 40, &bud, emit, 8, &ne, &nd) == 0 && ne == 0 && nd == 0 && be7.log.empty(), "T16 W2 draft_ok false: return 0, n_emit 0, no backend call");
        dflag = true;
        // the backend gives 0: no window
        be7.sp_n = 0; ne = 9;
        CHECK(g->fused_step(g, 2, 77, 40, &bud, emit, 8, &ne, &nd) == 0 && ne == 0 && g->commit(g, 2, 0) == -1, "T16 W2 the backend gives 0: n_emit 0 and no window");
        // the backend gives -1: the port returns -1 with the text
        be7.sp_n = -1;
        CHECK(g->fused_step(g, 2, 77, 40, &bud, emit, 8, &ne, &nd) == -1 && w7.last_error() == "dspark_spec_step_greedy: sp-failed", "T16 W2 the backend gives -1: -1 and the text");
        be7.sp_n = 5;
        CHECK(g->fused_step(g, 2, 77, 40, &bud, emit, 3, &ne, &nd) == -1, "T16 W2 the backend gives more tokens than the cap: -1");
        be7.sp_n = 17; be7.log.clear();
        CHECK(g->fused_step(g, 2, 77, 40, &bud, emit, 20, &ne, &nd) == -1, "T16 W2 the backend gives more than 16 tokens: -1");
        // bad arguments: -1 and no backend call
        be7.sp_n = 3; be7.log.clear();
        CHECK(g->fused_step(g, -1, 77, 40, &bud, emit, 8, &ne, &nd) == -1 && g->fused_step(g, 9, 77, 40, &bud, emit, 8, &ne, &nd) == -1 &&
              g->fused_step(g, 2, 77, -1, &bud, emit, 8, &ne, &nd) == -1 && g->fused_step(g, 2, 77, (int64_t) 1 << 40, &bud, emit, 8, &ne, &nd) == -1 &&
              g->fused_step(g, 2, 77, 40, nullptr, emit, 8, &ne, &nd) == -1 && g->fused_step(g, 2, 77, 40, &bud, emit, 0, &ne, &nd) == -1 && be7.log.empty(),
              "T16 W2 a bad slot, position, budget or cap: -1 and no backend call");
        // W6: capture_taps = want_taps and draft_ok()
        strata_fam_row r1 = mkrow(0, 3, 1, STRATA_FAM_WANT_LOGITS);
        strata_fam_batch b; std::memset(&b, 0, sizeof b); b.n = 1; b.rows = &r1; b.n_pass = 1; b.want_taps = 1;
        strata_fam_out out;
        dflag = true; be7.batches.clear();
        CHECK(g->step(g, &b, &out) == 0 && be7.batches.back().capture_taps, "T16 W6 want_taps 1 and draft_ok true: capture_taps 1");
        dflag = false;
        CHECK(g->step(g, &b, &out) == 0 && !be7.batches.back().capture_taps, "T16 W6 want_taps 1 and draft_ok false: capture_taps 0 (the old use_dspark and adl_drafts_ok)");
        dflag = true; b.want_taps = 0;
        CHECK(g->step(g, &b, &out) == 0 && !be7.batches.back().capture_taps, "T16 W6 want_taps 0: capture_taps 0");
        b.want_taps = 1; be.batches.clear();
        CHECK(f->step(f, &b, &out) == 0 && be.batches.back().capture_taps, "T16 W6 the Cfg with no draft_ok: capture_taps = want_taps (the bytes of today)");
        SAY("T16 fused_step, the tap rule");
    }

    // T17 (U-WRAP W3): the port call fused_forest on msf_forest_step_greedy
    {
        Stub be9; bool dflag = true;
        ink_one_port::Cfg c9 = c; c9.be = &be9; c9.draft_ok = [&dflag] { return dflag; }; c9.forest_slots = 2;
        ink_one_port::Wrap w9(c9);
        strata_family* g = w9.family();
        CHECK(strata_fam_valid(g) == 1 && g->fused_step != nullptr && g->fused_forest != nullptr, "T17 W3 draft_ok and forest_slots 2: fused_step and fused_forest are set");
        { ink_one_port::Cfg c1 = c9; c1.forest_slots = 1; ink_one_port::Wrap w1(c1); CHECK(w1.family()->fused_forest == nullptr && w1.family()->fused_step != nullptr, "T17 W3 forest_slots 1: fused_forest is NULL"); }
        { ink_one_port::Cfg c0 = c9; c0.forest_slots = 0; ink_one_port::Wrap w0(c0); CHECK(w0.family()->fused_forest == nullptr, "T17 W3 forest_slots 0: fused_forest is NULL"); }
        { ink_one_port::Cfg cn = c9; cn.draft_ok = nullptr; ink_one_port::Wrap wn(cn); CHECK(wn.family()->fused_forest == nullptr && wn.family()->fused_step == nullptr, "T17 W3 no draft_ok: no fused call"); }
        strata_fam_fused rows[5];
        auto fill = [&rows](int n) {
            std::memset(rows, 0, sizeof rows);
            const int slots[5] = {1, 3, 0, 2, 3};
            for (int i = 0; i < n; ++i) { rows[i].slot = slots[i]; rows[i].anchor_tok = 10 + i; rows[i].anchor_pos = 40 + 10 * i; rows[i].max_emit = 6 - 2 * (i > 0 ? 1 : 0); rows[i].n_emit = 9; rows[i].n_drafted = 9; }
        };
        int n_run = -1;
        fill(2); be9.fo_k = 2; be9.fo_emit = {2, 3}; be9.fo_reverse = true;
        CHECK(g->fused_forest(g, rows, 2, &n_run) == 0 && n_run == 2, "T17 W3 2 rows: one call, n_run 2");
        CHECK(be9.log.size() == 1 && be9.log[0] == "forest(1@40+6,3@50+4)", "T17 W3 one call msf_forest_step_greedy with the 2 requests (slot, anchor_pos, max_emit of each row)");
        CHECK(rows[0].n_emit == 3 && rows[1].n_emit == 2 && rows[0].n_drafted == 4 && rows[1].n_drafted == 3 && rows[0].emit[0] == 1000 && rows[0].emit[2] == 1002 && rows[1].emit[0] == 3000,
              "T17 W3 the out rows go to the rows of the same slot (the backend gave them in the other order)");
        be9.log.clear();
        CHECK(g->commit(g, 1, 1) == 0 && be9.log.size() == 1 && be9.log[0] == "rollback(1,41)", "T17 W3 commit(1, 1) of slot 1: rollback_slot(1, 40 + 1) (the window of the slot is set)");
        be9.log.clear();
        CHECK(g->commit(g, 3, 2) == 0 && be9.log.empty() && g->commit(g, 3, 1) == -1, "T17 W3 slot 3 keeps all its 2 tokens: no rollback call; its window is closed");
        // the backend does not run the forest: n_run 0, the rows are clear
        fill(2); be9.fo_k = 0; be9.log.clear();
        CHECK(g->fused_forest(g, rows, 2, &n_run) == 0 && n_run == 0 && rows[0].n_emit == 0 && rows[1].n_emit == 0 && rows[0].n_drafted == 0 && be9.log.size() == 1, "T17 W3 the backend gives 0: n_run 0, n_emit 0 in each row");
        CHECK(g->commit(g, 1, 0) == -1, "T17 W3 no window after n_run 0");
        // fewer than 2 or more than 4 rows, or draft_ok false: no backend call
        be9.fo_k = 2; be9.log.clear();
        fill(1); n_run = -1;
        CHECK(g->fused_forest(g, rows, 1, &n_run) == 0 && n_run == 0 && rows[0].n_emit == 0 && be9.log.empty(), "T17 W3 1 row: no backend call, n_run 0");
        fill(5); n_run = -1;
        CHECK(g->fused_forest(g, rows, 5, &n_run) == 0 && n_run == 0 && rows[4].n_emit == 0 && be9.log.empty(), "T17 W3 5 rows (more than 4): no backend call, n_run 0");
        fill(2); dflag = false; n_run = -1;
        CHECK(g->fused_forest(g, rows, 2, &n_run) == 0 && n_run == 0 && be9.log.empty(), "T17 W3 draft_ok false: no backend call, n_run 0");
        dflag = true;
        // the backend gives -1: -1 and the text
        fill(2); be9.fo_k = -1;
        CHECK(g->fused_forest(g, rows, 2, &n_run) == -1 && w9.last_error() == "msf_forest_step_greedy: fo-failed", "T17 W3 the backend gives -1: -1 and the text");
        // a wrong out row: a slot that is not in the request, n_emit 0, n_emit above max_emit
        be9.fo_k = 2; be9.fo_reverse = false; be9.fo_emit = {2, 3};
        fill(2); be9.fo_force_slot = 2;
        CHECK(g->fused_forest(g, rows, 2, &n_run) == -1, "T17 W3 an out row for a slot that is not a request: -1");
        be9.fo_force_slot = -1; be9.fo_emit = {0, 3}; fill(2);
        CHECK(g->fused_forest(g, rows, 2, &n_run) == -1, "T17 W3 an out row with n_emit 0: -1");
        be9.fo_emit = {7, 3}; fill(2);
        CHECK(g->fused_forest(g, rows, 2, &n_run) == -1, "T17 W3 an out row with n_emit above max_emit (6): -1");
        be9.fo_emit = {2, 3}; fill(2); rows[1].slot = 9;
        CHECK(g->fused_forest(g, rows, 2, &n_run) == -1, "T17 W3 a row with a slot out of range: -1");
        SAY("T17 fused_forest");
    }

    // T18 (ID3 U-WORK, ESC-ID3-HOLES section 2 change 3; the cases WP1 to WP4): the port call work(slot, on, queue_depth). Each case starts with ink_e2::e2_work_reset().
    // The recorder in ink_e2::e2_work_hook() stores n and the value of the probe of the backend at the call: the reserve hook of the backend reads the depth in the same way (ink_cuda_backend.cu:688).
    {
        Stub bw;
        std::vector<int> rn, rd;
        auto arm = [&bw, &rn, &rd]() {
            one_admit::work_tracker().reset();
            rn.clear(); rd.clear();
            one_admit::work_tracker().on_admit = [&bw, &rn, &rd](int n) { rn.push_back(n); rd.push_back(bw.probe ? bw.probe() : -99); };
        };
        ink_one_port::Cfg cw = c; cw.be = &bw;
        {
            ink_one_port::Wrap ww(cw);
            strata_family* g = ww.family();
            auto callw = [g](int slot, int on, int depth) { if (g->work != nullptr) g->work(g, slot, on, depth); };   // a family with no work call: the CHECK below fails, the driver goes on
            // WP4 (the construction): the probe of the backend is set ONE time, with a function
            CHECK(bw.probe_sets == 1 && bw.probe_clears == 0 && static_cast<bool>(bw.probe), "T18 WP4 the construction sets the probe of the backend one time, with a function");
            // WP1: the call is set; work(2, 1, 5): the flag is on, the recorder holds n 1 and the depth 5
            CHECK(g->work != nullptr && strata_fam_valid(g) == 1, "T18 WP1 the family has the optional call work and stays valid");
            arm();
            callw(2, 1, 5);
            CHECK(one_admit::work_tracker().is_on(2), "T18 WP1 work(2,1,5): the work flag of slot 2 is on");
            CHECK(rn.size() == 1 && rn[0] == 1 && rd.size() == 1 && rd[0] == 5, "T18 WP1 work(2,1,5): the reserve hook ran one time with n 1 and the probe gave the depth 5");
            // WP2: work(2, 0, 0): the flag is off and the hook did not run again (ink_e2.h:296)
            callw(2, 0, 0);
            CHECK(!one_admit::work_tracker().is_on(2), "T18 WP2 work(2,0,0): the work flag of slot 2 is off");
            CHECK(rn.size() == 1, "T18 WP2 work(2,0,0): the reserve hook did not run (a request end calls nothing)");
            // a negative depth is the depth 0
            arm();
            callw(1, 1, -3);
            CHECK(rd.size() == 1 && rd[0] == 0, "T18 a negative queue depth gives the depth 0");
            // The depth record of the real run: gate run 6, desk/qwen4/gate-run6/q4-b3a-gate-6-20261210-135313/n2/n2.err:87 '[ink-e2] reserve: N 2 -> 1 held: queue_depth 1' (a fall that the probe HELD at the depth 1). The third admit of WP3 is that shape: n 2, depth 1.
            // WP3: admit slot 0, admit slot 1, end both, admit slot 0: the recorder holds n 1, 2, 2 (ink_e2.h:297-299); the depth of each call is the depth of that call
            arm();
            callw(0, 1, 7); callw(1, 1, 3); callw(0, 0, 3); callw(1, 0, 0); callw(0, 1, 1);
            CHECK(rn.size() == 3 && rn[0] == 1 && rn[1] == 2 && rn[2] == 2, "T18 WP3 admit 0, admit 1, end both, admit 0: the hook got n 1, 2, 2");
            CHECK(rd.size() == 3 && rd[0] == 7 && rd[1] == 3 && rd[2] == 1, "T18 WP3 the probe gave the depth of each admit call (7, 3, 1)");
            one_admit::work_tracker().reset();
        }
        // WP4 (the destruction): the probe of the backend is cleared ONE time, with an empty function
        CHECK(bw.probe_sets == 1 && bw.probe_clears == 1 && !static_cast<bool>(bw.probe), "T18 WP4 the destruction clears the probe of the backend one time, with an empty function");
        SAY("T18 work (WP1 to WP4)");
    }

    delete mf;
    std::printf("%s %d checks ok, %d failed\n", g_fail == 0 ? "DRIVER" : "DRIVER-FAIL", g_ok, g_fail);
    return g_fail == 0 ? 0 : 1;
}
EOT

# ---------------------------------------------------------------- part 1: the build and the run
g++ $FL -I"$(dirname "$SRC")" $INC "$W/drv.cpp" -o "$W/drv" 2> "$W/build.txt" || { head -30 "$W/build.txt"; fail "the build of the driver with $SRC"; }
"$W/drv" > "$W/run.txt" 2> "$W/run_err.txt"; RC=$?
cat "$W/run.txt"
[ "$RC" = 0 ] || { cat "$W/run_err.txt" | head -20; fail "the driver failed (rc $RC)"; }
echo "RUN  the driver: $(tail -1 "$W/run.txt")"

# ---------------------------------------------------------------- part 2: the source rules
HDR="$SRC"
CODE="$W/code.txt"
sed -e 's://.*$::' "$HDR" > "$CODE"        # the code lines with no line comment
grep -nE 'getenv|std::getenv|STRATA_ONE_[A-Z_]+"|INK_[A-Z0-9_]+"|#ifdef|#if |#ifndef' "$CODE" | grep -v '^[0-9]*:#pragma' > "$W/sw.txt" || true
[ ! -s "$W/sw.txt" ] || { cat "$W/sw.txt"; fail "the header reads a switch or an environment variable, or has a compile switch"; }
echo "SRC  no getenv, no switch name, no #if in the header"
grep -nE 'std::sort|std::mt19937|sample_logits|verify_draft_logits|top_k|top_p|temperature|parse_gen_cmd|class +[A-Za-z]*(Sched|Pool|Arena)|struct +[A-Za-z]*(Sched|Pool|Arena)|VmmPool|cudaMalloc|std::thread|std::mutex' "$CODE" > "$W/bodies.txt" || true
[ ! -s "$W/bodies.txt" ] || { cat "$W/bodies.txt"; fail "the header holds the name of a core mechanism (sampler, parser, scheduler, pool, thread)"; }
echo "SRC  no sampler, no parser, no scheduler, no pool, no thread in the header"
grep -nE 'chain_head *=|chain_observe *=|chain_catch_up *=|kv_pos_bytes *=|kv_table *=' "$CODE" > "$W/opt.txt" || true
[ ! -s "$W/opt.txt" ] || { cat "$W/opt.txt"; fail "the header sets an optional port call that Inkling2 does not have"; }
echo "SRC  the optional calls that Inkling2 does not have are not set (the chain calls, the paged KV)"
grep -qE 'if \(c_\.experts\.ok\(\)\) fam_\.experts *= *&Wrap::t_experts;' "$CODE" || fail "the wrap does not guard fam_.experts with c_.experts.ok()"
# U-WRAP W8 (RULING-ID3-UNITS.md 3, 4.2 item 7): the hook forest_pick is removed from the wrap and the seam (the core default picks the first k_cap ready slots in slot order)
for F in "$SRC" "$(dirname "$SRC")/ink_one_seam.h"; do
    [ "$(grep -c forest_pick "$F")" = 0 ] || { grep -n forest_pick "$F"; fail "W8: $F still names forest_pick"; }
done
echo "SRC  W8: grep -c forest_pick gives 0 in ink_one_port.h and ink_one_seam.h"
# U-WRAP W2, W3 (4.2 items 2): the 2 fused calls are set, and only with Cfg::draft_ok
grep -qE 'fam_\.fused_step *= *&Wrap::t_fused;' "$CODE" && grep -qE 'fam_\.fused_forest *= *&Wrap::t_fused_forest;' "$CODE" || fail "the wrap does not set fused_step and fused_forest"
echo "SRC  the wrap sets fused_step and fused_forest"
# ID3 U-WORK: the wrap sets the optional call work, and the work call goes to core WorkTracker (one_admit.hpp), no copy here
grep -qE 'fam_\.work *= *&Wrap::t_work;' "$CODE" && grep -qE 'one_admit::work_tracker\(\)\.set\(slot, on != 0\)' "$CODE" || fail "U-WORK: the wrap does not set work, or does not call one_admit::work_tracker().set(slot, on != 0)"
echo "SRC  the wrap sets work and calls one_admit::work_tracker().set"
# the header alone: including it must change nothing at load time (no symbol, no static initializer)
cat > "$W/tu.cpp" <<'EOT'
#include "ink_one_port.h"
int dummy_tu_symbol_unused_for_the_test = 0;
EOT
g++ -std=c++17 -O0 -Wall -Wextra -Werror -Wno-unknown-pragmas -I"$(dirname "$SRC")" $INC -c "$W/tu.cpp" -o "$W/tu.o" 2> "$W/tu.txt" || { cat "$W/tu.txt"; fail "the header alone does not compile"; }
# the same object without the header (only its dependencies): the symbols and the sections must be the same
cat > "$W/tu0.cpp" <<'EOT'
#include "ink_backend.h"
#include "ink_batch.h"
#include "ink_manifest.h"
#include "ink_one_sizes.h"
#include "../one/core/one_admit.hpp"
#include "../one/core/one_family.hpp"
#include "../one/core/one_serve_keep.hpp"
#include "../one/core/one_serve_draft.hpp"
#include "../one/core/one_sample.hpp"
int dummy_tu_symbol_unused_for_the_test = 0;
EOT
g++ -std=c++17 -O0 -Wall -Wextra -Werror -Wno-unknown-pragmas -I"$(dirname "$SRC")" $INC -c "$W/tu0.cpp" -o "$W/tu0.o" 2> "$W/tu0.txt" || { cat "$W/tu0.txt"; fail "the dependencies alone do not compile"; }
nm -C "$W/tu.o" | sed -e 's/^[0-9a-f]* //' | sort > "$W/sym1.txt"
nm -C "$W/tu0.o" | sed -e 's/^[0-9a-f]* //' | sort > "$W/sym0.txt"
readelf -S "$W/tu.o" | grep -oE '\.[a-zA-Z_.]+' | sort -u > "$W/sec1.txt"
readelf -S "$W/tu0.o" | grep -oE '\.[a-zA-Z_.]+' | sort -u > "$W/sec0.txt"
cmp -s "$W/sym0.txt" "$W/sym1.txt" || { diff "$W/sym0.txt" "$W/sym1.txt" | head; fail "the header adds a symbol to an object that includes it"; }
cmp -s "$W/sec0.txt" "$W/sec1.txt" || { diff "$W/sec0.txt" "$W/sec1.txt" | head; fail "the header adds a section (a static initializer?) to an object that includes it"; }
echo "SRC  including the header adds no symbol and no section to an object (no static initializer, no data object: it changes no byte of a run that does not use it)"

# ---------------------------------------------------------------- part 3: the mutation proof (each mutation must make the driver fail)
MT="$W/mt"; mkdir -p "$MT/inkling2"
ln -s "$S/src/one" "$MT/one"                 # the header includes ../one/core/... : the scratch folder has the same shape
mutate() {   # $1 = name; $2 = the sed script
    local name=$1 script=$2
    mkdir -p "$MT/$name/inkling2"; ln -s "$S/src/one" "$MT/$name/one"
    sed -e "$script" "$SRC" > "$MT/$name/inkling2/ink_one_port.h"
    if cmp -s "$SRC" "$MT/$name/inkling2/ink_one_port.h"; then echo "FAIL I-WRAP: the mutation $name did not change the header"; touch "$W/mut_bad"; return; fi
    if g++ $FL -I"$MT/$name/inkling2" $INC "$W/drv.cpp" -o "$MT/$name/drv" > "$MT/$name/build.txt" 2>&1; then
        if "$MT/$name/drv" > "$MT/$name/run.txt" 2>&1; then echo "MUT  NOT caught: $name"; touch "$W/mut_bad"
        else echo "MUT  caught: $name: $(grep -m1 '^FAIL' "$MT/$name/run.txt" | cut -c1-110)"; fi
    else echo "MUT  caught: $name (the build fails)"; fi
}
if [ "${IWRAP_SKIP_MUTATION:-0}" != 1 ]; then
    JOBS=${IWRAP_JOBS:-2}
    bg() { while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 1; done; "$@" & }   # at most IWRAP_JOBS builds at one time
    bg mutate "rollback-off-by-one" 's/w\.pos0 + n_keep/w.pos0 + n_keep + 1/' > "$W/m1.txt"
    bg mutate "no-snapshot" 's/c_\.be->snapshot_slot(x\.slot);/(void) x;/' > "$W/m2.txt"
    bg mutate "h1-row-index" 's/h1_get(k, &t, &fin)/h1_get(k + 1, \&t, \&fin)/' > "$W/m3.txt"
    bg mutate "image-index" 's/r\.embed_row1 - 1 : -1/r.embed_row1 : -1/' > "$W/m4.txt"
    bg mutate "want-flag" 's/r\.want_logits != STRATA_FAM_WANT_NONE/r.want_logits == STRATA_FAM_WANT_LOGITS/' > "$W/m5.txt"
    bg mutate "rollback-when-all-kept" 's/if (n_keep < w\.n) c_/if (n_keep <= w.n) c_/' > "$W/m6.txt"
    bg mutate "reset-keeps-window" 's/w->win_\[static_cast<size_t>(slot)\] = Win();$/(void) w;/' > "$W/m7.txt"
    bg mutate "accepts-never-refuses" 's/, 1, nullptr) > 0) {/, 1, nullptr) < 0) {/' > "$W/m8.txt"
    bg mutate "width-padded" 's/c_\.model->m\.c\.vocab_unpadded : 0/c_.model->m.c.vocab_padded : 0/' > "$W/m9.txt"
    bg mutate "forest-not-refused" 's/fr > static_cast<double>(std::max(W(f)->max_verify_slots(), W(f)->c_.forest_slots))/fr > static_cast<double>(std::max(W(f)->max_verify_slots(), W(f)->c_.forest_slots) + 99)/' > "$W/m10.txt"
    bg mutate "bind-always-dpsser" 's/if (be->msf_active()) be->df2_bind_slot(slot); else be->dpsser_bind(slot);/be->dpsser_bind(slot);/' > "$W/m11.txt"
    bg mutate "bind-removed" 's/else be->dpsser_bind(slot);/else (void) slot;/' > "$W/m12.txt"
    bg mutate "ready-without-position" 's/df2_slot_ready(slot, static_cast<int>(pos))/df2_slot_ready(slot, 0)/' > "$W/m13.txt"
    bg mutate "ready-ignores-lever" 's/return !be->msf_active() || be->df2_slot_ready/return be->df2_slot_ready/' > "$W/m14.txt"
    bg mutate "resident-always" 's/return be->msf_is_resident(slot);/return true;/' > "$W/m17.txt"
    bg mutate "read-end-removed" 's/be->df2_read_end(slot, end);/(void) end;/' > "$W/m18.txt"
    bg mutate "draft-ok-not-read-taps" 's/b->want_taps != 0 \&\& (!c_.draft_ok || c_.draft_ok())/b->want_taps != 0/' > "$W/m19.txt"
    bg mutate "draft-ok-not-read-step" 's/if (!c_.draft_ok()) return 0;   \/\/ the core runs/(void) 0;   \/\/ the core runs/' > "$W/m20.txt"
    bg mutate "fused-window-not-set" 's/win_\[static_cast<size_t>(slot)\] = w; }   \/\/ FUSED-WIN/(void) w; }/' > "$W/m21.txt"
    bg mutate "fused-max-emit-ignores-depth" 's/std::min(cap, budget->max_depth + 1)/cap/' > "$W/m22.txt"
    bg mutate "forest-draft-ok-not-read" 's/if (n < 2 || n > 4 || !c_.draft_ok()) return 0;/if (n < 2 || n > 4) return 0;/' > "$W/m23.txt"
    bg mutate "forest-out-by-position" 's/if (rows\[i\].slot == out\[j\].slot) { r = i; break; }/if (i == j) { r = i; break; }/' > "$W/m24.txt"
    bg mutate "forest-window-not-set" 's/win_\[static_cast<size_t>(rows\[r\].slot)\] = Win{rows\[r\].anchor_pos, out\[j\].n_emit};   \/\/ FOREST-WIN/(void) r;/' > "$W/m25.txt"
    bg mutate "forest-accepts-ignores-slots" 's/std::max(W(f)->max_verify_slots(), W(f)->c_.forest_slots)/W(f)->max_verify_slots()/' > "$W/m26.txt"
    bg mutate "forest-set-without-count" 's/c_.draft_ok \&\& c_.forest_slots >= 2/c_.draft_ok/' > "$W/m27.txt"
    bg mutate "window-of-slot-0" 's/win_\[static_cast<size_t>(x\.slot)\] = w;/win_[0] = w;/' > "$W/m15.txt"
    bg mutate "no-verify-cap" 's/>= max_verify_slots()) return fail/>= 99) return fail/' > "$W/m16.txt"
    bg mutate "work-on-inverted" 's/work_tracker()\.set(slot, on != 0);/work_tracker().set(slot, on == 0);/' > "$W/m28.txt"
    bg mutate "work-probe-not-set" 's/c_\.be->set_queue_probe(\[this\]() { return depth_; });/(void) 0;/' > "$W/m29.txt"
    bg mutate "work-depth-always-0" 's/depth_ = depth < 0 ? 0 : depth;/depth_ = 0; (void) depth;/' > "$W/m30.txt"
    bg mutate "work-probe-not-cleared" 's/c_\.be->set_queue_probe(nullptr);/(void) 0;/' > "$W/m31.txt"
    bg mutate "work-not-set" 's/fam_\.work = &Wrap::t_work;/(void) 0;/' > "$W/m32.txt"
    wait
    cat "$W"/m[1-9].txt "$W"/m1[0-9].txt "$W"/m2[0-9].txt "$W"/m3[0-9].txt
    [ ! -f "$W/mut_bad" ] || fail "a mutation was not caught"
fi

# ---------------------------------------------------------------- part 4: the one main with the wrap as its family, on the real data files of Inkling2 (E34-FIX R1, F1, item 6)
M4="$W/m4"; mkdir -p "$M4"
cat > "$M4/wrapfam.cpp" <<'EOT'
#include "ink_one_port.h"
#include "strata/core/vmm.hpp"
#include "core/one_admit.hpp"
#include <cstdlib>

void strata::artifact::StrataFileReader::close() {}
namespace strata::core {   // a host build has no card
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

struct NoBackend : ink2::InkBackend {   // the wrap is built and asked; no call of the backend runs in --check
    const char* backend_name() const noexcept override { return "stub"; }
    std::string device_info() const override { return "stub"; }
    ink2::BackendStats stats() const override { return ink2::BackendStats(); }
    bool init(const ink2::InkModelFile&, const ink2::BackendOpts&, std::string&) override { return true; }
    bool alloc_slot(int, int, ink2::KvDtype, std::string&) override { return true; }
    void free_slot(int) override {}
    void reset_slot(int) override {}
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}
    bool save_prompt_checkpoint(int, int) override { return false; }
    bool restore_prompt_checkpoint(int, int) override { return false; }
    bool can_park() const override { return false; }
    std::string conversation_identity() const override { return ""; }
    std::unique_ptr<ParkedState> park_slot(int, int) override { return nullptr; }
    std::unique_ptr<ParkedState> parked_from_bytes(const uint8_t*, size_t) override { return nullptr; }
    bool unpark_slot(int, int, ParkedState&) override { return false; }
    bool forward_batch(const ink2::StepBatch&, float*, ink2::TapCapture*, std::string&) override { return false; }
    void h1_set(bool) override {}
    bool h1_get(int, int32_t*, bool*) const override { return false; }
    void unload_model() override {}
    bool selfcheck(std::string&) override { return true; }
};

strata_family* strata_one_family(void) {
    static NoBackend be;
    static ink2::InkModelFile mf;
    mf.m.c.vocab_unpadded = 200058;
    mf.m.c.vocab_padded = 201024;
    ink_one_port::Cfg c;
    c.be = &be; c.model = &mf; c.opts.parallel = 2; c.opts.max_ctx = 4096;
    static ink_one_port::Wrap* w = new ink_one_port::Wrap(c);
    return w->family();
}
int strata_one_open_reader(const std::vector<std::string>&, strata_reader* out, std::string*) { std::memset(out, 0, sizeof(*out)); out->container = "ink"; out->close = [](strata_reader*) {}; return 0; }
bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string*) {
    const int64_t MiB = 1048576;
    in->v_clean_b = 15000 * MiB; in->free_b = 15000 * MiB; *pool_room_b = 4 * MiB;
    return true;
}
EOT
g++ $FL -I"$(dirname "$SRC")" $INC -I"$S/src/one" "$S/src/one/one_main.cpp" "$M4/wrapfam.cpp" -o "$M4/main_wrap" 2> "$M4/build.txt" || { head -30 "$M4/build.txt"; fail "the build of one_main.cpp with the wrap as its family"; }
mk4() {   # $1 = folder; the REAL facts and pair file of Inkling2 plus the rows that the loader and the main of Inkling2 (unit I-LOOP) add: eos and eot (the real pair file holds the row pair.serve.seed since U12; no append)
    mkdir -p "$1"
    printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$1/profile.txt"
    printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$1/pc.txt"
    cp "$S/data/one/gen/ink.model-facts.txt" "$1/facts.txt"; printf 'eos_token_id 11\neot_token_id 12\n' >> "$1/facts.txt"
    cp "$S/data/one/pair-msi-stealth16-a1vig-ink.txt" "$1/pair.txt"
}
run4() {   # $1 = folder. Sets RC, OUT, ERR.
    RC=0
    env -i STRATA_ONE_PROFILE="$1/profile.txt" STRATA_ONE_PC="$1/pc.txt" STRATA_ONE_PAIR="$1/pair.txt" "$M4/main_wrap" --model x --model-facts "$1/facts.txt" --max-slots 2 --max-context 4096 --check > "$1/out.txt" 2> "$1/err.txt" < /dev/null || RC=$?
    OUT=$(cat "$1/out.txt"); ERR=$(cat "$1/err.txt")
}
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }
mk4 "$M4/a"; run4 "$M4/a"
[ "$RC" = 0 ] || fail "part 4: the real Inkling2 data with the wrap: --check exit $RC: $OUT $ERR"
has "$OUT" '"vocab":"200058"' || fail "part 4 (R1): the width of the logits row is not vocab_unpadded 200058 (the padded m.vocab is 201024): $OUT"
has "$OUT" "strata-one --check: ok" || fail "part 4: no ok line: $OUT"
echo "RUN  part 4: one_main with the wrap on the real Inkling2 data: --check ok, the logits row is 200058 wide (m.vocab 201024)"
# the 9 serve rows are REQUIRED (F1): each one removed gives exit 2 and its name; the first missing row is named
for r in pair.serve.top_k_cap pair.serve.finite_stride pair.serve.loop_min_len pair.serve.loop_max_period pair.serve.loop_short_period pair.serve.loop_short_reps pair.serve.loop_long_reps pair.serve.top_k_default pair.serve.last_n_default; do
    mk4 "$M4/r_$r"; grep -v "^$r " "$M4/r_$r/pair.txt" > "$M4/r_$r/p.tmp"; mv "$M4/r_$r/p.tmp" "$M4/r_$r/pair.txt"
    run4 "$M4/r_$r"
    if [ "$RC" != 2 ] || ! has "$ERR" "the row $r is missing"; then fail "part 4 (F1): the Inkling2 pair file without $r: exit $RC must be 2 and name the row: $OUT $ERR"; fi
done
mk4 "$M4/none"; grep -v '^pair\.serve\.\(top_k_cap\|finite_stride\|loop_\|top_k_default\|last_n_default\)' "$M4/none/pair.txt" > "$M4/none/p.tmp"; mv "$M4/none/p.tmp" "$M4/none/pair.txt"
run4 "$M4/none"
if [ "$RC" != 2 ] || ! has "$ERR" "the row pair.serve.top_k_cap is missing"; then fail "part 4 (F1): no serve row: exit $RC must be 2 and name pair.serve.top_k_cap: $ERR"; fi
echo "RUN  part 4: the 9 serve rows of the Inkling2 pair file are required (10 cases, exit 2 and the row name)"
# item 6: pair.draft.forest 2 with the wrap: exit 2 with the row name at the START (not a stop at the first forest round)
mk4 "$M4/f2"; printf 'pair.draft.forest 2\n' >> "$M4/f2/pair.txt"
run4 "$M4/f2"
if [ "$RC" != 2 ] || ! has "$ERR" "pair.draft.forest" || has "$OUT" "STATE"; then fail "part 4 (item 6): pair.draft.forest 2 with the wrap: exit $RC must be 2 and name the row, no STATE line: $OUT $ERR"; fi
mk4 "$M4/f1"; printf 'pair.draft.forest 1\n' >> "$M4/f1/pair.txt"
run4 "$M4/f1"
[ "$RC" = 0 ] || fail "part 4 (item 6): pair.draft.forest 1 must pass: exit $RC: $ERR"
echo "RUN  part 4: pair.draft.forest 2 with the wrap = exit 2 and the row name; forest 1 passes"

echo "PASS I-WRAP"
