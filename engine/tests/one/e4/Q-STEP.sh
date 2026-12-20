#!/bin/bash
# Q-STEP.sh - E4 unit Q-STEP: host test of engine/src/qwen4/qwen4_family_step.hpp (CardOps, the ONE class that fills FamilyOps) and the syntax check of qwen4_family_step.cu (CardDev and the 3 build symbols). ASD-STE100.
# Rulings: desk/qwen4/plan/rulings/ESC-Q-MEM.md section 5, ESC-Q-EXP.md section 4.4 and ESC-PORT-HOLES.md sections 2.1, 2.2, 2.4 (the design is fixed there). Form of tests/one/e4/Q-MEM.sh and Q-EXP.sh (g++ only: no card, no model, no box, no nvcc).
# The test has the real SessionMem, the real Family (qwen4_family.hpp), the real HeadState, ExpertSet and ExpertRunner. It has recording stubs for what only the card can do: StepDevice (the trunk pass and the card state),
# the card calls of KvCard (the 5 members that qwen4_family_mem.cu defines), the MtpEngine and the MoeBackend. A recording stub proves the call and its order.
# Cases:
#   A (open)    the order of open: weights, expert set, expert runner, trunk, head state; ExpCfg from the rows; the expert rows through the port call; each refusal (no port, no file, max_slots 0).
#   B (kv)      bind_kv gives KvCard::open the port fields (kv_base, max_slots, max_ctx), the align and block bytes of the core table, snap_b of the device; a refusal text is kept.
#   C (bytes)   idx_state_bytes and head_state_bytes are the Q-MEM functions; image_used validates the header and MemImages restores the compact payload.
#   D (slot)    slot_open refuses with no expert_base, with no KV range and with no table; it clears the device state and resets the head state; slot_reset clears the card and the head state.
#   E (step)    step: the page table of each slot (KvCard::sync_slot with the blocks of the core table) BEFORE the trunk pass; the plan (slots, rows, verify); the head note; the out rows; each refusal.
#   F (commit)  commit: the device commit, then HeadState::rewind(slot, note_p0 + n_keep). The PLE tokens of a verify window.
#   G (chain)   chain_head, chain_observe, chain_catch_up: the page table of the slot first, the capacity of the core table, then HeadState.
#   H (build)   card_family_bind: experts is the port call of Q-EXP (exp_install); the STATE key experts is 1; the 3 build symbols exist once each in the object of the .cu.
#   I (rows)    step_rows_read through the REAL resolver on a TEST COPY of the Qwen4 pair file (the 4 rows pair.lane.rb_gu, pair.lane.rb_dn, pair.route.max_stage, pair.picks_file are written into the copy, not into the data files).
#   J (source)  the header and the .cu hold no copy of a core mechanism and none of the old Qwen4 bodies that Q-REMOVE deletes.
#   K (syntax)  g++ -fsyntax-only of the .cu with the stub of the card header (the command of tests/one/b3b4cuda/run_syntax.sh:13) plus an overlay for the 4 calls that the stub lacks.
#   M (mutations) changes of a copy of the header; each must make a named case fail: the page table after the pass (E); no exp_install (H); no ready check (D); no head rewind (F); no page table in chain_head (G); a NULL kv_base (B).
# It prints PASS Q-STEP and exits 0, or it prints the failed check and exits 1. Run from any folder in WSL or Linux.
# ONE_QSTEP_SRC (default src/qwen4/qwen4_family_step.hpp): the header under test; a path that does not exist gives the failing-first run. ONE_QSTEP_CU: the same for the .cu.
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
SRC=${ONE_QSTEP_SRC:-$S/src/qwen4/qwen4_family_step.hpp}
CU=${ONE_QSTEP_CU:-$S/src/qwen4/qwen4_family_step.cu}
O=${TMPDIR:-/tmp}/q_step_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
F="-std=c++17 -Wall -Wextra -Werror -pthread"
INC="-I $S/src/one -I $S/src -I $S/src/qwen4 -I $S/include"
fail() { echo "FAIL Q-STEP: $*"; exit 1; }

[ -f "$SRC" ] || fail "$SRC does not exist"
[ -f "$CU" ] || fail "$CU does not exist"
GENFACTS=$S/src/qwen4/gen/qwen4.model-facts.txt
[ -f "$GENFACTS" ] || fail "$GENFACTS does not exist"
PAIR=$S/data/one/pair-msi-stealth16-a1vig-q4.txt
PROFILE=$S/data/one/one-profile.txt
[ -f "$PAIR" ] && [ -f "$PROFILE" ] || fail "the Qwen4 pair file or the profile does not exist"

# the facts of the test: the real Qwen4 facts file + the rows m.reserve.m_forest_cap and m.indexer.block (the test sets its own values; the form of Q-FAM.sh and Q-MEM.sh)
grep -v -E "^(reserve\.m_forest_cap|indexer\.block) " "$GENFACTS" > "$O/facts.txt" || true
printf 'reserve.m_forest_cap 8\nindexer.block 4\n' >> "$O/facts.txt"

# ---- the unit test: cases A to H ------------------------------------------------------------------------------------------------------------------------------------
cat > "$O/steptest.cpp" <<'CPP'
#include QSTEP_HDR
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>
using namespace qwen4;
static int bad = 0;
static const char* CASE = "?";
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL Q-STEP %s: %s (line %d)\n", CASE, msg, __LINE__); ++bad; } } while (0)
static bool has(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }

// ---- the log: ONE list of the calls in the order that they were made (a recording stub proves the call and its order) ---------------------------------------------------------
static std::vector<std::string> g_log;
static void LOG(const std::string& s) { g_log.push_back(s); }
static std::string log_text() { std::string t; for (const std::string& s : g_log) t += s + ";"; return t; }
static std::string lg(int i) { return i >= 0 && i < (int) g_log.size() ? g_log[(size_t) i] : std::string(); }
static int pos_of(const char* what) { for (size_t i = 0; i < g_log.size(); ++i) if (g_log[i].compare(0, std::strlen(what), what) == 0) return (int) i; return -1; }
static int count_of(const char* what) { int n = 0; for (const std::string& s : g_log) if (s.compare(0, std::strlen(what), what) == 0) ++n; return n; }
static std::string join(const std::vector<int>& v) { std::string s; for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]); return s; }

// ---- the 5 members of KvCard that qwen4_family_mem.cu defines (the card calls): the test defines them as recording stubs. The refusal text for kv_base NULL is the text of qwen4_family_mem.cu:45-46.
namespace qwen4 {
static KvCardCfg g_kvcfg;
static std::vector<QsaLayerState> g_kv_state(3);
bool KvCard::open(const KvCardCfg& c, std::string* why) {
    LOG("kv.open");
    g_kvcfg = c;
    if (c.kv_base == nullptr) { if (why != nullptr) *why = "the core gave no KV range (strata_family.kv_base is NULL): the row pair.kv.range_mib is missing or the card has no virtual memory"; return false; }
    open_ = true;
    return true;
}
void KvCard::close() { if (open_) LOG("kv.close"); open_ = false; }
bool KvCard::sync_slot(int slot, const std::vector<int>& blocks, std::string*) { LOG("kv.sync " + std::to_string(slot) + " [" + join(blocks) + "]"); return open_; }
void KvCard::reset_slot(int slot) { LOG("kv.reset " + std::to_string(slot)); }
const std::vector<QsaLayerState>& KvCard::slot_state(int) const { return g_kv_state; }
static int g_kv_saves = 0, g_kv_restores = 0;
static bool g_kv_save_fail = false, g_kv_restore_fail = false;
bool KvCard::save_slot(int slot, int64_t pos, uint8_t* dst, size_t cap, size_t* n, std::string* why) const {
    if (!open_ || g_kv_save_fail || dst == nullptr || n == nullptr || cap < 16) { if (why) *why = "kv.save failed"; return false; }
    LOG("kv.save " + std::to_string(slot) + " " + std::to_string((long long) pos));
    ++g_kv_saves;
    std::memset(dst, 0x30 + slot, 16);
    *n = 16;
    return true;
}
bool KvCard::restore_slot(int slot, int64_t pos, const uint8_t* src, size_t n, std::string* why) {
    if (!open_ || g_kv_restore_fail || src == nullptr || n != 16) { if (why) *why = "kv.restore failed"; return false; }
    LOG("kv.restore " + std::to_string(slot) + " " + std::to_string((long long) pos));
    ++g_kv_restores;
    synced_ok_.assign(synced_ok_.size(), 0);
    return true;
}
}

// ---- the MTP engine of the head state (the form of Rec in tests/one/e4/Q-MEM.sh) -------------------------------------------------------------------------------------------
struct FakeEngine : MtpEngine {
    bool store_taps(int slot, const float*, int n, std::string*) override { LOG("eng.store " + std::to_string(slot) + " " + std::to_string(n)); return true; }
    bool keep_prev_tap(int slot, int row, std::string*) override { LOG("eng.keep " + std::to_string(slot) + " " + std::to_string(row)); return true; }
    bool run_batch(const std::vector<MtpSeg>& segs, std::vector<int32_t>* next_tok, std::string*) override {
        std::string t = "eng.run";
        next_tok->clear();
        for (const MtpSeg& s : segs) { t += " s" + std::to_string(s.slot) + "x" + std::to_string(s.rows.size()); next_tok->push_back((int32_t) (1000 + s.rows.back().pos)); }
        LOG(t);
        return true;
    }
};

// ---- the backend of the experts (the form of FakeBack in tests/one/e4/Q-EXP.sh): the test needs the calls that init and the port functions make ------------------------------------------------------------
struct FakeBack : MoeBackend {
    bool fetch_routes(const int32_t* ids, int n, std::vector<int32_t>* out, std::string*) override {
        if (!ids) return false;
        out->assign(ids, ids + n);
        return true;
    }
    bool alloc_dev(int64_t, uint64_t*, std::string*) override { return false; }
    bool put_dev(uint64_t, const void*, int64_t, std::string*) override { LOG("be.put"); return true; }
    bool alloc_stage(int slots, int64_t slot_bytes, uint64_t* base, std::string*) override { LOG("be.alloc_stage " + std::to_string(slots) + " " + std::to_string((long long) slot_bytes)); *base = 9000000; return true; }
    bool stage_put(uint64_t, const void*, int64_t, std::string*) override { return true; }
    bool run_dev(int, const std::vector<DevGroup>&, const float*, int, float*, std::string*) override { return true; }
    bool run_lane(const LaneBatch&, const float*, int, float*, std::string*) override { LOG("be.lane"); return true; }
    bool sync(std::string*) override { LOG("be.sync"); return true; }
};

// ---- the 41 layers: ExpertW with small sizes (the dims give 41 layers and 256 experts) -----------------------------------------------------------------------------------------------
struct Layers {
    std::vector<uint8_t> g, u, d;
    std::vector<ExpertW> w;
    std::vector<const ExpertW*> ptr;
    explicit Layers(int n_layers, int E) : g((size_t) E * 16, 1), u((size_t) E * 16, 2), d((size_t) E * 16, 3), w((size_t) n_layers) {
        for (ExpertW& x : w) { x.gate = g.data(); x.up = u.data(); x.down = d.data(); x.gate_b = 16; x.up_b = 16; x.down_b = 16; x.gu_type = 18; x.d_type = 22; x.n_routed = E; ptr.push_back(&x); }
    }
};

// ---- the card side that is not a Q-MEM or Q-EXP part: a recording StepDevice -----------------------------------------------------------------------------------------------------------
struct FakeDev : StepDevice {
    Layers lay;
    FakeBack be;
    FakeEngine eng;
    bool weights_ok = true, trunk_ok = true, give_tok = false, pass_ok = true, with_drafter = true;
    int ms_seen = 0;
    BatchPlan plan;
    std::vector<int32_t> tok_seen, prev_seen;
    std::vector<int> want_seen;
    bool taps_seen = false;
    int64_t V = 0;
    float tapmark = 0.0f;
    FakeDev() : lay(41, 256) {}
    // the arithmetic of qsa_idx_snap_bytes (qwen4_trunk.cuh:367, the device half): (idx_block - 1) * idx_dim * 4 + idx_dim * 4 + 4 = 2052 for the pilot file
    int64_t snap_bytes(const strata::kernels::QsaShapes& s) const override { return (s.idx_block - 1) * s.idx_dim * 4 + s.idx_dim * 4 + 4; }
    int lane_fmt_of_type(int t) const override { return 1000 + t; }
    bool open_weights(const TrunkDims& d, const strata::kernels::QsaShapes& s, int max_slots, std::string* why) override {
        LOG("dev.open_weights ms=" + std::to_string(max_slots) + " page=" + std::to_string(s.page_size));
        ms_seen = max_slots; V = d.vocab;
        if (!weights_ok) { *why = "the fake weights are refused"; return false; }
        return true;
    }
    std::vector<const ExpertW*> expert_layers() const override { return lay.ptr; }
    std::vector<std::string> files;   // (unit U4) empty: no core store
    std::vector<std::string> model_files() const override { return files; }
    MoeBackend* moe_backend() override { return &be; }
    bool lane_start(std::string*) override { LOG("dev.lane_start"); return true; }
    MoeRunner* runner = nullptr;
    bool open_trunk(MoeRunner& moe, const KvCard&, std::string* why) override {
        runner = &moe;
        LOG("dev.open_trunk");
        if (!trunk_ok) { *why = "the fake trunk is refused"; return false; }
        return true;
    }
    MtpEngine* mtp_engine() override { return with_drafter ? &eng : nullptr; }
    void close() override { LOG("dev.close"); }
    bool slot_clear(int slot, std::string*) override { LOG("dev.clear " + std::to_string(slot)); return true; }
    bool trunk_pass(const BatchPlan& p, const std::vector<int32_t>& row_tok, const std::vector<int32_t>& ple_prev, const std::vector<int>& row_want, bool want_taps, StepResult* res, std::string* why) override {
        LOG("dev.pass");
        if (!pass_ok) { *why = "the fake pass fails"; return false; }
        plan = p; tok_seen = row_tok; prev_seen = ple_prev; want_seen = row_want; taps_seen = want_taps;
        int k = 0;
        for (int w : row_want) k += w != 0 ? 1 : 0;
        res->logits.assign((size_t) k * (size_t) V, 0.5f);
        res->tok.clear(); res->finite.clear();
        if (give_tok) { res->tok.assign((size_t) k, 7); res->finite.assign((size_t) k, 1); }
        res->taps = want_taps ? &tapmark : nullptr;
        return true;
    }
    bool replay_stage(const BatchPlan& p, const std::vector<int32_t>& row_tok, const std::vector<int32_t>& ple_prev, const std::vector<int>& row_want, bool want_taps, StepResult* res, std::string*) override {
        LOG("dev.replay");
        plan = p; tok_seen = row_tok; prev_seen = ple_prev; want_seen = row_want; taps_seen = want_taps;
        int k = 0;
        for (int w : row_want) k += w != 0 ? 1 : 0;
        res->logits.assign((size_t) k * (size_t) V, 0.5f);
        res->tok.clear(); res->finite.clear();
        if (give_tok) { res->tok.assign((size_t) k, -1); res->finite.assign((size_t) k, 0); }
        res->taps = want_taps ? &tapmark : nullptr;
        return true;
    }
    bool commit_slot(int slot, int n_keep, std::string*) override { LOG("dev.commit " + std::to_string(slot) + " " + std::to_string(n_keep)); return true; }
    std::vector<uint8_t> dev_state_saved;
    bool fail_dev_save = false, fail_dev_restore = false;
    bool slot_save(int slot, void* dst, size_t cap, size_t* used, std::string* why) override {
        if (fail_dev_save || dst == nullptr || cap < 24) { if (why) *why = "dev.save failed"; return false; }
        LOG("dev.save " + std::to_string(slot));
        std::memset(dst, (uint8_t) (0xA0 + slot), 24);
        dev_state_saved.assign(24, (uint8_t) (0xA0 + slot));
        *used = 24;
        return true;
    }
    bool slot_restore(int slot, const void* src, size_t n, std::string* why) override {
        if (fail_dev_restore || src == nullptr || n != 24) { if (why) *why = "dev.restore failed"; return false; }
        LOG("dev.restore " + std::to_string(slot));
        dev_state_saved.assign(static_cast<const uint8_t*>(src), static_cast<const uint8_t*>(src) + n);
        return true;
    }
};

// ---- the facts as the family wants them (the form of load() in tests/one/e4/Q-FAM.sh) --------------------------------------------------------------------------------------------------
static strata_one_facts load_facts() {
    strata_one_facts f; std::memset(&f, 0, sizeof f);
    if (strata_one_load_kv(&f, FACTS_FILE, "m.") < 0) std::printf("FAIL Q-STEP A: facts do not load\n");
    return f;
}
static StepRows rows_ok() {
    StepRows r;
    r.lane_txt = "1,3000,0.01,0.05,10000,0.001,0"; r.has_lane = true;   // the rates of qwen4_trunk_hooks_test.cpp case 6 (the CPU lane is the best route of a cold body)
    r.stage_txt = "0.05"; r.has_stage = true;
    r.max_stage = 0; r.rb_gu = 64; r.rb_dn = 32;
    return r;
}

// ---- the rig: the real Family on a CardOps on the recording device, the real block table ----------------------------------------------------------------------------------------------
struct Rig {
    FakeDev dev;
    CardOps ops;
    std::FILE* lg;
    Family fam;
    strata::one::SessionMem mem;
    strata_one_facts facts;
    std::string why;
    char w[256];
    explicit Rig(StepRows rows = rows_ok())
        : dev(), ops(&dev, [rows](StepRows* r, std::string*) { *r = rows; return true; }), lg(std::tmpfile()), fam(&ops, lg), facts(load_facts()) { w[0] = '\0'; }
    ~Rig() { std::fclose(lg); strata_one_facts_free(&facts); }
    strata_family* port() { return fam.port(); }
    // the order of one_main.cpp: the limits, accepts, spec, (open), the block table, the slot
    void limits(int max_slots, int64_t max_ctx) { port()->max_slots = max_slots; port()->max_ctx = max_ctx; }
    bool accept() { return port()->accepts(port(), &facts, w, sizeof w) == 0; }
    int spec() { int n = 0; return port()->spec(port(), &n) != nullptr ? n : 0; }
    int open() { strata_reader rd; std::memset(&rd, 0, sizeof rd); return port()->open(port(), &rd, w, sizeof w); }
    // the block table: 2 slots, a block of 256 positions (pos_b = kv_pos_b of the pilot file: 22528), the slots 0 and 1 hold one block each
    bool table(int64_t room_blocks = 64, bool fixed = false) {
        strata::one::SessionMem::Cfg c;
        c.align = 256; c.pos_b[0] = 22528; c.max_slots = 2; c.fmt = 0; c.dev_fmt = 0;
        c.experts_fixed = fixed;
        c.room_b = room_blocks * 256 * 22528;
        std::string e;
        if (!mem.init(c, &e)) { std::printf("FAIL Q-STEP: mem.init: %s\n", e.c_str()); return false; }
        for (int s = 0; s < 2; ++s) { if (!mem.open_slot(s, 1024, &e) || !mem.ensure(s, 256, &e)) { std::printf("FAIL Q-STEP: mem slot: %s\n", e.c_str()); return false; } }
        return true;
    }
    void core_fields(void* kv_base, void* expert_base) { port()->kv_table = &mem; port()->kv_base = kv_base; port()->expert_base = expert_base; }
    // everything up to a slot that can step
    bool up() {
        limits(2, 1024);
        card_family_bind(fam, ops);
        if (!accept() || spec() < 1 || open() != 0 || !table()) return false;
        core_fields((void*) 0x1000, (void*) 0x2000);
        return port()->slot_open(port(), 0) == 0 && port()->slot_open(port(), 1) == 0;
    }
};
static strata_fam_row row(int slot, long long pos, int tok, int want, int verify = 0) {
    strata_fam_row r; std::memset(&r, 0, sizeof r); r.slot = slot; r.pos = pos; r.tok = tok; r.want_logits = want; r.verify = verify; return r;
}
static strata_fam_batch batch(const std::vector<strata_fam_row>& v, int taps = 0) {
    strata_fam_batch b; std::memset(&b, 0, sizeof b); b.n = (int) v.size(); b.rows = v.data(); b.n_pass = 1; b.want_taps = taps; return b;
}

// ---- case A: open ---------------------------------------------------------------------------------------------------------------------------------------------------------------
static void case_a() {
    CASE = "A";
    unsetenv("STRATA_ONE_STORE");
    {
        StepRows probe = rows_ok(); probe.max_stage = 1;
        Rig r(probe); g_log.clear();
        r.limits(2, 1024);
        card_family_bind(r.fam, r.ops);
        CHECK(r.accept() && r.spec() >= 4, "accepts and spec");
        g_log.clear();
        CHECK(r.open() == 0, (std::string("open: ") + r.w).c_str());
        const int pw = pos_of("dev.open_weights"), pt = pos_of("dev.open_trunk");
        CHECK(pw == 0 && pt > pw, "dev.open_weights first, then dev.open_trunk");
        CHECK(pos_of("dev.lane_start") > pw && pos_of("dev.lane_start") < pt, "valid pair rates: the CPU lane starts after the weights and before the trunk");
        CHECK(has(lg(0), "ms=2") && has(lg(0), "page=4"), "open_weights gets max_slots 2 and the QSA shapes with page_size = idx_block 4");
        CHECK(r.dev.ms_seen == 2, "max_slots of the port");
        const ExpCfg& c = r.ops.exp_cfg();
        CHECK(c.n_layers == 41 && c.n_routed == 256 && c.n_used == 8 && c.hidden == 2048 && c.ff == 512, "ExpCfg from the dims: 41 layers (40 trunk + the MTP block), 256 experts, 8 picks, hidden 2048, ff 512");
        CHECK(c.rb_gu == 64 && c.rb_dn == 32 && c.rates_ok, "ExpCfg from the rows: rb_gu 64, rb_dn 32, the pair rates are valid");
        CHECK(c.fmt_of_type && c.fmt_of_type(18) == 1018, "ExpCfg::fmt_of_type is the lane format call of the device");
        int n = 0;
        const strata_fam_expert_row* er = r.port()->experts != nullptr ? r.port()->experts(r.port(), &n, new strata_fam_expert_copy()) : nullptr;
        CHECK(er != nullptr && n == 41 * 256, "the port call experts gives the 41 x 256 layout rows (ESC-Q-EXP OPEN-1)");
        CHECK(r.ops.head() != nullptr, "the head state exists (m.drafter.layers is 1)");
        CHECK(r.ops.expert_set().layout().uniform, "no picks file row: the pack order is uniform");
        g_log.clear();
        r.port()->close(r.port());
        CHECK(pos_of("dev.close") >= 0, "close calls dev.close");
        CHECK(r.ops.head() == nullptr, "close drops the head state");
    }
    {   // rates absent: open still passes (all experts on the card is a way of the ruling); the rates are not valid
        StepRows none; none.max_stage = 1; Rig r(none);
        r.limits(2, 1024); card_family_bind(r.fam, r.ops);
        g_log.clear();
        CHECK(r.accept() && r.spec() > 0 && r.open() == 0 && !r.ops.exp_cfg().rates_ok, "no lane row: open passes, rates_ok false");
        CHECK(pos_of("dev.lane_start") >= 0, "no valid pair rates: the CPU lane is started (unit U4: the processor computes the cold experts, rule R9)");
        CHECK(r.ops.file_store().get() == nullptr, "a device with no model files: no core store");
    }
    StepRows no_rates = rows_ok(); no_rates.has_lane = false;
    for (StepRows rows : {no_rates, rows_ok()}) {
        Rig r(rows);
        r.limits(2, 1024); card_family_bind(r.fam, r.ops);
        g_log.clear();
        CHECK(r.accept() && r.spec() > 0 && r.open() == 0 && r.table(), "MN-11 open before first_fill");
        CHECK(pos_of("dev.lane_start") < 0, "MN-11 no calibration: defer lane decision until pool capacity is known");
        r.core_fields((void*) 0x1000, (void*) 0x2000);
        CHECK(r.port()->slot_open(r.port(), 0) == 0 && r.port()->slot_open(r.port(), 1) == 0, "MN-11 cold slots");
        CHECK(count_of("dev.lane_start") == 1, "MN-11 uncertain capacity starts the lane once");
        if (!rows.has_lane && r.dev.runner) {
            strata_one_state_reset();
            int32_t ids[8] = {};
            CHECK(r.dev.runner->run(40, 1, nullptr, ids, nullptr, nullptr, &r.why) && pos_of("be.lane") > pos_of("dev.lane_start"),
                  "MN-11 cold MTP pick uses the started lane");
            strata_one_state_emit(stdout);
            const char* route = strata_one_state_get("tier", "route");
            CHECK(route && std::strcmp(route, "cpu_only") == 0, "MN-11 missing rates STATE tier.route=cpu_only");
        }
        r.port()->close(r.port());
    }
    {   // Reuse the same port and table as on model swaps. One missing MTP address defeats the guarantee.
        Rig r(no_rates);
        r.limits(2, 1024); card_family_bind(r.fam, r.ops);
        for (int pass : {0, 1, 2, 0}) {
            const bool fixed = pass != 1, missing_mtp = pass == 2;
            g_log.clear();
            CHECK(r.accept() && r.spec() > 0 && r.open() == 0 && r.table(64, fixed), "MN-11 reopen");
            r.core_fields((void*) 0x1000, (void*) 0x2000);
            ExpertSet& set = r.ops.expert_set();
            for (const auto& x : set.layout().rows)
                if (!missing_mtp || x.key != 40 * 256) set.restore(r.port()->expert_base, &x.key, &x.body_off, 1);
            CHECK(set.on_card() == 41 * 256 - (size_t) missing_mtp, "MN-11 published trunk and drafter rows");
            CHECK(r.port()->slot_open(r.port(), 0) == 0 && r.port()->slot_open(r.port(), 1) == 0, "MN-11 reopen slots");
            CHECK(count_of("dev.lane_start") == (pass == 0 ? 0 : 1), "MN-11 skip only for a protected full layout");
            if (!fixed) {
                const int evicted = 40 * 256;
                set.publish(r.port()->expert_base, &evicted, 1, nullptr, nullptr, 0);
            }
            int32_t ids[8] = {};
            CHECK(r.dev.runner && r.dev.runner->run(40, 1, nullptr, ids, nullptr, nullptr, &r.why) &&
                  count_of("be.lane") == (pass == 0 ? 0 : 1), "MN-11 MTP after fill or later eviction");
            r.port()->close(r.port());
        }
    }
    {   // (unit U4) the model files of the device: CardOps opens the core store over them; low free RAM or a missing file: no store, and open passes
        setenv("STRATA_ONE_LANE", "off", 1);   // load the real pair file the way case I does so one_row("pair.store.floor_mib") returns the pair row
        strata_oc_facts rf; strata_oc_facts_init(&rf);
        CHECK(strata_op_resolve(PROFILE_FILE, RPC_FILE, GENFACTS_FILE, PAIR_FILE, "B", &rf, strata_op_global(), nullptr) == 0, "resolve pair file");
        strata_oc_facts_free(&rf);
        const uint64_t floor_mib = (uint64_t) one_row("pair.store.floor_mib");
        CHECK(floor_mib > 0, "pair.store.floor_mib is loaded from the pair file");
        const std::string path = std::string(PICKS_TMP) + ".model";
        { std::ofstream o(path, std::ios::binary); const std::vector<char> z(4096, 7); o.write(z.data(), 4096); }
        auto fake_ram = [](uint64_t mib) {
            strata::one::tier::FileStore::Opt o;
            o.ram_avail = [mib]() { return mib << 20; };
            return o;
        };
        const uint64_t below_mib = floor_mib > 512 ? floor_mib - 512 : floor_mib / 2;
        Rig r; r.dev.files = {path};
        r.ops.set_store_opt(fake_ram(floor_mib + (64ULL << 10)));   // hermetic: no /proc/meminfo read, well above pair.store.floor_mib
        r.limits(2, 1024); card_family_bind(r.fam, r.ops);
        CHECK(r.accept() && r.spec() > 0 && r.open() == 0 && r.ops.file_store().get() != nullptr && r.ops.file_store().get()->slots_max() == (size_t) 41 * 256,
              "the model files give the core store: a slot for each of the 41 x 256 bodies");
        r.port()->close(r.port());
        CHECK(r.ops.file_store().get() == nullptr, "close drops the store");
        Rig low; low.dev.files = {path};
        low.ops.set_store_opt(fake_ram(below_mib));   // below pair.store.floor_mib: 0 slots refused, clean fallback to the mapped view
        low.limits(2, 1024); card_family_bind(low.fam, low.ops);
        CHECK(low.accept() && low.spec() > 0 && low.open() == 0 && low.ops.file_store().get() == nullptr,
              ("free memory below floor (" + std::to_string(below_mib) + " MiB < " + std::to_string(floor_mib) + " MiB): no store, and open passes (the mapped view)").c_str());
        Rig s; s.dev.files = {path + ".no"};
        s.ops.set_store_opt(fake_ram(floor_mib + (64ULL << 10)));
        s.limits(2, 1024); card_family_bind(s.fam, s.ops);
        CHECK(s.accept() && s.spec() > 0 && s.open() == 0 && s.ops.file_store().get() == nullptr, "a file that is not there: no store, and open passes (the mapped view)");
    }
    {   // a picks file: the order is not uniform
        const std::string path = std::string(PICKS_TMP);
        { std::ofstream o(path, std::ios::binary); std::vector<uint32_t> row(256, 1); row[7] = 99; for (int i = 0; i < 41; ++i) o.write((const char*) row.data(), 256 * 4); }
        StepRows pr = rows_ok(); pr.picks_file = path;
        Rig r(pr);
        r.limits(2, 1024); card_family_bind(r.fam, r.ops);
        CHECK(r.accept() && r.spec() > 0 && r.open() == 0 && !r.ops.expert_set().layout().uniform && r.ops.expert_set().layout().rows[0].key % 256 == 7, "pair.picks_file gives the pack order: the expert 7 of each layer is the hottest");
    }
    {   // refusals
        Rig r; r.limits(2, 1024); card_family_bind(r.fam, r.ops);
        CHECK(r.accept() && r.spec() > 0, "accepts");
        CHECK(r.port()->open(r.port(), nullptr, r.w, sizeof r.w) != 0 && has(r.w, "no file"), "no file is refused (Family)");
        r.dev.weights_ok = false;
        CHECK(r.open() != 0 && has(r.w, "fake weights"), "a device refusal of the weights is the refusal of open");
    }
    {
        Rig r; r.limits(0, 0); card_family_bind(r.fam, r.ops);
        CHECK(r.accept(), "accepts");
        r.port()->max_slots = 2; r.port()->max_ctx = 1024;
        CHECK(r.spec() > 0, "spec");
        r.port()->max_slots = 0;
        CHECK(r.open() != 0 && has(r.w, "max_slots"), "open with max_slots 0 is refused with the name of the port field");
    }
    {   // open before spec: idx_block is not known
        Rig r; r.limits(2, 1024); card_family_bind(r.fam, r.ops);
        CHECK(r.accept(), "accepts");
        CHECK(r.open() != 0 && has(r.w, "idx_state_bytes"), "open before spec is refused (idx_state_bytes sets the indexer block)");
    }
    {   // the trunk refusal
        Rig r; r.limits(2, 1024); card_family_bind(r.fam, r.ops);
        CHECK(r.accept() && r.spec() > 0, "accepts, spec");
        r.dev.trunk_ok = false;
        CHECK(r.open() != 0 && has(r.w, "fake trunk"), "a refusal of open_trunk is the refusal of open");
    }
    {   // no MTP block: no head state, the chain calls refuse
        Rig r; r.dev.with_drafter = false; r.limits(2, 1024); card_family_bind(r.fam, r.ops);
        CHECK(r.accept() && r.spec() > 0, "accepts, spec");
        r.dev.with_drafter = false;
        CHECK(r.open() != 0 && has(r.w, "MTP"), "the dims have the MTP block but the device gives no engine: open is refused");
    }
}

// ---- case B: bind_kv ------------------------------------------------------------------------------------------------------------------------------------------------------------
static void case_b() {
    CASE = "B";
    {
        Rig r;
        r.limits(2, 1024); card_family_bind(r.fam, r.ops);
        CHECK(r.accept() && r.spec() > 0 && r.open() == 0 && r.table(), "up to the table");
        r.core_fields((void*) 0x1000, (void*) 0x2000);
        g_log.clear();
        CHECK(r.port()->slot_open(r.port(), 0) == 0, (std::string("slot_open: ") + log_text()).c_str());
        CHECK(pos_of("kv.open") == 0, "bind_kv runs before the first slot_open work: kv.open is the first call");
        CHECK(g_kvcfg.kv_base == (void*) 0x1000, "KvCard::open gets kv_base of the port");
        CHECK(g_kvcfg.max_slots == 2 && g_kvcfg.max_ctx == 1024 && g_kvcfg.align == 256 && g_kvcfg.fmt == 0, "max_slots, max_ctx of the port; align and format of the core table");
        CHECK(g_kvcfg.table_block_b == 256LL * 22528 && g_kvcfg.table_block_b == r.mem.block_bytes(0), "table_block_b is block_bytes of the core table");
        CHECK(g_kvcfg.snap_b == 2052, "snap_b is the snapshot bytes of the device (2052 for the pilot file)");
        CHECK(g_kvcfg.win_rows == 8 && (int) g_kvcfg.shapes.page_size == 4 && (int) g_kvcfg.shapes.idx_block == 4, "win_rows is m.reserve.m_forest_cap; page_size = idx_block");
        CHECK(g_kvcfg.shapes.n_head == 16 && g_kvcfg.shapes.n_head_kv == 2 && g_kvcfg.shapes.head_dim == 256 && g_kvcfg.shapes.idx_dim == 128 && g_kvcfg.shapes.idx_top_k == 2048 && g_kvcfg.shapes.n_rot == 64,
              "the QSA shapes are the dims");
        CHECK(count_of("kv.open") == 1, "one kv.open for 2 slot_open calls");
        g_log.clear();
        CHECK(r.port()->slot_open(r.port(), 1) == 0 && count_of("kv.open") == 0, "the second slot_open binds nothing again");
    }
    {   // no KV range: the text of KvCard::open is kept and slot_open refuses with it
        Rig r;
        r.limits(2, 1024); card_family_bind(r.fam, r.ops);
        CHECK(r.accept() && r.spec() > 0 && r.open() == 0 && r.table(), "up to the table");
        r.core_fields(nullptr, (void*) 0x2000);
        g_log.clear();
        CHECK(r.port()->slot_open(r.port(), 0) != 0, "slot_open with kv_base NULL is refused");
        CHECK(g_kvcfg.kv_base == nullptr && pos_of("kv.open") >= 0, "the NULL kv_base was given to KvCard::open (it refuses)");
        std::fflush(r.lg); std::rewind(r.lg); char buf[2048] = {0}; const size_t nr = std::fread(buf, 1, sizeof buf - 1, r.lg); buf[nr] = '\0';
        CHECK(has(buf, "strata_family.kv_base is NULL"), (std::string("the refusal line names kv_base: ") + buf).c_str());
        CHECK(pos_of("dev.clear") < 0, "no state of a slot was cleared");
    }
    {   // no table
        Rig r;
        r.limits(2, 1024); card_family_bind(r.fam, r.ops);
        CHECK(r.accept() && r.spec() > 0 && r.open() == 0, "up to open");
        r.port()->kv_base = (void*) 0x1000; r.port()->expert_base = (void*) 0x2000;
        CHECK(r.port()->slot_open(r.port(), 0) != 0, "slot_open with no block table is refused");
    }
}

// ---- case C: the state bytes, the image calls ----------------------------------------------------------------------------------------------------------------------------------------
static void case_c() {
    CASE = "C";
    Rig r;
    r.limits(2, 1024); card_family_bind(r.fam, r.ops);
    CHECK(r.accept(), "accepts");
    int n = 0;
    const strata_fam_state* st = r.port()->spec(r.port(), &n);
    CHECK(st != nullptr && n == 5, "5 state rows");
    uint64_t idx = 0, head = 0;
    for (int i = 0; i < n; ++i) { if (std::strcmp(st[i].name, "index_keys") == 0) idx = st[i].bytes_slot; if (std::strcmp(st[i].name, "mtp_head") == 0) head = st[i].bytes_slot; }
    const TrunkDims& d = r.fam.dims();
    CHECK(idx == (uint64_t) kv_slot_state_bytes(d, 4, 1024, 8, 2052) && idx > 0, "index_keys = kv_slot_state_bytes(d, idx_block, max_ctx, m_forest_cap, snap_b)");
    CHECK(head == (uint64_t) head_slot_state_bytes(d, 8) && head == 10ULL * 8192 * 4, "mtp_head = head_slot_state_bytes(d, m_forest_cap)");
    CHECK(r.ops.kv_state_bytes() == (int64_t) idx * 2, "kv_state_bytes = the index_keys bytes of all slots");
    CHECK(r.ops.can_image(), "can_image is true (all 4 non-paged state kinds are in_image)");
    for (int i = 0; i < n; ++i) {
        const int want = std::strcmp(st[i].name, "kv") == 0 ? 0 : 1;
        CHECK(st[i].in_image == want, (std::string("spec row ") + st[i].name + " in_image").c_str());
    }
    {   // K5: image save and restore across slots for ALL 4 non-paged kinds (gdn/ple/mtp device state + PleSeq + KvCard index_keys + HeadState)
        r.open(); r.table(); r.core_fields((void*) 0x1000, (void*) 0x2000);
        r.mem.ensure(0, 64, nullptr); r.mem.set_len(0, 4, nullptr);
        r.mem.ensure(1, 64, nullptr);
        CHECK(r.port()->slot_open(r.port(), 0) == 0 && r.port()->slot_open(r.port(), 1) == 0, "slots 0 and 1 open");
        strata_fam_row rows[4];
        for (int i = 0; i < 4; ++i) {
            std::memset(&rows[i], 0, sizeof rows[i]);
            rows[i].slot = 0; rows[i].pos = i; rows[i].tok = 10 + i;
            rows[i].want_logits = i == 3 ? STRATA_FAM_WANT_LOGITS : STRATA_FAM_WANT_NONE;
        }
        strata_fam_batch b = {4, rows, 1, nullptr, 1};
        strata_fam_out out;
        CHECK(r.port()->step(r.port(), &b, &out) == 0, "step slot 0 (0..3)");
        float taps[4 * 8192 / 1] = {0};   // size >= 4 * hc_dim
        const void* tap_ptrs[1] = {taps};
        const strata_dr_taps tp = {1, 8192, tap_ptrs};
        CHECK(r.port()->chain_observe(r.port(), 0, &tp, 0, 4) == 0, "chain_observe at pos 0..3");
        CHECK(r.ops.ple().len(0) == 4, "PleSeq length on slot 0 is 4 before save");
        strata::one::MemState ms; std::string mw;
        CHECK(strata::one::mem_state_from_spec(r.port(), &ms, &mw) && ms.image_b == ms.slot_b && ms.image_b > 1000, "image_b == slot_b");
        std::vector<uint8_t> img((size_t) ms.image_b, 0);
        g_log.clear(); g_kv_saves = 0; g_kv_restores = 0;
        CHECK(r.port()->save(r.port(), 0, 4, img.data()) == 0, "save slot 0 at pos 4 succeeds");
        CHECK(pos_of("dev.save 0") >= 0 && g_kv_saves == 1, "save invokes device slot_save (gdn/ple/mtp) and KvCard::save_slot (index_keys)");
        const auto used = r.port()->image_used;
        const int64_t bytes = used ? used(r.port(), img.data()) : -1;
        // Version 1 fixture: header 56, device 24, PLE 20, index 16, head 29.
        CHECK(bytes == 145 && (uint64_t) bytes < ms.image_b, "real Qwen4 hook reports exactly the written bytes");
        std::printf("Q-STEP C image_used=%lld spec=%llu\n", (long long) bytes, (unsigned long long) ms.image_b);
        CHECK(used && used(r.port(), nullptr) == -1, "null image refused");
        strata::one::SessionMem::Cfg cfg;
        strata::one::MemImages images;
        images.bind(&cfg, r.port(), ms.image_b);
        CHECK(cfg.on_keep(1, 0, 4) && images.total_bytes() == (uint64_t) bytes, "MemImages keeps exactly the Qwen4 payload");
        // Wrong pos fails restore; corrupted buffer fails restore; NULL image fails; kv fail flags propagate
        CHECK(r.port()->restore(r.port(), 1, 5, img.data()) == -1, "restore with wrong pos declines (-1)");
        CHECK(r.port()->restore(r.port(), 1, 4, nullptr) == -1, "restore with NULL declines (-1)");
        g_kv_save_fail = true;
        CHECK(r.port()->save(r.port(), 0, 4, img.data()) == -1, "save fails when KvCard::save_slot fails");
        g_kv_save_fail = false;
        g_kv_restore_fail = true;
        CHECK(r.port()->restore(r.port(), 1, 4, img.data()) == -1, "restore fails when KvCard::restore_slot fails");
        g_kv_restore_fail = false;
        std::vector<uint8_t> bad_img((size_t) ms.image_b, 0);
        CHECK(r.port()->restore(r.port(), 1, 4, bad_img.data()) == -1, "restore zeroed image declines (-1)");
        CHECK(used && used(r.port(), bad_img.data()) == -1, "bad header refused by image_used");
        bad_img = img;
        const uint64_t too_big = ms.image_b + 1;
        std::memcpy(bad_img.data() + 48, &too_big, sizeof(too_big)); // v1 total_b
        CHECK(used && used(r.port(), bad_img.data()) == -1, "oversized total refused by image_used");
        // Valid restore into slot 1 at pos 4 sets dev state, KvCard state, PleSeq::len == 4, and HeadState::len == 4
        g_log.clear();
        CHECK(r.port()->restore(r.port(), 1, 4, img.data()) == 0, "restore slot 1 at pos 4 succeeds");
        CHECK(pos_of("dev.restore 1") >= 0 && g_kv_restores == 1, "restore invokes device slot_restore and KvCard::restore_slot");
        CHECK(r.ops.ple().len(1) == 4 && r.ops.head()->len(1) == 4, "restore sets PleSeq::len == 4 and HeadState::len == 4");
        CHECK(bytes == 145 && cfg.on_adopt(1, 1, 4) && g_kv_restores == 2, "restore compact Qwen4 image through MemImages");
        // Continuing step on slot 1 at pos 4 uses restored PleSeq tail (p0=4 matches PleSeq::len=4) and re-syncs page table
        r.mem.set_len(1, 4, nullptr);
        strata_fam_row row4; std::memset(&row4, 0, sizeof row4);
        row4.slot = 1; row4.pos = 4; row4.tok = 14; row4.want_logits = STRATA_FAM_WANT_LOGITS;
        strata_fam_batch b4 = {1, &row4, 1, nullptr, 0};
        CHECK(r.port()->step(r.port(), &b4, &out) == 0 && r.dev.prev_seen == std::vector<int32_t>({12, 13}), "slot 1 after restore keeps PleSeq tail [12, 13]");
    }
    {   // no max_ctx at spec: the family gives 0 and Family refuses
        Rig q; q.limits(2, 0); card_family_bind(q.fam, q.ops);
        CHECK(q.accept() && q.spec() == 0, "spec with max_ctx 0 gives no rows (idx_state_bytes 0)");
    }
}

// ---- case D: slot_open and slot_reset ----------------------------------------------------------------------------------------------------------------------------------------------
static void case_d() {
    CASE = "D";
    {
        Rig r;
        r.limits(2, 1024); card_family_bind(r.fam, r.ops);
        CHECK(r.accept() && r.spec() > 0 && r.open() == 0 && r.table(), "up to the table");
        r.core_fields((void*) 0x1000, nullptr);   // NO expert_base
        g_log.clear();
        CHECK(r.port()->slot_open(r.port(), 0) != 0, "slot_open with expert_base NULL is refused (ESC-Q-EXP OPEN-3)");
        std::fflush(r.lg); std::rewind(r.lg); char buf[2048] = {0}; const size_t nr = std::fread(buf, 1, sizeof buf - 1, r.lg); buf[nr] = '\0';
        CHECK(has(buf, "expert_base is NULL") && has(buf, "STRATA_ONE_PLACE_POOL"), (std::string("the refusal text names expert_base and the switch: ") + buf).c_str());
        CHECK(pos_of("dev.clear") < 0, "no state of a slot was cleared");
        r.port()->expert_base = (void*) 0x2000;
        CHECK(r.port()->slot_open(r.port(), 0) == 0, "slot_open passes when the pool exists");
        CHECK(pos_of("dev.clear 0") >= 0, "slot_open clears the GDN and PLE state of the slot");
        CHECK(r.port()->slot_open(r.port(), 1) == 0, "slot 1");
        // slot_open resets the head state: make a window, then open the slot again after a reset call
        float taps[64 * 8192 / 64] = {0};
        const int32_t t[3] = {5, 6, 7};
        r.ops.head()->note_rows(0, 0, t, 3);
        std::string w;
        CHECK(r.ops.head()->observe(0, taps, 0, 3, 256, &w) && r.ops.head()->tap_n(0) == 3, "the head state holds a window");
        g_log.clear();
        r.port()->slot_reset(r.port(), 0);
        CHECK(pos_of("kv.reset 0") >= 0 && pos_of("dev.clear 0") >= 0, "slot_reset: KvCard::reset_slot and the device clear");
        CHECK(r.ops.head()->tap_n(0) == 0 && r.ops.head()->len(0) == 0, "slot_reset: HeadState::reset");
        r.ops.head()->note_rows(1, 0, t, 3);
        CHECK(r.ops.head()->observe(1, taps, 0, 3, 256, &w) && r.ops.head()->tap_n(1) == 3, "slot 1 has a window");
        // a slot_open of a slot that was never opened: the head state of the slot is reset
        Rig q;
        if (!q.up()) { CHECK(false, "a rig that is up"); return; }
        q.ops.head()->note_rows(0, 0, t, 3);
        CHECK(q.ops.head()->observe(0, taps, 0, 3, 256, &w), "window");
        q.port()->close(q.port());
    }
    {   // slot out of range
        Rig r; if (!r.up()) { CHECK(false, "up"); return; }
        CHECK(r.port()->slot_open(r.port(), 2) != 0, "slot 2 is out of range of max_slots 2");
    }
}

// ---- case E: step ---------------------------------------------------------------------------------------------------------------------------------------------------------------
static void case_e() {
    CASE = "E";
    Rig r;
    if (!r.up()) { CHECK(false, "the rig is up"); return; }
    // step 1: slot 0 a prompt chunk of 3 rows (pos 0 .. 2, the last row wants a logits row), slot 1 a chunk of 2 rows
    {
        std::vector<strata_fam_row> v = {row(0, 0, 11, 0), row(0, 1, 12, 0), row(0, 2, 13, 1), row(1, 0, 21, 0), row(1, 1, 22, 1)};
        strata_fam_batch b = batch(v);
        strata_fam_out out; std::memset(&out, 0, sizeof out);
        g_log.clear();
        CHECK(r.port()->step(r.port(), &b, &out) == 0, (std::string("step: ") + log_text()).c_str());
        const int s0 = pos_of("kv.sync 0"), s1 = pos_of("kv.sync 1"), ps = pos_of("dev.pass");
        CHECK(s0 >= 0 && s1 > s0 && ps > s1, "the page table of each slot (KvCard::sync_slot) comes BEFORE the trunk pass");
        CHECK(has(lg(s0), "[0]") && has(lg(s1), "[1]"), "sync_slot gets the block ids of the core table (slot 0: block 0, slot 1: block 1)");
        CHECK(r.dev.plan.segs.size() == 2 && r.dev.plan.m_total == 5, "the plan has 2 segments and 5 rows");
        if (r.dev.plan.segs.size() != 2) return;
        const Seg& a = r.dev.plan.segs[0]; const Seg& c = r.dev.plan.segs[1];
        CHECK(a.slot == 0 && a.row0 == 0 && a.rows == 3 && a.pos0 == 0 && a.p0 == 0 && !a.verify && a.depth == 0, "segment 0: slot 0, rows 0 .. 2, positions from 0, no verify");
        CHECK(c.slot == 1 && c.row0 == 3 && c.rows == 2 && c.pos0 == 0 && !c.verify, "segment 1: slot 1, rows 3 .. 4");
        CHECK(r.dev.tok_seen.size() == 5 && r.dev.tok_seen[2] == 13 && r.dev.tok_seen[4] == 22, "the tokens of the rows");
        CHECK(r.dev.want_seen == std::vector<int>({0, 0, 1, 0, 1}), "the want of each row");
        CHECK(out.n_logits == 2 && out.logits != nullptr && out.tok == nullptr && out.finite == nullptr, "2 out rows, host logits, no card token (the device gives none)");
        CHECK(out.taps.n_taps == 0, "no taps when the batch did not ask");
        CHECK(r.ops.head()->note_p0(0) == 0 && r.ops.head()->note_p0(1) == 0, "HeadState::note_rows of both slots (p0 0)");
        CHECK(r.dev.prev_seen.size() == 10, "the PLE predecessors: 5 rows x 2");
        // row 0 of slot 0 has no predecessor, row 2 has the rows 0 and 1
        CHECK(r.dev.prev_seen.size() == 10 && r.dev.prev_seen[0] == -1 && r.dev.prev_seen[1] == -1 && r.dev.prev_seen[4] == 11 && r.dev.prev_seen[5] == 12, "PLE predecessors of a first chunk: -1, then the window tokens");
    }
    // step 2: slot 0 a verify window of 3 rows at 3 .. 5 (all rows want logits), slot 1 a plain decode row at 2; taps wanted; the device gives card tokens
    {
        r.dev.give_tok = true;
        std::vector<strata_fam_row> v = {row(0, 3, 31, 2, 1), row(0, 4, 32, 2, 1), row(0, 5, 33, 2, 1), row(1, 2, 41, 2, 0)};
        strata_fam_batch b = batch(v, 1);
        strata_fam_out out; std::memset(&out, 0, sizeof out);
        g_log.clear();
        CHECK(r.port()->step(r.port(), &b, &out) == 0, (std::string("step 2: ") + log_text()).c_str());
        CHECK(r.dev.plan.segs.size() == 2 && r.dev.plan.segs[0].verify && r.dev.plan.segs[0].depth == 2 && r.dev.plan.segs[0].rows == 3 && !r.dev.plan.segs[1].verify, "the verify window is a verify segment of depth 2");
        CHECK(out.n_logits == 4 && out.tok != nullptr && out.finite != nullptr && out.tok[0] == 7 && out.finite[3] == 1, "the card tokens and the finite flags of the device are passed (4 out rows)");
        CHECK(out.taps.n_taps == 1 && out.taps.tap_width == 8192 && out.taps.ptrs != nullptr && out.taps.ptrs[0] == &r.dev.tapmark, "taps: one array of hc_dim floats, the pointer of the device");
        CHECK(r.ops.head()->note_p0(0) == 3 && r.ops.head()->note_p0(1) == 2, "HeadState::note_rows: the first position of the rows of the last step");
        // a verify window leaves the PLE history as it was: the predecessors of step 2, slot 0, row 0 are the last 2 tokens of the prompt chunk
        CHECK(r.dev.prev_seen.size() == 8 && r.dev.prev_seen[0] == 12 && r.dev.prev_seen[1] == 13 && r.dev.prev_seen[2] == 13 && r.dev.prev_seen[3] == 31, "PLE predecessors of a window: the committed tokens, then the window tokens");
        r.dev.give_tok = false;
    }
    // refusals
    {
        strata_fam_out out; std::memset(&out, 0, sizeof out);
        { std::vector<strata_fam_row> v = {row(0, 1024, 1, 1)}; strata_fam_batch b = batch(v); g_log.clear();
          CHECK(r.port()->step(r.port(), &b, &out) != 0 && count_of("dev.pass") == 0, "a row at pos = max_ctx is refused before the pass"); }
        { std::vector<strata_fam_row> v = {row(0, 300, 1, 1)}; strata_fam_batch b = batch(v); g_log.clear();
          CHECK(r.port()->step(r.port(), &b, &out) != 0 && count_of("dev.pass") == 0 && count_of("kv.sync") == 0, "a position with no block (above the capacity of the core table) is refused before any call"); }
        // F5 (review E4-GROUP-r1): the position AT the capacity (slot 0 holds 1 block of 256 positions, so the positions are 0 .. 255) has no block either: the refusal is the one of the capacity check, with its text.
        // A position at the capacity would read the page table entry 0 (kv_page_table leaves the entries without a block at 0) and write into page 0 of block 0, which another slot can own.
        { std::vector<strata_fam_row> v = {row(0, 256, 1, 1)}; strata_fam_batch b = batch(v); g_log.clear();
          CHECK(r.port()->step(r.port(), &b, &out) != 0 && count_of("dev.pass") == 0 && count_of("kv.sync") == 0, "a row at pos == capacity of the slot (256) is refused before any call");
          std::fflush(r.lg); std::rewind(r.lg); char lb[4096] = {0}; const size_t ln = std::fread(lb, 1, sizeof lb - 1, r.lg); lb[ln] = '\0'; std::fseek(r.lg, 0, SEEK_END);
          CHECK(has(lb, "slot 0 has no block for the position 256 (it holds 256"), (std::string("the refusal of pos == capacity names the capacity check: ") + lb).c_str()); }
        { std::vector<strata_fam_row> v = {row(0, 6, 1, 0), row(0, 8, 1, 1)}; strata_fam_batch b = batch(v); g_log.clear();
          CHECK(r.port()->step(r.port(), &b, &out) != 0 && count_of("dev.pass") == 0, "rows of a slot that are not at consecutive positions are refused"); }
        { std::vector<strata_fam_row> v = {row(0, 6, 1, 0), row(1, 3, 1, 0), row(0, 7, 1, 1)}; strata_fam_batch b = batch(v); g_log.clear();
          CHECK(r.port()->step(r.port(), &b, &out) != 0 && count_of("dev.pass") == 0, "the rows of one slot in two runs are refused"); }
        { std::vector<strata_fam_row> v = {row(0, 9, 1, 1)}; strata_fam_batch b = batch(v); g_log.clear();
          CHECK(r.port()->step(r.port(), &b, &out) != 0 && count_of("dev.pass") == 0, "a window that does not follow the committed length of the slot (PLE tokens) is refused"); }
        r.dev.pass_ok = false;
        { std::vector<strata_fam_row> v = {row(1, 3, 1, 1)}; strata_fam_batch b = batch(v);
          CHECK(r.port()->step(r.port(), &b, &out) != 0, "a failing pass is a refusal"); }
        r.dev.pass_ok = true;
    }
}

// ---- case F: commit -------------------------------------------------------------------------------------------------------------------------------------------------------------
static void case_f() {
    CASE = "F";
    Rig r;
    if (!r.up()) { CHECK(false, "the rig is up"); return; }
    float taps[64 * 8] = {0};
    // a prompt chunk and the head window of it
    { std::vector<strata_fam_row> v = {row(0, 0, 11, 0), row(0, 1, 12, 0), row(0, 2, 13, 1)}; strata_fam_batch b = batch(v); strata_fam_out out; std::memset(&out, 0, sizeof out);
      CHECK(r.port()->step(r.port(), &b, &out) == 0, "chunk"); }
    // a verify window of 3 rows at 3 .. 5
    { std::vector<strata_fam_row> v = {row(0, 3, 31, 1, 1), row(0, 4, 32, 1, 1), row(0, 5, 33, 1, 1)}; strata_fam_batch b = batch(v); strata_fam_out out; std::memset(&out, 0, sizeof out);
      CHECK(r.port()->step(r.port(), &b, &out) == 0, "window"); }
    const void* tp[1] = {taps};
    strata_dr_taps t; t.n_taps = 1; t.tap_width = 8192; t.ptrs = tp;
    CHECK(r.port()->chain_observe(r.port(), 0, &t, 3, 3) == 0 && r.ops.head()->tap_p0(0) == 3 && r.ops.head()->tap_n(0) == 3, "chain_observe of the window rows");
    g_log.clear();
    CHECK(r.port()->commit(r.port(), 0, 2) == 0, "commit 2 of 3");
    CHECK(pos_of("dev.commit 0 2") == 0, "the device commit runs first (GDN replay, PLE, indexer)");
    CHECK(r.ops.head()->tap_p0(0) == 3 && r.ops.head()->tap_n(0) == 2, "HeadState::rewind(slot, note_p0 + n_keep): the window keeps 2 rows");
    // the PLE history: the next window starts at 3 + 2 = 5 and its predecessors are the tokens 31 and 32 (committed), not 33
    { std::vector<strata_fam_row> v = {row(0, 5, 51, 1, 1)}; strata_fam_batch b = batch(v); strata_fam_out out; std::memset(&out, 0, sizeof out);
      CHECK(r.port()->step(r.port(), &b, &out) == 0, "next window at the committed length");
      CHECK(r.dev.prev_seen.size() == 2 && r.dev.prev_seen[0] == 31 && r.dev.prev_seen[1] == 32, "PLE predecessors after a commit of 2: the kept tokens 31 and 32"); }
    // commit refusals
}

// ---- case G: the chain -----------------------------------------------------------------------------------------------------------------------------------------------------------
static void case_g() {
    CASE = "G";
    Rig r;
    if (!r.up()) { CHECK(false, "the rig is up"); return; }
    float taps[64] = {0};
    { std::vector<strata_fam_row> v = {row(0, 0, 11, 0), row(0, 1, 12, 0), row(0, 2, 13, 1)}; strata_fam_batch b = batch(v); strata_fam_out out; std::memset(&out, 0, sizeof out);
      CHECK(r.port()->step(r.port(), &b, &out) == 0, "chunk"); }
    const void* tp[1] = {taps};
    strata_dr_taps t; t.n_taps = 1; t.tap_width = 8192; t.ptrs = tp;
    g_log.clear();
    CHECK(r.port()->chain_observe(r.port(), 0, &t, 0, 3) == 0, "chain_observe");
    CHECK(pos_of("kv.sync 0") >= 0 && pos_of("eng.store 0 3") > pos_of("kv.sync 0"), "chain_observe: the page table of the slot first, then HeadState (store_taps)");
    g_log.clear();
    CHECK(r.port()->chain_catch_up(r.port(), 0, 3) == 0, (std::string("chain_catch_up: ") + log_text()).c_str());
    CHECK(pos_of("kv.sync 0") == 0 && pos_of("eng.run s0x3") > 0, "chain_catch_up: the page table first, then the head rows 0 .. 2");
    // chain_head step 1 for slot 0 at anchor 3: the rows len .. anchor
    int slots[1] = {0}; int64_t apos[1] = {3}; int32_t tok[1] = {44}; int32_t nxt[1] = {-1};
    g_log.clear();
    CHECK(r.port()->chain_head(r.port(), slots, apos, tok, 1, 1, nxt) == 0 && nxt[0] == 1003, (std::string("chain_head: ") + log_text()).c_str());
    CHECK(pos_of("kv.sync 0") == 0 && pos_of("eng.run s0x1") > 0, "chain_head: the page table first, then the head pass");
    // the capacity of the core table: an anchor at the end of the block is refused
    int64_t far[1] = {256};
    g_log.clear();
    CHECK(r.port()->chain_head(r.port(), slots, far, tok, 1, 1, nxt) != 0 && count_of("eng.run") == 0, "chain_head above the capacity of the slot is refused (the head row has no block)");
    CHECK(r.port()->chain_catch_up(r.port(), 0, 300) != 0, "chain_catch_up above the capacity is refused");
    // a slot with 2 slots in one chain_head call: both page tables
    int slots2[2] = {0, 1}; int64_t apos2[2] = {3, 1}; int32_t tok2[2] = {44, 55}; int32_t nxt2[2] = {-1, -1};
    { const int32_t tk[2] = {5, 6}; r.ops.head()->note_rows(1, 0, tk, 2); std::string w; CHECK(r.ops.head()->observe(1, taps, 0, 2, 256, &w), "slot 1 window"); }
    g_log.clear();
    CHECK(r.port()->chain_head(r.port(), slots2, apos2, tok2, 2, 1, nxt2) == 0, (std::string("chain_head of 2 slots: ") + log_text()).c_str());
    CHECK(pos_of("kv.sync 0") >= 0 && pos_of("kv.sync 1") > pos_of("kv.sync 0") && pos_of("eng.run") > pos_of("kv.sync 1"), "chain_head of 2 slots: both page tables first, ONE head pass");
    // no MTP block: the chain calls refuse
    {
        Rig q;
        if (q.up()) q.port()->close(q.port());
    }
}

// ---- case H: the build function ------------------------------------------------------------------------------------------------------------------------------------------------
static void case_h() {
    CASE = "H";
    Rig r;
    CHECK(r.port()->experts == nullptr, "a bare Family has no experts call (e4/Q-FAM.sh case C)");
    strata_family* p = card_family_bind(r.fam, r.ops);
    CHECK(p == r.port() && p->experts != nullptr, "card_family_bind sets the port call experts (exp_install of Q-EXP)");
    CHECK(exp_slot() == &r.ops.expert_set(), "the ONE expert object of the build is the set of the CardOps");
    CHECK(r.ops.port() == p, "CardOps knows the port");
    int n = 0; strata_fam_expert_copy cp; std::memset(&cp, 0, sizeof cp);
    if (p->experts == nullptr) return;   // the check above failed: nothing to call
    CHECK(p->experts(p, &n, &cp) == nullptr && n == 0, "before open the expert set has no rows");
    CHECK(cp.h2d_reload != nullptr && cp.restore_publish != nullptr && cp.publish != nullptr && cp.sync != nullptr && cp.d2d_swap == nullptr, "the 5 copy calls of Q-EXP (d2d_swap NULL)");
}

// ---- case R (unit L7b): the host half of a graph replay (CardOps::replay_stage = the call before the launch) ----------------------------------------------------------------------------------------
static void case_r() {
    CASE = "R";
    Rig r;
    if (!r.up()) { CHECK(false, "the rig is up"); return; }
    r.dev.give_tok = true;
    std::vector<strata_fam_row> v0 = {row(0, 0, 31, 2)}, v = {row(0, 1, 32, 2)};
    strata_fam_batch b0 = batch(v0), b = batch(v);
    strata_fam_out a, m;
    std::memset(&a, 0, sizeof a); std::memset(&m, 0, sizeof m);
    CHECK(r.port()->step(r.port(), &b0, &a) == 0, (std::string("the step that makes the graph: ") + log_text()).c_str());
    g_log.clear();
    std::string why;
    CHECK(r.ops.replay_stage(b, &m, &why), (std::string("replay_stage: ") + why).c_str());
    const int sy = pos_of("kv.sync 0"), rp = pos_of("dev.replay");
    CHECK(sy >= 0 && rp > sy, "the replay writes the page table of the slot (KvCard::sync_slot) BEFORE the device stage");
    CHECK(pos_of("dev.pass") < 0, "the replay runs no trunk pass");
    CHECK(r.dev.plan.segs.size() == 1 && r.dev.plan.segs[0].pos0 == 1 && r.dev.plan.segs[0].slot == 0 && r.dev.tok_seen.size() == 1 && r.dev.tok_seen[0] == 32, "the device stage gets the plan and the token of THIS batch");
    CHECK(m.n_logits == 1 && m.logits != nullptr && m.tok != nullptr && m.finite != nullptr && m.tok[0] == -1, "the out record has the host rows of THIS step (the values come in step_finish)");
    CHECK(m.taps.n_taps == 0, "no taps asked: n_taps 0");
    std::vector<strata_fam_row> v2 = {row(0, 300, 1, 1)};
    strata_fam_batch b2 = batch(v2);
    strata_fam_out m2; std::memset(&m2, 0, sizeof m2);
    CHECK(!r.ops.replay_stage(b2, &m2, &why) && has(why.c_str(), "has no block"), "a replay of a position with no block is refused");
    CHECK(CardOps::graph_batch_ok(b) && !CardOps::graph_batch_ok(batch(std::vector<strata_fam_row>{row(0, 1, 1, 0), row(1, 1, 1, 0)})), "graph_batch_ok: one slot only");
}

int main() {
    case_a(); case_b(); case_c(); case_d(); case_e(); case_f(); case_g(); case_h(); case_r();
    if (bad != 0) { std::printf("FAIL Q-STEP: %d checks failed\n", bad); return 1; }
    std::printf("steptest OK (A B C D E F G H)\n");
    return 0;
}
CPP

cat > "$O/rowtest.cpp" <<'CPP'
#include QSTEP_HDR
#include <cstdio>
using namespace qwen4;
// case I: the rows through the REAL resolver. argv: profile, facts, pair file (a TEST COPY with the 4 rows), pc file (written here).
int main(int argc, char** argv) {
    if (argc < 5) return 64;
    FILE* pf = std::fopen(argv[4], "w"); if (pf == nullptr) return 65;
    std::fputs("gpu.alloc_gran_mib 8\n", pf); std::fclose(pf);
    strata_oc_facts f; strata_oc_facts_init(&f);
    const int rc = strata_op_resolve(argv[1], argv[4], argv[2], argv[3], "B", &f, strata_op_global(), stderr);
    std::printf("RESOLVE rc=%d\n", rc);
    if (rc != 0) return 1;
    StepRows r; std::string w;
    const bool ok = step_rows_read(strata_one_params_facts(), &r, &w);
    std::printf("ROWS ok=%d why=%s has_lane=%d lane=%s has_stage=%d stage=%s max_stage=%lld rb_gu=%d rb_dn=%d picks=%s\n", ok ? 1 : 0, w.c_str(), r.has_lane ? 1 : 0, r.lane_txt.c_str(), r.has_stage ? 1 : 0, r.stage_txt.c_str(), r.max_stage, r.rb_gu, r.rb_dn, r.picks_file.c_str());
    return 0;
}
CPP

printf 'gpu.alloc_gran_mib 8\n' > "$O/rpc.txt"
build_test() {   # $1 = the header, $2 = the output name
    g++ $F $INC -DQSTEP_HDR="\"$1\"" -DFACTS_FILE="\"$O/facts.txt\"" -DPICKS_TMP="\"$O/picks.bin\"" -DPROFILE_FILE="\"$PROFILE\"" -DGENFACTS_FILE="\"$GENFACTS\"" -DPAIR_FILE="\"$PAIR\"" -DRPC_FILE="\"$O/rpc.txt\"" "$O/steptest.cpp" -o "$2"
}
build_test "$SRC" "$O/steptest" || fail "the build of the unit test (A to H)"
"$O/steptest" || fail "the unit test (A to H) did not pass"

# ---- case I: the rows through the real resolver, on a test copy of the pair file --------------------------------------------------------------------------------------------------------------
grep -v -E "^pair\.(lane\.rb_(gu|dn)|route\.max_stage) " "$PAIR" > "$O/pair_absent.txt"
cp "$O/pair_absent.txt" "$O/pair_copy.txt"
printf '\n# Q-STEP.sh case I: the 4 rows of the test copy (the data file of the engine is not changed)\npair.lane.rb_gu 64\npair.lane.rb_dn 32\npair.route.max_stage 2\npair.picks_file /nonexistent/q4.picks\n' >> "$O/pair_copy.txt"
g++ $F $INC -DQSTEP_HDR="\"$SRC\"" "$O/rowtest.cpp" -o "$O/rowtest" || fail "I: the build of the rows test"
RES=$(env -i STRATA_ONE_LANE=off STRATA_ONE_PAIR_LANE="1,3000,0.01,0.05,10000,0.001,0" STRATA_ONE_PAIR_STAGE=0.05 "$O/rowtest" "$PROFILE" "$GENFACTS" "$O/pair_copy.txt" "$O/rpc.txt" 2>&1) || fail "I: the rows test: $(printf '%s' "$RES" | tail -3)"
case "$RES" in *"RESOLVE rc=0"*) ;; *) fail "I: the resolver refused the test copy of the pair file: $(printf '%s' "$RES" | tail -3)";; esac
case "$RES" in *"ROWS ok=1 why= has_lane=1 lane=1,3000,0.01,0.05,10000,0.001,0 has_stage=1 stage=0.05 max_stage=2 rb_gu=64 rb_dn=32 picks=/nonexistent/q4.picks"*) ;; *) fail "I: step_rows_read gave: $(printf '%s' "$RES" | grep ROWS)";; esac
echo "Q-STEP I: step_rows_read reads the 4 rows of the test copy of the pair file through the real resolver"
# the real pair file holds measured rb_gu=512 rb_dn=512, no lane row, no picks file, and no pair.route.max_stage row (ruling FABLE-Q4-STAGEQ-1300): max_stage 0
n_stage=$(grep -c -E "^[[:space:]]*pair\.route\.max_stage([[:space:]]|$)" "$PAIR" || true)
[ "$n_stage" = 0 ] || fail "I: the Qwen4 pair has $n_stage pair.route.max_stage row(s); ruling FABLE-Q4-STAGEQ-1300 takes the row out"
RES=$(env -i STRATA_ONE_LANE=off "$O/rowtest" "$PROFILE" "$GENFACTS" "$PAIR" "$O/rpc.txt" 2>&1) || fail "I: the rows test on the real pair file: $(printf '%s' "$RES" | tail -3)"
case "$RES" in *"ROWS ok=1 why= has_lane=0 lane= has_stage=0 stage= max_stage=0 rb_gu=512 rb_dn=512 picks="*) ;; *) fail "I: the rows of the real pair file: $(printf '%s' "$RES" | grep ROWS)";; esac
RES=$(env -i STRATA_ONE_LANE=off "$O/rowtest" "$PROFILE" "$GENFACTS" "$O/pair_absent.txt" "$O/rpc.txt" 2>&1) || fail "I: the rows test on the absent pair copy: $(printf '%s' "$RES" | tail -3)"
case "$RES" in *"ROWS ok=1 why= has_lane=0 lane= has_stage=0 stage= max_stage=0 rb_gu=0 rb_dn=0 picks="*) ;; *) fail "I: the rows of the absent pair copy: $(printf '%s' "$RES" | grep ROWS)";; esac
echo "Q-STEP I: the real Qwen4 pair file has rb_gu=512 rb_dn=512 and max_stage 0 (no row); absent copy = 0, no lane row, no picks file"

# ---- case J: the source rules ---------------------------------------------------------------------------------------------------------------------------------------------------------------
HCODE="$O/hdr_code.txt"; CCODE="$O/cu_code.txt"
sed 's#//.*$##' "$SRC" > "$HCODE"
sed 's#//.*$##' "$CU" > "$CCODE"
if grep -qiE 'cuda|nvcc|__global__|<<<' "$HCODE"; then fail "J the header holds a card word: $(grep -niE 'cuda|nvcc|__global__|<<<' "$HCODE" | head -3)"; fi
[ "$(grep -c 'getenv' "$HCODE")" = 0 ] || fail "J the header reads the environment with getenv (the call is strata_one_env)"
if grep -qE '[^A-Za-z_0-9.][0-9]{3,}[^0-9A-Za-z_]' "$HCODE"; then fail "J the header holds a literal number of 3 digits: $(grep -nE '[^A-Za-z_0-9.][0-9]{3,}[^0-9A-Za-z_]' "$HCODE" | head -3)"; fi
# no copy of a core mechanism and none of the old bodies that Q-REMOVE deletes (the ruling: a scheduler, KV pool, mover, chain and drafter decision is a core call)
for w in 'class +[A-Za-z0-9_]*Pool' 'plan_batch\(' 'Qwen4Sched' 'Qwen4KvPool' 'ExpertMover' 'plan_arenas' 'qwen4_moe_place' 'one_route\(' 'VmmPool' 'kv_dev_' 'pool_blocks' 'layer_arr' 'copy_block' 'qwen4_admit_request' 'sample_logits' 'finite_logits'; do
    for f in "$HCODE" "$CCODE"; do
        if grep -qE -- "$w" "$f"; then fail "J $(basename "$f" .txt) holds '$w' (a copy of a core mechanism or an old Qwen4 body)"; fi
    done
done
grep -q 'define QWEN4_TRUNK_DEVICE' "$CCODE" && grep -q 'define QWEN4_MTP_DEVICE' "$CCODE" || fail "J the .cu does not define QWEN4_TRUNK_DEVICE and QWEN4_MTP_DEVICE"
grep -q 'card_family_bind(' "$CCODE" || fail "J strata_one_family in the .cu does not call card_family_bind (exp_install)"
if grep -qE 'exp_install\(' "$CCODE"; then fail "J the .cu calls exp_install itself: the call stands in card_family_bind of the header (one place)"; fi
grep -q 'strata::one::cpu::iq256::register_all' "$CCODE" || fail "J the .cu does not call register_all of the core (FMT-FIX: rows_iq256.hpp)"
grep -q 'lane_fmts::register_all' "$CCODE" && fail "J the .cu calls the OLD register_all of qwen4_lane_fmts.hpp"
echo "Q-STEP J: the source rules hold"

# ---- case K: the syntax check of the .cu + the 3 build symbols ---------------------------------------------------------------------------------------------------------------------------
mkdir -p "$O/stub"
cat > "$O/stub/cuda_runtime.h" <<STUB
// overlay of the desk stub: the 4 calls that qwen4_family_step.cu makes and that tests/one/b3b4cuda/syntax/cuda_runtime.h does not declare (declarations only; the stub is not a file of this unit)
#pragma once
#include "$S/tests/one/b3b4cuda/syntax/cuda_runtime.h"
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) { *free_b = 0; *total_b = 0; return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
STUB
g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -x c++ -I "$O/stub" -I "$S/src" -I "$S/include" -I "$S/tests/one/b3b4cuda/syntax" "$CU" || fail "K g++ -fsyntax-only of $CU"
echo "Q-STEP K: $(basename "$CU") OK (g++ -fsyntax-only)"
g++ -std=c++17 -c -Wall -Wextra -Werror -x c++ -I "$O/stub" -I "$S/src" -I "$S/include" -I "$S/tests/one/b3b4cuda/syntax" "$CU" -o "$O/step.o" || fail "K g++ -c of $CU"
SYMS=$(nm -C "$O/step.o")
for sym in 'strata_one_family()' 'strata_one_open_reader(std::vector<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >, std::allocator<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > > > const&, strata_reader*, std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >*)' 'strata_one_dev_read(one_admit::AdmitIn*, long*, std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >*)'; do
    n=$(printf '%s\n' "$SYMS" | grep -cF " T $sym" || true)
    [ "$n" = 1 ] || fail "K the object holds the build symbol '${sym%%(*}' $n times (it must be once): $(printf '%s\n' "$SYMS" | grep -F "${sym%%(*}" | head -3)"
done
echo "Q-STEP K: the 3 build symbols strata_one_family, strata_one_open_reader, strata_one_dev_read stand once each in the object"

# ---- case M: the mutations (each must make the unit test fail in the named case; the mutated copy must build) ---------------------------------------------------------------------------------------------
cat > "$O/mut.py" <<'PY'
import sys
src, dst, old, new = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
t = open(src).read()
if t.count(old) < 1:
    sys.exit("the text to change is not in the header: " + old)
open(dst, "w").write(t.replace(old, new, 1))
PY
mutate() {   # $1 = name; $2 = old text; $3 = new text; $4 = a text that the unit test must print
    local name=$1 old=$2 new=$3 want=$4
    python3 -I "$O/mut.py" "$SRC" "$O/mut_$name.hpp" "$old" "$new" || fail "M $name: the sed text is not in the header"
    cmp -s "$SRC" "$O/mut_$name.hpp" && fail "M $name: the change changed nothing"
    build_test "$O/mut_$name.hpp" "$O/mut_$name" || fail "M $name: the mutated header does not build"
    local rc=0
    "$O/mut_$name" > "$O/mut_$name.out" 2>&1 || rc=$?
    [ "$rc" != 0 ] || fail "M $name: the unit test PASSED with the mutation (the test does not see it)"
    grep -q -- "$want" "$O/mut_$name.out" || fail "M $name: the unit test failed, but not in the case that the mutation must break ($want): $(head -3 "$O/mut_$name.out")"
    echo "Q-STEP M: mutation $name is caught: $(grep -m1 -- "$want" "$O/mut_$name.out")"
}
# the order: the page table after the pass (the line with the marker moves behind the pass)
SYNC_LINE='for (const Seg& s : plan.segs) if (!kv_.sync_slot(s.slot, table_->blocks(s.slot), &w)) return no(why, w);   // SYNC_BEFORE_PASS'
PASS_LINE='if (!dev_->trunk_pass(st.plan, st.tok, st.ple_prev, st.want, b.want_taps != 0, &res_, &w)) return no(why, w);   // THE_PASS'
SYNC_AFTER='for (const Seg& s : st.plan.segs) if (!kv_.sync_slot(s.slot, table_->blocks(s.slot), &w)) return no(why, w);   // SYNC_AFTER_PASS'
python3 -I "$O/mut.py" "$SRC" "$O/tmp1.hpp" "$SYNC_LINE" "" || fail "M order: the sync line is not in the header"
python3 -I "$O/mut.py" "$O/tmp1.hpp" "$O/mut_order_src.hpp" "$PASS_LINE" "$PASS_LINE
        $SYNC_AFTER" || fail "M order: the pass line is not in the header"
build_test "$O/mut_order_src.hpp" "$O/mut_order" || fail "M order: the mutated header does not build"
rc=0; "$O/mut_order" > "$O/mut_order.out" 2>&1 || rc=$?
[ "$rc" != 0 ] || fail "M order: the unit test PASSED with the page table after the pass"
grep -q "FAIL Q-STEP E" "$O/mut_order.out" || fail "M order: the unit test failed, but not in case E: $(head -3 "$O/mut_order.out")"
echo "Q-STEP M: mutation order (the page table after the pass) is caught: $(grep -m1 'FAIL Q-STEP E' "$O/mut_order.out")"
mutate exp_install 'exp_install(fam.port(), &ops.expert_set());' '' "FAIL Q-STEP H"
mutate ready_check 'if (!set_.ready(port_, &w)) return no(why, w);   // READY_CHECK' '' "FAIL Q-STEP D"
mutate head_rewind 'if (head_) head_->rewind(slot, head_->note_p0(slot) + n_keep);   // HEAD_REWIND' '' "FAIL Q-STEP F"
mutate chain_sync 'if (!sync_chain(slots[i], why)) return false;   // CHAIN_HEAD_SYNC' '' "FAIL Q-STEP G"
mutate kv_base 'c.kv_base = port_->kv_base;   // KV_BASE' 'c.kv_base = nullptr;' "FAIL Q-STEP B"
mutate capacity_gt 'if (r.pos >= table_->capacity(r.slot))' 'if (r.pos > table_->capacity(r.slot))' "FAIL Q-STEP E"
mutate head_len_restore 'if (head_ && !head_->import_meta(slot, pos, p + off, (size_t) h.head_n)) return -1;   // HEAD_RESTORE' '' "FAIL Q-STEP C"
mutate ple_restore 'if (!ple_.import_slot(slot, pos, p + off, (size_t) h.ple_n)) return -1;   // PLE_RESTORE' '' "FAIL Q-STEP C"
mutate image_used_decline 'return (int64_t) h.total_b;' 'return -1;' "FAIL Q-STEP C"
mutate kv_save_omit 'if (!kv_.save_slot(slot, pos, p + kv_off, (size_t) cap - (size_t) kv_room, &kv_n, nullptr) || kv_n == 0) return -1;   // KV_SAVE' '(void) kv_off; kv_n = 1;' "FAIL Q-STEP C"

echo "PASS Q-STEP"
