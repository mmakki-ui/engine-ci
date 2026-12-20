#!/usr/bin/env bash
# Q-LANE-LOUD.sh - unit U-LANE-LOUD: host tests of loud cold-lane refusal when pair.lane.rb_gu / pair.lane.rb_dn are absent and of the run_lane contract (core/one_lane.hpp run_sync). ASD-STE100.
# Needs g++ (AVX2/FMA/F16C) only: no CUDA, no card, no model file, no box.
# Tests:
#   A (real pair -> step_rows_read -> ExpertRunner / Family::cb_step / one_lane_submit):
#     - Reads engine/data/one/pair-msi-stealth16-a1vig-q4.txt via strata_op_resolve + step_rows_read.
#     - Cold pick with absent rb_gu/rb_dn MUST fail loudly (cb_step == -1, ONE [one-fault] line naming pair.lane.rb_gu, pair.lane.rb_dn, C3/one_calib.sh), never silent zero.
#     - Resident-only picks with absent rb_gu/rb_dn MUST succeed as before.
#     - Positive rb_gu/rb_dn on synthetic IQ3_XXS expert computes non-zero outputs via real one_lane_submit/wait.
#     - The same cold pick with the real pair rows (A5) computes non-zero outputs; the real pair has no pair.route.max_stage row
#       (ruling FABLE-Q4-STAGEQ-1300), so max_stage is 0 and the open reserves no stage ring.
#     - A6: the real pair rows with max_stage 64 set by the test: the open reserves exactly 64 stage slots and the cold pick still runs on the lane.
#   B (run_lane contract via strata::one::lane::run_sync + source/syntax checks):
#     - Failed tickets (t <= 0: rb_gu=0/rb_dn=0, rb_dn=0, empty job t==0, bad fmt t==-1) return false with non-empty why, never true.
#     - Valid ticket returns true with empty why and non-zero outputs.
#     - CudaMoeBackend::run_lane calls run_sync (no unchecked one_lane_submit); cpuk_pool_members.inc checks t <= 0; run_syntax.sh passes on qwen4_trunk_ops.cu.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(cd "$D/../../.." && pwd)   # engine folder
CORE=${ONE_QLANE_CORE:-$S/src/one/core}
QWEN=${ONE_QLANE_QWEN:-$S/src/qwen4}
CU=${ONE_QLANE_CU:-$QWEN/qwen4_trunk_ops.cu}
INC_CP=${ONE_QLANE_CP:-$S/src/inkling2/cpuk/cpuk_pool_members.inc}
O=${TMPDIR:-/tmp}/q_lane_loud.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
F="-std=c++17 -O1 -Wall -Wextra -Werror -pthread"
INC="-I $CORE -I $S/src/one -I $QWEN -I $S/src -I $S/include"
fail() { echo "FAIL Q-LANE-LOUD: $*"; exit 1; }

GENFACTS=$S/src/qwen4/gen/qwen4.model-facts.txt
PAIR=$S/data/one/pair-msi-stealth16-a1vig-q4.txt
PROFILE=$S/data/one/one-profile.txt
for f in "$GENFACTS" "$PAIR" "$PROFILE" "$QWEN/qwen4_family_step.hpp" "$QWEN/qwen4_family_exp.hpp" "$CORE/one_lane.hpp" "$CU" "$INC_CP"; do
    [ -f "$f" ] || fail "missing file: $f"
done

# Build real AVX2 IQ kernels once
g++ -std=c++17 -O2 -mavx2 -mfma -mf16c -I "$S/include" -I "$S/src" -I "$S/third_party/ggml" -c "$S/src/kernels/cpu/iq_avx2.cpp" -o "$O/iq_avx2.o" \
    || fail "compile iq_avx2.cpp"

# ---- Test (a): real pair file -> step_rows_read -> Family/CardOps/ExpertRunner -> one_lane_submit ----
cat > "$O/test_a.cpp" <<'CPP'
#include "qwen4_family_step.hpp"
#include "qwen4_lane_fmts.hpp"

namespace strata::kernels::cpu {
int iq256_gather_setting() { return 0; }
bool cpu_gather_fast_here() { return false; }
}  // namespace strata::kernels::cpu

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace qwen4;
namespace IQ = strata::one::cpu::iq256;
namespace SL = strata::one::lane;

static int g_bad = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL Q-LANE-LOUD A: %s (line %d)\n", std::string(msg).c_str(), __LINE__); ++g_bad; } } while (0)
static bool has(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }

namespace qwen4 {
static std::vector<QsaLayerState> g_kv_state(3);
bool KvCard::open(const KvCardCfg&, std::string*) { open_ = true; return true; }
void KvCard::close() { open_ = false; }
bool KvCard::sync_slot(int, const std::vector<int>&, std::string*) { return open_; }
void KvCard::reset_slot(int) {}
const std::vector<QsaLayerState>& KvCard::slot_state(int) const { return g_kv_state; }
bool KvCard::save_slot(int, int64_t, uint8_t*, size_t, size_t*, std::string*) const { return false; }
bool KvCard::restore_slot(int, int64_t, const uint8_t*, size_t, std::string*) { return false; }
}

// Synthetic IQ3_XXS (type 18, 98 B per 256-val block) 2-expert layer: hidden=256, ff=256
static void fill_iq3xxs(uint8_t* dst, int rows, int k, uint64_t seed) {
    IQ::Lcg g(seed);
    const int nb = rows * (k / 256);
    for (int b = 0; b < nb; ++b) {
        uint8_t* p = dst + (size_t) b * 98;
        for (int i = 0; i < 98; ++i) p[i] = (uint8_t) ((g.next() >> 3) | 1u);
        const uint16_t d = IQ::f32_to_f16(0.05f + 0.001f * (float) (g.next() & 15u));
        std::memcpy(p, &d, 2);
    }
}

struct SynLayer {
    std::vector<uint8_t> g, u, d;
    ExpertW w{};
    void init(int n_routed_meta, int n_alloc_e, int H, int FF) {
        const int64_t gb = (int64_t) FF * (H / 256) * 98;
        const int64_t ub = gb;
        const int64_t db = (int64_t) H * (FF / 256) * 98;
        g.resize((size_t) (n_alloc_e * gb));
        u.resize((size_t) (n_alloc_e * ub));
        d.resize((size_t) (n_alloc_e * db));
        fill_iq3xxs(g.data(), n_alloc_e * FF, H, 1001ULL);
        fill_iq3xxs(u.data(), n_alloc_e * FF, H, 2002ULL);
        fill_iq3xxs(d.data(), n_alloc_e * H, FF, 3003ULL);
        w.gate = g.data(); w.up = u.data(); w.down = d.data();
        w.gate_b = gb; w.up_b = ub; w.down_b = db;
        w.gu_type = 18; w.d_type = 18; w.n_routed = n_routed_meta;
    }
};

// Host MoeBackend exercising real one_lane_submit / one_lane_wait (reproducing the f539a594 CudaMoeBackend::run_lane path)
struct RealLaneBack : MoeBackend {
    std::vector<int32_t> routes;
    int dev_calls = 0, lane_calls = 0;
    int64_t hidden = 2048;
    bool fetch_routes(const int32_t*, int n, std::vector<int32_t>* out, std::string*) override {
        out->assign(routes.begin(), routes.begin() + n);
        return true;
    }
    bool alloc_dev(int64_t, uint64_t*, std::string*) override { return false; }
    bool put_dev(uint64_t, const void*, int64_t, std::string*) override { return true; }
    // The open reserves the stage ring of pair.route.max_stage slots (qwen4_family_exp.hpp:287-299) before calibration;
    // max_stage 0 (the row is absent from the real pair since ruling FABLE-Q4-STAGEQ-1300) reserves no ring (no call here).
    // Give it an opaque device address, but reject any stage copy: cold picks must use the lane.
    int stage_slots = 0, alloc_stage_calls = 0;
    bool alloc_stage(int slots, int64_t slot_bytes, uint64_t* base, std::string*) override {
        CHECK(slots > 0 && slot_bytes > 0, "stage reservation has positive dimensions");
        ++alloc_stage_calls;
        stage_slots = slots;
        *base = 0x3000;
        return true;
    }
    bool stage_put(uint64_t, const void*, int64_t, std::string*) override { return false; }
    bool run_dev(int, const std::vector<DevGroup>&, const float*, int, float*, std::string*) override { ++dev_calls; return true; }
    bool run_lane(const LaneBatch& batch, const float* x, int, float* parts, std::string*) override {
        ++lane_calls;
        int picks = 0;
        for (const auto& e : batch.entries) picks += (int) e.size();
        std::vector<float> hy((size_t) picks * (size_t) hidden, 0.0f);
        one_lane_job job = batch.job;
        job.x = x; job.x_stride = (int) hidden; job.y = hy.data(); job.yp = nullptr;
        const one_lane_ticket t = one_lane_submit(&job);
        one_lane_wait(t);   // same unchecked sequence as f539a594 CudaMoeBackend::run_lane
        int p = 0;
        for (const auto& ent : batch.entries)
            for (int e : ent) {
                std::memcpy(parts + (int64_t) e * hidden, hy.data() + (size_t) p * (size_t) hidden, (size_t) hidden * sizeof(float));
                ++p;
            }
        return true;
    }
};

struct DummyMtp : MtpEngine {
    bool store_taps(int, const float*, int, std::string*) override { return true; }
    bool keep_prev_tap(int, int, std::string*) override { return true; }
    bool run_batch(const std::vector<MtpSeg>&, std::vector<int32_t>*, std::string*) override { return true; }
};

struct TestStepDev : StepDevice {
    std::vector<const ExpertW*> layers;
    RealLaneBack be;
    DummyMtp mtp;
    MoeRunner* moe = nullptr;
    std::vector<float> x_in, wt, parts;
    std::vector<int32_t> ids_dev;
    int64_t snap_bytes(const strata::kernels::QsaShapes&) const override { return 64; }
    int lane_fmt_of_type(int t) const override { return lane_fmts::row_id_of_type(t); }
    bool open_weights(const TrunkDims&, const strata::kernels::QsaShapes&, int, std::string*) override { return true; }
    std::vector<const ExpertW*> expert_layers() const override { return layers; }
    MoeBackend* moe_backend() override { return &be; }
    bool lane_start(std::string*) override { return SL::ensure_lane(2) != nullptr; }
    bool open_trunk(MoeRunner& m, const KvCard&, std::string*) override { moe = &m; return true; }
    MtpEngine* mtp_engine() override { return &mtp; }
    void close() override { moe = nullptr; }
    bool slot_clear(int, std::string*) override { return true; }
    bool trunk_pass(const BatchPlan& plan, const std::vector<int32_t>&, const std::vector<int32_t>&, const std::vector<int>& want, bool, StepResult* res, std::string* why) override {
        const int n = plan.m_total;
        parts.assign((size_t) n * 8 * 2048, 0.0f);
        if (!moe->run(0, n, x_in.data(), ids_dev.data(), wt.data(), parts.data(), why)) return false;
        int n_out = 0;
        for (int w : want) if (w != 0) ++n_out;
        res->logits.assign((size_t) n_out * 248320, 0.0f);
        return true;
    }
    bool commit_slot(int, int, std::string*) override { return true; }
    bool slot_save(int, void*, size_t, size_t*, std::string*) override { return false; }
    bool slot_restore(int, const void*, size_t, std::string*) override { return false; }
};

static std::string slurp_file(std::FILE* f) {
    std::fflush(f);
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::rewind(f);
    std::string s((size_t) std::max(0L, n), '\0');
    const size_t got = n > 0 ? std::fread(&s[0], 1, (size_t) n, f) : 0;
    s.resize(got);
    return s;
}

int main(int argc, char** argv) {
    if (argc < 6) return 64;
    // argv: profile, facts_test, pair_real, pc_tmp, pair_absent
    IQ::register_all(stderr);
    CHECK(SL::ensure_lane(2) != nullptr, "ensure_lane(2)");

    // 1. Resolve REAL Qwen4 pair file (holds measured rb_gu/rb_dn) and stripped absent copy (for cold-lane loud refusal)
    strata_oc_facts f_real;
    strata_oc_facts_init(&f_real);
    CHECK(strata_op_resolve(argv[1], argv[4], argv[2], argv[3], "B", &f_real, strata_op_global(), stderr) == 0, "strata_op_resolve on real Qwen4 pair file");
    StepRows sr_real;
    std::string why_real;
    CHECK(step_rows_read(strata_one_params_facts(), &sr_real, &why_real), ("step_rows_read real: " + why_real).c_str());
    CHECK(sr_real.rb_gu > 0 && sr_real.rb_dn > 0, "real Qwen4 pair file holds positive pair.lane.rb_gu and pair.lane.rb_dn");
    CHECK(sr_real.max_stage == 0, "real Qwen4 pair file has no pair.route.max_stage row (ruling FABLE-Q4-STAGEQ-1300): max_stage 0");

    strata_oc_facts f;
    strata_oc_facts_init(&f);
    const int rc = strata_op_resolve(argv[1], argv[4], argv[2], argv[5], "B", &f, strata_op_global(), stderr);
    CHECK(rc == 0, "strata_op_resolve on absent-rb Qwen4 pair copy");
    StepRows sr;
    std::string why;
    CHECK(step_rows_read(strata_one_params_facts(), &sr, &why), ("step_rows_read absent: " + why).c_str());
    CHECK(sr.rb_gu == 0 && sr.rb_dn == 0, "absent-rb Qwen4 pair copy omits pair.lane.rb_gu and pair.lane.rb_dn (both 0)");

    // 2. Direct one_lane_submit with sr.rb_gu, sr.rb_dn on synthetic IQ3_XXS group returns -1
    SynLayer lay;
    lay.init(256, 2, 2048, 512);
    std::vector<float> x(2048, 0.25f);
    {
        one_lane_group g{};
        int row0 = 0;
        g.expert = 1; g.fmt = lane_fmts::row_id_of_type(18); g.fmt_dn = lane_fmts::row_id_of_type(18);
        g.n = 1; g.rows = &row0; g.units = 512; g.hid = 2048; g.nh = 1;
        g.gate[0] = one_mat{lay.w.gate + lay.w.gate_b, (size_t) (2048 / 256) * 98, nullptr, 0, 2048, 1.0f, 1, nullptr};
        g.up[0] = one_mat{lay.w.up + lay.w.up_b, (size_t) (2048 / 256) * 98, nullptr, 0, 2048, 1.0f, 1, nullptr};
        g.down[0] = one_mat{lay.w.down + lay.w.down_b, (size_t) (512 / 256) * 98, nullptr, 0, 512, 1.0f, 1, nullptr};
        g.rb_gu = sr.rb_gu; g.rb_dn = sr.rb_dn;
        std::vector<float> hy(2048, 0.0f);
        one_lane_job job{0, 1, &g, x.data(), 2048, hy.data(), nullptr};
        const one_lane_ticket tk = one_lane_submit(&job);
        CHECK(tk == -1, "one_lane_submit with sr.rb_gu=0, sr.rb_dn=0 returns -1");
        // With positive rb_gu, rb_dn it computes non-zero output
        g.rb_gu = 16; g.rb_dn = 32;
        const one_lane_ticket tk2 = one_lane_submit(&job);
        CHECK(tk2 > 0, "one_lane_submit with rb_gu=16, rb_dn=32 succeeds");
        one_lane_wait(tk2);
        bool any_nz = false;
        for (float v : hy) if (std::isfinite(v) && v != 0.0f) { any_nz = true; break; }
        CHECK(any_nz, "synthetic IQ3_XXS group with rb_gu=16, rb_dn=32 computes non-zero values");
    }

    // 3. Full Family::cb_step -> CardOps::step -> ExpertRunner::run with sr from real pair file
    auto run_family = [&](StepRows rows_in, const std::vector<int32_t>& picks, int* out_step_rc, std::string* out_log, TestStepDev* dev_out) {
        dev_out->layers.assign(41, &lay.w);
        dev_out->x_in = x;
        dev_out->wt.assign(8, 0.125f);
        dev_out->ids_dev.assign(picks.size(), 0);
        dev_out->be.routes = picks;
        std::FILE* lg = std::tmpfile();
        CardOps ops(dev_out, [rows_in](StepRows* r, std::string*) { *r = rows_in; return true; });
        Family fam(&ops, lg);
        card_family_bind(fam, ops);
        strata_one_facts sfacts{};
        std::memset(&sfacts, 0, sizeof sfacts);
        if (strata_one_load_kv(&sfacts, argv[2], "m.") < 0) { *out_step_rc = -99; std::fclose(lg); return; }
        strata::one::SessionMem mem;
        strata::one::SessionMem::Cfg mc;
        mc.align = 256; mc.pos_b[0] = 22528; mc.max_slots = 1; mc.fmt = 0; mc.dev_fmt = 0; mc.room_b = 8 * 256 * 22528;
        std::string mw;
        mem.init(mc, &mw); mem.open_slot(0, 1024, &mw); mem.ensure(0, 256, &mw);
        fam.port()->max_slots = 1; fam.port()->max_ctx = 1024;
        char wbuf[512] = {};
        const bool ok_acc = fam.port()->accepts(fam.port(), &sfacts, wbuf, sizeof wbuf) == 0;
        CHECK(ok_acc, std::string("accepts: ") + wbuf);
        int nspec = 0;
        const bool ok_spec = ok_acc && fam.port()->spec(fam.port(), &nspec) != nullptr;
        CHECK(ok_spec, "spec");
        strata_reader rd{};
        const bool ok_open = ok_spec && fam.port()->open(fam.port(), &rd, wbuf, sizeof wbuf) == 0;
        CHECK(ok_open, std::string("open: ") + wbuf);
        CHECK(dev_out->be.stage_slots == rows_in.max_stage, "stage reservation matches pair.route.max_stage");
        if (!ok_open) { *out_step_rc = -99; strata_one_facts_free(&sfacts); std::fclose(lg); return; }
        // Expert 0 of layer 0 on card, expert 1 cold
        const int rk = 0;
        uint64_t roff = 0;
        for (const auto& r : ops.expert_set().layout().rows) if (r.key == 0) { roff = r.body_off; break; }
        ops.expert_set().restore((void*) (uintptr_t) 0x1000, &rk, &roff, 1);
        fam.port()->kv_table = &mem;
        fam.port()->kv_base = (void*) (uintptr_t) 0x2000;
        fam.port()->expert_base = (void*) (uintptr_t) 0x1000;
        CHECK(fam.port()->slot_open(fam.port(), 0) == 0, "slot_open");
        strata_fam_row r0{}; r0.slot = 0; r0.pos = 0; r0.tok = 1; r0.want_logits = STRATA_FAM_WANT_LOGITS;
        strata_fam_batch b{}; b.n = 1; b.rows = &r0; b.n_pass = 1;
        strata_fam_out fout{};
        *out_step_rc = fam.port()->step(fam.port(), &b, &fout);
        *out_log = slurp_file(lg);
        fam.port()->close(fam.port());
        strata_one_facts_free(&sfacts);
        std::fclose(lg);
    };

    // A1/A2: Cold pick {0, 1, 0, ...} with absent rb_gu/rb_dn from real pair file MUST fail loudly with ONE [one-fault] line
    {
        TestStepDev dev; int rc_cold = 0; std::string log_cold;
        run_family(sr, {0, 1, 0, 0, 0, 0, 0, 0}, &rc_cold, &log_cold, &dev);
        CHECK(rc_cold == -1, "cold pick with real pair file (rb_gu=0, rb_dn=0) must fail step (-1), never silent zero");
        CHECK(has(log_cold, "[one-fault]"), "loud [one-fault] line emitted");
        CHECK(has(log_cold, "pair.lane.rb_gu") && has(log_cold, "pair.lane.rb_dn"), "fault line names pair.lane.rb_gu and pair.lane.rb_dn");
        CHECK(has(log_cold, "one_calib.sh") || has(log_cold, "C3"), "fault line names calibration job");
        int n_fault_lines = 0;
        for (size_t pos = 0; (pos = log_cold.find("[one-fault]", pos)) != std::string::npos; pos += 11) ++n_fault_lines;
        CHECK(n_fault_lines == 1, "exactly ONE [one-fault] line emitted");
    }
    // A3: Resident-only picks {0, 0, ...} with absent rb_gu/rb_dn from real pair file MUST succeed as before
    {
        TestStepDev dev; int rc_res = -1; std::string log_res;
        run_family(sr, {0, 0, 0, 0, 0, 0, 0, 0}, &rc_res, &log_res, &dev);
        CHECK(rc_res == 0 && log_res.empty(), "resident-only picks succeed with real pair file (rb_gu=0, rb_dn=0)");
    }
    // A4: Cold pick {0, 1, 0, ...} with positive rb_gu=16, rb_dn=32 computes non-zero outputs
    {
        StepRows pos_sr = sr; pos_sr.rb_gu = 16; pos_sr.rb_dn = 32;
        TestStepDev dev; int rc_ok = -1; std::string log_ok;
        run_family(pos_sr, {0, 1, 0, 0, 0, 0, 0, 0}, &rc_ok, &log_ok, &dev);
        CHECK(rc_ok == 0 && log_ok.empty() && dev.be.lane_calls == 1, "cold pick with positive rb_gu/rb_dn runs lane and succeeds");
        bool nz = false;
        for (size_t i = 2048; i < 4096 && i < dev.parts.size(); ++i) if (std::isfinite(dev.parts[i]) && dev.parts[i] != 0.0f) { nz = true; break; }
        CHECK(nz, "cold pick output in parts[1] is non-zero");
    }
    std::vector<float> cold_parts;
    // A5: The same cold pick with the measured rows of the unmodified pair file (rb_gu, rb_dn, max_stage as the engine reads them).
    {
        TestStepDev dev; int rc_ok = -1; std::string log_ok;
        run_family(sr_real, {0, 1, 0, 0, 0, 0, 0, 0}, &rc_ok, &log_ok, &dev);
        CHECK(rc_ok == 0 && log_ok.empty() && dev.be.lane_calls == 1, "cold pick with the real pair rows runs lane and succeeds");
        bool nz = false;
        for (size_t i = 2048; i < 4096 && i < dev.parts.size(); ++i) if (std::isfinite(dev.parts[i]) && dev.parts[i] != 0.0f) { nz = true; break; }
        CHECK(nz, "cold pick output with the real pair rows in parts[1] is non-zero");
        cold_parts = dev.parts;
        CHECK(dev.be.alloc_stage_calls == 0 && dev.be.stage_slots == 0, "real pair rows (max_stage 0): the open reserves no stage ring");
    }
    // A6: the real pair rows with max_stage 64 set by the test (the value of the T11 candidate): the open reserves 64 stage slots,
    // and the cold pick still runs on the lane (stage_put refuses every copy).
    {
        StepRows st_sr = sr_real; st_sr.max_stage = 64;
        TestStepDev dev; int rc_ok = -1; std::string log_ok;
        run_family(st_sr, {0, 1, 0, 0, 0, 0, 0, 0}, &rc_ok, &log_ok, &dev);
        CHECK(dev.be.alloc_stage_calls == 1 && dev.be.stage_slots == 64, "max_stage 64: the open reserves one stage ring of 64 slots");
        CHECK(rc_ok == 0 && log_ok.empty() && dev.be.lane_calls == 1, "max_stage 64: the cold pick runs on the lane and succeeds");
        CHECK(!cold_parts.empty() && cold_parts.size() == dev.parts.size() &&
              std::memcmp(cold_parts.data(), dev.parts.data(), cold_parts.size() * sizeof(float)) == 0,
              "MN-11 deferred and probe starts give byte-identical cold results");
    }

    if (g_bad != 0) { std::printf("FAIL Q-LANE-LOUD A: %d checks failed\n", g_bad); return 1; }
    std::printf("Q-LANE-LOUD A: PASS\n");
    return 0;
}
CPP

# ---- Test (b): run_lane contract via core/one_lane.hpp run_sync ----
cat > "$O/test_b.cpp" <<'CPP'
#include "one_lane.hpp"
#include "one/fmt/iq256/rows_iq256.hpp"

namespace strata::kernels::cpu {
int iq256_gather_setting() { return 0; }
bool cpu_gather_fast_here() { return false; }
}  // namespace strata::kernels::cpu

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace IQ = strata::one::cpu::iq256;
namespace SL = strata::one::lane;

static int g_bad = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL Q-LANE-LOUD B: %s (line %d)\n", std::string(msg).c_str(), __LINE__); ++g_bad; } } while (0)
static bool has(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }

int main() {
    IQ::register_all(stderr);
    CHECK(SL::ensure_lane(2) != nullptr, "ensure_lane(2)");
    const int fmt18 = IQ::row_id_of_type(18);
    std::vector<uint8_t> g(256 * 98, 1), u(256 * 98, 1), d(256 * 98, 1);
    const uint16_t sc = IQ::f32_to_f16(0.05f);
    for (int b = 0; b < 256; ++b) {
        std::memcpy(g.data() + b * 98, &sc, 2);
        std::memcpy(u.data() + b * 98, &sc, 2);
        std::memcpy(d.data() + b * 98, &sc, 2);
    }
    std::vector<float> x(256, 0.25f), hy(256, 0.0f);
    int row0 = 0;
    one_lane_group grp{};
    grp.expert = 0; grp.fmt = fmt18; grp.fmt_dn = fmt18; grp.n = 1; grp.rows = &row0;
    grp.units = 256; grp.hid = 256; grp.nh = 1;
    grp.gate[0] = one_mat{g.data(), 98, nullptr, 0, 256, 1.0f, 1, nullptr};
    grp.up[0] = one_mat{u.data(), 98, nullptr, 0, 256, 1.0f, 1, nullptr};
    grp.down[0] = one_mat{d.data(), 98, nullptr, 0, 256, 1.0f, 1, nullptr};

    // B1: rb_gu = 0, rb_dn = 0 (t == -1)
    {
        grp.rb_gu = 0; grp.rb_dn = 0;
        one_lane_job job{0, 1, &grp, x.data(), 256, hy.data(), nullptr};
        std::string why;
        CHECK(!SL::run_sync(&job, &why), "run_sync with rb_gu=0, rb_dn=0 must return false");
        CHECK(!why.empty() && has(why, "pair.lane.rb_gu") && has(why, "pair.lane.rb_dn"), "why names pair.lane.rb_gu and pair.lane.rb_dn");
        CHECK(has(why, "one_calib.sh") || has(why, "C3"), "why names calibration job");
    }
    // B2: rb_gu = 16, rb_dn = 0 (t == -1)
    {
        grp.rb_gu = 16; grp.rb_dn = 0;
        one_lane_job job{0, 1, &grp, x.data(), 256, hy.data(), nullptr};
        std::string why;
        CHECK(!SL::run_sync(&job, &why) && has(why, "pair.lane.rb_gu") && has(why, "pair.lane.rb_dn"), "run_sync with rb_dn=0 returns false with why");
    }
    // B3: empty job (n_groups = 0 -> one_lane_submit returns 0; tests t == 0!)
    {
        one_lane_job empty_job{0, 0, nullptr, x.data(), 256, hy.data(), nullptr};
        std::string why;
        CHECK(!SL::run_sync(&empty_job, &why) && !why.empty(), "run_sync with empty job (t==0) returns false with non-empty why");
    }
    // B4: unregistered format (t == -1)
    {
        one_lane_group bad = grp;
        bad.rb_gu = 16; bad.rb_dn = 32; bad.fmt = 9999;
        one_lane_job job{0, 1, &bad, x.data(), 256, hy.data(), nullptr};
        std::string why;
        CHECK(!SL::run_sync(&job, &why) && !why.empty(), "run_sync with bad fmt returns false with non-empty why");
    }
    // B5: valid job
    {
        grp.rb_gu = 16; grp.rb_dn = 32;
        one_lane_job job{0, 1, &grp, x.data(), 256, hy.data(), nullptr};
        std::string why = "stale";
        CHECK(SL::run_sync(&job, &why), "run_sync with valid job returns true");
        // note: why is not cleared if caller didn't clear, or only set on failure; pass fresh why:
        std::string why2;
        CHECK(SL::run_sync(&job, &why2) && why2.empty(), "run_sync with valid job leaves fresh why empty");
        bool nz = false;
        for (float v : hy) if (std::isfinite(v) && v != 0.0f) { nz = true; break; }
        CHECK(nz, "valid job computes non-zero outputs");
    }
    if (g_bad != 0) { std::printf("FAIL Q-LANE-LOUD B: %d checks failed\n", g_bad); return 1; }
    std::printf("Q-LANE-LOUD B: PASS\n");
    return 0;
}
CPP

printf 'gpu.alloc_gran_mib 8\n' > "$O/pc.txt"
grep -v -E "^pair\.lane\.rb_(gu|dn) " "$PAIR" > "$O/pair_absent.txt"
grep -v -E "^(reserve\.m_forest_cap|indexer\.block) " "$GENFACTS" > "$O/facts.txt" || true
printf 'reserve.m_forest_cap 8\nindexer.block 4\n' >> "$O/facts.txt"

ANY_FAIL=0
echo "=== Q-LANE-LOUD: building Test A ==="
if g++ $F $INC "$O/test_a.cpp" "$O/iq_avx2.o" -o "$O/test_a"; then
    env -i STRATA_ONE_LANE=off "$O/test_a" "$PROFILE" "$O/facts.txt" "$PAIR" "$O/pc.txt" "$O/pair_absent.txt" || ANY_FAIL=1
else
    echo "FAIL Q-LANE-LOUD: build test_a"; ANY_FAIL=1
fi

echo "=== Q-LANE-LOUD: building Test B ==="
if g++ $F $INC "$O/test_b.cpp" "$O/iq_avx2.o" -o "$O/test_b"; then
    "$O/test_b" || ANY_FAIL=1
else
    echo "FAIL Q-LANE-LOUD: build test_b"; ANY_FAIL=1
fi

# ---- Source and syntax checks ----
python3 - "$CU" "$INC_CP" <<'PY' || ANY_FAIL=1
import re, sys
cu = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"bool\s+CudaMoeBackend::run_lane\s*\([^)]*\)\s*\{.*?\n\}", cu, flags=re.S)
assert m, "CudaMoeBackend::run_lane not found"
body = m.group(0)
if "run_sync(" not in body:
    print("FAIL Q-LANE-LOUD: CudaMoeBackend::run_lane does not call strata::one::lane::run_sync")
    sys.exit(1)
if "one_lane_submit(" in body or "one_lane_wait(" in body:
    print("FAIL Q-LANE-LOUD: CudaMoeBackend::run_lane still calls raw one_lane_submit/one_lane_wait")
    sys.exit(1)

cp = open(sys.argv[2], encoding="utf-8").read()
m2 = re.search(r"bool\s+cpuk_lane_run\s*\([^)]*\)[^{]*\{.*?\n    \}", cp, flags=re.S)
assert m2, "cpuk_lane_run not found"
cbody = m2.group(0)
if "t <= 0" not in cbody and "run_sync(" not in cbody:
    print("FAIL Q-LANE-LOUD: cpuk_lane_run does not check t <= 0")
    sys.exit(1)
PY

if [ "${ONE_QLANE_NO_SYNTAX:-0}" != 1 ]; then
    if ! bash "$S/tests/one/b3b4cuda/run_syntax.sh" "$S" > "$O/syntax.out" 2>&1; then
        tail -5 "$O/syntax.out"; echo "FAIL Q-LANE-LOUD: run_syntax.sh failed"; ANY_FAIL=1
    elif ! grep -q 'qwen4_trunk_ops.cu OK' "$O/syntax.out"; then
        echo "FAIL Q-LANE-LOUD: run_syntax.sh did not check qwen4_trunk_ops.cu"; ANY_FAIL=1
    fi
fi

[ "$ANY_FAIL" = 0 ] || exit 1
echo "PASS Q-LANE-LOUD"
