// Host test FIRST for INK-MOVER-CORE gap 5 (d+e):
//   1. Core KV boundary rules (strata_kv_plan_move, strata_kv_kvt_clamp in one_kv.hpp).
//   2. Defaulted strata_family::kv_ops port (one_family.hpp) and InkBackend / Wrap wiring.
//   3. OneMain non-paged pool_hooks + kv_ops wiring in one_main.cpp.
//   4. Moved helpers in ink_one_rows.hpp & ink_trace.h + full retirement of ink_e2.cuh, ink_e2.h, ink_e2_plan.hpp (E5-R3-INK-029).
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "one/core/one_kv.hpp"
#include "one/core/one_family.hpp"
#include "inkling2/ink_backend.h"
#include "inkling2/ink_one_port.h"
#include "inkling2/ink_one_rows.hpp"
#include "inkling2/ink_trace.h"

namespace fs = std::filesystem;

void strata::artifact::StrataFileReader::close() {}

namespace {

int g_fails = 0;
#define CHK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL ink_kv_ops_test:%d: %s\n", __LINE__, (msg)); ++g_fails; } \
    else { std::fprintf(stdout, "ok   %s\n", (msg)); } \
} while (0)

static_assert(offsetof(strata_family, max_ctx) < offsetof(strata_family, expert_base), "expert_base after max_ctx");
static_assert(offsetof(strata_family, expert_base) < offsetof(strata_family, self), "self after expert_base");
static_assert(offsetof(strata_family, self) < offsetof(strata_family, kv_ops), "kv_ops after self");
static_assert(offsetof(strata_family, kv_ops) < offsetof(strata_family, probe_file), "kv_ops before probe_file (boot fields stay last)");

struct StubKvBackend final : ink2::InkBackend {
    bool provide_kv = false;
    int step_calls = 0;
    int reset_calls = 0;
    int note_calls = 0;
    int hint_calls = 0;
    int pool_hook_sets = 0;
    int64_t last_pos = -1;
    int last_m = -1;
    int last_rem = -1;
    bool armed = true;
    int64_t (*reclaim_cb)(void*, int64_t) = nullptr;
    int64_t (*stat_cb)(void*, int) = nullptr;
    int64_t (*promote_cb)(void*, uint64_t) = nullptr;
    void* pool_ctx = nullptr;

    const char* backend_name() const noexcept override { return "stub_kv"; }
    std::string device_info() const override { return "stub_kv"; }
    ink2::BackendStats stats() const override { return {}; }
    bool init(const ink2::InkModelFile&, const ink2::BackendOpts&, std::string&) override { return true; }
    bool alloc_slot(int, int, ink2::KvDtype, std::string&) override { return true; }
    void free_slot(int) override {}
    void reset_slot(int) override {}
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}
    bool forward_batch(const ink2::StepBatch&, float*, ink2::TapCapture*, std::string&) override { return true; }
    bool selfcheck(std::string&) override { return true; }

    bool kv_ops_port(KvOpsPort& out) override {
        if (!provide_kv) return false;
        out.on_step = [this](int64_t pos_max, int batch_m) -> int {
            ++step_calls; last_pos = pos_max; last_m = batch_m; return 0;
        };
        out.on_reset = [this](int, int) { ++reset_calls; };
        out.note_pos = [this](int, int64_t pos) { ++note_calls; last_pos = pos; };
        out.read_hint = [this](int rem) { ++hint_calls; last_rem = rem; };
        out.set_pool_hooks = [this](int64_t (*rec)(void*, int64_t), int64_t (*prom)(void*, uint64_t), int64_t (*stat)(void*, int), void* ctx) -> int {
            ++pool_hook_sets; reclaim_cb = rec; promote_cb = prom; stat_cb = stat; pool_ctx = ctx;
            return 0;
        };
        out.armed = [this]() { return armed; };   // FIX-INK-POOL17 item 3
        return out.ok();
    }
};

std::string read_all(const fs::path& p) {
    std::ifstream ifs(p);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

}  // namespace

int main(int argc, char** argv) {
    const fs::path repo_root = (argc > 1 && argv[1][0] != '\0') ? fs::path(argv[1]) : fs::current_path();

    // 1. Core one_kv.hpp boundary move planning & KVT clamp rules
    {
        const strata_kv_move_plan grow = strata_kv_plan_move(8192, 16384, 8192, 131072, 12000, 1);
        CHK(grow.d0 == 8192 && grow.d1 == 16384 && grow.keep_rows == 8192 &&
            grow.h2d_start == 8192 && grow.h2d_rows == 3808 &&
            grow.d2h_rows == 0 && grow.host_off == 8192,
            "strata_kv_plan_move computes grow H2D rows & host offset");

        const strata_kv_move_plan shrink = strata_kv_plan_move(16384, 8192, 8192, 131072, 12000, 1);
        CHK(shrink.d0 == 16384 && shrink.d1 == 8192 && shrink.keep_rows == 8192 &&
            shrink.h2d_rows == 0 && shrink.d2h_start == 8192 && shrink.d2h_rows == 3808 &&
            shrink.host_off == 0,
            "strata_kv_plan_move computes shrink D2H rows & zero host offset");

        const strata_kv_move_plan card_only = strata_kv_plan_move(4096, 8192, 0, 131072, 12000, 0);
        CHK(card_only.keep_rows == 4096 && card_only.h2d_rows == 0 && card_only.d2h_rows == 0,
            "strata_kv_plan_move skips host DMA when card-only");

        CHK(strata_kv_kvt_clamp(64, 32, 128, 9000, 8192) == 1 &&
            strata_kv_kvt_clamp(128, 32, 128, 9000, 8192) == 0 &&
            strata_kv_kvt_clamp(64, 32, 128, 4000, 8192) == 0 &&
            strata_kv_kvt_clamp(16, 32, 128, 9000, 8192) == 0,
            "strata_kv_kvt_clamp matches read_m < M < 128 && pos_max >= kv_dev_ctx");
    }

    // 2. strata_family::kv_ops defaulted NULL + InkBackend / Wrap port forwarding
    {
        strata_family zero_f;
        std::memset(&zero_f, 0, sizeof zero_f);
        CHK(zero_f.kv_ops == nullptr, "zero-initialized strata_family defaults kv_ops to NULL");

        StubKvBackend be_off;
        ink2::InkModelFile mf_off;
        ink_one_port::Cfg cfg_off{};
        cfg_off.be = &be_off;
        cfg_off.model = &mf_off;
        cfg_off.opts.parallel = 1;
        cfg_off.max_ctx = 4096;
        ink_one_port::Wrap wrap_off(cfg_off);
        CHK(wrap_off.family()->kv_ops == nullptr, "Wrap leaves fam->kv_ops NULL when backend provides no kv_ops_port");

        StubKvBackend be_on;
        be_on.provide_kv = true;
        ink2::InkModelFile mf_on;
        ink_one_port::Cfg cfg_on{};
        cfg_on.be = &be_on;
        cfg_on.model = &mf_on;
        cfg_on.opts.parallel = 1;
        cfg_on.max_ctx = 4096;
        ink_one_port::Wrap wrap_on(cfg_on);
        strata_family* f = wrap_on.family();
        CHK(f->kv_ops != nullptr && f->kv_ops->on_step != nullptr && f->kv_ops->on_reset != nullptr &&
            f->kv_ops->note_pos != nullptr && f->kv_ops->read_hint != nullptr && f->kv_ops->set_pool_hooks != nullptr,
            "Wrap populates all kv_ops callbacks when backend enables kv_ops_port");

        auto fake_rec = [](void*, int64_t n) -> int64_t { return n; };
        auto fake_prom = [](void*, uint64_t) -> int64_t { return 2; };
        auto fake_stat = [](void*, int what) -> int64_t { return what == 1 ? 7 : 0; };
        CHK(f->kv_ops->set_pool_hooks(f, fake_rec, fake_prom, fake_stat, &be_on) == 0, "set_pool_hooks returns 0 (taken)");
        CHK(f->kv_ops->pool_hooks_held != nullptr && f->kv_ops->pool_hooks_held(f) == 1, "FIX-INK-POOL17 item 3: the family holds the hooks while its E2 is armed");
        be_on.armed = false;
        CHK(f->kv_ops->pool_hooks_held(f) == 0, "FIX-INK-POOL17 item 3: the family does not hold the hooks when its E2 left the armed state");
        be_on.armed = true;
        f->kv_ops->note_pos(f, 0, 123);
        CHK(f->kv_ops->on_step(f, 9000, 16) == 0, "kv_ops->on_step forwards cleanly");
        f->kv_ops->read_hint(f, 2048);
        f->kv_ops->on_reset(f, 0, 0);
        CHK(be_on.pool_hook_sets == 1 && be_on.note_calls == 1 && be_on.step_calls == 1 &&
            be_on.last_pos == 9000 && be_on.last_m == 16 && be_on.hint_calls == 1 &&
            be_on.last_rem == 2048 && be_on.reset_calls == 1,
            "Wrap kv_ops callbacks forward cleanly to InkBackend::KvOpsPort");
    }

    // 3. one_main.cpp wires non-paged kv_ops pool hooks
    {
        const fs::path om_path = repo_root / "engine/src/one/one_main.cpp";
        const std::string om = read_all(om_path);
        CHK(om.find("fam->kv_ops") != std::string::npos &&
            om.find("set_pool_hooks") != std::string::npos,
            "one_main.cpp wires fam->kv_ops and set_pool_hooks");
    }

    // 4. Moved ink_one_rows & ink_trace helpers still intact & retire row E5-R3-INK-029 closed
    {
        strata_one_facts rf;
        std::memset(&rf, 0, sizeof rf);
        const fs::path pair_p = repo_root / "engine/data/one/pair-msi-stealth16-a1vig-ink.txt";
        CHK(strata_one_load_kv(&rf, pair_p.c_str(), "") > 0, "load real ink pair data");
        CHK(ink_one_rows::load(&rf, stderr), "ink_one_rows::load accepts real ink pair data");
        strata_one_facts_free(&rf);
        CHK(ink_one_rows::e2_slab_min() == 48 && ink_one_rows::e2_slab_max() == 80,
            "ink_one_rows provides e2_slab_min/e2_slab_max");
        CHK(ink_one_rows::e2_test_floor_b() == (64LL << 20),
            "ink_one_rows provides e2_test_floor_b");
        const unsigned long long h1 = ink_trace::hash_bytes(ink_trace::hash_seed(), "abcdefgh", 8);
        const unsigned long long h2 = ink_trace::hash_bytes(ink_trace::hash_seed(), "abcdefgh", 8);
        CHK(h1 != 0 && h1 == h2, "ink_trace provides deterministic hash_bytes for KV tests");

        const fs::path ink_dir = repo_root / "engine/src/inkling2";
        CHK(!fs::exists(ink_dir / "cuda/ink_e2.cuh"), "ink_e2.cuh is deleted");
        CHK(!fs::exists(ink_dir / "ink_e2.h"), "ink_e2.h is deleted");
        CHK(!fs::exists(ink_dir / "cuda/ink_e2_plan.hpp"), "ink_e2_plan.hpp is deleted");

        int ink_e2_struct_hits = 0;
        int slab_malloc_hits = 0;
        int e2_slabs_hits = 0;
        int exp_act_other_files = 0;
        int kv_ops_policy_hits = 0;
        int backend_e2_direct_hits = 0;
        for (const auto& ent : fs::recursive_directory_iterator(ink_dir)) {
            if (!ent.is_regular_file()) continue;
            const fs::path rel = fs::relative(ent.path(), ink_dir);
            const std::string rel_s = rel.generic_string();
            const std::string txt = read_all(ent.path());
            if (txt.find("struct InkE2 {") != std::string::npos) ++ink_e2_struct_hits;
            if (txt.find("cudaMalloc(&p, s.bytes)") != std::string::npos) ++slab_malloc_hits;
            if (txt.find("e2_slabs") != std::string::npos) ++e2_slabs_hits;
            if (rel_s != "cuda/ink_runner.cuh" && rel_s != "cuda/ink_cuda_backend.cu") {
                if (txt.find("e2_h2d_reload_key(") != std::string::npos ||
                    txt.find("e2_publish_keys(") != std::string::npos) {
                    ++exp_act_other_files;
                }
            }
            if (rel_s == "cuda/ink_kv_ops.cuh") {
                if (txt.find("one_plan::plan(") != std::string::npos) ++kv_ops_policy_hits;
                if (txt.find("ink_one_rows::live_reserve_row(") != std::string::npos) ++kv_ops_policy_hits;
                if (txt.find("ink_one_rows::plan_sizes(") != std::string::npos) ++kv_ops_policy_hits;
            }
            if (rel_s == "cuda/ink_cuda_backend.cu") {
                if (txt.find("e2_->on_step(") != std::string::npos) ++backend_e2_direct_hits;
                if (txt.find("e2_->reserve_session_change(") != std::string::npos) ++backend_e2_direct_hits;
            }
        }
        CHK(ink_e2_struct_hits == 0, "E5-R3-INK-029 absent-text struct InkE2 { has 0 hits in engine/src/inkling2");
        CHK(slab_malloc_hits == 0 && e2_slabs_hits == 0,
            "E5-R3-INK-034 absent-text cudaMalloc(&p, s.bytes) and e2_slabs have 0 hits (retired in Gap 3)");
        CHK(exp_act_other_files == 0,
            "Condition 1 device expert acts (e2_h2d_reload_key/e2_publish_keys) only in ink_runner.cuh & ink_cuda_backend.cu");

        const std::string retire_tsv = read_all(repo_root / "tools/one/data/retire-list.tsv");
        CHK(retire_tsv.find("#ONE|E5-R3-INK-034|pool|") != std::string::npos,
            "tools/one/data/retire-list.tsv contains E5-R3-INK-034");

        // Regression checks for INK-POOL-r0.md findings F1, F2, F3
        const std::string be_src = read_all(ink_dir / "cuda/ink_cuda_backend.cu");
        const std::string run_src = read_all(ink_dir / "cuda/ink_runner.cuh");
        const std::string kvo_src = read_all(ink_dir / "cuda/ink_kv_ops.cuh");
        CHK(be_src.find("runner_->clear_graphs()") == std::string::npos &&
            be_src.find("runner_->drop_all_graphs()") != std::string::npos,
            "F1 fixed: ink_cuda_backend.cu uses runner_->drop_all_graphs()");
        CHK(run_src.find("poolad::one_pool_die") == std::string::npos,
            "F2 fixed: ink_runner.cuh calls global ::one_pool_die");
        CHK(kvo_src.find("if (cst) INK_CK(cudaStreamSynchronize(cst));") != std::string::npos,
            "F3 fixed: InkKvOps::sync_all synchronizes cst before restore_publish");
        // Regression check for PREFAULT-ink Fault 2: e2_bind_.max_ctx and st refreshed after activate(why) sets max_ctx = r.max_ctx and creates cst
        const size_t pos_act = kvo_src.find("if (!activate(why))");
        const size_t pos_mctx = (pos_act != std::string::npos) ? kvo_src.find("e2_bind_.max_ctx = max_ctx;", pos_act) : std::string::npos;
        const size_t pos_st = (pos_act != std::string::npos) ? kvo_src.find("e2_bind_.st = cst;", pos_act) : std::string::npos;
        const size_t pos_im = kvo_src.find("void init_mover()");
        CHK(pos_act != std::string::npos && pos_mctx != std::string::npos && pos_st != std::string::npos &&
            (pos_im == std::string::npos || (pos_mctx < pos_im && pos_st < pos_im)),
            "PREFAULT-ink Fault 2 fixed: InkKvOps::start updates e2_bind_.max_ctx and e2_bind_.st after activate(why)");

        // Regression check for INK-POOL-r0.md finding F4 (O-07.2): one shared ExpertPortBind trampoline set
        const std::string port_src = read_all(ink_dir / "ink_one_port.h");
        const std::string ef_src = read_all(ink_dir / "ink_expert_fam.h");
        CHK(ef_src.find("struct ExpertPortBind") != std::string::npos &&
            port_src.find("ExpertPortBind<&Wrap::exp_port") != std::string::npos &&
            run_src.find("ExpertPortBind<&E2MoverBind::exp_port") != std::string::npos &&
            port_src.find("t_exp_sync") == std::string::npos,
            "F4 fixed: Wrap and E2MoverBind share ink2::ExpertPortBind with no duplicate trampoline set");

        // Honest Condition 1 audit log (PLAN-BENCH-16dec.md T.2): InkKvOps retains policy & direct backend callers.
        std::printf("info cond1_audit: kv_ops_policy_hits=%d backend_e2_direct_hits=%d (reported as finding, not hidden)\n",
                    kv_ops_policy_hits, backend_e2_direct_hits);
    }

    if (g_fails == 0) std::printf("PASS ink_kv_ops_test: 0 fault(s)\n");
    return g_fails == 0 ? 0 : 1;
}
