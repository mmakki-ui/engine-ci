// qwen4_family_step.cu - E4 unit Q-STEP (rulings desk/qwen4/plan/rulings/ESC-Q-MEM.md section 5 and ESC-Q-EXP.md section 4.4). ASD-STE100. Device calls and the 3 build symbols.
// CardDev: the card side of the Qwen4 family that is not a Q-MEM part (KvCard, HeadState: qwen4_family_mem.hpp) and not a Q-EXP part (ExpertSet, ExpertRunner: qwen4_family_exp.hpp). The host logic of CardOps is in
// qwen4_family_step.hpp (tested on the desk with a recording StepDevice). This file composes EXISTING parts of the Qwen4 folder, it writes no kernel and no new arithmetic:
//   the tensors        Qwen4Loader (qwen4_loader.hpp), bind_layer, bind_mtp, bind_head (qwen4_layer_bind.hpp, qwen4_mtp.cuh); a resolver uploads each tensor to the card
//   the trunk pass     Qwen4Hooks over BatchOps (the one segment per slot) over CudaTrunkOps (qwen4_hooks.hpp, qwen4_sched_batch.hpp, qwen4_trunk_ops.hpp); the layer loop of qwen4_trunk.cuh
//   the head           the final hyper-connection mixer (output_hc_*), the output norm, lm_head: the order of MtpRunner::run_segment (qwen4_mtp.cuh), on TrunkOps and CudaMtpPrims
//   the MTP block      MtpRunner and CudaMtpPrims (qwen4_mtp.cuh, qwen4_mtp.cu); its engine is the one that HeadState calls (qwen4_family_mem.hpp)
//   the IQ lane rows   register_all of the core (one/fmt/iq256/rows_iq256.hpp, FMT-FIX), then the check of the types of the file (first_missing_row of qwen4_lane_fmts.hpp: it reads the loader)
// The out rows (ESC-PORT-HOLES 2.1): a row with want 2 gets the card token (argmax_rows_f32 of qwen4_hc.cu, tie = the lowest index) and its finite flag (logits_nonfinite_rows of verify_kernels.cu); a row whose
// logits are not all finite, and each row with want 1, gets a HOST logits row (tok = -1), so the core applies its own rule finite_logits to it: the result is the same as on the host path.
// STATUS: NOT compiled by nvcc and NOT run (no nvcc and no card on the desk). g++ -fsyntax-only (tests/one/e4/Q-STEP.sh case K) checks the calls against the real headers and the CUDA stub.
// OWED ON THE BOX: the nvcc compile of this file and the run on the card (the E4 build job, the identity job q4-id-1 of the rehearsal of gate G3).
#define QWEN4_TRUNK_DEVICE 1
#define QWEN4_MTP_DEVICE 1
#include <cuda_runtime.h>   // Set CUDART_VERSION before the hub selects the graph API in host builds.
#include "qwen4/qwen4_family_step.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "one/core/one_admit.hpp"
#include "one/core/one_env.hpp"
#include "one/core/one_graph_cache.hpp"   // LEVER-MATRIX I-01 / ONE.sh R2: core CUDA graph cache
#include "one/core/one_graph_host_env.hpp"
#include "one/core/one_state.hpp"
#include "one/fmt/iq256/rows_iq256.hpp"
#include "qwen4/qwen4_lane_fmts.hpp"
#include "qwen4/qwen4_one_hub.hpp"   // TRACE-Q4: strata_ot_wait and strata_ot_launch_add (core/one_trace.hpp)
#include "qwen4/qwen4_ple.hpp"
#include "qwen4/qwen4_step_rows.hpp"   // L7: the host rule of the out rows (step_rows_pick)
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/verify_kernels.hpp"

// ---- the symbols of the build of the family (one_main.cpp:48-50) --------------------------------------------------------------------------------------------------------------------------------
strata_family* strata_one_family(void);
int strata_one_open_reader(const std::vector<std::string>& shards, strata_reader* out, std::string* why);
bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string* why);

namespace qwen4 {

void kv_card_set_stream(const KvCard* kv, void* stream);
void kv_card_set_io_stream(const KvCard* kv, void* stream);   // CFIX rank 4: the family stream of the image copies of KvCard::save_slot

namespace {

namespace K = strata::kernels;

inline constexpr const char* kGraphEnv = "STRATA_ONE_CUDA_GRAPH";
inline constexpr const char* kGraphFaultTag = "CUDA_GRAPH";

inline int graph_mode() {
    const char* s = strata::one::env::one(kGraphEnv);
    if (s == nullptr || s[0] == '\0' || std::strcmp(s, "0") == 0) return 0;
    if (std::strcmp(s, "1") == 0) return 1;
    strata::one::env::bad(kGraphEnv, s, "0 or 1");
}
inline bool graph_on() { return graph_mode() == 1; }

inline int graph_fault(const char* msg, bool exit_on_fault = true) {
    const char* text = (msg != nullptr && msg[0] != '\0') ? msg : "capture error";
    const int rc = strata_one_fault(stderr, kGraphFaultTag, text);
    std::fflush(stderr);
    if (exit_on_fault) strata_one_fatal_exit(2);
    return rc;
}

inline uint64_t graph_row_sig(const strata_fam_batch* b) {
    constexpr uint64_t kHashInit = 14695981039346656037ULL;
    constexpr uint64_t kHashMul = 1099511628211ULL;
    uint64_t h = kHashInit;
    auto mix = [&](uint64_t v) { h ^= v; h *= kHashMul; };
    if (b == nullptr || b->rows == nullptr) return h;
    for (int i = 0; i < b->n; ++i) {
        mix(static_cast<uint64_t>(static_cast<uint32_t>(b->rows[i].slot)));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(b->rows[i].want_logits)));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(b->rows[i].verify)));
    }
    return h;
}

class StepGraphCache {
public:
    using Api = ::one_graph_cache::CudaApi;

    bool exit_on_fault = true;

    ~StepGraphCache() { drop_all(); }

    void drop_all() {
        cache_.drop_all_graphs();
        metas_.clear();
    }
    size_t size() const { return cache_.graph_cache.size(); }
    int captures() const { return captures_; }
    int replays() const { return replays_; }

    template <class RestageFn>
    int step(strata_family* fam, const strata_fam_batch* batch, strata_fam_out* out, cudaStream_t st, int kv_fmt, RestageFn&& restage) {
        if (fam == nullptr || fam->step == nullptr) return graph_fault("missing family step port", exit_on_fault);
        if (batch == nullptr || out == nullptr || batch->rows == nullptr || batch->n < 1) return graph_fault("missing step batch or output", exit_on_fault);
        const int slot = batch->rows[0].slot;
        const uint64_t row_sig = graph_row_sig(batch);
        ::one_graph_cache::Key key{};
        key.M = batch->n;
        key.is_tree = batch->rows[0].verify != 0 ? 2 : 0;
        key.want_taps = batch->want_taps != 0 ? 1 : 0;
        key.kv_fp8 = kv_fmt;
        key.passes = batch->n_pass;
        key.gh = 0;

        for (size_t i = 0; i < cache_.graph_cache.size(); ++i) {
            if (!(cache_.graph_cache[i].key == key) || metas_[i].slot != slot || metas_[i].row_sig != row_sig) continue;
            std::string why;
            if (!restage(batch, &metas_[i].out_meta, &why))
                return graph_fault(("replay restage failed: " + why + " (the graph is kept; nothing was launched)").c_str(), exit_on_fault);
            if (!Api::launch(cache_.graph_cache[i].exec, st)) {
                Api::clear_error();
                ::one_graph_cache::drop_exec<Api>(cache_.graph_cache[i].exec);
                cache_.graph_cache.erase(cache_.graph_cache.begin() + static_cast<std::ptrdiff_t>(i));
                metas_.erase(metas_.begin() + static_cast<std::ptrdiff_t>(i));
                return graph_fault("replay failed: launch error (capture invalidated; no graph kept)", exit_on_fault);
            }
            ++replays_;
            *out = metas_[i].out_meta;
            return 0;
        }

        if (!Api::begin_capture(st)) {
            Api::clear_error();
            return graph_fault("begin_capture failed (no graph was made)", exit_on_fault);
        }
        std::memset(out, 0, sizeof(*out));
        const int fam_rc = fam->step(fam, batch, out);
        Api::Graph gr = nullptr;
        const bool end_ok = Api::end_capture(st, &gr);
        if (fam_rc != 0) {
            Api::clear_error();
            if (gr != nullptr) Api::destroy_graph(gr);
            return graph_fault(("family step failed during capture (rc=" + std::to_string(fam_rc) + "; no graph was made)").c_str(), exit_on_fault);
        }
        if (!end_ok || gr == nullptr) {
            Api::clear_error();
            if (gr != nullptr) Api::destroy_graph(gr);
            return graph_fault("end_capture failed (capture invalidated; no graph was made)", exit_on_fault);
        }
        Api::Exec ex = nullptr;
        if (!Api::instantiate(&ex, gr) || ex == nullptr) {
            Api::clear_error();
            Api::destroy_graph(gr);
            if (ex != nullptr) Api::destroy_exec(ex);
            return graph_fault("instantiate failed (capture invalidated; no graph was made)", exit_on_fault);
        }
        Api::destroy_graph(gr);
        if (!Api::launch(ex, st)) {
            Api::clear_error();
            Api::destroy_exec(ex);
            return graph_fault("initial launch failed (capture invalidated; no graph was made)", exit_on_fault);
        }
        ::one_graph_cache::Entry<Api::Exec> entry;
        entry.key = key;
        entry.exec = ex;
        cache_.graph_cache.push_back(entry);
        metas_.push_back(Meta{slot, row_sig, *out});
        ++captures_;
        return 0;
    }

private:
    struct Meta {
        int slot = 0;
        uint64_t row_sig = 0;
        strata_fam_out out_meta{};
    };
    ::one_graph_cache::Cache<Api> cache_;
    std::vector<Meta> metas_;
    int captures_ = 0;
    int replays_ = 0;
};

// The ONE loader of the run: strata_one_open_reader opens it, CardDev reads it (the form of the Seam of the Inkling2 build: the model file is opened before family.open).
Qwen4Loader& the_loader() { static Qwen4Loader L; return L; }
std::vector<std::string>& the_shards() { static std::vector<std::string> v; return v; }

bool resolve_rope_scaling(const TrunkDims& d, const strata_oc_facts* pf, const Qwen4Facts& mf, K::RopeScaling* out, std::string* why) {
    auto fail = [&](const std::string& s) { if (why != nullptr) *why = s; return false; };
    K::RopeScaling rs;
    if (d.rope_base > 1.0) rs.freq_base = d.rope_base;
    auto pick_str = [&](const char* mk1, const char* mk2, const char* pk1, const char* pk2) -> std::string {
        const char* p = pf != nullptr ? strata_oc_get(pf, pk1) : nullptr;
        if (p == nullptr && pf != nullptr && pk2 != nullptr) p = strata_oc_get(pf, pk2);
        if (p == nullptr && pf != nullptr) p = strata_oc_get(pf, mk1);
        if (p == nullptr && pf != nullptr && mk2 != nullptr) p = strata_oc_get(pf, mk2);
        if (p != nullptr && p[0] != '\0') return std::string(p);
        if (const std::string* s = mf.get(mk1 + 2)) return *s;
        if (mk2 != nullptr) if (const std::string* s = mf.get(mk2 + 2)) return *s;
        return std::string();
    };
    auto pick_dbl = [&](const char* mk1, const char* mk2, const char* pk1, const char* pk2, double* dst, bool* set_flag) -> bool {
        const std::string raw = pick_str(mk1, mk2, pk1, pk2);
        if (raw.empty()) return true;
        char* end = nullptr;
        const double v = std::strtod(raw.c_str(), &end);
        if (end == raw.c_str() || *end != '\0') return fail(std::string("bad rope scaling number '") + raw + "' for " + pk1);
        *dst = v;
        if (set_flag != nullptr) *set_flag = true;
        return true;
    };
    const std::string ty = pick_str("m.rope.scaling.type", "m.rope.scaling_type", "pair.rope.scaling_type", "pair.rope.scaling.type");
    if (!ty.empty()) {
        if (ty == "none") rs.type = K::RopeScalingType::None;
        else if (ty == "linear") rs.type = K::RopeScalingType::Linear;
        else if (ty == "yarn") rs.type = K::RopeScalingType::YaRN;
        else return fail("rope scaling type '" + ty + "' must be none, linear or yarn");
    }
    bool has_ext = false;
    if (!pick_dbl("m.rope.scaling.factor", "m.rope.scaling_factor", "pair.rope.scaling_factor", "pair.rope.scaling.factor", &rs.factor, nullptr) ||
        !pick_dbl("m.rope.scaling.freq_scale", "m.rope.scaling_freq_scale", "pair.rope.scaling_freq_scale", "pair.rope.scaling.freq_scale", &rs.freq_scale_in, nullptr) ||
        !pick_dbl("m.rope.scaling.original_context_length", "m.rope.scaling_orig_ctx", "pair.rope.scaling_orig_ctx", "pair.rope.scaling.orig_ctx", &rs.orig_ctx, nullptr) ||
        !pick_dbl("m.rope.scaling.yarn_ext_factor", "m.rope.scaling_ext_factor", "pair.rope.scaling_ext_factor", "pair.rope.scaling.ext_factor", &rs.ext_factor, &has_ext) ||
        !pick_dbl("m.rope.scaling.yarn_attn_factor", "m.rope.scaling_attn_factor", "pair.rope.scaling_attn_factor", "pair.rope.scaling.attn_factor", &rs.attn_factor, nullptr) ||
        !pick_dbl("m.rope.scaling.yarn_beta_fast", "m.rope.scaling_beta_fast", "pair.rope.scaling_beta_fast", "pair.rope.scaling.beta_fast", &rs.beta_fast, nullptr) ||
        !pick_dbl("m.rope.scaling.yarn_beta_slow", "m.rope.scaling_beta_slow", "pair.rope.scaling_beta_slow", "pair.rope.scaling.beta_slow", &rs.beta_slow, nullptr))
        return false;
    if (!has_ext) rs.ext_factor = (rs.type == K::RopeScalingType::YaRN) ? 1.0 : 0.0;
    if (rs.type == K::RopeScalingType::None) {
        const double base = rs.freq_base;
        rs = K::RopeScaling{};
        rs.freq_base = base;
    }
    if (const char* err = K::rope_scaling_invalid(rs)) return fail(std::string("rope scaling: ") + err);
    *out = rs;
    return true;
}

class CardDev : public StepDevice {
public:
    ~CardDev() override { release(); }

    int64_t snap_bytes(const K::QsaShapes& s) const override { return qsa_idx_snap_bytes(s); }
    int lane_fmt_of_type(int ggml_type) const override { return lane_fmts::row_id_of_type(ggml_type); }

    // ---- open_weights -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
    bool open_weights(const TrunkDims& d, const K::QsaShapes& shapes, int max_slots, std::string* why) override {
        release();
        (void) graph_mode();
        (void) ::one_graph_host::mode();
        struct Guard { CardDev* self; bool ok = false; ~Guard() { if (!ok) self->release(); } } guard{this};
        d_ = d; sh_ = shapes; max_slots_ = max_slots;
        const Qwen4Loader& L = the_loader();
        if (L.n_layers() < 1) return no(why, "the model file is not open (strata_one_open_reader ran no open)");
        if (!geometry_ok(d, strata::core::kCompiledGeometry, strata::core::kGeometryName, why)) return false;
        if (!state_size_ok(d, K::gdn_compiled_state_size(), why) || !conv_kernel_ok(d, K::gdn_compiled_conv_kernel(), why)) return false;
        if (!K::native_router_topk_supported((int) d.n_routed, (int) d.n_used))
            return no(why, "no router kernel for m.n_routed_experts " + std::to_string((long long) d.n_routed) + " and m.num_experts_per_tok " + std::to_string((long long) d.n_used));
        // the IQ lane rows of the core (FMT-FIX), then the check that each expert tensor of the file has one
        const strata_oc_facts* pf = strata_one_params_facts();
        const char* tt = pf != nullptr ? strata_oc_get(pf, "m.fmt.tensor_types") : nullptr;
        strata::one::cpu::iq256::register_all(stderr, tt != nullptr && std::strcmp(tt, "none") != 0 ? tt : nullptr);
        const std::string miss = lane_fmts::first_missing_row(L);
        if (!miss.empty()) return no(why, miss);
        if (cudaStreamCreate(&st_) != cudaSuccess) { cudaGetLastError(); return no(why, "cudaStreamCreate failed"); }
        // the tensors: a resolver uploads each one to the card (the expert tensors are not resolved: they stay in the mapped file)
        const Resolver res = [this](const strata::one::loader::OneTensorDesc& t) -> const void* {
            if (t.data == nullptr) return nullptr;
            void* p = nullptr;
            std::string w;
            if (!zalloc(&p, (int64_t) t.bytes, t.name.c_str(), &w)) return nullptr;
            if (cudaMemcpy(p, t.data, (size_t) t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { cudaGetLastError(); return nullptr; }
            return p;
        };
        const TypeOk tok = [](int t) { return trunk_ops_type_ok(t); };
        layers_.assign((size_t) d.n_trunk, LayerW());
        for (int il = 0; il < (int) d.n_trunk; ++il)
            if (!bind_layer(L, il, d, res, tok, &layers_[(size_t) il], why)) return false;
        if (d.drafter_layers > 0 && !bind_mtp(L, d, res, tok, &mtp_w_, why)) return false;
        exp_ptrs_.clear();
        for (const LayerW& l : layers_) exp_ptrs_.push_back(&l.f.exp);
        if (d.drafter_layers > 0) exp_ptrs_.push_back(&mtp_w_.layer.f.exp);
        // the head: the final hyper-connection mixer, the output norm (only when the file holds one: bind_out_norm), lm_head, the token table (the names of the old engine: src/core/layer.cpp:1402-1404)
        if (!glob(L, "output_hc_norm.weight", d.hc_dim(), 1, 2, res, &hc_norm_, why) || !glob(L, "output_hc_down.weight", d.hc_dim(), d.hc_low_rank, 1, res, &hc_down_, why) ||
            !glob(L, "output_hc_up.weight", d.hc_low_rank, d.hc_dim(), 1, res, &hc_up_, why) || !bind_out_norm(L, d, res, &out_norm_, why))
            return false;
        HeadTensor head;
        if (!bind_head(L, d, &head, why)) return false;
        hb_ = head_logits_init(d, head.host, head.bytes, stderr, why);
        if (hb_.weights == nullptr) return false;
        lm_head_ = Wt{hb_.weights, head.type, d.hidden, d.vocab, head.name};
        const ld::OneTensorDesc* emb = L.dir().find("token_embd.weight");
        if (emb == nullptr || emb->data == nullptr || emb->ndim != 2) return no(why, "tensor token_embd.weight is not in the model files (or not mapped)");
        if (!K::embed_type_supported(emb->native)) return no(why, "token_embd.weight has the GGUF type " + std::to_string(emb->native) + ": iq_embed_rows reads the i-quants, F16, and BF16 only (a host row reader for this type is owed)");
        embed_t_.name = emb->name; embed_t_.host = emb->data; embed_t_.bytes = (int64_t) emb->bytes; embed_t_.n_in = emb->shape[0]; embed_t_.n_rows = emb->shape[1]; embed_t_.type = emb->native;
        // the buffers of the trunk and of the MTP block, the state of each slot
        if (!trunk_state_alloc(d, &tb_, why)) return false;
        tb_ok_ = true;
        if (d.drafter_layers > 0) {
            if (!mtp_state_alloc(d, (int) d.m_forest_cap, max_slots, (int) d.m_forest_cap, &md_, why)) return false;
            md_ok_ = true;
        }
        if (!alloc_slot_state(why)) return false;
        // the PLE table (m.ple.layers): the geometry from the facts of the file, the I/O of the table from the RAM rows
        OpsInit in;
        in.dims = d; in.stream = st_;
        if (d.n_ple() > 0) {
            const ld::OneTensorDesc* pt = L.dir().find("per_layer_token_embd.weight");
            if (pt == nullptr || pt->ndim != 2) return no(why, "tensor per_layer_token_embd.weight is not in the model files");
            ple::PleGeometry geo;
            if (!ple::geometry_from_facts(L.facts(), (uint64_t) pt->shape[1], &geo, why)) return false;
            if (!ple::validate_geometry(geo.consts, geo.hidden_size, pt->bytes, why, pt->native,
                                        (int64_t) pt->shape[0] == (int64_t) K::ple_format_info(K::PleFormat::NVFP4).row_bytes_for(geo.consts.ple_head_dim) ? "nvfp4x16" : nullptr))
                return false;
            const K::PleIo io = ple::choose_ple_io((int64_t) pt->bytes, ple::avail_ram_bytes(pf), ple::min_floor_bytes(pf), 0);
            ple_geo_ = geo;
            ple_table_.reset(new K::PleTable());
            std::string e;
            if (!ple_table_->open(L.dir().file(pt->file_idx), e, ple::make_io_options(&ple_geo_.consts, io, ple::warm_from_env()))) return no(why, "PleTable::open: " + e);
            in.ple = ple_state_[0];
            in.ple_qn = tb_.ple_qn; in.ple_gated = tb_.ple_gated; in.ple_gate = tb_.ple_gate;
            in.ple_geom = ple_geo_.geom; in.ple_consts = ple_geo_.consts; in.ple_table = ple_table_.get();
        }
        // the ops: one QSA state for each QSA layer of the trunk and one for the MTP block (the real pointers come with bind_slot_state)
        const int n_qsa = (int) (n_qsa_layers(d) + d.drafter_layers);
        in.qsa.assign((size_t) n_qsa, QsaLayerState());
        const int kv_fmt_init = std::max(0, strata_kv_fmt(strata_one_env("STRATA_ONE_KV_FMT"), nullptr));
        for (QsaLayerState& q : in.qsa) { q.shapes = shapes; q.fmt = kv_fmt_init; }
        in.gdn = gdn_[0];
        in.gdn_h = tb_.gdn_h;
        K::RopeScaling rs;
        if (!resolve_rope_scaling(d, pf, L.facts(), &rs, why)) return false;
        K::rope_scaling_set(rs);
        in.scaling = K::rope_scaling();
        double bs_row = 0.0;
        in.batch_slots = pf != nullptr && strata_oc_get_dbl(pf, "pair.serve.batch_slots", &bs_row) && bs_row > 0.0;
        double gc_row = 0.0;
        in.gdn_commit_batched = pf != nullptr && strata_oc_get_dbl(pf, "pair.serve.gdn_commit_batched", &gc_row) && gc_row > 0.0;
        // pair.serve.prefill_fast (O-08.1): 0 = the per-token GDN read of the old binary (default, also with no row); 1 = the fast read. The switch STRATA_Q4_PREFILL_FAST overrides the row.
        double pff_row = 0.0;
        if (pf != nullptr && strata_oc_get(pf, "pair.serve.prefill_fast") != nullptr) {
            if (!strata_oc_get_dbl(pf, "pair.serve.prefill_fast", &pff_row) || (pff_row != 0.0 && pff_row != 1.0)) return no(why, "pair.serve.prefill_fast is not 0 or 1");
        }
        in.prefill_fast = pff_row == 1.0;
        ops_.reset(new CudaTrunkOps(in));
        if (!ops_->init(why)) return false;
        be_.reset(new CudaMoeBackend(d, exp_ptrs_, st_, in.prefill_fast));
        if (!be_->init(why)) return false;
        guard.ok = true;
        return true;
    }
    std::vector<const ExpertW*> expert_layers() const override { return exp_ptrs_; }
    std::vector<std::string> model_files() const override {   // (unit U4) the files of the loader, in the order of ExpertW::file
        const ld::OneTensorDir& dir = the_loader().dir();
        std::vector<std::string> f;
        for (size_t i = 0; i < dir.file_count(); ++i) f.push_back(dir.file((int) i));
        return f;
    }
    MoeBackend* moe_backend() override { return be_.get(); }
    // The lane of the core: the workers pinned to the P-cores of the PC (core/one_lane.hpp init_pool, lifted from the old lane module of this family: FMT unit).
    bool lane_start(std::string* why) override {
        const strata_oc_facts* pf = strata_one_params_facts();
        strata::one::lane::Lane* l = strata::one::lane::init_pool(pf, strata::one::one_cpu_list(strata::one::lane::pcore_text(pf)), stderr);
        lane_threads_ = l != nullptr ? l->threads() : 1;
        (void) why;
        return true;
    }
    int lane_threads() const override { return lane_threads_; }
    bool probe_bufs(int n_tok, const std::vector<int32_t>& ids, ProbeBufs* out, std::string* why) override {
        if (n_tok < 1 || n_tok > d_.m_forest_cap || ids.size() != (size_t) n_tok * (size_t) d_.n_used)
            return no(why, "probe_bufs: bad token or id count");
        const size_t xb = (size_t) n_tok * (size_t) d_.hidden * sizeof(float);
        const size_t pb = (size_t) n_tok * (size_t) d_.n_used * (size_t) d_.hidden * sizeof(float);
        const size_t ib = ids.size() * sizeof(int32_t);
        if (n_tok > probe_cap_tok_) {
            probe_free();
            if (cudaMalloc(reinterpret_cast<void**>(&probe_x_), xb) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&probe_parts_), pb) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&probe_ids_), ib) != cudaSuccess) {
                cudaGetLastError();
                probe_free();
                return no(why, "probe_bufs: cudaMalloc failed");
            }
            probe_cap_tok_ = n_tok;
        }
        if (cudaMemsetAsync(probe_x_, 0, xb, st_) != cudaSuccess ||
            cudaMemsetAsync(probe_parts_, 0, pb, st_) != cudaSuccess ||
            cudaMemcpyAsync(probe_ids_, ids.data(), ib, cudaMemcpyHostToDevice, st_) != cudaSuccess ||
            strata_ot_wait([&] { return cudaStreamSynchronize(st_); }) != cudaSuccess) {
            cudaGetLastError();
            return no(why, "probe_bufs: stream copy or wait failed");
        }
        out->x = probe_x_; out->parts = probe_parts_; out->ids_dev = probe_ids_;
        return true;
    }
    void probe_free() override {
        if (probe_x_ != nullptr) { cudaFree(probe_x_); probe_x_ = nullptr; }
        if (probe_parts_ != nullptr) { cudaFree(probe_parts_); probe_parts_ = nullptr; }
        if (probe_ids_ != nullptr) { cudaFree(probe_ids_); probe_ids_ = nullptr; }
        probe_cap_tok_ = 0;
    }

    // ---- open_trunk: the hooks, the batch ops, the MTP engine --------------------------------------------------------------------------------------------------------------------------------
    bool open_trunk(MoeRunner& moe, const KvCard& kv, std::string* why) override {
        if (!ops_) return no(why, "open_trunk before open_weights");
        kv_ = &kv;
        kv_card_set_io_stream(kv_, st_);
        kv_stream_kv_ = nullptr;   // a new card object: the stream is set again at the next step
        const int64_t M = d_.batch_cap(), MF = d_.m_forest_cap;
        void *scratch = nullptr, *head_in = nullptr, *emb = nullptr, *tok = nullptr, *rdev = nullptr, *fdev = nullptr;
        if (!zalloc(&scratch, hook_scratch_floats(d_) * (int64_t) sizeof(float), "hook scratch", why) || !zalloc(&head_in, M * d_.hidden * (int64_t) sizeof(float), "head input", why) ||
            !zalloc(&emb, M * d_.hidden * (int64_t) sizeof(float), "trunk embed", why) ||
            !zalloc(&tok, M * (int64_t) sizeof(int32_t), "token ids", why) || !zalloc(&rdev, M * (int64_t) sizeof(int32_t), "card tokens", why) ||
            !zalloc(&fdev, M * (int64_t) K::kNonfiniteBlocks * (int64_t) sizeof(uint32_t), "finite flags", why))
            return false;
        res_dev_ = static_cast<int32_t*>(rdev);
        flags_dev_ = static_cast<uint32_t*>(fdev);
        // L7: the pinned host buffers of the pass (the async copies read and write them; the family step holds no host wait). Fixed addresses: a graph replay uses the same ones.
        void *stg = nullptr, *tph = nullptr, *fph = nullptr;
        if (!halloc(&stg, M * (int64_t) sizeof(int32_t), "pinned token stage", why) || !halloc(&tph, M * (int64_t) sizeof(int32_t), "pinned card tokens", why) ||
            !halloc(&fph, M * (int64_t) K::kNonfiniteBlocks * (int64_t) sizeof(uint32_t), "pinned finite flags", why))
            return false;
        tok_stage_ = static_cast<int32_t*>(stg);
        tok_pin_ = static_cast<int32_t*>(tph);
        flag_pin_ = static_cast<uint32_t*>(fph);
        hs_ = hook_scratch_carve(d_, static_cast<float*>(scratch));
        head_in_ = static_cast<float*>(head_in);
        emb_dev_ = static_cast<float*>(emb);
        tok_dev_ = static_cast<int32_t*>(tok);
        hcb_.R = tb_.hc_stream; hcb_.xn = tb_.hc_xn; hcb_.lo = tb_.hc_lo; hcb_.inject = tb_.hc_inject; hcb_.mixed = tb_.hc_mixed;
        // The MTP block has its OWN stream buffers: the tap rows of a pass are rows of the trunk stream R, and the head KV catch-up of chain_observe runs while the loop still reads them
        // (the MTP run writes the stream rows 0 .. n - 1 of its R). The scratch of the hooks is shared: the trunk pass and the MTP runs never overlap.
        TrunkDims d_mtp = d_;
        d_mtp.step_cap = 0;
        const TrunkPlan tp = trunk_plan(d_mtp);
        void *mr = nullptr, *mx = nullptr, *ml = nullptr, *mi = nullptr, *mm = nullptr;
        if (!zalloc(&mr, tp.hc_stream_b, "MTP stream", why) || !zalloc(&mx, tp.hc_xn_b, "MTP normed stream", why) || !zalloc(&ml, tp.hc_lo_b, "MTP low rank", why) ||
            !zalloc(&mi, tp.hc_inject_b, "MTP inject", why) || !zalloc(&mm, tp.hc_mixed_b, "MTP mixed", why))
            return false;
        hcm_.R = static_cast<float*>(mr); hcm_.xn = static_cast<float*>(mx); hcm_.lo = static_cast<float*>(ml); hcm_.inject = static_cast<float*>(mi); hcm_.mixed = static_cast<float*>(mm);
        const BatchOps::BindFn bind = [this](int slot, std::string* w) { return bind_slot(slot, w); };
        bops_.reset(new BatchOps(*ops_, d_, bind));
        hooks_.reset(new Qwen4Hooks(d_, *bops_, moe, layers_, hs_, hcb_));
        CudaMtpPrims::Init pi;
        pi.ops = ops_.get(); pi.embed = &embed_t_; pi.eps = (float) d_.rms_eps; pi.hidden = d_.hidden; pi.tok_dev = tok_dev_; pi.stream = st_; pi.bind = bind;
        prims_.reset(new CudaMtpPrims(pi));
        if (d_.drafter_layers > 0)
            mtp_.reset(new MtpRunner(d_, (int) MF, max_slots_, (int) MF, *ops_, moe, *prims_, mtp_w_, out_norm_, lm_head_, md_.bufs, hs_, hcm_));
        return true;
    }
    MtpEngine* mtp_engine() override { return mtp_.get(); }
    void close() override { release(); }

    // ---- the state of a slot ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
    bool slot_clear(int slot, std::string* why) override {
        if (slot < 0 || slot >= max_slots_) return no(why, "slot " + std::to_string(slot) + " is outside the card state");
        const TrunkPlan p = trunk_plan(d_);
        for (const GdnLayerState& g : gdn_[(size_t) slot]) {
            if (cudaMemsetAsync(g.conv_hist, 0, (size_t) p.gdn_conv_hist_b, st_) != cudaSuccess || cudaMemsetAsync(g.state, 0, (size_t) p.gdn_state_b, st_) != cudaSuccess) { cudaGetLastError(); return no(why, "the clear of the GDN state failed"); }
        }
        for (const PleLayerState& s : ple_state_[(size_t) slot])
            if (cudaMemsetAsync(s.hist, 0, (size_t) p.ple_hist_b, st_) != cudaSuccess) { cudaGetLastError(); return no(why, "the clear of the PLE history failed"); }
        if (strata_ot_wait([&] { return cudaStreamSynchronize(st_); }) != cudaSuccess) { cudaGetLastError(); return no(why, "the wait for the clear of the slot state failed"); }
        return true;
    }
    bool slot_save(int slot, void* dst, size_t cap, size_t* used, std::string* why) override {
        if (slot < 0 || slot >= max_slots_ || dst == nullptr || used == nullptr) return no(why, "slot_save: bad slot or output buffer");
        const TrunkPlan p = trunk_plan(d_);
        const size_t n_gdn = gdn_[(size_t) slot].size(), n_ple = ple_state_[(size_t) slot].size();
        const int64_t F = (int64_t) sizeof(float), H = d_.hc_dim(), W = d_.m_forest_cap;
        const size_t head_b = md_ok_ ? (size_t) ((W + 2) * H * F) : 0;
        const size_t need = n_gdn * (size_t) (p.gdn_conv_hist_b + p.gdn_state_b) + n_ple * (size_t) p.ple_hist_b + head_b;
        if (need > cap) return no(why, "slot_save: state exceeds image buffer");
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t off = 0;
        for (const GdnLayerState& g : gdn_[(size_t) slot]) {
            if (cudaMemcpyAsync(out + off, g.conv_hist, (size_t) p.gdn_conv_hist_b, cudaMemcpyDeviceToHost, st_) != cudaSuccess) { cudaGetLastError(); return no(why, "slot_save: GDN conv copy failed"); }
            off += (size_t) p.gdn_conv_hist_b;
            if (cudaMemcpyAsync(out + off, g.state, (size_t) p.gdn_state_b, cudaMemcpyDeviceToHost, st_) != cudaSuccess) { cudaGetLastError(); return no(why, "slot_save: GDN state copy failed"); }
            off += (size_t) p.gdn_state_b;
        }
        for (const PleLayerState& s : ple_state_[(size_t) slot]) {
            if (cudaMemcpyAsync(out + off, s.hist, (size_t) p.ple_hist_b, cudaMemcpyDeviceToHost, st_) != cudaSuccess) { cudaGetLastError(); return no(why, "slot_save: PLE history copy failed"); }
            off += (size_t) p.ple_hist_b;
        }
        if (md_ok_) {
            const size_t win_b = (size_t) (W * H * F), vec_b = (size_t) (H * F);
            if (cudaMemcpyAsync(out + off, md_.bufs.tap_win + (int64_t) slot * W * H, win_b, cudaMemcpyDeviceToHost, st_) != cudaSuccess ||
                cudaMemcpyAsync(out + off + win_b, md_.bufs.chain + (int64_t) slot * H, vec_b, cudaMemcpyDeviceToHost, st_) != cudaSuccess ||
                cudaMemcpyAsync(out + off + win_b + vec_b, md_.bufs.prev + (int64_t) slot * H, vec_b, cudaMemcpyDeviceToHost, st_) != cudaSuccess) {
                cudaGetLastError(); return no(why, "slot_save: MTP head copy failed");
            }
            off += head_b;
        }
        if (strata_ot_wait([&] { return cudaStreamSynchronize(st_); }) != cudaSuccess) { cudaGetLastError(); return no(why, "slot_save: sync failed"); }
        *used = off;
        return true;
    }
    bool slot_restore(int slot, const void* src, size_t n, std::string* why) override {
        if (slot < 0 || slot >= max_slots_ || src == nullptr) return no(why, "slot_restore: bad slot or input buffer");
        const TrunkPlan p = trunk_plan(d_);
        const size_t n_gdn = gdn_[(size_t) slot].size(), n_ple = ple_state_[(size_t) slot].size();
        const int64_t F = (int64_t) sizeof(float), H = d_.hc_dim(), W = d_.m_forest_cap;
        const size_t head_b = md_ok_ ? (size_t) ((W + 2) * H * F) : 0;
        const size_t need = n_gdn * (size_t) (p.gdn_conv_hist_b + p.gdn_state_b) + n_ple * (size_t) p.ple_hist_b + head_b;
        if (n != need) return no(why, "slot_restore: device image size mismatch");
        const uint8_t* in = static_cast<const uint8_t*>(src);
        size_t off = 0;
        for (const GdnLayerState& g : gdn_[(size_t) slot]) {
            if (cudaMemcpyAsync(g.conv_hist, in + off, (size_t) p.gdn_conv_hist_b, cudaMemcpyHostToDevice, st_) != cudaSuccess) { cudaGetLastError(); return no(why, "slot_restore: GDN conv copy failed"); }
            off += (size_t) p.gdn_conv_hist_b;
            if (cudaMemcpyAsync(g.state, in + off, (size_t) p.gdn_state_b, cudaMemcpyHostToDevice, st_) != cudaSuccess) { cudaGetLastError(); return no(why, "slot_restore: GDN state copy failed"); }
            off += (size_t) p.gdn_state_b;
            if (g.keep != nullptr && cudaMemsetAsync(g.keep, 0, (size_t) p.gdn_keep_b, st_) != cudaSuccess) { cudaGetLastError(); return no(why, "slot_restore: GDN keep clear failed"); }
        }
        for (const PleLayerState& s : ple_state_[(size_t) slot]) {
            if (cudaMemcpyAsync(s.hist, in + off, (size_t) p.ple_hist_b, cudaMemcpyHostToDevice, st_) != cudaSuccess) { cudaGetLastError(); return no(why, "slot_restore: PLE history copy failed"); }
            off += (size_t) p.ple_hist_b;
            if (s.snap != nullptr && cudaMemsetAsync(s.snap, 0, (size_t) p.ple_snap_b, st_) != cudaSuccess) { cudaGetLastError(); return no(why, "slot_restore: PLE snap clear failed"); }
        }
        if (md_ok_) {
            const size_t win_b = (size_t) (W * H * F), vec_b = (size_t) (H * F);
            if (cudaMemcpyAsync(md_.bufs.tap_win + (int64_t) slot * W * H, in + off, win_b, cudaMemcpyHostToDevice, st_) != cudaSuccess ||
                cudaMemcpyAsync(md_.bufs.chain + (int64_t) slot * H, in + off + win_b, vec_b, cudaMemcpyHostToDevice, st_) != cudaSuccess ||
                cudaMemcpyAsync(md_.bufs.prev + (int64_t) slot * H, in + off + win_b + vec_b, vec_b, cudaMemcpyHostToDevice, st_) != cudaSuccess) {
                cudaGetLastError(); return no(why, "slot_restore: MTP head copy failed");
            }
            off += head_b;
        }
        if (strata_ot_wait([&] { return cudaStreamSynchronize(st_); }) != cudaSuccess) { cudaGetLastError(); return no(why, "slot_restore: sync failed"); }
        return true;
    }

    // ---- one pass of the trunk ---------------------------------------------------------------------------------------------------------------------------------------------------------------
    bool stage_trunk_tokens(const int32_t* tok, int n, std::string* why) {
        if (embed_t_.host == nullptr || tok_dev_ == nullptr || tok_stage_ == nullptr || n < 1 || n > d_.batch_cap())
            return no(why, "embed: no table, no pinned token stage, or bad token count");
        if (!K::embed_type_supported(embed_t_.type))
            return no(why, "embed: token_embd has unsupported GGUF type " + std::to_string(embed_t_.type));
        if (embed_t_.n_in != d_.hidden)
            return no(why, "embed: the row of token_embd is not m.hidden_size values");
        for (int i = 0; i < n; ++i)
            if (tok[i] < 0 || tok[i] >= embed_t_.n_rows)
                return no(why, "embed: token " + std::to_string(tok[i]) + " is outside the table");
        std::memcpy(tok_stage_, tok, (size_t) n * sizeof(int32_t));
        return true;
    }
    bool embed_trunk_pinned(const int32_t* tok, int n, float* emb, std::string* why) {
        if (!stage_trunk_tokens(tok, n, why)) return false;
        if (cudaMemcpyAsync(tok_dev_, tok_stage_, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, st_) != cudaSuccess) {
            cudaGetLastError();
            return no(why, "embed: the async copy of the token ids failed");
        }
        K::iq_embed_rows(embed_t_.type, embed_t_.host, K::iq_row_bytes(embed_t_.type, embed_t_.n_in), tok_dev_, n, embed_t_.n_in, emb, st_);
        if (cudaGetLastError() != cudaSuccess) return no(why, "embed: iq_embed_rows failed");
        return true;
    }
    bool trunk_pass(const BatchPlan& plan, const std::vector<int32_t>& row_tok, const std::vector<int32_t>& ple_prev, const std::vector<int>& row_want, bool want_taps, StepResult* res, std::string* why) override {
        if (!hooks_ || plan.segs.empty()) return no(why, "trunk_pass before open_trunk, or no segment");
        const int n = plan.m_total;
        plan_ = plan;
        std::string w;
        if (graph_scope_) {
            // L7: a captured step (the data row STRATA_ONE_CUDA_GRAPH=1): this pass holds NO host wait. The page table copy (KvCard::sync_slot), the token copy (embed_trunk_pinned) and the copies of the
            // out rows are async on st_. The ONE wait of the step is CardDev::step_finish, which Build::card_step calls after the family step, outside any capture.
            pend_ = Pend();
            pend_.live = true;
            if (!embed_trunk_pinned(row_tok.data(), n, emb_dev_, &w)) return no(why, w);
            K::broadcast_streams(emb_dev_, hcb_.R, d_.hidden, (int) d_.hc_count, n, st_);
            if (!trunk_layers_head(n, row_tok, ple_prev, &w)) return no(why, w);
            int n_out = 0, n_tok_rows = 0;
            for (int v : row_want) { n_out += v != 0 ? 1 : 0; n_tok_rows += v == STRATA_FAM_WANT_TOKEN ? 1 : 0; }
            if (n_tok_rows > 0) {
                argmax_rows_f32(hb_.logits, n, (int) d_.vocab, res_dev_, st_);
                K::logits_nonfinite_rows(hb_.logits, n, (int) d_.vocab, flags_dev_, st_);
                if (cudaMemcpyAsync(tok_pin_, res_dev_, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost, st_) != cudaSuccess ||
                    cudaMemcpyAsync(flag_pin_, flags_dev_, (size_t) n * (size_t) K::kNonfiniteBlocks * sizeof(uint32_t), cudaMemcpyDeviceToHost, st_) != cudaSuccess) {
                    cudaGetLastError();
                    return no(why, "the copy of the card tokens and the finite flags to the host failed");
                }
            }
            rows_open(row_want, n_out, n_tok_rows, want_taps, res);
        } else {
            // The plain step (the default row STRATA_ONE_CUDA_GRAPH=0): the blocking copies and the waits of the Qwen4 trace T3 (TRACE-Q4 R1 and R3).
            // 1. the embedding rows, broadcast to the hc streams (the first token of a sequence: src/core/session.cpp:155-156)
            if (!prims_->embed(row_tok.data(), n, emb_dev_, &w)) return no(why, w);
            K::broadcast_streams(emb_dev_, hcb_.R, d_.hidden, (int) d_.hc_count, n, st_);
            if (!trunk_layers_head(n, row_tok, ple_prev, &w)) return no(why, w);
            // 4. the out rows. A row with want 2: the card token and the flag "all values finite". The flag is the check of the card over the WHOLE row; the core rule (finite_logits) checks a sample of it, so a
            //    row that the card calls finite is finite for the core too, and a row that the card does not call finite goes to the core as a host row (tok = -1): its rule decides, as on the host path.
            int n_out = 0, n_tok_rows = 0;
            for (int v : row_want) { n_out += v != 0 ? 1 : 0; n_tok_rows += v == STRATA_FAM_WANT_TOKEN ? 1 : 0; }
            std::vector<int32_t> tok_h((size_t) n, -1);
            std::vector<uint32_t> flag_h((size_t) n * (size_t) K::kNonfiniteBlocks, 0u);
            if (n_tok_rows > 0) {
                argmax_rows_f32(hb_.logits, n, (int) d_.vocab, res_dev_, st_);
                K::logits_nonfinite_rows(hb_.logits, n, (int) d_.vocab, flags_dev_, st_);
                if (cudaMemcpyAsync(tok_h.data(), res_dev_, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost, st_) != cudaSuccess ||
                    cudaMemcpyAsync(flag_h.data(), flags_dev_, flag_h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, st_) != cudaSuccess || strata_ot_wait([&] { return cudaStreamSynchronize(st_); }) != cudaSuccess) {
                    cudaGetLastError();
                    return no(why, "the copy of the card tokens and the finite flags to the host failed");
                }
            }
            res->logits.assign((size_t) n_out * (size_t) d_.vocab, 0.0f);
            res->tok.assign(n_tok_rows > 0 ? (size_t) n_out : 0, -1);
            res->finite.assign(n_tok_rows > 0 ? (size_t) n_out : 0, 0);
            std::vector<HostRow> host_rows;
            step_rows_pick(row_want, STRATA_FAM_WANT_TOKEN, K::kNonfiniteBlocks, tok_h.data(), flag_h.data(), res->tok.data(), res->finite.data(), &host_rows);
            for (const HostRow& h : host_rows) {
                if (cudaMemcpyAsync(res->logits.data() + (size_t) h.k * (size_t) d_.vocab, hb_.logits + (int64_t) h.i * d_.vocab, (size_t) d_.vocab * sizeof(float), cudaMemcpyDeviceToHost, st_) != cudaSuccess) {
                    cudaGetLastError();
                    return no(why, "the copy of a logits row to the host failed");
                }
            }
            if (!host_rows.empty()) {
                if (strata_ot_wait([&] { return cudaStreamSynchronize(st_); }) != cudaSuccess) { cudaGetLastError(); return no(why, "the wait for the logits rows failed"); }
            }
            res->taps = want_taps ? hcb_.R : nullptr;
        }
        strata_ot_launch_add(ops_->take_calls() + be_->take_calls());   // TRACE-Q4: the device calls since the last feed; the step record of the core takes the difference
        return true;
    }
    // Steps 2 and 3 of trunk_pass (both forms): the layers, then the head (the final mixer, the output norm, lm_head). The tap rows are the stream after the last layer: read BEFORE the mixer (it does not write R).
    bool trunk_layers_head(int n, const std::vector<int32_t>& row_tok, const std::vector<int32_t>& ple_prev, std::string* w) {
        bops_->set_plan(&plan_);
        hooks_->begin_step(n, (int32_t) plan_.segs[0].pos0, plan_.segs[0].p0);
        if (!bops_->ok()) return no(w, bops_->why());
        if (!hooks_->stage_ple(row_tok.data(), ple_prev.empty() ? nullptr : ple_prev.data(), n)) return no(w, hooks_->why());
        std::string e;
        if (!trunk_layer_loop(d_, *hooks_, n, &e)) return no(w, e + (hooks_->why().empty() ? "" : ": " + hooks_->why()));
        if (!bops_->ok()) { e = bops_->why(); bops_->clear_fault(); return no(w, e); }
        HcArgs a;
        a.n_tok = n; a.hidden = (int) d_.hidden; a.hc = (int) d_.hc_count; a.low_rank = (int) d_.hc_low_rank; a.eps = (float) d_.rms_eps;
        a.R = hcb_.R; a.w_norm = static_cast<const float*>(hc_norm_.p); a.w_down = static_cast<const uint16_t*>(hc_down_.p); a.w_up = static_cast<const uint16_t*>(hc_up_.p);
        a.w_inject = nullptr; a.xn = hcb_.xn; a.lo = hcb_.lo; a.mixed = hcb_.mixed; a.inject = nullptr;
        ops_->hc_read(a);
        const float* head_x = hcb_.mixed;   // no output_norm in the file: the mixer is the output norm
        if (out_norm_.ok()) { prims_->rms_norm_streams(hcb_.mixed, out_norm_, head_in_, n, 1, (int) d_.hidden); head_x = head_in_; }
        ops_->matmul(lm_head_, head_x, hb_.logits, n);
        return true;
    }
    // L7b GRAPH-REPLAY: the host half of trunk_pass for a replay. Writes fixed pinned stages without launching trunk kernels or waiting.
    bool replay_stage(const BatchPlan& plan, const std::vector<int32_t>& row_tok, const std::vector<int32_t>& ple_prev, const std::vector<int>& row_want, bool want_taps, StepResult* res, std::string* why) override {
        if (!hooks_ || plan.segs.empty()) return no(why, "replay_stage before open_trunk, or no segment");
        const int n = plan.m_total;
        plan_ = plan;
        std::string w;
        pend_ = Pend();
        pend_.live = true;
        if (!stage_trunk_tokens(row_tok.data(), n, &w)) return no(why, w);
        bops_->set_plan(&plan_);
        hooks_->begin_step(n, (int32_t) plan_.segs[0].pos0, plan_.segs[0].p0);
        if (!bops_->ok()) return no(why, bops_->why());
        if (!hooks_->stage_ple(row_tok.data(), ple_prev.empty() ? nullptr : ple_prev.data(), n)) return no(why, hooks_->why());
        int n_out = 0, n_tok_rows = 0;
        for (int v : row_want) { n_out += v != 0 ? 1 : 0; n_tok_rows += v == STRATA_FAM_WANT_TOKEN ? 1 : 0; }
        rows_open(row_want, n_out, n_tok_rows, want_taps, res);
        (void) (ops_->take_calls() + be_->take_calls());
        return true;
    }
    void rows_open(const std::vector<int>& row_want, int n_out, int n_tok_rows, bool want_taps, StepResult* res) {
        res->logits.assign((size_t) n_out * (size_t) d_.vocab, 0.0f);
        res->tok.assign(n_tok_rows > 0 ? (size_t) n_out : 0, -1);
        res->finite.assign(n_tok_rows > 0 ? (size_t) n_out : 0, 0);
        pend_.res = res; pend_.row_want = row_want; pend_.ok = true;
        res->taps = want_taps ? hcb_.R : nullptr;
    }
    // L7/L7b: Build::card_step sets the scope around a captured or replayed step (the data row STRATA_ONE_CUDA_GRAPH=1) and clears it after. Off: the plain step of the Qwen4 trace T3.
    void set_graph_scope(bool on) {
        graph_scope_ = on;
        if (ops_) ops_->set_graph_scope(on);
        // KvCard::sync_slot: async on st_ only in the graph scope, else the blocking copy. The call hashes into a map: it runs only when the stream changes (unit Q4HOT).
        void* const want = on ? (void*) st_ : nullptr;
        if (kv_ != nullptr && (kv_stream_kv_ != kv_ || kv_stream_set_ != want)) {
            kv_card_set_stream(kv_, want);
            kv_stream_kv_ = kv_;
            kv_stream_set_ = want;
        }
    }
    // The switch STRATA_ONE_CUDA_GRAPH, read at the first step of a load and kept until the next release() (the registry scan of each step is gone).
    bool graph_enabled() {
        if (graph_mode_ < 0) graph_mode_ = graph_on() ? 1 : 0;
        return graph_mode_ == 1;
    }
    bool commit_slot(int slot, int n_keep, std::string* why) override {
        if (!bops_) return no(why, "commit before open_trunk");
        return bops_->commit_slot(slot, n_keep, why);
    }
    void* card_stream() const override { return st_; }
    cudaStream_t stream() const { return st_; }
    StepGraphCache& step_graph() { return step_graph_; }
    // L7: the ONE host wait of a step, outside capture. Waits for st_, assigns card tokens via step_rows_pick, and copies any host logits rows.
    bool step_finish(std::string* why) override {
        if (!pend_.live) return true;
        const Pend p = pend_;
        pend_ = Pend();
        if (strata_ot_wait([&] { return cudaStreamSynchronize(st_); }) != cudaSuccess) { cudaGetLastError(); return no(why, "the wait for the step failed"); }
        if (!p.ok || p.res == nullptr) return true;
        std::vector<HostRow> host_rows;
        step_rows_pick(p.row_want, STRATA_FAM_WANT_TOKEN, K::kNonfiniteBlocks, tok_pin_, flag_pin_, p.res->tok.data(), p.res->finite.data(), &host_rows);
        for (const HostRow& h : host_rows) {
            if (cudaMemcpyAsync(p.res->logits.data() + (size_t) h.k * (size_t) d_.vocab, hb_.logits + (int64_t) h.i * d_.vocab, (size_t) d_.vocab * sizeof(float), cudaMemcpyDeviceToHost, st_) != cudaSuccess) {
                cudaGetLastError();
                return no(why, "the copy of a logits row to the host failed");
            }
        }
        if (!host_rows.empty() && strata_ot_wait([&] { return cudaStreamSynchronize(st_); }) != cudaSuccess) { cudaGetLastError(); return no(why, "the wait for the logits rows failed"); }
        return true;
    }

    // The scratch bytes of KvCard (the 3 shared arrays): the card room that strata_one_dev_read leaves for bind_kv. The same function as KvCard::open (kv_scratch, qwen4_family_mem.hpp).
    int64_t kv_scratch_bytes(int64_t max_ctx) const {
        if (sh_.idx_block < 1 || max_ctx < 1) return 0;
        return kv_scratch(d_, sh_, max_ctx).total();
    }

private:
    static bool no(std::string* why, const std::string& s) { if (why != nullptr) *why = s; return false; }
    // The ONE cudaMalloc of this file: a zero filled block that release() frees.
    bool zalloc(void** p, int64_t bytes, const char* name, std::string* why) {
        *p = nullptr;
        if (bytes <= 0) return true;
        if (cudaMalloc(p, (size_t) bytes) != cudaSuccess || cudaMemset(*p, 0, (size_t) bytes) != cudaSuccess) {
            cudaGetLastError();
            if (*p != nullptr) cudaFree(*p);
            *p = nullptr;
            return no(why, std::string("cudaMalloc of ") + name + " (" + std::to_string((long long) bytes) + " bytes) failed");
        }
        owned_.push_back(*p);
        return true;
    }
    bool halloc(void** p, int64_t bytes, const char* name, std::string* why) {
        *p = nullptr;
        if (bytes <= 0) return true;
        if (cudaHostAlloc(p, (size_t) bytes, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            *p = nullptr;
            return no(why, std::string("cudaHostAlloc of ") + name + " (" + std::to_string((long long) bytes) + " bytes) failed");
        }
        std::memset(*p, 0, (size_t) bytes);
        owned_host_.push_back(*p);
        return true;
    }
    // A tensor that is in no block (the head). kind: 1 = BF16, 2 = F32. The shape and the bytes are checked as bind_layer checks them (qwen4_layer_bind.hpp).
    static bool glob(const Qwen4Loader& L, const char* name, int64_t n_in, int64_t n_out, int kind, const Resolver& res, Wt* out, std::string* why) {
        const ld::OneTensorDesc* t = L.dir().find(name);
        if (t == nullptr) return no(why, std::string("tensor ") + name + " is not in the model files");
        const bool vec = n_out == 1 && t->ndim == 1;
        if (!vec && (t->ndim != 2 || t->shape[1] != n_out)) return no(why, std::string(name) + ": the shape does not match the facts");
        if (t->shape[0] != n_in) return no(why, std::string(name) + ": the row is " + std::to_string((long long) t->shape[0]) + " values, the facts say " + std::to_string((long long) n_in));
        if ((kind == 1 && t->native != kTypeBf16) || (kind == 2 && t->native != kTypeF32)) return no(why, std::string(name) + ": type " + std::to_string(t->native) + " is not the type of the kernel");
        const void* p = res(*t);
        if (p == nullptr) return no(why, std::string(name) + ": the resolver gave no bytes");
        out->p = p; out->type = t->native; out->n_in = n_in; out->n_out = n_out; out->name = name;
        return true;
    }
    // The GDN and PLE state of each slot. Slot 0 takes the slices of TrunkBuffers; the keep buffers are the slices of the MTP device (mtp_state_alloc: layer k, slot s at (k * max_slots + s)).
    bool alloc_slot_state(std::string* why) {
        const TrunkPlan p = trunk_plan(d_);
        const int64_t F = (int64_t) sizeof(float), n_gdn = n_gdn_layers(d_), n_ple = d_.n_ple();
        gdn_.assign((size_t) max_slots_, std::vector<GdnLayerState>((size_t) n_gdn));
        ple_state_.assign((size_t) max_slots_, std::vector<PleLayerState>((size_t) n_ple));
        const int64_t gdn_layer_f = (p.gdn_state_b + p.gdn_conv_hist_b) / F;
        for (int s = 0; s < max_slots_; ++s) {
            float *state = tb_.gdn_state, *hist = tb_.ple_hist, *snap = tb_.ple_snap;
            if (s > 0) {
                void* q = nullptr;
                if (n_gdn > 0) {
                    if (!zalloc(&q, n_gdn * (p.gdn_state_b + p.gdn_conv_hist_b), "GDN state", why)) return false;
                    state = static_cast<float*>(q);
                }
                if (n_ple > 0) {
                    if (!zalloc(&q, n_ple * p.ple_hist_b, "PLE history", why)) return false;
                    hist = static_cast<float*>(q);
                    if (!zalloc(&q, n_ple * p.ple_snap_b, "PLE snapshots", why)) return false;
                    snap = static_cast<float*>(q);
                }
            }
            for (int64_t k = 0; k < n_gdn; ++k) {
                GdnLayerState& g = gdn_[(size_t) s][(size_t) k];
                g.state = state + k * gdn_layer_f;
                g.conv_hist = g.state + (p.gdn_state_b / F);
                g.keep = md_.gdn_keep != nullptr ? md_.gdn_keep + (k * max_slots_ + s) * (p.gdn_keep_b / F) : nullptr;
            }
            for (int64_t k = 0; k < n_ple; ++k) {
                ple_state_[(size_t) s][(size_t) k].hist = hist + k * (p.ple_hist_b / F);
                ple_state_[(size_t) s][(size_t) k].snap = snap + k * (p.ple_snap_b / F);
            }
        }
        return true;
    }
    // The slot state of the ops: the KV state of KvCard (the trunk QSA layers, then the MTP block), the GDN and PLE state of the slot. The MTP block has no indexer snapshot: window_commit restores
    // the indexer of each layer that has one, and no verify pass of the trunk writes the snapshot of the MTP block (UNVERIFIED on the card: report open item).
    bool bind_slot(int slot, std::string* why) {
        if (kv_ == nullptr || slot < 0 || slot >= max_slots_) return no(why, "bind_slot: slot " + std::to_string(slot) + " has no card state");
        std::vector<QsaLayerState> q = kv_->slot_state(slot);
        if (d_.drafter_layers > 0 && !q.empty()) q.back().idx_snap = nullptr;
        return ops_->bind_slot_state(q, gdn_[(size_t) slot], ple_state_[(size_t) slot], why);
    }
    void release() {
        step_graph_.drop_all();
        mtp_.reset(); prims_.reset(); hooks_.reset(); bops_.reset(); be_.reset(); ops_.reset(); ple_table_.reset();
        if (md_ok_) mtp_state_free(&md_);
        md_ok_ = false;
        if (tb_ok_) trunk_state_free(&tb_);
        tb_ok_ = false;
        if (hb_.weights != nullptr || hb_.logits != nullptr) head_logits_free(&hb_);
        hb_ = HeadBuffers();
        probe_free();
        for (void* p : owned_) cudaFree(p);
        owned_.clear();
        for (void* p : owned_host_) cudaFreeHost(p);
        owned_host_.clear();
        tok_stage_ = nullptr;
        tok_pin_ = nullptr;
        flag_pin_ = nullptr;
        pend_ = Pend();
        graph_mode_ = -1;
        kv_stream_kv_ = nullptr;
        kv_stream_set_ = nullptr;
        lane_threads_ = 1;
        if (st_ != nullptr) { cudaStreamDestroy(st_); st_ = nullptr; }
        layers_.clear();
        mtp_w_ = MtpW();
        exp_ptrs_.clear();
        hc_norm_ = Wt(); hc_down_ = Wt(); hc_up_ = Wt(); out_norm_ = Wt(); lm_head_ = Wt();
        embed_t_ = HeadTensor();
        gdn_.clear();
        ple_state_.clear();
        ple_geo_ = ple::PleGeometry();
        hs_ = HookScratch();
        hcb_ = HcBufs();
        hcm_ = HcBufs();
        head_in_ = nullptr;
        emb_dev_ = nullptr;
        tok_dev_ = nullptr;
        res_dev_ = nullptr;
        flags_dev_ = nullptr;
        plan_ = BatchPlan();
        d_ = TrunkDims();
        sh_ = K::QsaShapes();
        max_slots_ = 0;
        if (kv_ != nullptr) kv_card_set_io_stream(kv_, nullptr);
        kv_ = nullptr;
    }

    TrunkDims d_;
    K::QsaShapes sh_;
    int max_slots_ = 0, lane_threads_ = 1, probe_cap_tok_ = 0;
    float *probe_x_ = nullptr, *probe_parts_ = nullptr;
    int32_t* probe_ids_ = nullptr;
    cudaStream_t st_ = nullptr;
    std::vector<void*> owned_;
    std::vector<void*> owned_host_;
    std::vector<LayerW> layers_;
    MtpW mtp_w_;
    std::vector<const ExpertW*> exp_ptrs_;
    Wt hc_norm_, hc_down_, hc_up_, out_norm_, lm_head_;
    HeadTensor embed_t_;
    HeadBuffers hb_;
    TrunkBuffers tb_;
    MtpDevice md_;
    bool tb_ok_ = false, md_ok_ = false;
    std::vector<std::vector<GdnLayerState>> gdn_;
    std::vector<std::vector<PleLayerState>> ple_state_;
    ple::PleGeometry ple_geo_;
    std::unique_ptr<K::PleTable> ple_table_;
    std::unique_ptr<CudaTrunkOps> ops_;
    std::unique_ptr<CudaMoeBackend> be_;
    std::unique_ptr<CudaMtpPrims> prims_;
    std::unique_ptr<BatchOps> bops_;
    std::unique_ptr<Qwen4Hooks> hooks_;
    std::unique_ptr<MtpRunner> mtp_;
    HookScratch hs_;
    HcBufs hcb_, hcm_;
    float* head_in_ = nullptr;
    float* emb_dev_ = nullptr;
    int32_t* tok_dev_ = nullptr;
    int32_t* res_dev_ = nullptr;     // [M] the card tokens of the rows
    uint32_t* flags_dev_ = nullptr;  // [M, kNonfiniteBlocks] the flags of logits_nonfinite_rows
    int32_t* tok_stage_ = nullptr;   // L7: [M] pinned host stage for token ids
    int32_t* tok_pin_ = nullptr;     // L7: [M] pinned host copy target for card tokens
    uint32_t* flag_pin_ = nullptr;   // L7: [M, kNonfiniteBlocks] pinned host copy target for finite flags
    struct Pend {
        bool live = false;
        bool ok = false;
        StepResult* res = nullptr;
        std::vector<int> row_want;
    };
    Pend pend_;
    BatchPlan plan_;
    const KvCard* kv_ = nullptr;
    bool graph_scope_ = false;   // L7: set_graph_scope (a captured or replayed step)
    int graph_mode_ = -1;        // graph_enabled(): -1 = not read since the last release()
    const KvCard* kv_stream_kv_ = nullptr;   // the last kv_card_set_stream call: the card and the stream
    void* kv_stream_set_ = nullptr;
    StepGraphCache step_graph_;
};

// ONE family object for the whole run (it lives until the process ends; the core calls fam->close).
struct Build {
    CardDev dev;
    CardOps ops;
    Family fam;
    strata_family base_fam;
    Build() : dev(), ops(&dev), fam(&ops), base_fam() {
        card_family_bind(fam, ops);
        base_fam = *fam.port();
        fam.port()->step = &card_step;
    }
    static int card_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* o);
};
Build* the_build() { static Build* b = new Build(); return b; }
bool g_built = false;

int Build::card_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* o) {
    Build* bd = the_build();
    const bool graph = bd->dev.graph_enabled() && b != nullptr && CardOps::graph_batch_ok(*b);
    bd->dev.set_graph_scope(graph);
    const int rc = graph
        ? bd->dev.step_graph().step(&bd->base_fam, b, o, bd->dev.stream(), bd->ops.kv().layout().parts.fmt,
                                    [&](const strata_fam_batch* rb, strata_fam_out* meta, std::string* why) { return bd->ops.replay_stage(*rb, meta, why); })
        : bd->base_fam.step(f, b, o);
    bd->dev.set_graph_scope(false);
    std::string w;
    if (!bd->dev.step_finish(&w)) {
        strata_one_fault(stderr, "QWEN4_FAMILY", ("step: " + w).c_str());
        return rc != 0 ? rc : -1;
    }
    return rc;
}

}  // namespace
}  // namespace qwen4

strata_family* strata_one_family(void) {
    qwen4::g_built = true;
    return qwen4::the_build()->fam.port();
}

// The model file: the Qwen4 loader opens the shards (GGUF). The handle is INERT, as the handle of the Inkling2 build: the family reads its tensors through the loader, not through the reader.
int strata_one_open_reader(const std::vector<std::string>& shards, strata_reader* out, std::string* why) {
    if (shards.empty()) { if (why != nullptr) *why = "no model file"; return -1; }
    std::string w;
    if (!qwen4::the_loader().open(shards, &w)) { qwen4::the_shards().clear(); if (why != nullptr) *why = w; return -1; }
    qwen4::the_shards() = shards;
    std::memset(out, 0, sizeof(*out));
    out->container = "gguf";
    out->count = [](const strata_reader*) -> int { return 0; };
    out->meta = [](const strata_reader*, const char*) -> const char* { return nullptr; };
    out->at = [](const strata_reader*, int) -> const strata_rd_tensor* { return nullptr; };
    out->find = [](const strata_reader*, const char*) -> const strata_rd_tensor* { return nullptr; };
    out->read = [](const strata_reader*, const strata_rd_tensor*, uint64_t, void*, uint64_t) -> int { return -1; };
    out->close = [](strata_reader* r) {
        if (r != nullptr && r->self != nullptr) {
            static_cast<qwen4::Qwen4Loader*>(r->self)->close();
            r->self = nullptr;
        }
        qwen4::the_shards().clear();
    };
    out->self = &qwen4::the_loader();
    return 0;
}

// What the card has now. v_clean_b and free_b are the free card bytes (the row based reserve of the core takes the rest off, as for the Inkling2 build). The pool room is the free bytes LESS the card bytes that the
// family allocates AFTER this read: bind_kv opens KvCard at the first slot_open, and its state is allocated then (CardOps::kv_state_bytes and the 3 shared scratch arrays). Rule of Q-STEP (ESC-Q-EXP 4.4: the choice
// of this unit; UNVERIFIED on the card).
bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string* why) {
    static bool dev_inited = false;
    if (!dev_inited) {
        if (cudaFree(nullptr) != cudaSuccess) { cudaGetLastError(); if (why != nullptr) *why = "cudaFree(0) failed"; return false; }
        dev_inited = true;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { cudaGetLastError(); if (why != nullptr) *why = "cudaMemGetInfo failed"; return false; }
    in->free_b = (int64_t) free_b;
    in->v_clean_b = (int64_t) free_b;
    int64_t later = 0;
    if (qwen4::g_built) {
        qwen4::Build* b = qwen4::the_build();
        if (b->ops.is_open() && b->ops.port() != nullptr && b->ops.port()->max_ctx > 0 && b->ops.idx_block() > 0)
            later = b->ops.kv_state_bytes() + b->dev.kv_scratch_bytes(b->ops.port()->max_ctx);
    }
    if (pool_room_b != nullptr) *pool_room_b = (int64_t) free_b > later ? (int64_t) free_b - later : 0;
    return true;
}
