// engine/src/inkling2/cuda/ink_cuda_backend.cu - InkBackend CUDA Plugin for `strata-inkling` (sm_70..sm_121a)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "ink_backend.h"
#include "ink_batch.h"
#include "ink_manifest.h"

#include "ink_cuda.cuh"
#include "ink_dspark.cuh"
#include "ink_df2.cuh"   // ink/df2
#include "ink_one_dr.h"   // one/core3: the drafter port adapter (STRATA_ONE_DRAFTER / INK_ONE_DRAFTER; unset = no effect)
#include "../../one/core/one_layer_sweep.hpp"   // one/para-sweep: the read width rule (STRATA_ONE_SWEEP; unset = no effect)
#include "../../one/opt/one_wavefront.hpp"   // one/para-wave: the launch pick of the forest (row wavefront of STRATA_ONE_SCHED; else no effect)
#include "ink_runner.cuh"
#include "../../one/opt/one_swap_pin.cuh"   // one/gap-swap: the pinned KV swap buffer of the core (STRATA_ONE_KV_SWAP=pinned; unset = no effect)
#include "../../one/core/one_vram_guard_cuda.hpp"   // one/b2 UB-T2: the VRAM guard start (STRATA_ONE_VRAM_GUARD; unset = no effect)
#include "ink_spec.cuh"
#include "../ink_parked_image.h"   // one/conv (UB-T3, B3b2): the host image of a parked conversation
#include "../ink_one_pfx.h"   // U10c: kv_cfg(), the one KV start call
#include "ink_kv_ops.cuh"   // GAP 5: non-paged KV boundary, KVC1, PFM & TM1 hooks (delegates movers to core)
#include "strata/core/volta_forever.hpp"

#include <algorithm>
#include <array>   // ink/drc
#include <map>     // ink/drc
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::ink {

// Copy 1 slot's 48-visit ShortConv state [48 x 3 x 6656] <-> snapshot buffer (2.5 us on GDDR7!)
__global__ void __launch_bounds__(256) k_ink_sconv_slot_copy(
    float* const* __restrict__ sconv_pools,  // [48]
    float* __restrict__ snap_buf,            // [48, 3 * 6656]
    int slot,
    int max_slots,
    bool to_snap) {
    const int v = blockIdx.x;
    const int strm = blockIdx.y;
    const int tid = threadIdx.x;
    if (v >= kInkVisits || strm >= 4) return;
    constexpr int c_off[4] = {0, kInkKVDim, 2 * kInkKVDim, 2 * kInkKVDim + kInkHidden};
    constexpr int c_len[4] = {kInkKVDim, kInkKVDim, kInkHidden, kInkHidden};
    const int ch_off = c_off[strm];
    const int C = c_len[strm];

    float* slot_h = sconv_pools[v] + (size_t)ch_off * 3 * max_slots + (size_t)slot * 3 * C;
    float* snap_h = snap_buf + (size_t)v * 3 * kInkSconvCh + (size_t)ch_off * 3;
    const int n = 3 * C;
    if (to_snap) {
        for (int i = tid; i < n; i += 256) snap_h[i] = slot_h[i];
    } else {
        for (int i = tid; i < n; i += 256) slot_h[i] = snap_h[i];
    }
}

// Gather selected hidden rows d_h_norm[idx[k], 2304] -> d_h_sel[k, 2304]
__global__ void __launch_bounds__(256) k_ink_gather_rows(
    const float* __restrict__ src,
    const int32_t* __restrict__ idx,
    float* __restrict__ dst,
    int n_sel) {
    const int k = blockIdx.x;
    if (k >= n_sel) return;
    const int row = idx[k];
    const float4* s4 = reinterpret_cast<const float4*>(src + (size_t)row * kInkHidden);
    float4* d4 = reinterpret_cast<float4*>(dst + (size_t)k * kInkHidden);
    for (int i = threadIdx.x; i < (kInkHidden / 4); i += 256) d4[i] = s4[i];
}

}  // namespace strata::ink

namespace ink2 {

class InkCudaBackend final : public InkBackend {
public:
    ~InkCudaBackend() override { cleanup(); }

    const char* backend_name() const noexcept override {
        return model_.ls_active ? "cuda-ls" : (model_.ep2_active ? "cuda-ep2" : "cuda");
    }

    int effective_max_ctx() const override { return initialized_ ? eff_max_ctx_ : 0; }
    // one/b1f (d5026839f #6770): the context the card holds now = what is mapped + free video memory + the pool tail that may leave (the same room as the start-up reach below).
    // Pool unset: kv_vmm is false, so 0 = no limit = the parent run.
    int kv_reachable_tokens() override {
        if (!initialized_ || !runner_ || !kv_reach_asked(runner_->kv_vmm, runner_->kv_offload_mode, runner_->kv_host_ctx)) return 0;
        size_t vf = 0, vt = 0;
        if (strata::ink::ink_cuda_mem_info(&vf, &vt, gpu_id_) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        const uint64_t room_src = (uint64_t)vf + model_.elastic_sec4.reclaimable_bytes();
        return strata::ink::poolad::kv_reach_ctx(runner_->kv_alloc_ctx, room_src, STRATA_KV_POOL_FLOOR_DFLT, kv_bytes_per_position(), runner_->max_ctx);
    }
    // one/b1e (d5026839f): bytes of one more context position on this card (all global visits plus the classic drafter's global context)
    size_t kv_bytes_per_position() const override {
        int n_glob = 0;
        for (int v = 0; v < strata::ink::kInkVisits; ++v)
            if (!model_.man.c.is_swa[strata::ink::ink_visit_phys(v)]) ++n_glob;
        const bool ds_classic = dspark_ && dspark_->ready && !dspark_->df2_hold && !dspark_->nods;
        return (size_t)strata::ink::poolad::kv_pos_bytes(n_glob, strata::ink::InkCudaRunner::kv_bytes_per_visit_pos(runner_->kv_dtype), ds_classic);
    }

    bool dspark_ready() const override { return initialized_ && dspark_ && dspark_->ready; }
    bool df2_ready() const override { return dspark_ready() && !model_.ls_active && df2_ && df2_->ready; }

    std::string device_info() const override { return dev_info_; }
    void unload_model() override {   // ink/swapmod: full CUDA teardown before loading a new quant
        int devs[strata::ink::InkCudaModel::kMaxStages + 2]{};
        int ndev = 0;
        auto push_dev = [&](int d) {
            if (d < 0) return;
            for (int i = 0; i < ndev; ++i) if (devs[i] == d) return;
            devs[ndev++] = d;
        };
        const bool was_init = initialized_;
        reset_ndev_ = 0;
        if (was_init) {
            push_dev(gpu_id_);
            push_dev(model_.peer_gpu);
            if (model_.ls_active) {
                for (int s = 0; s < model_.n_stages; ++s) push_dev(model_.stage_gpu[s]);
            }
            for (int i = 0; i < ndev; ++i) {
                (void)cudaSetDevice(devs[i]);
                (void)cudaDeviceSynchronize();
                reset_devs_[i] = devs[i];
            }
            (void)cudaSetDevice(gpu_id_);
            reset_ndev_ = ndev;
        }
        cleanup();
    }
    void reset_device() override {   // FIX-HSINK-86MIB: run strictly AFTER one_main releases e.pools.experts/kv VmmPools
        if (reset_ndev_ <= 0) return;
        for (int i = 0; i < reset_ndev_; ++i) {
            (void)cudaSetDevice(reset_devs_[i]);
            (void)cudaDeviceReset();
        }
        reset_ndev_ = 0;
        (void)cudaSetDevice(gpu_id_);
        (void)cudaFree(nullptr);
    }
    bool vram_free_mib(double* out_free_mib, double* out_total_mib) const override {   // ink/swapmod
        size_t vf = 0, vt = 0;
        if (cudaMemGetInfo(&vf, &vt) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        if (out_free_mib) *out_free_mib = (double)vf / 1048576.0;
        if (out_total_mib) *out_total_mib = (double)vt / 1048576.0;
        return true;
    }
    // ID3-REH-DIAG: the numbers of the live reserve rule for the admit of the one core (InkE2::reserve_state: V_clean, the free VRAM, the slabs), only when that rule runs (E2 active, the anchor set, the dynamic
    // rows): the work hook then demotes the slabs itself (ensure_reserve_before_step). false: the seam uses the free VRAM, as before.
    bool reserve_budget(int64_t* v_clean_b, int64_t* free_b, std::vector<int64_t>* slab_b) const override {
        if (!e2_ || !e2_->res_ready || e2_->state != 2 || e2_->test.mode != 0 || !ink_one_rows::live_reserve_row().dyn) return false;
        const one_plan::ReserveState rs = e2_->reserve_state(0, 0);
        *v_clean_b = rs.v_clean_b;
        *free_b = rs.free_b;
        slab_b->clear();
        for (const one_plan::SlabIn& s : rs.slabs) if (s.state == one_plan::kResident) slab_b->push_back(s.bytes);
        return true;
    }

    // INK-MOVER-CORE gap 2 (a): expose Inkling2 experts table + publish callbacks to core Mover via Wrap::experts().
    bool expert_port(ExpertPort& out) override {
        if (!initialized_ || !model_.e2_loaded || model_.e2_expert_rows.empty()) return false;
        out.rows = model_.e2_expert_rows.data();
        out.n_rows = (int)model_.e2_expert_rows.size();
        out.sync = [this]() {
            if (e2_) { e2_->sync_all(); return; }
            if (runner_) INK_CK(cudaStreamSynchronize(runner_->st));
            if (model_.hybrid.active) {
                if (model_.hybrid.promo_st) INK_CK(cudaStreamSynchronize(model_.hybrid.promo_st));
                if (model_.hybrid.pf_dma_st) INK_CK(cudaStreamSynchronize(model_.hybrid.pf_dma_st));
            }
        };
        out.d2d_swap = nullptr;
        out.h2d_reload = [this](int key, uint64_t off, uint32_t bytes) -> bool {
            cudaStream_t st = (e2_ && e2_->cst) ? e2_->cst : (runner_ ? runner_->st : nullptr);
            return model_.e2_h2d_reload_key(key, off, bytes, st);
        };
        auto pxc_fn = [this](int il) -> bool { return ::one_pxc::on() && e2_ && e2_->pxc_upload(il); };
        auto cg_fn = [this]() { if (runner_) runner_->drop_all_graphs(); };
        out.publish = [this, pxc_fn, cg_fn](const int* ev, int nev, const int* mk, const uint64_t* mo, int nm) {
            const int ev_tier = e2_ ? e2_->tier : (model_.e2_tier1 ? 1 : 2);
            model_.e2_publish_keys(ev_tier, eff_max_ctx_, ev, nev, mk, mo, nm, pxc_fn, cg_fn);
        };
        out.restore_publish = [this, pxc_fn, cg_fn](const int* k, const uint64_t* o, int n) {
            const int ev_tier = e2_ ? e2_->tier : (model_.e2_tier1 ? 1 : 2);
            model_.e2_publish_keys(ev_tier, eff_max_ctx_, nullptr, 0, k, o, n, pxc_fn, cg_fn);
        };
        out.set_base = [this](void* b) { model_.d_sec4 = static_cast<uint8_t*>(b); };
        return out.ok();
    }
    bool kv_ops_port(KvOpsPort& out) override {
        if (!initialized_ || !e2_ || e2_->state != 2) return false;
        out.on_step = [this](int64_t pos_max, int batch_m) -> int {
            return e2_ ? e2_->on_step(static_cast<int>(pos_max), batch_m) : 0;
        };
        out.on_reset = [this](int slot, int other_live) {
            if (!e2_) return;
            if (ink_trace::tm1()) e2_->tm1_forget(slot);
            if (!other_live) e2_->on_reset();
            else if (ink_trace::msf2_e2zero()) e2_->promote_slabs("msf2-reset");
        };
        out.note_pos = [this](int slot, int64_t pos) {
            if (e2_ && ink_trace::tm1()) e2_->tm1_note(slot, static_cast<int>(pos));
        };
        out.read_hint = [this](int rem_tokens) {
            if (ink_trace::pf_macro_v2() && !msf_active_ && e2_) e2_->pfm_set_read_hint(rem_tokens);
        };
        out.armed = [this]() -> bool { return e2_ != nullptr && e2_->armed(); };   // FIX-INK-POOL17 item 3
        out.set_pool_hooks = [this](int64_t (*rec)(void*, int64_t), int64_t (*prom)(void*, uint64_t), int64_t (*stat)(void*, int), void* ctx) -> int {
            if (!e2_) return 0;
            if (stat != nullptr) {           // FIX-INK-POOL17 item 1: the core pool is the one owner of the totals. The family values must be the same: not equal = a fault at the start
                std::string why;
                if (!model_.e2_core_totals_match(stat, ctx, &why)) {
                    std::fprintf(stderr, "[ink-e2] FAULT pool totals: %s\n", why.c_str());
                    return 1;
                }
            }
            e2_->pool_reclaim_cb = rec;
            e2_->pool_promote_cb = prom;
            e2_->pool_cb_ctx = ctx;
            model_.core_stat_cb = stat;      // review rank 17 item 1: E2 reads the live mapped chunks of the core pool
            model_.core_stat_ctx = ctx;
            if (stat != nullptr) {           // review rank 17 item 2: the first fill is done when the hooks come; the hot bodies in host RAM are not read again, if the pool floor keeps them on the card
                const size_t freed = model_.e2_free_hot_staging();
                const std::string kept_why = freed > 0 ? std::string() : std::string(": ") + model_.e2_staging_kept_why();   // round 4: the real reason
                std::fprintf(stderr, "[ink-e2] %s: %lld of %lld chunks mapped; hot staging %s%.2f GiB (pool floor %lld chunks, hot prefix %lld chunks%s)\n", model_.e2_core_pool ? "core pool" : "standalone pool",
                             (long long)model_.e2_pool_mapped_chunks(), (long long)model_.e2_pool_total_chunks(), freed > 0 ? "freed " : "kept ", (double)freed / 1073741824.0, (long long)stat(ctx, 3),
                             (long long)model_.e2_hot_chunks, kept_why.c_str());
            }
            return 0;
        };
        return out.ok();
    }

    BackendStats stats() const override {
        BackendStats st{};
        if (initialized_) {
            st.vram_experts_loaded = model_.n_vram_experts + model_.n_peer_experts;
            st.ram_experts_loaded  = model_.n_host_experts;
            st.total_experts       = model_.n_vram_experts + model_.n_peer_experts + model_.n_host_experts;
            size_t vf = 0, vt = 0;
            if (cudaMemGetInfo(&vf, &vt) == cudaSuccess) {
                st.vram_total_bytes = vt;
                st.vram_used_bytes  = vt - vf;
            }
            st.max_slots = (msf2_park_n_ > 0) ? msf2_park_n_ : ((dps2_n_ > 0) ? dps2_n_ : max_slots_);   // ink/dpsser2 + ink/msf2
            int act = 0;
            for (bool a : slot_alloc_) if (a) ++act;
            st.active_slots = act;
            st.kv_dtype = kv_dtype_;
        }
        return st;
    }

    bool init(const InkModelFile& mf, const BackendOpts& opts, std::string& err) override {
        reset_ndev_ = 0;
        cleanup();
        int n_dev = 0;
        cudaError_t ce = cudaGetDeviceCount(&n_dev);
        if (ce != cudaSuccess || n_dev <= 0) {
            err = std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(ce);
            return false;
        }
        // Resolve primary + optional multi-GPU list (up to 4 GPUs!) from opts.gpu_ids / opts.gpu_index / opts.gpus
        gpu_id_ = (opts.gpu_index >= 0 && opts.gpu_index < n_dev) ? opts.gpu_index : 0;
        std::vector<int> all_gpus;
        if (!opts.gpu_ids.empty()) {
            for (int g : opts.gpu_ids) {
                if (g >= 0 && g < n_dev && std::find(all_gpus.begin(), all_gpus.end(), g) == all_gpus.end() && all_gpus.size() < 4) {
                    all_gpus.push_back(g);
                }
            }
            if (!all_gpus.empty()) gpu_id_ = all_gpus[0];
        } else if (opts.gpus >= 2 && n_dev >= 2) {
            const int want = std::min(std::min(opts.gpus, n_dev), 4);
            all_gpus.push_back(gpu_id_);
            for (int g = 0; g < n_dev && (int)all_gpus.size() < want; ++g) {
                if (g != gpu_id_) all_gpus.push_back(g);
            }
        } else {
            all_gpus.push_back(gpu_id_);
        }
        const int peer_gpu_id = (all_gpus.size() >= 2) ? all_gpus[1] : -1;

        ce = cudaSetDevice(gpu_id_);
        if (ce != cudaSuccess) {
            err = std::string("cudaSetDevice failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaDeviceProp prop{};
        ce = cudaGetDeviceProperties(&prop, gpu_id_);
        if (ce != cudaSuccess) {
            err = std::string("cudaGetDeviceProperties failed: ") + cudaGetErrorString(ce);
            return false;
        }
        const int sm_cc = prop.major * 10 + prop.minor;

        // Compute exact minimum KV + ShortConv + workspace headroom BEFORE pinning experts!
        // Keep lossless FP16 KV as default when Host KV Offload handles capacity (#552)!
        max_slots_ = std::max(1, std::min(kMaxParallelSlots, opts.parallel));
        const bool msf_want = ink_trace::msf() && ink_trace::df2() && max_slots_ > 1;   // ink/msf + ink/msf2: keep K = 2..4 card slots resident
        if (msf_want) {
            const int want_p = max_slots_;
            max_slots_ = std::min(max_slots_, ink_trace::msf_k());
            if (ink_trace::msf2() && want_p > max_slots_) {   // ink/msf2 v2: P > K host-parked overflow onto K 0-off resident card slots
                msf2_park_n_ = want_p;
                dps2_st_.assign((size_t)msf2_park_n_, Dps2Store{});
                msf2_card_of_.assign((size_t)msf2_park_n_, -1);
                msf2_owner_.assign((size_t)max_slots_, -1);
                msf2_hi_.assign((size_t)max_slots_, 0);
                msf2_lru_.assign((size_t)max_slots_, 0);
                msf2_clock_ = 0;
                std::fprintf(stderr, "[ink-msf2] hybrid park: %d logical sessions on %d resident card slots (0-off forest)\n",
                             msf2_park_n_, max_slots_);
            }
            std::fprintf(stderr, "[ink-msf] active request: %d resident card slots (INK_MSF_K=%d, fault=%d)\n",
                         max_slots_, ink_trace::msf_k(), ink_trace::msf_fault());
        }
        if (ink_trace::dpsser() && !msf_want && max_slots_ > 1) {   // ink/dpsser2: P sessions in host stores, one card slot (the N 1 plan)
            dps2_n_ = max_slots_;
            max_slots_ = 1;
            dps2_st_.assign((size_t)dps2_n_, Dps2Store{});
            ink_trace::dpsser_state().sessions = dps2_n_;
            std::fprintf(stderr, "[ink-dpsser] v2: %d sessions on one card slot (the card KV, E2 and the drafter of N 1); slice %d (0 = a whole request)\n",
                         dps2_n_, ink_trace::dpsser_slice());
        }
        card_pos_.assign((size_t)max_slots_, 0);
        const int kv_offload_mode = (opts.kv_offload == "on") ? 1 : ((opts.kv_offload == "off") ? -1 : 0);
        kv_dtype_ = opts.kv_dtype;
        (void) ink_one_pfx::kv_cfg();   // U10c: the one start call for every --kv value: a bad STRATA_ONE_KV_FMT is exit 2; STATE kv via=one when set
        const one_kv_out kvd1 = ink_trace::kv_decide(max_slots_, static_cast<long long>(prop.totalGlobalMem), nullptr, 0, 0, -1, opts.kv_dtype_auto ? 0 : 1);   // U10c (UB-T7): an explicit --kv ignores auto, no line: STRATA_ONE_KV_FMT unset = source 0 (no output); auto = source 2
        if (opts.kv_dtype_auto) {
            if (msf_want && ink_trace::msf2_kv()) {
                kv_dtype_ = KvDtype::FP8_E4M3;   // ink/msf2: auto FP8 KV halves SWA + Global KV footprint & decode attention traffic
            } else if (kvd1.source == 2) {   // U10c: STRATA_ONE_KV_FMT=auto: the type of the one rule (core/one_kv.hpp), not the clauses below
                if (kvd1.fp8 == 1) kv_dtype_ = KvDtype::FP8_E4M3;
            } else if (ink_one_rows::auto_kv_fp8(max_slots_, kv_offload_mode, static_cast<uint64_t>(prop.totalGlobalMem), sm_cc, opts.max_ctx)) {
                kv_dtype_ = KvDtype::FP8_E4M3;
            }
        }
        auto map_kvd = [](KvDtype d) -> strata::ink::InkKvDtype {
            if (d == KvDtype::FP8_E4M3) return strata::ink::InkKvDtype::FP8;
            if (d == KvDtype::K8V8)     return strata::ink::InkKvDtype::K8V8;
            if (d == KvDtype::K8V4)     return strata::ink::InkKvDtype::K8V4;
            return strata::ink::InkKvDtype::FP16;
        };
        const auto cuda_kvd = map_kvd(kv_dtype_);

        const int e2z_chunk = (msf_want && ink_trace::msf2_e2zero() && kv_dtype_ == KvDtype::FP8_E4M3 && !std::getenv("INK_MSF2_CHUNK")) ? 256 : ink_trace::msf2_chunk();   // ink/msf2-e2zero: 256 saves 193.4 MiB, keeps BF16 TC + RL1
        const int eff_chunk = strata_sweep_chunk((msf_want && ink_trace::msf2()) ? std::max(64, std::min(opts.chunk, e2z_chunk))
                                                              : std::max(64, opts.chunk), std::max(256, opts.max_ctx));   // ink/msf2 v2: 512 default (pinned 512 when KV=0); one/para-sweep: off = the parent chunk
        const size_t swa_r = ink_one_rows::init_swa_r(max_slots_, eff_chunk, strata::ink::kInkSwaWin);
        const size_t per_visit_pos = strata::ink::InkCudaRunner::kv_bytes_per_visit_pos(cuda_kvd);
        const int init_glob = ink_one_rows::init_glob_ctx(kv_offload_mode, static_cast<uint64_t>(prop.totalGlobalMem), max_slots_, opts.max_ctx);
        const size_t min_kv_bytes = (size_t)40 * max_slots_ * swa_r * per_visit_pos
                                  + (size_t)strata::ink::kInkVisits * max_slots_ * 3 * strata::ink::kInkSconvCh * 4
                                  + (size_t)8 * max_slots_ * init_glob * per_visit_pos;
        // Include O(1) prefill ws + compact DSpark + activation ws (WDDM floor added inside loader!)
        const size_t ws_pad = ink_one_rows::ws_pad_bytes(max_slots_, static_cast<uint64_t>(prop.totalGlobalMem));
        size_t min_reserve_bytes = min_kv_bytes + ws_pad;
        if (opts.vram_reserve_mib >= 0) {
            min_reserve_bytes = std::max(min_reserve_bytes, (size_t)opts.vram_reserve_mib << 20);
        }

        size_t ink_vf0 = 0, ink_vt = 0;   // ink/trace T1: free VRAM before the load
        if (ink_trace::on()) cudaMemGetInfo(&ink_vf0, &ink_vt);
        // Load .strata v1.1 / .gguf (Unsloth + ggml-org) / HF safetensors trunk + experts (Single-GPU, EP2, Layer-Split, or 4-tier GPU+RAM+SSD!)
        const bool build_screen = opts.enable_dspark && mf.m.dspark.present;
        if (ink_trace::e2_on()) {   // ink/e2: phase-1 scope, extended to K <= INK_MSF_K under INK_MSF=1 (ink/msf)
            const bool slots_ok = (max_slots_ == 1) || (msf_want && max_slots_ <= ink_trace::msf_k()) || ink_trace::ms3();   // one/portms-ms3
            model_.e2_want = (slots_ok && kv_offload_mode == 0 && all_gpus.size() == 1 && opts.layer_split.empty() && !opts.ssd_experts);
            if (ink_trace::ms3() && max_slots_ > 1) ink_trace::ms3_rec(max_slots_, model_.e2_want ? 1 : 0);   // one/portms-ms3: the proof line
            if (model_.e2_want && ink_trace::arena_on() && opts.vram_experts_gb <= 0.0 && ink_trace::e2_test_mode().mode != 2) {   // ink/e2arena2
                model_.e2_arena_ctx = std::max(256, opts.max_ctx);
                model_.e2_arena_slots = max_slots_;
                model_.e2_arena_pos_b = per_visit_pos;
            }
            if (!model_.e2_want) {
                model_.e2_why = "INK_E2=1 needs --parallel 1 (or INK_MSF=1 with K<=4), --kv-offload auto, one GPU and no --ssd-experts";
                std::fprintf(stderr, "[ink-e2] E2 off for this run: %s\n", model_.e2_why.c_str());
            }
        }
        model_.ds_cut_want = ink_trace::df2_no_dspark() && (max_slots_ == 1 || msf_want) && all_gpus.size() == 1 && opts.layer_split.empty() && opts.enable_dspark &&
                             !ink_trace::dspw_on() && !ink_trace::tapx_on();   // ink/df2r4 + ink/msf
        model_.e2_core_pool = opts.core_expert_pool;
        model_.pool_slots = max_slots_;   // one/b1b (UB-T1): the elastic pool is for one slot
        if (!model_.load_from_model_file(mf, gpu_id_, peer_gpu_id, (float)opts.ep_split, build_screen, err,
                                         min_reserve_bytes, gguf_detail::gguf_dequant_row_f32, gguf_detail::gguf_row_bytes,
                                         opts.vram_experts_gb, opts.ram_experts_gb, opts.ssd_experts,
                                         all_gpus, opts.layer_split, opts.threads)) {
            return false;
        }
        model_.one_fr1_census(source_kind_name(mf.kind));   // ink/one-fr1: one [ink-fmt] line when a registry lever is on
        size_t ink_vf_load = 0;   // ink/trace T1: free VRAM after the load
        if (ink_trace::on()) cudaMemGetInfo(&ink_vf_load, &ink_vt);

        {
            char buf[512];
            if (model_.ls_active) {
                std::string s = "LayerSplit[";
                for (int i = 0; i < model_.n_stages; ++i) {
                    cudaDeviceProp sp{};
                    cudaGetDeviceProperties(&sp, model_.stage_gpu[i]);
                    if (i > 0) s += " + ";
                    char part[128];
                    std::snprintf(part, sizeof(part), "GPU%d:%.48s(%.0fG,L%d-%d)",
                                  model_.stage_gpu[i], sp.name, (double)sp.totalGlobalMem / 1073741824.0,
                                  model_.stage_l0[i], model_.stage_l1[i] - 1);
                    s += part;
                }
                s += "]";
                dev_info_ = s;
            } else if (peer_gpu_id >= 0 && model_.ep2_active) {
                cudaDeviceProp prop1{};
                cudaGetDeviceProperties(&prop1, peer_gpu_id);
                std::snprintf(buf, sizeof(buf), "GPU%d:%.120s + GPU%d:%.120s (sm_%d%d, %.1f+%.1f GiB VRAM, ep2=1)",
                              gpu_id_, prop.name, peer_gpu_id, prop1.name, prop.major, prop.minor,
                              (double)prop.totalGlobalMem / 1073741824.0, (double)prop1.totalGlobalMem / 1073741824.0);
                dev_info_ = buf;
            } else {
                std::snprintf(buf, sizeof(buf), "%.200s (sm_%d%d, %d SMs, %.1f GiB VRAM, sm120_tc=%d)",
                              prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                              (double)prop.totalGlobalMem / 1073741824.0, (int)strata::ink::sm120::available());
                dev_info_ = buf;
            }
        }

        runner_ = std::make_unique<strata::ink::InkCudaRunner>(model_);
        const bool vf_graph_ok = strata::core::allow_1024_thread_cuda_graphs(
            prop.major, prop.minor, strata::core::volta_forever_active());
        runner_->use_cuda_graph = vf_graph_ok && !model_.ep2_active && !model_.ls_active;
        if (!vf_graph_ok) {
            std::fprintf(stderr, "[inkling-cuda] sm_70 under volta-forever: disabling 1024-thread CUDA Graph capture by default\n");
        }
        // ink/trace: INK_TRACE=2 turns the CUDA graphs off and the stage profiler on (T4: structure only, one sync for each mark)
        if (ink_trace::level() >= 2) { runner_->use_cuda_graph = false; runner_->prof_enabled = true; }
        // ink/trace: INK_LOOPS=1..num_passes-1 runs that many core passes for this process (max_passes_override; graphs keyed by it)
        const int ink_loops = ink_trace::loops(model_.man.c.num_passes);
        if (ink_loops > 0) runner_->max_passes_override = ink_loops;
        if (ink_trace::loops_raw() > 0) {
            std::fprintf(stderr, "[ink] INK_LOOPS=%d: %d core passes of %d (%d of %d visits)%s\n", ink_trace::loops_raw(),
                         ink_loops > 0 ? ink_loops : model_.man.c.num_passes, model_.man.c.num_passes,
                         strata::ink::kInkVisits - 12 * (model_.man.c.num_passes - (ink_loops > 0 ? ink_loops : model_.man.c.num_passes)),
                         strata::ink::kInkVisits,
                         ink_loops > 0 ? (ink_trace::draft_loops() ? "; the KV of the skipped visits stays allocated; drafts on (INK_DRAFT_LOOPS=1, ink/drl)"
                                                                   : "; the KV of the skipped visits stays allocated; drafts off (INK_DRAFT_LOOPS unset)")
                                       : ": the shipped pass count, no change");
        }
        runner_->init(max_slots_, std::max(256, opts.max_ctx), eff_chunk, cuda_kvd, kv_offload_mode);   // ink/msf2: matches swa_r
        if (ink_trace::pfdet() && runner_->pfdet_failed) {   // ink/pfdet: clean init refusal (server-safe)
            err = runner_->pfdet_err;
            cleanup();
            return false;
        }
        eff_max_ctx_ = runner_->max_ctx;
        if (ink_trace::adl()) {   // ink/adl (TB1-A): the serve loop sets the pass count of each request
            if (ink_loops > 0) {
                ink_trace::adl_disable("INK_LOOPS is set");
            } else {
                ink_trace::adl_init(model_.man.c.num_passes, [](void* c, int L) {
                    auto* self = static_cast<InkCudaBackend*>(c);
                    self->runner_->max_passes_override = (L > 0 && L < self->model_.man.c.num_passes) ? L : 0;
                }, this);
            }
        }
        if (ink_trace::adl3()) {   // ink/adl3 (batch124): per-slot v16 adaptive loop
            if (ink_loops > 0) {
                ink_trace::adl3_disable("INK_LOOPS is set");
            } else if (ink_trace::adl()) {
                ink_trace::adl3_disable("legacy INK_ADL is set");
            } else {
                ink_trace::adl3_init(model_.man.c.num_passes, [](void* c, int L) {
                    auto* self = static_cast<InkCudaBackend*>(c);
                    self->runner_->max_passes_override = (L > 0 && L < self->model_.man.c.num_passes) ? L : 0;
                }, this);
                runner_->ensure_logits(16);   // ink/adl3 fix (PORT-INKR): d_logits sized at init, before E2 takes the free card room (b152 r32 OOM)
            }
        }
        size_t ink_vf_runner = 0;   // ink/trace T1: free VRAM after the runner init
        if (ink_trace::on()) cudaMemGetInfo(&ink_vf_runner, &ink_vt);

        if (opts.enable_dspark && model_.man.has_dspark && (!ink_trace::tap_visits_env().empty() || ink_trace::draft_loops() ||
                                                            runner_->n_taps == 0))   // ink/taps: the record
            std::fprintf(stderr, "[ink-taps] %s loops=%d draft_loops=%d drafter=%s\n", runner_->ink_taps_text().c_str(),
                         runner_->ink_passes(), ink_trace::draft_loops() ? 1 : 0,
                         (runner_->n_taps > 0 && !model_.ls_active && (ink_loops == 0 || ink_trace::draft_loops())) ? "on" : "off");
        if (opts.enable_dspark && model_.man.has_dspark && !model_.ls_active && runner_->n_taps > 0 &&
            (ink_loops == 0 || ink_trace::draft_loops())) {   // ink/trace: no drafts with INK_LOOPS; ink/taps: unless INK_DRAFT_LOOPS=1
            dspark_ = std::make_unique<strata::ink::InkDSpark>(*runner_);
            if (ink_trace::dspw_on()) {   // ink/dspw (class B): the fine-tuned head over the pack tensors, before init builds the pools
                const char* why = nullptr;
                std::vector<uint8_t> raw;
                if (std::FILE* f = std::fopen(ink_trace::dspw_path().c_str(), "rb")) {
                    uint8_t b[1 << 16];
                    size_t k;
                    while ((k = std::fread(b, 1, sizeof(b), f)) > 0) raw.insert(raw.end(), b, b + k);
                    std::fclose(f);
                } else why = "cannot open the file";
                ink2::Sha256 sh;
                sh.update(raw.data(), raw.size());
                const auto dg = sh.finish();
                char hex[65] = {};
                for (int i = 0; i < 32; ++i) std::snprintf(hex + 2 * i, 3, "%02x", dg[i]);
                size_t at = 0;
                auto get = [&](void* dst, size_t n) { if (at + n > raw.size()) { if (!why) why = "the file is cut"; return false; } std::memcpy(dst, raw.data() + at, n); at += n; return true; };
                struct DspwEnt { uint64_t off; std::vector<uint8_t> out; };
                std::vector<DspwEnt> ents;
                uint64_t total = 0;
                char magic[8] = {};
                uint32_t ver = 0, ne = 0;
                uint64_t mb = 0;
                if (!why && get(magic, 8) && std::memcmp(magic, "INKTAPW1", 8) != 0) why = "not a TAPW file";   // dspw:magic
                if (!why && get(&ver, 4) && ver != 1) why = "not version 1";   // dspw:version
                if (!why && get(&mb, 8)) { if (mb > raw.size() - at) why = "the file is cut"; else at += (size_t)mb; }   // dspw:manifest_bytes, dspw:manifest
                if (!why) get(&ne, 4);   // dspw:n_entries
                for (uint32_t e = 0; !why && e < ne; ++e) {
                    uint32_t nl = 0, nd = 0;
                    int32_t fmt = 0;
                    uint64_t nb = 0;
                    if (!get(&nl, 4) || nl > 4096) { if (!why) why = "a bad name length"; break; }   // dspw:name_len
                    std::string nm(nl, '\0');
                    if (!get(&nm[0], nl) || !get(&fmt, 4) || !get(&nd, 4) || nd > 8) { if (!why) why = "a bad entry head"; break; }   // dspw:name, dspw:fmt, dspw:ndim
                    std::vector<int64_t> shp(nd);
                    for (uint32_t d = 0; d < nd && !why; ++d) get(&shp[d], 8);   // dspw:shape
                    if (why || !get(&nb, 8) || nb > raw.size() - at) { if (!why) why = "the file is cut"; break; }   // dspw:bytes
                    const uint8_t* src = raw.data() + at;   // dspw:raw
                    at += (size_t)nb;
                    const auto it = model_.man.dspark.find(nm);
                    if (nm.rfind("dspark.", 0) != 0 || it == model_.man.dspark.end()) { why = "a name that is not a drafter tensor of the pack"; break; }
                    const auto& ti = it->second;
                    if (shp != ti.shape) { why = "a shape that differs from the pack"; break; }
                    const int64_t rows = shp.empty() ? 1 : shp[0];
                    int64_t cols = 1;
                    for (size_t d = 1; d < shp.size(); ++d) cols *= shp[d];
                    const int64_t nel = rows * (shp.size() > 1 ? cols : 1) * (shp.empty() ? 0 : 1);
                    DspwEnt de{ti.off, {}};
                    if (fmt == ti.fmt) de.out.assign(src, src + nb);
                    else if (fmt == 101 && nb == (uint64_t)nel * 4) {   // F32 entry -> the pack format (codes: ink_cuda.cuh FMT_Q8ROW 100, FMT_F32 101, FMT_BF16 102)
                        const float* x = reinterpret_cast<const float*>(src);
                        if (ti.fmt == 102) {
                            de.out.resize((size_t)nel * 2);
                            for (int64_t i = 0; i < nel; ++i) {
                                uint32_t u; std::memcpy(&u, x + i, 4);
                                const uint16_t hb = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);   // round to nearest even
                                std::memcpy(de.out.data() + 2 * i, &hb, 2);
                            }
                        } else if (ti.fmt == 100 && shp.size() == 2) {
                            de.out.resize((size_t)(rows * 4 + rows * cols));
                            for (int64_t r0 = 0; r0 < rows; ++r0) {
                                float am = 0.0f;
                                for (int64_t c = 0; c < cols; ++c) am = std::max(am, std::fabs(x[r0 * cols + c]));
                                const float sc = am / 127.0f, inv = am > 0.0f ? 127.0f / am : 0.0f;
                                std::memcpy(de.out.data() + 4 * r0, &sc, 4);
                                for (int64_t c = 0; c < cols; ++c) {
                                    const long q = std::lround(x[r0 * cols + c] * inv);
                                    de.out[(size_t)(rows * 4 + r0 * cols + c)] = (uint8_t)(int8_t)std::max(-127L, std::min(127L, q));
                                }
                            }
                        } else { why = "a pack format that the loader does not write"; break; }
                    } else { why = "an entry format that is not F32 or the pack format"; break; }
                    if (de.out.size() != ti.bytes) { why = "the converted bytes differ from the pack tensor bytes"; break; }
                    total += de.out.size();
                    ents.push_back(std::move(de));
                }
                if (!why && ents.empty()) why = "no entry";
                if (!why) {
                    for (const auto& de : ents) INK_CK(cudaMemcpy(model_.d_trunk + de.off, de.out.data(), de.out.size(), cudaMemcpyHostToDevice));
                    ink_trace::dspw_rec("RUN", hex, (int)ents.size(), (unsigned long long)total, nullptr);
                } else {
                    std::fprintf(stderr, "[ink-dspw] refused: %s; the pack head stays\n", why);
                    ink_trace::dspw_rec("REFUSED", hex, 0, 0ull, why);
                }
            }
            dspark_->nods = model_.ds_cut_want || (ink_df2g::on() && model_.man.dspark.empty());   // ink/df2r4: no DSpark buffers (DFlash2 drafts); ink/df2g: + no DSpark tensor
            dspark_->init(eff_max_ctx_, 512);
            if (ink_df2g::on() && model_.man.dspark.empty() && !model_.ds_cut_want) ink_df2g::scope_off(dspark_->ready);   // ink/df2g: one slot, one GPU (else no drafter)
            if (ink_trace::drc()) {   // ink/drc: the RUN record at each request end
                ink_trace::drc_req_end_hook().fn = &InkCudaBackend::ink_drc_req_end_fn;
                ink_trace::drc_req_end_hook().ctx = this;
                std::fprintf(stderr, "[ink-drc] {\"tp\":\"SW\",\"drc\":1,\"test\":%d}\n", ink_trace::drc_test());
            }
            if (ink_trace::dsr()) {   // ink/dsr: the RUN record and the free event at each request end
                ink_trace::dsr_req_end_hook().fn = &InkCudaBackend::ink_dsr_req_end_fn;
                ink_trace::dsr_req_end_hook().ctx = this;
            }
        }
        size_t ink_vf_dsp = 0;   // ink/trace T1: free VRAM after the drafter init
        if (ink_trace::on()) cudaMemGetInfo(&ink_vf_dsp, &ink_vt);

        // Allocate snapshot buffer (3.83 MB) + selected hidden gather buffers
        if (!model_.ls_active) {
            d_sconv_snap_ = strata::ink::dalloc<float>((size_t)strata::ink::kInkVisits * 3 * strata::ink::kInkSconvCh);
        }
        d_h_sel_      = strata::ink::dalloc<float>((size_t)runner_->max_batch * strata::ink::kInkHidden);
        d_sel_idx_    = strata::ink::dalloc<int32_t>(runner_->max_batch);
        if (ink_trace::e2_on()) {   // ink/e2: active, or standby (the shipped path, arena released) when the run is out of its scope
            e2_ = std::make_unique<strata::ink::InkKvOps>(model_, *runner_, dspark_.get());
            e2_->start();
        }
        if (ink_trace::df2() && dspark_ && dspark_->ready) {   // ink/df2: the DFlash2 drafter beside DSpark (DSpark stays the fall-back of a step)
            const size_t ink_df2_base = strata::ink::InkDF2::card_need(ink_trace::df2_file());   // weights + 1 ring + buffers; 0 = no file
            const size_t msf_extra_b = (msf_want && ink_df2_base > 0)
                ? ((size_t)(max_slots_ - 1) * (strata::ink::InkDF2::ring_bytes() + (size_t)strata::ink::kInkVisits * 3 * strata::ink::kInkSconvCh * 4)
                   + (ink_trace::msf2_batch_draft() ? strata::ink::InkDF2::batch_scratch_bytes(max_slots_) : 0))
                : 0;   // ink/msf + ink/msf2: K - 1 extra DF2 rings + ShortConv snapshots + batched draft scratch
            const size_t ink_df2_need = ink_df2_base + msf_extra_b;
            int ink_df2_slabs = 0;
            long long ink_df2_freed = 0;
            if (ink_df2_need > 0 && e2_ && (e2_->state == 2 || (ink_trace::pfdet() && model_.e2_loaded && e2_->tier == 1 && model_.hybrid.e2_arena != nullptr))) {
                size_t vf = 0, vt = 0;
                if (strata::ink::ink_cuda_mem_info(&vf, &vt) == cudaSuccess) {
                    const size_t pf_df2_thr = (ink_trace::pfdet() && e2_->state == 1 && !(ink_trace::msfe2() && msf_want))
                        ? (ink_df2_need + ink_one_rows::mib_bytes("pair.reserve.pfdet_df2_slack_mib")) : (ink_df2_need + (size_t)ink_one_rows::floor_bytes());
                    const uint64_t gran = model_.e2_chunk_bytes();
                    if (vf < pf_df2_thr && gran > 0) {
                        const int need_ch = static_cast<int>((pf_df2_thr - vf + gran - 1) / gran);
                        ink_df2_slabs = e2_->demote_chunks(need_ch, msf_want ? "msf" : "df2");
                        ink_df2_freed = static_cast<long long>(ink_df2_slabs) * static_cast<long long>(gran);
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
            if (ink_trace::msfe2() && msf_want && ink_df2_need > 0) {   // ink/msfe2: the room check after the E2 demotes, before the DF2 and MSF card allocations
                size_t msfe2_vf = 0, msfe2_vt = 0;
                if (strata::ink::ink_cuda_mem_info(&msfe2_vf, &msfe2_vt) != cudaSuccess) { (void)cudaGetLastError(); msfe2_vf = 0; }
                const size_t msfe2_want = ink_df2_need + (size_t)ink_one_rows::floor_bytes();   // ink/msfe2: the target of the room loop above
                if (msfe2_vf < msfe2_want) {   // ink/msfe2: a clean refusal (the caller exits 1), not a CUDA out of memory in init_extra_rings
                    ink_trace::msfe2_rec("REFUSED", "room", max_slots_, e2_ ? e2_->state : -1, msfe2_vf, ink_df2_need, ink_one_rows::floor_bytes(), ink_df2_slabs, ink_df2_freed);
                    err = "INK_MSFE2: the card room for DF2 and " + std::to_string(max_slots_) + " MSF slots is short after " +
                          std::to_string(ink_df2_slabs) + " E2 demotes (E2 state " + std::to_string(e2_ ? e2_->state : -1) + "): " +
                          std::to_string((long long)(msfe2_vf >> 20)) + " MiB free, " + std::to_string((long long)((msfe2_want + 1048575) >> 20)) + " MiB necessary";
                    return false;
                }
            }
            df2_ = std::make_unique<strata::ink::InkDF2>(*runner_);
            df2_->room_slabs = ink_df2_slabs;
            df2_->room_bytes = ink_df2_freed;
            if (!(ink_one_dr::on() ? one_dr_.open_df2(ink_trace::df2_file(), *runner_, df2_.get(), ink_trace::dntc_verify() ? 0 : 1) : df2_->init(ink_trace::df2_file()))) {   // one/core3 v2: port open over strata_reader, off = parent init; the else block below runs for both
                if (ink_trace::pfdet() && !ink_trace::df2_file().empty()) {   // ink/pfdet D2: loud DF2_FAIL record + clean init stop
                    size_t vf_d = 0, vt_d = 0;
                    (void)strata::ink::ink_cuda_mem_info(&vf_d, &vt_d, model_.primary_gpu);
                    char dbuf[448];
                    std::snprintf(dbuf, sizeof(dbuf),
                                  "\"e2_loaded\":%d,\"e2_state\":%d,\"e2_tier\":%d,\"arena_kind\":%d,\"arena_short\":%d,\"room_slabs\":%d,\"room_mib\":%.1f,"
                                  "\"free_mib\":%.1f,\"need_mib\":%.1f,\"why\":\"INK_PFDET=1 refuses silent DFlash2 drop to M=1 plain decode\"",
                                  model_.e2_loaded ? 1 : 0, e2_ ? e2_->state : 0, e2_ ? e2_->tier : 0, model_.hybrid.e2_arena_kind,
                                  model_.hybrid.e2_arena_short ? 1 : 0, ink_df2_slabs, (double)ink_df2_freed / 1048576.0,
                                  (double)vf_d / 1048576.0, (double)ink_df2_need / 1048576.0);
                    ink_trace::pfdet_rec("DF2_FAIL", dbuf);
                    df2_.reset();
                    err = "INK_PFDET=1: the DFlash2 drafter did not load (card memory); no silent plain decode";
                    cleanup();
                    return false;
                }
                df2_.reset();
            }
            else {
                dspark_->df2_hold = true;   // ink/df2: DSpark takes no taps and does not grow
                if (ink_trace::swap()) {   // ink/swapdr: the active path for rollback + one RUN record a process (coverage)
                    df2_cur_path_ = ink_trace::df2_file();
                    ink_trace::swap_rec("RUN", "drafter", df2_cur_path_.c_str(), "", "", 0.0, 0.0, 0.0, 0.0, 0.0, 0ull,
                                        -1.0, -1.0, -1.0, 0, 1, "armed");
                }
                if (msf_want && !model_.ls_active) {   // ink/msf: allocate K-1 extra DF2 rings and per-slot ShortConv snapshots
                    df2_->init_extra_rings(max_slots_);
                    d_sconv_snap_msf_.assign((size_t)max_slots_, nullptr);
                    d_sconv_snap_msf_[0] = d_sconv_snap_;
                    for (int s = 1; s < max_slots_; ++s) {
                        d_sconv_snap_msf_[(size_t)s] = strata::ink::dalloc<float>((size_t)strata::ink::kInkVisits * 3 * strata::ink::kInkSconvCh);
                    }
                    msf_snap_ready_.assign((size_t)max_slots_, false);
                    msf_snap_p0_.assign((size_t)max_slots_, 0);
                    msf_snap_M_.assign((size_t)max_slots_, 0);
                    msf_snap_path_.assign((size_t)max_slots_, std::array<int32_t, strata::ink::kInkMaxTree>{});
                    if (ink_trace::msf2_batch_draft()) df2_->init_batch_scratch(max_slots_);   // ink/msf2
                    msf_active_ = true;
                    if (ink_trace::msf2()) ink_trace::msf2_rec(max_slots_, msf2_park_n_, kv_dtype_ == KvDtype::FP8_E4M3 ? 1 : 0, eff_chunk,
                                                               ink_trace::msf2_pf_gqa3() ? 1 : 0, ink_trace::msf2_maxm(),
                                                               ink_trace::msf2_batch_draft() ? 1 : 0, ink_trace::msf2_head1() ? 1 : 0,
                                                               ink_trace::pfx() ? 1 : 0);
                }
            }
            if (ink_trace::msfe2() && msf_want) {   // ink/msfe2: the one record of a run with MSF wanted; MSF not active = a clean refusal
                size_t msfe2_vf = 0, msfe2_vt = 0;
                if (strata::ink::ink_cuda_mem_info(&msfe2_vf, &msfe2_vt) != cudaSuccess) { (void)cudaGetLastError(); msfe2_vf = 0; }
                ink_trace::msfe2_rec(msf_active_ ? "RUN" : "REFUSED", msf_active_ ? "ok" : "df2", max_slots_, e2_ ? e2_->state : -1, msfe2_vf,
                                     ink_df2_need, ink_one_rows::floor_bytes(), ink_df2_slabs, ink_df2_freed);
                if (!msf_active_) {   // ink/msfe2: else the run takes 2 card slots with MSF off (the DPS-SER v1 path, not K = 1)
                    err = "INK_MSFE2: MSF wanted " + std::to_string(max_slots_) + " card slots, but MSF is not active after the DFlash2 init "
                          "(see the [ink-df2] line)";
                    return false;
                }
            }
            if (msf_active_ && ink_trace::msf2_e2zero()) {   // ink/msf2-e2zero: promote init-demoted slabs back before req 0
                const int pr = e2_ ? e2_->promote_slabs("msf2-init") : 0;
                size_t zvf = 0, zvt = 0;
                if (strata::ink::ink_cuda_mem_info(&zvf, &zvt) != cudaSuccess) { (void)cudaGetLastError(); zvf = 0; }
                ink_trace::msf2_e2zero_rec(max_slots_, msf2_park_n_, eff_chunk, runner_->kv_dev_ctx, pr,
                                           e2_ ? e2_->off_card() : 0ll, (long long)(zvf >> 20));
            }
        }
        if (dspark_ && dspark_->nods && !df2_) {   // ink/df2r4: DSpark has no buffers and no weights: no drafter (plain decode)
            dspark_->ready = false;
            ink_trace::df2r4_nodraft("INK_DF2_NO_DSPARK=1 and DFlash2 did not load");
        }
        // one/b1e (d5026839f + 52954a6a0): with the pool's K/V in virtual memory and --kv-offload off, set max_ctx after the drafter and workspaces loaded
        // to what the card holds (free memory + the pool tail that may leave, 256 MiB kept free), never above what was asked for. Pool off: kv_vmm is false.
        if (runner_->kv_vmm && runner_->kv_offload_mode < 0) {
            size_t vf = 0, vt = 0;
            if (strata::ink::ink_cuda_mem_info(&vf, &vt, gpu_id_) == cudaSuccess) {
                const size_t per_pos = kv_bytes_per_position();
                const uint64_t room_src = (uint64_t)vf + model_.elastic_sec4.reclaimable_bytes();
                const int reach_a = strata::ink::poolad::kv_reach_ctx(runner_->kv_alloc_ctx, room_src, STRATA_KV_POOL_FLOOR_DFLT, per_pos,
                                                                      std::max(runner_->max_ctx, runner_->kv_req_ctx));
                if (reach_a != runner_->max_ctx) {
                    std::fprintf(stderr, "[InkCUDA] max_ctx %d -> %d: what the card holds with the drafter and the workspaces loaded (%.0f MiB free, %.0f MiB pool tail, %zu B per position, 256 MiB kept free)\n",
                                 runner_->max_ctx, reach_a, (double)vf / 1048576.0, (double)model_.elastic_sec4.reclaimable_bytes() / 1048576.0, per_pos);
                    runner_->max_ctx = reach_a;
                    eff_max_ctx_ = reach_a;
                    if (dspark_) dspark_->max_ctx = reach_a;
                    if (reach_a > runner_->kv_dev_ctx) {
                        const unsigned long long free_rm = strata_kv_pool_free_room(vf, STRATA_KV_POOL_FLOOR_DFLT);
                        const unsigned long long full_b = (unsigned long long)reach_a * per_pos;
                        const unsigned long long need_ev = full_b > free_rm ? full_b - free_rm : 0ull;
                        model_.elastic_arena_plan = std::max<uint64_t>(model_.elastic_arena_plan,
                            std::min<uint64_t>(model_.elastic_sec4.reclaimable_bytes(), (uint64_t)need_ev + need_ev / 8 + static_cast<uint64_t>(ink_one_rows::mib_bytes("pair.reserve.vmm_evict_slack_mib"))));
                    }
                }
            }
        }
        // one/b1e (d5026839f + 52954a6a0): STRATA_ONE_KV_PREALLOC=1 (old STRATA_INK_KV_PREALLOC=1) maps max_ctx at start-up; unset or 0 = parent.
        if (strata::ink::poolad::kv_prealloc_wanted()) {
            if (runner_->kv_vmm) {
                if (!runner_->kv_prealloc_all() ||
                    (dspark_ && dspark_->ready && !dspark_->df2_hold && !dspark_->nods && !dspark_->ensure_ctx_cap(runner_->max_ctx))) {
                    err = "kv-prealloc: the global K/V for the whole context (" + std::to_string(runner_->max_ctx) +
                          " tokens) does not fit in the card next to the model; use a smaller --max-context";
                    cleanup();
                    return false;
                }
            } else {
                std::fprintf(stderr, "[InkCUDA] kv-prealloc ignored: it needs one slot on one card with the elastic pool K/V in virtual memory (here: %s)\n",
                             max_slots_ != 1 ? "several slots" : (model_.ls_active ? "layer split" : "pool off, no virtual memory, or the context fits at the start"));
            }
        }
        slot_alloc_.assign(max_slots_, false);
        snap_active_.assign(max_slots_, false);
        snap_p0_.assign(max_slots_, 0);
        snap_M_.assign(max_slots_, 0);
        prompt_ckpts_.assign(max_slots_, PromptCkpt{});
        if (ink_trace::on()) ink_t1(opts, ink_loops, ink_vf0, ink_vf_load, ink_vf_runner, ink_vf_dsp, ink_vt);   // ink/trace T1
        if (ink_trace::rm_ctl()) ink_trace::rm_sw_rec(runner_->use_cuda_graph ? 1 : 0, model_.ls_active ? 1 : 0);   // ink/rm: SW
        if (ink_trace::on() || ink_trace::b1_any()) ink_b1_init();   // ink/b1: SW; with INK_TRACE also FMT and the T9 hook
        if (ink_trace::rtsnk_any()) ink_trace::rtsnk_sw_rec(runner_->use_cuda_graph ? 1 : 0, model_.ls_active ? 1 : 0);   // ink/RTSNK: SW
        if (ink_trace::hdq_any()) ink_hdq_init();   // ink/hdq: SW
        if (ink_trace::pfdet() && e2_ && e2_->state == 1 && model_.hybrid.e2_arena != nullptr) {   // ink/pfdet D1: free the deferred arena if unused
            if (model_.e2_off_card_chunks() == 0) model_.hybrid.e2_free_arena();
        }
        if (ink_trace::pfdet()) {   // ink/pfdet: one INIT record after the E2 and DFlash2 init
            size_t vf_end = 0, vt_end = 0;
            (void)strata::ink::ink_cuda_mem_info(&vf_end, &vt_end, model_.primary_gpu);
            const int pf_off_end = static_cast<int>(model_.e2_off_card_chunks());
            char ibuf[512];
            std::snprintf(ibuf, sizeof(ibuf),
                          "\"path\":\"%s\",\"e2_loaded\":%d,\"e2_state\":%d,\"e2_tier\":%d,\"slabs_off\":%d,\"arena_kept\":%d,\"arena_kind\":%d,"
                          "\"arena_short\":%d,\"a4\":%d,\"df2_ready\":%d,\"df2_slabs\":%d,\"kv_dev\":%d,\"kv_host\":%d,\"max_batch\":%d,\"tree_cap\":%d,"
                          "\"screen\":%d,\"vf_end_mib\":%.2f",
                          runner_->pfdet_path == 1 ? "tc" : "gqa3", model_.e2_loaded ? 1 : 0, e2_ ? e2_->state : 0, e2_ ? e2_->tier : 0,
                          pf_off_end, model_.hybrid.e2_arena != nullptr ? 1 : 0, model_.hybrid.e2_arena_kind, model_.hybrid.e2_arena_short ? 1 : 0,
                          ink_trace::pfdet_a4() ? 1 : 0, (df2_ && df2_->ready) ? 1 : 0, df2_ ? df2_->room_slabs : 0,
                          runner_->kv_dev_ctx, runner_->kv_host_ctx, runner_->max_batch, runner_->tree_cap,
                          model_.unembed_screen.ready ? 1 : 0, (double)vf_end / 1048576.0);
            ink_trace::pfdet_rec("INIT", ibuf);
        }
        if (e2_) e2_->reserve_anchor(max_slots_);   // U-B3a-4 (B0-59): V_T1, the clean card budget after the whole load, for the live reserve rule
        if (e2_) e2_->reserve_lend_cb = [this]() -> size_t { return lend_idle_df2_rings(); };   // U-B3a-4 fix (review MAJOR 1): the fall path lends the idle extra-slot drafter rings
        if (e2_) e2_->reserve_lent_cb = [this]() -> size_t { return lent_df2_ring_bytes(); };   // U-B3a-4g change C: the bytes of the rings that are lent now (the budget and the rise count them)
        // U-B3a-4e (RULING-B3A-GATE4.md 3.1): N = the sessions in work. The serve loop tells (ink_e2::e2_work_set) at the admit (before the prefill); a request end only clears the flag (U-B3a-4g change B).
        // Not slot_alloc_: the loop allocates all P slots at the start, so N was P for the whole process. queue_depth comes from the serve loop probe (a fall is held while lines wait).
        one_admit::work_tracker().on_admit = [this](int n_now) { if (e2_) e2_->reserve_session_change(n_now, queue_depth_now()); };
        strata::ink::ink_post_admit_hard() = one_place_hard() != 0;   // U-B3a-4 fix (review MAJOR 2): after the admit a cudaErrorMemoryAllocation under STRICT is [one-fault] and exit 2
        initialized_ = true;
        return true;
    }

    bool alloc_slot(int slot, int /*max_ctx*/, KvDtype /*kv_dtype*/, std::string& err) override {
        if (msf2_park_n_ > 0) {   // ink/msf2: P logical sessions on K resident card slots
            if (!initialized_ || slot < 0 || slot >= msf2_park_n_) { err = "invalid slot " + std::to_string(slot); return false; }
            reset_slot(slot);
            return true;
        }
        if (dps2_n_ > 0) {   // ink/dpsser2: a session; card slot 0 is allocated once
            if (!initialized_ || slot < 0 || slot >= dps2_n_) { err = "invalid slot " + std::to_string(slot); return false; }
            slot_alloc_[0] = true;
            reset_slot(slot);
            return true;
        }
        if (!initialized_ || slot < 0 || slot >= max_slots_) {
            err = "invalid slot " + std::to_string(slot);
            return false;
        }
        slot_alloc_[slot] = true;
        reset_slot(slot);
        return true;
    }

    void free_slot(int slot) override {
        if (msf2_park_n_ > 0) {   // ink/msf2
            if (slot < 0 || slot >= msf2_park_n_) return;
            const int c = msf2_card_of_[(size_t)slot];
            if (c >= 0) {
                msf2_owner_[(size_t)c] = -1; msf2_card_of_[(size_t)slot] = -1; msf2_hi_[(size_t)c] = 0;
                slot_alloc_[c] = false; snap_active_[c] = false;
                if (e2_ && ink_trace::tm1()) e2_->tm1_forget(c);   // one/portms-tm1 T2
                if (c < (int)msf_snap_ready_.size()) msf_snap_ready_[(size_t)c] = false;
                if (c < (int)prompt_ckpts_.size()) prompt_ckpts_[c] = PromptCkpt{};
                if (c == 0) tree_snap_ready_ = false;
            }
            dps2_drop(slot, true);
            return;
        }
        if (dps2_n_ > 0) {   // ink/dpsser2
            if (slot < 0 || slot >= dps2_n_) return;
            if (slot != dps2_bound_) { dps2_drop(slot, true); return; }
            slot = 0;
        }
        if (slot >= 0 && slot < max_slots_) {
            slot_alloc_[slot] = false;
            if (e2_ && ink_trace::tm1()) e2_->tm1_forget(slot);   // one/portms-tm1 T2
            snap_active_[slot] = false;
            if (slot < (int)prompt_ckpts_.size()) prompt_ckpts_[slot] = PromptCkpt{};
            if (slot == dps_bound_) tree_snap_ready_ = false;   // ink/dpsser: the bound slot (0 when off)
        }
    }

    // U-B3a-4 fix (review MAJOR 3): the queue source of the reserve rule. The serve loop gives a probe (the request lines that wait in its input queue now). No probe = 0.
    void set_queue_probe(std::function<int()> probe) override { queue_probe_ = std::move(probe); }
    int queue_depth_now() const { return queue_probe_ ? std::max(0, queue_probe_()) : 0; }

    // U-B3a-4 fix (review MAJOR 1): the fall path of the reserve rule lends the card rings of the idle extra drafter slots (core/one_lend.hpp). U-B3a-4e: a slot is idle when it has no request in work
    // (ink_e2::e2_work_on false; with msf2 parking the card slot has no owner, slot_alloc_ false). A slot with a prefix for reuse is idle too. Not with dps2 (one card slot only). Returns the bytes freed.
    // The ring comes back at its next bind_ring: the reset of that slot, or the first step of a request that reuses its prefix (no reset runs there; the rise at the admit ran before that step).
    size_t lend_idle_df2_rings() {
        if (!df2_ || !df2_->ready || !msf_active_ || dps2_n_ > 0) return 0;
        std::vector<char> busy(static_cast<size_t>(max_slots_), 0);
        for (int o = 0; o < max_slots_; ++o) busy[static_cast<size_t>(o)] = (msf2_park_n_ > 0 ? slot_alloc_[static_cast<size_t>(o)] : one_admit::work_tracker().is_on(o)) ? 1 : 0;
        return df2_->lend_idle_rings(busy);
    }
    // U-B3a-4g change C (ESC-REH5-FAULT.md 3.1): the bytes of the rings that are lent now = ring_bytes() times the count of rings with lent true (ink_df2.cuh lend_idle_rings, return_ring_).
    size_t lent_df2_ring_bytes() const {
        if (!df2_ || !df2_->ready) return 0;
        size_t n = 0;
        for (const auto& rs : df2_->rings_) n += rs.lent ? 1 : 0;
        return n * strata::ink::InkDF2::ring_bytes();
    }

    void reset_slot(int slot) override {
        if (msf2_park_n_ > 0) {   // ink/msf2
            if (slot < 0 || slot >= msf2_park_n_) return;
            const int c = msf2_card_of_[(size_t)slot];
            if (c < 0) { dps2_drop(slot, false); ++ink_trace::dpsser_state().lazy_resets; return; }
            msf2_hi_[(size_t)c] = 0;
            slot = c;
        }
        if (dps2_n_ > 0) {   // ink/dpsser2
            if (slot < 0 || slot >= dps2_n_) return;
            if (slot != dps2_bound_) { dps2_drop(slot, false); ++ink_trace::dpsser_state().lazy_resets; return; }
            slot = 0;
            dps2_hi_ = 0;
        }
        if (!initialized_ || slot < 0 || slot >= max_slots_) return;
        if (slot < (int)card_pos_.size()) card_pos_[(size_t)slot] = 0;
        runner_->reset_slot(slot);
        if (msf_active_ && slot < (int)msf_snap_ready_.size()) msf_snap_ready_[(size_t)slot] = false;
        if (ink_trace::on()) ink_trace::t7("reset", slot, "-", 0, 0, 0, 0, 0.0, 0);   // ink/trace T7
        bool other_live = false;   // ink/msf: do not shrink shared kv_dev_ctx while another forest slot holds live KV
        if (msf_active_ || ink_trace::ms3()) {   // one/portms-ms3
            for (int o = 0; o < max_slots_; ++o) if (o != slot && slot_alloc_[o]) { other_live = true; break; }
        }
        if (e2_ && ink_trace::tm1()) {   // one/portms-tm1: forget this slot; other live slots keep only their need on the card (T3)
            e2_->tm1_forget(slot);
            if (other_live) e2_->tm1_reset();
        }
        if (msf_active_ && df2_) df2_->reset_slot(slot);   // ink/msf: clear only this slot's DF2 ring (U-B3a-4e: N changed at the admit, before this reset, by the work hook; so the rise (demote) came before bind_ring gives a lent ring back)
        if (one_dr_.active()) one_dr_.lkt_reset(slot);   // U-DR-BIND: WP9C lkt_reset
        if (e2_) {   // ink/e2 + ink/msf2-e2zero: shrink KV only when !other_live, always allow slab-only promote in N>=2
            if (!other_live) e2_->on_reset();
            else if (ink_trace::msf2_e2zero()) e2_->promote_slabs("msf2-reset");
        }
        snap_active_[slot] = false;
        if (slot < (int)prompt_ckpts_.size()) prompt_ckpts_[slot].valid = false;
        if (slot == dps_bound_) { dspark_slot_ = -1; tree_snap_ready_ = false; }   // ink/dpsser: the bound slot (0 when off)
        if (ink_trace::df2ms() && df2_ && slot == dps_bound_) { df2_->reset(); ++ink_trace::df2ms_stats().resets; }   // ink/df2ms
        if (ink_trace::dpsser()) dps_drop(slot);   // ink/dpsser
    }

    // #6627: Save/restore slot's ShortConv (3.83 MB) + 40 SWA KV ring windows (<=160 MiB in host RAM) + DSpark SWA KV
    // so multi-turn chats and exact repeats reuse the full prior prompt even if hidden thinking or trailing tokens diverged!
    bool save_prompt_checkpoint(int slot, int seq_len) override {
        if (msf2_park_n_ > 0) { if (slot < 0 || slot >= msf2_park_n_ || msf2_card_of_[(size_t)slot] < 0) return false; slot = msf2_card_of_[(size_t)slot]; }   // ink/msf2
        if (dps2_n_ > 0) { if (slot != dps2_bound_) return false; slot = 0; }   // ink/dpsser2
        if (!initialized_ || slot < 0 || slot >= max_slots_ || model_.ls_active || !d_sconv_snap_) return false;
        if (seq_len <= 0 || max_slots_ > 8) return false;
        const double ink_t7_t0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/trace T7
        auto& ck = prompt_ckpts_[slot];
        ck.valid = false;
        ck.seq_len = seq_len;
        // 1. Copy 48-visit ShortConv state via d_sconv_snap_ -> host RAM (3.83 MB)
        const size_t sc_elems = (size_t)strata::ink::kInkVisits * 3 * strata::ink::kInkSconvCh;
        ck.sconv.resize(sc_elems);
        strata::ink::k_ink_sconv_slot_copy<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
            runner_->d_sconv_pool_arr, d_sconv_snap_, slot, runner_->max_slots, true);
        INK_CK(cudaMemcpyAsync(ck.sconv.data(), d_sconv_snap_, sc_elems * sizeof(float), cudaMemcpyDeviceToHost, runner_->st));
        // 2. Copy active SWA KV ring window [start_pos .. seq_len-1] for all 40 SWA visits
        const int start_pos = std::max(0, seq_len - strata::ink::kInkSwaWin);
        const int n_pos = seq_len - start_pos;
        ck.swa_start = start_pos;
        ck.swa_len = n_pos;
        ck.swa_k.clear(); ck.swa_v.clear(); ck.swa_ksc.clear(); ck.swa_vsc.clear();
        {   // UB-T9: one allocation for each array before the async copies (a page-locked vector must not move while they run). Switch unset: no call.
            one_ckpt_state();
            size_t nk = 0, nv = 0, nks = 0, nvs = 0;
            for (int v = 0; v < strata::ink::kInkVisits; ++v) {
                const auto& kvd = runner_->kv_desc[v];
                if (!kvd.is_swa) continue;
                if (kvd.kv_fmt == 0) {
                    nk += (size_t)n_pos * strata::ink::kInkKVDim * sizeof(__half);
                    nv += (size_t)n_pos * strata::ink::kInkKVDim * sizeof(__half);
                } else {
                    const size_t v_stride = (kvd.kv_fmt == 3) ? (strata::ink::kInkKVDim / 2) : strata::ink::kInkKVDim;
                    nk += (size_t)n_pos * strata::ink::kInkKVDim;
                    nv += (size_t)n_pos * v_stride;
                    nks += (size_t)n_pos * strata::ink::kInkKVHeads * sizeof(float);
                    nvs += (size_t)n_pos * strata::ink::kInkKVHeads * sizeof(float);
                }
            }
            one_ckpt_reserve(ck.swa_k, nk); one_ckpt_reserve(ck.swa_v, nv); one_ckpt_reserve(ck.swa_ksc, nks); one_ckpt_reserve(ck.swa_vsc, nvs);
        }
        for (int v = 0; v < strata::ink::kInkVisits; ++v) {
            const auto& kv = runner_->kv_desc[v];
            if (!kv.is_swa) continue;
            const int cap = kv.cap_pos;
            const int p0 = start_pos % cap;
            const int seg1 = std::min(n_pos, cap - p0);
            const int seg2 = n_pos - seg1;
            const size_t slot_base = (size_t)slot * cap;
            auto copy_d2h = [&](const void* base, size_t elem_b, size_t stride_elems, OnePinnedVec<uint8_t>& dst) {
                const size_t off = dst.size();
                dst.resize(off + (size_t)n_pos * stride_elems * elem_b);
                const uint8_t* bp = reinterpret_cast<const uint8_t*>(base);
                INK_CK(cudaMemcpyAsync(dst.data() + off, bp + (slot_base + p0) * stride_elems * elem_b,
                                       (size_t)seg1 * stride_elems * elem_b, cudaMemcpyDeviceToHost, runner_->st));
                if (seg2 > 0) {
                    INK_CK(cudaMemcpyAsync(dst.data() + off + (size_t)seg1 * stride_elems * elem_b,
                                           bp + slot_base * stride_elems * elem_b,
                                           (size_t)seg2 * stride_elems * elem_b, cudaMemcpyDeviceToHost, runner_->st));
                }
            };
            if (kv.kv_fmt == 0) {
                copy_d2h(kv.k_f16, sizeof(__half), strata::ink::kInkKVDim, ck.swa_k);
                copy_d2h(kv.v_f16, sizeof(__half), strata::ink::kInkKVDim, ck.swa_v);
            } else {
                const size_t v_stride = (kv.kv_fmt == 3) ? (strata::ink::kInkKVDim / 2) : strata::ink::kInkKVDim;
                copy_d2h(kv.k_f8, 1, strata::ink::kInkKVDim, ck.swa_k);
                copy_d2h(kv.v_f8, 1, v_stride, ck.swa_v);
                copy_d2h(kv.k_sc, sizeof(float), strata::ink::kInkKVHeads, ck.swa_ksc);
                copy_d2h(kv.v_sc, sizeof(float), strata::ink::kInkKVHeads, ck.swa_vsc);
            }
        }
        // 3. Save DSpark SWA-1025 context KV (layers 0 & 2) + f_rnn row at seq_len-1 for slot 0
        ck.has_dspark = false;
        if (slot == dps_bound_ && dspark_ && dspark_->ready && !dspark_->nods && dspark_slot_ == dps_bound_) {   // ink/dpsser: the bound slot (0 when off); ink/df2r4: no buffers
            ck.dspark_k.clear(); ck.dspark_v.clear();
            {   // UB-T9: the DSpark context arrays, one allocation each (switch unset: no call)
                size_t nd = 0;
                for (int il = 0; il < 3; ++il) {
                    if (model_.man.c.dspark_is_swa[il] == 0) continue;
                    nd += (size_t)(seq_len - std::max(0, seq_len - model_.man.c.dspark_swa_win)) * strata::ink::kInkKVDim * sizeof(__half);
                }
                one_ckpt_reserve(ck.dspark_k, nd); one_ckpt_reserve(ck.dspark_v, nd);
            }
            for (int il = 0; il < 3; ++il) {
                if (model_.man.c.dspark_is_swa[il] == 0) continue;
                const int cap = dspark_->ctx_cap[il];
                const int s0 = std::max(0, seq_len - model_.man.c.dspark_swa_win);
                const int np = seq_len - s0;
                const int p0 = s0 % cap;
                const int seg1 = std::min(np, cap - p0);
                const int seg2 = np - seg1;
                auto copy_ds = [&](const __half* src, OnePinnedVec<uint8_t>& dst) {
                    const size_t row_b = (size_t)strata::ink::kInkKVDim * sizeof(__half);
                    const size_t off = dst.size();
                    dst.resize(off + (size_t)np * row_b);
                    const uint8_t* bp = reinterpret_cast<const uint8_t*>(src);
                    INK_CK(cudaMemcpyAsync(dst.data() + off, bp + (size_t)p0 * row_b, (size_t)seg1 * row_b, cudaMemcpyDeviceToHost, runner_->st));
                    if (seg2 > 0) {
                        INK_CK(cudaMemcpyAsync(dst.data() + off + (size_t)seg1 * row_b, bp, (size_t)seg2 * row_b, cudaMemcpyDeviceToHost, runner_->st));
                    }
                };
                copy_ds(dspark_->d_ctx_k[il], ck.dspark_k);
                copy_ds(dspark_->d_ctx_v[il], ck.dspark_v);
            }
            ck.dspark_frnn.resize(strata::ink::kInkHidden);
            const int fr_slot = (seq_len - 1) % dspark_->frnn_cap;
            INK_CK(cudaMemcpyAsync(ck.dspark_frnn.data(), dspark_->d_f_rnn + (size_t)fr_slot * strata::ink::kInkHidden,
                                   (size_t)strata::ink::kInkHidden * sizeof(float), cudaMemcpyDeviceToHost, runner_->st));
            ck.has_dspark = true;
        }
        if (df2_ && msf_active_ && slot >= 0 && slot < max_slots_) { df2_->bind_ring(slot); df2_->ckpt_save(ck.df2, seq_len); }   // ink/msf v8 (d): the ring of this slot
        else if (df2_ && slot == dps_bound_) df2_->ckpt_save(ck.df2, seq_len);   // ink/df2: queued copies; the sync below ends them
        else ck.df2.clear();
        INK_CK(cudaStreamSynchronize(runner_->st));
        ck.valid = true;
        if (ink_trace::on()) {   // ink/trace T7
            const size_t b = ck.sconv.size() * sizeof(float) + ck.swa_k.size() + ck.swa_v.size() + ck.swa_ksc.size() + ck.swa_vsc.size() +
                             ck.dspark_k.size() + ck.dspark_v.size() + ck.dspark_frnn.size() * sizeof(float);
            ink_trace::t7("ckpt_save", slot, "-", 0, 0, 0, seq_len, ink_trace::now_ms() - ink_t7_t0, (long long)b);
        }
        return true;
    }

    bool restore_prompt_checkpoint(int slot, int seq_len) override {
        if (msf2_park_n_ > 0) {   // ink/msf2
            if (slot < 0 || slot >= msf2_park_n_) return false;
            const int c = msf2_card_of_[(size_t)slot];
            if (c < 0) return dps2_lazy_restore(slot, seq_len);
            msf2_hi_[(size_t)c] = seq_len;
            slot = c;
        }
        if (dps2_n_ > 0) {   // ink/dpsser2
            if (slot < 0 || slot >= dps2_n_) return false;
            if (slot != dps2_bound_) return dps2_lazy_restore(slot, seq_len);
            slot = 0;
        }
        if (!initialized_ || slot < 0 || slot >= max_slots_ || model_.ls_active || !d_sconv_snap_) return false;
        if (slot >= (int)prompt_ckpts_.size()) return false;
        const auto& ck = prompt_ckpts_[slot];
        if (!ck.valid || ck.seq_len != seq_len) return false;
        if (e2_ && seq_len > 0) e2_->reserve_before_restore(one_admit::work_tracker().count(), seq_len);   // FIX-INK-RES-ORDER: reserve before restore touches card memory
        const double ink_t7_t0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/trace T7
        if (slot < (int)card_pos_.size()) card_pos_[(size_t)slot] = seq_len;
        snap_active_[slot] = false;
        if (slot == dps_bound_) tree_snap_ready_ = false;   // ink/dpsser: the bound slot (0 when off)
        // 1. Restore ShortConv state
        const size_t sc_elems = (size_t)strata::ink::kInkVisits * 3 * strata::ink::kInkSconvCh;
        INK_CK(cudaMemcpyAsync(d_sconv_snap_, ck.sconv.data(), sc_elems * sizeof(float), cudaMemcpyHostToDevice, runner_->st));
        strata::ink::k_ink_sconv_slot_copy<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
            runner_->d_sconv_pool_arr, d_sconv_snap_, slot, runner_->max_slots, false);
        // 2. Restore 40 SWA KV ring windows (Global KV is append-only and already intact at [0..seq_len-1]!)
        size_t ok = 0, ov = 0, oks = 0, ovs = 0;
        const int start_pos = ck.swa_start;
        const int n_pos = ck.swa_len;
        for (int v = 0; v < strata::ink::kInkVisits; ++v) {
            const auto& kv = runner_->kv_desc[v];
            if (!kv.is_swa) continue;
            const int cap = kv.cap_pos;
            const int p0 = start_pos % cap;
            const int seg1 = std::min(n_pos, cap - p0);
            const int seg2 = n_pos - seg1;
            const size_t slot_base = (size_t)slot * cap;
            auto copy_h2d = [&](void* base, size_t elem_b, size_t stride_elems, const OnePinnedVec<uint8_t>& src, size_t& off) {
                uint8_t* bp = reinterpret_cast<uint8_t*>(base);
                INK_CK(cudaMemcpyAsync(bp + (slot_base + p0) * stride_elems * elem_b, src.data() + off,
                                       (size_t)seg1 * stride_elems * elem_b, cudaMemcpyHostToDevice, runner_->st));
                if (seg2 > 0) {
                    INK_CK(cudaMemcpyAsync(bp + slot_base * stride_elems * elem_b,
                                           src.data() + off + (size_t)seg1 * stride_elems * elem_b,
                                           (size_t)seg2 * stride_elems * elem_b, cudaMemcpyHostToDevice, runner_->st));
                }
                off += (size_t)n_pos * stride_elems * elem_b;
            };
            if (kv.kv_fmt == 0) {
                copy_h2d(kv.k_f16, sizeof(__half), strata::ink::kInkKVDim, ck.swa_k, ok);
                copy_h2d(kv.v_f16, sizeof(__half), strata::ink::kInkKVDim, ck.swa_v, ov);
            } else {
                const size_t v_stride = (kv.kv_fmt == 3) ? (strata::ink::kInkKVDim / 2) : strata::ink::kInkKVDim;
                copy_h2d(kv.k_f8, 1, strata::ink::kInkKVDim, ck.swa_k, ok);
                copy_h2d(kv.v_f8, 1, v_stride, ck.swa_v, ov);
                copy_h2d(kv.k_sc, sizeof(float), strata::ink::kInkKVHeads, ck.swa_ksc, oks);
                copy_h2d(kv.v_sc, sizeof(float), strata::ink::kInkKVHeads, ck.swa_vsc, ovs);
            }
        }
        // 3. Restore DSpark SWA-1025 context KV + f_rnn row for slot 0
        if (ink_trace::dpsser() && dps2_n_ == 0 && !msf_active_ && ck.has_dspark) dpsser_bind(slot);   // ink/dpsser: the restore goes into the live context (ink/dpsser2: v1 only; ink/msf v8 (d): not under MSF)
        if (df2_ && msf_active_ && slot >= 0 && slot < max_slots_) { df2_->bind_ring(slot); df2_->ckpt_restore(ck.df2, seq_len); }   // ink/msf v8 (d): the ring of this slot
        else if (df2_ && slot == dps_bound_) df2_->ckpt_restore(ck.df2, seq_len);   // ink/df2: the ring of the checkpoint under a new epoch (no ring in it: reset)
        if (slot == dps_bound_ && ck.has_dspark && dspark_ && dspark_->ready) {   // ink/dpsser: the bound slot (0 when off)
            size_t dk_o = 0, dv_o = 0;
            for (int il = 0; il < 3; ++il) {
                if (model_.man.c.dspark_is_swa[il] == 0) continue;
                const int cap = dspark_->ctx_cap[il];
                const int s0 = std::max(0, seq_len - model_.man.c.dspark_swa_win);
                const int np = seq_len - s0;
                const int p0 = s0 % cap;
                const int seg1 = std::min(np, cap - p0);
                const int seg2 = np - seg1;
                auto copy_ds_h2d = [&](__half* dst, const OnePinnedVec<uint8_t>& src, size_t& off) {
                    const size_t row_b = (size_t)strata::ink::kInkKVDim * sizeof(__half);
                    uint8_t* bp = reinterpret_cast<uint8_t*>(dst);
                    INK_CK(cudaMemcpyAsync(bp + (size_t)p0 * row_b, src.data() + off, (size_t)seg1 * row_b, cudaMemcpyHostToDevice, runner_->st));
                    if (seg2 > 0) {
                        INK_CK(cudaMemcpyAsync(bp, src.data() + off + (size_t)seg1 * row_b, (size_t)seg2 * row_b, cudaMemcpyHostToDevice, runner_->st));
                    }
                    off += (size_t)np * row_b;
                };
                copy_ds_h2d(dspark_->d_ctx_k[il], ck.dspark_k, dk_o);
                copy_ds_h2d(dspark_->d_ctx_v[il], ck.dspark_v, dv_o);
            }
            const int fr_slot = (seq_len - 1) % dspark_->frnn_cap;
            INK_CK(cudaMemcpyAsync(dspark_->d_f_rnn + (size_t)fr_slot * strata::ink::kInkHidden, ck.dspark_frnn.data(),
                                   (size_t)strata::ink::kInkHidden * sizeof(float), cudaMemcpyHostToDevice, runner_->st));
            dspark_slot_ = dps_bound_;   // ink/dpsser: the bound slot (0 when off)
        }
        INK_CK(cudaStreamSynchronize(runner_->st));
        if (ink_trace::on()) {   // ink/trace T7
            const size_t b = ck.sconv.size() * sizeof(float) + ck.swa_k.size() + ck.swa_v.size() + ck.swa_ksc.size() + ck.swa_vsc.size() +
                             ck.dspark_k.size() + ck.dspark_v.size() + ck.dspark_frnn.size() * sizeof(float);
            ink_trace::t7("ckpt_restore", slot, "-", 0, 0, 0, seq_len, ink_trace::now_ms() - ink_t7_t0, (long long)b);
        }
        return true;
    }

    // ==== one/conv (UB-T3, B3b2): park_slot / unpark_slot / serialize. The state is the prompt-end checkpoint of the slot (prompt_ckpts_, taken by
    // save_prompt_checkpoint) plus the global K/V rows [0, seq_len) of each global visit (card rows below dev_cap, mapped host rows above: the address rule of
    // ink_kv_load4 and dps2_copy). The host image and its bytes are in ../ink_parked_image.h (no CUDA call there). Park only runs when the serve loop asks for it
    // (the --slot-cache-mib flag or the conversation cache switch): with both unset no function below is called (calls = 0) and the parent lines run.
    // One slot map only: the msf2 / dpsser2 session maps, the layer split and --parallel > 8 answer "cannot".
    bool park_ok_() const {
        return initialized_ && runner_ && !model_.ls_active && msf2_park_n_ == 0 && dps2_n_ == 0 && d_sconv_snap_ && max_slots_ <= 8
            && !e2_ && !model_.e2_loaded && !model_.e2_want;   // the elastic tiers change kv_fmt and the card rows per visit (ink_one_conv.h: cannot export)
    }
    bool park_dspark_usable_() const { return dspark_ && dspark_->ready && !dspark_->nods; }
    ParkLayout park_layout_() const {
        ParkLayout l;
        l.visits = strata::ink::kInkVisits;
        l.kv_dim = strata::ink::kInkKVDim;
        l.kv_heads = strata::ink::kInkKVHeads;
        l.sconv_ch = strata::ink::kInkSconvCh;
        l.hidden = strata::ink::kInkHidden;
        l.swa_win = strata::ink::kInkSwaWin;
        l.dspark_swa_win = model_.man.c.dspark_swa_win;
        for (int il = 0; il < 3; ++il) l.dspark_is_swa[il] = model_.man.c.dspark_is_swa[il] != 0;
        for (int v = 0; v < strata::ink::kInkVisits; ++v) {
            const auto& d = runner_->kv_desc[v];
            l.is_swa.push_back(d.is_swa ? 1 : 0);
            l.kv_fmt.push_back(d.kv_fmt);
            l.cap_pos.push_back(d.cap_pos);
        }
        return l;
    }
    // dir 0: card -> g (g sized by the caller: seq_len rows of each array). dir 1: g -> card. false: a host row array is missing for rows above dev_cap.
    bool park_glob_copy_(int dir, int slot, int seq_len, std::vector<std::vector<uint8_t>>& g) {
        cudaStream_t st = runner_->st;
        // Pass 1: check every size and every pointer. No copy is queued before this pass ends, so a false return leaves no copy in flight.
        size_t gi = 0;
        for (int v = 0; v < strata::ink::kInkVisits; ++v) {
            const auto& kd = runner_->kv_desc[v];
            if (kd.is_swa) continue;
            uint8_t* c[4]; uint8_t* h[4]; size_t rb[4];
            const int na = dps2_arrays(kd, c, h, rb);
            const int rows = dps2_rows(kd, seq_len);
            if (rows != seq_len) return false;
            const int card_rows = (kd.host_cap == 0) ? rows : std::min(rows, kd.dev_cap);
            for (int a = 0; a < na; ++a, ++gi) {
                if (gi >= g.size() || g[gi].size() != (size_t)rows * rb[a]) return false;
                if (card_rows > 0 && !c[a]) return false;
                if (rows > card_rows && !h[a]) return false;
            }
        }
        if (gi != g.size()) return false;
        // Pass 2: queue the copies (a CUDA error exits the process in INK_CK).
        gi = 0;
        for (int v = 0; v < strata::ink::kInkVisits; ++v) {
            const auto& kd = runner_->kv_desc[v];
            if (kd.is_swa) continue;
            uint8_t* c[4]; uint8_t* h[4]; size_t rb[4];
            const int na = dps2_arrays(kd, c, h, rb);
            const int rows = dps2_rows(kd, seq_len);
            const int card_rows = (kd.host_cap == 0) ? rows : std::min(rows, kd.dev_cap);
            for (int a = 0; a < na; ++a, ++gi) {
                uint8_t* q = g[gi].data();
                if (card_rows > 0) {
                    uint8_t* dv = c[a] + (size_t)slot * (size_t)kd.dev_cap * rb[a];
                    if (dir == 0) INK_CK(cudaMemcpyAsync(q, dv, (size_t)card_rows * rb[a], cudaMemcpyDefault, st));
                    else          INK_CK(cudaMemcpyAsync(dv, q, (size_t)card_rows * rb[a], cudaMemcpyDefault, st));
                }
                if (rows > card_rows) {
                    uint8_t* hv = h[a] + (size_t)slot * (size_t)kd.host_cap * rb[a];
                    uint8_t* qh = q + (size_t)card_rows * rb[a];
                    if (dir == 0) INK_CK(cudaMemcpyAsync(qh, hv, (size_t)(rows - card_rows) * rb[a], cudaMemcpyDefault, st));
                    else          INK_CK(cudaMemcpyAsync(hv, qh, (size_t)(rows - card_rows) * rb[a], cudaMemcpyDefault, st));
                }
            }
        }
        INK_CK(cudaStreamSynchronize(st));
        return true;
    }
    bool pfx_ram_ok_() const {
        return ink_trace::pfx() && initialized_ && runner_ && !model_.ls_active && d_sconv_snap_ &&
            (max_slots_ == 1 || (ink_trace::msf2() && msf_active_));
    }
    bool can_park() const override { return park_ok_() || pfx_ram_ok_(); }
    std::string conversation_identity() const override {
        if (!park_ok_()) return std::string();
        return parked_identity(park_layout_(), (int)kv_dtype_, park_dspark_usable_(), df2_ && df2_->ready);
    }
    std::unique_ptr<ParkedState> parked_from_bytes(const uint8_t* p, size_t n) override { return parked_image_from_bytes(p, n); }
    std::unique_ptr<ParkedState> park_slot(int slot, int seq_len) override {
        if (park_ok_() && slot >= 0 && slot < max_slots_ && seq_len > 0 && slot < (int)prompt_ckpts_.size() &&
            prompt_ckpts_[slot].valid && prompt_ckpts_[slot].seq_len == seq_len) {
            const auto& ck = prompt_ckpts_[slot];
            auto ps = std::make_unique<ImageParked>();
            auto& im = ps->im;
            im.seq_len = seq_len; im.swa_start = ck.swa_start; im.swa_len = ck.swa_len; im.has_dspark = ck.has_dspark;
            im.sconv.assign(ck.sconv.begin(), ck.sconv.end());
            im.swa_k.assign(ck.swa_k.begin(), ck.swa_k.end()); im.swa_v.assign(ck.swa_v.begin(), ck.swa_v.end());
            im.swa_ksc.assign(ck.swa_ksc.begin(), ck.swa_ksc.end()); im.swa_vsc.assign(ck.swa_vsc.begin(), ck.swa_vsc.end());
            im.dspark_k.assign(ck.dspark_k.begin(), ck.dspark_k.end()); im.dspark_v.assign(ck.dspark_v.begin(), ck.dspark_v.end());
            im.dspark_frnn.assign(ck.dspark_frnn.begin(), ck.dspark_frnn.end());
            im.df2 = ck.df2;
            for (int v = 0; v < strata::ink::kInkVisits; ++v) {
                const auto& kd = runner_->kv_desc[v];
                if (kd.is_swa) continue;
                if (seq_len > kd.cap_pos) return nullptr;
                uint8_t* c[4]; uint8_t* h[4]; size_t rb[4];
                const int na = dps2_arrays(kd, c, h, rb);
                for (int a = 0; a < na; ++a) im.glob.emplace_back((size_t)seq_len * rb[a]);
            }
            if (!park_glob_copy_(0, slot, seq_len, im.glob)) return nullptr;
            // The same size rules that unpark applies: an image that fails here would fail there.
            if (!parked_image_check(im, park_layout_(), seq_len, park_dspark_usable_() || !im.has_dspark).empty()) return nullptr;
            if (ink_trace::on()) ink_trace::t7("park", slot, "-", 0, 0, 0, seq_len, 0.0, (long long)im.bytes());
            return ps;
        }
        return park_rung_(slot, seq_len);
    }
    bool can_unpark_slot(int slot, int seq_len, const ParkedState& st) const override {
        if (dynamic_cast<const RungParked*>(&st) != nullptr) return can_unpark_rung_(slot, seq_len, st);
        return true;
    }
    bool unpark_slot(int slot, int seq_len, ParkedState& st) override {
        if (unpark_rung_(slot, seq_len, st)) return true;
        auto* ip = dynamic_cast<ImageParked*>(&st);
        if (!ip || !park_ok_() || slot < 0 || slot >= max_slots_ || seq_len <= 0 || slot >= (int)prompt_ckpts_.size()) return false;
        auto& im = ip->im;
        if (e2_ && seq_len > 0) e2_->reserve_before_restore(one_admit::work_tracker().count(), seq_len);   // FIX-INK-RES-ORDER: reserve before card KV growth/restore
        if (!runner_->ensure_global_kv_cap(seq_len)) return false;   // may grow the card rows; nothing of the slot is written yet
        if (!parked_image_check(im, park_layout_(), seq_len, park_dspark_usable_()).empty()) return false;
        if (!park_glob_copy_(1, slot, seq_len, im.glob)) return false;
        auto& ck = prompt_ckpts_[slot];
        ck.valid = false;
        ck.seq_len = seq_len; ck.swa_start = im.swa_start; ck.swa_len = im.swa_len; ck.has_dspark = im.has_dspark;
        ck.sconv.assign(im.sconv.begin(), im.sconv.end());
        ck.swa_k.assign(im.swa_k.begin(), im.swa_k.end()); ck.swa_v.assign(im.swa_v.begin(), im.swa_v.end());
        ck.swa_ksc.assign(im.swa_ksc.begin(), im.swa_ksc.end()); ck.swa_vsc.assign(im.swa_vsc.begin(), im.swa_vsc.end());
        ck.dspark_k.assign(im.dspark_k.begin(), im.dspark_k.end()); ck.dspark_v.assign(im.dspark_v.begin(), im.dspark_v.end());
        ck.dspark_frnn.assign(im.dspark_frnn.begin(), im.dspark_frnn.end());
        ck.df2 = im.df2;
        ck.valid = true;
        if (slot == dps_bound_ && !im.has_dspark) { dspark_slot_ = -1; tree_snap_ready_ = false; }   // the drafter context on the card belongs to another conversation
        return restore_prompt_checkpoint(slot, seq_len);
    }

    void snapshot_slot(int slot) override {
        if (msf2_park_n_ > 0 && !msf2_map(slot)) return;   // ink/msf2
        if (dps2_n_ > 0 && !dps2_map(slot)) return;   // ink/dpsser2
        if (!initialized_ || slot < 0 || slot >= max_slots_ || model_.ls_active || !d_sconv_snap_) return;
        strata::ink::k_ink_sconv_slot_copy<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
            runner_->d_sconv_pool_arr, d_sconv_snap_, slot, runner_->max_slots, true);
        snap_active_[slot] = true;
        snap_M_[slot] = 0;
        if (slot == dps_bound_) tree_snap_ready_ = false;   // ink/dpsser: the bound slot (0 when off)
    }

    void rollback_slot(int slot, int keep_len) override {
        if (msf2_park_n_ > 0) { if (slot < 0 || slot >= msf2_park_n_ || msf2_card_of_[(size_t)slot] < 0) return; slot = msf2_card_of_[(size_t)slot]; }   // ink/msf2
        if (dps2_n_ > 0 && !dps2_map(slot)) return;   // ink/dpsser2
        if (!initialized_ || slot < 0 || slot >= max_slots_ || model_.ls_active || !d_sconv_snap_) return;
        if (snap_active_[slot]) {
            const int n_keep = std::max(0, std::min(snap_M_[slot], keep_len - snap_p0_[slot]));
            strata::ink::k_ink_sconv_slot_copy<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
                runner_->d_sconv_pool_arr, d_sconv_snap_, slot, runner_->max_slots, false);
            if (n_keep > 0) {
                int32_t path[16];
                for (int i = 0; i < n_keep; ++i) path[i] = i;
                INK_CK(cudaMemcpyAsync(runner_->d_acc_path, path, (size_t)n_keep * 4, cudaMemcpyHostToDevice, runner_->st));
                strata::ink::k_ink_commit_sconv_all48<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
                    runner_->d_sconv_pool_arr, runner_->d_stage_sconv, runner_->d_acc_path, n_keep, slot, runner_->max_slots, runner_->tree_cap);
            }
            snap_active_[slot] = false;
            return;
        }
        if (slot != 0 && slot == lkp_snap_slot_) {   // ink/lkp: a lookup chain step on a slot other than 0 (path 0..n-1)
            const int n_keep = std::max(0, std::min(lkp_snap_M_, keep_len - lkp_snap_p0_));
            strata::ink::k_ink_sconv_slot_copy<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
                runner_->d_sconv_pool_arr, d_sconv_snap_, slot, runner_->max_slots, false);
            if (n_keep > 0) {
                int32_t lp[strata::ink::kInkMaxTree];
                const bool msf2_use_tree = ink_trace::msf2() && msf_active_;   // ink/msf2: use actual accepted tree path, not linear 0..n-1
                for (int i = 0; i < n_keep; ++i) lp[i] = msf2_use_tree ? tree_snap_path_[i] : i;
                INK_CK(cudaMemcpyAsync(runner_->d_acc_path, lp, (size_t)n_keep * 4, cudaMemcpyHostToDevice, runner_->st));
                strata::ink::k_ink_commit_sconv_all48<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
                    runner_->d_sconv_pool_arr, runner_->d_stage_sconv, runner_->d_acc_path, n_keep, slot, runner_->max_slots, runner_->tree_cap);
            }
            lkp_snap_slot_ = -1;
            return;
        }
        if (msf_active_ && slot >= 0 && slot < (int)msf_snap_ready_.size() && msf_snap_ready_[(size_t)slot]) {   // ink/msf: mid-forest early stop rewind
            const int n_keep = std::max(0, std::min(msf_snap_M_[(size_t)slot], keep_len - msf_snap_p0_[(size_t)slot]));
            if (ink_trace::msf_fault() != 5) {   // fault 5 skips per-slot ShortConv restore
                strata::ink::k_ink_sconv_slot_copy<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
                    runner_->d_sconv_pool_arr, d_sconv_snap_msf_[(size_t)slot], slot, runner_->max_slots, false);
                if (n_keep > 0) {
                    INK_CK(cudaMemcpyAsync(runner_->d_acc_path, msf_snap_path_[(size_t)slot].data(), (size_t)n_keep * 4, cudaMemcpyHostToDevice, runner_->st));
                    strata::ink::k_ink_commit_sconv_all48<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
                        runner_->d_sconv_pool_arr, runner_->d_stage_sconv, runner_->d_acc_path, n_keep, slot, runner_->max_slots, runner_->tree_cap);
                }
            }
            if (df2_) { if (ink_trace::msf2()) df2_->rewind_slot(slot, keep_len); else df2_->reset_slot(slot); }   // ink/msf2: preserve prior 2048-tok DF2 window
            msf_snap_ready_[(size_t)slot] = false;
            return;
        }
        if (slot == dps_bound_ && tree_snap_ready_) {   // ink/dpsser: the bound slot (0 when off)
            // Exact multi-branch tree rewind on early EOS / stop_tok / anti-loop!
            const int n_keep = std::max(0, std::min(tree_snap_M_, keep_len - tree_snap_p0_));
            strata::ink::k_ink_sconv_slot_copy<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
                runner_->d_sconv_pool_arr, d_sconv_snap_, dps_bound_, runner_->max_slots, false);   // ink/dpsser
            if (n_keep > 0) {
                INK_CK(cudaMemcpyAsync(runner_->d_acc_path, tree_snap_path_, (size_t)n_keep * 4, cudaMemcpyHostToDevice, runner_->st));
                strata::ink::k_ink_commit_sconv_all48<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
                    runner_->d_sconv_pool_arr, runner_->d_stage_sconv, runner_->d_acc_path, n_keep, dps_bound_, runner_->max_slots, runner_->tree_cap);   // ink/dpsser
            }
            tree_snap_ready_ = false;
        }
    }

    // U6 (INK-TOKEN): a cold expert read that failed (the exact lane, the window DMA, the CPU group) is a fault of the step, not a silent zero. The core counts the faults (the card writes the count of
    // the exact stage into mapped host memory; the host side counts with one_pxc::fault_note). A step that raised the count ends with false and an error: the request fails, no token is made from it.
    unsigned long long one_fault_seen_ = 0;
    bool one_fault_check(std::string& err) {
        const unsigned long long n = ::one_pxc::host_faults().load() + static_cast<unsigned long long>(::one_pxc_exact_g().exact_faults());
        if (n == one_fault_seen_) return true;
        one_fault_seen_ = n;
        err = "a cold expert read failed (one_pxc fault count " + std::to_string(n) + "): the step result is not valid";
        return false;
    }

    bool forward_batch(
        const StepBatch& batch,
        float* logits_out,
        TapCapture* taps_out,
        std::string& err) override {
        if (!initialized_) {
            err = "CUDA backend not initialized";
            return false;
        }
        const int N = batch.n_tokens;
        if (N <= 0) return true;
        if (msf2_park_n_ > 0 && !dps2_inner_) {   // ink/msf2: map logical session onto resident card slot (LRU swap if parked)
            int s = batch.slot_ids[0];
            for (int i = 1; i < N; ++i) if (batch.slot_ids[i] != s) { err = "MSF2 park: multi-session forward_batch"; return false; }
            if (!msf2_map(s)) { err = "MSF2 park: bind failed for slot " + std::to_string(batch.slot_ids[0]); return false; }
            for (int i = 0; i < N; ++i) msf2_hi_[(size_t)s] = std::max(msf2_hi_[(size_t)s], batch.pos[i] + 1);
            dps2_batch_ = batch;
            std::fill(dps2_batch_.slot_ids.begin(), dps2_batch_.slot_ids.end(), s);
            dps2_inner_ = true;
            const bool ok = forward_batch(dps2_batch_, logits_out, taps_out, err);
            dps2_inner_ = false;
            return ok;
        }
        if (dps2_n_ > 0 && !dps2_inner_) {   // ink/dpsser2: one session a step (the serial rule); its rows go to card slot 0
            int s = batch.slot_ids[0];
            for (int i = 1; i < N; ++i) if (batch.slot_ids[i] != s) { err = "DPS-SER v2: a step with two sessions"; return false; }
            if (!dps2_map(s)) { err = "DPS-SER v2: no slice change for slot " + std::to_string(batch.slot_ids[0]); return false; }
            for (int i = 0; i < N; ++i) dps2_hi_ = std::max(dps2_hi_, batch.pos[i] + 1);
            dps2_batch_ = batch;
            std::fill(dps2_batch_.slot_ids.begin(), dps2_batch_.slot_ids.end(), 0);
            dps2_inner_ = true;
            const bool ok = forward_batch(dps2_batch_, logits_out, taps_out, err);
            dps2_inner_ = false;
            return ok;
        }
        const double ink_t3_t0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/trace T3: the step starts
        const bool h1_now = h1_on_; h1_on_ = false;   // ink/h1: one forward_batch a h1_set (the block-8 verify call gets the parent path)
        double ink_t3_lg = 0.0;   // ms inside emit_selected_logits (its sync waits for the step's kernels)
        // Defensive KV position bounds check + elastic global KV growth (fixes #6590B CUDA error 700 & CA1JEeAx!)
        int max_pos_req = 0;
        for (int i = 0; i < N; ++i) {
            if (batch.pos[i] < 0 || batch.pos[i] >= eff_max_ctx_) {
                err = "CUDA KV position " + std::to_string(batch.pos[i]) + " out of bounds [0, " + std::to_string(eff_max_ctx_) + ")";
                return false;
            }
            if (batch.pos[i] > max_pos_req) max_pos_req = batch.pos[i];
            const int cs = batch.slot_ids[i];
            if (cs >= 0 && cs < (int)card_pos_.size()) card_pos_[(size_t)cs] = std::max(card_pos_[(size_t)cs], batch.pos[i] + 1);
        }
        if (e2_ && ink_trace::tm1()) for (int i = 0; i < N; ++i) e2_->tm1_note(batch.slot_ids[i], batch.pos[i]);   // one/portms-tm1 T2
        if (e2_) e2_->on_step(max_pos_req, N);   // ink/e2: the plan before the KV check
        if (ink_trace::kvseen()) ink_trace::kvseen_step(*runner_, max_pos_req, N, "step");   // ink/kvoc kvseen
        if (!runner_->ensure_global_kv_cap(max_pos_req + 1)) {
            err = "VRAM exhausted growing elastic global KV cache to " + std::to_string(max_pos_req + 1) + " tokens";
            if (runner_->kv_vmm) {   // one/b1e (d5026839f message): the K/V of the elastic pool had room when the context was planned and has less now: say so, and what to do
                size_t vf_now = 0, vt_now = 0;
                (void)strata::ink::ink_cuda_mem_info(&vf_now, &vt_now, gpu_id_);
                err += " (" + std::to_string(vf_now >> 20) + " MiB free now, " + std::to_string(runner_->kv_alloc_ctx) + " tokens are on the card; another program may have taken video memory; --kv-offload auto keeps the rest of the context in host RAM, a smaller --max-context plans less)";
            }
            return false;
        }
        if (batch.capture_taps && dspark_ && dspark_->ready) {
            if (!dspark_->ensure_ctx_cap(max_pos_req + 1) && !ink_trace::dsr() && !dspark_->suspended) {   // ink/dsr: a cap keeps ready; ink/dsg: suspended = not off
                dspark_->ready = false;
            }
        }
        tree_snap_ready_ = false;
        lkp_snap_slot_ = -1;   // ink/lkp
        const int V = model_.man.c.vocab_unpadded;

        // Pre-compute packed output row index for every token with want_logits[i] != 0
        std::vector<int> out_row(N, -1);
        int total_want = 0;
        for (int i = 0; i < N; ++i) {
            if (batch.want_logits[i]) out_row[i] = total_want++;
        }

        if (taps_out) {
            for (int t = 0; t < (int)(sizeof(taps_out->taps) / sizeof(taps_out->taps[0])); ++t)   // ink/taps
                taps_out->taps[t].assign((size_t)N * strata::ink::kInkHidden, 0.0f);
        }

        // Helper: extract wanted logits rows from runner_->d_h_norm[0..M-1] into logits_out
        auto emit_selected_logits = [&](const std::vector<int>& local_idx, const std::vector<int>& dst_rows) {
            const int nw = (int)local_idx.size();
            if (nw == 0 || !logits_out) return;
            const double ink_lg_t0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/trace T3
            const float* h_src = runner_->d_h_norm;
            if (nw == 1) {
                h_src = runner_->d_h_norm + (size_t)local_idx[0] * strata::ink::kInkHidden;
            } else {
                bool contiguous_0 = true;
                for (int k = 0; k < nw; ++k) if (local_idx[k] != k) { contiguous_0 = false; break; }
                if (!contiguous_0) {
                    INK_CK(cudaMemcpyAsync(d_sel_idx_, local_idx.data(), (size_t)nw * 4, cudaMemcpyHostToDevice, runner_->st));
                    strata::ink::k_ink_gather_rows<<<nw, 256, 0, runner_->st>>>(runner_->d_h_norm, d_sel_idx_, d_h_sel_, nw);
                    h_src = d_h_sel_;
                }
            }
            runner_->head_logits_from(h_src, nw);
            if (h1_now) {   // ink/h1 (class A): the same logits; the first-max argmax and the finite flag on the card, 8 B a row
                if (h1_cap_ < nw) {
                    if (d_h1_) cudaFree(d_h1_);
                    if (h_h1_) cudaFreeHost(h_h1_);
                    d_h1_ = nullptr; h_h1_ = nullptr; h1_cap_ = 0;
                    if (cudaMalloc(&d_h1_, (size_t)nw * 8) == cudaSuccess && cudaMallocHost(&h_h1_, (size_t)nw * 8) == cudaSuccess) h1_cap_ = nw;
                    else (void)cudaGetLastError();
                }
                if (h1_cap_ >= nw) {
                    strata::ink::k_ink_h1_argmax_fin<<<nw, 1024, 0, runner_->st>>>(runner_->d_logits, V, d_h1_);
                    INK_CK(cudaMemcpyAsync(h_h1_, d_h1_, (size_t)nw * 8, cudaMemcpyDeviceToHost, runner_->st));
                    INK_CK(cudaStreamSynchronize(runner_->st));
                    if (h1_have_.size() != (size_t)total_want) {   // sized at the first head call of the step (h1_set cleared it); kept for later calls
                        h1_tok_.assign((size_t)total_want, -1); h1_fin_.assign((size_t)total_want, 1); h1_have_.assign((size_t)total_want, 0);
                    }
                    for (int k = 0; k < nw; ++k) {
                        h1_tok_[(size_t)dst_rows[k]] = h_h1_[2 * k]; h1_fin_[(size_t)dst_rows[k]] = (uint8_t)h_h1_[2 * k + 1]; h1_have_[(size_t)dst_rows[k]] = 1;
                    }
                    ink_trace::h1_ran(nw);
                    if (ink_trace::on()) ink_t3_lg += ink_trace::now_ms() - ink_lg_t0;   // ink/trace T3
                    return;
                }
            }
            // Use pinned host staging buffer for full PCIe 5.0 DMA bandwidth (~50 GB/s vs ~12 GB/s pageable)!
            ensure_pinned_logits(nw, V);
            INK_CK(cudaMemcpyAsync(h_logits_pin_, runner_->d_logits,
                                   (size_t)nw * V * sizeof(float), cudaMemcpyDeviceToHost, runner_->st));
            INK_CK(cudaStreamSynchronize(runner_->st));
            bool contiguous_dst = true;
            for (int k = 1; k < nw; ++k) if (dst_rows[k] != dst_rows[k - 1] + 1) { contiguous_dst = false; break; }
            if (contiguous_dst) {
                std::memcpy(logits_out + (size_t)dst_rows[0] * V, h_logits_pin_, (size_t)nw * V * sizeof(float));
            } else {
                for (int k = 0; k < nw; ++k) {
                    std::memcpy(logits_out + (size_t)dst_rows[k] * V,
                                h_logits_pin_ + (size_t)k * V, (size_t)V * sizeof(float));
                }
            }
            if (ink_trace::on()) ink_t3_lg += ink_trace::now_ms() - ink_lg_t0;   // ink/trace T3
        };

        auto copy_host_taps = [&](const std::vector<int>& orig_indices) {
            if (!taps_out) return;
            const int M = (int)orig_indices.size();
            const int ink_tcap = (int)(sizeof(taps_out->taps) / sizeof(taps_out->taps[0]));   // ink/taps
            for (int t = 0; t < runner_->n_taps && t < ink_tcap; ++t) {
                std::vector<float> tmp((size_t)M * strata::ink::kInkHidden);
                INK_CK(cudaMemcpyAsync(tmp.data(), runner_->d_taps[t], tmp.size() * 4, cudaMemcpyDeviceToHost, runner_->st));
                INK_CK(cudaStreamSynchronize(runner_->st));
                for (int k = 0; k < M; ++k) {
                    std::memcpy(taps_out->taps[t].data() + (size_t)orig_indices[k] * strata::ink::kInkHidden,
                                tmp.data() + (size_t)k * strata::ink::kInkHidden,
                                strata::ink::kInkHidden * sizeof(float));
                }
            }
        };

        // Helper: run a contiguous single-slot sequence (chunked to runner_->max_batch if needed!)
        auto run_single_slot_seq = [&](int slot, const std::vector<int>& idxs) {
            const int total_m = (int)idxs.size();
            int off = 0;
            while (off < total_m) {
                if (ink_trace::pf_macro() && !snap_active_[slot] && !(ink_trace::pf_macro_v2() && msf_active_)) {   // ink/pfm (INK_PF_MACRO=1): visit-major window
                    bool pfm_img = false;
                    for (int k = off; k < total_m && batch.img_embeds; ++k) {
                        const int oi = idxs[k];
                        if (oi < (int)batch.img_embed_idx.size() && batch.img_embed_idx[oi] >= 0) { pfm_img = true; break; }
                    }
                    const int pfm_n = pfm_img ? 0 : runner_->pfm_plan(total_m - off);
                    if (pfm_n > 0) {
                        const int pfm_w_off = off;
                        const int pfm_p0 = batch.pos[idxs[off]];
                        std::vector<int32_t> pfm_toks(pfm_n);
                        for (int k = 0; k < pfm_n; ++k) pfm_toks[k] = batch.token_ids[idxs[off + k]];
                        const bool pfm_taps = (taps_out != nullptr) || (batch.capture_taps && dspark_ && dspark_->ready && (slot == dps_bound_ || (ink_trace::pf_macro_v2() && msf_active_)));
                        runner_->has_img_step = false;
                        auto pfm_post = [&](int pfm_off, int pfm_mc) {   // ink/pfm: the parent per-chunk body (the same text) for one micro chunk
                            const int off = pfm_w_off + pfm_off;
                            const int M = pfm_mc;
                            const int p0 = pfm_p0 + pfm_off;
                            std::vector<int32_t> toks(pfm_toks.begin() + pfm_off, pfm_toks.begin() + pfm_off + pfm_mc);
                runner_->has_img_step = false;

                std::vector<int32_t> tapx_nx;   // ink/tapx: a read chunk or a plain word: the input tokens and the next input token
                if (ink_trace::tapx_on() && dspark_) { tapx_nx.assign(toks.begin() + 1, toks.end()); tapx_nx.push_back(-1);
                    dspark_->tapx_tok = toks.data(); dspark_->tapx_next = tapx_nx.data(); dspark_->tapx_decode = false; }
                if (ink_trace::dsr() && batch.capture_taps && dspark_ && dspark_->ready && slot == dps_bound_) {   // ink/dsr: clip to the cap (ink/dpsser: the bound slot)
                    int mc = std::min(M, dspark_->max_ctx - p0);
                    if (mc > 0 && !dspark_->ensure_ctx_cap(p0 + mc)) mc = std::min(mc, dspark_->dsr_glob_cap() - p0);
                    if (mc > 0) { dspark_->ingest_taps(p0, mc); dspark_slot_ = dps_bound_; }
                } else if (batch.capture_taps && dspark_ && dspark_->ready && slot == dps_bound_ && p0 + M <= dspark_->max_ctx) {   // ink/dpsser
                    dspark_->ingest_taps(p0, M);
                    dspark_slot_ = dps_bound_;   // ink/dpsser: the bound slot (0 when off)
                }
                if (df2_ && batch.capture_taps && dspark_ && dspark_->ready && (slot == dps_bound_ || msf_active_)) {   // ink/df2 + ink/msf
                    if (msf_active_) df2_->bind_ring(slot);
                    df2_->sl_add_tokens(toks.data(), M);   // ink/df2sl: add prompt tokens to dynamic shortlist
                    if (!snap_active_[slot] && one_dr_.active()) one_dr_.lkt_seed(slot, toks.data(), static_cast<size_t>(M));   // U-DR-BIND: WP9C lkt_seed
                    if (one_dr_.active()) one_dr_.on_observe(slot, runner_->ink_tap_ptrs(false), p0, M); else df2_->ingest_taps_from(runner_->ink_tap_ptrs(false), p0, M);   // one/core3: port observe (read)
                }
                if (ink_trace::tapx_on() && dspark_) { dspark_->tapx_tok = nullptr; dspark_->tapx_next = nullptr; }   // ink/tapx
                if (taps_out) {
                    std::vector<int> slice(idxs.begin() + off, idxs.begin() + off + M);
                    copy_host_taps(slice);
                }

                std::vector<int> loc_idx, dst_rows;
                for (int k = 0; k < M; ++k) {
                    const int oi = idxs[off + k];
                    if (out_row[oi] >= 0) { loc_idx.push_back(k); dst_rows.push_back(out_row[oi]); }
                }
                emit_selected_logits(loc_idx, dst_rows);
                        };
                        if (runner_->forward_seq_pfm(pfm_toks.data(), pfm_p0, pfm_n, slot, pfm_taps, pfm_post)) { off += pfm_n; continue; }
                    }
                }
                const int M = std::min(total_m - off, runner_->max_batch);
                const int p0 = batch.pos[idxs[off]];
                std::vector<int32_t> toks(M);
                std::vector<uint8_t> is_img(M, 0);
                bool any_img = false;
                for (int k = 0; k < M; ++k) {
                    const int oi = idxs[off + k];
                    toks[k] = batch.token_ids[oi];
                    if (batch.img_embeds && oi < (int)batch.img_embed_idx.size() && batch.img_embed_idx[oi] >= 0) {
                        is_img[k] = 1;
                        any_img = true;
                    }
                }
                if (any_img) {
                    std::vector<float> img_flat((size_t)M * strata::ink::kInkHidden, 0.0f);
                    for (int k = 0; k < M; ++k) {
                        if (is_img[k]) {
                            const int img_r = batch.img_embed_idx[idxs[off + k]];
                            std::memcpy(img_flat.data() + (size_t)k * strata::ink::kInkHidden,
                                        batch.img_embeds + (size_t)img_r * strata::ink::kInkHidden,
                                        strata::ink::kInkHidden * sizeof(float));
                        }
                    }
                    INK_CK(cudaMemcpyAsync(runner_->d_is_img, is_img.data(), M, cudaMemcpyHostToDevice, runner_->st));
                    if (ink_trace::freemem_on() && runner_->d_img_emb == nullptr) {   // ink/freemem: the image rows at the first image step
                        runner_->d_img_emb = strata::ink::dalloc<float>((size_t)runner_->max_batch * strata::ink::kInkHidden);
                        ink_trace::freemem_rec("LAZY", "\"what\":\"img_emb\"");
                        ink_trace::freemem_return("img_emb");   // one/place: the buffer is kept now
                    }
                    INK_CK(cudaMemcpyAsync(runner_->d_img_emb, img_flat.data(), img_flat.size() * 4, cudaMemcpyHostToDevice, runner_->st));
                    runner_->has_img_step = true;
                } else {
                    runner_->has_img_step = false;
                }

                if (msf_active_ && slot >= 0 && slot < (int)msf_snap_ready_.size()) msf_snap_ready_[(size_t)slot] = false;   // ink/msf: invalidate prior forest snap
                const bool want_taps = (taps_out != nullptr) || (batch.capture_taps && dspark_ && dspark_->ready && (slot == dps_bound_ || msf_active_));   // ink/dpsser + ink/msf

                // If snapshot_slot(slot) is active for DSpark verify (M <= 16, no images):
                // run forward_tree_verify (stages ShortConv + KV) & commit all M tokens so rollback_slot can replay exact n_keep!
                if (snap_active_[slot] && !any_img && M <= 16 && total_m <= 16) {
                    strata::ink::InkTreeSpec tr{};
                    tr.M = M;
                    for (int k = 0; k < M; ++k) {
                        tr.tok[k] = toks[k];
                        tr.parent[k] = (int8_t)(k - 1);
                        tr.depth[k] = (uint8_t)k;
                    }
                    tr.build();
                    runner_->forward_tree_verify(tr, p0, slot, want_taps);
                    int32_t path[16];
                    for (int k = 0; k < M; ++k) path[k] = k;
                    INK_CK(cudaMemcpyAsync(runner_->d_acc_path, path, (size_t)M * 4, cudaMemcpyHostToDevice, runner_->st));
                    strata::ink::k_ink_commit_sconv_all48<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
                        runner_->d_sconv_pool_arr, runner_->d_stage_sconv, runner_->d_acc_path, M, slot, runner_->max_slots, runner_->tree_cap);
                    strata::ink::k_ink_commit_kv_all48<<<dim3(strata::ink::kInkVisits, strata::ink::kInkKVHeads), 128, 0, runner_->st>>>(
                        runner_->d_kv_desc_arr, runner_->d_stage_k, runner_->d_stage_v, runner_->d_acc_path, p0, M, slot, runner_->tree_cap);
                    snap_p0_[slot] = p0;
                    snap_M_[slot] = M;
                } else {
                    runner_->forward_seq(toks.data(), p0, M, slot, want_taps);
                }
                runner_->has_img_step = false;

                std::vector<int32_t> tapx_nx;   // ink/tapx: a read chunk or a plain word: the input tokens and the next input token
                if (ink_trace::tapx_on() && dspark_) { tapx_nx.assign(toks.begin() + 1, toks.end()); tapx_nx.push_back(-1);
                    dspark_->tapx_tok = toks.data(); dspark_->tapx_next = tapx_nx.data(); dspark_->tapx_decode = false; }
                if (ink_trace::dsr() && batch.capture_taps && dspark_ && dspark_->ready && slot == dps_bound_) {   // ink/dsr: clip to the cap (ink/dpsser: the bound slot)
                    int mc = std::min(M, dspark_->max_ctx - p0);
                    if (mc > 0 && !dspark_->ensure_ctx_cap(p0 + mc)) mc = std::min(mc, dspark_->dsr_glob_cap() - p0);
                    if (mc > 0) { dspark_->ingest_taps(p0, mc); dspark_slot_ = dps_bound_; }
                } else if (batch.capture_taps && dspark_ && dspark_->ready && slot == dps_bound_ && p0 + M <= dspark_->max_ctx) {   // ink/dpsser
                    dspark_->ingest_taps(p0, M);
                    dspark_slot_ = dps_bound_;   // ink/dpsser: the bound slot (0 when off)
                }
                if (df2_ && batch.capture_taps && dspark_ && dspark_->ready && (slot == dps_bound_ || msf_active_)) {   // ink/df2 + ink/msf
                    if (msf_active_) df2_->bind_ring(slot);
                    df2_->sl_add_tokens(toks.data(), M);   // ink/df2sl: add prompt tokens to dynamic shortlist
                    if (!snap_active_[slot] && one_dr_.active()) one_dr_.lkt_seed(slot, toks.data(), static_cast<size_t>(M));   // U-DR-BIND: WP9C lkt_seed
                    if (one_dr_.active()) one_dr_.on_observe(slot, runner_->ink_tap_ptrs(false), p0, M); else df2_->ingest_taps_from(runner_->ink_tap_ptrs(false), p0, M);   // one/core3: port observe (read)
                }
                if (ink_trace::tapx_on() && dspark_) { dspark_->tapx_tok = nullptr; dspark_->tapx_next = nullptr; }   // ink/tapx
                if (taps_out) {
                    std::vector<int> slice(idxs.begin() + off, idxs.begin() + off + M);
                    copy_host_taps(slice);
                }

                std::vector<int> loc_idx, dst_rows;
                for (int k = 0; k < M; ++k) {
                    const int oi = idxs[off + k];
                    if (out_row[oi] >= 0) { loc_idx.push_back(k); dst_rows.push_back(out_row[oi]); }
                }
                emit_selected_logits(loc_idx, dst_rows);
                off += M;
            }
        };

        // Partition tokens by slot count:
        // - Distinct 1-token-per-slot items with no images -> ONE batched CUDA-Graph forward_batched(B) call!
        // - Multi-token or image-bearing slot runs -> run_single_slot_seq(slot, idxs)!
        std::unordered_map<int, std::vector<int>> by_slot;
        std::vector<int> slot_order;
        for (int i = 0; i < N; ++i) {
            int s = batch.slot_ids[i];
            if (by_slot.find(s) == by_slot.end()) slot_order.push_back(s);
            by_slot[s].push_back(i);
        }

        // Fast-path A: Single slot (prefill, M=1 decode, or DSpark verify)
        if (slot_order.size() == 1) {
            run_single_slot_seq(slot_order[0], by_slot[slot_order[0]]);
            INK_CK(cudaStreamSynchronize(runner_->st));
            if (ink_trace::on()) {   // ink/trace T3 (+ T8, T4)
                const bool blk = snap_active_[slot_order[0]] && N <= 16;
                ink_t3(batch, total_want, blk ? "blk" : (N == 1 ? "dec" : "read"), blk ? 2 : 0, 1, ink_t3_t0, ink_t3_lg);
            }
            if (!one_fault_check(err)) return false;   // U6: a failed cold read is a fault of the step
            return true;
        }

        // Fast-path B: Separate 1-token-per-slot decode items (coalesced into 1 forward_batched!) and multi-token prefill runs!
        std::vector<int> dec_orig;
        std::vector<int32_t> dec_toks, dec_slots, dec_pos;
        std::vector<int> multi_slots;
        for (int s : slot_order) {
            const auto& idxs = by_slot[s];
            const bool is_img = (batch.img_embeds && idxs[0] < (int)batch.img_embed_idx.size() && batch.img_embed_idx[idxs[0]] >= 0);
            if (idxs.size() == 1 && !is_img && !snap_active_[s]) {
                dec_orig.push_back(idxs[0]);
                dec_toks.push_back(batch.token_ids[idxs[0]]);
                dec_slots.push_back(s);
                dec_pos.push_back(batch.pos[idxs[0]]);
            } else {
                multi_slots.push_back(s);
            }
        }

        if (!dec_orig.empty()) {
            const int B = (int)dec_orig.size();
            const bool want_taps = (taps_out != nullptr);
            runner_->has_img_step = false;
            runner_->forward_batched(dec_toks.data(), dec_slots.data(), dec_pos.data(), B, want_taps);
            if (taps_out) copy_host_taps(dec_orig);
            std::vector<int> loc_idx, dst_rows;
            for (int k = 0; k < B; ++k) {
                const int oi = dec_orig[k];
                if (out_row[oi] >= 0) { loc_idx.push_back(k); dst_rows.push_back(out_row[oi]); }
            }
            emit_selected_logits(loc_idx, dst_rows);
        }

        for (int s : multi_slots) {
            run_single_slot_seq(s, by_slot[s]);
        }

        INK_CK(cudaStreamSynchronize(runner_->st));
        if (ink_trace::on()) ink_t3(batch, total_want, "bat", multi_slots.empty() ? 1 : 0, (int)slot_order.size(), ink_t3_t0, ink_t3_lg);
        if (!one_fault_check(err)) return false;   // U6: a failed cold read is a fault of the step
        return true;
    }

    int dspark_draft(
        int slot,
        int32_t anchor_tok,
        int anchor_pos,
        int max_draft,
        int32_t* out_draft_ids,
        std::string& /*err*/) override {
        if (dps2_n_ > 0) {   // ink/dpsser2
            if (!dps2_map(slot)) return 0;
            dps2_hi_ = std::max(dps2_hi_, std::min(eff_max_ctx_, anchor_pos + 13));
        }
        if (!initialized_ || model_.ls_active || !dspark_ || !dspark_->ready || slot != dps_bound_ || dspark_slot_ != dps_bound_) return 0;
        if (df2_) return 0;   // ink/df2: DSpark holds no context under INK_DF2: the caller's plain word (the block path serves sampling requests)
        if (anchor_pos <= 0 || anchor_pos + 8 >= eff_max_ctx_ || anchor_pos + 8 >= dspark_->max_ctx) return 0;
        if (e2_ && ink_trace::tm1()) e2_->tm1_note(slot, anchor_pos + 7);   // one/portms-tm1 T2
        if (e2_) e2_->on_step(anchor_pos + 7, 8);   // ink/e2: the plan before the KV check
        if (ink_trace::kvseen()) ink_trace::kvseen_step(*runner_, anchor_pos + 7, 8, "draft");   // ink/kvoc kvseen
        if (ink_trace::dsr() && dspark_->dsr_capped && anchor_pos + 8 > dspark_->dsr_glob_cap() && !dspark_->ensure_ctx_cap(anchor_pos + 8)) {
            ++dspark_->dsr_capped_steps;   // ink/dsr: above the cap: the plain word
            return 0;
        }
        if (ink_trace::dsr() && anchor_pos > dspark_->valid_upto) return 0;   // ink/dsr: the drafter context is not valid here
        if (!runner_->ensure_global_kv_cap(anchor_pos + 8) || !dspark_->ensure_ctx_cap(anchor_pos + 8)) return 0;
        if (ink_trace::b1_ctl() && anchor_pos == ink_b1_ctl_plain_pos_) return 0;   // ink/b1 CTL: the plain word of this step
        if (ink_trace::drc() && anchor_pos == ink_drc_plain_pos_) return 0;   // ink/drc: the plain word of this step
        if (ink_trace::pln() && anchor_pos == ink_pln_plain_pos_) return 0;   // ink/pln: the plain word of this step
        int32_t ids7[8] = {};
        float conf7[8] = {};
        const double ink_t6_t0 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // ink/trace T6 (block draft)
        dspark_->draft_block8(anchor_tok, anchor_pos, ids7, conf7);
        const double ink_t6_t1 = ink_trace::on() ? ink_trace::now_ms() : 0.0;   // (draft_block8 ends with a sync)
        const int cap = std::max(0, std::min(7, max_draft));
        if (cap <= 0) return 0;
        // Sparse-MoE Bayes-Optimal Adaptive Draft Length (128 experts, Top-8):
        // Pick nd in [2..cap] maximizing expected emitted tokens / (1 + 4.2 * (1 - (15/16)^(nd+1)))!
        double best_rate = -1.0;
        int best_nd = std::min(2, cap);
        double cum_p = 1.0;
        double e_tok = 1.0;
        const double ds_len_a = ink_one_rows::row("pair.draft.len_a");
        const double ds_len_r = ink_one_rows::row("pair.draft.len_r");
        for (int k = 1; k <= cap; ++k) {
            cum_p *= std::max(0.0, std::min(1.0, (double)conf7[k - 1]));
            e_tok += cum_p;
            if (k >= 2 || k == cap) {
                const double exp_frac = 1.0 - std::pow(ds_len_r, (double)(k + 1));
                const double rate = e_tok / (1.0 + ds_len_a * exp_frac);
                if (rate > best_rate) { best_rate = rate; best_nd = k; }
            }
        }
        for (int i = 0; i < best_nd; ++i) out_draft_ids[i] = ids7[i];
        if (ink_trace::on()) {   // ink/trace T6 (the verify is the next T3, kind blk)
            ink_trace::t6("blk", best_nd + 1, -1, anchor_pos, ink_t6_t1 - ink_t6_t0, 0.0, 0.0, runner_->kv_dev_ctx, runner_->kv_host_ctx,
                          runner_->ink_mk, runner_->use_cuda_graph ? 1 : 0);
            runner_->ink_mk = 0;
        }
        return best_nd;
    }

    int dspark_spec_step_greedy(
        int slot,
        int32_t anchor_tok,
        int anchor_pos,
        int max_emit,
        int32_t* out_emitted,
        int* out_drafted,
        std::string& /*err*/) override {
        const int adl3_ls = slot;   // ink/adl3 (C2-2): the logical slot, before the msf2 / dpsser2 card map below
        if (msf2_park_n_ > 0) {   // ink/msf2: map logical slot onto resident card slot
            if (!msf2_map(slot)) return 0;
            msf2_hi_[(size_t)slot] = std::max(msf2_hi_[(size_t)slot], std::min(eff_max_ctx_, anchor_pos + 13));
        }
        if (dps2_n_ > 0) {   // ink/dpsser2
            if (!dps2_map(slot)) return 0;
            dps2_hi_ = std::max(dps2_hi_, std::min(eff_max_ctx_, anchor_pos + 13));
        }
        const int lkp_n = (ink_trace::lkp() && lkp_slot_ == slot) ? lkp_n_ : 0;   // ink/lkp: the offer of this step
        const bool lkp_ok = lkp_n > 0;
        lkp_n_ = 0; lkp_used_ = 0; lkp_acc_ = 0;
        bool drafter_ok = true;   // ink/lkp: all drafter gates passed (then the taps of this step go to the drafter)
        if (!initialized_ || model_.ls_active) return 0;
        const bool msf_solo = msf_active_ && df2_ && slot >= 0 && slot < max_slots_;   // ink/msf: single-session fast path on any slot
        if (msf_solo) { df2_->bind_ring(slot); if (slot < (int)msf_snap_ready_.size()) msf_snap_ready_[(size_t)slot] = false; }
        if (!msf_solo && (!dspark_ || !dspark_->ready || slot != dps_bound_ || dspark_slot_ != dps_bound_)) { if (!lkp_ok) return 0; drafter_ok = false; }
        if (anchor_pos <= 0 || anchor_pos + 12 >= eff_max_ctx_ || max_emit < 1 || !out_emitted) return 0;
        if (drafter_ok && anchor_pos + 12 >= dspark_->max_ctx) { if (!lkp_ok) return 0; drafter_ok = false; }
        if (e2_ && ink_trace::tm1()) e2_->tm1_note(slot, anchor_pos + 11);   // one/portms-tm1 T2
        if (e2_) e2_->on_step(anchor_pos + 11, 12);   // ink/e2: the plan before the KV check
        if (ink_trace::kvseen()) ink_trace::kvseen_step(*runner_, anchor_pos + 11, 12, "tree");   // ink/kvoc kvseen
        if (drafter_ok && ink_trace::dsr() && dspark_->dsr_capped && anchor_pos + 12 > dspark_->dsr_glob_cap() && !dspark_->ensure_ctx_cap(anchor_pos + 12)) {
            ++dspark_->dsr_capped_steps;   // ink/dsr: above the cap: the plain word
            if (!lkp_ok) return 0;
            drafter_ok = false;
        }
        if (drafter_ok && ink_trace::dsr() && anchor_pos > dspark_->valid_upto) { if (!lkp_ok) return 0; drafter_ok = false; }   // ink/dsr: the drafter context is not valid here
        if (!runner_->ensure_global_kv_cap(anchor_pos + 12)) return 0;
        if (drafter_ok && !dspark_->ensure_ctx_cap(anchor_pos + 12)) { if (!lkp_ok) return 0; drafter_ok = false; }
        const double ink_t6_t0 = (ink_trace::on() || ink_trace::r3() || ink_trace::pln()) ? ink_trace::now_ms() : 0.0;   // ink/trace T6; ink/r3; ink/pln
        bool lkp_only = !drafter_ok || (lkp_ok && lkp_only_);   // ink/lkp: no DSpark branch in this step
        if (!lkp_only && ink_trace::b1_ctl() && ink_b1_ctl_plain(anchor_pos)) { if (!lkp_ok) return 0; lkp_only = true; }   // ink/b1 CTL: a plain word (the caller's plain path)
        if (!lkp_only && ink_trace::drc() && ink_drc_plain(anchor_pos)) { if (!lkp_ok) return 0; lkp_only = true; }   // ink/drc: plain by the measured rates
        if (!lkp_only && ink_trace::pln() && dspark_->pln_plain_now()) { if (!lkp_ok) { ink_pln_plain_pos_ = anchor_pos; return 0; } lkp_only = true; }   // ink/pln: M = 1 by the measured rates (ink/lkp: a lookup-only step when an offer exists)
        const bool lkp_taps = drafter_ok && !(lkp_ok && lkp_only_);   // ink/lkp: as the plain path (no taps where the serve asks lookup only)

        // 1. Snapshot slot-0 ShortConv pre-verify state (2.5 us) for exact mid-tree EOS rollback if needed!
        strata::ink::k_ink_sconv_slot_copy<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
            runner_->d_sconv_pool_arr, d_sconv_snap_, slot, runner_->max_slots, true);   // ink/lkp: slot (0 on the shipped path)

        // 2. True W=4 Multi-Branch Sparse-MoE Bayes-Optimal Adaptive Beam Tree (M* in {3,4,5,6,8,10,12})!
        strata::ink::InkTreeSpec tr{};
        const int max_nodes = (ink_trace::pln() || ink_trace::tree_m() > 0) ? runner_->tree_cap : std::min(12, runner_->tree_cap);   // ink/pln
        const size_t ink_pln_gc0 = runner_->graph_cache.size();   // ink/pln: a capture in this step = not a cost row
        bool ink_df2_step = false;   // ink/df2: true = DFlash2 drafted this step
        if (!lkp_only) {
            (void)(ink_as_cfg_.on && df2_ && ink_as_claim(anchor_pos, anchor_tok, slot));   // one/gap-async: after a FULL hit the launch part of this draft is done (draft_tree runs the rest); off = no call
            if (!df2_) dspark_->draft_beam_tree(anchor_tok, anchor_pos, /*beam_w=*/4, max_nodes, tr, /*adaptive_moe_ratio=*/4.2f);
            else if ((ink_df2_step = one_dr_.active() ? one_dr_.propose_to_spec(slot, anchor_tok, anchor_pos, max_nodes, tr) : df2_->draft_tree(anchor_tok, anchor_pos, max_nodes, tr))) { if (ink_trace::tapx_on()) dspark_->tapx_draft_rec(anchor_tok, anchor_pos); }   // one/core3: port propose; off = parent
            else { tr.M = 1; tr.tok[0] = anchor_tok; tr.parent[0] = -1; tr.depth[0] = 0; tr.build(); }   // ink/df2: no DFlash2 context at this anchor and DSpark is on hold: the root only (one token through the tree verify)
        }
        else { tr.M = 1; tr.tok[0] = anchor_tok; tr.parent[0] = -1; tr.depth[0] = 0; tr.build(); }   // ink/lkp: the root only
        int lkp_node[strata::ink::kInkMaxTree] = {};   // ink/lkp: the tree node of each used offer token
        if (lkp_ok && (lkp_only || lkp_mix_n_ > 0)) lkp_used_ = ink_lkp_merge(tr, lkp_only ? lkp_n : std::min(lkp_n, lkp_mix_n_), lkp_node);   // ink/lkp: rule 3 of ink_lkp.h
        const double ink_t6_t1 = (ink_trace::on() || ink_trace::r3() || ink_trace::pln()) ? ink_trace::now_ms() : 0.0;   // (draft_beam_tree ends with a sync); ink/r3; ink/pln

        const bool ink_as_go = ink_as_cfg_.on && ink_as_pick(tr, anchor_pos, slot, ink_df2_step, lkp_taps, (ink_trace::pln() || ink_trace::tree_m() > 0) ? std::min(max_emit, strata::ink::kInkMaxTreeDepth) : std::min(max_emit, 8));   // one/gap-async: the guess of the verify result; off = false, no call
        // 3. Single CUDA-Graph 48-visit tree verify + exact GPU screened argmax (ZERO 6.4 MB logits D2H!)
        runner_->forward_tree_verify(tr, anchor_pos, slot, lkp_taps);   // ink/lkp: slot 0 and taps on the shipped path
        int32_t target_next[strata::ink::kInkMaxTree] = {};
        if (ink_as_go) ink_as_start(anchor_pos, max_nodes);   // one/gap-async: the side stream starts behind the verify body (ingest of the guessed path + the first draft layers)
        runner_->head_argmax_exact(tr.M, target_next);
        const double ink_t6_t2 = (ink_trace::on() || ink_trace::r3() || ink_trace::pln()) ? ink_trace::now_ms() : 0.0;   // (head_argmax_exact ends with a sync); ink/r3; ink/pln
        runner_->d2pf_after_step(tr.tok, tr.M, anchor_pos);   // ink/d2pf v2: plan and copy on the D2 stream during commit + next draft

        // 4. Exact greedy tree walk (clamped to min(max_emit, 8))
        const int emit_cap = (ink_trace::pln() || ink_trace::tree_m() > 0) ? std::min(max_emit, strata::ink::kInkMaxTreeDepth) : std::min(max_emit, 8);   // ink/pln
        int32_t path[strata::ink::kInkMaxTree] = {};
        int n_emit = 0;
        int cur_node = 0;
        while (n_emit < emit_cap) {
            path[n_emit] = cur_node;
            const int32_t tok_next = target_next[cur_node];
            out_emitted[n_emit++] = tok_next;
            int next_child = -1;
            for (int j = cur_node + 1; j < tr.M; ++j) {
                if (tr.parent[j] == cur_node && tr.tok[j] == tok_next) {
                    next_child = j;
                    break;
                }
            }
            if (next_child >= 0) cur_node = next_child;
            else break;
        }

        if (lkp_used_ > 0) {   // ink/lkp: the accepted part of the offer, and the record line
            int k = 0;
            while (k < lkp_used_ && k + 1 < n_emit && path[k + 1] == lkp_node[k]) ++k;
            lkp_acc_ = k;
            ++lkp_steps_; lkp_only_steps_ += lkp_only ? 1 : 0; lkp_nodes_ += lkp_used_; lkp_acc_tot_ += k; lkp_emit_tot_ += n_emit;
            if ((lkp_steps_ & 63) == 1)
                std::fprintf(stderr, "[ink-lkp] {\"steps\":%lld,\"only\":%lld,\"nodes\":%lld,\"acc\":%lld,\"emit\":%lld,\"slot\":%d,\"tree_cap\":%d,\"depth_cap\":%d}\n",
                             lkp_steps_, lkp_only_steps_, lkp_nodes_, lkp_acc_tot_, lkp_emit_tot_, slot, runner_->tree_cap, strata::ink::kInkMaxTreeDepth);
        }
        if (ink_trace::b1_vc()) ink_b1_vc_check(anchor_tok, anchor_pos, tr.M, target_next, path, n_emit, out_emitted);   // ink/b1 VC
        if (ink_df2_step) {
            if (one_dr_.active()) one_dr_.on_result(slot, path, n_emit); else df2_->after_step(tr.M, n_emit);   // one/core3: port result; off = parent
            if (ink_trace::adl3()) ink_trace::adl3_note_step(adl3_ls, n_emit, df2_->last_exp_emit_cur());   // ink/adl3: logical slot
        }
        const int ink_as_res = ink_as_go ? ink_as_settle(path, n_emit, n_emit > 0 ? out_emitted[n_emit - 1] : -1) : STRATA_AS_NONE;   // one/gap-async: FULL / PATH keep the side work; MISS = rollback; off = NONE
        if (!lkp_only && !df2_ && ink_trace::r3()) dspark_->r3_add(tr.M, ink_t6_t1 - ink_t6_t0, ink_t6_t2 - ink_t6_t1, runner_->ink_passes(), n_emit);   // ink/r3

        // 5. Commit ONLY the accepted tree path across all 48 visits (2 launches) + compact & ingest DSpark taps!
        INK_CK(cudaMemcpyAsync(runner_->d_acc_path, path, (size_t)n_emit * 4, cudaMemcpyHostToDevice, runner_->st));
        strata::ink::k_ink_commit_sconv_all48<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
            runner_->d_sconv_pool_arr, runner_->d_stage_sconv, runner_->d_acc_path, n_emit, slot, runner_->max_slots, runner_->tree_cap);   // ink/lkp: slot
        strata::ink::k_ink_commit_kv_all48<<<dim3(strata::ink::kInkVisits, strata::ink::kInkKVHeads), 128, 0, runner_->st>>>(
            runner_->d_kv_desc_arr, runner_->d_stage_k, runner_->d_stage_v, runner_->d_acc_path, anchor_pos, n_emit, slot, runner_->tree_cap);   // ink/lkp: slot
        if (lkp_taps) {   // ink/lkp: the shipped path always
        for (int t = 0; t < runner_->n_taps; ++t) {   // ink/taps
            strata::ink::k_ink_compact_taps<<<n_emit, 256, 0, runner_->st>>>(
                runner_->d_taps[t], runner_->d_taps_compact[t], runner_->d_acc_path, n_emit);
        }
        int32_t tapx_in[strata::ink::kInkMaxTree] = {};   // ink/tapx: the input token at anchor_pos + k = the token of path node k
        if (ink_trace::tapx_on()) { for (int k = 0; k < n_emit; ++k) tapx_in[k] = tr.tok[path[k]];
            dspark_->tapx_tok = tapx_in; dspark_->tapx_next = out_emitted; dspark_->tapx_decode = true; }
        dspark_->ingest_taps_from(runner_->ink_tap_ptrs(true), anchor_pos, n_emit);
        if (df2_ && ink_as_res < STRATA_AS_PATH) { df2_->sl_add_tokens(out_emitted, n_emit); if (one_dr_.active()) one_dr_.on_observe(slot, runner_->ink_tap_ptrs(true), anchor_pos, n_emit); else df2_->ingest_taps_from(runner_->ink_tap_ptrs(true), anchor_pos, n_emit); }   // one/core3: port observe (step); ink/df2sl: emitted tokens to the shortlist
        if (ink_trace::tapx_on()) { dspark_->tapx_tok = nullptr; dspark_->tapx_next = nullptr; dspark_->tapx_decode = false; }   // ink/tapx
        }
        if (!lkp_only && !df2_ && (ink_trace::pln() || (ink_trace::on() && ink_trace::pln_any())))   // ink/pln: the cost row; T13 (ink/lkp: DSpark steps only; ink/df2)
            dspark_->pln_after(runner_->ink_passes(), tr.M, ink_t6_t1 - ink_t6_t0, ink_t6_t2 - ink_t6_t1,
                               ink_trace::now_ms() - ink_t6_t2, runner_->graph_cache.size() == ink_pln_gc0, path, n_emit, target_next, anchor_pos);

        if (slot == dps_bound_) tree_snap_ready_ = true;   // ink/lkp: slot 0 only (the shipped path); ink/dpsser: the bound slot
        else { lkp_snap_slot_ = slot; lkp_snap_p0_ = anchor_pos; lkp_snap_M_ = n_emit; }
        if (!lkp_only && ink_trace::dsr()) ++dspark_->dsr_spec_steps;   // ink/dsr
        tree_snap_p0_ = anchor_pos;
        tree_snap_M_ = n_emit;
        for (int i = 0; i < n_emit; ++i) tree_snap_path_[i] = path[i];
        if (out_drafted) *out_drafted = tr.M - 1;
        if (ink_trace::drc() && ink_drc_last_ == 1 && anchor_pos == ink_drc_last_anchor_) ink_drc_last_emit_ = n_emit;   // ink/drc
        if (!lkp_only && ink_trace::b1_ctl()) ink_b1_ctl_.tree_done(anchor_pos, n_emit);   // ink/b1 CTL
        if (ink_trace::on()) {   // ink/trace T6 (+ T8 of the tree verify, T4)
            const long long ink_h2_seq = ink_trace::on() ? ink_trace::seq_counter().load() : -1;   // ink/h2: the seq of this T6 (T12 step_seq)
            ink_trace::t6(lkp_only ? "lkp" : "tree", tr.M, n_emit, anchor_pos, ink_t6_t1 - ink_t6_t0, ink_t6_t2 - ink_t6_t1, ink_trace::now_ms() - ink_t6_t2,
                          runner_->kv_dev_ctx, runner_->kv_host_ctx, runner_->ink_mk, runner_->use_cuda_graph ? 1 : 0);
            runner_->ink_mk = 0;
            runner_->ink_t8_emit("T6", tr.M, 2, anchor_pos);
            if (ink_trace::on()) runner_->ink_h1_emit("T6", tr.M, 2, anchor_pos);   // ink/h1: T10 (C1-X13 groups)
            if (ink_trace::on()) runner_->ink_h2_emit_tree("T6", tr, anchor_pos, ink_h2_seq);   // ink/h2: T12
            ink_t4_flush("T6");
        }
        return n_emit;
    }

    bool selfcheck(std::string& err) override {
        cudaDeviceProp prop{};
        cudaError_t ce = cudaGetDeviceProperties(&prop, gpu_id_);
        if (ce != cudaSuccess) {
            err = std::string("CUDA device query failed: ") + cudaGetErrorString(ce);
            return false;
        }
        // Verify SITU + softcap + basic device execution
        float* d_tmp = strata::ink::dalloc<float>(64);
        std::vector<float> h_in(64), h_out(64);
        for (int i = 0; i < 64; ++i) h_in[i] = (float)(i - 32) * 1.5f;
        INK_CK(cudaMemcpy(d_tmp, h_in.data(), 64 * 4, cudaMemcpyHostToDevice));
        strata::ink::k_ink_softcap<<<1, 256>>>(d_tmp, 64, 30.0f);
        INK_CK(cudaMemcpy(h_out.data(), d_tmp, 64 * 4, cudaMemcpyDeviceToHost));
        INK_CK(cudaFree(d_tmp));
        for (int i = 0; i < 64; ++i) {
            float ref = 30.0f * std::tanh(h_in[i] / 30.0f);
            if (std::fabs(h_out[i] - ref) > 1e-4f) {
                err = "CUDA softcap selfcheck mismatch";
                return false;
            }
        }
        return true;
    }

private:
    // ---- ink/hdq helper (its call site is behind ink_trace::hdq_any()): the SW record
    void ink_hdq_init() {
        ink_trace::hdq_sw_rec(runner_->use_cuda_graph ? 1 : 0, model_.ls_active ? 1 : 0);
    }
    // ---- ink/b1 helpers (each call site is behind its switch; ink_trace.h, section ink/b1, owns the switches and the records)
    // VC (INK_VC=1): the accepted path of one greedy tree verify against plain one-token decode on the same positions, before the
    // shipped commit. (1) The tree's hidden rows of the path and their logits, one row at a time, as the plain word's head makes them.
    // (2) The plain words, one at a time (forward_seq, M = 1, no taps), with the path's tokens as input: each row's hidden state,
    // logits, host argmax (the plain path's choice, first maximum) and screened argmax. (3) The slot's ShortConv history back to
    // the step's snapshot; the shipped commit then writes the tree's state (also the KV rows of these positions). So the tokens and
    // the state after the step are the shipped ones. Limits: with host experts the plain words also run the promotion step; the
    // T8 record of the step then times the last plain word, not the verify.
    void ink_b1_vc_check(int32_t anchor_tok, int anchor_pos, int tree_M, const int32_t* target_next, const int32_t* path, int n_emit,
                         const int32_t* emitted) {
        if (n_emit <= 0 || ink_b1_vc_n_ >= ink_trace::kB1VcMax || !d_sconv_snap_) return;
        const int V = model_.man.c.vocab_unpadded;
        const size_t H = (size_t)strata::ink::kInkHidden;
        cudaStream_t s = runner_->st;
        ink_trace::B1Vc r{};
        r.n = ink_b1_vc_n_++;
        r.rows = n_emit;
        r.M = tree_M;
        r.p0 = anchor_pos;
        r.kv_fmt = (int)runner_->kv_dtype;
        r.kv_host = (runner_->kv_host_ctx > 0 && anchor_pos > runner_->kv_dev_ctx) ? 1 : 0;
        r.vsplit = ink_trace::b1_vsplit() ? 1 : 0;
        r.min_margin = 1e30;
        std::vector<float> ht((size_t)n_emit * H), lt((size_t)n_emit * V), hp(H), lp((size_t)V);
        auto argmax_first = [V](const float* lg, double* margin) -> int32_t {
            int32_t best = 0;
            float mx = lg[0], second = -INFINITY;
            for (int i = 1; i < V; ++i) {
                if (lg[i] > mx) { second = mx; mx = lg[i]; best = i; }
                else if (lg[i] > second) second = lg[i];
            }
            if (margin) *margin = (double)mx - (double)second;
            return best;
        };
        for (int k = 0; k < n_emit; ++k) {
            const float* hrow = runner_->d_h_norm + (size_t)path[k] * H;
            INK_CK(cudaMemcpyAsync(ht.data() + (size_t)k * H, hrow, H * sizeof(float), cudaMemcpyDeviceToHost, s));
            runner_->head_logits_from(hrow, 1);
            INK_CK(cudaMemcpyAsync(lt.data() + (size_t)k * V, runner_->d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, s));
        }
        INK_CK(cudaStreamSynchronize(s));
        for (int k = 0; k < n_emit; ++k) {
            const int32_t tok = (k == 0) ? anchor_tok : emitted[k - 1];
            runner_->forward_seq(&tok, anchor_pos + k, 1, 0, false);
            INK_CK(cudaMemcpyAsync(hp.data(), runner_->d_h_norm, H * sizeof(float), cudaMemcpyDeviceToHost, s));
            runner_->head_logits_from(runner_->d_h_norm, 1);
            INK_CK(cudaMemcpyAsync(lp.data(), runner_->d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, s));
            int32_t scr = -1;
            runner_->head_argmax_exact(1, &scr);   // (it ends with a sync: hp and lp are on the host now)
            double margin = 0.0;
            const int32_t t_plain = argmax_first(lp.data(), &margin);
            const int32_t t_tree_lg = argmax_first(lt.data() + (size_t)k * V, nullptr);
            const int32_t t_tree = target_next[path[k]];
            const float* hk = ht.data() + (size_t)k * H;
            const float* lk = lt.data() + (size_t)k * V;
            r.h_same += (std::memcmp(hp.data(), hk, H * sizeof(float)) == 0) ? 1 : 0;
            for (size_t i = 0; i < H; ++i) r.max_dh = std::max(r.max_dh, (double)std::fabs(hp[i] - hk[i]));
            for (int i = 0; i < V; ++i) r.max_dlg = std::max(r.max_dlg, (double)std::fabs(lp[(size_t)i] - lk[i]));
            r.tok_same += (t_tree == t_plain) ? 1 : 0;
            r.tok_body += (t_tree_lg == t_plain) ? 1 : 0;
            r.tok_head += (t_tree == t_tree_lg) ? 1 : 0;
            r.tok_scr += (t_tree == scr) ? 1 : 0;
            if (t_tree != t_plain && r.first_bad < 0) r.first_bad = k;
            r.min_margin = std::min(r.min_margin, margin);
        }
        strata::ink::k_ink_sconv_slot_copy<<<dim3(strata::ink::kInkVisits, 4), 256, 0, s>>>(
            runner_->d_sconv_pool_arr, d_sconv_snap_, 0, runner_->max_slots, false);
        ink_trace::b1_vc_rec(r);
    }
    // CTL (INK_CTL=1): the decision at the start of a greedy draft step (ink_trace::B1Ctl). true = a plain word: the step returns 0
    // and the caller's plain path runs (bench: forward_batch; serve: dspark_draft returns 0 at this anchor too, then the batched step).
    bool ink_b1_ctl_plain(int anchor_pos) {
        const int host_keys = (runner_->kv_host_ctx > 0) ? std::max(0, anchor_pos - runner_->kv_dev_ctx) : 0;
        int why = -1;
        const int c = ink_b1_ctl_.choose(anchor_pos, ink_trace::now_ms(), host_keys, why);
        if (ink_trace::on()) ink_trace::b1_ctl_rec(ink_b1_ctl_, anchor_pos, c, why, host_keys);
        ink_b1_ctl_plain_pos_ = (c == ink_trace::B1Ctl::kPlain) ? anchor_pos : -1;
        return c == ink_trace::B1Ctl::kPlain;
    }
    // T9 (INK_TRACE): the counts to the host (one sync and 72 KB, at a request end or the run end, outside the steps); one RC record
    // when they changed, and always at the run end.
    static void ink_dsr_req_end_fn(void* self) {   // ink/dsr
        auto* b = static_cast<InkCudaBackend*>(self);
        if (!b->dspark_) return;
        auto& d = *b->dspark_;
        std::fprintf(stderr, "[ink-dsr] {\"tp\":\"RUN\",\"req\":%lld,\"spec_steps\":%lld,\"capped_steps\":%lld,\"valid_upto\":%d,\"cap\":%d,\"capped\":%d}\n",
                     d.dsr_req, d.dsr_spec_steps, d.dsr_capped_steps, d.valid_upto, d.dsr_glob_cap(), d.dsr_capped ? 1 : 0);
        ++d.dsr_req;
        d.dsr_spec_steps = 0;
        d.dsr_capped_steps = 0;
        if (d.dsr_capped) d.dsr_free_event = true;   // a request end frees its KV use: the next need above the cap may retry
    }
    // ---- ink/drc (cx/DRC-DESIGN.md): drafted or plain by the measured rates of the present state; no PC or model constant
    struct InkDrcStats { double plain_ms = 0.0, plain_n = 0.0, spec_ms = 0.0, spec_tok = 0.0, spec_n = 0.0; };
    std::map<std::array<long long, 5>, InkDrcStats> ink_drc_st_;
    std::array<long long, 5> ink_drc_key_{{-1, -1, -1, -1, -1}};
    int ink_drc_plain_pos_ = -1;
    int ink_pln_plain_pos_ = -1;   // ink/pln
    int ink_drc_last_ = -1, ink_drc_last_anchor_ = -1, ink_drc_last_emit_ = 0;   // last: 0 plain, 1 spec, -1 none
    double ink_drc_last_t_ = 0.0;
    bool ink_drc_probe_ = false;
    long long ink_drc_wait_ = 0, ink_drc_wait_len_ = 1;
    long long ink_drc_spec_steps_ = 0, ink_drc_plain_steps_ = 0, ink_drc_probes_ = 0, ink_drc_states_ = 0, ink_drc_req_ = 0;
    std::array<long long, 5> ink_drc_state_key(int anchor_pos) const {
        const long long knee = (runner_->kv_host_ctx > 0 && anchor_pos >= runner_->kv_dev_ctx) ? 1 : 0;
        return {{(long long)runner_->kv_dev_ctx, (long long)runner_->kv_host_ctx, knee, (long long)model_.n_host_experts,
                 (long long)(e2_ ? e2_->state : 0)}};
    }
    bool ink_drc_plain(int anchor_pos) {
        const double now = ink_trace::now_ms();
        const auto key = ink_drc_state_key(anchor_pos);
        if (ink_drc_last_ >= 0 && key == ink_drc_key_) {   // the sample of the last step, when this call follows it directly
            const double dt = now - ink_drc_last_t_;
            InkDrcStats& s0 = ink_drc_st_[ink_drc_key_];
            if (ink_drc_last_ == 0 && anchor_pos == ink_drc_last_anchor_ + 1 && dt > 0.0) {
                s0.plain_ms += dt;
                s0.plain_n += 1.0;
            } else if (ink_drc_last_ == 1 && ink_drc_last_emit_ > 0 && anchor_pos == ink_drc_last_anchor_ + ink_drc_last_emit_ && dt > 0.0) {
                s0.spec_ms += dt;
                s0.spec_tok += ink_drc_last_emit_;
                s0.spec_n += 1.0;
                if (ink_drc_probe_ && s0.plain_n > 0.0 && s0.spec_tok / s0.spec_ms < s0.plain_n / s0.plain_ms) ink_drc_wait_len_ *= 2;
            }
        }
        const bool new_req = (ink_drc_last_anchor_ >= 0 && anchor_pos < ink_drc_last_anchor_);
        if (key != ink_drc_key_ || new_req) {   // a state change: the probe interval starts again
            ink_drc_key_ = key;
            ink_drc_wait_ = 0;
            ink_drc_wait_len_ = 1;
            ++ink_drc_states_;
            std::fprintf(stderr, "[ink-drc] {\"tp\":\"STATE\",\"reason\":\"%s\",\"pos\":%d,\"kv_dev\":%lld,\"kv_host\":%lld,\"knee\":%lld}\n",
                         new_req ? "request" : "state", anchor_pos, key[0], key[1], key[2]);
        }
        const InkDrcStats& s = ink_drc_st_[key];
        int c = 1;
        bool probe = false;
        const int t = ink_trace::drc_test();
        if (t == 1) c = 0;
        else if (t == 2) c = 1;
        else if (s.spec_n == 0.0) { c = 1; probe = true; }
        else if (s.plain_n == 0.0) { c = 0; probe = true; }
        else if (s.spec_tok / s.spec_ms >= s.plain_n / s.plain_ms) c = 1;
        else if (ink_drc_wait_ >= ink_drc_wait_len_) { c = 1; probe = true; ink_drc_wait_ = 0; }
        else { c = 0; ++ink_drc_wait_; }
        if (probe) ++ink_drc_probes_;
        ink_drc_probe_ = probe && c == 1;
        if (c == 0) ++ink_drc_plain_steps_; else ++ink_drc_spec_steps_;
        ink_drc_last_ = c;
        ink_drc_last_anchor_ = anchor_pos;
        ink_drc_last_t_ = now;
        ink_drc_last_emit_ = 0;
        ink_drc_plain_pos_ = (c == 0) ? anchor_pos : -1;
        return c == 0;
    }
    static void ink_drc_req_end_fn(void* self) {   // ink/drc
        auto* b = static_cast<InkCudaBackend*>(self);
        const InkDrcStats& s = b->ink_drc_st_[b->ink_drc_key_];
        std::fprintf(stderr, "[ink-drc] {\"tp\":\"RUN\",\"req\":%lld,\"spec_steps\":%lld,\"plain_steps\":%lld,\"probes\":%lld,\"states\":%lld,\"r_plain\":%.5f,\"r_spec\":%.5f}\n",
                     b->ink_drc_req_, b->ink_drc_spec_steps_, b->ink_drc_plain_steps_, b->ink_drc_probes_, b->ink_drc_states_,
                     s.plain_ms > 0.0 ? s.plain_n / s.plain_ms : 0.0, s.spec_ms > 0.0 ? s.spec_tok / s.spec_ms : 0.0);
        ++b->ink_drc_req_;
        b->ink_drc_spec_steps_ = b->ink_drc_plain_steps_ = b->ink_drc_probes_ = b->ink_drc_states_ = 0;
        b->ink_drc_last_ = -1;   // the next request starts with no direct sample
    }
    static void ink_b1_req_end_fn(void* self) { static_cast<InkCudaBackend*>(self)->ink_b1_rc_flush(false); }
    void ink_b1_rc_flush(bool final_rec) {
        if (runner_ && ink_trace::kvsim()) runner_->ink_kvsim_report(final_rec);   // ink/kvsim (a probe; no buffer: it returns)
        if (!runner_ || !runner_->d_b1_rc) return;
        const int P = strata::ink::InkCudaRunner::kInkB1RcPlanes;
        const size_t n = (size_t)P * strata::ink::kInkVisits * strata::ink::kInkExperts;
        std::vector<uint32_t> c(n);
        if (cudaMemcpyAsync(c.data(), runner_->d_b1_rc, n * sizeof(uint32_t), cudaMemcpyDeviceToHost, runner_->st) != cudaSuccess ||
            cudaStreamSynchronize(runner_->st) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        unsigned long long tot = 0;
        for (uint32_t x : c) tot += x;
        if (!final_rec && tot == ink_b1_rc_last_) return;
        ink_b1_rc_last_ = tot;
        ink_trace::b1_rc_rec(c.data(), P, strata::ink::kInkVisits, strata::ink::kInkExperts, final_rec ? 1 : 0);
    }
    // LM: the count of physical layers where at least one stage-1 matrix joins the one launch (dyn: the global layers where both
    // dynamic K/V tap matrices join). The same test as ink_b1_proj_m1.
    int ink_b1_lm_layers(bool dyn) const {
        static const char* const kMain[6] = {".attn.wq_du.weight", ".attn.wr_du.weight", ".attn.gate_attn.weight",
                                             ".attn.attn_sink_proj.weight", ".attn.wk_dv.weight", ".attn.wv_dv.weight"};
        static const char* const kDyn[2] = {".attn.k_sconv.weight_proj", ".attn.v_sconv.weight_proj"};
        int layers = 0;
        for (int ip = 0; ip < model_.man.c.n_phys; ++ip) {
            if (dyn && model_.man.c.is_swa[ip] != 0) continue;
            const std::string p = "model.llm.layers." + std::to_string(ip);
            int ok = 0;
            for (int i = 0; i < (dyn ? 2 : 6); ++i) {
                const auto* ti = model_.man.find(p + (dyn ? kDyn[i] : kMain[i]));
                ok += (ti != nullptr && ti->fmt == strata::ink::FMT_Q8ROW && ti->cols() == strata::ink::kInkHidden && (ti->rows() % 8) == 0) ? 1 : 0;
            }
            layers += dyn ? (ok == 2 ? 1 : 0) : (ok > 0 ? 1 : 0);
        }
        return layers;
    }
    static const char* ink_b1_fmt_name(int f) {
        switch (f) {
            case strata::ink::FMT_F32: return "F32";
            case strata::ink::FMT_BF16: return "BF16";
            case strata::ink::FMT_F16: return "F16";
            case strata::ink::FMT_Q8ROW: return "Q8_ROW";
            case strata::ink::FMT_S1_25: return "S1.25";
            case strata::ink::FMT_S1_5: return "S1.5";
            case strata::ink::FMT_S2_K: return "S2_K";
            case strata::ink::FMT_S3_K: return "S3_K";
            case strata::ink::FMT_S4_K: return "S4_K";
            case strata::ink::FMT_S5_K: return "S5_K";
            case strata::ink::FMT_S6_K: return "S6_K";
            case strata::ink::FMT_S8_K: return "S8_K";
            case strata::ink::FMT_SF4: return "SF4";
            case strata::ink::FMT_MX8: return "MX8";
            default: return "other";
        }
    }
    // FMT (INK_TRACE): the formats and the bytes of the trunk tensors by kind (the dense stage-1 bytes a visit read at M = 1).
    void ink_b1_fmt_rec() {
        static const char* const kKind[12] = {".attn.wq_du.weight", ".attn.wr_du.weight", ".attn.gate_attn.weight", ".attn.wk_dv.weight",
                                              ".attn.wv_dv.weight", ".attn.attn_sink_proj.weight", ".attn.k_sconv.weight_proj",
                                              ".attn.v_sconv.weight_proj", ".attn.wo_ud.weight", ".mlp.gate.weight", "unembed.weight",
                                              "embed.weight"};
        long long cnt[13] = {}, bytes[13] = {};
        std::string fm[13];
        for (const auto& kv : model_.man.trunk) {
            const std::string& n = kv.first;
            int k = 12;
            for (int i = 0; i < 12; ++i) {
                const size_t L = std::strlen(kKind[i]);
                if (n.size() >= L && n.compare(n.size() - L, L, kKind[i]) == 0) { k = i; break; }
            }
            ++cnt[k];
            bytes[k] += (long long)kv.second.bytes;
            const std::string f = ink_b1_fmt_name(kv.second.fmt);
            if (("," + fm[k] + ",").find("," + f + ",") == std::string::npos) fm[k] += (fm[k].empty() ? "" : ",") + f;
        }
        std::string s = "\"kinds\":[";
        long long tot = 0;
        for (int k = 0; k < 13; ++k) {
            tot += bytes[k];
            ink_trace::b1_cat(s, "%s[\"%s\",%lld,%lld,\"%s\"]", k ? "," : "", k < 12 ? kKind[k] : "other", cnt[k], bytes[k], fm[k].c_str());
        }
        ink_trace::b1_cat(s, "],\"trunk_b\":%lld,\"stage1_b_visit\":%lld", tot,
                          (bytes[0] + bytes[1] + bytes[2] + bytes[3] + bytes[4] + bytes[5]) / std::max(1, model_.man.c.n_phys));
        ink_trace::b1_rec("FMT", s);
    }
    void ink_b1_init() {
        ink_trace::b1_sw_rec(runner_->d_b1_rc ? 1 : 0, ink_b1_lm_layers(false), ink_b1_lm_layers(true), runner_->use_cuda_graph ? 1 : 0,
                             model_.ls_active ? 1 : 0);
        if (ink_trace::on() || ink_trace::b1_lm() > 0) ink_b1_fmt_rec();
        if (ink_trace::b1_lm() > 0 && !model_.ls_active) ink_trace::b1_rec("LMC", runner_->ink_b1_lm_selfcheck());   // ink/b1 LM check
        if (!ink_trace::on()) return;
        ink_trace::b1_req_end_hook().fn = &InkCudaBackend::ink_b1_req_end_fn;
        ink_trace::b1_req_end_hook().ctx = this;
    }

    // ---- ink/trace helpers (each call site is behind ink_trace::on())
    void ink_t1(const BackendOpts& opts, int loops, size_t vf0, size_t vf_load, size_t vf_runner, size_t vf_dsp, size_t vt) {
        const double MiB = 1048576.0;
        ink_trace::T1 x{};
        x.L = runner_->ink_passes(); x.loops_env = ink_trace::loops_raw(); x.level = ink_trace::level();
        x.vf0_mib = vf0 / MiB; x.vf_load_mib = vf_load / MiB; x.vf_runner_mib = vf_runner / MiB; x.vf_dsp_mib = vf_dsp / MiB; x.vt_mib = vt / MiB;
        x.exp_card = (long long)model_.n_vram_experts; x.exp_peer = (long long)model_.n_peer_experts; x.exp_host = (long long)model_.n_host_experts;
        x.screen = model_.unembed_screen.ready ? 1 : 0;
        x.swa_ring = runner_->swa_ring; x.max_batch = runner_->max_batch; x.tree_cap = runner_->tree_cap; x.pf_kv_cap = runner_->pf_kv_cap;
        x.kvpos_b = (long long)strata::ink::InkCudaRunner::kv_bytes_per_visit_pos(runner_->kv_dtype);
        x.kv_fmt = (int)runner_->kv_dtype; x.kv_dev = runner_->kv_dev_ctx; x.kv_host = runner_->kv_host_ctx; x.max_ctx = runner_->max_ctx;
        x.slots = max_slots_; x.chunk = opts.chunk; x.offload = runner_->kv_offload_mode;
        x.dsp = (dspark_ && dspark_->ready) ? 1 : 0;
        if (dspark_) {
            x.dsp_cap0 = dspark_->ctx_cap[0]; x.dsp_cap1 = dspark_->ctx_cap[1]; x.dsp_cap2 = dspark_->ctx_cap[2];
            x.dsp_pool = dspark_->d_bf16_pool ? 1 : 0;
        }
        x.dsp_forced_off = (loops > 0 && opts.enable_dspark && model_.man.has_dspark) ? 1 : 0;
        x.graph = runner_->use_cuda_graph ? 1 : 0; x.prof = runner_->prof_enabled ? 1 : 0;
        x.pin_new_mib = (double)ink_trace::pin_ledger() / MiB; x.drv_map_mib = (double)ink_trace::drv_map_bytes() / MiB;   // ink/e2
        x.e2 = e2_ ? e2_->state : 0;
        x.exp_t1 = (long long)model_.n_t1_experts;
        for (int il = 0; il < 24; ++il) x.t1_lay[il] = model_.t1_by_layer[il];
        ink_trace::t1(x);
    }
    void ink_t4_flush(const char* src) {
        if (!ink_trace::on() || !runner_->prof_enabled) return;
        ink_trace::t4(src, runner_->prof_ms);
        runner_->prof_reset();
    }
    void ink_t3(const StepBatch& b, int n_lg, const char* kind, int mode, int slots, double t0, double ms_lg) {
        const int p0 = b.n_tokens > 0 ? b.pos[0] : 0;
        int ink_h2_cap = 0;   // ink/h2: the graph captures of this step (T3 cap, ms_cap; T12)
        double ink_h2_ms_cap = 0.0, ink_h2_h2d = 0.0;
        if (ink_trace::on()) runner_->ink_h2_cap_take(ink_h2_cap, ink_h2_ms_cap, ink_h2_h2d);
        if (ink_trace::on()) ink_trace::t3_cap() = ink_trace::T3Cap{ink_h2_cap, ink_h2_ms_cap, ink_h2_h2d};
        const long long ink_h2_seq = ink_trace::on() ? ink_trace::seq_counter().load() : -1;   // ink/h2: the seq of this T3 (T12 step_seq)
        ink_trace::t3(kind, b.n_tokens, p0, runner_->ink_passes(), runner_->use_cuda_graph ? 1 : 0, ink_trace::now_ms() - t0, ms_lg, n_lg,
                      runner_->kv_dev_ctx, runner_->kv_host_ctx, runner_->ink_mk, slots);
        runner_->ink_mk = 0;
        runner_->ink_t8_emit("T3", b.n_tokens, mode, p0);
        if (ink_trace::on()) runner_->ink_h1_emit("T3", b.n_tokens, mode, p0);   // ink/h1: T10 (C1-X13 groups)
        if (ink_trace::on()) runner_->ink_h2_emit("T3", b.n_tokens, mode, p0, ink_h2_seq, b.n_tokens, b.slot_ids.data(), b.pos.data(),
                                                  ink_h2_cap, ink_h2_ms_cap, ink_h2_h2d, mode != 0 || slots > 1 || ink_h2_cap > 0);   // ink/h2: T12
        ink_t4_flush("T3");
    }

    void ensure_pinned_logits(int nw, int V) {
        if (nw <= h_logits_cap_ && h_logits_pin_) return;
        if (h_logits_pin_) { cudaFreeHost(h_logits_pin_); h_logits_pin_ = nullptr; }
        h_logits_cap_ = std::max(nw, 8);
        h_logits_pin_ = strata::ink::halloc_pinned<float>((size_t)h_logits_cap_ * V);
    }

    void cleanup() {
        one_admit::work_tracker().reset();   // U-B3a-4e: no sessions in work, and the hook of this backend goes (it holds this pointer)
        if (ink_trace::on() && ink_trace::b1_req_end_hook().ctx == this) {   // ink/b1 T9: the run's last counts, then no hook
            ink_b1_rc_flush(true);
            ink_trace::b1_req_end_hook() = ink_trace::B1Hook{};
        }
        if (one_dr_.active()) one_dr_.close();   // one/core3: emit final RUN record and close reader
        if (df2_) { df2_->free_all(); df2_.reset(); }   // ink/df2
        if (ink_trace::swap_model()) {   // ink/swapmod (L2, INK_SWAP_MODEL=1): free KV buf.p and df2_buf.p, then clear; unset = the parent loop below
            for (auto& d : dps2_st_) {   // ink/df2ms + ink/swapmod (L2): release BOTH pinned KV buf.p and df2_buf.p
                if (d.buf.p) { cudaFreeHost(d.buf.p); d.buf.p = nullptr; d.buf.cap = 0; }
                d.buf.core.release();   // one/gap-swap: the core buffer and its ledger bytes go back
                d.buf.pg.clear(); d.buf.pg.shrink_to_fit();
                if (d.df2_buf.p) { cudaFreeHost(d.df2_buf.p); d.df2_buf.p = nullptr; d.df2_buf.cap = 0; }
                d.df2_buf.pg.clear(); d.df2_buf.pg.shrink_to_fit();
                d.has = false; d.hi = 0; d.pend_restore = -1; d.d_ok = false; d.df2_ok = false; d.ck = PromptCkpt{};
            }
            dps2_st_.clear(); dps2_st_.shrink_to_fit();
        }
        for (auto& d : dps2_st_) {   // ink/df2ms: release per-session pinned DFlash2 ring stores
            if (d.df2_buf.p) { cudaFreeHost(d.df2_buf.p); d.df2_buf.p = nullptr; d.df2_buf.cap = 0; }
            d.df2_buf.pg.clear(); d.df2_ok = false;
            d.buf.core.release();   // one/gap-swap: the core buffer and its ledger bytes go back
        }
        if (dspark_) { dspark_->free_all(); dspark_.reset(); }
        e2_.reset();   // ink/e2: before the runner (it holds a copy stream)
        if (runner_) { runner_->free_all(); runner_.reset(); }
        for (size_t s = 1; s < d_sconv_snap_msf_.size(); ++s) {   // ink/msf: free extra per-slot ShortConv snapshots
            if (d_sconv_snap_msf_[s]) { cudaFree(d_sconv_snap_msf_[s]); d_sconv_snap_msf_[s] = nullptr; }
        }
        d_sconv_snap_msf_.clear();
        msf_active_ = false;
        msf2_park_n_ = 0; msf2_card_of_.clear(); msf2_owner_.clear(); msf2_hi_.clear(); msf2_lru_.clear(); msf2_clock_ = 0;   // ink/msf2
        ink_as_close();   // one/gap-async
        if (d_sconv_snap_) { cudaFree(d_sconv_snap_); d_sconv_snap_ = nullptr; }
        if (d_h_sel_)      { cudaFree(d_h_sel_); d_h_sel_ = nullptr; }
        if (d_sel_idx_)    { cudaFree(d_sel_idx_); d_sel_idx_ = nullptr; }
        if (h_logits_pin_) { cudaFreeHost(h_logits_pin_); h_logits_pin_ = nullptr; h_logits_cap_ = 0; }
        if (ink_trace::swap_model()) {   // ink/swapmod (L1/L3/L4, INK_SWAP_MODEL=1); unset = the parent cleanup
            // ink/swapmod (L1): free INK_H1 device & pinned argmax buffers
            if (d_h1_) { cudaFree(d_h1_); d_h1_ = nullptr; }
            if (h_h1_) { cudaFreeHost(h_h1_); h_h1_ = nullptr; }
            h1_cap_ = 0; h1_on_ = false; h1_tok_.clear(); h1_fin_.clear(); h1_have_.clear();
            // ink/swapmod (L3): reset PFX restore counter (shared-start rung images live in core ParkStore)
            pfx_restores_ = 0;
            // ink/swapmod (L4): reset stale scalar/vector state and per-request trace hooks
            dps2_n_ = 0; dps2_bound_ = 0; dps2_hi_ = 0; dps2_inner_ = false;
            dps_store_.clear(); dps_store_.shrink_to_fit(); dps_bound_ = 0;
            dspark_slot_ = -1; tree_snap_ready_ = false;
            slot_alloc_.clear(); snap_active_.clear(); snap_p0_.clear(); snap_M_.clear(); card_pos_.clear();
            msf_snap_ready_.clear(); msf_snap_p0_.clear(); msf_snap_M_.clear(); msf_snap_path_.clear();
            lkp_n_ = 0; lkp_slot_ = -1; lkp_snap_slot_ = -1;
            if (ink_trace::drc_req_end_hook().ctx == this) ink_trace::drc_req_end_hook() = ink_trace::DrcHook{};
            if (ink_trace::dsr_req_end_hook().ctx == this) ink_trace::dsr_req_end_hook() = ink_trace::DsrHook{};
        }
        model_.free_all();
        ink_rep::dev_free();
        strata::ink::ink_sf4xs_free();
        strata::ink::ink_skc_side_free();
        strata::ink::ink_mb_snap_free();
        strata::ink::ink_nact_free();
        if (initialized_) (void)cudaDeviceGraphMemTrim(gpu_id_);
        prompt_ckpts_.clear();
        initialized_ = false;
    }

    struct PromptCkpt {
        bool valid = false;
        bool has_dspark = false;
        int seq_len = 0;
        int swa_start = 0;
        int swa_len = 0;
        OnePinnedVec<float> sconv;   // UB-T9: page-locked under STRATA_ONE_KV_SWAP=pinned; else a plain vector body
        OnePinnedVec<uint8_t> swa_k, swa_v, swa_ksc, swa_vsc;
        OnePinnedVec<uint8_t> dspark_k, dspark_v;
        OnePinnedVec<float> dspark_frnn;
        std::vector<uint8_t> df2;   // ink/df2: the DFlash2 ring at seq_len (empty: none)
    };

    bool initialized_ = false;
    int gpu_id_ = 0;
    int reset_devs_[strata::ink::InkCudaModel::kMaxStages + 2]{};
    int reset_ndev_ = 0;
    int max_slots_ = 1;
    int eff_max_ctx_ = 4096;
    int dspark_slot_ = -1;
    KvDtype kv_dtype_ = KvDtype::FP16;
    std::string dev_info_;

    strata::ink::InkCudaModel model_;
    std::unique_ptr<strata::ink::InkCudaRunner> runner_;
    std::unique_ptr<strata::ink::InkDSpark> dspark_;
    std::unique_ptr<strata::ink::InkDF2> df2_;   // ink/df2: null unless INK_DF2=1 and the file loads
    std::string df2_cur_path_;   // ink/swapdr: active DFlash2 drafter path for rollback
    ink_one_dr::Port<strata::ink::InkDF2, strata::ink::InkCudaRunner, strata::ink::InkTreeSpec, strata::ink::InkTapPtrs> one_dr_;   // one/core3: active only when STRATA_ONE_DRAFTER / INK_ONE_DRAFTER is set
    std::unique_ptr<strata::ink::InkKvOps> e2_;   // GAP 5: KV boundary/KVC1/PFM/TM1 ops (zero InkE2)
    float* d_sconv_snap_ = nullptr;
    // one/gap-async (STRATA_ONE_ASYNC, core/one_async.hpp, form TAIL-G1). Off (the default): ink_as_cfg_.on == 0, no function below runs.
    strata_as_cfg ink_as_cfg_ = strata_as_cfg_read(strata::ink::InkDF2::kAsMaxLayers);
    strata_as_ledger ink_as_led_{};
    strata_as_guess ink_as_g_{};
    cudaStream_t ink_as_st_ = nullptr;
    cudaEvent_t ink_as_ev_ = nullptr;
    int32_t* d_as_path_ = nullptr;
    int32_t* h_as_path_ = nullptr;
    float* d_as_taps_[strata::ink::kInkMaxTaps] = {};
    int ink_as_slot_ = -1, ink_as_epoch_ = 0;
    long long ink_as_rows_ = 0;
    bool ink_as_open() {   // one time: the side stream, its event, the path and the compact taps of a guess (n_taps x tree_cap x hidden floats)
        if (ink_as_st_ != nullptr) return true;
        if (cudaStreamCreateWithFlags(&ink_as_st_, cudaStreamNonBlocking) != cudaSuccess || cudaEventCreateWithFlags(&ink_as_ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaHostAlloc((void**)&h_as_path_, (size_t)strata::ink::kInkMaxTree * 4, cudaHostAllocDefault) != cudaSuccess) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "[one-async] FAULT no side stream; the lever stays off\n");
            ink_as_cfg_.on = 0;
            return false;
        }
        d_as_path_ = strata::ink::dalloc<int32_t>(strata::ink::kInkMaxTree);
        for (int t = 0; t < runner_->n_taps; ++t) d_as_taps_[t] = strata::ink::dalloc<float>((size_t)runner_->tree_cap * strata::ink::kInkHidden);
        return true;
    }
    void ink_as_close() {
        if (ink_as_led_.n_steps > 0) strata_as_run_line(&ink_as_led_);
        if (ink_as_st_ != nullptr) { (void)cudaStreamSynchronize(ink_as_st_); (void)cudaStreamDestroy(ink_as_st_); ink_as_st_ = nullptr; }
        if (ink_as_ev_ != nullptr) { (void)cudaEventDestroy(ink_as_ev_); ink_as_ev_ = nullptr; }
        if (h_as_path_ != nullptr) { (void)cudaFreeHost(h_as_path_); h_as_path_ = nullptr; }
        if (d_as_path_ != nullptr) { (void)cudaFree(d_as_path_); d_as_path_ = nullptr; }
        for (int t = 0; t < strata::ink::kInkMaxTaps; ++t) if (d_as_taps_[t] != nullptr) { (void)cudaFree(d_as_taps_[t]); d_as_taps_[t] = nullptr; }
    }
    // Before the verify: the guess of its result from the tree and the top-1 chain. True = the path of the guess is on the card
    // (main stream, pinned source, the stream is idle here) and the side work can start behind the verify body.
    bool ink_as_pick(const strata::ink::InkTreeSpec& tr, int anchor_pos, int slot, bool df2_step, bool taps, int emit_cap) {
        bool go = df2_ != nullptr && df2_step && taps && !ink_trace::b1_vc() && runner_->n_taps > 0 && tr.M > 0 && tr.M <= runner_->tree_cap && tr.M <= strata::ink::kInkMaxTree;
        if (go) {
            int tk[strata::ink::kInkMaxTree], pa[strata::ink::kInkMaxTree], ct[strata::ink::InkDF2::kAsChain];
            for (int i = 0; i < tr.M; ++i) { tk[i] = (int)tr.tok[i]; pa[i] = (int)tr.parent[i]; }
            for (int i = 0; i < strata::ink::InkDF2::kAsChain; ++i) ct[i] = (int)df2_->as_chain_tok()[i];
            go = strata_as_pick(tk, pa, tr.M, ct, df2_->as_chain_prob(), strata::ink::InkDF2::kAsChain, anchor_pos, emit_cap, ink_as_cfg_.tau_pm, &ink_as_g_) != 0;
        }
        go = go && df2_->as_can(anchor_pos, ink_as_g_.n_path) && ink_as_open();
        strata_as_step(&ink_as_led_, go ? 1 : 0);
        if ((ink_as_led_.n_steps & 1023) == 0) strata_as_run_line(&ink_as_led_);
        if (!go) return false;
        ink_as_slot_ = slot;
        for (int i = 0; i < ink_as_g_.n_path; ++i) h_as_path_[i] = (int32_t)ink_as_g_.path[i];
        INK_CK(cudaMemcpyAsync(d_as_path_, h_as_path_, (size_t)ink_as_g_.n_path * 4, cudaMemcpyHostToDevice, runner_->st));
        return true;
    }
    // Behind the verify body (its launches are on the main stream; the taps of each tree row exist when the event fires):
    // the side stream waits for the event, makes the compact taps of the guessed path, then runs the side work of the drafter.
    void ink_as_start(int anchor_pos, int max_nodes) {
        const int n = ink_as_g_.n_path;
        INK_CK(cudaEventRecord(ink_as_ev_, runner_->st));
        INK_CK(cudaStreamWaitEvent(ink_as_st_, ink_as_ev_, 0));
        strata::ink::InkTapPtrs tp{};
        tp.n = runner_->n_taps;
        for (int t = 0; t < runner_->n_taps; ++t) {
#ifndef STRATA_AS_HOST_MODEL
            strata::ink::k_ink_compact_taps<<<n, 256, 0, ink_as_st_>>>(runner_->d_taps[t], d_as_taps_[t], d_as_path_, n);
#else
            strata_as_model_compact(runner_->d_taps[t], d_as_taps_[t], d_as_path_, n);
#endif
            tp.p[t] = d_as_taps_[t];
        }
        const bool dr = df2_->as_launch(ink_as_st_, tp, anchor_pos, n, ink_as_g_.has_bonus != 0, (int32_t)ink_as_g_.bonus_tok, ink_as_cfg_.layers, max_nodes);
        strata_as_launch(&ink_as_led_, &ink_as_g_, dr ? ink_as_cfg_.layers : 0);   // no draft layers on the side stream = PATH at most
    }
    // After the walk: the side work ends first (the drafter buffers are free again). MISS = the ring state goes back and the caller
    // runs the parent ingest. PATH / FULL = the caller skips the parent ingest (the rows are in the ring).
    int ink_as_settle(const int32_t* path, int n_emit, int32_t bonus) {
        INK_CK(cudaStreamSynchronize(ink_as_st_));
        int p[strata::ink::kInkMaxTree] = {};
        for (int i = 0; i < n_emit && i < strata::ink::kInkMaxTree; ++i) p[i] = (int)path[i];
        const int res = strata_as_settle(&ink_as_led_, p, n_emit, (int)bonus);
        if (res == STRATA_AS_MISS) df2_->as_rollback();
        if (res == STRATA_AS_FULL) { ink_as_epoch_ = df2_->epoch; ink_as_rows_ = df2_->n_ingest_rows; }
        return res;
    }
    // At the next draft call: true = the launch part of this draft is done for this anchor on this ring state; draft_tree runs the rest.
    bool ink_as_claim(int anchor_pos, int32_t anchor_tok, int slot) {
        if (!strata_as_claim(&ink_as_led_, anchor_pos, (int)anchor_tok)) return false;
        if (slot != ink_as_slot_ || df2_->epoch != ink_as_epoch_ || df2_->n_ingest_rows != ink_as_rows_ || df2_->hi != anchor_pos) { --ink_as_led_.n_claim; ++ink_as_led_.n_stale; return false; }
        df2_->as_layers = std::min(ink_as_cfg_.layers, (int)strata::ink::InkDF2::kAsMaxLayers);
        df2_->as_phase = 2;
        return true;
    }

    float* d_h_sel_ = nullptr;
    int32_t* d_sel_idx_ = nullptr;
    float* h_logits_pin_ = nullptr;
    int h_logits_cap_ = 0;
    std::function<int()> queue_probe_;   // U-B3a-4 fix: the queue source of the reserve rule (set by the serve loop)
    std::vector<bool> slot_alloc_;
    std::vector<bool> snap_active_;
    std::vector<int> snap_p0_;
    std::vector<int> snap_M_;
    std::vector<PromptCkpt> prompt_ckpts_;
    bool tree_snap_ready_ = false;
    // ink/msf state (unused when INK_MSF=0)
    bool msf_active_ = false;
    std::vector<float*> d_sconv_snap_msf_;
    std::vector<bool> msf_snap_ready_;
    std::vector<int> msf_snap_p0_;
    std::vector<int> msf_snap_M_;
    std::vector<std::array<int32_t, strata::ink::kInkMaxTree>> msf_snap_path_;
    // ink/lkp state (used only behind INK_LKP=1)
    int32_t lkp_tok_[strata::ink::kInkMaxTree] = {};
    int lkp_n_ = 0, lkp_slot_ = -1, lkp_used_ = 0, lkp_acc_ = 0;
    bool lkp_only_ = false;
    int lkp_mix_n_ = 0;
    int lkp_snap_slot_ = -1, lkp_snap_p0_ = 0, lkp_snap_M_ = 0;
    bool h1_on_ = false;                 // ink/h1: set by the serve before forward_batch
    int32_t* d_h1_ = nullptr;            // ink/h1: [2 x rows] on the card
    int32_t* h_h1_ = nullptr;            // ink/h1: pinned host copy
    int h1_cap_ = 0;
    std::vector<int32_t> h1_tok_;        // ink/h1: by logits row of the last step
    std::vector<uint8_t> h1_fin_, h1_have_;
    long long lkp_steps_ = 0, lkp_only_steps_ = 0, lkp_nodes_ = 0, lkp_acc_tot_ = 0, lkp_emit_tot_ = 0;
    // ==== ink/dpsser2 (INK_DPSSER=1 at --parallel P > 1): P sessions on ONE card slot. The engine plan is the N 1 plan (max_slots_ = 1);
    // the state of each waiting session is in its pinned host store. A slice change (dps2_bind) copies the bound session out and the
    // next one in: the global KV rows [0, hi) of each global visit (card rows below dev_cap, host rows above: the kernel address rule
    // of ink_kv_load4 for slot 0), the SWA ring rows, the ShortConv state, the drafter context and the prompt checkpoint.
    struct Dps2Buf {   // pinned host bytes; a pageable vector when the pinned allocation fails
        uint8_t* p = nullptr;
        size_t cap = 0;
        std::vector<uint8_t> pg;
        OneSwapPin core;   // one/gap-swap: the pinned 2 MB buffer of the core (empty when STRATA_ONE_KV_SWAP is unset)
        uint8_t* data() { return core.p ? core.p : (p ? p : pg.data()); }
        bool ensure_kv(size_t n) {   // one/gap-swap: the KV image of a parked session. Switch off = ensure(n) (the parent). A core refusal = the parent buffer.
            if (!one_swap_pin_on()) return ensure(n);
            if (n <= cap) return true;
            if (core.ensure(n)) {
                if (p) { cudaFreeHost(p); p = nullptr; }
                pg.clear();
                cap = core.cap;
                return true;
            }
            cap = 0;   // core.ensure dropped its old buffer; ensure(n) frees a parent buffer that is too small
            return ensure(n);
        }
        bool ensure(size_t n) {
            if (n <= cap) return true;
            if (p) { cudaFreeHost(p); p = nullptr; }
            cap = 0;
            pg.clear();
            if (cudaHostAlloc((void**)&p, n, cudaHostAllocDefault) != cudaSuccess) {
                (void)cudaGetLastError();
                p = nullptr;
                try { pg.resize(n); } catch (...) { return false; }
            }
            cap = n;
            return true;
        }
    };
    struct Dps2Store {
        bool has = false;        // the buffer holds a saved state
        int hi = 0;              // the rows of the session: positions [0, hi)
        int pend_restore = -1;   // a checkpoint restore to apply after the next load (a lazy call)
        bool d_ok = false;       // the drafter context in the buffer is valid
        int d_hi = 0, d_vu = 0;
        bool df2_ok = false;     // ink/df2ms: df2_buf holds a saved DFlash2 ring
        PromptCkpt ck;
        Dps2Buf buf;
        Dps2Buf df2_buf;         // ink/df2ms: fixed-size (ckpt_bytes) DFlash2 ring store
    };
    int dps2_n_ = 0;          // the sessions (0: the switch is off or --parallel 1)
    int msf2_park_n_ = 0;     // ink/msf2: P logical sessions on K = max_slots_ resident card slots (0 when P <= K)
    std::vector<int> msf2_card_of_, msf2_owner_, msf2_hi_, card_pos_;
    std::vector<uint64_t> msf2_lru_;
    uint64_t msf2_clock_ = 0;
    int dps2_bound_ = 0;      // the session in card slot 0
    int dps2_hi_ = 0;         // the rows of the bound session (an upper bound)
    bool dps2_inner_ = false;
    StepBatch dps2_batch_;
    std::vector<Dps2Store> dps2_st_;
    void dps2_drop(int s, bool free_ck) {   // a reset (or a free) of a waiting session: its store is empty
        Dps2Store& d = dps2_st_[(size_t)s];
        d.has = false; d.hi = 0; d.pend_restore = -1; d.d_ok = false; d.df2_ok = false;   // ink/df2ms
        if (free_ck) d.ck = PromptCkpt{}; else d.ck.valid = false;
    }
    bool dps2_lazy_restore(int s, int seq_len) {   // the parent restore rule on the stored checkpoint; applied at the next load
        Dps2Store& d = dps2_st_[(size_t)s];
        if (!initialized_ || model_.ls_active || !d_sconv_snap_ || !d.ck.valid || d.ck.seq_len != seq_len) return false;
        d.pend_restore = seq_len;
        ++ink_trace::dpsser_state().lazy_restores;
        return true;
    }
    bool dps2_map(int& slot) {
        if (slot < 0 || slot >= dps2_n_) return false;
        if (slot != dps2_bound_ && !dps2_bind(slot)) return false;
        slot = 0;
        return true;
    }
    // the arrays of a visit and their row bytes (the formats of ink_attn.cuh InkKvVisitDesc)
    int dps2_arrays(const strata::ink::InkKvVisitDesc& d, uint8_t* card[4], uint8_t* host[4], size_t rb[4]) const {
        const size_t kvd = (size_t)strata::ink::kInkKVHeads * strata::ink::kInkHeadDim;
        if (d.kv_fmt == 0) {
            card[0] = (uint8_t*)d.k_f16; card[1] = (uint8_t*)d.v_f16; host[0] = (uint8_t*)d.h_k_f16; host[1] = (uint8_t*)d.h_v_f16;
            rb[0] = rb[1] = kvd * sizeof(__half);
            return 2;
        }
        card[0] = d.k_f8; card[1] = d.v_f8; card[2] = (uint8_t*)d.k_sc; card[3] = (uint8_t*)d.v_sc;
        host[0] = d.h_k_f8; host[1] = d.h_v_f8; host[2] = (uint8_t*)d.h_k_sc; host[3] = (uint8_t*)d.h_v_sc;
        rb[0] = kvd; rb[1] = (d.kv_fmt == 3) ? kvd / 2 : kvd; rb[2] = rb[3] = (size_t)strata::ink::kInkKVHeads * sizeof(float);
        return 4;
    }
    // rows of a visit for hi positions: SWA = the ring rows in use; global = [0, hi) of the allocated rows
    static int dps2_rows(const strata::ink::InkKvVisitDesc& d, int hi) { return std::max(0, std::min(hi, d.cap_pos)); }
    size_t dps2_bytes(int hi, bool d_ok, int d_hi) const {
        size_t b = 0;
        for (int v = 0; v < strata::ink::kInkVisits; ++v) {
            const auto& d = runner_->kv_desc[v];
            uint8_t* c[4]; uint8_t* h[4]; size_t rb[4];
            const int na = dps2_arrays(d, c, h, rb);
            for (int a = 0; a < na; ++a) b += (size_t)dps2_rows(d, hi) * rb[a];
        }
        b += (size_t)strata::ink::kInkVisits * 3 * strata::ink::kInkSconvCh * sizeof(float);
        if (d_ok && dspark_) {
            const size_t row_b = (size_t)strata::ink::kInkKVHeads * strata::ink::kInkHeadDim * sizeof(__half);
            for (int il = 0; il < 3; ++il) {
                const int rows = (model_.man.c.dspark_is_swa[il] != 0) ? dspark_->ctx_cap[il] : std::min(d_hi, dspark_->ctx_cap[il]);
                b += 2 * (size_t)rows * row_b;
            }
            b += (size_t)dspark_->frnn_cap * strata::ink::kInkHidden * sizeof(float);
        }
        return b;
    }
    // dir 0: card slot `card_slot` -> buffer (save); dir 1: buffer -> card slot `card_slot` (load). ink/msf2 generalizes slot 0 -> card_slot.
    void dps2_copy(Dps2Store& d, int dir, int card_slot = 0) {
        cudaStream_t st = runner_->st;
        uint8_t* q = d.buf.data();
        size_t off = 0;
        auto mv = [&](uint8_t* dev_or_host, size_t n) {
            if (n == 0) return;
            if (dir == 0) INK_CK(cudaMemcpyAsync(q + off, dev_or_host, n, cudaMemcpyDefault, st));
            else          INK_CK(cudaMemcpyAsync(dev_or_host, q + off, n, cudaMemcpyDefault, st));
            off += n;
        };
        for (int v = 0; v < strata::ink::kInkVisits; ++v) {
            const auto& kd = runner_->kv_desc[v];
            uint8_t* c[4]; uint8_t* h[4]; size_t rb[4];
            const int na = dps2_arrays(kd, c, h, rb);
            const int rows = dps2_rows(kd, d.hi);
            const int card_rows = (kd.is_swa || kd.host_cap == 0) ? rows : std::min(rows, kd.dev_cap);
            const size_t c_slot_off = (size_t)card_slot * (size_t)kd.dev_cap;
            const size_t h_slot_off = (size_t)card_slot * (size_t)kd.host_cap;
            for (int a = 0; a < na; ++a) {
                if (c[a]) mv(c[a] + c_slot_off * rb[a], (size_t)card_rows * rb[a]);
                if (rows > card_rows && h[a]) mv(h[a] + h_slot_off * rb[a], (size_t)(rows - card_rows) * rb[a]);
            }
        }
        const size_t sc_b = (size_t)strata::ink::kInkVisits * 3 * strata::ink::kInkSconvCh * sizeof(float);
        if (dir == 0) {
            strata::ink::k_ink_sconv_slot_copy<<<dim3(strata::ink::kInkVisits, 4), 256, 0, st>>>(
                runner_->d_sconv_pool_arr, d_sconv_snap_, card_slot, runner_->max_slots, true);
            mv((uint8_t*)d_sconv_snap_, sc_b);
        } else {
            mv((uint8_t*)d_sconv_snap_, sc_b);
            strata::ink::k_ink_sconv_slot_copy<<<dim3(strata::ink::kInkVisits, 4), 256, 0, st>>>(
                runner_->d_sconv_pool_arr, d_sconv_snap_, card_slot, runner_->max_slots, false);
        }
        if (d.d_ok && dspark_) {
            const size_t row_b = (size_t)strata::ink::kInkKVHeads * strata::ink::kInkHeadDim * sizeof(__half);
            for (int il = 0; il < 3; ++il) {
                const int rows = (model_.man.c.dspark_is_swa[il] != 0) ? dspark_->ctx_cap[il] : std::min(d.d_hi, dspark_->ctx_cap[il]);
                mv((uint8_t*)dspark_->d_ctx_k[il], (size_t)rows * row_b);
                mv((uint8_t*)dspark_->d_ctx_v[il], (size_t)rows * row_b);
            }
            mv((uint8_t*)dspark_->d_f_rnn, (size_t)dspark_->frnn_cap * strata::ink::kInkHidden * sizeof(float));
        }
        INK_CK(cudaStreamSynchronize(st));
    }
    bool dps2_bind(int s) {   // the slice change: bound session out, session s in
        if (s < 0 || s >= dps2_n_) return false;
        if (s == dps2_bound_) return true;
        if (!initialized_ || !d_sconv_snap_) return false;
        auto& ds = ink_trace::dpsser_state();
        const double t0 = ink_trace::now_ms();
        INK_CK(cudaStreamSynchronize(runner_->st));
        Dps2Store& so = dps2_st_[(size_t)dps2_bound_];
        Dps2Store& si = dps2_st_[(size_t)s];
        // 1. out: the bound session to its store (all or nothing: no store, no change)
        so.hi = dps2_hi_;
        so.d_ok = dspark_ && dspark_->ready && !dspark_->nods && dspark_slot_ == 0;   // ink/df2r4c: no DSpark buffers under nods
        so.d_hi = so.d_ok ? std::min(dspark_->dps_hi, dspark_->max_ctx) : 0;
        so.d_vu = so.d_ok ? dspark_->valid_upto : 0;
        const size_t nb_out = dps2_bytes(so.hi, so.d_ok, so.d_hi);
        if (!so.buf.ensure_kv(nb_out)) { ++ds.nomem; return false; }   // one/gap-swap
        dps2_copy(so, 0);
        so.df2_ok = false;   // ink/df2ms
        if (ink_trace::df2ms() && df2_ && df2_->ready && df2_->hi > 0 && df2_->epoch_writes > 0) {
            const double dt0 = ink_trace::now_ms();
            const size_t df2_b = strata::ink::InkDF2::ckpt_bytes();
            if (so.df2_buf.ensure(df2_b)) {
                df2_->store_save(so.df2_buf.data(), true);
                so.df2_ok = true;
                auto& ms = ink_trace::df2ms_stats();
                ++ms.saves; ms.bytes += (long long)df2_b; ms.ms += ink_trace::now_ms() - dt0;
            } else {
                ++ds.nomem; ++ink_trace::df2ms_stats().nomem;
            }
        }
        so.has = true;
        so.pend_restore = -1;
        so.ck = std::move(prompt_ckpts_[0]);
        ds.store_bytes_max = std::max(ds.store_bytes_max, (long long)nb_out);
        // 2. in: the store of s (an empty store = a reset slot)
        long long nb_in = 0;
        if (si.has) {
            if (ink_trace::kvoc() && e2_ && si.hi > 0) e2_->on_step(si.hi - 1, 1);   // ink/kvoc: keep restored KV on card
            if (e2_ && std::max(si.hi, si.pend_restore) > 0) e2_->reserve_before_restore(one_admit::work_tracker().count(), std::max(si.hi, si.pend_restore));   // FIX-INK-RES-ORDER
            if (ink_trace::kvseen() && si.hi > 0) ink_trace::kvseen_step(*runner_, si.hi - 1, 0, "dps2");   // ink/kvoc kvseen
            if (si.hi > 0 && !runner_->ensure_global_kv_cap(si.hi)) { ++ds.nomem; si.hi = std::min(si.hi, runner_->kv_alloc_ctx); }
            if (si.d_ok && dspark_ && si.d_hi > 0 && !dspark_->ensure_ctx_cap(si.d_hi)) { si.d_ok = false; ++ds.nomem; }
            dps2_copy(si, 1);
            nb_in = (long long)dps2_bytes(si.hi, si.d_ok, si.d_hi);
            dps2_hi_ = si.hi;
        } else {   // the parent reset of card slot 0 (ShortConv; the E2 reset point as at N 1)
            runner_->reset_slot(0);
            if (e2_) e2_->on_reset();
            dps2_hi_ = 0;
            si.d_ok = false;
        }
        bool df2_restored = false;   // ink/df2ms: preserve DFlash2 ring across DPS-SER v2 slice changes
        if (df2_) {
            if (!ink_trace::df2ms()) {
                df2_->reset();   // ink/df2 (parent path when INK_DF2MS is off)
            } else if (si.has && si.df2_ok && si.df2_buf.cap >= strata::ink::InkDF2::ckpt_bytes()) {
                const bool skip_ckpt = si.pend_restore >= 0 && si.ck.valid && si.ck.seq_len == si.pend_restore &&
                                       si.ck.df2.size() == strata::ink::InkDF2::ckpt_bytes();
                if (skip_ckpt) {
                    df2_->read_end = -1;
                    ++ink_trace::df2ms_stats().loads_skip_ckpt;
                } else {
                    const double dt0 = ink_trace::now_ms();
                    df2_restored = df2_->store_load(si.df2_buf.data(), true);
                    if (df2_restored) {
                        auto& ms = ink_trace::df2ms_stats();
                        ++ms.loads; ms.bytes += (long long)strata::ink::InkDF2::ckpt_bytes(); ms.ms += ink_trace::now_ms() - dt0;
                    }
                }
            } else {
                df2_->reset();
                ++ink_trace::df2ms_stats().resets;
            }
        }
        if (dspark_) {
            dspark_slot_ = si.d_ok ? 0 : -1;
            dspark_->dps_hi = si.d_ok ? si.d_hi : 0;
            dspark_->valid_upto = si.d_ok ? si.d_vu : 0;
            if (dspark_->nods && df2_restored) dspark_slot_ = 0;   // ink/df2ms: mid-request slice resume under nods
        }
        prompt_ckpts_[0] = std::move(si.ck);
        si.ck = PromptCkpt{};
        si.has = false;
        si.df2_ok = false;   // ink/df2ms
        snap_active_[0] = false;
        tree_snap_ready_ = false;
        lkp_snap_slot_ = -1;
        lkp_n_ = 0;
        dps2_bound_ = s;
        const int pend = si.pend_restore;
        si.pend_restore = -1;
        const double ms = ink_trace::now_ms() - t0;
        ++ds.kv_moves;
        ds.kv_bytes += (long long)nb_out + nb_in;
        ds.kv_ms += ms;
        ds.kv_ms_max = std::max(ds.kv_ms_max, ms);
        if (pend >= 0) (void)restore_prompt_checkpoint(s, pend);   // the lazy restore, now on the bound session
        return true;
    }
    // ink/msf2 v2: bind logical session s (0..msf2_park_n_-1) onto one of K = max_slots_ resident card slots (LRU victim).
    bool msf2_bind(int s) {
        if (s < 0 || s >= msf2_park_n_) return false;
        if (msf2_card_of_[(size_t)s] >= 0) { msf2_lru_[(size_t)msf2_card_of_[(size_t)s]] = ++msf2_clock_; return true; }
        if (!initialized_ || !d_sconv_snap_) return false;
        int c = -1;
        for (int i = 0; i < max_slots_; ++i) if (msf2_owner_[(size_t)i] < 0) { c = i; break; }
        if (c < 0) {
            c = 0;
            for (int i = 1; i < max_slots_; ++i) if (msf2_lru_[(size_t)i] < msf2_lru_[(size_t)c]) c = i;
        }
        auto& ds = ink_trace::dpsser_state();
        const double t0 = ink_trace::now_ms();
        INK_CK(cudaStreamSynchronize(runner_->st));
        long long nb_out = 0, nb_in = 0;
        const int old = msf2_owner_[(size_t)c];
        if (old >= 0) {
            Dps2Store& so = dps2_st_[(size_t)old];
            so.hi = msf2_hi_[(size_t)c];
            so.d_ok = false; so.d_hi = 0; so.d_vu = 0;
            const size_t nbo = dps2_bytes(so.hi, false, 0);
            if (!so.buf.ensure_kv(nbo)) { ++ds.nomem; return false; }   // one/gap-swap
            dps2_copy(so, 0, c);
            nb_out = (long long)nbo;
            so.df2_ok = false;
            if (df2_ && df2_->ready) {
                df2_->bind_ring(c);
                if (df2_->hi > 0 && df2_->epoch_writes > 0) {
                    const size_t df2_b = strata::ink::InkDF2::ckpt_bytes();
                    if (so.df2_buf.ensure(df2_b)) {
                        const double dt0 = ink_trace::now_ms();
                        df2_->store_save(so.df2_buf.data(), true);
                        so.df2_ok = true;
                        auto& ms = ink_trace::df2ms_stats();
                        ++ms.saves; ms.bytes += (long long)df2_b; ms.ms += ink_trace::now_ms() - dt0;
                    } else { ++ds.nomem; ++ink_trace::df2ms_stats().nomem; }
                }
            }
            so.has = true; so.pend_restore = -1;
            so.ck = std::move(prompt_ckpts_[c]);
            prompt_ckpts_[c] = PromptCkpt{};
            msf2_card_of_[(size_t)old] = -1;
            msf2_owner_[(size_t)c] = -1;
            ds.store_bytes_max = std::max(ds.store_bytes_max, nb_out);
        }
        Dps2Store& si = dps2_st_[(size_t)s];
        if (si.has) {
            if (e2_ && si.hi > 0) e2_->on_step(si.hi, 1);
            if (e2_ && std::max(si.hi, si.pend_restore) > 0) e2_->reserve_before_restore(one_admit::work_tracker().count(), std::max(si.hi, si.pend_restore));   // FIX-INK-RES-ORDER
            if (ink_trace::kvseen() && si.hi > 0) ink_trace::kvseen_step(*runner_, si.hi - 1, 0, "msf2");   // ink/kvoc kvseen
            if (si.hi > 0 && !runner_->ensure_global_kv_cap(si.hi)) { ++ds.nomem; si.hi = std::min(si.hi, runner_->kv_alloc_ctx); }
            dps2_copy(si, 1, c);
            nb_in = (long long)dps2_bytes(si.hi, false, 0);
            msf2_hi_[(size_t)c] = si.hi;
        } else {
            runner_->reset_slot(c);
            msf2_hi_[(size_t)c] = 0;
        }
        if (df2_) {
            df2_->bind_ring(c);
            if (si.has && si.df2_ok && si.df2_buf.cap >= strata::ink::InkDF2::ckpt_bytes()) {
                const bool skip_ckpt = si.pend_restore >= 0 && si.ck.valid && si.ck.seq_len == si.pend_restore &&
                                       si.ck.df2.size() == strata::ink::InkDF2::ckpt_bytes();
                if (skip_ckpt) { df2_->read_end = -1; ++ink_trace::df2ms_stats().loads_skip_ckpt; }
                else {
                    const double dt0 = ink_trace::now_ms();
                    if (df2_->store_load(si.df2_buf.data(), true)) {
                        auto& ms = ink_trace::df2ms_stats();
                        ++ms.loads; ms.bytes += (long long)strata::ink::InkDF2::ckpt_bytes(); ms.ms += ink_trace::now_ms() - dt0;
                    }
                }
            } else { df2_->reset(); ++ink_trace::df2ms_stats().resets; }
        }
        prompt_ckpts_[c] = std::move(si.ck);
        si.ck = PromptCkpt{}; si.has = false; si.df2_ok = false;
        slot_alloc_[c] = true; snap_active_[c] = false;
        if (c < (int)msf_snap_ready_.size()) msf_snap_ready_[(size_t)c] = false;
        if (c == 0) tree_snap_ready_ = false;
        lkp_snap_slot_ = -1; lkp_n_ = 0;
        msf2_owner_[(size_t)c] = s;
        msf2_card_of_[(size_t)s] = c;
        msf2_lru_[(size_t)c] = ++msf2_clock_;
        const int pend = si.pend_restore; si.pend_restore = -1;
        if (old >= 0 || nb_in > 0) {
            const double ms = ink_trace::now_ms() - t0;
            ++ds.kv_moves; ds.kv_bytes += nb_out + nb_in; ds.kv_ms += ms; ds.kv_ms_max = std::max(ds.kv_ms_max, ms);
        }
        if (pend >= 0) (void)restore_prompt_checkpoint(s, pend);
        return true;
    }
    bool msf2_map(int& slot) {
        if (slot < 0 || slot >= msf2_park_n_) return false;
        if (!msf2_bind(slot)) return false;
        slot = msf2_card_of_[(size_t)slot];
        return slot >= 0;
    }
    // KEEP-ONE stage 4 (Ruling AL.4; KEEPREVIEW O-07.5): RAM-only shared-start rung snapshots through ParkPort (legacy pfx_rung/pfx_choose/pfx_restore removed).
    long long pfx_restores_ = 0;
    struct RungParked : ParkedState {
        Dps2Store im;
        explicit RungParked(Dps2Store&& s) : im(std::move(s)) {}
        size_t bytes() const override { return im.buf.cap + im.df2_buf.cap; }
        bool serialize(std::vector<uint8_t>&) const override { return false; }   // RAM-only; disk export uses ImageParked under park_ok_()
    };
    std::unique_ptr<ParkedState> park_rung_(int slot, int seq_len) {
        if (!pfx_ram_ok_() || seq_len <= 0) return nullptr;
        const int msf2_max_s = (msf2_park_n_ > 0) ? msf2_park_n_ : max_slots_;
        const bool msf2_pfx = ink_trace::msf2() && msf_active_ && slot >= 0 && slot < msf2_max_s;
        if (!msf2_pfx && slot != ((dps2_n_ > 0) ? dps2_bound_ : 0)) return nullptr;
        const int card_sl = msf2_pfx ? ((msf2_park_n_ > 0) ? msf2_card_of_[(size_t)slot] : slot) : 0;
        if (card_sl < 0 || card_sl >= max_slots_) return nullptr;
        /* KEEPREVIEW N2: verify card state matches requested seq_len so ShortConv/SWA/DSpark state from a later position is never tagged as an earlier prefix. */
        const int cur_hi = (msf2_park_n_ > 0) ? msf2_hi_[(size_t)card_sl]
            : ((dps2_n_ > 0) ? dps2_hi_ : (card_sl < (int)card_pos_.size() ? card_pos_[(size_t)card_sl] : 0));
        if (cur_hi != seq_len) return nullptr;
        const double t0 = ink_trace::now_ms();
        Dps2Store im;
        im.hi = seq_len;
        im.d_ok = !msf2_pfx && dspark_ && dspark_->ready && !dspark_->nods && dspark_slot_ == 0 && seq_len <= dspark_->max_ctx && dspark_->ensure_ctx_cap(seq_len);
        im.d_hi = im.d_ok ? seq_len : 0;
        im.d_vu = im.d_ok ? dspark_->valid_upto : 0;
        const size_t nb = dps2_bytes(im.hi, im.d_ok, im.d_hi);
        try { im.buf.pg.resize(nb); } catch (...) { return nullptr; }
        im.buf.cap = nb;
        INK_CK(cudaStreamSynchronize(runner_->st));
        dps2_copy(im, 0, card_sl);
        if (msf2_pfx && df2_) df2_->bind_ring(card_sl);
        if ((ink_trace::df2ms() || msf2_pfx) && df2_ && df2_->ready && df2_->hi == seq_len && df2_->epoch_writes > 0) {
            const double dt0 = ink_trace::now_ms();
            const size_t df2_b = strata::ink::InkDF2::ckpt_bytes();
            try {
                im.df2_buf.pg.resize(df2_b);
                im.df2_buf.cap = df2_b;
                df2_->store_save(im.df2_buf.pg.data(), true);
                im.df2_ok = true;
                auto& ms = ink_trace::df2ms_stats();
                ++ms.pfx_saves; ms.bytes += (long long)df2_b; ms.ms += ink_trace::now_ms() - dt0;
            } catch (...) {
                im.df2_buf.pg.clear(); im.df2_buf.cap = 0; im.df2_ok = false;
                ++ink_trace::df2ms_stats().nomem;
            }
        }
        im.has = true;
        ink_trace::pfx_rec("rung", slot, seq_len, (long long)nb, ink_trace::now_ms() - t0, 1);
        return std::unique_ptr<ParkedState>(new RungParked(std::move(im)));
    }
    bool can_unpark_rung_(int slot, int seq_len, const ParkedState& st) const {
        const auto* rp = dynamic_cast<const RungParked*>(&st);
        if (rp == nullptr) return false;
        const int msf2_max_s = (msf2_park_n_ > 0) ? msf2_park_n_ : max_slots_;
        const bool msf2_pfx = ink_trace::msf2() && msf_active_ && slot >= 0 && slot < msf2_max_s;
        if (!pfx_ram_ok_() || !rp->im.has || rp->im.hi != seq_len) return false;
        if (!msf2_pfx && msf2_park_n_ == 0 && dps2_n_ == 0 && slot != 0) return false;
        const bool d_now = !msf2_pfx && dspark_ && dspark_->ready && !dspark_->nods;
        if (rp->im.d_ok != d_now) return false;
        if (d_now && rp->im.d_hi > dspark_->max_ctx) return false;
        if (msf2_park_n_ > 0) {
            if (slot < 0 || slot >= msf2_park_n_ || (size_t)slot >= msf2_card_of_.size()) return false;
            if (msf2_card_of_[(size_t)slot] < 0 && (!initialized_ || !d_sconv_snap_)) return false;
        } else if (dps2_n_ > 0) {
            if (slot < 0 || slot >= dps2_n_) return false;
            if (slot != dps2_bound_ && (!initialized_ || !d_sconv_snap_)) return false;
        }
        return true;
    }
    bool unpark_rung_(int slot, int seq_len, ParkedState& st) {
        if (!can_unpark_rung_(slot, seq_len, st)) return false;
        auto* rp = dynamic_cast<RungParked*>(&st);
        const int msf2_max_s = (msf2_park_n_ > 0) ? msf2_park_n_ : max_slots_;
        const bool msf2_pfx = ink_trace::msf2() && msf_active_ && slot >= 0 && slot < msf2_max_s;
        const bool d_now = !msf2_pfx && dspark_ && dspark_->ready && !dspark_->nods;
        const double t0 = ink_trace::now_ms();
        reset_slot(slot);
        int cs = slot;
        if (msf2_park_n_ > 0) { if (!msf2_map(cs)) return false; }
        else if (dps2_n_ > 0) { if (!dps2_map(cs)) return false; }
        const int card_sl = msf2_pfx ? ((msf2_park_n_ > 0) ? cs : slot) : 0;
        if (e2_ && msf2_pfx) e2_->on_step(rp->im.hi, 1);
        if (ink_trace::kvoc() && e2_ && !msf2_pfx && rp->im.hi > 0) e2_->on_step(rp->im.hi - 1, 1);
        if (e2_ && (msf2_pfx || ink_trace::kvoc()) && rp->im.hi > 0) e2_->reserve_before_restore(one_admit::work_tracker().count(), rp->im.hi);   // FIX-INK-RES-ORDER
        if (ink_trace::kvseen() && rp->im.hi > 0) ink_trace::kvseen_step(*runner_, rp->im.hi - 1, 0, "pfx");
        if (!runner_->ensure_global_kv_cap(rp->im.hi)) return false;
        if (d_now && (rp->im.d_hi > dspark_->max_ctx || !dspark_->ensure_ctx_cap(rp->im.d_hi))) return false;
        INK_CK(cudaStreamSynchronize(runner_->st));
        dps2_copy(rp->im, 1, card_sl);
        if (msf2_pfx && df2_) df2_->bind_ring(card_sl);
        if ((ink_trace::df2ms() || msf2_pfx) && df2_) {
            if (rp->im.df2_ok && rp->im.df2_buf.pg.size() == strata::ink::InkDF2::ckpt_bytes()) {
                const double dt0 = ink_trace::now_ms();
                if (df2_->store_load(rp->im.df2_buf.pg.data(), true)) {
                    auto& ms = ink_trace::df2ms_stats();
                    ++ms.pfx_loads; ms.bytes += (long long)strata::ink::InkDF2::ckpt_bytes(); ms.ms += ink_trace::now_ms() - dt0;
                }
            } else {
                df2_->reset();
                ++ink_trace::df2ms_stats().resets;
            }
        }
        if (msf2_park_n_ > 0) msf2_hi_[(size_t)card_sl] = rp->im.hi;
        if (dps2_n_ > 0) dps2_hi_ = rp->im.hi;
        if (card_sl >= 0 && card_sl < (int)card_pos_.size()) card_pos_[(size_t)card_sl] = rp->im.hi;
        if (dspark_ && !msf2_pfx) {
            dspark_slot_ = d_now ? 0 : -1;
            if (d_now) { dspark_->dps_hi = rp->im.d_hi; dspark_->valid_upto = rp->im.d_vu; }
        }
        snap_active_[card_sl] = false;
        if (card_sl < (int)msf_snap_ready_.size()) msf_snap_ready_[(size_t)card_sl] = false;
        if (card_sl == 0) tree_snap_ready_ = false;
        lkp_snap_slot_ = -1;
        lkp_n_ = 0;
        prompt_ckpts_[card_sl].valid = false;
        ++pfx_restores_;
        ink_trace::pfx_rec("restore", slot, rp->im.hi, (long long)rp->im.buf.cap, ink_trace::now_ms() - t0, pfx_restores_);
        return true;
    }
    // ==== ink/dpsser (INK_DPSSER=1): a drafter state for each slot by copy. One set of card buffers (the graphs keep their pointers).
    // The store of a slot: the 2 SWA rings (whole), the global layer [0, hi), the f_rnn ring (whole), valid_upto and the hi mark.
    int dps_bound_ = 0;   // the slot whose context is in the drafter buffers; stays 0 when the switch is off
    struct DpsStore {
        bool ok = false;   // the store holds a valid drafter context of this slot
        int hi = 0, valid_upto = 0;
        int rows[3] = {0, 0, 0};
        std::vector<uint8_t> k[3], v[3];
        std::vector<uint8_t> frnn;
    };
    std::vector<DpsStore> dps_store_;
    void dps_drop(int slot) {   // a reset of a slot that is not bound: its store is not valid
        if (slot < 0 || slot >= max_slots_) return;
        if ((int)dps_store_.size() < max_slots_) dps_store_.resize(max_slots_);
        if (slot != dps_bound_) dps_store_[slot].ok = false;
    }
    void dpsser_bind(int slot) override {
        if (dps2_n_ > 0) { (void)dps2_bind(slot); return; }   // ink/dpsser2: the full state of the session (v1 below: the drafter only)
        if (msf_active_) return;   // ink/msf v8 (d): each forest slot keeps its own DF2 ring; DSpark is on hold (df2_hold)
        if (!ink_trace::dpsser() || !initialized_ || model_.ls_active || !dspark_ || !dspark_->ready) return;
        if (slot < 0 || slot >= max_slots_ || slot == dps_bound_) return;
        if ((int)dps_store_.size() < max_slots_) dps_store_.resize(max_slots_);
        auto& ds = ink_trace::dpsser_state();
        const double t0 = ink_trace::now_ms();
        const size_t row_b = (size_t)strata::ink::kInkKVHeads * strata::ink::kInkHeadDim * sizeof(__half);
        const size_t fr_b = (size_t)dspark_->frnn_cap * strata::ink::kInkHidden * sizeof(float);
        long long moved = 0;
        INK_CK(cudaStreamSynchronize(runner_->st));
        if (df2_) df2_->reset();   // ink/df2: the ring belongs to the slot that was bound
        {   // 1. the context of the bound slot to its store
            DpsStore& so = dps_store_[dps_bound_];
            so.ok = (dspark_slot_ == dps_bound_);
            if (so.ok) {
                so.hi = std::min(dspark_->dps_hi, dspark_->max_ctx);
                so.valid_upto = dspark_->valid_upto;
                long long sb = 0;
                for (int il = 0; il < 3; ++il) {
                    const bool swa = model_.man.c.dspark_is_swa[il] != 0;
                    so.rows[il] = swa ? dspark_->ctx_cap[il] : std::min(so.hi, dspark_->ctx_cap[il]);
                    so.k[il].resize((size_t)so.rows[il] * row_b);
                    so.v[il].resize((size_t)so.rows[il] * row_b);
                    if (so.rows[il] > 0) {
                        INK_CK(cudaMemcpyAsync(so.k[il].data(), dspark_->d_ctx_k[il], so.k[il].size(), cudaMemcpyDeviceToHost, runner_->st));
                        INK_CK(cudaMemcpyAsync(so.v[il].data(), dspark_->d_ctx_v[il], so.v[il].size(), cudaMemcpyDeviceToHost, runner_->st));
                    }
                    sb += (long long)(so.k[il].size() + so.v[il].size());
                }
                so.frnn.resize(fr_b);
                INK_CK(cudaMemcpyAsync(so.frnn.data(), dspark_->d_f_rnn, fr_b, cudaMemcpyDeviceToHost, runner_->st));
                sb += (long long)fr_b;
                moved += sb;
                ds.store_bytes_max = std::max(ds.store_bytes_max, sb);
                INK_CK(cudaStreamSynchronize(runner_->st));
            }
        }
        {   // 2. the store of the new slot into the drafter buffers (an empty store: the slot drafts after its next read)
            DpsStore& si = dps_store_[slot];
            bool ok = si.ok;
            for (int il = 0; il < 3 && ok; ++il)
                if (model_.man.c.dspark_is_swa[il] != 0 && si.rows[il] != dspark_->ctx_cap[il]) ok = false;   // the ring size is fixed at init
            if (ok && si.hi > 0 && !dspark_->ensure_ctx_cap(si.hi)) { ok = false; ++ds.nomem; }   // the shared global layer cannot grow: plain
            if (ok) {
                for (int il = 0; il < 3; ++il) {
                    if (si.rows[il] <= 0) continue;
                    INK_CK(cudaMemcpyAsync(dspark_->d_ctx_k[il], si.k[il].data(), si.k[il].size(), cudaMemcpyHostToDevice, runner_->st));
                    INK_CK(cudaMemcpyAsync(dspark_->d_ctx_v[il], si.v[il].data(), si.v[il].size(), cudaMemcpyHostToDevice, runner_->st));
                    moved += (long long)(si.k[il].size() + si.v[il].size());
                }
                INK_CK(cudaMemcpyAsync(dspark_->d_f_rnn, si.frnn.data(), si.frnn.size(), cudaMemcpyHostToDevice, runner_->st));
                moved += (long long)si.frnn.size();
                INK_CK(cudaStreamSynchronize(runner_->st));
                dspark_->dps_hi = si.hi;
                dspark_->valid_upto = si.valid_upto;
                dspark_slot_ = slot;
            } else {
                dspark_->dps_hi = 0;
                dspark_->valid_upto = 0;
                dspark_slot_ = -1;
            }
        }
        dps_bound_ = slot;
        tree_snap_ready_ = false;
        lkp_snap_slot_ = -1;
        ++ds.binds;
        ds.bind_bytes += moved;
        ds.bind_ms += ink_trace::now_ms() - t0;
    }
    void lkp_result(int* used, int* acc) override { if (used) *used = lkp_used_; if (acc) *acc = lkp_acc_; }   // ink/lkp
    void h1_set(bool on) override { h1_on_ = on; h1_have_.clear(); }   // ink/h1
    void df2_read_end(int slot, int end) override {   // ink/df2w + ink/msf + ink/msf2
        if (!df2_) return;
        if (msf2_park_n_ > 0) {
            if (slot >= 0 && slot < msf2_park_n_ && msf2_card_of_[(size_t)slot] >= 0) {
                df2_->bind_ring(msf2_card_of_[(size_t)slot]); df2_->read_end = end;
            }
            return;
        }
        if (msf_active_ && slot >= 0 && slot < max_slots_) { df2_->bind_ring(slot); df2_->read_end = end; }
        else if (slot == ((ink_trace::df2ms() && dps2_n_ > 0) ? dps2_bound_ : dps_bound_)) {   // ink/df2ms: DPS-SER v2 bound session (b84 re-anchor: the MSF branch above is parent text)
            df2_->read_end = end;
            if (ink_trace::df2ms()) ++ink_trace::df2ms_stats().read_ends;
        }
    }
    void pfm_read_hint(int slot, int rem_tokens) override {   // ink/pfm: long-read E2 reserve hint (single-slot only)
        (void)slot;
        if (ink_trace::pf_macro_v2() && !msf_active_ && e2_) e2_->pfm_set_read_hint(rem_tokens);   // ink/pfm2: value 2
    }
    bool msf_active() const override { return msf_active_; }
    bool msf_is_resident(int slot) const override {   // ink/msf2: true if resident on card
        return msf2_park_n_ == 0 || (slot >= 0 && slot < msf2_park_n_ && msf2_card_of_[(size_t)slot] >= 0);
    }
    void df2_bind_slot(int slot) override {   // ink/msf + ink/msf2 (touches LRU for resident parked slots)
        if (!msf_active_ || !df2_) return;
        if (msf2_park_n_ > 0) {
            if (slot < 0 || slot >= msf2_park_n_ || msf2_card_of_[(size_t)slot] < 0) return;
            slot = msf2_card_of_[(size_t)slot];
            msf2_lru_[(size_t)slot] = ++msf2_clock_;
        }
        df2_->bind_ring(slot);
    }
    bool swap_drafter(const std::string& path, const std::string& sha256, double drain_ms, double sha_ms,
                      std::string& out_id, std::string& err) override {   // ink/swapdr (INK_SWAP=1)
        if (!ink_trace::swap()) { err = "INK_SWAP is off"; return false; }
        const std::string fid = sha256.size() >= 16 ? sha256.substr(0, 16) : sha256;
        if (!initialized_ || !runner_ || !dspark_ || model_.ls_active) {
            err = "backend not ready for live drafter swap";
            ink_trace::swap_rec("ERR", "drafter", path.c_str(), sha256.c_str(), fid.c_str(),
                                0.0, drain_ms, sha_ms, 0.0, 0.0, 0ull, -1.0, -1.0, -1.0, 0, 0, err.c_str());
            return false;
        }
        const double t_swap0 = ink_trace::now_ms();
        size_t vf_before = 0, vt_before = 0;
        if (strata::ink::ink_cuda_mem_info(&vf_before, &vt_before) != cudaSuccess) { (void)cudaGetLastError(); vf_before = 0; }
        INK_CK(cudaStreamSynchronize(runner_->st));
        if (e2_) e2_->sync_all();
        // Invalidate all stale drafter rings and prefix caches (prompt checkpoints, DPS-SER v2 stores, PFX images)
        for (auto& ck : prompt_ckpts_) { ck.valid = false; ck.df2.clear(); }
        for (auto& d : dps2_st_) { d.has = false; d.hi = 0; d.pend_restore = -1; d.d_ok = false; d.df2_ok = false; d.ck = PromptCkpt{}; }
        dspark_slot_ = -1; tree_snap_ready_ = false; lkp_snap_slot_ = -1; lkp_n_ = 0;
        for (size_t s = 0; s < msf_snap_ready_.size(); ++s) msf_snap_ready_[s] = false;
        // Step 1: FREE the old drafter completely BEFORE allocating any bytes of the new drafter (zero VRAM overlap)
        const double t_free0 = ink_trace::now_ms();
        if (df2_) { df2_->free_all(); df2_.reset(); }
        const double free_ms = ink_trace::now_ms() - t_free0;
        size_t vf_mid = 0, vt_mid = 0;
        if (strata::ink::ink_cuda_mem_info(&vf_mid, &vt_mid) != cudaSuccess) { (void)cudaGetLastError(); vf_mid = 0; }
        // Step 2: E2 demotes if the new drafter needs more VRAM than currently free above floor
        const double t_load0 = ink_trace::now_ms();
        const size_t base_need = strata::ink::InkDF2::card_need(path);
        const size_t msf_ring_b = (msf_active_ && base_need > 0 && max_slots_ > 1)   // v16: the init() need (K-1 rings + batch scratch)
            ? ((size_t)(max_slots_ - 1) * strata::ink::InkDF2::ring_bytes()
               + (ink_trace::msf2_batch_draft() ? strata::ink::InkDF2::batch_scratch_bytes(max_slots_) : 0)) : 0;
        const size_t need_new = base_need + msf_ring_b;
        int swap_slabs = 0;
        long long swap_freed = 0;
        if (need_new > 0 && e2_ && e2_->state == 2) {
            size_t vf = 0, vt = 0;
            const size_t thr = need_new + (size_t)ink_one_rows::floor_bytes();
            const uint64_t gran = model_.e2_chunk_bytes();
            if (strata::ink::ink_cuda_mem_info(&vf, &vt) == cudaSuccess && vf < thr && gran > 0) {
                const int need_ch = static_cast<int>((thr - vf + gran - 1) / gran);
                swap_slabs = e2_->demote_chunks(need_ch, "swapdr");
                swap_freed = static_cast<long long>(swap_slabs) * static_cast<long long>(gran);
            } else {
                (void)cudaGetLastError();
            }
        }
        // Step 3: Load the new DFlash2 drafter
        auto ndf2 = std::make_unique<strata::ink::InkDF2>(*runner_);
        ndf2->room_slabs = swap_slabs;
        ndf2->room_bytes = swap_freed;
        if (ink_one_dr::on()) one_dr_.close();   // one/portswap D2: the port lets the old drafter go
        bool loaded = ink_one_dr::on() ? one_dr_.open_df2(path, *runner_, ndf2.get(), ink_trace::dntc_verify() ? 0 : 1) : ndf2->init(path);   // one/portswap D2: the ONE drafter port opens the new drafter value (file); off = the pin text
        if (loaded && msf_active_ && max_slots_ > 1) {   // v16: the init() allocations of MSF + MSF2 v2
            ndf2->init_extra_rings(max_slots_);
            if (ink_trace::msf2_batch_draft()) ndf2->init_batch_scratch(max_slots_);
        }
        const double load_ms = ink_trace::now_ms() - t_load0;
        if (!loaded) {
            ndf2.reset();
            std::string why = "new drafter init failed";
            bool restored = false;
            if (!df2_cur_path_.empty() && df2_cur_path_ != path) {
                auto rbk = std::make_unique<strata::ink::InkDF2>(*runner_);
                if (ink_one_dr::on() ? one_dr_.open_df2(df2_cur_path_, *runner_, rbk.get(), ink_trace::dntc_verify() ? 0 : 1) : rbk->init(df2_cur_path_)) {   // one/portswap D2: rollback through the port
                    if (msf_active_ && max_slots_ > 1) {   // v16: the init() allocations of MSF + MSF2 v2
                        rbk->init_extra_rings(max_slots_);
                        if (ink_trace::msf2_batch_draft()) rbk->init_batch_scratch(max_slots_);
                    }
                    df2_ = std::move(rbk);
                    dspark_->ready = true;
                    dspark_->df2_hold = true;
                    restored = true;
                    why = "new drafter init failed; previous drafter restored";
                }
            }
            if (!restored && ink_one_dr::on()) one_dr_.close();   // one/portswap D2: no port pointer to a freed drafter
            if (!restored && dspark_->nods) {
                dspark_->ready = false;
                why = "new drafter init failed; fallback to plain decode (nodraft)";
            }
            size_t vf_err = 0, vt_err = 0;
            if (strata::ink::ink_cuda_mem_info(&vf_err, &vt_err) != cudaSuccess) { (void)cudaGetLastError(); vf_err = 0; }
            err = why;
            ink_trace::swap_rec("ERR", "drafter", path.c_str(), sha256.c_str(), fid.c_str(),
                                ink_trace::now_ms() - t_swap0, drain_ms, sha_ms, free_ms, load_ms, 0ull,
                                (double)vf_before / 1048576.0, (double)vf_mid / 1048576.0, (double)vf_err / 1048576.0,
                                swap_slabs, 0, why.c_str());
            return false;
        }
        const unsigned long long wb = (unsigned long long)ndf2->w_bytes;
        df2_ = std::move(ndf2);
        df2_cur_path_ = path;
        dspark_->ready = true;
        dspark_->df2_hold = true;
        if (e2_ && !msf_active_) e2_->on_reset();   // reclaim E2 slabs if the new drafter took less VRAM
        size_t vf_after = 0, vt_after = 0;
        if (strata::ink::ink_cuda_mem_info(&vf_after, &vt_after) != cudaSuccess) { (void)cudaGetLastError(); vf_after = 0; }
        const double swap_ms = ink_trace::now_ms() - t_swap0;
        out_id = fid;
        ink_trace::swap_rec("SWAP", "drafter", path.c_str(), sha256.c_str(), fid.c_str(),
                            swap_ms, drain_ms, sha_ms, free_ms, load_ms, wb,
                            (double)vf_before / 1048576.0, (double)vf_mid / 1048576.0, (double)vf_after / 1048576.0,
                            swap_slabs, 1, "ok");
        return true;
    }
    bool df2_slot_ready(int slot, int anchor_pos) override {   // ink/msf + ink/msf2
        if (!msf_active_ || !df2_) return false;
        if (msf2_park_n_ > 0) {
            if (slot < 0 || slot >= msf2_park_n_ || msf2_card_of_[(size_t)slot] < 0) return false;
            slot = msf2_card_of_[(size_t)slot];
        }
        return df2_->slot_ready(slot, anchor_pos);
    }
    int msf_forest_step_greedy(const InkForestReq* reqs, int n_reqs, InkForestOut* out, std::string& err) override {   // ink/msf + ink/msf2
        if (!initialized_ || !msf_active_ || !df2_ || model_.ls_active || !reqs || !out || n_reqs < 2) return 0;
        if (msf2_park_n_ > 0 && !dps2_inner_) {   // ink/msf2: map resident logical slots to card slots
            InkForestReq mapped[4]{};
            int log_by_card[4] = {-1, -1, -1, -1};
            const int K_m = std::min(n_reqs, std::min(max_slots_, 4));
            for (int k = 0; k < K_m; ++k) {
                const int ls = reqs[k].slot;
                if (ls < 0 || ls >= msf2_park_n_ || msf2_card_of_[(size_t)ls] < 0) return 0;
                const int cs = msf2_card_of_[(size_t)ls];
                if (log_by_card[cs] >= 0) return 0;
                log_by_card[cs] = ls;
                msf2_lru_[(size_t)cs] = ++msf2_clock_;
                mapped[k] = reqs[k];
                mapped[k].slot = cs;
            }
            dps2_inner_ = true;
            const int nv = msf_forest_step_greedy(mapped, K_m, out, err);
            dps2_inner_ = false;
            for (int k = 0; k < nv; ++k) {
                const int cs = out[k].slot;
                for (int j = 0; j < K_m; ++j) {
                    if (mapped[j].slot == cs) {
                        msf2_hi_[(size_t)cs] = std::max(msf2_hi_[(size_t)cs], std::min(eff_max_ctx_, mapped[j].anchor_pos + out[k].n_emit));
                        break;
                    }
                }
                out[k].slot = log_by_card[cs];
                if (ink_trace::adl3()) ink_trace::adl3_note_step(out[k].slot, out[k].n_emit, df2_->last_exp_emit(cs));   // ink/adl3 (C2-2)
            }
            return nv;
        }
        const int K_lim = std::min(n_reqs, std::min(max_slots_, 4));
        unsigned long long wave_m = ~0ULL;   // one/para-wave: the sessions of the forest launch (unset: all = the parent)
        if (strata_wave_on()) {   // one/para-wave: each session waits at pass 0 of its step; the rule picks the largest group at one pass
            int w_pass[4] = {0, 0, 0, 0}, w_ready[4] = {0, 0, 0, 0};
            for (int k = 0; k < K_lim; ++k) w_ready[k] = 1;
            (void) strata_wave_pick(w_pass, w_ready, K_lim, 1, &wave_m);
        }
        int max_pos = 0;
        for (int k = 0; k < K_lim; ++k) {
            if (reqs[k].slot < 0 || reqs[k].slot >= max_slots_) return 0;
            if (reqs[k].anchor_pos <= 0 || reqs[k].anchor_pos + 12 >= eff_max_ctx_ || reqs[k].max_emit < 1) return 0;
            max_pos = std::max(max_pos, reqs[k].anchor_pos);
        }
        if (e2_ && ink_trace::tm1()) for (int k = 0; k < K_lim; ++k) e2_->tm1_note(reqs[k].slot, reqs[k].anchor_pos + 11);   // one/portms-tm1 T2
        if (e2_) e2_->on_step(max_pos + 11, 12);
        if (ink_trace::kvseen()) ink_trace::kvseen_step(*runner_, max_pos + 11, 12, "multi");   // ink/kvoc kvseen
        if (!runner_->ensure_global_kv_cap(max_pos + 12)) return 0;

        const double t0 = ink_trace::now_ms();
        const int cap_m = std::min(runner_->tree_cap, strata::ink::kInkMaxTree);
        const int m_budget = ink_trace::msf2() ? std::min(cap_m, ink_trace::msf2_maxm()) : cap_m;   // ink/msf2: configurable total row cap (4..16)
        const int per_tree = std::min(8, m_budget / K_lim);
        if (per_tree < 2) return 0;

        // 1. Draft K sessions (ink/msf2 v2: 2-CTA/SM DF2GV tiling + 1-pass unembed + 1 sync when INK_MSF2_BATCH_DRAFT=1)
        strata::ink::InkTreeSpec local_tr[4]{};
        int sel_idx[4] = {};
        int K = 0;
        int total_m = 0;
        if (ink_trace::msf2_batch_draft()) {
            int b_slots[4] = {}, b_pos[4] = {};
            int32_t b_tok[4] = {};
            strata::ink::InkTreeSpec b_tr[4]{};
            bool b_ok[4] = {};
            for (int k = 0; k < K_lim; ++k) { b_slots[k] = reqs[k].slot; b_tok[k] = reqs[k].anchor_tok; b_pos[k] = reqs[k].anchor_pos; }
            if (one_dr_.active()) one_dr_.propose_n_to_specs(b_slots, b_tok, b_pos, K_lim, per_tree, true, b_tr, b_ok, 0);   // one/core3b: the same draft_trees_batched behind the port
            else df2_->draft_trees_batched(b_slots, b_tok, b_pos, K_lim, per_tree, b_tr, b_ok);   // one/core3b: off = the parent line
            for (int k = 0; k < K_lim; ++k) {
                if (!((wave_m >> k) & 1ULL) || !b_ok[k] || b_tr[k].M < 2 || total_m + b_tr[k].M > m_budget) continue;   // one/para-wave: out of the mask = not picked
                local_tr[K] = b_tr[k]; sel_idx[K] = k; total_m += b_tr[k].M; ++K;
            }
        } else {
            for (int k = 0; k < K_lim; ++k) {
                if (!((wave_m >> k) & 1ULL)) continue;   // one/para-wave: out of the mask = not drafted
                df2_->bind_ring(reqs[k].slot);
                strata::ink::InkTreeSpec tr{};
                const bool ok = one_dr_.active() ? one_dr_.propose_one_to_spec(k, reqs[k].slot, reqs[k].anchor_tok, reqs[k].anchor_pos, per_tree, tr)   // one/core3b: the per-slot loop behind the port
                                                 : df2_->draft_tree(reqs[k].anchor_tok, reqs[k].anchor_pos, per_tree, tr);   // one/core3b: off = the parent call
                // Strict Class A: exclude M_k < 2 so no session ever switches between M == 1 and M >= 2 kernels.
                if (!ok || tr.M < 2 || total_m + tr.M > m_budget) continue;
                local_tr[K] = tr;
                sel_idx[K] = k;
                total_m += tr.M;
                ++K;
            }
        }
        if (K < 2) return 0;   // caller falls back to single-session fast path
        if (total_m > 16) return 0;   // ink/msf v8 (b): step 1 never verifies M > 16 (no M >= 24 MoE path, no M > 16 dense / router / controller path)

        // 2. Snapshot ShortConv pre-verify state for each participating slot
        for (int k = 0; k < K; ++k) {
            const int sl = reqs[sel_idx[k]].slot;
            strata::ink::k_ink_sconv_slot_copy<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
                runner_->d_sconv_pool_arr, d_sconv_snap_msf_[(size_t)sl], sl, runner_->max_slots, true);
        }

        // 3. Pack K trees into one concatenated InkTreeSpec (offsets shifted per tree)
        strata::ink::InkTreeSpec forest{};
        forest.M = total_m;
        int32_t row_pos[strata::ink::kInkMaxTree] = {};
        int32_t row_slots[strata::ink::kInkMaxTree] = {};
        int tree_off[4] = {};
        int cur = 0;
        for (int k = 0; k < K; ++k) {
            tree_off[k] = cur;
            const auto& lt = local_tr[k];
            const int sl = reqs[sel_idx[k]].slot;
            const int ap = reqs[sel_idx[k]].anchor_pos;
            for (int j = 0; j < lt.M; ++j) {
                const int m = cur + j;
                forest.tok[m] = lt.tok[j];
                forest.parent[m] = (lt.parent[j] >= 0) ? (int8_t)(cur + lt.parent[j]) : (int8_t)-1;
                forest.depth[m] = lt.depth[j];
                for (int d = 0; d < strata::ink::kInkMaxTreeDepth; ++d) {
                    forest.anc[m][d] = (d <= (int)lt.depth[j]) ? (uint8_t)(cur + lt.anc[j][d]) : (uint8_t)cur;
                }
                for (int l = 0; l < 3; ++l) {
                    forest.sconv_lag[m * 3 + l] = (lt.sconv_lag[j * 3 + l] >= 0) ? (int8_t)(cur + lt.sconv_lag[j * 3 + l]) : lt.sconv_lag[j * 3 + l];   // ink/msf v8: the flat [kInkMaxTree * 3] array (ink_runner.cuh:51)
                }
                row_pos[m] = ap + (int)lt.depth[j];
                row_slots[m] = sl;
            }
            cur += lt.M;
        }
        const double t1 = ink_trace::now_ms();

        // 4. Single 48-visit forest verify pass + per-tree exact argmax (preserving exact N=1 head kernel per tree)
        runner_->forward_forest_verify(forest, row_pos, row_slots, /*want_taps=*/true);
        int32_t target_next[strata::ink::kInkMaxTree] = {};
        if (ink_trace::msf2_head1() && total_m <= 16) {   // ink/msf2: 1 pass over 230 MB S6_K unembed (default off when KV=0 strict Class A)
            runner_->head_argmax_exact(total_m, target_next);
        } else {
            for (int k = 0; k < K; ++k) {
                runner_->head_argmax_exact_slice(tree_off[k], local_tr[k].M, target_next + tree_off[k]);
            }
        }
        const double t2 = ink_trace::now_ms();
        runner_->d2pf_after_step(nullptr, 0, -1);   // ink/d2pf v2: plan and copy during the forest commit + batched draft

        // 5. Independent greedy tree walk, ShortConv/KV commit, tap compaction, and DF2 ring ingest per session
        int emit_sum = 0;
        for (int k = 0; k < K; ++k) {
            const auto& rq = reqs[sel_idx[k]];
            const auto& lt = local_tr[k];
            const int off = tree_off[k];
            const int sl = rq.slot;
            const int emit_cap = std::min(rq.max_emit, strata::ink::kInkMaxTreeDepth);
            int32_t path[strata::ink::kInkMaxTree] = {};
            int n_emit = 0;
            int cnode = 0;
            out[k].slot = sl;
            out[k].drafted = lt.M - 1;
            while (n_emit < emit_cap) {
                path[n_emit] = off + cnode;
                const int32_t tok_next = target_next[off + cnode];
                out[k].emitted[n_emit++] = tok_next;
                int next_child = -1;
                for (int j = cnode + 1; j < lt.M; ++j) {
                    if (lt.parent[j] == cnode && lt.tok[j] == tok_next) { next_child = j; break; }
                }
                if (next_child >= 0) cnode = next_child;
                else break;
            }
            out[k].n_emit = n_emit;
            emit_sum += n_emit;

            INK_CK(cudaMemcpyAsync(runner_->d_acc_path, path, (size_t)n_emit * 4, cudaMemcpyHostToDevice, runner_->st));
            strata::ink::k_ink_commit_sconv_all48<<<dim3(strata::ink::kInkVisits, 4), 256, 0, runner_->st>>>(
                runner_->d_sconv_pool_arr, runner_->d_stage_sconv, runner_->d_acc_path, n_emit, sl, runner_->max_slots, runner_->tree_cap);
            strata::ink::k_ink_commit_kv_all48<<<dim3(strata::ink::kInkVisits, strata::ink::kInkKVHeads), 128, 0, runner_->st>>>(
                runner_->d_kv_desc_arr, runner_->d_stage_k, runner_->d_stage_v, runner_->d_acc_path, rq.anchor_pos, n_emit, sl, runner_->tree_cap);
            for (int t = 0; t < runner_->n_taps; ++t) {
                strata::ink::k_ink_compact_taps<<<n_emit, 256, 0, runner_->st>>>(
                    runner_->d_taps[t], runner_->d_taps_compact[t], runner_->d_acc_path, n_emit);
            }
            if (one_dr_.active()) {   // one/core3b: observe and result of this selected tree through the port (Fable R14)
                one_dr_.on_observe(sl, runner_->ink_tap_ptrs(true), rq.anchor_pos, n_emit);   // one/core3b
                one_dr_.on_result_slot(sel_idx[k], sl, lt.M, n_emit);   // one/core3b
            } else {   // one/core3b: off = the 3 parent lines
            df2_->bind_ring(sl);
            df2_->ingest_taps_from(runner_->ink_tap_ptrs(true), rq.anchor_pos, n_emit);
            df2_->after_step(lt.M, n_emit);
            if (ink_trace::adl3() && msf2_park_n_ == 0) ink_trace::adl3_note_step(sl, n_emit, df2_->last_exp_emit(sl));   // ink/adl3: sl = logical here
            }   // one/core3b

            msf_snap_ready_[(size_t)sl] = true;
            msf_snap_p0_[(size_t)sl] = rq.anchor_pos;
            msf_snap_M_[(size_t)sl] = n_emit;
            for (int i = 0; i < n_emit; ++i) msf_snap_path_[(size_t)sl][(size_t)i] = path[i];
        }
        INK_CK(cudaStreamSynchronize(runner_->st));
        {   // ink/msf v8 (e): the RUN record at forest steps 1, 33, 65, ... (K, M, emit and the three times)
            static long long msf_step_n = 0;
            if (((++msf_step_n & (ink_trace::msf_steplog() ? 0 : 31)) == (ink_trace::msf_steplog() ? 0 : 1))) ink_trace::msf_rec("RUN", K, total_m, emit_sum, t1 - t0, t2 - t1, ink_trace::now_ms() - t2);
        }
        return K;
    }
    bool h1_get(int i, int32_t* tok, bool* finite) const override {   // ink/h1
        if (i < 0 || (size_t)i >= h1_have_.size() || !h1_have_[(size_t)i]) return false;
        *tok = h1_tok_[(size_t)i]; *finite = h1_fin_[(size_t)i] != 0;
        return true;
    }
    // ink/lkp: add the offer as one chain under the root; equal DSpark children are shared. Limits: the tree cap of the runner
    // (set at load from VRAM) and the kernel depth limit. Returns the count of offer tokens in the tree.
    int ink_lkp_merge(strata::ink::InkTreeSpec& tr, int n, int* node) {
        const int cap = std::min(runner_->tree_cap, strata::ink::kInkMaxTree);
        int cur = 0, used = 0;
        for (int i = 0; i < n; ++i) {
            if ((int)tr.depth[cur] + 1 >= strata::ink::kInkMaxTreeDepth) break;
            int nx = -1;
            for (int j = cur + 1; j < tr.M; ++j) {
                if (tr.parent[j] == cur && tr.tok[j] == lkp_tok_[i]) { nx = j; break; }
            }
            if (nx < 0) {
                if (tr.M >= cap) break;
                nx = tr.M++;
                tr.tok[nx] = lkp_tok_[i];
                tr.parent[nx] = (int8_t)cur;
                tr.depth[nx] = (uint8_t)(tr.depth[cur] + 1);
            }
            node[used++] = nx;
            cur = nx;
        }
        tr.build();
        return used;
    }
    int tree_snap_p0_ = 0;
    int tree_snap_M_ = 0;
    int32_t tree_snap_path_[strata::ink::kInkMaxTree] = {};
    // ink/b1 state (used only behind its switches)
    int ink_b1_vc_n_ = 0;                 // VC checks made
    int ink_b1_ctl_plain_pos_ = -1;       // CTL: the anchor of this step's plain word (dspark_draft returns 0 there)
    unsigned long long ink_b1_rc_last_ = 0;
    ink_trace::B1Ctl ink_b1_ctl_;
};

std::unique_ptr<InkBackend> make_cuda_backend() {
    return std::make_unique<InkCudaBackend>();
}

}  // namespace ink2
