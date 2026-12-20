// engine/src/inkling2/ink_backend.h - Pluggable Backend ABI for strata-inkling (CPU / CUDA)
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <functional>   // U-B3a-4 fix: the queue probe
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ink_batch.h"
#include "ink_manifest.h"
#include "../one/core/one_family.hpp"   // strata_fam_expert_row
#include "../one/core/one_parked.hpp"   // strata::one::serve::ParkedState (HOST-I: one type, the core one)

namespace ink2 {

struct ImageRec;  // defined in ink_vision.h

struct BackendOpts {
    int max_ctx = 32768;
    int parallel = 1;            // 1..64 concurrent slots
    int chunk = 512;
    int gpu_index = 0;
    int gpus = 1;                // 1..4 (--gpus 2 / --gpus 0,1 / --layer-split auto)
    std::vector<int> gpu_ids;    // optional explicit GPU ordinals (--gpus 0,1 / --devices 0,1 / IK2_GPUS)
    double ep_split = 0.5;       // GPU 1 expert share in (0, 1) (--ep-split / IK2_EP_SPLIT)
    std::string layer_split;     // "", "auto", or "K1,K2,..." (2..4 GPUs pipeline layer split, zero duplicated KV/experts!)
    int vram_reserve_mib = -1;   // >= 0 reserves N MiB free VRAM & activates hybrid offload (#6520)
    int cpu_threads = 0;         // > 0 activates CUDA-Graph mapped-memory doorbell NUMA CPU expert pool (#6520)
    int threads = 0;             // 0 = auto
    double vram_experts_gb = -1.0; // <0 = auto (3x loop-weighted vram_load_order!)
    double ram_experts_gb = -1.0;  // <0 = auto, 0 = GPU+SSD only (bounded 1-2 GiB DMA ring, 0 host arena)
    bool ssd_experts = false;      // first-class GPU+SSD / CPU+SSD direct NVMe streaming mode
    KvDtype kv_dtype = KvDtype::FP16;
    bool kv_dtype_auto = true;   // default lossless FP16; Host KV Offload handles VRAM capacity (#552)
    std::string kv_offload = "auto"; // "auto" | "on" | "off" (zero-copy mapped pinned host global KV spill)
    bool enable_dspark = true;
    std::string dspark_path;     // optional external mtp.safetensors or dspark-*.gguf
    std::string vision_path;
    bool core_expert_pool = false;   // true when core one_main owns VmmPool (skip duplicate init in backend)
};

struct BackendStats {
    size_t vram_experts_loaded = 0;
    size_t ram_experts_loaded = 0;
    size_t total_experts = 0;
    size_t vram_used_bytes = 0;
    size_t vram_total_bytes = 0;
    int active_slots = 0;
    int max_slots = 1;
    KvDtype kv_dtype = KvDtype::FP16;
};

// one/b1f (d5026839f kv_reachable_tokens gate): the reach is asked only when the K/V is in virtual memory (pool on), --kv-offload is off and no position is on the host.
// Else 0 = no limit: the pool unset (kv_vmm false) is the parent run.
inline bool kv_reach_asked(bool kv_vmm, int kv_offload_mode, int kv_host_ctx) { return kv_vmm && kv_offload_mode < 0 && kv_host_ctx <= 0; }
// one/b1f (d5026839f ink_serve.h): a prompt at or above the reach the card holds now is refused at the start with this text. reach <= 0 = no limit = never refused.
inline bool kv_prompt_refusal(int prompt_len, int reach, std::string& err) {
    if (reach <= 0 || prompt_len < reach) return false;
    err = "prompt of " + std::to_string(prompt_len) + " tokens does not fit: this card holds " + std::to_string(reach) + " tokens of context right now (the video memory that is free "
          "has shrunk since the start; close the other program that uses the card, use --kv-offload auto to keep the rest in host RAM, or start with a smaller --max-context)";
    return true;
}

class InkBackend {
public:
    virtual ~InkBackend() = default;

    virtual const char* backend_name() const noexcept = 0;
    virtual std::string device_info() const = 0;
    virtual BackendStats stats() const = 0;
    virtual int effective_max_ctx() const { return 0; }
    // one/b1f (d5026839f #6770): the context (tokens, one slot) the card can hold NOW: what is mapped plus what the free video memory and the pool tail still take
    // (CUDA, K/V in virtual memory, --kv-offload off). 0 = no such limit (every other backend, and the CUDA backend with the pool unset: the parent run).
    virtual int kv_reachable_tokens() { return 0; }
    // U2 (RULING-GENERATE-ILOOP.md 2.2, kv_slot_bytes): the bytes of ONE more context position on this card. 0 = not known.
    // The CUDA backend has a member of the same name and signature (ink_cuda_backend.cu:100): it overrides this call.
    virtual size_t kv_bytes_per_position() const { return 0; }

    // Load Section 1 trunk + DSpark + 3x loop-weighted Section 4 experts into device/host memory
    virtual bool init(const InkModelFile& model, const BackendOpts& opts, std::string& err) = 0;

    // Slot lifecycle (0 <= slot < opts.parallel)
    virtual bool alloc_slot(int slot, int max_ctx, KvDtype kv_dtype, std::string& err) = 0;
    virtual void free_slot(int slot) = 0;
    virtual void reset_slot(int slot) = 0;
    // Speculative rollback: restore KV + ShortConv state to `keep_len` (requires snapshot taken before verify!)
    virtual void snapshot_slot(int slot) = 0;
    virtual void rollback_slot(int slot, int keep_len) = 0;

    // Optional prompt-end conversation checkpoint (#6627): saves/restores SWA KV + ShortConv + DSpark state at `seq_len`
    // so multi-turn chats and exact repeats reuse the cached prompt even when hidden thinking or trailing tokens diverge.
    virtual bool save_prompt_checkpoint(int slot, int seq_len) {
        (void)slot; (void)seq_len;
        return false;
    }
    virtual bool restore_prompt_checkpoint(int slot, int seq_len) {
        (void)slot; (void)seq_len;
        return false;
    }

    // one/conv (UB-T3, B3b; port of upstream 21699a4c0 + efafdee95): park a slot's conversation in host RAM before another request overwrites it, and put it back.
    // park_slot(slot, seq_len) takes the slot's valid prompt-end checkpoint at `seq_len` and COPIES the global K/V of [0, seq_len) out (null: the backend cannot).
    // unpark_slot writes it back and restores the checkpoint (false: the state of the slot is not defined; the caller resets the slot and reads from the start).
    // serialize / parked_from_bytes / conversation_identity: the same state as bytes for the disk layer. Defaults = cannot: no park, no file.
    // A backend with the hooks (the CUDA backend, one GPU) is a separate unit: until then every backend answers cannot and the serve loop runs its parent lines.
    using ParkedState = strata::one::serve::ParkedState;   // the core type: bytes() and serialize() (false = cannot be written)
    virtual std::unique_ptr<ParkedState> parked_from_bytes(const uint8_t* p, size_t n) { (void)p; (void)n; return nullptr; }
    // What the bytes of a parked state mean on THIS backend (K/V type and layout, window, drafter state). "" = this load cannot export a conversation.
    virtual std::string conversation_identity() const { return std::string(); }
    virtual bool can_park() const { return false; }
    virtual std::unique_ptr<ParkedState> park_slot(int slot, int seq_len) { (void)slot; (void)seq_len; return nullptr; }
    virtual bool can_unpark_slot(int slot, int seq_len, const ParkedState& st) const { (void)slot; (void)seq_len; (void)st; return true; }
    virtual bool unpark_slot(int slot, int seq_len, ParkedState& st) { (void)slot; (void)seq_len; (void)st; return false; }

    // Returns true when the on-device DSpark drafter is initialized and ready to serve drafts (#6633).
    virtual bool dspark_ready() const { return false; }
    // The fused step uses the loaded DFlash2 tree while classic DSpark is on hold.
    virtual bool df2_ready() const { return false; }

    // Batched 48-visit forward across 1..64 active slots!
    // logits_out: [batch.count_logits(), vocab_unpadded] FP32 (already softcapped by 30*tanh(z/30) and sliced to 200058).
    virtual bool forward_batch(
        const StepBatch& batch,
        float* logits_out,
        TapCapture* taps_out,
        std::string& err) = 0;

    // On-device DSpark Block-8 Recurrent Markov drafting for one slot.
    // Returns number of drafted tokens (0..max_draft, typically up to 7); returns 0 if unavailable/disabled.
    virtual int dspark_draft(
        int slot,
        int32_t anchor_tok,
        int anchor_pos,
        int max_draft,
        int32_t* out_draft_ids,
        std::string& err) {
        (void)slot; (void)anchor_tok; (void)anchor_pos; (void)max_draft; (void)out_draft_ids; (void)err;
        return 0;
    }

    // Optional fused on-device greedy speculative step (W=4 Adaptive Beam Tree + zero-logits-D2H verify + commit).
    // Returns n_emit in 1..min(8, max_emit) on success, 0 to fall back to dspark_draft + forward_batch, or -1 on error.
    virtual int dspark_spec_step_greedy(
        int slot,
        int32_t anchor_tok,
        int anchor_pos,
        int max_emit,
        int32_t* out_emitted,
        int* out_drafted,
        std::string& err) {
        (void)slot; (void)anchor_tok; (void)anchor_pos; (void)max_emit;
        (void)out_emitted; (void)out_drafted; (void)err;
        return 0;
    }
    // ink/dpsser: make the drafter context of this slot the live one (INK_DPSSER=1; a no-op for the other backends).
    virtual void dpsser_bind(int slot) { (void)slot; }
    // ink/lkp: the result of the last fused step: offer tokens in the tree (used) and accepted offer tokens (acc).
    virtual void lkp_result(int* used, int* acc) { if (used) *used = 0; if (acc) *acc = 0; }
    // ink/h1: the serve asks for the card argmax of the next forward_batch (on = every logits row is greedy, no penalties);
    // h1_get gives row i of that step (false: no H1 row, the serve reads the logits). Default: no H1 (HIP, Metal, CPU).
    virtual void h1_set(bool on) { (void)on; }
    virtual bool h1_get(int i, int32_t* tok, bool* finite) const { (void)i; (void)tok; (void)finite; return false; }
    // ink/df2w: the prompt end of a reading slot (the DFlash2 read ingest skips the rows that no draft reads). Default: nothing.
    virtual void df2_read_end(int slot, int end) { (void)slot; (void)end; }
    // ink/swapdr (INK_SWAP=1): live drafter swap; default unsupported on non-CUDA backends
    virtual bool swap_drafter(const std::string& path, const std::string& sha256, double drain_ms, double sha_ms,
                              std::string& out_id, std::string& err) {
        (void)path; (void)sha256; (void)drain_ms; (void)sha_ms; (void)out_id;
        err = "swap_drafter not supported by this backend";
        return false;
    }
    virtual void pfm_read_hint(int slot, int rem_tokens) { (void)slot; (void)rem_tokens; }   // ink/pfm
    // ink/msf: multisession forest verify step (default off / no-op for non-CUDA backends)
    struct InkForestReq {
        int slot = 0;
        int32_t anchor_tok = 0;
        int anchor_pos = 0;
        int max_emit = 1;
    };
    struct InkForestOut {
        int slot = 0;
        int n_emit = 0;
        int drafted = 0;
        int32_t emitted[16] = {};
    };
    virtual bool msf_active() const { return false; }
    // U-B3a-4 fix (review, MAJOR 3): the source of queue_depth for the live card reserve rule. The serve loop gives a probe that returns the number of request lines that wait in the input queue now; the
    // backend asks it at each session close (a promote runs only when it gives 0). Default = the backend keeps no probe (queue_depth 0).
    virtual void set_queue_probe(std::function<int()> probe) { (void)probe; }
    virtual bool msf_is_resident(int /*slot*/) const { return true; }   // ink/msf2: true if logical slot is resident on card
    // ink/swapmod (INK_SWAP_MODEL=1): explicit teardown before opening a new quant file (prevents old+new VRAM overlap)
    virtual void unload_model() {}
    // FIX-HSINK-86MIB: device context reset invoked strictly AFTER core VmmPools release.
    virtual void reset_device() {}
    virtual bool vram_free_mib(double* out_free_mib, double* out_total_mib) const {
        if (out_free_mib) *out_free_mib = 0.0;
        if (out_total_mib) *out_total_mib = 0.0;
        return false;
    }
    // ID3-REH-DIAG: the card budget of the live reserve rule, for the admit of the one core (one_admit::AdmitIn v_clean_b, free_b, slabs). v_clean_b: the clean card budget V_clean (DYNRES-DESIGN.md 2.4); the runtime
    // memory that came after its anchor (lazy modules, scratch) counts INSIDE the reserve, not on top of it. free_b: the free VRAM now. slab_b: the bytes of the resident slabs, coldest first, that the backend demotes
    // itself before a step (the work hook). false: the backend runs no live reserve rule; the caller uses the free VRAM.
    virtual bool reserve_budget(int64_t* v_clean_b, int64_t* free_b, std::vector<int64_t>* slab_b) const { (void)v_clean_b; (void)free_b; (void)slab_b; return false; }
    virtual void df2_bind_slot(int slot) { (void)slot; }
    virtual bool df2_slot_ready(int slot, int anchor_pos) { (void)slot; (void)anchor_pos; return false; }
    virtual int msf_forest_step_greedy(const InkForestReq* reqs, int n_reqs, InkForestOut* out, std::string& err) {
        (void)reqs; (void)n_reqs; (void)out; (void)err;
        return 0;
    }

    // Optional GPU Vision ViT encoder: returns true if encoded on device, false to fall back to CPU ViT.
    virtual bool encode_image(const ImageRec& img, std::vector<float>& out_embeds, std::string& err) {
        (void)img; (void)out_embeds; (void)err;
        return false;
    }

    // Optional expert port for core Mover (one/core/one_mover.hpp): default unsupported (experts stays NULL).
    struct ExpertPort {
        const strata_fam_expert_row* rows = nullptr;
        int n_rows = 0;
        std::function<void()> sync;
        std::function<bool(uint64_t, uint64_t, uint32_t)> d2d_swap;
        std::function<bool(int, uint64_t, uint32_t)> h2d_reload;
        std::function<void(const int*, int, const int*, const uint64_t*, int)> publish;
        std::function<void(const int*, const uint64_t*, int)> restore_publish;
        std::function<void(void*)> set_base;
        bool ok() const { return rows != nullptr && n_rows > 0 && sync && h2d_reload && publish && restore_publish; }
    };
    virtual bool expert_port(ExpertPort& out) { (void)out; return false; }

    // Optional KV boundary & quant port (GAP 5, non-paged KV): default unsupported (fam->kv_ops stays NULL).
    struct KvOpsPort {
        std::function<int(int64_t, int)> on_step;
        std::function<void(int, int)> on_reset;
        std::function<void(int, int64_t)> note_pos;
        std::function<void(int)> read_hint;
        std::function<int(int64_t (*)(void*, int64_t), int64_t (*)(void*, uint64_t), int64_t (*)(void*, int), void*)> set_pool_hooks;   // 0 = taken; not 0 = refused
        std::function<bool()> armed;   // FIX-INK-POOL17 item 3: true while the E2 of the family is armed (it holds the pool hooks)
        bool ok() const { return on_step && on_reset; }
    };
    virtual bool kv_ops_port(KvOpsPort& out) { (void)out; return false; }

    // Verify Section 5 selfcheck / golden ops parity on this backend
    virtual bool selfcheck(std::string& err) = 0;
};

// Factory functions (CPU always built; GPU backends plug in via CMake compile definitions!)
std::unique_ptr<InkBackend> make_cpu_backend();

#ifdef INKLING_ENABLE_CUDA
std::unique_ptr<InkBackend> make_cuda_backend();
#endif
#ifdef INKLING_ENABLE_EP_CUDA
std::unique_ptr<InkBackend> make_ep_cuda_backend();
#endif

inline std::unique_ptr<InkBackend> make_default_backend(bool force_cpu = false, const BackendOpts* opts = nullptr) {
    (void)opts;
    if (!force_cpu) {
#ifdef INKLING_ENABLE_CUDA
        // Primary InkCudaBackend natively supports .strata, .gguf, safetensors, FP16/FP8/K8V8/K8V4 KV,
        // hybrid offload + GPU+SSD streaming, Dual-GPU EP, AND multi-GPU --layer-split!
        return make_cuda_backend();
#elif defined(INKLING_ENABLE_EP_CUDA)
        return make_ep_cuda_backend();
#endif
    }
    return make_cpu_backend();
}

}  // namespace ink2
