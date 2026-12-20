// core/one_pxc.cuh - GAP-PXCW (lever PXC-W): the kernels and the host object of the card stage of tier-1 expert bodies. ASD-STE100. nvcc only (not compiled on the desk).
// The rules are in core/one_pxc.hpp (one implementation, host-tested). This file holds the launches and the memory.
// Reuse: the slot plan is one_stage::fixed_plan of core/one_stage_ring.hpp (the T1STAGE shape, nslots slots of pad256(max body));
//        the VRAM floor rule is the rule of t1s_get (ink_hybrid.cuh): free >= need + the E2 floor; the card room is charged to the E2 plan
//        through PlanIn.stage_b (core/one_place.hpp:737), as for the T1STAGE buffers.
// Why a copy KERNEL and not one_dev_copy_h2d: the write step runs inside a captured CUDA graph, and the copy source depends on the picks of the
// step (PXC-NOTES.md section 2). A host cudaMemcpyAsync in a graph has a fixed source. The kernels below have fixed pointers (the directory,
// the slots, the tables); only the directory contents change. Thus the graphs stay valid (as tier 1 today, ink_e2.cuh:7-8).
// Class A: a staged entry points at a card copy of the same body bytes; the GEMV kernels and their sums do not change.
// Unset STRATA_ONE_PXCW: on() is false; the hook and the E2 adapter return before any CUDA call (no allocation, no launch, no line).
// The host jobs (CORE-REDESIGN-14dec section 10.4) have their own slots (alloc_host) and do not use the switch. The 3 steps of a visit: ask_visit (a),
// pull (d), close_visit (f). The mover drop is on_publish (Mover::stage_drop). Caller of the exact lane (U6): exact_visit and exact_close of one_pxc_exact_g() (Inkling2, single-visit form). Caller of the host jobs (E8): the window path of Inkling2 (M 2 to 16) through host_arm, host_visit and host_close of one_pxc_g() (the host-driven form: ask_visit, the answer host_serve, pull, close_visit). The card driven form (U7, Qwen4): no caller yet.
#pragma once
#include <cuda_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "one_pxc.hpp"
#include "../core/one_stage_ring.hpp"

namespace one_pxc {

constexpr int kCopyThreads = 256;

#ifdef __CUDACC__   // HS-3: the kernels exist only for nvcc. A host build (g++ and swapstub/cuda_runtime.h, e2/SWAP-INK.sh) calls the same ONE_PXC_HD functions in the #else branches of the launches below.
template <class E>
__global__ void __launch_bounds__(128) k_one_pxc_plan(View v, E* const* tabs, int layer, int ne, const int32_t* active, const int32_t* nact,
                                                       unsigned t1, int nslots, uint64_t slot_bytes, int form, bool use_smem,   // one/pxcw-e2p: form
                                                       Ask* ask, unsigned t_host, const int32_t* rows) {   // step a of the token driver: ask != nullptr
    extern __shared__ uint8_t smem[];
    int32_t* s_tag = reinterpret_cast<int32_t*>(smem);
    uint32_t* s_stamp = reinterpret_cast<uint32_t*>(s_tag + nslots);
    if (use_smem) {
        for (int s = threadIdx.x; s < nslots; s += blockDim.x) { s_tag[s] = v.tag[s]; s_stamp[s] = v.stamp[s]; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        View lv = v;
        if (use_smem) {
            lv.tag = s_tag;
            lv.stamp = s_stamp;
        }
        int na = *nact;
        if (na > ne) na = ne;
        (void)plan_call(lv, tabs, layer, ne, active, na, t1, nslots, slot_bytes, form, ask, t_host, rows);   // one/pxcw-e2p
    }
    __syncthreads();
    if (use_smem) {
        for (int s = threadIdx.x; s < nslots; s += blockDim.x) { v.tag[s] = s_tag[s]; v.stamp[s] = s_stamp[s]; }
    }
}

static __global__ void __launch_bounds__(kCopyThreads) k_one_pxc_copy(uint8_t* base, View v, uint64_t slot_off0, uint64_t slot_bytes, const uint8_t* src_base = nullptr) {
    copy_part(base, v, slot_off0, slot_bytes, static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), static_cast<int>(threadIdx.x),
              static_cast<int>(blockDim.x), src_base);
}

// U6: the exact lane (the single-visit form): step a (plan, save the entries, write them) and step f (give them back). One thread: 8 picks.
template <class E>
__global__ void k_one_pxc_exact_plan(View v, ExactSave<E>* sv, E* const* tabs, int layer, int ne, const int32_t* picks, int npick, unsigned t_cold, unsigned t_card, int nslots,
                                      uint64_t slot_off0, uint64_t slot_bytes) {
    if (threadIdx.x == 0 && blockIdx.x == 0) (void)exact_plan(v, sv, tabs, layer, ne, picks, npick, t_cold, t_card, nslots, slot_off0, slot_bytes);
}
template <class E>
__global__ void k_one_pxc_exact_give(View v, ExactSave<E>* sv, E* const* tabs, int ne, int nslots) {
    if (threadIdx.x == 0 && blockIdx.x == 0) exact_give(v, sv, tabs, ne, nslots);
}

template <class E>
__global__ void k_one_pxc_commit(View v, E* const* tabs, int ne, uint64_t slot_off0, uint64_t slot_bytes) {
    if (threadIdx.x == 0 && blockIdx.x == 0) commit(v, tabs, ne, slot_off0, slot_bytes);
}

static __global__ void k_one_pxc_drop(View v, int layer, int ne, int nslots) {
    if (threadIdx.x == 0 && blockIdx.x == 0) (void)drop_layer(v, layer, ne, nslots);
}

template <class E>
__global__ void k_one_pxc_restore(View v, E* const* tabs, int ne, int nslots, uint64_t mask) {
    if (threadIdx.x == 0 && blockIdx.x == 0) (void)restore_all(v, tabs, ne, nslots, mask);
}

static __global__ void k_one_pxc_close(View v) {   // step f: the visit that step a opened ends
    if (threadIdx.x == 0 && blockIdx.x == 0) visit_close(v);
}

// The host jobs of a visit into the host slots: one part a block (pull_part). The grid is at most one block a multiprocessor: a block spins on the flags.
static __global__ void __launch_bounds__(kCopyThreads) k_one_pxc_pull(Ask* a, uint32_t* dflag, uint8_t* slot0, uint64_t slot_bytes, Mats m, int nhost) {
    __shared__ PullShared sh;
    pull_part(a, dflag, &sh, slot0, slot_bytes, m, nhost, static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), static_cast<int>(threadIdx.x),
              static_cast<int>(blockDim.x));
}
#else
// The host form of the 3 kernels plan, copy and commit: one block, one thread (the same call as the host run of e4/SLOTS.sh). The kernel keeps a copy of the tags in shared memory: the host works on the directory.
template <class E>
inline void host_plan_copy_commit(const View& vw, E* const* tabs, int layer, int ne, const int32_t* active, const int32_t* nact, unsigned t1, int nslots, const one_stage::Plan& plan,
                                  uint8_t* sec4, uint64_t off0, int form, Ask* ask, unsigned t_host, const int32_t* rows) {
    const int na = *nact > ne ? ne : *nact;
    (void)plan_call(vw, tabs, layer, ne, active, na, t1, nslots, plan.slot_bytes, form, ask, t_host, rows);
    copy_part(sec4, vw, off0, plan.slot_bytes, 0, 1, 0, 1);
    commit(vw, tabs, ne, off0, plan.slot_bytes);
}
#endif

// HS-3 fix 2 (S1): the number of stages that hold memory (the code-1 stage or the host slots). A read of it makes no CUDA call. alloc_host does not use the switch STRATA_ONE_PXCW (see the top), so a host stage can live
// with the switch unset: the release in free_all of the hybrid asks any_live() and not on().
inline std::atomic<int>& live_stages() { static std::atomic<int> n{0}; return n; }
inline bool any_live() { return live_stages().load() > 0; }

// The host object: one for each card (one_pxc_g()). The members of the code-1 slots return at once when on() is false.
struct Stage {
    bool ready = false;
    bool noroom_said = false;
    bool counted = false;   // this stage is in live_stages() (it holds the code-1 stage or the host slots)
    bool plan_smem = false;
    int nslots = 0, nl = 0, ne = 0;
    one_stage::Plan plan{};
    uint8_t* sec4 = nullptr;
    uint8_t* slots = nullptr;
    void* dir = nullptr;
    void** tabs_dev = nullptr;
    std::vector<const void*> tabs_h;
    std::vector<uint8_t> mask;
    View v{};
    uint64_t off0 = 0;
    int32_t* pre_list = nullptr;           // one/pxcw-e2ppre: [nl * (ne + 1)]
    cudaStream_t pre_st = nullptr;         // one/pxcw-e2ppre: the side stream
    cudaEvent_t pre_ev0 = nullptr, pre_ev1 = nullptr;
    // The host slots (rule P3): no directory, no tag, no stamp. ask is mapped pinned host memory, ask_d its card address.
    int nhost = 0, pull_grid = 0;
    uint8_t* host_slots = nullptr;
    uint64_t host_bytes = 0;
    uint32_t* dflag = nullptr;
    Ask* ask = nullptr;
    Ask* ask_d = nullptr;
    // E8 (the host-driven visit of the window path): the jobs and the failed reads of the open visit, and the one try to make the host set (host_arm).
    int host_na = 0, host_bad = 0;
    bool host_tried = false;
    unsigned long long host_visits = 0, host_jobs = 0;   // the visits with jobs and the jobs of host_visit (the STATE line of report())
    // U6 (the exact lane of Inkling2, the single-visit form): the visit record on the card, the fault word (mapped pinned host memory, card address efault_d), the base of the cold bodies (the
    // pinned arena; the table offsets of a cold body are relative to it) and the body sizes that the pool wrote (body_host; flush_body sends them to the directory).
    void* esave = nullptr;
    uint32_t* efault = nullptr;
    uint32_t* efault_d = nullptr;
    const uint8_t* src_base = nullptr;
    std::vector<uint32_t> body_host;
    bool body_dirty = false;

    static int copy_blocks() {
        const int cb = static_cast<int>(one_row("pair.pxc.copy_blocks"));
        return cb >= 1 ? cb : 1;
    }

    void note_live() {   // the stage holds memory: ready (alloc) or nhost > 0 (alloc_host). Called at the end of each call that makes or frees memory.
        const bool now = ready || nhost > 0;
        if (now == counted) return;
        counted = now;
        if (now) ++live_stages(); else --live_stages();
    }

    // n = max_stage x the largest count of open visits, at most kMaxJobs; each slot pad256(max body). Returns the slots made: 0 = no room (one
    // NOROOM line) or a fault. The caller takes the count as max_stage.
    int alloc_host(int n, size_t max_exp, long long floor_b) {
        release_host();
        if (n <= 0) return 0;
        if (n > kMaxJobs) n = kMaxJobs;
        const one_stage::Plan p = one_stage::fixed_plan(n, max_exp, 0);
        const size_t need = p.bytes() + static_cast<size_t>(kPullWords) * sizeof(uint32_t);
        size_t vf = 0, vt = 0;
        if (cudaMemGetInfo(&vf, &vt) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        if (static_cast<long long>(vf) < static_cast<long long>(need) + floor_b) {
            std::fprintf(stderr, "[one-pxcw] {\"tp\":\"NOROOM\",\"why\":\"host\",\"free_mib\":%.1f,\"need_mib\":%.1f,\"floor_mib\":%.1f}\n", vf / 1048576.0,
                         need / 1048576.0, floor_b / 1048576.0);
            return 0;
        }
        int dev = 0, sm = 0;
        bool ok = cudaMalloc(reinterpret_cast<void**>(&host_slots), p.bytes()) == cudaSuccess;
        ok = ok && cudaMalloc(reinterpret_cast<void**>(&dflag), static_cast<size_t>(kPullWords) * sizeof(uint32_t)) == cudaSuccess;
        ok = ok && cudaMemset(dflag, 0, static_cast<size_t>(kPullWords) * sizeof(uint32_t)) == cudaSuccess;
        ok = ok && cudaHostAlloc(reinterpret_cast<void**>(&ask), sizeof(Ask), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess;
        if (ok) std::memset(ask, 0, sizeof(Ask));
        ok = ok && cudaHostGetDevicePointer(reinterpret_cast<void**>(&ask_d), ask, 0) == cudaSuccess;
        ok = ok && cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess;
        if (!ok) {
            (void)cudaGetLastError();
            release_host();
            std::fprintf(stderr, "[one-pxcw] {\"tp\":\"FAULT\",\"why\":\"cudaMalloc or the ask record failed: no host slot\"}\n");
            return 0;
        }
        const int cb = copy_blocks();
        pull_grid = sm > 0 && sm < cb ? sm : cb;
        nhost = n;
        host_bytes = p.slot_bytes;
        note_live();
        std::fprintf(stderr, "[one-pxcw] {\"tp\":\"STATE\",\"why\":\"host\",\"slots\":%d,\"slot_mib\":%.2f,\"card_mib\":%.1f}\n", nhost,
                     p.slot_bytes / 1048576.0, need / 1048576.0);
        return nhost;
    }
    void release_host() {
        if (host_slots) cudaFree(host_slots);
        if (dflag) cudaFree(dflag);
        if (ask) cudaFreeHost(ask);
        host_slots = nullptr;
        dflag = nullptr;
        ask = nullptr;
        ask_d = nullptr;
        nhost = 0;
        pull_grid = 0;    // HS-3 (B1): a released host stage leaves no grid and no slot size behind (pull returns at nhost 0; the next alloc_host sets both)
        host_bytes = 0;
        note_live();
    }
    // Step a of the token driver, for layer il: the card stages the code-1 bodies (tier t1), asks the host jobs (tier t_host, rows[e] rows) and opens a visit.
    // Needs the code-1 stage (ready) and the host slots (nhost > 0): else no ask is written and the caller must not pull.
    template <class E>
    bool ask_visit(cudaStream_t st, int il, const int32_t* active, const int32_t* nact, const int32_t* rows, unsigned t1, unsigned t_host) {
        if (!ready || nhost == 0 || il < 0 || il >= nl) return false;
        E* const* tabs = reinterpret_cast<E* const*>(tabs_dev);
#ifdef __CUDACC__
        const size_t smem_b = plan_smem ? static_cast<size_t>(nslots) * (sizeof(int32_t) + sizeof(uint32_t)) : 0;
        k_one_pxc_plan<E><<<1, 128, smem_b, st>>>(v, tabs, il, ne, active, nact, t1, nslots, plan.slot_bytes, form_env(), plan_smem, ask_d, t_host, rows);
        k_one_pxc_copy<<<copy_blocks(), kCopyThreads, 0, st>>>(sec4, v, off0, plan.slot_bytes);
        k_one_pxc_commit<E><<<1, 32, 0, st>>>(v, tabs, ne, off0, plan.slot_bytes);
#else
        (void)st;
        host_plan_copy_commit<E>(v, tabs, il, ne, active, nact, t1, nslots, plan, sec4, off0, form_env(), ask_d, t_host, rows);
#endif
        return true;
    }
    // Step d of the token driver: the host jobs of the visit into the host slots. Fixed arguments (a captured graph keeps them); mats = this layer.
    void pull(cudaStream_t st, const Mats& mats) {
        if (nhost == 0) return;
#ifdef __CUDACC__
        k_one_pxc_pull<<<pull_grid, kCopyThreads, 0, st>>>(ask_d, dflag, host_slots, host_bytes, mats, nhost);
#else
        (void)st;
        PullShared sh{};
        pull_part(ask_d, dflag, &sh, host_slots, host_bytes, mats, nhost, 0, 1, 0, 1);   // one block of one thread: the part 0 of 1 (the same call as e4/SLOTS.sh)
#endif
    }
    // Step f: the visit that ask_visit opened ends (its code-1 slots can be victims again).
    void close_visit(cudaStream_t st) {
        if (!ready) return;
#ifdef __CUDACC__
        k_one_pxc_close<<<1, 1, 0, st>>>(v);
#else
        (void)st;
        visit_close(v);
#endif
    }

    // ---- E8 (U6-WINDOW): the host-job step for a HOST-DRIVEN visit: the window path of Inkling2 (M 2 to 16). The host knows the picks (it has the list), so it gives the experts of the wave to the plan kernel
    // through the ask record (win_act: mapped pinned memory), the card plans (step a: ask_visit), the host answers (step c: host_serve), the card pulls job i into host slot i (step d: pull), the caller
    // computes from the host slots, and host_close ends the visit (step f). These are the 3 steps of the token driver (ask_visit, pull, close_visit) with the answer of the host in the middle: no second loop.
    // Needs the code-1 stage (ready: its directory and its open-visit count) and the host set (nhost > 0).
    bool host_armed() const { return ready && nhost > 0 && ask != nullptr; }
    // Makes the host set one time (n slots of the largest body, a family value). false: the code-1 stage is not ready, or the set could not be made (one NOROOM or FAULT line). Later calls do nothing.
    bool host_arm(size_t max_exp, int n) {
        if (host_armed()) return true;
        if (!ready || host_tried || max_exp == 0) return false;
        host_tried = true;
        return alloc_host(n, max_exp, 0) > 0;
    }
    bool owns_table(int il, const void* experts) const { return ready && il >= 0 && il < nl && tabs_h[static_cast<size_t>(il)] == experts; }
    uint8_t* host_base() const { return host_slots; }          // the card base of the host slots: the table entries of a host job are relative to it (slot j at j * host_slot_bytes())
    uint64_t host_slot_bytes() const { return host_bytes; }
    // The wave: n experts of the layer il (all of the tier t_host in the layer table); job j = expert j. Returns the jobs (>= 0): the visit is OPEN, the bodies are on their way to the host slots in stream
    // order on st, and the caller must call host_close. -1: the visit is refused or failed and is already closed (a fault is counted unless the set is not armed).
    // src_of(key, &bytes): the pinned source of the body of key (layer * ne + expert), nullptr = the read failed (the close gives -1).
    template <class E, class Src>
    int host_visit(cudaStream_t st, int il, const int32_t* experts, int n, unsigned t1, unsigned t_host, Src src_of) {
        if (!host_armed()) return -1;
        if (n < 0 || n > nhost || il < 0 || il >= nl) {
            fault_note("a host-job visit with more experts than host slots, or a layer that the stage does not know");
            return -1;
        }
        for (int i = 0; i < n; ++i) ask->win_act[i] = experts[i];
        ask->win_nact = n;
        const uint8_t* ab = reinterpret_cast<const uint8_t*>(ask_d);
        if (!ask_visit<E>(st, il, reinterpret_cast<const int32_t*>(ab + offsetof(Ask, win_act)), reinterpret_cast<const int32_t*>(ab + offsetof(Ask, win_nact)), nullptr, t1, t_host)) return -1;
        host_na = 0;
        host_bad = 0;
        if (cudaStreamSynchronize(st) != cudaSuccess) {   // the host waits for step a on the stream of the visit only (no device sync): the ask list is complete when the plan kernel ended (the window path is host driven and is not in a graph)
            (void)cudaGetLastError();
            fault_note("the plan of a host-job visit did not end");
            close_visit(st);
            return -1;
        }
        const int na = ask->n_ask;
        bool same = na == n;   // the card plan must give back the wave, in its order: job j = slot j = expert j
        for (int j = 0; same && j < n; ++j) same = ask->ask_key[j] == il * ne + experts[j];
        if (!same) {
            fault_note("the card plan did not ask the experts of the wave in its order (an expert is not of the host tier): no pull");
            close_visit(st);
            return -1;
        }
        if (na == 0) return 0;
        host_na = na;
        host_bad = host_serve(ask, nhost, src_of);
        pull(st, Mats{});
        ++host_visits;   // the proof on the card: the STATE line of report() carries these 2 counts
        host_jobs += static_cast<unsigned long long>(na);
        return na;
    }
    // After the compute of the wave: the host waits for the card, then the visit closes. 0 = every job was read and copied; -1 = a read failed or a job was not copied (one fault is counted).
    int host_close(cudaStream_t st) {
        if (!host_armed()) return 0;
        int rc = host_bad > 0 ? -1 : 0;
        if (cudaStreamSynchronize(st) != cudaSuccess) { (void)cudaGetLastError(); rc = -1; }   // the compute of the wave and the pull are on st: no device sync
        if (host_na > 0 && flag_get(&ask->failed) == flag_get(&ask->asked)) rc = -1;   // the PULL of this visit failed (a bad read, a bad count, a matrix past the slot)
        if (rc != 0) fault_note("a cold expert read failed for a host job of a window visit: the step result is not valid");
        host_na = 0;
        host_bad = 0;
        close_visit(st);
        return rc;
    }

    // The mover calls this before each publish and restore_publish (core/one_mover.hpp, Mover::stage_drop; ctx = this object): the staged entries of the
    // layers of the keys get their arena offsets back and their slots are free; then the family writes its entries (design 10.4 rule 7).
    template <class E>
    static void on_publish(void* ctx, const int* keys, int n) {
        Stage& s = *static_cast<Stage*>(ctx);
        const uint64_t mask = s.ready ? layer_mask(keys, n, s.ne) : 0ull;
        if (mask == 0ull) return;
#ifdef __CUDACC__
        k_one_pxc_restore<E><<<1, 1>>>(s.v, reinterpret_cast<E* const*>(s.tabs_dev), s.ne, s.nslots, mask);
#else
        (void)restore_all(s.v, reinterpret_cast<E* const*>(s.tabs_dev), s.ne, s.nslots, mask);
#endif
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "[one-pxcw] {\"tp\":\"FAULT\",\"why\":\"the restore before a table publish failed\"}\n");
        }
    }

    static size_t need_bytes(size_t max_exp, int nkeys, int nl_ = 0, int ne_ = 0, int ns = 0) {   // ns > 0 (U6, the exact stage): that many slots; 0 = the switch
        const int n = ns > 0 ? ns : slots_env();
        if (nl_ <= 0) nl_ = static_cast<int>(one_row("m.num_hidden_layers"));
        if (ne_ <= 0) ne_ = static_cast<int>(one_row("m.n_routed_experts"));
        const int mj = ne_ > 0 ? ne_ : nkeys;
        const int nl_tabs = nl_ > 0 ? nl_ : nkeys;
        const one_stage::Plan p = one_stage::fixed_plan(n, max_exp, 0);
        return p.bytes() + dir_bytes(nkeys, n, mj) + static_cast<size_t>(nl_tabs) * sizeof(void*);
    }

    template <class E>
    bool alloc(E* const* tabs_host, int nl_, int ne_, uint8_t* sec4_, const uint32_t* body_b_host, size_t max_exp, long long floor_b, int ns = 0) {
        const int ns_target = ns > 0 ? ns : slots_env();
        if (nl_ < 1 || ne_ < 1 || ns_target < 1) return false;
        const int nkeys = nl_ * ne_;
        const size_t need = need_bytes(max_exp, nkeys, nl_, ne_, ns);
        size_t vf = 0, vt = 0;
        if (cudaMemGetInfo(&vf, &vt) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        if (static_cast<long long>(vf) < static_cast<long long>(need) + floor_b) {
            if (!noroom_said)
                std::fprintf(stderr, "[one-pxcw] {\"tp\":\"NOROOM\",\"free_mib\":%.1f,\"need_mib\":%.1f,\"floor_mib\":%.1f}\n", vf / 1048576.0,
                             need / 1048576.0, floor_b / 1048576.0);
            noroom_said = true;
            return false;
        }
        nslots = ns > 0 ? ns : slots_env();   // HS-3 fix 2 (S4): the fields are set only after the room check; a refusal leaves them as they were
        nl = nl_;
        ne = ne_;
        plan = one_stage::fixed_plan(nslots, max_exp, 0);
        int dev = 0, max_smem = 0;
        plan_smem = (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlock, dev) == cudaSuccess &&
                     static_cast<size_t>(nslots) * (sizeof(int32_t) + sizeof(uint32_t)) <= static_cast<size_t>(max_smem));
        const size_t db = dir_bytes(nkeys, nslots, ne);
        bool ok = cudaMalloc(reinterpret_cast<void**>(&slots), plan.bytes()) == cudaSuccess;
        ok = ok && cudaMalloc(&dir, db) == cudaSuccess;
        ok = ok && cudaMalloc(reinterpret_cast<void**>(&tabs_dev), static_cast<size_t>(nl) * sizeof(void*)) == cudaSuccess;
        if (ok) {
            v = view_at(dir, nkeys, nslots, ne);
            ok = cudaMemset(dir, 0, db) == cudaSuccess;
            ok = ok && cudaMemset(v.slot_of, 0xFF, static_cast<size_t>(nkeys) * 4) == cudaSuccess;
            ok = ok && cudaMemset(v.tag, 0xFF, static_cast<size_t>(nslots) * 4) == cudaSuccess;
            ok = ok && cudaMemcpy(const_cast<uint32_t*>(v.body_b), body_b_host, static_cast<size_t>(nkeys) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            std::vector<void*> th(static_cast<size_t>(nl), nullptr);
            tabs_h.assign(static_cast<size_t>(nl), nullptr);
            mask.assign(static_cast<size_t>(nl), 0u);
            for (int il = 0; il < nl; ++il) { th[il] = tabs_host[il]; tabs_h[il] = tabs_host[il]; }
            ok = ok && cudaMemcpy(tabs_dev, th.data(), static_cast<size_t>(nl) * sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess;
            if (ok && ns == 0 && form_env() == kFormE2pPre) {   // one/pxcw-e2ppre: other forms allocate nothing more (the exact stage, ns > 0, has no side stream)
                const size_t pb = static_cast<size_t>(nl) * static_cast<size_t>(ne + 1) * sizeof(int32_t);
                ok = cudaMalloc(reinterpret_cast<void**>(&pre_list), pb) == cudaSuccess && cudaMemset(pre_list, 0, pb) == cudaSuccess;
                ok = ok && (pre_st != nullptr || cudaStreamCreateWithFlags(&pre_st, cudaStreamNonBlocking) == cudaSuccess);
                ok = ok && (pre_ev0 != nullptr || cudaEventCreateWithFlags(&pre_ev0, cudaEventDisableTiming) == cudaSuccess);
                ok = ok && (pre_ev1 != nullptr || cudaEventCreateWithFlags(&pre_ev1, cudaEventDisableTiming) == cudaSuccess);
                if (ok) v.pre = pre_list;
            }
        }
        if (!ok) {
            (void)cudaGetLastError();
            release_stage();   // not release_mem: the host slots of alloc_host have their own life
            std::fprintf(stderr, "[one-pxcw] {\"tp\":\"FAULT\",\"why\":\"cudaMalloc or the directory set failed: the stage is off\"}\n");
            return false;
        }
        sec4 = sec4_;
        off0 = static_cast<uint64_t>(reinterpret_cast<intptr_t>(slots) - reinterpret_cast<intptr_t>(sec4));
        ready = true;
        note_live();
        std::fprintf(stderr, "[one-pxcw] {\"tp\":\"STATE\",\"why\":\"%s\",\"slots\":%d,\"slot_mib\":%.2f,\"card_mib\":%.1f,\"max_m\":%d}\n", ns > 0 ? "exact" : "alloc", nslots,
                     plan.slot_bytes / 1048576.0, need / 1048576.0, write_max_m());
        if (ns == 0 && form_env() == kFormE2pPre)   // one/pxcw-e2ppre: the form line
            std::fprintf(stderr, "[one-pxcw] {\"tp\":\"STATE\",\"why\":\"form\",\"form\":\"e2p-pre\",\"max_m\":%d,\"pre\":%d}\n",
                         max_m(kFormE2pPre, nslots), pre_list != nullptr ? 1 : 0);
        if (ns == 0 && form_env() == kFormE2p)   // one/pxcw-e2p: the form line (lru: no line, the parent text)
            std::fprintf(stderr, "[one-pxcw] {\"tp\":\"STATE\",\"why\":\"form\",\"form\":\"e2p\",\"max_m\":%d}\n", max_m(kFormE2p, nslots));
        return true;
    }
    // ---- U6 (INK-TOKEN): the exact lane of Inkling2 (the single-visit form; rules in one_pxc.hpp: exact_plan, exact_give). One object for the exact lane (one_pxc_exact_g()), not the code-1 stage.
    // The slots of the exact stage (one for each pick of a call) are the staging slots of the lane; the directory has the body sizes of the keys that are off the card (the pool writes them: set_body, flush_body).
    // sec4_ = the Section 4 base of the card (the table offsets of a card entry are relative to it); src_base_ = the pinned arena (the table offsets of a cold body are relative to it).
    template <class E>
    bool alloc_exact(E* const* tabs_host, int nl_, int ne_, uint8_t* sec4_, const uint8_t* src_base_, size_t max_exp, long long floor_b, int picks) {   // picks = the slots: the picks of one call (family data)
        if (ready || src_base_ == nullptr || sec4_ == nullptr || max_exp == 0 || nl_ <= 0 || ne_ <= 0 || picks < 1 || picks > kMaxJobs) return false;
        std::vector<uint32_t> zero(static_cast<size_t>(nl_) * static_cast<size_t>(ne_), 0u);
        if (!alloc<E>(tabs_host, nl_, ne_, sec4_, zero.data(), max_exp, floor_b, picks)) return false;
        ExactSave<E> h{};
        bool ok = cudaMalloc(&esave, sizeof h) == cudaSuccess;
        ok = ok && cudaHostAlloc(reinterpret_cast<void**>(&efault), sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess;
        if (ok) *efault = 0u;
        ok = ok && cudaHostGetDevicePointer(reinterpret_cast<void**>(&efault_d), efault, 0) == cudaSuccess;
        if (ok) {
            h.fault = efault_d;
            ok = cudaMemcpy(esave, &h, sizeof h, cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (!ok) {
            (void)cudaGetLastError();
            release_stage();
            std::fprintf(stderr, "[one-pxcw] {\"tp\":\"FAULT\",\"why\":\"the exact stage could not make its visit record: the exact lane is off\"}\n");
            return false;
        }
        src_base = src_base_;
        body_host = std::move(zero);
        body_dirty = false;
        return true;
    }
    // The body bytes of a key that is off the card (0 = none). The pool calls set_body when an expert leaves or returns and flush_body after it (its stream is synchronized then).
    void set_body(int key, uint32_t bytes) {
        if (key < 0 || static_cast<size_t>(key) >= body_host.size() || body_host[static_cast<size_t>(key)] == bytes) return;
        body_host[static_cast<size_t>(key)] = bytes;
        body_dirty = true;
    }
    void flush_body(cudaStream_t) {
        if (!body_dirty || !ready) return;
        if (cudaMemcpy(const_cast<uint32_t*>(v.body_b), body_host.data(), body_host.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            fault_note("the body size table of the exact stage could not be written");
            return;
        }
        body_dirty = false;
    }
    // The count of faulted visits (the card writes it): a refused visit, a cold pick with no job. The host reads it after the step.
    unsigned exact_faults() const { return efault != nullptr ? flag_get(efault) : 0u; }
    // Step a: the cold picks (tier t_cold) of the layer il are copied from the arena into the slots and their entries run as card entries (tier t_card) until exact_close.
    // sec4_b = the card base and experts = the table of the layer il (they must be the ones that alloc_exact got). false: the stage cannot serve the call (counted as a host fault).
    template <class E>
    bool exact_visit(cudaStream_t st, const uint8_t* sec4_b, const E* experts, int il, const int32_t* picks, int npick, unsigned t_cold, unsigned t_card) {
        if (!ready || esave == nullptr || sec4_b != sec4 || il < 0 || il >= nl || tabs_h[il] != static_cast<const void*>(experts)) {
            fault_note("an exact visit that the exact stage cannot serve (not ready, or the card base or the table is not the one of the stage)");
            return false;
        }
        E* const* tabs = reinterpret_cast<E* const*>(tabs_dev);
        ExactSave<E>* sv = static_cast<ExactSave<E>*>(esave);
#ifdef __CUDACC__
        k_one_pxc_exact_plan<E><<<1, 32, 0, st>>>(v, sv, tabs, il, ne, picks, npick, t_cold, t_card, nslots, off0, plan.slot_bytes);
        k_one_pxc_copy<<<copy_blocks(), kCopyThreads, 0, st>>>(sec4, v, off0, plan.slot_bytes, src_base);
#else
        (void)st;
        (void)exact_plan<E>(v, sv, tabs, il, ne, picks, npick, t_cold, t_card, nslots, off0, plan.slot_bytes);
        copy_part(sec4, v, off0, plan.slot_bytes, 0, 1, 0, 1, src_base);
#endif
        return true;
    }
    // Step f, after the dispatch: the entries get their old contents back and the slots are free.
    template <class E>
    void exact_close(cudaStream_t st) {
        if (!ready || esave == nullptr) return;
        E* const* tabs = reinterpret_cast<E* const*>(tabs_dev);
        ExactSave<E>* sv = static_cast<ExactSave<E>*>(esave);
#ifdef __CUDACC__
        k_one_pxc_exact_give<E><<<1, 32, 0, st>>>(v, sv, tabs, ne, nslots);
#else
        (void)st;
        exact_give<E>(v, sv, tabs, ne, nslots);
#endif
    }

    // The code-1 stage: its card memory, its side stream and events, and every field that alloc set. The failure path of alloc calls it too (the host slots stay).
    void release_stage() {
        if (slots) cudaFree(slots);
        if (dir) cudaFree(dir);
        if (tabs_dev) cudaFree(tabs_dev);
        if (pre_list) cudaFree(pre_list);   // one/pxcw-e2ppre
        if (pre_st) (void)cudaStreamDestroy(pre_st);   // HS-3: the side stream and the 2 events of the form e2p-pre went with no call before
        if (pre_ev0) (void)cudaEventDestroy(pre_ev0);
        if (pre_ev1) (void)cudaEventDestroy(pre_ev1);
        if (esave) cudaFree(esave);   // U6: the visit record and the fault word of the exact stage (release_mem synchronizes first)
        if (efault) cudaFreeHost(efault);
        esave = nullptr;
        efault = efault_d = nullptr;
        src_base = nullptr;
        body_host.clear();
        body_dirty = false;
        pre_list = nullptr;
        pre_st = nullptr;
        pre_ev0 = pre_ev1 = nullptr;
        v = View{};   // the pointers of the directory (pre too)
        slots = nullptr;
        dir = nullptr;
        tabs_dev = nullptr;
        sec4 = nullptr;
        off0 = 0;
        nslots = nl = ne = 0;
        tabs_h.clear();
        mask.clear();
        noroom_said = false;
        plan_smem = false;
        ready = false;
        note_live();
    }
    // HS-3 (hot swap): the whole stage of the old model goes with it, the code-1 slots and the host slots. A new model makes both again (alloc on the first upload, alloc_host at its start).
    // HS-3 fix 2 (S4): a sync first when the stage holds memory: a kernel may still read the mapped pinned record (ask_d) or the slots when the free runs. The caller of the swap synchronizes too
    // (unload_model: ink_cuda_backend.cu:116-117), but a call from the destructor, from a failed init or from a later unit must not depend on that.
    void release_mem() {
        if (ready || nhost > 0) (void)cudaDeviceSynchronize();
        release_host();
        release_stage();
        host_tried = false;   // E8: a new model may make the host set again
        host_na = host_bad = 0;
        host_visits = host_jobs = 0;
    }

    // E2 adapter call after a host upload of the table of layer il (demote, promote). Returns true when the captured graphs are stale
    // (the stage came now, or the set of layers with tier-1 experts changed: the hook launches only for those layers).
    template <class E>
    bool on_upload(int il, E* const* tabs_host, int nl_, int ne_, uint8_t* sec4_, const uint32_t* body_b_host, const uint8_t* tier_host,
                   size_t max_exp, long long floor_b) {
        if (!on() || il < 0 || nl_ < 1 || il >= nl_) return false;
        bool stale = false;
        bool any = false;
        for (int e = 0; e < ne_; ++e) any = any || tier_host[static_cast<size_t>(il) * ne_ + e] == 1;
        if (!ready && any) stale = alloc(tabs_host, nl_, ne_, sec4_, body_b_host, max_exp, floor_b);
        if (!ready || il >= static_cast<int>(mask.size())) return false;
#ifdef __CUDACC__
        k_one_pxc_drop<<<1, 1>>>(v, il, ne, nslots);   // the upload wrote the arena offsets of layer il: its slots are free
#else
        (void)drop_layer(v, il, ne, nslots);
#endif
        if (cudaDeviceSynchronize() != cudaSuccess) (void)cudaGetLastError();
        if ((mask[il] != 0) != any) stale = true;
        mask[il] = any ? 1u : 0u;
        return stale;
    }

    // The hook after the bin of one MoE call (launch_ink_moe_dispatch_only). experts = the layer table of the call.
    template <class E>
    void call(cudaStream_t st, const uint8_t* sec4_b, const E* experts, const int32_t* active, const int32_t* nact, int M, unsigned t1) {
        if (!ready || M > max_m(form_env(), nslots) || sec4_b != sec4) return;   // one/pxcw-e2p: lru = write_max_m() (the parent)
        int il = -1;
        for (int i = 0; i < nl; ++i) if (tabs_h[i] == static_cast<const void*>(experts)) { il = i; break; }
        if (il < 0 || !mask[il]) return;
        E* const* tabs = reinterpret_cast<E* const*>(tabs_dev);
#ifdef __CUDACC__
        const size_t smem_b = plan_smem ? static_cast<size_t>(nslots) * (sizeof(int32_t) + sizeof(uint32_t)) : 0;
        k_one_pxc_plan<E><<<1, 128, smem_b, st>>>(v, tabs, il, ne, active, nact, t1, nslots, plan.slot_bytes, form_env(), plan_smem, nullptr, 0u, nullptr);   // one/pxcw-e2p
        k_one_pxc_copy<<<copy_blocks(), kCopyThreads, 0, st>>>(sec4, v, off0, plan.slot_bytes);
        k_one_pxc_commit<E><<<1, 32, 0, st>>>(v, tabs, ne, off0, plan.slot_bytes);
#else
        (void)st;
        host_plan_copy_commit<E>(v, tabs, il, ne, active, nact, t1, nslots, plan, sec4, off0, form_env(), nullptr, 0u, nullptr);
#endif
    }

    // one/pxcw-e2ppre: the form e2p-pre. A host call before cudaGraphLaunch on st (OUTSIDE the capture). The side stream waits for st, stages the
    // pre list of each staged layer with the PXCW kernels (the record is off in this pass), and st waits for the side stream. Other forms: return.
    template <class E>
    void pre(cudaStream_t st) {
        if (!ready || pre_list == nullptr || form_env() != kFormE2pPre) return;
        E* const* tabs = reinterpret_cast<E* const*>(tabs_dev);
        View pv = v;
        pv.pre = nullptr;
        if (cudaEventRecord(pre_ev0, st) != cudaSuccess || cudaStreamWaitEvent(pre_st, pre_ev0, 0) != cudaSuccess) { (void)cudaGetLastError(); return; }
        for (int il = 0; il < nl; ++il) {
            if (!mask[il]) continue;
            const int32_t* row = pre_list + static_cast<size_t>(il) * static_cast<size_t>(ne + 1);
#ifdef __CUDACC__
            const size_t smem_b = plan_smem ? static_cast<size_t>(nslots) * (sizeof(int32_t) + sizeof(uint32_t)) : 0;
            const int cb = copy_blocks();
            k_one_pxc_plan<E><<<1, 128, smem_b, pre_st>>>(pv, tabs, il, ne, row + 1, row, 1u, nslots, plan.slot_bytes, static_cast<int>(kFormE2pPre),
                                                     plan_smem, nullptr, 0u, nullptr);
            k_one_pxc_copy<<<cb, kCopyThreads, 0, pre_st>>>(sec4, pv, off0, plan.slot_bytes);
            k_one_pxc_commit<E><<<1, 32, 0, pre_st>>>(pv, tabs, ne, off0, plan.slot_bytes);
#else
            host_plan_copy_commit<E>(pv, tabs, il, ne, row + 1, row, 1u, nslots, plan, sec4, off0, static_cast<int>(kFormE2pPre), nullptr, 0u, nullptr);
#endif
        }
        if (cudaEventRecord(pre_ev1, pre_st) != cudaSuccess || cudaStreamWaitEvent(st, pre_ev1, 0) != cudaSuccess) (void)cudaGetLastError();
    }

    // One STATE line with the counts (outside a capture: E2 on_reset). The hit rate is the lever number of the J4 leg.
    void report(const char* why) {
        if (!ready) return;
        unsigned long long c[C_N] = {};
        if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpy(c, v.cnt, sizeof c, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        const unsigned long long ref = c[C_HIT] + c[C_MISS] + c[C_SKIP];
        std::fprintf(stderr,
                     "[one-pxcw] {\"tp\":\"STATE\",\"why\":\"%s\",\"slots\":%d,\"calls\":%llu,\"hit\":%llu,\"miss\":%llu,\"skip\":%llu,\"evict\":%llu,"
                     "\"copied_mib\":%.1f,\"hit_rate\":%.4f}\n",
                     why, nslots, c[C_CALLS], c[C_HIT], c[C_MISS], c[C_SKIP], c[C_EVICT], c[C_BYTES] / 1048576.0, ref ? double(c[C_HIT]) / double(ref) : 0.0);
        if (host_visits != 0)   // E8: the window path called the host-job step (line 6.2, part 3: the proof of the tier)
            std::fprintf(stderr, "[one-pxcw] {\"tp\":\"STATE\",\"why\":\"%s-host\",\"slots\":%d,\"visits\":%llu,\"jobs\":%llu,\"faults\":%llu}\n", why, nhost, host_visits, host_jobs,
                         static_cast<unsigned long long>(host_faults().load()));
    }
};

}  // namespace one_pxc

inline one_pxc::Stage& one_pxc_card(std::vector<one_pxc::Stage>& g) {   // the object of the card of the calling thread
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess) { (void)cudaGetLastError(); d = 0; }
    return g[d > 0 && static_cast<size_t>(d) < g.size() ? static_cast<size_t>(d) : 0];
}
inline std::vector<one_pxc::Stage> one_pxc_cards() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { (void)cudaGetLastError(); n = 0; }
    return std::vector<one_pxc::Stage>(static_cast<size_t>(n > 0 ? n : 1));
}
inline one_pxc::Stage& one_pxc_g() {   // one object for each card (design 4.4, row SLOT): the card of the calling thread
    static std::vector<one_pxc::Stage> g = one_pxc_cards();
    return one_pxc_card(g);
}
inline one_pxc::Stage& one_pxc_exact_g() {   // U6: the exact stage of the card (the single-visit form of the exact lane of Inkling2); not the code-1 stage of one_pxc_g()
    static std::vector<one_pxc::Stage> g = one_pxc_cards();
    return one_pxc_card(g);
}
