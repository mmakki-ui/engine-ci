// core/one_swap_pin.cuh - GAP-SWAP: the pinned host buffer of a parked-session image (consolidation gap lever SWAP-PIN, 29 Nov 2026). ASD-STE100.
// One core implementation. Called by Inkling2 (DPS-SER store buffers, ink_cuda_backend.cu Dps2Buf::ensure). DeepSeek: N/A today
// (FABLE-FOLD-REVIEW.md row S3: MISSING, no session swap in DeepSeek); a future DeepSeek swap calls OneSwapPin::ensure the same way.
// Switch STRATA_ONE_KV_SWAP=pinned: the buffer comes from one_huge_alloc (2 MB pages, strict), is registered with cudaHostRegister,
// and its bytes are booked in the one pin ledger (owner "swap", under the 8 GB cap of INTENT 203). Unset (or empty) = the parent path (the caller keeps its own buffer); any other text than "pinned" = a bad value: one [one-fault] line, exit 2 (SW1: the comment was stale).
// UB-T9 (B9): the same switch also gives the prompt-checkpoint host vectors (OnePinnedAlloc / OnePinnedVec) page-locked memory from cudaHostAlloc, booked
// on the pin ledger (owner "ckpt"). Switch unset = ::operator new. In both modes a resize does not zero-fill: each resize range is written by a copy before it is read (N1F). A refusal (ledger cap,
// cudaHostAlloc fault) = ordinary memory for that block and one line. The caller reserves the final size before its async copies (the vector must not move).
// A refusal (ledger cap, too few 2 MB blocks, register fault) is not fatal: ensure() returns false and the caller uses the parent buffer. One STATE line is written.
// Copy: the caller keeps its copy calls (cudaMemcpyDefault: a range can be a card row or a host KV row). one_swap_copy is the same call in one place.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include "../core/one_dev_stage.cuh"
#include "../core/one_env.hpp"   // the one reader (U9e)
#include "../core/one_state.hpp"

inline bool one_swap_pin_on() {
    static const bool v = [] {
        const char* e = strata_one_env("STRATA_ONE_KV_SWAP");
        if (e == nullptr || e[0] == 0) return false;
        if (std::strcmp(e, "pinned") == 0) return true;
        strata::one::env::bad("STRATA_ONE_KV_SWAP", e, "pinned");   // U9e: a bad value exits 2
    }();
    return v;
}

// dir 0: card or host range -> buffer. dir 1: buffer -> range. The kind stays cudaMemcpyDefault (the parent call of dps2_copy).
inline cudaError_t one_swap_copy(int dir, uint8_t* buf, void* range, size_t n, cudaStream_t st) {
    if (buf == nullptr || range == nullptr) return cudaErrorInvalidValue;
    return dir == 0 ? cudaMemcpyAsync(buf, range, n, cudaMemcpyDefault, st) : cudaMemcpyAsync(range, buf, n, cudaMemcpyDefault, st);
}

struct OneSwapPin {
    OneDevStage st;
    uint8_t* p = nullptr;   // nullptr = the core holds nothing
    size_t cap = 0;
    // Grow to n bytes (as the parent ensure: the old content is dropped). true = p is a pinned 2 MB buffer of at least n bytes.
    bool ensure(size_t n) {
        if (!one_swap_pin_on()) return false;
        if (p != nullptr && n <= cap) return true;
        release();
        if (n == 0) return false;
        if (st.alloc("swap", n, ONE_HUGE_STRICT, false) != 0) return false;   // FAULT: nothing held, the record is written
        p = static_cast<uint8_t*>(st.res.p);
        cap = st.res.got;
        return true;
    }
    void release() {
        st.release();
        p = nullptr;
        cap = 0;
    }
};

// ---- UB-T9: page-locked storage for the prompt-checkpoint vectors (upstream 9faad3a30 PinnedAlloc, ported; the ledger booking and the switch are ours) ----
// Each block carries a 64-byte header (magic, kind, bytes): deallocate needs to know whether the block is pinned and booked. The header keeps 64-byte alignment.
// Not thread-safe (the pin ledger is not): the checkpoint save and restore run on the one backend thread.
#define ONE_CKPT_OWNER "ckpt"
#define ONE_CKPT_MAGIC 0x434b505441474731ULL
struct OneCkptHdr {
    uint64_t magic;
    uint64_t kind;    // 1 = cudaHostAlloc and booked on the ledger, 2 = ordinary memory (the refusal path)
    uint64_t bytes;   // the whole block with the header
    uint64_t pad[5];
};
static_assert(sizeof(OneCkptHdr) == 64, "the checkpoint block header is 64 bytes");

struct OneCkptStat { long long pinned_blocks = 0, refused = 0; };
inline OneCkptStat& one_ckpt_stat() { static OneCkptStat s; return s; }

template <class T>
struct OnePinnedAlloc {
    using value_type = T;
    OnePinnedAlloc() = default;
    template <class U> OnePinnedAlloc(const OnePinnedAlloc<U>&) noexcept {}
    T* allocate(size_t n) {
        if (n == 0) return nullptr;
        if (n > (SIZE_MAX - sizeof(OneCkptHdr)) / sizeof(T)) throw std::bad_alloc();
        if (!one_swap_pin_on()) return static_cast<T*>(::operator new(n * sizeof(T)));   // the parent
        const size_t tot = n * sizeof(T) + sizeof(OneCkptHdr);
        void* p = nullptr;
        uint64_t kind = 1;
        if (!one_pin_reserve(ONE_CKPT_OWNER, (long long)tot)) {
            kind = 2;
            std::fprintf(stderr, "[one-swap] ckpt: pin ledger cap reached (%.3f GB): ordinary memory for %zu bytes\n", one_pin_ledger_gb(), tot);
        } else if (cudaHostAlloc(&p, tot, cudaHostAllocPortable) != cudaSuccess) {
            (void)cudaGetLastError();
            p = nullptr;
            one_pin_release(ONE_CKPT_OWNER, (long long)tot);
            kind = 2;
            std::fprintf(stderr, "[one-swap] ckpt: cudaHostAlloc refused: ordinary memory for %zu bytes\n", tot);
        }
        if (kind == 2) {
            p = ::operator new(tot);
            one_ckpt_stat().refused++;
        } else {
            one_ckpt_stat().pinned_blocks++;
        }
        OneCkptHdr* h = static_cast<OneCkptHdr*>(p);
        h->magic = ONE_CKPT_MAGIC; h->kind = kind; h->bytes = tot;
        return reinterpret_cast<T*>(static_cast<char*>(p) + sizeof(OneCkptHdr));
    }
    void deallocate(T* q, size_t) noexcept {
        if (q == nullptr) return;
        if (!one_swap_pin_on()) { ::operator delete(q); return; }
        OneCkptHdr* h = reinterpret_cast<OneCkptHdr*>(reinterpret_cast<char*>(q) - sizeof(OneCkptHdr));
        if (h->kind == 1) {
            const long long tot = (long long)h->bytes;
            if (cudaFreeHost(h) != cudaSuccess) (void)cudaGetLastError();
            one_pin_release(ONE_CKPT_OWNER, tot);
        } else {
            ::operator delete(h);
        }
    }
    // No zero-fill in either mode: every byte of a resize is written by a copy before it is read (ink_cuda_backend.cu save: sconv, copy_d2h, copy_ds, frnn).
    template <class U> void construct(U* p) noexcept(std::is_nothrow_default_constructible<U>::value) {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... A> void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
    template <class U> bool operator==(const OnePinnedAlloc<U>&) const noexcept { return true; }
    template <class U> bool operator!=(const OnePinnedAlloc<U>&) const noexcept { return false; }
};
template <class T> using OnePinnedVec = std::vector<T, OnePinnedAlloc<T>>;

// The reserve before the async copies: needed only for page-locked blocks (a pageable D2H copy ends before the call returns). Switch off: no call.
template <class V> inline void one_ckpt_reserve(V& v, size_t n) { if (one_swap_pin_on()) v.reserve(n); }
// The STATE row of the switch, written once at the first save.
inline void one_ckpt_state() {
    static bool done = false;
    if (done || !one_swap_pin_on()) return;
    done = true;
    strata_one_state_str("swap", "ckpt", "pinned");
}
