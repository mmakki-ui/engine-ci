// core/one_dev_stage.cuh - WP4 + WP4b (OneCardStage, one_dev_copy_h2d): the stage buffer object (consolidation, 29 Nov 2026). ASD-STE100. Host code for nvcc (not compiled on the desk).
// Reuse: the register and device-pointer calls of ink_hybrid.cuh:1080-1087; the copy call of ink_hybrid.cuh:2275; stage_alloc of ds4_model.cu:5102-5116.
// One object: the host memory comes from one_huge_alloc (hugetlbfs, then THP, mode strict / shrink / allow4k), then cudaHostRegister,
// then the copy call. Each object keeps its own STATE row (owner name). A register fault makes the kind FAULT with a record.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "one_huge.hpp"
#include "one_stage_plan.hpp"

// WP4b: THE copy form of the stage engine (one for both engines): a host range to the card, async, on one stream.
// Reuse: ink_hybrid.cuh:2275 (cudaMemcpyAsync host to device on t1s_st) and OneDevStage::copy_h2d below (the DeepSeek stage form).
inline cudaError_t one_dev_copy_h2d(void* dst_dev, const void* src_host, size_t n, cudaStream_t st) {
    return cudaMemcpyAsync(dst_dev, src_host, n, cudaMemcpyHostToDevice, st);
}
// WP4b: the bounded form for a caller that holds a base pointer, its capacity and an offset (the DeepSeek ring slot): refuses before the call, no size_t wrap.
inline cudaError_t one_dev_copy_h2d_in(void* base_dev, size_t cap, size_t off, const void* src_host, size_t n, cudaStream_t st) {
    if (base_dev == nullptr || off > cap || n > cap - off) return cudaErrorInvalidValue;
    return one_dev_copy_h2d(static_cast<char*>(base_dev) + off, src_host, n, st);
}

// WP4b: the two card stage buffers of T1STAGE (reuse: ink_hybrid.cuh:1234, :1257, :1291). Card memory, not pinned host memory: cudaMalloc.
// alloc_one keeps the order of the parent chain (one call for each buffer b, inside the same ok-chain); the model gives sb.
struct OneCardStage {
    uint8_t* buf[2] = {nullptr, nullptr};
    size_t bytes = 0;
    bool alloc_one(int b, size_t sb, uint8_t*& out) {
        if (b < 0 || b > 1) return false;
        void* p = nullptr;
        if (cudaMalloc(&p, sb) != cudaSuccess) { buf[b] = nullptr; return false; }
        buf[b] = static_cast<uint8_t*>(p);
        bytes = sb;
        out = buf[b];
        return true;
    }
    void release_one(int b) {
        if (b < 0 || b > 1) return;
        if (buf[b]) cudaFree(buf[b]);
        buf[b] = nullptr;
        if (!buf[0] && !buf[1]) bytes = 0;
    }
    // U9: the 2 ping-pong buffers of the prefill read (the parent text is InkHybridEngine::alloc_pf_stage of ink_hybrid.cuh). The sizes of tries are tried in order; a size
    // of 0 is skipped; the first size at which both buffers are made gives bytes. After a size that fails, its first buffer is freed. false: no size fits, nothing is held.
    bool alloc_pair(const size_t* tries, int n) {
        for (int i = 0; i < n; ++i) {
            if (tries[i] == 0) continue;
            if (alloc_one(0, tries[i], buf[0]) && alloc_one(1, tries[i], buf[1])) return true;
            (void)cudaGetLastError();
            if (buf[0]) release_one(0);
            if (buf[1]) release_one(1);
        }
        bytes = 0;
        return false;
    }
    cudaError_t copy_h2d(int b, size_t off, const void* src, size_t n, cudaStream_t st) const {
        if (b < 0 || b > 1 || buf[b] == nullptr || off > bytes || n > bytes - off) return cudaErrorInvalidValue;   // no size_t wrap (WP13 A1)
        return one_dev_copy_h2d(buf[b] + off, src, n, st);
    }
};

struct OneDevStage {
    one_huge_res res{};
    void* dev = nullptr;          // the device address of the host range (mapped), or nullptr
    bool registered = false;
    bool mapped = false;
    const char* owner = "stage";
    int mode = ONE_HUGE_STRICT;

    // Returns 0 when the buffer is usable (FULL, SHRINK or PIN4K), 2 on FAULT (nothing is held).
    int alloc(const char* owner_name, size_t bytes, int mode_in, bool want_dev_ptr) {
        release();
        owner = owner_name;
        mode = mode_in;
        mapped = want_dev_ptr;
        one_huge_req rq{bytes, mode_in, owner_name};
        if (one_huge_alloc(&rq, &res) != 0) return 2;
        unsigned flags = cudaHostRegisterPortable;
        if (want_dev_ptr) flags |= cudaHostRegisterMapped;
        registered = cudaHostRegister(res.p, res.got, flags) == cudaSuccess;
        if (registered && want_dev_ptr) {
            registered = cudaHostGetDevicePointer(&dev, res.p, 0) == cudaSuccess && dev != nullptr;
            if (!registered) { (void)cudaGetLastError(); cudaHostUnregister(res.p); }
        }
        if (!registered) {
            (void)cudaGetLastError();
            one_huge_free(&res);
            res.kind = ONE_HUGE_FAULT;
            std::snprintf(res.why, sizeof res.why, "cudaHostRegister refused (%s)", owner_name);
            one_huge_record(&res, owner_name, mode_in);
            return 2;
        }
        return 0;
    }
    cudaError_t copy_h2d(void* dst_dev, size_t src_off, size_t n, cudaStream_t st) const {
        if (!registered || src_off > res.got || n > res.got - src_off) return cudaErrorInvalidValue;   // no size_t wrap (WP13 A1)
        return one_dev_copy_h2d(dst_dev, static_cast<const char*>(res.p) + src_off, n, st);
    }
    void release() {
        if (res.p != nullptr) {
            if (registered) { cudaHostUnregister(res.p); (void)cudaGetLastError(); }
            one_huge_free(&res);
        }
        registered = false;
        dev = nullptr;
    }
};
