#pragma once
// Shared DeepSeek device preparation for both boot (ds4_main.cpp) and reload (Model::reset_devices).

#include <cstdio>
#include <cstdlib>
#include <vector>
#if !defined(STRATA_METAL)
#include <cuda_runtime_api.h>
#endif
#include "strata/core/volta_forever.hpp"

namespace strata::ds4 {

using GpuCountFn = int (*)();
using GpuResetFn = void (*)(int);

#if !defined(STRATA_METAL)
// Real CUDA callbacks (passed by Model::reset_devices in CUDA translation units; host-stub binaries pass nullptr).
inline int cuda_device_count() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
}

inline void reset_cuda_device(int id) {
    (void) cudaSetDevice(id);
    (void) cudaDeviceSynchronize();
    (void) cudaDeviceReset();
}
#endif

// Returns deduplicated non-negative GPU indices (using count_fn when gpus is empty, else GPU 0).
inline std::vector<int> unique_gpu_ids(const std::vector<int>& gpus, GpuCountFn count_fn = nullptr) {
    std::vector<int> ids = gpus;
    if (ids.empty() && count_fn != nullptr) {
        const int n = count_fn();
        for (int i = 0; i < n; ++i) ids.push_back(i);
    }
    std::vector<int> uniq;
    for (int id : ids) {
        if (id < 0) continue;
        bool seen = false;
        for (int u : uniq) {
            if (u == id) { seen = true; break; }
        }
        if (!seen) uniq.push_back(id);
    }
    if (uniq.empty()) uniq.push_back(0);
    return uniq;
}

// Brings active CUDA devices into the exact post-init state before Model::load().
// Returns false if apply_lazy is set and lazy_sw holds an invalid value.
inline bool prepare_devices(const std::vector<int>& gpus,
                            bool init_ctx,
                            GpuResetFn reset_fn,
                            GpuCountFn count_fn,
                            bool apply_lazy,
                            const char* lazy_sw,
                            bool log_flags,
                            std::FILE* log) {
#if !defined(STRATA_METAL)
    if (apply_lazy) {
        const int lz = strata::core::apply_cuda_module_loading(lazy_sw, log);
        if (lz < 0) return false;
        if (lz == 1 && log != nullptr) {
            std::fprintf(log, "ds4: volta-forever detected: setting CUDA_MODULE_LOADING=LAZY\n");
        } else if (lz == 2 && log != nullptr) {
            std::fprintf(log, "ds4: CUDA_MODULE_LOADING not set: setting LAZY\n");
        }
    }
    const std::vector<int> uniq = unique_gpu_ids(gpus, count_fn);
    if (reset_fn != nullptr) {
        for (int id : uniq) reset_fn(id);
    }
    const char* sb = std::getenv("DS4_SYNC_BLOCKING");
    const bool sync_blocking = sb == nullptr || std::atoi(sb) != 0;
    for (int id : uniq) {
        (void) cudaSetDevice(id);
        if (sync_blocking) {
            const cudaError_t e = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
            if (log_flags && log != nullptr) {
                std::fprintf(log, "ds4: the host waits for the card blocking (DS4_SYNC_BLOCKING=0: spinning)%s%s\n",
                             e == cudaSuccess ? "" : ": ", e == cudaSuccess ? "" : cudaGetErrorString(e));
            }
        }
        if (init_ctx) (void) cudaFree(nullptr);
    }
    (void) cudaSetDevice(uniq[0]);
#else
    (void) gpus;
    (void) init_ctx;
    (void) reset_fn;
    (void) count_fn;
    (void) apply_lazy;
    (void) lazy_sw;
    (void) log_flags;
    (void) log;
#endif
    return true;
}

}   // namespace strata::ds4
