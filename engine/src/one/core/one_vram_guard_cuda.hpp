/* core/one_vram_guard_cuda.hpp - the CUDA driver query of the VRAM guard and the one start line (UB-T2, FABLE-PLAN-2040 19.12 B2). ASD-STE100.
 * REUSE: upstream cdbe2c27e engine/include/strata/platform/vram_guard_driver.hpp:23-45 (vram_cuda_mem: set the device, read the memory, put the
 * caller's device back). Include it from a translation unit that already has <cuda_runtime.h> or <cuda_runtime_api.h>. HIP: not ported. */
#ifndef STRATA_ONE_VRAM_GUARD_CUDA_HPP
#define STRATA_ONE_VRAM_GUARD_CUDA_HPP
#include <cstring>
#include "one_vram_guard.hpp"
namespace strata::one::vg {
struct VramCudaDev { int dev; };
inline bool vram_cuda_mem(void* ctx, size_t* free_b, size_t* total_b) {
    const int dev = static_cast<VramCudaDev*>(ctx)->dev;
    int prev = -1;
    if (cudaGetDevice(&prev) != cudaSuccess) prev = -1;
    const bool ok = cudaSetDevice(dev) == cudaSuccess && cudaMemGetInfo(free_b, total_b) == cudaSuccess;
    if (prev >= 0 && prev != dev) cudaSetDevice(prev);
    return ok;
}
/* The start line of an adapter: vram_guard_start_cuda("ink", device). device < 0 = the current device of the caller.
 * STRATA_ONE_VRAM_GUARD unset: no CUDA call is made (unset = parent). The record of the device lives as long as the process. */
inline int vram_guard_start_cuda(const char* engine, int device) {
    static VramCudaDev d;
    if (device < 0) {
        device = 0;
        const char* on = env::one("STRATA_ONE_VRAM_GUARD");   // SW2 (B2 minor 4): "0" also makes no CUDA call
        if (on != nullptr && on[0] != '\0' && std::strcmp(on, "0") != 0 && cudaGetDevice(&device) != cudaSuccess) device = 0;
    }
    d.dev = device;
    return vram_guard_start(engine, device, &vram_cuda_mem, &d);
}
}  // namespace strata::one::vg
#endif
