// core/one_igpu.hpp - INV-MISC B16 iGPU lane switches and the device check (29 Nov 2026). ASD-STE100. UNVERIFIED HARDWARE.
// The iGPU lane body stays in ds4_igpu.hpp (igpu::Lane, OpenCL by dlopen). It does a part of the expert work of the CPU lane;
// it is not a second lane. This file holds the one switch reader and the device check that a leg runs first.
// Switches (one name; the old name of the DeepSeek parent is an alias row of one-alias.txt; ds4_model.cu base 7397, 7596-7604):
//   STRATA_ONE_IGPU=0|1                 (parent off)
//   STRATA_ONE_IGPU_SHARE=<x 0..1>|auto (parent auto)
//   STRATA_ONE_IGPU_KERNEL=0..4         (parent 0)
// Unset one names = the parent expressions, bit for bit. An old name set with another value than the one name = exit 2 (the alias rows, strata_one_alias_apply).
// NOT DONE: the value igpu of STRATA_ONE_ROUTE (one_place.hpp one_route_decide). It needs a rate row of the iGPU in the pair file.
#pragma once
#include <cstdlib>
#include <cstring>
#include <string>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#include "../core/one_env.hpp"   // the ONE reader file (M3)
namespace strata::one::igpu {
inline bool on() {
    const char* v = fold::one("STRATA_ONE_IGPU");
    if (v == nullptr) return false;   // the parent: off
    if (std::strcmp(v, "0") != 0 && std::strcmp(v, "1") != 0) fold::bad("STRATA_ONE_IGPU", v, "0 or 1");
    const bool b = v[0] == '1';
    return b;
}
// the share text: nullptr or "auto" = the share follows the waits (the parent tests this text)
inline const char* share_text() {
    const char* v = fold::one("STRATA_ONE_IGPU_SHARE");
    if (v == nullptr) return nullptr;
    if (std::strcmp(v, "auto") != 0) (void) fold::num("STRATA_ONE_IGPU_SHARE", v, 0.0, 1.0);
    return v;
}
inline int kernel() {
    const char* v = fold::one("STRATA_ONE_IGPU_KERNEL");
    if (v == nullptr) return 0;
    return (int) fold::num("STRATA_ONE_IGPU_KERNEL", v, 0.0, 4.0);
}
// The device check of a leg (the first step): libOpenCL.so.1 loads and has one platform or more. 1 = a device path, 0 = none (why).
// It opens no context. The init of the lane (ds4_igpu.hpp) makes the full check (the Intel platform, a GPU device).
inline int probe(std::string& why) {
#if defined(_WIN32)
    why = "Windows: the iGPU lane is Linux only (the iGPU lane body uses dlopen)";
    return 0;
#else
    void* h = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) { why = "no libOpenCL.so.1"; return 0; }
    using get_t = int (*)(unsigned, void*, unsigned*);
    get_t get = reinterpret_cast<get_t>(dlsym(h, "clGetPlatformIDs"));
    if (get == nullptr) { why = "libOpenCL.so.1 has no clGetPlatformIDs"; dlclose(h); return 0; }
    unsigned n = 0;
    const int rc = get(0, nullptr, &n);
    dlclose(h);
    if (rc != 0 || n == 0) { why = "no OpenCL platform (rc " + std::to_string(rc) + ")"; return 0; }
    why = std::to_string(n) + " OpenCL platform(s)";
    return 1;
#endif
}
}  // namespace strata::one::igpu
