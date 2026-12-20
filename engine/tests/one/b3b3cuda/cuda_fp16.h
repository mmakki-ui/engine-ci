// cuda_fp16.h - the DESK SHIM of U-B3b-3 (see cuda_runtime.h): __half as 16 bits and the exact half -> float conversion.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
struct __half { uint16_t x; };
inline __half __ushort_as_half(unsigned short u) { return __half{u}; }
inline float __half2float(__half h) {
    const uint32_t s = (uint32_t) (h.x & 0x8000u) << 16;
    const int e = (h.x >> 10) & 31;
    const uint32_t m = h.x & 0x3ffu;
    uint32_t x;
    if (e == 0) {
        if (m == 0) x = s;
        else { const float v = std::ldexp((float) m, -24); uint32_t t; std::memcpy(&t, &v, 4); x = s | t; }
    } else if (e == 31) x = s | 0x7f800000u | (m << 13);
    else x = s | ((uint32_t) (e - 15 + 127) << 23) | (m << 13);
    float f; std::memcpy(&f, &x, 4); return f;
}
