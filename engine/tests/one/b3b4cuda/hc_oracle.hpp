// hc_oracle.hpp - U-B3b-4 desk oracle of the hyper-connection read and write in DOUBLE precision, with run-time (hidden, hc, low_rank). ASD-STE100.
// The reading is the one of src/kernels/gr_parity.cpp:72-134 (the transcription of ref/gr.py) and include/strata/kernels/fused_gr.hpp:7-15:
//   per-stream RMSNorm with eps, xn = R * w_norm * rs;  lo[k] = silu((w_down[k] . xn) / hc);  mixed[d] = mean_c xn[c,d] * sigmoid(w_up[c*hidden+d] . lo);  inject[c] = w_inject[c] . xn.
//   write: R[c,d] += bo[d] * 2 * sigmoid(inj[c] / hc).
// Weights are BF16 bits (uint16), the product is done on the exact BF16 values.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hc_oracle {

inline float bf16_to_f(uint16_t b) { const uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline uint16_t f_to_bf16(float f) {   // round to nearest even
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

// One token. R [hc*hidden]. Fills mixed [hidden] and, with w_inject, inject [hc].
inline void read_one(const float* R, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up, const uint16_t* w_inject, float eps, int hidden, int hc,
                     int low_rank, std::vector<double>& mixed, std::vector<double>& inject) {
    const int dim = hc * hidden;
    std::vector<double> xn((size_t) dim), lo((size_t) low_rank);
    for (int c = 0; c < hc; ++c) {
        double ms = 0;
        for (int d = 0; d < hidden; ++d) ms += (double) R[c * hidden + d] * R[c * hidden + d];
        ms /= hidden;
        const double rs = 1.0 / std::sqrt(ms + (double) eps);
        for (int d = 0; d < hidden; ++d) xn[(size_t) (c * hidden + d)] = (double) R[c * hidden + d] * rs * (double) w_norm[c * hidden + d];
    }
    for (int k = 0; k < low_rank; ++k) {
        double a = 0;
        for (int i = 0; i < dim; ++i) a += xn[(size_t) i] * (double) bf16_to_f(w_down[(size_t) k * dim + i]);
        const double p = a / hc;
        lo[(size_t) k] = p / (1.0 + std::exp(-p));
    }
    mixed.assign((size_t) hidden, 0.0);
    for (int d = 0; d < hidden; ++d) {
        double m = 0;
        for (int c = 0; c < hc; ++c) {
            double g = 0;
            for (int k = 0; k < low_rank; ++k) g += lo[(size_t) k] * (double) bf16_to_f(w_up[((size_t) c * hidden + d) * low_rank + k]);
            m += xn[(size_t) (c * hidden + d)] * (1.0 / (1.0 + std::exp(-g)));
        }
        mixed[(size_t) d] = m / hc;
    }
    inject.assign((size_t) hc, 0.0);
    if (w_inject != nullptr)
        for (int c = 0; c < hc; ++c) {
            double a = 0;
            for (int i = 0; i < dim; ++i) a += xn[(size_t) i] * (double) bf16_to_f(w_inject[(size_t) c * dim + i]);
            inject[(size_t) c] = a;
        }
}

inline void write_one(double* R, const float* bo, const float* inj, int hidden, int hc) {
    for (int c = 0; c < hc; ++c) {
        const double g = 2.0 / (1.0 + std::exp(-(double) inj[c] / hc));
        for (int d = 0; d < hidden; ++d) R[c * hidden + d] += (double) bo[d] * g;
    }
}

}  // namespace hc_oracle
