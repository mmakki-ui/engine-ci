#pragma once
#include "strata/core/geometry.hpp"
#include "strata/kernels/ple.hpp"

#include <cmath>
#include <string>

namespace strata::kernels {

/// U-B3b-3 (Conflict C4): the geometry of the postops is RUN-TIME data. The defaults are the compiled qwen4exp shape
/// (core/geometry.hpp, `kCompiledGeometry`: embd=2560, streams=4, convolution kernel=4, history=9, i.e. dilation 3), so a
/// caller that gives no `NativePleGeom` (the overloads below without it) runs as before. A caller of another model fills it
/// from the model facts: `n_embd = m.hidden_size`, `hc = m.hc.count`, `conv_kernel = m.ple.conv_kernel`,
/// `history_len = (m.ple.conv_kernel - 1) * m.ple.ngram_size`, `rms_eps = m.rms_eps`. The dilation of the conv is
/// `history_len / (conv_kernel - 1)`. D (the width of one token's stream block) is `n_embd * hc`.
struct NativePleGeom {
    int n_embd = (int) strata::core::kCompiledGeometry.n_embd;
    int hc = (int) strata::core::kCompiledGeometry.hc;
    int conv_kernel = 4;
    int history_len = 9;
    float rms_eps = 1e-6f;
    int stream_dim() const { return n_embd * hc; }
    int dilation() const { return conv_kernel > 1 ? history_len / (conv_kernel - 1) : 0; }
};
/// True when the geometry is usable; else false with the reason in `err`: every field positive (conv_kernel >= 2),
/// `history_len` a multiple of `conv_kernel - 1`, `rms_eps` finite and not negative.
inline bool native_ple_geom_valid(const NativePleGeom& g, std::string& err) {
    if (g.n_embd <= 0 || g.hc <= 0) { err = "n_embd and hc must be positive"; return false; }
    if (g.conv_kernel < 2) { err = "conv_kernel must be at least 2"; return false; }
    if (g.history_len <= 0 || g.history_len % (g.conv_kernel - 1) != 0) {
        err = "history_len must be a positive multiple of conv_kernel - 1";
        return false;
    }
    if (!std::isfinite(g.rms_eps) || g.rms_eps < 0.0f) { err = "rms_eps must be finite and not negative"; return false; }
    return true;
}

// Caller-owned, capture-safe buffers. The sizes below are for the DEFAULT geometry; for another one D = n_embd * hc.
struct NativePlePostopsBuffers {
    float* key;        // D (10240), normalized projected key
    float* query;      // D, temporary normalized hidden; may equal normalized
    float* gate;       // hc (4)
    float* gated;      // D
    float* normalized; // D, append this to history AFTER this function
    float* conv;       // D
    float* result;     // D, may equal hidden exactly
};

// Matches pinned llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d CUDA
// build_ple AFTER the two projections. Only norm_key/query/conv and conv1d_f16
// fields of weights are used. Gamma is full [2560,4]; history is row-fastest
// [9,10240], and F16 taps are [4,10240]. Inputs must be finite.
// Require an explicit stream, nonnull aligned pointers and disjoint writable
// spans, with only the two exact aliases documented above allowed. No allocation
// or synchronization; retain every buffer through any captured graph execution.
void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& weights, const NativePlePostopsBuffers& buffers,
                        void* stream);
/// The same with the run-time geometry `g` (history is `history_len` rows per channel, F16 taps are `conv_kernel` per channel).
void native_ple_postops(const NativePleGeom& g, const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& weights, const NativePlePostopsBuffers& buffers,
                        void* stream);

/// The prompt path: T tokens at once, element for element the arithmetic of T calls of native_ple_postops with
/// the history advanced after each.  `key` (T x 10240) holds the projected keys and is normalized in place;
/// `hidden` (T x 10240) becomes the result; `value` T x 2560; `query_norm` (T x 10240, the normalized hidden, then
/// the normalized gated values), `gated` (T x 10240) and `gate` (T x 4) are scratch; `history` (9 rows per
/// channel) is advanced past the T tokens.
void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream);
void native_ple_postops_batch(const NativePleGeom& g, float* key, float* hidden, const float* value, float* history,
                              const PleWeights& w, float* query_norm, float* gated, float* gate, int T, void* stream);

/// The verify window: native_ple_postops_batch whose norms divide by the column count at run time, exactly as
/// native_gr_rms_norm_weighted (the per-token path's) does, so every value is bitwise that of T native_ple_postops
/// calls with the history advanced after each; it also writes `snap` (T x 9 x 10240): the history after each token,
/// as the per-token path's copies leave it for the commit.
void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream);
/// `snap` is T x history_len x (n_embd * hc): a rejected draft token rolls the history back to `snap[t]` bit for bit.
void native_ple_postops_batch_snap(const NativePleGeom& g, float* key, float* hidden, const float* value, float* history,
                                   const PleWeights& w, float* query_norm, float* gated, float* gate, int T, float* snap,
                                   void* stream);

} // namespace strata::kernels
