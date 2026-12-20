// src/dsv41/ds4_card28.cuh - lane-v28 part A (DS4_CARD28A=1; build-work/lane-v28-design.md): the decode step's small card kernels in
// fewer launches, with the old kernels' bits.  Each returns false where it does not apply (the switch off, T != 1, DS4_MLP=1, a size it
// does not take, Metal): the caller then runs the old kernels.  DS4_CARD28_CHECK=1: every call also runs the old kernels, whose result is
// kept, and compares bit for bit; a difference stops the engine (exit 3).  Included by ds4_kernels.cu and ds4_model.cu alone.
#pragma once
#include "ds4_kernels.cuh"

namespace strata::ds4 {
/// A2: hc_mix_split(h, fn, hcdim, n_mix, 1, eps, mixes, cnt, scale, base, hc, iters, hc_eps, pre, post, comb) and, beside it,
/// hc_pre_norm(h, pmix, nw, dim, hc, 1, neps, x) in one launch.  pmix must not be one of pre / post / comb / mixes.
bool hc_mix_norm(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, unsigned* cnt,
                 const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre, float* post, float* comb,
                 const float* pmix, const float* nw, int dim, float neps, float* x, cudaStream_t s);
/// M4 DS4_XQ_PROD (KG4): hc_mix_norm that also writes the int8 rounding of x (xq[dim], xd[dim / 32]).  false where hc_mix_norm is false, and with DS4_CARD28_CHECK=1,
/// dim % 32 != 0 or nw null (nothing launched).
bool hc_mix_norm_q(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, unsigned* cnt,
                   const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre, float* post, float* comb,
                   const float* pmix, const float* nw, int dim, float neps, float* x, int8_t* xq, float* xd, cudaStream_t s);
/// A1: gemv_f32(W, x, n, D, 1, glog, 1024) then route_publish(glog, bias, n, k, 1, route_scale, vram, x, D, idx, w, plan_ptr, req, seq,
/// s, bias_vl, vl, 0, 0) in one launch (cnt: one zeroed counter, left zero; req set; no lookahead to publish).
bool router_fused(const float* W, const float* x, int n, int D, int T, float* glog, unsigned* cnt, const float* bias, int k,
                  float route_scale, const unsigned long long* vram, int* idx, float* w, unsigned long long* plan_ptr, Req* req,
                  unsigned seq, cudaStream_t s, const float* bias_vl, unsigned vl);
}  // namespace strata::ds4
