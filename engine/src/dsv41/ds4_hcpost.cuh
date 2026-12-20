// src/dsv41/ds4_hcpost.cuh - KG3 DS4_TAIL_FUSE (desk/batch1-m1m2/d4-card-kernel-fusion-DESIGN.md M3): the mHC post's arithmetic for ONE output element, shared by
// hc_post_kernel (ds4_kernels.cu) and tail_fuse_kernel (ds4_gguf.cu).  One body, so nvcc contracts its a * b + c the same way in both (lane-v28 A-5).
// post: the token's 8 post weights (post[k]), comb: its comb matrix (comb[j * hc + k]), res: its streams (res[j * dim + e]), y: the sublayer's output at e.
#pragma once

namespace strata::ds4 {
__device__ __forceinline__ float hc_post_elem(const float* __restrict__ post, const float* __restrict__ comb, const float* __restrict__ res, float y,
                                              int k, int e, int hc, int dim) {
    float a = post[k] * y;
    for (int j = 0; j < hc; ++j) a += comb[j * hc + k] * res[(size_t) j * dim + e];
    return a;
}
}  // namespace strata::ds4
