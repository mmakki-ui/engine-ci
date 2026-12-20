// ds_zc_word_test.cpp - unit DS-ZC-FIX (16 Dec 2026): the copy word of the core pick stage. ASD-STE100. Plain g++, no CUDA.
// Checks: (1) one_stage::PickWord is 16 bytes, 16-aligned, 4 x 32-bit fields at the offsets of CUDA uint4 (vector_types.h: struct __builtin_align__(16)
// uint4 { unsigned int x, y, z, w; }); (2) pick_copy_part takes the word type as an argument (the card kernel gives uint4); (3) with a uint4 twin (U4) and with
// the default word, the card share pattern (64 blocks x 256 threads, emulated) copies the same bytes as the parent loop of zc_copy_kernel.
// On the tip before the fix, check (2) does not build (pick_copy_part is not a template) and check (1) fails (PickWord was 2 x 64-bit fields).
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "one/core/one_stage_ring.hpp"

struct alignas(16) U4 { unsigned int x, y, z, w; };   // the host twin of CUDA uint4

static_assert(sizeof(one_stage::PickWord) == 16, "PickWord size");
static_assert(alignof(one_stage::PickWord) == 16, "PickWord alignment");
static_assert(sizeof(one_stage::PickWord) == sizeof(U4) && alignof(one_stage::PickWord) == alignof(U4), "PickWord vs uint4");
static_assert(offsetof(one_stage::PickWord, x) == offsetof(U4, x) && offsetof(one_stage::PickWord, y) == offsetof(U4, y) &&
                  offsetof(one_stage::PickWord, z) == offsetof(U4, z) && offsetof(one_stage::PickWord, w) == offsetof(U4, w),
              "PickWord fields are not the uint4 fields");

// the parent loop of zc_copy_kernel (ds4_kernels.cu@cdcec14f:2480-2487), one block (bx of gx) and one thread (tx of bdim)
static void parent_part(const unsigned long long* plan, const int* idx, const unsigned long long* tab, uint8_t* stage, size_t stride, size_t bytes, int i, int bx,
                        int gx, int tx, int bdim) {
    if (plan[i] != 0) return;
    const unsigned long long p = tab[idx[i]];
    if (p == 0) return;
    const U4* src = reinterpret_cast<const U4*>(p);
    U4* dst = reinterpret_cast<U4*>(stage + static_cast<size_t>(i) * stride);
    const size_t n = bytes / 16;
    for (size_t o = static_cast<size_t>(bx) * bdim + tx; o < n; o += static_cast<size_t>(gx) * bdim) dst[o] = src[o];
}

int main() {
    const int k = 6, nexp = 16, gx = 64, bdim = 256;
    const size_t bytes = 4096 * 8 + 48, stride = (bytes + 4095) & ~static_cast<size_t>(4095);   // a tail word count that is not a multiple of the grid
    std::mt19937_64 rng(7);
    std::vector<std::vector<U4>> blobs(nexp, std::vector<U4>(bytes / 16 + 1));
    std::vector<unsigned long long> tab(nexp, 0);
    for (int e = 0; e < nexp; ++e) {
        for (U4& w : blobs[e]) w = {static_cast<unsigned>(rng()), static_cast<unsigned>(rng()), static_cast<unsigned>(rng()), static_cast<unsigned>(rng())};
        if (e % 3 != 1) tab[e] = reinterpret_cast<unsigned long long>(blobs[e].data());
    }
    const int idx[k] = {0, 1, 4, 7, 9, 15};
    const unsigned long long plan0[k] = {0, 0, 0x1000, 0, 0, 0};
    std::vector<U4> ref_buf(stride * k / 16), a_buf(stride * k / 16), b_buf(stride * k / 16);
    uint8_t* ref = reinterpret_cast<uint8_t*>(ref_buf.data());
    uint8_t* a = reinterpret_cast<uint8_t*>(a_buf.data());
    uint8_t* b = reinterpret_cast<uint8_t*>(b_buf.data());
    for (int i = 0; i < k; ++i)
        for (int bx = 0; bx < gx; ++bx)
            for (int tx = 0; tx < bdim; ++tx) {
                parent_part(plan0, idx, tab.data(), ref, stride, bytes, i, bx, gx, tx, bdim);
                one_stage::pick_copy_part<U4>(plan0, idx, tab.data(), a, stride, bytes, i, bx, gx, tx, bdim);
                one_stage::pick_copy_part(plan0, idx, tab.data(), b, stride, bytes, i, bx, gx, tx, bdim);
            }
    int bad = 0, moved = 0;
    if (std::memcmp(ref, a, stride * k) != 0) { std::printf("DS-ZC-WORD: the uint4 word copy differs from the parent\n"); ++bad; }
    if (std::memcmp(ref, b, stride * k) != 0) { std::printf("DS-ZC-WORD: the default word copy differs from the parent\n"); ++bad; }
    for (int i = 0; i < k; ++i) moved += plan0[i] == 0 && tab[idx[i]] != 0;
    if (moved == 0) { std::printf("DS-ZC-WORD: no pick moved (bad case)\n"); ++bad; }
    if (bad) return 1;
    std::printf("DS-ZC-WORD: ok (PickWord 16 bytes, align 16, uint4 fields; %d picks, 64 x 256 share, same bytes as the parent)\n", moved);
    return 0;
}
