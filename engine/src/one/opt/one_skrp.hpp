// one_skrp.hpp - ONE core (mechanism): the S_K plane layout of lever SKRP (PORT-MOEK, 29 Nov 2026). ASD-STE100.
// Design: batch66/NOTES-SKRP.md section 5 (Neon WRITE-MOE rank 2). An S_K superblock is SB bytes: a 6-byte header (f16 d, 4 scale
// bytes) and SB - 6 payload bytes. The parent region is n_sb superblocks one after the other. The plane region has the same bytes in
// another order: the payload plane (n_sb x (SB - 6) B) first, then the header plane (n_sb x 6 B). The region size does not change
// (card-room term 0 MiB). SB - 6 is 64 / 96 / 128 / 160 / 192 / 256 for S2_K..S8_K: each payload starts 32-byte aligned when the
// region base is 32-byte aligned. S1_5 / S1_25 (52 / 42 payload bytes) are not repacked (one_skrp_fmt_ok = false).
// Host functions: one_skrp_repack / one_skrp_unrepack (the inverse). Address functions: host and device (ONE_SKRP_HD).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(__CUDACC__)
#define ONE_SKRP_HD __host__ __device__ __forceinline__
#else
#define ONE_SKRP_HD inline
#endif

namespace one_skrp {
constexpr int kHdr = 6;
// the S_K code ids of the parent (cuda/ink_cuda.cuh:158-163 InkFmt: S2_K = 2 .. S6_K = 6, S8_K = 8) and their superblock bytes (ink_sb_bytes)
ONE_SKRP_HD int sb_bytes(int code) {
    switch (code) { case 2: return 70; case 3: return 102; case 4: return 134; case 5: return 166; case 6: return 198; case 8: return 262; default: return 0; }
}
ONE_SKRP_HD size_t pay_off(size_t k, int SB) { return k * (size_t)(SB - kHdr); }                                   // payload of superblock k
ONE_SKRP_HD size_t hdr_off(size_t k, size_t n_sb, int SB) { return n_sb * (size_t)(SB - kHdr) + k * (size_t)kHdr; } // header of superblock k

// parent -> plane, in place through a scratch buffer (tmp grows to the region size). n_sb superblocks of SB bytes at p.
inline void repack(uint8_t* p, size_t n_sb, int SB, std::vector<uint8_t>& tmp) {
    tmp.resize(n_sb * (size_t)SB);
    for (size_t k = 0; k < n_sb; ++k) {
        const uint8_t* s = p + k * (size_t)SB;
        std::memcpy(tmp.data() + hdr_off(k, n_sb, SB), s, kHdr);
        std::memcpy(tmp.data() + pay_off(k, SB), s + kHdr, (size_t)(SB - kHdr));
    }
    std::memcpy(p, tmp.data(), tmp.size());
}
// plane -> parent (the inverse; the host test and a demote path use it)
inline void unrepack(uint8_t* p, size_t n_sb, int SB, std::vector<uint8_t>& tmp) {
    tmp.resize(n_sb * (size_t)SB);
    for (size_t k = 0; k < n_sb; ++k) {
        uint8_t* d = tmp.data() + k * (size_t)SB;
        std::memcpy(d, p + hdr_off(k, n_sb, SB), kHdr);
        std::memcpy(d + kHdr, p + pay_off(k, SB), (size_t)(SB - kHdr));
    }
    std::memcpy(p, tmp.data(), tmp.size());
}
// one Inkling2 expert body: inv_sq (inter x 2 B), GU region (2 x inter rows x hidden / 256 superblocks), DN region at dn_off
// ((hidden / 2) pairs x 9 superblocks). Returns the regions repacked (0, 1 or 2): a region of another format stays parent.
inline int repack_body(uint8_t* body, int gu_code, int dn_code, uint64_t dn_off, int inter, int hidden, std::vector<uint8_t>& tmp) {
    int n = 0;
    const int sgu = sb_bytes(gu_code), sdn = sb_bytes(dn_code);
    if (sgu > 0) { repack(body + (size_t)inter * 2, (size_t)2 * inter * (hidden / 256), sgu, tmp); ++n; }
    if (sdn > 0) { repack(body + dn_off, (size_t)(hidden / 2) * 9, sdn, tmp); ++n; }
    return n;
}
}  // namespace one_skrp
