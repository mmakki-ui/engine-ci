// cpuk/ink_lane_group.inc - WP6F, 29 Nov 2026 (it replaces cpuk/one_lane_ink_rows.inc and the range functions of cpuk/cpuk_host_eval.inc). ASD-STE100.
// The Inkling2 module of the one CPU expert lane: it holds the MODEL DATA only (FABLE-CPU-FOLD.md section 1.3). The rows are in the core: core/kernels/cpu/rows_e2m1_f32.hpp (the format SF4)
// and core/kernels/cpu/rows_lin_q8.hpp (the formats S1_5 to S8_K). The job is in core/one_lane.hpp. This file gives (1) the format rows as data (id, block bytes, kind),
// (2) the matrix views of one expert body (gate, up, down), the caps of the activation and the job sizes (24 units and 96 rows), (3) the check of the SF4 row against the scalar parent row.
// Included inside namespace host_eval of cuda/ink_hybrid.cuh right after cpuk/cpuk_host_eval.inc; ink_host_avx2.h includes the core headers before (it needs InkHostExpertMeta, cpuk_half_lut_h, e4m3_lut_h, ink_sb_bytes).
namespace one_lane_ink {
namespace cpu = ::strata::one::cpu;
constexpr int kRbGu = 24, kRbDn = 96;   // the job sizes of CPUK v3: 24 units of gate/up, 96 rows of down
// The kind and the code offset of a linear format of the pack (the kind = the bits of one code; 1 = the trit form).
inline bool lin_kind(int code, int& kind, float& off) noexcept {
    switch (code) {
        case FMT_S1_5: kind = 1; off = 0.0f; return true;
        case FMT_S2_K: kind = 2; off = 1.5f; return true;
        case FMT_S3_K: kind = 3; off = 3.5f; return true;
        case FMT_S4_K: kind = 4; off = 7.5f; return true;
        case FMT_S5_K: kind = 5; off = 15.5f; return true;
        case FMT_S6_K: kind = 6; off = 31.5f; return true;
        case FMT_S8_K: kind = 8; off = 0.0f; return true;
        default: return false;
    }
}
// The views of one expert body: gate and up share the rows of the gate/up block (rows 2j and 2j+1 of the body hold gate j and up j), down is the second block.
// SF4: the codes and the scale plane of each matrix (the header: 4 floats, the outer scale of gate/up is hdr[0] / hdr[1], of down hdr[2] / hdr[3]).
// S_K: 9 blocks of ink_sb_bytes bytes for each row of gate or up; the rows 2p and 2p+1 of down share the 9 blocks of unit p; the activation of unit j is multiplied by 1 / f16(body[2 j]).
inline void make_group(const InkHostExpertMeta& hm, int expert, int n, const int* rows, ::one_lane_group& g) noexcept {
    constexpr int D = kInkHidden;
    constexpr int I = kInkInter;
    g = ::one_lane_group{};
    g.expert = expert; g.fmt = hm.gu_code; g.fmt_dn = hm.dn_code; g.n = n; g.rows = rows;
    g.units = I; g.hid = D; g.nh = 1;
    g.act_kind = 1; g.lim = 0.0f; g.cap_g = kInkSituBeta; g.cap_u = kInkSituLb; g.post_f16 = nullptr;
    g.rb_gu = kRbGu; g.rb_dn = kRbDn;
    const uint8_t* body = hm.body;
    float hdr[4] = {0.0f, 1.0f, 0.0f, 1.0f};
    if (hm.gu_code == FMT_SF4 || hm.dn_code == FMT_SF4) std::memcpy(hdr, body, 16);
    if (hm.gu_code == FMT_SF4) {
        const float w_outer = hdr[0] / hdr[1];
        const uint8_t* bp = body + 16;
        const uint8_t* bs = bp + (size_t)(2 * I) * (D / 2);
        g.gate[0] = one_mat{bp, (size_t)D, bs, (size_t)(D / 8), D, w_outer, 1, nullptr};                          // row j of gate = row 2j of the block
        g.up[0] = one_mat{bp + (D / 2), (size_t)D, bs + (D / 16), (size_t)(D / 8), D, w_outer, 1, nullptr};      // row j of up = row 2j+1
    } else {
        const size_t row_b = 9ull * (size_t) ink_sb_bytes(hm.gu_code);
        const uint8_t* gu_base = body + I * 2;
        g.gate[0] = one_mat{gu_base, 2 * row_b, nullptr, 0, D, 0.0f, 1, nullptr};
        g.up[0] = one_mat{gu_base + row_b, 2 * row_b, nullptr, 0, D, 0.0f, 1, nullptr};
        g.post_f16 = body;
    }
    if (hm.dn_code == FMT_SF4) {
        const float w_outer = hdr[2] / hdr[3];
        const uint8_t* bp = body + hm.dn_off;
        const uint8_t* bs = bp + (size_t)D * (I / 2);
        g.down[0] = one_mat{bp, (size_t)(I / 2), bs, (size_t)(I / 16), I, w_outer, 1, nullptr};
    } else {
        g.down[0] = one_mat{body + hm.dn_off, 9ull * (size_t) ink_sb_bytes(hm.dn_code), nullptr, 0, I, 0.0f, 2, nullptr};
    }
}
// First-use check of the SF4 row function against the scalar parent row (4 rows of 256 values from a fixed generator; 1 input and 3 inputs). 0 = equal bits.
inline int selfcheck() noexcept {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    auto rnd = [&s]() { s += 0x9e3779b97f4a7c15ULL; uint64_t z = s; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return (uint32_t)(z ^ (z >> 31)); };
    enum { R = 4, C = 256, T = 3 };
    static uint8_t p[R][C / 2], sc[R][C / 16];
    static float x[T][C], o[T][R];
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < C; ++i) x[t][i] = ((int)(rnd() & 0xFFFF) - 32768) / 32768.0f * 3.0f;
    for (int r = 0; r < R; ++r) {
        for (int i = 0; i < C / 2; ++i) p[r][i] = (uint8_t)(rnd() & 0xFF);
        for (int i = 0; i < C / 16; ++i) sc[r][i] = (uint8_t)(rnd() % 110 + 8);
    }
    const one_mat m{p[0], (size_t)(C / 2), sc[0], (size_t)(C / 16), C, 0.75f, 1, nullptr};
    one_cpu_fmt f = cpu::e2m1_f32::make_fmt(FMT_SF4, "SF4", cpuk_half_lut_h());
    const float* xp[T] = {x[0], x[1], x[2]};
    float* yp[T] = {o[0], o[1], o[2]};
    for (int n : {1, (int) T}) {
        f.rows(&f, &m, 0, R, xp, nullptr, n, yp);
        for (int t = 0; t < n; ++t)
            for (int r = 0; r < R; ++r) {
                const float ref = host_avx2::dot_sf4_row(p[r], sc[r], 0.75f, x[t], C, e4m3_lut_h());
                if (std::memcmp(&ref, &o[t][r], 4) != 0) return 1;
            }
    }
    return 0;
}
// Register the format rows once and make the lane (one lane for the process). false = a row was refused (the caller keeps the parent plan).
inline bool ensure(int n_threads) noexcept {
    static const int ok = [] {
        int r = ::strata::one::lane::register_fmt(cpu::e2m1_f32::make_fmt(FMT_SF4, "SF4", cpuk_half_lut_h(), &selfcheck), stderr);
        static const char* names[] = {"S1_5", "S2_K", "S3_K", "S4_K", "S5_K", "S6_K", "S8_K"};
        static const int codes[] = {FMT_S1_5, FMT_S2_K, FMT_S3_K, FMT_S4_K, FMT_S5_K, FMT_S6_K, FMT_S8_K};
        for (int i = 0; i < 7; ++i) {
            int kind = 0; float off = 0.0f;
            lin_kind(codes[i], kind, off);
            r &= ::strata::one::lane::register_fmt(cpu::lin_q8::make_fmt(codes[i], names[i], kind, ink_sb_bytes(codes[i]), off, 9), stderr);   // 9: v3 ran the activation quant as a round from 9 picks
        }
        return r;
    }();
    return ok == 1 && ::strata::one::lane::ensure_lane(n_threads) != nullptr;
}
}  // namespace one_lane_ink
