// ==== ink/cpuk (lever CPUK v3, class A in tier-2): canonical slot reduction + row-chunked expert ranges ======================
inline void det_reduce_slots_f32(const float* const* slot_y, const float* slot_w, int n_slots, int cols, float* out) noexcept {
    // Deterministic ascending slot-order reduction k = 0..n_slots-1 (matches k_ink_moe_reduce8; invariant to worker completion order).
    for (int d = 0; d < cols; ++d) {
        float acc = 0.0f;
        for (int k = 0; k < n_slots; ++k) {
            if (slot_y[k]) acc += slot_y[k][d] * slot_w[k];
        }
        out[d] = acc;
    }
}
inline const float* cpuk_half_lut_h() noexcept {   // ink/cpuk fix 1: C++11 thread-safe static init (0.5f * e4m3)
    struct Tbl {
        float t[256];
        Tbl() noexcept {
            const float* e4 = e4m3_lut_h();
            for (int c = 0; c < 256; ++c) t[c] = 0.5f * e4[c];
        }
    };
    static const Tbl tbl{};
    return tbl.t;
}
inline bool cpuk_fmt_ok(int c) noexcept {
    return c == FMT_SF4 || c == FMT_S1_5 || c == FMT_S2_K || c == FMT_S3_K || c == FMT_S4_K || c == FMT_S5_K || c == FMT_S6_K || c == FMT_S8_K;
}
inline bool cpuk_can(const InkHostExpertMeta& em) noexcept {   // a RAM body in a format that the ranges below cover
    return em.body != nullptr && cpuk_fmt_ok(em.gu_code) && cpuk_fmt_ok(em.dn_code);
}
// WP6F: cpuk_gu_range and cpuk_dn_range moved into the core rows (core/kernels/cpu/rows_e2m1_f32.hpp, rows_lin_q8.hpp); the views of a body are in cpuk/ink_lane_group.inc.
