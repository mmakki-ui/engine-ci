// core/kernels/cpu/one_cpu_kernels.hpp - WP6F, 29 Nov 2026. ASD-STE100. The ONE interface of the CPU expert rows (FABLE-CPU-FOLD.md section 1.2).
// A format is a ROW OF DATA (one_cpu_fmt): block size, code bits, block bytes, the scale table, the code offset, and the functions of its arithmetic class.
// The lane (core/one_lane.hpp) holds the one expert job. It calls only fmt->prep, fmt->prep_blocks, fmt->rows and fmt->gu_fused.
// This file holds NO model name and NO model number (E3). The id of a row is the format number of the pack. The module of the engine gives it when it registers the row.
// The plain form (gate_up / down) and the pick form (gu_pick / dn_pick) of WP6 rev e are deleted: ONE row form is left (the group form, n inputs for each call).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define ONE_CPU_X86 1
#if defined(__GNUC__) || defined(__clang__)
#define ONE_CPU_AVX2 __attribute__((target("avx2,fma,f16c")))   /* the row text is built for the baseline; it runs only where one_cpu_avx2_ok() says yes */
#else
#define ONE_CPU_AVX2
#endif
#else
#define ONE_CPU_AVX2
#endif

/* One matrix view: row r is at w + (r / unit_rows) * row_stride. A format with unit_rows 2 keeps the rows 2p and 2p+1 in one unit.
 * sc / sc_stride: the scale plane of a format with blk_bytes 0. k: the values of one row. outer: the outer scale of the matrix. aux: a pointer that only the row function reads. */
struct one_mat {
    const uint8_t* w;
    size_t row_stride;
    const uint8_t* sc;
    size_t sc_stride;
    int k;
    float outer;
    int unit_rows;
    const void* aux;
};

struct one_cpu_fmt;
/* y[i] is the place of row r0 for the input i: the value of row r is y[i][r - r0]. x[i] is the F32 input, xs[i] the input after fmt->prep (nullptr when the format has no prep). */
typedef void (*one_rows_fn)(const one_cpu_fmt* f, const one_mat* m, int r0, int r1, const float* const* x, const void* const* xs, int n, float* const* y);
/* Gate rows and up rows [r0, r1) of one expert with the activation in the same call (a format that makes both in one pass). act[i][r - r0] is the result. */
typedef void (*one_gu_fn)(const one_cpu_fmt* f, const one_mat* gate, const one_mat* up, int r0, int r1, const void* const* xs, int n, float* const* act, float lim);

struct one_cpu_fmt {
    int id;                 /* the format id of the pack (or of the file) */
    const char* name;
    int blk_vals;           /* values in a scale block: 16, 32, 64, 256 */
    int code_bits;          /* bits of one code */
    int blk_bytes;          /* bytes of one block; 0 = the codes and the scales are in two planes */
    const float* scale_lut; /* the dequantization table of the scale byte (nullptr = none) */
    float code_off;         /* the code offset of a linear format */
    size_t (*act_bytes)(const one_cpu_fmt* f, int k);                                                /* bytes of one prepared input of k values (nullptr = no prep) */
    void (*prep)(const one_cpu_fmt* f, const float* x, int k, void* xs);         /* x -> xs */
    void (*prep_blocks)(const one_cpu_fmt* f, const float* x, int b0, int b1, void* xs, int k);   /* blocks [b0, b1) of a k-value input; x at block b0 (nullptr = whole vector only) */
    one_rows_fn rows;
    one_gu_fn gu_fused;     /* optional */
    int max_n;              /* the most inputs of one rows() call (0 = 8) */
    int prep_round_min;     /* from this many prep items a round on the pool (0 = never); the switch OVERLAP overrides */
    int (*self_check)(void);/* 0 = the rows equal the reference rows; a row with a bad check is not registered */
    const char* source;     /* file:line of the text of the rows */
};

namespace strata::one::lane {

inline std::vector<one_cpu_fmt>& fmts() { static std::vector<one_cpu_fmt> t; return t; }
/* 1 = registered (a row with the same id is replaced), 0 = refused (the self check failed: one line, the old row stays) */
inline int register_fmt(const one_cpu_fmt& f, FILE* log = stderr) {
    if (f.rows == nullptr && f.gu_fused == nullptr) return 0;
    if (f.self_check != nullptr && f.self_check() != 0) {
        if (log != nullptr) std::fprintf(log, "[one-fault] lane format %s (%s): self check failed, row not registered\n", f.name, f.source);
        return 0;
    }
    for (auto& e : fmts())
        if (e.id == f.id) { e = f; return 1; }
    fmts().push_back(f);
    return 1;
}
inline const one_cpu_fmt* find_fmt(int id) {
    for (const auto& e : fmts())
        if (e.id == id) return &e;
    return nullptr;
}
/* The run-time check of the AVX2 rows (the unit rule: the rows are built with a function attribute and run only where this says yes). */
inline bool cpu_avx2_ok() {
#if defined(ONE_CPU_X86) && (defined(__GNUC__) || defined(__clang__))
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    return ok;
#else
    return false;
#endif
}

}  // namespace strata::one::lane
