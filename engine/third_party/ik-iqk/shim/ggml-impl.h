// ggml-impl.h - GAP-LP (L12 LANE-PARTS), 29 Nov 2026. ASD-STE100. The SHIM of ik_llama.cpp ggml/src/ggml-impl.h for the iqk units only.
// The desk copy of ik_llama.cpp (commit 7c00f87) has no ggml-impl.h. iqk_gemm_iquants.cpp and iqk_gemm_1bit.cpp need from it only:
// the x86 intrinsics, assert, ggml.h, and the two F16 macros (desk g++ probe 29 Nov 22:14: 0 other errors).
// The macros are the F16C form of the x86 ggml (one instruction, the same value as the table form for every finite f16).
#pragma once
#include <immintrin.h>
#include <cassert>
#include "ggml.h"
#define GGML_FP16_TO_FP32(x) _cvtsh_ss(x)
#define GGML_FP32_TO_FP16(x) _cvtss_sh(x, 0)
