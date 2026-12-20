// one/trace/one_trace_mark.hpp - the word marker of the kernel trace (ds4_ktrace2), for every CUDA family. ASD-STE100.
// trace_mark_launch puts ONE empty kernel on stream st. Its grid M x (mode + 1) x passes says which step runs (M rows; mode 0 plain or read,
// 1 batched, 2 tree verify, 3 draft; passes of the layer loop). The kernel is k_one_trace_mark in its own translation unit (one_trace_mark.cu),
// so the module of a family's base kernels keeps its device code. The caller decides when (Inkling2: only with INK_TRACE).
#pragma once
#include <cuda_runtime_api.h>

namespace strata::one {
void trace_mark_launch(cudaStream_t st, int M, int mode, int passes);
}  // namespace strata::one
