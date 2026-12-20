// one/trace/one_trace_mark.cu - the word marker of the kernel trace (the text: one_trace_mark.hpp). ASD-STE100.
#include <cuda_runtime.h>
#include "one_trace_mark.hpp"

namespace strata::one {

__global__ void k_one_trace_mark() {}

void trace_mark_launch(cudaStream_t st, int M, int mode, int passes) {
    const dim3 grid(static_cast<unsigned>(M > 0 ? M : 1), static_cast<unsigned>(mode + 1), static_cast<unsigned>(passes > 0 ? passes : 1));
    k_one_trace_mark<<<grid, 1, 0, st>>>();
}

}  // namespace strata::one
