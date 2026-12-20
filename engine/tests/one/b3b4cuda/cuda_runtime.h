// cuda_runtime.h - U-B3b-4 DESK SHIM (not the CUDA header). It adds to the shim of U-B3b-3 (../b3b3cuda/cuda_runtime.h) what qwen4_hc.cu and the extracted GDN conv kernel use.
#pragma once
#include "../b3b3cuda/cuda_runtime.h"
#include <cstring>
#define __launch_bounds__(...)
inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float __expf(float x) { return std::exp(x); }
template <class T> inline T __ldg(const T* p) { return *p; }
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0, cudaStreamCaptureStatusActive = 1 };
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = cudaStreamCaptureStatusNone; return cudaSuccess; }
