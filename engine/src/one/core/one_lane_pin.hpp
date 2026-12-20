// core/one_lane_pin.hpp - WP6, 29 Nov 2026. Pin one thread to one CPU. Same body as os::pin_thread of ds4_os.hpp (lines 574-583 of the
// DeepSeek tree), in the namespace strata::one::lane, so that the Inkling2 tree has no dependency on ds4_os.hpp.
#pragma once
#include <thread>
#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#endif
namespace strata::one::lane {
inline void pin_thread(std::thread& t, int cpu) {
#if defined(_WIN32)
    if (cpu >= 0 && cpu < 64) SetThreadAffinityMask((HANDLE) t.native_handle(), (DWORD_PTR) 1 << cpu);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(t.native_handle(), sizeof(set), &set);
#endif
}
}  // namespace strata::one::lane
