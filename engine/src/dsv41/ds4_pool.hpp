// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_pool.hpp - the DeepSeek engine's CPU workers: run(n, fn) runs fn(0..n-1) on the workers and the caller and
// returns when every job is done.  The design is glmfast::Workers' (src/core/glm_fast_state.hpp): one 64-bit ticket
// (generation << 32 | next index) claimed by CAS, so a worker that wakes late for an older batch can never take a job
// of the current one; idle workers spin for a while, then sleep on a condition variable.
#pragma once
#include "ds4_env_tag.hpp"   // U8c: binary tag of the alias-row reader

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "../one/core/one_io.hpp"   // one/foldrest-I1: the IO thread set; IO-MOVE: the read queue (IoQueueT), io_sum64
#include "ds4_os.hpp"
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace strata::ds4 {

}  // namespace strata::ds4
#include "../one/core/one_lane_pool.hpp"   // WP6: class Pool and the umwait helpers moved to the one tree
namespace strata::ds4 {
using namespace ::strata::one::lane::pool;   // WP6 rev c: the moved names stay visible in the DeepSeek namespace (the core holds no model name)

// IO-MOVE (CORE-REDESIGN-14dec sections 10.5 and 11.5): the read queue moved to one/core/one_io.hpp (one body). The S4 state and
// the counters stay here (family code); the queue reaches them through IoHooks. The other names are alias rows.
// lane-v27 (ds4_model.cu, DS4_ROWS27=1): the S4 conversion the io threads call (dir +1 pack, -1 unpack; null: none) and DS4_S4_CHECK's
// counts (W1 ok / bad: a store read's S4 bytes unpacked against what was read; C3 ok / bad: a copy out of the store against the file)
inline void (*io_s4_conv)(int dir, const uint8_t* src, uint8_t* dst, uint32_t rows, uint32_t rb) = nullptr;
inline std::atomic<bool> io_s4_check{false};
inline std::atomic<long> io_s4_ck[4];
inline std::atomic<bool> io_s4_seed_w1{false};   // (DS4_S4_SEED=W1: the store's reads left unpacked - the test of the check)
// lane-v32 (ds4_model.cu, DS4_ROWS27=1; DS4_STORE_SUMS=0: off): a store slot's matrix has a checksum of its bytes in the file's layout
// (io_sum64, mixed with layer / expert / matrix by the store).  io_sum_ck: the io threads' copies out of the store (C3) - ok, bad (the
// file read instead), bad and the file not readable either; io_sum_w1: checksums written by the store's reads (W1)
inline std::atomic<long> io_sum_ck[3];
inline std::atomic<long> io_sum_w1{0};
// lane-v34: S4 unpacks the io threads refused because the job's rows x row bytes are not its length (a job that carried another matrix's
// S4 fields; 0 since lane-v34's fix in flow_pump - kept as the guard that such a job can never write past its place again)
inline std::atomic<long> io_s4_refused{0};
using ::strata::one::io_sum64;
/// The hooks of the DeepSeek queue: the names of ds4_os.hpp (os::IoNames) and the state above.
struct IoHooks : os::IoNames {
    using Conv = void (*)(int dir, const uint8_t* src, uint8_t* dst, uint32_t rows, uint32_t rb);
    static Conv s4_conv() { return io_s4_conv; }
    static bool s4_check() { return io_s4_check.load(std::memory_order_relaxed); }
    static bool s4_seed_w1() { return io_s4_seed_w1.load(std::memory_order_relaxed); }
    static void count_s4(int i) { io_s4_ck[i].fetch_add(1); }
    static long count_refused() { return io_s4_refused.fetch_add(1, std::memory_order_relaxed); }
    static void count_sum(int i) { io_sum_ck[i].fetch_add(1, std::memory_order_relaxed); }
    static long sum_bad() { return io_sum_ck[1].load(std::memory_order_relaxed); }
    static void count_sum_w1() { io_sum_w1.fetch_add(1, std::memory_order_relaxed); }
};
using IoQueue = ::strata::one::IoQueueT<IoHooks>;

}  // namespace strata::ds4
