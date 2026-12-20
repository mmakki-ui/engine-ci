// qwen4_one_hub.hpp - U-B3b-1 (step B3b, DESIGN-QWEN4.md section 5). ASD-STE100. Host header, C++17.
// Include every header in one/core and the read split in one/opt.
// Only nvcc includes the device stage and the CUDA VRAM guard.
#pragma once

#include "../one/core/kernels/cpu/one_act.hpp"
#include "../one/core/kernels/cpu/one_cpu_kernels.hpp"
#include "../one/core/kernels/one_uqk.hpp"
#include "../one/core/one_admit.hpp"
#include "../one/core/one_alias.hpp"
#include "../one/core/one_cache.hpp"
#include "../one/core/one_calib.hpp"
#include "../one/core/one_clock.hpp"
#include "../one/core/one_conv_disk.hpp"
#include "../one/core/one_convert.hpp"
#include "../one/core/one_core.hpp"
#include "../one/core/one_drafter.hpp"
#include "../one/core/one_env.hpp"
#include "../one/core/one_facts.hpp"
#include "../one/core/one_family.hpp"
#include "../one/core/one_graph_cache.hpp"
#include "../one/core/one_graph_host_env.hpp"
#include "../one/core/one_huge.hpp"
#include "../one/core/one_io.hpp"
#include "../one/core/one_io_env.hpp"
#include "../one/core/one_kv.hpp"
#include "../one/core/one_lane.hpp"
#include "../one/core/one_lane_common.hpp"
#include "../one/core/one_lane_env.hpp"
#include "../one/core/one_lane_jobs.hpp"
#include "../one/core/one_lane_pin.hpp"
#include "../one/core/one_lane_pool.hpp"
#include "../one/core/one_lane_wait.hpp"
#include "../one/core/one_layer_sweep.hpp"
#include "../one/core/one_lend.hpp"
#include "../one/core/one_loader.hpp"
#include "../one/core/one_lookup.hpp"
#include "../one/core/one_mover.hpp"
#include "../one/core/one_os.hpp"
#include "../one/core/one_params.hpp"
#include "../one/core/one_park.hpp"
#include "../one/core/one_parked.hpp"
#include "../one/core/one_place.hpp"
#include "../one/core/one_prefix.hpp"
#include "../one/core/one_proto.hpp"
#include "../one/core/one_reader.hpp"
#include "../one/core/one_sample.hpp"
#include "../one/core/one_sched.hpp"
#include "../one/core/one_serve.hpp"
#include "../one/core/one_serve_draft.hpp"
#include "../one/core/one_serve_keep.hpp"
#include "../one/core/one_serve_slots.hpp"
#include "../one/core/one_serve_step.hpp"
#include "../one/core/one_session_mem.hpp"
#include "../one/core/one_stage_plan.hpp"
#include "../one/core/one_stage_ring.hpp"
#include "../one/core/one_state.hpp"
#include "../one/core/one_store.hpp"
#include "../one/core/one_store_cap.hpp"
#include "../one/core/one_tier.hpp"
#include "../one/core/one_trace.hpp"
#include "../one/core/one_vmm_pool.hpp"
#include "../one/core/one_vram_guard.hpp"

#include "../one/opt/one_read_split.hpp"   // RD1 read split (B0-35)

#if defined(__CUDACC__)
#include "../one/core/one_vram_guard_cuda.hpp"
#include "../one/core/one_dev_stage.cuh"
#endif

namespace qwen4_one_hub {
// The count of core headers that the hub includes in a CUDA translation unit (checked by qwen4_loader_guard_test against the folder).
inline constexpr int kCoreHeaders = 60;
}  // namespace qwen4_one_hub
