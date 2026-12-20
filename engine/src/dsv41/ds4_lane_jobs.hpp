// src/dsv41/ds4_lane_jobs.hpp - lane-v2: how the CPU lane's batches are cut into jobs and which cores take them; shared by the engine
// (ds4_model.cu: cpu_experts_iq, pools_for) and /data/apps/build-dsv41/bench-cpulane.  Neither switch changes an output bit: every row is
// still one job's whole sum, whichever core runs it and however the rows are grouped.
#pragma once
#include "../one/core/one_lane_jobs.hpp"   // WP6: moved to the one tree
namespace strata::ds4 { namespace lane = ::strata::one::lane::jobs; }   // WP6 rev c: the DeepSeek name of the moved job plan
#include "ds4_lane_fmts.hpp"   // WP6F: the format rows of the DeepSeek module (MXFP4, IQ) for the core expert job
