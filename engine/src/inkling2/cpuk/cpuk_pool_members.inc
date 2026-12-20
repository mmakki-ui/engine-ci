    // ==== WP6b (the one CPU lane): the CPUK host picks run on the ONE lane (core/one_lane.hpp; moved out of the core in rev c); this class keeps no pool for them ==========
    // The v3 text of this block (the 3-phase row-chunk pool: cpuk_take, cpuk_run, the Q8.1 arrays) is replaced. The v3 rules stay in the lane: one ticket by CAS
    // (the DeepSeek pool), every output element the whole sum of one job, the reduce in ascending slot order (det_reduce_slots_f32).
    static constexpr int kCpukCj = 24;                 // a gate/up chunk = 24 units a job (rb_gu of the table row); a down chunk = 96 rows (rb_dn)
    static constexpr int kCpukJobs = 16 * kInkTopK;    // the rows of h_v_y
    bool cpuk_on = false;
    ::one_lane_group cpuk_lg[kCpukJobs] = {};          // one group a ring pick (ring) or one group a verify group (cpuk_groups)
    int cpuk_lrow[kCpukJobs] = {};                     // the x row of each pick of the groups
    float* cpuk_ly[kCpukJobs] = {};                    // the output slot of each pick
    // submit and wait on the one lane. false = nothing started (the lane refused: the caller runs the parent plan, as in v3 when cpuk_can said no)
    bool cpuk_lane_run(int ng, const float* x, int x_stride) noexcept {
        if (!host_eval::one_lane_ink::ensure(n_threads)) return false;
        const ::one_lane_job job{0, ng, cpuk_lg, x, x_stride, nullptr, cpuk_ly};
        const one_lane_ticket t = one_lane_submit(&job);
        if (t <= 0) return false;
        one_lane_wait(t);
        return true;
    }
    bool cpuk_ring() noexcept {
        if (cur_nj <= 0 || cur_nj > kCpukJobs) return false;
        for (int j = 0; j < cur_nj; ++j)
            if (!host_eval::cpuk_can(host_meta[cur_layer * n_experts + cur_eid[j]])) return false;
        for (int j = 0; j < cur_nj; ++j) {
            const InkHostExpertMeta& hm = host_meta[cur_layer * n_experts + cur_eid[j]];
            cpuk_lrow[j] = 0;                          // every pick of a ring has the same x (cur_x, x_stride 0)
            host_eval::one_lane_ink::make_group(hm, cur_eid[j], 1, &cpuk_lrow[j], cpuk_lg[j]);   // WP6F: the views of the body (model data), the job is the core job
            cpuk_ly[j] = const_cast<float*>(h_bell->y[cur_slot_k[j]]);
        }
        return cpuk_lane_run(cur_nj, cur_x, 0);
    }
    bool cpuk_groups(int layer, int ng) noexcept {
        int jn = 0;
        for (int gi = 0; gi < ng; ++gi) {
            const auto& grp = verify_groups[gi];
            if (!host_eval::cpuk_can(host_meta[layer * n_experts + grp.eid])) return false;
            for (int k = 0; k < grp.count; ++k) {
                const int m = grp.pids[k] / kInkTopK;
                if (m < 0 || m >= 16 || grp.out_slots[k] < 0 || grp.out_slots[k] >= kCpukJobs) return false;
            }
            jn += grp.count;
        }
        if (jn <= 0 || jn > kCpukJobs || ng > kCpukJobs) return false;
        jn = 0;
        for (int gi = 0; gi < ng; ++gi) {
            const auto& grp = verify_groups[gi];
            const InkHostExpertMeta& hm = host_meta[layer * n_experts + grp.eid];
            const int j0 = jn;
            for (int k = 0; k < grp.count; ++k) {
                const int pid = grp.pids[k];
                const int os  = grp.out_slots[k];
                h_v_p[os] = pid;
                cpuk_lrow[jn] = pid / kInkTopK;        // the x row m of this pick in h_v_x
                cpuk_ly[jn]   = h_v_y + (size_t)os * kInkHidden;
                ++jn;
            }
            host_eval::one_lane_ink::make_group(hm, grp.eid, grp.count, &cpuk_lrow[j0], cpuk_lg[gi]);   // WP6F
        }
        return cpuk_lane_run(ng, h_v_x, kInkHidden);
    }
