// qwen4_moe_mover.hpp - the types of one group of expert picks and the device calls of the expert set (MoeBackend). ASD-STE100. Host header, C++17, no CUDA type.
// Unit U-B3b-4 wrote this file with a 3-tier mover. Unit Q-EXP replaced the mover (qwen4_family_exp.hpp on the core pool and mover::route_step); unit Q-REMOVE removed it
// (ruling desk/qwen4/plan/rulings/ESC-Q-EXP.md section 6). The callers of MoeBackend are ExpertSet and ExpertRunner; the card side is CudaMoeBackend (qwen4_trunk_ops.cu).
// No model or PC number: the byte sizes come from the tensors (ExpertW).
#pragma once

#include <unistd.h>   // before one_place.hpp (one_lane.hpp: environ)

#include <cstdint>
#include <string>
#include <vector>

#include "../one/core/one_lane.hpp"
#include "qwen4_hooks.hpp"
#include "qwen4_layer_bind.hpp"

namespace qwen4 {

// One group of picks of the same expert on the card: the body address and the entries (entry e = token * n_used + pick; the token is e / n_used).
struct DevGroup {
    uint64_t addr = 0;
    int expert = 0;
    std::vector<int> entries;
};
// The groups of the lane (CPU) for one layer. `rows[i]` is the token row list of group i; `entries[i]` the entries. finalize() sets the pointers of one_lane_group.
struct LaneBatch {
    std::vector<one_lane_group> groups;
    std::vector<std::vector<int>> rows, entries;
    one_lane_job job{};
    void finalize(int layer) {
        for (size_t i = 0; i < groups.size(); ++i) groups[i].rows = rows[i].data();
        job.layer = layer; job.n_groups = (int) groups.size(); job.groups = groups.data();
    }
};

// The device and thread calls (qwen4_trunk_ops.cu implements them; a bad call returns false with a reason in `why`).
class MoeBackend {
public:
    virtual ~MoeBackend() = default;
    virtual bool fetch_routes(const int32_t* ids_dev, int n, std::vector<int32_t>* out, std::string* why) = 0;
    virtual bool alloc_dev(int64_t bytes, uint64_t* base, std::string* why) = 0;
    virtual bool put_dev(uint64_t dst, const void* src, int64_t n, std::string* why) = 0;
    virtual bool alloc_stage(int slots, int64_t slot_bytes, uint64_t* base, std::string* why) = 0;
    virtual bool stage_put(uint64_t dst, const void* src, int64_t n, std::string* why) = 0;
    // Runs every group on the card: x [n_tok, hidden]; the result of entry e goes to parts + e * hidden.
    // The layer il tells the backend the types of the bodies (the layout of one expert blob).
    virtual bool run_dev(int il, const std::vector<DevGroup>& groups, const float* x, int n_tok, float* parts, std::string* why) = 0;
    // Runs the lane batch (reads x on the host, writes the result rows of the entries into parts) and waits.
    virtual bool run_lane(const LaneBatch& batch, const float* x, int n_tok, float* parts, std::string* why) = 0;
    // Waits for the stream of the backend (the copy call sync of the family port). The default is for a backend with no stream.
    virtual bool sync(std::string* why) { (void) why; return true; }
    // Maximum routed entries (n_tok * n_used) that run_dev_resident accepts (0 = no cap).
    virtual int dev_route_max_entries() const { return 0; }
    // Runs all routed picks of a tier-0 uniform-stride layer on the card without a host round trip.
    virtual bool run_dev_resident(int il, const float* x, int n_tok, const int32_t* ids_dev, uint64_t base, int64_t stride, float* parts, std::string* why) {
        (void) il; (void) x; (void) n_tok; (void) ids_dev; (void) base; (void) stride; (void) parts;
        if (why != nullptr) *why = "run_dev_resident: not implemented";
        return false;
    }
};

}  // namespace qwen4
