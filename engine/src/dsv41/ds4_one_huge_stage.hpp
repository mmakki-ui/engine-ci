// ds4_one_huge_stage.hpp - WP4: the DeepSeek stage engine through the one core (consolidation, 29 Nov 2026). ASD-STE100.
// Included by ds4_model.cu only (needs cuda_runtime.h). The stage buffer (ds4_model.cu: the load, the call of stage_core) comes from OneDevStage (one_dev_stage.cuh ->
// one_huge_alloc: one STATE record, the 8 GB ledger), the same engine as the Inkling2 stage. DeepSeek cannot use a cut size: SHRINK is a
// FAULT here (record + text). allow4k = pinned 4 KB pages, PIN4K record. release_all() runs at the teardown (ds4_model.cu:2221) and the
// ledger returns to 0; a failed allocation holds nothing.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "../one/core/one_dev_stage.cuh"
#include "ds4_one_huge.hpp"

namespace ds4_one_huge {

inline std::vector<std::unique_ptr<OneDevStage>>& stages() {
    static std::vector<std::unique_ptr<OneDevStage>> v;
    return v;
}
// The stage buffer of one chunk (n bytes + 64, rounded up to 2 MB). true = p holds a registered buffer; false = FAULT (err, nothing held).
inline bool stage_core(size_t n, uint8_t*& p, std::string& err) {
    auto s = std::make_unique<OneDevStage>();
    const int m = one_huge_stage_mode(mode());   // U-DS-LANE-CFG (DS-007): STRATA_ONE_HUGE unset = allow4k, the rule of the parent line
    const int rc = s->alloc("ds4.stage", n + 64, m, false);
    if (rc == 0 && s->res.kind == ONE_HUGE_SHRUNK) {   // the stage needs the whole size: a cut buffer is a fault
        std::snprintf(s->res.why, sizeof s->res.why, "the stage needs %zu bytes, the cut size holds %zu", n + 64, s->res.got);
        s->res.kind = ONE_HUGE_FAULT;
        one_huge_record(&s->res, "ds4.stage", m);
        const std::string w = s->res.why;
        s->release();
        err = std::string("ds4: STRATA_ONE_HUGE=") + one_huge_mode_name(m) + ": huge-page staging got a cut size (" + w + ")";
        return false;
    }
    if (rc != 0) {
        err = std::string("ds4: STRATA_ONE_HUGE=") + one_huge_mode_name(m) + ": huge-page staging failed (" + s->res.why + ")";
        return false;
    }
    p = static_cast<uint8_t*>(s->res.p);
    stages().push_back(std::move(s));
    return true;
}
// The teardown: unregister, unmap, and give the bytes back to the ledger.
inline void release_all() {
    for (auto& s : stages()) s->release();
    stages().clear();
}

}  // namespace ds4_one_huge
