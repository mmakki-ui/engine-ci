// DSPARK-PARK, call site 2: one_main.cpp sends the row pair.park.oversize_keep (R_PARK_OVERSIZE) to the core ParkConfig.
// The one main runs with the toy family (tests/one/e2/toy_family.hpp), set to a family that does not page its KV (kv_pos_bytes NULL) so that the main starts the park store. The family serve_bind runs after the park store starts (one_main.cpp, the serve_bind call
// follows the keep.park.start call), so the spy below reads the cap of keep.park as the main set it. A main that does not call pcfg.set_oversize_keep_row(...) leaves
// the store default 64: the line "PARKROW_MAIN cap=7" is then absent and the test script fails. ASD-STE100. Host test, g++ only, no CUDA.
#define strata_one_family toy_strata_one_family_base
#include "e2/toy_family.hpp"
#undef strata_one_family
#include "strata/core/vmm.hpp"
#include "core/one_serve_keep.hpp"
#include <cstdio>

namespace {
typedef int (*serve_bind_fn)(strata_family*, void*, void*, char*, size_t);
serve_bind_fn g_base_bind = nullptr;
int spy_bind(strata_family* f, void* keep, void* draft, char* why, size_t nwhy) {
    const int rc = g_base_bind != nullptr ? g_base_bind(f, keep, draft, why, nwhy) : 0;
    std::printf("PARKROW_MAIN cap=%zu\n", static_cast<strata::one::serve::Keep*>(keep)->park.oversize_keep_cap());
    std::fflush(stdout);
    return rc;
}
}  // namespace

strata_family* strata_one_family(void) {
    strata_family* f = toy_strata_one_family_base();
    f->kv_pos_bytes = nullptr;   // a family that does not page its KV: the main then starts the park store with the whole-image port (a paged toy family gets no store: no device copy on the host)
    g_base_bind = f->serve_bind;
    f->serve_bind = spy_bind;
    return f;
}
namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool vmm_copy_d2d(void*, const void*, uint64_t) { return false; }
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
VmmChunk VmmRange::unmap(int64_t) { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
}  // namespace strata::core
