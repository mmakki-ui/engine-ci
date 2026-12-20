// ink_one_conv.h - one/conv (UB-T3): the Inkling2 adapter of core/one_conv_disk.hpp (B3b). ASD-STE100.
// The core is the same file for the DeepSeek adapter (B3c). HOST-I: the park store itself (the RAM park list of --slot-cache-mib and the disk layer of
// STRATA_ONE_PFX_DISK / --conversation-cache-dir) is the core one, core/one_park.hpp ParkStore (lifted from the class that was here). This file
// holds only the Inkling2 data: the model identity, the 8 GiB default cap, the park calls of the backend as a port and the log tag.
// Pictures: the parent serve loop keeps no checkpoint for a prompt with pictures (prompt_ckpt_prefix stays empty), so no picture list is passed (empty).
// Switch: STRATA_ONE_PFX_DISK=<absolute folder> (core conv_disk_dir). The CLI flag --conversation-cache-dir wins when both are given.
// Unset, empty or 0, and no flag: the store is off and the serve loop runs its parent lines. A bad value: exit 2 (core).
#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "ink_backend.h"
#include "../one/core/one_conv_disk.hpp"
#include "../one/core/one_park.hpp"   // ParkStore, ParkPort, ParkConfig
#include "../one/core/one_place.hpp"  // one_row_num_from (HOST-I: copies ink_one_conv.h alone with one/core)

namespace ink_one_conv {

// U-ADAPT-INK: the default cap when a folder is set and no --conversation-cache-gb is given comes from pair.conv.cap_default_mib (CARRIED: 8192 MiB).
inline int64_t cap_default_bytes() {
    double mib = 0.0;
    return one_row_num_from(strata_one_params_facts(), "pair.conv.cap_default_mib", &mib) && mib > 0.0
        ? (static_cast<int64_t>(mib) << 20) : 0LL;
}


/// The engine and model part of the identity string: engine build, model file (name, size, build string, a hash of its first and last MiB). The backend adds its layout part.
inline std::string model_identity(const std::string& version, const std::string& base, const std::string& path, const std::string& build) {
    uint64_t fp = 0, fsz = 0;
    std::error_code fec;
    fsz = static_cast<uint64_t>(std::filesystem::file_size(path, fec));
    if (FILE* mfp = std::fopen(path.c_str(), "rb")) {
        std::vector<uint8_t> chunk(1u << 20);
        size_t got = std::fread(chunk.data(), 1, chunk.size(), mfp);
        fp = strata::one::conv_hash64(chunk.data(), got);
        if (fsz > (2u << 20) && std::fseek(mfp, -static_cast<long>(1u << 20), SEEK_END) == 0) {
            got = std::fread(chunk.data(), 1, chunk.size(), mfp);
            fp = strata::one::conv_hash64(chunk.data(), got, fp);
        }
        std::fclose(mfp);
    }
    char idb[512];
    std::snprintf(idb, sizeof idb, "strata-inkling-%s;model=%s;size=%llu;build=%s;fp=%016llx;", version.c_str(), base.c_str(), static_cast<unsigned long long>(fsz),
                  build.c_str(), static_cast<unsigned long long>(fp));
    return std::string(idb);
}

// The 5 park calls of the backend as the port of the core park store (core/one_park.hpp ParkStore). The old loop and the wrap of the one loop use it.
// A call that the backend does not do answers "cannot" (can_park false, an empty identity, a null state), so the store stays off as before.
inline strata::one::serve::ParkPort park_port(ink2::InkBackend* be) {
    strata::one::serve::ParkPort p;
    p.can_park = [be]() { return be->can_park(); };
    p.layout_identity = [be]() { return be->conversation_identity(); };
    p.park = [be](int slot, int n) { return be->park_slot(slot, n); };
    p.from_bytes = [be](const uint8_t* b, size_t n) { return be->parked_from_bytes(b, n); };
    p.unpark = [be](int slot, int n, strata::one::serve::ParkedState& st) { return be->unpark_slot(slot, n, st); };
    return p;
}

}  // namespace ink_one_conv
