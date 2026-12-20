// core/one_graph_host_env.hpp - A3 (AOT2): the switch STRATA_ONE_GRAPH_HOST, without any CUDA header (both models read it at start). ASD-STE100.
// Unset, empty or 0 = the parent eager path, bit for bit. 1 = on. Any other value = a fault, exit 2.
#pragma once
#include <cstring>
#include "one_env.hpp"

namespace one_graph_host {

inline constexpr const char* kEnv = "STRATA_ONE_GRAPH_HOST";

// 0 = parent, 1 = host nodes. Read at each call (a profile overlay can arrive after the first call).
inline int mode() {
    const char* s = strata::one::env::one(kEnv);
    if (s == nullptr || s[0] == '\0' || std::strcmp(s, "0") == 0) return 0;
    if (std::strcmp(s, "1") == 0) return 1;
    strata::one::env::bad(kEnv, s, "0 or 1");
}
inline bool on() { return mode() == 1; }

}  // namespace one_graph_host
