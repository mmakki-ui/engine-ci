// ds4_one_place.hpp - WP5 adapter (consolidation, 29 Nov 2026). The hub calls apply(): the package has no switch of its own to resolve,
// the aliases STRATA_ONE_PLACE / STRATA_ONE_ROUTE / STRATA_ONE_LEND are rows of the alias file (WP2). Off = the parent path.
#pragma once
#include "../one/core/one_place.hpp"
namespace ds4_one_place {
template <class... A> inline bool apply(const A&...) { return true; }
}  // namespace ds4_one_place
