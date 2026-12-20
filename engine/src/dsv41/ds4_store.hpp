// Strata. src/dsv41/ds4_store.hpp - FOLD-REST E3 (29 Nov 2026): an ALIAS of the core store. The body moved to one/core/one_store.hpp
// (one implementation for both engines, no change of logic). IO-MOVE: the OS layer and the IO queue are core bodies too; DeepSeek gives names only.
// The names strata::ds4::ExpertStore, ExpertStore::Cfg / LayerGeo / Policy / Vis / kSlack stay as they were for every caller (ds4_model.cu).
#pragma once
#include "ds4_env_tag.hpp"   // U8c: binary tag of the alias-row reader

#include "ds4_os.hpp"
#include "ds4_pool.hpp"
#include "../one/core/one_store.hpp"   // one/foldrest-E3: the store body

namespace strata::ds4 {

/// IO-MOVE: the store's OS layer is the core one (one/core/one_os.hpp); the IO queue is the core queue with the DeepSeek names (ds4_pool.hpp).
using StoreOs = ::strata::one::os::StoreOs;

using ExpertStore = strata::one::ExpertStoreT<StoreOs, IoQueue>;

}  // namespace strata::ds4
