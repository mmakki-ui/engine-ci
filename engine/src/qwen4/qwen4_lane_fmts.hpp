// qwen4_lane_fmts.hpp - the check of the expert tensor types of a Qwen4 file against the lane rows of the core. ASD-STE100. Host header, C++17.
// Unit U-B3b-2 wrote this file with the IQ lane rows and the pool start. Unit FMT lifted them into the core (one/fmt/iq256/rows_iq256.hpp: register_all, row_id_of_type;
// core/one_lane.hpp: init_pool); unit Q-REMOVE removed the old copies. What stays reads the loader of this family: a missing row is named by its tensor.
#pragma once

#include <string>

#include "qwen4_loader.hpp"
#include "qwen4_one_hub.hpp"
#include "../one/fmt/iq256/rows_iq256.hpp"

namespace qwen4::lane_fmts {

namespace L = ::strata::one::lane;
namespace U = ::strata::one::cpu::uqk;

inline bool is_uqk_row_type(int type) { return U::is_lane_type(type); }
inline int row_id_of_type(int type) {
    const int id = ::strata::one::cpu::iq256::row_id_of_type(type);
    return id >= 0 ? id : U::row_id(type);
}

inline bool is_expert_tensor(const std::string& name) { return name.find("_exps") != std::string::npos; }
// "" when every expert tensor of the trunk and of the drafter blocks has a registered row; else the text of the first tensor without one.
inline std::string first_missing_row(const Qwen4Loader& ldr) {
    auto check = [](const ld::OneTensorDesc* t) -> std::string {
        if (!is_expert_tensor(t->name)) return "";
        const int id = row_id_of_type(t->native);
        if (id >= 0 && L::find_fmt(id) != nullptr) return "";
        std::string s = "tensor " + t->name + " has ggml type " + std::to_string(t->native) + (t->type_name.empty() ? "" : " (" + t->type_name + ")") + " and no lane row";
        if (is_uqk_row_type(t->native)) s += " (set STRATA_ONE_UQK=1)";
        return s;
    };
    for (int il = 0; il < ldr.n_trunk(); ++il)
        for (const ld::OneTensorDesc* t : ldr.trunk_layer(il)) { const std::string s = check(t); if (!s.empty()) return s; }
    for (int j = 0; j < ldr.n_drafter(); ++j)
        for (const ld::OneTensorDesc* t : ldr.drafter_layer(j)) { const std::string s = check(t); if (!s.empty()) return s; }
    return "";
}

}  // namespace qwen4::lane_fmts
