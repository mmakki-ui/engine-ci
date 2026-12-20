// ds4_one_conv.hpp - one/core: the DeepSeek adapter of the conversation disk cache (UB-T3, FABLE-PLAN-2040 19.12 B3c). ASD-STE100.
// The core body is one_conv_disk.hpp (unit B3a): one file per parked conversation, an identity header, the token ids, an opaque
// payload, a hash, a cap with LRU. It holds no model type. This file gives the core the DeepSeek view:
//   identity  = "ds4|" + Model::slot_identity() + "|ctx=" + max_context   (the model files, the engine build, the layout)
//   tokens    = the tokens of the conversation (Model::tokens())
//   payload   = the bytes of Model::slot_save() WITHOUT a change. They hold their own identity, tokens and restore points
//               (Model::slot_save and Model::slot_load, ds4_model.cu), so the file needs no second header and Model::slot_load() judges them again.
//   pictures  = none. Model::slot_save() refuses a state with pictures (Model::slot_save, the `if (!imgs.empty())` refusal, ds4_model.cu:8866).
// Switch (read by the core reader strata::one::conv_disk_dir, one_conv_disk.hpp; unset = the parent slot files, bit for bit):
//   STRATA_ONE_PFX_DISK=<absolute folder>   the folder of the core cache. Unset, empty or "0": off. A relative path: exit 2 (the core rule).
//   The cap is the parent cap (STRATA_DS4_SLOT_GB, slot_budget in ds4_main.cpp): no second switch.
// The core takes the disk part of the sessions only. The RAM slots, the pick of a slot and the restore points stay in ds4_main.cpp.
// The core takes a conversation that the prompt continues WHOLE (the upstream rule: tokens are a prefix of the prompt). The parent
// folder also takes a part-way restore point from a file; the core folder does not (open point 1 of x5/B3c/REPORT.md).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <type_traits>
#include <vector>

#include "../one/core/one_core.hpp"
#include "../one/core/one_state.hpp"
#include "../one/core/one_conv_disk.hpp"   // unit B3a: strata::one::ConvDisk, ConvPic, conv_disk_dir
#include "ds4_one_rows.hpp"   // U-ADAPT-DS4: pair.conv.min_free_mib

namespace ds4_one_conv {

static_assert(std::is_same<int32_t, int>::value, "one/conv: the prompt tokens (int) and the state tokens (int32_t) are one type");

// U-ADAPT-DS4: the guard of slot_write_file (under this free space nothing is written) is the row pair.conv.min_free_mib of the pair file (CARRIED: the parent guard, 8 GB).
inline uint64_t min_free_default() { return (uint64_t) ds4_one_rows::rowi("pair.conv.min_free_mib") << 20; }

struct Cfg {
    bool on = false;
    std::string dir;
    uint64_t cap_bytes = 0;
};

// The switch, read one time by the core reader. A bad value: one [one-fault] line, exit 2.
// Call validate() early (before the model load) so that a bad value also stops a run without --serve.
inline const std::string& dir() {
    static const std::string d = strata::one::conv_disk_dir();
    return d;
}
inline void validate() { (void) dir(); }

// The config: the folder of the switch (empty = off) and the parent cap as the core cap.
inline Cfg make_cfg(uint64_t parent_cap) {
    Cfg c;
    c.cap_bytes = parent_cap;
    c.dir = dir();
    c.on = !c.dir.empty();
    return c;
}

// The identity string of the core header.
inline std::string identity(const std::string& slot_identity, int64_t max_ctx) {
    return "ds4|" + slot_identity + "|ctx=" + std::to_string((long long) max_ctx);
}

// The parent guard: true when `dir` has the room for a write.
inline bool room_ok(const std::string& dir, uint64_t min_free = min_free_default()) {
    std::error_code ec;
    const auto sp = std::filesystem::space(dir, ec);
    return ec || sp.available >= min_free;   // (a failed query does not stop a write: the core write reports its own fault)
}

// The adapter on the core class strata::one::ConvDisk (one_conv_disk.hpp).
class Image {
public:
    bool active() const { return open_; }
    void set_min_free(uint64_t b) { min_free_ = b; }   // a test sets it; the product keeps the parent 8 GB

    bool open(const Cfg& c, const std::string& slot_identity, int64_t max_ctx, std::string& err) {
        open_ = false;
        if (!c.on) return false;
        open_ = disk_.open(c.dir, c.cap_bytes, identity(slot_identity, max_ctx), err);
        dir_ = c.dir;
        return open_;
    }

    // One conversation to the folder. bytes = the Model::slot_save bytes. false: not written (err says why).
    // A folder that did not open writes nothing here (the caller does not fall back to the parent files).
    bool put(const std::vector<int32_t>& tokens, const std::vector<uint8_t>& bytes, std::string& err) {
        if (!open_) { err = "the conversation cache is not open"; return false; }
        if (tokens.empty() || bytes.empty()) { err = "an empty conversation"; return false; }
        if (!room_ok(dir_, min_free_)) { err = "under " + std::to_string((unsigned long long) (min_free_ >> 30)) + " GB free in " + dir_; return false; }
        const std::vector<strata::one::ConvPic> none;
        return disk_.save(tokens, none, bytes.data(), bytes.size(), err);
    }

    // The longest stored conversation that the prompt continues whole, with more than `floor` tokens. false: none.
    // On true: payload = the bytes for Model::slot_load, n_prefix = its token count (the n_pos of slot_load).
    bool take(const std::vector<int>& prompt, size_t floor, std::vector<uint8_t>& payload, size_t& n_prefix, std::string& note) {
        if (!open_) return false;
        const std::vector<int32_t> ids(prompt.begin(), prompt.end());
        const std::vector<strata::one::ConvPic> none;
        std::vector<uint8_t> pl;
        int n = 0;
        if (!disk_.load_best(ids, none, pl, n, note, (int) floor)) return false;   // (min_prefix = floor: the core skips shorter files)
        if (n <= 0 || (size_t) n <= floor) return false;
        payload = std::move(pl);
        n_prefix = (size_t) n;
        return true;
    }

    size_t count() const { return disk_.count(); }
    uint64_t total_bytes() const { return disk_.total_bytes(); }
    size_t dropped() const { return disk_.dropped(); }
    size_t evicted() const { return disk_.evicted(); }

private:
    strata::one::ConvDisk disk_;
    std::string dir_;
    uint64_t min_free_ = min_free_default();
    bool open_ = false;
};

using CoreImage = Image;

}  // namespace ds4_one_conv
