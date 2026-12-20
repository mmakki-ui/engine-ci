// core/expert_store.hpp - ink/one-es1 (ONE ENGINE, ONE-ENGINE-DESIGN-v3.md section 3(b)): the expert store interface.
// The E2 layout reads expert bodies only through this interface, never through a file format (gap 1, HANDOFF.md:148).
// Every implementation answers the tier-1 accessors (design 3(b), the HIGH fix); the defaults: not pinned, no device alias.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <cstdlib>
#include <algorithm>   // ink/one-rps
#include <atomic>      // ink/one-rps
#include <mutex>       // ink/one-rps
#include <thread>      // ink/one-rps
#include "strata/artifact/strata_reader.hpp"
#include "../../one/core/one_env.hpp"   // LD2: the one reader of the switch STRATA_ONE_PLACE

namespace ink_core {

// ink/one-es2: INK_E2_GGUF=1 = E2 in the GGUF / safetensors loader (with INK_E2=1); unset = the parent path. Read once; "1" only.
// LD2 (PLACE on GGUF, FABLE-PLAN-2040 19.12.2): the one name STRATA_ONE_PLACE is read through the one reader (core/one_env.hpp) FIRST:
//   "1" = E2 on a file, "0" = off, any other value = [one-fault], exit 2. STRATA_ONE_PLACE unset = the old name INK_E2_GGUF, byte for byte as before.
//   The alias row is ALIAS|STRATA_ONE_PLACE|INK_E2_GGUF|check:1>1,0>0|ink (check only): both names set with different values = [one-fault], exit 2.
inline bool e2_gguf_on() {
    static const bool v = [] {
        const char* one = ::strata::one::env::one("STRATA_ONE_PLACE");
        if (one != nullptr && *one != '\0') {
            if (std::strcmp(one, "1") == 0) return true;
            if (std::strcmp(one, "0") != 0) ::strata::one::env::bad("STRATA_ONE_PLACE", one, "0 or 1");
            return false;
        }
        const char* s = ::strata::one::env::old("INK_E2_GGUF");
        return s != nullptr && std::strcmp(s, "1") == 0;
    }();
    return v;
}

using ExpertEntry = strata::artifact::StrataExpertEntry;   // one directory entry: the strata reader and every adapter use it

class ExpertStore {
public:
    virtual ~ExpertStore() = default;
    virtual const char* format_name() const = 0;
    virtual const std::vector<ExpertEntry>& dir() = 0;                     // by layer; within a layer the expert id is in the entry
    virtual const std::vector<uint16_t>& load_order() = 0;                 // the pack's load order (may be empty)
    // the body of directory entry di (e = dir()[di]) into dst (e.body_bytes bytes); false + err on a read fault
    virtual bool read_body(int di, const ExpertEntry& e, uint8_t* dst, std::string& err) = 0;
    // tier-1 direct reads (design 3(b)): a store that holds a pinned, device-mapped copy answers true / its device pointer
    virtual bool pinned(int /*layer*/, int /*expert*/) const { return false; }
    virtual const uint8_t* device_alias(int /*layer*/, int /*expert*/) const { return nullptr; }
};

// The strata pack: the reader's section 4, read at the entry's body offset (the call the E2 code made before ink/one-es1).
class StrataReaderStore final : public ExpertStore {
public:
    void bind(strata::artifact::StrataFileReader* r) { rd_ = r; }
    const char* format_name() const override { return "strata"; }
    const std::vector<ExpertEntry>& dir() override { return rd_->expert_directory(); }
    const std::vector<uint16_t>& load_order() override { return rd_->vram_load_order(); }
    bool read_body(int /*di*/, const ExpertEntry& e, uint8_t* dst, std::string& err) override {
        return rd_->read_at(rd_->header().sections[4].file_offset + e.body_offset, dst, e.body_bytes, err);
    }
private:
    strata::artifact::StrataFileReader* rd_ = nullptr;
};

// Any InkModelFile (strata, GGUF, safetensors): the adapter's read_expert_body. The body must have the directory's size.
template <typename ModelFileT>
class ModelFileStore final : public ExpertStore {
public:
    void bind(const ModelFileT* mf) { mf_ = mf; }
    const char* format_name() const override { return mf_ ? source_kind_name(mf_->kind) : "none"; }
    const std::vector<ExpertEntry>& dir() override { return mf_->expert_directory(); }
    const std::vector<uint16_t>& load_order() override { return mf_->vram_load_order; }
    bool read_body(int di, const ExpertEntry& e, uint8_t* dst, std::string& err) override {
        if (!mf_->read_expert_body((size_t)di, tmp_, err)) return false;
        if (tmp_.size() != (size_t)e.body_bytes) {
            err = "ink/one-es1: expert " + std::to_string(di) + ": the body has " + std::to_string(tmp_.size()) +
                  " bytes, the directory says " + std::to_string((unsigned long long)e.body_bytes);
            return false;
        }
        std::memcpy(dst, tmp_.data(), tmp_.size());
        return true;
    }
private:
    const ModelFileT* mf_ = nullptr;
    std::vector<uint8_t> tmp_;
};

// ink/one-rps (ONE-ES3): a store over a base store for a file whose experts are repacked at load (a GGUF quant with no card
// kernel -> SF4). dir() = the base directory with the repacked entry (body bytes, dn offset, codes) for each expert of need;
// prepare() repacks into memory; read_body() copies from memory (an expert with no repack: the base store). The E2 layout
// reads the repacked bodies from memory in place of the file bodies.
class RepackedStore final : public ExpertStore {
public:
    void bind(ExpertStore* base, const std::vector<uint8_t>& need, size_t body_bytes, size_t dn_offset, uint8_t code) {
        base_ = base;
        need_ = need;
        dir_ = base->dir();
        need_.resize(dir_.size(), 0);
        n_need_ = 0;
        for (size_t di = 0; di < dir_.size(); ++di) {
            if (!need_[di]) continue;
            dir_[di].body_bytes = static_cast<uint32_t>(body_bytes);
            dir_[di].dn_offset = static_cast<uint32_t>(dn_offset);
            dir_[di].gu_code_id = code;
            dir_[di].dn_code_id = code;
            ++n_need_;
        }
        bodies_.clear();
        ready_ = false;
    }
    bool bound() const { return base_ != nullptr; }
    int n_repacked() const { return n_need_; }
    size_t bytes_in_memory() const {
        size_t b = 0;
        for (const auto& v : bodies_) b += v.size();
        return b;
    }
    // true when need is the repack set of this store (the loader's own set; 0 / 1 values)
    bool same_need(const std::vector<uint8_t>& need) const {
        if (base_ == nullptr || need.size() != need_.size()) return false;
        for (size_t i = 0; i < need.size(); ++i) if ((need[i] != 0) != (need_[i] != 0)) return false;
        return true;
    }
    const char* format_name() const override { return base_ ? base_->format_name() : "none"; }
    const std::vector<ExpertEntry>& dir() override { return dir_; }
    const std::vector<uint16_t>& load_order() override { return base_->load_order(); }
    // Repack every expert of need into memory: a layer (layer_experts directory entries) at a time, the file bodies read in
    // sequence, then fn on n_threads threads. fn(raw, file_entry, out, out_dn_off, err) -> bool. The result must have the
    // directory's size and dn offset. false + err on a fault (nothing is kept ready).
    template <typename RepackFn>
    bool prepare(int layer_experts, unsigned n_threads, RepackFn&& fn, std::string& err) {
        ready_ = false;
        if (base_ == nullptr) { err = "ink/one-rps: the repacked store is not bound"; return false; }
        const std::vector<ExpertEntry>& fdir = base_->dir();
        const int n = static_cast<int>(dir_.size());
        const int E = std::max(1, layer_experts);
        if (static_cast<int>(fdir.size()) != n) { err = "ink/one-rps: the base directory changed its size"; return false; }
        bodies_.assign(static_cast<size_t>(n), std::vector<uint8_t>());
        for (int l0 = 0; l0 < n; l0 += E) {
            const int l1 = std::min(n, l0 + E);
            bool any = false;
            for (int di = l0; di < l1; ++di) any = any || (need_[static_cast<size_t>(di)] != 0);
            if (!any) continue;
            std::vector<std::vector<uint8_t>> raw(static_cast<size_t>(l1 - l0));
            for (int di = l0; di < l1; ++di) {
                if (!need_[static_cast<size_t>(di)]) continue;
                raw[static_cast<size_t>(di - l0)].resize(static_cast<size_t>(fdir[static_cast<size_t>(di)].body_bytes));
                if (!base_->read_body(di, fdir[static_cast<size_t>(di)], raw[static_cast<size_t>(di - l0)].data(), err)) return false;
            }
            std::atomic<int> next{l0};
            std::atomic<bool> good{true};
            std::mutex mu;
            std::string perr;
            std::vector<std::thread> th;
            const unsigned nt = std::max(1u, n_threads);
            th.reserve(nt);
            for (unsigned t = 0; t < nt; ++t) {
                th.emplace_back([&]() {
                    for (;;) {
                        const int di = next.fetch_add(1);
                        if (di >= l1 || !good.load(std::memory_order_relaxed)) break;
                        const size_t u = static_cast<size_t>(di);
                        if (!need_[u]) continue;
                        uint32_t dn = 0;
                        std::string lerr;
                        std::vector<uint8_t>& rb = raw[static_cast<size_t>(di - l0)];
                        bool ok = fn(static_cast<const uint8_t*>(rb.data()), fdir[u], bodies_[u], dn, lerr);
                        const uint32_t want_b = dir_[u].body_bytes, want_dn = dir_[u].dn_offset;
                        if (ok && (bodies_[u].size() != static_cast<size_t>(want_b) || dn != want_dn)) {
                            ok = false;
                            lerr = "ink/one-rps: expert " + std::to_string(di) + ": the repacked body has " + std::to_string(bodies_[u].size()) +
                                   " bytes and dn offset " + std::to_string(dn) + ", the directory says " + std::to_string(want_b) + " and " +
                                   std::to_string(want_dn);
                        }
                        if (!ok) {
                            std::lock_guard<std::mutex> lk(mu);
                            good.store(false);
                            if (perr.empty()) perr = lerr.empty() ? std::string("ink/one-rps: the repack failed") : lerr;
                            break;
                        }
                        rb.clear();
                        rb.shrink_to_fit();
                    }
                });
            }
            for (auto& w : th) w.join();
            if (!good.load()) { err = perr; release(); return false; }
        }
        ready_ = true;
        return true;
    }
    bool read_body(int di, const ExpertEntry& e, uint8_t* dst, std::string& err) override {
        if (base_ == nullptr || di < 0 || static_cast<size_t>(di) >= need_.size()) {
            err = "ink/one-rps: expert " + std::to_string(di) + " is not in the repacked store";
            return false;
        }
        if (!need_[static_cast<size_t>(di)]) return base_->read_body(di, e, dst, err);
        const size_t want = static_cast<size_t>(e.body_bytes);
        if (!ready_ || bodies_[static_cast<size_t>(di)].size() != want) {
            err = "ink/one-rps: expert " + std::to_string(di) + ": no repacked body of " + std::to_string(want) + " bytes in memory";
            return false;
        }
        std::memcpy(dst, bodies_[static_cast<size_t>(di)].data(), want);
        return true;
    }
    void release() {
        std::vector<std::vector<uint8_t>>().swap(bodies_);
        ready_ = false;
    }
private:
    ExpertStore* base_ = nullptr;
    std::vector<uint8_t> need_;
    std::vector<ExpertEntry> dir_;
    std::vector<std::vector<uint8_t>> bodies_;
    int n_need_ = 0;
    bool ready_ = false;
};

}  // namespace ink_core
