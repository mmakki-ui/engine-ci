// qwen4_trace.hpp - the pick recorder of the Qwen4 experts. ASD-STE100. Host header, C++17.
// Unit U-B3c-1 wrote this file with the T1 T6 T8 T9 T10 T12 record writer of the old Qwen4 main. The one loop writes the one trace (core/one_trace.hpp, units TRACE-CORE and TRACE-Q4), so
// unit Q-REMOVE removed the writer and its start (desk/qwen4/plan/rulings/RULING-TRACE-ONE.md section 8.4). The pick recorder stays for unit TRACE-PICK (section 7 of the ruling): it gets
// its feeders on the one loop, and the one main reads STRATA_ONE_PICK_OUT into pick_out(). Until then no file of the engine calls it (tests/one/qwen4_picks_test.cpp does).
// No model name, no model size, no PC number: the shape comes from configure().
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

namespace qwen4_trace {

// The path of the pick table. "" = off: the recorder keeps no table and writes no file.
inline std::string& pick_out() { static std::string p; return p; }
inline bool pick_on() { return !pick_out().empty(); }

// ---- the recorder: acc_hist totals, the pick table, the union histogram ----------------------------------------------------------------------------------------------------
struct AccPos { int drafted = 0, accepted = 0; };

class LayoutPicksRecorder {
public:
    // n_layers = m.num_hidden_layers, n_experts = m.n_routed_experts, top_k = m.num_experts_per_tok, k_max = the most draft positions of a step (0 = no bound).
    void configure(int n_layers, int n_experts, int top_k, int k_max) {
        std::lock_guard<std::mutex> lk(mu_);
        n_layers_ = n_layers; n_experts_ = n_experts; top_k_ = top_k; k_max_ = k_max;
        acc_.assign((size_t) std::max(k_max, 0), AccPos{});
        steps_ = 0;
        picks_.clear(); bad_ids_ = 0;
        union_hist_.clear(); union_max_ = 0; union_sum_ = 0; union_steps_ = 0;
        if (pick_on() && n_layers > 0 && n_experts > 0) picks_.assign((size_t) n_layers * (size_t) n_experts, 0ULL);
        if (pick_on() && n_layers > 0 && n_experts > 0 && top_k > 0) {
            union_max_ = n_experts;   // u = 1 .. min(n_experts, M_total * top_k); the table is sized for the first bound
            union_hist_.assign((size_t) n_layers * (size_t) union_max_, 0ULL);
        }
    }
    int k_max() const { return k_max_; }
    // The per-position totals of one measure-phase step. hist[j-1] = [drafted_j, accepted_j].
    void add_acc(const std::vector<AccPos>& hist) {
        std::lock_guard<std::mutex> lk(mu_);
        if (acc_.size() < hist.size()) acc_.resize(hist.size());
        for (size_t j = 0; j < hist.size(); ++j) { acc_[j].drafted += hist[j].drafted; acc_[j].accepted += hist[j].accepted; }
        ++steps_;
    }
    std::vector<AccPos> acc() const { std::lock_guard<std::mutex> lk(mu_); return acc_; }
    long long steps() const { std::lock_guard<std::mutex> lk(mu_); return steps_; }
    static double alpha(const AccPos& p) { return p.drafted > 0 ? (double) p.accepted / (double) p.drafted : 0.0; }
    // The host form of the router top-k epilogue count (the card form left with unit Q-REMOVE: it had no caller).
    // An id outside 0 .. n_experts - 1 is not counted in the table; it is counted in bad_ids().
    void add_picks(int layer, const int32_t* ids, int n) {
        if (!pick_on()) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (layer < 0 || layer >= n_layers_ || picks_.empty()) { bad_ids_ += n > 0 ? n : 0; return; }
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= n_experts_) { ++bad_ids_; continue; }
            ++picks_[(size_t) layer * (size_t) n_experts_ + (size_t) ids[i]];
        }
    }
    // The counts that the card holds (a D2H copy of the device table [n_layers, n_experts]) added to the table.
    void add_counts(const uint64_t* c, size_t n) {
        if (!pick_on()) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < n && i < picks_.size(); ++i) picks_[i] += c[i];
    }
    // One step: the union of layer `layer` has u different experts (1 .. min(n_experts, M_total * top_k)).
    bool add_step_union(int layer, int u, int m_total) {
        if (!pick_on()) return true;
        std::lock_guard<std::mutex> lk(mu_);
        const long long bound = std::min<long long>(n_experts_, (long long) m_total * top_k_);
        if (layer < 0 || layer >= n_layers_ || u < 1 || u > bound || union_hist_.empty()) return false;
        ++union_hist_[(size_t) layer * (size_t) union_max_ + (size_t) (u - 1)];
        union_sum_ += u; ++union_steps_;
        return true;
    }
    std::vector<uint64_t> picks() const { std::lock_guard<std::mutex> lk(mu_); return picks_; }
    std::vector<uint64_t> union_hist() const { std::lock_guard<std::mutex> lk(mu_); return union_hist_; }
    long long bad_ids() const { std::lock_guard<std::mutex> lk(mu_); return bad_ids_; }
    int n_layers() const { return n_layers_; }
    int n_experts() const { return n_experts_; }
    int union_max() const { return union_max_; }

    // The pick table, the form of the profile that one_profile_read reads (one_place.hpp: the DS rows form): NO header, u32 counts, one row of n_experts values for each of
    // the n_layers rows (n_layers = m.num_hidden_layers: the trunk rows first, then the drafter row). A count above 4294967295 is written as 4294967295 and counted in *clamped.
    // one_profile_read(path, n_trunk, n_experts) takes the first n_trunk rows (the size of the file is n_trunk .. n_trunk + 8 rows); one_profile_read_rows(.., extra_rows) takes the rest too.
    // The union histogram goes to <path>.union (u32 n_layers, u32 union_max, then n_layers x union_max u64 counts; the column u - 1 counts the steps with u different experts).
    bool write_picks(const std::string& path, long long* clamped, std::string* why) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (picks_.empty()) { if (why) *why = "no pick table (STRATA_ONE_PICK_OUT is off or configure was not called)"; return false; }
        const std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (f == nullptr) { if (why) *why = "cannot open " + tmp; return false; }
        long long cl = 0;
        std::vector<uint32_t> row(picks_.size());
        for (size_t i = 0; i < picks_.size(); ++i) { if (picks_[i] > 0xFFFFFFFFULL) { row[i] = 0xFFFFFFFFu; ++cl; } else row[i] = (uint32_t) picks_[i]; }
        bool ok = std::fwrite(row.data(), 4, row.size(), f) == row.size();
        ok = (std::fclose(f) == 0) && ok;
        if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) { if (why) *why = "cannot write " + path; return false; }
        if (clamped) *clamped = cl;
        if (!union_hist_.empty()) {
            const std::string up = path + ".union";
            std::FILE* g = std::fopen(up.c_str(), "wb");
            if (g == nullptr) { if (why) *why = "cannot open " + up; return false; }
            const uint32_t h[2] = {(uint32_t) n_layers_, (uint32_t) union_max_};
            bool ok2 = std::fwrite(h, 4, 2, g) == 2 && std::fwrite(union_hist_.data(), 8, union_hist_.size(), g) == union_hist_.size();
            ok2 = (std::fclose(g) == 0) && ok2;
            if (!ok2) { if (why) *why = "cannot write " + up; return false; }
        }
        return true;
    }
    double union_mean() const { std::lock_guard<std::mutex> lk(mu_); return union_steps_ > 0 ? (double) union_sum_ / (double) union_steps_ : 0.0; }

private:
    mutable std::mutex mu_;
    int n_layers_ = 0, n_experts_ = 0, top_k_ = 0, k_max_ = 0, union_max_ = 0;
    std::vector<AccPos> acc_;
    long long steps_ = 0, bad_ids_ = 0, union_sum_ = 0, union_steps_ = 0;
    std::vector<uint64_t> picks_, union_hist_;
};
inline LayoutPicksRecorder& recorder() { static LayoutPicksRecorder r; return r; }

}  // namespace qwen4_trace
