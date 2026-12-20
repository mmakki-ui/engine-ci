#pragma once
// Process-lifetime reload expert budget reuse for DeepSeek (ESC-hsds-load3pt-0438).

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace ds4_one_budget {

struct BudgetKey {
    std::string pack_id;
    uint64_t params_fnv = 0;
    int dev_id = 0;
    uint64_t vram_experts_bits = 0;
    int64_t reserve_mib = 0;

    bool operator==(const BudgetKey& o) const {
        return pack_id == o.pack_id && params_fnv == o.params_fnv && dev_id == o.dev_id &&
               vram_experts_bits == o.vram_experts_bits && reserve_mib == o.reserve_mib;
    }
};

// Returns canonical pack path matching swap's pack identity when realpath succeeds.
inline std::string canonical_pack_id(const std::string& pack) {
    if (pack.empty()) return "";
#if !defined(_WIN32)
    char resolved[PATH_MAX];
    if (::realpath(pack.c_str(), resolved) != nullptr) return std::string(resolved);
#endif
    std::string clean = pack;
    while (clean.size() > 1 && clean.back() == '/') clean.pop_back();
    return clean;
}

inline BudgetKey make_key(const std::string& pack,
                          uint64_t params_fnv,
                          int dev_id,
                          double vram_experts,
                          int64_t reserve_mib) {
    BudgetKey k;
    k.pack_id = canonical_pack_id(pack);
    k.params_fnv = params_fnv;
    k.dev_id = dev_id;
    const double ve = (vram_experts == 0.0) ? 0.0 : vram_experts;
    static_assert(sizeof(ve) == sizeof(k.vram_experts_bits), "double must be 64-bit");
    std::memcpy(&k.vram_experts_bits, &ve, sizeof(k.vram_experts_bits));
    k.reserve_mib = reserve_mib;
    return k;
}

class Store {
public:
    // First load stores budget_now untouched; reloads at or above reuse it, below log and use current.
    double resolve(const BudgetKey& key, double budget_now, std::FILE* log) {
        std::lock_guard<std::mutex> lk(mu_);
        for (const Entry& e : entries_) {
            if (!(e.key == key)) continue;
            if (budget_now >= e.budget_b) return e.budget_b;
            if (log != nullptr) {
                std::fprintf(log, "ds4: reload budget %.2f MiB below first load %.2f MiB; using current budget\n",
                             budget_now / 1048576.0, e.budget_b / 1048576.0);
            }
            return budget_now;
        }
        entries_.push_back(Entry{key, budget_now});
        return budget_now;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
    }

private:
    struct Entry {
        BudgetKey key;
        double budget_b;
    };
    std::mutex mu_;
    std::vector<Entry> entries_;
};

inline Store& global_store() {
    static Store s;
    return s;
}

inline double resolve(const BudgetKey& key, double budget_now, std::FILE* log) {
    return global_store().resolve(key, budget_now, log);
}

}   // namespace ds4_one_budget
