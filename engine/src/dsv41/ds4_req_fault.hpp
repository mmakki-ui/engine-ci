// Strata. src/dsv41/ds4_req_fault.hpp - unit U5c HOLD-FAULT (15 Dec 2026). ASD-STE100.
// Rows R10 and D22 of desk/qwen4/plan/rulings/CORE-REDESIGN-14dec.md (the exit of the process when the store has no free slot) and row D43 of
// desk/qwen4/plan/reviews/GAPS-15dec-r0.md (an Engram row that could not be read counted as zeros).
// A request fault is a read that was lost while a request ran. The request ends on ONE line; the process and the other conversations go on.
// Any thread sets the fault (the CPU lane, a reader thread of the Engram rows). The caller of the model takes it, at the place where the
// host waits for the card, BEFORE the token of that step is used. The first fault stays; later ones of the same call do not replace it.
#pragma once

#include <atomic>
#include <cstring>
#include <mutex>
#include <string>

namespace strata::ds4 {

/// The start of the error text of a request fault. The serve loop tests it with is_request_fault().
inline constexpr char kRequestFaultTag[] = "request fault: ";

inline bool is_request_fault(const std::string& e) {
    return e.compare(0, sizeof(kRequestFaultTag) - 1, kRequestFaultTag) == 0;
}

class ReqFault {
public:
    /// Sets the fault. true: this is the first fault since the last clear or take, and its text stays.
    bool set(const std::string& why) {
        std::lock_guard<std::mutex> lk(mu_);
        if (on_.load(std::memory_order_relaxed)) return false;
        why_ = why;
        on_.store(true, std::memory_order_release);
        return true;
    }
    /// A fault is set now (a cheap test for the CPU lane, which calls it for each layer).
    bool now() const { return on_.load(std::memory_order_acquire); }
    /// true: a fault was set. err gets kRequestFaultTag and its text, and the fault is cleared.
    bool take(std::string& err) {
        if (!on_.load(std::memory_order_acquire)) return false;
        std::lock_guard<std::mutex> lk(mu_);
        err = std::string(kRequestFaultTag) + why_;
        why_.clear();
        on_.store(false, std::memory_order_release);
        return true;
    }
    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        why_.clear();
        on_.store(false, std::memory_order_release);
    }

private:
    std::atomic<bool> on_{false};
    std::mutex mu_;
    std::string why_;
};

}  // namespace strata::ds4
