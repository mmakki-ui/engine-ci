// ink_rep_probe.h - WP6REP (29 Nov 2026). The repeat probe of the tier-2 run. INK_REPTRACE=1 only; unset = no effect. ASD-STE100.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace ink_rep {
inline int lvl() noexcept {   // CPUREP (1 Dec 2026): 0 = off; 1 = the CPU hash and the Y hash with a stream sync a visit; 2 = no sync: hashes of x, the y_pair slots and y_out written by a device kernel into mapped host memory, printed at the next visit start
    static const int v = [] { const char* s = std::getenv("INK_REPTRACE"); return s != nullptr ? std::atoi(s) : 0; }();
    return v;
}
inline bool on() noexcept { return lvl() == 1; }
inline bool on2() noexcept { return lvl() == 2; }
inline bool any() noexcept { return lvl() >= 1; }
inline uint64_t fnv64(const void* p, size_t n) noexcept {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}
inline std::atomic<unsigned long long>& seq() noexcept { static std::atomic<unsigned long long> s{0}; return s; }
// the CPU output rows of one visit (pinned host memory, written by the lane; read here after run_verify_groups returned)
inline void cpu_out(int ip, int M, int n_rows, const float* rows, int hidden) noexcept {
    if (!any() || rows == nullptr || n_rows <= 0) return;
    std::fprintf(stderr, "[ink-rep] {\"seq\":%llu,\"tp\":\"CPU\",\"ip\":%d,\"M\":%d,\"n\":%d,\"h\":\"%016llx\"}\n", seq().fetch_add(1), ip, M, n_rows,
                 (unsigned long long)fnv64(rows, (size_t)n_rows * (size_t)hidden * sizeof(float)));
}
// the 8-slot sum of one visit (device memory y_out, M rows): the stream is synchronised, the rows are copied and hashed
inline void y_out(cudaStream_t st, int ip, int M, const float* d_y, int hidden) noexcept {
    if (!on() || d_y == nullptr || M <= 0) return;
    std::vector<float> h((size_t)M * (size_t)hidden);
    if (cudaStreamSynchronize(st) != cudaSuccess) return;
    if (cudaMemcpy(h.data(), d_y, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    std::fprintf(stderr, "[ink-rep] {\"seq\":%llu,\"tp\":\"Y\",\"ip\":%d,\"M\":%d,\"h\":\"%016llx\"}\n", seq().fetch_add(1), ip, M,
                 (unsigned long long)fnv64(h.data(), h.size() * sizeof(float)));
}

// CPUREP: the rows of h_v_x, the input of the lane (host memory, no sync). One hash a row.
inline void x_in(int ip, int M, const float* x, int hidden) noexcept {
    if (!any() || x == nullptr || M <= 0) return;
    std::fprintf(stderr, "[ink-rep] {\"seq\":%llu,\"tp\":\"XIN\",\"ip\":%d,\"M\":%d,\"h\":[", seq().fetch_add(1), ip, M);
    for (int r = 0; r < M; ++r) std::fprintf(stderr, "%s\"%016llx\"", r ? "," : "", (unsigned long long)fnv64(x + (size_t)r * (size_t)hidden, (size_t)hidden * sizeof(float)));
    std::fprintf(stderr, "]}\n");
}
// CPUREP level 2: the device hash log. A kernel writes one 64 bit hash a row into mapped host memory; dev_flush prints the entries after a stream sync.
struct DevLog {
    unsigned long long* h = nullptr;
    unsigned long long* d = nullptr;
    size_t cap = 4096, used = 0;
    struct Ent { unsigned long long seq; char tp[4]; int ip, M, rows; size_t off; };
    std::vector<Ent> ents;
};
inline DevLog& dl() noexcept { static DevLog x; return x; }
inline unsigned long long* dev_slot(const char* tp, int ip, int M, int rows) noexcept {
    DevLog& L = dl();
    if (L.h == nullptr) {
        if (cudaHostAlloc(reinterpret_cast<void**>(&L.h), L.cap * sizeof(unsigned long long), cudaHostAllocMapped) != cudaSuccess) { L.cap = 0; L.h = nullptr; return nullptr; }
        if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&L.d), L.h, 0) != cudaSuccess) {
            (void)cudaFreeHost(L.h);
            L.h = nullptr;
            L.d = nullptr;
            L.cap = 0;
            return nullptr;
        }
    }
    if (L.cap == 0 || L.used + (size_t)rows > L.cap) return nullptr;
    DevLog::Ent e{};
    e.seq = seq().fetch_add(1);
    std::snprintf(e.tp, sizeof(e.tp), "%s", tp);
    e.ip = ip; e.M = M; e.rows = rows; e.off = L.used;
    L.used += (size_t)rows;
    L.ents.push_back(e);
    return L.d + e.off;
}
inline void dev_flush() noexcept {
    DevLog& L = dl();
    if (L.ents.empty()) return;
    for (const auto& e : L.ents) {
        std::fprintf(stderr, "[ink-rep2] {\"seq\":%llu,\"tp\":\"%s\",\"ip\":%d,\"M\":%d,\"h\":[", e.seq, e.tp, e.ip, e.M);
        for (int r = 0; r < e.rows; ++r) std::fprintf(stderr, "%s\"%016llx\"", r ? "," : "", (unsigned long long)static_cast<volatile unsigned long long*>(L.h)[e.off + (size_t)r]);
        std::fprintf(stderr, "]}\n");
    }
    L.ents.clear();
    L.used = 0;
}
inline void dev_free() noexcept {
    DevLog& L = dl();
    dev_flush();
    if (L.h != nullptr) {
        (void)cudaFreeHost(L.h);
        L.h = nullptr;
    }
    L.d = nullptr;
    L.cap = 4096;
    L.used = 0;
    L.ents.clear();
}
}  // namespace ink_rep
