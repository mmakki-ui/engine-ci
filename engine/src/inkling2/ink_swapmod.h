// ink_swapmod.h - lever SWAPMOD (INK_SWAP_MODEL=1, class A; unit wf29-swap, HOTSWAP-MODEL.md).
// Host-only helpers for live same-model quant hot-swap on `strata-inkling --serve` with no process restart:
//   - SWAP_MODEL <path> <sha256> command parsing
//   - Fast file/container probe (.strata / .gguf magic) BEFORE drain
//   - Streaming 4 MiB SHA-256 verification via ink2::Sha256 (ink_manifest.h:340) BEFORE drain
//   - Same-model geometry guard (rejects cross-family models cleanly; Step (c) handles cross-family)
//   - Process VmRSS sampler (/proc/self/status on Linux)
//   - Drain state + bounded FIFO defer queue (kMaxDefer = 64)
#pragma once

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <string>
#include <vector>

#include "ink_manifest.h"
#include "ink_trace.h"

namespace ink_swapmod {

static constexpr size_t kMaxDefer = 64;

struct ModelSwapState {
    bool pending = false;
    std::string path;
    std::string sha256;
    std::string file_id;
    std::string fmt;
    unsigned long long file_bytes = 0;
    double sha_ms = 0.0;
    double t_req_ms = 0.0;
    std::deque<std::string> defer_q;
};

inline double rss_mib() {
#ifndef _WIN32
    std::FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return -1.0;
    char buf[256];
    double out = -1.0;
    while (std::fgets(buf, sizeof(buf), f)) {
        if (std::strncmp(buf, "VmRSS:", 6) == 0) {
            unsigned long long kb = 0;
            if (std::sscanf(buf + 6, "%llu", &kb) == 1) out = (double)kb / 1024.0;
            break;
        }
    }
    std::fclose(f);
    return out;
#else
    return -1.0;
#endif
}

inline bool normalize_sha256(const std::string& in, std::string& out) {
    if (in.size() != 64) return false;
    out.resize(64);
    for (size_t i = 0; i < 64; ++i) {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        if (c >= '0' && c <= '9') out[i] = static_cast<char>(c);
        else if (c >= 'a' && c <= 'f') out[i] = static_cast<char>(c);
        else if (c >= 'A' && c <= 'F') out[i] = static_cast<char>(c - 'A' + 'a');
        else return false;
    }
    return true;
}

inline bool parse_swap_model_cmd(const std::string& line, std::string& path_out, std::string& sha_out, std::string& err) {
    if (line.rfind("SWAP_MODEL ", 0) != 0) { err = "bad_prefix"; return false; }
    size_t i = 11;
    while (i < line.size() && line[i] == ' ') ++i;
    size_t j = i;
    while (j < line.size() && line[j] != ' ') ++j;
    if (j == i) { err = "bad_args: missing path"; return false; }
    const std::string p = line.substr(i, j - i);
    size_t k = j;
    while (k < line.size() && line[k] == ' ') ++k;
    size_t m = k;
    while (m < line.size() && line[m] != ' ') ++m;
    if (m == k) { err = "bad_args: missing sha256"; return false; }
    size_t t = m;
    while (t < line.size() && line[t] == ' ') ++t;
    if (t != line.size()) { err = "bad_args: unexpected trailing tokens"; return false; }
    std::string norm;
    if (!normalize_sha256(line.substr(k, m - k), norm)) {
        err = "bad_sha256: expected 64 hex chars";
        return false;
    }
    path_out = p;
    sha_out = norm;
    return true;
}

inline bool ends_with_ci(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    if (s.size() < n) return false;
    for (size_t i = 0; i < n; ++i) {
        unsigned char a = static_cast<unsigned char>(s[s.size() - n + i]);
        unsigned char b = static_cast<unsigned char>(suf[i]);
        if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<unsigned char>(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

inline bool probe_model_file(const std::string& path, std::string& fmt_out, unsigned long long& size_out, std::string& err) {
    fmt_out.clear();
    size_out = 0;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        err = "not_a_regular_file";
        return false;
    }
    const auto fsz = std::filesystem::file_size(path, ec);
    if (ec || fsz < 64u) {
        err = "file_too_small_or_unreadable";
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot_open_file";
        return false;
    }
    uint8_t hdr[8] = {};
    const size_t nr = std::fread(hdr, 1, sizeof(hdr), f);
    std::fclose(f);
    if (nr < 4) {
        err = "short_header";
        return false;
    }
    if (std::memcmp(hdr, "GGUF", 4) == 0) {
        fmt_out = "gguf";
    } else if (ends_with_ci(path, ".strata")) {
        fmt_out = "strata";
    } else {
        err = "unsupported_container: expected .strata or GGUF magic";
        return false;
    }
    size_out = static_cast<unsigned long long>(fsz);
    return true;
}

inline bool sha256_file_hex(const std::string& path, std::string& out_hex, unsigned long long& out_bytes, std::string& err) {
    out_hex.clear();
    out_bytes = 0;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot_open_file"; return false; }
    std::vector<uint8_t> buf(4u << 20);
    ink2::Sha256 sh;
    for (;;) {
        const size_t n = std::fread(buf.data(), 1, buf.size(), f);
        if (n > 0) {
            sh.update(buf.data(), n);
            out_bytes += static_cast<unsigned long long>(n);
        }
        if (n < buf.size()) {
            if (std::ferror(f)) { std::fclose(f); err = "read_error"; return false; }
            break;
        }
    }
    std::fclose(f);
    const auto dg = sh.finish();
    char hex[65] = {};
    for (int i = 0; i < 32; ++i) std::snprintf(hex + 2 * i, 3, "%02x", dg[i]);
    out_hex.assign(hex, 64);
    return true;
}

inline bool check_same_model_geom(const ink2::InkCfg& prev, const ink2::InkCfg& next, std::string& err) {
    if (next.vocab_unpadded != prev.vocab_unpadded || next.n_phys != prev.n_phys ||
        next.n_visits != prev.n_visits || next.hidden != prev.hidden || next.n_experts != prev.n_experts) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "model_geometry_mismatch: vocab %d!=%d layers %d!=%d visits %d!=%d hid %d!=%d exp %d!=%d",
                      next.vocab_unpadded, prev.vocab_unpadded, next.n_phys, prev.n_phys,
                      next.n_visits, prev.n_visits, next.hidden, prev.hidden, next.n_experts, prev.n_experts);
        err = buf;
        return false;
    }
    return true;
}

inline bool begin_swap_model(const std::string& line, ModelSwapState& st, std::string& err) {
    if (st.pending) {
        err = "swap_already_pending";
        ink_trace::swap_model_rec("ERR", "", "", "", "none", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0ull,
                                  0.0, 0.0, 0.0, rss_mib(), 0.0, 0.0, 0, 0, 0, 0, 0, err.c_str());
        return false;
    }
    std::string path, want_sha;
    if (!parse_swap_model_cmd(line, path, want_sha, err)) {
        ink_trace::swap_model_rec("ERR", "", "", "", "none", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0ull,
                                  0.0, 0.0, 0.0, rss_mib(), 0.0, 0.0, 0, 0, 0, 0, 0, err.c_str());
        return false;
    }
    std::string fmt;
    unsigned long long fsz = 0;
    if (!probe_model_file(path, fmt, fsz, err)) {
        ink_trace::swap_model_rec("ERR", path.c_str(), want_sha.c_str(), want_sha.substr(0, 16).c_str(), "none",
                                  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0ull,
                                  0.0, 0.0, 0.0, rss_mib(), 0.0, 0.0, 0, 0, 0, 0, 0, err.c_str());
        return false;
    }
    const double t0 = ink_trace::now_ms();
    std::string got_sha;
    unsigned long long hashed_b = 0;
    if (!sha256_file_hex(path, got_sha, hashed_b, err)) {
        const double ms = ink_trace::now_ms() - t0;
        ink_trace::swap_model_rec("ERR", path.c_str(), want_sha.c_str(), want_sha.substr(0, 16).c_str(), fmt.c_str(),
                                  0.0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, hashed_b,
                                  0.0, 0.0, 0.0, rss_mib(), 0.0, 0.0, 0, 0, 0, 0, 0, err.c_str());
        return false;
    }
    const double sha_ms = ink_trace::now_ms() - t0;
    if (got_sha != want_sha) {
        err = "sha_mismatch: got " + got_sha.substr(0, 16) + " want " + want_sha.substr(0, 16);
        ink_trace::swap_model_rec("ERR", path.c_str(), want_sha.c_str(), got_sha.substr(0, 16).c_str(), fmt.c_str(),
                                  0.0, 0.0, sha_ms, 0.0, 0.0, 0.0, 0.0, hashed_b,
                                  0.0, 0.0, 0.0, rss_mib(), 0.0, 0.0, 0, 0, 0, 0, 0, err.c_str());
        return false;
    }
    st.pending = true;
    st.path = path;
    st.sha256 = got_sha;
    st.file_id = got_sha.substr(0, 16);
    st.fmt = fmt;
    st.file_bytes = hashed_b;
    st.sha_ms = sha_ms;
    st.t_req_ms = ink_trace::now_ms();
    return true;
}

}  // namespace ink_swapmod
