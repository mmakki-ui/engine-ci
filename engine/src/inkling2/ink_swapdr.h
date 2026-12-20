// engine/src/inkling2/ink_swapdr.h - ink/swapdr (lever SWAPDR, class A; wf29-swap/HOTSWAP.md). ASD-STE100.
// Host-only helper for live DFlash2 drafter swap (INK_SWAP=1):
//   - parse "SWAP_DRAFTER <path> <sha256>"
//   - streaming SHA-256 verification via ink2::Sha256 (ink_manifest.h:340)
//   - pre-drain safetensors header and tensor plan validation via ink_df2::st_open / df2_plan (ink_df2_st.h)
//   - drain state and deferred request queue for ink_serve.h
#pragma once

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

#include "ink_df2_st.h"
#include "ink_manifest.h"
#include "ink_trace.h"

namespace ink_swapdr {

constexpr size_t kMaxDefer = 64;

struct ServeState {
    bool pending = false;
    std::string path;
    std::string sha256;
    double sha_ms = 0.0;
    double t_req_ms = 0.0;
    std::deque<std::string> defer_q;
    // Last error context for [ink-swap] ERR logging
    std::string last_path;
    std::string last_sha;
    double last_sha_ms = 0.0;
};

inline bool normalize_sha256_hex(const std::string& in, std::string& out) {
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

// Parse "SWAP_DRAFTER <path> <sha256>". Paths must not contain spaces (consistent with --serve token protocol).
inline bool parse_swap_drafter_cmd(const std::string& line, std::string& path, std::string& sha256, std::string& err) {
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.size() != 3 || w[0] != "SWAP_DRAFTER") {
        err = "bad_args: expected SWAP_DRAFTER <path> <sha256>";
        return false;
    }
    if (w[1].empty()) {
        err = "bad_args: empty path";
        return false;
    }
    std::string norm;
    if (!normalize_sha256_hex(w[2], norm)) {
        err = "bad_args: sha256 must be 64 hex chars";
        return false;
    }
    path = w[1];
    sha256 = norm;
    return true;
}

// Stream file in 1 MiB chunks and compute SHA-256 hex digest using ink2::Sha256.
inline bool sha256_file_hex(const std::string& path, std::string& out_hex, uint64_t& out_bytes, double& out_ms, std::string& err) {
    const double t0 = ink_trace::now_ms();
    out_bytes = 0;
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        out_ms = ink_trace::now_ms() - t0;
        err = "io_error: cannot open " + path;
        return false;
    }
    ink2::Sha256 sh;
    std::vector<uint8_t> buf(1u << 20);
    while (true) {
        const size_t n = std::fread(buf.data(), 1, buf.size(), fp);
        if (n > 0) {
            sh.update(buf.data(), n);
            out_bytes += static_cast<uint64_t>(n);
        }
        if (n < buf.size()) {
            if (std::ferror(fp)) {
                std::fclose(fp);
                out_ms = ink_trace::now_ms() - t0;
                err = "io_error: read error on " + path;
                return false;
            }
            break;
        }
    }
    std::fclose(fp);
    const auto dg = sh.finish();
    static constexpr char kHex[] = "0123456789abcdef";
    out_hex.resize(64);
    for (int i = 0; i < 32; ++i) {
        out_hex[2 * i] = kHex[(dg[i] >> 4) & 0xFu];
        out_hex[2 * i + 1] = kHex[dg[i] & 0xFu];
    }
    out_ms = ink_trace::now_ms() - t0;
    return true;
}

// Validate SWAP_DRAFTER command, SHA-256 digest, and DFlash2 safetensors header/plan BEFORE draining.
inline bool begin_swap_drafter(const std::string& line, ServeState& st, std::string& err) {
    st.last_path.clear();
    st.last_sha.clear();
    st.last_sha_ms = 0.0;
    if (st.pending) {
        err = "busy: drafter swap already pending";
        return false;
    }
    std::string path, want_sha;
    if (!parse_swap_drafter_cmd(line, path, want_sha, err)) return false;
    st.last_path = path;
    st.last_sha = want_sha;

    // 1. Fast header + DFlash2 tensor plan check before reading full file for SHA-256
    ink_df2::StFile sf;
    ink_df2::Df2Plan pl;
    std::string df_err;
    if (!ink_df2::st_open(path, sf, df_err) || !ink_df2::df2_plan(sf, pl, df_err)) {
        err = "bad_file: " + df_err;
        return false;
    }

    // 2. Streaming SHA-256 check against requested hash
    std::string got_sha;
    uint64_t nbytes = 0;
    double sha_ms = 0.0;
    if (!sha256_file_hex(path, got_sha, nbytes, sha_ms, err)) {
        st.last_sha_ms = sha_ms;
        return false;
    }
    st.last_sha_ms = sha_ms;
    if (got_sha != want_sha) {
        err = "sha_mismatch: got " + got_sha.substr(0, 16) + " want " + want_sha.substr(0, 16);
        return false;
    }

    // 3. Arm drain state
    st.pending = true;
    st.path = path;
    st.sha256 = got_sha;
    st.sha_ms = sha_ms;
    st.t_req_ms = ink_trace::now_ms();
    return true;
}

}  // namespace ink_swapdr
