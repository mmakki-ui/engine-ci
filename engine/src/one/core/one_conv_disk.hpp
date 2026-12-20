// core/one_conv_disk.hpp - the disk layer of the conversation cache (UB-T3, row P1b of the prefix store). ASD-STE100.
// Ported from the upstream conversation-disk header (commits in x5/B3a/REPORT.md, REUSE row): same logic, namespace strata::one, ConvPic for the
// picture span, magic ONECONV1. Host only, no GPU, no backend, no model name, no model constant.
// One file per parked conversation: header (identity string the adapter builds, prefix token ids, pictures), then the opaque payload the engine exports.
// A file of another identity, with a wrong hash, or cut short is refused and removed (the turn reads cold). Writes go to a temporary name and are
// renamed. The total is capped (the cap is an argument); least recently used files go first. The hash is for accidental damage (NOT cryptographic).
// Switch: STRATA_ONE_PFX_DISK=<absolute folder> (conv_disk_dir). Unset, empty or 0 = off = the parent lines. Bad value: exit 2.
// Callers: the park/unpark/shutdown path of each engine adapter (B3b, B3c).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <array>

#include "one_core.hpp"
#include "one_state.hpp"
#include "one_env.hpp"

namespace strata::one {

/// One picture of an expanded prompt: the pad run [start, start + rows) and the digest of the pixels (32 bytes, set by the adapter).
struct ConvPic {
    int start = 0;
    int rows = 0;
    std::array<uint8_t, 32> digest{};
};
inline bool operator==(const ConvPic& a, const ConvPic& b) noexcept { return a.start == b.start && a.rows == b.rows && a.digest == b.digest; }

/// Are the pictures inside the first n positions of a stored prefix the same as the request's? Every picture that starts before n counts.
inline bool conv_pics_match(const std::vector<ConvPic>& resident, int n, const std::vector<ConvPic>& request) {
    size_t nr = 0, nq = 0;
    while (nr < resident.size() && resident[nr].start < n) ++nr;
    while (nq < request.size() && request[nq].start < n) ++nq;
    if (nr != nq) return false;
    for (size_t i = 0; i < nr; ++i) if (!(resident[i] == request[i])) return false;
    return true;
}

inline uint64_t conv_hash64(const void* data, size_t n, uint64_t seed = 0x9E3779B97F4A7C15ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed ^ (n * 0xC2B2AE3D27D4EB4Full);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h ^= w * 0x9E3779B185EBCA87ull;
        h = (h << 31) | (h >> 33);
        h *= 0xC2B2AE3D27D4EB4Full;
    }
    uint64_t t = 0;
    for (size_t k = 0; i + k < n; ++k) t |= static_cast<uint64_t>(p[i + k]) << (8 * k);
    h ^= t * 0x165667B19E3779F9ull;
    h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
    return h;
}

class ConvDisk {
public:
    struct Entry {
        std::filesystem::path path;
        std::vector<int32_t> tokens;
        std::vector<ConvPic> pics;
        uint64_t bytes = 0;      // size of the file
        uint64_t stamp = 0;      // last use: larger = newer
    };

    /// Opens (creates) the folder, reads the headers of the files in it, deletes the files of another identity, the damaged ones and leftover temporary files.
    bool open(const std::string& dir, uint64_t cap_bytes, const std::string& identity, std::string& err, bool discard_old = false) {
        namespace fs = std::filesystem;
        entries_.clear();
        written_ = 0; superseded_ = 0; dropped_ = 0; evicted_ = 0;   // the counters are the counters of this open (a swap opens the folder again; its log line prints them)
        dir_ = dir;
        cap_ = cap_bytes;
        identity_ = identity;
        id_hash_ = conv_hash64(identity.data(), identity.size());
        std::error_code ec;
        fs::create_directories(dir, ec);
        if (ec || !fs::is_directory(dir, ec)) { err = "cannot use the conversation cache folder " + dir; return false; }
        for (const auto& de : fs::directory_iterator(dir, ec)) {
            if (!de.is_regular_file(ec)) continue;
            const std::string name = de.path().filename().string();
            if (name.size() > 4 && name.substr(name.size() - 4) == ".tmp" && name.rfind("conv-", 0) == 0) { fs::remove(de.path(), ec); continue; }
            if (name.rfind("conv-", 0) != 0 || name.size() < 9 || name.substr(name.size() - 4) != ".inc") continue;   // never touch a file that is not ours
            Entry e;
            if (discard_old || !read_header(de.path(), e, nullptr)) { fs::remove(de.path(), ec); ++dropped_; continue; }
            e.path = de.path();
            e.bytes = static_cast<uint64_t>(fs::file_size(de.path(), ec));
            e.stamp = static_cast<uint64_t>(fs::last_write_time(de.path(), ec).time_since_epoch().count());
            entries_.push_back(std::move(e));
        }
        std::sort(entries_.begin(), entries_.end(), [](const Entry& a, const Entry& b) { return a.stamp < b.stamp; });
        for (size_t i = 0; i < entries_.size(); ++i) entries_[i].stamp = ++clock_;
        evict_to(cap_);
        return true;
    }

    uint64_t total_bytes() const { uint64_t t = 0; for (const auto& e : entries_) t += e.bytes; return t; }
    size_t count() const { return entries_.size(); }
    size_t dropped() const { return dropped_; }
    uint64_t cap() const { return cap_; }

    /// Writes one conversation. False (nothing written) when the file alone would not fit the cap. An older file with the same prefix is replaced.
    bool save(const std::vector<int32_t>& tokens, const std::vector<ConvPic>& pics, const void* payload, size_t payload_bytes, std::string& err) {
        namespace fs = std::filesystem;
        if (tokens.empty() || tokens.size() > (1u << 26)) { err = "the token count is outside 1.." + std::to_string(1u << 26) + " (read_header refuses such a file)"; return false; }   // SW2 (B3a minor 2)
        const uint64_t need = header_bytes(tokens.size(), pics.size()) + payload_bytes;
        if (need > cap_) { err = "the conversation (" + std::to_string(need >> 20) + " MiB) is larger than the cache cap (" + std::to_string(cap_ >> 20) + " MiB)"; return false; }
        const uint64_t key = conv_hash64(tokens.data(), tokens.size() * sizeof(int32_t), id_hash_);
        char name[64];
        std::snprintf(name, sizeof name, "conv-%016llx.inc", static_cast<unsigned long long>(key));
        const fs::path final_path = fs::path(dir_) / name;
        const fs::path tmp_path = fs::path(dir_) / (std::string(name) + ".tmp");
        make_room(need, final_path, tokens, pics);      // before the write: a file near the cap (a 128K conversation is about 2.4 GB) never needs the folder to hold the old files and the new one at once
        FILE* f = std::fopen(tmp_path.string().c_str(), "wb");
        if (!f) { err = "cannot write " + tmp_path.string(); return false; }
        bool ok = write_header(f, tokens, pics, payload, payload_bytes);
        ok = ok && (payload_bytes == 0 || std::fwrite(payload, 1, payload_bytes, f) == payload_bytes);
        ok = (std::fclose(f) == 0) && ok;
        std::error_code ec;
        if (!ok) { fs::remove(tmp_path, ec); err = "write failed (disk full?)"; return false; }
        for (size_t i = 0; i < entries_.size(); ++i) if (entries_[i].path == final_path) { entries_.erase(entries_.begin() + static_cast<long>(i)); break; }
        fs::rename(tmp_path, final_path, ec);
        if (ec) { fs::remove(tmp_path, ec); err = "cannot rename the cache file"; return false; }
        Entry e;
        e.path = final_path; e.tokens = tokens; e.pics = pics;
        e.bytes = static_cast<uint64_t>(fs::file_size(final_path, ec));
        e.stamp = ++clock_;
        written_ += e.bytes;
        entries_.push_back(std::move(e));
        // Only the newest file of a chat stays: the earlier turns (their tokens are a strict prefix of this one, same pictures) go now, not only when the folder is full.
        for (size_t i = entries_.size() - 1; i-- > 0;) {
            const Entry& o = entries_[i];
            if (o.tokens.size() >= tokens.size() || !std::equal(o.tokens.begin(), o.tokens.end(), tokens.begin())) continue;
            const int n = static_cast<int>(o.tokens.size());
            if (!conv_pics_match(o.pics, n, pics) || !conv_pics_match(pics, n, o.pics)) continue;
            std::filesystem::remove(o.path, ec);
            entries_.erase(entries_.begin() + static_cast<long>(i));
            ++superseded_;
        }
        evict_to(cap_);
        return true;
    }

    /// The longest stored conversation whose tokens are a prefix of `ids` (shorter than ids) and whose pictures match the request's. Returns its payload and prefix length.
    /// A file that fails its checks is removed and the next best is tried.
    /// Is a file for exactly this conversation (these tokens, these pictures) already stored? A hit counts as a use (the file is the newest).
    bool has(const std::vector<int32_t>& tokens, const std::vector<ConvPic>& pics) {
        for (Entry& e : entries_) {
            if (e.tokens != tokens || !conv_pics_match(e.pics, static_cast<int>(tokens.size()), pics) || !conv_pics_match(pics, static_cast<int>(tokens.size()), e.pics)) continue;
            e.stamp = ++clock_;
            return true;
        }
        return false;
    }

    /// Is this conversation already stored, as its own file or as a prefix of a longer file of the same chat (same pictures)? Then writing it would add nothing: a request that
    /// continues it is served by the longer file, which is the newest turn. A hit counts as a use of that file.
    bool covered(const std::vector<int32_t>& tokens, const std::vector<ConvPic>& pics) {
        const int n = static_cast<int>(tokens.size());
        for (Entry& e : entries_) {
            if (e.tokens.size() < tokens.size() || !std::equal(tokens.begin(), tokens.end(), e.tokens.begin())) continue;
            if (!conv_pics_match(e.pics, n, pics) || !conv_pics_match(pics, n, e.pics)) continue;
            e.stamp = ++clock_;
            return true;
        }
        return false;
    }

    /// `min_prefix`: only conversations longer than this are considered (the caller already has that much from memory).
    bool load_best(const std::vector<int32_t>& ids, const std::vector<ConvPic>& pics, std::vector<uint8_t>& payload, int& n_prefix, std::string& note, int min_prefix = 0) {
        namespace fs = std::filesystem;
        for (;;) {
            int best = -1;
            for (size_t i = 0; i < entries_.size(); ++i) {
                const Entry& e = entries_[i];
                const size_t n = e.tokens.size();
                if (n == 0 || n >= ids.size() || static_cast<int>(n) <= min_prefix) continue;
                if (best >= 0 && n <= entries_[static_cast<size_t>(best)].tokens.size()) continue;
                if (!std::equal(e.tokens.begin(), e.tokens.end(), ids.begin())) continue;
                if (!conv_pics_match(e.pics, static_cast<int>(n), pics)) continue;
                best = static_cast<int>(i);
            }
            if (best < 0) return false;
            Entry& e = entries_[static_cast<size_t>(best)];
            Entry chk;
            std::vector<uint8_t> pl;
            if (!read_header(e.path, chk, &pl)) {
                note = "dropped a damaged conversation file " + e.path.filename().string();
                std::error_code ec; fs::remove(e.path, ec); entries_.erase(entries_.begin() + best); ++dropped_;
                continue;
            }
            payload = std::move(pl);
            n_prefix = static_cast<int>(e.tokens.size());
            e.stamp = ++clock_;
            std::error_code ec;
            fs::last_write_time(e.path, fs::file_time_type::clock::now(), ec);   // the next start sees it as recently used
            return true;
        }
    }

private:
    static constexpr char kMagic[8] = {'O', 'N', 'E', 'C', 'O', 'N', 'V', '1'};

    uint64_t header_bytes(size_t n_tok, size_t n_pic) const {
        return 8 + 4 + 8 + 4 + identity_.size() + 4 + n_tok * 4 + 4 + n_pic * (4 + 4 + 32) + 8 + 8;
    }
    static bool put(FILE* f, const void* p, size_t n) { return std::fwrite(p, 1, n, f) == n; }
    static bool get(FILE* f, void* p, size_t n) { return std::fread(p, 1, n, f) == n; }

    bool write_header(FILE* f, const std::vector<int32_t>& tokens, const std::vector<ConvPic>& pics, const void* payload, size_t payload_bytes) const {
        const uint32_t ver = 1, idlen = static_cast<uint32_t>(identity_.size()), nt = static_cast<uint32_t>(tokens.size()), np = static_cast<uint32_t>(pics.size());
        const uint64_t plen = payload_bytes, phash = conv_hash64(payload, payload_bytes, id_hash_);
        bool ok = put(f, kMagic, 8) && put(f, &ver, 4) && put(f, &id_hash_, 8) && put(f, &idlen, 4) && put(f, identity_.data(), identity_.size());
        ok = ok && put(f, &nt, 4) && put(f, tokens.data(), tokens.size() * 4) && put(f, &np, 4);
        for (const ConvPic& s : pics) {
            const int32_t a = s.start, b = s.rows;
            ok = ok && put(f, &a, 4) && put(f, &b, 4) && put(f, s.digest.data(), 32);
        }
        return ok && put(f, &plen, 8) && put(f, &phash, 8);
    }

    /// Reads and checks one file: identity, structure, and with `payload` also the length and hash of the payload. False = refuse (foreign identity counts).
    bool read_header(const std::filesystem::path& p, Entry& e, std::vector<uint8_t>* payload) const {
        FILE* f = std::fopen(p.string().c_str(), "rb");
        if (!f) return false;
        struct Close { FILE* f; ~Close() { std::fclose(f); } } closer{f};
        char magic[8];
        uint32_t ver = 0, idlen = 0, nt = 0, np = 0;
        uint64_t idh = 0, plen = 0, phash = 0;
        if (!get(f, magic, 8) || std::memcmp(magic, kMagic, 8) != 0 || !get(f, &ver, 4) || ver != 1 || !get(f, &idh, 8) || idh != id_hash_ || !get(f, &idlen, 4) || idlen != identity_.size()) return false;
        std::string idb(idlen, '\0');
        if (idlen && !get(f, &idb[0], idlen)) return false;
        if (idb != identity_) return false;
        if (!get(f, &nt, 4) || nt == 0 || nt > (1u << 26)) return false;
        e.tokens.assign(nt, 0);
        if (!get(f, e.tokens.data(), static_cast<size_t>(nt) * 4) || !get(f, &np, 4) || np > 4096) return false;
        e.pics.assign(np, ConvPic{});
        for (uint32_t i = 0; i < np; ++i) {
            int32_t a = 0, b = 0;
            if (!get(f, &a, 4) || !get(f, &b, 4) || !get(f, e.pics[i].digest.data(), 32)) return false;
            e.pics[i].start = a; e.pics[i].rows = b;
        }
        if (!get(f, &plen, 8) || !get(f, &phash, 8)) return false;
        std::error_code ec;
        const uint64_t fsz = static_cast<uint64_t>(std::filesystem::file_size(p, ec));
        const uint64_t hdr = header_bytes(nt, np);
        if (ec || fsz != hdr + plen) return false;                         // cut short or padded
        if (payload) {
            payload->resize(static_cast<size_t>(plen));
            if (plen && !get(f, payload->data(), static_cast<size_t>(plen))) return false;
            if (conv_hash64(payload->data(), payload->size(), id_hash_) != phash) return false;
        }
        return true;
    }

    /// Frees room for a file of "need" bytes: the file of the same key is replaced (not counted), then files this conversation supersedes (their tokens are a strict prefix of it,
    /// same pictures: the chat's earlier turns), then the least recently used.
    void make_room(uint64_t need, const std::filesystem::path& final_path, const std::vector<int32_t>& tokens, const std::vector<ConvPic>& pics) {
        std::error_code ec;
        auto total_without = [&]() { uint64_t t = 0; for (const auto& e : entries_) if (e.path != final_path) t += e.bytes; return t; };
        while (total_without() + need > cap_) {
            size_t victim = entries_.size();
            for (size_t i = 0; i < entries_.size(); ++i) {
                const Entry& e = entries_[i];
                if (e.path == final_path || e.tokens.size() >= tokens.size()) continue;
                if (!std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin())) continue;
                const int n = static_cast<int>(e.tokens.size());
                if (conv_pics_match(e.pics, n, pics) && conv_pics_match(pics, n, e.pics)) { victim = i; break; }
            }
            if (victim == entries_.size()) {
                for (size_t i = 0; i < entries_.size(); ++i)
                    if (entries_[i].path != final_path && (victim == entries_.size() || entries_[i].stamp < entries_[victim].stamp)) victim = i;
            }
            if (victim == entries_.size()) break;
            std::filesystem::remove(entries_[victim].path, ec);
            entries_.erase(entries_.begin() + static_cast<long>(victim));
            ++evicted_;
        }
    }

    void evict_to(uint64_t cap) {
        std::error_code ec;
        while (!entries_.empty() && total_bytes() > cap) {
            size_t oldest = 0;
            for (size_t i = 1; i < entries_.size(); ++i) if (entries_[i].stamp < entries_[oldest].stamp) oldest = i;
            std::filesystem::remove(entries_[oldest].path, ec);
            entries_.erase(entries_.begin() + static_cast<long>(oldest));
            ++evicted_;
        }
    }

public:
    size_t evicted() const { return evicted_; }
    /// Files removed because a longer turn of the same chat was written.
    size_t superseded() const { return superseded_; }
    /// Bytes written by save() since the object was made (the serve loop's shutdown pass stops after one cap's worth).
    uint64_t written_bytes() const { return written_; }

private:
    std::string dir_, identity_;
    uint64_t cap_ = 0, id_hash_ = 0, clock_ = 0, written_ = 0;
    size_t superseded_ = 0;
    size_t dropped_ = 0, evicted_ = 0;
    std::vector<Entry> entries_;
};


/// The switch STRATA_ONE_PFX_DISK, read one time by the adapter. Unset, empty or "0": off, returns "" (the engine runs its parent lines).
/// Else the value is a folder path: it must be absolute (starts with "/" or "\\", or has a drive letter, ":" and a slash), else one [one-fault] line and exit 2.
/// The caller passes the folder, the cap in bytes and the identity string to ConvDisk::open; the cap stays an argument (no PC constant here).
inline std::string conv_disk_dir() {
    const char* v = env::one("STRATA_ONE_PFX_DISK");
    if (v == nullptr || v[0] == 0 || std::strcmp(v, "0") == 0) return std::string();
    // Drive form: letter, ':', slash. v[1] and v[2] are safe: each test runs only when the byte before it is not the end.
    const bool drive = ((v[0] >= 'A' && v[0] <= 'Z') || (v[0] >= 'a' && v[0] <= 'z')) && v[1] == ':' && (v[2] == '/' || v[2] == 92);
    const bool is_abs = v[0] == '/' || v[0] == 92 || drive;   // 92 = backslash
    if (!is_abs) env::bad("STRATA_ONE_PFX_DISK", v, "0 or an absolute folder path");
    return std::string(v);
}

}  // namespace strata::one
