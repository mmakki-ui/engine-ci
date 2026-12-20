// Strata. one/core/one_os.hpp - IO-MOVE (CORE-REDESIGN-14dec section 10.5): the OS calls of the IO queue (core/one_io.hpp) and of the
// RAM store (core/one_store.hpp), ONE form. ASD-STE100.
// The bodies are the DeepSeek ones (src/dsv41/ds4_os.hpp at 5438bda) without a change of logic; ds4_os.hpp keeps alias rows.
// The log tag and the old switch names of the parent are DATA of the adapter (the template parameter N): this file holds no family name.
// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>
#if defined(__APPLE__) && !defined(O_DIRECT)
#define O_DIRECT 0   // (macOS has no O_DIRECT: F_NOCACHE in open_direct does the work)
#endif
#endif

namespace strata::one::os {

/// The adapter data of the IO body. A name that is nullptr is not read.
struct IoNames {
    static constexpr const char* tag = "one-io";             // the first word of the queue's mismatch lines
    static constexpr const char* win_direct = nullptr;       // Windows: "0" = no unbuffered handle
    static constexpr const char* mac_buffered = nullptr;     // macOS: set = the page cache stays in use
    static constexpr const char* read_split = nullptr;       // Windows: a large read goes out as this many reads at once
    static constexpr const char* io_prio = nullptr;          // Windows: set = the queue's threads run at high priority
    static constexpr const char* io_stats = nullptr;         // set = the queue prints its counts
};
/// the value of an old name (no name, or unset: nullptr)
inline const char* old_env(const char* name) { return name != nullptr ? std::getenv(name) : nullptr; }

using fd_t = intptr_t;
constexpr fd_t kBadFd = -1;

#if defined(_WIN32)
inline std::wstring wide(const std::string& s) {   // UTF-8 -> UTF-16 (a path with non-ASCII characters)
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w((size_t) (n > 0 ? n : 1), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    return w;
}
#endif

/// The same file opened for unbuffered reads (Linux: O_DIRECT - no page cache, the disk straight into the buffer;
/// kBadFd where the filesystem refuses it, or on Windows, whose unbuffered reads of a mapped file take a slow path)
template <class N = IoNames>
inline fd_t open_direct(const std::string& path) {
#if defined(_WIN32)
    // FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED: the disk straight into an aligned buffer, any number of reads in flight on
    // one handle (the win_direct name = 0: none, the page cache's buffered reads as before)
    static const bool off = [] {
        const char* v = old_env(N::win_direct);
        return v != nullptr && std::atoi(v) == 0;
    }();
    if (off) return kBadFd;
    HANDLE h = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    return h == INVALID_HANDLE_VALUE ? kBadFd : (fd_t) h;
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) return kBadFd;
#if defined(__APPLE__)
    // (O_DIRECT is 0 here: without F_NOCACHE these reads went through the unified buffer cache at 3.4 GB/s; the disk does 10-18 GB/s
    // unbuffered, and the experts' pages no longer push the CPU lane's hot ones out of the cache)
    if (old_env(N::mac_buffered) == nullptr) fcntl(fd, F_NOCACHE, 1);
#endif
    return (fd_t) fd;
#endif
}
/// [off, off + n) through an unbuffered descriptor into dst, a kDirectAlign-aligned buffer of at least
/// direct_span(off, n) bytes: the file read from off rounded down, so the bytes land at dst + (off % kDirectAlign).
/// False if a read fails (the caller reads buffered instead).
constexpr uint64_t kDirectAlign = 4096;
inline uint64_t direct_span(uint64_t off, uint64_t n) {
    const uint64_t a0 = off & ~(kDirectAlign - 1), a1 = (off + n + kDirectAlign - 1) & ~(kDirectAlign - 1);
    return a1 - a0;
}
template <class N = IoNames>
inline bool pread_direct(fd_t f, void* dst, uint64_t n, uint64_t off) {
#if defined(_WIN32)
    struct Ev {   // (each thread its own, closed when it ends)
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Ev() {
            if (h != nullptr) CloseHandle(h);
        }
    };
    static thread_local Ev ev;
    if (ev.h == nullptr) return false;
    const uint64_t a0 = off & ~(kDirectAlign - 1), need = direct_span(off, n), want = (off - a0) + n;
    uint8_t* p = (uint8_t*) dst;
    {   // the read_split name (default 1): a read of 2 MB or more goes out as that many overlapped reads at once (a deeper queue for one
        // expert matrix; on a file with no view the drive does 6.5 GB/s at a queue of 4 against 3.4 at 1)
        static const int split = old_env(N::read_split) ? std::max(1, std::min(16, std::atoi(old_env(N::read_split)))) : 1;
        if (split > 1 && need >= (2ull << 20) && need < (1ull << 30)) {
            const uint64_t seg = (((need + split - 1) / split) + kDirectAlign - 1) & ~(kDirectAlign - 1);
            struct SOv { OVERLAPPED ov; HANDLE h; uint64_t len; };
            SOv o[16];
            int cnt = 0;
            bool okk = true;
            for (uint64_t at = 0; at < need && cnt < 16; at += seg, ++cnt) {
                o[cnt].ov = OVERLAPPED{};
                o[cnt].len = std::min(seg, need - at);
                o[cnt].h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                const uint64_t fat = a0 + at;
                o[cnt].ov.Offset = (DWORD) (fat & 0xffffffffu);
                o[cnt].ov.OffsetHigh = (DWORD) (fat >> 32);
                o[cnt].ov.hEvent = o[cnt].h;
                if (!ReadFile((HANDLE) f, p + at, (DWORD) o[cnt].len, nullptr, &o[cnt].ov) && GetLastError() != ERROR_IO_PENDING) okk = false;
            }
            uint64_t total = 0;
            for (int i = 0; i < cnt; ++i) {
                DWORD r = 0;
                if (!GetOverlappedResult((HANDLE) f, &o[i].ov, &r, TRUE) && GetLastError() != ERROR_HANDLE_EOF) okk = false;
                total += r;
                if (r != o[i].len && i + 1 < cnt) okk = false;   // (only the last segment may be short, at the file's end)
                CloseHandle(o[i].h);
            }
            return okk && total >= want;
        }
    }
    uint64_t got = 0;
    while (got < need) {
        const DWORD ask = (DWORD) std::min<uint64_t>(need - got, 1ull << 30);   // (a multiple of 4096)
        OVERLAPPED ov{};
        const uint64_t at = a0 + got;
        ov.Offset = (DWORD) (at & 0xffffffffu);
        ov.OffsetHigh = (DWORD) (at >> 32);
        ov.hEvent = ev.h;
        ResetEvent(ev.h);
        DWORD r = 0;
        if (!ReadFile((HANDLE) f, p + got, ask, nullptr, &ov)) {
            const DWORD e = GetLastError();
            if (e == ERROR_HANDLE_EOF) break;
            if (e != ERROR_IO_PENDING) return false;
        }
        if (!GetOverlappedResult((HANDLE) f, &ov, &r, TRUE)) {
            if (GetLastError() == ERROR_HANDLE_EOF) break;
            return false;
        }
        if (r == 0) break;   // (the file's end: the last aligned read is short)
        got += r;
        if (r % kDirectAlign != 0) break;
    }
    return got >= want;
#else
    const uint64_t a0 = off & ~(kDirectAlign - 1), need = direct_span(off, n), want = (off - a0) + n;
    uint8_t* p = (uint8_t*) dst;
    uint64_t got = 0;
    while (got < need) {
        const ssize_t r = ::pread((int) f, p + got, (size_t) std::min<uint64_t>(need - got, 1ull << 30), (off_t) (a0 + got));
        if (r < 0) return false;
        if (r == 0) break;   // (the file's end: the last aligned read is short)
        got += (uint64_t) r;
        if ((uint64_t) r % kDirectAlign != 0) break;
    }
    return got >= want;
#endif
}
/// The same file opened for reads from many threads at once (Windows runs the reads of a synchronous handle one at a
/// time, so an overlapped one; Linux: a plain descriptor, pread is concurrent anyway)
inline fd_t open_par(const std::string& path) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
    return h == INVALID_HANDLE_VALUE ? kBadFd : (fd_t) h;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    return fd < 0 ? kBadFd : (fd_t) fd;
#endif
}
/// n bytes at off through open_par's handle (any thread, concurrently)
inline bool pread_par(fd_t f, void* dst, uint64_t n, uint64_t off) {
#if defined(_WIN32)
    struct Ev {   // (each thread its own, closed when it ends)
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Ev() {
            if (h != nullptr) CloseHandle(h);
        }
    };
    static thread_local Ev ev;
    if (ev.h == nullptr) return false;
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const DWORD want = (DWORD) std::min<uint64_t>(n, 1ull << 30);
        OVERLAPPED ov{};
        ov.Offset = (DWORD) (off & 0xffffffffu);
        ov.OffsetHigh = (DWORD) (off >> 32);
        ov.hEvent = ev.h;
        ResetEvent(ev.h);
        DWORD got = 0;
        if (!ReadFile((HANDLE) f, p, want, nullptr, &ov) && GetLastError() != ERROR_IO_PENDING) return false;
        if (!GetOverlappedResult((HANDLE) f, &ov, &got, TRUE) || got == 0) return false;
        p += got, off += got, n -= got;
    }
    return true;
#else
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const ssize_t r = ::pread((int) f, p, (size_t) std::min<uint64_t>(n, 1ull << 30), (off_t) off);
        if (r <= 0) return false;
        p += r, off += (uint64_t) r, n -= (uint64_t) r;
    }
    return true;
#endif
}
inline void close_fd(fd_t f) {
    if (f == kBadFd) return;
#if defined(_WIN32)
    CloseHandle((HANDLE) f);
#else
    ::close((int) f);
#endif
}
/// n bytes at offset off into dst (any thread, concurrently); false if the file ends first or a read fails.
inline bool pread_full(fd_t f, void* dst, uint64_t n, uint64_t off) {
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const uint64_t want = std::min<uint64_t>(n, 1ull << 30);
#if defined(_WIN32)
        OVERLAPPED ov{};
        ov.Offset = (DWORD) (off & 0xffffffffu);
        ov.OffsetHigh = (DWORD) (off >> 32);
        DWORD got = 0;
        if (!ReadFile((HANDLE) f, p, (DWORD) want, &got, &ov) || got == 0) return false;
        const uint64_t r = got;
#else
        const ssize_t rr = ::pread((int) f, p, (size_t) want, (off_t) off);
        if (rr <= 0) return false;
        const uint64_t r = (uint64_t) rr;
#endif
        p += r, off += r, n -= r;
    }
    return true;
}
/// Whether every page of [p, p + n) of a file's mapping is in the page cache (Linux mincore; elsewhere false: the
/// caller reads buffered anyway, which the cache serves)
inline bool resident(const void* p, size_t n) {
#if defined(_WIN32) || defined(__APPLE__)   // (macOS has no mincore of this form: the answer is "unknown" = false)
    (void) p, (void) n;
    return false;
#else
    const uintptr_t pg = 4096, a = (uintptr_t) p, b = a & ~(pg - 1);
    const size_t len = n + (a - b), np = (len + pg - 1) / pg;
    thread_local std::vector<unsigned char> v;
    if (v.size() < np) v.resize(np);
    if (mincore((void*) b, len, v.data()) != 0) return false;
    for (size_t i = 0; i < np; ++i)
        if ((v[i] & 1) == 0) return false;
    return true;
#endif
}
/// An address range of `bytes` reserved (no memory behind it yet), and pieces of it made real: the store's arena is one range so a
/// kernel can tell its pointers by [lo, hi).  nullptr: it could not be had.
inline void* range_reserve(size_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_READWRITE);
#else
    void* m = ::mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return m == MAP_FAILED ? nullptr : m;
#endif
}
inline bool range_commit(void* p, size_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(p, bytes, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
    return ::mprotect(p, bytes, PROT_READ | PROT_WRITE) == 0;
#endif
}
/// A committed piece of a reserved range given back to the system (its address range stays reserved)
inline void range_decommit(void* p, size_t bytes) {
#if defined(_WIN32)
    VirtualFree(p, bytes, MEM_DECOMMIT);
#else
    ::madvise(p, bytes, MADV_DONTNEED);
    ::mprotect(p, bytes, PROT_NONE);
#endif
}
inline void range_release(void* p, size_t bytes) {
    if (p == nullptr) return;
#if defined(_WIN32)
    (void) bytes;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    ::munmap(p, bytes);
#endif
}

/// The OS layer as the core store's Os parameter (core/one_store.hpp).
struct StoreOs {
    using fd_t = os::fd_t;
    static constexpr uint64_t kDirectAlign = os::kDirectAlign;
    static void* range_reserve(size_t bytes) { return os::range_reserve(bytes); }
    static bool range_commit(void* p, size_t bytes) { return os::range_commit(p, bytes); }
    static void range_decommit(void* p, size_t bytes) { os::range_decommit(p, bytes); }
    static void range_release(void* p, size_t bytes) { os::range_release(p, bytes); }
};

}  // namespace strata::one::os
