// Strata. one/core/one_loader.hpp - unit LD1 (FABLE-PLAN-2040.md 19.12.2) + page release UB-T5. ASD-STE100. Host code only, C++17, header only.
// The shared loader layer of the one engine for the Strata pack, GGUF and the model pack folder (a folder with a tensor index file). It parses NO file: the readers that exist do that
// (strata::StrataFileReader, strata::GgufModel, the strata_reader of one_reader.hpp, the tensors.txt index of a pack folder).
// Holds no model name, no model constant, no PC constant. Model facts are data (engine/data/one/one-format.txt, unit LD4).
// Parts:
//   (1) Format: the enum, its name (the value of the fact m.container), detect(path) by magic, then pack folder, then name.
//   (2) OneTensorDir: ONE tensor directory over several files (shards and a side table): name, type, shape, file, offset, bytes.
//       Fill it with add(), add_reader() (the strata_reader interface) or add_gguf() (any object with the GgufModel shape).
//   (3) The fact m.container: set_container_fact() and format_in() (the format gate of a lever row).
//   (4) UB-T5 page release: release_pages(p, n) and release_tensor(). Switch STRATA_ONE_LOAD_RELEASE = 0 | 1.
//       Unset = the parent = NO release (the parent tree at adfb420 has no release). A bad value = [one-fault], exit 2.
//       The old upstream name is an ALIAS row (engine/data/one/one-alias.ld4.rows.txt, unit LD4): old "1" = keep = one 0; old "0" = one 1.
//       The alias reader sets the pair and refuses a conflict (exit 2); this reader reads the one name only (one reader, no second name in code).
// REUSE: release_pages is upstream 8c2afbc2b strata/core/mapped_pages.hpp (release_mapped_pages), same rounding and same OS calls.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "one_core.hpp"
#include "one_env.hpp"
#include "one_reader.hpp"

namespace strata::one::loader {

// ---- (1) format ------------------------------------------------------------------------------------------------------------------------
enum class Format { Unknown = 0, Strata, Gguf, PackDir, Safetensors };

// The value of the fact m.container. A pack folder has the name "pack-dir"; its own file format is a key of the pack description file (pack_container).
inline const char* format_name(Format f) {
    switch (f) {
    case Format::Strata: return "strata";
    case Format::Gguf: return "gguf";
    case Format::PackDir: return "pack-dir";
    case Format::Safetensors: return "safetensors";
    default: return "unknown";
    }
}
inline Format format_from_name(const char* n) {
    if (n == nullptr) return Format::Unknown;
    for (Format f : {Format::Strata, Format::Gguf, Format::PackDir, Format::Safetensors})
        if (std::strcmp(n, format_name(f)) == 0) return f;
    return Format::Unknown;
}
// The file format that a pack folder reads from (key "format" of the pack description file): "gguf" stays "gguf", any other text is returned as it is, empty = "unknown".
inline std::string pack_container(const char* format_key) { return (format_key == nullptr || *format_key == '\0') ? "unknown" : format_key; }

// Magic: "GGUF" (4 bytes) or "STRATA\0\1" (8 bytes, strata_reader.hpp). A folder that holds the marker file named by the adapter = PackDir. No magic = the file name (strata_rd_container_of).
// pack_marker = the name of the pack description file (data of the adapter); nullptr = no pack folder test.
inline Format detect(const char* path, const char* pack_marker = nullptr) {
    if (path == nullptr || *path == '\0') return Format::Unknown;
    unsigned char m[8] = {0};
    size_t got = 0;
    if (FILE* fp = std::fopen(path, "rb")) {
        got = std::fread(m, 1, sizeof m, fp);
        std::fclose(fp);
    }
    if (got >= 4 && std::memcmp(m, "GGUF", 4) == 0) return Format::Gguf;
    if (got == 8 && std::memcmp(m, "STRATA\0\1", 8) == 0) return Format::Strata;
    if (pack_marker != nullptr && *pack_marker != '\0') {
        const std::string t = std::string(path) + "/" + pack_marker;
        if (FILE* fp = std::fopen(t.c_str(), "rb")) { std::fclose(fp); return Format::PackDir; }
    }
    return format_from_name(strata_rd_container_of(path));
}

// ---- (2) the tensor directory ----------------------------------------------------------------------------------------------------------
struct OneTensorDesc {
    std::string name;
    int ndim = 0;
    int64_t shape[STRATA_RD_MAX_DIM] = {0, 0, 0, 0};
    int fmt = STRATA_RD_FMT_UNKNOWN;   // one_reader.hpp id (GGUF_RAW for a GGUF quant type)
    int native = -1;                   // the type id of the file format (ggml type for GGUF), -1 = none
    std::string type_name;             // the type name of the file format ("Q4_K", "MXFP4", "BF16"), empty = none
    int file_idx = 0;                  // index in OneTensorDir::file()
    uint64_t off = 0;                  // byte offset from the start of the FILE (not of the data part)
    uint64_t bytes = 0;
    const unsigned char* data = nullptr;   // the mapped bytes of the tensor, or nullptr (a file that is not mapped)
};

class OneTensorDir {
public:
    // A file of the model (a shard, the side table). Returns its index. The same path twice returns the first index.
    int add_file(const std::string& path) {
        for (size_t i = 0; i < files_.size(); ++i) if (files_[i] == path) return (int) i;
        files_.push_back(path);
        return (int) files_.size() - 1;
    }
    // 0 = added; -1 = refused (why says the reason): empty name, file_idx outside the files, or the name is in two files.
    int add(const OneTensorDesc& d, std::string* why = nullptr) {
        if (d.name.empty()) return fail(why, "tensor without a name");
        if (d.file_idx < 0 || (size_t) d.file_idx >= files_.size()) return fail(why, "tensor " + d.name + " names file " + std::to_string(d.file_idx) + " that is not added");
        const auto ins = index_.emplace(d.name, t_.size());
        if (!ins.second)
            return fail(why, "tensor " + d.name + " is in two files (" + files_[(size_t) t_[ins.first->second].file_idx] + " and " + files_[(size_t) d.file_idx] + ")");
        t_.push_back(d);
        return 0;
    }
    // A swap closes the model: no file, no tensor row, no name stays. The mapped bytes belong to the model, not to this directory.
    void clear() { files_.clear(); t_.clear(); index_.clear(); }
    size_t size() const { return t_.size(); }
    size_t file_count() const { return files_.size(); }
    const std::string& file(int i) const { return files_[(size_t) i]; }
    const OneTensorDesc& at(size_t i) const { return t_[i]; }
    const OneTensorDesc* find(const std::string& name) const {
        const auto it = index_.find(name);
        return it == index_.end() ? nullptr : &t_[it->second];
    }
    uint64_t total_bytes() const { uint64_t s = 0; for (const auto& d : t_) s += d.bytes; return s; }
    // Every tensor of a strata_reader (safetensors, or a Strata section reader that fills the interface), as file `fi`.
    int add_reader(const strata_reader* r, int fi, std::string* why = nullptr) {
        if (r == nullptr || r->count == nullptr || r->at == nullptr) return fail(why, "reader without count/at");
        for (int i = 0; i < r->count(r); ++i) {
            const strata_rd_tensor* s = r->at(r, i);
            if (s == nullptr || s->name == nullptr) return fail(why, "reader gave no tensor or no name at index " + std::to_string(i));
            OneTensorDesc d;
            d.name = s->name; d.ndim = s->ndim; d.fmt = s->fmt; d.file_idx = fi; d.off = s->off; d.bytes = s->bytes;
            for (int k = 0; k < STRATA_RD_MAX_DIM; ++k) d.shape[k] = s->shape[k];
            if (add(d, why) != 0) return -1;
        }
        return 0;
    }
    // Every tensor of every shard of an object with the strata::GgufModel shape: size(), shard(i).path() / tensors() / tensor_data(t) /
    // data_start(), and the free function tensor_payload_bytes(t) found by argument lookup. GGUF shape order is kept (dim 0 varies fastest).
    // A tensor whose bytes lie outside its shard file (a cut file) is refused too: m.in_bounds(t, shard index).
    // A tensor of unknown byte count (0) is refused: no directory row may have bytes 0 with a non-empty shape.
    // A refused add keeps the rows and files that were added before it (the caller stops the load on a refusal).
    template <class Model> int add_gguf(const Model& m, std::string* why = nullptr) {
        for (size_t si = 0; si < m.size(); ++si) {
            const auto& g = m.shard(si);
            const int fi = add_file(g.path());
            for (const auto& t : g.tensors()) {
                OneTensorDesc d;
                d.name = t.name; d.file_idx = fi; d.native = (int) t.type; d.type_name = t.type_name();
                d.ndim = (int) t.shape.size() > STRATA_RD_MAX_DIM ? STRATA_RD_MAX_DIM : (int) t.shape.size();
                for (int k = 0; k < d.ndim; ++k) d.shape[k] = (int64_t) t.shape[(size_t) k];
                d.fmt = t.type == 0 ? STRATA_RD_FMT_F32 : t.type == 1 ? STRATA_RD_FMT_F16 : t.type == 30 ? STRATA_RD_FMT_BF16 : STRATA_RD_FMT_GGUF_RAW;
                d.bytes = tensor_payload_bytes(t);
                d.off = g.data_start() + t.offset;
                if (d.bytes == 0) return fail(why, "tensor " + t.name + " has an unknown byte count");
                if (!m.in_bounds(t, si)) return fail(why, "tensor " + t.name + " lies outside the shard file " + g.path());
                d.data = g.tensor_data(t);
                if (add(d, why) != 0) return -1;
            }
        }
        return 0;
    }

private:
    static int fail(std::string* why, const std::string& m) { if (why != nullptr) *why = m; return -1; }
    std::vector<std::string> files_;
    std::vector<OneTensorDesc> t_;
    std::unordered_map<std::string, size_t> index_;
};

// ---- (3) the fact m.container and the format gate --------------------------------------------------------------------------------------
// Sets the fact m.container (one_facts.hpp key list) to the name of the format. The fact is the "model.format" of the lever rows (unit LD4 data).
inline void set_container_fact(strata_one_facts* f, Format fmt) { strata_one_set(f, "m.container", format_name(fmt)); }
// 1 when the fact m.container is one of the formats in `mask` (a bit for each Format value). A missing fact gives 0.
inline unsigned format_bit(Format f) { return 1u << (unsigned) f; }
inline int format_in(const strata_one_facts* f, unsigned mask) {
    const char* c = strata_one_get(f, "m.container");
    return c != nullptr && (format_bit(format_from_name(c)) & mask) != 0;
}

// ---- (4) UB-T5 page release ------------------------------------------------------------------------------------------------------------
// 1 = release the mapped pages after a copy-out, 0 = keep them (the parent). Read at each call: the reader is cheap and a test can change the value.
inline int release_enabled() {
    const char* o = env::one("STRATA_ONE_LOAD_RELEASE");
    if (o == nullptr || *o == '\0') return 0;   // unset = the parent = keep. The old name is set into the one name by the alias row, before this read.
    if (std::strcmp(o, "1") != 0 && std::strcmp(o, "0") != 0) env::bad("STRATA_ONE_LOAD_RELEASE", o, "0 or 1");
    return o[0] == '1';
}

// Gives the whole pages inside [p, p + n) back to the OS (madvise MADV_DONTNEED; Windows: VirtualUnlock trims the working set). The range is
// rounded INWARD: a page that a neighbour range still needs is never dropped. The pages stay in the OS page cache. Returns the bytes given back
// (0 when the switch is off, the range holds no whole page, or the OS call fails). `force` skips the switch (a test).
inline size_t release_pages(const void* p, size_t n, bool force = false) noexcept {
    if (p == nullptr || n == 0) return 0;
    if (!force && !release_enabled()) return 0;
#ifdef _WIN32
    SYSTEM_INFO si; GetSystemInfo(&si);
    const uintptr_t pg = si.dwPageSize;
#else
    const long ps = sysconf(_SC_PAGESIZE);
    const uintptr_t pg = ps > 0 ? (uintptr_t) ps : 4096;
#endif
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uintptr_t b = (a + pg - 1) & ~(pg - 1);
    const uintptr_t e = (a + n) & ~(pg - 1);
    if (e <= b) return 0;
#ifdef _WIN32
    VirtualUnlock(reinterpret_cast<void*>(b), (SIZE_T) (e - b));   // ERROR_NOT_LOCKED is expected here
    return (size_t) (e - b);
#else
    return madvise(reinterpret_cast<void*>(b), (size_t) (e - b), MADV_DONTNEED) == 0 ? (size_t) (e - b) : 0;
#endif
}
// The pages of one directory row, after its bytes are copied out. A row with no mapped data gives 0.
inline size_t release_tensor(const OneTensorDesc& d, bool force = false) noexcept {
    return d.data == nullptr ? 0 : release_pages(d.data, (size_t) d.bytes, force);
}

}  // namespace strata::one::loader
