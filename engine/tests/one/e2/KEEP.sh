#!/bin/bash
# KEEP.sh - unit KEEP (step E3, ESC-PORT-HOLES open item 4): host test of engine/src/one/core/one_serve_keep.hpp.
# Needs g++, git and python3 only (no CUDA, no card, no box). Prints PASS KEEP and exits 0. ASD-STE100.
# What it does:
#   1. Static checks of the header: no env read, no model name, no second body of a core part.
#   2. The header alone builds with warnings as errors.
#   3. IDENTITY: the old park store (the class Store of inkling2/ink_one_conv.h, taken from the git commit OLD_REV) and the new ParkStore get the
#      same random calls (park, find, stop pass, invalidate) over a mock backend and a mock port. Results, state, files of the folder and log lines must be equal.
#   4. BEHAVIOR with a toy family (the toy PORT struct, as S1.sh and S2.sh do), through the real Slots, Commands, Step and Serve of units S1 and S2:
#      the prefix decision (full match, prompt-end checkpoint, parked conversation, reset), the checkpoint save, the image rows (no reuse, no park, no
#      checkpoint, no shared start, no reuse of the state by a later text prompt), a swap in the middle of a prompt read, the park and the stop pass,
#      the shared start through the real SessionMem and MemImages.
# KEEP_CORE: a test hook. A folder of the core headers (default: engine/src/one/core). A folder with no header gives the "failing first" line.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(cd "$D/../../../.." && pwd)
E="$S/engine"
C=${KEEP_CORE:-$E/src/one/core}
OLD_REV=bb8cce3
T=$(mktemp -d "${TMPDIR:-/tmp}/keep-e3.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL KEEP: $*"; exit 1; }

HDR="$C/one_serve_keep.hpp"
[ -f "$HDR" ] || fail "file missing: engine/src/one/core/one_serve_keep.hpp"

# ---- 1. static checks (comments are removed first)
python3 - "$HDR" <<'PY' || fail "static check"
import re, sys
bad = 0
txt = open(sys.argv[1], encoding="utf-8").read()
txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
for n, line in enumerate(txt.split("\n"), 1):
    code = line.split("//")[0]
    if re.search(r"qwen4|Qwen4|QWEN4|ds4|DS4|deepseek|DeepSeek|inkling|Inkling|dsv41|ink_|INK_", code):
        print("model name in code: line %d: %s" % (n, line.strip())); bad += 1
    if re.search(r"getenv\s*\(|conv_disk_dir\s*\(|strata_one_env", code):
        print("env read in code: line %d: %s" % (n, line.strip())); bad += 1
for pat, what in ((r"\bclass\s+SessionMem\b", "a second block table"), (r"\bclass\s+ConvDisk\b", "a second disk store"),
                  (r"\bclass\s+VmmPool\b", "a second pool"), (r"\bstrata_pfx_find\s*\([^;]*\{", "a second prefix rule"),
                  (r"\bone_sched_\w+\s*\([^;]*\{", "a second scheduler rule"), (r"\bcudaMalloc|\bcudaMemcpy|<cuda", "a CUDA call"),
                  (r"\bstruct\s+SampleOpts\b|\bsample_logits\s*\([^;]*\{", "a second sampler")):
    if re.search(pat, txt):
        print("second body in one_serve_keep.hpp: " + what); bad += 1
sys.exit(1 if bad else 0)
PY

INC=(-I "$C" -I "$E/src" -I "$E/include")
# ---- 2. the header alone
printf '#include "one_serve_keep.hpp"\nint main() { return 0; }\n' > "$T/alone.cpp"
g++ -std=c++17 -Wall -Wextra -Werror -fsyntax-only "${INC[@]}" "$T/alone.cpp" 2> "$T/alone.err" || { head -30 "$T/alone.err"; fail "one_serve_keep.hpp does not build alone"; }

# ---- 3. the old park store from git, beside a stub of the backend header (the class Store needs only the 5 park calls)
mkdir -p "$T/old/inkling2" || fail "mkdir"
git -C "$S" show "$OLD_REV:engine/src/inkling2/ink_one_conv.h" > "$T/old/inkling2/ink_one_conv.h" || fail "git show $OLD_REV:engine/src/inkling2/ink_one_conv.h"
mkdir -p "$T/old/one" && ln -s "$C" "$T/old/one/core" || fail "link"   # the old header includes ../one/core/one_conv_disk.hpp: the same folder as the new header
cat > "$T/old/inkling2/ink_backend.h" <<'EOT'
#pragma once
#include <cstdint>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>
namespace ink2 {
class InkBackend {
public:
    virtual ~InkBackend() = default;
    struct ParkedState {
        virtual ~ParkedState() = default;
        virtual size_t bytes() const = 0;
        virtual bool serialize(std::vector<uint8_t>& out) const { (void)out; return false; }
    };
    virtual std::unique_ptr<ParkedState> parked_from_bytes(const uint8_t*, size_t) { return nullptr; }
    virtual std::string conversation_identity() const { return std::string(); }
    virtual bool can_park() const { return false; }
    virtual std::unique_ptr<ParkedState> park_slot(int, int) { return nullptr; }
    virtual bool unpark_slot(int, int, ParkedState&) { return false; }
};
}  // namespace ink2
EOT

cat > "$T/park_id.cpp" <<'CPP'
#include "inkling2/ink_one_conv.h"
#include "one_serve_keep.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <unistd.h>
#include <fcntl.h>

namespace sv = strata::one::serve;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static double g_clk_old = 0.0, g_clk_new = 0.0;
static double clk_old() { return g_clk_old += 1.0; }
static double clk_new() { return g_clk_new += 1.0; }

static std::vector<uint8_t> blob(int slot, int n) {
    std::vector<uint8_t> v(static_cast<size_t>(n) * 4 + 16);
    for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<uint8_t>((i * 31 + static_cast<size_t>(slot) * 7 + static_cast<size_t>(n)) & 0xFF);
    return v;
}
struct OSt : ink2::InkBackend::ParkedState {
    std::vector<uint8_t> d;
    size_t bytes() const override { return d.size(); }
    bool serialize(std::vector<uint8_t>& o) const override { o = d; return true; }
};
struct OBe : ink2::InkBackend {
    bool can = true, unpark_ok = true;
    std::string id = "LAYOUT1;";
    int unparks = 0;
    bool can_park() const override { return can; }
    std::string conversation_identity() const override { return id; }
    std::unique_ptr<ParkedState> park_slot(int slot, int n) override { auto s = std::make_unique<OSt>(); s->d = blob(slot, n); return s; }
    std::unique_ptr<ParkedState> parked_from_bytes(const uint8_t* p, size_t n) override {
        if (n % 4 != 0) return nullptr;
        auto s = std::make_unique<OSt>(); s->d.assign(p, p + n); return s;
    }
    bool unpark_slot(int, int, ParkedState&) override { ++unparks; return unpark_ok; }
};
struct NSt : sv::ParkedState {
    std::vector<uint8_t> d;
    size_t bytes() const override { return d.size(); }
    bool serialize(std::vector<uint8_t>& o) const override { o = d; return true; }
};
struct NBe {
    bool can = true, unpark_ok = true;
    std::string id = "LAYOUT1;";
    int unparks = 0;
    sv::ParkPort port() {
        sv::ParkPort p;
        p.can_park = [this]() { return can; };
        p.layout_identity = [this]() { return id; };
        p.park = [](int slot, int n) -> std::unique_ptr<sv::ParkedState> { auto s = std::make_unique<NSt>(); s->d = blob(slot, n); return s; };
        p.from_bytes = [](const uint8_t* b, size_t n) -> std::unique_ptr<sv::ParkedState> {
            if (n % 4 != 0) return nullptr;
            auto s = std::make_unique<NSt>(); s->d.assign(b, b + n); return s;
        };
        p.unpark = [this](int, int, sv::ParkedState&) { ++unparks; return unpark_ok; };
        return p;
    }
};

/* The stderr text of an old call: dup2 into a file. */
struct Capture {
    int saved = -1; std::string path;
    explicit Capture(const std::string& p) : path(p) { std::fflush(stderr); saved = dup(2); int fd = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644); dup2(fd, 2); close(fd); }
    std::string end() { std::fflush(stderr); dup2(saved, 2); close(saved); std::ifstream f(path); std::stringstream ss; ss << f.rdbuf(); return ss.str(); }
};
static std::string take(std::FILE* f) {
    std::fflush(f); long n = std::ftell(f);
    std::string s(static_cast<size_t>(n), '\0');
    std::rewind(f);
    if (n > 0 && std::fread(&s[0], 1, static_cast<size_t>(n), f) != static_cast<size_t>(n)) s.clear();
    std::rewind(f);
    if (ftruncate(fileno(f), 0) != 0) s.clear();
    return s;
}
static std::string replace_all(std::string s, const std::string& a, const std::string& b) {
    if (a.empty()) return s;
    for (size_t p = 0; (p = s.find(a, p)) != std::string::npos; p += b.size()) s.replace(p, a.size(), b);
    return s;
}
static std::string norm(std::string s, const std::string& dir) {
    s = replace_all(s, "[ink-serve]", "[one-serve]");
    return replace_all(s, dir, "<D>");
}
static std::string files_of(const std::string& dir) {
    std::map<std::string, uintmax_t> m;
    for (const auto& de : std::filesystem::directory_iterator(dir)) m[de.path().filename().string()] = std::filesystem::file_size(de.path());
    std::string o;
    for (auto& kv : m) o += kv.first + ":" + std::to_string(kv.second) + ";";
    return o;
}

static void run(int seed, int64_t ram, int64_t cap, int min_tok, bool disk, bool can_park, bool unpark_ok) {
    char b1[] = "/tmp/keepid_old.XXXXXX", b2[] = "/tmp/keepid_new.XXXXXX";
    std::string d_old = mkdtemp(b1), d_new = mkdtemp(b2);
    g_clk_old = g_clk_new = 0.0;
    OBe obe; obe.can = can_park; obe.unpark_ok = unpark_ok;
    NBe nbe; nbe.can = can_park; nbe.unpark_ok = unpark_ok;
    ink_one_conv::Store old_s;
    sv::ParkStore new_s;
    std::FILE* nlog = std::tmpfile();
    {
        ink_one_conv::Config cc;
        cc.dir = disk ? d_old : ""; cc.cap_bytes = cap; cc.ram_bytes = ram; cc.min_tokens = min_tok;
        cc.identity = []() { return std::string("ENGINE;"); };
        Capture cap_old("/tmp/keepid_stderr.txt");
        const bool r_old = old_s.start(obe, cc, clk_old);
        const std::string t_old = cap_old.end();
        sv::ParkConfig pc;
        pc.dir = disk ? d_new : ""; pc.cap_bytes = cap; pc.cap_default = int64_t(8) << 30; pc.ram_bytes = ram; pc.min_tokens = min_tok;
        pc.identity = []() { return std::string("ENGINE;"); };
        const bool r_new = new_s.start(nbe.port(), pc, clk_new, nlog);
        CHECK(r_old == r_new);
        CHECK(norm(t_old, d_old) == norm(take(nlog), d_new));
    }
    std::mt19937 rng(static_cast<unsigned>(seed));
    std::vector<std::vector<int32_t> > convs;
    for (int c = 0; c < 4; ++c) {
        std::vector<int32_t> v;
        const int n = 20 + static_cast<int>(rng() % 30);
        for (int i = 0; i < n; ++i) v.push_back(static_cast<int32_t>(1 + rng() % (c < 2 ? 3 : 200)));
        convs.push_back(v);
    }
    auto prefix_of = [&](int c, int n) { return std::vector<int32_t>(convs[static_cast<size_t>(c)].begin(), convs[static_cast<size_t>(c)].begin() + n); };
    for (int op = 0; op < 160; ++op) {
        const int kind = static_cast<int>(rng() % 10);
        const int c = static_cast<int>(rng() % 4);
        const int n = 2 + static_cast<int>(rng() % static_cast<unsigned>(convs[static_cast<size_t>(c)].size() - 3));
        const int slot = static_cast<int>(rng() % 3);
        Capture cap_old("/tmp/keepid_stderr.txt");
        std::string t_old;
        if (kind < 4) {
            const auto pre = prefix_of(c, n);
            const bool a = old_s.park_current(obe, slot, pre);
            t_old = cap_old.end();
            const bool b = new_s.park_current(slot, pre);
            CHECK(a == b);
        } else if (kind < 8) {
            std::vector<int32_t> ids = prefix_of(c, n);
            const int extra = 1 + static_cast<int>(rng() % 5);
            for (int i = 0; i < extra; ++i) ids.push_back(static_cast<int32_t>(900 + i));
            const int best = static_cast<int>(rng() % 12);
            ink_one_conv::Parked po; sv::Parked pn; int lo = -1, ln = -1;
            const bool a = old_s.find(obe, slot, ids, best, po, lo);
            t_old = cap_old.end();
            const bool b = new_s.find(slot, ids, best, pn, ln);
            CHECK(a == b);
            if (a && b) {
                CHECK(lo == ln && po.prefix == pn.prefix && po.bytes == pn.bytes);
                std::vector<uint8_t> x, y;
                CHECK(po.st && pn.st && po.st->serialize(x) && pn.st->serialize(y) && x == y);
            }
        } else if (kind == 8) {
            const int active = static_cast<int>(rng() % 3);   /* this slot runs: no park for it */
            const auto pa = prefix_of(0, 5 + slot), pb = prefix_of(1, 6 + slot), pc2 = prefix_of(2, 7 + slot);
            auto fn = [&](int s) -> const std::vector<int32_t>* { return s == active ? nullptr : (s == 0 ? &pa : (s == 1 ? &pb : &pc2)); };
            old_s.stop_pass(obe, 3, fn);
            t_old = cap_old.end();
            new_s.stop_pass(3, fn);
        } else {
            t_old = cap_old.end();
            if (op > 120 && rng() % 4 == 0) { Capture c2("/tmp/keepid_stderr.txt"); old_s.invalidate("test"); t_old = c2.end(); new_s.invalidate("test"); }
        }
        CHECK(norm(t_old, d_old) == norm(take(nlog), d_new));
        CHECK(old_s.on() == new_s.on() && old_s.disk_on() == new_s.disk_on());
        CHECK(old_s.parked_count() == new_s.parked_count() && old_s.parked_bytes() == new_s.parked_bytes());
        if (disk) {
            CHECK(files_of(d_old) == files_of(d_new));
            CHECK(old_s.disk().count() == new_s.disk().count() && old_s.disk().total_bytes() == new_s.disk().total_bytes());
            CHECK(old_s.disk().written_bytes() == new_s.disk().written_bytes());
        }
        if (g_fail) { std::printf("  (seed %d ram %lld cap %lld op %d kind %d)\n", seed, static_cast<long long>(ram), static_cast<long long>(cap), op, kind); return; }
    }
    std::fclose(nlog);
    std::filesystem::remove_all(d_old); std::filesystem::remove_all(d_new);
}

int main() {
    { const int sr[strata::one::sample::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64}; strata::one::sample::serve_rows_set(sr); }   // E34-FIX F1: the core has no fallback file; the test sets the rows (the values of the pair files)
    /* ram + disk; ram only; disk only; a small cap; a store that cannot park; an unpark that fails */
    run(1, 4096, int64_t(1) << 20, 4, true, true, true);
    run(2, 600, int64_t(1) << 20, 4, true, true, true);
    run(3, 4096, 0, 4, false, true, true);
    run(4, 0, int64_t(1) << 20, 4, true, true, true);
    run(5, 900, 700, 4, true, true, true);
    run(6, 4096, int64_t(1) << 20, 4, true, false, true);
    run(7, 2048, int64_t(1) << 20, 8, true, true, false);
    for (int s = 8; s < 14; ++s) run(s, 1500 + s * 100, 3000 + s * 200, 3, (s % 2) == 0, true, true);
    if (g_fail) { std::printf("park_id: %d check(s) failed\n", g_fail); return 1; }
    std::printf("park_id: identity passed (old Store of %s and new ParkStore: results, state, files, log lines equal)\n", "bb8cce3");
    return 0;
}
CPP
g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread -I "$T/old" "${INC[@]}" "$T/park_id.cpp" -o "$T/park_id" 2> "$T/park_id.err" || { head -40 "$T/park_id.err"; fail "park_id.cpp does not build"; }
"$T/park_id" || fail "the identity test of the park store"

# ---- 4. behavior with a toy family
cat > "$T/keep_test.cpp" <<'CPP'
#include "one_serve_keep.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <thread>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sv = strata::one::serve;
namespace pr = strata::one::proto;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static const int kV = 16;
static const int kHid = 2;
static const uint64_t kSeed = 7001;

/* ---- the toy family: the next token is (input token + 1) % V. The image of a slot is 8 bytes: the position and a tag. ---- */
struct Toy {
    std::vector<std::string> ev;                                   /* "save s p", "restore s p", "reset s" */
    std::vector<std::vector<std::array<long long, 3> > > batches;   /* slot, pos, tok of each row */
    std::vector<float> buf;
    bool fail_save = false;
    uint64_t spec_bytes = 8;                                       /* the bytes of the one state kind (it can change with a swap) */
    strata_fam_state spec_row = {"st", 8, STRATA_FAM_RB_LENGTH, 1};
    int bad_restore_tag = 0;                                       /* a restore that got an image with a wrong tag */
    int inside_rc = 0;                                             /* what toy_save_inside returns (a test sets fam.save_inside) */
    int count(const std::string& p) const { int n = 0; for (const auto& e : ev) if (e.rfind(p, 0) == 0) ++n; return n; }
    bool has(const std::string& e) const { for (const auto& x : ev) if (x == e) return true; return false; }
};
static int toy_accepts(strata_family*, const strata_one_facts*, char*, size_t) { return 0; }
static int toy_open(strata_family*, const strata_reader*, char*, size_t) { return 0; }
static void toy_close(strata_family*) {}
static const strata_fam_state* toy_spec(strata_family* f, int* n) { Toy* t = static_cast<Toy*>(f->self); t->spec_row.bytes_slot = t->spec_bytes; *n = 1; return &t->spec_row; }
static int toy_slot_open(strata_family*, int) { return 0; }
static void toy_slot_reset(strata_family* f, int slot) { static_cast<Toy*>(f->self)->ev.push_back("reset " + std::to_string(slot)); }
static int toy_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
    Toy* t = static_cast<Toy*>(f->self);
    std::vector<std::array<long long, 3> > rows;
    int nw = 0;
    for (int i = 0; i < b->n; ++i) { rows.push_back({{b->rows[i].slot, b->rows[i].pos, b->rows[i].tok}}); if (b->rows[i].want_logits) ++nw; }
    t->batches.push_back(rows);
    t->buf.assign(static_cast<size_t>(nw) * kV, 0.0f);
    int k = 0;
    for (int i = 0; i < b->n; ++i) {
        if (!b->rows[i].want_logits) continue;
        float* r = &t->buf[static_cast<size_t>(k) * kV];
        for (int v = 0; v < kV; ++v) r[v] = 0.1f * static_cast<float>(v);
        r[(b->rows[i].tok + 1) % kV] = 50.0f;
        ++k;
    }
    std::memset(out, 0, sizeof *out);
    out->logits = t->buf.data();
    out->n_logits = nw;
    return 0;
}
static int toy_commit(strata_family*, int, int) { return 0; }
static int toy_save(strata_family* f, int slot, int64_t pos, void* image) {
    Toy* t = static_cast<Toy*>(f->self);
    if (t->fail_save) return -1;
    t->ev.push_back("save " + std::to_string(slot) + " " + std::to_string(static_cast<long long>(pos)));
    int32_t v[2] = {static_cast<int32_t>(pos), 0x5A5A};
    if (image != nullptr) std::memcpy(image, v, 8);
    return 0;
}
static int toy_save_inside(strata_family* f, int slot, int64_t pos0, int n, int64_t pos, void* image) {
    Toy* t = static_cast<Toy*>(f->self);
    t->ev.push_back("inside " + std::to_string(slot) + " " + std::to_string(static_cast<long long>(pos0)) + " " + std::to_string(n) + " " + std::to_string(static_cast<long long>(pos)));
    if (t->inside_rc != 0) return t->inside_rc;
    int32_t v[2] = {static_cast<int32_t>(pos), 0x5A5A};
    if (image != nullptr) std::memcpy(image, v, 8);
    return 0;
}
static int toy_restore(strata_family* f, int slot, int64_t pos, const void* image) {
    Toy* t = static_cast<Toy*>(f->self);
    t->ev.push_back("restore " + std::to_string(slot) + " " + std::to_string(static_cast<long long>(pos)));
    int32_t v[2] = {0, 0};
    if (image != nullptr) std::memcpy(v, image, 8);
    if (v[0] != static_cast<int32_t>(pos) || v[1] != 0x5A5A) ++t->bad_restore_tag;   /* the image of another position or a damaged image */
    return 0;
}
static strata_family make_toy(Toy* t) {
    strata_family f;
    std::memset(&f, 0, sizeof f);
    f.accepts = toy_accepts; f.open = toy_open; f.close = toy_close; f.spec = toy_spec; f.slot_open = toy_slot_open;
    f.slot_reset = toy_slot_reset; f.step = toy_step; f.commit = toy_commit; f.save = toy_save; f.restore = toy_restore;
    f.self = t;
    return f;
}

static std::string take(std::FILE* f) {
    std::fflush(f); long n = std::ftell(f);
    std::string s(static_cast<size_t>(n), '\0');
    std::rewind(f);
    if (n > 0 && std::fread(&s[0], 1, static_cast<size_t>(n), f) != static_cast<size_t>(n)) s.clear();
    std::rewind(f);
    if (ftruncate(fileno(f), 0) != 0) s.clear();
    return s;
}
static bool has_line(const std::string& all, const std::string& prefix) {
    std::istringstream is(all); std::string l;
    while (std::getline(is, l)) if (l.rfind(prefix, 0) == 0) return true;
    return false;
}
/* the ids 1..14 in a ring, from `off`: the toy never makes the end token 15 from them (no end token is set anyway) */
static std::vector<int32_t> ids(int n, int off = 0) { std::vector<int32_t> v; for (int i = 0; i < n; ++i) v.push_back(static_cast<int32_t>((off + i) % 14 + 1)); return v; }
static std::string join(const std::vector<int32_t>& v) { std::string s; for (size_t i = 0; i < v.size(); ++i) { if (i) s += ","; s += std::to_string(v[i]); } return s; }
static std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) { a.insert(a.end(), b.begin(), b.end()); return a; }

struct Rig {
    Toy toy;
    strata_family fam;
    std::FILE* out;
    std::FILE* log;
    sv::Slots slots;
    sv::Commands cmd;
    sv::Step step;
    sv::Keep keep;
    Rig(int n_slots = 2, int ctx = 64, int chunk = 8, int ckpt_min = 16, int max_defer = 2)
        : fam(make_toy(&toy)), out(std::tmpfile()), log(std::tmpfile()), slots(n_slots, kSeed), cmd(slots, &fam, out, log, ctx),
          step(&fam, out, log, mk(ctx, chunk)), keep(slots, &fam, out, log) {
        sv::KeepConfig kc;
        kc.ckpt_min_prompt = ckpt_min; kc.max_defer = static_cast<size_t>(max_defer);
        std::string why;
        CHECK(keep.init(kc, &why));
        cmd.hidden = kHid;   /* the admit checks the image rows over the whole prompt (S1, review wave 2 and 3 B1) */
        wire();
    }
    ~Rig() { std::fclose(out); std::fclose(log); }
    static sv::StepConfig mk(int ctx, int chunk) { sv::StepConfig c; c.vocab = kV; c.max_ctx = ctx; c.chunk = chunk; c.hidden = kHid; return c; }
    void wire() {
        cmd.hooks.pre = [this](const std::string& l) { return keep.pre(l); };
        cmd.hooks.reuse = [this](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [this](sv::Req& r, int u) { keep.started(r, u); };
        cmd.hooks.prompt = [](const pr::ParsedGen& pg, sv::Req& rq, std::string&) {   /* a request with image=... gets image rows: the toy picture is 1 row at position 1 */
            rq.prompt_ids = pg.ids;
            if (!pg.images.empty()) { rq.embed_idx.assign(pg.ids.size(), -1); rq.embed_idx[1] = 0; rq.embeds = {1.f, 2.f}; }
            return true;
        };
        step.hooks.ckpt_save = [this](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.ckpt_save_inside = [this](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
        step.hooks.read_fed = [this](sv::Req& r, int fed, int n) { keep.read_fed(r, fed, n); };
        step.hooks.poisoned = [this](sv::Req& r) { keep.poisoned(r); };
    }
    int pass() { int sole = -1; int n = slots.count_active(&sole); keep.first_step(slots, n, sole); return step.run_pass(slots, n); }
    void run_all(int max = 200) { for (int i = 0; i < max && slots.count_active() > 0; ++i) CHECK(pass() == 0); CHECK(slots.count_active() == 0); }
    /* one request on slot 0 up to its end */
    void gen(const std::vector<int32_t>& p, int max_new = 2, const char* extra = "") {
        CHECK(cmd.handle(std::string("GEN ") + std::to_string(max_new) + " " + extra + join(p)));
        run_all();
    }
};

int main() {
    { const int sr[strata::one::sample::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64}; strata::one::sample::serve_rows_set(sr); }   // E34-FIX F1: the core has no fallback file; the test sets the rows (the values of the pair files)
    /* ---- A. the prompt-end checkpoint: saved at prompt_len - 1, restored by the next request that shares the first 19 tokens ---- */
    {
        Rig r;
        const auto p1 = ids(20);
        CHECK(r.cmd.handle("GEN 2 " + join(p1)));
        CHECK(r.slots[0].ckpt_pending && r.slots[0].reused_tokens == 0);
        take(r.out);
        r.run_all();
        CHECK(r.toy.has("save 0 19") && r.toy.count("save") == 1);
        CHECK(r.slots[0].prompt_ckpt_prefix.size() == 19 && r.slots[0].cached_prefix.size() == 21);   /* the prompt and the first generated token */
        CHECK(r.toy.count("restore") == 0 && r.toy.count("reset") == 1);                               /* the first request reset the slot only */
        take(r.out);
        /* R2 shares the checkpoint but not the whole cache: the checkpoint is restored (old line 712) */
        const auto p2 = cat(p1, {9, 10, 11});
        CHECK(r.cmd.handle("GEN 2 " + join(p2)));
        const std::string t = take(r.out);
        CHECK(has_line(t, "RESUME 19") && r.toy.has("restore 0 19") && r.toy.bad_restore_tag == 0);
        CHECK(r.slots[0].reused_tokens == 19 && r.slots[0].prefill_pos == 19 && r.slots[0].ckpt_pending);   /* a new checkpoint comes at 22 */
        r.run_all();
        CHECK(r.toy.has("save 0 22") && r.slots[0].prompt_ckpt_prefix.size() == 22);
        /* R3 begins with the whole cache of R2: the full match wins, no restore (old line 710) */
        const std::vector<int32_t> cached = r.slots[0].cached_prefix;
        const int n_restore = r.toy.count("restore");
        take(r.out);
        CHECK(r.cmd.handle("GEN 2 " + join(cat(cached, {5, 5}))));
        const std::string t3 = take(r.out);
        CHECK(has_line(t3, "RESUME " + std::to_string(cached.size())) && r.toy.count("restore") == n_restore);
        r.run_all();
        /* a prompt that differs inside the checkpoint prefix reuses nothing: the slot is reset */
        take(r.out);
        const int n_reset = r.toy.count("reset");
        auto p4 = ids(30, 3);
        CHECK(r.cmd.handle("GEN 2 " + join(p4)));
        CHECK(!has_line(take(r.out), "RESUME") && r.toy.count("reset") == n_reset + 1 && r.slots[0].reused_tokens == 0);
        r.run_all();
        /* a prompt below the checkpoint minimum saves nothing */
        const int n_save = r.toy.count("save");
        r.gen(ids(10, 2));
        CHECK(r.toy.count("save") == n_save);
        /* the family declines the image (-1): no checkpoint, and the loop goes on */
        r.toy.fail_save = true;
        r.gen(ids(20, 5));
        CHECK(r.slots[0].prompt_ckpt_prefix.empty() && r.slots[0].generated == 2);
        r.toy.fail_save = false;
        r.gen(ids(22, 6));
        CHECK(r.slots[0].prompt_ckpt_prefix.size() == 21);   /* the family declines one call, not the run: the next request asks again (as MemImages does) */
    }

    /* ---- B. BCO and a non-finite row: the slot lost its rows, so the checkpoint is not used ---- */
    {
        Rig r;
        const auto p1 = ids(20);
        r.gen(p1);
        CHECK(r.toy.count("save") == 1);
        {   /* the prefix is shorter than the saved position: the image is not used (it would be the image of another position) */
            r.slots[0].prompt_ckpt_prefix.resize(10);
            take(r.out);
            CHECK(r.cmd.handle("GEN 2 " + join(cat(p1, {9, 10, 11}))));
            CHECK(!has_line(take(r.out), "RESUME") && r.toy.count("restore") == 0);
            r.run_all();
        }
        CHECK(r.cmd.handle("BCO 0 1,2,3"));
        CHECK(r.slots[0].cached_prefix.empty() && !r.slots[0].prompt_ckpt_prefix.empty());   /* the old BCO clears the cache only */
        take(r.out);
        CHECK(r.cmd.handle("GEN 2 " + join(cat(p1, {9, 10, 11}))));
        CHECK(!has_line(take(r.out), "RESUME") && r.toy.count("restore") == 0 && r.slots[0].reused_tokens == 0);
        r.run_all();
        /* poisoned */
        sv::Req& rq = r.slots[0];
        CHECK(!rq.prompt_ckpt_prefix.empty());
        r.keep.poisoned(rq);
        CHECK(rq.prompt_ckpt_prefix.empty());
    }

    /* ---- C. the gates: adjust lowers the reuse, note sees how, read_hint sees the read size ---- */
    {
        Rig r;
        const auto p1 = ids(20);
        r.gen(p1);
        std::vector<std::string> notes; int hint = -1; int adj_calls = 0;
        r.keep.gates.note = [&](sv::Req&, const char* how, int u) { notes.push_back(std::string(how) + ":" + std::to_string(u)); };
        r.keep.gates.read_hint = [&](sv::Req&, int est) { hint = est; };
        r.keep.gates.adjust = [&](sv::Req&, int u) { ++adj_calls; return u; };
        take(r.out);
        CHECK(r.cmd.handle("GEN 2 " + join(cat(p1, {9, 10, 11}))));
        CHECK(notes.size() == 1 && notes[0] == "ckpt:19" && hint == -1 && adj_calls == 1);
        r.run_all();
        r.keep.gates.adjust = [&](sv::Req&, int) { return 0; };   /* the family says: read again */
        const int n_reset = r.toy.count("reset");
        CHECK(r.cmd.handle("GEN 2 " + join(cat(r.slots[0].cached_prefix, {5, 5}))));
        CHECK(r.slots[0].reused_tokens == 0 && r.toy.count("reset") == n_reset + 1 && hint == r.slots[0].prompt_len && notes.back() == "none:0");
        r.run_all();
    }

    /* ---- D. image rows (ESC-PORT-HOLES open item 4): no reuse, no checkpoint, no park, no shared start, and no reuse of its state by a later text prompt ---- */
    {
        Rig r;
        sv::ParkConfig pcd;
        pcd.ram_bytes = 4096; pcd.min_tokens = 4;   /* the RAM list only */
        r.keep.park.start(r.keep.family_park_port("toy;"), pcd, nullptr, r.log);
        CHECK(r.keep.park.on());
        const auto p1 = ids(20);
        r.gen(p1);
        CHECK(r.toy.count("save") == 1 && !r.slots[0].prompt_ckpt_prefix.empty());
        const int n_reset = r.toy.count("reset"), n_save = r.toy.count("save"), n_restore = r.toy.count("restore");
        take(r.out);
        const size_t nb_img = r.toy.batches.size();
        const auto pi = cat(p1, {9, 10, 11});   /* the same tokens as a text request that would reuse the checkpoint */
        CHECK(r.cmd.handle("GEN 2 image=a.png " + join(pi)));
        const std::string t = take(r.out);
        CHECK(!has_line(t, "RESUME") && r.toy.count("reset") == n_reset + 1 && r.toy.count("restore") == n_restore);
        CHECK(!r.slots[0].embed_idx.empty() && !r.slots[0].ckpt_pending && !r.slots[0].pfx_pending && r.slots[0].reused_tokens == 0);
        CHECK(r.keep.park.parked_count() == 0);   /* the old conversation of the slot is not parked by an image request (old line 669) */
        CHECK(r.slots[0].prompt_ckpt_prefix.empty());
        r.run_all();
        CHECK(r.toy.count("save") == n_save);   /* no checkpoint of an image request */
        /* the batch of the first pass carried the picture row: embed rows are the step's work (S2); here only: the read started at position 0 */
        CHECK(r.toy.batches.size() > nb_img && r.toy.batches[nb_img][0][1] == 0);
        /* a text prompt with the same tokens as the image request: its state is not reused (decision 5) */
        const std::vector<int32_t> cached = r.slots[0].cached_prefix;
        take(r.out);
        const int n_reset2 = r.toy.count("reset");
        CHECK(r.cmd.handle("GEN 2 " + join(cat(cached, {5, 5}))));
        CHECK(!has_line(take(r.out), "RESUME") && r.toy.count("reset") == n_reset2 + 1 && r.slots[0].reused_tokens == 0);
        r.run_all();
        /* and the next text request reuses the state of the text request as usual */
        take(r.out);
        CHECK(r.cmd.handle("GEN 2 " + join(cat(r.slots[0].cached_prefix, {5, 5}))));
        CHECK(has_line(take(r.out), "RESUME"));
        r.run_all();
    }

    /* ---- E. the park store: park the slot's conversation before another one overwrites it; put it back; disk round trip; the stop pass skips a running slot ---- */
    {
        char dtmpl[] = "/tmp/keep_park.XXXXXX";
        const std::string dir = mkdtemp(dtmpl);
        const auto p1 = ids(20), p2 = ids(24, 5);
        {
            Rig r;
            sv::ParkConfig pc;
            pc.dir = dir; pc.cap_default = int64_t(1) << 20; pc.ram_bytes = 1024; pc.min_tokens = 4;
            pc.identity = []() { return std::string("ENGINE;"); };
            CHECK(r.keep.park.start(r.keep.family_park_port("toy;"), pc, nullptr, r.log) && r.keep.park.on() && r.keep.park.disk_on());
            r.gen(p1);                         /* slot 0 holds P1, checkpoint at 19 */
            CHECK(r.keep.park.parked_count() == 0);
            take(r.out);
            r.gen(p2);                         /* P2 overwrites the slot: P1 is parked first (old line 705) */
            CHECK(r.keep.park.parked_count() == 1 && r.keep.park.parked_bytes() == 8);
            CHECK(r.toy.count("restore") == 0);
            take(r.out);
            CHECK(r.cmd.handle("GEN 2 " + join(cat(p1, {9, 10, 11}))));   /* P1 comes back: the checkpoint at 19 */
            const std::string t = take(r.out);
            CHECK(has_line(t, "RESUME 19") && r.toy.has("restore 0 19") && r.toy.bad_restore_tag == 0);
            CHECK(r.keep.park.parked_count() == 1);   /* P2 took its place in the list */
            CHECK(r.slots[0].prompt_ckpt_prefix.size() == 19 && r.slots[0].cached_prefix.size() >= 19);
            r.run_all();
            /* the stop pass: slot 1 runs (a BGEN request in the middle of its read); slot 0 does not */
            CHECK(r.cmd.handle("BGEN 1 2 " + join(ids(30, 2))));
            r.run_all();                       /* slot 1 holds a conversation with a checkpoint at 29 */
            CHECK(r.slots[1].prompt_ckpt_prefix.size() == 29);
            CHECK(r.cmd.handle("BGEN 1 2 " + join(cat(ids(30, 2), {9, 9, 9}))));   /* it reuses the checkpoint: the prefix stays, the slot is in the middle of a read */
            CHECK(r.slots[1].active && r.slots[1].reading() && r.slots[1].prompt_ckpt_prefix.size() == 29);
            take(r.log);
            r.keep.at_end(r.slots);
            CHECK(take(r.log).find("slot 1:") == std::string::npos);   /* a running slot is not parked (decision 4) */
            const size_t files = r.keep.park.disk().count();
            CHECK(files >= 1);
            for (int i = 0; i < 10 && r.slots[1].active; ++i) CHECK(r.pass() == 0);
        }
        /* a new start: the folder holds the conversations; the same prompt takes P2 back from the file */
        {
            Rig r;
            sv::ParkConfig pc;
            pc.dir = dir; pc.cap_default = int64_t(1) << 20; pc.ram_bytes = 0; pc.min_tokens = 4;
            pc.identity = []() { return std::string("ENGINE;"); };
            CHECK(r.keep.park.start(r.keep.family_park_port("toy;"), pc, nullptr, r.log) && r.keep.park.disk().count() >= 1);
            take(r.out);
            CHECK(r.cmd.handle("GEN 2 " + join(cat(p2, {9, 10, 11}))));
            const std::string t = take(r.out);
            CHECK(has_line(t, "RESUME 23") && r.toy.has("restore 0 23") && r.toy.bad_restore_tag == 0);
            r.run_all();
            /* another family identity: the files are not used */
        }
        {
            Rig r;
            sv::ParkConfig pc;
            pc.dir = dir; pc.cap_default = int64_t(1) << 20; pc.ram_bytes = 0; pc.min_tokens = 4;
            pc.identity = []() { return std::string("ENGINE;"); };
            r.keep.park.start(r.keep.family_park_port("other;"), pc, nullptr, r.log);
            CHECK(r.keep.park.disk().count() == 0);
        }
        std::filesystem::remove_all(dir);
        {   /* a folder and no cap: the disk layer stays off and the log says it */
            Rig r;
            sv::ParkConfig pc;
            pc.dir = "/tmp/keep_nocap_unused"; pc.ram_bytes = 0; pc.min_tokens = 4;
            CHECK(!r.keep.park.start(r.keep.family_park_port("toy;"), pc, nullptr, r.log));
            CHECK(take(r.log).find("no cap is set") != std::string::npos && !r.keep.park.on());
        }
    }

    /* ---- F. a swap in the middle of a prompt read: the read ends first, the lines wait, the state is cleared, the lines run after ---- */
    for (int with_image = 0; with_image < 2; ++with_image) {
        Rig r(2, 64, 8, 16, 2);
        std::vector<std::string> calls;
        bool dr_pending_seen = false;
        r.keep.swap.begin_drafter = [&](const std::string& line, bool already, std::string& err) {
            calls.push_back("begin " + line);
            if (already) { err = "busy: drafter swap already pending"; return false; }
            if (line == "SWAP_DRAFTER bad") { err = "bad_file: no"; return false; }
            return true;
        };
        r.keep.swap.run_drafter = [&](double drain_ms, std::string& text) {
            calls.push_back("run");
            CHECK(!r.keep.park.on() && r.keep.park.parked_count() == 0);
            dr_pending_seen = r.slots.count_active() == 0 && drain_ms >= 0.0;
            text = "drafter fid1";
            r.toy.spec_bytes = 16;   /* the new drafter has another state size */
            return true;
        };
        const auto p1 = ids(20);
        r.gen(p1);
        CHECK(r.toy.count("save") == 1);
        sv::ParkConfig pc;
        char dtmpl[] = "/tmp/keep_swap.XXXXXX";
        const std::string dir = mkdtemp(dtmpl);
        pc.dir = dir; pc.cap_default = int64_t(1) << 20; pc.ram_bytes = 1024; pc.min_tokens = 4; pc.identity = []() { return std::string("E;"); };
        CHECK(r.keep.park.start(r.keep.family_park_port("toy;"), pc, nullptr, r.log));
        CHECK(r.keep.park.park_current(0, r.slots[0].prompt_ckpt_prefix));
        r.keep.park.stop_pass(0, [](int) -> const std::vector<int32_t>* { return nullptr; });
        CHECK(r.keep.park.parked_count() == 1 && r.keep.park.disk().count() == 1);
        take(r.out);
        /* slot 0 is in the middle of the read of a 30-token prompt (with image rows when with_image) */
        CHECK(r.cmd.handle(std::string("GEN 2 ") + (with_image ? "image=a.png " : "") + join(ids(30, 3))));
        CHECK(r.pass() == 0 && r.slots[0].active && r.slots[0].reading());
        CHECK(r.cmd.handle("SWAP_DRAFTER bad"));
        CHECK(has_line(take(r.out), "SWAPERR bad_file: no") && !r.keep.swap_pending());
        CHECK(r.cmd.handle("SWAP_DRAFTER p sha"));
        CHECK(r.keep.swap_pending());
        CHECK(r.cmd.handle("SWAP_DRAFTER p2 sha2"));   /* the engine call says: already pending */
        CHECK(has_line(take(r.out), "SWAPERR busy: drafter swap already pending"));
        /* request lines wait: 2 are kept, the third gets "busy" (max_defer 2) */
        CHECK(r.cmd.handle("GEN 2 " + join(p1)));
        CHECK(r.cmd.handle("BCO 1 1,2,3"));
        CHECK(r.keep.deferred() == 2 && take(r.out).empty());
        CHECK(r.cmd.handle("BGEN 1 2 1,2,3"));
        CHECK(has_line(take(r.out), "ERR busy: drafter swap draining") && r.keep.deferred() == 2);
        CHECK(r.slots[0].active && calls.size() == 3);   /* the read goes on: nothing ran yet */
        r.run_all();                                     /* the slot reads to its end and the request ends (the drain) */
        CHECK(r.slots[0].generated == 2 && !dr_pending_seen);
        const int n_restore = r.toy.count("restore");
        const std::string before = take(r.out);
        /* the idle call runs the swap and replays the lines */
        const int n_reset_before = r.toy.count("reset");
        CHECK(r.keep.image_bytes() == 8 && r.keep.image_held_bytes() >= 8);
        const int act = r.keep.idle(r.cmd);
        CHECK(r.toy.count("reset") - n_reset_before == 4);   /* 2 slots at the swap, then the replayed GEN and BCO */
        CHECK(r.keep.image_bytes() == 16);                    /* the spec rows were read again */
        CHECK(r.keep.image_held_bytes() == 0);                /* the images of the old drafter were freed */
        CHECK(act == sv::kIdleContinue && dr_pending_seen && !r.keep.swap_pending() && r.keep.deferred() == 0);
        const std::string t = take(r.out);
        CHECK(has_line(t, "SWAPOK drafter fid1"));
        CHECK(r.keep.park.on() && r.keep.park.disk_on());
        CHECK(r.keep.park.parked_count() == 0 && r.keep.park.disk().count() == 0 && r.keep.park.disk().dropped() == 1);
        /* the replayed GEN started: no reuse of the old state, although its prompt is the old prompt (the cache is gone) */
        CHECK(!has_line(t, "RESUME") && r.slots[0].active && r.slots[0].reused_tokens == 0 && r.toy.count("restore") == n_restore);
        (void)before;
        r.run_all();
        CHECK(r.keep.idle(r.cmd) == sv::kIdleNone);
        CHECK(r.keep.park.park_current(0, r.slots[0].prompt_ckpt_prefix));
        CHECK(r.keep.park.parked_bytes() == 16);
        r.keep.park.stop_pass(0, [](int) -> const std::vector<int32_t>* { return nullptr; });
        CHECK(r.keep.park.disk().count() == 1);
        /* Another drafter with identical spec must also start cold. */
        CHECK(r.cmd.handle("SWAP_DRAFTER p sha") && r.keep.idle(r.cmd) == sv::kIdleContinue);
        CHECK(r.keep.park.disk_on() && r.keep.park.parked_bytes() == 0);
        CHECK(r.keep.park.disk().count() == 0 && r.keep.park.disk().dropped() == 1);
        std::filesystem::remove_all(dir);
    }

    /* ---- G. a model swap that waits, and QUIT in the middle ---- */
    /* HS-1 fix round (finding S1 of the review, amendment HOTSWAP-F2-AMEND-15dec.md): the swap does NOT run when QUIT came (the old loop loaded a model for a process that ends, and the
     * other path, QUIT after a running request, skipped the swap with no line). Now both give SWAPERR quitting; the lines that wait are dropped; the old model stays (nothing is forgotten).
     * SWAP-CORE.sh case QUIT runs the whole loop for the same contract. */
    {
        Rig r;
        bool rolled = false;
        r.keep.swap.begin_model = [&](const std::string&, bool already, std::string& err) { if (already) { err = "swap_already_pending"; return false; } return true; };
        r.keep.swap.run_model = [&](double, std::string& text) { rolled = true; text = "boom; rolled_back=1"; return false; };
        r.gen(ids(20));
        take(r.out);
        CHECK(r.cmd.handle("SWAP_MODEL a b"));
        CHECK(r.cmd.handle("GEN 2 1,2,3"));
        CHECK(r.keep.deferred() == 1);
        CHECK(r.cmd.handle("SWAP_MODEL c d"));
        CHECK(has_line(take(r.out), "SWAPERR swap_already_pending"));
        CHECK(!r.cmd.handle("QUIT") && r.cmd.quit_requested());
        const int act = r.keep.idle(r.cmd);
        CHECK(act == sv::kIdleBreak && !rolled);
        const std::string tq = take(r.out);
        CHECK(has_line(tq, "SWAPERR quitting") && !has_line(tq, "SWAPERR boom") && !has_line(tq, "DONE"));
        CHECK(r.keep.deferred() == 0 && !r.keep.swap_pending());   /* the held GEN is dropped with the swap */
        CHECK(r.slots.count_active() == 0 && !r.slots[0].cached_prefix.empty());   /* the swap did not run: the slot keeps its conversation */
        {   /* a model swap that works: the waiting line runs after it */
            Rig r3;
            r3.keep.swap.begin_model = [&](const std::string&, bool, std::string&) { return true; };
            r3.keep.swap.run_model = [&](double, std::string& text) { text = "model m1"; return true; };
            r3.gen(ids(20));
            take(r3.out);
            CHECK(r3.cmd.handle("SWAP_MODEL a b"));
            CHECK(r3.cmd.handle("GEN 2 " + join(cat(ids(20), {9, 10, 11}))));
            CHECK(r3.keep.deferred() == 1 && r3.keep.swap_pending());
            CHECK(r3.keep.idle(r3.cmd) == sv::kIdleContinue);
            const std::string t3 = take(r3.out);
            CHECK(has_line(t3, "SWAPOK model m1") && !has_line(t3, "RESUME") && r3.slots[0].active && r3.slots[0].reused_tokens == 0);
            r3.run_all();
        }
        /* a swap with no hook is an unknown command */
        Rig r2;
        take(r2.out);
        CHECK(r2.cmd.handle("SWAP_MODEL a b"));
        CHECK(has_line(take(r2.out), "ERR unknown command"));
    }

    /* ---- H. the whole loop: a swap line and a request line wait for a read that is under way ---- */
    {
        Rig r(2, 64, 8, 16, 4);
        r.keep.swap.begin_drafter = [&](const std::string&, bool, std::string&) { return true; };
        r.keep.swap.run_drafter = [&](double, std::string& text) { text = "drafter f"; return true; };
        /* The input is a FIFO: 3 lines at once, then (400 ms later, after the first request ended) a harmless line BYIELD, then the end of the input. The old loop
         * blocks in wait_next while no slot is active; a swap that waits runs when the next line comes (open item of the report). */
        char ftmpl[] = "/tmp/keep_fifo.XXXXXX";
        const std::string fdir = mkdtemp(ftmpl);
        const std::string fifo = fdir + "/in";
        CHECK(mkfifo(fifo.c_str(), 0600) == 0);
        const int wfd = open(fifo.c_str(), O_RDWR);
        CHECK(wfd >= 0);
        const std::string first = "GEN 2 image=a.png " + join(ids(30, 3)) + "\nSWAP_DRAFTER p s\nGEN 2 " + join(ids(12)) + "\n";
        CHECK(write(wfd, first.data(), first.size()) == static_cast<ssize_t>(first.size()));
        std::ifstream* ss = new std::ifstream(fifo);   /* never freed: the reader thread can run after the test */
        sv::Intake& in = sv::Intake::create(*ss);
        for (int i = 0; i < 2000 && in.depth() < 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(in.depth() == 3);
        std::thread waker([wfd]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
            const char w[] = "BYIELD 1\n";
            if (write(wfd, w, sizeof(w) - 1) < 0) return;
            close(wfd);
        });
        sv::Serve loop(r.slots, r.cmd, r.step, in);
        loop.hooks.idle = [&]() { return r.keep.idle(r.cmd); };
        loop.hooks.at_end = [&](sv::Slots& s) { r.keep.at_end(s); };
        loop.hooks.plan = [&](sv::Slots& s, int& n, int& sole) { r.keep.first_step(s, n, sole); };
        CHECK(loop.run() == 0);
        waker.join();
        std::filesystem::remove_all(fdir);
        const std::string t = take(r.out);
        std::istringstream is(t); std::string l; int n_done = 0, i_swap = -1, i_done1 = -1, i_done2 = -1, idx = 0;
        while (std::getline(is, l)) {
            if (l.rfind("SWAPOK", 0) == 0) i_swap = idx;
            if (l.rfind("DONE ", 0) == 0) { ++n_done; if (n_done == 1) i_done1 = idx; else i_done2 = idx; }
            ++idx;
        }
        CHECK(n_done == 2 && i_done1 >= 0 && i_swap > i_done1 && i_done2 > i_swap);   /* the first request ends, then the swap, then the waiting request */
        if (g_fail) std::printf("--- lines of the loop run ---\n%s---\n", t.c_str());
        CHECK(r.slots.count_active() == 0);
    }

    /* ---- I. the shared start through the real SessionMem and MemImages: rungs at the chunk limits, the next prompt takes the longest ---- */
    {
        Rig r(2, 64, 8, 16);
        strata::one::SessionMem mem;
        strata::one::SessionMem::Cfg mc;
        mc.align = 4; for (int f = 0; f < 4; ++f) mc.pos_b[f] = 16;
        mc.max_slots = 2; mc.room_b = int64_t(1) << 20; mc.fmt = 0; mc.dev_fmt = -1; mc.min_ctx = 0;
        mc.prefix_on = true; mc.pfx_floor = 0; mc.pfx_tail = 2; mc.pfx_keep_max = 8; mc.pfx_budget_b = int64_t(1) << 20; mc.engine = "toy";
        strata::one::MemImages imgs;
        imgs.bind(&mc, &r.fam, r.keep.image_bytes());
        std::string w;
        CHECK(mem.init(mc, &w));
        CHECK(mem.open_slot(0, 64, &w) && mem.open_slot(1, 64, &w));
        sv::KeepConfig kc = r.keep.cfg;
        kc.pfx_step = 8; kc.pfx_rungs = 4; kc.pfx_tail = 2;
        CHECK(r.keep.init(kc, &w));
        r.keep.bind_mem(mem, 64);
        r.step.hooks.read_fed = [&](sv::Req& rq, int fed, int n) {   /* the family's step does this: the table has the rows that were read */
            std::string ww;
            mem.ensure(rq.slot, rq.prefill_pos, &ww);
            mem.set_len(rq.slot, rq.prefill_pos, &ww);
            r.keep.read_fed(rq, fed, n);
        };
        const auto p1 = ids(30);
        r.gen(p1);
        CHECK(mem.kept_count() == 3);               /* rungs at 8, 16 and 24; 29 is no multiple of the step */
        CHECK(r.toy.has("save 0 8") && r.toy.has("save 0 16") && r.toy.has("save 0 24") && r.toy.has("save 0 29"));
        /* a prompt that shares 26 tokens: no cache match, no checkpoint match: the read starts at the longest kept start (24) */
        const auto p2 = cat(std::vector<int32_t>(p1.begin(), p1.begin() + 26), {14, 14, 14, 14});
        CHECK(r.cmd.handle("GEN 2 " + join(p2)));
        CHECK(r.slots[0].reused_tokens == 0 && r.slots[0].pfx_pending && r.slots[0].prefill_pos == 0);
        const size_t nb = r.toy.batches.size();
        CHECK(r.pass() == 0);                         /* first_step runs before the pass */
        CHECK(r.slots[0].pfx_tokens == 24 && r.toy.has("restore 0 24") && r.toy.bad_restore_tag == 0);
        CHECK(r.toy.batches.size() == nb + 1 && r.toy.batches.back()[0][1] == 24);   /* the first row of the read is position 24 */
        CHECK(r.slots[0].cached_prefix.size() >= 24);
        r.run_all();
        /* an image request neither keeps nor takes a start (a picture is a pad token: equal tokens, other state) */
        const size_t kept = mem.kept_count();
        CHECK(r.cmd.handle("GEN 2 image=a.png " + join(ids(30, 5))));
        CHECK(!r.slots[0].pfx_pending);
        r.run_all();
        CHECK(mem.kept_count() == kept && r.slots[0].pfx_tokens == 0);
        /* two slots read together: no rung (the old rule: this slot alone runs) */
        CHECK(r.cmd.handle("BGEN 0 2 " + join(ids(30, 7))));
        CHECK(r.cmd.handle("BGEN 1 2 " + join(ids(30, 9))));
        r.run_all();
        CHECK(mem.kept_count() == kept);
        /* a swap makes the table again: no kept start stays */
        std::string ww;
        r.keep.swap.begin_drafter = [&](const std::string&, bool, std::string&) { return true; };
        r.keep.swap.run_drafter = [&](double, std::string& text) { text = "d"; return true; };
        CHECK(r.cmd.handle("SWAP_DRAFTER x y"));
        CHECK(r.keep.idle(r.cmd) == sv::kIdleContinue);
        CHECK(mem.kept_count() == 0 && mem.is_open(0) && mem.is_open(1));
    }

    /* ---- J. the restore point of the request (tail=<pos>) and the optional family call save_inside (ESC-DS-RESTORE): no prompt-end row, one read of the whole prompt ---- */
    {   /* J3: no save_inside member (NULL): the read stops at the point and save gets it */
        Rig r(1, 64, 32, 0);
        CHECK(r.fam.save_inside == nullptr);
        r.gen(ids(12), 2, "tail=5 ");
        CHECK(r.toy.has("save 0 5") && r.toy.count("save") == 1 && r.toy.batches[0].size() == 5);
        CHECK(r.slots[0].prompt_ckpt_prefix.size() == 5);
    }
    {   /* J4: the family accepts: no cut, no save call, and the next request restores at the point */
        Rig r(1, 64, 32, 0);
        r.fam.save_inside = toy_save_inside;
        const auto p1 = ids(12);
        r.gen(p1, 2, "tail=5 ");
        CHECK(r.toy.has("inside 0 0 12 5") && r.toy.count("inside") == 1 && r.toy.count("save") == 0 && r.toy.batches[0].size() == 12);
        CHECK(r.slots[0].prompt_ckpt_prefix.size() == 5 && !r.slots[0].ckpt_pending);
        take(r.out);
        CHECK(r.cmd.handle("GEN 2 " + join(cat(std::vector<int32_t>(p1.begin(), p1.begin() + 5), {9, 9, 9}))));
        CHECK(has_line(take(r.out), "RESUME 5") && r.toy.has("restore 0 5") && r.toy.bad_restore_tag == 0);
        r.run_all();
    }
    {   /* J5: the family declines: the stop path, as with no member */
        Rig r(1, 64, 32, 0);
        r.fam.save_inside = toy_save_inside;
        r.toy.inside_rc = -1;
        r.gen(ids(12), 2, "tail=5 ");
        CHECK(r.toy.has("inside 0 0 12 5") && r.toy.has("save 0 5") && r.toy.count("save") == 1 && r.toy.batches[0].size() == 5);
        CHECK(r.slots[0].prompt_ckpt_prefix.size() == 5);
    }
    {   /* J6: a read that starts after the point (a shared start can move it there) keeps nothing: no call and no prefix */
        Rig r(1, 64, 32, 0);
        r.fam.save_inside = toy_save_inside;
        CHECK(r.cmd.handle("GEN 2 tail=5 " + join(ids(12))));
        r.slots[0].prefill_pos = 8;
        r.slots[0].cur_pos = 8;
        r.run_all();
        CHECK(r.toy.count("inside") == 0 && r.toy.count("save") == 0 && r.slots[0].prompt_ckpt_prefix.empty());
    }

    /* ---- K. KV-SHARE: Keep::limit_take stops prefill at the kept rung even when read_chunk does not divide pfx_step (X.8.3 item 3), plus K1 parity & K4 CoW mutant ---- */
    {
        auto run_k = [&](bool cow_noop_mutant) {
            Rig r(2, 64, 6, 0);   /* read_chunk = 6 does NOT divide pfx_step = 4 */
            strata::one::SessionMem mem;
            strata::one::SessionMem::Cfg mc;
            mc.align = 4; for (int f = 0; f < 4; ++f) mc.pos_b[f] = 16;
            mc.max_slots = 2; mc.room_b = int64_t(1) << 20; mc.fmt = 0; mc.dev_fmt = -1; mc.min_ctx = 0;
            mc.prefix_on = true; mc.pfx_floor = 0; mc.pfx_tail = 1; mc.pfx_keep_max = 8; mc.pfx_budget_b = int64_t(1) << 20; mc.engine = "toy";
            strata::one::MemImages imgs;
            imgs.bind(&mc, &r.fam, r.keep.image_bytes());
            std::string w;
            CHECK(mem.init(mc, &w) && mem.open_slot(0, 64, &w) && mem.open_slot(1, 64, &w));
            sv::KeepConfig kc = r.keep.cfg;
            kc.pfx_step = 4; kc.pfx_rungs = 4; kc.pfx_tail = 1;
            CHECK(r.keep.init(kc, &w));
            r.keep.bind_mem(mem, 64);
            std::vector<std::array<int32_t, 64> > kv_blocks(128);
            int copy_cnt = 0;
            r.step.mem = &mem;
            r.step.copy_block = [&](int src, int dst) {
                ++copy_cnt;
                if (!cow_noop_mutant) kv_blocks[static_cast<size_t>(dst)] = kv_blocks[static_cast<size_t>(src)];
                return true;
            };
            r.step.hooks.read_take = [&](sv::Req& rq, int take_n) {
                return r.keep.limit_take(rq, take_n, r.slots.count_active());
            };
            r.step.hooks.read_fed = [&](sv::Req& rq, int fed, int n) {
                const auto& blks = mem.blocks(rq.slot);
                for (int k = 0; k < fed; ++k) {
                    const int p = rq.prefill_pos - fed + k;
                    const int bid = blks[static_cast<size_t>(p / mc.align)];
                    kv_blocks[static_cast<size_t>(bid)][static_cast<size_t>(p % mc.align)] = rq.prompt_ids[static_cast<size_t>(p)];
                }
                r.keep.read_fed(rq, fed, n);
            };
            const auto p_x = cat(ids(10), {7});
            const auto p_y = cat(std::vector<int32_t>(p_x.begin(), p_x.begin() + 6), {9, 10, 11});
            /* Verify read stopped at rung 4 and 8 even with read_chunk=6 */
            r.gen(p_x, 2, "tail=6 ");
            CHECK(mem.kept_count() == 2 && r.toy.has("save 0 4") && r.toy.has("save 0 8"));
            /* Y on slot 0 restores ckpt at 6 inside shared block 1 (4..7) -> triggers copy_block (run before slot 1 so slot 1 does not teach an 8-tok shared start for Y that beats ckpt 6 under H1) */
            CHECK(r.cmd.handle("BGEN 0 2 slot_read=1 " + join(p_y)));
            r.run_all();
            take(r.out);
            /* Check block 1 of slot 0 matches Y tokens [4,5,6,7] iff copy worked */
            const auto& b0 = mem.blocks(0);
            const bool blk_intact = kv_blocks[static_cast<size_t>(b0[1])][0] == p_y[4] && kv_blocks[static_cast<size_t>(b0[1])][1] == p_y[5];
            /* Cold reference for Y on slot 1 */
            CHECK(r.cmd.handle("BGEN 1 2 slot_read=1 " + join(p_y)));
            r.run_all();
            std::string cold_y = take(r.out);
            return std::make_pair(copy_cnt > 0 && mem.cow_copies() > 0 && !cold_y.empty(), blk_intact);
        };
        const auto real_r = run_k(false);
        const auto mut_r = run_k(true);
        CHECK(real_r.first && real_r.second);    /* real copy preserves prior block prefix bytes */
        CHECK(mut_r.first && !mut_r.second);     /* no-op mutant loses copied prefix bytes (K4) */
    }

    /* ---- L. paged-KV ParkPort (FIX-17): RAM + disk round-trip, partial tail block, rollback, and corrupted-identity / bad-payload rejection ---- */
    {
        namespace fs = std::filesystem;
        const std::string pdir = std::string(std::getenv("T") ? std::getenv("T") : "/tmp") + "/paged_park_disk";
        std::error_code ec;
        fs::remove_all(pdir, ec);
        fs::create_directories(pdir, ec);

        auto setup_mem = [&](Rig& r, strata::one::SessionMem& mem, std::vector<std::array<uint8_t, 64> >& dev_kv, int& d2h_cnt, int& h2d_cnt, bool& fail_h2d) {
            strata::one::SessionMem::Cfg mc;
            mc.align = 4;
            for (int f = 0; f < 4; ++f) mc.pos_b[f] = 16;   /* 16 bytes/pos * 4 = 64 bytes/block */
            mc.max_slots = 2;
            mc.room_b = int64_t(1) << 20;
            mc.fmt = 0;
            mc.dev_fmt = -1;
            mc.min_ctx = 0;
            mc.prefix_on = false;
            mc.engine = "toy";
            std::string w;
            CHECK(mem.init(mc, &w) && mem.open_slot(0, 64, &w) && mem.open_slot(1, 64, &w));
            sv::KeepConfig kc = r.keep.cfg;
            kc.ckpt_min_prompt = 4;
            CHECK(r.keep.init(kc, &w));
            r.keep.bind_mem(mem, 64);
            r.step.mem = &mem;
            const int align = mc.align;
            r.step.hooks.read_fed = [&r, &mem, &dev_kv, align](sv::Req& rq, int fed, int n) {
                std::string ww;
                CHECK(mem.ensure(rq.slot, rq.prefill_pos, &ww));
                CHECK(mem.set_len(rq.slot, rq.prefill_pos, &ww));
                const auto& blks = mem.blocks(rq.slot);
                for (int k = 0; k < fed; ++k) {
                    const int p = rq.prefill_pos - fed + k;
                    const int bid = blks[static_cast<size_t>(p / align)];
                    const size_t off = static_cast<size_t>((p % align) * 16);
                    const uint32_t tag = static_cast<uint32_t>(rq.prompt_ids[static_cast<size_t>(p)] * 131 + p);
                    std::memset(dev_kv[static_cast<size_t>(bid)].data() + off, static_cast<int>(tag & 0xFF), 16);
                    std::memcpy(dev_kv[static_cast<size_t>(bid)].data() + off, &tag, sizeof(tag));
                }
                r.keep.read_fed(rq, fed, n);
            };
            auto d2h = [&dev_kv, &d2h_cnt](int bid, void* dst, size_t bytes) -> bool {
                if (bid < 0 || static_cast<size_t>(bid) >= dev_kv.size() || bytes != 64) return false;
                ++d2h_cnt;
                std::memcpy(dst, dev_kv[static_cast<size_t>(bid)].data(), bytes);
                return true;
            };
            auto h2d = [&dev_kv, &h2d_cnt, &fail_h2d](int bid, const void* src, size_t bytes) -> bool {
                if (fail_h2d || bid < 0 || static_cast<size_t>(bid) >= dev_kv.size() || bytes != 64) return false;
                ++h2d_cnt;
                std::memcpy(dev_kv[static_cast<size_t>(bid)].data(), src, bytes);
                return true;
            };
            return std::make_pair(d2h, h2d);
        };

        /* 1. RAM park -> overwrite slot -> unpark restore with partial tail block (prompt len 10 -> ckpt pos 9 -> 3 blocks of align 4) */
        {
            Rig r(2, 64, 4, 4);
            strata::one::SessionMem mem;
            std::vector<std::array<uint8_t, 64> > dev_kv(128);
            for (auto& b : dev_kv) b.fill(0xCC);
            int d2h_cnt = 0, h2d_cnt = 0;
            bool fail_h2d = false;
            auto xfer = setup_mem(r, mem, dev_kv, d2h_cnt, h2d_cnt, fail_h2d);

            int sync_cnt = 0;   /* unit Q4HOT: the card sync is ONE call for each burst of block copies, not one for each block */
            sv::ParkPort port = r.keep.paged_park_port("PAGED-MODEL-A;", mem, 64, xfer.first, xfer.second, [&sync_cnt]() { ++sync_cnt; return true; });
            CHECK(port.can_park && port.can_park());
            sv::ParkConfig pcfg;
            pcfg.ram_bytes = 64 << 10;
            pcfg.min_tokens = 4;
            pcfg.identity = []() { return std::string("qwen4;test;"); };
            (void) r.keep.park.start(port, pcfg, nullptr, r.log);
            CHECK(r.keep.park.on());

            const auto pA = ids(10, 0);   /* ckpt_pos = 9 -> ceil(9/4) = 3 blocks */
            const auto pB = ids(10, 5);
            r.gen(pA, 2);
            const std::string out_cold = take(r.out);
            CHECK(r.slots[0].prompt_ckpt_prefix.size() == 9);
            const auto blks_A = mem.blocks(0);
            CHECK(blks_A.size() >= 3);
            std::vector<std::array<uint8_t, 64> > snap_A(3);
            for (size_t i = 0; i < 3; ++i) snap_A[i] = dev_kv[static_cast<size_t>(blks_A[i])];

            /* Evict pA from slot 0 by running pB */
            r.gen(pB, 2);
            take(r.out);
            CHECK(d2h_cnt >= 3 && r.keep.park.parked_count() == 1);
            CHECK(sync_cnt == 1);   /* one park of at least 3 blocks: ONE sync */

            /* Return to pA: must park pB, unpark pA, copy 3 blocks back H2D, restore state at pos 9, reuse == 9 */
            const int h2d_before = h2d_cnt;
            r.gen(pA, 2);
            const std::string out_unpark = take(r.out);
            CHECK(r.slots[0].reused_tokens == 9);
            CHECK(h2d_cnt - h2d_before == 3);
            CHECK(sync_cnt == 3);   /* the park of pB (one sync) and the unpark of pA (3 blocks, one sync) */
            CHECK(r.toy.has("restore 0 9") && r.toy.bad_restore_tag == 0);
            const auto& blks_restored = mem.blocks(0);
            CHECK(blks_restored.size() >= 3);
            for (size_t i = 0; i < 3; ++i) {
                CHECK(std::memcmp(dev_kv[static_cast<size_t>(blks_restored[i])].data(), snap_A[i].data(), 64) == 0);
            }
            CHECK(!out_cold.empty() && !out_unpark.empty());
            auto tok_only = [](const std::string& s) {
                std::istringstream is(s);
                std::string l, r;
                while (std::getline(is, l)) if (l.rfind("T ", 0) == 0 || l.rfind("BT ", 0) == 0) r += l + "\n";
                return r;
            };
            const std::string tok_cold = tok_only(out_cold);
            CHECK(!tok_cold.empty() && tok_only(out_unpark) == tok_cold);

            /* Corruption / layout-mismatch rejection directly via ParkPort */
            std::unique_ptr<sv::ParkedState> ps = port.park(0, 9);
            CHECK(ps != nullptr);
            std::vector<uint8_t> raw;
            CHECK(ps->serialize(raw) && !raw.empty());
            CHECK(port.from_bytes(raw.data(), raw.size()) != nullptr);
            /* Corrupt payload byte */
            std::vector<uint8_t> bad_pay = raw;
            bad_pay[bad_pay.size() - 1] ^= 0x5Au;
            CHECK(port.from_bytes(bad_pay.data(), bad_pay.size()) == nullptr);
            /* Corrupt header magic */
            std::vector<uint8_t> bad_mag = raw;
            bad_mag[0] = 'X';
            CHECK(port.from_bytes(bad_mag.data(), bad_mag.size()) == nullptr);
            /* Truncated payload */
            CHECK(port.from_bytes(raw.data(), raw.size() - 1) == nullptr);

            /* Wrong align / different port layout rejects serialized bytes */
            strata::one::SessionMem mem_other;
            strata::one::SessionMem::Cfg mc2;
            mc2.align = 8; for (int f = 0; f < 4; ++f) mc2.pos_b[f] = 16;
            mc2.max_slots = 2; mc2.room_b = int64_t(1) << 20; mc2.fmt = 0; mc2.dev_fmt = -1; mc2.min_ctx = 0; mc2.engine = "toy";
            std::string w2;
            CHECK(mem_other.init(mc2, &w2) && mem_other.open_slot(0, 64, &w2));
            sv::ParkPort port_other = r.keep.paged_park_port("PAGED-MODEL-A;", mem_other, 64, xfer.first, xfer.second);
            CHECK(port_other.from_bytes(raw.data(), raw.size()) == nullptr);
            CHECK(port_other.layout_identity() != port.layout_identity());

            /* H2D failure mid-unpark rolls back cleanly to cold state */
            fail_h2d = true;
            CHECK(!port.unpark(0, 9, *ps));
            CHECK(mem.len(0) == 0);
            fail_h2d = false;
        }

        /* 2. Disk park + RAM eviction -> disk restore + wrong-identity disk rejection */
        {
            const auto pA = ids(10, 1);
            const auto pB = ids(10, 6);
            std::vector<std::array<uint8_t, 64> > snap_A(3);
            {
                Rig r(2, 64, 4, 4);
                strata::one::SessionMem mem;
                std::vector<std::array<uint8_t, 64> > dev_kv(128);
                int d2h_cnt = 0, h2d_cnt = 0;
                bool fail_h2d = false;
                auto xfer = setup_mem(r, mem, dev_kv, d2h_cnt, h2d_cnt, fail_h2d);
                sv::ParkPort port = r.keep.paged_park_port("DISK-ID-1;", mem, 64, xfer.first, xfer.second);
                sv::ParkConfig pcfg;
                pcfg.dir = pdir;
                pcfg.cap_bytes = 1 << 20;
                pcfg.ram_bytes = 1;   /* 1 byte RAM budget forces immediate eviction from RAM to disk */
                pcfg.min_tokens = 4;
                pcfg.identity = []() { return std::string("qwen4;disk;"); };
                CHECK(r.keep.park.start(port, pcfg, nullptr, r.log));
                CHECK(r.keep.park.disk_on());

                r.gen(pA, 2);
                take(r.out);
                for (size_t i = 0; i < 3; ++i) snap_A[i] = dev_kv[static_cast<size_t>(mem.blocks(0)[i])];
                r.gen(pB, 2);
                take(r.out);
                CHECK(r.keep.park.parked_count() == 0);   /* evicted from RAM; resident only on disk */

                r.gen(pA, 2);
                take(r.out);
                CHECK(r.slots[0].reused_tokens == 9);
                for (size_t i = 0; i < 3; ++i) {
                    CHECK(std::memcmp(dev_kv[static_cast<size_t>(mem.blocks(0)[i])].data(), snap_A[i].data(), 64) == 0);
                }
            }
            /* Re-open same disk folder with WRONG model/layout identity: must reject and read cold (reused == 0) */
            {
                Rig r(2, 64, 4, 4);
                strata::one::SessionMem mem;
                std::vector<std::array<uint8_t, 64> > dev_kv(128);
                int d2h_cnt = 0, h2d_cnt = 0;
                bool fail_h2d = false;
                auto xfer = setup_mem(r, mem, dev_kv, d2h_cnt, h2d_cnt, fail_h2d);
                sv::ParkPort port_bad = r.keep.paged_park_port("DISK-ID-2;", mem, 64, xfer.first, xfer.second);
                sv::ParkConfig pcfg;
                pcfg.dir = pdir;
                pcfg.cap_bytes = 1 << 20;
                pcfg.ram_bytes = 64 << 10;
                pcfg.min_tokens = 4;
                pcfg.identity = []() { return std::string("qwen4;disk;"); };
                CHECK(r.keep.park.start(port_bad, pcfg, nullptr, r.log));
                r.gen(pA, 2);
                take(r.out);
                CHECK(r.slots[0].reused_tokens == 0);
            }
        }
        fs::remove_all(pdir, ec);
    }

    /* ---- M. Qwen4 KVSHARE R18K regression (sweep 3 fault 2):
       (1) K0/P6 (reused=86) -> K2_slot0(X600) must keep rungs 256/512 so K2_slot1 reuses 512 (paged_share_ ignores != pfx_tokens);
       (2) BCO 0 -> K4_seed(tail=300) -> K4_Y(Y600) must save tail=300 with real Q4 pair keep rows, restore reused=300 and trigger CoW copy on shared block 1 ---- */
    {
        int ckpt_min = 16, ckpt_slots = 4, pfx_step = 256, pfx_rungs = 16, pfx_tail = 2, pfx_keep_max = 4, pfx_pin_min = 256;
        if (const char* qp = std::getenv("KEEP_Q4_PAIR")) {
            std::ifstream qf(qp);
            CHECK(qf.is_open());
            std::string kl;
            while (std::getline(qf, kl)) {
                if (kl.empty() || kl[0] == '#') continue;
                std::istringstream ks(kl);
                std::string k; int v = 0;
                if (!(ks >> k >> v)) continue;
                if (k == "pair.keep.ckpt_min_prompt") ckpt_min = v;
                else if (k == "pair.keep.ckpt_slots") ckpt_slots = v;
                else if (k == "pair.keep.pfx_step") pfx_step = v;
                else if (k == "pair.keep.pfx_rungs") pfx_rungs = v;
                else if (k == "pair.keep.pfx_tail") pfx_tail = v;
                else if (k == "pair.keep.pfx_keep_max") pfx_keep_max = v;
                else if (k == "pair.keep.pfx_pin_min") pfx_pin_min = v;
            }
        }
        Rig r(4, 1024, 128, ckpt_min, 2);
        strata::one::SessionMem mem;
        strata::one::SessionMem::Cfg mc;
        mc.align = 256; for (int f = 0; f < 4; ++f) mc.pos_b[f] = 16;
        mc.max_slots = 4; mc.room_b = int64_t(16) << 20; mc.fmt = 0; mc.dev_fmt = -1; mc.min_ctx = 0;
        mc.prefix_on = true; mc.pfx_floor = 0; mc.pfx_tail = pfx_tail; mc.pfx_keep_max = pfx_keep_max; mc.pfx_budget_b = int64_t(48) << 20; mc.engine = "toy";
        std::string w;
        CHECK(mem.init(mc, &w) && mem.open_slot(0, 1024, &w) && mem.open_slot(1, 1024, &w) && mem.open_slot(2, 1024, &w));
        sv::KeepConfig kc = r.keep.cfg;
        kc.ckpt_min_prompt = ckpt_min; kc.ckpt_slots = ckpt_slots;
        kc.pfx_step = pfx_step; kc.pfx_rungs = pfx_rungs; kc.pfx_tail = pfx_tail; kc.pfx_keep_max = pfx_keep_max; kc.pfx_pin_min = pfx_pin_min;
        CHECK(r.keep.init(kc, &w));
        r.keep.bind_mem(mem, 1024);
        std::vector<std::array<int32_t, 256> > kv_blocks(128);
        int copy_cnt = 0;
        r.step.mem = &mem;
        r.step.copy_block = [&](int src, int dst) {
            ++copy_cnt;
            kv_blocks[static_cast<size_t>(dst)] = kv_blocks[static_cast<size_t>(src)];
            return true;
        };
        r.step.hooks.read_take = [&](sv::Req& rq, int take_n) {
            return r.keep.limit_take(rq, take_n, r.slots.count_active());
        };
        r.step.hooks.read_fed = [&](sv::Req& rq, int fed, int n) {
            const auto& blks = mem.blocks(rq.slot);
            for (int k = 0; k < fed; ++k) {
                const int p = rq.prefill_pos - fed + k;
                const int bid = blks[static_cast<size_t>(p / mc.align)];
                kv_blocks[static_cast<size_t>(bid)][static_cast<size_t>(p % mc.align)] = rq.prompt_ids[static_cast<size_t>(p)];
            }
            r.keep.read_fed(rq, fed, n);
        };
        /* Deterministic prompts over ids 1..14 matching K0/P6 -> K2 and K4 geometries */
        std::vector<int32_t> x600(600);
        for (int i = 0; i < 600; ++i) x600[static_cast<size_t>(i)] = static_cast<int32_t>((i * 5 + 1) % 14 + 1);
        std::vector<int32_t> p6(x600.begin(), x600.begin() + 86);
        p6.push_back(x600[86] == 14 ? 1 : 14);
        /* M1: P6(87) saves ckpt at 86; K2_slot0 gets reused=86 and MUST keep 256/512 so K2_slot1 gets reused=512 */
        r.gen(p6, 2);
        take(r.out);
        CHECK(r.toy.has("save 0 86") && r.slots[0].prompt_ckpt_prefix.size() >= 86);
        CHECK(r.cmd.handle("BGEN 0 2 " + join(x600)));
        r.run_all();
        take(r.out);
        const int k2_s0_reused = r.slots[0].reused_tokens;
        const size_t k2_s0_kept = mem.kept_count();
        std::printf("M1 K2_slot0 reused=%d kept=%zu\n", k2_s0_reused, k2_s0_kept);
        CHECK(k2_s0_reused == 86 && k2_s0_kept >= 2);
        CHECK(r.cmd.handle("BGEN 1 2 " + join(x600)));
        r.run_all();
        take(r.out);
        const int k2_s1_reused = r.slots[1].reused_tokens;
        std::printf("M1 K2_slot1 reused=%d\n", k2_s1_reused);
        CHECK(k2_s1_reused == 512);
        /* M2: BCO 0 -> K4_seed(tail=300) -> K4_Y must keep tail=300 with Q4 ckpt_slots and trigger CoW on block 1 */
        CHECK(r.cmd.handle("BCO 0 0"));
        take(r.out);
        std::vector<int32_t> k4_seed = x600;
        for (int i = 300; i < 600; ++i) k4_seed[static_cast<size_t>(i)] = static_cast<int32_t>((x600[static_cast<size_t>(i)] % 14) + 1);
        std::vector<int32_t> y600 = x600;
        for (int i = 300; i < 600; ++i) y600[static_cast<size_t>(i)] = static_cast<int32_t>(((x600[static_cast<size_t>(i)] + 6) % 14) + 1);
        CHECK(r.cmd.handle("BGEN 0 2 tail=300 " + join(k4_seed)));
        r.run_all();
        take(r.out);
        const int k4_seed_reused = r.slots[0].reused_tokens;
        const bool k4_seed_saved_300 = r.toy.has("save 0 300");
        std::printf("M2 K4_seed reused=%d saved_300=%d\n", k4_seed_reused, k4_seed_saved_300 ? 1 : 0);
        CHECK(k4_seed_reused == 256 && k4_seed_saved_300);
        CHECK(r.cmd.handle("BGEN 0 2 " + join(y600)));
        r.run_all();
        take(r.out);
        const int k4_y_reused = r.slots[0].reused_tokens;
        const int64_t k4_y_cow = mem.cow_copies();
        std::string awhy;
        const bool k4_audit = mem.audit(&awhy);
        std::printf("M2 K4_Y reused=%d cow_copies=%lld copy_cnt=%d audit=%d\n",
                    k4_y_reused, static_cast<long long>(k4_y_cow), copy_cnt, k4_audit ? 1 : 0);
        CHECK(k4_y_reused == 300 && k4_y_cow > 0 && copy_cnt > 0 && k4_audit);
        const auto& b0 = mem.blocks(0);
        CHECK(b0.size() >= 2 && kv_blocks[static_cast<size_t>(b0[1])][0] == y600[256] && kv_blocks[static_cast<size_t>(b0[1])][43] == y600[299] &&
              kv_blocks[static_cast<size_t>(b0[1])][44] == y600[300]);
        CHECK(r.cmd.handle("BGEN 2 2 " + join(x600)));
        r.run_all();
        take(r.out);
        CHECK(r.slots[2].reused_tokens == 512);
        const auto& b2 = mem.blocks(2);
        CHECK(b2.size() >= 2 && kv_blocks[static_cast<size_t>(b2[1])][44] == x600[300]);
    }

    /* ---- N. Host-image ParkPort shared-start stops further rung saves (ESC-g2id3-speed-reserve-0812 Fix A); paged share stays unchanged ---- */
    {
        /* N1: Fresh host-image request saves rungs; shared-start request makes 0 rung saves and limit_take does not split chunks */
        struct RungBytes : sv::ParkedState {
            size_t bytes() const override { return 64; }
            bool serialize(std::vector<uint8_t>&) const override { return false; }
        };
        Rig r(2, 2048, 400, 99999, 2);
        sv::KeepConfig kc = r.keep.cfg;
        kc.pfx_step = 512; kc.pfx_rungs = 16; kc.pfx_tail = 2; kc.pfx_floor = 0; kc.pfx_keep_max = 16; kc.pfx_budget_b = 64ull << 20;
        std::string w;
        CHECK(r.keep.init(kc, &w));
        sv::ParkPort pp;
        pp.can_park = []() { return true; };
        pp.layout_identity = []() { return std::string("toy;"); };
        pp.park = [](int, int) { return std::unique_ptr<sv::ParkedState>(new RungBytes()); };
        pp.unpark = [](int, int, sv::ParkedState&) { return true; };
        sv::ParkConfig pcfg;
        pcfg.min_tokens = 16;
        (void) r.keep.park.start(pp, pcfg, nullptr, r.log);
        CHECK(r.keep.park.port_ready());
        r.keep.bind_park_share(kc.pfx_keep_max, kc.pfx_budget_b);

        std::vector<int64_t> saved_rungs;
        auto orig_keep = r.keep.share.keep;
        r.keep.share.keep = [&](int slot, const int32_t* tok, int64_t n) -> int64_t {
            saved_rungs.push_back(n);
            return orig_keep(slot, tok, n);
        };
        // KEEP sees the remaining prompt. Count only cuts within this single reader's chunk.
        int take_splits = 0;
        r.step.hooks.read_take = [&](sv::Req& rq, int remaining) -> int {
            const int ret = r.keep.limit_take(rq, remaining, r.slots.count_active());
            if (ret < std::min(remaining, r.step.cfg.chunk)) ++take_splits;
            return ret;
        };

        std::vector<int32_t> p1(1100);
        for (int i = 0; i < 1100; ++i) p1[static_cast<size_t>(i)] = (i % 14) + 1;
        r.gen(p1, 2);
        take(r.out);
        std::printf("N1_fresh saved_rungs=%zu take_splits=%d\n", saved_rungs.size(), take_splits);
        CHECK(saved_rungs.size() == 2 && saved_rungs[0] == 512 && saved_rungs[1] == 1024 && take_splits == 2);

        /* Clear slot 0 with a short unrelated prompt, then send p2 sharing [0..550): adopts rung 512, must save 0 rungs and make 0 limit_take splits */
        r.gen(ids(32, 9), 1);
        take(r.out);
        saved_rungs.clear();
        take_splits = 0;
        std::vector<int32_t> p2 = p1;
        p2.resize(1600);
        for (int i = 550; i < 1600; ++i) p2[static_cast<size_t>(i)] = ((p1[static_cast<size_t>(i % 1100)] + 4) % 14) + 1;
        CHECK(r.cmd.handle("GEN 2 " + join(p2)));
        r.run_all();
        take(r.out);
        const int r2_reused = r.slots[0].reused_tokens;
        const int r2_pfx = r.slots[0].pfx_tokens;
        std::printf("N1_adopt reused=%d pfx=%d saved_rungs=%zu take_splits=%d\n", r2_reused, r2_pfx, saved_rungs.size(), take_splits);
        CHECK(r2_reused == 512 && r2_pfx == 512 && saved_rungs.empty() && take_splits == 0);

        /* N2: Paged share (paged_share_ == true) still splits and keeps rungs after shared-start adopt */
        Rig rp(2, 2048, 200, 99999, 2);
        strata::one::SessionMem pmem;
        strata::one::SessionMem::Cfg pmc;
        pmc.align = 256; for (int f = 0; f < 4; ++f) pmc.pos_b[f] = 16;
        pmc.max_slots = 2; pmc.room_b = int64_t(16) << 20; pmc.fmt = 0; pmc.dev_fmt = -1; pmc.min_ctx = 0;
        pmc.prefix_on = true; pmc.pfx_floor = 0; pmc.pfx_tail = 2; pmc.pfx_keep_max = 8; pmc.pfx_budget_b = int64_t(48) << 20; pmc.engine = "toy";
        CHECK(pmem.init(pmc, &w) && pmem.open_slot(0, 2048, &w));
        sv::KeepConfig pkc = rp.keep.cfg;
        pkc.pfx_step = 256; pkc.pfx_rungs = 16; pkc.pfx_tail = 2; pkc.pfx_keep_max = 8; pkc.pfx_pin_min = 1;
        CHECK(rp.keep.init(pkc, &w));
        rp.keep.bind_mem(pmem, 2048);
        std::vector<std::array<int32_t, 256> > pkv(64);
        rp.step.mem = &pmem;
        rp.step.copy_block = [&](int src, int dst) { pkv[static_cast<size_t>(dst)] = pkv[static_cast<size_t>(src)]; return true; };
        int p_splits = 0;
        rp.step.hooks.read_take = [&](sv::Req& rq, int remaining) -> int {
            const int ret = rp.keep.limit_take(rq, remaining, rp.slots.count_active());
            if (ret < std::min(remaining, rp.step.cfg.chunk)) ++p_splits;
            return ret;
        };
        rp.step.hooks.read_fed = [&](sv::Req& rq, int fed, int n) {
            const auto& blks = pmem.blocks(rq.slot);
            for (int k = 0; k < fed; ++k) {
                const int p = rq.prefill_pos - fed + k;
                const int bid = blks[static_cast<size_t>(p / pmc.align)];
                pkv[static_cast<size_t>(bid)][static_cast<size_t>(p % pmc.align)] = rq.prompt_ids[static_cast<size_t>(p)];
            }
            rp.keep.read_fed(rq, fed, n);
        };
        std::vector<int32_t> q1(400);
        for (int i = 0; i < 400; ++i) q1[static_cast<size_t>(i)] = (i % 14) + 1;
        rp.gen(q1, 2);
        take(rp.out);
        CHECK(pmem.kept_count() == 1);
        p_splits = 0;
        std::vector<int32_t> q2 = q1;
        q2.resize(900);
        for (int i = 280; i < 900; ++i) q2[static_cast<size_t>(i)] = ((q1[static_cast<size_t>(i % 400)] + 5) % 14) + 1;
        CHECK(rp.cmd.handle("GEN 2 " + join(q2)));
        rp.run_all();
        take(rp.out);
        std::printf("N2_paged reused=%d kept=%zu splits=%d\n", rp.slots[0].reused_tokens, pmem.kept_count(), p_splits);
        CHECK(rp.slots[0].reused_tokens == 256 && pmem.kept_count() >= 3 && p_splits > 0);
    }

    if (g_fail) { std::printf("keep_test: %d check(s) failed\n", g_fail); return 1; }
    std::printf("keep_test: all checks passed\n");
    return 0;
}
CPP
g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread "${INC[@]}" "$T/keep_test.cpp" -o "$T/keep_test" 2> "$T/keep_test.err" || { head -60 "$T/keep_test.err"; fail "keep_test.cpp does not build"; }
T="$T" KEEP_Q4_PAIR="$E/data/one/pair-msi-stealth16-a1vig-q4.txt" "$T/keep_test" || fail "the behavior test"

# ---- 5. lint of the core folder (not with KEEP_CORE: the allow rows of the lint name the real folder)
if [ -z "${KEEP_CORE:-}" ]; then
    python3 "$S/tools/one/clean_check.py" lint-one --root "$C" > "$T/lint.out" 2>&1 || { cat "$T/lint.out"; fail "lint-one"; }
    tail -1 "$T/lint.out"
fi
echo "PASS KEEP"
