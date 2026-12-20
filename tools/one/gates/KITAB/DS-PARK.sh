#!/bin/bash
# DS-PARK.sh - unit FIX-20 Part B: host test of DeepSeek ONE-loop ParkStore write and restore contract. ASD-STE100.
# Builds against real core headers (one_serve_keep.hpp, one_park.hpp, one_conv_disk.hpp, one_serve_slots.hpp,
# one_family.hpp) and dsv41/ds4_family.hpp with a fake strata::ds4::Model that implements slot_save/slot_load.
# Verifies:
#   A. Current 7390c83e wiring (ds4_family checkpoint_tag 8 bytes via Keep::family_park_port) fails disk restore
#      after slot_reset / new ParkStore start (cb_restore returns -1 on tag mismatch).
#   B. A whole-slot ParkPort backed by Model::slot_save/slot_load over Keep::park + ConvDisk writes W > 0 bytes
#      on eviction/stop_pass, restores G > 0 bytes from disk on a fresh ParkStore start (reuse == "parked"),
#      and generates bit-equal greedy tokens compared with a cold read of the same prompt.
#   C. Wiring check: ds4_one_seam.hpp reads STRATA_DS4_SLOT_KEEP and the pair.park.* rows (cap_mib, ram_mib, min_tokens, oversize_keep), and the pair file has them
#      (T12: replaces the old "refused and absent" check, which the SW-I-07 wiring made false).
# Uses TMPDIR (never /tmp if overridden) and nice -n 19. Prints PASS DS-PARK on exit 0.
set -eu

D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../../../engine" && pwd)
WT=$(cd "$D/../../../.." && pwd)
KEEP_HDR="$S/src/one/core/one_serve_keep.hpp"
DFAM_HDR="$S/src/dsv41/ds4_family.hpp"
PAIR="$S/data/one/pair-msi-stealth16-a1vig-ds.txt"

fail() { echo "FAIL DS-PARK: $*"; exit 1; }
[ -f "$KEEP_HDR" ] || fail "missing $KEEP_HDR"
[ -f "$DFAM_HDR" ] || fail "missing $DFAM_HDR"

O=${TMPDIR:-/tmp}/ds_park_test.$$
mkdir -p "$O"
trap 'rm -rf "$O"' EXIT

cat > "$O/ds_park_test.cpp" <<'CPP'
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "one/core/one_serve_keep.hpp"
#include "one/core/one_serve_slots.hpp"
#include "dsv41/ds4_family.hpp"

namespace {

constexpr int kV = 101;
namespace sv = strata::one::serve;

int next_of(const std::vector<int32_t>& t) {
    const long long n = static_cast<long long>(t.size());
    const long long last = n >= 1 ? t[static_cast<size_t>(n - 1)] : 0;
    const long long prev = n >= 2 ? t[static_cast<size_t>(n - 2)] : 0;
    return static_cast<int>((last * 31 + n * 7 + prev * 13) % (kV - 1));
}

struct FConv {
    std::vector<int32_t> toks;
    long long ck = -1;
    std::vector<int32_t> ck_toks;
};

struct Fake {
    int seqs = 1;
    int bound = 0;
    int block = 0;
    long long max_ctx = 512;
    std::vector<FConv> c = std::vector<FConv>(2);
    std::vector<std::vector<int32_t>> rows;
    int n_logits = 0;
    int fed_n = 0;
    uint64_t slot_saves = 0;
    uint64_t slot_loads = 0;
    size_t last_loaded_bytes = 0;
};

std::map<const strata::ds4::Model*, Fake>& fakes() {
    static std::map<const strata::ds4::Model*, Fake> m;
    return m;
}
Fake& F(const strata::ds4::Model* m) { return fakes()[m]; }

struct SlotBlobState : sv::ParkedState {
    std::vector<uint8_t> blob;
    explicit SlotBlobState(std::vector<uint8_t> b) : blob(std::move(b)) {}
    size_t bytes() const override { return blob.size(); }
    bool serialize(std::vector<uint8_t>& out) const override {
        out = blob;
        return true;
    }
};

struct FakeBlobHeader {
    uint64_t magic;
    int64_t n_pos;
    uint64_t id_len;
};
constexpr uint64_t kFakeSlotMagic = 0x4453345041524B31ull;

std::vector<int32_t> greedy_generate(strata::ds4::Model& m, const std::vector<int32_t>& prompt, int n_gen) {
    std::string err;
    std::vector<int32_t> out;
    if (!m.feed(prompt.data(), static_cast<int>(prompt.size()), 1, err, 0)) return out;
    std::vector<float> lg;
    for (int step = 0; step < n_gen; ++step) {
        if (!m.logits(lg) || lg.size() < static_cast<size_t>(kV)) return {};
        int best = 0;
        for (int i = 1; i < kV; ++i) {
            if (lg[static_cast<size_t>(i)] > lg[static_cast<size_t>(best)]) best = i;
        }
        out.push_back(best);
        if (step + 1 < n_gen && !m.step(best, true, err)) return {};
    }
    return out;
}

}  // namespace

struct strata::ds4::Model::Impl {};

namespace strata::ds4 {

Model::Model() : p_(new Impl) { fakes()[this] = Fake(); }
Model::~Model() = default;
bool Model::load(const Options& o, std::string&) {
    F(this).seqs = o.seqs;
    F(this).max_ctx = o.max_context;
    return true;
}
void Model::unload() {}
int64_t Model::max_context() const { return F(this).max_ctx; }
int Model::vocab() const { return kV; }
int Model::seq_count() const { return F(this).seqs; }
void Model::seq_bind(int s) {
    Fake& f = F(this);
    if (f.seqs > 1 && s >= 0 && s < f.seqs) f.bound = s;
}
int64_t Model::seq_pos(int s) const {
    const Fake& f = F(this);
    return static_cast<int64_t>(f.c[static_cast<size_t>(f.seqs > 1 ? s : f.bound)].toks.size());
}
void Model::reset() { F(this).c[static_cast<size_t>(F(this).bound)] = FConv(); }
void Model::mark(bool) { checkpoint(0); }
void Model::pin() {}
void Model::checkpoint(int) {
    Fake& f = F(this);
    FConv& cv = f.c[static_cast<size_t>(f.bound)];
    cv.ck = static_cast<long long>(cv.toks.size());
    cv.ck_toks = cv.toks;
}
int64_t Model::restorable(int64_t lim) const {
    const Fake& f = F(this);
    const FConv& cv = f.c[static_cast<size_t>(f.bound)];
    return (cv.ck >= 0 && cv.ck <= lim && cv.ck <= static_cast<long long>(cv.toks.size())) ? cv.ck : -1;
}
bool Model::restore(int64_t lim) {
    if (restorable(lim) < 0) return false;
    Fake& f = F(this);
    FConv& cv = f.c[static_cast<size_t>(f.bound)];
    cv.toks = cv.ck_toks;
    return true;
}
size_t Model::check_bytes() const { return 1234; }
std::vector<KvSource> Model::kv_sources() const { return {KvSource{2, 10, 6}}; }
bool Model::step(int token, bool logits, std::string&) {
    Fake& f = F(this);
    FConv& cv = f.c[static_cast<size_t>(f.bound)];
    cv.toks.push_back(token);
    f.rows.clear();
    f.n_logits = logits ? 1 : 0;
    if (logits) f.rows.push_back(cv.toks);
    return true;
}
bool Model::feed(const int* tokens, int n, int logits_rows, std::string&, int) {
    Fake& f = F(this);
    FConv& cv = f.c[static_cast<size_t>(f.bound)];
    f.rows.clear();
    for (int i = 0; i < n; ++i) {
        cv.toks.push_back(tokens[i]);
        if (i >= n - logits_rows) f.rows.push_back(cv.toks);
    }
    f.n_logits = logits_rows;
    f.fed_n = n;
    return true;
}
int Model::fed() const { return F(this).fed_n; }
bool Model::cancelled() const { return false; }
bool Model::logits(std::vector<float>& out) {
    Fake& f = F(this);
    const int n = f.n_logits > 0 ? f.n_logits : 1;
    out.assign(static_cast<size_t>(n) * kV, 0.0f);
    for (int i = 0; i < f.n_logits; ++i) {
        const int tok = next_of(f.rows[static_cast<size_t>(i)]);
        out[static_cast<size_t>(i) * kV + static_cast<size_t>(tok)] = 10.0f;
    }
    return true;
}
bool Model::step_multi(const int*, const int*, int, std::string&) { return false; }
bool Model::step_multi_spec(const int*, const int* const*, const int*, int, std::string&) { return false; }
void Model::set_penalties(int, float, float, float) {}
int Model::sample_multi(int, float, float, int, float, uint64_t, uint64_t) { return 0; }
bool Model::verify_multi(int, const std::vector<int>&, float, float, int, float, uint64_t, uint64_t, int&, int&, std::string&) { return false; }
int Model::verify_max() const { return 16; }
int Model::draft_block() const { return F(this).block; }
bool Model::draft(int, std::vector<int>&, std::vector<float>&, std::string&, float, float, int, float, uint64_t, uint64_t) { return true; }
bool Model::can_draft_multi(const int*, int) const { return false; }
bool Model::draft_multi(const int*, const int*, int, std::vector<std::vector<int>>&, std::vector<std::vector<float>>&, std::string&) { return false; }
int Model::marks_cap() const { return 4; }
bool Model::marks_inside(int, const std::vector<int64_t>&) const { return false; }
bool Model::feed_marks(const int* t, int n, int l, int, const std::vector<std::pair<int64_t, bool>>&, std::string& e) { return feed(t, n, l, e, 0); }
void Model::save_profile() const {}
std::string Model::slot_identity() const { return "dsv41-fake|layers=61|ctx=" + std::to_string(F(this).max_ctx); }
uint64_t Model::slot_save(std::vector<uint8_t>& out, std::string& err, int64_t at) {
    Fake& f = F(this);
    const FConv& cv = f.c[static_cast<size_t>(f.bound)];
    if (cv.toks.empty() || at >= 0) {
        err = "invalid state";
        return 0;
    }
    const std::string id = slot_identity();
    FakeBlobHeader h{kFakeSlotMagic, static_cast<int64_t>(cv.toks.size()), static_cast<uint64_t>(id.size())};
    const size_t tok_bytes = cv.toks.size() * sizeof(int32_t);
    out.resize(sizeof(h) + id.size() + tok_bytes);
    std::memcpy(out.data(), &h, sizeof(h));
    std::memcpy(out.data() + sizeof(h), id.data(), id.size());
    std::memcpy(out.data() + sizeof(h) + id.size(), cv.toks.data(), tok_bytes);
    ++f.slot_saves;
    return static_cast<uint64_t>(cv.toks.size());
}
bool Model::slot_load(const uint8_t* data, size_t bytes, int64_t n_pos, std::string& err) {
    Fake& f = F(this);
    if (data == nullptr || bytes < sizeof(FakeBlobHeader)) {
        err = "short slot image";
        return false;
    }
    FakeBlobHeader h{};
    std::memcpy(&h, data, sizeof(h));
    const std::string id = slot_identity();
    if (h.magic != kFakeSlotMagic || h.n_pos != n_pos || h.id_len != id.size()) {
        err = "slot header mismatch";
        return false;
    }
    const size_t tok_bytes = static_cast<size_t>(n_pos) * sizeof(int32_t);
    if (bytes != sizeof(h) + id.size() + tok_bytes || std::memcmp(data + sizeof(h), id.data(), id.size()) != 0) {
        err = "slot payload mismatch";
        return false;
    }
    FConv& cv = f.c[static_cast<size_t>(f.bound)];
    cv.toks.resize(static_cast<size_t>(n_pos));
    if (tok_bytes > 0) std::memcpy(cv.toks.data(), data + sizeof(h) + id.size(), tok_bytes);
    cv.ck = n_pos;
    cv.ck_toks = cv.toks;
    ++f.slot_loads;
    f.last_loaded_bytes = bytes;
    return true;
}

}  // namespace strata::ds4

namespace {

strata_one_facts make_facts() {
    strata_one_facts facts;
    std::memset(&facts, 0, sizeof(facts));
    strata_one_set(&facts, "m.vocab", "101");
    for (int i = 0; i < ds4_one::kSizesGuardCount; ++i) {
        strata_one_set(&facts, ds4_one::kSizesGuard[i].key, ds4_one::kSizesGuard[i].name);
    }
    return facts;
}

sv::ParkPort slot_save_park_port(strata::ds4::Model& m, strata_family* fam) {
    sv::ParkPort p;
    p.can_park = []() { return true; };
    p.layout_identity = [&m]() { return "ds4|" + m.slot_identity() + ";"; };
    p.park = [&m](int slot, int n) -> std::unique_ptr<sv::ParkedState> {
        m.seq_bind(slot);
        if (m.seq_pos(slot) != n) return nullptr;
        std::vector<uint8_t> raw;
        std::string err;
        if (m.slot_save(raw, err) == 0 || raw.empty()) return nullptr;
        return std::unique_ptr<sv::ParkedState>(new SlotBlobState(std::move(raw)));
    };
    p.from_bytes = [](const uint8_t* b, size_t n) -> std::unique_ptr<sv::ParkedState> {
        if (b == nullptr || n < sizeof(FakeBlobHeader)) return nullptr;
        return std::unique_ptr<sv::ParkedState>(new SlotBlobState(std::vector<uint8_t>(b, b + n)));
    };
    p.unpark = [&m, fam](int slot, int n, sv::ParkedState& st) -> bool {
        SlotBlobState* sb = dynamic_cast<SlotBlobState*>(&st);
        if (sb == nullptr) return false;
        if (fam != nullptr) fam->slot_reset(fam, slot);
        m.seq_bind(slot);
        std::string err;
        return m.slot_load(sb->blob.data(), sb->blob.size(), n, err) && m.seq_pos(slot) == n;
    };
    return p;
}

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL DS-PARK: %s (line %d)\n", (msg), __LINE__); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

}  // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    if (argc < 2) {
        std::fprintf(stderr, "usage: ds_park_test <scratch_dir>\n");
        return 2;
    }
    const std::string base = argv[1];
    const std::string dir_a = base + "/park_a";
    const std::string dir_b = base + "/park_b";
    fs::remove_all(dir_a);
    fs::remove_all(dir_b);
    fs::create_directories(dir_a);
    fs::create_directories(dir_b);

    // Case A: current 7390c83e wiring (ds4_family checkpoint_tag + Keep::family_park_port) cannot unpark across slot_reset / disk restart.
    {
        strata::ds4::Model m;
        ds4_family::Cfg fc;
        fc.model = &m;
        fc.loaded = true;
        fc.opts.seqs = 1;
        fc.opts.max_context = 256;
        ds4_family::Family fam(fc);
        strata_family* fp = fam.port();
        strata_one_facts facts = make_facts();
        char why[256] = {};
        CHECK(fp->accepts(fp, &facts, why, sizeof(why)) == 0, "accepts A");
        CHECK(fp->open(fp, nullptr, why, sizeof(why)) == 0, "open A");
        CHECK(fp->slot_open(fp, 0) == 0, "slot_open A");

        sv::Slots slots(1, 20261121);
        sv::Keep keep(slots, fp, nullptr, nullptr);
        sv::KeepConfig kcfg;
        kcfg.ckpt_min_prompt = 4;
        std::string kw;
        CHECK(keep.init(kcfg, &kw), "keep.init A");
        CHECK(keep.image_bytes() == sizeof(uint64_t), "ds4_family image_bytes must be 8-byte checkpoint_tag");
        sv::ParkConfig pc;
        pc.dir = dir_a;
        pc.cap_default = 1 << 20;
        pc.ram_bytes = 0;
        pc.min_tokens = 4;
        CHECK(keep.park.start(keep.family_park_port("ds4;fake;"), pc, nullptr, nullptr), "park start A");

        const std::vector<int32_t> p1{10, 11, 12, 13, 14, 15};
        sv::Req& rq = slots[0];
        rq.slot = 0;
        rq.prompt_ids = p1;
        rq.prompt_len = static_cast<int>(p1.size());
        keep.started(rq, 0);
        std::vector<int32_t> sub(p1.begin(), p1.begin() + 5);
        std::string ferr;
        CHECK(m.feed(sub.data(), 5, 1, ferr, 0), "feed A");
        rq.prefill_pos = 5;
        rq.cur_pos = 5;
        rq.cached_prefix = sub;
        CHECK(keep.ckpt_save(rq), "ckpt_save A");
        rq.prompt_ckpt_prefix = sub;
        keep.at_end(slots);
        CHECK(keep.park.disk().written_bytes() > 0 && keep.park.disk().count() == 1, "disk file written for tag A");

        fp->slot_reset(fp, 0);
        sv::Slots slots2(1, 20261121);
        sv::Keep keep2(slots2, fp, nullptr, nullptr);
        CHECK(keep2.init(kcfg, &kw), "keep2 init A");
        CHECK(keep2.park.start(keep2.family_park_port("ds4;fake;"), pc, nullptr, nullptr), "park2 start A");
        slots2[0].slot = 0;
        slots2[0].prompt_ids = {10, 11, 12, 13, 14, 15, 99};
        slots2[0].prompt_len = 7;
        const int rA = keep2.reuse(slots2[0]);
        CHECK(rA == 0, "expected ds4_family checkpoint_tag to fail cross-run ParkStore unpark");
        strata_one_facts_free(&facts);
        std::printf("A ok: current ds4_family 8B checkpoint_tag fails disk restore (reuse=%d)\n", rA);
    }

    // Case B: whole-slot ParkPort (Model::slot_save/slot_load) proves W > 0, G > 0, and bit-equal output tokens after disk restore.
    {
        const std::vector<int32_t> p1{21, 22, 23, 24, 25, 26, 27, 28};
        const std::vector<int32_t> p1_ext{21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33};
        const std::vector<int32_t> p2{41, 42, 43, 44, 45, 46};

        std::vector<int32_t> cold_tokens;
        {
            strata::ds4::Model m_cold;
            cold_tokens = greedy_generate(m_cold, p1_ext, 8);
            CHECK(cold_tokens.size() == 8, "cold generation failed");
        }

        uint64_t written_w = 0;
        {
            strata::ds4::Model m;
            ds4_family::Cfg fc;
            fc.model = &m;
            fc.loaded = true;
            fc.opts.seqs = 1;
            fc.opts.max_context = 512;
            ds4_family::Family fam(fc);
            strata_family* fp = fam.port();
            strata_one_facts facts = make_facts();
            char why[256] = {};
            CHECK(fp->accepts(fp, &facts, why, sizeof(why)) == 0, "accepts B");
            CHECK(fp->open(fp, nullptr, why, sizeof(why)) == 0, "open B");
            CHECK(fp->slot_open(fp, 0) == 0, "slot_open B");

            sv::Slots slots(1, 20261121);
            sv::Keep keep(slots, fp, nullptr, nullptr);
            sv::KeepConfig kcfg;
            kcfg.ckpt_min_prompt = 4;
            std::string kw;
            CHECK(keep.init(kcfg, &kw), "keep init B");

            sv::ParkConfig pc;
            pc.dir = dir_b;
            pc.cap_default = 1 << 20;
            pc.ram_bytes = 256;
            pc.min_tokens = 4;
            pc.identity = []() { return std::string("ENGINE;"); };
            CHECK(keep.park.start(slot_save_park_port(m, fp), pc, nullptr, nullptr), "park start B");

            std::string ferr;
            slots[0].slot = 0;
            slots[0].prompt_ids = p1;
            slots[0].prompt_len = static_cast<int>(p1.size());
            CHECK(m.feed(p1.data(), static_cast<int>(p1.size()), 1, ferr, 0), "feed p1");
            slots[0].cached_prefix = p1;
            slots[0].prompt_ckpt_prefix = p1;

            // P2 overwrites slot 0: Keep::reuse must park P1 in ParkStore RAM.
            slots[0].prompt_ids = p2;
            slots[0].prompt_len = static_cast<int>(p2.size());
            CHECK(keep.reuse(slots[0]) == 0, "reuse p2");
            CHECK(keep.park.parked_count() == 1 && keep.park.parked_bytes() > sizeof(uint64_t), "p1 parked in RAM");
            CHECK(m.feed(p2.data(), static_cast<int>(p2.size()), 1, ferr, 0), "feed p2");
            slots[0].cached_prefix = p2;
            slots[0].prompt_ckpt_prefix = p2;

            // Stop engine: stop_pass flushes both P2 (idle slot) and P1 (RAM parked) to ConvDisk (W > 0).
            keep.at_end(slots);
            written_w = keep.park.disk().written_bytes();
            CHECK(written_w > 0 && keep.park.disk().count() == 2, "W > 0 and 2 ConvDisk files written");
            strata_one_facts_free(&facts);
        }

        // Fresh engine + fresh ParkStore (ram_bytes = 0, disk only): restore P1 from ConvDisk (G > 0) and match cold tokens.
        std::vector<int32_t> restored_tokens;
        size_t got_g = 0;
        {
            strata::ds4::Model m2;
            ds4_family::Cfg fc;
            fc.model = &m2;
            fc.loaded = true;
            fc.opts.seqs = 1;
            fc.opts.max_context = 512;
            ds4_family::Family fam2(fc);
            strata_family* fp2 = fam2.port();
            strata_one_facts facts = make_facts();
            char why[256] = {};
            CHECK(fp2->accepts(fp2, &facts, why, sizeof(why)) == 0, "accepts B2");
            CHECK(fp2->open(fp2, nullptr, why, sizeof(why)) == 0, "open B2");
            CHECK(fp2->slot_open(fp2, 0) == 0, "slot_open B2");

            sv::Slots slots2(1, 20261121);
            sv::Keep keep2(slots2, fp2, nullptr, nullptr);
            sv::KeepConfig kcfg;
            kcfg.ckpt_min_prompt = 4;
            std::string kw;
            CHECK(keep2.init(kcfg, &kw), "keep2 init B2");

            sv::ParkConfig pc;
            pc.dir = dir_b;
            pc.cap_default = 1 << 20;
            pc.ram_bytes = 0;
            pc.min_tokens = 4;
            pc.identity = []() { return std::string("ENGINE;"); };
            CHECK(keep2.park.start(slot_save_park_port(m2, fp2), pc, nullptr, nullptr), "park2 start B2");
            CHECK(keep2.park.disk().count() == 2, "fresh ParkStore loaded 2 files");

            slots2[0].slot = 0;
            slots2[0].prompt_ids = p1_ext;
            slots2[0].prompt_len = static_cast<int>(p1_ext.size());
            const int reused = keep2.reuse(slots2[0]);
            CHECK(reused == static_cast<int>(p1.size()), "ParkStore restored p1 prefix from disk");
            got_g = F(&m2).last_loaded_bytes;
            CHECK(got_g > 0 && F(&m2).slot_loads == 1, "G > 0 bytes unparked into ds4::Model");

            const std::vector<int32_t> tail(p1_ext.begin() + reused, p1_ext.end());
            restored_tokens = greedy_generate(m2, tail, 8);
            CHECK(restored_tokens == cold_tokens, "greedy tokens after disk restore differ from cold run");
            strata_one_facts_free(&facts);
        }
        std::printf("B ok: slot_save ParkPort W=%llu G=%zu keys_equal=1 tokens=%zu\n",
                    static_cast<unsigned long long>(written_w), got_g, restored_tokens.size());
    }

    return 0;
}
CPP

echo "compiling ds_park_test under nice -n 19 (-j1)..."
nice -n 19 g++ -std=c++17 -O0 -Wall -Wextra -Werror \
    -I "$S/src" -I "$S/src/one" -I "$S/src/dsv41" -I "$S/include" \
    "$O/ds_park_test.cpp" -o "$O/ds_park_test" || fail "compile failed"

"$O/ds_park_test" "$O" || fail "host test failed"

# Case C: the wiring is now present (SW-I-07 rows + ds4_one_seam.hpp). Check the markers that show it.
SEAM="$S/src/dsv41/ds4_one_seam.hpp"
[ -f "$SEAM" ] || fail "missing $SEAM"
grep -q 'getenv("STRATA_DS4_SLOT_KEEP")' "$SEAM" || fail "expected STRATA_DS4_SLOT_KEEP read in ds4_one_seam.hpp"
for k in cap_mib ram_mib min_tokens oversize_keep; do
    grep -q "pair\.park\.$k" "$SEAM" || fail "expected pair.park.$k read in ds4_one_seam.hpp"
    grep -q "^pair\.park\.$k " "$PAIR" || fail "missing pair.park.$k row in $PAIR"
done
echo "C ok: ds4_one_seam.hpp reads STRATA_DS4_SLOT_KEEP and pair.park.{cap_mib,ram_mib,min_tokens,oversize_keep}; rows present"
echo "PASS DS-PARK"
