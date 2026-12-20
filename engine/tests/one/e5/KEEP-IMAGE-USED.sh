#!/bin/bash
# KEEP-IMAGE-USED.sh - Q4SAVE r2 minor 1: the core keeps only the used bytes of an image when the family gives image_used, and does not zero-fill the full spec size. ASD-STE100.
# Cases: A the held bytes (used size with the hook, spec size without it); B the park bytes are the same with and without the hook (zero tail); C restore reads only the used bytes (the address sanitizer checks it); D a family without the hook is unchanged.
# Needs g++ only (no CUDA, no card, no box). Scratch in $HOME (zero /tmp). Prints PASS KEEP-IMAGE-USED and exits 0.
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../../.." && pwd)
C="$E/src/one/core"
T=$(mktemp -d "${HOME}/tmp-keep-image-used.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL KEEP-IMAGE-USED: $*"; exit 1; }

cat > "$T/keep_image_used_test.cpp" <<CPP
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "one_serve_keep.hpp"
#include "one_serve_slots.hpp"
#include "one_serve_step.hpp"

namespace sv = strata::one::serve;
static int g_fail = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); ++g_fail; } } while (0)

static const uint64_t kSpecB = 4096, kUsedB = 64;   /* the spec size of the image and the bytes that save writes */
struct Hdr { uint64_t magic, total; };

/* The hook is set only if the core has the field (the test also runs on the commit before the fix: it then fails on the size checks, not on the compile). */
template <class F> static auto set_used(F& f, int64_t (*fn)(strata_family*, const void*), int) -> decltype(f.image_used = fn, void()) { f.image_used = fn; }
template <class F> static void set_used(F&, int64_t (*)(strata_family*, const void*), long) {}

struct Fam {
    strata_family fam{};
    strata_fam_state spec_row{};
    int slot_pos = 0;
    int64_t reported = kUsedB;
    int restores = 0;
    bool restore_ok = true;
    static Fam* of(strata_family* f) { return static_cast<Fam*>(f->self); }
    static const strata_fam_state* cb_spec(strata_family* f, int* n) { if (n != nullptr) *n = 1; return &of(f)->spec_row; }
    static void cb_slot_reset(strata_family* f, int) { of(f)->slot_pos = 0; }
    static int cb_save(strata_family* f, int, int64_t pos, void* image) {
        Fam* s = of(f);
        if (s->slot_pos != pos || image == nullptr) return -1;
        uint8_t* p = static_cast<uint8_t*>(image);
        Hdr h{0x5155ull, kUsedB};
        std::memcpy(p, &h, sizeof(h));
        for (uint64_t i = sizeof(h); i < kUsedB; ++i) p[i] = static_cast<uint8_t>(pos * 7 + i);   /* nothing is written past kUsedB */
        return 0;
    }
    static int64_t cb_used(strata_family* f, const void* image) {
        Hdr h;
        std::memcpy(&h, image, sizeof(h));
        return h.magic == 0x5155ull && h.total == kUsedB ? of(f)->reported : -1;
    }
    static int cb_restore(strata_family* f, int, int64_t pos, const void* image) {
        Fam* s = of(f);
        const uint8_t* p = static_cast<const uint8_t*>(image);
        Hdr h;
        std::memcpy(&h, p, sizeof(h));
        ++s->restores;
        if (h.magic != 0x5155ull || h.total != kUsedB) { s->restore_ok = false; return -1; }
        for (uint64_t i = sizeof(h); i < h.total; ++i) if (p[i] != static_cast<uint8_t>(pos * 7 + i)) s->restore_ok = false;   /* reads only h.total bytes */
        return 0;
    }
    static int cb_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
        Fam* s = of(f);
        s->slot_pos = static_cast<int>(b->rows[b->n - 1].pos) + 1;
        static float lg[16];
        std::memset(lg, 0, sizeof(lg));
        lg[1] = 1.0f;
        out->logits = lg;
        out->n_logits = 0;
        for (int i = 0; i < b->n; ++i) if (b->rows[i].want_logits != STRATA_FAM_WANT_NONE) ++out->n_logits;
        return 0;
    }
    static int cb_commit(strata_family*, int, int) { return 0; }
    explicit Fam(bool hook) {
        std::memset(&spec_row, 0, sizeof(spec_row));
        spec_row.name = "tag"; spec_row.bytes_slot = (int64_t) kSpecB; spec_row.rollback = STRATA_FAM_RB_LENGTH; spec_row.in_image = 1;
        std::memset(&fam, 0, sizeof(fam));
        fam.self = this; fam.spec = &Fam::cb_spec; fam.slot_reset = &Fam::cb_slot_reset; fam.save = &Fam::cb_save;
        fam.restore = &Fam::cb_restore; fam.step = &Fam::cb_step; fam.commit = &Fam::cb_commit;
        if (hook) set_used(fam, &Fam::cb_used, 0);
    }
};

static std::vector<int32_t> make_prompt(int len) {
    std::vector<int32_t> p((size_t) len, 1);
    for (int i = 0; i < len; ++i) p[(size_t) i] = (i % 13) + 1;
    return p;
}

struct Result { uint64_t held = 0; uint64_t image_b = 0; std::vector<uint8_t> parked; int restores = 0; bool restore_ok = false; bool reused = false; };

static Result run(bool hook, FILE* out, FILE* logf) {
    Result r;
    Fam tf(hook);
    sv::Slots slots(1, 0);
    sv::Keep keep(slots, &tf.fam, out, logf);
    sv::KeepConfig kc;
    kc.ckpt_min_prompt = 16; kc.ckpt_slots = 4; kc.pfx_step = 0; kc.pfx_rungs = 0; kc.pfx_tail = 1; kc.pfx_floor = 1024;
    std::string why;
    CHECK(keep.init(kc, &why), "keep init");
    sv::StepConfig sc;
    sc.chunk = 131072; sc.max_ctx = 409600; sc.vocab = 16;
    sv::Step step(&tf.fam, out, logf, sc);
    step.hooks.ckpt_save = [&](sv::Req& rq) { return keep.ckpt_save(rq); };
    step.hooks.read_fed = [&](sv::Req& rq, int fed, int na) { keep.read_fed(rq, fed, na); };
    sv::Req& rq = slots[0];
    rq.active = true; rq.slot = 0;
    rq.prompt_ids = make_prompt(100); rq.prompt_len = 100; rq.prefill_pos = 0; rq.max_new = 1; rq.is_solo = true;
    keep.started(rq, 0);
    for (int it = 0; it < 8 && rq.active && rq.reading(); ++it) CHECK(step.run_pass(slots, 1) == 0, "step pass");
    r.image_b = keep.image_bytes();
    r.held = keep.image_held_bytes();
    sv::ParkPort pp = keep.family_park_port("tag;");
    std::unique_ptr<sv::ParkedState> ps = pp.park(0, 100);
    CHECK(ps != nullptr, "the park takes the checkpoint at 100");
    if (ps != nullptr) CHECK(ps->serialize(r.parked), "serialize");
    /* a second request that goes on from the first: the core restores a checkpoint image (the trimmed one with the hook) */
    sv::Req& r2 = slots[0];
    r2.active = true; r2.slot = 0;
    r2.prompt_ids = make_prompt(150); r2.prompt_len = 150; r2.prefill_pos = 0; r2.cur_pos = 0; r2.max_new = 1;
    r2.cached_prefix.assign(r2.prompt_ids.begin(), r2.prompt_ids.begin() + 100);
    r2.cached_prefix.insert(r2.cached_prefix.end(), 20, 99);   /* the slot text goes on with other tokens: no full match, so the core restores a checkpoint */
    r2.prompt_ckpt_prefix.assign(r2.prompt_ids.begin(), r2.prompt_ids.begin() + 100);
    tf.slot_pos = 100;
    const int n = keep.reuse(r2);
    r.reused = n > 0;
    r.restores = tf.restores;
    r.restore_ok = tf.restore_ok;

    const uint64_t expected = hook ? kUsedB : kSpecB;
    strata::one::SessionMem::Cfg mc;
    strata::one::MemImages images;
    images.bind(&mc, &tf.fam, kSpecB);
    CHECK(mc.on_keep(7, 0, 100) && images.total_bytes() == expected, "MemImages retains only used bytes");
    if (hook) {
        const int before = tf.restores;
        for (int64_t bad : {-1, 0, int(kSpecB + 1), int(kUsedB + 1)}) {
            tf.reported = bad;
            if (bad != int(kUsedB + 1)) {
                tf.slot_pos = 99;
                CHECK(!mc.on_keep(7, 0, 99), "invalid save rejected");
                CHECK(!mc.on_keep(8, 0, 99), "invalid save creates no entry");
            }
            CHECK(!mc.on_adopt(7, 0, 100) && tf.restores == before, "invalid length rejected before adopt");
        }
        tf.slot_pos = 100;
        tf.reported = kUsedB;
    }
    CHECK(images.count() == 1 && mc.on_adopt(7, 0, 100) && tf.restore_ok, "prior image survives rejection");
    mc.on_evict(7);
    CHECK(images.total_bytes() == 0, "evicted image released");

    strata::one::SessionMem mem;
    mc.align = 4; mc.max_slots = 1; mc.room_b = 1 << 20;
    for (int i = 0; i < 4; ++i) mc.pos_b[i] = 16;
    CHECK(mem.init(mc, &why) && mem.open_slot(0, 128, &why) &&
          mem.ensure(0, 100, &why) && mem.set_len(0, 100, &why), "paged slot ready");
    int copies = 0;
    auto paged = keep.paged_park_port("tag;", mem, 128,
        [](int, void* dst, size_t sz) { std::memset(dst, 1, sz); return true; },
        [&](int, const void*, size_t) { ++copies; return true; });
    for (auto* port : {&pp, &paged}) {
        auto state = port->park(0, 100);
        std::vector<uint8_t> wire;
        CHECK(state && state->serialize(wire), "park before unpark");
        auto decoded = port->from_bytes(wire.data(), wire.size());
        CHECK(decoded != nullptr, "decode full-size park");
        if (!decoded) continue;
        if (hook) {
            const int before = tf.restores;
            tf.slot_pos = 77;
            for (int bad : {-1, 0, int(kSpecB + 1)}) {
                tf.reported = bad;
                CHECK(!port->from_bytes(wire.data(), wire.size()), "bad image refused before disk adoption");
                CHECK(!port->unpark(0, 100, *decoded), "bad used length declines unpark");
                CHECK(tf.restores == before && tf.slot_pos == 77 && copies == 0 &&
                      keep.image_held_bytes() == r.held, "bad unpark leaves slot and checkpoints unchanged");
            }
            tf.reported = kUsedB;
        }
        CHECK(port->unpark(0, 100, *decoded) && tf.restore_ok, "valid unpark");
        CHECK(keep.image_held_bytes() == r.held, "unpark retains compact checkpoint");
        auto again = port->park(0, 100);
        std::vector<uint8_t> after;
        CHECK(again && again->serialize(after) && after == wire, "park wire identity after unpark");
    }
    return r;
}

int main(int argc, char** argv) {
    FILE* out = std::fopen(argc > 1 ? argv[1] : "keep_image_used.out", "w");
    if (out == nullptr) return 1;
    { const int sr[strata::one::sample::kServeRowN] = {16, 1, 96, 32, 4, 24, 10, 64, 64}; strata::one::sample::serve_rows_set(sr); }
    const Result a = run(true, out, stderr);
    const Result b = run(false, out, stderr);
    CHECK(a.image_b == kSpecB && b.image_b == kSpecB, "the spec size of the image is 4096 for both families");
    CHECK(b.held == 2 * kSpecB, "D: without the hook each held image has the full spec size (2 images: 99 and 100)");
    CHECK(a.held == 2 * kUsedB, "A: with the hook each held image has the used size only (2 x 64 bytes, not 2 x 4096)");
    CHECK(a.parked.size() == kSpecB && b.parked.size() == kSpecB, "B: the parked bytes have the full spec size in both cases");
    CHECK(a.parked == b.parked, "B: the parked bytes are the same with and without the hook (identity)");
    CHECK(a.reused && a.restores >= 1 && a.restore_ok, "C: the restore of a trimmed image reads the used bytes only and gets the right content");
    CHECK(b.reused && b.restores >= 1 && b.restore_ok, "C: the restore of a full image gets the right content");
    std::fclose(out);
    if (g_fail != 0) { std::printf("FAIL KEEP-IMAGE-USED: %d failure(s)\n", g_fail); return 1; }
    std::printf("PASS KEEP-IMAGE-USED\n");
    return 0;
}
CPP

nice -n 19 g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer -D_GLIBCXX_ASSERTIONS \
    -I"$C" -I"$E/src" -I"$E/include" "$T/keep_image_used_test.cpp" -o "$T/keep_image_used_test" || fail "compile"
"$T/keep_image_used_test" "$T/out.txt" || fail "run"
