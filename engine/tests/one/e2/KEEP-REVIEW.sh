#!/bin/bash
# KEEP-REVIEW.sh - Regression tests for KEEPREVIEW-r0.md defects (H1..H6, M1..M5, L2, O-07.4/O-07.5/O-08.1). ASD-STE100.
# Needs g++ only (no CUDA, no card, no box). Uses -fsanitize=address,undefined to catch OOB/UB deterministically.
# Prints PASS KEEP-REVIEW and exits 0.
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../../.." && pwd)
C="$E/src/one/core"
T=$(mktemp -d "${HOME}/tmp-keep-review.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL KEEP-REVIEW: $*"; exit 1; }

cat > "$T/keep_review_test.cpp" <<'CPP'
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "one_serve_keep.hpp"
#include "one_serve_slots.hpp"
#include "one_serve_step.hpp"
#include "one_proto.hpp"
#include "one_sample.hpp"

namespace sv = strata::one::serve;
namespace pr = strata::one::proto;

static int g_fail = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL [%s]: %s (%s:%d)\n", g_case, msg, __FILE__, __LINE__); ++g_fail; } } while (0)
static const char* g_case = "init";

/* Toy family supporting tag-image save/save_inside/restore with configurable marks_cap (mirrors ds4::Model). */
struct ToyFam {
    strata_family fam{};
    strata_fam_state spec_row{};
    int n_slots = 2;
    int vocab = 64;
    int marks_cap = 0;   /* >0: bounded mark table that evicts oldest on save (tests H6) */
    int reset_calls = 0;
    bool state_logits = false;   /* true: logits depend on slot state (pos + toks hash) so corrupted slot yields wrong tokens */
    uint64_t next_tag = 1;
    std::vector<int> pos;
    std::vector<std::vector<int32_t>> toks;
    std::vector<std::vector<int>> marks;     /* FIFO mark positions up to marks_cap */
    std::vector<std::map<int, uint64_t>> live;
    std::vector<std::vector<int>> pending_in;

    void init(int ns, int mcap = 0) {
        n_slots = ns;
        marks_cap = mcap;
        pos.assign(static_cast<size_t>(ns), 0);
        toks.assign(static_cast<size_t>(ns), {});
        marks.assign(static_cast<size_t>(ns), {});
        live.assign(static_cast<size_t>(ns), {});
        pending_in.assign(static_cast<size_t>(ns), {});
        spec_row = {"tag", sizeof(uint64_t), STRATA_FAM_RB_LENGTH, 1};
        std::memset(&fam, 0, sizeof(fam));
        fam.self = this;
        fam.max_slots = ns;
        fam.max_ctx = 16384;
        fam.step = &cb_step;
        fam.slot_reset = &cb_reset;
        fam.save = &cb_save;
        fam.save_inside = &cb_save_inside;
        fam.restore = &cb_restore;
        fam.spec = &cb_spec;
    }

    static ToyFam* of(strata_family* f) { return static_cast<ToyFam*>(f->self); }
    static const strata_fam_state* cb_spec(strata_family* f, int* n) {
        if (n) *n = 1;
        return &of(f)->spec_row;
    }
    static void add_mark(ToyFam* s, int slot, int p) {
        if (s->marks_cap <= 0 || p <= 0) return;
        auto& mv = s->marks[static_cast<size_t>(slot)];
        if (std::find(mv.begin(), mv.end(), p) != mv.end()) return;
        if (static_cast<int>(mv.size()) >= s->marks_cap) mv.erase(mv.begin());
        mv.push_back(p);
    }
    static bool has_mark(const ToyFam* s, int slot, int p) {
        if (s->marks_cap <= 0) return true;
        const auto& mv = s->marks[static_cast<size_t>(slot)];
        return std::find(mv.begin(), mv.end(), p) != mv.end();
    }
    static void cb_reset(strata_family* f, int slot) {
        ToyFam* s = of(f);
        if (slot < 0 || slot >= s->n_slots) return;
        ++s->reset_calls;
        s->pos[static_cast<size_t>(slot)] = 0;
        s->toks[static_cast<size_t>(slot)].clear();
        s->marks[static_cast<size_t>(slot)].clear();
        s->live[static_cast<size_t>(slot)].clear();
        s->pending_in[static_cast<size_t>(slot)].clear();
    }
    static int cb_save(strata_family* f, int slot, int64_t p, void* img) {
        ToyFam* s = of(f);
        if (slot < 0 || slot >= s->n_slots || img == nullptr) return -1;
        if (s->pos[static_cast<size_t>(slot)] != p) return -1;
        add_mark(s, slot, static_cast<int>(p));
        const uint64_t tag = s->next_tag++;
        std::memcpy(img, &tag, sizeof(tag));
        s->live[static_cast<size_t>(slot)][static_cast<int>(p)] = tag;
        return 0;
    }
    static int cb_save_inside(strata_family* f, int slot, int64_t pos0, int n, int64_t p, void* img) {
        ToyFam* s = of(f);
        if (slot < 0 || slot >= s->n_slots || img == nullptr) return -1;
        if (s->pos[static_cast<size_t>(slot)] != pos0) return -1;
        if (p <= pos0 || p >= pos0 + n) return -1;
        s->pending_in[static_cast<size_t>(slot)].push_back(static_cast<int>(p));
        const uint64_t tag = s->next_tag++;
        std::memcpy(img, &tag, sizeof(tag));
        s->live[static_cast<size_t>(slot)][static_cast<int>(p)] = tag;
        return 0;
    }
    static int cb_restore(strata_family* f, int slot, int64_t p, const void* img) {
        ToyFam* s = of(f);
        if (slot < 0 || slot >= s->n_slots || img == nullptr) return -1;
        uint64_t tag = 0;
        std::memcpy(&tag, img, sizeof(tag));
        auto& lm = s->live[static_cast<size_t>(slot)];
        auto it = lm.find(static_cast<int>(p));
        if (it == lm.end() || it->second != tag) return -1;
        s->pos[static_cast<size_t>(slot)] = static_cast<int>(p);
        s->toks[static_cast<size_t>(slot)].resize(static_cast<size_t>(p));
        for (auto mit = lm.begin(); mit != lm.end(); ) {
            if (mit->first > p) mit = lm.erase(mit); else ++mit;
        }
        return 0;
    }
    std::vector<float> logits_buf;
    static int cb_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
        ToyFam* s = of(f);
        int n_want = 0;
        for (int i = 0; i < b->n; ++i) {
            const int sl = b->rows[i].slot;
            const int p = static_cast<int>(b->rows[i].pos);
            if (p == s->pos[static_cast<size_t>(sl)]) {
                s->toks[static_cast<size_t>(sl)].push_back(b->rows[i].tok);
                ++s->pos[static_cast<size_t>(sl)];
            }
            if (b->rows[i].want_logits != STRATA_FAM_WANT_NONE) ++n_want;
        }
        for (int sl = 0; sl < s->n_slots; ++sl) {
            for (int mp : s->pending_in[static_cast<size_t>(sl)]) {
                if (mp < s->pos[static_cast<size_t>(sl)] - 1) add_mark(s, sl, mp);
            }
            s->pending_in[static_cast<size_t>(sl)].clear();
        }
        s->logits_buf.assign(static_cast<size_t>(n_want * s->vocab), 0.0f);
        if (s->state_logits) {
            int w = 0;
            for (int i = 0; i < b->n; ++i) {
                if (b->rows[i].want_logits == STRATA_FAM_WANT_NONE) continue;
                const int sl = b->rows[i].slot;
                uint64_t h = 1469598103934665603ULL ^ static_cast<uint64_t>(s->pos[static_cast<size_t>(sl)]);
                for (int32_t tk : s->toks[static_cast<size_t>(sl)]) {
                    h ^= static_cast<uint64_t>(static_cast<uint32_t>(tk));
                    h *= 1099511628211ULL;
                }
                const int best = static_cast<int>(h % static_cast<uint64_t>(s->vocab));
                s->logits_buf[static_cast<size_t>(w * s->vocab + best)] = 10.0f;
                ++w;
            }
        } else {
            for (int w = 0; w < n_want; ++w) s->logits_buf[static_cast<size_t>(w * s->vocab + 7)] = 10.0f;
        }
        std::memset(out, 0, sizeof(*out));
        out->logits = s->logits_buf.data();
        out->n_logits = n_want;
        return 0;
    }

    struct ToyParked : sv::ParkedState {
        std::vector<int32_t> toks;
        explicit ToyParked(std::vector<int32_t> t) : toks(std::move(t)) {}
        size_t bytes() const override { return std::max<size_t>(64, toks.size() * 4); }
        bool serialize(std::vector<uint8_t>&) const override { return false; }
        std::unique_ptr<sv::ParkedState> clone() const override { return std::unique_ptr<sv::ParkedState>(new ToyParked(toks)); }
    };

    sv::ParkPort make_park_port() {
        sv::ParkPort pp;
        pp.can_park = []() { return true; };
        pp.layout_identity = []() { return std::string("toy"); };
        pp.park = [this](int slot, int n) -> std::unique_ptr<sv::ParkedState> {
            if (slot < 0 || slot >= n_slots || n <= 0 || n > pos[static_cast<size_t>(slot)]) return nullptr;
            if (n < pos[static_cast<size_t>(slot)] && !has_mark(this, slot, n)) return nullptr;
            return std::unique_ptr<sv::ParkedState>(new ToyParked(std::vector<int32_t>(toks[static_cast<size_t>(slot)].begin(), toks[static_cast<size_t>(slot)].begin() + n)));
        };
        pp.unpark = [this](int slot, int n, sv::ParkedState& st) -> bool {
            auto* tp = dynamic_cast<ToyParked*>(&st);
            if (!tp || slot < 0 || slot >= n_slots || static_cast<int>(tp->toks.size()) != n) return false;
            pos[static_cast<size_t>(slot)] = n;
            toks[static_cast<size_t>(slot)] = tp->toks;
            marks[static_cast<size_t>(slot)].clear();
            live[static_cast<size_t>(slot)].clear();
            return true;
        };
        return pp;
    }
};

static std::vector<int32_t> mk_toks(int n, int salt, int shared_n = 0) {
    std::vector<int32_t> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = (i < shared_n) ? (1000 + i) : (salt * 100000 + i);
    return v;
}
static std::string join_ids(const std::vector<int32_t>& v) {
    std::ostringstream os;
    for (size_t i = 0; i < v.size(); ++i) { if (i) os << ','; os << v[i]; }
    return os.str();
}

static int run_req(sv::Commands& cmd, sv::Slots& slots, sv::Step& step, sv::Keep& keep, const std::string& line) {
    if (!cmd.handle(line)) return -1;
    int reused = -1;
    for (int it = 0; it < 2000 && slots.count_active() > 0; ++it) {
        int sole = -1;
        const int na = slots.count_active(&sole);
        keep.first_step(slots, na, sole);
        if (reused < 0 && slots[0].active) reused = slots[0].reused_tokens;
        if (step.run_pass(slots, na) != 0) return -2;
    }
    return reused;
}
static int run_req_toks(sv::Commands& cmd, sv::Slots& slots, sv::Step& step, sv::Keep& keep, std::FILE* out, const std::string& line, std::vector<int>& toks_out) {
    std::fflush(out);
    const long pos0 = std::ftell(out);
    const int r = run_req(cmd, slots, step, keep, line);
    std::fflush(out);
    toks_out.clear();
    if (std::fseek(out, pos0, SEEK_SET) == 0) {
        char buf[256];
        while (std::fgets(buf, sizeof(buf), out)) {
            int tid = 0;
            if (std::sscanf(buf, "T %d", &tid) == 1) toks_out.push_back(tid);
        }
    }
    std::fseek(out, 0, SEEK_END);
    return r;
}

/* ---- H1: kept shared start must beat shorter slot full_match and shorter parked match ---- */
static void test_h1() {
    g_case = "H1";
    ToyFam tf; tf.init(2);
    std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
    sv::Slots slots(2, 42);
    sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 16384; sc.chunk = 16384;
    sv::Step step(&tf.fam, out, lg, sc);
    sv::Commands cmd(slots, &tf.fam, out, lg, 16384);
    sv::Keep keep(slots, &tf.fam, out, lg);
    sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 7; kc.pfx_tail = 1; kc.pfx_floor = 1024;
    std::string why;
    CHECK(keep.init(kc, &why), "keep init");
    sv::ParkConfig pcfg; pcfg.ram_bytes = 64ll << 20; pcfg.min_tokens = 16;
    keep.park.start(tf.make_park_port(), pcfg, nullptr, lg);
    keep.bind_park_share(2, 64ull << 20);
    cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
    cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
    step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
    step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
    step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

    /* 1. Seed shared start of 6032 tokens */
    const auto p0 = mk_toks(6100, 1, 6032);
    run_req(cmd, slots, step, keep, "GEN 1 shared=6032 " + join_ids(p0));
    CHECK(keep.park.shared_count() == 1, "shared start 6032 stored");

    /* 2. Run a 50-token prompt P1 whose first 50 tokens match shared start (slot 0 now holds 50-token full_match) */
    const auto p1 = mk_toks(50, 2, 50);
    run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p1));

    /* 3. Now send 7000-token prompt P2 sharing all 6032 tokens (first 50 also match P1). Must adopt 6032, NOT 50! */
    const auto p2 = mk_toks(7000, 3, 6032);
    const int r2 = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p2));
    CHECK(r2 == 6032, ("expected 6032 from shared start over 50-tok slot match, got " + std::to_string(r2)).c_str());

    /* 4. Also test shorter parked state (1024) vs longer shared start (6032): park 1024-tok prompt, overwrite slot with unrelated, then send P2 */
    const auto p_park = mk_toks(1024, 4, 1024);
    run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_park));
    const auto p_unrel = mk_toks(60, 5, 0);
    run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_unrel));   /* parks p_park (1024) */
    const auto p3 = mk_toks(7000, 6, 6032);
    const int r3 = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p3));
    CHECK(r3 == 6032, ("expected 6032 from shared start over 1024-tok parked state, got " + std::to_string(r3)).c_str());

    std::fclose(out); std::fclose(lg);
}

/* ---- H2: first_step must prune ckpt_marks and advance ckpt_at after shared-start adopt ---- */
static void test_h2() {
    g_case = "H2";
    ToyFam tf; tf.init(2);
    std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
    sv::Slots slots(2, 42);
    sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 16384; sc.chunk = 16384;
    sv::Step step(&tf.fam, out, lg, sc);
    sv::Commands cmd(slots, &tf.fam, out, lg, 16384);
    sv::Keep keep(slots, &tf.fam, out, lg);
    sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 7; kc.pfx_tail = 1; kc.pfx_floor = 1024;
    std::string why;
    CHECK(keep.init(kc, &why), "keep init");
    sv::ParkConfig pcfg;
    keep.park.start(tf.make_park_port(), pcfg, nullptr, lg);
    keep.bind_park_share(2, 64ull << 20);
    cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
    cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
    step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
    step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
    step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

    /* 1. Seed shared start 6032, then clear slot 0 with an unrelated prompt */
    const auto p0 = mk_toks(6100, 1, 6032);
    run_req(cmd, slots, step, keep, "GEN 1 shared=6032 " + join_ids(p0));
    const auto pu = mk_toks(40, 9, 0);
    run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(pu));

    /* 2. Request with pin=6032 tail=8466 on 8978-token prompt adopts 6032 and must STILL save tail=8466 and prompt_len-1=8977 */
    const auto p_big = mk_toks(8978, 2, 6032);
    const int r_big = run_req(cmd, slots, step, keep, "GEN 1 pin=6032 tail=8466 " + join_ids(p_big));
    CHECK(r_big == 6032, ("expected adopt 6032, got " + std::to_string(r_big)).c_str());

    /* 3. Follow-up diverging at 8500 must restore tail=8466 (NOT drop back to 6032!) */
    std::vector<int32_t> p_div(p_big.begin(), p_big.begin() + 8500);
    for (int i = 0; i < 100; ++i) p_div.push_back(999000 + i);
    const int r_div = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_div));
    CHECK(r_div == 8466, ("expected restore of tail=8466 after shared-start adopt, got " + std::to_string(r_div)).c_str());

    std::fclose(out); std::fclose(lg);
}

/* ---- H3: n == pfx_floor must be adoptable (no off-by-one between keep_shared and strata_pfx_holds) ---- */
static void test_h3() {
    g_case = "H3";
    ToyFam tf; tf.init(2);
    std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
    sv::Slots slots(2, 42);
    sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 16384; sc.chunk = 16384;
    sv::Step step(&tf.fam, out, lg, sc);
    sv::Commands cmd(slots, &tf.fam, out, lg, 16384);
    sv::Keep keep(slots, &tf.fam, out, lg);
    sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 7; kc.pfx_tail = 1; kc.pfx_floor = 1024;
    std::string why;
    CHECK(keep.init(kc, &why), "keep init");
    sv::ParkConfig pcfg;
    keep.park.start(tf.make_park_port(), pcfg, nullptr, lg);
    keep.bind_park_share(2, 64ull << 20);
    cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
    cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
    step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
    step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
    step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

    const auto p1 = mk_toks(1500, 1, 1024);
    run_req(cmd, slots, step, keep, "GEN 1 shared=1024 " + join_ids(p1));
    CHECK(keep.park.shared_count() == 1, "shared=1024 stored");

    /* Overwrite slot with unrelated, then send p2 sharing exact 1024 prefix */
    const auto pu = mk_toks(32, 9, 0);
    run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(pu));
    const auto p2 = mk_toks(1500, 2, 1024);
    const int r2 = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p2));
    CHECK(r2 == 1024, ("expected adopt of exact pfx_floor=1024, got " + std::to_string(r2)).c_str());

    /* Verify below-floor (1023) is rejected by keep_shared and wastes 0 slots */
    const auto p_short = mk_toks(1500, 3, 1023);
    run_req(cmd, slots, step, keep, "GEN 1 shared=1023 " + join_ids(p_short));
    CHECK(keep.park.shared_count() == 1, "shared=1023 must not be stored");

    std::fclose(out); std::fclose(lg);
}

/* ---- H4: OOB ckpt_[slot][0] after ckpt_slots 7 -> reset -> ckpt_slots 1, plus slot bounds ---- */
static void test_h4() {
    g_case = "H4";
    ToyFam tf; tf.init(2);
    std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
    sv::Slots slots(2, 42);
    sv::Keep keep(slots, &tf.fam, out, lg);
    std::string why;
    sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 7;
    CHECK(keep.init(kc, &why), "init ckpt_slots=7");

    /* Trigger reset_slot in multi-slot mode (empties ckpt_[0]) */
    sv::Req& rq = slots[0];
    rq.slot = 0; rq.prompt_ids = mk_toks(20, 1); rq.prompt_len = 20; rq.prefill_pos = 19;
    CHECK(keep.reuse(rq) == 0, "reuse resets slot 0");

    /* Re-init with ckpt_slots=1 without forget_all, then call ckpt_save and ckpt_save_inside */
    kc.ckpt_slots = 1;
    CHECK(keep.init(kc, &why), "re-init ckpt_slots=1");
    tf.pos[0] = 19;
    CHECK(keep.ckpt_save(rq), "ckpt_save safe after ckpt_slots 7->1 transition");
    rq.prefill_pos = 0;
    tf.pos[0] = 0;
    CHECK(keep.ckpt_save_inside(rq, 20), "ckpt_save_inside safe after ckpt_slots 7->1 transition");

    /* Out-of-range slot in family_park_port().unpark must return false, not OOB */
    sv::ParkPort fp = keep.family_park_port("toy");
    auto st = fp.park(0, 19);
    CHECK(st != nullptr, "family_park_port park");
    if (st) {
        CHECK(!fp.unpark(-1, 19, *st), "unpark(-1) must return false");
        CHECK(!fp.unpark(99, 19, *st), "unpark(99) must return false");
    }

    std::fclose(out); std::fclose(lg);
}

/* ---- H6: read_fed must call share.keep BEFORE fam_->save(prompt_len) when marks_cap=4 ---- */
static void test_h6() {
    g_case = "H6";
    ToyFam tf; tf.init(2, /*marks_cap=*/4);
    std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
    sv::Slots slots(2, 42);
    sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 16384; sc.chunk = 16384;
    sv::Step step(&tf.fam, out, lg, sc);
    sv::Commands cmd(slots, &tf.fam, out, lg, 16384);
    sv::Keep keep(slots, &tf.fam, out, lg);
    sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 7; kc.pfx_tail = 1; kc.pfx_floor = 1024;
    std::string why;
    CHECK(keep.init(kc, &why), "keep init");
    sv::ParkConfig pcfg;
    keep.park.start(tf.make_park_port(), pcfg, nullptr, lg);
    keep.bind_park_share(2, 64ull << 20);
    cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
    cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
    step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
    step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
    step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

    /* Single-pass read with 4 marks (1024, 1500, 2000, 2500) filling marks_cap=4: share.keep(1024) must succeed BEFORE fam_->save(3000) evicts 1024 */
    const auto p = mk_toks(3000, 1, 1024);
    run_req(cmd, slots, step, keep, "GEN 1 shared=1024 marks=1500,2000,2500 " + join_ids(p));
    CHECK(keep.park.shared_count() == 1, "shared start 1024 must be kept before fam_->save evicts oldest mark");

    std::fclose(out); std::fclose(lg);
}

/* ---- M4: limit_take and fixed-rung read_fed must not split or copy rungs on continuation turns (reuse > 0) ---- */
static void test_m4() {
    g_case = "M4";
    ToyFam tf; tf.init(2);
    std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
    sv::Slots slots(2, 42);
    sv::Keep keep(slots, &tf.fam, out, lg);
    sv::KeepConfig kc; kc.ckpt_min_prompt = 16; kc.ckpt_slots = 1; kc.pfx_step = 512; kc.pfx_rungs = 16; kc.pfx_tail = 2;
    std::string why;
    CHECK(keep.init(kc, &why), "keep init");
    sv::ParkConfig pcfg;
    keep.park.start(tf.make_park_port(), pcfg, nullptr, lg);
    keep.bind_park_share(16, 64ull << 20);

    sv::Req& rq = slots[0];
    rq.slot = 0; rq.active = true;
    rq.prompt_ids = mk_toks(1200, 1);
    rq.prompt_len = 1200;
    rq.reused_tokens = 599;
    rq.prefill_pos = 599;
    /* Inkling2 turn 2: reuse=599, prompt_len=1200, chunk=512, pfx_step=512 -> limit_take must NOT split 512 to 425 */
    const int tk = keep.limit_take(rq, 512, 1);
    CHECK(tk == 512, ("expected limit_take=512 on reuse>0 continuation, got " + std::to_string(tk)).c_str());

    /* And read_fed landing on 1024 during a continuation turn (reuse=599) must NOT copy a rung to RAM */
    tf.pos[0] = 1024;
    tf.toks[0].assign(rq.prompt_ids.begin(), rq.prompt_ids.begin() + 1024);
    rq.prefill_pos = 1024;
    keep.read_fed(rq, 425, 1);
    CHECK(keep.park.shared_count() == 0, "continuation turn (reuse>0) must not copy fixed rung to RAM");

    std::fclose(out); std::fclose(lg);
}

/* ---- M1: int64 arithmetic in limit_take/read_fed and INT_MAX guard in keep_shared ---- */
static void test_m1() {
    g_case = "M1";
    ToyFam tf; tf.init(2);
    std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
    sv::Slots slots(2, 42);
    sv::Keep keep(slots, &tf.fam, out, lg);
    sv::KeepConfig kc; kc.pfx_step = 1 << 30; kc.pfx_rungs = 4; kc.pfx_tail = 1;
    std::string why;
    CHECK(keep.init(kc, &why), "keep init");
    sv::ParkConfig pcfg;
    keep.park.start(tf.make_park_port(), pcfg, nullptr, lg);
    keep.bind_park_share(2, 64ull << 20);

    sv::Req& rq = slots[0];
    rq.slot = 0; rq.active = true;
    rq.prompt_len = (1 << 30) + 1000;
    rq.reused_tokens = 0;
    rq.prefill_pos = 1 << 30;
    const int tk = keep.limit_take(rq, 512, 1);
    CHECK(tk == 512, ("expected limit_take=512 without int32 overflow, got " + std::to_string(tk)).c_str());

    /* keep_shared with n > INT_MAX must return 0 instead of narrowing to negative int */
    int32_t dummy = 1;
    int park_n_seen = 0;
    sv::ParkPort spy;
    spy.can_park = []() { return true; };
    spy.park = [&](int, int n) -> std::unique_ptr<sv::ParkedState> { park_n_seen = n; return nullptr; };
    spy.unpark = [](int, int, sv::ParkedState&) { return false; };
    keep.park.start(spy, pcfg, nullptr, lg);
    const int64_t kept = keep.park.keep_shared(0, &dummy, static_cast<int64_t>(INT_MAX) + 1, 0, 2, 64ull << 20, lg);
    CHECK(kept == 0 && park_n_seen == 0, ("keep_shared with n>INT_MAX must reject before calling port_.park, saw n=" + std::to_string(park_n_seen)).c_str());

    std::fclose(out); std::fclose(lg);
}

/* ---- M5: gates.adjust negative clamp and prompt_ids slice bounds in ckpt_save / ckpt_save_inside ---- */
static void test_m5() {
    g_case = "M5";
    ToyFam tf; tf.init(2);
    std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
    sv::Slots slots(2, 42);
    sv::Keep keep(slots, &tf.fam, out, lg);
    sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 1;
    std::string why;
    CHECK(keep.init(kc, &why), "keep init");
    keep.gates.adjust = [](sv::Req&, int) { return -5; };

    sv::Req& rq = slots[0];
    rq.slot = 0; rq.prompt_ids = mk_toks(20, 1); rq.prompt_len = 20;
    const int r = keep.reuse(rq);
    CHECK(r == 0, ("expected reuse clamped to 0 when gates.adjust returns -5, got " + std::to_string(r)).c_str());

    /* Direct ckpt_save and ckpt_save_inside with pos > prompt_ids.size() must return false, not OOB slice */
    rq.prefill_pos = 50;
    tf.pos[0] = 50;
    CHECK(!keep.ckpt_save(rq), "ckpt_save with prefill_pos > prompt_ids.size() must return false");
    rq.prefill_pos = 0;
    rq.ckpt_at = 50;
    tf.pos[0] = 0;
    CHECK(!keep.ckpt_save_inside(rq, 60), "ckpt_save_inside with ckpt_at > prompt_ids.size() must return false");

    std::fclose(out); std::fclose(lg);
}

/* ---- L2: ParkStore::park_current logs parked_count() (excluding pinned shared starts) ---- */
static void test_l2() {
    g_case = "L2";
    ToyFam tf; tf.init(2);
    std::FILE* lg = std::tmpfile();
    sv::ParkStore ps;
    sv::ParkConfig pcfg; pcfg.ram_bytes = 64ll << 20; pcfg.min_tokens = 4;
    ps.start(tf.make_park_port(), pcfg, nullptr, lg);

    /* Pin 2 shared starts */
    auto s1 = mk_toks(16, 1);
    auto s2 = mk_toks(20, 2);
    tf.pos[0] = 20; tf.toks[0] = s1; tf.toks[0].resize(20, 99);
    CHECK(ps.keep_shared(0, s1.data(), 16, 4, 4, 64ull << 20, lg) == 16, "pin shared 1");
    tf.pos[0] = 20; tf.toks[0] = s2;
    CHECK(ps.keep_shared(0, s2.data(), 20, 4, 4, 64ull << 20, lg) == 20, "pin shared 2");
    CHECK(ps.shared_count() == 2, "2 shared starts pinned");

    /* Park 1 conversation: log must say "; 1 parked,", NOT "; 3 parked," */
    auto c1 = mk_toks(24, 3);
    tf.pos[0] = 24; tf.toks[0] = c1;
    CHECK(ps.park_current(0, c1), "park_current succeeds");
    std::fflush(lg);
    std::rewind(lg);
    std::string log_txt;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), lg)) log_txt += buf;
    CHECK(log_txt.find("; 1 parked,") != std::string::npos, ("expected '; 1 parked,' in park_current log, got: " + log_txt).c_str());
    CHECK(log_txt.find("; 3 parked,") == std::string::npos, "must not include pinned shared starts in parked count");

    std::fclose(lg);
}

/* ---- M2: clear_share resets share callbacks and concurrent_adopt_ across SWAP_MODEL ---- */
static void test_m2() {
    g_case = "M2";
    ToyFam tf; tf.init(2);
    std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
    sv::Slots slots(2, 42);
    sv::Keep keep(slots, &tf.fam, out, lg);
    sv::KeepConfig kc; kc.pfx_step = 512; kc.pfx_rungs = 4; kc.pfx_tail = 2;
    std::string why;
    CHECK(keep.init(kc, &why), "keep init");
    sv::ParkConfig pcfg;
    keep.park.start(tf.make_park_port(), pcfg, nullptr, lg);
    keep.bind_park_share(2, 64ull << 20);
    CHECK(static_cast<bool>(keep.share.keep) && static_cast<bool>(keep.share.adopt) && static_cast<bool>(keep.share.probe), "share bound before swap");
    keep.clear_share();
    CHECK(!keep.share.keep && !keep.share.adopt && !keep.share.probe && !keep.share.reset && !keep.share.drop, "clear_share clears all callbacks");
    std::fclose(out); std::fclose(lg);
}

/* ---- M3: ckpt= returns ERR (no silent drop); dropped pin < pfx_pin_min logs/errors (no silent drop) ---- */
static void test_m3_proto() {
    g_case = "M3";
    pr::ParsedGen pg;
    std::string err;
    CHECK(!pr::parse_gen_cmd("GEN 10 ckpt=0 1,2,3", pg, err) && err == "unsupported key ckpt",
          ("ckpt=0 must return ERR unsupported key ckpt, got ok/err=" + err).c_str());
    CHECK(!pr::parse_gen_cmd("GEN 10 ckpt=1 1,2,3", pg, err) && err == "unsupported key ckpt",
          ("ckpt=1 must return ERR unsupported key ckpt, got ok/err=" + err).c_str());

    /* pin < pfx_pin_min must be rejected by Keep::accept_keys with an ERR message (never silently dropped) */
    ToyFam tf; tf.init(2);
    std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
    sv::Slots slots(2, 42);
    sv::Keep keep(slots, &tf.fam, out, lg);
    sv::KeepConfig kc; kc.pfx_pin_min = 256;
    std::string why;
    CHECK(keep.init(kc, &why), "keep init");
    sv::Req rq;
    rq.slot = 0; rq.prompt_ids = mk_toks(500, 1); rq.prompt_len = 500;
    rq.shared = 0; rq.pin = 128;
    CHECK(!keep.accept_keys(rq, err) && err.find("bad pin") != std::string::npos,
          ("pin=128 below pfx_pin_min=256 must fail accept_keys with bad pin, got: " + err).c_str());
    /* Direct started() call also logs ERR line instead of silent drop */
    keep.started(rq, 0);
    std::fflush(lg); std::rewind(lg);
    std::string ltxt; char lbuf[256];
    while (std::fgets(lbuf, sizeof(lbuf), lg)) ltxt += lbuf;
    CHECK(ltxt.find("ERR pin=128 refused") != std::string::npos, ("direct started() must log refused pin, got: " + ltxt).c_str());
    /* pin >= pfx_pin_min accepted */
    rq.pin = 256; err.clear();
    CHECK(keep.accept_keys(rq, err), "pin=256 must pass accept_keys");
    /* shared > 0 overrides pin */
    rq.shared = 300; rq.pin = 128; err.clear();
    CHECK(keep.accept_keys(rq, err), "shared=300 overrides pin=128");
    std::fclose(out); std::fclose(lg);
}

/* ---- N2: named shared=/pin= on non-save_inside families (Inkling2 whole-image & Qwen4 paged-table) must snapshot at exact position, never corrupt with card state at prefill_pos > target ---- */
static void test_n2() {
    g_case = "N2";
    /* N2-A: Inkling2-like whole-image family (save_inside == nullptr, ckpt_slots == 1, read_chunk == 512, pfx_step == 512)
     * with GEN 2 pin=128 <600 tokens>. limit_take must stop Pass 1 at exact 128 so park_slot captures exact pos-128 state! */
    {
        ToyFam tf; tf.init(2);
        tf.fam.save_inside = nullptr;   /* Inkling2 has no save_inside */
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 4096; sc.chunk = 512;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 4096);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc;
        kc.ckpt_min_prompt = 16; kc.ckpt_slots = 1;
        kc.pfx_step = 512; kc.pfx_rungs = 16; kc.pfx_tail = 2; kc.pfx_floor = 0; kc.pfx_pin_min = 1;
        kc.pfx_keep_max = 16; kc.pfx_budget_b = 64ull << 20;
        std::string why;
        CHECK(keep.init(kc, &why), "N2-A keep init");

        /* Strict whole-image ParkPort that records the exact card position at snapshot time (like ShortConv/SWA/DSpark state). */
        int snap_card_pos = -1, snap_req_len = -1;
        bool corrupt_snap = false;
        sv::ParkPort pp = tf.make_park_port();
        auto orig_park = pp.park;
        pp.park = [&](int slot, int n) -> std::unique_ptr<sv::ParkedState> {
            snap_card_pos = tf.pos[static_cast<size_t>(slot)];
            snap_req_len = n;
            if (snap_card_pos != n) { corrupt_snap = true; return nullptr; }
            return orig_park(slot, n);
        };
        sv::ParkConfig pcfg;
        keep.park.start(pp, pcfg, nullptr, lg);
        keep.bind_park_share(kc.pfx_keep_max, kc.pfx_budget_b);
        cmd.hooks.accept = [&](sv::Req& r, std::string& err) { return keep.accept_keys(r, err); };
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        step.hooks.read_take = [&](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
        step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        const auto p1 = mk_toks(600, 1, 128);
        run_req(cmd, slots, step, keep, "GEN 2 pin=128 " + join_ids(p1));
        CHECK(!corrupt_snap, ("N2-A park_slot saw mismatched card_pos=" + std::to_string(snap_card_pos) + " vs req_len=" + std::to_string(snap_req_len)).c_str());
        CHECK(snap_card_pos == 128 && snap_req_len == 128,
              ("N2-A expected exact snapshot at card_pos=128 req_len=128, got card_pos=" + std::to_string(snap_card_pos) + " req_len=" + std::to_string(snap_req_len)).c_str());
        CHECK(keep.park.shared_count() == 1, "N2-A pin=128 shared start stored");

        /* Clear slot 0 with unrelated prompt, then send p2 sharing 128 tokens: must adopt exact 128! */
        const auto pu = mk_toks(32, 9, 0);
        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(pu));
        const auto p2 = mk_toks(300, 2, 128);
        const int r2 = run_req(cmd, slots, step, keep, "GEN 2 " + join_ids(p2));
        CHECK(r2 == 128, ("N2-A follow-up must adopt 128, got " + std::to_string(r2)).c_str());
        std::fclose(out); std::fclose(lg);
    }

    /* N2-B: Defensive read_fed guard: if prefill_pos already passed ckpt_shared (512 > 128) without an interior mark, read_fed must NEVER call share.keep */
    {
        ToyFam tf; tf.init(2);
        tf.fam.save_inside = nullptr;
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc; kc.ckpt_min_prompt = 16; kc.ckpt_slots = 1; kc.pfx_step = 512; kc.pfx_rungs = 16; kc.pfx_tail = 2;
        std::string why;
        CHECK(keep.init(kc, &why), "N2-B keep init");
        int keep_calls = 0;
        keep.share.keep = [&](int, const int32_t*, int64_t) { ++keep_calls; return int64_t(128); };
        sv::Req& rq = slots[0];
        rq.slot = 0; rq.prompt_ids = mk_toks(600, 1); rq.prompt_len = 600;
        rq.reused_tokens = 0; rq.ckpt_shared = 128; rq.prefill_pos = 512;
        keep.read_fed(rq, 512, 1);
        CHECK(keep_calls == 0, ("N2-B read_fed must not call share.keep when prefill_pos(512) != ckpt_shared(128) without interior mark, calls=" + std::to_string(keep_calls)).c_str());
        std::fclose(out); std::fclose(lg);
    }

    /* N2-C: Qwen4 paged-KV family (save_inside == nullptr, align == 256, read_chunk == 512) with shared=300 <600 tokens>:
     * limit_take must stop at aligned floor(300/256)*256 == 256 so on_keep/fam->save runs while card s.len == 256 (not 512)! */
    {
        ToyFam tf; tf.init(2);
        tf.fam.save_inside = nullptr;
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 4096; sc.chunk = 512;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 4096);
        sv::Keep keep(slots, &tf.fam, out, lg);
        strata::one::SessionMem mem;
        strata::one::SessionMem::Cfg mc;
        mc.align = 256; for (int f = 0; f < 4; ++f) mc.pos_b[f] = 16;
        mc.max_slots = 2; mc.room_b = int64_t(1) << 24; mc.fmt = 0; mc.dev_fmt = -1; mc.min_ctx = 0;
        mc.prefix_on = true; mc.pfx_floor = 0; mc.pfx_tail = 2; mc.pfx_keep_max = 4; mc.pfx_budget_b = int64_t(1) << 24; mc.engine = "toy";
        int on_keep_card_pos = -1, on_keep_kn = -1;
        mc.on_keep = [&](int, int slot, int64_t kn) {
            on_keep_card_pos = tf.pos[static_cast<size_t>(slot)];
            on_keep_kn = static_cast<int>(kn);
            return on_keep_card_pos == on_keep_kn;
        };
        std::string why;
        CHECK(mem.init(mc, &why) && mem.open_slot(0, 4096, &why) && mem.open_slot(1, 4096, &why), "N2-C mem init");
        sv::KeepConfig kc; kc.ckpt_min_prompt = 16; kc.ckpt_slots = 1; kc.pfx_step = 256; kc.pfx_rungs = 16; kc.pfx_tail = 2;
        CHECK(keep.init(kc, &why), "N2-C keep init");
        keep.bind_mem(mem, 4096);
        step.mem = &mem;
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        step.hooks.read_take = [&](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
        step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        const auto p1 = mk_toks(600, 1, 300);
        run_req(cmd, slots, step, keep, "GEN 2 shared=300 " + join_ids(p1));
        CHECK(on_keep_card_pos == 256 && on_keep_kn == 256,
              ("N2-C paged shared=300 must snapshot at aligned card_pos=256 kn=256, got card_pos=" + std::to_string(on_keep_card_pos) + " kn=" + std::to_string(on_keep_kn)).c_str());
        CHECK(mem.kept_count() == 1, "N2-C aligned 256 prefix kept in SessionMem");
        std::fclose(out); std::fclose(lg);
    }
}

/* ---- N1: gates.adjust lowering reuse below shared_match must NOT destroy unparked slot state or let first_step bypass gates.adjust ---- */
static void test_n1() {
    g_case = "N1";
    /* N1-A: park.on()==true, slot 0 holds 5000-tok C (full_match=5000), shared-start holds 4000, gates.adjust caps to 3000.
     * Reuse must stay 3000 (first_step must NOT adopt 4000 and bypass the gate) and C must NOT be wiped. */
    {
        ToyFam tf; tf.init(2);
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 8192; sc.chunk = 8192;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 8192);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 7; kc.pfx_tail = 1; kc.pfx_floor = 1024;
        std::string why;
        CHECK(keep.init(kc, &why), "N1-A keep init");
        sv::ParkConfig pcfg; pcfg.ram_bytes = 64ll << 20; pcfg.min_tokens = 16;
        keep.park.start(tf.make_park_port(), pcfg, nullptr, lg);
        keep.bind_park_share(2, 64ull << 20);
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        /* Seed 4000-tok shared start and 5000-tok conversation C on slot 0 */
        const auto p_c = mk_toks(5000, 1, 4000);
        run_req(cmd, slots, step, keep, "GEN 1 shared=4000 " + join_ids(p_c));
        CHECK(keep.park.shared_count() == 1, "N1-A shared 4000 stored");

        /* Install gate capping reuse to 3000; send continuation of C (5500 tokens) */
        int gate_calls = 0;
        keep.gates.adjust = [&](sv::Req&, int u) { ++gate_calls; return std::min(u, 3000); };
        std::vector<int32_t> p_cont(p_c);
        for (int i = 0; i < 500; ++i) p_cont.push_back(77000 + i);
        const int r = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_cont));
        CHECK(r == 3000, ("N1-A expected gates.adjust cap 3000 (not 4000 bypass), got " + std::to_string(r)).c_str());
        CHECK(gate_calls == 1, ("N1-A expected 1 gate call, got " + std::to_string(gate_calls)).c_str());
        std::fclose(out); std::fclose(lg);
    }

    /* N1-B: gates.adjust returns 0 when slot 0 holds 5000-tok C (park.on()==true) and shared-start holds 4000.
     * C must be parked BEFORE reset_slot, and first_step must NOT bypass gates.adjust to adopt 4000. */
    {
        ToyFam tf; tf.init(2);
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 8192; sc.chunk = 8192;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 8192);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 7; kc.pfx_tail = 1; kc.pfx_floor = 1024;
        std::string why;
        CHECK(keep.init(kc, &why), "N1-B keep init");
        sv::ParkConfig pcfg; pcfg.ram_bytes = 64ll << 20; pcfg.min_tokens = 16;
        keep.park.start(tf.make_park_port(), pcfg, nullptr, lg);
        keep.bind_park_share(2, 64ull << 20);
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        const auto p_c = mk_toks(5000, 1, 4000);
        run_req(cmd, slots, step, keep, "GEN 1 shared=4000 " + join_ids(p_c));
        CHECK(keep.park.parked_count() == 0, "N1-B initially 0 parked");

        int gate_calls = 0;
        keep.gates.adjust = [&](sv::Req&, int) { ++gate_calls; return 0; };
        std::vector<int32_t> p_cont(p_c);
        for (int i = 0; i < 500; ++i) p_cont.push_back(88000 + i);
        const int r = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_cont));
        CHECK(keep.park.parked_count() == 1, ("N1-B C must be parked before reset_slot when gates.adjust forces 0, parked_count=" + std::to_string(keep.park.parked_count())).c_str());
        CHECK(r == 0, ("N1-B first_step must not bypass gates.adjust=0 to adopt 4000, got " + std::to_string(r)).c_str());
        CHECK(gate_calls == 1, ("N1-B expected 1 gate call, got " + std::to_string(gate_calls)).c_str());
        std::fclose(out); std::fclose(lg);
    }
}

/* ---- N3: Keep::reuse must NOT wipe best_local before confirming share.adopt succeeds ---- */
static void test_n3() {
    g_case = "N3";
    /* N3-A: ParkPort form: slot 0 holds 1000-tok full_match; shared-start holds 4000; can_unpark refuses -> reuse stays 1000 and 0 unpark calls */
    {
        ToyFam tf; tf.init(2);
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 8192; sc.chunk = 8192;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 8192);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 7; kc.pfx_tail = 1; kc.pfx_floor = 1024;
        std::string why;
        CHECK(keep.init(kc, &why), "N3-A keep init");
        bool deny_unpark = false;
        int unpark_calls = 0;
        sv::ParkPort pp = tf.make_park_port();
        auto orig_unpark = pp.unpark;
        pp.can_unpark = [&](int, int, const sv::ParkedState&) -> bool { return !deny_unpark; };
        pp.unpark = [&](int slot, int n, sv::ParkedState& st) -> bool {
            ++unpark_calls;
            return orig_unpark(slot, n, st);
        };
        sv::ParkConfig pcfg;
        keep.park.start(pp, pcfg, nullptr, lg);
        keep.bind_park_share(2, 64ull << 20);
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        /* Seed shared start 4000, then put 1000-tok prefix match into slot 0 */
        const auto p_seed = mk_toks(4200, 1, 4000);
        run_req(cmd, slots, step, keep, "GEN 1 shared=4000 " + join_ids(p_seed));
        const auto p_loc = mk_toks(1000, 2, 1000);
        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_loc));

        /* Now refuse via can_unpark (e.g. d_ok != d_now) and send 5000-tok prompt matching both 1000 local and 4000 shared */
        deny_unpark = true;
        unpark_calls = 0;
        const auto p_req = mk_toks(5000, 3, 4000);
        const int r = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_req));
        CHECK(r == 1000, ("N3-A can_unpark refusal must preserve best_local=1000, got " + std::to_string(r)).c_str());
        CHECK(unpark_calls == 0, ("N3-A can_unpark refusal must make 0 unpark calls, got " + std::to_string(unpark_calls)).c_str());
        std::fclose(out); std::fclose(lg);
    }

    /* N3-B: SessionMem paged form: slot 0 holds 500-tok full_match; SessionMem probes 1024; on_adopt declines -> reuse must stay 500 */
    {
        ToyFam tf; tf.init(2);
        tf.fam.save_inside = nullptr;
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 4096; sc.chunk = 512;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 4096);
        sv::Keep keep(slots, &tf.fam, out, lg);
        strata::one::SessionMem mem;
        strata::one::SessionMem::Cfg mc;
        mc.align = 256; for (int f = 0; f < 4; ++f) mc.pos_b[f] = 16;
        mc.max_slots = 2; mc.room_b = int64_t(1) << 24; mc.fmt = 0; mc.dev_fmt = -1; mc.min_ctx = 0;
        mc.prefix_on = true; mc.pfx_floor = 0; mc.pfx_tail = 2; mc.pfx_keep_max = 8; mc.pfx_budget_b = int64_t(1) << 24; mc.engine = "toy";
        bool decline_adopt = false;
        mc.on_adopt = [&](int, int, int64_t) { return !decline_adopt; };
        std::string why;
        CHECK(mem.init(mc, &why) && mem.open_slot(0, 4096, &why) && mem.open_slot(1, 4096, &why), "N3-B mem init");
        sv::KeepConfig kc; kc.ckpt_min_prompt = 0; kc.ckpt_slots = 1; kc.pfx_step = 256; kc.pfx_rungs = 8; kc.pfx_tail = 2;
        CHECK(keep.init(kc, &why), "N3-B keep init");
        keep.bind_mem(mem, 4096);
        step.mem = &mem;
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        step.hooks.read_take = [&](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        /* Seed 1024-tok rung on slot 0, then put 500-tok local prompt into slot 0 */
        const auto p_seed = mk_toks(1100, 1, 1024);
        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_seed));
        CHECK(mem.kept_count() >= 4, "N3-B 1024 rung kept");
        const auto p_loc = mk_toks(500, 2, 500);
        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_loc));

        /* Now decline on_adopt and send 1500-tok prompt matching 500 local and 1024 shared */
        decline_adopt = true;
        const auto p_req = mk_toks(1500, 3, 1024);
        const int r = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_req));
        CHECK(r == 500, ("N3-B declined paged adopt must preserve best_local=500, got " + std::to_string(r)).c_str());

        /* ESC T1: also exercise the success path over an occupied slot and audit pool integrity */
        const auto p_loc2 = mk_toks(500, 4, 500);
        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_loc2));
        decline_adopt = false;
        const auto p_req2 = mk_toks(1500, 5, 1024);
        const int r2 = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_req2));
        CHECK(r2 == 1024, ("N3-B accepted paged adopt over occupied slot must reuse 1024, got " + std::to_string(r2)).c_str());
        std::string awhy;
        CHECK(mem.audit(&awhy), ("N3-B mem.audit failed: " + awhy).c_str());
        std::fclose(out); std::fclose(lg);
    }
}

/* ---- N4: arm_ckpts single-slot notes: log extra marks when ckpt_min_prompt==0, and never double-log after shared-start adopt ---- */
static void test_n4() {
    g_case = "N4";
    /* N4-A: ckpt_slots=1, ckpt_min_prompt=0, marks=100,200 <300 tokens> must log ignored extra mark (no silent drop) */
    {
        ToyFam tf; tf.init(2);
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc; kc.ckpt_min_prompt = 0; kc.ckpt_slots = 1;
        std::string why;
        CHECK(keep.init(kc, &why), "N4-A keep init");
        sv::Req& rq = slots[0];
        rq.slot = 0; rq.prompt_ids = mk_toks(300, 1); rq.prompt_len = 300;
        rq.marks = {100, 200};
        keep.started(rq, 0);
        std::fflush(lg); std::rewind(lg);
        std::string txt; char buf[256];
        while (std::fgets(buf, sizeof(buf), lg)) txt += buf;
        CHECK(rq.ckpt_at == 100 && rq.ckpt_pending, "N4-A arms first mark 100");
        CHECK(txt.find("ignores 1 extra request mark") != std::string::npos,
              ("N4-A expected log note for dropped extra mark 200, got: " + txt).c_str());
        std::fclose(out); std::fclose(lg);
    }

    /* N4-B: ckpt_slots=1, ckpt_min_prompt=16, tail=600 <700 tokens> adopting 512 shared start must log ignored mark ONCE, not twice */
    {
        ToyFam tf; tf.init(2);
        tf.fam.save_inside = nullptr;
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 4096; sc.chunk = 512;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 4096);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc; kc.ckpt_min_prompt = 16; kc.ckpt_slots = 1; kc.pfx_step = 512; kc.pfx_rungs = 4; kc.pfx_tail = 2;
        std::string why;
        CHECK(keep.init(kc, &why), "N4-B keep init");
        sv::ParkConfig pcfg;
        keep.park.start(tf.make_park_port(), pcfg, nullptr, lg);
        keep.bind_park_share(4, 64ull << 20);
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        step.hooks.read_take = [&](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
        step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        /* Seed 512 rung, clear slot 0, then run tail=600 <700 tokens> */
        const auto p_seed = mk_toks(600, 1, 512);
        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_seed));
        const auto pu = mk_toks(32, 9, 0);
        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(pu));

        std::fflush(lg); std::rewind(lg);
        std::string before; char buf[256];
        while (std::fgets(buf, sizeof(buf), lg)) before += buf;
        const size_t pos0 = before.size();

        const auto p_tail = mk_toks(700, 2, 512);
        const int r = run_req(cmd, slots, step, keep, "GEN 1 tail=600 " + join_ids(p_tail));
        CHECK(r == 512, ("N4-B expected adopt 512, got " + std::to_string(r)).c_str());

        std::fflush(lg); std::rewind(lg);
        std::string all;
        while (std::fgets(buf, sizeof(buf), lg)) all += buf;
        const std::string delta = all.size() >= pos0 ? all.substr(pos0) : all;
        int cnt = 0;
        for (size_t p = 0; (p = delta.find("ckpt_slots=1 ignores", p)) != std::string::npos; p += 20) ++cnt;
        CHECK(cnt == 1, ("N4-B expected ignored-mark note ONCE (not twice), count=" + std::to_string(cnt) + " log=" + delta).c_str());
        std::fclose(out); std::fclose(lg);
    }
}

/* ---- N5: bind_mem with mc.prefix_on == false must NOT leave share.keep set (and limit_take must not split) ---- */
static void test_n5() {
    g_case = "N5";
    ToyFam tf; tf.init(2);
    std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
    sv::Slots slots(2, 42);
    sv::Keep keep(slots, &tf.fam, out, lg);
    strata::one::SessionMem mem;
    strata::one::SessionMem::Cfg mc;
    mc.align = 256; for (int f = 0; f < 4; ++f) mc.pos_b[f] = 16;
    mc.max_slots = 2; mc.room_b = int64_t(1) << 24; mc.fmt = 0; mc.dev_fmt = -1; mc.min_ctx = 0;
    mc.prefix_on = false;   /* prefix sharing OFF (e.g. no VMM or low free RAM) */
    mc.engine = "toy";
    std::string why;
    CHECK(mem.init(mc, &why) && mem.open_slot(0, 4096, &why), "N5 mem init");
    sv::KeepConfig kc; kc.pfx_step = 256; kc.pfx_rungs = 16; kc.pfx_tail = 2;
    CHECK(keep.init(kc, &why), "N5 keep init");
    keep.bind_mem(mem, 4096);
    CHECK(!keep.share.keep && !keep.share.adopt && !keep.share.probe && !keep.share.adopt_over,
          "N5 bind_mem with prefix_on=false must leave share.keep/adopt/probe/adopt_over empty");
    CHECK(static_cast<bool>(keep.share.reset) && static_cast<bool>(keep.share.drop),
          "N5 bind_mem with prefix_on=false must still wire share.reset and share.drop");
    sv::Req& rq = slots[0];
    rq.slot = 0; rq.prompt_len = 600; rq.prefill_pos = 0; rq.reused_tokens = 0; rq.pfx_tokens = 0;
    CHECK(keep.limit_take(rq, 512, 1) == 512, "N5 limit_take must not split 512 -> 256 when prefix_on=false");
    std::fclose(out); std::fclose(lg);
}

/* ---- N6: ckpt_save_inside must not overflow signed 32-bit int on prefill_pos + n ---- */
static void test_n6() {
    g_case = "N6";
    ToyFam tf; tf.init(2);
    std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
    sv::Slots slots(2, 42);
    sv::Keep keep(slots, &tf.fam, out, lg);
    sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 7;
    std::string why;
    CHECK(keep.init(kc, &why), "N6 keep init");
    sv::Req& rq = slots[0];
    rq.slot = 0; rq.prompt_ids = mk_toks(20, 1); rq.prompt_len = 20;
    rq.prefill_pos = 1 << 30;
    rq.ckpt_at = 10;
    rq.ckpt_marks = {10};
    /* Under UBSan, int end_pos = rq.prefill_pos + n with (1<<30) + (1<<30) overflows signed int32! */
    (void) keep.ckpt_save_inside(rq, 1 << 30);
    std::fclose(out); std::fclose(lg);
}

/* ---- T1: adopt_prefix(..., true) over occupied slot must release old private blocks (no leak in used_b_ / free_ids_) ---- */
static void test_t1() {
    g_case = "T1";
    ToyFam tf; tf.init(2);
    tf.fam.save_inside = nullptr;
    std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
    sv::Slots slots(2, 42);
    sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 4096; sc.chunk = 512;
    sv::Step step(&tf.fam, out, lg, sc);
    sv::Commands cmd(slots, &tf.fam, out, lg, 4096);
    sv::Keep keep(slots, &tf.fam, out, lg);
    strata::one::SessionMem mem;
    strata::one::SessionMem::Cfg mc;
    mc.align = 256;
    for (int f = 0; f < 4; ++f) mc.pos_b[f] = 16;   /* 1 block = 4096 bytes */
    mc.max_slots = 2;
    /* Room holds the kept 1024-tok start (4 blocks) and 2 slots of 1500+1 tokens (2 * 6 = 12 blocks) = 16 blocks, and no more. */
    mc.room_b = 16 * 256 * 16;
    mc.fmt = 0; mc.dev_fmt = -1; mc.min_ctx = 0;
    mc.prefix_on = true; mc.pfx_floor = 512; mc.pfx_tail = 2; mc.pfx_keep_max = 4; mc.pfx_budget_b = 16 * 256 * 16; mc.engine = "toy";
    mc.on_adopt = [](int, int, int64_t) { return true; };
    std::string why;
    CHECK(mem.init(mc, &why) && mem.open_slot(0, 4096, &why) && mem.open_slot(1, 4096, &why), "T1 mem init");
    sv::KeepConfig kc; kc.ckpt_min_prompt = 0; kc.ckpt_slots = 1; kc.pfx_step = 256; kc.pfx_rungs = 4; kc.pfx_tail = 2; kc.pfx_floor = 512;
    CHECK(keep.init(kc, &why), "T1 keep init");
    keep.bind_mem(mem, 4096);
    step.mem = &mem;
    cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
    cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
    step.hooks.read_take = [&](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
    step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

    /* Seed 1024-tok shared start */
    const auto p_seed = mk_toks(1100, 1, 1024);
    const int r_seed = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_seed));
    CHECK(r_seed >= 0, "T1 seed request ended");
    CHECK(mem.audit(&why), ("T1 audit after seed: " + why).c_str());

    int64_t used_r2 = -1;
    int64_t used_r32 = -1;
    for (int round = 1; round <= 32; ++round) {
        const auto p_loc = mk_toks(500, 2, 500);
        const int rl = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_loc));
        CHECK(rl >= 0, ("T1 round " + std::to_string(round) + " local request failed rc=" + std::to_string(rl)).c_str());
        if (!mem.audit(&why)) {
            CHECK(false, ("T1 round " + std::to_string(round) + " audit after local: " + why).c_str());
            break;
        }
        const auto p_req = mk_toks(1500, 100 + round, 1024);
        const int rr = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_req));
        CHECK(rr == 1024, ("T1 round " + std::to_string(round) + " expected reuse 1024, got " + std::to_string(rr)).c_str());
        if (!mem.audit(&why)) {
            CHECK(false, ("T1 round " + std::to_string(round) + " audit after adopt: " + why).c_str());
            break;
        }
        if (round == 2) used_r2 = mem.used_bytes();
        if (round == 32) used_r32 = mem.used_bytes();
    }
    CHECK(used_r2 > 0 && used_r2 == used_r32,
          ("T1 used_bytes after round 2 (" + std::to_string(used_r2) + ") must equal round 32 (" + std::to_string(used_r32) + ")").c_str());
    std::fclose(out); std::fclose(lg);
}

/* ---- T3: Contracts P and S — failing unpark that mutates slot forces reset + reuse 0; can_unpark=false skips cleanly ---- */
static void test_t3() {
    g_case = "T3";
    auto fresh_tokens = [](const std::vector<int32_t>& prompt) {
        ToyFam tf; tf.init(2); tf.state_logits = true;
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 8192; sc.chunk = 8192;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 8192);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc; kc.ckpt_min_prompt = 0; kc.ckpt_slots = 1;
        std::string why; (void) keep.init(kc, &why);
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        std::vector<int> toks;
        (void) run_req_toks(cmd, slots, step, keep, out, "GEN 8 " + join_ids(prompt), toks);
        std::fclose(out); std::fclose(lg);
        return toks;
    };
    const auto p_req = mk_toks(5000, 3, 4000);
    const std::vector<int> want_toks = fresh_tokens(p_req);
    CHECK(want_toks.size() == 8, "T3 fresh engine emitted 8 tokens");

    /* T3-A: slot 0 holds 1000 local reuse; shared start 4000; unpark WRITES slot (pos=4000, garbage toks) then returns false.
     * Expected: reuse 0, family got slot_reset, unpark calls == 1 (no second try in first_step), token row == fresh engine. */
    {
        ToyFam tf; tf.init(2); tf.state_logits = true;
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 8192; sc.chunk = 8192;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 8192);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 7; kc.pfx_tail = 1; kc.pfx_floor = 1024;
        std::string why;
        CHECK(keep.init(kc, &why), "T3-A keep init");
        bool corrupt_fail = false;
        int unpark_calls = 0;
        sv::ParkPort pp = tf.make_park_port();
        auto orig_unpark = pp.unpark;
        pp.unpark = [&](int slot, int n, sv::ParkedState& st) -> bool {
            ++unpark_calls;
            if (corrupt_fail) {
                /* Mutate slot state BEFORE failing (Contract P: false => undefined slot state). */
                tf.pos[static_cast<size_t>(slot)] = n;
                tf.toks[static_cast<size_t>(slot)].assign(static_cast<size_t>(n), 999999);
                return false;
            }
            return orig_unpark(slot, n, st);
        };
        sv::ParkConfig pcfg;
        keep.park.start(pp, pcfg, nullptr, lg);
        keep.bind_park_share(2, 64ull << 20);
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        const auto p_seed = mk_toks(4200, 1, 4000);
        run_req(cmd, slots, step, keep, "GEN 1 shared=4000 " + join_ids(p_seed));
        const auto p_loc = mk_toks(1000, 2, 1000);
        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_loc));

        corrupt_fail = true;
        unpark_calls = 0;
        const int resets_before = tf.reset_calls;
        std::vector<int> got_toks;
        const int r = run_req_toks(cmd, slots, step, keep, out, "GEN 8 " + join_ids(p_req), got_toks);
        CHECK(r == 0, ("T3-A expected reuse 0 after destructive unpark failure, got " + std::to_string(r)).c_str());
        CHECK(tf.reset_calls > resets_before, "T3-A family must get slot_reset after unpark failure");
        CHECK(unpark_calls == 1, ("T3-A expected 1 unpark call (no retry in first_step), got " + std::to_string(unpark_calls)).c_str());
        CHECK(got_toks == want_toks, "T3-A token row must equal fresh engine");
        std::fclose(out); std::fclose(lg);
    }

    /* T3-B: can_unpark says no for slot 0 (yes for slot 1).
     * Expected: slot 0 keeps reuse 1000, unpark calls == 0, entry stays in store, slot 1 takes 4000. */
    {
        ToyFam tf; tf.init(2);
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 8192; sc.chunk = 8192;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 8192);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 7; kc.pfx_tail = 1; kc.pfx_floor = 1024;
        std::string why;
        CHECK(keep.init(kc, &why), "T3-B keep init");
        int unpark_calls = 0;
        sv::ParkPort pp = tf.make_park_port();
        auto orig_unpark = pp.unpark;
        pp.can_unpark = [](int slot, int, const sv::ParkedState&) -> bool { return slot != 0; };
        pp.unpark = [&](int slot, int n, sv::ParkedState& st) -> bool {
            ++unpark_calls;
            return orig_unpark(slot, n, st);
        };
        sv::ParkConfig pcfg;
        keep.park.start(pp, pcfg, nullptr, lg);
        keep.bind_park_share(2, 64ull << 20);
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        const auto p_seed = mk_toks(4200, 1, 4000);
        run_req(cmd, slots, step, keep, "GEN 1 shared=4000 " + join_ids(p_seed));
        const auto p_loc = mk_toks(1000, 2, 1000);
        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_loc));

        unpark_calls = 0;
        const int r0 = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_req));
        CHECK(r0 == 1000, ("T3-B slot 0 with can_unpark=false must keep reuse 1000, got " + std::to_string(r0)).c_str());
        CHECK(unpark_calls == 0, ("T3-B slot 0 must make 0 unpark calls, got " + std::to_string(unpark_calls)).c_str());
        CHECK(keep.park.shared_count() == 1, "T3-B shared entry must remain in store");

        /* Request on slot 1 (where can_unpark says yes) takes the 4000 shared start */
        CHECK(cmd.handle("BGEN 1 1 " + join_ids(p_req)), "T3-B BGEN slot 1");
        int r1 = -1;
        for (int it = 0; it < 2000 && slots.count_active() > 0; ++it) {
            int sole = -1;
            const int na = slots.count_active(&sole);
            keep.first_step(slots, na, sole);
            if (r1 < 0 && slots[1].active) r1 = slots[1].reused_tokens;
            CHECK(step.run_pass(slots, na) == 0, "T3-B slot 1 step");
        }
        CHECK(r1 == 4000, ("T3-B slot 1 with can_unpark=true must take 4000, got " + std::to_string(r1)).c_str());
        CHECK(unpark_calls == 1, ("T3-B slot 1 must make 1 unpark call, got " + std::to_string(unpark_calls)).c_str());
        std::fclose(out); std::fclose(lg);
    }

    /* T3-C: first_step on an empty slot; unpark WRITES slot then returns false.
     * Expected: family got slot_reset, reuse 0, token row == fresh engine. */
    {
        ToyFam tf; tf.init(2); tf.state_logits = true;
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 8192; sc.chunk = 8192;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 8192);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 7; kc.pfx_tail = 1; kc.pfx_floor = 1024;
        std::string why;
        CHECK(keep.init(kc, &why), "T3-C keep init");
        bool corrupt_fail = false;
        int unpark_calls = 0;
        sv::ParkPort pp = tf.make_park_port();
        auto orig_unpark = pp.unpark;
        pp.unpark = [&](int slot, int n, sv::ParkedState& st) -> bool {
            ++unpark_calls;
            if (corrupt_fail) {
                tf.pos[static_cast<size_t>(slot)] = n;
                tf.toks[static_cast<size_t>(slot)].assign(static_cast<size_t>(n), 888888);
                return false;
            }
            return orig_unpark(slot, n, st);
        };
        sv::ParkConfig pcfg;
        keep.park.start(pp, pcfg, nullptr, lg);
        keep.bind_park_share(2, 64ull << 20);
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        const auto p_seed = mk_toks(4200, 1, 4000);
        run_req(cmd, slots, step, keep, "GEN 1 shared=4000 " + join_ids(p_seed));
        /* Put an unrelated prompt in slot 0 so best_local == 0 -> reuse resets slot 0 and defers adopt to first_step. */
        const auto p_unrel = mk_toks(64, 9, 0);
        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_unrel));

        corrupt_fail = true;
        unpark_calls = 0;
        const int resets_before = tf.reset_calls;
        std::vector<int> got_toks;
        const int r = run_req_toks(cmd, slots, step, keep, out, "GEN 8 " + join_ids(p_req), got_toks);
        CHECK(r == 0, ("T3-C expected reuse 0 after first_step unpark failure, got " + std::to_string(r)).c_str());
        /* reuse() calls reset_slot once (best_local==0); first_step() must call reset_slot a second time after unpark fails! */
        CHECK(tf.reset_calls >= resets_before + 2, ("T3-C first_step must call slot_reset after unpark failure, resets=" + std::to_string(tf.reset_calls - resets_before)).c_str());
        CHECK(unpark_calls == 1, ("T3-C expected 1 unpark call, got " + std::to_string(unpark_calls)).c_str());
        CHECK(got_toks == want_toks, "T3-C token row must equal fresh engine");
        std::fclose(out); std::fclose(lg);
    }
}

/* ---- T2: Contract G — gates.adjust is stateful, called ONCE per request in reuse with slot-source reuse only, never with a shared start ---- */
static void test_t2() {
    g_case = "T2";
    /* T2-A1 (ToyParkPort): slot 0 holds 1000, store holds 4000, gate is min(u, 3000).
     * Expected: reuse 1000, gate calls 1, unpark calls 0, toy slot at position 1000 before read goes on. */
    {
        ToyFam tf; tf.init(2);
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 8192; sc.chunk = 8192;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 8192);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 7; kc.pfx_tail = 1; kc.pfx_floor = 1024;
        std::string why;
        CHECK(keep.init(kc, &why), "T2-A1 keep init");
        int unpark_calls = 0;
        sv::ParkPort pp = tf.make_park_port();
        auto orig_unpark = pp.unpark;
        pp.unpark = [&](int slot, int n, sv::ParkedState& st) -> bool {
            ++unpark_calls;
            return orig_unpark(slot, n, st);
        };
        sv::ParkConfig pcfg;
        keep.park.start(pp, pcfg, nullptr, lg);
        keep.bind_park_share(2, 64ull << 20);
        int pos_at_start = -1;
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) {
            pos_at_start = tf.pos[static_cast<size_t>(r.slot)];
            keep.started(r, n);
        };
        step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        const auto p_seed = mk_toks(4200, 1, 4000);
        run_req(cmd, slots, step, keep, "GEN 1 shared=4000 " + join_ids(p_seed));
        const auto p_loc = mk_toks(1000, 2, 1000);
        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_loc));

        int gate_calls = 0;
        keep.gates.adjust = [&](sv::Req&, int u) { ++gate_calls; return std::min(u, 3000); };
        unpark_calls = 0;
        pos_at_start = -1;
        const auto p_req = mk_toks(5000, 3, 4000);
        const int r = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_req));
        CHECK(r == 1000, ("T2-A1 expected reuse 1000 (not 3000), got " + std::to_string(r)).c_str());
        CHECK(gate_calls == 1, ("T2-A1 expected 1 gate call, got " + std::to_string(gate_calls)).c_str());
        CHECK(unpark_calls == 0, ("T2-A1 expected 0 unpark calls, got " + std::to_string(unpark_calls)).c_str());
        CHECK(pos_at_start == 1000, ("T2-A1 expected toy slot at pos 1000 before read, got " + std::to_string(pos_at_start)).c_str());
        std::fclose(out); std::fclose(lg);
    }

    /* T2-A2 (SessionMem paged): slot 0 holds 500, store holds 1024, gate is min(u, 768).
     * Expected: reuse 500, gate calls 1, mem.len(0) == 500 before read goes on, shared_tokens(0) == 0. */
    {
        ToyFam tf; tf.init(2);
        tf.fam.save_inside = nullptr;
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 4096; sc.chunk = 512;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 4096);
        sv::Keep keep(slots, &tf.fam, out, lg);
        strata::one::SessionMem mem;
        strata::one::SessionMem::Cfg mc;
        mc.align = 256; for (int f = 0; f < 4; ++f) mc.pos_b[f] = 16;
        mc.max_slots = 2; mc.room_b = int64_t(1) << 24; mc.fmt = 0; mc.dev_fmt = -1; mc.min_ctx = 0;
        mc.prefix_on = true; mc.pfx_floor = 512; mc.pfx_tail = 2; mc.pfx_keep_max = 8; mc.pfx_budget_b = int64_t(1) << 24; mc.engine = "toy";
        std::string why;
        CHECK(mem.init(mc, &why) && mem.open_slot(0, 4096, &why) && mem.open_slot(1, 4096, &why), "T2-A2 mem init");
        sv::KeepConfig kc; kc.ckpt_min_prompt = 0; kc.ckpt_slots = 1; kc.pfx_step = 256; kc.pfx_rungs = 4; kc.pfx_tail = 2; kc.pfx_floor = 512;
        CHECK(keep.init(kc, &why), "T2-A2 keep init");
        keep.bind_mem(mem, 4096);
        step.mem = &mem;
        int64_t len_at_start = -1, shared_at_start = -1;
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) {
            len_at_start = mem.len(r.slot);
            shared_at_start = mem.shared_tokens(r.slot);
            keep.started(r, n);
        };
        step.hooks.read_take = [&](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        const auto p_seed = mk_toks(1100, 1, 1024);
        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_seed));
        const auto p_loc = mk_toks(500, 2, 500);
        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_loc));

        int gate_calls = 0;
        keep.gates.adjust = [&](sv::Req&, int u) { ++gate_calls; return std::min(u, 768); };
        len_at_start = -1; shared_at_start = -1;
        const auto p_req = mk_toks(1500, 3, 1024);
        const int r = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_req));
        CHECK(r == 500, ("T2-A2 paged expected reuse 500 (not 768), got " + std::to_string(r)).c_str());
        CHECK(gate_calls == 1, ("T2-A2 paged expected 1 gate call, got " + std::to_string(gate_calls)).c_str());
        CHECK(len_at_start == 500, ("T2-A2 paged expected mem.len(0)==500 before read, got " + std::to_string(len_at_start)).c_str());
        CHECK(shared_at_start == 0, ("T2-A2 paged expected mem.shared_tokens(0)==0 before read, got " + std::to_string(shared_at_start)).c_str());
        CHECK(mem.audit(&why), ("T2-A2 mem.audit failed: " + why).c_str());
        std::fclose(out); std::fclose(lg);
    }

    /* T2-B: empty slot; store holds 4000; stateful gate (call 1 returns u, later calls return 0).
     * Expected: reuse 4000 after first_step; gate calls == 1. */
    {
        ToyFam tf; tf.init(2);
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 8192; sc.chunk = 8192;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 8192);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc; kc.ckpt_min_prompt = 2; kc.ckpt_slots = 7; kc.pfx_tail = 1; kc.pfx_floor = 1024;
        std::string why;
        CHECK(keep.init(kc, &why), "T2-B keep init");
        sv::ParkConfig pcfg;
        keep.park.start(tf.make_park_port(), pcfg, nullptr, lg);
        keep.bind_park_share(2, 64ull << 20);
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        const auto p_seed = mk_toks(4200, 1, 4000);
        run_req(cmd, slots, step, keep, "GEN 1 shared=4000 " + join_ids(p_seed));
        /* Empty/unrelated slot 0 */
        const auto p_unrel = mk_toks(64, 9, 0);
        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_unrel));

        int gate_calls = 0;
        keep.gates.adjust = [&](sv::Req&, int u) {
            ++gate_calls;
            return gate_calls == 1 ? u : 0;
        };
        const auto p_req = mk_toks(5000, 3, 4000);
        const int r = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_req));
        CHECK(r == 4000, ("T2-B expected reuse 4000 after first_step, got " + std::to_string(r)).c_str());
        CHECK(gate_calls == 1, ("T2-B expected 1 gate call (stateful gate must not be called twice), got " + std::to_string(gate_calls)).c_str());
        std::fclose(out); std::fclose(lg);
    }
}

/* ---- FIX-KEEP-LADDER-N4 Test 1 (cut8): single-candidate automatic ladder + collapse on first adoption + named shared= preservation ---- */
static void test_fix_cut8_ladder() {
    g_case = "FIX-CUT8";

    auto make_tracked = [](ToyFam& tf, int& park_calls, int& unpark_calls, int& live_imgs, size_t& live_bytes) {
        struct TrackedParked : sv::ParkedState {
            std::unique_ptr<sv::ParkedState> inner;
            int* imgs = nullptr;
            size_t* bytes_tot = nullptr;
            size_t sz = 0;
            TrackedParked(std::unique_ptr<sv::ParkedState> in, int* i, size_t* b)
                : inner(std::move(in)), imgs(i), bytes_tot(b), sz(inner ? inner->bytes() : 0) {
                if (imgs) ++(*imgs);
                if (bytes_tot) *bytes_tot += sz;
            }
            ~TrackedParked() override {
                if (imgs) --(*imgs);
                if (bytes_tot) *bytes_tot -= sz;
            }
            size_t bytes() const override { return sz; }
            bool serialize(std::vector<uint8_t>& o) const override { return inner && inner->serialize(o); }
            std::unique_ptr<sv::ParkedState> clone() const override {
                return std::unique_ptr<sv::ParkedState>(new TrackedParked(inner ? inner->clone() : nullptr, imgs, bytes_tot));
            }
        };
        sv::ParkPort pp = tf.make_park_port();
        auto orig_park = pp.park;
        auto orig_unpark = pp.unpark;
        pp.park = [&, orig_park](int slot, int n) -> std::unique_ptr<sv::ParkedState> {
            ++park_calls;
            auto in = orig_park(slot, n);
            if (!in) return nullptr;
            return std::unique_ptr<sv::ParkedState>(new TrackedParked(std::move(in), &live_imgs, &live_bytes));
        };
        pp.unpark = [&, orig_unpark](int slot, int n, sv::ParkedState& st) -> bool {
            ++unpark_calls;
            auto* tp = dynamic_cast<TrackedParked*>(&st);
            return tp && tp->inner && orig_unpark(slot, n, *tp->inner);
        };
        return pp;
    };

    /* Subcase A: cut8 exact 16-rung cap (req 0 -> disjoint req 1 -> matching req 2 -> disjoint req 3) */
    {
        int park_calls = 0, unpark_calls = 0, live_imgs = 0;
        size_t live_bytes = 0;
        ToyFam tf; tf.init(2);
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 16384; sc.chunk = 512;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 16384);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc;
        kc.ckpt_min_prompt = 999999; kc.ckpt_slots = 1;
        kc.pfx_step = 512; kc.pfx_keep_max = 16; kc.pfx_rungs = 16; kc.pfx_floor = 512; kc.pfx_tail = 1;
        std::string why;
        CHECK(keep.init(kc, &why), "CUT8-A keep init");
        sv::ParkConfig pcfg;
        keep.park.start(make_tracked(tf, park_calls, unpark_calls, live_imgs, live_bytes), pcfg, nullptr, lg);
        keep.bind_park_share(16, 64ull << 20);
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
        step.hooks.read_take = [&](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        const auto p0 = mk_toks(14000, 1, 6656);
        const auto p1 = mk_toks(10000, 2, 0);
        const auto p2 = mk_toks(14800, 3, 6656);
        const auto p3 = mk_toks(14800, 4, 0);

        const int r0 = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p0));
        CHECK(r0 == 0, ("CUT8-A req0 expected reuse 0, got " + std::to_string(r0)).c_str());
        CHECK(park_calls == 16, ("CUT8-A req0 expected 16 rung saves, got " + std::to_string(park_calls)).c_str());
        CHECK(keep.park.shared_count() == 16, ("CUT8-A req0 shared_count expected 16, got " + std::to_string(keep.park.shared_count())).c_str());
        CHECK(live_imgs == 16, ("CUT8-A req0 live_imgs expected 16, got " + std::to_string(live_imgs)).c_str());

        const int r1 = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p1));
        CHECK(r1 == 0, ("CUT8-A req1 expected reuse 0, got " + std::to_string(r1)).c_str());
        CHECK(park_calls == 16, ("CUT8-A req1 must save 0 rungs, got " + std::to_string(park_calls - 16)).c_str());
        CHECK(keep.park.shared_count() == 16, ("CUT8-A req1 shared_count expected 16, got " + std::to_string(keep.park.shared_count())).c_str());
        CHECK(live_imgs == 16, ("CUT8-A req1 live_imgs expected 16, got " + std::to_string(live_imgs)).c_str());

        const int r2 = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p2));
        CHECK(r2 == 6656, ("CUT8-A req2 expected reuse 6656, got " + std::to_string(r2)).c_str());
        CHECK(unpark_calls == 1, ("CUT8-A req2 expected 1 unpark, got " + std::to_string(unpark_calls)).c_str());
        CHECK(keep.park.shared_count() == 1, ("CUT8-A req2 collapse expected shared_count 1, got " + std::to_string(keep.park.shared_count())).c_str());
        CHECK(live_imgs == 1, ("CUT8-A req2 collapse expected live_imgs 1, got " + std::to_string(live_imgs)).c_str());
        CHECK(live_bytes == static_cast<size_t>(6656 * 4), ("CUT8-A req2 live_bytes leaked: " + std::to_string(live_bytes)).c_str());

        const int r3 = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p3));
        CHECK(r3 == 0, ("CUT8-A req3 expected reuse 0, got " + std::to_string(r3)).c_str());
        CHECK(park_calls == 16 && live_imgs == 1, "CUT8-A req3 must not start new ladder after adoption");

        std::fflush(lg);
        std::rewind(lg);
        std::string logs;
        char buf[512];
        while (std::fgets(buf, sizeof(buf), lg)) logs += buf;
        CHECK(logs.find("VICTIM") == std::string::npos, "CUT8-A must have 0 VICTIM evictions");
        std::fclose(out); std::fclose(lg);
    }

    /* Subcase B: user-named shared= entry survives automatic ladder collapse and stays adoptable */
    {
        int park_calls = 0, unpark_calls = 0, live_imgs = 0;
        size_t live_bytes = 0;
        ToyFam tf; tf.init(2);
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 16384; sc.chunk = 512;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 16384);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc;
        kc.ckpt_min_prompt = 999999; kc.ckpt_slots = 1;
        kc.pfx_step = 512; kc.pfx_keep_max = 17; kc.pfx_rungs = 16; kc.pfx_floor = 512; kc.pfx_tail = 1;
        std::string why;
        CHECK(keep.init(kc, &why), "CUT8-B keep init");
        sv::ParkConfig pcfg;
        keep.park.start(make_tracked(tf, park_calls, unpark_calls, live_imgs, live_bytes), pcfg, nullptr, lg);
        keep.bind_park_share(17, 64ull << 20);
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
        step.hooks.read_take = [&](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

        std::vector<int32_t> p_named(600);
        for (int i = 0; i < 600; ++i) p_named[static_cast<size_t>(i)] = 9000000 + i;
        std::vector<int32_t> p_named_req(900);
        for (int i = 0; i < 900; ++i) p_named_req[static_cast<size_t>(i)] = (i < 512) ? (9000000 + i) : (9100000 + i);
        const auto p0 = mk_toks(14000, 1, 6656);
        const auto p1 = mk_toks(10000, 2, 0);
        const auto p2 = mk_toks(14800, 3, 6656);

        run_req(cmd, slots, step, keep, "GEN 1 shared=512 " + join_ids(p_named));
        CHECK(keep.park.shared_count() == 1 && live_imgs == 1, "CUT8-B named shared=512 stored");

        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p0));
        CHECK(keep.park.shared_count() == 17 && live_imgs == 17,
              ("CUT8-B expected 17 (1 named + 16 ladder), got " + std::to_string(keep.park.shared_count())).c_str());

        run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p1));
        CHECK(keep.park.shared_count() == 17 && live_imgs == 17, "CUT8-B disjoint req1 saves 0 rungs");

        const int r2 = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p2));
        CHECK(r2 == 6656, ("CUT8-B req2 expected reuse 6656, got " + std::to_string(r2)).c_str());
        CHECK(keep.park.shared_count() == 2, ("CUT8-B collapse expected 2 (6656 + named 512), got " + std::to_string(keep.park.shared_count())).c_str());
        CHECK(live_imgs == 2, ("CUT8-B collapse expected live_imgs 2, got " + std::to_string(live_imgs)).c_str());
        CHECK(live_bytes == static_cast<size_t>((512 + 6656) * 4),
              ("CUT8-B live_bytes expected " + std::to_string((512 + 6656) * 4) + ", got " + std::to_string(live_bytes)).c_str());

        const int rn = run_req(cmd, slots, step, keep, "GEN 1 " + join_ids(p_named_req));
        CHECK(rn == 512, ("CUT8-B named shared=512 must still adopt after collapse, got " + std::to_string(rn)).c_str());
        std::fclose(out); std::fclose(lg);
    }
}

/* ---- FIX-KEEP-LADDER-N4 Test 2 (n4): concurrent_adopt_=false prevents early race clear on pfx_pending & concurrent unpark ---- */
static void test_fix_n4_concurrent_adopt() {
    g_case = "FIX-N4";
    int park_calls = 0, unpark_calls = 0;
    ToyFam tf; tf.init(4);
    std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
    sv::Slots slots(4, 42);
    sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 16384; sc.chunk = 512;
    sv::Step step(&tf.fam, out, lg, sc);
    sv::Commands cmd(slots, &tf.fam, out, lg, 16384);
    sv::Keep keep(slots, &tf.fam, out, lg);
    sv::KeepConfig kc;
    kc.ckpt_min_prompt = 999999; kc.ckpt_slots = 1;
    kc.pfx_step = 512; kc.pfx_keep_max = 16; kc.pfx_rungs = 16; kc.pfx_floor = 512; kc.pfx_tail = 1;
    std::string why;
    CHECK(keep.init(kc, &why), "N4 keep init");
    sv::ParkPort pp = tf.make_park_port();
    auto orig_park = pp.park;
    auto orig_unpark = pp.unpark;
    pp.park = [&](int slot, int n) -> std::unique_ptr<sv::ParkedState> {
        ++park_calls;
        return orig_park(slot, n);
    };
    pp.unpark = [&](int slot, int n, sv::ParkedState& st) -> bool {
        ++unpark_calls;
        return orig_unpark(slot, n, st);
    };
    sv::ParkConfig pcfg;
    keep.park.start(pp, pcfg, nullptr, lg);
    keep.bind_park_share(16, 64ull << 20);
    cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
    cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
    step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
    step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
    step.hooks.read_take = [&](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
    step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };

    const auto p_sys = mk_toks(6775, 1, 6656);
    const std::string ids_sys = join_ids(p_sys);
    for (int s = 0; s < 4; ++s) {
        CHECK(cmd.handle("BGEN " + std::to_string(s) + " 1 " + ids_sys), ("N4 BGEN phase1 slot " + std::to_string(s)).c_str());
    }
    int sole = -1;
    CHECK(slots.count_active(&sole) == 4 && sole == 3, "N4 phase1 4 active slots");
    for (int s = 0; s < 4; ++s) CHECK(slots[s].pfx_pending, "N4 phase1 initial pfx_pending true");

    /* With n_active==4, first_step must be a no-op and preserve pfx_pending on slots 0..3. */
    keep.first_step(slots, 4, -1);
    for (int s = 0; s < 4; ++s) {
        CHECK(slots[s].pfx_pending, ("N4 phase1 slot " + std::to_string(s) + " pfx_pending cleared early at n_active=4").c_str());
    }

    /* Narrow scheduler turn to slot 0 while slots 1..3 remain pending; slot 0 finishes and saves 13 rungs (512..6656). */
    for (int s = 1; s < 4; ++s) slots[s].active = false;
    for (int it = 0; it < 2000 && slots.count_active() > 0; ++it) {
        sole = -1;
        const int na = slots.count_active(&sole);
        keep.first_step(slots, na, sole);
        CHECK(step.run_pass(slots, na) == 0, "N4 slot 0 run_pass");
    }
    CHECK(park_calls == 13 && keep.park.shared_count() == 13,
          ("N4 slot 0 expected 13 rungs, got park=" + std::to_string(park_calls) + " shared=" + std::to_string(keep.park.shared_count())).c_str());
    for (int s = 1; s < 4; ++s) {
        CHECK(slots[s].pfx_pending, ("N4 slot " + std::to_string(s) + " lost pfx_pending while waiting").c_str());
    }

    /* Narrow to slot 3 (n_active=1, sole=3); slot 3 must adopt 6656 and collapse the ladder. */
    slots[3].active = true;
    sole = -1;
    CHECK(slots.count_active(&sole) == 1 && sole == 3, "N4 sole=3");
    keep.first_step(slots, 1, 3);
    CHECK(slots[3].reused_tokens == 6656,
          ("N4 slot 3 expected reuse 6656 from slot 0 ladder, got " + std::to_string(slots[3].reused_tokens)).c_str());
    CHECK(unpark_calls == 1 && keep.park.shared_count() == 1, "N4 slot 3 collapse to 1 rung");

    /* Run remaining queued slots 3, 1, 2 to idle cleanly. */
    for (int it = 0; it < 2000 && slots.count_active() > 0; ++it) {
        sole = -1;
        const int na = slots.count_active(&sole);
        keep.first_step(slots, na, sole);
        CHECK(step.run_pass(slots, na) == 0, "N4 slot 3 finish");
    }
    for (int s = 1; s <= 2; ++s) {
        slots[s].active = true;
        for (int it = 0; it < 2000 && slots.count_active() > 0; ++it) {
            sole = -1;
            const int na = slots.count_active(&sole);
            keep.first_step(slots, na, sole);
            CHECK(step.run_pass(slots, na) == 0, "N4 remaining slot finish");
        }
        CHECK(slots[s].reused_tokens == 6656, ("N4 slot " + std::to_string(s) + " delayed adopt 6656").c_str());
    }

    /* Phase 2 (K=2 read-first barrier): activate 4 new requests sharing 6656; first_step(4,-1) must NOT unpark. */
    unpark_calls = 0;
    for (int s = 0; s < 4; ++s) {
        const auto pw = mk_toks(6775, 10 + s, 6656);
        CHECK(cmd.handle("BGEN " + std::to_string(s) + " 1 " + join_ids(pw)), ("N4 BGEN phase2 slot " + std::to_string(s)).c_str());
    }
    keep.first_step(slots, 4, -1);
    CHECK(unpark_calls == 0, ("N4 phase2 expected 0 unpark calls when n_active=4, got " + std::to_string(unpark_calls)).c_str());
    for (int s = 0; s < 4; ++s) CHECK(slots[s].pfx_pending && slots[s].reused_tokens == 0, "N4 phase2 pfx_pending preserved at n_active=4");

    /* Narrow to read_slot = 2 -> unpark runs and adopts 6656. */
    slots[0].active = false; slots[1].active = false; slots[3].active = false;
    keep.first_step(slots, 1, 2);
    CHECK(unpark_calls == 1, ("N4 phase2 expected 1 unpark on read_slot=2, got " + std::to_string(unpark_calls)).c_str());
    CHECK(slots[2].reused_tokens == 6656 && !slots[2].pfx_pending,
          ("N4 phase2 read_slot=2 expected reuse 6656, got " + std::to_string(slots[2].reused_tokens)).c_str());
    std::fclose(out); std::fclose(lg);
}

/* ---- FIX-G4B-LOCK-KEEP: bind_park_share sets concurrent_adopt_ = (cfg.pfx_step == 0) ---- */
static void test_fix_concurrent_adopt_scope() {
    g_case = "FIX-CONC-SCOPE";
    for (int step_val : {0, 512}) {
        int unpark_calls = 0;
        ToyFam tf; tf.init(2);
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc; sc.vocab = tf.vocab; sc.max_ctx = 16384; sc.chunk = 512;
        sv::Step step(&tf.fam, out, lg, sc);
        sv::Commands cmd(slots, &tf.fam, out, lg, 16384);
        sv::Keep keep(slots, &tf.fam, out, lg);
        sv::KeepConfig kc;
        kc.ckpt_min_prompt = 999999; kc.ckpt_slots = 1;
        kc.pfx_step = step_val; kc.pfx_keep_max = 4; kc.pfx_rungs = (step_val > 0 ? 16 : 0); kc.pfx_floor = 512; kc.pfx_tail = 1;
        std::string why;
        CHECK(keep.init(kc, &why), "CONC-SCOPE keep init");
        sv::ParkPort pp = tf.make_park_port();
        auto orig_unpark = pp.unpark;
        pp.unpark = [&](int slot, int n, sv::ParkedState& st) -> bool {
            ++unpark_calls;
            return orig_unpark(slot, n, st);
        };
        sv::ParkConfig pcfg;
        keep.park.start(pp, pcfg, nullptr, lg);
        keep.bind_park_share(4, 64ull << 20);
        cmd.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&](sv::Req& r, int n) { keep.started(r, n); };
        step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.ckpt_save_inside = [&](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
        step.hooks.read_take = [&](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
        step.hooks.read_fed = [&](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };
        /* Seed one explicit shared start of 1024 tokens via real shared=1024 path. */
        const auto p_seed = mk_toks(1152, 1, 1024);
        run_req(cmd, slots, step, keep, "GEN 1 shared=1024 " + join_ids(p_seed));
        CHECK(keep.park.shared_count() == 1, "CONC-SCOPE seed shared=1024 stored");
        /* Submit 2 concurrent requests sharing that 1024-token prefix. */
        const auto p0 = mk_toks(1152, 11, 1024);
        const auto p1 = mk_toks(1152, 22, 1024);
        CHECK(cmd.handle("BGEN 0 1 " + join_ids(p0)), "CONC-SCOPE req0 BGEN");
        CHECK(cmd.handle("BGEN 1 1 " + join_ids(p1)), "CONC-SCOPE req1 BGEN");
        /* Force pfx_pending path (as when prepare() sees 0 local reuse) to test first_step(slots, 2, -1) directly. */
        slots[0].pfx_pending = true; slots[0].prefill_pos = 0; slots[0].reused_tokens = 0;
        slots[1].pfx_pending = true; slots[1].prefill_pos = 0; slots[1].reused_tokens = 0;
        unpark_calls = 0;
        keep.first_step(slots, 2, -1);
        if (step_val == 0) {
            CHECK(unpark_calls == 2, ("CONC-SCOPE pfx_step=0 expected 2 concurrent unparks, got " + std::to_string(unpark_calls)).c_str());
            CHECK(slots[0].reused_tokens == 1024 && slots[1].reused_tokens == 1024, "CONC-SCOPE pfx_step=0 both slots adopted 1024");
        } else {
            CHECK(unpark_calls == 0, ("CONC-SCOPE pfx_step=512 expected 0 concurrent unparks, got " + std::to_string(unpark_calls)).c_str());
            CHECK(slots[0].pfx_pending && slots[1].pfx_pending, "CONC-SCOPE pfx_step=512 preserved pfx_pending");
        }
        std::fclose(out); std::fclose(lg);
    }
}

int main() {
    { const int sr[strata::one::sample::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64}; strata::one::sample::serve_rows_set(sr); }
    test_h1();
    test_h2();
    test_h3();
    test_h6();
    test_h4();
    test_m4();
    test_m1();
    test_m2();
    test_l2();
    test_m5();
    test_m3_proto();
    test_n2();
    test_n1();
    test_n3();
    test_n4();
    test_n5();
    test_n6();
    test_t1();
    test_t3();
    test_t2();
    test_fix_cut8_ladder();
    test_fix_n4_concurrent_adopt();
    test_fix_concurrent_adopt_scope();
    if (g_fail) { std::printf("keep_review_test: %d check(s) failed\n", g_fail); return 1; }
    std::printf("keep_review_test: all checks passed\n");
    return 0;
}
CPP

nice -n 19 g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer -D_GLIBCXX_ASSERTIONS \
    -Wall -Wextra -Werror -I "$C" -I "$E/src" -I "$E/include" \
    "$T/keep_review_test.cpp" -o "$T/keep_review_test" || fail "build failed"
"$T/keep_review_test" || fail "C++ tests failed"

# Source & data checks: M2, L2, H5/O-07.4, O-07.5, M3/O-08.1
python3 - "$E" <<'PY' || fail "source/data checks failed"
import re, sys
root = sys.argv[1]
bad = 0

main_src = open(root + "/src/one/one_main.cpp", encoding="utf-8").read()
wm_start = main_src.find("auto wire_model =")
wm_end = main_src.find("// The facts of the model", wm_start)
wm = main_src[wm_start:wm_end]
if "keep.clear_share();" not in wm:
    print("FAIL [M2]: wire_model in one_main.cpp does not call keep.clear_share() before rebinding")
    bad += 1

# H5 & O-07.4: single bind_park_share in one_main.cpp, zero duplicate call in ink_one_seam.h, and one_main respects keep.cfg.pfx_keep_max/budget_b
seam_src = open(root + "/src/inkling2/ink_one_seam.h", encoding="utf-8").read()
if "bind_park_share(" in seam_src:
    print("FAIL [H5/O-07.4]: ink_one_seam.h still duplicates keep.bind_park_share(")
    bad += 1
if "uint64_t(4096) << 20" in seam_src:
    print("FAIL [M3/O-08.1]: ink_one_seam.h still holds hardcoded 4096 << 20 budget constant")
    bad += 1
if "uint64_t(2048) << 20" in main_src:
    print("FAIL [M3/O-08.1]: one_main.cpp still holds hardcoded 2048 << 20 budget constant")
    bad += 1
if "R.n(R_PFX_KEEP_MAX) > 0" in wm and "keep.cfg.pfx_keep_max > 0" not in wm:
    print("FAIL [H5]: one_main.cpp checks R.n(R_PFX_KEEP_MAX) instead of keep.cfg.pfx_keep_max, overriding INK_ADL disablement")
    bad += 1
if "if (!e.paged && keep.share.keep" not in wm:
    print("FAIL [N5]: one_main.cpp must guard fallback read_take installation with !e.paged so paged prefix_on=false never gets limit_take")
    bad += 1

# M3 & O-08.1: no hardcoded rq.pin >= 256 in one_serve_keep.hpp; DeepSeek pair file holds pair.keep.pfx_pin_min 256
keep_src = open(root + "/src/one/core/one_serve_keep.hpp", encoding="utf-8").read()
if "rq.pin >= 256" in keep_src:
    print("FAIL [M3/O-08.1]: one_serve_keep.hpp still hardcodes rq.pin >= 256")
    bad += 1
ds_pair = open(root + "/data/one/pair-msi-stealth16-a1vig-ds.txt", encoding="utf-8").read()
if not re.search(r"^pair\.keep\.pfx_pin_min 256$", ds_pair, re.M):
    print("FAIL [M3/O-08.1]: pair-msi-stealth16-a1vig-ds.txt missing pair.keep.pfx_pin_min 256")
    bad += 1
ink_pair = open(root + "/data/one/pair-msi-stealth16-a1vig-ink.txt", encoding="utf-8").read()
if not re.search(r"^pair\.keep\.pfx_pin_min 1$", ink_pair, re.M):
    print("FAIL [N2]: pair-msi-stealth16-a1vig-ink.txt missing pair.keep.pfx_pin_min 1")
    bad += 1
q4_pair = open(root + "/data/one/pair-msi-stealth16-a1vig-q4.txt", encoding="utf-8").read()
if not re.search(r"^pair\.keep\.pfx_pin_min 256$", q4_pair, re.M):
    print("FAIL [N2]: pair-msi-stealth16-a1vig-q4.txt missing pair.keep.pfx_pin_min 256")
    bad += 1

# O-07.5 & N2: unused pfx_rung / pfx_choose / pfx_restore removed, and park_rung_ checks cur_hi != seq_len
be_h = open(root + "/src/inkling2/ink_backend.h", encoding="utf-8").read()
be_cu = open(root + "/src/inkling2/cuda/ink_cuda_backend.cu", encoding="utf-8").read()
for name in ("pfx_rung(", "pfx_choose(", "pfx_restore("):
    if name in be_h or name in be_cu:
        print(f"FAIL [O-07.5]: unused {name} still present in Inkling2 backend")
        bad += 1
if "if (cur_hi != seq_len) return nullptr;" not in be_cu:
    print("FAIL [N2]: InkCudaBackend::park_rung_ missing cur_hi != seq_len guard")
    bad += 1

# T3: InkCudaBackend::unpark_rung_ call order + pure const can_unpark_rung_ + mutation check
def extract_fn_body(src, sig):
    idx = src.find(sig)
    if idx < 0:
        return None
    brace = src.find("{", idx)
    if brace < 0:
        return None
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[brace + 1:i]
    return None

def check_unpark_order(src):
    errs = []
    can_body = extract_fn_body(src, "bool can_unpark_rung_(")
    if can_body is None:
        errs.append("missing can_unpark_rung_")
    else:
        stripped = re.sub(r"/\*.*?\*/", "", can_body, flags=re.S)
        stripped = "\n".join(line.split("//")[0] for line in stripped.splitlines())
        for forbid in ("reset_slot", "ensure_", "on_step", "_map(", "_bind(", "dps2_copy"):
            if forbid in stripped:
                errs.append(f"can_unpark_rung_ contains forbidden write call {forbid}")
    unp_body = extract_fn_body(src, "bool unpark_rung_(")
    if unp_body is None:
        errs.append("missing unpark_rung_")
    else:
        lines = unp_body.splitlines()
        def first_line(tok):
            for ln, s in enumerate(lines, 1):
                c = s.split("//")[0]
                if tok in c:
                    return ln
            return -1
        items = [
            ("can_unpark_rung_", first_line("can_unpark_rung_")),
            ("reset_slot(slot)", first_line("reset_slot(slot)")),
            ("msf2_map/dps2_map", max(first_line("msf2_map("), first_line("dps2_map("))),
            ("e2_->on_step", first_line("e2_->on_step")),
            ("ensure_global_kv_cap", first_line("ensure_global_kv_cap")),
            ("ensure_ctx_cap", first_line("ensure_ctx_cap")),
            ("dps2_copy(rp->im, 1", first_line("dps2_copy(rp->im, 1")),
        ]
        if first_line("msf2_map(") < 0 or first_line("dps2_map(") < 0:
            errs.append("unpark_rung_ missing msf2_map or dps2_map")
        prev_name, prev_ln = None, 0
        for name, ln in items:
            if ln < 0:
                errs.append(f"unpark_rung_ missing {name}")
            elif ln <= prev_ln:
                errs.append(f"unpark_rung_ order violated: {name} (line {ln}) not after {prev_name} (line {prev_ln})")
            else:
                prev_name, prev_ln = name, ln
    return errs

t3_errs = check_unpark_order(be_cu)
if t3_errs:
    print("FAIL [T3]: " + "; ".join(t3_errs))
    bad += 1
else:
    # Mutation check: moving ensure_global_kv_cap above e2_->on_step must fail check_unpark_order
    unp_idx = be_cu.find("bool unpark_rung_(")
    kv_line = "        if (!runner_->ensure_global_kv_cap(rp->im.hi)) return false;\n"
    e2_anchor = "        if (e2_ && msf2_pfx) e2_->on_step(rp->im.hi, 1);\n"
    tail = be_cu[unp_idx:]
    if kv_line not in tail or e2_anchor not in tail:
        print("FAIL [T3]: mutation setup failed (anchor lines not found)")
        bad += 1
    else:
        mut_cu = be_cu[:unp_idx] + tail.replace(kv_line, "", 1).replace(e2_anchor, kv_line + e2_anchor, 1)
        if not check_unpark_order(mut_cu):
            print("FAIL [T3]: mutation (ensure_global_kv_cap above on_step) was NOT caught")
            bad += 1

rp_src = open(root + "/tests/one/e2/reuse_parity.cpp", encoding="utf-8").read()
idx = rp_src.find("REPLAY [%s:park-off]:")
if idx < 0:
    print("FAIL [L2]: reuse_parity.cpp park-off format line missing")
    bad += 1

if bad:
    sys.exit(1)
PY

echo "PASS KEEP-REVIEW"
