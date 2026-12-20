#!/bin/bash
# TQ-HOLD.sh - unit U-TQ-HOLD: host test of the thinking budget hold=N:ID of the one serve loop. ASD-STE100.
# Files under test: engine/src/one/core/one_serve_step.hpp (the plain pass and the first token), one_serve_draft.hpp (the verify round, the fused step, the fused
# forest), one_proto.hpp (the key hold), one_serve_slots.hpp (the request row). Needs g++ only (no CUDA, no card). It prints PASS TQ-HOLD and exits 0. It runs in a few seconds.
#
# THE ORACLE is ref_run below. It is the REFERENCE contract of Strata, the server that the Python front implements, written again as a small function
# that does not call the code under test:
#   engine/include/strata/core/serve_stop_bound.hpp:50-58   slot_cap, slot_hold_emitted (the hold is ON until the token ID is emitted, then OFF for the rest of the request),
#                                                           slot_hold_reached (ON, produced >= N, and produced < max_new)
#   engine/src/program/generate.cpp:17222-17226             the order of the end of a slot: the hold state first, then stop, then length (produced >= max_new), then hold
#   engine/src/program/generate.cpp:18786-18794             the key: N > 0 and ID >= 0, else no hold (a key that cannot be read is ignored)
#   terminal/serve/test_thinking_hold.py:85-112             the same contract in the model of the front
# It is NOT the plain step of the core: the plain step of commit 17d74d6 differs from the reference (no state that remembers ID; hold before length). The plain step
# is only one of the paths that the oracle checks. The first version of this unit (U-DRAFT-HOLD, commit 1018e13) copied the plain step as its oracle: that was the fault.
#
# The toy model: the next token is (input token + 1) % 16, the end token is 15. The prompt 1,2,3 gives the tokens 4 .. 15 (12 tokens, the last one is the end token).
# The paths: P plain step (the first token at the end of the prompt read is in each of them: hold=1:ID), V the verify round of a port drafter (4 tokens in a window),
# W the same with a wrong draft (a window of 2 tokens), FL the fused step of a family that gives 4 tokens in a call and ignores the budget (a window that crosses the
# hold in the middle; the core may trim it with commit), FS the strict fused step of a family with no trim (the DeepSeek form: ds4_family.hpp:22-24 and :355, the round gives
# no verify window, so commit after it FAILS; the step keeps to budget->max_depth as ds4_one_seam.hpp:260 and :271 do), R the forest through the verify round (2 slots),
# FF the fused forest (2 slots; the family keeps to max_emit as the core checks).
# TEST HOOK: TQ_HOLD_CORE_DIR names a folder with another copy of the headers (a mutation test). Default: src/one/core.
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
C="${TQ_HOLD_CORE_DIR:-$S/src/one/core}"
O=$(mktemp -d "${TMPDIR:-/tmp}/tq_hold_test.XXXXXX")
trap 'rm -rf "$O"' EXIT
[ -f "$C/one_serve_draft.hpp" ] || { echo "FAIL TQ-HOLD: $C/one_serve_draft.hpp does not exist"; exit 1; }
cat > "$O/tq_hold_test.cpp" <<'EOT'
#include "one_serve_draft.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

namespace sv = strata::one::serve;
namespace sm = strata::one::sample;
namespace pr = strata::one::proto;
static int g_fail = 0, g_shown = 0, g_limit = 60;   /* the env TQ_HOLD_SHOW = the count of FAIL lines that the test prints (default 60) */
#define CHECK(c) do { if (!(c)) { ++g_fail; if (g_shown++ < g_limit) std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)
#define CHECKM(c, ...) do { if (!(c)) { ++g_fail; if (g_shown++ < g_limit) { std::printf("FAIL %s:%d %s | ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

static const int kV = 16;       /* the toy vocabulary */
static const int kStop = 15;    /* the end token */
static const uint64_t kSeed = 7001;

static std::string take(std::FILE* f) {
    std::fflush(f);
    long n = std::ftell(f);
    std::string s(static_cast<size_t>(n), '\0');
    std::rewind(f);
    if (n > 0 && std::fread(&s[0], 1, static_cast<size_t>(n), f) != static_cast<size_t>(n)) s.clear();
    std::rewind(f);
    if (ftruncate(fileno(f), 0) != 0) s.clear();
    return s;
}
static std::vector<std::string> split_lines(const std::string& s) {
    std::vector<std::string> v; std::istringstream is(s); std::string l;
    while (std::getline(is, l)) v.push_back(l);
    return v;
}
static std::vector<std::string> words(const std::string& s) {
    std::vector<std::string> v; std::istringstream is(s); std::string w;
    while (is >> w) v.push_back(w);
    return v;
}
static bool starts(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

/* ---- THE ORACLE: the reference contract (see the header of this file). It knows the toy rule and nothing of the code under test. ---- */
struct Ref { std::vector<int> toks; std::string reason; };
static Ref ref_run(int last_prompt_tok, int max_new, long long hold_n, long long hold_id) {
    Ref r;
    if (max_new == 0) { r.reason = "length"; return r; }   /* no token is emitted */
    bool on = hold_n > 0 && hold_id >= 0;                   /* slot_hold_from: N <= 0 or ID < 0: no hold */
    int x = last_prompt_tok;
    long long produced = 0;
    for (;;) {
        x = (x + 1) % kV;                                   /* the model */
        r.toks.push_back(x);
        ++produced;
        if (on && x == hold_id) on = false;                 /* slot_hold_emitted: first, before the end test */
        if (x == kStop) { r.reason = "stop"; break; }
        if (produced >= max_new) { r.reason = "length"; break; }
        if (on && produced >= hold_n) { r.reason = "hold"; break; }   /* slot_hold_reached: produced < max_new holds here */
    }
    return r;
}

/* ---- the toy family: the next token is (input + 1) % V as a peak in the logits row ---- */
struct Toy {
    int n_commit = 0, n_bad_commit = 0;
    int n_low_room = 0;           /* the calls of a fused step with no room for a draft (max_depth < 1, max_emit < 2): the core must run a plain pass then (kRoundMin) */
    std::vector<int> verify_rows; /* the rows of the verify window of each slot in each verify pass */
    std::vector<int> fused_depths;/* the max_depth of each call of the fused step */
    bool strict_commit = false;   /* true: commit has a window only after a verify row (ds4_family.hpp:355); a commit after a fused step FAILS */
    bool fused_strict = false;    /* true: the fused step keeps to budget->max_depth (ds4_one_seam.hpp:260 and :271); false: it gives 4 tokens and ignores the budget */
    bool window[8] = {false, false, false, false, false, false, false, false};
    std::vector<float> buf, tapbuf;
    std::vector<int32_t> tokv;
    std::vector<uint8_t> finv;
    const void* tp[1] = {nullptr};
};
static int toy_ok(strata_family*, const strata_one_facts*, char*, size_t) { return 0; }
static int toy_open(strata_family*, const strata_reader*, char*, size_t) { return 0; }
static void toy_close(strata_family*) {}
static const strata_fam_state* toy_spec(strata_family*, int* n) { *n = 0; return nullptr; }
static int toy_slot_open(strata_family*, int) { return 0; }
static void toy_slot_reset(strata_family*, int) {}
static int toy_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
    Toy* t = static_cast<Toy*>(f->self);
    for (bool& w : t->window) w = false;   /* a new pass drops the verify windows (ds4_family.hpp:214) */
    int nw = 0, nv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < b->n; ++i) {
        if (b->rows[i].want_logits) ++nw;
        if (b->rows[i].verify && b->rows[i].slot >= 0 && b->rows[i].slot < 8) { t->window[b->rows[i].slot] = true; ++nv[b->rows[i].slot]; }
    }
    for (int k = 0; k < 8; ++k) if (nv[k] > 0) t->verify_rows.push_back(nv[k]);
    t->buf.assign(static_cast<size_t>(nw) * kV, 0.0f);
    t->tokv.assign(static_cast<size_t>(nw), -1);
    t->finv.assign(static_cast<size_t>(nw), 1);
    int k = 0;
    for (int i = 0; i < b->n; ++i) {
        if (!b->rows[i].want_logits) continue;
        float* r = &t->buf[static_cast<size_t>(k) * kV];
        for (int v = 0; v < kV; ++v) r[v] = 0.1f * static_cast<float>(v);
        r[(b->rows[i].tok + 1) % kV] = 50.0f;
        ++k;
    }
    t->tapbuf.assign(static_cast<size_t>(b->n), 0.0f);
    for (int i = 0; i < b->n; ++i) t->tapbuf[static_cast<size_t>(i)] = static_cast<float>(i);
    t->tp[0] = t->tapbuf.data();
    std::memset(out, 0, sizeof *out);
    out->logits = t->buf.data();
    out->n_logits = nw;
    if (b->want_taps) { out->taps.n_taps = 1; out->taps.tap_width = 1; out->taps.ptrs = t->tp; }
    return 0;
}
static int toy_commit(strata_family* f, int slot, int) {
    Toy* t = static_cast<Toy*>(f->self);
    if (t->strict_commit && !t->window[slot]) { ++t->n_bad_commit; return -1; }   /* "slot N has no verify window" */
    t->window[slot] = false;
    ++t->n_commit;
    return 0;
}
static int toy_save(strata_family*, int, int64_t, void*) { return -1; }
static int toy_restore(strata_family*, int, int64_t, const void*) { return -1; }
/* the tokens after x: (x + 1) % V, and so on, at most `want`, up to and with the end token */
static int toy_chain(int32_t x, int want, int32_t* out) {
    int n = 0;
    while (n < want) { x = (x + 1) % kV; out[n++] = x; if (x == kStop) break; }
    return n;
}
static int toy_fused(strata_family* f, int slot, int32_t anchor, int64_t, const strata_dr_budget* b, int32_t* emit, int cap, int* n_emit, int* n_drafted) {
    Toy* t = static_cast<Toy*>(f->self);
    t->fused_depths.push_back(b->max_depth);
    if (b->max_depth < 1) ++t->n_low_room;
    const int want = t->fused_strict ? std::min(b->max_depth + 1, cap) : std::min(4, cap);
    *n_emit = toy_chain(anchor, want, emit);
    *n_drafted = *n_emit - 1;
    t->window[slot] = false;   /* the model keeps the whole window and sets no verify window (ds4_one_seam.hpp:250-282) */
    return 0;
}
static int toy_fused_forest(strata_family* f, strata_fam_fused* rows, int n, int* n_run) {
    Toy* t = static_cast<Toy*>(f->self);
    for (int i = 0; i < n; ++i) {
        if (rows[i].max_emit < 2) ++t->n_low_room;
        rows[i].n_emit = toy_chain(rows[i].anchor_tok, std::min(rows[i].max_emit, 4), rows[i].emit);   /* the family keeps to max_emit */
        rows[i].n_drafted = rows[i].n_emit - 1;
    }
    *n_run = n;
    return 0;
}
static strata_family make_toy(Toy* t) {
    strata_family f;
    std::memset(&f, 0, sizeof f);
    f.accepts = toy_ok; f.open = toy_open; f.close = toy_close; f.spec = toy_spec; f.slot_open = toy_slot_open;
    f.slot_reset = toy_slot_reset; f.step = toy_step; f.commit = toy_commit; f.save = toy_save; f.restore = toy_restore;
    f.self = t;
    return f;
}

/* ---- the toy drafter: a chain after the anchor a: the draft k is (a + k) % V; the draft number wrong_at is wrong ---- */
struct TD {
    int depth = 3, wrong_at = 0;
    strata_dr_needs needs;
    strata_drafter port;
};
static TD* td_of(strata_drafter* d) { return static_cast<TD*>(d->self); }
static int td_open(strata_drafter*, const strata_reader*, const strata_dr_target*, char*, size_t) { return 0; }
static int td_propose(strata_drafter* d, int, int32_t a, int64_t, const strata_dr_budget* b, strata_dr_tree* out) {
    TD* t = td_of(d);
    const int depth = std::min(t->depth, std::min(b->max_depth, out->cap - 1));
    if (depth < 1) return 0;
    out->n = 1 + depth;
    out->tok[0] = a; out->parent[0] = -1; out->depth[0] = 0; out->score[0] = 1.0f; out->src[0] = 0;
    for (int k = 1; k <= depth; ++k) {
        out->tok[k] = (a + k + (t->wrong_at == k ? 3 : 0)) % kV;
        out->parent[k] = static_cast<int16_t>(k - 1);
        out->depth[k] = static_cast<uint8_t>(k);
        out->score[k] = 0.9f;
        out->src[k] = 0;
    }
    return out->n;
}
static void td_observe(strata_drafter*, int, const strata_dr_taps*, int64_t, int) {}
static void td_result(strata_drafter*, int, const strata_dr_tree*, const int*, int) {}
static void td_reset(strata_drafter*, int) {}
static void td_close(strata_drafter*) {}
static void td_init(TD& t, int depth) {
    t.depth = depth;
    std::memset(&t.needs, 0, sizeof t.needs);
    t.needs.n_taps = 1;
    std::memset(&t.port, 0, sizeof t.port);
    t.port.needs = &t.needs; t.port.open = td_open; t.port.propose = td_propose; t.port.observe = td_observe; t.port.result = td_result;
    t.port.reset = td_reset; t.port.close = td_close; t.port.self = &t;
}

struct Rig {
    Toy toy;
    strata_family fam;
    std::FILE* out;
    std::FILE* log;
    sv::Slots slots;
    sv::Commands cmd;
    sv::Step step;
    sv::Draft draft;
    TD td;
    static sv::StepConfig mk(int ctx) {
        sv::StepConfig c;
        c.vocab = kV; c.max_ctx = ctx; c.chunk = 8; c.admit_min = 0; c.anti_loop = false;
        return c;
    }
    explicit Rig(int n_slots, int ctx = 64, bool with_dr = true)
        : fam(make_toy(&toy)), out(std::tmpfile()), log(std::tmpfile()), slots(n_slots, kSeed),
          cmd(slots, &fam, out, log, ctx), step(&fam, out, log, mk(ctx)), draft(step, &fam, out, log) {
        step.cfg.stop_ids = {kStop};
        draft.cfg.max_draft = 4; draft.cfg.head_tree = 8; draft.cfg.head_fused = 12; draft.cfg.forest = 0; draft.cfg.tap_elem_bytes = static_cast<int>(sizeof(float));
        draft.on = true;
        td_init(td, 3);
        if (with_dr) draft.add(&td.port);
    }
    ~Rig() { std::fclose(out); std::fclose(log); }
    /* One pass of the loop: the draft hook, then the plain pass when it says no (the order of Serve::run). */
    int pass() {
        int sole = -1;
        const int n = slots.count_active(&sole);
        const int r = draft.run(slots, n, sole);
        if (r == sv::kDraftNo) {
            const int pr_ = step.run_pass(slots, n);
            if (pr_ != 0) return 100 + pr_;
            draft.after_pass(slots, step.last_slots());
            return sv::kDraftNo;
        }
        return r;
    }
};

/* ---- one request in one slot (GEN), by path ---- */
enum Mode { M_P, M_V, M_W, M_FL, M_FS, kModes };
static const char* const kModeName[kModes] = {"plain", "verify", "verify-wrong", "fused-lenient", "fused-strict"};
struct R1 {
    bool ran = false;
    std::vector<int> toks;
    std::string reason;
    int generated = -1, cur_pos = -1, bad_commit = 0, low_room = 0;
    std::vector<int> verify_rows, fused_depths;
    bool active = true, done_last = false;
    long long rounds = 0, fused_rounds = 0;
    std::vector<int32_t> gen_ids, prefix;
};
static R1 run1(Mode m, const std::string& prompt, int max_new, const std::string& holdkey, int ctx = 64) {
    R1 e;
    Rig r(1, ctx, m == M_V || m == M_W);
    r.draft.on = (m != M_P);
    if (m == M_W) r.td.wrong_at = 2;
    if (m == M_FL || m == M_FS) { r.fam.fused_step = toy_fused; r.toy.fused_strict = (m == M_FS); r.toy.strict_commit = (m == M_FS); }
    if (!r.cmd.handle("GEN " + std::to_string(max_new) + " " + holdkey + prompt)) return e;
    e.ran = true;
    for (int i = 0; i < 60 && r.slots[0].active; ++i) {
        const int p = r.pass();
        CHECK(p == sv::kDraftNo || p == sv::kDraftDone);
        if (p != sv::kDraftNo && p != sv::kDraftDone) break;
    }
    const std::string all = take(r.out);
    const std::vector<std::string> ls = split_lines(all);
    for (const std::string& l : ls) if (starts(l, "T ")) e.toks.push_back(std::atoi(l.c_str() + 2));
    const std::vector<std::string> w = ls.empty() ? std::vector<std::string>() : words(ls.back());
    e.reason = (w.size() > 5 && w[0] == "DONE") ? w[5] : "-";   /* DONE <n> <prompt_len> <prompt_ms> <decode_ms> <reason> ... */
    e.done_last = !ls.empty() && starts(ls.back(), "DONE ");
    const sv::Req& q = r.slots[0];
    e.generated = q.generated; e.cur_pos = q.cur_pos; e.active = q.active; e.gen_ids = q.gen_ids; e.prefix = q.cached_prefix;
    e.rounds = r.draft.rounds; e.fused_rounds = r.draft.fused_rounds; e.bad_commit = r.toy.n_bad_commit;
    e.low_room = r.toy.n_low_room; e.verify_rows = r.toy.verify_rows; e.fused_depths = r.toy.fused_depths;
    return e;
}
static std::string hk(long long n, long long id) { return "hold=" + std::to_string(n) + ":" + std::to_string(id) + " "; }
static std::string toks_text(const std::vector<int>& v) { std::string s; for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]); return s; }

static long long g_drafted_runs[kModes];   /* the runs in which a drafted pass ran: the test does not pass by the plain pass alone */
static long long g_bad_commits = 0, g_cases = 0, g_low_room = 0;

/* One case in all paths. The oracle is the reference; the paths are also equal to each other (tokens, reason, count, position, the cached prefix). */
static void case1(const char* name, const std::string& prompt, int last_tok, int max_new, const std::string& holdkey, long long hn, long long hid) {
    const Ref ref = ref_run(last_tok, max_new, hn, hid);
    R1 base;
    for (int m = 0; m < kModes; ++m) {
        const R1 e = run1(static_cast<Mode>(m), prompt, max_new, holdkey);
        ++g_cases;
        if (!e.ran) { CHECKM(false, "%s: the line was refused", name); continue; }
        if (m == M_V || m == M_W) { if (e.rounds > 0) ++g_drafted_runs[m]; }
        if (m == M_FL || m == M_FS) { if (e.fused_rounds > 0) ++g_drafted_runs[m]; }
        g_bad_commits += e.bad_commit;
        g_low_room += e.low_room;
        CHECKM(e.toks == ref.toks && e.reason == ref.reason, "%s [%s] max_new=%d %s: got %s %s, the reference gives %s %s", name, kModeName[m], max_new, holdkey.c_str(),
               toks_text(e.toks).c_str(), e.reason.c_str(), toks_text(ref.toks).c_str(), ref.reason.c_str());
        CHECKM(e.generated == static_cast<int>(ref.toks.size()) && !e.active && e.done_last, "%s [%s]: generated %d active %d done_last %d", name, kModeName[m], e.generated, e.active ? 1 : 0, e.done_last ? 1 : 0);
        CHECKM(e.bad_commit == 0, "%s [%s]: %d commit(s) after a window that the family kept whole", name, kModeName[m], e.bad_commit);
        CHECKM(e.low_room == 0, "%s [%s]: %d call(s) of a fused step with no room for a draft", name, kModeName[m], e.low_room);
        if (m == M_P) { base = e; continue; }
        CHECKM(e.toks == base.toks && e.reason == base.reason && e.generated == base.generated && e.cur_pos == base.cur_pos && e.gen_ids == base.gen_ids && e.prefix == base.prefix,
               "%s [%s] max_new=%d %s: the state differs from the plain path", name, kModeName[m], max_new, holdkey.c_str());
    }
}

/* ---- 2 slots (BGEN with slot_read=1): the forest ---- */
enum Mode2 { F_P, F_R, F_F, F_S, kModes2 };
static const char* const kMode2Name[kModes2] = {"plain", "forest-round", "fused-forest", "fused-forest-strict"};
struct Slot2 { std::string prompt; int last, max_new; std::string holdkey; long long hn, hid; };
struct R2 {
    std::vector<int> toks[2];
    std::string reason[2];
    int gen[2] = {-1, -1};
    bool act[2] = {true, true};
    long long forest_rounds = 0;
    int bad_commit = 0, low_room = 0;
};
static R2 run2(Mode2 m, const Slot2 s[2]) {
    R2 w;
    Rig r(2, 64, m == F_R);
    r.draft.on = (m != F_P);
    if (m == F_F || m == F_S) {   /* F_S: the family cannot cut a window (a commit after a fused call FAILS), so the single fused call keeps to the budget too */
        r.fam.fused_step = toy_fused; r.fam.fused_forest = toy_fused_forest;
        r.toy.fused_strict = (m == F_S); r.toy.strict_commit = (m == F_S);
    }
    for (int i = 0; i < 2; ++i)
        CHECK(r.cmd.handle("BGEN " + std::to_string(i) + " " + std::to_string(s[i].max_new) + " slot_read=1 " + s[i].holdkey + s[i].prompt));
    CHECK(r.pass() == sv::kDraftNo);   /* one plain pass reads both slots (forest 0) */
    r.draft.cfg.forest = 2;
    /* a slot that the degenerate forest case parked is not active: it is alive until it ends (the loop of the serve unparks all slots at its top) */
    for (int i = 0; i < 80 && (r.slots[0].active || r.slots[1].active || r.slots.parked(0) || r.slots.parked(1)); ++i) {
        r.slots.unpark_all();
        const int p = r.pass();
        CHECK(p == sv::kDraftNo || p == sv::kDraftDone);
        if (p != sv::kDraftNo && p != sv::kDraftDone) break;
    }
    for (const std::string& l : split_lines(take(r.out))) {
        const std::vector<std::string> x = words(l);
        for (int i = 0; i < 2; ++i) {
            if (x.size() == 3 && x[0] == "BT" && x[1] == std::to_string(i)) w.toks[i].push_back(std::atoi(x[2].c_str()));
            if (x.size() >= 4 && x[0] == "BDONE" && x[1] == std::to_string(i)) { w.gen[i] = std::atoi(x[2].c_str()); w.reason[i] = x[3]; }
        }
    }
    for (int i = 0; i < 2; ++i) w.act[i] = r.slots[i].active;
    w.forest_rounds = r.draft.forest_rounds;
    w.bad_commit = r.toy.n_bad_commit;
    w.low_room = r.toy.n_low_room;
    return w;
}

static void check_parse(const char* line, bool skipped_hold) {
    pr::ParsedGen g;
    std::string err;
    CHECKM(pr::parse_gen_cmd(line, g, err), "%s: the line is refused: %s", line, err.c_str());
    bool sk = false;
    for (const std::string& k : g.skipped) if (k == "hold") sk = true;
    CHECKM(sk == skipped_hold, "%s: key hold in skipped = %d, expected %d", line, sk ? 1 : 0, skipped_hold ? 1 : 0);
    if (skipped_hold) CHECKM(g.s.hold_budget == 0 && g.s.hold_token_id == -1, "%s: an unreadable hold must leave the defaults: %d:%d", line, g.s.hold_budget, g.s.hold_token_id);
}

int main() {
    if (const char* sh = std::getenv("TQ_HOLD_SHOW")) g_limit = std::atoi(sh);
    { const int sr[sm::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64}; sm::serve_rows_set(sr); }   // the rows of the pair files (the core has no fallback file)
    /* ---- A. the cases of the unit, with the tokens typed by hand (a, b, c, d); the oracle checks the same cases again in case1 ---- */
    struct Lit { const char* name; const char* prompt; int last, max_new; const char* key; const char* toks; const char* reason; };
    const Lit lit[] = {
        /* the prompt 1,2,3 gives 4,5,6,7,8,9,10,11,12,13,14,15 (stop at the 12th) */
        {"a: ID before N, tokens after N still stream",  "1,2,3", 3, 20, "hold=5:6 ",  "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
        {"a2: ID before N (N = 7)",                      "1,2,3", 3, 20, "hold=7:6 ",  "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
        {"a3: ID before N, then max_new ends it",        "1,2,3", 3, 9,  "hold=5:6 ",  "4,5,6,7,8,9,10,11,12", "length"},
        {"b: ID exactly at token N",                     "1,2,3", 3, 20, "hold=5:8 ",  "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
        {"b2: ID exactly at token N, first token",       "1,2,3", 3, 20, "hold=1:4 ",  "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
        {"c: ID never comes: hold at exactly N",         "1,2,3", 3, 20, "hold=5:40 ", "4,5,6,7,8", "hold"},
        {"c2: ID never comes (N = 7)",                   "1,2,3", 3, 20, "hold=7:40 ", "4,5,6,7,8,9,10", "hold"},
        {"c3: the hold at the first token (hold=1)",     "1,2,3", 3, 20, "hold=1:40 ", "4", "hold"},
        {"c4: ID comes one token after N: the hold wins", "1,2,3", 3, 20, "hold=4:8 ",  "4,5,6,7", "hold"},
        {"d: max_new == N: length wins",                 "1,2,3", 3, 5,  "hold=5:40 ", "4,5,6,7,8", "length"},
        {"d2: N < max_new: hold",                        "1,2,3", 3, 8,  "hold=3:40 ", "4,5,6", "hold"},
        {"d3: max_new < N: length",                      "1,2,3", 3, 3,  "hold=5:40 ", "4,5,6", "length"},
        {"d4: max_new == N == 1: length wins",           "1,2,3", 3, 1,  "hold=1:40 ", "4", "length"},
        {"s: the end token and N at one token: stop",    "9,10",  10, 20, "hold=5:40 ", "11,12,13,14,15", "stop"},
        {"n: no hold",                                   "1,2,3", 3, 20, "",           "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
        {"z: max_new 0",                                 "1,2,3", 3, 0,  "hold=5:40 ", "", "length"},
        /* e: a hold that is not valid = no hold (the reference ignores the key; the other keys of the parser never refuse) */
        {"e1: N = 0",                                    "1,2,3", 3, 20, "hold=0:8 ",    "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
        {"e2: N < 0",                                    "1,2,3", 3, 20, "hold=-3:8 ",   "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
        {"e3: ID < 0",                                   "1,2,3", 3, 20, "hold=5:-1 ",   "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
        {"e4: not a number",                             "1,2,3", 3, 20, "hold=abc ",    "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
        {"e5: ID is not a number",                       "1,2,3", 3, 20, "hold=5:abc ",  "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
        {"e6: ID is empty",                              "1,2,3", 3, 20, "hold=5: ",     "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
        {"e7: N is empty",                               "1,2,3", 3, 20, "hold=:8 ",     "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
        {"e8: no colon",                                 "1,2,3", 3, 20, "hold=5 ",      "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
        {"e9: ID with a tail",                           "1,2,3", 3, 20, "hold=5:8x ",   "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
        {"e10: N with a fraction",                       "1,2,3", 3, 20, "hold=5.5:8 ",  "4,5,6,7,8,9,10,11,12,13,14,15", "stop"},
    };
    for (const Lit& c : lit) {
        std::vector<int> want;
        { std::string t = c.toks; size_t p = 0; while (p < t.size()) { want.push_back(std::atoi(t.c_str() + p)); const size_t q = t.find(',', p); if (q == std::string::npos) break; p = q + 1; } }
        for (int m = 0; m < kModes; ++m) {
            const R1 e = run1(static_cast<Mode>(m), c.prompt, c.max_new, c.key);
            CHECKM(e.ran && e.toks == want && e.reason == c.reason, "%s [%s]: got %s %s, expected %s %s", c.name, kModeName[m], toks_text(e.toks).c_str(), e.reason.c_str(), c.toks, c.reason);
            CHECKM(e.bad_commit == 0 && e.low_room == 0, "%s [%s]: %d commit(s) after a whole window, %d call(s) with no room", c.name, kModeName[m], e.bad_commit, e.low_room);
        }
        /* the oracle on the same case: it takes the numbers from the key when the key is valid, else no hold */
        long long hn = -1, hid = -1;
        { char* e1 = nullptr; const char* k = c.key; if (starts(k, "hold=")) { const long long a = std::strtoll(k + 5, &e1, 10); if (e1 != k + 5 && *e1 == ':') { char* e2 = nullptr; const long long b = std::strtoll(e1 + 1, &e2, 10); if (e2 != e1 + 1 && *e2 == ' ') { hn = a; hid = b; } } } }
        case1(c.name, c.prompt, c.last, c.max_new, c.key, hn, hid);
    }
    /* ---- B. the grid: N, ID and max_new, all paths, the oracle ---- */
    {
        const char* prompts[2] = {"1,2,3", "0"};
        const int lasts[2] = {3, 0};
        const long long Ns[] = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14};
        const long long IDs[] = {-1, 3, 4, 5, 6, 8, 11, 14, 15, 40};
        for (int pi = 0; pi < 2; ++pi) {
            for (long long n : Ns) {
                for (long long id : IDs) {
                    if (n == -1 && id != -1) continue;   /* no hold: one run */
                    std::vector<int> mns = {static_cast<int>(std::max<long long>(1, n - 1)), static_cast<int>(std::max<long long>(1, n)), static_cast<int>(n + 1), 3, 20};
                    std::sort(mns.begin(), mns.end());
                    mns.erase(std::unique(mns.begin(), mns.end()), mns.end());
                    for (int mn : mns) case1("grid", prompts[pi], lasts[pi], mn, n == -1 ? std::string() : hk(n, id), n, id);
                }
            }
        }
    }
    /* ---- C. 2 slots: the budget of one slot ends that slot only; the other slot goes on (the forest through the round, and the fused forest) ---- */
    {
        long long n_cases = 0, n_forest = 0;
        const long long Ns[] = {1, 2, 3, 4, 5, 6, 7, 9};
        const long long IDs[] = {40, 6, 8};
        struct B { std::string key; long long hn, hid; };
        const B bs[] = {{"", -1, -1}, {hk(3, 40), 3, 40}, {hk(6, 7), 6, 7}};
        for (long long n : Ns) for (long long id : IDs) for (int mn : {static_cast<int>(n), static_cast<int>(n) + 1, 20}) for (const B& b : bs) {
            const Slot2 s[2] = {{"1,2,3", 3, mn, hk(n, id), n, id}, {"4,5,6", 6, 20, b.key, b.hn, b.hid}};
            R2 got[kModes2];
            for (int m = 0; m < kModes2; ++m) got[m] = run2(static_cast<Mode2>(m), s);
            if (got[F_R].forest_rounds > 0 || got[F_F].forest_rounds > 0 || got[F_S].forest_rounds > 0) ++n_forest;
            ++n_cases;
            for (int m = 0; m < kModes2; ++m) {
                for (int i = 0; i < 2; ++i) {
                    const Ref ref = ref_run(s[i].last, s[i].max_new, s[i].hn, s[i].hid);
                    CHECKM(got[m].toks[i] == ref.toks && got[m].reason[i] == ref.reason && !got[m].act[i],
                           "2 slots [%s] slot %d (%s max_new=%d): got %s %s, the reference gives %s %s", kMode2Name[m], i, s[i].holdkey.c_str(), s[i].max_new,
                           toks_text(got[m].toks[i]).c_str(), got[m].reason[i].c_str(), toks_text(ref.toks).c_str(), ref.reason.c_str());
                }
                CHECKM(got[m].bad_commit == 0 && got[m].low_room == 0, "2 slots [%s]: %d commit(s) after a whole window, %d call(s) with no room for a draft", kMode2Name[m], got[m].bad_commit, got[m].low_room);
            }
        }
        std::printf("tq-hold: 2 slots: %lld cases, the forest ran in %lld\n", n_cases, n_forest);
        CHECK(n_forest > n_cases / 4);
    }
    /* ---- D. BGEN with no slot_read: the first token goes on the control lines (T, DONE, BADM) and the hold can end the request there ---- */
    {
        const long long Ns[] = {-1, 1, 2, 3};
        const long long IDs[] = {40, 4};
        for (long long n : Ns) for (long long id : IDs) for (int mn : {1, 2, 20}) {
            if (n == -1 && id != 40) continue;
            Rig r(1, 64, false);
            r.draft.on = false;
            const std::string key = n == -1 ? std::string() : hk(n, id);
            CHECK(r.cmd.handle("BGEN 0 " + std::to_string(mn) + " " + key + "1,2,3"));
            for (int i = 0; i < 60 && r.slots[0].active; ++i) CHECK(r.pass() == sv::kDraftNo);
            std::vector<int> toks;
            std::string done_reason = "-", bdone_reason = "-";
            for (const std::string& l : split_lines(take(r.out))) {
                const std::vector<std::string> x = words(l);
                if (x.size() == 2 && x[0] == "T") toks.push_back(std::atoi(x[1].c_str()));
                if (x.size() == 3 && x[0] == "BT") toks.push_back(std::atoi(x[2].c_str()));
                if (x.size() > 5 && x[0] == "DONE") done_reason = x[5];
                if (x.size() >= 4 && x[0] == "BDONE") bdone_reason = x[3];
            }
            const Ref ref = ref_run(3, mn, n, id);
            const std::string got_reason = bdone_reason != "-" ? bdone_reason : done_reason;
            CHECKM(toks == ref.toks && got_reason == ref.reason && !r.slots[0].active, "BGEN admit [%s max_new=%d]: got %s %s, the reference gives %s %s", key.c_str(), mn,
                   toks_text(toks).c_str(), got_reason.c_str(), toks_text(ref.toks).c_str(), ref.reason.c_str());
        }
    }
    /* ---- E. the key hold in the parser: a hold that cannot be read is a skipped key (the rule of the parser for a key that it does not read); the other keys never refuse ---- */
    check_parse("GEN 4 hold=5:8 1,2", false);
    check_parse("GEN 4 hold=0:8 1,2", false);
    check_parse("GEN 4 hold=5:-1 1,2", false);
    check_parse("GEN 4 hold=abc 1,2", true);
    check_parse("GEN 4 hold=5:abc 1,2", true);
    check_parse("GEN 4 hold=5: 1,2", true);
    check_parse("GEN 4 hold=:8 1,2", true);
    check_parse("GEN 4 hold=5 1,2", true);
    check_parse("GEN 4 hold=5:8x 1,2", true);
    check_parse("GEN 4 hold=5.5:8 1,2", true);
    /* ---- G. the cap of a window: a drafted pass takes at most the room that is left before the hold (serve_hold_remaining: min(max_new, N) - produced), and a fused step is
     * not called at all with a room of 1 (the plain pass takes the last token before the hold). The prompt 1,2,3 gives 4 .. 15; the first token comes from the prompt read. ---- */
    {
        const R1 v7 = run1(M_V, "1,2,3", 20, hk(7, 40));    /* room 6 after the first token: a window of 4 rows (anchor and 3 drafts), then room 2: a window of 2 rows, then the hold */
        CHECKM((v7.verify_rows == std::vector<int>{4, 2}) && v7.reason == "hold" && v7.generated == 7, "verify, hold=7: windows %s, %s %d", toks_text(v7.verify_rows).c_str(), v7.reason.c_str(), v7.generated);
        const R1 v5 = run1(M_V, "1,2,3", 20, hk(5, 40));    /* room 4: one window of 4 rows ends at the hold */
        CHECKM((v5.verify_rows == std::vector<int>{4}) && v5.reason == "hold" && v5.generated == 5, "verify, hold=5: windows %s, %s %d", toks_text(v5.verify_rows).c_str(), v5.reason.c_str(), v5.generated);
        const R1 v0 = run1(M_V, "1,2,3", 20, "");           /* no hold: the windows are as before: 3 windows of 4 rows give the 11 tokens after the first (the last window ends at the end token) */
        CHECKM((v0.verify_rows == std::vector<int>{4, 4, 4}) && v0.reason == "stop" && v0.generated == 12, "verify, no hold: windows %s, %s %d", toks_text(v0.verify_rows).c_str(), v0.reason.c_str(), v0.generated);
        const R1 f7 = run1(M_FS, "1,2,3", 20, hk(7, 40));   /* room 6: depth 4 (5 tokens), then room 1: the plain pass, no fused call with a depth below 1 */
        CHECKM((f7.fused_depths == std::vector<int>{4}) && f7.reason == "hold" && f7.generated == 7 && f7.bad_commit == 0 && f7.low_room == 0, "fused strict, hold=7: depths %s, %s %d", toks_text(f7.fused_depths).c_str(), f7.reason.c_str(), f7.generated);
        const R1 f5 = run1(M_FS, "1,2,3", 20, hk(5, 40));   /* room 4: depth 3 (4 tokens) ends at the hold: no cut */
        CHECKM((f5.fused_depths == std::vector<int>{3}) && f5.reason == "hold" && f5.generated == 5 && f5.bad_commit == 0, "fused strict, hold=5: depths %s, %s %d", toks_text(f5.fused_depths).c_str(), f5.reason.c_str(), f5.generated);
        const R1 f2 = run1(M_FS, "1,2,3", 20, hk(2, 40));   /* room 1 at once: no fused call at all */
        CHECKM(f2.fused_depths.empty() && f2.reason == "hold" && f2.generated == 2 && f2.low_room == 0, "fused strict, hold=2: %d call(s), %s %d", static_cast<int>(f2.fused_depths.size()), f2.reason.c_str(), f2.generated);
        const R1 g6 = run1(M_FS, "1,2,3", 20, hk(9, 6));    /* ID at token 2 of the window, then the hold is off: the next windows are as with no hold (depth 4 up to the end token) */
        CHECKM(g6.fused_depths == std::vector<int>({4, 4, 4}) && g6.reason == "stop" && g6.generated == 12 && g6.bad_commit == 0, "fused strict, hold=9:6: depths %s, %s %d", toks_text(g6.fused_depths).c_str(), g6.reason.c_str(), g6.generated);
    }
    /* ---- H. the end of the context. The order of the reference is stop, length (max_new), hold, length (context) (generate.cpp:17222-17226). A pin of the order in Step::run_pass.
     * The plain pass only: a drafted pass needs head_tree rows of room at the end of the context and does not run in a context of 8. The prompt 1,2,3: the 5th token ends the request by the context. ---- */
    {
        struct Hc { const char* key; int max_new; const char* toks; const char* reason; };
        const Hc hc[] = {
            {"",           20, "4,5,6,7,8", "length"},   /* the context ends the request at the 5th token */
            {"hold=5:40 ", 20, "4,5,6,7,8", "hold"},     /* the hold and the context at one token: the hold */
            {"hold=6:40 ", 20, "4,5,6,7,8", "length"},   /* the context comes first */
            {"hold=5:40 ", 5,  "4,5,6,7,8", "length"},   /* max_new, the hold and the context at one token: length (max_new) */
            {"hold=2:40 ", 20, "4,5",       "hold"},
        };
        for (const Hc& c : hc) {
            const R1 e = run1(M_P, "1,2,3", c.max_new, c.key, 8);
            CHECKM(e.ran && toks_text(e.toks) == c.toks && e.reason == c.reason && !e.active, "context 8, %s max_new=%d: got %s %s, expected %s %s", c.key, c.max_new, toks_text(e.toks).c_str(), e.reason.c_str(), c.toks, c.reason);
        }
    }
    /* ---- F. the test must have run the drafted paths ---- */
    std::printf("tq-hold: %lld runs; drafted passes ran: verify %lld, verify-wrong %lld, fused-lenient %lld, fused-strict %lld; commits after a whole window: %lld\n", g_cases,
                g_drafted_runs[M_V], g_drafted_runs[M_W], g_drafted_runs[M_FL], g_drafted_runs[M_FS], g_bad_commits);
    CHECK(g_drafted_runs[M_V] > 200 && g_drafted_runs[M_W] > 200 && g_drafted_runs[M_FL] > 200 && g_drafted_runs[M_FS] > 200);
    CHECK(g_bad_commits == 0 && g_low_room == 0);
    if (g_fail) { std::printf("tq_hold_test: %d check(s) failed (%d shown)\n", g_fail, std::min(g_fail, g_limit)); return 1; }
    std::printf("tq_hold_test: all checks passed\n");
    return 0;
}
EOT
g++ -std=c++17 -Wall -Wextra -Werror -pthread -I "$C" -I "$D/../../../include" -I "$O" "$O/tq_hold_test.cpp" -o "$O/tq_hold_test"
"$O/tq_hold_test"
echo "PASS TQ-HOLD"
