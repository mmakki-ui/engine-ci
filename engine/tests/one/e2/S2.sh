#!/bin/bash
# S2.sh - unit S2 STEP (step E2 wave 3): host test of engine/src/one/core/one_serve_step.hpp and one_serve.hpp (the pass, the sample, the output lines, the loop).
# Needs g++ only (no CUDA). Prints PASS S2 and exits 0. The lines out are the forms of desk/qwen4/plan/e1/C2.md table 2 (T, PP, DONE, BDONE, BADM, BT).
# A toy family (a toy form of the PORT struct, as S1.sh does) takes the step call. The order rule of the request end (the protocol line goes LAST,
# desk/qwen4/plan/rulings/ESC-REH5-FAULT.md section 2) is pinned two ways: a behavior test and a source-order test of the header. ASD-STE100.
set -e
D=$(cd "$(dirname "$0")" && pwd)
C=${S2_CORE_DIR:-$D/../../../src/one/core}   # S2_CORE_DIR: a folder with another copy of the core headers (a mutation test); its sibling ../opt must exist
O=${TMPDIR:-/tmp}/s2_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
for f in one_serve_step.hpp one_serve.hpp; do
    [ -f "$C/$f" ] || { echo "FAIL S2: engine/src/one/core/$f does not exist"; exit 1; }
done
cat > "$O/s2_test.cpp" <<'EOT'
#include "one_serve.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <unistd.h>

namespace sv = strata::one::serve;
namespace pr = strata::one::proto;
namespace sm = strata::one::sample;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static const int kV = 16;        /* the toy vocabulary; the end token is kV - 1 */
static const int kStop = 15;
static const uint64_t kSeed = 7001;   /* a test value: the table has no default seed of its own */

/* ---- the toy family: the next token is (input token + 1) % V, as a peak in the logits row ---- */
static const int kHid = 2;   /* the toy hidden size: the floats of one image row */
struct Rec {
    std::vector<std::vector<std::array<long long, 4> > > batches;   /* slot, pos, tok, want_logits of each row */
    std::vector<std::vector<std::array<long long, 2> > > ext;       /* embed_row1, verify of each row */
    std::vector<int> n_pass;
    std::vector<int> want_taps;
    std::vector<int> embeds_null;
    std::vector<std::vector<float> > embeds;                        /* the floats of the rows that the batch points to (max embed_row1 rows) */
};
struct Toy {
    int n_reset = 0, last_reset = -1;
    int next_const = -1;           /* >= 0: the peak is always this token */
    int nan_slot = -1;             /* the logits row of this slot is NaN */
    bool fail_step = false;
    int short_rows = 0;            /* the step reports this many rows less than wanted */
    bool soft = false;             /* the logits are a table with ties and no peak (the row depends on the token and the position) */
    bool give_tok = false;         /* the family gives tok and finite for the rows with want_logits == 2 */
    bool tok_all = false;          /* give_tok: it gives tok also for a row with want_logits == 1 (a fault of the family) */
    bool tok_neg = false;          /* give_tok: tok = -1 for each row (the loop must read the logits) */
    bool null_finite = false;      /* give_tok: finite is NULL (a fault of the family) */
    bool fin_false = false;        /* give_tok: finite = 0 for each card row */
    bool no_logits = false;        /* logits = NULL */
    int fixed_tok = -2;            /* give_tok: >= -1: this token for each card row, whatever the logits are */
    bool ser_v2 = false;           /* U13: the card form "P sessions on one card slot": the step refuses as ink_cuda_backend.cu:1254-1255 (the 2 texts below) */
    int bound = 0;                 /* U13: the slot that the card holds (dps2_bound_, ink_cuda_backend.cu:2425); the bind hook moves it */
    std::string refusal;           /* U13: the text of the last refusal */
    std::vector<int32_t> tokv;
    std::vector<uint8_t> finv;
    std::vector<float> buf;        /* the rows of the last step; the family owns them */
    Rec rec;
};
static int toy_accepts(strata_family*, const strata_one_facts*, char*, size_t) { return 0; }
static int toy_open(strata_family*, const strata_reader*, char*, size_t) { return 0; }
static void toy_close(strata_family*) {}
static const strata_fam_state* toy_spec(strata_family*, int* n) { *n = 0; return nullptr; }
static int toy_slot_open(strata_family*, int) { return 0; }
static void toy_slot_reset(strata_family* f, int slot) { Toy* t = static_cast<Toy*>(f->self); ++t->n_reset; t->last_reset = slot; }
static int toy_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
    Toy* t = static_cast<Toy*>(f->self);
    if (t->fail_step) return -1;
    if (t->ser_v2 && b->n > 0) {   // U13: the 2 refusals of the card backend (ink_cuda_backend.cu:1254-1255)
        for (int i = 1; i < b->n; ++i)
            if (b->rows[i].slot != b->rows[0].slot) { t->refusal = "DPS-SER v2: a step with two sessions"; return -1; }
        if (b->rows[0].slot != t->bound) { t->refusal = "DPS-SER v2: no slice change for slot " + std::to_string(b->rows[0].slot); return -1; }
    }
    std::vector<std::array<long long, 4> > rows;
    std::vector<std::array<long long, 2> > ext;
    int nw = 0;
    long long max_row1 = 0;
    for (int i = 0; i < b->n; ++i) {
        rows.push_back({{b->rows[i].slot, b->rows[i].pos, b->rows[i].tok, b->rows[i].want_logits}});
        ext.push_back({{b->rows[i].embed_row1, b->rows[i].verify}});
        if (b->rows[i].embed_row1 > max_row1) max_row1 = b->rows[i].embed_row1;
        if (b->rows[i].want_logits) ++nw;
    }
    t->rec.batches.push_back(rows);
    t->rec.ext.push_back(ext);
    t->rec.n_pass.push_back(b->n_pass);
    t->rec.want_taps.push_back(b->want_taps);
    t->rec.embeds_null.push_back(b->embeds == nullptr ? 1 : 0);
    t->rec.embeds.push_back(b->embeds == nullptr ? std::vector<float>() : std::vector<float>(b->embeds, b->embeds + max_row1 * kHid));
    t->buf.assign(static_cast<size_t>(nw) * kV, 0.0f);
    t->tokv.assign(static_cast<size_t>(nw), -1);
    t->finv.assign(static_cast<size_t>(nw), 1);
    int k = 0;
    for (int i = 0; i < b->n; ++i) {
        if (!b->rows[i].want_logits) continue;
        float* r = &t->buf[static_cast<size_t>(k) * kV];
        if (t->soft) {
            for (int v = 0; v < kV; ++v) r[v] = 0.3f * static_cast<float>((b->rows[i].tok * 7 + static_cast<int>(b->rows[i].pos) * 3 + v * 5) % 11);
        } else {
            for (int v = 0; v < kV; ++v) r[v] = 0.1f * static_cast<float>(v);   /* a slope: the peak below stands out and every value is distinct */
            const int peak = t->next_const >= 0 ? t->next_const : (b->rows[i].tok + 1) % kV;
            r[peak] = 50.0f;
        }
        if (b->rows[i].slot == t->nan_slot) for (int v = 0; v < kV; ++v) r[v] = std::nanf("");
        if (t->give_tok && (b->rows[i].want_logits == STRATA_FAM_WANT_TOKEN || t->tok_all) && !t->tok_neg) {
            int best = 0;   /* the lowest index of the largest value: the rule of the core sampler for a greedy row */
            for (int v = 1; v < kV; ++v) if (r[v] > r[best]) best = v;
            t->tokv[static_cast<size_t>(k)] = t->fixed_tok >= -1 ? t->fixed_tok : best;
            t->finv[static_cast<size_t>(k)] = (t->fin_false || !sm::finite_logits(r, kV)) ? 0 : 1;
        }
        ++k;
    }
    std::memset(out, 0, sizeof *out);
    out->logits = t->no_logits ? nullptr : t->buf.data();
    out->n_logits = nw - t->short_rows;
    out->tok = t->give_tok ? t->tokv.data() : nullptr;
    out->finite = (t->give_tok && !t->null_finite) ? t->finv.data() : nullptr;
    return 0;
}
static int toy_commit(strata_family*, int, int) { return 0; }
static int toy_save(strata_family*, int, int64_t, void*) { return -1; }
static int toy_restore(strata_family*, int, int64_t, const void*) { return -1; }
static strata_family make_toy(Toy* t) {
    strata_family f;
    std::memset(&f, 0, sizeof f);
    f.accepts = toy_accepts; f.open = toy_open; f.close = toy_close; f.spec = toy_spec; f.slot_open = toy_slot_open;
    f.slot_reset = toy_slot_reset; f.step = toy_step; f.commit = toy_commit; f.save = toy_save; f.restore = toy_restore;
    f.self = t;
    return f;
}

/* The text that a FILE got since the last call; the file is cleared. */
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
static long size_of(std::FILE* f) { std::fflush(f); return std::ftell(f); }
static std::vector<std::string> split_lines(const std::string& s) {
    std::vector<std::string> v;
    std::istringstream is(s);
    std::string l;
    while (std::getline(is, l)) v.push_back(l);
    return v;
}
static std::vector<std::string> words(const std::string& l) {
    std::vector<std::string> v;
    std::istringstream is(l);
    std::string w;
    while (is >> w) v.push_back(w);
    return v;
}
static bool starts(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

/* One rig: a toy family, the files, the table, the intake, the step. */
struct Rig {
    Toy toy;
    strata_family fam;
    std::FILE* out;
    std::FILE* log;
    sv::Slots slots;
    sv::Commands cmd;
    sv::Step step;
    static sv::StepConfig mk(int ctx, int chunk, int admit_min, bool loop) {
        sv::StepConfig c;
        c.vocab = kV; c.max_ctx = ctx; c.chunk = chunk; c.admit_min = admit_min; c.anti_loop = loop;
        return c;
    }
    Rig(int n_slots, int ctx = 64, int chunk = 8, int admit_min = 0, bool loop = false)
        : fam(make_toy(&toy)), out(std::tmpfile()), log(std::tmpfile()), slots(n_slots, kSeed),
          cmd(slots, &fam, out, log, ctx), step(&fam, out, log, mk(ctx, chunk, admit_min, loop)) {
        step.cfg.stop_ids = {kStop};   /* the end tokens are a data row of the config (review E2-WAVE23 N3) */
    }
    ~Rig() { std::fclose(out); std::fclose(log); }
    int pass() { int sole = -1; int n = slots.count_active(&sole); return step.run_pass(slots, n); }
};

/* U13 CORE-SER: one run of the real loop (Serve) with the plan hook = SchedPlan::plan, on the toy that refuses as the card does (v2) or takes 2 sessions in a step. */
struct SerOut {
    int rc = -1;
    std::vector<int> binds;        /* the bind calls, in order */
    std::vector<int> pass_slot;    /* the slot of each family step (-2: a step with rows of several slots) */
    std::vector<std::string> lines;
    std::string refusal;
    long long steps = 0, slices = 0, parked = 0;
};
static SerOut ser_run(int P, int slice, bool use_plan, bool v2, const std::string& input, int n_lines, int cancel_call = 0, int cancel_slot = -1) {
    SerOut o;
    Rig r(P);
    r.toy.ser_v2 = v2;
    sv::SchedPlan sched;
    sched.ser = use_plan ? 1 : 0;
    sched.slice = slice;
    sched.bind = [&](int s) { r.toy.bound = s; o.binds.push_back(s); };
    r.step.hooks.req_ending = [&](sv::Req& rq, const char*) { sched.end(rq.slot); };
    std::istringstream* ss = new std::istringstream(input);   /* never freed: the reader thread can run after the test */
    sv::Intake& in = sv::Intake::create(*ss);
    for (int i = 0; i < 30000 && in.depth() < n_lines; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(in.depth() == n_lines);   /* FLAKE-FIX: all the input lines are in the queue before the loop starts (the order of the slots must not depend on the load of the host) */
    sv::Serve loop(r.slots, r.cmd, r.step, in);
    int calls = 0;
    loop.hooks.plan = [&](sv::Slots& s, int& n, int& sole) { if (++calls == cancel_call) s.cancel_slot(cancel_slot); sched.plan(s, n, sole); };
    o.rc = loop.run();
    for (auto& b : r.toy.rec.batches) {
        int sl = b.empty() ? -1 : static_cast<int>(b[0][0]);
        for (auto& row : b) if (row[0] != sl) sl = -2;
        o.pass_slot.push_back(sl);
    }
    o.lines = split_lines(take(r.out));
    o.refusal = r.toy.refusal;
    o.steps = sched.st.steps; o.slices = sched.st.slices; o.parked = sched.st.parked;
    return o;
}
/* ID3 U-PLAN: one run of the real loop (Serve) with the plan hook = SchedPlan::keep_k (the K cap and the read-first pick), on the toy of S2. */
static SerOut keep_run(int P, int keep, const std::string& input, int n_lines, int cancel_call = 0, int cancel_slot = -1) {
    SerOut o;
    Rig r(P);
    sv::SchedPlan sched;
    sched.ser = 0;
    sched.keep = keep;
    sched.bind = [&](int s) { o.binds.push_back(s); };
    std::istringstream* ss = new std::istringstream(input);   /* never freed: the reader thread can run after the test */
    sv::Intake& in = sv::Intake::create(*ss);
    for (int i = 0; i < 30000 && in.depth() < n_lines; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(in.depth() == n_lines);
    sv::Serve loop(r.slots, r.cmd, r.step, in);
    int calls = 0;
    loop.hooks.plan = [&](sv::Slots& s, int& n, int& sole) {
        if (++calls == cancel_call) s.cancel_slot(cancel_slot);
        sched.keep_k(s, n, sole);
    };
    o.rc = loop.run();
    for (auto& b : r.toy.rec.batches) {
        int sl = b.empty() ? -1 : static_cast<int>(b[0][0]);
        for (auto& row : b) if (row[0] != sl) sl = -2;
        o.pass_slot.push_back(sl);
    }
    o.lines = split_lines(take(r.out));
    o.parked = sched.st.parked; o.steps = sched.keep_cuts; o.slices = sched.read_first;   /* steps = keep_cuts, slices = read_first (the fields of SerOut reused) */
    return o;
}
static std::vector<std::string> bt_lines(const SerOut& o, int slot) {   /* the BT lines of one slot, in order */
    std::vector<std::string> v;
    const std::string p = "BT " + std::to_string(slot) + " ";
    for (const std::string& l : o.lines) if (starts(l, p.c_str())) v.push_back(l);
    return v;
}
static int n_with(const SerOut& o, const char* p) { int n = 0; for (const std::string& l : o.lines) if (starts(l, p)) ++n; return n; }

int main() {
    { const int sr[strata::one::sample::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64}; strata::one::sample::serve_rows_set(sr); }   // E34-FIX F1: the core has no fallback file; the test sets the rows (the values of the pair files)
    /* ---- A. a solo request, C2.md:16 GEN, :46 PP, :43 T, :48 DONE ---- */
    {
        Rig r(2);
        CHECK(r.cmd.handle("GEN 4 1,2,3"));
        CHECK(take(r.out).empty());
        CHECK(r.pass() == 0);
        {
            auto l = split_lines(take(r.out));
            CHECK(l.size() == 2 && starts(l[0], "PP 3 3 ") && l[1] == "T 4");
            auto w = words(l[0]);
            CHECK(w.size() == 5);   /* PP <done> <total> <ms> <tok/s> */
        }
        CHECK(r.toy.rec.batches.size() == 1 && r.toy.rec.batches[0].size() == 3);
        CHECK(r.toy.rec.batches[0][2][3] == 1 && r.toy.rec.batches[0][0][3] == 0 && r.toy.rec.batches[0][1][3] == 0);   /* only the last read row wants logits */
        CHECK(r.toy.rec.batches[0][2][1] == 2 && r.toy.rec.batches[0][2][2] == 3);
        CHECK(r.slots[0].prefill_pos == 3 && r.slots[0].cur_pos == 3 && r.slots[0].next_tok == 4 && r.slots[0].generated == 1);
        CHECK((r.slots[0].cached_prefix == std::vector<int32_t>{1, 2, 3}) && r.slots[0].decode_t0 > 0.0);
        CHECK(r.pass() == 0 && r.pass() == 0);
        CHECK(r.toy.rec.batches[1].size() == 1 && r.toy.rec.batches[1][0][1] == 3 && r.toy.rec.batches[1][0][2] == 4 && r.toy.rec.batches[1][0][3] == 1);
        CHECK(take(r.out) == "T 5\nT 6\n");
        CHECK(r.slots[0].active && r.pass() == 0);   /* the 4th token: generated == max_new */
        {
            auto l = split_lines(take(r.out));
            CHECK(l.size() == 2 && l[0] == "T 7" && starts(l[1], "DONE 4 3 "));
            auto w = words(l[1]);
            CHECK(w.size() == 9 && w[5] == "length" && w[6] == "0" && w[7] == "0" && w[8] == "0");   /* DONE gen plen pms dms reason acc off reused */
        }
        CHECK(!r.slots[0].active && r.slots.count_active() == 0);
        CHECK((r.slots[0].cached_prefix == std::vector<int32_t>{1, 2, 3, 4, 5, 6}));
    }

    /* ---- B. the end token ends a solo request with the reason stop ---- */
    {
        Rig r(1);
        CHECK(r.cmd.handle("GEN 10 12,13"));
        CHECK(r.pass() == 0 && r.pass() == 0);
        auto l = split_lines(take(r.out));
        CHECK(l.size() == 4 && starts(l[0], "PP 2 2 ") && l[1] == "T 14" && l[2] == "T 15" && starts(l[3], "DONE 2 2 "));
        CHECK(words(l[3])[5] == "stop" && !r.slots[0].active);
    }

    /* ---- C. two BGEN slots: the first token on the control lines, the next tokens on the slot lines, BDONE (C2.md:49-51) ---- */
    {
        Rig r(2);
        CHECK(r.cmd.handle("BGEN 0 3 slot_read=1 1,2"));
        CHECK(take(r.out) == "DONE 0 2 0.0 0.0 admit 0 0 0\nBADM 0 1\n");
        CHECK(r.cmd.handle("BGEN 1 3 5,6"));
        CHECK(r.pass() == 0);
        {
            auto l = split_lines(take(r.out));
            /* slot 0 is admitted: no PP line; slot 1 is not: PP. The sample goes in the order of the rows: slot 0 (BT), then slot 1 (T, DONE, BADM). */
            CHECK(l.size() == 5);
            CHECK(l.size() == 5 && starts(l[0], "PP 2 2 ") && l[1] == "BT 0 3" && l[2] == "T 7" && l[3] == "DONE 1 2 " + words(l[3])[3] + " 0.0 admit 0 0 0" && l[4] == "BADM 1 1");
            CHECK(r.slots[1].admitted && r.slots[1].decode_t0 > 0.0);
        }
        CHECK(r.pass() == 0);
        CHECK(take(r.out) == "BT 0 4\nBT 1 8\n");
        CHECK(r.pass() == 0);
        auto l = split_lines(take(r.out));
        CHECK(l.size() == 4 && l[0] == "BT 0 5" && starts(l[1], "BDONE 0 3 length ") && l[2] == "BT 1 9" && starts(l[3], "BDONE 1 3 length "));
        auto w = words(l[1]);
        CHECK(w.size() == 6 && starts(w[5], "read="));   /* BDONE slot n reason decode_ms read=<ms>; no drafts field with 0 offered */
        CHECK(r.slots.count_active() == 0);
    }

    /* ---- D. a BGEN request that ends at its first token: T, DONE, BADM 0; no BDONE; the admit_end hook, not req_ended ---- */
    {
        Rig r(1);
        int n_adm = 0, n_ended = 0, n_ending = 0;
        r.step.hooks.admit_end = [&](sv::Req&) { ++n_adm; };
        r.step.hooks.req_ended = [&](sv::Req&, const char*) { ++n_ended; };
        r.step.hooks.req_ending = [&](sv::Req&, const char*) { ++n_ending; };
        CHECK(r.cmd.handle("BGEN 0 1 1,2"));
        CHECK(r.pass() == 0);
        auto l = split_lines(take(r.out));
        CHECK(l.size() == 4 && starts(l[0], "PP 2 2 ") && l[1] == "T 3" && starts(l[2], "DONE 1 2 ") && l[3] == "BADM 0 0");
        CHECK(words(l[2])[5] == "length" && words(l[2])[4] == "0.0");
        CHECK(!r.slots[0].active && n_adm == 1 && n_ended == 0 && n_ending == 0);
    }

    /* ---- E. max_new 0 on a BGEN slot: finish at the first logits row; DONE with decode 0.0 and BADM 0 (finish, unadmitted branch) ---- */
    {
        Rig r(1);
        CHECK(r.cmd.handle("BGEN 0 0 1,2"));
        CHECK(r.pass() == 0);
        auto l = split_lines(take(r.out));
        CHECK(l.size() == 3 && starts(l[0], "PP 2 2 ") && starts(l[1], "DONE 0 2 ") && l[2] == "BADM 0 0");
        auto w = words(l[1]);
        CHECK(w[4] == "0.0" && w[5] == "length");
    }

    /* ---- F. THE ORDER RULE: the protocol line goes LAST (ESC-REH5-FAULT.md section 2). The hooks of the request end see no DONE and no BDONE line yet. ---- */
    {
        Rig r(2);
        std::vector<std::string> trail;
        long size_ending = -1, size_ended = -1;
        bool act_ending = false, act_ended = true;
        r.step.hooks.req_ending = [&](sv::Req& rq, const char*) { trail.push_back("ending"); size_ending = size_of(r.out); act_ending = rq.active; };
        r.step.hooks.req_ended = [&](sv::Req& rq, const char*) {
            trail.push_back("ended"); size_ended = size_of(r.out); act_ended = rq.active;
            std::fflush(r.out);
        };
        /* solo: DONE */
        CHECK(r.cmd.handle("GEN 1 1,2"));
        CHECK(r.pass() == 0);
        const long before_done = size_ended;
        CHECK(trail.size() == 2 && trail[0] == "ending" && trail[1] == "ended");
        CHECK(act_ending && !act_ended);                           /* req_ending sees the request active; req_ended sees it ended */
        CHECK(size_ending == size_ended && before_done > 0);       /* no line was written between the 2 hooks */
        std::string all = take(r.out);
        CHECK(static_cast<long>(all.size()) > before_done);        /* the DONE line came after req_ended */
        CHECK(all.substr(0, static_cast<size_t>(before_done)).find("DONE") == std::string::npos);   /* at req_ended time: PP and T only */
        CHECK(all.substr(static_cast<size_t>(before_done)).rfind("DONE ", 0) == 0);                  /* and the next bytes are the DONE line */
        /* slot request: BDONE */
        trail.clear();
        CHECK(r.cmd.handle("BGEN 1 2 slot_read=1 1,2"));
        take(r.out);
        CHECK(r.pass() == 0 && r.pass() == 0);
        CHECK(trail.size() == 2);
        std::string all2 = take(r.out);
        const std::size_t ib = all2.find("BDONE");
        CHECK(ib != std::string::npos);   /* BDONE is in the text */
        CHECK(all2.find("BDONE") > all2.find("BT 1 4"));
        CHECK(size_ended == size_ending);
        /* an unadmitted slot request with max_new 0: DONE and BADM after the hooks */
        trail.clear();
        CHECK(r.cmd.handle("BGEN 0 0 1,2"));
        take(r.out);
        CHECK(r.pass() == 0);
        const long pre = size_ended;
        std::string all3 = take(r.out);
        CHECK(trail.size() == 2 && all3.substr(0, static_cast<size_t>(pre)).find("DONE") == std::string::npos && all3.find("BADM 0 0") != std::string::npos);
        /* a cancel: the same order */
        trail.clear();
        CHECK(r.cmd.handle("GEN 50 1,2,3"));
        take(r.out);
        CHECK(r.pass() == 0);
        take(r.out);
        CHECK(r.cmd.handle("STOP") && r.slots[0].cancelled);
        r.cmd.cancel_pass([&](sv::Req& rq, const char* why) { r.step.finish(rq, why); });
        std::string all4 = take(r.out);
        CHECK(trail.size() == 2);
        auto l4 = split_lines(all4);
        CHECK(l4.size() == 1 && starts(l4[0], "DONE 1 3 ") && words(l4[0])[5] == "cancel");   /* the file was empty at the hooks: the line came after */
        CHECK(size_ended == 0 && !r.slots[0].active);
    }

    /* ---- G. the loop of one_serve.hpp: the order of the calls, and the lines of a whole run ---- */
    {
        Rig r(2);
        std::vector<std::string> ev;
        std::istringstream* ss = new std::istringstream("GEN 3 1,2\nBGEN 1 2 slot_read=1 4,5\nQUIT\n");   /* never freed: the reader thread can run after the test */
        sv::Intake& in = sv::Intake::create(*ss);
        for (int i = 0; i < 30000 && in.depth() < 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(in.depth() == 3);
        sv::Serve loop(r.slots, r.cmd, r.step, in);
        int n_plan = 0, n_draft = 0, n_before = 0, n_idle = 0, n_end = 0;
        loop.hooks.plan = [&](sv::Slots& s, int& n, int& sole) { ++n_plan; CHECK(n == s.count_active()); (void)sole; ev.push_back("plan"); };
        loop.hooks.draft = [&](sv::Slots&, int, int) { ++n_draft; ev.push_back("draft"); return n_draft == 1 ? sv::kDraftDone : sv::kDraftNo; };
        loop.hooks.before_batch = [&](sv::Slots&, int, int) { ++n_before; ev.push_back("before"); };
        loop.hooks.idle = [&]() { ++n_idle; ev.push_back("idle"); return sv::kIdleNone; };
        loop.hooks.at_end = [&](sv::Slots&) { ++n_end; ev.push_back("end"); };
        CHECK(loop.run() == 0);
        CHECK(n_end == 1 && ev.back() == "end" && n_idle == 0);   /* QUIT was read: with no active slot the loop top ends the loop before the idle hook (old line 920) */
        CHECK(n_draft == n_plan && n_before == n_plan - 1 && ev[0] == "plan" && ev[1] == "draft" && ev[2] == "plan" && ev[3] == "draft" && ev[4] == "before");   /* the draft hook did the first pass: no before_batch for it */
        auto l = split_lines(take(r.out));
        /* the first pass was the drafter pass (no line). The set: the admit lines of slot 1 (at the handle), then the step lines. */
        CHECK(l.size() >= 8);
        CHECK(l[0] == "DONE 0 2 0.0 0.0 admit 0 0 0" && l[1] == "BADM 1 1");
        int n_t = 0, n_done = 0, n_bdone = 0, n_bt = 0;
        for (const std::string& x : l) { if (starts(x, "T ")) ++n_t; else if (starts(x, "DONE ")) ++n_done; else if (starts(x, "BDONE ")) ++n_bdone; else if (starts(x, "BT ")) ++n_bt; }
        CHECK(n_t == 3 && n_done == 2 && n_bdone == 1 && n_bt == 2);   /* 3 solo tokens; DONE at the admit and DONE of the solo; BDONE of slot 1; BT 5 and BT 6 */
        CHECK(r.slots.count_active() == 0);
    }
    {   /* plan: the slot set of a pass; a parked slot runs again at the next loop top */
        Rig r(2);
        std::istringstream* ss = new std::istringstream("BGEN 0 2 1\nBGEN 1 2 1\nQUIT\n");
        sv::Intake& in = sv::Intake::create(*ss);
        for (int i = 0; i < 30000 && in.depth() < 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        sv::Serve loop(r.slots, r.cmd, r.step, in);
        int calls = 0;
        loop.hooks.plan = [&](sv::Slots& s, int& n, int& sole) { if (++calls == 1) { s.park(1); n = 1; sole = 0; } };
        CHECK(loop.run() == 0);
        CHECK(r.toy.rec.batches.size() >= 2);
        std::set<long long> first;
        for (auto& row : r.toy.rec.batches[0]) first.insert(row[0]);
        CHECK(first.size() == 1 && *first.begin() == 0);        /* pass 1: slot 0 only */
        std::set<long long> second;
        for (auto& row : r.toy.rec.batches[1]) second.insert(row[0]);
        CHECK(second.count(1) == 1);                            /* slot 1 runs again at the next pass */
        CHECK(r.slots.count_active() == 0);
    }
    {   /* a fatal draft hook: the loop returns 1 and runs no stop pass; the end of input with no work ends the loop with 0 */
        Rig r(1);
        std::istringstream* ss = new std::istringstream("GEN 3 1,2\n");
        sv::Intake& in = sv::Intake::create(*ss);
        for (int i = 0; i < 30000 && in.depth() < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        sv::Serve loop(r.slots, r.cmd, r.step, in);
        bool ended = false;
        loop.hooks.draft = [&](sv::Slots&, int, int) { return sv::kDraftFatal; };
        loop.hooks.at_end = [&](sv::Slots&) { ended = true; };
        CHECK(loop.run() == 1 && !ended);
    }
    {   /* the idle hook: kIdleContinue goes to the loop top (QUIT then ends the loop there); kIdleBreak ends the loop at once */
        Rig r(1);
        std::istringstream* ss = new std::istringstream("QUIT\n");
        sv::Intake& in = sv::Intake::create(*ss);
        sv::Serve loop(r.slots, r.cmd, r.step, in);
        int calls = 0;
        loop.hooks.idle = [&]() { ++calls; return sv::kIdleContinue; };
        CHECK(loop.run() == 0 && calls == 1);   /* QUIT is read; no active slot: the idle hook runs once, the loop top then ends the loop (old line 920) */
        Rig r2(1);
        std::istringstream* ss2 = new std::istringstream("HELLO\n");
        sv::Intake& in2 = sv::Intake::create(*ss2);
        sv::Serve loop2(r2.slots, r2.cmd, r2.step, in2);
        int calls2 = 0;
        loop2.hooks.idle = [&]() { ++calls2; return sv::kIdleBreak; };
        CHECK(loop2.run() == 0 && calls2 == 1 && take(r2.out) == "ERR unknown command\n");
    }
    {   /* announce: the INFO and READY lines (C2.md:42) */
        std::FILE* f = std::tmpfile();
        sv::announce(f, {{"engine", "toy"}, {"parallel", "2"}}, 640);
        CHECK(take(f) == "INFO engine=toy parallel=2\nREADY 640 stop hold holdb\n");
        std::fclose(f);
    }

    /* ---- H. the batch: decode rows first, then the read rows; the budget; the checkpoint stop; PP lines ---- */
    {
        Rig r(2);
        CHECK(r.cmd.handle("BGEN 1 6 1,2"));
        CHECK(r.pass() == 0);
        take(r.out);
        std::string ids = "1";
        for (int i = 2; i <= 20; ++i) ids += "," + std::to_string(i % 14);
        CHECK(r.cmd.handle("BGEN 0 4 " + ids));
        r.slots[0].ckpt_pending = true;
        int n_save = 0;
        r.step.hooks.ckpt_save = [&](sv::Req& rq) { ++n_save; CHECK(rq.prefill_pos == 19); return true; };
        int n_fed = 0, n_queued = 0;
        r.step.hooks.read_fed = [&](sv::Req&, int fed, int n_active) { n_fed += fed; CHECK(n_active == 2); };
        r.step.hooks.read_queued = [&](sv::Req&) { ++n_queued; };
        CHECK(r.pass() == 0);
        const auto& b = r.toy.rec.batches.back();
        CHECK(b.size() == 8 && b[0][0] == 1 && b[0][3] == 1);   /* chunk 8: 1 decode row of slot 1 first, 7 read rows of slot 0 */
        for (size_t i = 1; i < b.size(); ++i) CHECK(b[i][0] == 0 && b[i][3] == 0 && b[i][1] == static_cast<long long>(i - 1));
        auto l = split_lines(take(r.out));
        CHECK(l.size() == 2 && l[0].rfind("PP 7 20 ", 0) == 0 && l[1] == "BT 1 4");
        CHECK(r.pass() == 0);
        CHECK(r.slots[0].prefill_pos == 14 && n_fed == 14 && n_queued == 2);
        take(r.out);
        /* the next read part would reach the last token: it stops one token before (ckpt_pending), the checkpoint is saved */
        CHECK(r.pass() == 0);
        CHECK(r.slots[0].prefill_pos == 19 && n_save == 1 && !r.slots[0].ckpt_pending && r.slots[0].prompt_ckpt_prefix.size() == 19);
        take(r.out);
        CHECK(r.pass() == 0);   /* the last token of the prompt: now the slot wants logits */
        CHECK(r.slots[0].prefill_pos == 20 && r.slots[0].generated == 1 && n_save == 1);
        CHECK(r.toy.rec.n_pass.back() == 1);
    }
    {   /* the read floor of a slot (core rules one_sched_admit_*): the oldest requests first; the line goes to the log */
        Rig r(4, 64, 8, 4);
        for (int s = 3; s >= 0; --s) {
            CHECK(r.cmd.handle("BGEN " + std::to_string(s) + " 2 1,2,3,4,5,6,7,8,9,10"));
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(r.pass() == 0);
        const auto& b = r.toy.rec.batches.back();
        CHECK(b.size() == 8);                              /* 2 slots of 4 rows: 8 / 4 = 2 slots served */
        CHECK(b[0][0] == 3 && b[3][0] == 3 && b[4][0] == 2 && b[7][0] == 2);   /* slot 3 is the oldest, then slot 2 */
        CHECK(take(r.log).find("[ADMIT] {\"tp\":\"FLOOR\",\"min\":4,\"budget\":8,\"reading\":4,\"served\":2") != std::string::npos);
        CHECK(r.slots[3].prefill_pos == 4 && r.slots[2].prefill_pos == 4 && r.slots[1].prefill_pos == 0 && r.slots[0].prefill_pos == 0);
    }
    {   /* the hooks shape_budget and read_take, and the public field n_pass (the pass count of the batch; review N2: no before_forward hook) */
        Rig r(1);
        CHECK(r.cmd.handle("BGEN 0 2 1,2,3,4,5,6,7,8,9,10,11,12"));
        r.step.hooks.shape_budget = [&](int b, int n) { CHECK(b == 8 && n == 1); return 6; };
        r.step.hooks.read_take = [&](sv::Req& rq, int remaining) {
            CHECK(remaining == 12 - rq.prefill_pos);
            return rq.prefill_pos == 0 ? 5 : remaining;
        };
        CHECK(r.step.n_pass == 1);   /* the default */
        r.step.n_pass = 3;
        CHECK(r.pass() == 0);
        CHECK(r.toy.rec.batches.back().size() == 5 && r.toy.rec.n_pass.back() == 3 && r.slots[0].prefill_pos == 5);
        CHECK(r.step.n_pass == 3);   /* the caller sets it for each pass; the step does not change it (as want_taps) */
        r.step.n_pass = 1;
        CHECK(r.pass() == 0 && r.toy.rec.n_pass.back() == 1 && r.slots[0].prefill_pos == 11);
    }

    /* ---- I. the sample: the options and the random engine of the request; the rows of the family stay as they are ---- */
    {
        Rig r(1);
        CHECK(r.cmd.handle("GEN 2 temperature=0.8 top_k=5 seed=3 penalty_repeat=2 1,2,3"));
        const std::vector<float> rows_before = [&] {
            std::vector<float> v(kV);
            for (int i = 0; i < kV; ++i) v[static_cast<size_t>(i)] = 0.1f * static_cast<float>(i);
            v[4] = 50.0f;
            return v;
        }();
        CHECK(r.pass() == 0);
        /* the expected token: the same sampler, the same options, the same history, the same seed */
        std::vector<float> lg = rows_before;
        std::mt19937_64 rng(3);
        sm::SampleOpts so; so.temperature = 0.8f; so.top_k = 5; so.seed = 3; so.rep = 2.0f;
        std::vector<int32_t> hist = {1, 2, 3};
        const int32_t want = sm::sample_logits(lg.data(), kV, so, hist, rng);
        auto l = split_lines(take(r.out));
        CHECK(l.size() == 2 && l[1] == "T " + std::to_string(want));
        CHECK(r.toy.buf == [&] { std::vector<float> v(kV); for (int i = 0; i < kV; ++i) v[static_cast<size_t>(i)] = 0.1f * static_cast<float>(i); v[4] = 50.0f; return v; }());   /* the penalty did not change the row of the family */
        CHECK(r.slots[0].hist.size() == 4 && r.slots[0].gen_ids.size() == 1 && r.slots[0].next_tok == want);
    }
    {   /* hold=N:ID (the reasoning budget): the reason hold */
        Rig r(1);
        CHECK(r.cmd.handle("GEN 9 hold=2:99 1,2"));
        CHECK(r.pass() == 0 && r.pass() == 0);
        auto l = split_lines(take(r.out));
        CHECK(l.size() == 4 && l[1] == "T 3" && l[2] == "T 4" && starts(l[3], "DONE 2 2 ") && words(l[3])[5] == "hold");
    }
    {   /* the repetition loop (anti_loop on): the reason stop at 96 equal tokens; the note_loop hook runs; the same function as S3 calls */
        std::vector<int32_t> g(95, 7);
        CHECK(!sv::detect_repetition_loop(g));
        g.push_back(7);
        CHECK(sv::detect_repetition_loop(g));
        std::vector<int32_t> d;
        for (int i = 0; i < 200; ++i) d.push_back(i);
        CHECK(!sv::detect_repetition_loop(d));
        Rig r(1, 400, 8, 0, true);
        r.toy.next_const = 5;
        int n_loop = 0;
        r.step.hooks.note_loop = [&](sv::Req&) { ++n_loop; };
        CHECK(r.cmd.handle("GEN 300 1,2"));
        int passes = 0;
        while (r.slots[0].active && passes < 200) { CHECK(r.pass() == 0); ++passes; }
        CHECK(!r.slots[0].active && r.slots[0].generated == 96 && n_loop == 1 && passes == 96);
        auto l = split_lines(take(r.out));
        CHECK(starts(l.back(), "DONE 96 2 ") && words(l.back())[5] == "stop");
        Rig r2(1, 400, 8, 0, false);
        r2.toy.next_const = 5;
        CHECK(r2.cmd.handle("GEN 100 1,2"));
        for (int i = 0; i < 120 && r2.slots[0].active; ++i) CHECK(r2.pass() == 0);
        CHECK(words(split_lines(take(r2.out)).back())[5] == "length");   /* anti_loop off: no loop stop */
    }

    /* ---- J. a non-finite row: the slot state is cleared, the family resets the slot, the reason nonfinite ---- */
    {
        Rig r(2);
        int n_poison = 0;
        r.step.hooks.poisoned = [&](sv::Req& rq) { ++n_poison; CHECK(rq.active && rq.cached_prefix.empty()); };
        CHECK(r.cmd.handle("GEN 5 1,2,3"));
        r.toy.n_reset = 0;
        r.toy.nan_slot = 0;
        CHECK(r.pass() == 0);
        CHECK(r.toy.n_reset == 1 && r.toy.last_reset == 0 && n_poison == 1);
        auto l = split_lines(take(r.out));
        CHECK(l.size() == 2 && starts(l[0], "PP 3 3 ") && starts(l[1], "DONE 0 3 ") && words(l[1])[5] == "nonfinite");
        CHECK(!r.slots[0].active && r.slots[0].cached_prefix.empty());
    }

    /* ---- K. the card token (ruling ESC-PORT-HOLES.md section 2.1): want_logits = 2, tok and finite in the output; there is no card_pick hook ---- */
    {   /* K1: the family gives tok = 9 and finite = 1 for a row with want_logits 2: the token is 9, whatever the logits are */
        Rig r(1);
        r.step.cfg.card_tok = true;
        r.toy.soft = true; r.toy.give_tok = true; r.toy.fixed_tok = 9;
        CHECK(r.cmd.handle("GEN 3 1,2"));
        CHECK(r.pass() == 0);
        auto l = split_lines(take(r.out));
        CHECK(l.size() == 2 && l[1] == "T 9" && r.slots[0].next_tok == 9);
        CHECK(r.toy.rec.batches[0].back()[3] == STRATA_FAM_WANT_TOKEN);
        r.toy.fin_false = true;   /* K2: a false finite flag gives the reason nonfinite and the slot reset */
        const int resets = r.toy.n_reset;
        CHECK(r.pass() == 0);
        CHECK(words(split_lines(take(r.out)).back())[5] == "nonfinite" && r.toy.n_reset == resets + 1 && !r.slots[0].active);
    }
    {   /* K3: the logits can be NULL when each row has tok >= 0 (the card gave the token) */
        Rig r(1);
        r.step.cfg.card_tok = true;
        r.toy.soft = true; r.toy.give_tok = true; r.toy.fixed_tok = 4; r.toy.no_logits = true;
        CHECK(r.cmd.handle("GEN 2 1,2"));
        CHECK(r.pass() == 0 && r.pass() == 0);
        auto l = split_lines(take(r.out));
        CHECK(l.size() == 4 && l[1] == "T 4" && l[2] == "T 4" && starts(l[3], "DONE 2 2 "));
    }
    {   /* K4: the card token is off (the default): want_logits stays 1 for each row and the family tok is not read */
        Rig r(1);
        r.toy.soft = true; r.toy.give_tok = true; r.toy.fixed_tok = 9;
        CHECK(r.cmd.handle("GEN 2 1,2"));
        CHECK(r.pass() == 0);
        CHECK(r.toy.rec.batches[0].back()[3] == STRATA_FAM_WANT_LOGITS);
        CHECK(split_lines(take(r.out))[1] != "T 9");   /* the logits row decides: 9 is not its peak */
    }
    {   /* K5: a reader of the logits (the hook note_logits) keeps want_logits at 1, also when the card token is on */
        Rig r(1);
        r.step.cfg.card_tok = true;
        r.toy.soft = true; r.toy.give_tok = true;
        int seen = 0;
        r.step.hooks.note_logits = [&](const float*, int) { ++seen; };
        CHECK(r.cmd.handle("GEN 2 1,2"));
        CHECK(r.pass() == 0);
        CHECK(r.toy.rec.batches[0].back()[3] == STRATA_FAM_WANT_LOGITS && seen == 1);
    }
    /* L. THE SAME TOKENS: a toy family that gives tok gets the same tokens as the logits path. The table has ties (the lowest index must win),
     * the seeds are equal, and a greedy row, a row with a penalty and a sampled row stand in one batch. */
    struct Run { std::vector<std::vector<int32_t> > gen; std::vector<std::vector<long long> > wants; std::string text; };
    auto run_mixed = [&](bool card, bool tok_neg) {
        Rig r(3, 64, 8);
        r.step.cfg.card_tok = card;
        r.toy.soft = true; r.toy.give_tok = card; r.toy.tok_neg = tok_neg;
        CHECK(r.cmd.handle("BGEN 0 10 slot_read=1 3,5,7,9"));                                     /* greedy, no penalty: card path */
        CHECK(r.cmd.handle("BGEN 1 10 slot_read=1 penalty_repeat=1.3 2,4,6"));                   /* greedy with a penalty: logits path */
        CHECK(r.cmd.handle("BGEN 2 10 slot_read=1 temperature=0.9 top_k=6 seed=11 1,8,10"));       /* sampled: logits path */
        int guard = 0;
        while (r.slots.count_active() > 0 && guard++ < 40) CHECK(r.pass() == 0);
        Run o;
        for (int s = 0; s < 3; ++s) o.gen.push_back(r.slots[s].gen_ids);
        for (const auto& b : r.toy.rec.batches) { std::vector<long long> w; for (const auto& row : b) w.push_back(row[3]); o.wants.push_back(w); }
        std::string all = take(r.out);
        std::istringstream is(all); std::string ln;
        while (std::getline(is, ln)) if (starts(ln, "BT ") || starts(ln, "T ")) o.text += ln + "\n";
        return o;
    };
    {
        const Run off = run_mixed(false, false);
        const Run on = run_mixed(true, false);
        const Run neg = run_mixed(true, true);   /* the family gives tok = -1 for each row: the loop reads the logits and gets the same tokens */
        CHECK(off.gen[0].size() >= 3 && off.gen[1].size() >= 3 && off.gen[2].size() >= 3);   /* a stop token can end a request early */
        CHECK(off.gen == on.gen && off.text == on.text);
        CHECK(off.gen == neg.gen && off.text == neg.text);
        CHECK(off.gen[0] != off.gen[2] || off.gen[0] != off.gen[1]);   /* the 3 requests are not trivially equal */
        /* the wants: the off run has only 1; the on run has 2 for the slot 0 rows (the first batch: 4 read rows, only the last wants) and 1 for the others */
        bool off_only1 = true, on_has2 = false, on_2_count_ok = true;
        for (const auto& w : off.wants) for (long long v : w) if (v == 2) off_only1 = false;
        for (const auto& w : on.wants) for (long long v : w) if (v == 2) on_has2 = true;
        for (const auto& w : on.wants) { int n2 = 0, n1 = 0; for (long long v : w) { if (v == 2) ++n2; if (v == 1) ++n1; } if (n2 > 1 || n1 > 2) on_2_count_ok = false; }
        CHECK(off_only1 && on_has2 && on_2_count_ok);
    }
    {   /* L2: the same, for a solo greedy request over the whole length, with the tie rule on a table that has equal maxima */
        auto run1 = [&](bool card) {
            Rig r(1, 128, 8);
            r.step.cfg.card_tok = card;
            r.toy.soft = true; r.toy.give_tok = card;
            CHECK(r.cmd.handle("GEN 40 4,8,15,3"));
            int guard = 0;
            while (r.slots[0].active && guard++ < 60) CHECK(r.pass() == 0);
            return r.slots[0].gen_ids;
        };
        const std::vector<int32_t> a = run1(false), b = run1(true);
        CHECK(a.size() > 5 && a == b);
    }
    {   /* L3: the toy table really has equal maxima in a row (so the tie rule is tested, not only the peak rule) */
        float row[kV];
        int ties = 0;
        for (int tk = 0; tk < kV; ++tk) {
            for (int v = 0; v < kV; ++v) row[v] = 0.3f * static_cast<float>((tk * 7 + 3 * 3 + v * 5) % 11);
            float mx = row[0]; for (int v = 1; v < kV; ++v) if (row[v] > mx) mx = row[v];
            int c = 0; for (int v = 0; v < kV; ++v) if (row[v] == mx) ++c;
            if (c > 1) ++ties;
        }
        CHECK(ties > 0);
    }
    {   /* M. a fault of the family: a tok >= 0 for a row that did not ask for the card token; finite NULL; tok >= V. Return 2 and one [one-fault] line. */
        {
            Rig r(1);
            r.toy.soft = true; r.toy.give_tok = true; r.toy.tok_all = true;   /* the card token is off: want_logits = 1 */
            CHECK(r.cmd.handle("GEN 3 1,2"));
            CHECK(r.pass() == 2);
            const std::string lg = take(r.log);
            CHECK(lg.find("[one-fault] family step:") != std::string::npos && std::count(lg.begin(), lg.end(), '\n') == 1);
            CHECK(take(r.out).find("ERR fatal GPU error: family step: tok[0] >= 0 for a row that did not ask for the card token") == 0);
        }
        {
            Rig r(1);
            r.step.cfg.card_tok = true;
            r.toy.soft = true; r.toy.give_tok = true; r.toy.null_finite = true;
            CHECK(r.cmd.handle("GEN 3 1,2"));
            CHECK(r.pass() == 2);
            CHECK(take(r.out).find("ERR fatal GPU error: family step: tok[0] >= 0 and finite is NULL") == 0);
            CHECK(take(r.log).find("[one-fault] ") == 0);
        }
        {
            Rig r(1);
            r.step.cfg.card_tok = true;
            r.toy.soft = true; r.toy.give_tok = true; r.toy.fixed_tok = kV;
            CHECK(r.cmd.handle("GEN 3 1,2"));
            CHECK(r.pass() == 2);
            CHECK(take(r.out).find("ERR fatal GPU error: family step: tok[0] = 16 is not below the vocabulary size 16") == 0);
        }
        {   /* no logits and no tok: a fatal fault with return 1 (not a contract fault of tok) */
            Rig r(1);
            r.toy.no_logits = true;
            CHECK(r.cmd.handle("GEN 3 1,2"));
            CHECK(r.pass() == 1);
            CHECK(take(r.out) == "ERR fatal GPU error: family step gave no logits row 0\n");
        }
        {   /* the loop returns the code of the fault */
            Rig r(1);
            r.toy.soft = true; r.toy.give_tok = true; r.toy.tok_all = true;
            std::istringstream* ss = new std::istringstream("GEN 3 1,2\nQUIT\n");   /* never freed, as in section G */
            sv::Intake& in = sv::Intake::create(*ss);
            sv::Serve serve(r.slots, r.cmd, r.step, in);
            bool at_end_ran = false;
            serve.hooks.at_end = [&](sv::Slots&) { at_end_ran = true; };
            CHECK(serve.run() == 2 && !at_end_ran);
        }
    }

    {   /* a fault of the family: ERR line, return 1 (the old text "ERR fatal GPU error: <why>") */
        Rig r(1);
        CHECK(r.cmd.handle("GEN 3 1,2"));
        r.toy.fail_step = true;
        CHECK(r.pass() == 1);
        auto l = split_lines(take(r.out));
        CHECK(l.size() == 1 && l[0] == "ERR fatal GPU error: family step failed");
        r.toy.fail_step = false;
        r.toy.short_rows = 1;
        CHECK(r.pass() == 1);
        CHECK(take(r.out) == "ERR fatal GPU error: family step gave 0 logits rows for 1 wanted\n");
        Rig r2(1);
        r2.step.cfg.vocab = 0;
        CHECK(r2.cmd.handle("GEN 3 1,2"));
        CHECK(r2.pass() == 1 && r2.toy.rec.batches.empty());
        CHECK(take(r2.out) == "ERR fatal GPU error: step: vocab, max_ctx and chunk must be set\n");
    }
    {   /* the end of the context: a decoding slot at max_ctx ends with the reason length, before the batch */
        Rig r(1, 6, 8);
        CHECK(r.cmd.handle("GEN 50 1,2,3"));
        int passes = 0;
        while (r.slots[0].active && passes < 20) { CHECK(r.pass() == 0); ++passes; }
        auto l = split_lines(take(r.out));
        CHECK(!r.slots[0].active && starts(l.back(), "DONE ") && words(l.back())[5] == "length");
        CHECK(r.slots[0].generated == 3);   /* decode rows at positions 3, 4, 5: at position 5, cur_pos + 1 >= max_ctx (6) */
    }

    /* ---- P. the image rows (ruling ESC-PORT-HOLES.md section 2.5): embed_row1 = base + k + 1; the batch gets embeds and want_taps ---- */
    {   /* P1: 2 reading slots with image rows: the base of the second slot is the row count of the first */
        Rig r(2, 64, 8);
        r.step.cfg.hidden = kHid;
        CHECK(r.cmd.handle("BGEN 0 3 slot_read=1 1,2,3,4"));
        CHECK(r.cmd.handle("BGEN 1 3 slot_read=1 5,6,7"));
        take(r.out);
        r.slots[0].embed_idx = {-1, 0, 1, -1};
        r.slots[0].embeds = {1.f, 2.f, 3.f, 4.f};          /* 2 rows of kHid floats */
        r.slots[1].embed_idx = {1, -1, 0};
        r.slots[1].embeds = {5.f, 6.f, 7.f, 8.f};
        CHECK(r.pass() == 0);
        CHECK(r.toy.rec.batches[0].size() == 7);
        const auto& e = r.toy.rec.ext[0];
        CHECK(e.size() == 7 && e[0][0] == 0 && e[1][0] == 1 && e[2][0] == 2 && e[3][0] == 0);   /* slot 0: base 0 */
        CHECK(e[4][0] == 4 && e[5][0] == 0 && e[6][0] == 3);                                        /* slot 1: base 2, k = 1, none, 0 */
        CHECK(r.toy.rec.embeds_null[0] == 0 && r.toy.rec.embeds[0] == (std::vector<float>{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f}));
        CHECK(r.toy.rec.want_taps[0] == 0);
        for (const auto& row : e) CHECK(row[1] == 0);   /* a plain row: verify = 0 */
        CHECK(r.toy.rec.batches[0][0][2] == 1 && r.toy.rec.batches[0][1][2] == 2);   /* the token is still given (the family does not read it for an image row) */
        r.step.want_taps = true;   /* the caller (S3 or a loop hook) sets the switch; the batch gets it */
        CHECK(r.pass() == 0);
        CHECK(r.toy.rec.want_taps[1] == 1 && r.toy.rec.embeds_null[1] == 1);   /* the decode rows: no image row, so no embeds pointer */
        for (const auto& row : r.toy.rec.ext[1]) CHECK(row[0] == 0 && row[1] == 0);
    }
    {   /* P2: a long prompt in 2 parts: the pass with no image row has no embeds pointer; the next pass has the rows */
        Rig r(1, 64, 4);
        r.step.cfg.hidden = kHid;
        CHECK(r.cmd.handle("GEN 2 1,2,3,4,5,6,7,8,9,10"));
        r.slots[0].embed_idx = {-1, -1, -1, -1, 0, -1, 1, -1, -1, -1};
        r.slots[0].embeds = {1.f, 2.f, 3.f, 4.f};
        CHECK(r.pass() == 0 && r.pass() == 0);
        CHECK(r.toy.rec.batches[0].size() == 4 && r.toy.rec.embeds_null[0] == 1);
        const auto& e = r.toy.rec.ext[1];
        CHECK(e.size() == 4 && e[0][0] == 1 && e[1][0] == 0 && e[2][0] == 2 && e[3][0] == 0);
        CHECK(r.toy.rec.embeds_null[1] == 0 && r.toy.rec.embeds[1] == (std::vector<float>{1.f, 2.f, 3.f, 4.f}));
    }
    {   /* P3: a request with no image: embed_row1 = 0 and no embeds pointer; the hidden size is not needed */
        Rig r(1);
        CHECK(r.cmd.handle("GEN 2 1,2,3"));
        CHECK(r.pass() == 0);
        CHECK(r.toy.rec.embeds_null[0] == 1 && r.toy.rec.want_taps[0] == 0);
        for (const auto& row : r.toy.rec.ext[0]) CHECK(row[0] == 0 && row[1] == 0);
    }

    /* ---- Q. image rows that are bad AFTER the admit (the admit checks them: S1.sh): a fault of the caller. One ERR line (fatal, return 1), the family gets no row,
     * no DONE and no BADM line, nothing is reset (review E2-WAVE23 B1: the old S2 form "ERR then DONE" is gone) ---- */
    {
        struct Bad { const char* what; std::vector<int32_t> idx; std::vector<float> emb; const char* why; };
        const std::vector<Bad> bad = {
            {"short index",     {-1, -1, -1},        {1.f, 2.f},                 "embed_idx has 3 entries for a prompt of 4 tokens"},
            {"long index",      {-1, -1, -1, -1, 0}, {1.f, 2.f},                 "embed_idx has 5 entries for a prompt of 4 tokens"},
            {"k too big",       {-1, 2, -1, -1},     {1.f, 2.f, 3.f, 4.f},       "embed_idx[1] = 2 is not -1 and not below the 2 rows of embeds"},
            {"k below -1",      {-1, -1, -2, -1},    {1.f, 2.f},                 "embed_idx[2] = -2 is not -1 and not below the 1 rows of embeds"},
            {"k with no rows",  {0, -1, -1, -1},     {},                         "embed_idx[0] = 0 is not -1 and not below the 0 rows of embeds"},
            {"odd float count", {-1, 0, -1, -1},     {1.f, 2.f, 3.f, 4.f, 5.f},  "embeds has 5 floats, not a multiple of the hidden size 2"},
            {"no index",        {},                  {1.f, 2.f},                 "embeds without embed_idx"},
        };
        for (const Bad& b : bad) {
            Rig r(1);
            r.step.cfg.hidden = kHid;
            CHECK(r.cmd.handle("GEN 3 1,2,3,4"));
            take(r.out);
            r.slots[0].embed_idx = b.idx;
            r.slots[0].embeds = b.emb;
            const int resets = r.toy.n_reset;
            std::string order_seen;
            r.step.hooks.req_ending = [&](sv::Req&, const char*) { order_seen += "E"; };
            const int rc = r.pass();
            const std::string got = take(r.out);
            const std::string want = std::string("ERR fatal GPU error: step: the image rows of slot 0 changed after the admit: ") + b.why + "\n";
            if (!(rc == 1 && got == want)) std::printf("INFO case %s: rc %d, got \"%s\"\n", b.what, rc, got.c_str());
            CHECK(rc == 1 && got == want);                                                  /* ONE line: no DONE, no BADM */
            CHECK(r.toy.rec.batches.empty());                                               /* the family got no row */
            CHECK(r.toy.n_reset == resets && order_seen.empty() && r.slots[0].active);      /* nothing reset, no request end: the loop ends with exit 1 */
        }
    }
    {   /* Q2: the same for the second slot of a pass: the pass stops before the batch; the slot 0 request has no row either */
        Rig r(2, 64, 8);
        r.step.cfg.hidden = kHid;
        CHECK(r.cmd.handle("BGEN 0 3 slot_read=1 1,2"));
        CHECK(r.cmd.handle("BGEN 1 3 5,6,7"));
        take(r.out);
        r.slots[1].embed_idx = {-1, 4, -1};
        r.slots[1].embeds = {1.f, 2.f};
        CHECK(r.pass() == 1);
        CHECK(take(r.out) == "ERR fatal GPU error: step: the image rows of slot 1 changed after the admit: embed_idx[1] = 4 is not -1 and not below the 1 rows of embeds\n");
        CHECK(r.toy.rec.batches.empty() && r.slots[0].active && r.slots[1].active);
    }
    {   /* Q3: image rows with no hidden size in the config: a fault of the caller, the fatal ERR line (return 1) */
        Rig r(1);
        CHECK(r.cmd.handle("GEN 3 1,2,3"));
        take(r.out);
        r.slots[0].embed_idx = {-1, -1, -1};
        CHECK(r.pass() == 1 && r.toy.rec.batches.empty());
        CHECK(take(r.out) == "ERR fatal GPU error: step: hidden must be set for image rows\n");
    }
    {   /* Q4: an index with only -1 and no embeds is a good request (a text prompt with the fields set) */
        Rig r(1);
        r.step.cfg.hidden = kHid;
        CHECK(r.cmd.handle("GEN 3 1,2,3"));
        r.slots[0].embed_idx = {-1, -1, -1};
        CHECK(r.pass() == 0);
        CHECK(r.toy.rec.embeds_null[0] == 1 && r.slots[0].generated == 1);
    }


    /* ---- R. the stop ids are a data row (review N3); check_out is public (N5) ---- */
    {
        Rig r(1);
        CHECK(r.step.is_stop(kStop) && !r.step.is_stop(3));
        r.step.cfg.stop_ids = {3, 9};
        CHECK(r.step.is_stop(3) && r.step.is_stop(9) && !r.step.is_stop(kStop) && !r.step.is_stop(-1));
        r.step.cfg.stop_ids.clear();
        CHECK(!r.step.is_stop(3));   /* no row: no end token */
        /* check_out: the same rules as run_pass; 0 ok, 1 fatal (ERR line), 2 contract fault ([one-fault] line and ERR line) */
        std::vector<float> lg(2 * kV, 0.0f);
        std::vector<int32_t> tk = {-1, -1};
        std::vector<uint8_t> fin = {1, 1};
        strata_fam_out o;
        std::memset(&o, 0, sizeof o);
        o.logits = lg.data(); o.n_logits = 2; o.tok = tk.data(); o.finite = fin.data();
        const std::vector<int> kinds = {STRATA_FAM_WANT_LOGITS, STRATA_FAM_WANT_TOKEN};
        CHECK(r.step.check_out(o, kinds) == 0 && take(r.out).empty());
        o.n_logits = 1;
        CHECK(r.step.check_out(o, kinds) == 1 && take(r.out) == "ERR fatal GPU error: family step gave 1 logits rows for 2 wanted\n");
        o.n_logits = 2; tk[0] = 4;   /* a token for a row that did not ask for it */
        CHECK(r.step.check_out(o, kinds) == 2);
        CHECK(take(r.out).find("ERR fatal GPU error: family step: tok[0] >= 0 for a row that did not ask for the card token") == 0);
        CHECK(take(r.log).find("[one-fault] family step:") == 0);
        tk[0] = -1; tk[1] = kV;
        CHECK(r.step.check_out(o, kinds) == 2 && take(r.out).find("tok[1] = 16 is not below the vocabulary size 16") != std::string::npos);
        tk[1] = 3; o.finite = nullptr;
        CHECK(r.step.check_out(o, kinds) == 2 && take(r.out).find("tok[1] >= 0 and finite is NULL") != std::string::npos);
        o.finite = fin.data(); tk[1] = -1; o.logits = nullptr;
        CHECK(r.step.check_out(o, kinds) == 1 && take(r.out).find("family step gave no logits row 0") != std::string::npos);
        take(r.log);
    }

    /* ---- S. the hook after_pass: the rows of each slot in the pass (the REDACTED order of 10:34: S3 observes every slot) ---- */
    {   /* S1: a pass with one decode row (slot 1) and read rows (slot 0): Step::last_slots gives slot, first_row, n_rows, pos0 */
        Rig r(2);
        CHECK(r.cmd.handle("BGEN 1 6 1,2"));
        CHECK(r.pass() == 0);
        {
            const auto& v = r.step.last_slots();
            CHECK(v.size() == 1 && v[0].slot == 1 && v[0].first_row == 0 && v[0].n_rows == 2 && v[0].pos0 == 0);   /* the 2 read rows of slot 1 */
        }
        take(r.out);
        std::string ids = "1";
        for (int i = 2; i <= 20; ++i) ids += "," + std::to_string(i % 14);
        CHECK(r.cmd.handle("BGEN 0 4 " + ids));
        CHECK(r.pass() == 0);
        const auto& v = r.step.last_slots();
        CHECK(v.size() == 2);
        CHECK(v.size() == 2 && v[0].slot == 1 && v[0].first_row == 0 && v[0].n_rows == 1 && v[0].pos0 == 2);   /* the decode row of slot 1 comes first */
        CHECK(v.size() == 2 && v[1].slot == 0 && v[1].first_row == 1 && v[1].n_rows == 7 && v[1].pos0 == 0);   /* then the 7 read rows of slot 0 */
        CHECK(r.toy.rec.batches.back().size() == 8);
    }
    {   /* S2: a pass with no row (the slot ends in the decode loop): an empty list */
        Rig r(1, 6, 8);
        CHECK(r.cmd.handle("GEN 50 1,2,3"));
        CHECK(r.pass() == 0 && r.step.last_slots().size() == 1);
        r.slots[0].cur_pos = 6;   /* the context is full: the decode loop ends the request before the batch */
        CHECK(r.pass() == 0 && r.step.last_slots().empty() && !r.slots[0].active);
    }
    {   /* S3: the loop calls after_pass after each run_pass (also with an empty list), never after a draft pass; the offsets match the batch of the family */
        Rig r(2);
        std::istringstream* ss = new std::istringstream("BGEN 1 6 slot_read=1 1,2\nBGEN 0 4 slot_read=1 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\nQUIT\n");   /* never freed, as in section G */
        sv::Intake& in = sv::Intake::create(*ss);
        for (int i = 0; i < 30000 && in.depth() < 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        sv::Serve loop(r.slots, r.cmd, r.step, in);
        std::vector<std::vector<sv::PassSlot> > calls;
        int n_draft = 0;
        loop.hooks.draft = [&](sv::Slots&, int, int) { return ++n_draft == 1 ? sv::kDraftDone : sv::kDraftNo; };   /* the first pass is a draft pass: no run_pass, no after_pass */
        loop.hooks.after_pass = [&](sv::Slots& s, const std::vector<sv::PassSlot>& v) { CHECK(s.size() == 2); calls.push_back(v); };
        CHECK(loop.run() == 0);
        CHECK(!calls.empty() && calls.size() == r.toy.rec.batches.size());   /* one call for each family step: the draft pass made none */
        bool ok = true;
        for (size_t i = 0; i < calls.size() && i < r.toy.rec.batches.size(); ++i) {
            const auto& b = r.toy.rec.batches[i];
            int sum = 0, next = 0;
            for (const sv::PassSlot& p : calls[i]) {
                sum += p.n_rows;
                if (p.first_row != next || p.n_rows < 1) ok = false;   /* the groups are in the order of the rows, with no gap */
                next = p.first_row + p.n_rows;
                if (p.first_row >= static_cast<int>(b.size()) || b[static_cast<size_t>(p.first_row)][0] != p.slot || b[static_cast<size_t>(p.first_row)][1] != p.pos0) ok = false;
                for (int k = 0; k < p.n_rows && p.first_row + k < static_cast<int>(b.size()); ++k)
                    if (b[static_cast<size_t>(p.first_row + k)][0] != p.slot || b[static_cast<size_t>(p.first_row + k)][1] != p.pos0 + k) ok = false;
            }
            if (sum != static_cast<int>(b.size())) ok = false;
        }
        CHECK(ok);
        CHECK(calls.size() >= 2 && calls[0].size() == 2);   /* the first step: both slots read in one pass: 2 groups */
    }
    {   /* S4: the draft hook can give the exit code 2 (a contract fault of the family in a verify pass): the loop returns it and runs no stop pass */
        Rig r(1);
        std::istringstream* ss = new std::istringstream("GEN 3 1,2\nQUIT\n");
        sv::Intake& in = sv::Intake::create(*ss);
        for (int i = 0; i < 30000 && in.depth() < 2; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        sv::Serve loop(r.slots, r.cmd, r.step, in);
        bool ended = false;
        loop.hooks.draft = [&](sv::Slots&, int, int) { return sv::kDraftFault; };
        loop.hooks.at_end = [&](sv::Slots&) { ended = true; };
        CHECK(sv::kDraftFault != sv::kDraftFatal && sv::kDraftFault < 0);
        CHECK(loop.run() == 2 && !ended);
    }

    /* ---- T. review N1: the block table of the core (Step::mem): prepare_write and set_len for each slot with rows, before the family step ---- */
    {
        strata::one::SessionMem::Cfg c;
        c.align = 4; c.max_slots = 2; c.room_b = 4096; c.fmt = 0;
        for (int f = 0; f < strata::one::kMemFmts; ++f) c.pos_b[f] = 16;
        std::string why;
        {   /* T1: a read pass and decode passes: the length of the slot follows the rows */
            strata::one::SessionMem mem;
            CHECK(mem.init(c, &why) && mem.open_slot(0, 64, &why));
            Rig r(1, 64, 16);
            r.step.mem = &mem;
            int n_copy = 0;
            r.step.copy_block = [&](int, int) { ++n_copy; return true; };
            CHECK(r.cmd.handle("GEN 6 1,2,3,4,5,6"));
            CHECK(r.pass() == 0);
            CHECK(mem.len(0) == 6 && mem.capacity(0) == 8);      /* 6 read rows: 2 blocks of 4 */
            CHECK(r.pass() == 0 && mem.len(0) == 7);              /* the decode row at position 6 */
            CHECK(r.pass() == 0 && mem.len(0) == 8 && mem.capacity(0) == 8);
            CHECK(r.pass() == 0 && mem.len(0) == 9 && mem.capacity(0) == 12);   /* position 8 needs the third block */
            CHECK(n_copy == 0);                                   /* no shared block: no copy */
        }
        {   /* T2: no mem (the default): the pass makes no call and works as before */
            Rig r(1);
            CHECK(r.step.mem == nullptr && !r.step.copy_block);
            CHECK(r.cmd.handle("GEN 2 1,2,3"));
            CHECK(r.pass() == 0);
        }
        {   /* T3: the slot is not open: a fatal fault before the family step */
            strata::one::SessionMem mem;
            CHECK(mem.init(c, &why));
            Rig r(1);
            r.step.mem = &mem;
            CHECK(r.cmd.handle("GEN 2 1,2,3"));
            take(r.out);
            CHECK(r.pass() == 1);
            CHECK(take(r.out) == "ERR fatal GPU error: kv: slot 0 is not open\n");
            CHECK(r.toy.rec.batches.empty());
        }
        {   /* T4: the pool room is short: a fatal fault, the family gets no row */
            strata::one::SessionMem::Cfg c2 = c;
            c2.room_b = 128;   /* 2 blocks of 64 bytes */
            strata::one::SessionMem mem;
            CHECK(mem.init(c2, &why) && mem.open_slot(0, 64, &why));
            Rig r(1, 64, 16);
            r.step.mem = &mem;
            CHECK(r.cmd.handle("GEN 2 1,2,3,4,5,6,7,8,9,10,11,12"));
            take(r.out);
            CHECK(r.pass() == 1);
            CHECK(take(r.out).find("ERR fatal GPU error: kv: the KV pool is short by ") == 0);
            CHECK(r.toy.rec.batches.empty());
        }
        {   /* T5: a read that starts inside a shared block: the step asks the copy of the block (copy-on-write) through copy_block */
            strata::one::SessionMem::Cfg c3 = c;
            c3.prefix_on = true; c3.pfx_floor = 4; c3.pfx_tail = 1; c3.pfx_keep_max = 4; c3.pfx_budget_b = 1u << 20;
            strata::one::SessionMem mem;
            CHECK(mem.init(c3, &why) && mem.open_slot(0, 64, &why) && mem.open_slot(1, 64, &why));
            CHECK(mem.ensure(0, 8, &why) && mem.set_len(0, 8, &why));
            const int32_t kept[8] = {1, 2, 3, 4, 5, 6, 7, 8};
            Rig r(2, 64, 16);
            CHECK(mem.keep_prefix(0, kept, 8, r.log) == 8);
            const int32_t prompt[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
            CHECK(mem.adopt_prefix(1, prompt, 10, r.log, &why) == 8);
            r.step.mem = &mem;
            std::vector<std::pair<int, int> > copies;
            r.step.copy_block = [&](int src, int dst) { copies.push_back(std::make_pair(src, dst)); return true; };
            r.cmd.hooks.reuse = [&](sv::Req&) { return 6; };   /* the read starts at position 6: inside block 1 (positions 4..7), which the kept start shares */
            CHECK(r.cmd.handle("BGEN 1 3 slot_read=1 1,2,3,4,5,6,7,8,9,10"));
            take(r.out);
            CHECK(r.pass() == 0);
            CHECK(copies.size() == 1 && mem.cow_copies() == 1 && copies[0].first != copies[0].second);
            CHECK(mem.len(1) == 10 && mem.capacity(1) == 12);
        }
    }

    /* ---- J. U13 CORE-SER: SchedPlan, the serial slice of the plan hook (RULING-L-DPSSER.md 3; the order of ink_serve.h:1090-1119) ---- */
    {   /* J0. the parent loop on the card form: a plan hook with no slice gives a step with 2 sessions, and the card refuses (the fault of binary L) */
        const SerOut o = ser_run(2, 0, false, true, "BGEN 0 3 slot_read=1 1,2\nBGEN 1 3 slot_read=1 5,6\nQUIT\n", 3);
        CHECK(o.rc == 1);
        CHECK(o.refusal == "DPS-SER v2: a step with two sessions");
        CHECK(n_with(o, "ERR fatal GPU error: family step failed") == 1);
    }
    {   /* J1. slice 0 (a whole request), 2 slots: one lead, the other parked; the lead order of the old loop; the same tokens as a family that takes 2 sessions */
        const std::string in2 = "BGEN 0 3 slot_read=1 1,2\nBGEN 1 3 slot_read=1 5,6\nQUIT\n";
        const SerOut ref = ser_run(2, 0, false, false, in2, 3);   /* the toy takes 2 sessions in a step: the parent loop */
        const SerOut o = ser_run(2, 0, true, true, in2, 3);
        CHECK(ref.rc == 0 && o.rc == 0 && o.refusal.empty());
        CHECK((o.binds == std::vector<int>{0, 0, 0, 1, 1, 1}));
        CHECK(o.pass_slot == o.binds);                         /* each step has the rows of ONE slot: the bound slot, bound BEFORE the step */
        CHECK(o.steps == 6 && o.slices == 2 && o.parked == 3);
        CHECK(bt_lines(o, 0) == bt_lines(ref, 0) && bt_lines(o, 1) == bt_lines(ref, 1) && bt_lines(o, 0).size() == 3 && bt_lines(o, 1).size() == 3);
        CHECK(n_with(o, "BDONE 0 3 length") == 1 && n_with(o, "BDONE 1 3 length") == 1 && n_with(o, "ERR") == 0);
        CHECK(ref.binds.empty() && ref.pass_slot.size() == 3 && ref.pass_slot[0] == -2);   /* the reference: its first step holds the rows of both slots */
    }
    {   /* J2. slice 3, 2 slots, 7 tokens each: the slice ends after 3 steps; the lead goes on in slot order; when the lead ends, the oldest active slot leads */
        const std::string in2 = "BGEN 0 7 slot_read=1 1,2\nBGEN 1 7 slot_read=1 5,6\nQUIT\n";
        const SerOut ref = ser_run(2, 0, false, false, in2, 3);
        const SerOut o = ser_run(2, 3, true, true, in2, 3);
        CHECK(o.rc == 0 && o.refusal.empty());
        CHECK((o.binds == std::vector<int>{0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1}));
        CHECK(o.pass_slot == o.binds);
        CHECK(o.steps == 14 && o.slices == 6 && o.parked == 13);
        CHECK(bt_lines(o, 0) == bt_lines(ref, 0) && bt_lines(o, 1) == bt_lines(ref, 1) && bt_lines(o, 0).size() == 7);
    }
    {   /* J3. slice 3, 3 slots, 4 tokens each */
        const std::string in3 = "BGEN 0 4 slot_read=1 1,2\nBGEN 1 4 slot_read=1 5,6\nBGEN 2 4 slot_read=1 8,9\nQUIT\n";
        const SerOut ref = ser_run(3, 0, false, false, in3, 4);
        const SerOut o = ser_run(3, 3, true, true, in3, 4);
        CHECK(o.rc == 0 && o.refusal.empty());
        CHECK((o.binds == std::vector<int>{0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 1, 2}));
        CHECK(o.pass_slot == o.binds);
        CHECK(o.steps == 12 && o.slices == 6);
        for (int s = 0; s < 3; ++s) CHECK(bt_lines(o, s) == bt_lines(ref, s) && bt_lines(o, s).size() == 4);
    }
    {   /* J4. 3 slots, slice 0: 0 0 0 1 1 1 2 2 2; parked = 2+2+2 + 1+1+1 + 0 */
        const std::string in3 = "BGEN 0 3 slot_read=1 1,2\nBGEN 1 3 slot_read=1 5,6\nBGEN 2 3 slot_read=1 8,9\nQUIT\n";
        const SerOut o = ser_run(3, 0, true, true, in3, 4);
        CHECK(o.rc == 0 && (o.binds == std::vector<int>{0, 0, 0, 1, 1, 1, 2, 2, 2}));
        CHECK(o.steps == 9 && o.slices == 3 && o.parked == 9);
    }
    {   /* J5. the cancel of the lead (the flag is set at the 3rd plan call): the lead goes at the end of the pass, the next slot leads */
        const SerOut o = ser_run(2, 0, true, true, "BGEN 0 9 slot_read=1 1,2\nBGEN 1 3 slot_read=1 5,6\nQUIT\n", 3, 3, 0);
        CHECK(o.rc == 0 && o.refusal.empty());
        CHECK((o.binds == std::vector<int>{0, 0, 0, 1, 1, 1}));
        CHECK(n_with(o, "BDONE 0 ") == 1 && n_with(o, "BDONE 1 3 length") == 1);
        bool cancel_seen = false;
        for (const std::string& l : o.lines) if (starts(l, "BDONE 0 ") && l.find("cancel") != std::string::npos) cancel_seen = true;
        CHECK(cancel_seen);
        CHECK(o.slices == 2);
    }
    {   /* J6. ser 0, and one slot: the hook does nothing (the parent loop: n_active, sole and the slots stay); the plan call changes no byte of the state */
        Rig r(3);
        CHECK(r.cmd.handle("BGEN 0 3 slot_read=1 1,2") && r.cmd.handle("BGEN 1 3 slot_read=1 5,6") && r.cmd.handle("BGEN 2 3 slot_read=1 8,9"));
        take(r.out);
        sv::SchedPlan p0;                       /* ser 0 */
        int binds0 = 0;
        p0.bind = [&](int) { ++binds0; };
        int sole = -1, n = r.slots.count_active(&sole);
        const int sole_before = sole;
        p0.plan(r.slots, n, sole);
        CHECK(n == 3 && sole == sole_before && binds0 == 0 && p0.st.steps == 0 && p0.st.slices == 0 && p0.st.parked == 0 && r.slots.count_active() == 3);
        Rig r1(1);
        CHECK(r1.cmd.handle("BGEN 0 3 slot_read=1 1,2"));
        take(r1.out);
        sv::SchedPlan p1;
        p1.ser = 1;
        p1.bind = [&](int) { ++binds0; };
        sole = -1; n = r1.slots.count_active(&sole);
        p1.plan(r1.slots, n, sole);
        CHECK(n == 1 && sole == 0 && binds0 == 0 && p1.st.steps == 0);   /* one slot: nothing to slice (old test: P > 1) */
    }
    {   /* J7. one plan call by hand: the lead is the oldest slot, each other active slot is PARKED (not active, parked), n_active = 1, sole = lead; unpark_all gives them back */
        Rig r(3);
        CHECK(r.cmd.handle("BGEN 0 3 slot_read=1 1,2"));
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        CHECK(r.cmd.handle("BGEN 1 3 slot_read=1 5,6"));
        take(r.out);
        sv::SchedPlan p;
        p.ser = 1;
        int bound = -1;
        p.bind = [&](int s) { bound = s; };
        int sole = -1, n = r.slots.count_active(&sole);
        CHECK(n == 2);
        p.plan(r.slots, n, sole);
        CHECK(n == 1 && sole == 0 && bound == 0 && r.slots[0].active && !r.slots[1].active && r.slots.parked(1) && !r.slots.parked(0));
        CHECK(p.st.lead_id == 0 && p.st.steps == 1 && p.st.slices == 1 && p.st.parked == 1 && p.st.slice_steps == 1);
        r.slots.unpark_all();
        CHECK(r.slots[1].active && !r.slots.parked(1));
    }
    {   /* J8. the end of the lead: a new request in the slot of the lead does NOT go on as the lead (old dpsser_req_end, ink_trace.h:1136); the oldest active slot leads.
         * Without SchedPlan::end the lead would stay and the slice count of the dead request would stay. */
        Rig r(2);
        sv::SchedPlan p;
        p.ser = 1;
        std::vector<int> bl;
        p.bind = [&](int s) { r.toy.bound = s; bl.push_back(s); };
        r.step.hooks.req_ending = [&](sv::Req& rq, const char*) { p.end(rq.slot); };
        CHECK(r.cmd.handle("BGEN 0 2 slot_read=1 1,2"));
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        CHECK(r.cmd.handle("BGEN 1 3 slot_read=1 5,6"));
        take(r.out);
        r.toy.ser_v2 = true;
        auto pass_ser = [&]() { r.slots.unpark_all(); int sole = -1; int n = r.slots.count_active(&sole); p.plan(r.slots, n, sole); return r.step.run_pass(r.slots, n); };
        CHECK(pass_ser() == 0 && pass_ser() == 0);   /* slot 0 leads and ends (2 tokens) */
        CHECK(!r.slots[0].active && p.st.lead_id == -1 && p.st.slice_steps == 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        CHECK(r.cmd.handle("BGEN 0 2 slot_read=1 9,10"));   /* a new request in the slot of the old lead: younger than slot 1 */
        take(r.out);
        CHECK(pass_ser() == 0);
        CHECK((bl == std::vector<int>{0, 0, 1}));            /* the oldest active slot (1) leads, not the new request of slot 0 */
        CHECK(r.toy.refusal.empty());
    }
    {   /* J9. SchedPlan has no rule of its own: the file holds no copy of the slice test or of the next-lead search (O-07.2) */
        std::FILE* f = std::fopen((std::string(CORE_DIR) + "/one_serve.hpp").c_str(), "rb");
        CHECK(f != nullptr);
        std::string src;
        if (f) { char b[8192]; size_t k; while ((k = std::fread(b, 1, sizeof b, f)) > 0) src.append(b, k); std::fclose(f); }
        const size_t a = src.find("struct SchedPlan {"), e = src.find("class Serve {");
        CHECK(a != std::string::npos && e != std::string::npos && a < e);
        const std::string body = a != std::string::npos && e != std::string::npos ? src.substr(a, e - a) : std::string();
        CHECK(body.find("one_sched_slice_ends(") != std::string::npos && body.find("one_sched_next_lead(") != std::string::npos && body.find("slots.park(") != std::string::npos && body.find("fill_sched(") != std::string::npos);
        CHECK(body.find("one_ser_step(") == std::string::npos && body.find("t_start") == std::string::npos && body.find("% P") == std::string::npos);   /* no own order, no own modulo */
        /* the order of the calls in plan(): fill, the slice test, the next lead, park, bind, the count */
        const size_t pf = body.find("fill_sched("), ps = body.find("one_sched_slice_ends("), pn = body.find("one_sched_next_lead("), pp = body.find("slots.park("), pb = body.find("bind(lead)"), pc = body.find("++st.steps");
        CHECK(pf < ps && ps < pn && pn < pp && pp < pb && pb < pc);
    }

    /* ---- K. ID3 U-PLAN: SchedPlan::keep_k, the K cap by one_sched_keep and the read-first pick by one_sched_oldest (RULING-ID3-UNITS.md 3; old ink_serve.h:1152-1237) ---- */
    {   /* K1. 3 active writing slots, keep 2, only slot 1 resident: kept = slot 1 and the OLDEST of the other 2 (slot 2, not the lowest index); slot 0 parks; the bind list is 1 */
        Rig r(3);
        CHECK(r.cmd.handle("BGEN 0 3 slot_read=1 1,2") && r.cmd.handle("BGEN 1 3 slot_read=1 5,6") && r.cmd.handle("BGEN 2 3 slot_read=1 8,9"));
        take(r.out);
        for (int s = 0; s < 3; ++s) r.slots[s].prefill_pos = r.slots[s].prompt_len;   /* all 3 write */
        r.slots[0].t_start = 30; r.slots[1].t_start = 20; r.slots[2].t_start = 10;
        sv::SchedPlan p;
        p.keep = 2;
        p.resident = [](int s) { return s == 1; };
        std::vector<int> bl;
        p.bind = [&](int s) { bl.push_back(s); };
        int sole = -1, n = r.slots.count_active(&sole);
        CHECK(n == 3);
        p.keep_k(r.slots, n, sole);
        CHECK(n == 2 && r.slots[1].active && r.slots[2].active && !r.slots[0].active && r.slots.parked(0) && !r.slots.parked(1) && !r.slots.parked(2));
        CHECK((bl == std::vector<int>{1}));
        CHECK(p.keep_cuts == 1 && p.read_first == 0 && p.st.parked == 1 && sole == 2);
        r.slots.unpark_all();
        CHECK(r.slots[0].active && r.slots.count_active() == 3);
    }
    {   /* K2. the real loop: 3 slots, keep 2: the parked slot runs again after unpark_all; the tokens are the tokens of a run with no cap */
        const std::string in3 = "BGEN 0 4 slot_read=1 1,2\nBGEN 1 4 slot_read=1 5,6\nBGEN 2 4 slot_read=1 8,9\nQUIT\n";
        const SerOut ref = keep_run(3, 0, in3, 4);
        const SerOut o = keep_run(3, 2, in3, 4);
        CHECK(ref.rc == 0 && o.rc == 0 && ref.binds.empty() && ref.steps == 0 && ref.parked == 0);
        CHECK(o.steps >= 1 && o.parked >= 1 && !o.binds.empty());                 /* the cap cut and parked */
        for (int s = 0; s < 3; ++s) CHECK(bt_lines(o, s) == bt_lines(ref, s) && bt_lines(o, s).size() == 4);
        CHECK(n_with(o, "BDONE 0 4 length") == 1 && n_with(o, "BDONE 1 4 length") == 1 && n_with(o, "BDONE 2 4 length") == 1 && n_with(o, "ERR") == 0);
    }
    {   /* K3. one active slot (the other slots free): one bind(sole), no park, no cut */
        Rig r(3);
        CHECK(r.cmd.handle("BGEN 1 3 slot_read=1 5,6"));
        take(r.out);
        r.slots[1].prefill_pos = r.slots[1].prompt_len;
        sv::SchedPlan p;
        p.keep = 2;
        std::vector<int> bl;
        p.bind = [&](int s) { bl.push_back(s); };
        int sole = -1, n = r.slots.count_active(&sole);
        CHECK(n == 1 && sole == 1);
        p.keep_k(r.slots, n, sole);
        CHECK(n == 1 && sole == 1 && (bl == std::vector<int>{1}) && p.st.parked == 0 && p.keep_cuts == 0 && p.read_first == 0 && r.slots[1].active);
    }
    {   /* K4. a reading slot (0) and a writing slot (1): the reading slot runs alone; the bind list is that slot; the writing slot parks */
        Rig r(2);
        CHECK(r.cmd.handle("BGEN 0 3 slot_read=1 1,2") && r.cmd.handle("BGEN 1 3 slot_read=1 5,6"));
        take(r.out);
        r.slots[1].prefill_pos = r.slots[1].prompt_len;
        r.slots[0].t_start = 20; r.slots[1].t_start = 10;       /* the writing slot is the older: only the reading rule can pick slot 0 */
        sv::SchedPlan p;
        p.keep = 2;
        std::vector<int> bl;
        p.bind = [&](int s) { bl.push_back(s); };
        int sole = -1, n = r.slots.count_active(&sole);
        p.keep_k(r.slots, n, sole);
        CHECK(n == 1 && sole == 0 && (bl == std::vector<int>{0}) && r.slots[0].active && !r.slots[1].active && r.slots.parked(1));
        CHECK(p.read_first == 1 && p.keep_cuts == 0 && p.st.parked == 1);
        /* 2 reading slots: the older one (slot 1) */
        Rig r2(2);
        CHECK(r2.cmd.handle("BGEN 0 3 slot_read=1 1,2") && r2.cmd.handle("BGEN 1 3 slot_read=1 5,6"));
        take(r2.out);
        r2.slots[0].t_start = 20; r2.slots[1].t_start = 10;
        sv::SchedPlan p2;
        p2.keep = 2;
        std::vector<int> bl2;
        p2.bind = [&](int s) { bl2.push_back(s); };
        sole = -1; n = r2.slots.count_active(&sole);
        p2.keep_k(r2.slots, n, sole);
        CHECK(n == 1 && sole == 1 && (bl2 == std::vector<int>{1}) && !r2.slots[0].active && r2.slots[1].active && p2.read_first == 1);
    }
    {   /* K5. 2 writing slots, keep 2: no park, no bind, no count */
        Rig r(2);
        CHECK(r.cmd.handle("BGEN 0 3 slot_read=1 1,2") && r.cmd.handle("BGEN 1 3 slot_read=1 5,6"));
        take(r.out);
        for (int s = 0; s < 2; ++s) r.slots[s].prefill_pos = r.slots[s].prompt_len;
        sv::SchedPlan p;
        p.keep = 2;
        int nb = 0;
        p.bind = [&](int) { ++nb; };
        int sole = -1, n = r.slots.count_active(&sole);
        const int sole0 = sole;
        p.keep_k(r.slots, n, sole);
        CHECK(n == 2 && sole == sole0 && nb == 0 && r.slots.count_active() == 2 && p.st.parked == 0 && p.keep_cuts == 0 && p.read_first == 0);
    }
    {   /* K6. keep 0: no call of bind or resident and no change, also with a reading slot and 3 active slots; with keep 2 and no active slot: no effect */
        Rig r(3);
        CHECK(r.cmd.handle("BGEN 0 3 slot_read=1 1,2") && r.cmd.handle("BGEN 1 3 slot_read=1 5,6") && r.cmd.handle("BGEN 2 3 slot_read=1 8,9"));
        take(r.out);
        r.slots[1].prefill_pos = r.slots[1].prompt_len;
        sv::SchedPlan p;
        int nb = 0;
        p.bind = [&](int) { ++nb; };
        p.resident = [&](int) { ++nb; return true; };
        int sole = -1, n = r.slots.count_active(&sole);
        const int sole0 = sole;
        p.keep_k(r.slots, n, sole);
        CHECK(n == 3 && sole == sole0 && nb == 0 && r.slots.count_active() == 3 && p.st.parked == 0 && p.keep_cuts == 0 && p.read_first == 0);
        sv::SchedPlan q;
        q.keep = 2;
        Rig r0(2);
        int s0 = -1, n0 = 0;
        q.keep_k(r0.slots, n0, s0);
        CHECK(n0 == 0 && s0 == -1 && q.keep_cuts == 0);
    }
    {   /* K7. keep 1, 3 writing slots: the cut keeps one slot (the lowest index, resident), the LRU bump binds it, and the one-slot rule binds it again (the order of the old loop :1165 then :1189) */
        Rig r(3);
        CHECK(r.cmd.handle("BGEN 0 3 slot_read=1 1,2") && r.cmd.handle("BGEN 1 3 slot_read=1 5,6") && r.cmd.handle("BGEN 2 3 slot_read=1 8,9"));
        take(r.out);
        for (int s = 0; s < 3; ++s) r.slots[s].prefill_pos = r.slots[s].prompt_len;
        sv::SchedPlan p;
        p.keep = 1;
        std::vector<int> bl;
        p.bind = [&](int s) { bl.push_back(s); };
        int sole = -1, n = r.slots.count_active(&sole);
        p.keep_k(r.slots, n, sole);
        CHECK(n == 1 && sole == 0 && (bl == std::vector<int>{0, 0}) && r.slots.parked(1) && r.slots.parked(2) && p.st.parked == 2 && p.keep_cuts == 1);
    }
    {   /* K8. the cancel of a kept slot (slot 1, at the 3rd plan call), the real loop, keep 2 on 3 slots: all 3 slots end, the cancelled one with the word cancel */
        const SerOut o = keep_run(3, 2, "BGEN 0 6 slot_read=1 1,2\nBGEN 1 9 slot_read=1 5,6\nBGEN 2 6 slot_read=1 8,9\nQUIT\n", 4, 3, 1);
        CHECK(o.rc == 0 && n_with(o, "ERR") == 0);
        CHECK(n_with(o, "BDONE 0 ") == 1 && n_with(o, "BDONE 1 ") == 1 && n_with(o, "BDONE 2 ") == 1);
        bool cancel_seen = false;
        for (const std::string& l : o.lines) if (starts(l, "BDONE 1 ") && l.find("cancel") != std::string::npos) cancel_seen = true;
        CHECK(cancel_seen);
        CHECK(n_with(o, "BDONE 0 6 length") == 1 && n_with(o, "BDONE 2 6 stop") == 1);   /* slot 2 meets the end token 15 (the toy counts up from 9) at its 6th token */
    }
    {   /* K9. no rule copy: SchedPlan calls the 2 core rules and Slots::park; the text holds no compare of t_start (J9) and no modulo; keep_k stands after plan */
        std::FILE* f = std::fopen((std::string(CORE_DIR) + "/one_serve.hpp").c_str(), "rb");
        CHECK(f != nullptr);
        std::string src;
        if (f) { char b[8192]; size_t k; while ((k = std::fread(b, 1, sizeof b, f)) > 0) src.append(b, k); std::fclose(f); }
        const size_t a = src.find("struct SchedPlan {"), e = src.find("class Serve {");
        CHECK(a != std::string::npos && e != std::string::npos && a < e);
        const std::string body = a != std::string::npos && e != std::string::npos ? src.substr(a, e - a) : std::string();
        const size_t pk = body.find("void keep_k(");
        CHECK(pk != std::string::npos && body.find("one_sched_keep(", pk) != std::string::npos && body.find("one_sched_oldest(", pk) != std::string::npos && body.find("slots.park(", pk) != std::string::npos);
        CHECK(body.find("t_start") == std::string::npos && body.find("% P") == std::string::npos);
        CHECK(body.find("void plan(") < pk);
    }
    {   /* L. per-request decode time in engine.log (log_): solo GEN, slot BGEN (BDONE), and 1-token !cont BGEN each write [one-serve] done ... decode_ms=... */
        Rig r(2);
        CHECK(r.cmd.handle("GEN 3 1,2"));
        for (int i = 0; i < 4; ++i) CHECK(r.pass() == 0);
        std::string lg1 = take(r.log);
        CHECK(lg1.find("[one-serve] done cmd=GEN ") != std::string::npos);
        CHECK(lg1.find("gen=3 ") != std::string::npos);
        CHECK(lg1.find("decode_ms=") != std::string::npos && lg1.find("reason=length") != std::string::npos);

        CHECK(r.cmd.handle("BGEN 0 1 1,2"));
        CHECK(r.pass() == 0);
        std::string lg2 = take(r.log);
        CHECK(lg2.find("[one-serve] done cmd=BGEN slot=0 gen=1 ") != std::string::npos && lg2.find("decode_ms=0.0 ") != std::string::npos);

        CHECK(r.cmd.handle("BGEN 1 3 hold=2:15 4,5"));
        for (int i = 0; i < 3; ++i) CHECK(r.pass() == 0);
        std::string lg3 = take(r.log);
        CHECK(lg3.find("[one-serve] done cmd=BGEN slot=1 gen=2 ") != std::string::npos && lg3.find("reason=hold") != std::string::npos);
        const size_t p_dm = lg3.find("decode_ms=");
        CHECK(p_dm != std::string::npos && std::atof(lg3.c_str() + p_dm + 10) >= 0.0);
        take(r.out);
    }

    {   /* P4 (MS-CORE Defect 2, X.2): pair.serve.read_slot_rows limits per-slot read rows while read_chunk scales the batch across slots. */
        auto run_ms_prefill = [](int chunk_val, int slot_cap, int n_slots, int prompt_len, int* pf_passes, int* max_seg_rows, std::vector<std::string>* out_lines) {
            Rig r(n_slots, 512, chunk_val);
            r.step.cfg.read_slot_rows = slot_cap;
            for (int s = 0; s < n_slots; ++s) {
                std::string toks;
                for (int t = 0; t < prompt_len; ++t) toks += (t ? "," : "") + std::to_string((s + t) % (kV - 5));
                const std::string cmd = n_slots == 1 ? ("GEN 4 " + toks) : ("BGEN " + std::to_string(s) + " 4 slot_read=1 " + toks);
                CHECK(r.cmd.handle(cmd));
            }
            while (r.slots.count_active() > 0) CHECK(r.pass() == 0);
            *pf_passes = 0;
            *max_seg_rows = 0;
            for (const auto& b : r.toy.rec.batches) {
                bool has_read = false;
                int cur_slot = -1, cur_cnt = 0;
                for (const auto& row : b) {
                    if (row[1] < prompt_len - 1) has_read = true;
                    if ((int) row[0] == cur_slot) ++cur_cnt;
                    else {
                        if (cur_cnt > *max_seg_rows) *max_seg_rows = cur_cnt;
                        cur_slot = (int) row[0]; cur_cnt = 1;
                    }
                }
                if (cur_cnt > *max_seg_rows) *max_seg_rows = cur_cnt;
                if (has_read) ++(*pf_passes);
            }
            out_lines->clear();
            const char* pfx = n_slots == 1 ? "T " : "BT ";
            for (const std::string& ln : split_lines(take(r.out))) if (starts(ln, pfx)) out_lines->push_back(ln);
        };
        /* n=1 with 38 tokens: chunk=32 + read_slot_rows=8 keeps exact 8,8,8,8,6 (5 passes), identical to chunk=8. */
        int p1_8 = 0, p1_32 = 0, m1_8 = 0, m1_32 = 0;
        std::vector<std::string> t1_8, t1_32;
        run_ms_prefill(8, 0, 1, 38, &p1_8, &m1_8, &t1_8);
        run_ms_prefill(32, 8, 1, 38, &p1_32, &m1_32, &t1_32);
        CHECK(p1_8 == 5 && p1_32 == 5 && m1_32 == 8 && t1_8 == t1_32);
        /* n=4 with 223 tokens: chunk=8 takes 112 passes; chunk=32 + read_slot_rows=8 takes 28 passes (same as n=1 for 223 tokens) with <= 8 rows/slot. */
        int p4_8 = 0, p4_32 = 0, m4_8 = 0, m4_32 = 0;
        std::vector<std::string> bt4_8, bt4_32;
        run_ms_prefill(8, 0, 4, 223, &p4_8, &m4_8, &bt4_8);
        run_ms_prefill(32, 8, 4, 223, &p4_32, &m4_32, &bt4_32);
        std::printf("S2 P4: ms4 prefill passes chunk=8: %d -> chunk=32/slot_rows=8: %d (max_seg=%d)\n", p4_8, p4_32, m4_32);
        CHECK(p4_8 >= 110 && p4_32 == 28 && m4_32 == 8 && bt4_8 == bt4_32 && bt4_8.size() == 16);
        /* n=2 with 223 tokens: read_slot_rows=8 caps each slot at 8 (28 passes), while read_slot_rows=0 gives 16/slot (14 passes). */
        int p2_cap = 0, p2_nocap = 0, m2_cap = 0, m2_nocap = 0;
        std::vector<std::string> bt2_cap, bt2_nocap;
        run_ms_prefill(32, 8, 2, 223, &p2_cap, &m2_cap, &bt2_cap);
        run_ms_prefill(32, 0, 2, 223, &p2_nocap, &m2_nocap, &bt2_nocap);
        CHECK(p2_cap == 28 && m2_cap == 8 && p2_nocap == 14 && m2_nocap == 16 && bt2_cap == bt2_nocap);
        /* Wavefront mixed step (X.2 review point 2): 3 slots reading + 1 slot writing with wave_on=1. */
        {
            const int saved_wave = one_sched_wave_ref();
            one_sched_wave_ref() = 1;
            Rig r(4, 512, 32);
            r.step.cfg.read_slot_rows = 8;
            CHECK(r.cmd.handle("BGEN 0 4 slot_read=1 1,2"));
            while (r.slots[0].reading()) CHECK(r.pass() == 0);
            for (int s = 1; s < 4; ++s) CHECK(r.cmd.handle("BGEN " + std::to_string(s) + " 2 slot_read=1 1,2,3,4,5,6,7,8,9,10"));
            CHECK(r.pass() == 0);
            one_sched_wave_ref() = saved_wave;
            CHECK(!r.toy.rec.batches.empty() && r.toy.rec.batches.back().size() == 25);   /* 1 decode row + 3 * 8 read rows */
        }
        /* Negative read_slot_rows is invalid. */
        {
            Rig r(1, 64, 8);
            r.step.cfg.read_slot_rows = -1;
            CHECK(!r.step.cfg.valid());
        }
    }

    if (g_fail) { std::printf("s2_test: %d check(s) failed\n", g_fail); return 1; }
    std::printf("s2_test: all checks passed\n");
    return 0;
}
EOT
cat > "$O/order_test.cpp" <<'EOT'
// The source-order test of the order rule (as engine/tests/one/serve_order_test.cpp does for ink_serve.h): in Step::finish of one_serve_step.hpp,
// dec_ms is read first, then req_ending, rq.active = false, req_ended; each protocol line (proto::emit) stands AFTER req_ended.
#include <cstdio>
#include <string>
#include <vector>
static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { ++g_fail; std::printf("FAIL order: %s\n", m); } } while (0)
static std::string slurp(const std::string& p) {
    std::string s; std::FILE* f = std::fopen(p.c_str(), "rb"); if (!f) return s;
    char b[8192]; size_t n; while ((n = std::fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
    std::fclose(f); return s;
}
int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: order_test one_serve_step.hpp\n"); return 64; }
    const std::string src = slurp(argv[1]);
    CHECK(!src.empty(), "the header is read");
    const std::string head = "void finish(Req& rq, const char* reason) {";
    const size_t a = src.find(head);
    CHECK(a != std::string::npos, "Step::finish exists");
    if (a == std::string::npos) return 1;
    const size_t b = src.find("\n    }\n", a);   // the close of the method (4 spaces of indent)
    CHECK(b != std::string::npos, "the close of Step::finish is found");
    if (b == std::string::npos) return 1;
    const std::string body = src.substr(a, b - a);
    const size_t pd = body.find("const double dec_ms");
    const size_t pg = body.find("hooks.req_ending");
    const size_t pa = body.find("rq.active = false");
    const size_t pe = body.find("hooks.req_ended");
    CHECK(pd != std::string::npos && pg != std::string::npos && pa != std::string::npos && pe != std::string::npos, "the 4 steps of the request end exist");
    CHECK(pd < pg && pg < pa && pa < pe, "order: dec_ms, req_ending, active = false, req_ended");
    std::vector<size_t> pp;
    for (size_t p = body.find("proto::emit("); p != std::string::npos; p = body.find("proto::emit(", p + 1)) pp.push_back(p);
    CHECK(pp.size() == 4, "finish has 4 protocol lines (DONE solo, DONE and BADM of an unadmitted slot, BDONE)");
    int before = 0;
    for (const size_t p : pp) if (pe == std::string::npos || p < pe) ++before;
    CHECK(before == 0, "no protocol line stands before the request-end hooks");
    CHECK(body.find("line_done(") != std::string::npos && body.find("line_badm(rq.slot, false)") != std::string::npos && body.find("line_bdone(") != std::string::npos, "the line writers of the core are used");
    std::printf(g_fail == 0 ? "PASS order_test: 0 fault(s)\n" : "FAIL order_test: %d fault(s)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
EOT
g++ -std=c++17 -Wall -Wextra -Werror -pthread -DCORE_DIR="\"$C\"" -I "$C" -I "$D/../../../include" "$O/s2_test.cpp" -o "$O/s2_test"   # include/: strata/core/vmm.hpp (one_session_mem.hpp, Step::mem)
g++ -std=c++17 -Wall -Wextra -Werror "$O/order_test.cpp" -o "$O/order_test"
"$O/s2_test"
"$O/order_test" "$C/one_serve_step.hpp"
echo "PASS S2"
