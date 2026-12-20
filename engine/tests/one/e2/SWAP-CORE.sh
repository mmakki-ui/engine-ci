#!/bin/bash
# SWAP-CORE.sh - unit HS-1 (hot swap, the core headers): host test of the swap lines of engine/src/one/core (design: desk/qwen4/plan/rulings/HOTSWAP-DESIGN-F2-15dec.md 1.2, 2, 4.3).
# Needs g++ and python3 only (no CUDA, no card, no box). Prints one line CASE <name> PASS or FAIL for each case, and PASS SWAP-CORE at the end. ASD-STE100.
# Cases of the serve program (the real Slots, Commands, Step, Keep and Serve of the core, with a toy family):
#   F1        finding F1 of Fable: an active request, then SWAP_MODEL, and no more input line. SWAPOK must come within SWAP_TEST_TIMEOUT_MS (default 2000 ms).
#   MUTEX     one swap at a time: SWAP_DRAFTER while a model swap waits (and the reverse) gives SWAPERR, and the call of its hook does not run.
#   DEFER     the lines that wait for a swap run after it in the order of arrival; a line over max_defer gets "ERR busy"; no line is lost.
#   CANCEL    STOP and BSTOP <slot> reach a request line that waits for the swap: DONE (cancel) for GEN, DONE (cancel) and BADM <slot> 0 for BGEN.
#             g: BSTOP takes a whole slot number only ("BSTOP x" cancels no slot); h: only GEN lines (STOP) and BGEN lines of the slot (BSTOP) are targets, a BCO line never; i: a held line with a fault.
#   QUIT      QUIT with a swap that waits (idle, after an active request, with held lines): no swap runs, the line SWAPERR quitting comes, the held lines go (finding S1 of the review).
#   UNLOADED  a model swap that fails and cannot roll back: a request line gets "ERR engine_unloaded"; a SWAP_MODEL loads again.
#   PUMP      the busy hook is not read while a slot is active (0 instructions more on the token path).
# Cases of the part programs (one small program for each part, so that a missing part names itself):
#   PROTO (parse_swap_cmd: the wire form of the amendment, parse_bstop, line_swapok, line_swaperr), SLOTS (set_default_seed, the bool of cancel_solo and cancel_slot, Hooks::busy),
#   FAM (strata_family::probe_file), OVCLEAR (strata_one_ov_clear and a re-resolve), OVRES-C and OVRES-CXX (strata_op_resolve_ov with the rows of the probe, built as C11 and as C++),
#   TDIR (OneTensorDir::clear), LANE (Lane::drain), PARK (ConvDisk counters, ParkStore::start), DRAFT (Draft::clear),
#   (HS-2 fix round 2, finding S2: the PROTO program holds the checks of pct_encode.)
# SWAP_CORE: a test hook. A folder of the core headers (default: engine/src/one/core). The base folder gives the "failing first" lines.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(cd "$D/../../../.." && pwd)
E="$S/engine"
C=${SWAP_CORE:-$E/src/one/core}
T=$(mktemp -d /tmp/swap-core.XXXXXX)
trap 'rm -rf "$T"' EXIT
NFAIL=0
INC=(-I "$C" -I "$E/src" -I "$E/include")
[ -f "$C/one_serve_keep.hpp" ] || { echo "FAIL SWAP-CORE: file missing: $C/one_serve_keep.hpp"; exit 1; }

# ---- static check: the busy hook is read only in the branch of pump() with no active slot (the token path is the else branch and it holds no word busy)
python3 - "$C/one_serve_slots.hpp" <<'PY'
import re, sys
txt = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"int pump\(Intake& in\) \{(.*?)\n    \}\n", txt, re.S)
if not m:
    print("CASE PUMP-STATIC FAIL (pump() not found)"); sys.exit(1)
body = m.group(1)
if "busy" not in body:
    print("CASE PUMP-STATIC FAIL (pump() does not read hooks.busy)"); sys.exit(1)
head, _, tail = body.partition("} else {")
if not tail or "busy" in tail or "busy" not in head:
    print("CASE PUMP-STATIC FAIL (hooks.busy is read outside the branch of no active slot)"); sys.exit(1)
print("CASE PUMP-STATIC PASS")
PY
[ $? -eq 0 ] || NFAIL=$((NFAIL + 1))

# build_run <name> [extra g++ flags]: build $T/<name>.cpp and run it. A program that does not build is one FAIL line (the first error names the missing part).
build_run() {
    local n=$1; shift
    if ! nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread "${INC[@]}" "$@" "$T/$n.cpp" -o "$T/$n" 2> "$T/$n.err"; then
        echo "CASE $n FAIL (does not build: $(grep -m1 -E 'error' "$T/$n.err" | sed -e 's/^[^ ]* error: //' -e 's/^.*error: //' | cut -c1-150))"
        NFAIL=$((NFAIL + 1))
        return
    fi
    "$T/$n" "$T/$n.d" > "$T/$n.out" 2>&1
    local rc=$?
    cat "$T/$n.out"
    if [ $rc -ne 0 ] && ! grep -q '^CASE' "$T/$n.out"; then echo "CASE $n FAIL (exit $rc)"; fi
    if [ $rc -ne 0 ] || grep -q '^  FAIL\|^CASE .* FAIL' "$T/$n.out"; then NFAIL=$((NFAIL + 1)); fi
    return 0
}

# ================================================================== the serve program
cat > "$T/serve.cpp" <<'CPP'
#include "one_serve_keep.hpp"
#include "one_huge.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sv = strata::one::serve;
namespace pr = strata::one::proto;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)
struct Case {
    const char* name; int before;
    explicit Case(const char* n) : name(n), before(g_fail) {}
    ~Case() { std::printf("CASE %s %s\n", name, g_fail == before ? "PASS" : "FAIL"); }
};

/* The parts that the core has and the base has not: the shims let this program build on the base too, so that the base FAILS the case and does not stop the build. */
template <class H> auto wire_busy(H& h, std::function<bool()> f, int) -> decltype(h.busy = f, void()) { h.busy = f; }
template <class H> void wire_busy(H&, std::function<bool()>, long) {}
template <class K> auto mark_unloaded(K& k, int) -> decltype(k.set_unloaded(true), void()) { k.set_unloaded(true); }
template <class K> void mark_unloaded(K&, long) {}
template <class K> auto unloaded_now(K& k, int) -> decltype(k.unloaded(), int()) { return k.unloaded() ? 1 : 0; }
template <class K> int unloaded_now(K&, long) { return -1; }

static const int kV = 16, kHid = 2;
static const uint64_t kSeed = 7001;

/* the toy family of KEEP.sh: the next token is (token + 1) % V; the image of a slot is 8 bytes */
struct Toy {
    int n_reset = 0;
    std::vector<float> buf;
    strata_fam_state row = {"st", 8, STRATA_FAM_RB_LENGTH, 1};
};
static int toy_accepts(strata_family*, const strata_one_facts*, char*, size_t) { return 0; }
static int toy_open(strata_family*, const strata_reader*, char*, size_t) { return 0; }
static void toy_close(strata_family*) {}
static const strata_fam_state* toy_spec(strata_family* f, int* n) { *n = 1; return &static_cast<Toy*>(f->self)->row; }
static int toy_slot_open(strata_family*, int) { return 0; }
static void toy_slot_reset(strata_family* f, int) { ++static_cast<Toy*>(f->self)->n_reset; }
static int toy_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
    Toy* t = static_cast<Toy*>(f->self);
    int nw = 0;
    for (int i = 0; i < b->n; ++i) if (b->rows[i].want_logits) ++nw;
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
static int toy_save(strata_family*, int, int64_t pos, void* image) { int32_t v[2] = {static_cast<int32_t>(pos), 0x5A5A}; if (image != nullptr) std::memcpy(image, v, 8); return 0; }
static int toy_restore(strata_family*, int, int64_t, const void*) { return 0; }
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
static int line_index(const std::string& all, const std::string& prefix, int nth = 1) {
    std::istringstream is(all); std::string l; int i = 0, seen = 0;
    while (std::getline(is, l)) { if (l.rfind(prefix, 0) == 0 && ++seen == nth) return i; ++i; }
    return -1;
}
static std::vector<int32_t> ids(int n, int off = 0) { std::vector<int32_t> v; for (int i = 0; i < n; ++i) v.push_back(static_cast<int32_t>((off + i) % 14 + 1)); return v; }
static std::string join(const std::vector<int32_t>& v) { std::string s; for (size_t i = 0; i < v.size(); ++i) { if (i) s += ","; s += std::to_string(v[i]); } return s; }
static std::string slurp(const std::string& p) { std::ifstream f(p); std::stringstream ss; ss << f.rdbuf(); return ss.str(); }
/* wait until the file holds `count` lines that start with `needle`; false after `ms` */
static bool wait_lines(const std::string& path, const char* needle, int count, int ms) {
    for (int t = 0; t <= ms; t += 5) {
        if (line_index(slurp(path), needle, count) >= 0) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return false;
}

/* The wiring of unit MAIN (one_main.cpp): the 4 hooks of the commands and the 3 hooks of the loop. busy is the new one (HS-2 wires it in the main). */
struct Rig {
    Toy toy;
    strata_family fam;
    std::FILE* out;
    std::FILE* log;
    sv::Slots slots;
    sv::Commands cmd;
    sv::Step step;
    sv::Keep keep;
    Rig(int n_slots, int max_defer, const char* out_path = nullptr)
        : fam(make_toy(&toy)), out(out_path != nullptr ? std::fopen(out_path, "w+") : std::tmpfile()), log(std::tmpfile()), slots(n_slots, kSeed), cmd(slots, &fam, out, log, 64),
          step(&fam, out, log, mk()), keep(slots, &fam, out, log) {
        sv::KeepConfig kc;
        kc.ckpt_min_prompt = 16; kc.max_defer = static_cast<size_t>(max_defer);
        std::string why;
        CHECK(keep.init(kc, &why));
        cmd.hidden = kHid;
        cmd.hooks.pre = [this](const std::string& l) { return keep.pre(l); };
        cmd.hooks.reuse = [this](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [this](sv::Req& r, int u) { keep.started(r, u); };
        wire_busy(cmd.hooks, [this]() { return keep.swap_pending(); }, 0);
        step.hooks.ckpt_save = [this](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.read_fed = [this](sv::Req& r, int fed, int n) { keep.read_fed(r, fed, n); };
        step.hooks.poisoned = [this](sv::Req& r) { keep.poisoned(r); };
    }
    ~Rig() { std::fclose(out); std::fclose(log); }
    static sv::StepConfig mk() { sv::StepConfig c; c.vocab = kV; c.max_ctx = 64; c.chunk = 8; c.hidden = kHid; return c; }
    int pass() { int sole = -1; int n = slots.count_active(&sole); keep.first_step(slots, n, sole); return step.run_pass(slots, n); }
    void run_all(int max = 200) { for (int i = 0; i < max && slots.count_active() > 0; ++i) CHECK(pass() == 0); CHECK(slots.count_active() == 0); }
    void cancel_pass() { cmd.cancel_pass([this](sv::Req& rq, const char* why) { step.finish(rq, why); }); }
    void swap_ok(const char* text) {
        keep.swap.begin_model = [](const std::string&, bool, std::string&) { return true; };
        keep.swap.run_model = [text](double, std::string& t) { t = text; return true; };
    }
};

/* The whole loop on a fixed input: every line is in the queue of the Intake before the loop starts, so that the loop reads them in the same order on each run. The loop ends by itself
 * (QUIT, or the end of the input). Returns the exit code of Serve::run; text gets the lines out. */
static int run_text(Rig& r, const std::string& input, int n_lines, std::string& text) {
    std::istringstream* ss = new std::istringstream(input);   /* never freed: the reader thread can run after the test */
    sv::Intake& in = sv::Intake::create(*ss);
    for (int i = 0; i < 2000 && in.depth() < n_lines; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(in.depth() == n_lines);
    sv::Serve loop(r.slots, r.cmd, r.step, in);
    loop.hooks.idle = [&]() { return r.keep.idle(r.cmd); };
    loop.hooks.at_end = [&](sv::Slots& s) { r.keep.at_end(s); };
    loop.hooks.plan = [&](sv::Slots& s, int& n, int& sole) { r.keep.first_step(s, n, sole); };
    const int rc = loop.run();
    text = take(r.out);
    return rc;
}
static int count_lines(const std::string& all, const char* prefix) {
    int n = 0;
    while (line_index(all, prefix, n + 1) >= 0) ++n;
    return n;
}

int main() {
    { const int sr[strata::one::sample::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64}; strata::one::sample::serve_rows_set(sr); }

    /* ---- F1: an active request, SWAP_MODEL, and no trailing line ---- */
    {
        Case c("F1");
        char dtmpl[] = "/tmp/swap_f1.XXXXXX";
        const std::string dir = mkdtemp(dtmpl);
        const std::string outp = dir + "/out", fifo = dir + "/in";
        const char* env = std::getenv("SWAP_TEST_TIMEOUT_MS");
        const int bound = env != nullptr ? std::atoi(env) : 2000;
        Rig r(2, 4, outp.c_str());
        r.swap_ok("model m1");
        CHECK(mkfifo(fifo.c_str(), 0600) == 0);
        const int wfd = open(fifo.c_str(), O_RDWR);
        CHECK(wfd >= 0);
        const std::string first = "GEN 2 " + join(ids(12)) + "\nSWAP_MODEL m1\n";
        CHECK(write(wfd, first.data(), first.size()) == static_cast<ssize_t>(first.size()));
        std::ifstream* ss = new std::ifstream(fifo);   /* never freed: the reader thread can run after the test */
        sv::Intake& in = sv::Intake::create(*ss);
        for (int i = 0; i < 2000 && in.depth() < 2; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(in.depth() == 2);
        sv::Serve loop(r.slots, r.cmd, r.step, in);
        loop.hooks.idle = [&]() { return r.keep.idle(r.cmd); };
        loop.hooks.at_end = [&](sv::Slots& s) { r.keep.at_end(s); };
        loop.hooks.plan = [&](sv::Slots& s, int& n, int& sole) { r.keep.first_step(s, n, sole); };
        int rc = -1;
        std::thread th([&]() { rc = loop.run(); });
        const bool swapped = wait_lines(outp, "SWAPOK", 1, bound);   /* the base: the loop waits for a line in wait_next and the swap never runs */
        CHECK(swapped);
        if (swapped) {   /* the loop is alive after the swap: a new request runs */
            const std::string g = "GEN 2 " + join(ids(10, 2)) + "\n";
            CHECK(write(wfd, g.data(), g.size()) == static_cast<ssize_t>(g.size()));
            CHECK(wait_lines(outp, "DONE ", 2, bound));
        }
        close(wfd);   /* the end of the input: the loop ends (the base loop ends here too, so that the test never hangs) */
        th.join();
        CHECK(rc == 0);
        const std::string t = slurp(outp);
        CHECK(line_index(t, "DONE ", 1) >= 0 && line_index(t, "SWAPOK model m1") > line_index(t, "DONE ", 1));   /* the active request ends first: the swap never cuts it */
        if (g_fail) std::printf("--- lines of the loop run ---\n%s---\n", t.c_str());
        std::filesystem::remove_all(dir);
    }

    /* ---- MUTEX: one swap at a time ---- */
    {
        Case c("MUTEX");
        Rig r(2, 4);
        std::vector<std::string> calls;
        r.keep.swap.begin_model = [&](const std::string& l, bool already, std::string& err) { calls.push_back("bm:" + l + (already ? ":already" : "")); if (already) { err = "model_busy"; return false; } return true; };
        r.keep.swap.begin_drafter = [&](const std::string& l, bool already, std::string& err) { calls.push_back("bd:" + l + (already ? ":already" : "")); if (already) { err = "drafter_busy"; return false; } return true; };
        r.keep.swap.run_model = [&](double, std::string& t) { calls.push_back("rm"); t = "model m1"; return true; };
        r.keep.swap.run_drafter = [&](double, std::string& t) { calls.push_back("rd"); t = "drafter d1"; return true; };
        CHECK(r.cmd.handle("GEN 2 " + join(ids(30, 3))) && r.pass() == 0 && r.slots[0].active);   /* a read is under way: the swap waits */
        take(r.out);
        CHECK(r.cmd.handle("SWAP_MODEL a"));
        CHECK(r.keep.swap_pending());
        CHECK(r.cmd.handle("SWAP_DRAFTER p s"));
        CHECK(has_line(take(r.out), "SWAPERR swap_already_pending"));
        CHECK(r.cmd.handle("SWAP_MODEL b"));            /* the same kind: the hook says it */
        CHECK(has_line(take(r.out), "SWAPERR model_busy"));
        CHECK((calls == std::vector<std::string>{"bm:SWAP_MODEL a", "bm:SWAP_MODEL b:already"}));   /* the hook of the drafter was not asked */
        r.run_all();
        CHECK(r.keep.idle(r.cmd) == sv::kIdleContinue);
        CHECK(has_line(take(r.out), "SWAPOK model m1") && !r.keep.swap_pending());
        CHECK(calls.back() == "rm" && std::count(calls.begin(), calls.end(), std::string("rd")) == 0);
        calls.clear();
        CHECK(r.cmd.handle("SWAP_DRAFTER p s"));        /* the reverse order */
        CHECK(r.cmd.handle("SWAP_MODEL a"));
        CHECK(has_line(take(r.out), "SWAPERR swap_already_pending"));
        CHECK((calls == std::vector<std::string>{"bd:SWAP_DRAFTER p s"}));
        CHECK(r.keep.idle(r.cmd) == sv::kIdleContinue);
        CHECK(has_line(take(r.out), "SWAPOK drafter d1") && std::count(calls.begin(), calls.end(), std::string("rm")) == 0);
        CHECK(r.keep.idle(r.cmd) == sv::kIdleNone);
    }

    /* ---- DEFER: the lines wait in order of arrival; the line over max_defer is refused; the replay keeps the order ---- */
    {
        Case c("DEFER");
        Rig r(2, 3);
        r.swap_ok("model m1");
        CHECK(r.cmd.handle("GEN 2 " + join(ids(30, 3))) && r.pass() == 0 && r.slots[0].active);
        CHECK(r.cmd.handle("SWAP_MODEL a"));
        take(r.out);
        CHECK(r.cmd.handle("BCO 1 1,2,3"));
        CHECK(r.cmd.handle("BGEN 0 2 slot_read=1 " + join(ids(5))));
        CHECK(r.cmd.handle("BGEN 1 2 slot_read=1 " + join(ids(6))));
        CHECK(r.keep.deferred() == 3 && take(r.out).empty());
        CHECK(r.cmd.handle("GEN 2 1,2,3"));
        CHECK(has_line(take(r.out), "ERR busy: model swap draining") && r.keep.deferred() == 3);
        r.run_all();
        CHECK(r.keep.idle(r.cmd) == sv::kIdleContinue && r.keep.deferred() == 0);
        const std::string t = take(r.out);
        const int i_swap = line_index(t, "SWAPOK model m1"), i_bco = line_index(t, "BCOK 1 3"), i_b0 = line_index(t, "BADM 0 1"), i_b1 = line_index(t, "BADM 1 1");
        CHECK(i_swap >= 0 && i_bco > i_swap && i_b0 > i_bco && i_b1 > i_b0);   /* the swap, then the 3 lines in the order of arrival */
        CHECK(r.slots[0].active && r.slots[1].active);
        r.run_all();
    }

    /* ---- CANCEL: STOP and BSTOP reach a request line that waits ---- */
    {
        Case c("CANCEL");
        Rig r(2, 4);
        r.swap_ok("model m1");
        /* a: an active solo request wins: STOP cancels it and the held line stays */
        CHECK(r.cmd.handle("GEN 2 " + join(ids(30, 3))) && r.pass() == 0);
        CHECK(r.cmd.handle("SWAP_MODEL a"));
        CHECK(r.cmd.handle("GEN 2 1,2,3"));
        take(r.out);
        CHECK(r.cmd.handle("STOP"));
        CHECK(r.slots[0].cancelled && r.keep.deferred() == 1 && !has_line(take(r.out), "DONE"));
        r.cancel_pass();
        CHECK(has_line(take(r.out), "DONE ") && r.slots.count_active() == 0);
        CHECK(r.keep.idle(r.cmd) == sv::kIdleContinue);   /* the held GEN runs after the swap */
        CHECK(r.slots[0].active);
        r.run_all();
        take(r.out);
        /* b: the held GEN only (a BGEN is active): STOP cancels the held line, DONE with the reason cancel, and the BGEN runs on */
        CHECK(r.cmd.handle("BGEN 1 8 " + join(ids(30, 3))) && r.pass() == 0 && r.slots[1].active);
        CHECK(r.cmd.handle("SWAP_MODEL a"));
        CHECK(r.cmd.handle("GEN 2 1,2,3"));
        CHECK(r.keep.deferred() == 1);
        take(r.out);
        CHECK(r.cmd.handle("STOP"));
        CHECK(take(r.out) == "DONE 0 3 0.0 0.0 cancel 0 0 0\n");
        CHECK(r.keep.deferred() == 0 && !r.slots[1].cancelled);
        r.run_all();
        CHECK(r.keep.idle(r.cmd) == sv::kIdleContinue);
        take(r.out);
        CHECK(r.slots.count_active() == 0);   /* the cancelled line did not run after the swap */
        /* c: BSTOP <slot>: the active request of the slot first; the held BGEN of the slot second, with DONE (cancel) and BADM <slot> 0 (it was never admitted) */
        CHECK(r.cmd.handle("BGEN 1 8 " + join(ids(30, 3))) && r.pass() == 0 && r.slots[1].active);
        CHECK(r.cmd.handle("SWAP_MODEL a"));
        CHECK(r.cmd.handle("BGEN 1 2 slot_read=1 1,2,3,4"));
        CHECK(r.keep.deferred() == 1);
        take(r.out);
        CHECK(r.cmd.handle("BSTOP 1"));
        CHECK(r.slots[1].cancelled && r.keep.deferred() == 1 && take(r.out).empty());
        r.cancel_pass();
        take(r.out);
        CHECK(r.slots.count_active() == 0);
        CHECK(r.cmd.handle("BSTOP 1"));
        CHECK(take(r.out) == "DONE 0 4 0.0 0.0 cancel 0 0 0\nBADM 1 0\n" && r.keep.deferred() == 0);
        CHECK(r.keep.idle(r.cmd) == sv::kIdleContinue);
        CHECK(r.slots.count_active() == 0);
        take(r.out);
        /* d: nothing waits: STOP and BSTOP give no line (no ERR) */
        CHECK(r.cmd.handle("STOP") && r.cmd.handle("BSTOP 0") && r.cmd.handle("BSTOP 5") && take(r.out).empty());
        /* e: the order. STOP takes the first held GEN, BSTOP the first held BGEN of its slot; the other lines keep their place */
        CHECK(r.cmd.handle("BGEN 1 8 " + join(ids(30, 3))) && r.pass() == 0);
        CHECK(r.cmd.handle("SWAP_MODEL a"));
        CHECK(r.cmd.handle("GEN 2 1,2,3") && r.cmd.handle("BGEN 0 2 1,2,3,4") && r.cmd.handle("GEN 2 1,2,3,4,5"));
        CHECK(r.keep.deferred() == 3);
        take(r.out);
        CHECK(r.cmd.handle("STOP") && take(r.out) == "DONE 0 3 0.0 0.0 cancel 0 0 0\n" && r.keep.deferred() == 2);
        CHECK(r.cmd.handle("BSTOP 0") && take(r.out) == "DONE 0 4 0.0 0.0 cancel 0 0 0\nBADM 0 0\n" && r.keep.deferred() == 1);
        CHECK(r.cmd.handle("STOP") && take(r.out) == "DONE 0 5 0.0 0.0 cancel 0 0 0\n" && r.keep.deferred() == 0);
        r.run_all();
        CHECK(r.keep.idle(r.cmd) == sv::kIdleContinue);
        CHECK(r.slots.count_active() == 0 && has_line(take(r.out), "SWAPOK"));
        /* f: BSTOP <slot> takes the line of ITS slot, not the first BGEN line (3 slots: slot 2 runs, the lines of slot 0 and slot 1 wait) */
        {
            Rig q(3, 4);
            q.swap_ok("model m1");
            CHECK(q.cmd.handle("BGEN 2 8 " + join(ids(30, 3))) && q.pass() == 0 && q.slots[2].active);
            CHECK(q.cmd.handle("SWAP_MODEL a"));
            CHECK(q.cmd.handle("BGEN 0 2 1,2,3,4") && q.cmd.handle("BGEN 1 2 1,2,3,4,5,6"));
            take(q.out);
            CHECK(q.cmd.handle("BSTOP 1"));
            CHECK(take(q.out) == "DONE 0 6 0.0 0.0 cancel 0 0 0\nBADM 1 0\n" && q.keep.deferred() == 1);   /* the line of slot 0 stays */
            q.run_all();
            CHECK(q.keep.idle(q.cmd) == sv::kIdleContinue);
            CHECK(q.slots[0].active && !q.slots[1].active);   /* only the line of slot 0 runs after the swap */
            q.run_all();
        }
        /* g: finding S2 of the review. BSTOP <slot> takes a whole number 0 <= slot < slots and nothing else. On the base std::atoi("x") is 0: "BSTOP x" cancelled the slot 0
         * (the running request and the held BGEN of the slot 0). A line with a bad slot does nothing and gives no line. */
        {
            Rig q(2, 4);
            q.swap_ok("model m1");
            const char* const bad[] = {"BSTOP x", "BSTOP -1", "BSTOP 2", "BSTOP 9", "BSTOP 0x", "BSTOP 1 0", "BSTOP  0", "BSTOP ", "BSTOP 99999999999"};
            CHECK(q.cmd.handle("BGEN 0 2 " + join(ids(30, 3))) && q.pass() == 0 && q.slots[0].active);   /* slot 0 runs */
            take(q.out);
            for (const char* b : bad) CHECK(q.cmd.handle(b));
            CHECK(!q.slots[0].cancelled && take(q.out).empty());   /* the running request of the slot 0 is not cancelled by a bad slot */
            q.run_all();
            take(q.out);
            CHECK(q.cmd.handle("BGEN 1 8 " + join(ids(30, 3))) && q.pass() == 0 && q.slots[1].active);
            CHECK(q.cmd.handle("SWAP_MODEL a"));
            CHECK(q.cmd.handle("BGEN 0 2 1,2,3,4"));   /* the line of slot 0 waits */
            take(q.out);
            for (const char* b : bad) CHECK(q.cmd.handle(b));
            for (const char* b : bad) CHECK(q.keep.pre(b));   /* the hook alone (any caller, not only Commands): a BSTOP with no slot is taken and does nothing */
            CHECK(q.keep.deferred() == 1 && take(q.out).empty() && !q.slots[1].cancelled);   /* the held line of slot 0 stays */
            CHECK(q.cmd.handle("BSTOP 0") && take(q.out) == "DONE 0 4 0.0 0.0 cancel 0 0 0\nBADM 0 0\n" && q.keep.deferred() == 0);   /* a good slot still cancels it */
            q.run_all();
            CHECK(q.keep.idle(q.cmd) == sv::kIdleContinue);
        }
        /* h: a held line is a target by its kind: STOP takes a GEN line, BSTOP <slot> takes a BGEN line of that slot. A BCO line is never a target, and a GEN line is no target of BSTOP. */
        {
            Rig q(2, 8);
            q.swap_ok("model m1");
            CHECK(q.cmd.handle("BGEN 1 8 " + join(ids(30, 3))) && q.pass() == 0);
            CHECK(q.cmd.handle("SWAP_MODEL a"));
            CHECK(q.cmd.handle("BCO 0 1,2,3") && q.cmd.handle("GEN 2 1,2,3") && q.cmd.handle("BGEN 0 2 1,2,3,4"));
            CHECK(q.keep.deferred() == 3);
            take(q.out);
            CHECK(q.cmd.handle("BSTOP 0") && take(q.out) == "DONE 0 4 0.0 0.0 cancel 0 0 0\nBADM 0 0\n" && q.keep.deferred() == 2);   /* the BGEN of the slot 0 goes; BCO and GEN stay */
            CHECK(q.cmd.handle("BSTOP 0") && take(q.out).empty() && q.keep.deferred() == 2);                                              /* BCO 0 and GEN are no target of BSTOP 0 */
            CHECK(q.cmd.handle("STOP") && take(q.out) == "DONE 0 3 0.0 0.0 cancel 0 0 0\n" && q.keep.deferred() == 1);                    /* the GEN goes */
            CHECK(q.cmd.handle("STOP") && take(q.out).empty() && q.keep.deferred() == 1);                                                 /* the BCO line is no target of STOP */
            q.run_all();
            CHECK(q.keep.idle(q.cmd) == sv::kIdleContinue && q.keep.deferred() == 0);
            CHECK(has_line(take(q.out), "BCOK 0 3"));   /* the BCO line was not lost: it ran after the swap */
        }
        /* i: a held line with a fault. STOP answers a held GEN line that does not parse with its ERR line at once and the line goes (it would get the same ERR after the swap). A held BGEN
         * line that does not parse has no slot that anyone can read, so BSTOP leaves it; the replay gives its ERR line once. */
        {
            Rig q(3, 4);
            q.swap_ok("model m1");
            CHECK(q.cmd.handle("BGEN 2 8 " + join(ids(30, 3))) && q.pass() == 0 && q.slots[2].active);
            CHECK(q.cmd.handle("SWAP_MODEL a"));
            CHECK(q.cmd.handle("GEN 2") && q.cmd.handle("BGEN 1 8"));
            CHECK(q.keep.deferred() == 2);
            take(q.out);
            CHECK(q.cmd.handle("STOP") && take(q.out) == "ERR expected: GEN <max_new> [k=v ...] <ids>\n" && q.keep.deferred() == 1);
            CHECK(q.cmd.handle("BSTOP 1") && take(q.out).empty() && q.keep.deferred() == 1);
            q.run_all();
            CHECK(q.keep.idle(q.cmd) == sv::kIdleContinue && q.keep.deferred() == 0);
            const std::string t = take(q.out);
            CHECK(count_lines(t, "ERR expected: BGEN <slot> <max_new> [k=v ...] <ids>") == 1);
            CHECK(t.find("cancel") == std::string::npos);   /* no cancel line for the line with a fault */
            if (g_fail) std::printf("--- lines of the replay ---\n%s---\n", t.c_str());
        }
    }

    /* ---- QUIT: finding S1 of the review. QUIT with a swap that waits. The old model stays and the loop ends: no swap runs for a process that is about to end. ---- */
    {
        Case c("QUIT");
        int runs = 0, druns = 0;
        auto wire = [&](Rig& r) {
            r.keep.swap.begin_model = [](const std::string&, bool, std::string&) { return true; };
            r.keep.swap.begin_drafter = [](const std::string&, bool, std::string&) { return true; };
            r.keep.swap.run_model = [&runs](double, std::string& t) { ++runs; t = "model m1"; return true; };
            r.keep.swap.run_drafter = [&druns](double, std::string& t) { ++druns; t = "drafter d1"; return true; };
        };
        std::string o;
        /* a: no slot runs: the loop reads SWAP_MODEL and QUIT together and goes to the idle hook with the swap set (the base ran the swap here) */
        {
            Rig r(2, 4); wire(r); runs = 0;
            CHECK(run_text(r, "SWAP_MODEL m1\nQUIT\n", 2, o) == 0);
            CHECK(runs == 0 && count_lines(o, "SWAPERR quitting") == 1 && !has_line(o, "SWAPOK") && !r.keep.swap_pending() && !r.keep.unloaded());
        }
        /* b: a request runs, then SWAP_MODEL, then QUIT: the request ends first, the next loop top sees QUIT with no active slot and leaves at once (the base: the swap is never answered) */
        {
            Rig r(2, 4); wire(r); runs = 0;
            CHECK(run_text(r, "GEN 2 " + join(ids(12)) + "\nSWAP_MODEL m1\nQUIT\n", 3, o) == 0);
            CHECK(runs == 0 && count_lines(o, "DONE ") == 1 && count_lines(o, "SWAPERR quitting") == 1 && !has_line(o, "SWAPOK") && !r.keep.swap_pending());
            CHECK(line_index(o, "SWAPERR quitting") > line_index(o, "DONE "));
        }
        /* c: lines that wait go with the swap: no DONE for them, no line is run after QUIT */
        {
            Rig r(2, 4); wire(r); runs = 0;
            CHECK(run_text(r, "GEN 2 " + join(ids(12)) + "\nSWAP_MODEL m1\nGEN 2 1,2,3\nBGEN 1 2 1,2,3,4\nQUIT\n", 5, o) == 0);
            CHECK(runs == 0 && count_lines(o, "DONE ") == 1 && count_lines(o, "SWAPERR quitting") == 1 && r.keep.deferred() == 0 && r.slots.count_active() == 0);
        }
        /* d: the drafter swap is the same kind of swap: idle and after a request */
        {
            Rig r(2, 4); wire(r); druns = 0;
            CHECK(run_text(r, "SWAP_DRAFTER p\nQUIT\n", 2, o) == 0);
            CHECK(druns == 0 && count_lines(o, "SWAPERR quitting") == 1 && !has_line(o, "SWAPOK") && !r.keep.swap_pending());
            Rig q(2, 4); wire(q); druns = 0;
            CHECK(run_text(q, "GEN 2 " + join(ids(12)) + "\nSWAP_DRAFTER p\nQUIT\n", 3, o) == 0);
            CHECK(druns == 0 && count_lines(o, "DONE ") == 1 && count_lines(o, "SWAPERR quitting") == 1 && !q.keep.swap_pending());
        }
        /* e: the control: the same lines with no QUIT run the swap (the end of the input is no QUIT) */
        {
            Rig r(2, 4); wire(r); runs = 0;
            CHECK(run_text(r, "SWAP_MODEL m1\n", 1, o) == 0);
            CHECK(runs == 1 && has_line(o, "SWAPOK model m1") && !has_line(o, "SWAPERR"));
        }
        /* f: the swap is taken BEFORE the held lines replay (swap_kind_ and unloaded_ first): a line that waits runs after a good swap, and gets ERR engine_unloaded after a bad swap
         * that cannot roll back. The loop ends by the end of the input. */
        {
            Rig r(2, 4); wire(r); runs = 0;
            CHECK(run_text(r, "GEN 2 " + join(ids(12)) + "\nSWAP_MODEL m1\nGEN 2 1,2,3\n", 3, o) == 0);
            CHECK(runs == 1 && count_lines(o, "DONE ") == 2 && line_index(o, "SWAPOK model m1") < line_index(o, "DONE ", 2));
            Rig q(2, 4);
            q.keep.swap.begin_model = [](const std::string&, bool, std::string&) { return true; };
            q.keep.swap.run_model = [&q](double, std::string& t) { mark_unloaded(q.keep, 0); t = "boom; rolled_back=0"; return false; };
            CHECK(run_text(q, "GEN 2 " + join(ids(12)) + "\nSWAP_MODEL m1\nGEN 2 1,2,3\n", 3, o) == 0);
            CHECK(count_lines(o, "DONE ") == 1 && count_lines(o, "ERR engine_unloaded") == 1 && line_index(o, "SWAPERR boom") < line_index(o, "ERR engine_unloaded"));
        }
    }

    /* C11. STOP removes only the waiting GEN. The outstanding batch drains, then
     * both kinds of swap must release even the idle slot's shared KV before open. */
    {
        Case c("EPOCH");
        // Account a parked image in the host ledger, without pinning OS pages.
        struct Image : sv::ParkedState {
            bool booked = one_pin_reserve("epoch", 64);
            ~Image() override { if (booked) one_pin_release("epoch", 64); }
            size_t bytes() const override { return 64; }
            bool serialize(std::vector<uint8_t>&) const override { return false; }
        };
        one_huge_cap_set_gb(0.001);
        const auto baseline = one_pin_total();
        for (bool model : {false, true}) {
            strata::one::SessionMem mem;
            strata::one::SessionMem::Cfg cfg;
            cfg.align = 8; cfg.pos_b[0] = 16; cfg.max_slots = 2; cfg.room_b = 4096;
            cfg.prefix_on = true; cfg.pfx_keep_max = 1; cfg.pfx_budget_b = 1024;
            std::string why;
            Rig r(2, 4);
            CHECK(mem.init(cfg, &why) && mem.open_slot(0, 64, &why) && mem.open_slot(1, 64, &why));
            r.keep.bind_mem(mem, 64);
            const auto prefix = ids(8);
            CHECK(mem.ensure(0, 8, &why) && mem.set_len(0, 8, &why));
            CHECK(r.keep.share.keep(0, prefix.data(), 8) == 8);
            sv::ParkPort port;
            port.can_park = [] { return true; };
            port.layout_identity = [] { return std::string("toy;"); };
            port.park = [](int, int) { return std::make_unique<Image>(); };
            port.unpark = [](int, int, sv::ParkedState&) { return false; };
            r.keep.park.start(port, {}, nullptr, r.log);
            CHECK(r.keep.park.keep_shared(0, prefix.data(), 8, 0, 1, 1024) == 8);
            r.slots[0].cached_prefix = r.slots[0].prompt_ckpt_prefix = prefix;
            int opens = 0;
            auto& swap = r.keep.swap;
            swap.begin_model = swap.begin_drafter = [](const std::string&, bool, std::string&) { return true; };
            auto reopen = [&](double, std::string& text) {
                ++opens;
                CHECK(!r.slots.count_active() && !mem.kept_count() && !mem.used_bytes() && mem.audit());
                CHECK(!r.keep.park.has_shared() && one_pin_total() == baseline);
                for (int s = 0; s < 2; ++s) {
                    CHECK(mem.is_open(s) && mem.blocks(s).empty());
                    CHECK(r.slots[s].cached_prefix.empty() && r.slots[s].prompt_ckpt_prefix.empty());
                }
                r.keep.set_unloaded(model);
                text = model ? "reopen failed rolled_back=0" : "drafter d2";
                return !model;
            };
            if (model) swap.run_model = reopen;
            else swap.run_drafter = reopen;
            CHECK(r.cmd.handle("BGEN 1 8 " + join(ids(30, 3))) && r.pass() == 0 && r.slots[1].active);
            CHECK(r.cmd.handle(model ? "SWAP_MODEL a" : "SWAP_DRAFTER p"));
            CHECK(r.cmd.handle("GEN 2 1,2,3") && r.cmd.handle("BGEN 0 2 slot_read=1 " + join(ids(12))));
            CHECK(r.keep.deferred() == 2 && r.cmd.handle("STOP") && r.keep.deferred() == 1);
            CHECK(!r.slots[1].cancelled && r.slots[1].active);
            r.run_all();
            CHECK(!opens && mem.kept_count() == 1 && mem.ref(0) == 2 && mem.audit());
            CHECK(r.keep.park.has_shared() && one_pin_total() == baseline + 64);
            CHECK(r.slots[0].cached_prefix == prefix && !r.slots[1].cached_prefix.empty());
            CHECK(r.keep.idle(r.cmd) == sv::kIdleContinue && opens == 1 && !r.keep.deferred());
            const std::string out = take(r.out);
            const int stop = line_index(out, "DONE 0 3 0.0 0.0 cancel ");
            const int done = line_index(out, "BDONE 1 ");
            const int reply = line_index(out, model ? "SWAPERR reopen failed rolled_back=0" : "SWAPOK drafter d2");
            CHECK(stop >= 0 && done > stop && reply > done);
            CHECK(line_index(out, model ? "ERR engine_unloaded" : "BADM 0 1") > reply);
            CHECK(count_lines(out, "SWAP") == 1 && r.keep.unloaded() == model);
            CHECK(r.slots.count_active() == (model ? 0 : 1) && !r.slots[1].active);
            if (!model) {
                CHECK(r.slots[0].reused_tokens == 0 && r.slots[0].pfx_tokens == 0);
                r.run_all();
                CHECK(count_lines(take(r.out), "BDONE 0 ") == 1);
            }
            CHECK(!mem.kept_count() && mem.audit());
            CHECK(!r.keep.park.has_shared() && one_pin_total() == baseline);
        }
    }

    /* ---- UNLOADED: the swap failed and the roll back failed ---- */
    {
        Case c("UNLOADED");
        Rig r(2, 4);
        int runs = 0;
        bool fail_next = true;
        r.keep.swap.begin_model = [](const std::string&, bool, std::string&) { return true; };
        r.keep.swap.begin_drafter = [](const std::string&, bool, std::string&) { return true; };
        r.keep.swap.run_model = [&](double, std::string& t) {
            ++runs;
            if (fail_next) { mark_unloaded(r.keep, 0); t = "boom; rolled_back=0"; return false; }
            t = "model m2";
            return true;
        };
        CHECK(r.cmd.handle("GEN 2 " + join(ids(30, 3))) && r.pass() == 0);
        CHECK(r.cmd.handle("SWAP_MODEL a"));
        CHECK(r.cmd.handle("GEN 2 1,2,3"));
        r.run_all();
        take(r.out);
        CHECK(r.keep.idle(r.cmd) == sv::kIdleContinue);
        const std::string t = take(r.out);
        CHECK(has_line(t, "SWAPERR boom; rolled_back=0") && has_line(t, "ERR engine_unloaded"));   /* the held line is answered, not run */
        CHECK(unloaded_now(r.keep, 0) == 1 && r.slots.count_active() == 0);
        CHECK(r.cmd.handle("GEN 2 1,2,3") && r.cmd.handle("BGEN 1 2 1,2,3") && r.cmd.handle("BCO 0 1,2"));
        const std::string t2 = take(r.out);
        CHECK(line_index(t2, "ERR engine_unloaded", 3) >= 0 && r.slots.count_active() == 0);
        CHECK(r.cmd.handle("SWAP_DRAFTER p s") && has_line(take(r.out), "SWAPERR engine_unloaded"));
        CHECK(r.cmd.handle("STOP") && r.cmd.handle("BSTOP 1") && take(r.out).empty());
        fail_next = false;
        CHECK(r.cmd.handle("SWAP_MODEL b"));            /* the way back */
        CHECK(r.keep.swap_pending());
        CHECK(r.keep.idle(r.cmd) == sv::kIdleContinue && runs == 2);
        CHECK(has_line(take(r.out), "SWAPOK model m2") && unloaded_now(r.keep, 0) == 0);
        CHECK(r.cmd.handle("GEN 2 1,2,3") && r.slots[0].active);
        r.run_all();
        CHECK(!r.cmd.handle("QUIT") && r.cmd.quit_requested());
    }

    /* ---- PUMP: the busy hook is not read while a slot is active ---- */
    {
        Case c("PUMP");
        Rig r(2, 4);
        int calls = 0;
        wire_busy(r.cmd.hooks, [&calls]() { ++calls; return true; }, 0);
        CHECK(r.cmd.handle("GEN 2 " + join(ids(30, 3))) && r.pass() == 0 && r.slots[0].active);
        std::istringstream* ss = new std::istringstream("BYIELD 1\nBYIELD 2\n");   /* never freed: the reader thread can run after the test */
        sv::Intake& in = sv::Intake::create(*ss);
        for (int i = 0; i < 2000 && in.depth() < 2; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(r.cmd.pump(in) == 0 && calls == 0);
        r.run_all();
    }

    if (g_fail) { std::printf("serve program: %d check(s) failed\n", g_fail); return 1; }
    return 0;
}
CPP
build_run serve

# ================================================================== the part programs
cat > "$T/PROTO.cpp" <<'CPP'
#include "one_proto.hpp"
#include <cstdio>
namespace pr = strata::one::proto;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)
int main() {
    /* The wire form of the amendment (findings B4 a and S6 of the review): SWAP_MODEL (--model <path> [--model <path> ...] | <path>) [facts=<path>] [pair=<path>] [id=<tag>]
     * and SWAP_DRAFTER (off | <path>) [kind=<dkind>] [id=<tag>]. The words are the words of the option --model of one_main.cpp (one shard each; a pack directory is ONE path). No digest. */
    const std::string h64(64, 'a');
    const std::string pack = "/data/models/strata/models/deepseek-v4.1-flash-ISTA-DAS-Coder";   /* the row model_dir of engine/data/one/gen/ds.model-facts.txt:45: a directory */
    pr::ParsedSwap s;
    std::string err;
    auto one = [&](const std::string& line) { s = pr::ParsedSwap(); err.clear(); return pr::parse_swap_cmd(line, s, err); };
    CHECK(one("SWAP_MODEL --model /m/a.gguf") && s.cmd == "SWAP_MODEL" && s.paths == std::vector<std::string>{"/m/a.gguf"} && s.id.empty() && s.kv.empty());
    CHECK(one("SWAP_MODEL /m/a.gguf id=t1") && s.paths == std::vector<std::string>{"/m/a.gguf"} && s.id == "t1" && s.kv.empty());                         /* one path: the short form */
    CHECK(one("SWAP_MODEL --model /m/s1.gguf --model /m/s2.gguf --model /m/s3.gguf id=t") && s.paths == (std::vector<std::string>{"/m/s1.gguf", "/m/s2.gguf", "/m/s3.gguf"}));   /* shards, in line order */
    CHECK(one("SWAP_MODEL /m/a%20b.gguf") && s.paths == std::vector<std::string>{"/m/a b.gguf"});                                                              /* the short form is decoded too */
    CHECK(one("SWAP_MODEL --model " + pack + " id=t") && s.paths == std::vector<std::string>{pack});                                                        /* a pack directory: one path */
    CHECK(one("SWAP_MODEL " + pack) && s.paths == std::vector<std::string>{pack} && s.id.empty());
    CHECK(one("SWAP_MODEL --model /m/a%20b.gguf --model /m/c%3Dd.gguf") && s.paths == (std::vector<std::string>{"/m/a b.gguf", "/m/c=d.gguf"}));            /* each path is decoded */
    CHECK(one("SWAP_MODEL  /m/a.gguf   facts=/x/f%20g.txt pair=/x/p.txt id=abc") && s.paths.size() == 1 && s.id == "abc" && s.kv.size() == 2 &&
          s.kv[0].first == "facts" && s.kv[0].second == "/x/f g.txt" && s.kv[1].first == "pair" && s.kv[1].second == "/x/p.txt");
    CHECK(one("SWAP_MODEL --model /m/a.gguf id=" + h64) && s.id == h64);                                                                                         /* the id is a tag: the engine does not read it as a digest */
    CHECK(one("SWAP_DRAFTER off") && s.cmd == "SWAP_DRAFTER" && s.paths == std::vector<std::string>{"off"} && s.kv.empty());                                 /* a drafter kind is a word, not a file */
    CHECK(one("SWAP_DRAFTER /d/drafter.safetensors kind=dflash2 id=x") && s.paths == std::vector<std::string>{"/d/drafter.safetensors"} && s.id == "x" && s.kv.size() == 1 && s.kv[0].first == "kind" && s.kv[0].second == "dflash2");
    // F2-REV-S6: an optional opaque tag of 1..128 printable non-space ASCII bytes.
    for (const std::string cmd : {"SWAP_MODEL --model /m/a", "SWAP_DRAFTER off"}) {
        const std::string prefix = cmd + " id=";
        const std::string limit = "!%20=" + std::string(123, '~');
        CHECK(one(cmd) && s.id.empty());
        CHECK(one(prefix + "!") && s.id == "!");
        CHECK(one(prefix + limit) && s.id == limit);
        CHECK(!one(prefix) && err == "bad_args: bad id");
        CHECK(!one(prefix + limit + "x") && err == "bad_args: bad id");
        CHECK(!one(prefix + "a b") && err.rfind("bad_args:", 0) == 0);
        for (unsigned char ch : {0, 9, 13, 31, 127, 128, 255}) {
            CHECK(!one(prefix + "a" + static_cast<char>(ch) + "b") && err == "bad_args: bad id");
        }
    }
    CHECK(!one("SWAP_MODEL") && err.rfind("bad_args", 0) == 0);
    CHECK(!one("SWAP_MODEL   ") && err.rfind("bad_args", 0) == 0);
    CHECK(!one("SWAP_MODEL facts=/x/f.txt id=t") && err.rfind("bad_args", 0) == 0);                                                                              /* keys alone: no path */
    CHECK(!one("SWAP_MODEL --model") && err.rfind("bad_args", 0) == 0);                                                                                          /* --model with no value */
    CHECK(!one("SWAP_MODEL --model /a --model") && err.rfind("bad_args", 0) == 0);
    CHECK(!one("SWAP_MODEL /a /b") && err.rfind("bad_args", 0) == 0);                                                                                            /* 2 short paths: use --model */
    CHECK(!one("SWAP_MODEL --model /a /b") && err.rfind("bad_args", 0) == 0);                                                                                    /* the 2 forms in one line */
    CHECK(!one("SWAP_MODEL /a --model /b") && err.rfind("bad_args", 0) == 0);
    CHECK(!one("SWAP_MODEL /m/a.gguf " + h64) && err.rfind("bad_args", 0) == 0 && err.find("sha") == std::string::npos);                                    /* the old digest field is gone: no bad_sha256 */
    CHECK(!one("SWAP_MODEL /m/a.gguf xyz") && err.rfind("bad_args", 0) == 0 && err.find("sha") == std::string::npos);
    CHECK(!one("SWAP_MODEL --model /m/a%00b.gguf") && err.rfind("bad_args", 0) == 0);                                                                         /* a decoded NUL would cut the path */
    CHECK(!one("SWAP_MODEL /a =x") && err.rfind("bad_args", 0) == 0);                                                                                            /* a key with no name */
    CHECK(!one("SWAP_DRAFTER") && err.rfind("bad_args", 0) == 0);
    CHECK(!one("SWAP_DRAFTER --model /d/x") && err.rfind("bad_args", 0) == 0);                                                                                   /* the drafter takes one word, not --model */
    CHECK(!one("SWAP_DRAFTER /d/a /d/b") && err.rfind("bad_args", 0) == 0);
    CHECK(!one("GEN 2 1,2") && err.rfind("bad_args", 0) == 0);
    /* BSTOP <slot> (finding S2): a whole number 0 <= slot < n, nothing else */
    int sl = -7;
    CHECK(pr::parse_bstop("BSTOP 1", 2, sl) && sl == 1 && pr::parse_bstop("BSTOP 0", 2, sl) && sl == 0 && pr::parse_bstop("BSTOP +1", 2, sl) && sl == 1);
    sl = -7;
    CHECK(!pr::parse_bstop("BSTOP x", 2, sl) && !pr::parse_bstop("BSTOP -1", 2, sl) && !pr::parse_bstop("BSTOP 2", 2, sl) && !pr::parse_bstop("BSTOP 1x", 2, sl) &&
          !pr::parse_bstop("BSTOP  1", 2, sl) && !pr::parse_bstop("BSTOP 1 ", 2, sl) && !pr::parse_bstop("BSTOP ", 2, sl) && !pr::parse_bstop("BSTOP", 2, sl) &&
          !pr::parse_bstop("BSTOP 99999999999", 2, sl) && !pr::parse_bstop("STOP 1", 2, sl) && !pr::parse_bstop("BSTOP 0", 0, sl) && sl == -7);                   /* a bad line leaves the slot as it was */
    CHECK(pr::line_swapok("model m1") == "SWAPOK model m1" && pr::line_swaperr("bad_args: x") == "SWAPERR bad_args: x");
    /* pct_encode (HS-2 finding S2): the file name in SWAPOK model=. A space, a control byte, 0x7f and "%" become %XX; the decode gives the name back. */
    CHECK(pr::pct_encode("M x.bin") == "M%20x.bin" && pr::pct_encode("a%b") == "a%25b" && pr::pct_encode("a\tb\n") == "a%09b%0A" && pr::pct_encode("plain-1.2_x.bin") == "plain-1.2_x.bin" && pr::pct_encode("").empty());
    { const std::string nm = std::string("a b%20c\x7f") + "\x01" + "d%" + "\xc3\xa9"; CHECK(pr::pct_decode(pr::pct_encode(nm)) == nm); CHECK(pr::pct_encode(nm).find(' ') == std::string::npos); }
    std::printf("CASE PROTO %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
CPP
build_run PROTO

cat > "$T/SLOTS.cpp" <<'CPP'
#include "one_serve_slots.hpp"
#include <cstdio>
#include <random>
namespace sv = strata::one::serve;
namespace pr = strata::one::proto;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)
static pr::ParsedGen gen(const char* line) { pr::ParsedGen pg; std::string e; if (!pr::parse_gen_cmd(line, pg, e)) std::printf("  FAIL parse %s\n", line); return pg; }
int main() {
    sv::Slots s(2, 100);
    s.set_default_seed(777);                                   /* a new model has its own pair.serve.seed */
    sv::Req& r0 = s[0];
    s.begin(gen("GEN 2 1,2"), r0, 0.0);
    { std::mt19937_64 ref(777); CHECK(r0.rng() == ref()); }   /* no seed on the line: the new default */
    s.begin(gen("GEN 2 seed=5 1,2"), r0, 0.0);
    { std::mt19937_64 ref(5); CHECK(r0.rng() == ref()); }     /* a seed on the line wins */
    /* STOP and BSTOP tell the caller if they found a running request (the answer decides if a line that waits is cancelled) */
    sv::Slots t(2, 1);
    CHECK(!t.cancel_solo() && !t.cancel_slot(0) && !t.cancel_slot(5) && !t.cancel_slot(-1));
    t.begin(gen("BGEN 1 2 1,2"), t[1], 0.0);
    CHECK(!t.cancel_solo() && t.cancel_slot(1) && t[1].cancelled && !t.cancel_slot(0));
    t.begin(gen("GEN 2 1,2"), t[0], 0.0);
    CHECK(t.cancel_solo() && t[0].cancelled);
    sv::Hooks h;
    h.busy = []() { return true; };
    CHECK(h.busy());
    std::printf("CASE SLOTS %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
CPP
build_run SLOTS

cat > "$T/FAM.cpp" <<'CPP'
#include "one_family.hpp"
#include <cstdio>
#include <cstring>
#include <type_traits>
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)
static int toy_probe(strata_family*, const char* const* shards, int n, strata_one_facts*, char* why, size_t nwhy) {
    if (n != 2 || shards == nullptr) { std::snprintf(why, nwhy, "n=%d", n); return -1; }
    return std::strcmp(shards[1], "b.gguf") == 0 ? 0 : -1;
}
int main() {
    strata_family f;
    std::memset(&f, 0, sizeof f);
    static_assert(std::is_same<decltype(f.probe_file), int (*)(struct strata_family*, const char* const*, int, strata_one_facts*, char*, size_t)>::value, "probe_file signature");
    CHECK(f.probe_file == nullptr);                 /* optional: a family that does not set it is valid and the swap path takes no facts from the file */
    f.probe_file = toy_probe;
    const char* shards[2] = {"a.gguf", "b.gguf"};
    char why[32] = "";
    CHECK(f.probe_file(&f, shards, 2, nullptr, why, sizeof why) == 0);
    CHECK(f.probe_file(&f, shards, 1, nullptr, why, sizeof why) == -1 && std::strcmp(why, "n=1") == 0);
    std::printf("CASE FAM %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
CPP
build_run FAM

cat > "$T/OVCLEAR.cpp" <<'CPP'
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "one_core.hpp"
#include "one_params.hpp"
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)
static void wr(const std::string& p, const char* t) { FILE* f = std::fopen(p.c_str(), "wb"); if (f != nullptr) { std::fputs(t, f); std::fclose(f); } }
/* one resolve of the global table with the facts of an Inkling2 like family: the row m.drafter.file gives the switch INK_DF2_FILE (the data of params_sw_test.cpp) */
static int resolve(const std::string& d, const char* model_text) {
    wr(d + "/prof.txt", "FORM|one-profile-1\nFAMILY|any|m.n_layers>0\n");
    wr(d + "/pc.txt", "probe.stage_thp 0\n");
    wr(d + "/model.txt", model_text);
    wr(d + "/pair.txt", "verify.fixed_us 15310\n");
    strata_oc_facts f;
    strata_oc_facts_init(&f);
    strata_oc_set(&f, "engine", "ink");
    strata_oc_set(&f, "r.sw.m.drafter.file", "INK_DF2_FILE");
    const int rc = strata_op_resolve((d + "/prof.txt").c_str(), (d + "/pc.txt").c_str(), (d + "/model.txt").c_str(), (d + "/pair.txt").c_str(), "B", &f, strata_op_global(), nullptr);
    strata_oc_facts_free(&f);
    return rc;
}
int main(int argc, char** argv) {
    if (argc < 2) return 64;
    const std::string d = argv[1];
    ::mkdir(d.c_str(), 0755);
    unsetenv("INK_DF2_FILE");
    strata_one_ov_set("A", "1"); strata_one_ov_set("B", "2"); strata_one_ov_set("C", "3");
    CHECK(strata_one_ov_count() == 3);
    strata_one_ov_clear();
    CHECK(strata_one_ov_count() == 0 && strata_one_ov_get("A") == nullptr && strata_one_ov_get("C") == nullptr);
    strata_one_ov_clear();                                       /* an empty overlay: no fault */
    strata_one_ov_set("A", "9");                                 /* the overlay works again */
    CHECK(strata_one_ov_count() == 1 && std::strcmp(strata_one_ov_get("A"), "9") == 0);
    strata_one_ov_clear();
    /* the reason for the clear: a re-resolve that no longer has a row leaves the old value in the overlay */
    CHECK(resolve(d, "n_layers 4\ndrafter.file /x/drafter.st\n") == 0);
    CHECK(strata_one_ov_get("INK_DF2_FILE") != nullptr && std::strcmp(strata_one_ov_get("INK_DF2_FILE"), "/x/drafter.st") == 0);
    CHECK(resolve(d, "n_layers 4\n") == 0);                      /* the new model has no drafter file */
    CHECK(strata_one_ov_get("INK_DF2_FILE") != nullptr);         /* stale: the resolver only sets */
    strata_one_ov_clear();
    CHECK(resolve(d, "n_layers 4\n") == 0);
    CHECK(strata_one_ov_get("INK_DF2_FILE") == nullptr);         /* after the clear the overlay is what the new facts say */
    strata_one_ov_clear();
    std::printf("CASE OVCLEAR %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
CPP
build_run OVCLEAR

# ---- OVRES (finding B4 b of the review): strata_op_resolve_ov takes the rows that the probe of the new model file found IN MEMORY, before the rules run. The old 8-argument call is
# the same call with no rows. one_params.hpp is C11 (gcc -std=c11 -Wall -Wextra -Werror -Wc++-compat): ONE source is built twice, as C11 and as C++.
cat > "$T/ovres.c" <<'CSRC'
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "one_core.hpp"
#include "one_params.hpp"
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { printf("  FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)
static void wr(const char* dir, const char* name, const char* text) {
    char p[600];
    FILE* f;
    snprintf(p, sizeof p, "%s/%s", dir, name);
    f = fopen(p, "wb");
    if (f != NULL) { fputs(text, f); fclose(f); }
}
int main(int argc, char** argv) {
    char prof[600], pcf[600], mdl[600], pair[600];
    strata_oc_facts f, extra;
    const char* d;
    const char* v;
    int rc;
    if (argc < 3) return 64;
    d = argv[1];
    mkdir(d, 0755);
    snprintf(prof, sizeof prof, "%s/prof.txt", d);
    snprintf(pcf, sizeof pcf, "%s/pc.txt", d);
    snprintf(mdl, sizeof mdl, "%s/model.txt", d);
    snprintf(pair, sizeof pair, "%s/pair.txt", d);
    /* the rule needs m.swaptest > 0; the disk file of the OLD model says 0; the probe of the NEW file finds 5 in memory */
    wr(d, "prof.txt", "FORM|one-profile-1\nFAMILY|any|m.n_layers>0\nSET|STRATA_ONE_SWAPTEST|7|m.swaptest>0|HS-1 test row\n");
    wr(d, "pc.txt", "probe.stage_thp 0\n");
    wr(d, "model.txt", "n_layers 4\nswaptest 0\n");
    wr(d, "pair.txt", "verify.fixed_us 15310\n");
    unsetenv("STRATA_ONE_SWAPTEST");
    strata_one_ov_clear();
    /* 1: the 8-argument call: the disk row decides, the rule gives no match */
    strata_oc_facts_init(&f);
    rc = strata_op_resolve(prof, pcf, mdl, pair, "B", &f, strata_op_global(), NULL);
    strata_oc_facts_free(&f);
    CHECK(rc == 0 && strata_one_ov_get("STRATA_ONE_SWAPTEST") == NULL);
    /* 2: the 9-argument call with no rows is the same call */
    strata_oc_facts_init(&f);
    rc = strata_op_resolve_ov(prof, pcf, mdl, pair, "B", NULL, &f, strata_op_global(), NULL);
    strata_oc_facts_free(&f);
    CHECK(rc == 0 && strata_one_ov_get("STRATA_ONE_SWAPTEST") == NULL);
    /* 3: the rows of the probe win over the disk row, and the disk rows that they do not name stay */
    strata_oc_facts_init(&extra);
    strata_oc_set(&extra, "m.swaptest", "5");
    strata_oc_facts_init(&f);
    strata_one_ov_clear();
    rc = strata_op_resolve_ov(prof, pcf, mdl, pair, "B", &extra, &f, strata_op_global(), NULL);
    v = strata_one_ov_get("STRATA_ONE_SWAPTEST");
    CHECK(rc == 0 && v != NULL && strcmp(v, "7") == 0);
    CHECK(strata_oc_get(&f, "m.swaptest") != NULL && strcmp(strata_oc_get(&f, "m.swaptest"), "5") == 0);
    CHECK(strata_oc_get(&f, "m.n_layers") != NULL && strcmp(strata_oc_get(&f, "m.n_layers"), "4") == 0);
    CHECK(extra.n == 1 && strcmp(extra.a[0].v, "5") == 0);   /* the rows of the caller are read only */
    strata_oc_facts_free(&f);
    /* 4: the same facts, 8-argument call again: the stale overlay is not the answer of the resolver (the swap clears it first) */
    strata_one_ov_clear();
    strata_oc_facts_init(&f);
    rc = strata_op_resolve(prof, pcf, mdl, pair, "B", &f, strata_op_global(), NULL);
    strata_oc_facts_free(&f);
    CHECK(rc == 0 && strata_one_ov_get("STRATA_ONE_SWAPTEST") == NULL);
    strata_oc_facts_free(&extra);
    strata_one_ov_clear();
    printf("CASE %s %s\n", argv[2], g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
CSRC
if nice -n 19 gcc -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -Wc++-compat -I "$C" -x c "$T/ovres.c" -o "$T/ovres_c" -lm 2> "$T/ovres_c.err"; then
    "$T/ovres_c" "$T/ovres_c.d" OVRES-C > "$T/ovres_c.out" 2>&1 || NFAIL=$((NFAIL + 1))
    cat "$T/ovres_c.out"
else
    echo "CASE OVRES-C FAIL (does not build: $(grep -m1 -E 'error' "$T/ovres_c.err" | sed -e 's/^.*error: //' | cut -c1-150))"
    NFAIL=$((NFAIL + 1))
fi
if nice -n 19 g++ -std=c++17 -Wall -Wextra -Werror -I "$C" -x c++ "$T/ovres.c" -o "$T/ovres_cxx" 2> "$T/ovres_cxx.err"; then
    "$T/ovres_cxx" "$T/ovres_cxx.d" OVRES-CXX > "$T/ovres_cxx.out" 2>&1 || NFAIL=$((NFAIL + 1))
    cat "$T/ovres_cxx.out"
else
    echo "CASE OVRES-CXX FAIL (does not build: $(grep -m1 -E 'error' "$T/ovres_cxx.err" | sed -e 's/^.*error: //' | cut -c1-150))"
    NFAIL=$((NFAIL + 1))
fi

cat > "$T/DRAFT.cpp" <<'CPP'
#include "one_serve_draft.hpp"
#include <cstdio>
#include <cstring>
namespace sv = strata::one::serve;
namespace pr = strata::one::proto;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)
/* a toy family: the checks below end before a family call */
static int toy_ok(strata_family*, const strata_one_facts*, char*, size_t) { return 0; }
static int toy_open(strata_family*, const strata_reader*, char*, size_t) { return 0; }
static void toy_close(strata_family*) {}
static const strata_fam_state* toy_spec(strata_family*, int* n) { *n = 0; return nullptr; }
static int toy_slot_open(strata_family*, int) { return 0; }
static void toy_slot_reset(strata_family*, int) {}
static int toy_step(strata_family*, const strata_fam_batch*, strata_fam_out* out) { std::memset(out, 0, sizeof *out); return 0; }
static int toy_commit(strata_family*, int, int) { return 0; }
static int toy_save(strata_family*, int, int64_t, void*) { return -1; }
static int toy_restore(strata_family*, int, int64_t, const void*) { return -1; }
/* a toy drafter that needs tap rows and counts its resets */
struct TD { int resets = 0; strata_dr_needs needs; strata_drafter port; };
static int td_open(strata_drafter*, const strata_reader*, const strata_dr_target*, char*, size_t) { return 0; }
static int td_propose(strata_drafter*, int, int32_t, int64_t, const strata_dr_budget*, strata_dr_tree*) { return 0; }
static void td_observe(strata_drafter*, int, const strata_dr_taps*, int64_t, int) {}
static void td_result(strata_drafter*, int, const strata_dr_tree*, const int*, int) {}
static void td_reset(strata_drafter* d, int) { ++static_cast<TD*>(d->self)->resets; }
static void td_close(strata_drafter*) {}
static void td_init(TD& t) {
    std::memset(&t.needs, 0, sizeof t.needs);
    t.needs.n_taps = 1;
    std::memset(&t.port, 0, sizeof t.port);
    t.port.needs = &t.needs; t.port.open = td_open; t.port.propose = td_propose; t.port.observe = td_observe; t.port.result = td_result;
    t.port.reset = td_reset; t.port.close = td_close; t.port.self = &t;
}
int main() {
    strata_family fam;
    std::memset(&fam, 0, sizeof fam);
    fam.accepts = toy_ok; fam.open = toy_open; fam.close = toy_close; fam.spec = toy_spec; fam.slot_open = toy_slot_open;
    fam.slot_reset = toy_slot_reset; fam.step = toy_step; fam.commit = toy_commit; fam.save = toy_save; fam.restore = toy_restore;
    std::FILE* out = std::tmpfile();
    std::FILE* log = std::tmpfile();
    sv::StepConfig sc;
    sc.vocab = 16; sc.max_ctx = 64; sc.chunk = 8;
    sv::Slots slots(2, 7001);
    sv::Step step(&fam, out, log, sc);
    sv::Draft draft(step, &fam, out, log);
    draft.cfg.max_draft = 4; draft.cfg.head_tree = 8; draft.cfg.head_fused = 12; draft.cfg.forest = 0; draft.cfg.tap_elem_bytes = 0;
    draft.on = true;
    TD d1, d2;
    td_init(d1); td_init(d2);
    /* a drafter with tap rows and 2 slots needs tap_elem_bytes: the count of tap drafters is read in run() */
    draft.add(&d1.port);
    CHECK(draft.n_drafters() == 1);
    CHECK(draft.run(slots, 0, -1) == sv::kDraftFatal);
    draft.clear();                                              /* the swap: the drafters of the old model go (they are closed by their owner after this call) */
    CHECK(draft.n_drafters() == 0);
    CHECK(draft.run(slots, 0, -1) == sv::kDraftNo);             /* no drafter, no tap count left: the plain pass */
    /* the track of a slot: a request that the old drafter knew is new for a drafter that comes after the clear */
    draft.cfg.tap_elem_bytes = 4;
    draft.add(&d1.port);
    pr::ParsedGen pg;
    std::string e;
    CHECK(pr::parse_gen_cmd("GEN 2 1,2", pg, e));
    slots.begin(pg, slots[0], 5.0);
    slots[0].prompt_len = 4;                                    /* the request still reads its prompt: the pass is the plain pass (no family call in this program) */
    CHECK(draft.run(slots, 1, 0) == sv::kDraftNo && d1.resets == 1);   /* the first run: the drafter is reset for the request that starts */
    CHECK(draft.run(slots, 1, 0) == sv::kDraftNo && d1.resets == 1);   /* the same request: no second reset */
    draft.clear();
    draft.add(&d2.port);
    CHECK(draft.run(slots, 1, 0) == sv::kDraftNo && d2.resets == 1);   /* the track of the old drafter is gone: the new drafter is reset for this request too */
    std::fclose(out); std::fclose(log);
    std::printf("CASE DRAFT %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
CPP
build_run DRAFT

cat > "$T/TDIR.cpp" <<'CPP'
#include "one_loader.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)
int main(int argc, char** argv) {
    using strata::one::loader::OneTensorDir;
    using strata::one::loader::OneTensorDesc;
    using strata::one::loader::detect;
    using strata::one::loader::Format;
    if (argc != 2 || !std::filesystem::create_directory(argv[1])) return 1;
    std::filesystem::current_path(argv[1]);
    auto header = [](const char* path, const std::string& bytes, Format expected) {
        std::ofstream file(path, std::ios::binary);
        file << bytes;
        file.close();
        CHECK(file.good());
        if (detect(path) != expected) {
            std::printf("  FAIL detect(%s) expected %s\n", path, strata::one::loader::format_name(expected));
            ++g_fail;
        }
    };
    const std::string magic("STRATA\0\1", 8);
    header("extensionless", "GGUF", Format::Gguf);   // B05
    header("native", magic, Format::Strata);
    header("wrong.strata", "GGUF", Format::Gguf);
    header("wrong.gguf", magic, Format::Strata);
    header("cut", "GGU", Format::Unknown);
    header("partial", magic.substr(0, 7), Format::Unknown);
    header("bad", std::string("STRATA\0\2", 8), Format::Unknown);
    header("cut.gguf", "GGU", Format::Gguf);   // fallback is a hint, not an open
    header("cut.strata", "", Format::Strata);
    CHECK(std::filesystem::create_directory("pack.gguf"));
    CHECK(detect("pack.gguf", "ds4.txt") == Format::Gguf);
    header("pack.gguf/ds4.txt", "", Format::Unknown);
    CHECK(detect("pack.gguf", "ds4.txt") == Format::PackDir);
    CHECK(detect("pack.gguf") == Format::Gguf);
    OneTensorDir d;
    const int f0 = d.add_file("a.gguf");
    OneTensorDesc t;
    t.name = "blk.0.w"; t.file_idx = f0; t.bytes = 64;
    CHECK(f0 == 0 && d.add(t) == 0 && d.size() == 1 && d.file_count() == 1 && d.find("blk.0.w") != nullptr && d.total_bytes() == 64);
    OneTensorDesc dup = t; dup.file_idx = d.add_file("b.gguf");
    CHECK(d.add(dup) != 0);                                    /* the same name in two files: refused (the second model would be a load of 2 models) */
    d.clear();                                                 /* the swap closes the old model: the directory holds nothing of it */
    CHECK(d.size() == 0 && d.file_count() == 0 && d.find("blk.0.w") == nullptr && d.total_bytes() == 0);
    const int g0 = d.add_file("b.gguf");
    t.file_idx = g0;
    CHECK(g0 == 0 && d.add(t) == 0 && d.size() == 1 && d.find("blk.0.w")->file_idx == 0);   /* the new model starts at index 0: not 2 models, and no refusal for its names */
    std::printf("CASE TDIR %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
CPP
build_run TDIR

cat > "$T/LANE.cpp" <<'CPP'
#include "one_lane.hpp"
#include <chrono>
#include <cstdio>
#include <thread>
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)
/* a toy format: each row of the output is 1.0; the call takes 30 ms, so that a job is still in the pool when submit returns */
static void toy_rows(const one_cpu_fmt*, const one_mat*, int r0, int r1, const float* const*, const void* const*, int n, float* const* y) {
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    for (int i = 0; i < n; ++i) for (int r = r0; r < r1; ++r) y[i][r - r0] = 1.0f;
}
int main() {
    namespace L = strata::one::lane;
    one_cpu_fmt f;
    std::memset(&f, 0, sizeof f);
    f.id = 9001; f.name = "toy"; f.rows = toy_rows; f.source = "SWAP-CORE.sh";
    CHECK(L::register_fmt(f, nullptr) == 1);
    L::Lane lane(1);
    lane.drain();                                              /* no job: nothing to wait for */
    const int rows[1] = {0};
    one_lane_group g;
    std::memset(&g, 0, sizeof g);
    g.expert = 0; g.fmt = 9001; g.fmt_dn = 9001; g.n = 1; g.rows = rows; g.units = 2; g.hid = 2; g.nh = 1; g.lim = 10.0f; g.rb_gu = 1; g.rb_dn = 1;
    float x[2] = {1.0f, 2.0f}, y[2] = {0.0f, 0.0f};
    one_lane_job job;
    std::memset(&job, 0, sizeof job);
    job.n_groups = 1; job.groups = &g; job.x = x; job.x_stride = 2; job.y = y;
    CHECK(lane.submit(job) > 0);
    CHECK(y[0] == 0.0f && y[1] == 0.0f);                       /* the down round runs in the wait: the job is in the pool, not done */
    lane.drain();                                              /* a swap must not close the model under a job in the pool */
    CHECK(y[0] == 1.0f && y[1] == 1.0f);
    lane.drain();                                              /* a second call: nothing to wait for */
    y[0] = y[1] = 0.0f;
    CHECK(lane.submit(job) > 0);                               /* the lane works again after a drain */
    lane.drain();
    CHECK(y[0] == 1.0f && y[1] == 1.0f);
    std::printf("CASE LANE %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
CPP
build_run LANE

cat > "$T/PARK.cpp" <<'CPP'
#include "one_park.hpp"
#include <cstdio>
#include <filesystem>
#include <unistd.h>
namespace sv = strata::one::serve;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)
struct St : sv::ParkedState {
    size_t bytes() const override { return 8; }
    bool serialize(std::vector<uint8_t>& o) const override { o.assign(8, 7); return true; }
};
int main() {
    namespace fs = std::filesystem;
    char tmpl[] = "/tmp/swap_park.XXXXXX";
    const std::string dir = mkdtemp(tmpl);
    const std::vector<uint8_t> payload(4000, 5);
    std::string err;
    /* ConvDisk::open: the counters are the counters of THIS open (the log line of ParkStore::start prints them), and a file of another model file is removed */
    {
        strata::one::ConvDisk d;
        CHECK(d.open(dir, 1u << 20, "toy;A.gguf:100;", err));
        CHECK(d.save({1, 2}, {}, payload.data(), payload.size(), err) && d.save({1, 2, 3}, {}, payload.data(), payload.size(), err));   /* the second turn supersedes the first */
        CHECK(d.count() == 1 && d.written_bytes() > 0 && d.superseded() == 1);
        CHECK(d.open(dir, 1u << 20, "toy;A.gguf:100;", err));    /* the same model file: its conversation stays */
        CHECK(d.count() == 1 && d.written_bytes() == 0 && d.superseded() == 0 && d.dropped() == 0 && d.evicted() == 0);
        CHECK(d.open(dir, 1u << 20, "toy;A.gguf:200;", err));    /* the same name, another size = another file */
        CHECK(d.count() == 0 && d.dropped() == 1 && d.written_bytes() == 0);
        CHECK(d.open(dir, 1u << 20, "toy;B.gguf:200;", err));    /* the count of dropped files of the open before is not counted again */
        CHECK(d.count() == 0 && d.dropped() == 0);
        fs::remove_all(dir); fs::create_directories(dir);
        CHECK(d.open(dir, 6000, "toy;B.gguf:200;", err));        /* a cap of one file: the second file evicts the first */
        CHECK(d.save({1}, {}, payload.data(), payload.size(), err) && d.save({9}, {}, payload.data(), payload.size(), err));
        CHECK(d.count() == 1 && d.evicted() == 1);
        CHECK(d.open(dir, 1u << 20, "toy;B.gguf:200;", err));
        CHECK(d.count() == 1 && d.evicted() == 0 && d.written_bytes() == 0);
    }
    fs::remove_all(dir);
    /* ParkStore::start is a full start: a second start with a load that cannot park keeps nothing of the first */
    {
        sv::ParkPort port;
        port.can_park = []() { return true; };
        port.layout_identity = []() { return std::string("L;"); };
        port.park = [](int, int) -> std::unique_ptr<sv::ParkedState> { return std::unique_ptr<sv::ParkedState>(new St()); };
        sv::ParkConfig pc;
        pc.ram_bytes = 1 << 20; pc.min_tokens = 1;
        sv::ParkStore ps;
        ps.start(port, pc, nullptr, nullptr);
        CHECK(ps.on() && ps.park_current(0, {1, 2, 3, 4}) && ps.parked_count() == 1 && ps.parked_bytes() == 8);
        sv::ParkPort none = port;
        none.can_park = []() { return false; };
        ps.start(none, pc, nullptr, nullptr);
        CHECK(!ps.on() && ps.parked_count() == 0 && ps.parked_bytes() == 0);
    }
    std::printf("CASE PARK %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
CPP
build_run PARK

if [ "$NFAIL" -ne 0 ]; then echo "FAIL SWAP-CORE: $NFAIL program(s) or check(s) failed"; exit 1; fi
echo "PASS SWAP-CORE"
