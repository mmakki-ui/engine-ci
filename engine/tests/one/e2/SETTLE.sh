#!/bin/bash
# SETTLE.sh - unit SETTLE-HOOK (architect ruling AO.2, 17 Dec 2026): host test of the core idle settle hook in engine/src/one/core/one_serve.hpp,
# engine/src/one/core/one_serve_slots.hpp, engine/src/one/opt/one_settle.hpp, and the DeepSeek seam binding in engine/src/dsv41/ds4_one_seam.hpp.
# Needs g++ and python3 only (no CUDA, no card, no box). Prints one line CASE <name> PASS or FAIL for each case, and PASS SETTLE at the end. ASD-STE100.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(cd "$D/../../../.." && pwd)
E="$S/engine"
C=${SETTLE_CORE:-$E/src/one/core}
V="$E/src/dsv41"
T=$(mktemp -d "${TMPDIR:-$HOME}/.settle_test.XXXXXX")
trap 'rm -rf "$T"' EXIT
NFAIL=0
INC=(-I "$C" -I "$E/src/one" -I "$E/src" -I "$E/include")

for f in "$C/one_serve.hpp" "$C/one_serve_slots.hpp" "$C/one_serve_keep.hpp" "$E/src/one/opt/one_settle.hpp" "$V/ds4_one_seam.hpp"; do
    [ -f "$f" ] || { echo "FAIL SETTLE: file missing: $f"; exit 1; }
done

# ================================================================== core serve loop program (toy family only; no family names)
cat > "$T/core_settle.cpp" <<'CPP'
#include "one_serve_keep.hpp"
#include "../opt/one_settle.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace sv = strata::one::serve;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

static const int kV = 16, kHid = 2;
static const uint64_t kSeed = 7001;

struct Toy {
    std::atomic<int> in_step{0};
    std::atomic<int> step_calls{0};
    std::atomic<long long> first_step_ns{0};
    int step_delay_ms = 0;
    std::vector<float> buf;
    strata_fam_state row = {"st", 8, STRATA_FAM_RB_LENGTH, 1};
};
static long long steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static int toy_accepts(strata_family*, const strata_one_facts*, char*, size_t) { return 0; }
static int toy_open(strata_family*, const strata_reader*, char*, size_t) { return 0; }
static void toy_close(strata_family*) {}
static const strata_fam_state* toy_spec(strata_family* f, int* n) { *n = 1; return &static_cast<Toy*>(f->self)->row; }
static int toy_slot_open(strata_family*, int) { return 0; }
static void toy_slot_reset(strata_family*, int) {}
static int toy_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
    Toy* t = static_cast<Toy*>(f->self);
    t->in_step.fetch_add(1, std::memory_order_acq_rel);
    long long z = 0;
    t->first_step_ns.compare_exchange_strong(z, steady_ns(), std::memory_order_acq_rel);
    t->step_calls.fetch_add(1, std::memory_order_acq_rel);
    if (t->step_delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(t->step_delay_ms));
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
    t->in_step.fetch_sub(1, std::memory_order_acq_rel);
    return 0;
}
static int toy_commit(strata_family*, int, int) { return 0; }
static int toy_save(strata_family*, int, int64_t pos, void* image) {
    int32_t v[2] = {static_cast<int32_t>(pos), 0x5A5A};
    if (image != nullptr) std::memcpy(image, v, 8);
    return 0;
}
static int toy_restore(strata_family*, int, int64_t, const void*) { return 0; }
static strata_family make_toy(Toy* t) {
    strata_family f;
    std::memset(&f, 0, sizeof f);
    f.accepts = toy_accepts; f.open = toy_open; f.close = toy_close; f.spec = toy_spec; f.slot_open = toy_slot_open;
    f.slot_reset = toy_slot_reset; f.step = toy_step; f.commit = toy_commit; f.save = toy_save; f.restore = toy_restore;
    f.self = t;
    return f;
}

static std::string slurp(const std::string& p) {
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
static int count_prefix(const std::string& all, const char* prefix) {
    std::istringstream is(all);
    std::string l;
    int n = 0;
    while (std::getline(is, l)) if (l.rfind(prefix, 0) == 0) ++n;
    return n;
}
static bool wait_prefix(const std::string& path, const char* prefix, int need, int ms) {
    for (int t = 0; t <= ms; t += 2) {
        if (count_prefix(slurp(path), prefix) >= need) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return false;
}
static bool wait_atom(const std::atomic<int>& a, int need, int ms) {
    for (int t = 0; t <= ms; t += 2) {
        if (a.load(std::memory_order_acquire) >= need) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return false;
}
static void write_all(int fd, const std::string& s) {
    const ssize_t w = ::write(fd, s.data(), s.size());
    CHECK(w == static_cast<ssize_t>(s.size()));
}

struct Rig {
    Toy toy;
    strata_family fam;
    std::FILE* out;
    std::FILE* log;
    sv::Slots slots;
    sv::Commands cmd;
    sv::Step step;
    sv::Keep keep;
    Rig(int n_slots, const std::string& out_path, bool wire_keep)
        : fam(make_toy(&toy)), out(std::fopen(out_path.c_str(), "w+")), log(std::tmpfile()),
          slots(n_slots, kSeed), cmd(slots, &fam, out, log, 64), step(&fam, out, log, mk()), keep(slots, &fam, out, log) {
        CHECK(out != nullptr && log != nullptr);
        if (wire_keep) {
            sv::KeepConfig kc;
            kc.ckpt_min_prompt = 16;
            kc.max_defer = 4;
            std::string why;
            CHECK(keep.init(kc, &why));
            cmd.hidden = kHid;
            cmd.hooks.pre = [this](const std::string& l) { return keep.pre(l); };
            cmd.hooks.reuse = [this](sv::Req& r) { return keep.reuse(r); };
            cmd.hooks.started = [this](sv::Req& r, int u) { keep.started(r, u); };
            cmd.hooks.busy = [this]() { return keep.swap_pending() || keep.deferred() > 0; };
            step.hooks.ckpt_save = [this](sv::Req& r) { return keep.ckpt_save(r); };
            step.hooks.read_fed = [this](sv::Req& r, int fed, int n) { keep.read_fed(r, fed, n); };
            step.hooks.poisoned = [this](sv::Req& r) { keep.poisoned(r); };
        }
    }
    ~Rig() { if (out) std::fclose(out); if (log) std::fclose(log); }
    static sv::StepConfig mk() { sv::StepConfig c; c.vocab = kV; c.max_ctx = 64; c.chunk = 8; c.hidden = kHid; return c; }
};

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: core_settle <case> <dir>\n"); return 2; }
    const std::string which = argv[1];
    const std::string dir = argv[2];
    const int sr[strata::one::sample::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64};
    strata::one::sample::serve_rows_set(sr);

    if (which == "IDLE_RUN") {
        const std::string outp = dir + "/idle_run.out";
        Rig r(2, outp, false);
        int pfd[2] = {-1, -1};
        CHECK(::pipe(pfd) == 0);
        write_all(pfd[1], "GEN 2 1,2,3\n");
        sv::Intake& in = sv::Intake::create_fd(pfd[0]);
        for (int i = 0; i < 1000 && in.depth() < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(in.depth() == 1);
        std::atomic<int> runs{0};
        std::atomic<int> saw_false{0};
        strata::one::settle::hook_set([&](const std::atomic<bool>& cancel) {
            if (!cancel.load(std::memory_order_acquire)) saw_false.fetch_add(1, std::memory_order_acq_rel);
            runs.fetch_add(1, std::memory_order_acq_rel);
        });
        sv::Serve loop(r.slots, r.cmd, r.step, in);
        int rc = -1;
        std::thread th([&] { rc = loop.run(); });
        CHECK(wait_prefix(outp, "DONE ", 1, 1500));
        CHECK(wait_atom(runs, 1, 500));
        CHECK(saw_false.load() >= 1);
        write_all(pfd[1], "QUIT\n");
        ::close(pfd[1]);
        th.join();
        strata::one::settle::hook_set(nullptr);
        CHECK(rc == 0);
        std::printf("CASE IDLE_RUN %s (runs=%d)\n", g_fail == 0 ? "PASS" : "FAIL", runs.load());
        return g_fail == 0 ? 0 : 1;
    }

    if (which == "NO_ACTIVE_SLOT") {
        const std::string outp = dir + "/no_active.out";
        Rig r(2, outp, false);
        r.toy.step_delay_ms = 5;
        int pfd[2] = {-1, -1};
        CHECK(::pipe(pfd) == 0);
        write_all(pfd[1], "BGEN 0 4 1,2,3\nBGEN 1 4 2,3,4\n");
        sv::Intake& in = sv::Intake::create_fd(pfd[0]);
        for (int i = 0; i < 1000 && in.depth() < 2; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(in.depth() == 2);
        std::atomic<int> runs{0};
        std::atomic<int> bad_active{0};
        std::atomic<int> runs_before_done2{0};
        strata::one::settle::hook_set([&](const std::atomic<bool>&) {
            if (r.toy.in_step.load(std::memory_order_acquire) != 0 || r.slots.count_active() != 0)
                bad_active.fetch_add(1, std::memory_order_acq_rel);
            if (count_prefix(slurp(outp), "BDONE ") < 2)
                runs_before_done2.fetch_add(1, std::memory_order_acq_rel);
            runs.fetch_add(1, std::memory_order_acq_rel);
        });
        sv::Serve loop(r.slots, r.cmd, r.step, in);
        int rc = -1;
        std::thread th([&] { rc = loop.run(); });
        CHECK(wait_prefix(outp, "BDONE ", 2, 2000));
        CHECK(wait_atom(runs, 1, 500));
        CHECK(bad_active.load() == 0);
        CHECK(runs_before_done2.load() == 0);
        write_all(pfd[1], "QUIT\n");
        ::close(pfd[1]);
        th.join();
        strata::one::settle::hook_set(nullptr);
        CHECK(rc == 0);
        std::printf("CASE NO_ACTIVE_SLOT %s (runs=%d bad_active=%d before_done2=%d)\n",
                    g_fail == 0 ? "PASS" : "FAIL", runs.load(), bad_active.load(), runs_before_done2.load());
        return g_fail == 0 ? 0 : 1;
    }

    if (which == "NO_SWAP_OR_DEFER") {
        const std::string outp = dir + "/no_swap.out";
        Rig r(2, outp, true);
        r.keep.swap.begin_model = [](const std::string&, bool, std::string&) { return true; };
        r.keep.swap.run_model = [](double, std::string& t) { t = "model m1"; return true; };
        int pfd[2] = {-1, -1};
        CHECK(::pipe(pfd) == 0);
        write_all(pfd[1], "GEN 2 1,2,3\nSWAP_MODEL m1\nGEN 2 4,5,6\n");
        sv::Intake& in = sv::Intake::create_fd(pfd[0]);
        for (int i = 0; i < 1000 && in.depth() < 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(in.depth() == 3);
        std::atomic<int> runs{0};
        std::atomic<int> bad_swap{0};
        std::atomic<int> bad_defer{0};
        std::atomic<int> early_run{0};
        strata::one::settle::hook_set([&](const std::atomic<bool>&) {
            if (r.keep.swap_pending()) bad_swap.fetch_add(1, std::memory_order_acq_rel);
            if (r.keep.deferred() > 0) bad_defer.fetch_add(1, std::memory_order_acq_rel);
            const std::string txt = slurp(outp);
            if (count_prefix(txt, "SWAPOK ") < 1 || count_prefix(txt, "DONE ") < 2)
                early_run.fetch_add(1, std::memory_order_acq_rel);
            runs.fetch_add(1, std::memory_order_acq_rel);
        });
        sv::Serve loop(r.slots, r.cmd, r.step, in);
        loop.hooks.idle = [&] { return r.keep.idle(r.cmd); };
        loop.hooks.at_end = [&](sv::Slots& s) { r.keep.at_end(s); };
        loop.hooks.plan = [&](sv::Slots& s, int& n, int& sole) { r.keep.first_step(s, n, sole); };
        int rc = -1;
        std::thread th([&] { rc = loop.run(); });
        CHECK(wait_prefix(outp, "DONE ", 2, 2000));
        CHECK(wait_atom(runs, 1, 500));
        CHECK(bad_swap.load() == 0);
        CHECK(bad_defer.load() == 0);
        CHECK(early_run.load() == 0);
        write_all(pfd[1], "QUIT\n");
        ::close(pfd[1]);
        th.join();
        strata::one::settle::hook_set(nullptr);
        CHECK(rc == 0);
        std::printf("CASE NO_SWAP_OR_DEFER %s (runs=%d bad_swap=%d bad_defer=%d early=%d)\n",
                    g_fail == 0 ? "PASS" : "FAIL", runs.load(), bad_swap.load(), bad_defer.load(), early_run.load());
        return g_fail == 0 ? 0 : 1;
    }

    if (which == "CANCEL_BOUND") {
        const int kBoundMs = 200;
        const std::string outp = dir + "/cancel.out";
        Rig r(2, outp, false);
        int pfd[2] = {-1, -1};
        CHECK(::pipe(pfd) == 0);
        sv::Intake& in = sv::Intake::create_fd(pfd[0]);
        std::atomic<int> in_hook{0};
        std::atomic<int> saw_cancel{0};
        strata::one::settle::hook_set([&](const std::atomic<bool>& cancel) {
            in_hook.store(1, std::memory_order_release);
            const auto t0 = std::chrono::steady_clock::now();
            while (!cancel.load(std::memory_order_acquire)) {
                if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() > 5000) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (cancel.load(std::memory_order_acquire)) saw_cancel.store(1, std::memory_order_release);
        });
        sv::Serve loop(r.slots, r.cmd, r.step, in);
        int rc = -1;
        std::thread th([&] { rc = loop.run(); });
        const bool entered = wait_atom(in_hook, 1, 500);
        CHECK(entered);
        const long long t_send = steady_ns();
        write_all(pfd[1], "GEN 2 1,2,3\n");
        CHECK(wait_prefix(outp, "DONE ", 1, 1500));
        const long long t_step = r.toy.first_step_ns.load(std::memory_order_acquire);
        const double start_ms = t_step > 0 ? static_cast<double>(t_step - t_send) / 1e6 : 99999.0;
        CHECK(saw_cancel.load() == 1);
        CHECK(start_ms >= 0.0 && start_ms <= static_cast<double>(kBoundMs));
        write_all(pfd[1], "QUIT\n");
        ::close(pfd[1]);
        th.join();
        strata::one::settle::hook_set(nullptr);
        CHECK(rc == 0);
        std::printf("CASE CANCEL_BOUND %s (entered=%d saw_cancel=%d start_ms=%.2f bound_ms=%d)\n",
                    g_fail == 0 ? "PASS" : "FAIL", entered ? 1 : 0, saw_cancel.load(), start_ms, kBoundMs);
        return g_fail == 0 ? 0 : 1;
    }

    if (which == "SWITCH_RUN") {
        const std::string outp = dir + "/sw.out";
        Rig r(2, outp, false);
        int pfd[2] = {-1, -1};
        CHECK(::pipe(pfd) == 0);
        write_all(pfd[1], "GEN 2 1,2,3\n");
        sv::Intake& in = sv::Intake::create_fd(pfd[0]);
        for (int i = 0; i < 1000 && in.depth() < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(in.depth() == 1);
        std::atomic<int> runs{0};
        strata::one::settle::hook_set([&](const std::atomic<bool>&) { runs.fetch_add(1, std::memory_order_acq_rel); });
        sv::Serve loop(r.slots, r.cmd, r.step, in);
        int rc = -1;
        std::thread th([&] { rc = loop.run(); });
        CHECK(wait_prefix(outp, "DONE ", 1, 1500));
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        write_all(pfd[1], "QUIT\n");
        ::close(pfd[1]);
        th.join();
        strata::one::settle::hook_set(nullptr);
        CHECK(rc == 0);
        std::printf("RUNS=%d\n", runs.load());
        return g_fail == 0 ? 0 : 1;
    }

    if (which == "NO_HOOK_FAMILY") {
        const std::string outp = dir + "/nohook.out";
        Rig r(2, outp, false);
        strata::one::settle::hook_set(nullptr);
        std::atomic<bool> c{false};
        CHECK(!strata::one::settle::hook_run(c));
        int pfd[2] = {-1, -1};
        CHECK(::pipe(pfd) == 0);
        write_all(pfd[1], "GEN 2 1,2,3\n");
        sv::Intake& in = sv::Intake::create_fd(pfd[0]);
        for (int i = 0; i < 1000 && in.depth() < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(in.depth() == 1);
        sv::Serve loop(r.slots, r.cmd, r.step, in);
        int rc = -1;
        std::thread th([&] { rc = loop.run(); });
        CHECK(wait_prefix(outp, "DONE ", 1, 1500));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        write_all(pfd[1], "GEN 2 4,5,6\n");
        CHECK(wait_prefix(outp, "DONE ", 2, 1500));
        write_all(pfd[1], "QUIT\n");
        ::close(pfd[1]);
        th.join();
        CHECK(rc == 0);
        std::printf("CASE NO_HOOK_FAMILY %s (done=%d)\n", g_fail == 0 ? "PASS" : "FAIL", count_prefix(slurp(outp), "DONE "));
        return g_fail == 0 ? 0 : 1;
    }

    std::printf("unknown case %s\n", which.c_str());
    return 2;
}
CPP

if ! nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread "${INC[@]}" "$T/core_settle.cpp" -o "$T/core_settle" 2> "$T/core.build"; then
    echo "FAIL SETTLE: core_settle.cpp does not build:"
    head -20 "$T/core.build"
    exit 1
fi

run_case() {
    local name=$1
    mkdir -p "$T/$name"
    "$T/core_settle" "$name" "$T/$name" > "$T/$name.out" 2>&1
    local rc=$?
    cat "$T/$name.out"
    if [ $rc -ne 0 ] || grep -q '^  FAIL\|^CASE .* FAIL' "$T/$name.out"; then
        NFAIL=$((NFAIL + 1))
    fi
}

run_case IDLE_RUN
run_case NO_ACTIVE_SLOT
run_case NO_SWAP_OR_DEFER
run_case CANCEL_BOUND

# ---- CASE SWITCH_ZERO: switch=0 never runs; switch unset runs (default ON)
mkdir -p "$T/sw0" "$T/sw_unset"
SW0_OUT=$(env -u STRATA_ONE_SETTLE_IDLE -u DS4_SETTLE_IDLE STRATA_ONE_SETTLE_IDLE=0 "$T/core_settle" SWITCH_RUN "$T/sw0" 2>&1); SW0_RC=$?
SWU_OUT=$(env -u STRATA_ONE_SETTLE_IDLE -u DS4_SETTLE_IDLE "$T/core_settle" SWITCH_RUN "$T/sw_unset" 2>&1); SWU_RC=$?
R0=$(printf '%s\n' "$SW0_OUT" | sed -n 's/^RUNS=//p' | tail -1)
RU=$(printf '%s\n' "$SWU_OUT" | sed -n 's/^RUNS=//p' | tail -1)
if [ "$SW0_RC" = 0 ] && [ "$SWU_RC" = 0 ] && [ "$R0" = "0" ] && [ "${RU:-0}" -ge 1 ]; then
    echo "CASE SWITCH_ZERO PASS (off_runs=$R0 unset_runs=$RU)"
else
    echo "CASE SWITCH_ZERO FAIL (off_rc=$SW0_RC off_runs=${R0:-?} unset_rc=$SWU_RC unset_runs=${RU:-?})"
    NFAIL=$((NFAIL + 1))
fi

# ---- CASE NO_HOOK_FAMILY: toy with no hook + static check of one_serve.hpp, Inkling2, Qwen4
mkdir -p "$T/NO_HOOK_FAMILY"
"$T/core_settle" NO_HOOK_FAMILY "$T/NO_HOOK_FAMILY" > "$T/nohook.out" 2>&1; NH_RC=$?
python3 -I -B - "$C/one_serve.hpp" "$E/src/inkling2" "$E/src/qwen4" > "$T/nohook_src.out" 2>&1 <<'PY'
import os, re, sys
serve_txt = open(sys.argv[1], encoding="utf-8").read()
# strip comments
serve_code = re.sub(r"//.*?$|/\*.*?\*/", "", serve_txt, flags=re.S | re.M)
calls = re.findall(r"settle::hook_run\s*\(", serve_code)
if len(calls) != 1:
    print(f"FAIL one_serve.hpp settle::hook_run count={len(calls)} (want 1)")
    sys.exit(1)
for fam_dir in sys.argv[2:]:
    for r, _, fs in os.walk(fam_dir):
        for fn in fs:
            if not fn.endswith((".h", ".hpp", ".cuh", ".cpp", ".cu")):
                continue
            p = os.path.join(r, fn)
            t = open(p, encoding="utf-8", errors="replace").read()
            t = re.sub(r"//.*?$|/\*.*?\*/", "", t, flags=re.S | re.M)
            if "hook_set" in t:
                print(f"FAIL {p} calls hook_set")
                sys.exit(1)
print("SRC_OK")
PY
NH_SRC_RC=$?
if [ "$NH_RC" = 0 ] && [ "$NH_SRC_RC" = 0 ] && grep -q '^CASE NO_HOOK_FAMILY PASS' "$T/nohook.out"; then
    cat "$T/nohook.out"
else
    cat "$T/nohook.out"
    cat "$T/nohook_src.out"
    echo "CASE NO_HOOK_FAMILY FAIL"
    NFAIL=$((NFAIL + 1))
fi

# ---- CASE DS4_SEAM_HOOK: DeepSeek seam binds Model::settle_idle via hook_set and clears on destroy; ds4_main.cpp has no orphan include
sed -n '/^cat > "\$O\/fake.hpp" <<.CPP.$/,/^CPP$/p' "$D/../e5/D-FAM.sh" | sed '1d;$d' > "$T/fake.hpp"
[ -s "$T/fake.hpp" ] || { echo "CASE DS4_SEAM_HOOK FAIL (cannot extract fake.hpp)"; NFAIL=$((NFAIL + 1)); }
cat > "$T/ds4_seam_settle.cpp" <<'CPP'
#define DS4_ONE_SEAM_SYMBOLS 1
#include <atomic>
#include <cstdio>
#include "fake.hpp"
#include "../one/opt/one_settle.hpp"
static std::atomic<int> g_settle_calls{0};
static std::atomic<int> g_last_cancel{-1};
namespace strata::ds4 {
bool Model::router_nonfinite() { return false; }
void Model::begin_request() {}
void Model::settle_idle(const std::atomic<bool>& cancel) {
    g_settle_calls.fetch_add(1, std::memory_order_acq_rel);
    g_last_cancel.store(cancel.load(std::memory_order_acquire) ? 1 : 0, std::memory_order_release);
}
std::vector<std::string> Model::info_lines() const { return {}; }
}
int main() {
    int bad = 0;
    #define CHK(c, m) do { if (!(c)) { std::printf("  FAIL %s (line %d)\n", m, __LINE__); ++bad; } } while (0)
    std::atomic<bool> cancel{false};
    CHK(!strata::one::settle::hook_run(cancel), "no hook before Seam");
    CHK(g_settle_calls.load() == 0, "0 calls before Seam");
    strata::ds4::Model m;
    {
        ds4_one_seam::Start st;
        st.model = &m;
        ds4_one_seam::Seam seam(st);
        CHK(strata::one::settle::hook_run(cancel), "hook runs while Seam is live");
        CHK(g_settle_calls.load() == 1 && g_last_cancel.load() == 0, "settle_idle ran with cancel=false");
        cancel.store(true, std::memory_order_release);
        CHK(strata::one::settle::hook_run(cancel), "hook runs with cancel=true");
        CHK(g_settle_calls.load() == 2 && g_last_cancel.load() == 1, "settle_idle saw cancel=true");
    }
    cancel.store(false, std::memory_order_release);
    CHK(!strata::one::settle::hook_run(cancel), "hook cleared after ~Seam");
    CHK(g_settle_calls.load() == 2, "no call after ~Seam");
    return bad == 0 ? 0 : 1;
}
CPP
if nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra -pthread -DDFAM_HDR='"ds4_one_seam.hpp"' -I "$T" -I "$V" -I "$E/src/one" -I "$E/src" -I "$E/include" "$T/ds4_seam_settle.cpp" -o "$T/ds4_seam_settle" 2> "$T/ds4.build"; then
    env -u STRATA_ONE_SETTLE_IDLE -u DS4_SETTLE_IDLE "$T/ds4_seam_settle" > "$T/ds4.out" 2>&1; DS_RC=$?
    ORPH=$(grep -c 'one_settle.hpp' "$V/ds4_main.cpp" || true)
    if [ "$DS_RC" = 0 ] && [ "$ORPH" = 0 ]; then
        echo "CASE DS4_SEAM_HOOK PASS"
    else
        cat "$T/ds4.out"
        [ "$ORPH" = 0 ] || echo "  FAIL ds4_main.cpp still includes one_settle.hpp ($ORPH lines)"
        echo "CASE DS4_SEAM_HOOK FAIL"
        NFAIL=$((NFAIL + 1))
    fi
else
    echo "CASE DS4_SEAM_HOOK FAIL (build error: $(grep -m2 'error' "$T/ds4.build" | tr '\n' ';'))"
    NFAIL=$((NFAIL + 1))
fi

if [ "$NFAIL" = 0 ]; then
    echo "PASS SETTLE"
    exit 0
else
    echo "FAIL SETTLE ($NFAIL cases failed)"
    exit 1
fi
