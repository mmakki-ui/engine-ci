#!/bin/bash
# RESUME-ADOPT.sh - unit RESUME-FIX (17 Dec 2026). ASD-STE100. Needs g++ and python3 only (no CUDA, no card, no box). Prints PASS RESUME-ADOPT and exits 0.
# Fault (box rehearsal BOX-REH18A-r0.md section 4): Keep::first_step (core/one_serve_keep.hpp) takes a shared start (share.adopt returns n > 0) and sets
# reused_tokens = n, so the DONE line says n, but no RESUME line is sent (the RESUME of Commands::prepare, core/one_serve_slots.hpp, runs before the adopt,
# with reuse 0). ink_replay.py:376-377 and server.py:1803-1805,2893-2895 read RESUME as "the prompt tokens not read again"; DONE reused must equal it.
# The rig: the toy family, Slots, Commands, Step and Keep of engine/tests/one/e2/KEEP.sh (its C++ text up to its main is cut at run time, no copy in the tree).
# Cases (each fault is one line):
#   A  a fresh GEN whose first step adopts 24 tokens (fake share.adopt): exactly one "RESUME 24", before the first PP and the first T line; DONE reused = 24.
#   B  the same prompt again: prepare() resumes it (full match) and sends RESUME; first_step does not adopt (0 adopt calls): exactly one RESUME, DONE = RESUME.
#   C  prefix off (share.adopt not set, the default row): the output is byte-equal (clock fields of PP and DONE masked) to the same run with no first_step
#      call at all, and has no RESUME line.
#   D  the adopt returns 0: no RESUME line, DONE reused 0.
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../../.." && pwd)
C=${KEEP_CORE:-$E/src/one/core}
T=$(mktemp -d /tmp/resume-adopt.XXXXXX)
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL RESUME-ADOPT: $*"; exit 1; }
K="$D/../e2/KEEP.sh"
[ -f "$K" ] || fail "missing $K"
python3 -I -B - "$K" "$T/rig.inc" <<'PY' || fail "cannot cut the rig of KEEP.sh"
import sys
src = open(sys.argv[1], encoding="utf-8").read().split("\n")
start = next(i for i, l in enumerate(src) if l.startswith('cat > "$T/keep_test.cpp" <<\'CPP\''))
end = next(i for i in range(start + 1, len(src)) if src[i].startswith("int main() {"))
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(src[start + 1:end]) + "\n")
PY
grep -q '^struct Rig {' "$T/rig.inc" || fail "the cut has no struct Rig"
cat > "$T/resume_test.cpp" <<'CPP'
#include "rig.inc"

static std::vector<std::string> lines_of(const std::string& all) { std::vector<std::string> v; std::istringstream is(all); std::string l; while (std::getline(is, l)) v.push_back(l); return v; }
static int count_prefix(const std::vector<std::string>& v, const std::string& p) { int n = 0; for (const auto& l : v) if (l.rfind(p, 0) == 0) ++n; return n; }
static int first_index(const std::vector<std::string>& v, const std::string& p) { for (size_t i = 0; i < v.size(); ++i) if (v[i].rfind(p, 0) == 0) return static_cast<int>(i); return -1; }
static int resume_value(const std::vector<std::string>& v) { for (const auto& l : v) if (l.rfind("RESUME ", 0) == 0) return std::atoi(l.c_str() + 7); return 0; }
static int done_reused(const std::vector<std::string>& v) { for (const auto& l : v) if (l.rfind("DONE ", 0) == 0) { const size_t p = l.find_last_of(' '); return std::atoi(l.c_str() + p + 1); } return -1; }
/* the lines without the clock fields (PP: read ms and tok/s; DONE: read ms and decode ms), for a byte compare of two runs */
static std::string no_clock(const std::string& all) {
    std::string o;
    for (const auto& l : lines_of(all)) {
        std::istringstream is(l); std::vector<std::string> f; std::string x; while (is >> x) f.push_back(x);
        if (!f.empty() && f[0] == "PP" && f.size() >= 3) { o += f[0] + " " + f[1] + " " + f[2] + "\n"; continue; }
        if (!f.empty() && f[0] == "DONE" && f.size() >= 5) { f[3] = "_"; f[4] = "_"; }
        for (size_t i = 0; i < f.size(); ++i) o += (i ? " " : "") + f[i];
        o += "\n";
    }
    return o;
}
static void set_pfx(Rig& r) { sv::KeepConfig kc = r.keep.cfg; kc.pfx_step = 8; kc.pfx_rungs = 4; kc.pfx_tail = 2; std::string w; CHECK(r.keep.init(kc, &w)); }

int main() {
    { const int sr[strata::one::sample::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64}; strata::one::sample::serve_rows_set(sr); }   // the serve rows, as keep_test.cpp of KEEP.sh sets them
    const auto p = ids(30);
    /* ---- A and B ---- */
    {
        Rig r(2, 64, 8, 0);   /* ckpt_min 0: no prompt-end checkpoint (only the full match of case B resumes) */
        set_pfx(r);
        int adopt_calls = 0;
        r.keep.share.adopt = [&](int, const int32_t*, size_t) { ++adopt_calls; return int64_t(24); };
        take(r.out);
        r.gen(p, 2);
        const auto a = lines_of(take(r.out));
        CHECK(adopt_calls == 1);
        CHECK(count_prefix(a, "RESUME ") == 1);
        CHECK(resume_value(a) == 24);
        const int ir = first_index(a, "RESUME "), ip = first_index(a, "PP "), it = first_index(a, "T ");
        CHECK(ir >= 0 && (ip < 0 || ir < ip) && (it < 0 || ir < it));
        CHECK(done_reused(a) == 24 && done_reused(a) == resume_value(a));
        if (g_fail) { std::printf("case A lines:\n"); for (const auto& l : a) std::printf("  %s\n", l.c_str()); }
        /* B: the same prompt + its 2 answer tokens on slot 0: prepare() resumes (full match), first_step does not adopt */
        const int fa = g_fail;
        const auto pb = cat(p, {3, 4, 5, 6});   /* the toy answered 3 and 4 (next = input + 1): the slot holds p + 3 (+ 4), a full match */
        r.gen(pb, 2);
        const auto b = lines_of(take(r.out));
        CHECK(adopt_calls == 1);
        CHECK(count_prefix(b, "RESUME ") == 1 && resume_value(b) > 0);   /* the one RESUME of prepare() */
        CHECK(done_reused(b) == resume_value(b));
        if (g_fail != fa) { std::printf("case B lines:\n"); for (const auto& l : b) std::printf("  %s\n", l.c_str()); }
    }
    /* ---- C: prefix off: byte-equal to the run without any first_step call ---- */
    {
        Rig r1(2, 64, 8, 0), r2(2, 64, 8, 0);
        set_pfx(r1); set_pfx(r2);
        take(r1.out); take(r2.out);
        r1.gen(p, 2);
        CHECK(r2.cmd.handle(std::string("GEN 2 ") + join(p)));
        for (int i = 0; i < 200 && r2.slots.count_active() > 0; ++i) { int sole = -1; const int n = r2.slots.count_active(&sole); CHECK(r2.step.run_pass(r2.slots, n) == 0); }
        const std::string o1 = take(r1.out), o2 = take(r2.out);
        CHECK(no_clock(o1) == no_clock(o2) && !o1.empty());
        CHECK(count_prefix(lines_of(o1), "RESUME ") == 0);
    }
    /* ---- D: the adopt takes nothing ---- */
    {
        Rig r(2, 64, 8, 0);
        set_pfx(r);
        r.keep.share.adopt = [&](int, const int32_t*, size_t) { return int64_t(0); };
        take(r.out);
        r.gen(p, 2);
        const auto d = lines_of(take(r.out));
        CHECK(count_prefix(d, "RESUME ") == 0 && done_reused(d) == 0);
    }
    if (g_fail) { std::printf("resume_test: %d check(s) failed\n", g_fail); return 1; }
    std::printf("resume_test: all checks passed\n");
    return 0;
}
CPP
INC=(-I "$C" -I "$E/src" -I "$E/include" -I "$T")
nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra -Werror -Wno-unused-function -pthread "${INC[@]}" "$T/resume_test.cpp" -o "$T/resume_test" 2> "$T/err" || { head -30 "$T/err"; fail "resume_test.cpp does not build"; }
T="$T" "$T/resume_test" || fail "the behavior test"
echo "PASS RESUME-ADOPT"
