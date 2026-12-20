#!/bin/bash
# DSPARK-RES-FIX.sh - RED-first host test for FIX-DSPARK-RES (Part A reader + Option B rows + tool parity). ASD-STE100.
# Needs g++ and python3 only (no CUDA, no card, no box). Scratch in $HOME (never /tmp).
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../../.." && pwd)
SCRATCH=${DSPARK_TMP:-$HOME}
case "$SCRATCH" in
  /tmp|/tmp/*) echo "FAIL DSPARK-RES-FIX: scratch must not be in /tmp"; exit 2 ;;
esac
W=$(mktemp -d "$SCRATCH/.dspark-res-fix.XXXXXX")
export TMPDIR="$W"
trap 'rm -rf "$W"' EXIT

fail() { echo "FAIL DSPARK-RES-FIX: $*"; exit 1; }

cat > "$W/test_core_kind.cpp" <<'CPP'
#include <cstdio>
#include <cstring>
#include <string>
#include "one_place.hpp"
#include "one_params.hpp"

static int g_fails = 0;
#define CHECK(c, ...) do { \
    if (!(c)) { ++g_fails; std::fprintf(stderr, "FAIL line %d: ", __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } \
    else { std::fprintf(stdout, "ok   "); std::fprintf(stdout, __VA_ARGS__); std::fprintf(stdout, "\n"); } \
} while (0)

static void wr(const std::string& p, const std::string& s) {
    FILE* f = std::fopen(p.c_str(), "wb");
    std::fwrite(s.data(), 1, s.size(), f);
    std::fclose(f);
}

static std::string slurp(FILE* f) {
    std::string s; char buf[512]; size_t n;
    std::rewind(f);
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    return s;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string d = argv[1];
    wr(d + "/prof.txt", "FORM|one-profile-1\nFAMILY|any|m.n_layers>0\n");
    wr(d + "/pc.txt", "pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.alloc_gran_mib.dspark 16\ngpu.reserve_boot_mib 64\n");
    wr(d + "/model.txt",
       "n_layers 4\n"
       "drafter.kind dflash2\n"
       "reserve.t1_stage_mib 33\n"
       "reserve.kv_move_visit_kb 3.0\n"
       "reserve.drafter_slot_mib 0\n"
       "reserve.drafter_kv_step_mib 0\n"
       "reserve.drafter_kv_step_mib.dspark 32\n");
    wr(d + "/pair.txt",
       "reserve.base_mib 96\n"
       "reserve.base_mib.dspark 136\n"
       "reserve.slot_mib 208\n"
       "reserve.graph_cap_slots 2\n"
       "reserve.ctx_base_tok 32768\n"
       "reserve.ctx_step_mib 0\n"
       "reserve.swap_guard_mib 16\n");

    const long long MiB = 1048576LL;

    // 1. Default dflash2 -> plain 112 MiB, pc.gpu.alloc_gran_mib stays 8, no kind_rows in STATE reserve
    {
        strata_one_state_reset();
        strata_op_table t = {0, nullptr, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0};
        strata_oc_facts out, extra;
        strata_oc_facts_init(&out);
        strata_oc_facts_init(&extra);
        strata_oc_set(&extra, "m.drafter.kind", "dflash2");
        FILE* lg = std::tmpfile();
        const int rc = strata_op_resolve_ov((d + "/prof.txt").c_str(), (d + "/pc.txt").c_str(),
            (d + "/model.txt").c_str(), (d + "/pair.txt").c_str(), "B", &extra, &out, &t, lg);
        long long rb = 0;
        const char* src = nullptr;
        const int rrc = one_reserve_bytes(&out, 1, 32768, 0, 0, 0, 1, 0, &rb, &src, lg);
        FILE* so = std::tmpfile();
        strata_one_state_emit(so);
        const std::string st = slurp(so);
        std::fclose(so);
        std::fclose(lg);
        std::printf("  dflash2: rc=%d rrc=%d reserve_mib=%lld state=%s\n", rc, rrc, rb / MiB, st.c_str());
        CHECK(rc == 0 && rrc == 0 && rb == 112 * MiB, "dflash2 N=1 C=32768 reserve stays 112 MiB (got %lld)", rb / MiB);
        CHECK(st.find("\"kind_rows\"") == std::string::npos, "dflash2 STATE reserve has no kind_rows");
        strata_op_table_free(&t);
        strata_oc_facts_free(&out);
        strata_oc_facts_free(&extra);
    }

    // 2. Runtime m.drafter.kind=dspark -> 152 MiB at S=1 (base 136 + guard 16), STATE reserve names kind_rows
    {
        strata_one_state_reset();
        strata_op_table t = {0, nullptr, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0};
        strata_oc_facts out, extra;
        strata_oc_facts_init(&out);
        strata_oc_facts_init(&extra);
        strata_oc_set(&extra, "m.drafter.kind", "dspark");
        FILE* lg = std::tmpfile();
        const int rc = strata_op_resolve_ov((d + "/prof.txt").c_str(), (d + "/pc.txt").c_str(),
            (d + "/model.txt").c_str(), (d + "/pair.txt").c_str(), "B", &extra, &out, &t, lg);
        const std::string ltxt = slurp(lg);
        long long rb = 0;
        const char* src = nullptr;
        const int rrc = one_reserve_bytes(&out, 1, 32768, 0, 0, 0, 1, 0, &rb, &src, lg);
        FILE* so = std::tmpfile();
        strata_one_state_emit(so);
        const std::string st = slurp(so);
        std::fclose(so);
        std::fclose(lg);
        std::printf("  dspark: rc=%d rrc=%d reserve_mib=%lld log=%s state=%s\n", rc, rrc, rb / MiB, ltxt.c_str(), st.c_str());
        CHECK(rc == 0 && rrc == 0 && rb == 152 * MiB, "dspark N=1 C=32768 reserve is 152 MiB (got %lld)", rb / MiB);
        CHECK(st.find("\"kind_rows\":\"pair.reserve.base_mib.dspark,m.reserve.drafter_kv_step_mib.dspark\"") != std::string::npos,
              "dspark STATE reserve records kind_rows");
        CHECK(ltxt.find("pair.reserve.base_mib.dspark") != std::string::npos &&
              ltxt.find("m.reserve.drafter_kv_step_mib.dspark") != std::string::npos,
              "resolve log names kind_rows for dspark");
        strata_op_table_free(&t);
        strata_oc_facts_free(&out);
        strata_oc_facts_free(&extra);
    }

    // 3. C++ / Python parity grid across Inkling2 (dflash2, dspark, grow/t1) plus DS & Q4
    {
        const struct Grid { const char* kind; int n; long long cmax; long long calloc; int it1; int igrow; int iswap; } g[] = {
            {"dflash2", 1, 32768, 0, 0, 0, 1},
            {"dflash2", 2, 32768, 0, 0, 0, 1},
            {"dspark",  1, 32768, 0, 0, 0, 1},
            {"dspark",  1, 65536, 8192, 1, 1, 1},
            {"dspark",  2, 32768, 0, 0, 0, 1},
        };
        for (const auto& pt : g) {
            strata_oc_facts out, extra;
            strata_oc_facts_init(&out); strata_oc_facts_init(&extra);
            strata_oc_set(&extra, "m.drafter.kind", pt.kind);
            strata_op_table t = {0, nullptr, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0};
            FILE* lg = std::tmpfile();
            const int rc = strata_op_resolve_ov((d + "/prof.txt").c_str(), (d + "/pc.txt").c_str(),
                (d + "/model.txt").c_str(), (d + "/pair.txt").c_str(), "B", &extra, &out, &t, lg);
            long long rb = 0; const char* src = nullptr;
            const int rrc = one_reserve_bytes(&out, pt.n, pt.cmax, pt.calloc, pt.it1, pt.igrow, pt.iswap, 0, &rb, &src, lg);
            std::fclose(lg);
            CHECK(rc == 0 && rrc == 0, "parity resolve %s N=%d C=%lld", pt.kind, pt.n, pt.cmax);
            std::printf("PARITY_CPP %s %d %lld %lld %d %d %d %lld\n",
                        pt.kind, pt.n, pt.cmax, pt.calloc, pt.it1, pt.igrow, pt.iswap, rb / MiB);
            strata_op_table_free(&t); strata_oc_facts_free(&out); strata_oc_facts_free(&extra);
        }
        // DS and Q4 dynamic parity fixtures (identical facts -> C++ and Python agree)
        wr(d + "/ds_pair.txt", "reserve.base_mib 120\nreserve.slot_mib 160\nreserve.graph_cap_slots 2\nreserve.ctx_base_tok 65536\nreserve.ctx_step_mib 16\nreserve.swap_guard_mib 16\n");
        wr(d + "/ds_model.txt", "n_layers 40\nreserve.t1_stage_mib 32\nreserve.kv_move_visit_kb 2.0\nreserve.drafter_slot_mib 0\nreserve.drafter_kv_step_mib 0\n");
        wr(d + "/q4_pair.txt", "reserve.base_mib 88\nreserve.slot_mib 144\nreserve.graph_cap_slots 2\nreserve.ctx_base_tok 32768\nreserve.ctx_step_mib 8\nreserve.swap_guard_mib 16\n");
        wr(d + "/q4_model.txt", "n_layers 40\nreserve.t1_stage_mib 24\nreserve.kv_move_visit_kb 1.5\nreserve.drafter_slot_mib 0\nreserve.drafter_kv_step_mib 0\n");
        for (const char* fam : {"ds", "q4"}) {
            strata_oc_facts out; strata_oc_facts_init(&out);
            strata_oc_load_three(&out, (d + "/pc.txt").c_str(), (d + "/" + fam + "_model.txt").c_str(), (d + "/" + fam + "_pair.txt").c_str(), stderr);
            long long rb = 0; const char* src = nullptr;
            const int rrc = one_reserve_bytes(&out, 1, 32768, 0, 0, 0, 1, 0, &rb, &src, stderr);
            CHECK(rrc == 0, "parity %s dynamic reserve ok", fam);
            std::printf("PARITY_FAM %s %lld\n", fam, rb / MiB);
            strata_oc_facts_free(&out);
        }
    }

    return g_fails == 0 ? 0 : 1;
}
CPP

if ! nice -n 19 g++ -std=c++17 -Wall -Wextra -Werror -pthread -I "$E/src/one/core" -I "$E/src" "$W/test_core_kind.cpp" -o "$W/test_core_kind" 2>"$W/build.txt"; then
    cat "$W/build.txt"
    fail "build failed"
fi

rc_cpp=0
nice -n 19 "$W/test_core_kind" "$W" > "$W/cpp.out" 2>&1 || rc_cpp=1
cat "$W/cpp.out"

nice -n 19 python3 -I -B - "$W" "$E/../tools/one/calib/pair" "$W/cpp.out" <<'PY' || fail "C++/Python parity mismatch"
import os, sys
w, tool_dir, cpp_out = sys.argv[1:4]
sys.path.insert(0, tool_dir)
import reserve_from_trace as rft

pair = rft.load_rows(os.path.join(w, "pair.txt"))
model = rft.load_rows(os.path.join(w, "model.txt"))
pc = rft.load_rows(os.path.join(w, "pc.txt"))

for ln in open(cpp_out, encoding="utf-8"):
    parts = ln.strip().split()
    if parts[:1] == ["PARITY_CPP"]:
        kind, n, cmax, calloc, it1, igrow, iswap, cpp_mib = (
            parts[1], int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5]), int(parts[6]), int(parts[7]), int(parts[8])
        )
        py_mib = int(rft.reserve_mib(pair, model, pc, n, cmax, calloc, it1, igrow, iswap, drafter_kind=kind))
        assert py_mib == cpp_mib, f"mismatch {kind} N={n} C={cmax}: py={py_mib} cpp={cpp_mib}"
        print(f"ok   PARITY {kind} N={n} C={cmax} I_t1={it1} I_grow={igrow}: cpp={cpp_mib} == py={py_mib} MiB")
    elif parts[:1] == ["PARITY_FAM"]:
        fam, cpp_mib = parts[1], int(parts[2])
        fp = rft.load_rows(os.path.join(w, f"{fam}_pair.txt"))
        fm = rft.load_rows(os.path.join(w, f"{fam}_model.txt"))
        py_mib = int(rft.reserve_mib(fp, fm, pc, 1, 32768, 0, 0, 0, 1))
        assert py_mib == cpp_mib, f"mismatch family {fam}: py={py_mib} cpp={cpp_mib}"
        print(f"ok   PARITY {fam} S=1 C=32768: cpp={cpp_mib} == py={py_mib} MiB")
PY

# Check reserve_from_trace.py check-dyn on pulled dsB (or reproducible trace fixture when absent)
DSB_PULLED="/redacted/claude-transcripts/portable-ai-drive/desk/qwen4/box-steps-16dec-final/pull-r18k/g2-hooks/fin-r18k-g2-hooks-20261217-190741/dsB"
PC_PULLED="/redacted/claude-transcripts/portable-ai-drive/desk/qwen4/box-steps-16dec-final/pull-r18k/g2-hooks/fin-r18k-g2-hooks-20261217-190741/pc-gate.txt"
if [ ! -d "$DSB_PULLED" ] || [ ! -f "$PC_PULLED" ]; then
    DSB_DIR="$W/dsB"
    dsb_samples=10
    PC_FILE="$W/pc-gate.txt"
    mkdir -p "$DSB_DIR"
    printf "pc.gpu.alloc_gran_mib 8\npc.gpu.reserve_boot_mib 64\n" > "$PC_FILE"
    printf "STRATA_ONE_DRAFTER=dspark --max-context 32768\n" > "$DSB_DIR/side.txt"
    cat > "$DSB_DIR/fresh.err" <<'ERR'
[ink-trace] {"v":1,"seq":0,"tp":"T9","t_ms":1.057,"req":0,"ev":"init","slab":-1,"layer":-1,"tier":1,"kv_old":0,"kv_new":1024,"ms":0.000,"bytes":4194304,"n_host":0,"hyb":0,"vfree_mib":469.9}
[ink-trace] {"v":1,"seq":1,"tp":"T1","t_ms":1.247,"req":0,"L":3,"loops_env":0,"level":1,"seed":0,"epoch_ms":1797552780696,"vf0_mib":15685.9,"vf_load_mib":1981.9,"vf_runner_mib":557.9,"vf_dsp_mib":479.9,"dsp":1}
ERR
    : > "$DSB_DIR/free.csv"
    i=0
    while [ $i -lt 12 ]; do
        v=$((i < 4 ? 470 : i < 8 ? 426 : 338))
        printf "179755278%d.000,%d\n" "$i" "$v" >> "$DSB_DIR/free.csv"
        i=$((i + 1))
    done
else
    DSB_DIR="$DSB_PULLED"
    dsb_samples=210
    PC_FILE="$PC_PULLED"
fi

rc_py=0
nice -n 19 python3 -I -B "$E/../tools/one/calib/pair/reserve_from_trace.py" check-dyn \
    --pair "$E/data/one/pair-msi-stealth16-a1vig-ink.txt" \
    --model "$E/data/one/gen/ink.model-facts.txt" \
    --pc "$PC_FILE" \
    --guard 16 \
    --leg "$DSB_DIR:slots=1:tok=32768" || rc_py=$?

# BLOCKING-2 regression (FIX-DSPARK-RES-R1): --draft off and explicit "off"/"none" must select plain reserve 112 (never 152)
DOFF_DIR="$W/draft_off"
DOFF_PC="$W/pc-doff.txt"
mkdir -p "$DOFF_DIR"
printf "pc.gpu.alloc_gran_mib 8\npc.gpu.reserve_boot_mib 64\n" > "$DOFF_PC"
printf "INK_DF2=0 INK_DF2_NO_DSPARK=0 --max-context 32768 --draft off\n" > "$DOFF_DIR/side.txt"
cat > "$DOFF_DIR/fresh.err" <<'ERR'
[ink-trace] {"v":1,"seq":0,"tp":"T9","t_ms":1.057,"req":0,"ev":"init","slab":-1,"layer":-1,"tier":1,"kv_old":0,"kv_new":1024,"ms":0.000,"bytes":4194304,"n_host":0,"hyb":0,"vfree_mib":469.9}
[ink-trace] {"v":1,"seq":1,"tp":"T1","t_ms":1.247,"req":0,"L":3,"loops_env":0,"level":1,"seed":0,"epoch_ms":1797552780696,"vf0_mib":15685.9,"vf_load_mib":1981.9,"vf_runner_mib":557.9,"vf_dsp_mib":479.9,"dsp":1}
ERR
: > "$DOFF_DIR/free.csv"
i=0
while [ $i -lt 12 ]; do
    v=$((i < 6 ? 470 : 366))   # 104.0 MiB peak: SHORT against 112-16=96, false PASS against 152-16=136
    printf "179755278%d.000,%d\n" "$i" "$v" >> "$DOFF_DIR/free.csv"
    i=$((i + 1))
done
check_short() {
    local label=$1 peak=$2 samples=$3 rc=$4 output=$5
    printf '%s\n' "$output"
    [ "$rc" -eq 1 ] || fail "$label SHORT expected exit 1, got $rc"
    [ "$output" = "ENOUGH $label: SHORT | peak $peak MiB, reserve 112 (S=1 C=32768) - guard 16 = 96 MiB; ALIGN OK ($samples samples after the anchor, T1 line of fresh.err)
VERDICT: SHORT" ] || fail "$label invalid SHORT evidence"
}

doff_rc=0
doff_out=$(nice -n 19 python3 -I -B "$E/../tools/one/calib/pair/reserve_from_trace.py" check-dyn \
    --pair "$E/data/one/pair-msi-stealth16-a1vig-ink.txt" \
    --model "$E/data/one/gen/ink.model-facts.txt" \
    --pc "$DOFF_PC" \
    --guard 16 \
    --leg "$DOFF_DIR:slots=1:tok=32768" 2>&1) || doff_rc=$?
check_short draft_off 104.0 10 "$doff_rc" "$doff_out"

# Explicit :drafter=off must override leg dspark and model.drafter.kind=dspark (stop at first explicit source)
cp "$W/model.txt" "$W/model_dspark.txt"
printf "drafter.kind dspark\n" >> "$W/model_dspark.txt"
exp_off_rc=0
exp_off_out=$(nice -n 19 python3 -I -B "$E/../tools/one/calib/pair/reserve_from_trace.py" check-dyn \
    --pair "$E/data/one/pair-msi-stealth16-a1vig-ink.txt" \
    --model "$W/model_dspark.txt" \
    --pc "$PC_FILE" \
    --guard 16 \
    --leg "$DSB_DIR:slots=1:tok=32768:drafter=off" 2>&1) || exp_off_rc=$?
check_short dsB 132.0 "$dsb_samples" "$exp_off_rc" "$exp_off_out"

# Stored ID-2 B1 (--draft off) leg when mounted under portable-ai-drive
ID2_B1="/redacted/claude-transcripts/portable-ai-drive/desk/qwen4/emu/folders/q4-g2-id2-1-20261214-072721/B1"
ID2_PC="/redacted/claude-transcripts/portable-ai-drive/desk/qwen4/emu/folders/q4-g2-id2-1-20261214-072721/pc-gate.txt"
if [ -d "$ID2_B1" ] && [ -f "$ID2_PC" ]; then
    b1_out=$(nice -n 19 python3 -I -B "$E/../tools/one/calib/pair/reserve_from_trace.py" check-dyn \
        --pair "$E/data/one/pair-msi-stealth16-a1vig-ink.txt" \
        --model "$E/data/one/gen/ink.model-facts.txt" \
        --pc "$ID2_PC" \
        --guard 16 \
        --leg "$ID2_B1:slots=1:tok=32768" 2>&1) || fail "stored ID2 B1 check-dyn failed"
    echo "$b1_out"
    echo "$b1_out" | grep -q "reserve 112 (S=1 C=32768) - guard 16 = 96 MiB" || fail "stored ID2 B1 must report reserve 112 (not 152)"
fi

[ $rc_cpp -eq 0 ] && [ $rc_py -eq 0 ] || exit 1
echo "PASS DSPARK-RES-FIX"
