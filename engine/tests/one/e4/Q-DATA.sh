#!/bin/bash
# Q-DATA.sh - E4 unit Q-DATA: the model facts and the caps of Qwen4 are DATA ROWS; the lever literals of the core are gone. ASD-STE100.
# Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 6 row Q-DATA. Orders: ORDERS.md O-07 and O-08.1.
# Done-test of the design: a start with one row removed exits 2 and prints the name of the row. Needs g++, Python 3 and a Git checkout (no CUDA, no model, no box).
# What it checks:
#   1 the data files: the 7 serve rows, the 2 caps, indexer.block, kv.fmt_max, kv.first_max: each row has its value and a source comment on the line above it;
#     the Qwen4, Inkling2 and DeepSeek pair files hold the same 7 values (E34-FIX F1); the fallback file one-serve-rows.txt does not exist any more.
#   2 the literals 96, 32, 24, 10 (detect_repetition_loop), 128 (cut_top_k) and 67 (finite_logits) are not in the code lines of the core.
#   3 the readers: a table set with other values changes the loop test, the stride of finite_logits and the top-K cap; a 0 is refused with the index of the row;
#     with no table set the first read stops with exit 2 and the name of the row, also when a data file stands where the old fallback file stood (E34-FIX F1: no file is read);
#     the period of the loop test at the border loop_short_period (Q1: the short rule holds AT the border, the long rule one above it).
#   4 MAIN with the test family: all rows present = --check ok; each of the 7 rows removed (one at a time) = exit 2 and the row name; a bad value = exit 2 and the name;
#     a pair file with exactly 1 serve row = exit 2 and the name of the first missing row (Q2); m.eot_token_id in the facts = a second stop token (the STATE line and a serve run).
#   U14 I-SER: the 2 rows pair.sched.ser 1 and pair.sched.ser_slice 0 of the Inkling2 pair file: value, ONE time, a CARRIED source comment, read by the core table by name; the Qwen4 and DeepSeek files hold neither.
#   U-WRAP: the 4 rows pair.draft.max_draft 11, head_tree 12, head_fused 12, forest 0 of the Inkling2 pair file: value, ONE time, a CARRIED source comment, read by the core by name.
#   Q-DATA r2 (14 Dec 2026, rulings ESC-Q-EXP section 5 and ESC-Q-MEM open item 6; order O-08: no number without a source): the Qwen4 pair file holds pair.serve.seed (CARRIED), pair.serve.anti_loop 0 (CARRIED: no loop test in src/qwen4)
#   and pair.kv.align_tokens 256 (CARRIED), each ONE time with a CARRIED source comment on the line above; the facts row kv.fmt_max is 0 (the one engine serves KV format 0 only: kv_range_serves); one-profile.txt holds ONE row
#   SET|STRATA_ONE_PLACE_POOL|elastic|m.arch=qwen4exp and the real resolver gives it to Qwen4 only (DeepSeek and Inkling2: none); the pins of data/one hold (0 non-OK). The rows with NO source are not written: the test names each missing
#   input and checks its fallback or refusal. A row that is present must have a source comment.
#   Q-DATA r3 (14 Dec 2026, ruling ESC-EM6 and the hand-over of EM-7-r0.md): the 2 SEED rows of the predictor. A SEED is a value of the predictor or of a ruling, NOT a measure: reserve.m_forest_cap 8 (facts) and pair.pool.init_mib (pair),
#   each ONE time, the word SEED, the band, the class OUTSIDE, a source and the replacing leg in the comment line above it. The test lists each SEED row as 'SEED <row> <value> (to be replaced by leg <leg>)', never as ROW.
#   Q-DATA r4 (14 Dec 2026, SEED-41, Opus E4-GROUP-r1 F1): pair.pool.init_mib 12192 = the bytes of the 41 expert layers of the one engine (40 trunk layers and the MTP block, 10496 bodies); the r3 value 11760 counted 40 layers.
# It prints PASS Q-DATA and exits 0, or the failed check and exit 1. Run from any folder in WSL or Linux.
# Switches for the failing-first run: ONE_QD_CORE (the core folder under test, default src/one/core), ONE_QD_MAIN (one_main.cpp under test).
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
CORE=${ONE_QD_CORE:-$S/src/one/core}
MAIN=${ONE_QD_MAIN:-$S/src/one/one_main.cpp}
O=${TMPDIR:-/tmp}/q_data_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
F="-std=c++17 -Wall -Wextra -Werror -pthread"
fail() { echo "FAIL Q-DATA: $*"; exit 1; }
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }

PAIR=${ONE_QD_PAIR:-$S/data/one/pair-msi-stealth16-a1vig-q4.txt}   # ONE_QD_PAIR, ONE_QD_PROFILE, ONE_QD_FACTS: the failing-first run points them at the files before the change
PAIR_INK=$S/data/one/pair-msi-stealth16-a1vig-ink.txt
PAIR_DS=$S/data/one/pair-msi-stealth16-a1vig-ds.txt
FALL=$S/data/one/one-serve-rows.txt
FACTS=${ONE_QD_FACTS:-$S/src/qwen4/gen/qwen4.model-facts.txt}
PROFILE=${ONE_QD_PROFILE:-$S/data/one/one-profile.txt}
ROWS="pair.serve.top_k_cap pair.serve.finite_stride pair.serve.loop_min_len pair.serve.loop_max_period pair.serve.loop_short_period pair.serve.loop_short_reps pair.serve.loop_long_reps pair.serve.top_k_default pair.serve.last_n_default"

# 1 the data files
rowval() { grep -v '^#' "$2" | awk -v k="$1" '$1 == k { print $2 }' | head -1; }
rowsrc() { grep -B1 "^$1 " "$2" | head -1; }   # the line above the row
[ -f "$PAIR" ] || fail "$PAIR does not exist"
[ -f "$PAIR_INK" ] || fail "$PAIR_INK does not exist"
[ -f "$PAIR_DS" ] || fail "$PAIR_DS does not exist"
[ ! -e "$FALL" ] || fail "$FALL exists: the fallback file is removed (E34-FIX F1: a binary must not read a path of the source tree)"
for r in $ROWS; do
    a=$(rowval "$r" "$PAIR")
    [ -n "$a" ] || fail "the pair file has no row $r"
    for f in "$PAIR" "$PAIR_INK" "$PAIR_DS"; do
        b=$(rowval "$r" "$f")
        [ "$a" = "$b" ] || fail "the row $r differs: Qwen4 pair file '$a', $f '$b'"
        c=$(rowsrc "$r" "$f"); case "$c" in "#"*[Ss]ource*|"#"*ink_serve.h*) ;; *) fail "the row $r in $f has no source comment on the line above: '$c'";; esac
    done
done
want() { [ "$(rowval "$1" "$PAIR")" = "$2" ] || fail "the row $1 is '$(rowval "$1" "$PAIR")', not $2 (the value of the old code)"; }
want pair.serve.top_k_cap 128; want pair.serve.finite_stride 67; want pair.serve.loop_min_len 96; want pair.serve.loop_max_period 32
want pair.serve.loop_short_period 4; want pair.serve.loop_short_reps 24; want pair.serve.loop_long_reps 10
want pair.serve.top_k_default 64; want pair.serve.last_n_default 64
want pair.kernel.qsa_attn_max_slots 8; want pair.kernel.verify_max_t 8
# U6 / MS-CORE (RULING-ILOOP-FINDINGS 2.2, PLAN-BENCH-16dec.md X.2:1469): Inkling2 holds read_chunk 512; Qwen4 holds read_chunk 32 and read_slot_rows 8 (DERIVED: 4 slots x 8 rows/slot while n=1 keeps 8-row segments).
[ "$(rowval pair.serve.read_chunk "$PAIR_INK")" = 512 ] || fail "the row pair.serve.read_chunk in $PAIR_INK is '$(rowval pair.serve.read_chunk "$PAIR_INK")', not 512 (the chunk of the old binary: ink_backend.h:21)"
c=$(rowsrc pair.serve.read_chunk "$PAIR_INK"); case "$c" in "#"*[Ss]ource*) ;; *) fail "the row pair.serve.read_chunk in $PAIR_INK has no source comment on the line above: '$c'";; esac
[ "$(rowval pair.serve.read_chunk "$PAIR")" = 32 ] || fail "the row pair.serve.read_chunk in $PAIR is '$(rowval pair.serve.read_chunk "$PAIR")', not 32 (MS-CORE X.2)"
c=$(rowsrc pair.serve.read_chunk "$PAIR"); case "$c" in "#"*[Ss]ource*DERIVED*) ;; *) fail "the row pair.serve.read_chunk in $PAIR has no DERIVED source comment on the line above: '$c'";; esac
[ "$(rowval pair.serve.read_slot_rows "$PAIR")" = 8 ] || fail "the row pair.serve.read_slot_rows in $PAIR is '$(rowval pair.serve.read_slot_rows "$PAIR")', not 8 (MS-CORE X.2)"
c=$(rowsrc pair.serve.read_slot_rows "$PAIR"); case "$c" in "#"*[Ss]ource*DERIVED*) ;; *) fail "the row pair.serve.read_slot_rows in $PAIR has no DERIVED source comment on the line above: '$c'";; esac
# Q4READ (O-08.1): the fast read of Qwen4 is a data row; 0 = the old binary (default), with a source comment on the line above.
[ "$(rowval pair.serve.prefill_fast "$PAIR")" = 0 ] || fail "the row pair.serve.prefill_fast in $PAIR is '$(rowval pair.serve.prefill_fast "$PAIR")', not 0 (the old default)"
c=$(rowsrc pair.serve.prefill_fast "$PAIR"); case "$c" in "#"*[Ss]ource*CARRIED*) ;; *) fail "the row pair.serve.prefill_fast in $PAIR has no CARRIED source comment on the line above: '$c'";; esac
# U8 SEAM-ROWS (ILOOP-GROUP-r0-opus F1, F2): the Inkling2 pair file holds the 2 Keep rows of the old binary, each ONE time, with a source comment (state CARRIED) on the line above:
#   pair.keep.ckpt_min_prompt 16 (the literal of ink_serve.h:780) and pair.keep.max_defer 64 (kMaxDefer of ink_swapmod.h:24 and ink_swapdr.h:22).
# The core must read them by exactly these names (one_main.cpp table); the Qwen4 and DeepSeek pair files hold no row ckpt_min_prompt (an absent row = OFF: 0 = no checkpoint).
# HS-2 (15 Dec 2026): the row max_defer is the row of the swap (the request lines that wait while a model swap drains; an absent row = busy at once), so Qwen4 and DeepSeek hold it too, 64, ONE time, with a source comment.
for kv in "pair.keep.ckpt_min_prompt 16" "pair.keep.max_defer 64"; do
    k=${kv% *}; v=${kv#* }
    [ "$(rowval "$k" "$PAIR_INK")" = "$v" ] || fail "the row $k in $PAIR_INK is '$(rowval "$k" "$PAIR_INK")', not $v (the value of the old binary)"
    [ "$(grep -c "^$k " "$PAIR_INK")" = 1 ] || fail "the row $k must stand ONE time in $PAIR_INK"
    c=$(rowsrc "$k" "$PAIR_INK"); case "$c" in "#"*[Ss]ource*CARRIED*) ;; *) fail "the row $k in $PAIR_INK has no source comment with the state CARRIED on the line above: '$c'";; esac
    grep -q "{\"$k\", " "$MAIN" || fail "$MAIN does not read the row by the name $k (the table of one_main.cpp)"
    if [ "$k" = pair.keep.max_defer ]; then
        for f in "$PAIR" "$PAIR_DS"; do
            [ "$(rowval "$k" "$f")" = "$v" ] || fail "$f lacks the row $k $v (unit HS-2: the row of the swap)"
            [ "$(grep -c "^$k " "$f")" = 1 ] || fail "the row $k must stand ONE time in $f"
            c=$(rowsrc "$k" "$f"); case "$c" in "#"*CARRIED*) ;; *) fail "the row $k in $f has no source comment with the state CARRIED on the line above: '$c'";; esac
        done
    else
        # KEEP-ONE (Ruling AL.2): Qwen4 carries 16 (one_serve_keep.hpp:89); DeepSeek uses 2 (cdcec14f:ds4_model.cu:18098).
        [ "$(rowval "$k" "$PAIR")" = "16" ] || fail "$PAIR lacks row $k 16 (Ruling AL.2)"
        [ "$(grep -c "^$k " "$PAIR")" = 1 ] || fail "the row $k must stand ONE time in $PAIR"
        c=$(rowsrc "$k" "$PAIR"); case "$c" in "#"*CARRIED*) ;; *) fail "the row $k in $PAIR has no source comment with CARRIED: '$c'";; esac
        [ "$(rowval "$k" "$PAIR_DS")" = "2" ] || fail "$PAIR_DS lacks row $k 2 (Ruling AL.2)"
        [ "$(grep -c "^$k " "$PAIR_DS")" = 1 ] || fail "the row $k must stand ONE time in $PAIR_DS"
    fi
done
# U12 SEED-ROW (box rehearsal of 11 Dec 2026 21:06: binary L stopped at start, the required row was not in the real file): the Inkling2 pair file holds the REQUIRED row
#   pair.serve.seed 20261121 (the seed of a request that sends none: ink_serve.h:634), ONE time, with a source comment with the state CARRIED on the line above. The core reads it by this name (one_main.cpp table).
# A second row of the same name would replace the first (strata_oc_set), so the file must hold it one time. This check names no value of Qwen4 or DeepSeek: their files are not changed here (open item of U12).
k=pair.serve.seed
[ "$(rowval "$k" "$PAIR_INK")" = 20261121 ] || fail "the row $k in $PAIR_INK is '$(rowval "$k" "$PAIR_INK")', not 20261121 (the value of the old binary: ink_serve.h:634)"
[ "$(grep -c "^$k " "$PAIR_INK")" = 1 ] || fail "the row $k must stand ONE time in $PAIR_INK"
c=$(rowsrc "$k" "$PAIR_INK"); case "$c" in "#"*[Ss]ource*CARRIED*) ;; *) fail "the row $k in $PAIR_INK has no source comment with the state CARRIED on the line above: '$c'";; esac
grep -q "{\"$k\", .*true}" "$MAIN" || fail "$MAIN does not read the row $k as a required row (the table of one_main.cpp)"
# U16 ANTI-LOOP-ROW (ID3-REST-r0.md H2, row S56): the Inkling2 pair file holds the OPTIONAL row pair.serve.anti_loop 1 (the old default of ServeConfig::anti_loop: ink_serve.h:486; only --no-anti-loop turns it off: ink_main.cpp:683-684),
#   ONE time, with a source comment with the state CARRIED on the line above. The core reads it by this name (one_main.cpp table, StepConfig::anti_loop); a row that is not there reads 0 = the repetition test OFF.
k=pair.serve.anti_loop
[ "$(rowval "$k" "$PAIR_INK")" = 1 ] || fail "the row $k in $PAIR_INK is '$(rowval "$k" "$PAIR_INK")', not 1 (the old default: ink_serve.h:486 anti_loop = true)"
[ "$(grep -c "^$k " "$PAIR_INK")" = 1 ] || fail "the row $k must stand ONE time in $PAIR_INK"
c=$(rowsrc "$k" "$PAIR_INK"); case "$c" in "#"*[Ss]ource*CARRIED*) ;; *) fail "the row $k in $PAIR_INK has no source comment with the state CARRIED on the line above: '$c'";; esac
grep -q "{\"$k\", " "$MAIN" || fail "$MAIN does not read the row by the name $k (the table of one_main.cpp)"
# U14 I-SER (RULING-L-DPSSER.md section 3 U14; the n2 fault of binary L): the Inkling2 pair file holds the 2 optional rows of the serial slice, each ONE time, with a source comment with the state CARRIED on the line above:
#   pair.sched.ser 1 (the policy of the pair: ink_one_sched.h:26, :33, :46, auto_ser 1) and pair.sched.ser_slice 0 (the default of INK_DPSSER_SLICE: ink_trace.h:1124). The core reads them by exactly these names
#   (one_main.cpp table, unit U13 SchedPlan); the seam writes the EFFECTIVE value of both into the pair file copy of the main (ink_one_seam.h sched_rows_from: ser 1 only with INK_DPSSER=1, MSF off, P above 1).
#   The Qwen4 and DeepSeek pair files hold neither row (an absent row = ser 0 = the parent loop).
for kv in "pair.sched.ser 1" "pair.sched.ser_slice 0"; do
    k=${kv% *}; v=${kv#* }
    [ "$(rowval "$k" "$PAIR_INK")" = "$v" ] || fail "the row $k in $PAIR_INK is '$(rowval "$k" "$PAIR_INK")', not $v (the value of the old code: ink_one_sched.h:46, ink_trace.h:1124)"
    [ "$(grep -c "^$k " "$PAIR_INK")" = 1 ] || fail "the row $k must stand ONE time in $PAIR_INK"
    c=$(rowsrc "$k" "$PAIR_INK"); case "$c" in "#"*[Ss]ource*CARRIED*) ;; *) fail "the row $k in $PAIR_INK has no source comment with the state CARRIED on the line above: '$c'";; esac
    grep -q "{\"$k\", " "$MAIN" || fail "$MAIN does not read the row by the name $k (the table of one_main.cpp, unit U13)"
    for f in "$PAIR" "$PAIR_DS"; do [ -z "$(rowval "$k" "$f")" ] || fail "$f holds a row $k: Qwen4 and DeepSeek do not change"; done
done
# U-WRAP (ID-3, RULING-ID3-UNITS.md section 3 and 4.2; no new measure): the Inkling2 pair file holds the 4 rows of the drafter of the fused path, each ONE time, with a source comment with the state CARRIED on the line above:
#   pair.draft.max_draft 11 (min(12, tree_cap) - 1: ink_cuda_backend.cu:1708, :1796), pair.draft.head_tree 12 and pair.draft.head_fused 12 (the room of a fused step: ink_serve.h:1389, :1284), pair.draft.forest 0 (the default;
#   the seam writes the effective value with MSF on: ink_one_seam.h sched_rows_from). The core reads them by exactly these names (one_main.cpp, the drafter block); the core needs head_tree and head_fused above max_draft.
for kv in "pair.draft.max_draft 11" "pair.draft.head_tree 12" "pair.draft.head_fused 12" "pair.draft.forest 0"; do
    k=${kv% *}; v=${kv#* }
    [ "$(rowval "$k" "$PAIR_INK")" = "$v" ] || fail "the row $k in $PAIR_INK is '$(rowval "$k" "$PAIR_INK")', not $v (the value of the old binary: ink_cuda_backend.cu:1708, ink_serve.h:1284, :1389)"
    [ "$(grep -c "^$k " "$PAIR_INK")" = 1 ] || fail "the row $k must stand ONE time in $PAIR_INK"
    c=$(rowsrc "$k" "$PAIR_INK"); case "$c" in "#"*[Ss]ource*CARRIED*) ;; *) fail "the row $k in $PAIR_INK has no source comment with the state CARRIED on the line above: '$c'";; esac
    grep -q "row(\"$k\"" "$MAIN" || fail "$MAIN does not read the row by the name $k (the drafter block of one_main.cpp)"
done
[ "$(rowval pair.draft.head_tree "$PAIR_INK")" -gt "$(rowval pair.draft.max_draft "$PAIR_INK")" ] && [ "$(rowval pair.draft.head_fused "$PAIR_INK")" -gt "$(rowval pair.draft.max_draft "$PAIR_INK")" ] || fail "head_tree and head_fused must be above max_draft in $PAIR_INK (the core refuses the drafter otherwise)"
rowsrc pair.kernel.qsa_attn_max_slots "$PAIR" | grep -q "qsa_decode_attn.hpp:55" || fail "the cap row qsa_attn_max_slots names no source line"
rowsrc pair.kernel.verify_max_t "$PAIR" | grep -q "window_limits.hpp" || fail "the cap row verify_max_t names no source line"
for kv in "indexer.block 4" "kv.fmt_max 0" "kv.first_max 0"; do
    k=${kv% *}
    [ "$(rowval "$k" "$FACTS")" = "${kv#* }" ] || fail "the model fact $k is not ${kv#* } in $FACTS"
    case "$(rowsrc "$k" "$FACTS")" in "#"*[Ss]ource*) ;; *) fail "the model fact $k has no source comment on the line above";; esac
done
for k in eos_token_id vocab_size hidden_size; do [ -n "$(rowval $k "$FACTS")" ] || fail "the model fact $k is missing in $FACTS"; done
# U-TQ-DATA (15 Dec 2026, plan row 7): Qwen4 has 2 end tokens, 2 rows: eos_token_id 248046 (<|im_end|>) and eot_token_id 248044 (<|endoftext|>). The core reads both (one_main.cpp kRows and resolve_model, R_EOS and R_EOT).
# The values: the load log of the real file by stock llama.cpp, desk/qwen4/prof-results/q4-prof-1/Q4-PROF-1.06.N2DIAG.off.step0.engine.err:114-115 and :180-181 (the 2 end-of-generation tokens 248044 '<|endoftext|>' and 248046 '<|im_end|>').
[ "$(rowval eos_token_id "$FACTS")" = 248046 ] || fail "the model fact eos_token_id is '$(rowval eos_token_id "$FACTS")', not 248046 (<|im_end|>) in $FACTS"
[ "$(rowval eot_token_id "$FACTS")" = 248044 ] || fail "the model fact eot_token_id is '$(rowval eot_token_id "$FACTS")', not 248044 (<|endoftext|>) in $FACTS (without it the core stops at 1 end token: one_main.cpp resolve_model, R_EOT)"
[ "$(grep -c '^eot_token_id ' "$FACTS")" = 1 ] || fail "the row eot_token_id must stand ONE time in $FACTS (a second row of the same name replaces the first: strata_oc_set)"
case "$(rowsrc eot_token_id "$FACTS")" in "#"*[Ss]ource*) ;; *) fail "the model fact eot_token_id has no source comment on the line above";; esac

# 2 the old literals are not in the code lines (comment lines do not count)
code() { grep -v '^[[:space:]]*//' "$1"; }
body=$(code "$CORE/one_serve_step.hpp" | sed -n '/inline bool detect_repetition_loop/,/^}/p')
[ -n "$body" ] || fail "detect_repetition_loop is not in $CORE/one_serve_step.hpp"
if echo "$body" | grep -nwE '96|32|24|10'; then fail "detect_repetition_loop still holds a lever literal (96, 32, 24 or 10)"; fi
if code "$CORE/one_sample.hpp" | grep -nwE '128|67'; then fail "one_sample.hpp still holds the literal 128 or 67 in a code line"; fi
if code "$CORE/one_sample.hpp" | grep -nE '__FILE__|ifstream|one-serve-rows|serve_rows_load_host'; then fail "one_sample.hpp still reads a fallback file (F1: the path comes from __FILE__)"; fi

# 3 the readers (host test, no CUDA)
cat > "$O/rows_test.cpp" <<'CPP'
#include <cstdio>
#include <cstring>
#include "one_serve_step.hpp"
using namespace strata::one;
static int bad = 0;
#define CK(c) do { if (!(c)) { std::printf("CHECK failed: %s (line %d)\n", #c, __LINE__); ++bad; } } while (0)
int main() {
    // the table is set by the caller (the main sets it from the pair file; this test sets the values of the data files)
    int old[sample::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64};
    CK(sample::serve_rows_set(old) == -1);
    { std::vector<int32_t> g(95, 7); CK(!serve::detect_repetition_loop(g)); g.push_back(7); CK(serve::detect_repetition_loop(g)); }
    const sample::ServeRows& r0 = sample::serve_rows();
    CK(r0.v[sample::kRowTopKCap] == 128 && r0.v[sample::kRowFiniteStride] == 67 && r0.v[sample::kRowLoopMinLen] == 96);
    // Q1 (E34-WAVE2-r1-opus 8.3): the border of loop_short_period (4). A period AT the border needs loop_short_reps (24) repeats, a period one above it needs loop_long_reps (10).
    {
        auto hist = [](int period, int reps) {   // 56 ids that never repeat, then `reps` repeats of a pattern of `period` ids
            std::vector<int32_t> g;
            for (int i = 0; i < 56; ++i) g.push_back(1000 + i);
            for (int r = 0; r < reps; ++r) for (int k = 0; k < period; ++k) g.push_back(k + 1);
            return g;
        };
        CK(!serve::detect_repetition_loop(hist(4, 10)));    // period 4 = the border: 10 repeats are too few (a long rule would stop here)
        CK(!serve::detect_repetition_loop(hist(4, 17)));    // 17 repeats: too few for period 4 (24) and for its multiple 8 (10 repeats of 8 = 20 of 4)
        CK(serve::detect_repetition_loop(hist(4, 24)));     // 24 repeats stop
        CK(serve::detect_repetition_loop(hist(5, 10)));     // period 5 = border + 1: 10 repeats stop
        CK(!serve::detect_repetition_loop(hist(5, 9)));
    }
    // a 0 is refused with its index and the table stays
    int z[sample::kServeRowN] = {128, 67, 96, 32, 0, 24, 10, 64, 64};
    CK(sample::serve_rows_set(z) == sample::kRowLoopShortPeriod);
    CK(sample::serve_rows().v[sample::kRowLoopShortPeriod] == 4);
    // other values change the behaviour
    int v[sample::kServeRowN] = {4, 3, 10, 4, 1, 5, 3, 64, 64};
    CK(sample::serve_rows_set(v) == -1);
    { std::vector<int32_t> g(9, 7); CK(!serve::detect_repetition_loop(g)); g.push_back(7); CK(serve::detect_repetition_loop(g)); }
    { std::vector<int32_t> g; for (int i = 0; i < 12; ++i) { g.push_back(1); g.push_back(2); } CK(serve::detect_repetition_loop(g)); }   // period 2 (long): 3 repeats from n >= 10
    { std::vector<int32_t> g; for (int i = 0; i < 12; ++i) g.push_back(i); CK(!serve::detect_repetition_loop(g)); }
    { float a[10] = {}; a[3] = NAN; CK(!sample::finite_logits(a, 10)); float b[10] = {}; b[4] = NAN; CK(sample::finite_logits(b, 10)); }   // stride 3: ids 0, 3, 6, 9
    {
        std::vector<float> lg(50, 0.0f); sample::SampleOpts s; s.temperature = 1.0f; s.top_k = 100;
        std::vector<int> idx; std::vector<double> p;
        CK(sample::cut_top_k(lg.data(), 50, s, idx, p) == 4);   // the cap row 4 wins over top_k 100
    }
    if (bad != 0) return 1;
    std::printf("rows_test ok\n");
    return 0;
}
CPP
g++ $F -I "$CORE" -I "$S/include" "$O/rows_test.cpp" -o "$O/rows_test" || fail "the build of the reader test"
RC=0; "$O/rows_test" > "$O/rows_test.out" 2>&1 || RC=$?
[ "$RC" = 0 ] || fail "the reader test exit $RC: $(cat "$O/rows_test.out")"
# no table set: the first read is exit 2 and the line names the first row. A data file stands where the old fallback file stood: it is NOT read (F1)
mkdir -p "$O/nodata/engine/src/one/core" "$O/nodata/engine/data/one"; cp "$CORE"/*.hpp "$O/nodata/engine/src/one/core/"
cp "$PAIR" "$O/nodata/engine/data/one/one-serve-rows.txt"
cat > "$O/nodata_test.cpp" <<'CPP'
#include "one_sample.hpp"
int main() { return strata::one::sample::serve_rows().v[0] == 0 ? 3 : 0; }
CPP
g++ $F -I "$O/nodata/engine/src/one/core" "$O/nodata_test.cpp" -o "$O/nodata_test" || fail "the build of the no table test"
RC=0; "$O/nodata_test" > "$O/nodata.out" 2>&1 || RC=$?
[ "$RC" = 2 ] || fail "no table set: exit $RC, not 2 (a data file next to the header must not be read): $(cat "$O/nodata.out")"
has "$(cat "$O/nodata.out")" "[one-fault] ONE_ROWS" || fail "no table set: no fault line: $(cat "$O/nodata.out")"
has "$(cat "$O/nodata.out")" "pair.serve.top_k_cap" || fail "no table set: the fault line does not name the row: $(cat "$O/nodata.out")"

# 4 MAIN with the test family (the build of unit MAIN, tests/one/e2/toy_family.hpp)
cat > "$O/toy_tu.cpp" <<'CPP'
#define strata_one_family data_toy_family
#include "toy_family.hpp"
#undef strata_one_family
strata_family* strata_one_family() {
    auto* f = data_toy_family();
    if (std::getenv("DATA_CHAIN")) {  // Reach the MTP row checks only. No draft may run.
        f->drafter_kind = "mtp-q4";  // Match the Q4 port requested by BAT-C10.
        f->chain_head = [](strata_family*, const int*, const int64_t*, const int32_t*, int, int, int32_t*) { return -1; };
        f->chain_observe = [](strata_family*, int, const strata_dr_taps*, int64_t, int) { return -1; };
        f->chain_catch_up = [](strata_family*, int, int64_t) { return -1; };
    }
    return f;
}
#include "strata/core/vmm.hpp"
namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool vmm_copy_d2d(void*, const void*, uint64_t) { return false; }
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
VmmChunk VmmRange::unmap(int64_t) { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
}  // namespace strata::core
CPP
[ -f "$MAIN" ] || fail "$MAIN does not exist"
g++ $F -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$S/tests/one/e2" -DSTRATA_ONE_NO_MAIN -I "$S/src/qwen4" "$MAIN" "$O/toy_tu.cpp" "$D/../battery/data_main.cpp" -o "$O/one_main_toy" || fail "the build of one_main with the test family"
mk() {   # $1 = folder; $2 = a pair key to remove ("" = none); $3 = a "key value" line to add to the model facts
    mkdir -p "$1"
    printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$1/profile.txt"
    printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$1/pc.txt"
    printf 'reserve.base_mib 88\nreserve.slot_mib 160\nreserve.graph_cap_slots 2\nreserve.ctx_base_tok 32768\nreserve.ctx_step_mib 0\nreserve.swap_guard_mib 16\nmax_slots 2\nserve.max_ctx 256\nserve.seed 42\nkv.align_tokens 16\nkv_fmt_min_ctx 100000\n' > "$1/pair.txt"
    grep -v '^#' "$PAIR" | grep -E '^pair\.serve\.(top_k_cap|finite_stride|loop_|top_k_default|last_n_default)' >> "$1/pair.txt"   # the 9 rows of the data file of Qwen4 (Q-DATA r2 + U-ADAPT-CORE-2: the file now holds more pair.serve rows; the toy keeps its own)
    printf 'arch toy\nnum_hidden_layers 4\nhidden_size 8\nvocab 16\neos_token_id 9\ntoy.width 3\nreserve.m_forest_cap 8\nreserve.t1_stage_mib 33\nreserve.kv_move_visit_kb 3.0\nreserve.drafter_slot_mib 0\nreserve.drafter_kv_step_mib 0\n' > "$1/facts.txt"
    if [ -n "$2" ]; then grep -v "^$2 " "$1/pair.txt" > "$1/p.tmp" || true; mv "$1/p.tmp" "$1/pair.txt"; fi
    if [ -n "$3" ]; then echo "$3" >> "$1/facts.txt"; fi
}
run() {   # $1 = folder; the rest = the arguments; stdin = the lines. Sets RC, OUT, ERR.
    local dir=$1; shift
    RC=0
    env -i STRATA_ONE_PROFILE="$dir/profile.txt" STRATA_ONE_PC="$dir/pc.txt" STRATA_ONE_PAIR="$dir/pair.txt" "$O/one_main_toy" --model "$dir/m.bin" --model-facts "$dir/facts.txt" "$@" > "$dir/out.txt" 2> "$dir/err.txt" || RC=$?
    OUT=$(cat "$dir/out.txt"); ERR=$(cat "$dir/err.txt")
}
mk "$O/a" "" ""
run "$O/a" --check < /dev/null
[ "$RC" = 0 ] || fail "all rows present: --check exit $RC: $ERR"
has "$OUT" "strata-one --check: ok" || fail "all rows present: --check printed no ok line: $OUT"
# each of the 7 rows removed, one at a time: exit 2 and the NAME of the row, and no STATE line
for r in $ROWS; do
    mk "$O/r_$r" "$r" ""
    run "$O/r_$r" --check < /dev/null
    [ "$RC" = 2 ] || fail "row $r removed: exit $RC, not 2: $OUT $ERR"
    has "$ERR" "[one-fault]" || fail "row $r removed: no [one-fault] line: $ERR"
    has "$ERR" "$r" || fail "row $r removed: the fault line does not name the row: $ERR"
    if has "$OUT" "STATE"; then fail "row $r removed: a STATE line was printed"; fi
done
# a bad value: exit 2 and the row name
mk "$O/b" "" ""; sed -i 's/^pair.serve.loop_min_len .*/pair.serve.loop_min_len 0/' "$O/b/pair.txt"
run "$O/b" --check < /dev/null
if [ "$RC" != 2 ] || ! has "$ERR" "pair.serve.loop_min_len"; then fail "loop_min_len=0: exit $RC, $ERR"; fi
# a fraction is not a whole number
mk "$O/b3" "" ""; sed -i 's/^pair.serve.loop_min_len .*/pair.serve.loop_min_len 1.5/' "$O/b3/pair.txt"
run "$O/b3" --check < /dev/null
if [ "$RC" != 2 ] || ! has "$ERR" "pair.serve.loop_min_len"; then fail "loop_min_len=1.5: exit $RC, $ERR"; fi
# Q2 (E34-WAVE2-r1-opus 8.3): a pair file with exactly 1 serve row is a fault, and the line names the FIRST row that is missing (the order of the table)
n=0
for keep in $ROWS; do
    mk "$O/one_$n" "" ""
    grep -v '^pair\.serve\.\(top_k_cap\|finite_stride\|loop_\|top_k_default\|last_n_default\)' "$O/one_$n/pair.txt" > "$O/one_$n/p.tmp"
    grep "^$keep " "$PAIR" >> "$O/one_$n/p.tmp"; mv "$O/one_$n/p.tmp" "$O/one_$n/pair.txt"
    [ "$(grep -c '^pair\.serve\.\(top_k_cap\|finite_stride\|loop_\|top_k_default\|last_n_default\)' "$O/one_$n/pair.txt")" = 1 ] || fail "the test pair file for $keep has not exactly 1 serve row"
    if [ "$keep" = pair.serve.top_k_cap ]; then first=pair.serve.finite_stride; else first=pair.serve.top_k_cap; fi
    run "$O/one_$n" --check < /dev/null
    if [ "$RC" != 2 ] || ! has "$ERR" "the row $first is missing" || has "$OUT" "STATE"; then fail "only the row $keep: exit $RC must be 2 and name the first missing row $first: $OUT $ERR"; fi
    n=$((n + 1))
done
# the serve run with the rows in place: the toy answers (the table is set by MAIN, not read from a file)
printf 'GEN 6 5,6\nQUIT\n' > "$O/a/in.txt"
RC=0; env -i STRATA_ONE_PROFILE="$O/a/profile.txt" STRATA_ONE_PC="$O/a/pc.txt" STRATA_ONE_PAIR="$O/a/pair.txt" "$O/one_main_toy" --model "$O/a/m.bin" --model-facts "$O/a/facts.txt" < "$O/a/in.txt" > "$O/a/out2.txt" 2> "$O/a/err2.txt" || RC=$?
[ "$RC" = 0 ] || fail "the serve run exit $RC: $(cat "$O/a/out2.txt") $(cat "$O/a/err2.txt")"
has "$(cat "$O/a/out2.txt")" "DONE" || fail "the serve run gave no DONE line"
# the row m.eot_token_id: a second stop token (the toy end token eos is 9; the toy next token is token + 1; eot 7 stops the request at 7)
mk "$O/e" "" "eot_token_id 7"
run "$O/e" --check < /dev/null
[ "$RC" = 0 ] || fail "eot row: --check exit $RC: $ERR"
has "$OUT" '"stop_ids":"2"' || fail "eot row: the STATE line has not 2 stop ids: $OUT"
printf 'GEN 6 5,6\nQUIT\n' > "$O/e/in.txt"
RC=0; env -i STRATA_ONE_PROFILE="$O/e/profile.txt" STRATA_ONE_PC="$O/e/pc.txt" STRATA_ONE_PAIR="$O/e/pair.txt" "$O/one_main_toy" --model "$O/e/m.bin" --model-facts "$O/e/facts.txt" < "$O/e/in.txt" > "$O/e/out2.txt" 2> "$O/e/err2.txt" || RC=$?
[ "$RC" = 0 ] || fail "eot serve run exit $RC"
o=$(cat "$O/e/out2.txt")
has "$o" "T 7" || fail "eot serve run gave no 'T 7': $o"
if has "$o" "T 8"; then fail "eot row 7 did not stop the request: a token after 7: $o"; fi
mk "$O/e0" "" ""
run "$O/e0" --check < /dev/null
has "$OUT" '"stop_ids":"1"' || fail "no eot row: the STATE line has not 1 stop id: $OUT"
mk "$O/e1" "" "eot_token_id abc"
run "$O/e1" --check < /dev/null
if [ "$RC" != 2 ] || ! has "$ERR" "m.eot_token_id"; then fail "eot_token_id=abc: exit $RC, $ERR"; fi
# U-TQ-DATA (plan row 7): the REAL Qwen4 facts give the core 2 stop ids. The test family gets the end-token rows of $FACTS in place of its own eos row; the core counts them: STATE stop_ids (one_main.cpp resolve_model, sc.stop_ids).
mk "$O/q4" "" ""
sed -i "s/^eos_token_id .*/eos_token_id $(rowval eos_token_id "$FACTS")/" "$O/q4/facts.txt"
[ -z "$(rowval eot_token_id "$FACTS")" ] || echo "eot_token_id $(rowval eot_token_id "$FACTS")" >> "$O/q4/facts.txt"
run "$O/q4" --check < /dev/null
[ "$RC" = 0 ] || fail "the end-token rows of $FACTS: --check exit $RC: $ERR"
has "$OUT" '"stop_ids":"2"' || fail "the end-token rows of $FACTS give the core $(echo "$OUT" | grep -o '"stop_ids":"[0-9]*"'), not 2 stop ids: $OUT"
# ---- Q-DATA r2 (14 Dec 2026; rulings ESC-Q-EXP section 5 and ESC-Q-MEM open item 6; order O-08: each lever value is a data row with a source; a row with no measured and no carried source is NOT written)
# 5 the rows that r2 writes: each ONE time, the value, a source comment with the state CARRIED on the line above, and the core reads the row by this name (one_main.cpp table).
r2row() {   # $1 = key, $2 = value, $3 = a word that the source comment must hold (the old code or the record)
    local k=$1 v=$2 w=$3
    [ "$(rowval "$k" "$PAIR")" = "$v" ] || fail "r2: the row $k in $PAIR is '$(rowval "$k" "$PAIR")', not $v"
    [ "$(grep -c "^$k " "$PAIR")" = 1 ] || fail "r2: the row $k must stand ONE time in $PAIR"
    c=$(rowsrc "$k" "$PAIR"); case "$c" in "#"*[Ss]ource*CARRIED*) ;; *) fail "r2: the row $k has no source comment with the state CARRIED on the line above: '$c'";; esac
    has "$c" "$w" || fail "r2: the source comment of the row $k does not name $w: '$c'"
    grep -q "{\"$k\", " "$MAIN" || fail "r2: $MAIN does not read the row by the name $k (the table of one_main.cpp)"
}
# seed: the Qwen4 old code has no seed (it is greedy); the value is the common seed of the one engine (the Inkling2 row, from ink_serve.h:634)
r2row pair.serve.seed 20261121 ink_serve.h:634
[ "$(rowval pair.serve.seed "$PAIR")" = "$(rowval pair.serve.seed "$PAIR_INK")" ] || fail "r2: the seed of the Qwen4 pair file differs from the Inkling2 pair file (one engine, one seed)"
grep -q "{\"pair.serve.seed\", .*true}" "$MAIN" || fail "r2: $MAIN does not read pair.serve.seed as a required row"
# anti_loop: the Qwen4 old code has no repetition test (grep in src/qwen4: 0 lines); the carried value is 0 = OFF. The Inkling2 row is 1 (ink_serve.h:486): another old default.
r2row pair.serve.anti_loop 0 src/qwen4
# card_tok is NOT written: the old Qwen4 BatchRunner gave the greedy token of each row (bb3fd89:qwen4_sched_batch.hpp BatchRunner::forward, "the head and the argmax"); no old value maps to the lever, and where the argmax ran is UNVERIFIED; see the ABSENT line below.
# align_tokens: the value 256 stands in the 2 other pair files (the ruling ESC-Q-EXP section 5 names them); the old Qwen4 main read it with no fallback
r2row pair.kv.align_tokens 256 pair-msi-stealth16-a1vig
[ "$(rowval pair.kv.align_tokens "$PAIR")" = "$(rowval pair.kv.align_tokens "$PAIR_INK")" ] && [ "$(rowval pair.kv.align_tokens "$PAIR")" = "$(rowval pair.kv.align_tokens "$PAIR_DS")" ] || fail "r2: pair.kv.align_tokens differs from the Inkling2 or the DeepSeek pair file"
# a KV block is a whole number of QSA pages: align % indexer.block = 0 (ESC-Q-MEM 4.1: block_pages = align / page_size, page_size = indexer.block)
[ $(( $(rowval pair.kv.align_tokens "$PAIR") % $(rowval indexer.block "$FACTS") )) = 0 ] || fail "r2: pair.kv.align_tokens is not a multiple of indexer.block"
# kv.fmt_max: the one engine serves the KV format 0 only on the KV range of the core (kv_range_serves: the formats 1 to 3 have arrays of different cell bytes; unit KV-PITCH)
c=$(rowsrc kv.fmt_max "$FACTS"); has "$c" "kv_range_serves" || fail "r2: the source comment of kv.fmt_max does not name kv_range_serves: '$c'"
grep -q "kv_range_serves" "$S/src/qwen4/qwen4_family_mem.hpp" || fail "r2: kv_range_serves is not in qwen4_family_mem.hpp (the source of kv.fmt_max)"
# the profile row: ONE row for Qwen4 (the family needs the expert pool: ESC-Q-EXP OPEN-3). No other row of the switch.
[ "$(grep -c "^SET|STRATA_ONE_PLACE_POOL|" "$PROFILE")" = 1 ] || fail "r2: $PROFILE must hold ONE row SET|STRATA_ONE_PLACE_POOL|"
grep -q "^SET|STRATA_ONE_PLACE_POOL|elastic|m.arch=qwen4exp|.*ESC-Q-EXP" "$PROFILE" || fail "r2: $PROFILE has no row SET|STRATA_ONE_PLACE_POOL|elastic|m.arch=qwen4exp|<source: ESC-Q-EXP>"
# the resolver, A/B: the real profile with the real Qwen4 facts and pair file gives the family flat-moe and the switch elastic; DeepSeek (also flat-moe) and Inkling2 get no such row.
cat > "$O/resolve_test.cpp" <<'CPP'
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "one_core.hpp"
#include "one_alias.hpp"
#include "one_params.hpp"
static const char* ev(const char* k) { const char* v = strata_one_env(k); return v != nullptr ? v : "(unset)"; }
int main(int argc, char** argv) {   // PROFILE MODEL_FACTS PAIR PC_FILE (the PC file is written here)
    if (argc < 5) return 64;
    FILE* pf = std::fopen(argv[4], "w"); if (pf == nullptr) return 65;
    std::fputs("gpu.alloc_gran_mib 8\n", pf); std::fclose(pf);
    strata_oc_facts f; strata_oc_facts_init(&f);
    const int rc = strata_op_resolve(argv[1], argv[4], argv[2], argv[3], "B", &f, strata_op_global(), stderr);
    std::printf("RESOLVE rc=%d family=%s pool=%s kvfmt=%s uqk=%s\n", rc, strata_op_global()->family, ev("STRATA_ONE_PLACE_POOL"), ev("STRATA_ONE_KV_FMT"), ev("STRATA_ONE_UQK"));
    return 0;
}
CPP
g++ $F -I "$S/src" -I "$CORE" "$O/resolve_test.cpp" -o "$O/resolve_test" || fail "r2: the build of the resolver test"
resolve() {   # $1 = profile, $2 = facts, $3 = pair, $4 = the value of STRATA_ONE_LANE or "". The output (the RESOLVE line and the fault lines) is in RES.
    if [ -n "$4" ]; then RES=$(env -i STRATA_ONE_LANE="$4" "$O/resolve_test" "$1" "$2" "$3" "$O/rpc.txt" 2>&1); else RES=$(env -i "$O/resolve_test" "$1" "$2" "$3" "$O/rpc.txt" 2>&1); fi
}
resolve "$PROFILE" "$FACTS" "$PAIR" off
has "$RES" "RESOLVE rc=0 family=flat-moe pool=elastic" || fail "r2: the profile on the Qwen4 facts and pair file (STRATA_ONE_LANE=off) does not give rc=0 family=flat-moe pool=elastic: $(printf '%s' "$RES" | grep -v '"tp":"SET"' | tail -3)"
resolve "$PROFILE" "$S/data/one/gen/ds.model-facts.txt" "$PAIR_DS" off
has "$RES" "RESOLVE rc=0 family=flat-moe pool=(unset)" || fail "r2: DeepSeek (family flat-moe too) must get no STRATA_ONE_PLACE_POOL row: $(printf '%s' "$RES" | tail -1)"
has "$RES" "uqk=(unset)" || fail "Q4-ONE-RUN: DeepSeek must get no STRATA_ONE_UQK row from the profile: $(printf '%s' "$RES" | tail -1)"
resolve "$PROFILE" "$S/data/one/gen/ink.model-facts.txt" "$PAIR_INK" off
has "$RES" "pool=(unset)" || fail "r2: Inkling2 must get no STRATA_ONE_PLACE_POOL row: $(printf '%s' "$RES" | tail -1)"
has "$RES" "uqk=(unset)" || fail "Q4-ONE-RUN: Inkling2 must get no STRATA_ONE_UQK row from the profile: $(printf '%s' "$RES" | tail -1)"
# Q4-ONE-RUN (14 Dec 2026, the first card run): the MTP block of the Qwen4 file is Q4_K; its lane row is the universal row of the core (STRATA_ONE_UQK=1). ONE row, Qwen4 only.
resolve "$PROFILE" "$FACTS" "$PAIR" off
has "$RES" "uqk=1" || fail "Q4-ONE-RUN: the profile on the Qwen4 files does not set STRATA_ONE_UQK=1 (blk.40 Q4_K has no lane row without it): $(printf '%s' "$RES" | grep -v '"tp":"SET"' | tail -2)"
[ "$(grep -c "^SET|STRATA_ONE_UQK|" "$PROFILE")" = 1 ] || fail "Q4-ONE-RUN: $PROFILE must hold ONE row SET|STRATA_ONE_UQK|"
# the down-expert types of the Qwen4 file (16, 17, 18, 21, 22) and of its MTP block (12) have a card kernel: the list STRATA_D_FMTS of the core holds them in each branch
IQK=$S/src/kernels/cuda/iq_kernels.cu
for t in 12 16 17 18 21 22; do
    n=$(grep "^#define STRATA_D_FMTS(X)" "$IQK" | grep -c "X($t)")
    [ "$n" = "$(grep -c "^#define STRATA_D_FMTS(X)" "$IQK")" ] || fail "Q4-ONE-RUN: the down type $t of the Qwen4 file is not in each STRATA_D_FMTS list of iq_kernels.cu"
done
# ---- Q-DATA r3 (14 Dec 2026; ruling ESC-EM6.md:46 and section 5.2 item 5; hand-over of EM-7-r0.md section 10 (a)): the 2 SEED rows. A SEED is a prediction, not a measure: the comment above it names the tag SEED, the band, the class OUTSIDE, the source and the leg that replaces it.
r3seed() {   # $1 = file, $2 = key, $3 = value, $4 = band, $5 = the source that the comment must name, $6 = the leg that replaces it
    local f=$1 k=$2 v=$3 b=$4 w=$5 l=$6
    [ "$(rowval "$k" "$f")" = "$v" ] || fail "r3: the row $k in $f is '$(rowval "$k" "$f")', not $v"
    [ "$(grep -c "^$k " "$f")" = 1 ] || fail "r3: the row $k must stand ONE time in $f"
    c=$(rowsrc "$k" "$f")
    case "$c" in "#"*SEED*[Ss]ource*) ;; *) fail "r3: the row $k has no comment with the word SEED and a source on the line above: '$c'";; esac
    has "$c" "class OUTSIDE" || fail "r3: the comment of the row $k does not name the class OUTSIDE: '$c'"
    has "$c" "band $b" || fail "r3: the comment of the row $k does not name the band $b: '$c'"
    has "$c" "$w" || fail "r3: the comment of the row $k does not name the source $w: '$c'"
    has "$c" "Replaced by: leg $l" || fail "r3: the comment of the row $k does not name 'Replaced by: leg $l': '$c'"
    local lo=${b%%..*} hi=${b##*..}
    [ "$v" -ge "$lo" ] && [ "$v" -le "$hi" ] || fail "r3: the value $v of the row $k is not inside its band $b"
}
r3seed "$FACTS" reserve.m_forest_cap 8 8..8 "ESC-EM6.md:46" "C1"
c=$(rowsrc reserve.m_forest_cap "$FACTS"); has "$c" "NOT print" || fail "r3: the comment of reserve.m_forest_cap must say that the predictor does NOT print this value (EM-7-r0.md finding 1): '$c'"
[ "$(rowval pair.kernel.qsa_attn_max_slots "$PAIR")" = 8 ] && [ "$(rowval pair.kernel.verify_max_t "$PAIR")" = 8 ] || fail "r3: the 2 pair rows that give m_forest_cap (qsa_attn_max_slots, verify_max_t) are not both 8 in $PAIR"
grep -q "{\"m.reserve.m_forest_cap\", .*true}" "$MAIN" || fail "r3: $MAIN does not read m.reserve.m_forest_cap as a required row"
# PS-POOL (15 Dec 2026): pair.pool.init_mib is no longer hardcoded in the Qwen4 pair file; core/one_place.hpp one_pool_init_bytes computes it dynamically from the open file's expert bytes and measured room (pair.pool.init_mib remains override-only).
[ -z "$(rowval pair.pool.init_mib "$PAIR")" ] || fail "PS-POOL: $PAIR still holds a hardcoded pair.pool.init_mib row (must be computed by one_pool_init_bytes)"
grep -q "{\"pair.pool.init_mib\", " "$MAIN" || fail "r3: $MAIN does not read the row pair.pool.init_mib by name"
grep -q "one_pool_init_bytes(" "$MAIN" || fail "PS-POOL: $MAIN does not call one_pool_init_bytes"
# the leg of each SEED row (used by the list below)
seedleg() { case "$1" in reserve.m_forest_cap) echo C1;; *) echo "?";; esac; }
# the pins of the data folder: 0 non-OK
inventory=$(python3 -IB "$D/../battery/data_inventory.py") || fail "BAT-C08 inventory or lineage"
[ "$inventory" = "PASS DATA-INVENTORY" ] || fail "no inventory receipt: $inventory"
echo "$inventory"
( cd "$S/data/one" && sha256sum -c DATA.SHA256 > "$O/pins.out" 2>&1 ) || fail "r2: sha256sum -c DATA.SHA256 has a non-OK line: $(grep -v ': OK$' "$O/pins.out" | head -3)"
# BAT-C10. Keep the missing input and its probe visible. Only tested absences are allowed.
# One line: file kind | key | the probe that gives the value | the gate that the row blocks
receipt=$(python3 -IB "$D/../battery/data_rows.py" "$O" "$PROFILE" "$PAIR" "$FACTS") || fail "BAT-C10 missing rows"
[ "$receipt" = "PASS DATA-ROWS sequences=145 MTP=2" ] || fail "incomplete row matrix: $receipt"
echo "$receipt"
say() { echo "$*"; echo "$*" >> "$O/list.out"; }
: > "$O/list.out"
while IFS="|" read -r kind key probe gate; do
    [ -n "$key" ] || continue
    if [ "$kind" = facts ]; then f=$FACTS; else f=$PAIR; fi
    if [ -n "$(rowval "$key" "$f")" ]; then
        c=$(rowsrc "$key" "$f"); case "$c" in "#"*SEED*[Ss]ource*) say "SEED $key $(rowval "$key" "$f") (to be replaced by leg $(seedleg "$key"))";; "#"*[Ss]ource*CARRIED*|"#"*[Ss]ource*MEASURED*|"#"*[Ss]ource*DERIVED*) say "ROW   $key = $(rowval "$key" "$f") (a source comment is on the line above)";; *) fail "r2: the row $key is present with no source comment (CARRIED, MEASURED or DERIVED) on the line above: '$c'";; esac
    else
        case "$key" in
            pair.max_slots|pair.serve.max_ctx|pair.kv.range_mib|pair.pool.slots_max|pair.picks_file|pair.serve.card_tok|pair.lane.row|pair.lane.ref_bytes|pair.reserve.base_mib)
                echo "ABSENT $key | UNVERIFIED, no row written | probe: $probe | blocks: $gate" ;;
            *) fail "unexpected missing row $key" ;;
        esac
    fi
done <<'ROWS'
facts|reserve.m_forest_cap|a card job: one start at 1 session with the rows 8, 16 and 32 (the scratch of one step grows with the rows: qwen4_trunk_ops.cu CudaTrunkOps::init) and the line [one-mem] MEM with m_max; value = the most rows that fit at the largest max_ctx of the job|G3 start (required row: one_main.cpp kRows, R_M_CAP)
pair|pair.max_slots|the flag --max-slots of the G3 job (the old Qwen4 jobs pass it: kit-base/base-jobs.json:69; the flag wins: one_main.cpp resolve_model, a.max_slots before R_SLOTS); a row only when the kit has no flag|only the arithmetic of pair.kv.range_mib and pair.pool.slots_max
pair|pair.serve.max_ctx|the flag --max-context of the G3 job (the flag wins: one_main.cpp resolve_model, a.max_ctx before R_MAX_CTX); a row only when the kit has no flag|only the arithmetic of pair.kv.range_mib
pair|pair.kv.range_mib|arithmetic of the G3 job values: max_slots x max_ctx x kv_pos_b / 1048576 rounded up (kv_pos_b = the STATE key kv_pos_b of --check; 22528 for the pilot file: ESC-Q-MEM.md:227)|G3 (absent: no KV range, kv_base NULL, the family refuses at slot_open: one_main.cpp open_card when neither kv_must nor kv_can, qwen4_family_mem.cu KvCard::open and qwen4_family_step.hpp CardOps::slot_open; with kv_must, VmmPool::init_vmm rejects zero range in one_vmm_pool.hpp)
pair|pair.pool.slots_max|= the value of pair.max_slots of the job (the rule of one_place.hpp one_pool_slots_allowed and one_pool_start_n); absent = 1 slot (ONE_POOL_SLOTS_PARENT)|a gate with more than 1 session (not G3 at 1 session)
pair|pair.picks_file|one run with STRATA_ONE_PICK_OUT=path after the trace is wired to the one engine (job q4-port-prof-1; the file must hold 41 rows: ESC-Q-EXP.md section 9 item 10)|no gate (absent = the uniform pack order)
pair|pair.serve.card_tok|a lever job at 1 session: the G3 greedy identity run with card_tok 0 (host logits) and with 1 (the token from the card), same output required; the old Qwen4 BatchRunner gave the greedy token of each row (bb3fd89:qwen4_sched_batch.hpp BatchRunner::forward); that it ran on the card, and so that 1 matches it, is UNVERIFIED|no gate (absent = 0 = host logits rows: Q-STEP must give them, qwen4_family.hpp Family::cb_step)
pair|pair.lane.row|the route and pair calibration of tools/one/calib/route and calib/pair with a Qwen4 expert body (7 numbers: ESC-Q-EXP.md section 5 group 3; not carried: the Inkling2 and DeepSeek rows differ in each number)|G3 start unless the job sets STRATA_ONE_LANE (the profile row faults without it: see the profile refusal check below); the cold expert path needs it
pair|pair.lane.ref_bytes|bytes of one expert body of the model file: s1_model_facts.py parse on the box shards gives the tensor types, then gate + up + down bytes (the types are not verified: qwen4.model-facts.txt fmt.tensor_types none)|as pair.lane.row
pair|pair.lane.rb_gu|the lane bench of the calibration kit (the pair files name *lanebench*.jsonl; ESC-Q-EXP.md section 5 group 5)|the cold expert path only (way 2 of G3)
pair|pair.lane.rb_dn|the lane bench of the calibration kit (as pair.lane.rb_gu)|the cold expert path only (way 2 of G3)
pair|pair.reserve.base_mib|B4 CS2: reserve_from_trace.py derive-dyn on Qwen4 traces for the 6 pair.reserve rows (DYNRES-DESIGN.md:175-182); absent = the dynamic rule is off and the reserve is pair.reserve_mib, then pc.gpu.reserve_boot_mib, then 0 (one_place.hpp one_reserve_rows_load and one_reserve_bytes)|a later gate than G3 (which one: UNVERIFIED); a card out of memory at G3 if the PC file has no pc.gpu.reserve_boot_mib
facts|drafter.tap_n|the MTP drafter rows (m.drafter.tap_*, pair.draft.*, pair.verify.*, pair.mtp.*): measured by the Q-pilot; required only when STRATA_ONE_DRAFTER is set (Q2-MAP.md section 3 row R23)|a gate with the drafter on (the G3 legs run with the MTP off: DESIGN-QWEN4.md:402)
ROWS
# r3: each SEED row is listed as a SEED (with its leg) and no SEED row is listed as a ROW
for k in reserve.m_forest_cap:8; do
    grep -qxF "SEED ${k%%:*} ${k##*:} (to be replaced by leg C1)" "$O/list.out" || fail "r3: the list above has no line 'SEED ${k%%:*} ${k##*:} (to be replaced by leg C1)'"
    ! grep -q "^ROW   ${k%%:*} " "$O/list.out" || fail "r3: the SEED row ${k%%:*} is listed as a ROW (a seed must not look like a measure)"
done
# E3 LANE-ROWS: pair.lane.rb_gu and pair.lane.rb_dn are present in the Qwen4 pair file with a MEASURED source comment
for k in pair.lane.rb_gu pair.lane.rb_dn; do
    v=$(rowval "$k" "$PAIR")
    [ -n "$v" ] && [ "$v" -gt 0 ] 2> /dev/null || fail "E3: $k is absent or not positive in $PAIR"
    grep -q "^ROW   $k = $v " "$O/list.out" || fail "E3: $k is not listed as ROW in Q-DATA output"
done
# Q4DEAD (O-07.5): the lend row and the 12 cache rows of the Qwen4 pair file had no reader (ExpertRunner lend and cache helpers: dead). They are gone, with the helpers and the field gdn_conv_hist.
QEXP=$S/src/qwen4/qwen4_family_exp.hpp
for k in pair.lend.keep_free_mib pair.cache.inflight pair.cache.margin pair.cache.bonus pair.cache.decay pair.cache.decay_every pair.cache.lru_k pair.cache.lru_need pair.cache.lru_win pair.cache.recent_n pair.cache.recent_fills pair.cache.recent_need pair.cache.recent_win; do
    ! grep -q "^$k " "$PAIR" || fail "Q4DEAD: the row $k is still in $PAIR (no Qwen4 code reads it)"
done
for w in ExpCachePolicy exp_cache_ lend_ledger lend_keep_free_bytes lend_grant lend_tail_take lend_plan one_lend_ pair.lend pair.cache; do
    ! grep -q "$w" "$QEXP" || fail "Q4DEAD: $QEXP still holds $w (dead code, O-07.5)"
done
! grep -qE "(\*|->)gdn_conv_hist\b" "$S/src/qwen4/qwen4_trunk.cuh" "$S/src/qwen4/qwen4_trunk.cu" || fail "Q4DEAD: the TrunkBuffers field gdn_conv_hist (always null) is still there"
# The shipped pair lacks both lane inputs. Default auto must refuse both by name.
resolve "$PROFILE" "$FACTS" "$PAIR" ""
has "$RES" "RESOLVE rc=-1 " || fail "expected lane=auto refusal: $RES"
for spec in pair.lane.row:STRATA_ONE_PAIR_LANE pair.lane.ref_bytes:STRATA_ONE_LANE_BYTES; do
    has "$RES" "[one-fault] one-profile: @${spec%:*} missing for row ${spec#*:} (lane=auto): stop (exit 2)" || fail "missing lane fault $spec: $RES"
done
[ "$(grep -c "\[one-fault\]" <<< "$RES")" = 2 ] || fail "unexpected additional fault: $RES"
# KV-SHARE: pair.keep.pfx_step, pfx_rungs, pfx_tail, pfx_keep_max, pfx_budget_mib exist in Qwen4 pair file with source lines
for k in pair.keep.pfx_step pair.keep.pfx_rungs pair.keep.pfx_tail pair.keep.pfx_keep_max pair.keep.pfx_budget_mib; do
    v=$(rowval "$k" "$PAIR")
    [ -n "$v" ] && [ "$v" -gt 0 ] 2> /dev/null || fail "KV-SHARE: $k is absent or not positive in $PAIR"
    grep -B1 "^$k " "$PAIR" | grep -qiE 'source:|carried|derived' || fail "KV-SHARE: $k lacks a source line above it in $PAIR"
done
# I-07: pair.park.{cap_mib,ram_mib,min_tokens} exist across all 3 pair files with CARRIED source lines and matching one_main.cpp kRows keys
for spec in "pair.park.cap_mib:8192:16384:0" "pair.park.ram_mib:0:1024:-1" "pair.park.min_tokens:512:1024:0" "pair.park.oversize_keep:64:64:64"; do
    IFS=: read -r k v_ink v_ds v_q4 <<< "$spec"
    grep -q "{\"$k\", " "$MAIN" || fail "I-07: $MAIN does not read the row $k"
    for fpair in "$PAIR_INK:$v_ink" "$PAIR_DS:$v_ds" "$PAIR:$v_q4"; do
        f=${fpair%%:*}; want_v=${fpair#*:}
        [ "$(rowval "$k" "$f")" = "$want_v" ] || fail "I-07: $k in $f is '$(rowval "$k" "$f")', not $want_v"
        [ "$(grep -c "^$k " "$f")" = 1 ] || fail "I-07: $k must stand ONE time in $f"
        c=$(rowsrc "$k" "$f"); case "$c" in "#"*[Ss]ource*CARRIED*) ;; *) fail "I-07: $k in $f lacks a CARRIED source comment on the line above: '$c'";; esac
    done
done
# the rows that the ruling leaves ABSENT (the value 0 is the rule, not a gap) and the rows that the record leaves absent: INFO lines
echo "INFO  absent by ruling (value 0 or the parent): pair.pool.init_mib (PS-POOL: core one_pool_init_bytes computes from file expert bytes and card room; override only), pair.pool.min_mib (ESC-Q-EXP section 5 group 2: no floor), pair.route.max_stage (ruling FABLE-Q4-STAGEQ-1300: stage 64 failed the top1 bar, ASTRA-STAGEQ-r0.md; max_stage 0; Q-ROUTE.sh proves it), STRATA_ONE_PAIR_STAGE (group 3: o_stage 0)"
echo "INFO  absent by record (the old Qwen4 code has no such lever, or the record shows none): pair.serve.admit_min, pair.keep.ckpt_min_prompt (pair.keep.max_defer = 64 since HS-2; pair.keep.pfx_* set by KV-SHARE; pair.park.* set by I-07 as 0/0/0 CARRIED), pair.sched.ser, pair.sched.ser_slice, pair.kv_fmt_min_ctx (the old main default is 0: bb3fd89:qwen4/main.cpp kv_switches_start), m.vocab_unpadded (the GGUF has 248320 tokens = vocab_size: LL-GSQ3.gguf-metadata.txt:62-69). The row m.eot_token_id is NOT absent since U-TQ-DATA: the GGUF has no eot key, the value 248044 is the second end-of-generation token of the file (see the check after the facts rows). pair.serve.read_chunk = 32 and pair.serve.read_slot_rows = 8 since MS-CORE."
# KIND-SUFFIX (Ruling ESC-g2hooks-q4-reader Change 3): every pair.reserve.*.<x>, m.reserve.*.<x>, and reserve.*.<x> suffix in pair and model files must be a valid KIND id from one-alias.txt.
ALIAS_FILE=$S/data/one/one-alias.txt
python3 -I -B - "$ALIAS_FILE" "$PAIR" "$PAIR_INK" "$PAIR_DS" "$FACTS" "$S/data/one/gen/ds.model-facts.txt" "$S/data/one/gen/ink.model-facts.txt" "$O" <<'PY' || fail "KIND-SUFFIX validation failed"
import os, sys

alias_path, files = sys.argv[1], sys.argv[2:-1]
tmp = sys.argv[-1]
valid_kinds = set()
for ln in open(alias_path, encoding="utf-8"):
    if ln.startswith("KIND|"):
        parts = ln.strip().split("|")
        if len(parts) >= 2 and parts[1]:
            valid_kinds.add(parts[1])
assert valid_kinds, f"no KIND rows found in {alias_path}"

def check_file(path):
    bad = []
    for lineno, ln in enumerate(open(path, encoding="utf-8"), 1):
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("VAL|"):
            continue
        k = s.split(None, 1)[0]
        parts = k.split(".")
        # Pair/model suffixed rows: pair.reserve.<field>.<kind>, m.reserve.<field>.<kind>, reserve.<field>.<kind>
        if len(parts) == 4 and parts[0] in ("pair", "m") and parts[1] == "reserve":
            sfx = parts[3]
            if sfx not in valid_kinds:
                bad.append((lineno, k, sfx))
        elif len(parts) == 3 and parts[0] == "reserve":
            sfx = parts[2]
            if sfx not in valid_kinds:
                bad.append((lineno, k, sfx))
    return bad

for fp in files:
    errs = check_file(fp)
    if errs:
        print(f"FAIL unknown reserve KIND suffix in {fp}: {errs}", file=sys.stderr)
        sys.exit(1)

bad_pair = os.path.join(tmp, "bad_pair_kind.txt")
open(bad_pair, "w", encoding="utf-8").write("pair.reserve.base_mib.banana 136\n")
errs = check_file(bad_pair)
assert len(errs) == 1 and errs[0][2] == "banana", f"expected negative catch for banana, got {errs}"
print(f"ok   KIND-SUFFIX: valid kinds={sorted(valid_kinds)} across {len(files)} data files; negative check caught banana")
PY

bash "$D/Q-ROUTE.sh"
echo "PASS Q-DATA"
