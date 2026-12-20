#!/bin/bash
# DR-BIND.sh - host test of unit U-DR-BIND (ruling desk/qwen4/plan/rulings/ESC-EVE-14dec.md section 4.4). ASD-STE100.
# Needs g++, git and Python 3 (no CUDA, no model, no box; stub headers stand in for cuda_runtime.h).
# Checks:
#   1. Retirement of the 5 supported==0 stubs in core/one_drafter.hpp (strata_dr_kind_table count == 0) and dead mtp-ds4 rows in one-alias.txt (KIND|mtp-ds4 == 0, mtp-ds4> == 0), plus ONE|STRATA_ONE_DRAFTER|...|qwen4 allows lookup (mtp-q4,lookup) and alias/resolve checks.
#   2. Core lookup binding (STRATA_ONE_DRAFTER=lookup and mtp-q4,lookup) in one_main.cpp on 2 active slots across:
#      (a) toy chain family (with real one-alias.txt, tag qwen4): prompt seeding via read_queued + 2-slot verify rounds + chain+lookup merge.
#      (b) DeepSeek seam (ds4_one_seam.hpp) on 2 slots with draft_block==0: draft.n_drafters() == 1 and 2-slot lookup verify rounds match plain output.
#      (c) Inkling2 seam (ink_one_seam.h, -DINK_ONE_LOOP -DINK_ONE_DSPARK) on 2 slots: draft.n_drafters() == 1 and 2-slot lookup verify rounds match plain output.
#   3. Inkling2 DSpark binding (STRATA_ONE_DRAFTER=dspark and dspark,lookup) in ink_one_seam.h on >=2 slots: draft.n_drafters() >= 1, DSpark proposes and verifies on 2 slots, and ink_cuda_backend.cu wires one_dr_.lkt_seed + one_df2::TreePort::lkt_seed works on host.
# Prints PASS DR-BIND and exits 0, or prints the failed checks and exits 1.
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
O=$(mktemp -d "${TMPDIR:-/tmp}/dr_bind.XXXXXX")
trap 'rm -rf "$O"' EXIT
FAIL=0
ok()   { echo "ok   $*"; }
bad()  { echo "FAIL DR-BIND: $*"; FAIL=$((FAIL + 1)); }
has()  { printf '%s' "$1" | grep -qF -- "$2"; }

CXX="nice -n 19 g++ -std=c++17 -O0 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-format-truncation -pthread"
ALIAS="$S/data/one/one-alias.txt"
CU="$S/src/inkling2/cuda/ink_cuda_backend.cu"
slot_toks() { printf '%s\n' "$1" | grep "^BT $2 " | awk '{printf "%s ", $3}'; }

# Precompile one_main.o (-DSTRATA_ONE_NO_MAIN) once to speed up seam harness links
if ! $CXX -DSTRATA_ONE_NO_MAIN -I "$S/src/one" -I "$S/src" -I "$S/include" -include "$D/../e2/lookup_spy.hpp" -c "$S/src/one/one_main.cpp" -o "$O/one_main.o"; then
    echo "FAIL DR-BIND: compile one_main.o failed"; exit 1
fi

# ---- 1. Retired stubs in one_drafter.hpp and dead mtp-ds4 rows / qwen4 lookup row in one-alias.txt ----
cat > "$O/chk_tbl.cpp" <<'CPP'
#include <cstdio>
#include "one/core/one_drafter.hpp"
int main() {
    int n = 0;
    const strata_dr_kind* t = strata_dr_kind_table(&n);
    int unsup = 0;
    for (int i = 0; i < n; ++i) {
        if (t[i].supported == 0) ++unsup;
    }
    std::printf("n=%d unsup=%d\n", n, unsup);
    return unsup == 0 ? 0 : 1;
}
CPP
if $CXX -I "$S/src" "$O/chk_tbl.cpp" -o "$O/chk_tbl"; then
    T_OUT=$("$O/chk_tbl") && ok "1a: core kind table has 0 supported==0 stubs ($T_OUT)" || bad "1a: core kind table still holds supported==0 stubs ($T_OUT)"
else
    bad "1a: build chk_tbl failed"
fi

c_kind_ds4=$(grep -c '^KIND|mtp-ds4|' "$ALIAS" || true)
c_alias_ds4=$(grep -v '^#' "$ALIAS" | grep -c 'mtp-ds4>' || true)
[ "$c_kind_ds4" = 0 ] && ok "1b: KIND|mtp-ds4 count == 0" || bad "1b: KIND|mtp-ds4 count == $c_kind_ds4 (expected 0)"
[ "$c_alias_ds4" = 0 ] && ok "1c: mtp-ds4> count == 0" || bad "1c: mtp-ds4> count == $c_alias_ds4 (expected 0)"
q4_row=$(grep '^ONE|STRATA_ONE_DRAFTER|.*|qwen4$' "$ALIAS" || true)
if has "$q4_row" "mtp-q4" && has "$q4_row" "lookup"; then
    ok "1d: qwen4 STRATA_ONE_DRAFTER row allows mtp-q4 and lookup ($q4_row)"
else
    bad "1d: qwen4 STRATA_ONE_DRAFTER row lacks lookup: '$q4_row'"
fi
cat > "$O/chk_al.cpp" <<'CPP'
#include <cstdlib>
#include <cstring>
#include "one/core/one_alias.hpp"
int main(int argc, char** argv) {
    if (argc < 4) return 99;
    for (int i = 4; i < argc; ++i) {
        char* eq = std::strchr(argv[i], '=');
        if (eq) { *eq = '\0'; setenv(argv[i], eq + 1, 1); }
    }
    setenv("STRATA_ONE_DRAFTER", argv[2], 1);
    return strata_one_alias_apply(argv[1], argv[3], stderr);
}
CPP
if $CXX -I "$S/src" "$O/chk_al.cpp" -o "$O/chk_al"; then
    al_ok=1
    for tc in "ink:dspark,lookup:0" "ink:lookup,dspark:0" "ink:dflash2,lookup:0" "ink:dflash2,dspark:2" "ink:dspark,banana:2" "ink:dspark,:2" \
              "ds4:lookup,dspark:0" "ds4:dspark,lookup:0" "ds4:lookup,dspark:0:DS4_CTXDRAFT=1" "ds4:lookup,dspark:2:DS4_CTXDRAFT=0" "qwen4:mtp-q4,lookup:0"; do
        IFS=: read -r tg vl ex xt <<< "$tc"
        arc=0; env -i "$O/chk_al" "$ALIAS" "$vl" "$tg" ${xt:+"$xt"} >/dev/null 2>&1 || arc=$?
        [ "$arc" = "$ex" ] || { bad "1e: alias apply $tg '$vl' $xt returned $arc (expected $ex)"; al_ok=0; }
    done
    [ "$al_ok" = 1 ] && ok "1e: strata_one_alias_apply accepts comma-listed STRATA_ONE_DRAFTER across ink/ds4/qwen4 and rejects bad/conflicting lists"
else
    bad "1e: build chk_al failed"
fi

# ---- 2. one_main.cpp + toy chain family (2 slots, lookup and mtp-q4,lookup) ----
cat > "$O/toy_chain.cpp" <<'CPP'
#define strata_one_family toy_strata_one_family_base
#include "e2/toy_family.hpp"
#undef strata_one_family
#include "strata/core/vmm.hpp"
#include "core/one_serve_draft.hpp"
#include "opt/one_chain.hpp"
namespace {
typedef int (*serve_bind_fn)(strata_family*, void*, void*, char*, size_t);
serve_bind_fn g_base_bind = nullptr;
int g_chain_calls = 0;
int g_chain_maxn = 0;   // B1/M1: the largest slot count of one chain_head call (2 = the batch verb ran, 1 = the per-slot verb)
struct MaxnPrint { ~MaxnPrint() { std::printf("CHAIN_MAXN %d calls=%d\n", g_chain_maxn, g_chain_calls); std::fflush(stdout); } } g_maxn_print;
typedef int (*step_fn_t)(strata_family*, const strata_fam_batch*, strata_fam_out*);
step_fn_t g_base_step = nullptr;

int toy_chain_head(strata_family*, const int*, const int64_t*, const int32_t* tok, int n, int, int32_t* next) {
    ++g_chain_calls;
    if (n > g_chain_maxn) g_chain_maxn = n;
    if (std::getenv("TOY_CHAIN_FAIL") != nullptr) return -1;   // Q4-MTP-FIX 2f: a chain_head that fails (the FAULT line then names the kind)
    for (int i = 0; i < n; ++i) next[i] = (tok[i] + 1) % 16;
    return 0;
}
int toy_chain_observe(strata_family*, int, const strata_dr_taps*, int64_t, int) { return 0; }
int toy_chain_catch_up(strata_family*, int, int64_t) { return 0; }
int chain_step_wrap(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
    const int rc = g_base_step(f, b, out);
    static const float z[64] = {};
    static const void* tp[1] = {z};
    if (rc == 0 && b->want_taps) { out->taps.n_taps = 1; out->taps.tap_width = 8; out->taps.ptrs = tp; }
    return rc;
}

int spy_bind(strata_family* f, void* keep, void* draft, char* why, size_t nwhy) {
    const int rc = g_base_bind != nullptr ? g_base_bind(f, keep, draft, why, nwhy) : 0;
    auto* d = static_cast<strata::one::serve::Draft*>(draft);
    std::printf("SPY_DRAFTERS %d chain_calls=%d\n", d->n_drafters(), g_chain_calls);
    std::fflush(stdout);
    return rc;
}
}  // namespace

strata_family* strata_one_family(void) {
    strata_family* f = toy_strata_one_family_base();
    if (std::getenv("TOY_CHAIN") != nullptr) {
        f->drafter_kind = "mtp-q4";
        f->chain_head = toy_chain_head;
        f->chain_observe = toy_chain_observe;
        f->chain_catch_up = toy_chain_catch_up;
        g_base_step = f->step;
        f->step = chain_step_wrap;
    }
    g_base_bind = f->serve_bind;
    f->serve_bind = spy_bind;
    return f;
}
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
bool VmmRange::commit_run(int64_t, VmmChunk) { return false; }
}  // namespace strata::core
CPP
# Fix VmmRange::commit_run signature in stub above
sed -i 's/bool VmmRange::commit_run(int64_t, VmmChunk)/bool VmmRange::commit_run(int64_t, int64_t)/' "$O/toy_chain.cpp"

if $CXX -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$S/tests/one" "$S/src/one/one_main.cpp" "$O/toy_chain.cpp" -o "$O/toy_chain"; then
    mkdir -p "$O/tc"
    cat > "$O/tc/profile.txt" <<'EOF'
FORM|one-profile-1
FAMILY|dense|m.num_hidden_layers>0
SET|STRATA_ONE_DRAFT_NODES|3|m.drafter.layers>0,m.arch=toy,r.parallel<=4,r.ctx<=1024|test row
EOF
    printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$O/tc/pc.txt"
    cat > "$O/tc/pair.txt" <<'EOF'
reserve.base_mib 88
reserve.slot_mib 160
reserve.graph_cap_slots 2
reserve.ctx_base_tok 32768
reserve.ctx_step_mib 0
reserve.swap_guard_mib 16
max_slots 2
serve.max_ctx 256
serve.seed 42
kv.align_tokens 16
kv_fmt_min_ctx 100000
pair.serve.top_k_cap 128
pair.serve.finite_stride 67
pair.serve.loop_min_len 96
pair.serve.loop_max_period 32
pair.serve.loop_short_period 4
pair.serve.loop_short_reps 24
pair.serve.loop_long_reps 10
pair.serve.top_k_default 64
pair.serve.last_n_default 64
pair.draft.win_cap 8
pair.draft.verify_tok_b 0
pair.draft.max_draft 4
pair.draft.head_tree 8
pair.draft.head_fused 8
pair.draft.forest 2
pair.mtp.alpha_1 0.8
pair.mtp.alpha_2 0.8
EOF
    cat > "$O/tc/facts.txt" <<'EOF'
arch toy
num_hidden_layers 4
hidden_size 8
vocab 16
eos_token_id 15
toy.width 3
drafter.layers 1
drafter.tap_n 1
drafter.tap_width 8
drafter.tap_elem_bytes 2
reserve.m_solo 4
reserve.m_forest_cap 8
reserve.t1_stage_mib 33
reserve.kv_move_visit_kb 3.0
reserve.drafter_slot_mib 0
reserve.drafter_kv_step_mib 0
EOF
    cat > "$O/tc/in.txt" <<'EOF'
BGEN 0 6 slot_read=1 1,2,3,4,5,1,2,3
BGEN 1 6 slot_read=1 2,3,4,5,6,2,3,4
QUIT
EOF
    # Wait after QUIT won't lose lines since BGEN arrives first, add brief sleep in subshell to let both BGEN run before QUIT if needed
    feed_two() { printf 'BGEN 0 6 slot_read=1 1,2,3,4,5,1,2,3\nBGEN 1 6 slot_read=1 2,3,4,5,6,2,3,4\n'; sleep 0.2; printf 'QUIT\n'; }

    RC=0
    feed_two | env -i STRATA_ONE_PROFILE="$O/tc/profile.txt" STRATA_ONE_PC="$O/tc/pc.txt" STRATA_ONE_PAIR="$O/tc/pair.txt" STRATA_ONE_ALIAS="$ALIAS" TOY_BIND=1 \
        "$O/toy_chain" --model "$O/tc/m.bin" --model-facts "$O/tc/facts.txt" --max-slots 2 > "$O/tc/ref.out" 2> "$O/tc/ref.err" || RC=$?
    REF_OUT=$(cat "$O/tc/ref.out")
    REF0=$(slot_toks "$REF_OUT" 0); REF1=$(slot_toks "$REF_OUT" 1)
    [ "$RC" = 0 ] && [ -n "$REF0" ] && [ -n "$REF1" ] || bad "2: toy ref failed rc=$RC"

    RC=0
    feed_two | env -i STRATA_ONE_PROFILE="$O/tc/profile.txt" STRATA_ONE_PC="$O/tc/pc.txt" STRATA_ONE_PAIR="$O/tc/pair.txt" STRATA_ONE_ALIAS="$ALIAS" TOY_BIND=1 STRATA_ONE_DRAFTER=lookup \
        "$O/toy_chain" --model "$O/tc/m.bin" --model-facts "$O/tc/facts.txt" --max-slots 2 > "$O/tc/lk.out" 2> "$O/tc/lk.err" || RC=$?
    LK_OUT=$(cat "$O/tc/lk.out"); LK_ERR=$(cat "$O/tc/lk.err")
    if [ "$RC" = 0 ] && has "$LK_OUT" "SPY_DRAFTERS 1 " && has "$LK_ERR" '"port_lookup":"suffix"' && ! has "$LK_ERR" '"accepted":"0"' \
       && [ "$(slot_toks "$LK_OUT" 0)" = "$REF0" ] && [ "$(slot_toks "$LK_OUT" 1)" = "$REF1" ]; then
        ok "2a: one_main + toy (no chain) STRATA_ONE_DRAFTER=lookup 2 slots binds lookup & matches tokens"
    else
        bad "2a: one_main STRATA_ONE_DRAFTER=lookup 2 slots failed (rc=$RC spy=$(printf '%s' "$LK_OUT" | grep SPY_DRAFTERS) err=$(printf '%s' "$LK_ERR" | tail -2))"
    fi

    RC=0
    feed_two | env -i STRATA_ONE_PROFILE="$O/tc/profile.txt" STRATA_ONE_PC="$O/tc/pc.txt" STRATA_ONE_PAIR="$O/tc/pair.txt" STRATA_ONE_ALIAS="$ALIAS" TOY_BIND=1 TOY_CHAIN=1 STRATA_ONE_DRAFTER=mtp-q4,lookup \
        "$O/toy_chain" --model "$O/tc/m.bin" --model-facts "$O/tc/facts.txt" --max-slots 2 > "$O/tc/qlk.out" 2> "$O/tc/qlk.err" || RC=$?
    QLK_OUT=$(cat "$O/tc/qlk.out"); QLK_ERR=$(cat "$O/tc/qlk.err")
    if [ "$RC" = 0 ] && has "$QLK_OUT" "SPY_DRAFTERS 2 " && has "$QLK_ERR" '"port_lookup":"suffix"' && ! has "$QLK_ERR" '"accepted":"0"' \
       && [ "$(slot_toks "$QLK_OUT" 0)" = "$REF0" ] && [ "$(slot_toks "$QLK_OUT" 1)" = "$REF1" ]; then
        ok "2b: one_main + toy chain family STRATA_ONE_DRAFTER=mtp-q4,lookup 2 slots binds both & matches tokens"
    else
        bad "2b: one_main STRATA_ONE_DRAFTER=mtp-q4,lookup 2 slots failed (rc=$RC spy=$(printf '%s' "$QLK_OUT" | grep SPY_DRAFTERS) err=$(printf '%s' "$QLK_ERR" | tail -2))"
    fi

    # 2c (S2): invalid tokens rejected when alias exists & trailing comma rejected everywhere
    RC=0
    printf 'QUIT\n' | env -i STRATA_ONE_PROFILE="$O/tc/profile.txt" STRATA_ONE_PC="$O/tc/pc.txt" STRATA_ONE_PAIR="$O/tc/pair.txt" STRATA_ONE_ALIAS="$ALIAS" TOY_BIND=1 STRATA_ONE_DRAFTER="lookup,banana" \
        "$O/toy_chain" --model "$O/tc/m.bin" --model-facts "$O/tc/facts.txt" --max-slots 1 > /dev/null 2> "$O/tc/bad1.err" || RC=$?
    RC2=0
    printf 'QUIT\n' | env -i STRATA_ONE_PROFILE="$O/tc/profile.txt" STRATA_ONE_PC="$O/tc/pc.txt" STRATA_ONE_PAIR="$O/tc/pair.txt" TOY_BIND=1 STRATA_ONE_DRAFTER="lookup," \
        "$O/toy_chain" --model "$O/tc/m.bin" --model-facts "$O/tc/facts.txt" --max-slots 1 > /dev/null 2> "$O/tc/bad2.err" || RC2=$?
    if [ "$RC" = 2 ] && [ "$RC2" = 2 ]; then
        ok "2c: one_main rejects unknown drafter token with alias ($RC) and malformed comma list ($RC2)"
    else
        bad "2c: expected exit 2 on bad STRATA_ONE_DRAFTER (got rc=$RC rc2=$RC2)"
    fi

    # 2e and 2f (Q4-MTP-FIX, reviews/BOX-Q4ROWS-r0.md section 7): the Qwen4 pair file has no pair.mtp.alpha_k row (no number is made up; q4-calib-1 measures them later).
    #   2e (fault A): the chain keeps the whole chain: the cut rule of the core (in the chain, and in the serve loop) does not end it. 2 slots offer draft tokens, no FAULT line, same tokens as the plain run.
    #   2f (observation C): one_main.cpp gave the chain the kind as a pointer into a local std::string that ended at the end of its block. A FAULT line (a chain_head that fails) names the kind.
    # Both run on a build with the AddressSanitizer: a read of the string after its scope is a fault of the sanitizer.
    grep -v '^pair.mtp.alpha' "$O/tc/pair.txt" > "$O/tc/pair_noalpha.txt"
    if $CXX -fsanitize=address -fno-omit-frame-pointer -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$S/tests/one" "$S/src/one/one_main.cpp" "$O/toy_chain.cpp" -o "$O/toy_chain_asan"; then
        RC=0
        feed_two | env -i ASAN_OPTIONS=detect_leaks=0 STRATA_ONE_PROFILE="$O/tc/profile.txt" STRATA_ONE_PC="$O/tc/pc.txt" STRATA_ONE_PAIR="$O/tc/pair_noalpha.txt" STRATA_ONE_ALIAS="$ALIAS" TOY_BIND=1 TOY_CHAIN=1 STRATA_ONE_DRAFTER=mtp-q4 \
            "$O/toy_chain_asan" --model "$O/tc/m.bin" --model-facts "$O/tc/facts.txt" --max-slots 2 > "$O/tc/na.out" 2> "$O/tc/na.err" || RC=$?
        NA_OUT=$(cat "$O/tc/na.out"); NA_ERR=$(cat "$O/tc/na.err")
        NA_OFFERED=$(printf '%s\n' "$NA_OUT" | grep -c '^BDONE .* drafts=[1-9][0-9]*:' || true)
        if [ "$RC" = 0 ] && has "$NA_OUT" "SPY_DRAFTERS 1 " && has "$NA_ERR" '"kind":"mtp-q4"' && ! has "$NA_ERR" "FAULT" && ! has "$NA_ERR" "AddressSanitizer" && [ "$NA_OFFERED" = 2 ] \
           && [ "$(slot_toks "$NA_OUT" 0)" = "$REF0" ] && [ "$(slot_toks "$NA_OUT" 1)" = "$REF1" ]; then
            ok "2e: one_main + toy chain family, mtp-q4, a pair file with no pair.mtp.alpha_k row: 2 slots offer draft tokens (offered > 0), 0 FAULT lines, the tokens of the plain run"
        else
            bad "2e: no alpha row: rc=$RC spy=$(printf '%s' "$NA_OUT" | grep SPY_DRAFTERS) slots_that_offered=$NA_OFFERED faults=$(printf '%s' "$NA_ERR" | grep -c 'FAULT') asan=$(printf '%s' "$NA_ERR" | grep -c AddressSanitizer) err=$(printf '%s' "$NA_ERR" | grep -m2 'FAULT\|AddressSanitizer' | cut -c1-200)"
        fi
        RC=0
        feed_two | env -i ASAN_OPTIONS=detect_leaks=0 STRATA_ONE_PROFILE="$O/tc/profile.txt" STRATA_ONE_PC="$O/tc/pc.txt" STRATA_ONE_PAIR="$O/tc/pair_noalpha.txt" STRATA_ONE_ALIAS="$ALIAS" TOY_BIND=1 TOY_CHAIN=1 TOY_CHAIN_FAIL=1 STRATA_ONE_DRAFTER=mtp-q4 \
            "$O/toy_chain_asan" --model "$O/tc/m.bin" --model-facts "$O/tc/facts.txt" --max-slots 2 > "$O/tc/fl.out" 2> "$O/tc/fl.err" || RC=$?
        FL_OUT=$(cat "$O/tc/fl.out"); FL_ERR=$(cat "$O/tc/fl.err")
        if [ "$RC" = 0 ] && has "$FL_ERR" "[one-drafter] FAULT: mtp-q4 slots 0,1: chain_head failed at step 1" && has "$FL_ERR" "(batch of 2)" && ! has "$FL_ERR" "AddressSanitizer" \
           && [ "$(slot_toks "$FL_OUT" 0)" = "$REF0" ] && [ "$(slot_toks "$FL_OUT" 1)" = "$REF1" ]; then
            ok "2f: one_main + toy chain family: a FAULT line of the chain after the block of the kind ended names the kind (FAULT: mtp-q4 slots 0,1), no sanitizer fault, the tokens of the plain run"
        else
            bad "2f: the kind in a FAULT line: rc=$RC asan=$(printf '%s' "$FL_ERR" | grep -c AddressSanitizer) err=$(printf '%s' "$FL_ERR" | grep -m2 'FAULT\|AddressSanitizer' | cut -c1-200)"
        fi
    else
        bad "2e: build toy_chain_asan failed"
    fi

    # 2j (M1, rank 8): 2 slots, forest 2 (pair.txt), mtp-q4 only: the core Draft round gives both slots to the chain batch verb
    # (one chain_head call with n == 2), the tokens are those of the plain run. 2k (B1): 1 slot keeps the per-slot verb (n == 1 at most).
    RC=0
    feed_two | env -i STRATA_ONE_PROFILE="$O/tc/profile.txt" STRATA_ONE_PC="$O/tc/pc.txt" STRATA_ONE_PAIR="$O/tc/pair.txt" STRATA_ONE_ALIAS="$ALIAS" TOY_BIND=1 TOY_CHAIN=1 STRATA_ONE_DRAFTER=mtp-q4 \
        "$O/toy_chain" --model "$O/tc/m.bin" --model-facts "$O/tc/facts.txt" --max-slots 2 > "$O/tc/b2.out" 2> "$O/tc/b2.err" || RC=$?
    B2_OUT=$(cat "$O/tc/b2.out"); B2_ERR=$(cat "$O/tc/b2.err")
    if [ "$RC" = 0 ] && has "$B2_OUT" "SPY_DRAFTERS 1 " && has "$B2_OUT" "CHAIN_MAXN 2 " && ! has "$B2_ERR" "FAULT" \
       && [ "$(slot_toks "$B2_OUT" 0)" = "$REF0" ] && [ "$(slot_toks "$B2_OUT" 1)" = "$REF1" ]; then
        ok "2j: one_main + toy chain family, mtp-q4, 2 slots, forest 2: the chain batch verb runs (chain_head n == 2), 0 FAULT lines, the tokens of the plain run"
    else
        bad "2j: chain batch verb with 2 slots: rc=$RC maxn=$(printf '%s' "$B2_OUT" | grep CHAIN_MAXN) faults=$(printf '%s' "$B2_ERR" | grep -c FAULT)"
    fi
    RC=0
    { printf 'BGEN 0 6 slot_read=1 1,2,3,4,5,1,2,3\n'; sleep 0.2; printf 'QUIT\n'; } | env -i STRATA_ONE_PROFILE="$O/tc/profile.txt" STRATA_ONE_PC="$O/tc/pc.txt" STRATA_ONE_PAIR="$O/tc/pair.txt" STRATA_ONE_ALIAS="$ALIAS" TOY_BIND=1 TOY_CHAIN=1 STRATA_ONE_DRAFTER=mtp-q4 \
        "$O/toy_chain" --model "$O/tc/m.bin" --model-facts "$O/tc/facts.txt" --max-slots 2 > "$O/tc/b1.out" 2> "$O/tc/b1.err" || RC=$?
    B1_OUT=$(cat "$O/tc/b1.out"); B1_ERR=$(cat "$O/tc/b1.err")
    if [ "$RC" = 0 ] && has "$B1_OUT" "CHAIN_MAXN 1 " && ! has "$B1_OUT" "CHAIN_MAXN 1 calls=0" && ! has "$B1_ERR" "FAULT" && [ "$(slot_toks "$B1_OUT" 0)" = "$REF0" ]; then
        ok "2k: one_main + toy chain family, mtp-q4, 1 slot: chain_head n == 1 only, the tokens of the plain run (the verb that ran is proved by 2k2)"
    else
        bad "2k: 1-slot round: rc=$RC maxn=$(printf '%s' "$B1_OUT" | grep CHAIN_MAXN) faults=$(printf '%s' "$B1_ERR" | grep -c FAULT)"
    fi
    # 2k2 (B1 guard n < 2 in cb_propose_batch): the FAULT text shows which verb ran. The per-slot verb prints "slot 0:" with no "(batch of".
    # The batch verb prints "slots 0: ... (batch of 1)". A guard "n < 1" sends the 1-slot round to the batch verb and this case fails.
    RC=0
    { printf 'BGEN 0 6 slot_read=1 1,2,3,4,5,1,2,3\n'; sleep 0.2; printf 'QUIT\n'; } | env -i STRATA_ONE_PROFILE="$O/tc/profile.txt" STRATA_ONE_PC="$O/tc/pc.txt" STRATA_ONE_PAIR="$O/tc/pair.txt" STRATA_ONE_ALIAS="$ALIAS" TOY_BIND=1 TOY_CHAIN=1 TOY_CHAIN_FAIL=1 STRATA_ONE_DRAFTER=mtp-q4 \
        "$O/toy_chain" --model "$O/tc/m.bin" --model-facts "$O/tc/facts.txt" --max-slots 2 > "$O/tc/b1f.out" 2> "$O/tc/b1f.err" || RC=$?
    B1F_ERR=$(cat "$O/tc/b1f.err")
    if [ "$RC" = 0 ] && has "$B1F_ERR" "[one-drafter] FAULT: mtp-q4 slot 0: chain_head failed" && ! has "$B1F_ERR" "(batch of" && ! has "$B1F_ERR" "FAULT: mtp-q4 slots"; then
        ok "2k2: 1 slot, failing chain_head: the FAULT line has the per-slot form (slot 0:, no batch of), so the 1-slot round used the per-slot verb (B1 guard n < 2)"
    else
        bad "2k2: 1-slot FAULT form: rc=$RC err=$(printf '%s' "$B1F_ERR" | grep -m2 FAULT | cut -c1-200)"
    fi

    # 2g (U-CHAINKEEP, BOX-Q4MTP-r0.md section 5 Finding 1): mtp-q4 (depth 3, window 4) merged with lookup (max_draft 7, deeper tree)
    # where merged kept counts are 5, 6, and 8 (all > 4), plus depth 0 (window 1) merged with lookup (kept 6).
    mkdir -p "$O/tc2g"
    cat > "$O/tc2g/profile.txt" <<'EOF'
FORM|one-profile-1
FAMILY|dense|m.num_hidden_layers>0
SET|STRATA_ONE_DRAFT_NODES|4|m.drafter.layers>0,m.arch=toy,r.parallel<=4,r.ctx<=1024|window 4 (depth 3)
EOF
    cp "$O/tc/pc.txt" "$O/tc2g/pc.txt"
    cp "$O/tc/facts.txt" "$O/tc2g/facts.txt"
    sed -e 's/^pair.draft.win_cap .*/pair.draft.win_cap 16/' \
        -e 's/^pair.draft.max_draft .*/pair.draft.max_draft 7/' \
        -e 's/^pair.draft.head_tree .*/pair.draft.head_tree 16/' \
        -e 's/^pair.draft.head_fused .*/pair.draft.head_fused 16/' \
        "$O/tc/pair_noalpha.txt" > "$O/tc2g/pair.txt"
    ok_2g=1
    for tc2 in "5:BGEN 0 6 slot_read=1 1,2,3,4,5,6,7,8,1,2,3" \
               "6:BGEN 0 7 slot_read=1 1,2,3,4,5,6,7,8,9,1,2,3" \
               "8:BGEN 0 9 slot_read=1 1,2,3,4,5,6,7,8,9,10,11,1,2,3"; do
        k="${tc2%%:*}"; cmd="${tc2#*:}"
        RC=0
        { printf '%s\n' "$cmd"; sleep 0.1; printf 'QUIT\n'; } | env -i STRATA_ONE_PROFILE="$O/tc2g/profile.txt" STRATA_ONE_PC="$O/tc2g/pc.txt" STRATA_ONE_PAIR="$O/tc2g/pair.txt" STRATA_ONE_ALIAS="$ALIAS" TOY_BIND=1 \
            "$O/toy_chain" --model "$O/tc2g/m.bin" --model-facts "$O/tc2g/facts.txt" --max-slots 1 > "$O/tc2g/ref_${k}.out" 2> "$O/tc2g/ref_${k}.err" || RC=$?
        REF2G=$(slot_toks "$(cat "$O/tc2g/ref_${k}.out")" 0)
        RC2=0
        { printf '%s\n' "$cmd"; sleep 0.1; printf 'QUIT\n'; } | env -i STRATA_ONE_PROFILE="$O/tc2g/profile.txt" STRATA_ONE_PC="$O/tc2g/pc.txt" STRATA_ONE_PAIR="$O/tc2g/pair.txt" STRATA_ONE_ALIAS="$ALIAS" TOY_BIND=1 TOY_CHAIN=1 STRATA_ONE_DRAFTER=mtp-q4,lookup \
            "$O/toy_chain" --model "$O/tc2g/m.bin" --model-facts "$O/tc2g/facts.txt" --max-slots 1 > "$O/tc2g/mlk_${k}.out" 2> "$O/tc2g/mlk_${k}.err" || RC2=$?
        MLK_OUT=$(cat "$O/tc2g/mlk_${k}.out"); MLK_ERR=$(cat "$O/tc2g/mlk_${k}.err")
        MLK_ACC=$(printf '%s\n' "$MLK_OUT" | sed -n 's/.* drafts=\([0-9]*\):.*/\1/p' | tail -1)
        if [ "$RC" != 0 ] || [ "$RC2" != 0 ] || [ -z "$REF2G" ] || [ "$(slot_toks "$MLK_OUT" 0)" != "$REF2G" ] \
           || ! has "$MLK_ERR" '"kind":"mtp-q4"' || ! has "$MLK_ERR" '"port_lookup":"suffix"' \
           || has "$MLK_ERR" "FAULT" || [ "${MLK_ACC:-0}" -lt $((k - 1)) ]; then
            bad "2g(keep=$k): mtp-q4,lookup merged kept=$k (> 4) failed (rc=$RC/$RC2 acc=${MLK_ACC:-none} faults=$(printf '%s\n' "$MLK_ERR" | grep 'FAULT' | tr '\n' '|'))"
            ok_2g=0
        fi
    done
    [ "$ok_2g" = 1 ] && ok "2g: one_main + toy chain (depth 3, window 4) merged with lookup (kept 5, 6, 8): 0 FAULT lines, drafts accepted >= 4/5/7, tokens match plain"

    # 2h (U-CHAINKEEP): chain depth 0 (window 1) merged with lookup (kept 6) also succeeds with 0 FAULT lines
    RC=0
    { printf 'BGEN 0 7 slot_read=1 1,2,3,4,5,6,7,8,9,1,2,3\n'; sleep 0.1; printf 'QUIT\n'; } | \
        env -i STRATA_ONE_PROFILE="$O/tc2g/profile.txt" STRATA_ONE_PC="$O/tc2g/pc.txt" STRATA_ONE_PAIR="$O/tc2g/pair.txt" STRATA_ONE_ALIAS="$ALIAS" TOY_BIND=1 TOY_CHAIN=1 STRATA_ONE_DRAFT_NODES=1 STRATA_ONE_DRAFTER=mtp-q4,lookup \
        "$O/toy_chain" --model "$O/tc2g/m.bin" --model-facts "$O/tc2g/facts.txt" --max-slots 1 > "$O/tc2g/d0.out" 2> "$O/tc2g/d0.err" || RC=$?
    D0_OUT=$(cat "$O/tc2g/d0.out"); D0_ERR=$(cat "$O/tc2g/d0.err")
    D0_ACC=$(printf '%s\n' "$D0_OUT" | sed -n 's/.* drafts=\([0-9]*\):.*/\1/p' | tail -1)
    if [ "$RC" = 0 ] && ! has "$D0_ERR" "FAULT" && has "$D0_ERR" '"port_lookup":"suffix"' && [ "${D0_ACC:-0}" -ge 5 ]; then
        ok "2h: one_main + toy chain (depth 0, window 1) merged with lookup (kept 6): 0 FAULT lines, drafts accepted=$D0_ACC"
    else
        bad "2h: mtp-q4 depth 0 + lookup failed (rc=$RC acc=${D0_ACC:-none} faults=$(printf '%s\n' "$D0_ERR" | grep 'FAULT' | tr '\n' '|'))"
    fi
else
    bad "2: build toy_chain failed"
fi

# 2d (S4): Draft::slice_taps leaves nullptr tap pointers as nullptr without UB
cat > "$O/chk_s4.cpp" <<'CPP'
#include <cstdio>
#include "core/one_serve_draft.hpp"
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
}
int main() {
    strata::one::serve::StepConfig sc{}; sc.vocab = 16;
    strata_family fam{};
    strata::one::serve::Step st(&fam, stdout, stderr, sc);
    strata::one::serve::Draft dr(st, &fam, stdout, stderr);
    dr.cfg.tap_elem_bytes = 2;
    const void* ptrs[1] = {nullptr};
    const void* buf[1] = {reinterpret_cast<const void*>(1)};
    strata_dr_taps all{}; all.n_taps = 1; all.tap_width = 8; all.ptrs = ptrs;
    strata_dr_taps out{};
    if (!dr.slice_taps(all, 1, buf, out)) return 1;
    return (buf[0] == nullptr && out.ptrs[0] == nullptr) ? 0 : 1;
}
CPP
if $CXX -fno-access-control -fsanitize=undefined -I "$S/src/one" -I "$S/src" -I "$S/include" "$O/chk_s4.cpp" -o "$O/chk_s4" && "$O/chk_s4"; then
    ok "2d: Draft::slice_taps handles nullptr tap pointer without UB"
else
    bad "2d: Draft::slice_taps nullptr guard failed"
fi

# ---- 3. ds4_one_seam.hpp on 2 slots with STRATA_ONE_DRAFTER=lookup (draft_block == 0) ----
cat > "$O/ds_tu.cpp" <<'CPP'
#define DS4_ONE_SEAM_SYMBOLS 1
#include "ds4_one_seam.hpp"
#include "strata/core/vmm.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

static const int kV = 32;
static int next_of(const std::vector<int>& t) { return t.empty() ? 1 : (t.back() + 1) % (kV - 1); }

struct FConv { std::vector<int> toks; long long ck = -1; std::vector<int> ckt; };
struct FWin { int seq = 0, r0 = 0, n = 0; long long p0 = 0; bool open = false; };
struct FakeDs {
    int seqs = 2, bound = 0, block = 0, n_logits = 0, fed_n = 0, specs = 0, fused = 0;
    std::vector<FConv> c = std::vector<FConv>(4);
    std::vector<std::vector<int>> rows;
    std::vector<FWin> win;
    std::vector<int> mrows;
};
static std::map<const strata::ds4::Model*, FakeDs>& gf() { static std::map<const strata::ds4::Model*, FakeDs> m; return m; }
static FakeDs& F(const strata::ds4::Model* m) { return gf()[m]; }
struct strata::ds4::Model::Impl {};
namespace strata::ds4 {
Model::Model() : p_(new Impl) { gf()[this] = FakeDs(); }
Model::~Model() = default;
bool Model::load(const Options& o, std::string&) { F(this).seqs = o.seqs; return true; }
void Model::unload() {}   // HS-4: the family unloads at its close
int64_t Model::max_context() const { return 256; }
int Model::vocab() const { return kV; }
int Model::seq_count() const { return F(this).seqs; }
void Model::seq_bind(int s) { if (F(this).seqs > 1 && s >= 0 && s < F(this).seqs) F(this).bound = s; }
int64_t Model::seq_pos(int s) const { return (int64_t)F(this).c[(size_t)(F(this).seqs > 1 ? s : F(this).bound)].toks.size(); }
void Model::reset() { F(this).c[(size_t)F(this).bound] = FConv(); }
void Model::checkpoint(int) { auto& q = F(this).c[(size_t)F(this).bound]; q.ck = (long long)q.toks.size(); q.ckt = q.toks; }
void Model::mark(bool) { checkpoint(0); }
void Model::pin() {}
int64_t Model::restorable(int64_t l) const { auto& q = F(this).c[(size_t)F(this).bound]; return (q.ck >= 0 && q.ck <= l && q.ck <= (long long)q.toks.size()) ? q.ck : -1; }
bool Model::restore(int64_t l) { if (restorable(l) < 0) return false; auto& q = F(this).c[(size_t)F(this).bound]; q.toks = q.ckt; return true; }
size_t Model::check_bytes() const { return 1234; }
std::vector<KvSource> Model::kv_sources() const { return {KvSource{2, 8, 0}}; }
bool Model::step(int tok, bool want, std::string&) { auto& f = F(this); f.c[(size_t)f.bound].toks.push_back(tok); f.rows.clear(); f.n_logits = want ? 1 : 0; if (want) f.rows.push_back(f.c[(size_t)f.bound].toks); return true; }
bool Model::feed(const int* toks, int n, int want, std::string&, int) {
    auto& f = F(this); f.rows.clear(); auto& q = f.c[(size_t)f.bound];
    for (int i = 0; i < n; ++i) { q.toks.push_back(toks[i]); if (i >= n - want) f.rows.push_back(q.toks); }
    f.n_logits = want; f.fed_n = n; return true;
}
int Model::fed() const { return F(this).fed_n; }
bool Model::cancelled() const { return false; }
bool Model::logits(std::vector<float>& out) {
    auto& f = F(this); int n = f.n_logits > 0 ? f.n_logits : 1; out.assign((size_t)n * kV, 0.0f);
    for (int i = 0; i < f.n_logits; ++i) out[(size_t)i * kV + (size_t)next_of(f.rows[(size_t)i])] = 30.0f;
    return true;
}
static bool run_r(FakeDs& f, const int* seqs, const int* const* toks, const int* lens, int n, bool spec, std::string&) {
    f.rows.clear(); f.mrows.clear(); f.win.clear(); int T = 0;
    for (int i = 0; i < n; ++i) {
        auto& q = f.c[(size_t)seqs[i]];
        f.win.push_back(FWin{seqs[i], (int)f.rows.size(), lens[i], (long long)q.toks.size(), spec});
        for (int j = 0; j < lens[i]; ++j) { q.toks.push_back(toks[i][j]); f.rows.push_back(q.toks); f.mrows.push_back(seqs[i]); }
        T += lens[i];
    }
    f.n_logits = T; return true;
}
bool Model::step_multi(const int* s, const int* t, int n, std::string& e) {
    std::vector<const int*> tp((size_t)n); std::vector<int> l((size_t)n, 1);
    for (int i = 0; i < n; ++i) tp[(size_t)i] = t + i;
    return run_r(F(this), s, tp.data(), l.data(), n, false, e);
}
bool Model::step_multi_spec(const int* s, const int* const* t, const int* l, int n, std::string& e) { ++F(this).specs; return run_r(F(this), s, t, l, n, true, e); }
void Model::set_penalties(int, float, float, float) {}
int Model::sample_multi(int row, float, float, int, float, uint64_t, uint64_t) { return next_of(F(this).rows[(size_t)row]); }
bool Model::verify_multi(int i, const std::vector<int>& dr, float, float, int, float, uint64_t, uint64_t, int& acc, int& nx, std::string&) {
    auto& f = F(this); FWin& r = f.win[(size_t)i]; int n = r.n - 1, m = 0;
    while (m < n && next_of(f.rows[(size_t)(r.r0 + m)]) == dr[(size_t)m]) ++m;
    nx = next_of(f.rows[(size_t)(r.r0 + m)]);
    f.c[(size_t)r.seq].toks.resize((size_t)(r.p0 + m + 1));
    acc = m; return true;
}
int Model::verify_max() const { return 16; }
int Model::draft_block() const { return F(this).block; }
bool Model::draft(int tok, std::vector<int>& d, std::vector<float>& c, std::string&, float, float, int, float, uint64_t, uint64_t) {
    const int k = std::min(3, F(this).block);
    if (k <= 0) return false;
    d.clear(); c.clear();
    int x = tok;
    for (int j = 0; j < k; ++j) { x = (x + 1) % (kV - 1); d.push_back(x); c.push_back(0.9f); }
    return true;
}
bool Model::can_draft_multi(const int*, int n) const { return F(this).block > 0 && n >= 2; }
bool Model::draft_multi(const int*, const int* ys, int n, std::vector<std::vector<int>>& d, std::vector<std::vector<float>>& c, std::string&) {
    const int k = std::min(3, F(this).block);
    d.resize((size_t)n); c.resize((size_t)n);
    for (int i = 0; i < n; ++i) {
        d[(size_t)i].clear(); c[(size_t)i].clear();
        int x = ys[i];
        for (int j = 0; j < k; ++j) { x = (x + 1) % (kV - 1); d[(size_t)i].push_back(x); c[(size_t)i].push_back(0.9f); }
    }
    return true;
}
void Model::begin_request() {}
void Model::settle_idle(const std::atomic<bool>&) {}
std::vector<std::string> Model::info_lines() const { return {}; }
void Model::save_profile() const {}
int Model::marks_cap() const { return 4; }
bool Model::marks_inside(int, const std::vector<int64_t>&) const { return false; }
bool Model::feed_marks(const int*, int, int, int, const std::vector<std::pair<int64_t, bool>>&, std::string&) { return false; }
bool Model::router_nonfinite() { return false; }
}  // namespace strata::ds4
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

int strata_one_main(int argc, char** argv);
static int (*g_ds4_base_bind)(strata_family*, void*, void*, char*, size_t) = nullptr;
static int ds4_spy_bind(strata_family* f, void* k, void* d, char* w, size_t nw) {
    const int rc = g_ds4_base_bind(f, k, d, w, nw);
    std::printf("DS4_SPY_DRAFTERS %d\n", static_cast<strata::one::serve::Draft*>(d)->n_drafters());
    std::fflush(stdout);
    return rc;
}

int main(int argc, char** argv) {
    strata::ds4::Model m;
    const char* fseqs = std::getenv("FAKE_SEQS");
    const char* fblk = std::getenv("FAKE_BLOCK");
    const int nseq = fseqs != nullptr ? std::atoi(fseqs) : 2;
    F(&m).block = fblk != nullptr ? std::atoi(fblk) : 0;
    strata::ds4::Options o; o.seqs = nseq; o.max_context = 256; o.dspark = F(&m).block > 0;
    std::string e; m.load(o, e);
    ds4_one_seam::Start st;
    st.model = &m; st.pack = "x.gguf"; st.max_slots = nseq; st.max_ctx = 256; st.eos = {31}; st.eos_given = true;   // HS-4: --eos was given (the facts file of this test has no stop row)
    st.keep = [](const float*, int n) { return n; };
    st.facts_base = argv[1];
    st.dev_free = [](int64_t* b, std::string*) { *b = 16LL << 30; return true; };
    st.round = [&m](int slot, int32_t anchor_tok, int, std::vector<int>& out, int& offered, std::string& err) {
        ++F(&m).fused;
        m.seq_bind(slot);
        if (!m.step(anchor_tok, true, err)) return false;
        std::vector<float> lg;
        if (!m.logits(lg)) return false;
        int best = 0;
        for (int v = 1; v < kV; ++v) if (lg[(size_t)v] > lg[(size_t)best]) best = v;
        out.assign(1, best);
        offered = 0;
        return true;
    };
    ds4_one_seam::Seam seam(st);
    g_ds4_base_bind = seam.family()->serve_bind;
    seam.family()->serve_bind = ds4_spy_bind;
    std::vector<std::string> ex;
    for (int i = 2; i < argc; ++i) ex.push_back(argv[i]);
    const int rc = seam.run_main(ex, &e);
    std::printf("DS4_SPECS %d DS4_FUSED %d\n", F(&m).specs, F(&m).fused);
    return rc;
}
CPP
if $CXX -DSTRATA_ONE_NO_MAIN -I "$S/src/dsv41" -I "$S/src/one" -I "$S/src" -I "$S/include" "$O/one_main.o" "$O/ds_tu.cpp" -o "$O/ds_bind"; then
    mkdir -p "$O/ds"
    printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$O/ds/profile.txt"
    printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$O/ds/pc.txt"
    cat > "$O/ds/pair.txt" <<'EOF'
reserve.base_mib 88
reserve.slot_mib 160
reserve.graph_cap_slots 2
reserve.ctx_base_tok 32768
reserve.ctx_step_mib 0
reserve.swap_guard_mib 16
pair.serve.top_k_cap 128
pair.serve.finite_stride 67
pair.serve.loop_min_len 96
pair.serve.loop_max_period 32
pair.serve.loop_short_period 4
pair.serve.loop_short_reps 24
pair.serve.loop_long_reps 10
pair.serve.top_k_default 64
pair.serve.last_n_default 64
pair.serve.seed 42
pair.serve.read_chunk 256
pair.sched.keep 8
pair.draft.max_draft 15
pair.draft.head_tree 16
pair.draft.head_fused 16
pair.draft.forest 2
EOF
    cat > "$O/ds/facts.txt" <<'EOF'
arch deepseek2
num_hidden_layers 4
hidden_size 8
vocab 32
head_dim 512
index_head_dim 128
reserve.m_forest_cap 8
reserve.t1_stage_mib 33
reserve.kv_move_visit_kb 3.0
reserve.drafter_slot_mib 0
reserve.drafter_kv_step_mib 0
EOF
    feed_ds() { printf 'BGEN 0 18 slot_read=1 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,1,2,3\nBGEN 1 18 slot_read=1 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,2,3,4\n'; sleep 0.2; printf 'QUIT\n'; }
    RC=0
    feed_ds | env -i STRATA_ONE_PROFILE="$O/ds/profile.txt" STRATA_ONE_PC="$O/ds/pc.txt" STRATA_ONE_PAIR="$O/ds/pair.txt" \
        "$O/ds_bind" "$O/ds/facts.txt" > "$O/ds/ref.out" 2> "$O/ds/ref.err" || RC=$?
    DS_REF=$(cat "$O/ds/ref.out")
    R0=$(slot_toks "$DS_REF" 0); R1=$(slot_toks "$DS_REF" 1)
    [ "$RC" = 0 ] && [ -n "$R0" ] && [ -n "$R1" ] || bad "3: ds4 ref failed rc=$RC err=$(cat "$O/ds/ref.err")"

    # 3a (P3a): 2 slots, draft_block == 0, STRATA_ONE_DRAFTER=lookup with pair.sched.keep 8 falls back safely to plain (no step crash)
    RC=0
    feed_ds | env -i STRATA_ONE_PROFILE="$O/ds/profile.txt" STRATA_ONE_PC="$O/ds/pc.txt" STRATA_ONE_PAIR="$O/ds/pair.txt" STRATA_ONE_ALIAS="$ALIAS" STRATA_ONE_DRAFTER=lookup \
        "$O/ds_bind" "$O/ds/facts.txt" > "$O/ds/p3a.out" 2> "$O/ds/p3a.err" || RC=$?
    P3A_OUT=$(cat "$O/ds/p3a.out"); P3A_ERR=$(cat "$O/ds/p3a.err")
    if [ "$RC" = 0 ] && has "$P3A_OUT" "DS4_SPY_DRAFTERS 1" && has "$P3A_ERR" '"port_lookup":"suffix"' \
       && [ "$(slot_toks "$P3A_OUT" 0)" = "$R0" ] && [ "$(slot_toks "$P3A_OUT" 1)" = "$R1" ]; then
        ok "3a: ds4_one_seam (draft_block==0, 2 slots, keep=8) lookup does not crash and matches tokens"
    else
        bad "3a: ds4_one_seam P3a failed (rc=$RC err=$(printf '%s' "$P3A_ERR" | tail -3))"
    fi

    # 3b (P3b + real concurrent 2-slot lookup): draft_block == 5, max_draft == 15, verify_max == 16 -> clamps per-slot depth, runs real forest_rounds > 0 && accepted > 0
    RC=0
    feed_ds | env -i STRATA_ONE_PROFILE="$O/ds/profile.txt" STRATA_ONE_PC="$O/ds/pc.txt" STRATA_ONE_PAIR="$O/ds/pair.txt" STRATA_ONE_ALIAS="$ALIAS" FAKE_BLOCK=5 STRATA_ONE_DRAFTER=lookup \
        "$O/ds_bind" "$O/ds/facts.txt" > "$O/ds/lk.out" 2> "$O/ds/lk.err" || RC=$?
    DL_OUT=$(cat "$O/ds/lk.out"); DL_ERR=$(cat "$O/ds/lk.err")
    if [ "$RC" = 0 ] && has "$DL_OUT" "DS4_SPY_DRAFTERS 1" && has "$DL_ERR" '"port_lookup":"suffix"' \
       && ! has "$DL_ERR" '"forest_rounds":"0"' && ! has "$DL_ERR" '"accepted":"0"' \
       && ! has "$DL_OUT" "DS4_SPECS 0" && [ "$(slot_toks "$DL_OUT" 0)" = "$R0" ] && [ "$(slot_toks "$DL_OUT" 1)" = "$R1" ]; then
        ok "3b: ds4_one_seam (draft_block=5, max_draft=15) 2-slot lookup runs forest_rounds > 0, accepted > 0 & clamps to verify_max"
    else
        bad "3b: ds4_one_seam 2-slot lookup failed (rc=$RC out=$(printf '%s' "$DL_OUT" | grep DS4_) err=$(printf '%s' "$DL_ERR" | tail -3))"
    fi

    # 3c (P3c + S2): 1 slot, draft_block == 0, non-greedy/penalties with lookup declines Draft::round without seq_count < 2 fault and opens 0 duplicate ports
    RC=0
    printf 'BGEN 0 6 slot_read=1 penalty_repeat=1.05 1,2,3,4,5,1,2,3\nQUIT\n' | \
        env -i STRATA_ONE_PROFILE="$O/ds/profile.txt" STRATA_ONE_PC="$O/ds/pc.txt" STRATA_ONE_PAIR="$O/ds/pair.txt" STRATA_ONE_ALIAS="$ALIAS" FAKE_SEQS=1 STRATA_ONE_DRAFTER=lookup \
        "$O/ds_bind" "$O/ds/facts.txt" --max-slots 1 > "$O/ds/p3c.out" 2> "$O/ds/p3c.err" || RC=$?
    if [ "$RC" = 0 ] && has "$(cat "$O/ds/p3c.out")" "DS4_SPY_DRAFTERS 0"; then
        ok "3c: ds4_one_seam (1 slot, penalties) STRATA_ONE_DRAFTER=lookup completes without seq_count < 2 fault and opens 0 duplicate ports"
    else
        bad "3c: ds4_one_seam P3c/S2 failed (rc=$RC out=$(cat "$O/ds/p3c.out" | grep DS4_SPY) err=$(cat "$O/ds/p3c.err" | tail -3))"
    fi

    # 3d (F2): dspark,lookup & lookup,dspark bind both drafters, and single-active-slot greedy lookup,dspark runs lookup via Draft::round (no fused_step hijack)
    RC=0
    feed_ds | env -i STRATA_ONE_PROFILE="$O/ds/profile.txt" STRATA_ONE_PC="$O/ds/pc.txt" STRATA_ONE_PAIR="$O/ds/pair.txt" STRATA_ONE_ALIAS="$ALIAS" FAKE_BLOCK=5 STRATA_ONE_DRAFTER=dspark,lookup \
        "$O/ds_bind" "$O/ds/facts.txt" > "$O/ds/dsl.out" 2> "$O/ds/dsl.err" || RC=$?
    RC2=0
    feed_ds | env -i STRATA_ONE_PROFILE="$O/ds/profile.txt" STRATA_ONE_PC="$O/ds/pc.txt" STRATA_ONE_PAIR="$O/ds/pair.txt" STRATA_ONE_ALIAS="$ALIAS" FAKE_BLOCK=5 STRATA_ONE_DRAFTER=lookup,dspark \
        "$O/ds_bind" "$O/ds/facts.txt" > "$O/ds/lds.out" 2> "$O/ds/lds.err" || RC2=$?
    RC3=0
    printf 'BGEN 0 10 slot_read=1 1,2,3,4,5,6,7,8,9,10,1,2,3\nQUIT\n' | \
        env -i STRATA_ONE_PROFILE="$O/ds/profile.txt" STRATA_ONE_PC="$O/ds/pc.txt" STRATA_ONE_PAIR="$O/ds/pair.txt" STRATA_ONE_ALIAS="$ALIAS" FAKE_BLOCK=5 STRATA_ONE_DRAFTER=lookup,dspark \
        "$O/ds_bind" "$O/ds/facts.txt" > "$O/ds/f2.out" 2> "$O/ds/f2.err" || RC3=$?
    F2_OUT=$(cat "$O/ds/f2.out"); F2_ERR=$(cat "$O/ds/f2.err")
    if [ "$RC" = 0 ] && [ "$RC2" = 0 ] && [ "$RC3" = 0 ] \
       && has "$(cat "$O/ds/dsl.out")" "DS4_SPY_DRAFTERS 2" && has "$(cat "$O/ds/lds.out")" "DS4_SPY_DRAFTERS 2" \
       && [ "$(slot_toks "$(cat "$O/ds/dsl.out")" 0)" = "$R0" ] && [ "$(slot_toks "$(cat "$O/ds/lds.out")" 0)" = "$R0" ] \
       && has "$F2_OUT" "DS4_FUSED 0" && ! has "$F2_OUT" "DS4_SPECS 0 " \
       && has "$F2_ERR" '"fused_rounds":"0"' && ! has "$F2_ERR" '"accepted":"0"'; then
        ok "3d: ds4_one_seam binds both (n_drafters=2) and 1-active-slot lookup,dspark skips fused_step hijack"
    else
        bad "3d: ds4_one_seam F2 failed (rc=$RC/$RC2/$RC3 f2_out=$(printf '%s' "$F2_OUT" | grep DS4_) f2_err=$(printf '%s' "$F2_ERR" | grep STATE | tail -1))"
    fi
else
    bad "3: build ds_bind failed"
fi

# ---- 4. ink_one_seam.h (-DINK_ONE_LOOP -DINK_ONE_DSPARK) on 2 slots: lookup, dspark, dspark,lookup ----
cat > "$O/ink_tu.cpp" <<'CPP'
#define INK_ONE_SEAM_SYMBOLS 1
#include "ink_one_seam.h"
#include "strata/core/vmm.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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
void strata::artifact::StrataFileReader::close() {}

static const int kV = 200058;
struct InkStub : ink2::InkBackend {
    int n_dspark = 0;
    int n_fused = 0;
    int n_fforest = 0;
    int zero_toks = 0;
    int cap_true = 0;
    int ds_nonzero = 0;
    bool ds_ready = true;
    bool ds1 = false;
    bool ds_wrong = false;
    bool use_fused = false;
    bool msf_on = false;
    bool tap_gate = false;
    bool tap_ok[4] = {};
    bool probe = std::getenv("FAKE_PROBE") != nullptr;
    bool ring_on = std::getenv("FAKE_RING") != nullptr;
    int ring[4] = {};
    bool completed = false;
    const char* backend_name() const noexcept override { return "stub"; }
    std::string device_info() const override { return "stub"; }
    ink2::BackendStats stats() const override { return ink2::BackendStats{}; }
    bool init(const ink2::InkModelFile&, const ink2::BackendOpts&, std::string&) override { return true; }
    bool alloc_slot(int, int, ink2::KvDtype, std::string&) override { return true; }
    void free_slot(int) override {}
    void reset_slot(int s) override {
        ring[s] = 0;
        if (probe) std::puts("RESET");
        if (completed && std::getenv("FAKE_DIE_DRAIN")) ds_ready = false;
    }
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}
    size_t kv_bytes_per_position() const override { return 1024; }
    bool vram_free_mib(double* f, double* t) const override { *f = 12000.0; *t = 16000.0; return true; }
    void h1_set(bool) override {}
    bool h1_get(int, int32_t*, bool*) const override { return false; }
    void unload_model() override {}
    bool msf_active() const override { return msf_on; }
    bool df2_ready() const override { return ring_on && ds_ready; }
    void df2_read_end(int, int) override { if (probe) std::puts("READEND"); }
    bool df2_slot_ready(int s, int pos) override {
        if (probe) std::puts("RING");
        return !ring_on || (pos > 0 && ring[s] == pos);
    }
    int msf_forest_step_greedy(const InkForestReq* reqs, int n_reqs, InkForestOut* out, std::string&) override {
        if (!msf_on) return 0;
        if (std::getenv("FAKE_DECLINE")) { std::puts("DECLINE"); return 0; }
        if (probe) std::puts("FOREST");
        ++n_fforest;
        for (int i = 0; i < n_reqs; ++i) {
            out[i].slot = reqs[i].slot;
            out[i].n_emit = reqs[i].max_emit >= 2 ? 2 : 1;
            out[i].drafted = out[i].n_emit - 1;
            out[i].emitted[0] = nxt(reqs[i].anchor_tok);
            if (out[i].n_emit > 1) out[i].emitted[1] = nxt(out[i].emitted[0]);
            if (ring_on) ring[reqs[i].slot] += out[i].n_emit;
        }
        return n_reqs;
    }
    bool selfcheck(std::string&) override { return true; }
    bool dspark_ready() const override { return ds_ready; }
    static int nxt(int x) { return 20 + (((x - 19) % 25 + 25) % 25); }
    int dspark_spec_step_greedy(int, int32_t anchor_tok, int, int, int32_t* out_emitted, int* out_drafted, std::string&) override {
        if (!use_fused) return 0;
        if (probe) std::puts("FUSED");
        ++n_fused;
        out_emitted[0] = nxt(anchor_tok);
        out_emitted[1] = nxt(out_emitted[0]);
        *out_drafted = 1;
        return 2;
    }
    int dspark_draft(int slot, int32_t anchor_tok, int, int max_draft, int32_t* out_ids, std::string&) override {
        ++n_dspark;
        if (probe) std::puts("CLASSIC");
        if (tap_gate && (slot < 0 || slot >= 4 || !tap_ok[slot])) return 0;
        ++ds_nonzero;
        const int n = ds1 ? 1 : (max_draft > 3 ? 3 : max_draft);
        int t = anchor_tok;
        for (int i = 0; i < n; ++i) { t = nxt(t); out_ids[i] = ds_wrong ? (t + 1) : t; }
        return n;
    }
    bool forward_batch(const ink2::StepBatch& b, float* lg, ink2::TapCapture*, std::string&) override {
        if (b.capture_taps) {
            if (probe) std::puts("TAPS");
            for (int i = 0; i < b.n_tokens; ++i) ring[b.slot_ids[i]] = b.pos[i] + 1;
            ++cap_true;
            for (int s : b.slot_ids) if (s >= 0 && s < 4) tap_ok[s] = true;
        }
        const int n = b.count_logits();
        std::memset(lg, 0, (size_t)n * kV * sizeof(float));
        int k = 0;
        for (int i = 0; i < b.n_tokens; ++i) {
            if (b.token_ids[static_cast<size_t>(i)] == 0) ++zero_toks;
            if (!b.want_logits[static_cast<size_t>(i)]) continue;
            lg[(size_t)k * kV + (size_t)nxt(b.token_ids[static_cast<size_t>(i)])] = 30.0f;
            ++k;
        }
        return true;
    }
};

static int (*g_ink_base_bind)(strata_family*, void*, void*, char*, size_t) = nullptr;
static InkStub* g_be = nullptr;
static int ink_spy_bind(strata_family* f, void* k, void* d, char* w, size_t nw) {
    const int rc = g_ink_base_bind(f, k, d, w, nw);
    std::printf("INK_SPY_DRAFTERS %d\n", static_cast<strata::one::serve::Draft*>(d)->n_drafters());
    std::fflush(stdout);
    return rc;
}

static decltype(strata_family::step) real_step;
static decltype(strata_family::work) real_work;

int main(int argc, char** argv) {
    ink2::InkModelFile mf;
    mf.m.c.vocab_unpadded = kV; mf.m.c.vocab_padded = 201024; mf.m.c.eos_token_id = 11; mf.m.c.eot_token_id = 12;
    mf.m.c.hidden = 2304; mf.m.dspark.present = true;
    InkStub be; g_be = &be;
    be.ds1 = std::getenv("FAKE_DS1") != nullptr;
    be.ds_wrong = std::getenv("FAKE_DS_WRONG") != nullptr;
    be.use_fused = std::getenv("FAKE_FUSED") != nullptr;
    be.msf_on = std::getenv("FAKE_MSF") != nullptr;
    be.tap_gate = std::getenv("FAKE_TAP_GATE") != nullptr;
    const char* fp = std::getenv("FAKE_P");
    ink_one_seam::Seam sm;
    ink_one_seam::Start s;
    s.be = &be; s.mf = &mf; s.opts.parallel = fp != nullptr ? std::atoi(fp) : 2; s.opts.max_ctx = 256; s.model_facts_base = argv[2];
    s.draft_on = true;
    if (be.probe) {
        mf.m.dspark.present = !be.ring_on;
        s.model_open = [&](const std::string& path, std::string&) { mf.path = path; return true; };
        s.model_close = [&]() { mf.path.clear(); };
        s.model_probe = [&](const std::string& path, ink2::InkModelFile& tmp, std::string&) {
            tmp.path = path; tmp.m.c = mf.m.c; return true;
        };
    }
    std::string why;
    if (sm.start(s, &why) != 0) { std::fprintf(stderr, "seam start failed: %s\n", why.c_str()); return 2; }
    g_ink_base_bind = sm.family()->serve_bind;
    sm.family()->serve_bind = ink_spy_bind;
    if (be.probe) {
        real_step = sm.family()->step;
        sm.family()->step = [](strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
            unsigned slots = 0;
            for (int i = 0; i < b->n; ++i)
                if (b->rows[i].verify) slots |= 1u << b->rows[i].slot;
            if (slots) std::printf("VERIFY %d\n", __builtin_popcount(slots));
            return real_step(f, b, out);
        };
        real_work = sm.family()->work;
        sm.family()->work = [](strata_family* f, int slot, int on, int depth) {
            if (real_work) real_work(f, slot, on, depth);
            if (!on) {
                g_be->completed = true;
                if (std::getenv("FAKE_DIE")) g_be->ds_ready = false;
            }
        };
    }
    std::vector<std::string> extra;
    for (int i = 3; i < argc; ++i) extra.push_back(argv[i]);
    const int rc = sm.run_main(std::vector<std::string>(1, "x.gguf"), extra);
    std::printf("INK_ND_CALLS %d INK_FUSED %d INK_FFOREST %d INK_ZERO %d INK_CAP %d INK_DSNZ %d\n", be.n_dspark, be.n_fused, be.n_fforest, be.zero_toks, be.cap_true, be.ds_nonzero);
    return rc;
}
CPP
if $CXX -DSTRATA_ONE_NO_MAIN -I "$S/src/inkling2" -I "$S/src" -I "$S/include" -I "$S/tests/one/stub" "$O/one_main.o" "$O/ink_tu.cpp" -o "$O/ink_bind"; then
    mkdir -p "$O/ink"
    printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$O/ink/profile.txt"
    printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$O/ink/pc.txt"
    cat > "$O/ink/pair.txt" <<'EOF'
reserve.base_mib 88
reserve.slot_mib 160
reserve.graph_cap_slots 2
reserve.ctx_base_tok 32768
reserve.ctx_step_mib 0
reserve.swap_guard_mib 16
pair.serve.top_k_cap 128
pair.serve.finite_stride 67
pair.serve.loop_min_len 96
pair.serve.loop_max_period 32
pair.serve.loop_short_period 4
pair.serve.loop_short_reps 24
pair.serve.loop_long_reps 10
pair.serve.top_k_default 64
pair.serve.last_n_default 64
pair.serve.card_tok 0
pair.serve.seed 42
pair.serve.read_chunk 256
pair.keep.pfx_step 0
pair.keep.pfx_rungs 0
pair.keep.pfx_tail 0
pair.sched.ser 1
pair.sched.ser_slice 0
pair.draft.max_draft 7
pair.draft.head_tree 12
pair.draft.head_fused 12
pair.draft.forest 0
pair.draft.len_a 4.2
pair.draft.len_r 0.9375
EOF
    cp "$S/data/one/gen/ink.model-facts.txt" "$O/ink/facts.txt"
    feed_ink() { printf 'BGEN 0 6 slot_read=1 20,21,22,23,24,20,21,22\nBGEN 1 6 slot_read=1 21,22,23,24,25,21,22,23\n'; sleep 0.2; printf 'QUIT\n'; }

    # Reference without drafter (fused_step disabled via --max-slots 2 + unset)
    RC=0
    feed_ink | env -i STRATA_ONE_PROFILE="$O/ink/profile.txt" STRATA_ONE_PC="$O/ink/pc.txt" STRATA_ONE_PAIR="$O/ink/pair.txt" \
        "$O/ink_bind" "$O/ink" "$O/ink/facts.txt" > "$O/ink/ref.out" 2> "$O/ink/ref.err" || RC=$?
    IR_OUT=$(cat "$O/ink/ref.out")
    IR0=$(slot_toks "$IR_OUT" 0); IR1=$(slot_toks "$IR_OUT" 1)
    [ "$RC" = 0 ] && [ -n "$IR0" ] && [ -n "$IR1" ] || bad "4: ink ref failed rc=$RC err=$(cat "$O/ink/ref.err")"

    # 4a: STRATA_ONE_DRAFTER=lookup 2 slots on ink_one_seam with real one-alias.txt (INK_DPSSER=1 -> 1 active slot per step, 2 concurrent slots)
    RC=0
    feed_ink | env -i STRATA_ONE_PROFILE="$O/ink/profile.txt" STRATA_ONE_PC="$O/ink/pc.txt" STRATA_ONE_PAIR="$O/ink/pair.txt" STRATA_ONE_ALIAS="$ALIAS" INK_DPSSER=1 STRATA_ONE_DRAFTER=lookup \
        "$O/ink_bind" "$O/ink" "$O/ink/facts.txt" > "$O/ink/lk.out" 2> "$O/ink/lk.err" || RC=$?
    ILK_OUT=$(cat "$O/ink/lk.out"); ILK_ERR=$(cat "$O/ink/lk.err")
    if [ "$RC" = 0 ] && has "$ILK_OUT" "INK_SPY_DRAFTERS 1" && has "$ILK_ERR" '"port_lookup":"suffix"' && ! has "$ILK_ERR" '"accepted":"0"' \
       && has "$ILK_OUT" "INK_ND_CALLS 0 " && [ "$(slot_toks "$ILK_OUT" 0)" = "$IR0" ] && [ "$(slot_toks "$ILK_OUT" 1)" = "$IR1" ]; then
        ok "4a: ink_one_seam STRATA_ONE_DRAFTER=lookup 2 slots binds lookup (n_drafters=1), drafts & matches tokens"
    else
        bad "4a: ink_one_seam STRATA_ONE_DRAFTER=lookup 2 slots failed (rc=$RC spy=$(printf '%s' "$ILK_OUT" | grep INK_SPY) err=$(printf '%s' "$ILK_ERR" | tr '\n' '|'))"
    fi

    # 4b: STRATA_ONE_DRAFTER=dspark 2 slots on ink_one_seam with real one-alias.txt
    RC=0
    feed_ink | env -i STRATA_ONE_PROFILE="$O/ink/profile.txt" STRATA_ONE_PC="$O/ink/pc.txt" STRATA_ONE_PAIR="$O/ink/pair.txt" STRATA_ONE_ALIAS="$ALIAS" INK_DPSSER=1 STRATA_ONE_DRAFTER=dspark \
        "$O/ink_bind" "$O/ink" "$O/ink/facts.txt" > "$O/ink/ds.out" 2> "$O/ink/ds.err" || RC=$?
    IDS_OUT=$(cat "$O/ink/ds.out"); IDS_ERR=$(cat "$O/ink/ds.err")
    if [ "$RC" = 0 ] && has "$IDS_OUT" "INK_SPY_DRAFTERS 1" && ! has "$IDS_ERR" '"accepted":"0"' \
       && ! has "$IDS_OUT" "INK_ND_CALLS 0 " && [ "$(slot_toks "$IDS_OUT" 0)" = "$IR0" ] && [ "$(slot_toks "$IDS_OUT" 1)" = "$IR1" ]; then
        ok "4b: ink_one_seam STRATA_ONE_DRAFTER=dspark 2 slots binds DSpark (n_drafters=1), drafts & matches tokens"
    else
        bad "4b: ink_one_seam STRATA_ONE_DRAFTER=dspark 2 slots failed (rc=$RC spy=$(printf '%s' "$IDS_OUT" | grep INK_SPY) nd=$(printf '%s' "$IDS_OUT" | grep INK_ND) err=$(printf '%s' "$IDS_ERR" | tr '\n' '|'))"
    fi

    # 4c (B1 + B2 priority + F1 capture_taps): dspark,lookup vs lookup,dspark priority order + lookup,dspark preserves capture_taps for DSpark fallback
    RC=0
    feed_ink | env -i STRATA_ONE_PROFILE="$O/ink/profile.txt" STRATA_ONE_PC="$O/ink/pc.txt" STRATA_ONE_PAIR="$O/ink/pair.txt" STRATA_ONE_ALIAS="$ALIAS" INK_DPSSER=1 STRATA_ONE_DRAFTER=dspark,lookup \
        "$O/ink_bind" "$O/ink" "$O/ink/facts.txt" > "$O/ink/dslk.out" 2> "$O/ink/dslk.err" || RC=$?
    IDSLK_OUT=$(cat "$O/ink/dslk.out"); IDSLK_ERR=$(cat "$O/ink/dslk.err")
    RC1=0
    feed_ink | env -i STRATA_ONE_PROFILE="$O/ink/profile.txt" STRATA_ONE_PC="$O/ink/pc.txt" STRATA_ONE_PAIR="$O/ink/pair.txt" STRATA_ONE_ALIAS="$ALIAS" INK_DPSSER=1 FAKE_DS_WRONG=1 STRATA_ONE_DRAFTER=dspark,lookup \
        "$O/ink_bind" "$O/ink" "$O/ink/facts.txt" > "$O/ink/pw1.out" 2> "$O/ink/pw1.err" || RC1=$?
    RC2=0
    feed_ink | env -i STRATA_ONE_PROFILE="$O/ink/profile.txt" STRATA_ONE_PC="$O/ink/pc.txt" STRATA_ONE_PAIR="$O/ink/pair.txt" STRATA_ONE_ALIAS="$ALIAS" INK_DPSSER=1 FAKE_DS_WRONG=1 STRATA_ONE_DRAFTER=lookup,dspark \
        "$O/ink_bind" "$O/ink" "$O/ink/facts.txt" > "$O/ink/pw2.out" 2> "$O/ink/pw2.err" || RC2=$?
    RC3=0
    printf 'BGEN 0 6 slot_read=1 penalty_repeat=1.05 20,21,22,23,24,25,26,27\nQUIT\n' | \
        env -i STRATA_ONE_PROFILE="$O/ink/profile.txt" STRATA_ONE_PC="$O/ink/pc.txt" STRATA_ONE_PAIR="$O/ink/pair.txt" STRATA_ONE_ALIAS="$ALIAS" INK_DPSSER=1 FAKE_TAP_GATE=1 STRATA_ONE_DRAFTER=lookup,dspark \
        "$O/ink_bind" "$O/ink" "$O/ink/facts.txt" > "$O/ink/f1.out" 2> "$O/ink/f1.err" || RC3=$?
    PW1_ERR=$(cat "$O/ink/pw1.err"); PW2_ERR=$(cat "$O/ink/pw2.err"); F1_OUT=$(cat "$O/ink/f1.out"); F1_ERR=$(cat "$O/ink/f1.err")
    if [ "$RC" = 0 ] && [ "$RC1" = 0 ] && [ "$RC2" = 0 ] && [ "$RC3" = 0 ] && has "$IDSLK_OUT" "INK_SPY_DRAFTERS 2" && has "$IDSLK_ERR" '"port_lookup":"suffix"' && ! has "$IDSLK_ERR" '"accepted":"0"' \
       && ! has "$IDSLK_OUT" "INK_ND_CALLS 0 " && [ "$(slot_toks "$IDSLK_OUT" 0)" = "$IR0" ] && [ "$(slot_toks "$IDSLK_OUT" 1)" = "$IR1" ] \
       && has "$PW1_ERR" '"accepted":"0"' && has "$PW2_ERR" '"port_lookup":"suffix"' && ! has "$PW2_ERR" '"accepted":"0"' && ! has "$PW2_ERR" '"offered":"0"' \
       && ! has "$F1_OUT" "INK_CAP 0 " && ! has "$F1_OUT" "INK_DSNZ 0" && ! has "$F1_ERR" '"accepted":"0"' && ! has "$F1_ERR" '"offered":"0"'; then
        ok "4c: ink_one_seam dspark,lookup & lookup,dspark honor priority, real alias table, and capture_taps DSpark fallback"
    else
        bad "4c: ink_one_seam priority/F1 test failed (rc=$RC rc1=$RC1 rc2=$RC2 rc3=$RC3 pw1=$(printf '%s' "$PW1_ERR" | grep draft) pw2=$(printf '%s' "$PW2_ERR" | grep draft) f1_out=$(printf '%s' "$F1_OUT" | grep INK_ND) f1_err=$(printf '%s' "$F1_ERR" | grep STATE | tail -1))"
    fi

    # 4d (B4 P4): nd == 1 must emit 1 draft (no token 0 padding by pick_len)
    RC=0
    feed_ink | env -i STRATA_ONE_PROFILE="$O/ink/profile.txt" STRATA_ONE_PC="$O/ink/pc.txt" STRATA_ONE_PAIR="$O/ink/pair.txt" STRATA_ONE_ALIAS="$ALIAS" INK_DPSSER=1 FAKE_DS1=1 STRATA_ONE_DRAFTER=dspark \
        "$O/ink_bind" "$O/ink" "$O/ink/facts.txt" > "$O/ink/p4.out" 2> "$O/ink/p4.err" || RC=$?
    P4_OUT=$(cat "$O/ink/p4.out"); P4_ERR=$(cat "$O/ink/p4.err")
    if [ "$RC" = 0 ] && has "$P4_OUT" "INK_ZERO 0" && ! has "$P4_ERR" '"accepted":"0"' && has "$P4_ERR" '"offered":"4"'; then
        ok "4d: ink_one_seam DSpark nd=1 emits 1 draft per round without bogus 0-padding"
    else
        bad "4d: ink_one_seam P4 failed (rc=$RC nd=$(printf '%s' "$P4_OUT" | grep INK_ND) err=$(printf '%s' "$P4_ERR" | grep STATE | tail -1))"
    fi

    # 4e (B5 P5a & P5b): 1-slot dspark non-greedy/penalties binds & runs DSpark; 1-slot lookup greedy is not hijacked by fused_step
    RC=0
    printf 'BGEN 0 6 slot_read=1 penalty_repeat=1.05 20,21,22,23,24,20,21,22\nQUIT\n' | \
        env -i STRATA_ONE_PROFILE="$O/ink/profile.txt" STRATA_ONE_PC="$O/ink/pc.txt" STRATA_ONE_PAIR="$O/ink/pair.txt" STRATA_ONE_ALIAS="$ALIAS" FAKE_P=1 STRATA_ONE_DRAFTER=dspark \
        "$O/ink_bind" "$O/ink" "$O/ink/facts.txt" --max-slots 1 > "$O/ink/p5a.out" 2> "$O/ink/p5a.err" || RC=$?
    RC2=0
    printf 'BGEN 0 6 slot_read=1 20,21,22,23,24,20,21,22\nQUIT\n' | \
        env -i STRATA_ONE_PROFILE="$O/ink/profile.txt" STRATA_ONE_PC="$O/ink/pc.txt" STRATA_ONE_PAIR="$O/ink/pair.txt" STRATA_ONE_ALIAS="$ALIAS" FAKE_P=1 FAKE_FUSED=1 STRATA_ONE_DRAFTER=lookup \
        "$O/ink_bind" "$O/ink" "$O/ink/facts.txt" --max-slots 1 > "$O/ink/p5b.out" 2> "$O/ink/p5b.err" || RC2=$?
    P5A_OUT=$(cat "$O/ink/p5a.out"); P5B_OUT=$(cat "$O/ink/p5b.out"); P5B_ERR=$(cat "$O/ink/p5b.err")
    if [ "$RC" = 0 ] && has "$P5A_OUT" "INK_SPY_DRAFTERS 1" && ! has "$P5A_OUT" "INK_ND_CALLS 0 " \
       && [ "$RC2" = 0 ] && has "$P5B_OUT" "INK_FUSED 0 " && has "$P5B_ERR" '"fused_rounds":"0"' && ! has "$P5B_ERR" '"accepted":"0"'; then
        ok "4e: ink_one_seam 1-slot dspark (penalties) runs DSpark and 1-slot lookup skips fused_step hijack"
    else
        bad "4e: ink_one_seam P5a/P5b failed (rc=$RC rc2=$RC2 p5a=$(printf '%s' "$P5A_OUT" | grep INK_) p5b=$(printf '%s' "$P5B_OUT" | grep INK_))"
    fi

    # 4f (F3): 2 slots with MSF active, STRATA_ONE_DRAFTER=lookup and lookup,dspark must not pass 2 verify slots to Wrap::do_step (falls back safely to 1-slot lookup/dspark; dspark,lookup still runs fused_forest)
    RC=0
    feed_ink | env -i STRATA_ONE_PROFILE="$O/ink/profile.txt" STRATA_ONE_PC="$O/ink/pc.txt" STRATA_ONE_PAIR="$O/ink/pair.txt" STRATA_ONE_ALIAS="$ALIAS" FAKE_MSF=1 STRATA_ONE_DRAFTER=lookup \
        "$O/ink_bind" "$O/ink" "$O/ink/facts.txt" > "$O/ink/f3a.out" 2> "$O/ink/f3a.err" || RC=$?
    RC2=0
    feed_ink | env -i STRATA_ONE_PROFILE="$O/ink/profile.txt" STRATA_ONE_PC="$O/ink/pc.txt" STRATA_ONE_PAIR="$O/ink/pair.txt" STRATA_ONE_ALIAS="$ALIAS" FAKE_MSF=1 FAKE_TAP_GATE=1 STRATA_ONE_DRAFTER=lookup,dspark \
        "$O/ink_bind" "$O/ink" "$O/ink/facts.txt" > "$O/ink/f3b.out" 2> "$O/ink/f3b.err" || RC2=$?
    RC3=0
    feed_ink | env -i STRATA_ONE_PROFILE="$O/ink/profile.txt" STRATA_ONE_PC="$O/ink/pc.txt" STRATA_ONE_PAIR="$O/ink/pair.txt" STRATA_ONE_ALIAS="$ALIAS" FAKE_MSF=1 STRATA_ONE_DRAFTER=dspark,lookup \
        "$O/ink_bind" "$O/ink" "$O/ink/facts.txt" > "$O/ink/f3c.out" 2> "$O/ink/f3c.err" || RC3=$?
    F3A_OUT=$(cat "$O/ink/f3a.out"); F3A_ERR=$(cat "$O/ink/f3a.err")
    F3B_OUT=$(cat "$O/ink/f3b.out"); F3B_ERR=$(cat "$O/ink/f3b.err")
    F3C_OUT=$(cat "$O/ink/f3c.out"); F3C_ERR=$(cat "$O/ink/f3c.err")
    if [ "$RC" = 0 ] && [ "$RC2" = 0 ] && [ "$RC3" = 0 ] \
       && [ "$(slot_toks "$F3A_OUT" 0)" = "$IR0" ] && [ "$(slot_toks "$F3A_OUT" 1)" = "$IR1" ] \
       && has "$F3A_OUT" "INK_FFOREST 0 " && has "$F3A_ERR" '"forest_rounds":"0"' && ! has "$F3A_ERR" '"accepted":"0"' \
       && [ "$(slot_toks "$F3B_OUT" 0)" = "$IR0" ] && [ "$(slot_toks "$F3B_OUT" 1)" = "$IR1" ] \
       && has "$F3B_OUT" "INK_FFOREST 0 " && has "$F3B_OUT" "INK_FUSED 0 " && has "$F3B_ERR" '"forest_rounds":"0"' && ! has "$F3B_ERR" '"accepted":"0"' \
       && [ "$(slot_toks "$F3C_OUT" 0)" = "$IR0" ] && [ "$(slot_toks "$F3C_OUT" 1)" = "$IR1" ] \
       && ! has "$F3C_OUT" "INK_FFOREST 0 " && ! has "$F3C_ERR" '"forest_rounds":"0"'; then
        ok "4f: ink_one_seam 2-slot MSF lookup & lookup,dspark avoid multi-slot Wrap::do_step crash and dspark,lookup keeps fused_forest"
    else
        bad "4f: ink_one_seam F3 test failed (rc=$RC/$RC2/$RC3 f3a=$(printf '%s' "$F3A_OUT" | grep INK_FFOREST) f3a_err=$(printf '%s' "$F3A_ERR" | tail -2) f3b_err=$(printf '%s' "$F3B_ERR" | tail -2) f3c=$(printf '%s' "$F3C_OUT" | grep INK_FFOREST))"
    fi
    if python3 -I -B "$D/ink_drafter_swaps.py" "$O" "$ALIAS"; then
        ok "4g: MSF priority, ring, reload and live restoration"
    else
        bad "4g: Ink selection controls failed"
    fi
else
    bad "4: build ink_bind failed"
fi

# ---- 5. lkt_seed & lkt_reset wired in ink_cuda_backend.cu + host TreePort reset check ----
n_lkt_seed=$(grep -c 'one_dr_\.lkt_seed(' "$CU" || true)
n_snap_guard=$(grep -c '!snap_active_\[slot\] && one_dr_\.active()) one_dr_\.lkt_seed(' "$CU" || true)
n_lkt_reset=$(grep -c 'one_dr_\.lkt_reset(slot)' "$CU" || true)
cat > "$O/chk_lkt_rst.cpp" <<'CPP'
#include <cstring>
#include "one/opt/one_df2.hpp"
struct Dummy { int dummy = 0; };
int main() {
    one_df2::TreePort<Dummy, Dummy, Dummy> p;
    p.lkt = one_lp_open("suffix", 3, 16, 0, 2);
    if (!p.lkt) return 1;
    const int32_t s0[] = {1, 2, 3, 4, 5, 1, 2, 3};
    p.lkt_seed(0, s0, 8);
    p.lkt_seed(1, s0, 8);
    p.lkt_reset(0);
    int32_t tok[8]; int16_t par[8]; uint8_t dep[8], src[8]; float scr[8];
    strata_dr_tree t{0, 8, tok, par, dep, scr, src};
    strata_dr_budget b{}; b.max_depth = 4; b.max_nodes = 8;
    const int r0 = p.lkt->base.propose(&p.lkt->base, 0, 4, 0, &b, &t);
    const int r1 = p.lkt->base.propose(&p.lkt->base, 1, 4, 0, &b, &t);
    one_lp_free(p.lkt); p.lkt = nullptr;
    return (r0 == 0 && r1 > 1) ? 0 : 1;
}
CPP
if [ "$n_lkt_seed" -ge 2 ] && [ "$n_snap_guard" -ge 1 ] && [ "$n_lkt_reset" -ge 1 ] \
   && $CXX -I "$S/src" "$O/chk_lkt_rst.cpp" -o "$O/chk_lkt_rst" && "$O/chk_lkt_rst"; then
    ok "5: ink_cuda_backend.cu wires guarded lkt_seed ($n_lkt_seed sites, !snap_active_=$n_snap_guard) & lkt_reset ($n_lkt_reset), host TreePort::lkt_reset passes"
else
    bad "5: ink_cuda_backend.cu / TreePort lkt_reset check failed (seed=$n_lkt_seed guard=$n_snap_guard reset=$n_lkt_reset)"
fi

if [ "$FAIL" != 0 ]; then
    echo "FAIL DR-BIND: $FAIL check(s) failed"
    exit 1
fi
echo "PASS DR-BIND"
