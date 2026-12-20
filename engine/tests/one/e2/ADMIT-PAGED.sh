#!/bin/bash
# ADMIT-PAGED.sh - FIX-Q4T3B (the second fault of q4-t3 in fin-rfin, tip bd4066e6): admit_room in engine/src/one/one_main.cpp
# double-counted already-open slot state (state_slot_b = 90621324 B = 86.4 MiB) and already-mapped KV pool blocks (need_pool_b = 5.5 MiB
# inside the 96 MiB KV range) as NEW card VRAM need (need_mib = 91) against post-boot free_mib = 73, refusing P1 with vram_reserve_short
# even though all slots opened at boot and 10496 of 10496 experts stayed resident. ASD-STE100. Needs g++ only (no CUDA, no card, no box).
# Cases:
#   A (box P1..P6) Exact fin-rfin-q4-t3 numbers: max_slots 1, max_ctx 4096, kv_align 256, kv_pos_b 22528, kv_range 96 MiB,
#                  state_slot_b 90621324, free_b 73 MiB, 0 slabs, reserve_mib 0, all experts resident. All 6 prompts (5,41,38,38,14,87)
#                  end with DONE 32, 0 capacity_refused, and 0 expert evictions.
#   B (full ctx)   Same box state: a 4096-token request (16 KV blocks = 88 MiB <= 96 MiB mapped) admits with 0 evictions.
#   C (mem_grow)   Mapped KV starts at 12 MiB (2 blocks), free_b 73 MiB, state_slot_b 90621324, elastic expert pool resident.
#                  A 1024-token request (22 MiB > 12 MiB) grows KV via mem_grow and admits on retry (no state_slot_b double-count).
#   D (short pool) Pool room 11 MiB (2 blocks), VMM off: a 1024-token request still refuses with capacity_refused (vram_reserve_short);
#                  a following 32-token request succeeds.
#   E (reserve)    free_b 50 MiB < STRATA_ONE_RESERVE_MIB 64, 0 slabs: P1 still refuses with free_mib 50, need_mib 0, reserve_mib 64.
#   F (non-paged)  kv_pos_bytes NULL (Inkling2 / DeepSeek path), free_b 73 MiB: reserve 96 refuses, reserve 64 admits.
#   G (kvshare)    Exact fin-r18i-q4-kvshare failure (tip 40a8b35f): max_slots 4, max_ctx 8192, kv_pos_b 22528, align 256,
#                  range 96 MiB, elastic experts + idle mem_shrink, prefix_on 1. K2 -> K3_n4 leaves 6 blocks (33 MiB) and
#                  shrinks KV room to 34 MiB; BCO 0 0 + K4_seed (600 tok, tail=300) + K4_Y (CoW) + K4_X_after must grow KV
#                  via admit_room/mem_grow and finish with kv_cow_copies=1 and 0 fatal errors.
#   H (cow>priv)   Slot 0 holds shared block 1 [256..512) + 4 trailing private blocks [512..1536) after idle shrink;
#                  a shorter 600-token Y600 restores checkpoint 300 and CoW-copies shared block 1 without pool exhaustion.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
SRC=${ONE_MAIN_SRC:-$S/src/one/one_main.cpp}
O=$(mktemp -d "${TMPDIR:-/tmp}/admit_paged.XXXXXX")
trap 'rm -rf "$O"' EXIT
F="-std=c++17 -Wall -Wextra -Werror -pthread"
fail() { echo "FAIL ADMIT-PAGED: $*"; exit 1; }
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }
count() { printf '%s\n' "$1" | grep -c "$2" || true; }

[ -f "$SRC" ] || fail "$SRC missing"

# Wrapper TU over toy_family.hpp with configurable Qwen4-exact state_slot_b, kv_pos_b, free_b, non-paged mode, and fake VMM expert pool.
cat > "$O/paged_tu.cpp" <<'CPP'
#define strata_one_family toy_strata_one_family_base
#define strata_one_dev_read toy_strata_one_dev_read_base
#include "toy_family.hpp"
#undef strata_one_family
#undef strata_one_dev_read
#include "strata/core/vmm.hpp"
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>

namespace strata::core {
static uint64_t g_gran = 2ull << 20;
static unsigned long long g_next = 100;
static bool fake_vmm_on() { const char* s = std::getenv("AP_VMM"); return s != nullptr && s[0] == '1'; }
bool vmm_available() { return fake_vmm_on(); }
uint64_t vmm_granularity() { return fake_vmm_on() ? g_gran : 0; }
VmmChunk vmm_chunk_new() { return fake_vmm_on() ? ++g_next : 0; }
void vmm_chunk_free(VmmChunk) {}
bool vmm_copy_d2d(void*, const void*, uint64_t) { return fake_vmm_on(); }
bool VmmRange::reserve(uint64_t bytes) {
    if (!fake_vmm_on() || g_gran == 0) return false;
    h_.assign((size_t) ((bytes + g_gran - 1) / g_gran), 0);
    base_ = 4096;
    return true;
}
void VmmRange::release() { h_.clear(); base_ = 0; }
int64_t VmmRange::mapped_count() const { int64_t n = 0; for (VmmChunk h : h_) n += h != 0 ? 1 : 0; return n; }
VmmChunk VmmRange::unmap(int64_t i) { if (!mapped(i)) return 0; const VmmChunk h = h_[(size_t) i]; h_[(size_t) i] = 0; return h; }
bool VmmRange::map_one(int64_t i, VmmChunk h) { h_[(size_t) i] = h; return true; }
bool VmmRange::set_access(int64_t, int64_t) { return true; }
bool VmmRange::commit_run(int64_t, int64_t) { return true; }
}  // namespace strata::core

namespace {
int64_t env_i64(const char* k, int64_t dflt) {
    const char* s = std::getenv(k);
    return (s != nullptr && s[0] != '\0') ? (int64_t) std::strtoll(s, nullptr, 10) : dflt;
}

strata_fam_state g_states[2];
std::vector<strata_fam_expert_row> g_exp_rows;

const strata_fam_state* ap_spec(strata_family*, int* n) {
    g_states[0] = {"kv", 0, STRATA_FAM_RB_LENGTH, 0};
    g_states[1] = {"non_paged", (uint64_t) env_i64("AP_STATE_SLOT_B", 90621324LL), STRATA_FAM_RB_REPLAY_FROM_KEEP, env_i64("AP_IN_IMAGE", 0) != 0 ? 1 : 0};
    *n = 2;
    return g_states;
}
int64_t ap_kv_pos_bytes(strata_family*, int fmt, char*, size_t) {
    if (fmt != 0) return -1;
    return env_i64("AP_KV_POS_B", 22528LL);
}
const strata_fam_expert_row* ap_experts(strata_family*, int* n, strata_fam_expert_copy* c) {
    g_exp_rows.clear();
    const int count = (int) env_i64("AP_EXPERTS", 16);
    for (int i = 0; i < count; ++i) {
        strata_fam_expert_row r;
        r.key = i;
        r.body_off = (uint64_t) i * (2ull << 20);
        r.body_bytes = (uint32_t) (2u << 20);
        r.gu_code = 1;
        r.dn_code = 1;
        g_exp_rows.push_back(r);
    }
    c->sync = [](strata_family*) {};
    c->d2d_swap = nullptr;
    c->h2d_reload = [](strata_family*, int, uint64_t, uint32_t) { return 1; };
    c->publish = [](strata_family*, const int*, int ne, const int*, const uint64_t*, int nm) {
        std::printf("AP_PUBLISH %d %d\n", ne, nm);
        std::fflush(stdout);
    };
    c->restore_publish = [](strata_family*, const int*, const uint64_t*, int) {};
    *n = (int) g_exp_rows.size();
    return g_exp_rows.data();
}
}  // namespace

strata_family* strata_one_family(void) {
    strata_family* f = toy_strata_one_family_base();
    f->spec = ap_spec;
    if (env_i64("AP_NOPAGE", 0) != 0) {
        f->kv_pos_bytes = nullptr;
    } else {
        f->kv_pos_bytes = ap_kv_pos_bytes;
    }
    if (env_i64("AP_EXPERTS", 0) > 0) {
        f->experts = ap_experts;
    }
    return f;
}

bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string*) {
    const int64_t free_b = env_i64("AP_FREE_B", 73LL << 20);
    in->free_b = free_b;
    in->v_clean_b = free_b;
    if (pool_room_b != nullptr) *pool_room_b = env_i64("AP_ROOM_B", 96LL << 20);
    return true;
}
CPP

g++ $F -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$D" "$SRC" "$O/paged_tu.cpp" -o "$O/admit_paged" || fail "build failed"

mk() {
    local dir=$1; shift
    mkdir -p "$dir"
    printf 'FORM|one-profile-1\nFAMILY|flat-moe|m.n_routed_experts>0\n' > "$dir/profile.txt"
    printf 'pc.gpu.vram_mib 16376\n' > "$dir/pc.txt"
    cat > "$dir/pair.txt" <<'PAIR'
pair.max_slots 1
pair.serve.max_ctx 4096
pair.serve.seed 20261121
pair.serve.read_chunk 32
pair.serve.read_slot_rows 8
pair.kv.align_tokens 256
pair.kv_fmt_min_ctx 100000
pair.kv.range_mib 96
pair.reserve_fallback_mib 64
pair.pool.min_mib 0
pair.pool.slots_max 1
pair.serve.top_k_cap 128
pair.serve.finite_stride 67
pair.serve.loop_min_len 96
pair.serve.loop_max_period 32
pair.serve.loop_short_period 4
pair.serve.loop_short_reps 24
pair.serve.loop_long_reps 10
pair.serve.top_k_default 64
pair.serve.last_n_default 64
PAIR
    cat > "$dir/facts.txt" <<'FACTS'
arch toy
num_hidden_layers 41
n_routed_experts 256
num_experts_per_tok 8
hidden_size 8
vocab 64
eos_token_id 63
toy.width 3
reserve.m_forest_cap 8
FACTS
    if [ $# -gt 0 ] && [ -n "$1" ]; then printf '%s\n' "$1" >> "$dir/pair.txt"; fi
}

toks() {
    local n=$1 i out=""
    for ((i = 0; i < n; ++i)); do
        [ -n "$out" ] && out="$out,"
        out="$out$(( (i % 7) + 1 ))"
    done
    printf '%s' "$out"
}

run_case() {
    local dir=$1; shift
    RC=0
    env -i STRATA_ONE_PROFILE="$dir/profile.txt" STRATA_ONE_PC="$dir/pc.txt" STRATA_ONE_PAIR="$dir/pair.txt" \
        ${AP_FREE_B:+AP_FREE_B=$AP_FREE_B} ${AP_ROOM_B:+AP_ROOM_B=$AP_ROOM_B} \
        ${AP_STATE_SLOT_B:+AP_STATE_SLOT_B=$AP_STATE_SLOT_B} ${AP_KV_POS_B:+AP_KV_POS_B=$AP_KV_POS_B} \
        ${AP_IN_IMAGE:+AP_IN_IMAGE=$AP_IN_IMAGE} ${TOY_SAVE:+TOY_SAVE=$TOY_SAVE} \
        ${AP_VMM:+AP_VMM=$AP_VMM} ${AP_EXPERTS:+AP_EXPERTS=$AP_EXPERTS} ${AP_NOPAGE:+AP_NOPAGE=$AP_NOPAGE} \
        ${STRATA_ONE_PLACE_POOL:+STRATA_ONE_PLACE_POOL=$STRATA_ONE_PLACE_POOL} \
        ${STRATA_ONE_RESERVE_MIB:+STRATA_ONE_RESERVE_MIB=$STRATA_ONE_RESERVE_MIB} \
        "$O/admit_paged" --model "$dir/m.bin" --model-facts "$dir/facts.txt" "$@" > "$dir/out.txt" 2> "$dir/err.txt" || RC=$?
    OUT=$(cat "$dir/out.txt")
    ERR=$(cat "$dir/err.txt")
}

# ---- A: Exact fin-rfin-q4-t3 box numbers (P1..P6: prompts 5, 41, 38, 38, 14, 87; max_new 32)
mk "$O/a" "pair.pool.init_mib 32"
mkfifo "$O/a/in.fifo"
(
    for plen in 5 41 38 38 14 87; do
        prev=$(grep -c '^DONE \|^ERR ' "$O/a/out.txt" 2>/dev/null || true)
        printf 'GEN 32 %s\n' "$(toks "$plen")"
        for _k in $(seq 1 200); do
            cur=$(grep -c '^DONE \|^ERR ' "$O/a/out.txt" 2>/dev/null || true)
            [ "$cur" -gt "$prev" ] && break
            sleep 0.05
        done
    done
    printf 'QUIT\n'
) > "$O/a/in.fifo" &
AP_FP=$!
AP_FREE_B=$((73 * 1048576)) AP_ROOM_B=$((96 * 1048576)) AP_STATE_SLOT_B=90621324 AP_KV_POS_B=22528 \
    AP_VMM=1 AP_EXPERTS=16 STRATA_ONE_PLACE_POOL=elastic \
    run_case "$O/a" --max-slots 1 --max-context 4096 < "$O/a/in.fifo"
kill "$AP_FP" 2>/dev/null || true; wait "$AP_FP" 2>/dev/null || true
[ "$RC" = 0 ] || fail "A: exit $RC: $ERR"
if has "$OUT" "capacity_refused"; then fail "A: P1..P6 must not be refused (free 73 MiB, mapped KV 96 MiB, open slot state 90621324 B): $(printf '%s\n' "$OUT" | grep 'ERR' | head -2)"; fi
[ "$(count "$OUT" '^DONE 32 ')" = 6 ] || fail "A: expected 6 DONE 32 lines, got $(count "$OUT" '^DONE 32 '): $OUT"
[ "$(count "$OUT" '^AP_PUBLISH ')" = 0 ] || fail "A: P1..P6 fit in 96 MiB mapped KV and must evict 0 experts: $OUT"
has "$ERR" "16 of 16 experts on the card" || fail "A: expected all 16 experts resident: $ERR"
echo "ok   ADMIT-PAGED A: fin-rfin-q4-t3 box numbers (free 73 MiB, state 86.4 MiB, KV 96 MiB): 6 of 6 DONE, 0 evictions"

# ---- B: Full 4096-token request inside mapped 96 MiB KV (16 blocks = 88 MiB <= 96 MiB)
mk "$O/b" "pair.pool.init_mib 32"
printf 'GEN 4091 %s\nQUIT\n' "$(toks 5)" > "$O/b/in.txt"
AP_FREE_B=$((73 * 1048576)) AP_ROOM_B=$((96 * 1048576)) AP_STATE_SLOT_B=90621324 AP_KV_POS_B=22528 \
    AP_VMM=1 AP_EXPERTS=16 STRATA_ONE_PLACE_POOL=elastic \
    run_case "$O/b" --max-slots 1 --max-context 4096 < "$O/b/in.txt"
[ "$RC" = 0 ] || fail "B: exit $RC: $ERR"
if has "$OUT" "capacity_refused"; then fail "B: 4096-token request (88 MiB <= 96 MiB KV) refused: $(printf '%s\n' "$OUT" | grep 'ERR' | head -2)"; fi
[ "$(count "$OUT" '^DONE ')" = 1 ] || fail "B: expected 1 DONE line: $OUT"
[ "$(count "$OUT" '^AP_PUBLISH ')" = 0 ] || fail "B: expected 0 expert evictions: $OUT"
echo "ok   ADMIT-PAGED B: 4096-token request inside mapped 96 MiB KV admits with 0 evictions"

# ---- C: mem_grow path (initial KV 12 MiB = 2 blocks; request needs 1024 tok = 22 MiB; free 73 MiB, state 86.4 MiB)
mk "$O/c" "pair.pool.init_mib 32"
printf 'GEN 1019 %s\nQUIT\n' "$(toks 5)" > "$O/c/in.txt"
AP_FREE_B=$((73 * 1048576)) AP_ROOM_B=$((12 * 1048576)) AP_STATE_SLOT_B=90621324 AP_KV_POS_B=22528 \
    AP_VMM=1 AP_EXPERTS=16 STRATA_ONE_PLACE_POOL=elastic \
    run_case "$O/c" --max-slots 1 --max-context 4096 < "$O/c/in.txt"
[ "$RC" = 0 ] || fail "C: exit $RC: $ERR"
if has "$OUT" "capacity_refused"; then fail "C: request after mem_grow must be admitted: $(printf '%s\n' "$OUT" | grep 'ERR' | head -2)"; fi
[ "$(count "$OUT" '^DONE ')" = 1 ] || fail "C: expected 1 DONE line after mem_grow: $OUT"
echo "ok   ADMIT-PAGED C: mem_grow (12 MiB -> 22 MiB KV) admits on retry with state_slot_b 86.4 MiB"

# ---- D: Pool room genuinely short (11 MiB = 2 blocks, no VMM growth): 1024-token request still refused, small request runs
mk "$O/d" ""
printf 'GEN 1019 %s\nGEN 32 %s\nQUIT\n' "$(toks 5)" "$(toks 5)" > "$O/d/in.txt"
AP_FREE_B=$((73 * 1048576)) AP_ROOM_B=11534336 AP_STATE_SLOT_B=90621324 AP_KV_POS_B=22528 \
    AP_VMM=0 AP_EXPERTS=0 STRATA_ONE_PLACE_POOL=off \
    run_case "$O/d" --max-slots 1 --max-context 4096 < "$O/d/in.txt"
[ "$RC" = 0 ] || fail "D: exit $RC: $ERR"
[ "$(count "$OUT" '^ERR capacity_refused')" = 1 ] || fail "D: big request above 11 MiB pool must give 1 capacity_refused: $OUT"
has "$OUT" '"reason":"vram_reserve_short"' || fail "D: missing vram_reserve_short: $OUT"
[ "$(count "$OUT" '^DONE 32 ')" = 1 ] || fail "D: small request after refusal did not finish: $OUT"
echo "ok   ADMIT-PAGED D: short KV pool (11 MiB < 22 MiB) still refuses, small request runs"

# ---- E: Active card reserve above free VRAM (free 50 MiB < reserve 64 MiB, 0 slabs): must still refuse
mk "$O/e" ""
printf 'GEN 32 %s\nQUIT\n' "$(toks 5)" > "$O/e/in.txt"
AP_FREE_B=$((50 * 1048576)) AP_ROOM_B=$((96 * 1048576)) AP_STATE_SLOT_B=90621324 AP_KV_POS_B=22528 \
    AP_VMM=0 AP_EXPERTS=0 STRATA_ONE_PLACE_POOL=off STRATA_ONE_RESERVE_MIB=64 \
    run_case "$O/e" --max-slots 1 --max-context 4096 < "$O/e/in.txt"
[ "$RC" = 0 ] || fail "E: exit $RC: $ERR"
has "$OUT" 'ERR capacity_refused' || fail "E: free 50 MiB < reserve 64 MiB must be refused: $OUT"
has "$OUT" '"free_mib":50,"need_mib":0,"reserve_mib":64' || fail "E: unexpected refusal payload: $(printf '%s\n' "$OUT" | grep '^ERR')"
echo "ok   ADMIT-PAGED E: free 50 MiB < reserve 64 MiB still refuses (capacity guard intact)"

# ---- F: Non-paged family (Inkling2 / DeepSeek path: kv_pos_bytes NULL): reserve 96 refuses, reserve 64 admits
mk "$O/f1" ""
printf 'GEN 32 %s\nQUIT\n' "$(toks 5)" > "$O/f1/in.txt"
AP_FREE_B=$((73 * 1048576)) AP_NOPAGE=1 AP_VMM=0 AP_EXPERTS=0 STRATA_ONE_PLACE_POOL=off STRATA_ONE_RESERVE_MIB=96 \
    run_case "$O/f1" --max-slots 1 --max-context 4096 < "$O/f1/in.txt"
[ "$RC" = 0 ] || fail "F1: exit $RC: $ERR"
has "$OUT" '"free_mib":73,"need_mib":0,"reserve_mib":96' || fail "F1: non-paged with free 73 < reserve 96 must refuse: $OUT"

mk "$O/f2" ""
printf 'GEN 32 %s\nQUIT\n' "$(toks 5)" > "$O/f2/in.txt"
AP_FREE_B=$((73 * 1048576)) AP_NOPAGE=1 AP_VMM=0 AP_EXPERTS=0 STRATA_ONE_PLACE_POOL=off STRATA_ONE_RESERVE_MIB=64 \
    run_case "$O/f2" --max-slots 1 --max-context 4096 < "$O/f2/in.txt"
[ "$RC" = 0 ] || fail "F2: exit $RC: $ERR"
[ "$(count "$OUT" '^DONE 32 ')" = 1 ] || fail "F2: non-paged with free 73 >= reserve 64 must admit: $OUT"
echo "ok   ADMIT-PAGED F: non-paged family (Inkling2/DeepSeek path) unchanged"

# ---- G: Exact fin-r18i-q4-kvshare fault (FIX-SW1-KVS): shared blocks + idle mem_shrink -> K4_seed + K4_Y CoW + K4_X_after
mk "$O/g" "pair.max_slots 4
pair.serve.max_ctx 8192
pair.pool.slots_max 4
pair.pool.init_mib 80
pair.reserve_fallback_mib 384
pair.keep.pfx_step 256
pair.keep.pfx_rungs 16
pair.keep.pfx_tail 2
pair.keep.pfx_keep_max 4
pair.keep.pfx_budget_mib 48"
# Build deterministic 600-token X600, K4_SEED (shares [0..300) with X600, differs at 300), and Y600 (shares [0..300) with both, differs at 300)
X600=$(toks 600)
P300=$(toks 300)
S300=$(python3 -I -B -c 'print(",".join(str(((i+2)%7)+1) for i in range(300)))')
Y300=$(python3 -I -B -c 'print(",".join(str(((i+4)%7)+1) for i in range(300)))')
K4S="${P300},${S300}"
Y600="${P300},${Y300}"
mkfifo "$O/g/in.fifo"
(
    wait_done() {
        local want=$1
        for _k in $(seq 1 400); do
            local cur
            cur=$(grep -cE '^(DONE |BDONE |ERR )' "$O/g/out.txt" 2>/dev/null || true)
            [ "$cur" -ge "$want" ] && break
            sleep 0.02
        done
    }
    wait_bcok() {
        for _k in $(seq 1 200); do
            grep -q '^BCOK 0 ' "$O/g/out.txt" 2>/dev/null && break
            sleep 0.02
        done
    }
    # K2_slot0 (GEN -> 1 DONE), pause so idle mem_shrink runs
    printf 'GEN 32 %s\n' "$X600"
    wait_done 1; sleep 0.1
    # K2_slot1 (BGEN -> 1 admit DONE + 1 BDONE = 3 total)
    printf 'BGEN 1 32 %s\n' "$X600"
    wait_done 3; sleep 0.1
    # K3_n4 (4 concurrent BGEN -> 4 admit DONE + 4 BDONE = 11 total), then idle mem_shrink shrinks KV room to 34 MiB (6 blocks = 33 MiB)
    printf 'BGEN 0 32 %s\nBGEN 1 32 %s\nBGEN 2 32 %s\nBGEN 3 32 %s\n' "$X600" "$X600" "$X600" "$X600"
    wait_done 11; sleep 0.15
    # BCO 0 0 + K4_seed (tail=300) -> 2 more (13 total)
    printf 'BCO 0 0\n'
    wait_bcok
    printf 'BGEN 0 32 tail=300 %s\n' "$K4S"
    wait_done 13; sleep 0.15
    # K4_Y on slot 0 (restores ckpt 300, CoW-copies block 1) -> 2 more (15 total)
    printf 'BGEN 0 32 %s\n' "$Y600"
    wait_done 15; sleep 0.15
    # K4_X_after on slot 2 -> 2 more (17 total)
    printf 'BGEN 2 32 %s\n' "$X600"
    wait_done 17; sleep 0.1
    printf 'QUIT\n'
) > "$O/g/in.fifo" &
AP_GP=$!
AP_FREE_B=$((512 * 1048576)) AP_ROOM_B=$((96 * 1048576)) AP_STATE_SLOT_B=64 AP_KV_POS_B=22528 \
    AP_IN_IMAGE=1 TOY_SAVE=1 AP_VMM=1 AP_EXPERTS=48 STRATA_ONE_PLACE_POOL=elastic \
    run_case "$O/g" --max-slots 4 --max-context 8192 < "$O/g/in.fifo"
kill "$AP_GP" 2>/dev/null || true; wait "$AP_GP" 2>/dev/null || true
[ "$RC" = 0 ] || fail "G: exit $RC (expected 0): $(printf '%s\n' "$OUT" | grep '^ERR' | head -2) | $ERR"
if has "$OUT" "^ERR " || has "$OUT" "KV pool is short"; then fail "G: unexpected ERR in fin-r18i-q4-kvshare replay: $(printf '%s\n' "$OUT" | grep 'ERR' | head -3)"; fi
[ "$(count "$OUT" '^BDONE ')" = 8 ] || fail "G: expected 8 BDONE lines (K2_s1 + 4x K3_n4 + K4_seed + K4_Y + K4_X_after), got $(count "$OUT" '^BDONE '): $(printf '%s\n' "$OUT" | grep -E '^(DONE|BDONE|ERR)')"
has "$ERR" '"kv_cow_copies":"1"' || fail "G: expected kv_cow_copies=1 after K4_Y: $ERR"
echo "ok   ADMIT-PAGED G: fin-r18i-q4-kvshare replay (idle shrink + shared blocks + K4_seed + K4_Y CoW + K4_X_after) PASS"

# ---- H: CoW headroom when slot 0 holds more trailing private blocks than new request need (priv_b > need)
mk "$O/h" "pair.max_slots 2
pair.serve.max_ctx 8192
pair.pool.slots_max 2
pair.pool.init_mib 80
pair.reserve_fallback_mib 384
pair.keep.pfx_step 256
pair.keep.pfx_rungs 2
pair.keep.pfx_tail 2
pair.keep.pfx_keep_max 4
pair.keep.pfx_budget_mib 48"
LONG_SEED="${P300},$(python3 -I -B -c 'print(",".join(str(((i+2)%7)+1) for i in range(1200)))')"
mkfifo "$O/h/in.fifo"
(
    wait_done_h() {
        local want=$1
        for _k in $(seq 1 400); do
            local cur
            cur=$(grep -cE '^(DONE |BDONE |ERR )' "$O/h/out.txt" 2>/dev/null || true)
            [ "$cur" -ge "$want" ] && break
            sleep 0.02
        done
    }
    # Slot 0 reads 1500 tokens (6 blocks: 0..1 shared via KEEP 512, 2..5 private -> priv=4 > Y600 need=3) with tail=300; idle shrinks KV tightly to 6 blocks (34 MiB)
    printf 'BGEN 0 32 tail=300 %s\n' "$LONG_SEED"
    wait_done_h 2; sleep 0.15
    # Shorter Y600 (600 tok, need=3 blocks < priv=4 blocks) restores ckpt 300 and CoW-copies shared block 1 (needs +1 block = 7 blocks > 34 MiB!)
    printf 'BGEN 0 32 %s\n' "$Y600"
    wait_done_h 4; sleep 0.1
    printf 'QUIT\n'
) > "$O/h/in.fifo" &
AP_HP=$!
AP_FREE_B=$((512 * 1048576)) AP_ROOM_B=$((96 * 1048576)) AP_STATE_SLOT_B=64 AP_KV_POS_B=22528 \
    AP_IN_IMAGE=1 TOY_SAVE=1 AP_VMM=1 AP_EXPERTS=48 STRATA_ONE_PLACE_POOL=elastic \
    run_case "$O/h" --max-slots 2 --max-context 8192 < "$O/h/in.fifo"
kill "$AP_HP" 2>/dev/null || true; wait "$AP_HP" 2>/dev/null || true
[ "$RC" = 0 ] || fail "H: exit $RC (expected 0): $(printf '%s\n' "$OUT" | grep '^ERR' | head -2)"
if has "$OUT" "KV pool is short" || has "$OUT" "ERR fatal"; then fail "H: CoW with priv_b > need hit KV pool short: $(printf '%s\n' "$OUT" | grep 'ERR' | head -2)"; fi
[ "$(count "$OUT" '^BDONE ')" = 2 ] || fail "H: expected 2 BDONE lines: $(printf '%s\n' "$OUT" | grep -E '^(DONE|BDONE|ERR)')"
has "$ERR" '"kv_cow_copies":"1"' || fail "H: expected kv_cow_copies=1: $ERR"
echo "ok   ADMIT-PAGED H: CoW headroom when slot holds more private blocks than request need PASS"

echo "PASS ADMIT-PAGED"
