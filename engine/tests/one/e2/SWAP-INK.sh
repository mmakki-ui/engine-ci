#!/bin/bash
# SWAP-INK.sh - unit HS-3 (hot swap, Inkling2): host test of the part that Inkling2 takes in the generic swap. ASD-STE100. Needs g++ and python3 only (no CUDA, no card, no box, no nvcc).
# Design: desk/qwen4/plan/rulings/HOTSWAP-DESIGN-F2-15dec.md sections 4.2 and 4.3 row HS-3, as amended by HOTSWAP-F2-AMEND-15dec.md (B1, B2 a). Form: e2/SWAP-MAIN.sh and e3/I-SEAM.sh part 3.
# Cases (each one prints CASE <name> PASS or FAIL):
#   PXC     one_pxc.cuh builds with g++ and the stub of cuda_runtime.h (a stub with the counters). The host form of each launch runs the same functions as the kernels. After alloc_host, alloc,
#           on_upload, call, pre, ask_visit, pull, close_visit and on_publish, release_mem() leaves 0 bytes on the card, 0 pinned bytes, 0 streams and 0 events, and clears the fields. A second cycle ends the same way.
#   FACTS   data: the rows eos_token_id 200006 and eot_token_id 199999 stand one time in ink.model-facts.txt, each with a source comment; the pin of the file in DATA.SHA256 holds.
#   SWAP    the real one main (STRATA_ONE_NO_MAIN) with the real seam and wrap of Inkling2 and a stub backend, on the real Inkling2 data files. The seam holds no swap code of its own. A -> B -> A through
#           SWAP_MODEL: the facts of the new file come from probe_file (stop_ids 21,22 and back to 11,12), the model file is closed and opened again, the backend unloads, inits and opens its slots;
#           a file of another shape is refused before the drain (no unload); a file that cannot be read is refused; a file that fails at the open rolls back (rolled_back=1); serve_bind runs again and the
#           shared start still works (one pfx_rung for each request of 600 tokens); the facts file of the run holds the rows of the base file and then the rows of the loader (the later row wins).
#   SRC     the source rules: no swap code of the old private form in ink_one_seam.h; the backend and the file release in the free_all of the hybrid; the switch of the swap in binary L; the probe in ink_main.cpp.
#   BOOT    (HS-3 fix 2 and 3, finding HS3-B1) the stub backend books like the real one (the model takes VRAM, the E2 arena books into the pin ledger); after the first swap and each later one the STATE
#           record has pin_mid_b = pin_start_b = 4096 (the bytes that another owner pinned before the start) and vram_free_boot_mib = the free VRAM before the first load. Seam::start reads the card and the pin ledger BEFORE init and gives them to the one main
#           (boot_set, boot_free_mib, boot_pin_b of the family). It fails when the read stands after init, or when the seam gives no value (reports HS-3-r1.md item B1, HS-3-r3.md).
# Fix 2 adds to the cases above: PXC runs a second time with STRATA_ONE_PXCW unset (S1, the live flag), a failure at each allocating call of alloc and alloc_host, the order of the sync and the free, and the NOROOM fields (S4);
# SWAP holds a 2 shard line (S2), a third swap, the real booking of the stub, family=inkling2_loop in INFO and SWAPOK (S3) and the open twice (N1); FACTS holds the arch row (S3).
# Test hooks (the mutation runs and the base run use them): SWAP_INK_PXC (one_pxc.cuh), SWAP_INK_STUB (folder of the stub cuda_runtime.h), SWAP_INK_I (folder with the Inkling2 headers and a sibling folder one/),
# SWAP_INK_HYBRID (ink_hybrid.cuh), SWAP_INK_FACTS (ink.model-facts.txt), SWAP_INK_PIN (DATA.SHA256), SWAP_INK_ONLY (a list of cases, default all).
set -u

# Selector overrides are diagnostic. Only completed cases earn coverage.
fail() { echo "FAIL SWAP-INK: $*"; exit 1; }
all_cases="PXC FACTS SWAP SRC BOOT"   # BOOT (HS3-B1) is in the default list since HS-3 fix 3: Seam::start reads the card before init
ONLY=${SWAP_INK_ONLY-$all_cases}
read -r -a selected <<< "${ONLY//$'\n'/ }"
(( ${#selected[@]} )) || fail "empty SWAP_INK_ONLY"
available=" $all_cases "
for id in "${selected[@]}"; do
    [[ $available == *" $id "* ]] || fail "unknown or duplicate case $id"
    available=${available/" $id "/ }
done
ONLY="${selected[*]}"
want() { case " $ONLY " in *" $1 "*) return 0;; esac; return 1; }
pending=" $all_cases "
complete_case() {
    [[ $pending == *" $1 "* ]] || fail "unexpected completion $1"
    pending=${pending/" $1 "/ }
    echo "BAT-CASE $1"
}
# End selector

D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
PXC=${SWAP_INK_PXC:-$S/src/one/opt/one_pxc.cuh}
STUB=${SWAP_INK_STUB:-$S/tests/one/swapstub}
I=${SWAP_INK_I:-$S/src/inkling2}
HYB=${SWAP_INK_HYBRID:-$S/src/inkling2/cuda/ink_hybrid.cuh}
FACTS=${SWAP_INK_FACTS:-$S/data/one/gen/ink.model-facts.txt}
PIN=${SWAP_INK_PIN:-$S/data/one/DATA.SHA256}
W=$(mktemp -d "${TMPDIR:-/tmp}/swap_ink.XXXXXX")
trap 'rm -rf "$W"' EXIT
trap '' PIPE   # the driver of the SWAP case writes to a fifo: an engine that ended gives a FAIL line of the case, not a signal that ends this script
NFAIL=0
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }
casefail() { echo "CASE $1 FAIL ($2)"; NFAIL=$((NFAIL + 1)); }
casepass() { echo "CASE $1 PASS"; complete_case "$1"; }
for f in "$PXC" "$I/ink_one_seam.h" "$HYB" "$FACTS" "$STUB/cuda_runtime.h"; do [ -f "$f" ] || fail "file missing: $f"; done
FL="-std=c++17 -O0 -Wall -Wextra -Werror -pthread"

# ---------------------------------------------------------------- PXC: the card stage with the stub of the runtime
if want PXC; then
cat > "$W/pxc.cpp" <<'EOT'
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include PXC_H
namespace P = one_pxc;
static int bad = 0;
#define CHK(c, msg) do { if (!(c)) { std::printf("FAIL PXC: %s (line %d)\n", msg, __LINE__); ++bad; } } while (0)

constexpr int NL = 3, NE = 8, NKEYS = NL * NE;
static const P::Mats kM = {{0, 5120, 9472}, {5000, 4096, 7001}};
static const uint64_t MAXEXP = 9472 + 7001;
static const uint64_t SB = one_stage::slot_bytes(MAXEXP, 0);
struct Ent { uint64_t body_off; uint32_t tier; };   // tier 1 = a body in the arena (code 1)
static uint8_t pat(int key, uint64_t i) { return static_cast<uint8_t>(key * 37 + i * 11 + (i >> 8)); }

struct Card {   // the arena of all bodies, the tables of the layers, the body sizes: the memory of the host test stands for the memory of the card
    std::vector<uint8_t> arena;
    Ent tab[NL][NE];
    Ent* tabs[NL];
    std::vector<uint32_t> body;
    std::vector<uint8_t> tier;
    Card() : arena(static_cast<size_t>(NKEYS) * SB), body(NKEYS, static_cast<uint32_t>(SB)), tier(NKEYS, 0) {
        for (int k = 0; k < NKEYS; ++k) {
            for (uint64_t i = 0; i < SB; ++i) arena[static_cast<size_t>(k) * SB + i] = pat(k, i);
            tab[k / NE][k % NE] = Ent{static_cast<uint64_t>(k) * SB, 0};
        }
        for (int il = 0; il < NL; ++il) tabs[il] = tab[il];
        for (int e : {0, 1, 3, 4}) { tab[0][e].tier = 1; tier[e] = 1; }
        for (int e : {2, 3}) { tab[1][e].tier = 1; tier[NE + e] = 1; }
    }
    bool staged(int il, int e) const { return tab[il][e].body_off != static_cast<uint64_t>(il * NE + e) * SB; }
    bool staged_ok(int il, int e) const {   // the entry points at a copy of the same bytes
        const Ent& x = tab[il][e];
        const uint8_t* b = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(arena.data()) + static_cast<uintptr_t>(x.body_off));
        for (uint64_t i = 0; i < SB; ++i) if (b[i] != pat(il * NE + e, i)) return false;
        return true;
    }
};

static bool tables_clear(const P::Stage& st) {
    for (size_t i = 0; i < st.tabs_h.size(); ++i) if (st.tabs_h[i] != nullptr) return false;
    for (size_t i = 0; i < st.mask.size(); ++i) if (st.mask[i] != 0) return false;
    return true;
}
static bool gone(P::Stage& st) {
    return stub_cuda_live_bytes() == 0 && stub_cuda_host_live_bytes() == 0 && stub_cuda_live_streams() == 0 && stub_cuda_live_events() == 0 &&
           st.slots == nullptr && st.dir == nullptr && st.tabs_dev == nullptr && st.pre_list == nullptr && st.pre_st == nullptr && st.pre_ev0 == nullptr && st.pre_ev1 == nullptr &&
           st.host_slots == nullptr && st.dflag == nullptr && st.ask == nullptr && st.ask_d == nullptr && st.sec4 == nullptr && !st.ready && !st.noroom_said && !st.counted &&
           st.nslots == 0 && st.nl == 0 && st.ne == 0 && st.off0 == 0 && st.nhost == 0 && st.pull_grid == 0 && st.host_bytes == 0 && tables_clear(st);
}

static void cycle(P::Stage& st, Card& cd, int n) {
    char what[64];
    std::snprintf(what, sizeof what, "cycle %d", n);
    const int got = st.alloc_host(2, MAXEXP, 0);
    CHK(got == 2 && st.nhost == 2 && st.pull_grid >= 1 && st.host_bytes == SB, "alloc_host: 2 host slots");
    CHK(stub_cuda_host_live_bytes() > 0 && stub_cuda_live_bytes() > 0, "alloc_host: the ask record and the host slots are live");
    CHK(st.counted && P::any_live(), "alloc_host: the live flag of the stage is set (S1)");
    // the stage of the code-1 bodies comes with the first upload of a layer that has tier-1 experts
    const bool stale = st.on_upload<Ent>(0, cd.tabs, NL, NE, cd.arena.data(), cd.body.data(), cd.tier.data(), MAXEXP, 0);
    CHK(stale && st.ready && st.nslots == 8 && st.nl == NL && st.ne == NE, "on_upload: the stage is made (alloc) and the graphs are stale");
    CHK(st.mask[0] && !st.mask[1], "on_upload: the mask of the layer");
    CHK(st.pre_st != nullptr && st.pre_ev0 != nullptr && st.pre_ev1 != nullptr && stub_cuda_live_streams() == 1 && stub_cuda_live_events() == 2, "alloc: the form e2p-pre makes 1 stream and 2 events");
    // host form of the call: plan, copy, commit
    const int32_t act[1] = {0}, nact[1] = {1};
    st.call<Ent>(nullptr, cd.arena.data(), cd.tabs[0], act, nact, 1, 1u);
    CHK(*st.v.clock == 1u && st.v.cnt[P::C_CALLS] == 1u, "call: the plan ran (host form)");
    CHK(cd.staged(0, 0) && cd.staged_ok(0, 0), "call: the entry of expert 0 points at its copy in the slot (copy and commit ran)");
    // host form of pre: the side stream stages the experts of the pre list
    st.pre_list[0] = 1; st.pre_list[1] = 1;   // layer 0: one pick, expert 1
    st.pre<Ent>(nullptr);
    CHK(cd.staged(0, 1) && cd.staged_ok(0, 1), "pre: the entry of expert 1 points at its copy in the slot (host form)");
    // host form of the visit: ask_visit, pull, close_visit
    const int32_t rows[NE] = {1, 1, 1, 1, 1, 1, 1, 1};
    const int32_t act2[1] = {3}, nact2[1] = {1};
    CHK(st.ask_visit<Ent>(nullptr, 0, act2, nact2, rows, 1u, 2u), "ask_visit: the visit opens");
    CHK(st.v.open[1] == 1u && cd.staged(0, 3) && cd.staged_ok(0, 3), "ask_visit: a visit is open and expert 3 is staged (host form)");
    st.pull(nullptr, kM);
    // U2A fix (S2-B1, S2-B2): a visit with no host job (n_ask = 0) does not write asked and is not waited for; the pull ends at once with done = asked (both 0 here)
    CHK(st.ask->n_ask == 0 && st.ask->asked == 0u && st.ask->done == st.ask->asked, "pull: a visit with no host job ends at once (n_ask = 0, asked not written, done = asked)");
    st.close_visit(nullptr);
    CHK(st.v.open[1] == 0u, "close_visit: the visit is closed (host form)");
    // the mover drops the staged entries before a publish
    const int keys[2] = {0, 1};
    P::Stage::on_publish<Ent>(&st, keys, 2);
    CHK(!cd.staged(0, 0) && !cd.staged(0, 1) && !cd.staged(0, 3), "on_publish: the staged entries of layer 0 have their arena offsets back (host form)");
    // an upload of a layer drops its slots
    st.call<Ent>(nullptr, cd.arena.data(), cd.tabs[0], act, nact, 1, 1u);
    CHK(cd.staged(0, 0), "call: expert 0 staged again");
    (void) st.on_upload<Ent>(0, cd.tabs, NL, NE, cd.arena.data(), cd.body.data(), cd.tier.data(), MAXEXP, 0);
    bool free0 = true;
    for (int s = 0; s < st.nslots; ++s) if (st.v.tag[s] >= 0 && st.v.tag[s] / NE == 0) free0 = false;
    CHK(free0, "on_upload: the slots of the layer are free (drop_layer, host form)");
    // restore the tables of the toy card for the next cycle
    for (int k = 0; k < NKEYS; ++k) cd.tab[k / NE][k % NE].body_off = static_cast<uint64_t>(k) * SB;
    CHK(stub_cuda_live_bytes() > 0, "the stage holds card memory before the release");
    st.noroom_said = true;   // a state that the release must clear
    st.release_mem();
    CHK(gone(st), what);
}

// S1 (fix 2): the program runs a second time with STRATA_ONE_PXCW unset (the switch is read once, so the second run is a second process). alloc_host does not use the switch, so a host stage can
// live with it unset. The release in free_all of the hybrid asks the live flag (any_live) and not the switch; the form of that line is the one here. Probe P3 of the review: with the switch as the
// test, 34824 bytes on the card and 4120 pinned bytes stayed after the swap.
static void unset_mode() {
    CHK(!P::on(), "the switch STRATA_ONE_PXCW is unset in this run");
    CHK(!P::any_live(), "no stage is live at the start");
    const long long c0 = stub_cuda_calls();
    if (P::any_live()) one_pxc_g().release_mem();
    CHK(stub_cuda_calls() == c0, "nothing is live: the release of free_all makes no CUDA call");
    CHK(one_pxc_g().alloc_host(2, MAXEXP, 0) == 2, "alloc_host does not use the switch: 2 host slots with the switch unset");
    CHK(P::any_live() && stub_cuda_live_bytes() > 0 && stub_cuda_host_live_bytes() > 0, "the host stage is live and the live flag says so");
    if (P::any_live()) one_pxc_g().release_mem();   // the line of free_all in the hybrid
    CHK(stub_cuda_live_bytes() == 0 && stub_cuda_host_live_bytes() == 0 && !P::any_live(), "the release of free_all frees the host stage with the switch unset (S1)");
}

int main(int argc, char** argv) {
    stub_cuda_set_vram_total(static_cast<size_t>(1) << 30);
    if (argc > 1 && std::strcmp(argv[1], "unset") == 0) {
        unset_mode();
        if (bad == 0) std::printf("PXC unset ok\n");
        return bad == 0 ? 0 : 1;
    }
    setenv("STRATA_ONE_PXCW", "8", 1);
    setenv("STRATA_ONE_PXCW_FORM", "e2p-pre", 1);
    strata_oc_facts fsnap;
    strata_oc_facts_init(&fsnap);
    strata_oc_set(&fsnap, "pair.pxc.write_max_m", "16");
    strata_oc_set(&fsnap, "pair.pxc.e2p_div", "8");
    strata_oc_set(&fsnap, "pair.pxc.copy_blocks", "64");
    strata_op_facts_snap_set(&fsnap);
    strata_oc_facts_free(&fsnap);
    Card cd;
    P::Stage st;
    cycle(st, cd, 1);
    cycle(st, cd, 2);   // a second cycle on the same object ends the same way
    // release_host alone clears pull_grid and host_bytes (finding B1)
    CHK(st.alloc_host(2, MAXEXP, 0) == 2 && st.pull_grid > 0 && st.host_bytes > 0, "alloc_host sets pull_grid and host_bytes");
    st.release_host();
    CHK(st.pull_grid == 0 && st.host_bytes == 0 && st.nhost == 0 && stub_cuda_live_bytes() == 0 && stub_cuda_host_live_bytes() == 0, "release_host clears pull_grid and host_bytes (B1)");
    // the card object of the thread builds with the stub (cudaGetDeviceCount, cudaGetDevice)
    CHK(&one_pxc_g() != nullptr, "one_pxc_g");
    // a refusal for lack of room leaves nothing behind
    stub_cuda_set_vram_total(4096);
    CHK(st.alloc_host(2, MAXEXP, 0) == 0 && stub_cuda_live_bytes() == 0 && stub_cuda_host_live_bytes() == 0, "alloc_host with no room: 0 slots, 0 bytes live");
    // S4: alloc with no room (NOROOM) sets nslots, nl, ne and plan only after the room check: a refusal leaves the fields as they were
    {
        P::Stage s2;
        Card c2;
        CHK(!s2.on_upload<Ent>(0, c2.tabs, NL, NE, c2.arena.data(), c2.body.data(), c2.tier.data(), MAXEXP, 0), "NOROOM: on_upload tells no stale graphs");
        CHK(!s2.ready && s2.nslots == 0 && s2.nl == 0 && s2.ne == 0 && s2.plan.slot_bytes == 0 && stub_cuda_live_bytes() == 0, "alloc with no room leaves nslots, nl, ne and plan as they were (S4)");
    }
    stub_cuda_set_vram_total(static_cast<size_t>(1) << 30);
    // S4: a failure at each of the 7 calls of alloc that make a block, a stream or an event (form e2p-pre) ends with 0 bytes, 0 streams and 0 events
    for (int k = 0; k < 7; ++k) {
        P::Stage s3;
        Card c3;
        char what[96];
        std::snprintf(what, sizeof what, "alloc fails at its call %d: nothing stays live (S4)", k + 1);
        stub_cuda_fail_after(k);
        const bool stale = s3.on_upload<Ent>(0, c3.tabs, NL, NE, c3.arena.data(), c3.body.data(), c3.tier.data(), MAXEXP, 0);
        stub_cuda_fail_after(-1);
        CHK(!stale && !s3.ready && stub_cuda_live_bytes() == 0 && stub_cuda_live_streams() == 0 && stub_cuda_live_events() == 0 && s3.slots == nullptr && s3.dir == nullptr &&
            s3.tabs_dev == nullptr && s3.pre_list == nullptr && s3.pre_st == nullptr && s3.pre_ev0 == nullptr && s3.pre_ev1 == nullptr && !s3.counted, what);
    }
    // S4: a failure of alloc keeps the host slots of alloc_host (they have their own life); release_mem then frees both
    {
        P::Stage s4;
        Card c4;
        CHK(s4.alloc_host(2, MAXEXP, 0) == 2, "alloc_host before the failure of alloc");
        stub_cuda_fail_after(3);
        (void) s4.on_upload<Ent>(0, c4.tabs, NL, NE, c4.arena.data(), c4.body.data(), c4.tier.data(), MAXEXP, 0);
        stub_cuda_fail_after(-1);
        CHK(!s4.ready && s4.nhost == 2 && s4.host_slots != nullptr && stub_cuda_host_live_bytes() > 0 && s4.counted, "a failure of alloc keeps the host slots (S4)");
        s4.release_mem();
        CHK(gone(s4), "release_mem after the failure of alloc frees the host slots too");
    }
    // S4: a failure at each of the 3 calls of alloc_host ends with no slot and 0 bytes
    for (int k = 0; k < 3; ++k) {
        P::Stage s5;
        char what[96];
        std::snprintf(what, sizeof what, "alloc_host fails at its call %d: nothing stays live (S4)", k + 1);
        stub_cuda_fail_after(k);
        const int got = s5.alloc_host(2, MAXEXP, 0);
        stub_cuda_fail_after(-1);
        CHK(got == 0 && s5.nhost == 0 && s5.host_slots == nullptr && s5.dflag == nullptr && s5.ask == nullptr && stub_cuda_live_bytes() == 0 && stub_cuda_host_live_bytes() == 0 && !s5.counted, what);
    }
    // S4: release_mem makes a cudaDeviceSynchronize before the free of the mapped pinned record (a kernel may still read it through ask_d); a second release makes no call at all
    {
        P::Stage s6;
        CHK(s6.alloc_host(2, MAXEXP, 0) == 2, "alloc_host before the release");
        const long long y0 = stub_cuda_syncs();
        s6.release_mem();
        CHK(stub_cuda_syncs_at_free_host() > y0, "release_mem: a cudaDeviceSynchronize runs before the cudaFreeHost of the ask record (S4)");
        const long long c1 = stub_cuda_calls();
        s6.release_mem();
        CHK(stub_cuda_calls() == c1 && gone(s6), "a second release_mem makes no CUDA call and leaves nothing");
    }
    if (bad == 0) std::printf("PXC ok\n");
    return bad == 0 ? 0 : 1;
}
EOT
if ! nice -n 19 g++ $FL -O0 -I"$STUB" -I"$S/src" -I"$S/include" -DPXC_H="\"$PXC\"" "$W/pxc.cpp" -o "$W/pxc" 2> "$W/pxc.err"; then
    casefail PXC "does not build: $(grep -m1 -E 'error' "$W/pxc.err" | sed -e 's/^.*error: //' | cut -c1-200)"
else
    # 2 runs: the switch STRATA_ONE_PXCW set (the host forms and the release), and unset (S1: the live flag; the switch is read once, so this is a second process)
    if "$W/pxc" > "$W/pxc.out" 2>&1 && env -u STRATA_ONE_PXCW -u STRATA_ONE_PXCW_FORM "$W/pxc" unset >> "$W/pxc.out" 2>&1; then casepass PXC; else casefail PXC "$(grep -m3 FAIL "$W/pxc.out" | tr '\n' ' ' | cut -c1-300)"; fi
fi
fi

# ---------------------------------------------------------------- FACTS: the data rows and the pin
if want FACTS; then
python3 -I - "$FACTS" "$PIN" <<'PY' && complete_case FACTS || NFAIL=$((NFAIL + 1))
import hashlib, re, sys
facts = open(sys.argv[1], encoding="utf-8").read().split("\n")
def row(name, value):
    idx = [i for i, l in enumerate(facts) if l.startswith(name + " ")]
    if len(idx) != 1: return "the row %s stands %d times (want 1)" % (name, len(idx))
    if facts[idx[0]].split() != [name, value]: return "the row %s is %r (want %s)" % (name, facts[idx[0]], value)
    if idx[0] == 0 or not facts[idx[0] - 1].startswith("#") or len(facts[idx[0] - 1]) < 20: return "the row %s has no source comment on the line above it" % name
    return None
for n, v in (("eos_token_id", "200006"), ("eot_token_id", "199999"), ("arch", "inkling2_loop")):   # S3: the arch row: INFO and SWAPOK tell family=inkling2_loop (one_main.cpp:787), not family=?
    e = row(n, v)
    if e: print("CASE FACTS FAIL (%s)" % e); sys.exit(1)
if [l for l in facts if l.startswith("stop_token_ids ")]: print("CASE FACTS FAIL (a stop_token_ids row: the core reads the pair eos and eot, a CSV row is a second path)"); sys.exit(1)
pin = [l.split() for l in open(sys.argv[2], encoding="utf-8").read().split("\n") if l.endswith("gen/ink.model-facts.txt")]
got = hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()
if len(pin) != 1 or pin[0][0] != got: print("CASE FACTS FAIL (the pin of gen/ink.model-facts.txt in DATA.SHA256 is %s, the file has %s)" % (pin[0][0][:12] if pin else "missing", got[:12])); sys.exit(1)
print("CASE FACTS PASS")
PY
fi

# ---------------------------------------------------------------- SWAP: the real one main with the seam and the wrap of Inkling2 and a stub backend
# BOOT reads the STATE records of the same run (one run for both cases).
if want SWAP || want BOOT; then
cat > "$W/stub.h" <<'EOT'
#pragma once
#include "ink_one_seam.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>
// The stub backend of e3/I-SEAM.sh (the same members); the log notes each call that the swap makes. forward_batch gives ONE high value at the token 100 (never an end token).
// HS-3 fix 2 (B1): the stub books like the real backend. init: the model takes kLoadMib of the free VRAM, and the E2 arena books kArenaB into the pin ledger of the core with one_pin_reserve
// (ink_hybrid.cuh:1417 arena_alloc -> one_huge_alloc; ink_e2.h:696 the arena is always booked by one_huge_alloc, owner ink.e2arena). unload_model gives both back (ink_hybrid.cuh:1439 e2_core.release).
// vram_free_mib reads the free counter as the real backend does (cudaMemGetInfo: ink_cuda_backend.cu:121-123).
struct Stub : ink2::InkBackend {
    static constexpr long long kArenaB = 1 << 20;
    static constexpr double kLoadMib = 7000.0;
    mutable std::vector<std::string> log;
    bool inited = false;
    double vfree = 12000.0, vtot = 16000.0;
    ink2::BackendStats bst;
    void note(const std::string& s) const { log.push_back(s); }
    int count(const std::string& pre) const { int c = 0; for (const auto& s : log) if (s.compare(0, pre.size(), pre) == 0) ++c; return c; }
    const char* backend_name() const noexcept override { return "stub"; }
    std::string device_info() const override { return "stub"; }
    ink2::BackendStats stats() const override { return bst; }
    bool init(const ink2::InkModelFile& mf, const ink2::BackendOpts&, std::string& e) override {
        if (!one_pin_reserve("ink.e2arena", kArenaB)) { e = "the pin ledger has no room for the arena"; return false; }
        vfree -= kLoadMib;
        note("init(" + mf.path + ")");
        note("pin(" + std::to_string(one_pin_total()) + ")");   // the ledger after the load: the arena is booked
        inited = true;
        one_sched_run_chunk_ref() = 0;
        return true;
    }
    int effective_max_ctx() const override { return inited ? 4096 : 0; }
    bool msf_active() const override { return false; }
    bool alloc_slot(int slot, int ctx, ink2::KvDtype, std::string&) override { note("alloc(" + std::to_string(slot) + "," + std::to_string(ctx) + ")"); return true; }
    void free_slot(int) override {}
    void reset_slot(int) override {}
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}
    bool forward_batch(const ink2::StepBatch& b, float* lg, ink2::TapCapture*, std::string&) override {
        const size_t V = 200058;
        const int n = b.count_logits();
        for (int k = 0; k < n; ++k) { float* r = lg + static_cast<size_t>(k) * V; std::memset(r, 0, V * sizeof(float)); r[100] = 30.0f; }
        return true;
    }
    void h1_set(bool) override {}
    bool h1_get(int, int32_t*, bool*) const override { return false; }
    void unload_model() override {
        if (inited) { one_pin_release("ink.e2arena", kArenaB); vfree += kLoadMib; }
        note("unload");
        note("unpin(" + std::to_string(one_pin_total()) + ")");   // HS-3 fix 3: the ledger after each unload, also after a second unload with no init between (the close after a failed open)
        inited = false;
    }
    bool selfcheck(std::string&) override { return true; }
    size_t kv_bytes_per_position() const override { return 1000; }
    bool vram_free_mib(double* f, double* t) const override { *f = vfree; *t = vtot; return true; }
    void dpsser_bind(int) override {}
    bool dspark_ready() const override { return false; }
    void df2_bind_slot(int) override {}
    void df2_read_end(int, int) override {}
    bool msf_is_resident(int) const override { return true; }
    struct FakePark : ink2::InkBackend::ParkedState {
        int pos = 0;
        explicit FakePark(int p) : pos(p) {}
        size_t bytes() const override { return static_cast<size_t>(std::max(1, pos)) * 16; }
    };
    bool can_park() const override { return true; }
    std::unique_ptr<ParkedState> park_slot(int slot, int pos) override { note("park_slot(" + std::to_string(slot) + "," + std::to_string(pos) + ")"); return std::unique_ptr<ParkedState>(new FakePark(pos)); }
    bool unpark_slot(int slot, int pos, ParkedState&) override { note("unpark_slot(" + std::to_string(slot) + "," + std::to_string(pos) + ")"); return false; }
    bool swap_drafter(const std::string& path, const std::string& id, double, double, std::string& out_id, std::string&) override {
        note("swap_drafter(" + path + "," + id + ")"); out_id = id.substr(0, 16); return true;
    }
};
EOT
cat > "$W/swapfam.cpp" <<'EOT'
#define INK_ONE_SEAM_SYMBOLS 1
#include "stub.h"
#include "strata/core/vmm.hpp"
void strata::artifact::StrataFileReader::close() {}   // link stub: the host test opens no model file
namespace strata::core {   // a host build has no card (the same stubs as e3/I-SEAM.sh part 3)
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
static std::string base_of(const std::string& p) { const size_t k = p.find_last_of('/'); return k == std::string::npos ? p : p.substr(k + 1); }
// The models of the test: the manifest of a file is set by its name. The geometry is the compiled one (the defaults of InkCfg); b.gguf has other stop ids; wrong.gguf has another expert count.
static void set_cfg(ink2::InkModelFile& mf, const std::string& path) {
    mf.path = path;
    mf.m.c.vocab_unpadded = 200058; mf.m.c.vocab_padded = 201024;
    mf.m.c.eos_token_id = 11; mf.m.c.eot_token_id = 12;
    if (base_of(path) == "b.gguf") { mf.m.c.eos_token_id = 21; mf.m.c.eot_token_id = 22; }
    if (base_of(path) == "wrong.gguf") mf.m.c.n_experts = 64;
}
int main(int argc, char** argv) {
    // argv: dir base-facts   (the pair file, the pc file and the profile come from the environment, as in ink_main.cpp)
    if (argc < 3) return 64;
    const std::string dir = argv[1];
    ink2::InkModelFile mf;
    set_cfg(mf, dir + "/a.gguf");
    Stub be;
    // HS-3 fix 3: 4096 bytes are pinned by another owner BEFORE the start, so the boot value of the pin ledger is not 0 (a seam that gives 0, or that reads the ledger after init, fails the case BOOT).
    one_huge_cap_set_gb(8.0);
    if (!one_pin_reserve("test.pre", 4096)) return 3;
    std::vector<std::string> opened;
    int closes = 0, probes = 0;
    ink_one_seam::Seam sm;
    ink_one_seam::Start s;
    s.be = &be; s.mf = &mf; s.opts.parallel = 2; s.opts.max_ctx = 4096; s.model_facts_base = argv[2];
    s.model_open = [&](const std::string& p, std::string& e) { opened.push_back(base_of(p)); if (base_of(p) == "bad.gguf") { e = "open-failed"; return false; } set_cfg(mf, p); return true; };
    s.model_close = [&]() { ++closes; mf.path.clear(); };
    s.model_probe = [&](const std::string& p, ink2::InkModelFile& tmp, std::string& e) { ++probes; if (base_of(p) == "nofile.gguf") { e = "probe-cannot-read"; return false; } set_cfg(tmp, p); return true; };
    std::string why;
    if (sm.start(s, &why) != 0) { std::fprintf(stderr, "[one-fault] INK_SEAM: %s\n", why.c_str()); return 2; }
    std::fprintf(stderr, "[bootfacts] eos=%s eot=%s\n",
                 strata_one_get_any(sm.boot_facts(), "m.eos_token_id"),
                 strata_one_get_any(sm.boot_facts(), "m.eot_token_id"));
    std::vector<std::string> extra;
    extra.push_back("--serve");
    const int rc = sm.run_main(std::vector<std::string>(1, dir + "/a.gguf"), extra);
    if (rc == 2 && !why.empty()) std::fprintf(stderr, "[one-fault] INK_SEAM: %s\n", why.c_str());
    for (const std::string& l : be.log) std::fprintf(stderr, "[stublog] %s\n", l.c_str());
    for (const std::string& o : opened) std::fprintf(stderr, "[opened] %s\n", o.c_str());
    std::fprintf(stderr, "[count] closes=%d probes=%d\n", closes, probes);
    // S2: the reader of the seam takes one path; 2 shards are refused with the text of the rule (the probe of the family refuses them in the driver script above)
    {
        strata_reader r2;
        std::string w2;
        const int rc2 = ink_one_seam::Seam::open_reader(std::vector<std::string>{dir + "/a.gguf", dir + "/b.gguf"}, &r2, &w2);
        std::fprintf(stderr, "[shards2] rc=%d why=%s\n", rc2, w2.c_str());
    }
    // N1: the open of the family twice with no close between: the second open does not start the backend again (the first open sets be_ready)
    {
        strata_family* fam = sm.family();
        strata_reader r1;
        std::string w1;
        const int nb = be.count("init(");
        (void) ink_one_seam::Seam::open_reader(std::vector<std::string>{dir + "/a.gguf"}, &r1, &w1);
        char cw[256];
        cw[0] = '\0';
        const int o1 = fam->open(fam, &r1, cw, sizeof cw);
        const int o2 = fam->open(fam, &r1, cw, sizeof cw);
        std::fprintf(stderr, "[open2x] o1=%d o2=%d inits=%d\n", o1, o2, be.count("init(") - nb);
        fam->close(fam);
    }
    return rc;
}
EOT
INC="-I$I -I$S/src -I$S/include -I$S/tests/one/stub"
FLS="-std=c++17 -O0 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-format-truncation -pthread"
M3="$W/m3"; mkdir -p "$M3"
if ! nice -n 19 g++ $FLS -DSTRATA_ONE_NO_MAIN -I"$W" $INC -I"$S/src/one" "$S/src/one/one_main.cpp" "$W/swapfam.cpp" -o "$M3/main_swap" 2> "$M3/build.txt"; then
    casefail SWAP "does not build: $(grep -m1 -E 'error' "$M3/build.txt" | sed -e 's/^.*error: //' | cut -c1-220)"
else
    f="$M3/run"; mkdir -p "$f"
    printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$f/profile.txt"
    printf 'pc.gpu.vram_mib 16000\npc.gpu.alloc_gran_mib 8\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\nowner.pin_cap_gb 8\n' > "$f/pc.txt"
    cp "$S/data/one/pair-msi-stealth16-a1vig-ink.txt" "$f/pair.txt"
    for n in a b wrong nofile bad; do : > "$f/$n.gguf"; done
    IDS600=$(seq -s, 1 600)
    {   # the script of the driver: a line ">text" is sent, a line "?pattern n" waits until n lines of the output match (each swap waits for its answer, as e2/SWAP-MAIN.sh)
        printf '>GEN 3 %s\n?^DONE 1\n' "$IDS600"
        printf '>SWAP_MODEL %s/b.gguf\n?^SWAPOK 1\n' "$f"
        printf '>GEN 3 %s\n?^DONE 2\n' "$IDS600"
        printf '>SWAP_MODEL %s/wrong.gguf\n?^SWAPERR 1\n' "$f"
        printf '>SWAP_MODEL %s/nofile.gguf\n?^SWAPERR 2\n' "$f"
        printf '>SWAP_MODEL %s/bad.gguf\n?^SWAPERR 3\n' "$f"
        printf '>SWAP_MODEL --model %s/a.gguf --model %s/b.gguf\n?^SWAPERR 4\n' "$f" "$f"   # S2: 2 shards are refused before the drain
        printf '>GEN 3 1,2,3,4,5\n?^DONE 3\n'
        printf '>SWAP_MODEL %s/a.gguf\n?^SWAPOK 2\n' "$f"
        printf '>GEN 3 1,2,3,4,5\n?^DONE 4\n'
        printf '>SWAP_MODEL %s/b.gguf\n?^SWAPOK 3\n' "$f"   # a second swap to b after the way back: the third STATE record
        printf '>GEN 3 1,2,3,4,5\n?^DONE 5\n'
        printf '>QUIT\n'
    } > "$f/script.txt"
    RC=0
    fifo="$f/in.fifo"; rm -f "$fifo" "$f/rc.txt"; mkfifo "$fifo"; : > "$f/out.txt"; : > "$f/err.txt"
    ( env -i STRATA_ONE_PROFILE="$f/profile.txt" STRATA_ONE_PC="$f/pc.txt" STRATA_ONE_PAIR="$f/pair.txt" timeout 120 "$M3/main_swap" "$f" "$FACTS" < "$fifo" > "$f/out.txt" 2> "$f/err.txt"; echo $? > "$f/rc.txt" ) &
    pid=$!
    exec 7> "$fifo"
    while IFS= read -r l; do
        case "$l" in
            '>'*) printf '%s\n' "${l#>}" >&7 ;;
            '?'*) w=${l#\?}; pat=${w% *}; n=${w##* }; k=0
                  until [ "$(grep -c -- "$pat" "$f/out.txt")" -ge "$n" ] || [ $k -ge 600 ] || ! kill -0 "$pid" 2> /dev/null; do sleep 0.05; k=$((k + 1)); done ;;
        esac
    done < "$f/script.txt"
    exec 7>&-
    wait $pid
    RC=$(cat "$f/rc.txt" 2> /dev/null || echo 99)
    OUT=$(cat "$f/out.txt"); ERR=$(cat "$f/err.txt")
    if want SWAP; then
    python3 -I - "$f/out.txt" "$f/err.txt" "$f/facts.txt" "$RC" <<'PY' && complete_case SWAP || NFAIL=$((NFAIL + 1))
import os, re, sys
out = open(sys.argv[1], encoding="utf-8", errors="replace").read().split("\n")
err = open(sys.argv[2], encoding="utf-8", errors="replace").read().split("\n")
rc = int(sys.argv[4])
def bad(m):
    print("CASE SWAP FAIL (%s)" % m); print("   rc=%d; stdout tail: %s" % (rc, " | ".join(l[:160] for l in out if l.startswith(("SWAP", "ERR")))[:600]));
    print("   stderr: %s" % " | ".join(l[:160] for l in err if l.startswith(("[one-fault]", "[stublog]", "[opened]", "[count]", "[one-main]", "[shards2]", "[open2x]")))[:1400]); sys.exit(1)
if rc != 0: bad("the program ended with rc %d" % rc)
ok = [l for l in out if l.startswith("SWAPOK ")]
er = [l for l in out if l.startswith("SWAPERR ")]
if len(ok) != 3 or len(er) != 4: bad("%d SWAPOK and %d SWAPERR lines (want 3 and 4)" % (len(ok), len(er)))
if "model=b.gguf" not in ok[0] or "stop_ids=21,22" not in ok[0]: bad("the swap to b.gguf must tell the stop ids of the new file (21,22): %s" % ok[0][:200])
if "model=a.gguf" not in ok[1] or "stop_ids=11,12" not in ok[1]: bad("the way back to a.gguf must tell the stop ids 11,12: %s" % ok[1][:200])
if "model=b.gguf" not in ok[2] or "stop_ids=21,22" not in ok[2]: bad("the second swap to b.gguf must tell the stop ids 21,22: %s" % ok[2][:200])
if "m.n_routed_experts" not in er[0] or "rolled_back" in er[0]: bad("a file of another shape is refused before the drain and names the row of the guard: %s" % er[0][:200])
if "probe-cannot-read" not in er[1] or "rolled_back" in er[1]: bad("a file that the probe cannot read is refused before the drain: %s" % er[1][:200])
if "open-failed" not in er[2] or "rolled_back=1" not in er[2]: bad("a file that fails at the open: SWAPERR with rolled_back=1: %s" % er[2][:200])
if "one model path" not in er[3] or "rolled_back" in er[3]: bad("S2: a swap with 2 shards is refused before the drain and names the rule of the single path: %s" % er[3][:200])
if len([l for l in out if l.startswith("DONE")]) != 5: bad("5 requests must end with DONE (%d)" % len([l for l in out if l.startswith("DONE")]))
# S3: INFO at the start and each SWAPOK tell the family of the model (the row arch of ink.model-facts.txt); the front reads it (terminal/serve/server.py default_model_arch)
info = [l for l in out if l.startswith("INFO ")]
if len(info) != 1 or "family=inkling2_loop" not in info[0]: bad("S3: the INFO line must hold family=inkling2_loop: %s" % [l[:160] for l in info])
for k, l in enumerate(ok):
    if "family=inkling2_loop" not in l: bad("S3: the SWAPOK line %d must hold family=inkling2_loop: %s" % (k + 1, l[:200]))
log = [l[len("[stublog] "):] for l in err if l.startswith("[stublog] ")]
# the sequence of the backend calls that a swap makes: unload, init, 2 slots. The boot: init, 2 slots.
def seq(*names): return [x for x in log if x.split("(")[0] in names]
# the last unload is the close at QUIT. The swap to bad.gguf: unload (the close of the old model), the open fails (no init), a second unload (HS-3 fix 3: since HS-2 fix 3 the one main closes the family one time for each spec,
# also after an open that failed: one_main.cpp close_model with g_loaded; the call on a backend that is already unloaded changes nothing: the stub and ink_cuda_backend.cu:115-121 unload_model), then the rollback
# opens b.gguf again: init, 2 slots. The 2 shard line makes no call. Each unload leaves 0 pinned bytes in the ledger (the unpin lines of the stub, checked below), the second one too.
want = ["init", "alloc", "alloc", "unload", "init", "alloc", "alloc", "unload", "unload", "init", "alloc", "alloc", "unload", "init", "alloc", "alloc", "unload", "init", "alloc", "alloc", "unload"]
got = [x.split("(")[0] for x in seq("init", "alloc", "unload")]
if got != want: bad("the calls of the backend are %s (want boot, swap to b, the swap to bad.gguf (close, open fails, the second close of the core), rollback after the open that failed, swap to a, swap to b, close at QUIT: %s)" % (got, want))
inits = [x for x in log if x.startswith("init(")]
if [os_[os_.rfind("/") + 1:-1] for os_ in inits] != ["a.gguf", "b.gguf", "b.gguf", "a.gguf", "b.gguf"]: bad("the files that the backend inits are %s" % inits)
pins = [x for x in log if x.startswith("pin(")]
if pins != ["pin(%d)" % (1048576 + 4096)] * 5: bad("each init of the stub books the arena (1048576 bytes) on top of the 4096 bytes of the other owner into the pin ledger (the real booking, ink_hybrid.cuh:1417): %s" % pins)
unpins = [x for x in log if x.startswith("unpin(")]
if unpins != ["unpin(4096)"] * 6: bad("each unload (6: the close of the 4 swaps that reach the close, the second close after the open that failed, the close at QUIT) gives the arena back: the ledger holds the 4096 bytes of the other owner only: %s" % unpins)
opened = [l[len("[opened] "):] for l in err if l.startswith("[opened] ")]
if opened != ["b.gguf", "bad.gguf", "b.gguf", "a.gguf", "b.gguf"]: bad("the files that the seam opens are %s (want b, bad, b (the roll back), a, b)" % opened)
cnt = [l for l in err if l.startswith("[count] ")]
if cnt != ["[count] closes=5 probes=6"]: bad("closes and probes: %s (want 5 closes: each open is after a close; 6 probes: b, wrong, nofile, bad, a, b; the 2 shard line makes no probe)" % cnt)
sh2 = [l for l in err if l.startswith("[shards2] ")]
if len(sh2) != 1 or "rc=-1" not in sh2[0] or "one model path" not in sh2[0]: bad("S2: Seam::open_reader refuses 2 shards with the rule of the single path: %s" % sh2)
o2x = [l for l in err if l.startswith("[open2x] ")]
if o2x != ["[open2x] o1=0 o2=0 inits=1"]: bad("N1: the open of the family twice with no close starts the backend one time: %s" % o2x)
rungs = [x for x in log if x.startswith("park_slot(")]
if len(rungs) != 2: bad("serve_bind runs again after a swap and the shared start works: %d park_slot calls (want 1 for each request of 600 tokens: 2)" % len(rungs))
if os.path.exists(sys.argv[3]): bad("unexpected scratch facts file created: " + sys.argv[3])
bf = [l for l in err if l.startswith("[bootfacts] ")]
if bf != ["[bootfacts] eos=11 eot=12"]: bad("boot_facts eos/eot mismatch: %s" % bf)
print("CASE SWAP PASS")
PY
    fi
    if want BOOT; then
    # HS3-B1 (the review HS-3-REV-r0): the boot baseline of the one main (vram_boot_mib and pin_start_b, one_main.cpp:893-894) is the state BEFORE the model loads, so the kit rule PIN (score.py: pin_mid_b = pin_start_b)
    # and the floor of VRAM mid hold at the first swap. The stub books like the real backend (above). The seam reads both before init and gives them to the main (boot_set, boot_free_mib, boot_pin_b; HS-3-r3.md).
    python3 -I - "$f/err.txt" <<'PY' && complete_case BOOT || NFAIL=$((NFAIL + 1))
import json, sys
err = open(sys.argv[1], encoding="utf-8", errors="replace").read().split("\n")
recs = []
for l in err:   # a line: [one-core] STATE {"v":1,"tp":"STATE",...,"g":{"swap":{"vram_free_boot_mib":"12000",...}}}; one line for each swap, the newest value of each key
    if "STATE {" not in l: continue
    try: g = json.loads(l[l.index("STATE {") + 6:]).get("g", {}).get("swap")
    except ValueError: continue
    if g is None: continue
    recs.append({k: (int(g[k]) if k in g else None) for k in ("vram_free_boot_mib", "vram_free_mid_mib", "pin_start_b", "pin_mid_b")})
def bad(m):
    print("CASE BOOT FAIL (%s)" % m); print("   records: %s" % recs); print("   STATE lines: %s" % [l[:240] for l in err if "STATE" in l][:2]); sys.exit(1)
if len(recs) not in (3, 4): bad("%d STATE records of the group swap (want 3: b, a, b again; the STATE line at the exit repeats the last one: 4)" % len(recs))
for k, d in enumerate(recs):
    if None in d.values(): bad("swap %d: a key is missing: %s" % (k + 1, d))
    if d["pin_mid_b"] != d["pin_start_b"]: bad("swap %d: pin_mid_b %d differs from pin_start_b %d (the kit rule PIN: the ledger after the close is the ledger before the load)" % (k + 1, d["pin_mid_b"], d["pin_start_b"]))
    if d["pin_start_b"] != 4096: bad("swap %d: pin_start_b is %d (want 4096: the ledger before the load holds the 4096 bytes of another owner; the arena books at the load, after the boot baseline)" % (k + 1, d["pin_start_b"]))
    if d["vram_free_boot_mib"] != 12000: bad("swap %d: vram_free_boot_mib is %d (want 12000: the free VRAM before the first load)" % (k + 1, d["vram_free_boot_mib"]))
    if d["vram_free_mid_mib"] < d["vram_free_boot_mib"] - 8: bad("swap %d: vram_free_mid_mib %d is under the floor %d (boot less one chunk of 8 MiB)" % (k + 1, d["vram_free_mid_mib"], d["vram_free_boot_mib"] - 8))
print("CASE BOOT PASS")
PY
    fi
fi
fi

# ---------------------------------------------------------------- SRC: the source rules
if want SRC; then
python3 -I - "$I" "$HYB" "$S" <<'PY' && complete_case SRC || NFAIL=$((NFAIL + 1))
import os, re, sys
I, HYB, S = sys.argv[1], sys.argv[2], sys.argv[3]
def rd(p): return open(p, encoding="utf-8").read()
def bad(m): print("CASE SRC FAIL (%s)" % m); sys.exit(1)
private = [h for h in ("ink_swapdr.h", "ink_swapmod.h") if os.path.lexists(os.path.join(I, h))]
if private: bad("private swap headers in Inkling2: " + ", ".join(private))
seam = rd(I + "/ink_one_seam.h")
for w in ("ink_swapmod", "ink_swapdr", "begin_model", "run_model", "ModelSwapState", "check_same_model_geom", "rss_mib", "swap_model_on", "sha256"):
    if w in seam: bad("ink_one_seam.h still holds %r (the private swap of the seam)" % w)
if seam.count("model_probe") < 2 or "model_open" not in seam: bad("the seam gives the probe and the open of the caller to the wrap")
port = rd(I + "/ink_one_port.h")
if len(re.findall(r"fam_\.probe_file\s*=\s*&Wrap::t_probe_file;", port)) != 1: bad("ink_one_port.h must set fam_.probe_file once")
if not re.search(r"static int t_open\(strata_family\* f, const strata_reader\* rd,", port): bad("t_open must read the reader (the file of the swap is its self)")
if "ink_one_sizes::rows(" not in port: bad("probe_file takes the rows of the manifest from ink_one_sizes::rows (the one place of that list)")
sz = rd(I + "/ink_one_sizes.h")
if len(re.findall(r"inline void rows\(", sz)) != 1 or "rows(mf, &f)" not in sz: bad("ink_one_sizes.h: rows() is the one place of the list and guard() calls it")
hyb = rd(HYB)
m = re.search(r"\n    void free_all\(\) \{(.*?)\n    \}\n", hyb, re.S)
if not m or len(re.findall(r"::one_pxc_g\(\)\.release_mem\(\);", m.group(1))) != 1: bad("ink_hybrid.cuh free_all() must call ::one_pxc_g().release_mem() once")
if not re.search(r"if \(::one_pxc::any_live\(\)\) ::one_pxc_g\(\)\.release_mem\(\);", m.group(1)): bad("S1: the release in free_all() is behind the live flag of the stage (no stage live = no CUDA call; a host stage lives with the switch unset)")
tr = rd(I + "/ink_trace.h")
if not re.search(r"inline bool swap_model\(\) \{ return true; \}", tr): bad("ink_trace.h: swap_model() must return true unconditionally")
mn = rd(I + "/ink_main.cpp")
if len(re.findall(r"st\.model_probe\s*=", mn)) != 1 or "swap_model_on" in mn: bad("ink_main.cpp gives the probe of the caller once and has no swap_model_on")
if "ink_swapmod" in port or "ink_swapdr" in port: bad("ink_one_port.h includes the private swap headers")
print("CASE SRC PASS")
PY
fi

# Selector verdict
if [ "$NFAIL" -ne 0 ]; then echo "FAIL SWAP-INK: $NFAIL case(s) failed"; exit 1; fi
[ "$pending" != " $all_cases " ] || fail "no cases ran"
if [ "$pending" != " " ]; then echo "PARTIAL SWAP-INK"; exit 0; fi
echo "PASS SWAP-INK"
