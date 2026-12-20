#!/bin/bash
# I-LOOP.sh - unit U4 I-LOOP (RULING-GENERATE-ILOOP.md 2.3 row U4, RULING-ISEAM-HOLES.md 4.2): host test of the switch INK_ONE_LOOP in engine/src/inkling2/ink_main.cpp. ASD-STE100.
# Needs g++, python3 and git (read only). No CUDA, no model, no card, no box (a stub header stands in for cuda_runtime.h). Prints PASS I-LOOP and exits 0, or prints the failed check and exits 1.
# Part 1 (the switch unset = the parent): the preprocessor output (g++ -E -P) of ink_main.cpp with the headers of the tree equals the one of the parent commit with its headers (one exception: the ordered one_trace.hpp, see the compare); the CMakeLists.txt
#   and the CUDA file hold only added lines (the `override` is inside the ifdef; the CUDA file cannot be built here: no nvcc).
# Part 2 (the source order, with line numbers): serve_one_loop calls seam.start, ink_one_hub::strict_after_load and run_main in this order, calls no init and no bind, and no old loop; main() calls
#   it after make_default_backend and before backend->init; binary P (INK_ONE_PARTS only) sets the serve rows before the backend object; exactly one translation unit defines INK_ONE_SEAM_SYMBOLS.
#   Each mutation of a scratch copy (8) must make the rules fail.
# ILOOP-FIX12: binary P calls ink_one_seam::serve_rows_start() (the header compiles with INK_ONE_PARTS alone); no local copy of the rows reader; serve_one_loop gives the value of the caller and Seam::start reads effective_max_ctx() after init (case H).
# Part 3 (compile): -fsyntax-only -Wall -Wextra -Werror with the switch unset, with INK_ONE_LOOP, with INK_ONE_PARTS and with the 3 defines (binary L).
# Part 4 (the run): the REAL ink_main.cpp (main renamed), the REAL one main (src/one/one_main.cpp, STRATA_ONE_NO_MAIN) and a stub backend on the REAL Inkling2 data files: GEN and BGEN give T, BT, DONE, BDONE;
#   init runs ONE time (inside seam.start); a missing STRATA_ONE_MODEL or a missing serve row gives exit 2, ONE [one-fault] line, no init; the pair row pair.serve.read_chunk (512) gives "chunk":"512" in the
#   STATE line and chunk=512 in the INFO line with no switch (case E1; the row removed gives 32 = m.reserve.m_forest_cap, E2; STRATA_ONE_READ_CHUNK=64 wins, E3); one pfx_rung call at position 512 with the
#   pair rows of RULING-ISEAM-HOLES.md 3.2 (F); the effective context after init (H); a set --vision, --slot-cache-mib, --conversation-cache-dir or STRATA_ONE_PFX_DISK gives exit 2, ONE [one-fault] INK_SEAM
#   line that names it and no init (I). One mutation (init before seam.start) must fail the run.
# U9 CKPT-REUSE (cases J2 and J3): a second request (same 600 tokens + 40 more, GEN lines through a fifo: the second line goes in when the first DONE line is out) makes the backend see ONE restore_prompt_checkpoint(0,599) and gives
#   RESUME 599 and DONE ... reused=599 (the 9th word of the DONE line, one_proto.hpp:192); a prompt that shares only 300 tokens gives no restore, reused=0; a prompt that holds the generated tokens reuses the slot prefix (reused=601, no restore).
#   Mutations: the row ckpt_min_prompt removed; the wrap without the restore call (a scratch copy of ink_one_port.h, case J2). J3: the chain of the row pair.keep.max_defer (the table of one_main.cpp, source check; the swap itself needs a file that the host has not).
# U14 I-SER (RULING-L-DPSSER.md section 3 U14; the n2 fault of binary L: the one main had no serial slice): cases K0 to K7. The stub gets the form "P sessions on ONE card slot" (DRV_V2) and REFUSES a step of two sessions
#   and a step of a session that is not bound with the exact texts of the card backend (ink_cuda_backend.cu:1254 and :1255). K1: with the rows (INK_DPSSER=1, MSF off, 2 sessions) both sessions get tokens, no refusal, STATE group
#   sched ser 1, bind list = slot 0 for each step of request 1 then slot 1. K0 (failing first, the state at 0d3c011): with the seam giving ser 0 the same input FAILS with the box lines. K2: slice 2. K3 to K5: MSF active, P 1,
#   switch unset = row 0, no bind. K6: no policy row = a start fault with the row name. K7: each call of the core for a session that is NOT bound (admit, keep, reset) is a lazy call of the card. Needs the unit U13 (SchedPlan).
# ID3 U-E2E (RULING-ID3-UNITS.md section 3 U-E2E, ESC-ID3-HOLES.md section 2, ESC-K-ID3.md section 5): cases E1 to E6, the REAL one main with the ID-3 environment of record (STRATA_ONE_DRAFTER=dflash2, INK_MSF, INK_MSF2, INK_DF2, STRATA_ONE_SCHED=forest) and the
#   hub call of main() (DRV_HUB). The stub gets the DFlash2 object and the MSF form of the card backend (DRV_DSPARK, DRV_MSF; the lines of ink_cuda_backend.cu are in the comments of LStub: the fused step, the forest step, df2_bind_slot, df2_read_end,
#   df2_slot_ready, msf_is_resident, the no-op dpsser_bind, the park form with its 2 refusal texts). E1 (n2): BDONE, drafts above 0, the forest call with 2 requests, one df2_read_end for each read step, the read of request 2 after df2_bind_slot, STATE draft
#   forest_rounds above 0 and sched keep 2, a clean QUIT. E2 (n4, K 2): no call holds more than 2 slots. E3 (A1: 1 slot, MSF off): the fused step of one slot, capture_taps 1 in each read step, STATE draft fused_rounds above 0. E4 (ID-2): the STATE groups of
#   today. E5: the policy name and keep 2 in ONE group sched. E6: the work recorder (n 1 then 2, depth 1 at the first admit). Mutations: one in U-MAIN (2), U-FUSED, U-WRAP (2), U-WORK (2) and the hub (E5).
# TRACE-DUP (cases TD1 to TD3): the stub writes the records of the card backend with the real ink_trace.h; each device call gives ONE step record LB, a line of the core loop (with S): forest, K 2 park form, one-slot fused.
# ILOOP_MAIN_SRC (default src/inkling2/ink_main.cpp): the file under test. ILOOP_PARENT: the commit of the parent (default: the parent of the first commit that holds "#ifdef INK_ONE_LOOP" in src/inkling2).
# ILOOP_SKIP_MUTATION=1 skips the runtime mutation (the source mutations are cheap and always run). At most 2 compile jobs at one time.
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
SRC=${ILOOP_MAIN_SRC:-$S/src/inkling2/ink_main.cpp}
W=$(mktemp -d "${TMPDIR:-/tmp}/i_loop.XXXXXX")
trap 'rm -rf "$W"' EXIT
fail() { echo "FAIL I-LOOP: $*"; exit 1; }
[ -f "$SRC" ] || fail "$SRC does not exist"
INC="-I$S/src/inkling2 -I$S/src -I$S/include -I$S/tests/one/stub"
FL="-std=c++17 -O0 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-format-truncation -pthread"
CXX=${CXX:-g++}

# ---------------------------------------------------------------- the source rules (python; also used for the mutations)
cat > "$W/chk.py" <<'PY'
import re, sys
path = sys.argv[1]
lines = open(path, encoding="utf-8").read().split("\n")
def code(i):
    t = lines[i]
    j = t.find("//")
    return (t if j < 0 else t[:j]).rstrip()
def find(pat, lo=0, hi=None):
    hi = len(lines) if hi is None else hi
    return [i for i in range(lo, hi) if re.search(pat, code(i))]
def die(msg):
    print("RULE: " + msg)
    sys.exit(1)
# the function of the switch
f0 = find(r"^static int serve_one_loop\(")
if len(f0) != 1: die("serve_one_loop is not defined exactly once in %s (found %d)" % (path, len(f0)))
f0 = f0[0]
f1 = next((i for i in range(f0, len(lines)) if lines[i] == "}"), None)
if f1 is None: die("serve_one_loop has no end")
st = find(r"\bseam\.start\(", f0, f1)
sa = find(r"ink_one_hub::strict_after_load\(\)", f0, f1)
rm = find(r"\bseam\.run_main\(", f0, f1)
if len(st) != 1 or len(sa) != 1 or len(rm) != 1: die("serve_one_loop must call seam.start, strict_after_load and run_main once each (found %d %d %d)" % (len(st), len(sa), len(rm)))
if not (st[0] < sa[0] < rm[0]): die("the order in serve_one_loop must be seam.start (line %d), strict_after_load (line %d), run_main (line %d)" % (st[0] + 1, sa[0] + 1, rm[0] + 1))
bad = find(r"(\.|->)init\(|\binit\(", f0, f1)
if bad: die("serve_one_loop calls init at line %d: Seam::start replaces backend->init" % (bad[0] + 1))
ff = find(r"conv_disk_dir\(\)", f0, f1)
fg = find(r"if \(bad != nullptr\) return strata_one_fault\(", f0, f1)
sm = find(r"ink_one_seam::Seam seam;", f0, f1)
if len(ff) != 1 or len(fg) != 1 or len(sm) != 1: die("serve_one_loop must hold the flag fault (conv_disk_dir, if (bad != nullptr) return strata_one_fault) and ink_one_seam::Seam seam; once each (found %d %d %d)" % (len(ff), len(fg), len(sm)))
if not (ff[0] <= fg[0] < sm[0] < st[0]): die("the flag fault (line %d) must stand before ink_one_seam::Seam seam; (line %d) and seam.start (line %d)" % (fg[0] + 1, sm[0] + 1, st[0] + 1))
if find(r"are not served by the one main: ignored", f0, f1) or [i for i in range(f0, f1) if "ignored" in lines[i]]: die("serve_one_loop still holds the note that ignores the flags (line %d)" % (f0 + 1))
bad = find(r"\bbind\(|\bbind_keep\(|\bbind_draft\(", f0, f1)
if bad: die("serve_one_loop calls bind at line %d: the core calls it through serve_bind" % (bad[0] + 1))
bad = find(r"run_serve_loop|\bwhile\b|\bfor \(|\bfor\(|mt19937|softmax|\bSlots\b", f0, f1)
if bad: die("serve_one_loop holds a loop, a sampler or the old loop at line %d (no second wiring)" % (bad[0] + 1))
# ink_cli (renamed from main under ONE-MAIN-MODES)
m0 = find(r"^static int ink_cli\(int argc, char\*\* argv\) \{")
if len(m0) != 1: die("ink_cli is not there exactly once")
m0 = m0[0]
ap = find(r"ink_one_hub::apply\(mf, cfg\.bopts\)", m0)
mb = find(r"auto backend = make_default_backend\(cfg\.force_cpu, &cfg\.bopts\);", m0)
sw = find(r"if \(mode_serve\) return serve_one_loop\(cfg, mf, \*backend\);", m0)
bi = find(r"if \(!backend->init\(mf, cfg\.bopts, err\)\)", m0)
rl = find(r"return run_serve_loop\(cfg, mf, \*backend\);", m0)
mo = find(r"mf\.open\(cfg\.model_path", m0)
if len(ap) != 1 or len(mb) != 1 or len(sw) != 1 or len(bi) != 1 or len(rl) != 0 or len(mo) != 1:
    die("main: apply %d, make_default_backend %d, serve_one_loop %d, backend->init %d, run_serve_loop %d, mf.open %d" % (len(ap), len(mb), len(sw), len(bi), len(rl), len(mo)))
if not (mo[0] < ap[0] < mb[0] < sw[0] < bi[0]):
    die("main: the order must be mf.open (%d), apply (%d), make_default_backend (%d), serve_one_loop (%d), backend->init (%d)" % (mo[0] + 1, ap[0] + 1, mb[0] + 1, sw[0] + 1, bi[0] + 1))
lc = find(r"serve_rows_for_old_loop|serve_rows_start")
if lc: die("old serve_rows helper still in the file (line %d)" % (lc[0] + 1))
ic = find(r"^#include \"ink_one_seam\.h\"")
if len(ic) != 1: die("ink_one_seam.h must be included once (found %d)" % len(ic))
# the symbols: one define, in this file
df = find(r"^#define INK_ONE_SEAM_SYMBOLS")
if len(df) != 1: die("INK_ONE_SEAM_SYMBOLS must be defined once in %s (found %d)" % (path, len(df)))
print("RULES ok: serve_one_loop %d-%d: seam.start %d < strict_after_load %d < run_main %d; no init, no bind, no loop" % (f0 + 1, f1 + 1, st[0] + 1, sa[0] + 1, rm[0] + 1))
print("RULES ok: ink_cli %d: mf.open %d < apply %d < make_default_backend %d < serve_one_loop %d < backend->init %d" % (m0 + 1, mo[0] + 1, ap[0] + 1, mb[0] + 1, sw[0] + 1, bi[0] + 1))
print("RULES ok: INK_ONE_SEAM_SYMBOLS defined once, line %d" % (df[0] + 1))
PY

# ---------------------------------------------------------------- part 2 (first: it is cheap): the rules on the file, then the 8 mutations
python3 -I -B "$W/chk.py" "$SRC" || fail "the source rules do not hold for $SRC (a parent file has no serve_one_loop: this is the failing-first line)"
[ "$(grep -rn 'define INK_ONE_SEAM_SYMBOLS' "$S/src" | grep -v '^\s*//' | wc -l)" = 1 ] || { grep -rn 'define INK_ONE_SEAM_SYMBOLS' "$S/src"; fail "exactly one file of src must define INK_ONE_SEAM_SYMBOLS"; }
echo "SRC  INK_ONE_SEAM_SYMBOLS is defined in exactly one file of src ($(grep -rln 'define INK_ONE_SEAM_SYMBOLS' "$S/src" | sed "s|$S/||"))"
mutsrc() {   # name, python expression text -> a scratch copy; the rules must fail
    python3 -I -B - "$SRC" "$W/mut_$1.cpp" "$2" "$3" <<'PY'
import sys
s = open(sys.argv[1], encoding="utf-8").read()
old, new = sys.argv[3], sys.argv[4]
if s.count(old) != 1:
    print("the mutation text is not there exactly once: " + old)
    sys.exit(3)
open(sys.argv[2], "w", encoding="utf-8").write(s.replace(old, new))
PY
    local rc=$?
    [ "$rc" = 0 ] || fail "mutation $1: cannot build the scratch copy (rc $rc)"
    if python3 -I -B "$W/chk.py" "$W/mut_$1.cpp" > "$W/mut_$1.out" 2>&1; then fail "mutation $1 was NOT caught by the source rules"; fi
    echo "MUT  caught (source rules): $1: $(head -1 "$W/mut_$1.out" | cut -c1-110)"
}
mutsrc init-before-start "    ink_one_seam::Seam seam;" "    { std::string e0; backend.init(mf, cfg.bopts, e0); }
    ink_one_seam::Seam seam;"
mutsrc strict-removed "    ink_one_hub::strict_after_load();   // one/strictink: the same call" "    // one/strictink: the same call"
mutsrc strict-before-start "    if (seam.start(st, &why) != 0) return strata_one_fault(stderr, \"INK_SEAM\", why.c_str());
    ink_one_hub::strict_after_load();" "    ink_one_hub::strict_after_load();
    if (seam.start(st, &why) != 0) return strata_one_fault(stderr, \"INK_SEAM\", why.c_str());"
mutsrc bind-added "    return seam.run_main(" "    seam.bind(*static_cast<strata::one::serve::Keep*>(nullptr), *static_cast<strata::one::serve::Draft*>(nullptr));
    return seam.run_main("
mutsrc old-loop-kept "    ink_one_hub::strict_after_load();   // one/strictink: the same call" "    if (rc_old_loop_kept_for_the_test()) return run_serve_loop(cfg, mf, backend);
    ink_one_hub::strict_after_load();   // one/strictink: the same call"
mutsrc switch-after-init "    if (mode_serve) return serve_one_loop(cfg, mf, *backend);" "    if (mode_serve && backend->init(mf, cfg.bopts, err)) return serve_one_loop(cfg, mf, *backend);"
mutsrc flag-fault-removed "        if (bad != nullptr) return strata_one_fault(" "        if (false) return strata_one_fault("
mutsrc second-define "#define INK_ONE_SEAM_SYMBOLS 1" "#define INK_ONE_SEAM_SYMBOLS 1
#define INK_ONE_SEAM_SYMBOLS 1"

# ---------------------------------------------------------------- part 3: compile unconditionally
$CXX $FL -fsyntax-only $INC "$SRC" 2> "$W/c0.txt" || { head -30 "$W/c0.txt"; fail "ink_main.cpp does not compile"; }
echo "ON   ink_main.cpp compiles unconditionally (-fsyntax-only -Wall -Wextra -Werror)"

# ---------------------------------------------------------------- part 4: the run
M4="$W/m4"; mkdir -p "$M4"
cat > "$M4/stubs.h" <<'EOT'
// the link stubs of the host driver: no model file, no image, no card (the same stubs as I-SEAM.sh part 3). Included after ink_main.cpp.
#include "strata/core/vmm.hpp"
void strata::artifact::StrataFileReader::close() {}
bool strata::artifact::StrataFileReader::open(const std::string&, std::string& err) { err = "no model file in the host test"; return false; }
bool strata::artifact::StrataFileReader::read_section(uint32_t, std::vector<uint8_t>&, std::string& err) const { err = "no model file in the host test"; return false; }
bool strata::artifact::StrataFileReader::read_at(uint64_t, void*, size_t, std::string& err) const { err = "no model file in the host test"; return false; }
namespace strata::quant {
bool can_dequant(Type) noexcept { return false; }
bool dequant_row(Type, const void*, float*, int64_t) { return false; }
}
extern "C" {   // the image decoder of ink_vision.h: the host test has no image
const char* stbi_failure_reason(void) { return "no image in the host test"; }
void stbi_image_free(void*) {}
unsigned char* stbi_load_from_memory(const unsigned char*, int, int*, int*, int*, int) { return nullptr; }
}
namespace strata::core {   // a host build has no card; DRV_REH_POOL=1 enables in-memory VMM chunks for core pool E7
static uint64_t g_iloop_vmm_g = 1048576ull;
static uintptr_t g_iloop_vmm_base = 0x20000000ull;
static std::vector<VmmChunk> g_iloop_vmm_h;
static unsigned long long g_iloop_vmm_seq = 0;
bool vmm_available() { return std::getenv("DRV_REH_POOL") != nullptr; }
uint64_t vmm_granularity() { return std::getenv("DRV_REH_POOL") != nullptr ? g_iloop_vmm_g : 0; }
VmmChunk vmm_chunk_new() { return std::getenv("DRV_REH_POOL") != nullptr ? ++g_iloop_vmm_seq : 0; }
void vmm_chunk_free(VmmChunk) {}
bool vmm_copy_d2d(void*, const void*, uint64_t) { return false; }
bool VmmRange::reserve(uint64_t b) {
    if (std::getenv("DRV_REH_POOL") == nullptr) return false;
    h_.assign(static_cast<size_t>((b + g_iloop_vmm_g - 1) / g_iloop_vmm_g), 0);
    base_ = g_iloop_vmm_base;
    return true;
}
void VmmRange::release() { h_.clear(); base_ = 0; }
VmmChunk VmmRange::unmap(int64_t i) {
    if (i < 0 || static_cast<size_t>(i) >= h_.size() || h_[static_cast<size_t>(i)] == 0) return 0;
    VmmChunk old = h_[static_cast<size_t>(i)]; h_[static_cast<size_t>(i)] = 0; return old;
}
bool VmmRange::map_one(int64_t i, VmmChunk h) {
    if (i < 0 || static_cast<size_t>(i) >= h_.size() || h == 0) return false;
    h_[static_cast<size_t>(i)] = h; return true;
}
bool VmmRange::commit_run(int64_t, int64_t) { return std::getenv("DRV_REH_POOL") != nullptr; }
}  // namespace strata::core
EOT
cat > "$M4/drv.cpp" <<'EOT'
// I-LOOP driver: the REAL ink_main.cpp (main renamed) with the switch INK_ONE_LOOP, the REAL one main (STRATA_ONE_NO_MAIN) and a stub backend (the next token is token + 1).
#define main ink_inkling_main_unused
#include ILOOP_MAIN_FILE
#undef main
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "hold_input.hpp"   // FLAKE-FIX: the admit calls of the stub wait until each input line is in the queue of the intake (the order of the slots must not depend on the load of the host)
struct LStub : ink2::InkBackend {
    mutable std::vector<std::string> log;
    size_t bpp = 1000;
    int same_tok = -1;        // U16: the token that the stub gives each step (DRV_SAME), -1 = the toy rule token + 1
    int eff_after_init = 0;   // effective_max_ctx(): 0 before init (as the CUDA backend), this value after init (argv 2)
    bool inited = false;
    int vocab = 200058;
    // U14 I-SER (RULING-L-DPSSER.md 3 U14): the form "P sessions on ONE card slot" of the card backend (DPS-SER v2, ink_cuda_backend.cu:214-220), on with DRV_V2. It refuses with the EXACT 2 texts of the card backend
    // (:1254 and :1255) and it keeps the bound session (dpsser_bind). A call for a session that is not bound is marked with the word nb in the log (the card makes reset, alloc, free and the checkpoint restore lazy:
    // :730-732, :773-775, :936-938; a save or a rung for a session that is not bound is false: :807, :2730; snapshot and rollback bind it at once: :1158, :1169, a state move: the stub writes implicit_bind).
    bool v2 = false, msf = false;
    int dps2_n = 0, bound = 0;
    std::vector<int> ckl;   // the length of the prompt checkpoint of each session (0 = none)
    // ID3 U-E2E (RULING-ID3-UNITS.md section 3 U-E2E): the MSF form and the DFlash2 object of the card backend (DRV_DSPARK). dsp = df2_ is set (cu:2927, :2949, :3064, :3072): dspark_ready() is true and the 5 calls below act.
    // The calls write a line of the log ONLY with dsp (the cases of today see no new line). The refusals and the returns of the card backend are copied with their lines. The model of the stub is token + 1, so the tokens
    // of a fused step are the tokens of the plain pass: anchor + 1, anchor + 2, ... The ring of a slot (the DFlash2 context) is fed ONLY by a pass with capture_taps (cu:1421, :1517: the plain pass feeds the ring only with
    // the tap flag; the fused step feeds it itself); a fused step on a slot whose ring does not reach the anchor holds the root alone and gives 1 token, no draft (cu:1715).
    bool dsp = false;
    int fused_n = 3;                // DRV_FUSED_N: the tokens of a fused step with a ring that reaches the anchor (the card gives up to min(max_emit, 8), cu:1732)
    int eff_ctx = 4096;             // the context of the card backend (eff_max_ctx_): the refusal rule of the fused calls (cu:1682, :3113)
    std::vector<int> ring;          // for each slot: the position that the DFlash2 ring reaches (df2_->slot_ready(slot, pos): ring >= pos)
    int park_n = 0, park_k = 0;     // msf2_park_n_ (P) and the card slots (K): P above K and INK_MSF2 (cu:200-210)
    std::vector<int> card;          // the logical slots that are on the card, the last used at the end (msf2_card_of_ and msf2_lru_, cu:2714-2719)
    std::function<int()> probe;     // set_queue_probe (ESC-ID3-HOLES H1; the I-WRAP stub keeps it too)
    int taps_steps = 0, taps_on = 0;   // the passes that held capture_taps (case E3)
    bool on_card(int slot) const { for (int c : card) if (c == slot) return true; return false; }
    bool map_slot(int slot) {       // msf2_map (cu:2714): false = bind failed; a slot that is not on the card takes the place of the least recent one
        if (slot < 0 || slot >= park_n) return false;
        for (size_t i = 0; i < card.size(); ++i) if (card[i] == slot) { card.erase(card.begin() + static_cast<long>(i)); card.push_back(slot); return true; }
        if (static_cast<int>(card.size()) >= park_k) card.erase(card.begin());
        card.push_back(slot);
        return true;
    }
    static std::string join(const std::vector<int>& v) { std::string s; for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]); return s; }
    int ring_of(int slot) const { return slot >= 0 && static_cast<size_t>(slot) < ring.size() ? ring[static_cast<size_t>(slot)] : 0; }
    bool slot_ready_q(int slot, int pos) const {   // df2_slot_ready (cu:3063-3070)
        if (!msf || !dsp) return false;
        if (park_n > 0 && !on_card(slot)) return false;
        return ring_of(slot) >= pos;
    }
    // FLAKE-FIX: the admit path of the core calls reset, pfx_choose, pfx_restore or the checkpoint restore in the main thread while it handles the first request line. The call waits until the intake thread
    // has put each line of the input in the queue (the thread ended, or it waits in read(0) of a fifo), so the first step sees all the sessions of the input. Before the intake thread exists the call returns at once.
    void hold() const { holdin::hold_input(); }
    void note(const std::string& s) const { log.push_back(s); }
    void note_s(const std::string& s, int slot) const { log.push_back(dps2_n > 0 && slot != bound ? s + " nb" : s); }
    const char* backend_name() const noexcept override { return "loopstub"; }
    std::string device_info() const override { return "loopstub"; }
    ink2::BackendStats stats() const override { return ink2::BackendStats(); }
    bool init(const ink2::InkModelFile&, const ink2::BackendOpts& o, std::string&) override {
        note("init"); inited = true;
        eff_ctx = o.max_ctx > 0 ? o.max_ctx : 4096;
        ring.assign(static_cast<size_t>(o.parallel > 0 ? o.parallel : 1), 0);
        if (msf && dsp && ink_trace::msf2() && o.parallel > ink_trace::msf_k()) {   // cu:196-210: P above K with INK_MSF2: P logical sessions on K card slots (the park form)
            park_n = o.parallel; park_k = ink_trace::msf_k(); card.clear();
            std::fprintf(stderr, "[ink-msf2] hybrid park: %d logical sessions on %d resident card slots (0-off forest) (the stub of the host test)\n", park_n, park_k);
        }
        if (v2 && ink_trace::dpsser() && !msf && o.parallel > 1) {   // the start rule of the card backend (cu:214): all sessions on ONE card slot
            dps2_n = o.parallel; bound = 0; ckl.assign(static_cast<size_t>(dps2_n), 0);
            std::fprintf(stderr, "[ink-dpsser] v2: %d sessions on one card slot (the stub of the host test); slice %d (0 = a whole request)\n", dps2_n, ink_trace::dpsser_slice());
        }
        return true;
    }
    int effective_max_ctx() const override { return inited ? eff_after_init : 0; }
    bool msf_active() const override { return msf; }
    bool alloc_slot(int slot, int ctx, ink2::KvDtype, std::string&) override { note_s("alloc(" + std::to_string(slot) + "," + std::to_string(ctx) + ")", slot); return true; }
    void free_slot(int slot) override { if (dps2_n > 0) { note_s("free(" + std::to_string(slot) + ")", slot); if (slot >= 0 && slot < dps2_n) ckl[static_cast<size_t>(slot)] = 0; } }
    void reset_slot(int slot) override { hold(); after_first = true; note_s("reset(" + std::to_string(slot) + ")", slot);if (dps2_n > 0 && slot >= 0 && slot < dps2_n) ckl[static_cast<size_t>(slot)] = 0; if (slot >= 0 && static_cast<size_t>(slot) < ring.size()) ring[static_cast<size_t>(slot)] = 0; }
    void snapshot_slot(int slot) override { if (dps2_n > 0) { note_s("snapshot(" + std::to_string(slot) + ")", slot); if (slot != bound) { note("implicit_bind(" + std::to_string(slot) + ")"); bound = slot; } } }
    void rollback_slot(int slot, int) override { if (dps2_n > 0) { note_s("rollback(" + std::to_string(slot) + ")", slot); if (slot != bound) { note("implicit_bind(" + std::to_string(slot) + ")"); bound = slot; } } }
    bool forward_batch(const ink2::StepBatch& b, float* logits, ink2::TapCapture*, std::string& err) override {
        if (park_n > 0) {   // cu:1240-1244 (ink/msf2 park form): ONE session a step, and it must map onto a card slot
            const int s = b.slot_ids.empty() ? 0 : b.slot_ids[0];
            for (int i = 1; i < b.n_tokens; ++i) if (b.slot_ids[static_cast<size_t>(i)] != s) { err = "MSF2 park: multi-session forward_batch"; note("refused: " + err); return false; }
            if (!map_slot(s)) { err = "MSF2 park: bind failed for slot " + std::to_string(s); note("refused: " + err); return false; }
        }
        if (dsp) {   // the pass line and the ring feed (cu:1421, :1517: df2_ && capture_taps && dspark ready && (the bound slot || msf_active_))
            std::vector<int> us;
            for (int i = 0; i < b.n_tokens; ++i) { const int s = b.slot_ids[static_cast<size_t>(i)]; if (us.empty() || us.back() != s) if (std::find(us.begin(), us.end(), s) == us.end()) us.push_back(s); }
            note("fwd slots=" + join(us) + " n=" + std::to_string(b.n_tokens) + " taps=" + (b.capture_taps ? "1" : "0"));
            ++taps_steps; if (b.capture_taps) ++taps_on;
            if (b.capture_taps)
                for (int i = 0; i < b.n_tokens; ++i) {
                    const int s = b.slot_ids[static_cast<size_t>(i)];
                    if ((msf || s == bound) && s >= 0 && static_cast<size_t>(s) < ring.size()) ring[static_cast<size_t>(s)] = std::max(ring[static_cast<size_t>(s)], b.pos[static_cast<size_t>(i)] + 1);
                }
        }
        if (dps2_n > 0) {   // ink_cuda_backend.cu:1252-1255: ONE session a step, and it must be the bound session
            const int s = b.slot_ids.empty() ? 0 : b.slot_ids[0];
            for (int i = 1; i < b.n_tokens; ++i) if (b.slot_ids[static_cast<size_t>(i)] != s) { err = "DPS-SER v2: a step with two sessions"; note("refused: " + err); return false; }
            if (s < 0 || s >= dps2_n || s != bound) { err = "DPS-SER v2: no slice change for slot " + std::to_string(s); note("refused: " + err); return false; }
            note("step(" + std::to_string(s) + ")");
        }
        int row = 0;
        for (int i = 0; i < b.n_tokens; ++i) {
            if (!b.want_logits[static_cast<size_t>(i)]) continue;
            float* r = logits + static_cast<size_t>(row) * static_cast<size_t>(vocab);
            for (int k = 0; k < vocab; ++k) r[k] = 0.0f;
            r[same_tok >= 0 ? same_tok : b.token_ids[static_cast<size_t>(i)] + 1] = 10.0f;   // U16: DRV_SAME=<id> gives the same token for each step (a repeating output)
            ++row;
        }
        if (ink_trace::on())   // TRACE-DUP: the record of the card backend for this call, with the real ink_trace.h (ink_cuda_backend.cu:1565-1568 -> ink_t3 -> :2152): one T3 for each forward_batch
            ink_trace::t3(b.n_tokens == 1 ? "dec" : "read", b.n_tokens, b.n_tokens > 0 ? b.pos[0] : 0, 48, 0, 0.001, 0.0, row, 0, 0, 0, 1);
        return true;
    }
    void h1_set(bool) override {}
    bool h1_get(int, int32_t*, bool*) const override { return false; }
    void unload_model() override { note("unload"); }
    bool selfcheck(std::string&) override { return true; }
    size_t kv_bytes_per_position() const override { return bpp; }
    // ID3-REH-DIAG (box run q4-g2-id3-1-REH-20261214-101348, leg B1, refusal "free_mib":71,"need_mib":0,"reserve_mib":96): the card numbers of the box (DRV_REH=1). Before the first slot reset (before the first request runs):
    // free 395 MiB = V_clean 395 (the anchor V_T1 of leg B1, B1/fresh.err:80). After it: free 71 MiB (the free VRAM of the refusal line) and V_clean 159 MiB (395 less the 236 MiB of the slab that the first request
    // promotes, B1/fresh.err:132-133). reserve_budget is the budget of the live reserve rule of the backend, with DRV_REH_SLABS resident slabs of 236 MiB (the slabs that the work hook demotes, ID-1 n2.err:92-94).
    // No `override` on reserve_budget: a tree with no such call builds this file too (the failing-first run).
    bool reh = false; mutable bool after_first = false; int reh_slabs = 0;
    std::vector<strata_fam_expert_row> stub_rows;
    bool vram_free_mib(double* f, double* t) const override { *f = reh ? (after_first ? 71.0 : 395.0) : 12000.0; *t = 16000.0; return true; }
    bool expert_port(ExpertPort& out) override {
        if (!reh || reh_slabs <= 0) return false;
        stub_rows.clear();
        const uint64_t g = 1048576ull;
        for (int i = 0; i < reh_slabs; ++i) {
            stub_rows.push_back(strata_fam_expert_row{i, static_cast<uint64_t>(i) * g, static_cast<uint32_t>(g), 0, 0});
        }
        out.rows = stub_rows.data();
        out.n_rows = static_cast<int>(stub_rows.size());
        out.sync = []() {};
        out.h2d_reload = [](int, uint64_t, uint32_t) { return true; };
        out.publish = [this](const int*, int nev, const int*, const uint64_t*, int) {
            const_cast<LStub*>(this)->reh_slabs = std::max(0, reh_slabs - nev);
        };
        out.restore_publish = [](const int*, const uint64_t*, int) {};
        return out.ok();
    }
    bool reserve_budget(int64_t* v_clean_b, int64_t* free_b, std::vector<int64_t>* slab_b) const {
        if (!reh) return false;
        *v_clean_b = (after_first ? 159LL : 395LL) << 20; *free_b = (after_first ? 71LL : 395LL) << 20;
        slab_b->assign(static_cast<size_t>(reh_slabs), 236LL << 20);
        return true;
    }
    void dpsser_bind(int slot) override {
        if (msf) { note("msf_noop_dpsser_bind(" + std::to_string(slot) + ")"); return; }   // cu:2845: with MSF active the call returns at once (each forest slot keeps its own DF2 ring); the line has its own name: the wrap must not call it
        note("dpsser_bind(" + std::to_string(slot) + ")"); if (dps2_n > 0 && slot >= 0 && slot < dps2_n) bound = slot;
    }
    // ---- ID3 U-E2E: the calls of the DFlash2 object and of MSF (the lines are those of the header: ink_cuda_backend.cu, one function each)
    bool dspark_ready() const override { return dsp && !std::getenv("DRV_NO_DSPARK"); }
    bool df2_ready() const override { return dsp && !std::getenv("DRV_NO_DF2"); }
    void set_queue_probe(std::function<int()> p) override { probe = p; }
    bool msf_is_resident(int slot) const override { return park_n == 0 || on_card(slot); }   // cu:2945-2947
    void df2_bind_slot(int slot) override {   // cu:2948-2956: nothing without MSF or without the DFlash2 object; the park form touches the LRU of a slot on the card
        if (!msf || !dsp) return;
        if (park_n > 0) { if (!on_card(slot)) return; map_slot(slot); }
        note("df2_bind_slot(" + std::to_string(slot) + ")");
    }
    void df2_read_end(int slot, int end) override {   // cu:2926-2939
        if (!dsp) return;
        if (park_n > 0 && !on_card(slot)) return;
        if (msf ? (slot >= 0 && static_cast<size_t>(slot) < ring.size()) : slot == bound) note("df2_read_end(" + std::to_string(slot) + "," + std::to_string(end) + ")");
    }
    bool df2_slot_ready(int slot, int pos) override {   // cu:3063-3070 and ink_df2.cuh:1014-1020: the ring of the slot ends exactly at the anchor
        const bool r = msf && dsp && pos > 0 && (park_n == 0 || on_card(slot)) && ring_of(slot) == pos;
        if (dsp) note("df2_slot_ready(" + std::to_string(slot) + "," + std::to_string(pos) + ")=" + (r ? "1" : "0"));
        return r;
    }
    int dspark_spec_step_greedy(int slot, int32_t tok, int pos, int max_emit, int32_t* out, int* drafted, std::string&) override {   // cu:1657-1732
        if (!dsp) return 0;                                            // the base class: no fused step (ink_backend.h:145-156)
        if (park_n > 0 && !map_slot(slot)) return 0;                   // cu:1666-1669
        if (msf ? !(slot >= 0 && static_cast<size_t>(slot) < ring.size()) : slot != bound) return 0;   // cu:1679 (msf_solo) and :1681 (the bound slot)
        if (pos <= 0 || pos + 12 >= eff_ctx || max_emit < 1 || out == nullptr) return 0;                // cu:1682
        const bool ctx = ring_of(slot) == pos;                         // no DFlash2 context at the anchor: the root alone, one token, no draft (cu:1715)
        const int n = ctx ? std::min(std::min(max_emit, 8), fused_n) : 1;   // cu:1732: emit_cap = min(max_emit, 8)
        for (int i = 0; i < n; ++i) out[i] = tok + 1 + i;
        if (drafted != nullptr) *drafted = n - 1;
        ring[static_cast<size_t>(slot)] = pos + n;                      // the fused step feeds the ring itself
        note("dspark_spec_step_greedy(" + std::to_string(slot) + "," + std::to_string(tok) + "," + std::to_string(pos) + "," + std::to_string(max_emit) + ")=" + std::to_string(n) + " drafted=" + std::to_string(n - 1));
        if (ink_trace::on()) ink_trace::t6("tree", n, n, pos, 0.001, 0.001, 0.001, 0, 0, 0, 0);   // TRACE-DUP: the record of the card backend for this call (ink_cuda_backend.cu:1814: M = drafted + 1, the emitted tokens, the anchor)
        return n;
    }
    int msf_forest_step_greedy(const InkForestReq* reqs, int n, InkForestOut* out, std::string&) override {   // cu:3071-3159
        if (!dsp || !msf || reqs == nullptr || out == nullptr || n < 2) return 0;                          // cu:3072
        const int kl = std::min(n, std::min(park_n > 0 ? park_k : static_cast<int>(ring.size()), 4));       // cu:3076, :3103: the rows that the card takes (the card slots, at most 4)
        std::vector<int> ss;
        for (int k = 0; k < kl; ++k) {
            const InkForestReq& q = reqs[k];
            if (q.slot < 0 || static_cast<size_t>(q.slot) >= ring.size()) return 0;                          // cu:3112
            if (park_n > 0 && !on_card(q.slot)) return 0;                                                    // cu:3079
            if (q.anchor_pos <= 0 || q.anchor_pos + 12 >= eff_ctx || q.max_emit < 1) return 0;               // cu:3113
            ss.push_back(q.slot);
        }
        note("msf_forest_step_greedy(n=" + std::to_string(n) + " slots=" + join(ss) + ")");
        int K = 0;
        for (int k = 0; k < kl; ++k) {
            const InkForestReq& q = reqs[k];
            if (ring_of(q.slot) != q.anchor_pos) continue;                                                   // cu:3152: no DFlash2 tree for this slot: it does not run in the forest
            const int ne = std::min(std::min(q.max_emit, 8), fused_n);
            InkForestOut& o = out[K++];
            o.slot = q.slot; o.n_emit = ne; o.drafted = ne - 1;
            for (int i = 0; i < ne; ++i) o.emitted[i] = q.anchor_tok + 1 + i;
        }
        if (K < 2) return 0;                                                                                 // cu:3159: the caller runs one slot alone
        note("forest_ran K=" + std::to_string(K));   // TRACE-DUP: a forest call that ran (the card backend writes NO step record in this call: ink_cuda_backend.cu:3084-3281 holds no t3 and no t6)
        for (int j = 0; j < K; ++j) { ring[static_cast<size_t>(out[j].slot)] = 0; for (int k = 0; k < kl; ++k) if (reqs[k].slot == out[j].slot) ring[static_cast<size_t>(out[j].slot)] = reqs[k].anchor_pos + out[j].n_emit; }
        return K;
    }
    struct FakePark : ink2::InkBackend::ParkedState {
        int pos = 0;
        explicit FakePark(int p) : pos(p) {}
        size_t bytes() const override { return static_cast<size_t>(std::max(1, pos)) * 16; }
    };
    bool can_park() const override { return true; }
    std::unique_ptr<ParkedState> park_slot(int slot, int pos) override {
        note_s("park_slot(" + std::to_string(slot) + "," + std::to_string(pos) + ")", slot);
        if (dps2_n > 0 && slot != bound) return nullptr;
        return std::unique_ptr<ParkedState>(new FakePark(pos));
    }
    bool unpark_slot(int slot, int pos, ParkedState& st) override {
        hold();
        note_s("unpark_slot(" + std::to_string(slot) + "," + std::to_string(pos) + ")", slot);
        if (dps2_n > 0 && slot != bound) { note("implicit_bind(" + std::to_string(slot) + ")"); bound = slot; }
        auto* fp = dynamic_cast<FakePark*>(&st);
        return fp != nullptr && fp->pos == pos;
    }
    bool save_prompt_checkpoint(int slot, int len) override {   // U8: the prompt checkpoint of the core Keep
        note_s("ckpt_save(" + std::to_string(slot) + "," + std::to_string(len) + ")", slot);
        if (dps2_n > 0) { if (slot != bound) return false; ckl[static_cast<size_t>(slot)] = len; }   // cu:807: a session that is not bound saves nothing
        return true;
    }
    bool restore_prompt_checkpoint(int slot, int len) override {
        hold();
        note_s("ckpt_restore(" + std::to_string(slot) + "," + std::to_string(len) + ")", slot);
        if (dps2_n > 0) return slot >= 0 && slot < dps2_n && ckl[static_cast<size_t>(slot)] == len;   // cu:936-938 and :2435-2441: lazy for a session that is not bound; false when no checkpoint of this length
        return true;
    }
};
static LStub* g_stub = nullptr;
namespace ink2 { std::unique_ptr<InkBackend> make_cpu_backend() { return std::unique_ptr<InkBackend>(g_stub); } }
#include "stubs.h"
// argv: 1 = the file for the log of the backend calls; 2 (optional) = the effective context that the stub gives AFTER init. The context is 4096, the slots 2 (the flags of the Inkling2 main that matter here).
int main(int argc, char** argv) {
    if (argc < 2) return 64;
    ServeConfig cfg;
    cfg.model_path = "x.gguf";
    cfg.bopts.parallel = 2;
    if (const char* pp = std::getenv("DRV_P")) cfg.bopts.parallel = std::atoi(pp);   // U14: the number of sessions of the start (default 2)
    cfg.bopts.max_ctx = 4096;
    if (const char* fl = std::getenv("DRV_FLAG")) {   // case I: the old flags that binary L cannot serve
        const std::string f = fl;
        if (f == "vision") cfg.vision_path = "v.bin";
        if (f == "slot") cfg.slot_cache_bytes = 1 << 20;
        if (f == "conv") cfg.conv_cache_dir = "/x/conv";
    }
    ink2::InkModelFile mf;
    mf.m.c.vocab_unpadded = 200058; mf.m.c.vocab_padded = 201024; mf.m.c.eos_token_id = 11; mf.m.c.eot_token_id = 12;
    g_stub = new LStub();
    LStub* st = g_stub;
    st->v2 = std::getenv("DRV_V2") != nullptr;     // U14: the card form P sessions on one card slot (the stub refuses as the card backend does)
    st->msf = std::getenv("DRV_MSF") != nullptr;   // U14: msf_active() of the backend
    if (const char* sm = std::getenv("DRV_SAME")) st->same_tok = std::atoi(sm);
    st->reh = std::getenv("DRV_REH") != nullptr;   // ID3-REH-DIAG: the card numbers of the box run (see LStub::vram_free_mib)
    if (const char* sl = std::getenv("DRV_REH_SLABS")) st->reh_slabs = std::atoi(sl);
    st->dsp = std::getenv("DRV_DSPARK") != nullptr;   // ID3 U-E2E: the DFlash2 object of the card backend (dspark_ready(), the fused calls, the MSF calls)
    mf.m.dspark.present = st->dspark_ready() && !std::getenv("DRV_NO_MANIFEST");                    // the model file holds the drafter (ink_serve.h:509: use_dspark = draft_mode != off && mf.m.dspark.present && backend.dspark_ready())
    if (const char* fn = std::getenv("DRV_FUSED_N")) st->fused_n = std::atoi(fn);
    if (std::getenv("DRV_WORK") != nullptr) {   // ID3 U-E2E case E6: the recorder of one_admit::work_tracker() (the form of I-WRAP.sh T18): n and the probe value at each call of the hook
        one_admit::work_tracker().reset();
        one_admit::work_tracker().on_admit = [st](int n) { holdin::hold_input(); st->note("e2_work n=" + std::to_string(n) + " depth=" + (st->probe ? std::to_string(st->probe()) : std::string("noprobe"))); };
    }
    if (argc > 2) st->eff_after_init = std::atoi(argv[2]);
    if (std::getenv("DRV_HUB") != nullptr && !ink_one_hub::apply(mf, cfg.bopts)) return 2;   // ID3 U-E2E case E5: the call of main() (ink_main.cpp:769, before make_default_backend): the hub writes the policy name into the STATE table
    auto be = ink2::make_default_backend(false, &cfg.bopts);   // the same call as ink_main.cpp: the stub
    const int rc = serve_one_loop(cfg, mf, *be);                // the real function of the switch
    FILE* f = std::fopen(argv[1], "w");
    if (f != nullptr) { for (const std::string& l : st->log) std::fprintf(f, "%s\n", l.c_str()); std::fclose(f); }
    be.release();   // the stub was read after the run
    return rc;
}
EOT
( $CXX $FL -DINK_ONE_LOOP -DSTRATA_ONE_NO_MAIN $INC -I"$S/src/one" -c "$S/src/one/one_main.cpp" -o "$M4/om.o" 2> "$M4/om.txt" || touch "$M4/om.fail" ) &
( $CXX $FL -DINK_ONE_LOOP -DILOOP_MAIN_FILE="\"$SRC\"" $INC -I"$M4" -c "$M4/drv.cpp" -o "$M4/drv.o" 2> "$M4/drv.txt" || touch "$M4/drv.fail" ) &
wait
[ -f "$M4/om.fail" ] && { head -30 "$M4/om.txt"; fail "the build of one_main.cpp"; }
[ -f "$M4/drv.fail" ] && { head -30 "$M4/drv.txt"; fail "the build of the driver (ink_main.cpp with main renamed)"; }
$CXX -pthread "$M4/drv.o" "$M4/om.o" -o "$M4/drv" 2> "$M4/link.txt" || { head -20 "$M4/link.txt"; fail "the link of the driver"; }
[ "$(nm -C "$M4/drv" | grep -c ' T strata_one_family')" = 1 ] || fail "the binary must hold strata_one_family exactly once"
[ "$(nm -C "$M4/drv" | grep -c ' T strata_one_open_reader')" = 1 ] && [ "$(nm -C "$M4/drv" | grep -c ' T strata_one_dev_read')" = 1 ] || fail "the binary must hold the 3 seam symbols once each"
echo "RUN  the driver is built: ink_main.cpp (main renamed) + one_main.cpp (STRATA_ONE_NO_MAIN) + a stub backend; the 3 build symbols are in the binary one time each"

mkrun() {   # $1 = folder: the data files of the run (the REAL Inkling2 pair file as it is: it holds the row pair.serve.seed, U12; no append)
    mkdir -p "$1"
    printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$1/profile.txt"
    printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$1/pc.txt"
    cp "$S/data/one/pair-msi-stealth16-a1vig-ink.txt" "$1/pair.txt"
}
drive() {   # $1 = folder, $2 = the input file, the rest = environment settings (NAME=value). Sets RC, OUT, ERR, LOG.
    local f=$1 in=$2; shift 2
    RC=0
    # ID3 U-E2E: the run goes in its own folder ($f): STRATA_ONE_TRACE=1 writes the trace file 1.<pid>.jsonl into the working folder; it must not land in the tree (all paths of the run are absolute)
    ( cd "$f" && env -i STRATA_ONE_PROFILE="$f/profile.txt" STRATA_ONE_PC="$f/pc.txt" STRATA_ONE_PAIR="$f/pair.txt" STRATA_ONE_MODEL="$S/data/one/gen/ink.model-facts.txt" TMPDIR="$W" "$@" "${DRV:-$M4/drv}" "$f/log.txt" $DRVARGS < "$in" > "$f/out.txt" 2> "$f/err.txt" ) || RC=$?
    OUT=$(cat "$f/out.txt"); ERR=$(cat "$f/err.txt"); LOG=$(cat "$f/log.txt" 2> /dev/null)
}
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }
cnt() { printf '%s\n' "$1" | grep -c "^$2"; }

# A: GEN: the toy rule of the stub (token + 1; the end token is 11)
mkrun "$W/a"; printf 'GEN 6 5,6\nQUIT\n' > "$W/a/in.txt"
drive "$W/a" "$W/a/in.txt"
[ "$RC" = 0 ] || fail "A: the GEN run exit $RC: $OUT $ERR"
has "$OUT" "READY 4096" || fail "A: no READY line with the context 4096: $OUT"
for t in "T 7" "T 8" "T 9" "T 10" "T 11"; do has "$OUT" "$t" || fail "A: no line '$t': $OUT"; done
has "$OUT" "DONE" && has "$OUT" "stop" || fail "A: no DONE line with the reason stop: $OUT"
[ "$(cnt "$LOG" init)" = 1 ] || fail "A: init must run ONE time (inside seam.start), it ran $(cnt "$LOG" init) times: $LOG"
[ "$(printf '%s\n' "$LOG" | head -1)" = init ] || fail "A: the first backend call must be init: $LOG"
has "$LOG" "alloc(0,4096)" && has "$LOG" "alloc(1,4096)" || fail "A: the 2 slots were not allocated with the context 4096: $LOG"
has "$ERR" '"via":"one"' && has "$ERR" '"max_slots":"2"' && has "$ERR" '"max_ctx":"4096"' || fail "A: the STATE line does not show the one main with 2 slots and the context 4096: $ERR"
# the line that the kit reads (b3a_gate.py pair_info: re.search(r"kv_dtype=(\w+)", leg.log + the .err files)): ONE line [ink-seam] kv_dtype=<fp16|fp8|k8v8|k8v4> on stderr (U8, ILOOP-GROUP-r0-opus 1 (h))
[ "$(printf '%s\n' "$ERR" | grep -c '^\[ink-seam\] kv_dtype=')" = 1 ] || fail "A: stderr must hold ONE [ink-seam] kv_dtype= line: $ERR"
KVP=$(printf '%s' "$ERR" | python3 -I -c 'import re,sys; m = re.search(r"kv_dtype=(\w+)", sys.stdin.read()); print(m.group(1) if m else "NONE")')
[ "$KVP" = fp16 ] || fail "A: the pattern of pair_info (kv_dtype=(\\w+)) gives '$KVP' on stderr, the stub backend gives fp16: $ERR"
echo "RUN  A: GEN is answered by the one main: READY 4096, T 7..11, DONE stop; init ran one time and it was the first backend call (inside seam.start); 2 slots of 4096; STATE via one"
# B: two BGEN, one for each slot
mkrun "$W/b"; printf 'BGEN 0 2 slot_read=1 3\nBGEN 1 2 slot_read=1 4\nQUIT\n' > "$W/b/in.txt"
drive "$W/b" "$W/b/in.txt"
[ "$RC" = 0 ] || fail "B: the BGEN run exit $RC: $OUT $ERR"
for t in "BT 0 4" "BT 0 5" "BT 1 5" "BT 1 6" "BDONE 0" "BDONE 1"; do has "$OUT" "$t" || fail "B: no line '$t': $OUT"; done
echo "RUN  B: BGEN on 2 slots is answered: BT 0 4, BT 0 5, BT 1 5, BT 1 6, BDONE 0, BDONE 1"
# C: no STRATA_ONE_MODEL: exit 2, one fault line, no init
mkrun "$W/c"; printf 'QUIT\n' > "$W/c/in.txt"
RC=0; env -i STRATA_ONE_PROFILE="$W/c/profile.txt" STRATA_ONE_PC="$W/c/pc.txt" STRATA_ONE_PAIR="$W/c/pair.txt" TMPDIR="$W" "$M4/drv" "$W/c/log.txt" < "$W/c/in.txt" > "$W/c/out.txt" 2> "$W/c/err.txt" || RC=$?
ERR=$(cat "$W/c/err.txt"); LOG=$(cat "$W/c/log.txt" 2> /dev/null)
[ "$RC" = 2 ] && has "$ERR" "[one-fault] INK_SEAM" && has "$ERR" "STRATA_ONE_MODEL" || fail "C: no STRATA_ONE_MODEL: exit $RC must be 2 with one [one-fault] INK_SEAM line naming STRATA_ONE_MODEL: $ERR"
[ "$(printf '%s\n' "$ERR" | grep -c '^\[one-fault\]')" = 1 ] || fail "C: more than one fault line: $ERR"
[ "$(cnt "$LOG" init)" = 0 ] || fail "C: init ran before the fault: $LOG"
echo "RUN  C: no STRATA_ONE_MODEL: exit 2, ONE [one-fault] INK_SEAM line, no init"
# D: a serve row missing: exit 2, the row name, no init (seam.start reads the rows before the backend)
mkrun "$W/d"; grep -v '^pair\.serve\.top_k_cap ' "$W/d/pair.txt" > "$W/d/p.tmp"; mv "$W/d/p.tmp" "$W/d/pair.txt"; printf 'QUIT\n' > "$W/d/in.txt"
drive "$W/d" "$W/d/in.txt"
[ "$RC" = 2 ] && has "$ERR" "pair.serve.top_k_cap" || fail "D: a serve row missing: exit $RC must be 2 and name pair.serve.top_k_cap: $ERR"
[ "$(cnt "$LOG" init)" = 0 ] || fail "D: init ran before the fault: $LOG"
echo "RUN  D: a pair file without pair.serve.top_k_cap: exit 2, the row name, no init"
# D2 (U12 SEED-ROW, box rehearsal of 11 Dec 2026 21:06): the REAL pair file holds the row pair.serve.seed ONE time with the value of the old binary (ink_serve.h:634: 20261121); case A runs on it with no append.
# Failing-first: a copy of the real file WITHOUT the row stops with exit 2, a fault line that names pair.serve.seed, and no init.
[ "$(grep -c '^pair\.serve\.seed ' "$S/data/one/pair-msi-stealth16-a1vig-ink.txt")" = 1 ] && grep -q '^pair\.serve\.seed 20261121$' "$S/data/one/pair-msi-stealth16-a1vig-ink.txt" || fail "D2: the real pair file must hold the row 'pair.serve.seed 20261121' one time (U12)"
mkrun "$W/d2"; grep -v '^pair\.serve\.seed ' "$W/d2/pair.txt" > "$W/d2/p.tmp"; mv "$W/d2/p.tmp" "$W/d2/pair.txt"; printf 'QUIT\n' > "$W/d2/in.txt"
drive "$W/d2" "$W/d2/in.txt"
[ "$RC" = 2 ] && has "$ERR" "[one-fault]" && has "$ERR" "pair.serve.seed" || fail "D2: the real pair file without pair.serve.seed: exit $RC must be 2 with a fault line that names pair.serve.seed: $ERR"
[ "$(cnt "$LOG" init)" = 0 ] || fail "D2: init ran before the fault: $LOG"
echo "RUN  D2: the real pair file holds pair.serve.seed 20261121 one time; a copy without the row: exit 2, a fault line with the row name, no init"
# D3 (U16 ANTI-LOOP-ROW, ID3-REST-r0.md H2, row S56): the old binary has the repetition test ON (ServeConfig::anti_loop = true, ink_serve.h:486; tests at :1342, :1431, :1498, :1695; only --no-anti-loop turns it off, ink_main.cpp:683-684).
# The one main reads the optional row pair.serve.anti_loop (one_main.cpp:132, :366; no row = 0 = OFF) and Step::loop_hit (core/one_serve_step.hpp:152) tests it. The stub gives the SAME token for each step (DRV_SAME=7, not the end token 11 or 12).
# The test needs loop_min_len (96) tokens: the period 1 needs 24 repeats (pair.serve.loop_short_reps), so the request ends at token 96 with the reason stop, not at max_new 200 (length).
# Failing-first (the state at 90412e1: the real file has no row): BDONE ... length. The mutation: a copy of the real file with the row at 0 ends length; a copy without the row ends length.
[ "$(grep -c '^pair\.serve\.anti_loop ' "$S/data/one/pair-msi-stealth16-a1vig-ink.txt")" = 1 ] && grep -q '^pair\.serve\.anti_loop 1$' "$S/data/one/pair-msi-stealth16-a1vig-ink.txt" || fail "D3: the real pair file must hold the row 'pair.serve.anti_loop 1' one time (U16)"
mkrun "$W/d3"; printf 'BGEN 0 200 slot_read=1 3\nQUIT\n' > "$W/d3/in.txt"
drive "$W/d3" "$W/d3/in.txt" DRV_SAME=7
[ "$RC" = 0 ] || fail "D3: the run with the row 1 exit $RC: $OUT $ERR"
[ "$(cnt "$OUT" 'BT 0 7')" = 96 ] || fail "D3: the row 1 must stop the request after 96 equal tokens ($(cnt "$OUT" 'BT 0 7') BT lines): $OUT"
printf '%s\n' "$OUT" | grep -q '^BDONE 0 96 stop ' || fail "D3: the row 1 must give 'BDONE 0 96 stop' (the old rule: hit_loop = stop, ink_serve.h:1695): $OUT"
printf 'GEN 200 5,6\nQUIT\n' > "$W/d3/in2.txt"
drive "$W/d3" "$W/d3/in2.txt" DRV_SAME=7
printf '%s\n' "$OUT" | grep -q '^DONE 96 .* stop ' || fail "D3: GEN with the row 1 must give 'DONE 96 ... stop': $OUT"
mkrun "$W/d3z"; sed -i 's/^pair\.serve\.anti_loop 1$/pair.serve.anti_loop 0/' "$W/d3z/pair.txt"; grep -q '^pair\.serve\.anti_loop 0$' "$W/d3z/pair.txt" || fail "D3: the mutation did not set the row to 0"
drive "$W/d3z" "$W/d3/in.txt" DRV_SAME=7
[ "$RC" = 0 ] || fail "D3: the run with the row 0 exit $RC: $OUT $ERR"
printf '%s\n' "$OUT" | grep -q '^BDONE 0 200 length ' || fail "D3: the mutation (row 0) must give 'BDONE 0 200 length': $OUT"
mkrun "$W/d3n"; grep -v '^pair\.serve\.anti_loop ' "$W/d3n/pair.txt" > "$W/d3n/p.tmp"; mv "$W/d3n/p.tmp" "$W/d3n/pair.txt"
drive "$W/d3n" "$W/d3/in.txt" DRV_SAME=7
printf '%s\n' "$OUT" | grep -q '^BDONE 0 200 length ' || fail "D3: a file with no row must give 'BDONE 0 200 length' (no row = 0): $OUT"
echo "RUN  D3: the real pair file holds pair.serve.anti_loop 1 one time; a request with the same token each step ends BDONE 0 96 stop (GEN: DONE 96 stop); a copy with the row at 0 and a copy with no row end BDONE 0 200 length"
# E (U6, RULING-ILOOP-FINDINGS 3.2 item 1): the read chunk is the pair row pair.serve.read_chunk (512); no row = m.reserve.m_forest_cap (32); the switch wins
mkrun "$W/e1"; printf 'QUIT\n' > "$W/e1/in.txt"; drive "$W/e1" "$W/e1/in.txt"
[ "$RC" = 0 ] && has "$ERR" '"chunk":"512"' || fail "E1: with NO switch and the real pair file the chunk of the STATE line must be 512: $RC $ERR"
has "$OUT" "INFO engine=one family=" && has "$OUT" " slots=2 chunk=512 drafting=off" || fail "E1: the INFO line must hold slots=2 chunk=512 drafting=off: $OUT"
mkrun "$W/e2"; grep -v '^pair\.serve\.read_chunk ' "$W/e2/pair.txt" > "$W/e2/p.tmp"; mv "$W/e2/p.tmp" "$W/e2/pair.txt"; printf 'QUIT\n' > "$W/e2/in.txt"; drive "$W/e2" "$W/e2/in.txt"
[ "$RC" = 0 ] && has "$ERR" '"chunk":"32"' || fail "E2: with the row removed the chunk must be 32 (m.reserve.m_forest_cap): $RC $ERR"
mkrun "$W/e3"; printf 'QUIT\n' > "$W/e3/in.txt"; drive "$W/e3" "$W/e3/in.txt" STRATA_ONE_READ_CHUNK=64
[ "$RC" = 0 ] && has "$ERR" '"chunk":"64"' || fail "E3: STRATA_ONE_READ_CHUNK=64 must win over the row: $RC $ERR"
echo "RUN  E: chunk 512 from the pair row with no switch (STATE and the INFO line 'slots=2 chunk=512 drafting=off'); 32 with the row removed; STRATA_ONE_READ_CHUNK=64 wins"
# F: the 4 pair rows of RULING-ISEAM-HOLES.md 3.2 reach the backend: one pfx_rung call at position 512
for r in 'pair.serve.card_tok 0' 'pair.keep.pfx_step 512' 'pair.keep.pfx_rungs 16' 'pair.keep.pfx_tail 2'; do
    grep -Eq "^${r% *}[[:space:]]+${r#* }([[:space:]]|\$)" "$S/data/one/pair-msi-stealth16-a1vig-ink.txt" || fail "F: the pair file holds no row '$r' (unit U2b writes the 4 rows, RULING-ISEAM-HOLES.md 3.2)"
done
IDS=$(python3 -c 'print(",".join(str(i) for i in range(1, 601)))')
mkrun "$W/f"; printf 'GEN 2 %s\nQUIT\n' "$IDS" > "$W/f/in.txt"
drive "$W/f" "$W/f/in.txt"
[ "$RC" = 0 ] || fail "F: the long prompt run exit $RC: $ERR"
[ "$(cnt "$LOG" 'park_slot')" = 1 ] && has "$LOG" "park_slot(0,512)" || fail "F: one park_slot call at position 512 was expected (prompt 600, chunk 512, pfx_step 512): $(printf '%s\n' "$LOG" | grep park_slot)"
has "$OUT" "DONE" || fail "F: no DONE line: $OUT"
echo "RUN  F: a prompt of 600 tokens with the pair rows gives ONE park_slot call, at position 512 (slot 0), and the request ends with DONE"

# J (U8 SEAM-ROWS, ILOOP-GROUP-r0-opus F1 and F2): the 2 Keep rows of the old binary. The prompt checkpoint is saved at the backend when the prompt is at least pair.keep.ckpt_min_prompt (16, the literal of
# ink_serve.h:780) long; an ABSENT row = no checkpoint (ckpt_min_prompt 0 = off, core one_serve_keep.hpp:588). The old rule saves at the position prompt_len - 1.
for r in 'pair.keep.ckpt_min_prompt 16' 'pair.keep.max_defer 64'; do
    grep -Eq "^${r% *}[[:space:]]+${r#* }([[:space:]]|\$)" "$S/data/one/pair-msi-stealth16-a1vig-ink.txt" || fail "J: the pair file holds no row '$r' (unit U8, ILOOP-GROUP-r0-opus F1 and F2)"
done
ckpt_saves() {   # $1 = the folder of the data files, $2 = the number of tokens of the prompt; sets NSAVE = the number of ckpt_save calls (the log of the backend is in LOG; no subshell, so LOG stays)
    local ids; ids=$(python3 -c 'import sys; print(",".join(str(i) for i in range(1, int(sys.argv[1]) + 1)))' "$2")
    printf 'GEN 2 %s\nQUIT\n' "$ids" > "$1/in.txt"
    drive "$1" "$1/in.txt"
    [ "$RC" = 0 ] || fail "J: the run with a prompt of $2 tokens: exit $RC: $ERR"
    has "$OUT" "DONE" || fail "J: no DONE line (prompt of $2 tokens): $OUT"
    NSAVE=$(cnt "$LOG" 'ckpt_save')
}
mkrun "$W/j16"; ckpt_saves "$W/j16" 16; n=$NSAVE
[ "$n" = 1 ] && has "$LOG" "ckpt_save(0,15)" || fail "J: a prompt of 16 tokens (the row is 16) must give ONE ckpt_save(0,15) call at the backend: n=$n $(printf '%s\n' "$LOG" | grep ckpt)"
mkrun "$W/j15"; ckpt_saves "$W/j15" 15; n=$NSAVE
[ "$n" = 0 ] || fail "J: a prompt of 15 tokens is below the row 16: no ckpt_save call, got $n"
mkrun "$W/j600"; ckpt_saves "$W/j600" 600; n=$NSAVE
[ "$n" = 1 ] && has "$LOG" "ckpt_save(0,599)" || fail "J: a prompt of 600 tokens must give ONE ckpt_save(0,599) call at the backend: n=$n $(printf '%s\n' "$LOG" | grep ckpt)"
# the row removed (absent = off): no ckpt_save call for the same prompt. This is also the mutation: the check of the 600 tokens fails on the file without the row.
mkrun "$W/jno"; grep -v '^pair\.keep\.ckpt_min_prompt ' "$W/jno/pair.txt" > "$W/jno/p.tmp"; mv "$W/jno/p.tmp" "$W/jno/pair.txt"
ckpt_saves "$W/jno" 600; n=$NSAVE
[ "$n" = 0 ] || fail "J: with NO row pair.keep.ckpt_min_prompt the backend must get no ckpt_save call (absent = off), got $n"
echo "RUN  J: the pair row pair.keep.ckpt_min_prompt 16: a prompt of 16 tokens gives ONE ckpt_save(0,15) at the backend, 15 tokens give none, 600 tokens give ckpt_save(0,599); the row removed gives 0 calls"
[ "$n" != 1 ] && echo "MUT  caught (case J): the pair file without the row gives $n ckpt_save calls (the check of the 600 tokens wants 1)"

# J2 (U9 CKPT-REUSE; gap U8-A of KITG2-r0-opus.md section 1 and open item 1 of ILOOP-U8-r0.md): the SECOND request reuses the saved checkpoint. The first request of 600 tokens saves the checkpoint at 599 (case J).
# The second request has the same 600 tokens and a tail of 40 other tokens. The core (one_serve_keep.hpp:422-426) takes the checkpoint only if the saved prefix (599 tokens) is a prefix of the new prompt
# (strata_pfx_common == the length of the saved prefix) and is shorter than the new prompt. Then it calls the family restore (one_serve_keep.hpp:455-458, how = "ckpt"): the wrap calls
# restore_prompt_checkpoint(slot,599) of the backend (ink_one_port.h:364). The answer shows the line "RESUME 599" and the field `reused` of the DONE line (one_proto.hpp:192, line_done at :195: the 8th value
# after the word DONE = the 9th word of the line) = 599. The core sets that field from Req::reused_tokens (one_serve_step.hpp:204 and :410).
# A GEN line while a request runs gets "ERR BGEN: slot 0 is busy": the second line is sent when the first DONE line is in the output (a fifo and a feeder).
rng() { python3 -c 'import sys; print(",".join(str(i) for i in range(int(sys.argv[1]), int(sys.argv[2]) + 1)))' "$1" "$2"; }
two_req() {   # $1 = the folder of the data files (mkrun done), $2 = the ids of request 1, $3 = the ids of request 2. Sets RC, OUT, ERR, LOG, DONES (the DONE lines of the 2 requests)
    mkfifo "$1/in.fifo"
    ( printf 'GEN 2 %s\n' "$2"; for _k in $(seq 1 300); do grep -q '^DONE ' "$1/out.txt" 2> /dev/null && break; sleep 0.1; done; printf 'GEN 2 %s\nQUIT\n' "$3" ) > "$1/in.fifo" &
    local fp=$!
    drive "$1" "$1/in.fifo"
    kill "$fp" 2> /dev/null; wait "$fp" 2> /dev/null
    DONES=$(printf '%s\n' "$OUT" | grep '^DONE ')
}
done_field() { printf '%s\n' "$DONES" | awk -v r="$1" -v f="$2" 'NR == r { print $f }'; }   # $1 = the number of the request (1 or 2), $2 = the word of the DONE line (3 = prompt_len, 9 = reused)
J2WHY=""
ckpt_reuse_check() {   # after two_req: 0 = the second request reused the checkpoint of 599 tokens; 1 = it did not (J2WHY says what failed)
    J2WHY=""
    [ "$RC" = 0 ] || { J2WHY="exit $RC: $ERR"; return 1; }
    [ "$(printf '%s\n' "$DONES" | grep -c .)" = 2 ] || { J2WHY="2 DONE lines were expected: $OUT"; return 1; }
    [ "$(cnt "$LOG" 'ckpt_restore')" = 1 ] && has "$LOG" "ckpt_restore(0,599)" || { J2WHY="the backend must see ckpt_restore(0,599) ONE time: $(printf '%s\n' "$LOG" | grep ckpt)"; return 1; }
    has "$OUT" "RESUME 599" || { J2WHY="no RESUME 599 line: $OUT"; return 1; }
    [ "$(done_field 1 9)" = 0 ] && [ "$(done_field 2 3)" = 640 ] && [ "$(done_field 2 9)" = 599 ] || { J2WHY="the field reused of the DONE lines must be 0 and 599 (prompt_len 640): $DONES"; return 1; }
    return 0
}
# the positive: the same 600 tokens and a tail of 40 other tokens (9001..9040: not the tokens that the stub generated, so the slot prefix of the first request does not win)
mkrun "$W/j2a"; two_req "$W/j2a" "$(rng 1 600)" "$(rng 1 600),$(rng 9001 9040)"
ckpt_reuse_check || fail "J2: the second request (the 600 tokens of the first + 40 more) did not reuse the checkpoint: $J2WHY"
has "$LOG" "ckpt_save(0,639)" || fail "J2: the second request must save its own checkpoint at 639: $(printf '%s\n' "$LOG" | grep ckpt)"
echo "RUN  J2: request 2 = the 600 tokens of request 1 + 40 more: the backend sees ckpt_save(0,599), then ckpt_restore(0,599) ONE time; the answer holds RESUME 599 and DONE ... reused=599 (request 1: reused=0); the new checkpoint is saved at 639"
# the negative: a prompt of the same length 640 that shares only the first 300 tokens. The saved prefix (599 tokens) is not a prefix of it, so the core takes NO checkpoint: there is no use of a shorter match
# (the image is saved at 599 only: one_serve_keep.hpp:425 wants strata_pfx_common == the prefix length). The slot is reset (r == 0 gives reset_slot, one_serve_keep.hpp:462-464): reused 0, the prompt is read from 0.
mkrun "$W/j2b"; two_req "$W/j2b" "$(rng 1 600)" "$(rng 1 300),$(rng 9001 9340)"
[ "$RC" = 0 ] && [ "$(cnt "$LOG" 'ckpt_restore')" = 0 ] && ! has "$OUT" "RESUME" || fail "J2: a prompt that shares only 300 tokens must give NO restore and no RESUME line: rc $RC $(printf '%s\n' "$LOG" | grep ckpt) $OUT"
[ "$(done_field 2 3)" = 640 ] && [ "$(done_field 2 9)" = 0 ] || fail "J2: a prompt that shares only 300 tokens must give reused=0 (prompt_len 640): $DONES"
[ "$(cnt "$LOG" 'reset(0)')" = 2 ] && has "$LOG" "ckpt_save(0,639)" || fail "J2: the slot must be reset for the request 2 (2 reset(0) calls) and the new checkpoint saved at 639: $(printf '%s\n' "$LOG" | grep 'reset\|ckpt')"
echo "RUN  J2: a prompt that shares only 300 tokens gives NO ckpt_restore and no RESUME line, reused=0, the slot is reset (2 reset(0) calls), the new checkpoint is saved at 639 (the core uses a checkpoint only when its whole prefix matches)"
# the slot prefix wins: the second prompt holds the tokens that the first request generated (the stub gives token + 1: 601 and 602, the slot holds 600 + 601). full_match (601) is longer than ckpt_match (599):
# the core keeps the rows in the slot (one_serve_keep.hpp:452, how = "full") and does NOT call the restore: RESUME 601, reused=601.
mkrun "$W/j2c"; two_req "$W/j2c" "$(rng 1 600)" "$(rng 1 602),$(rng 9001 9040)"
[ "$RC" = 0 ] && [ "$(cnt "$LOG" 'ckpt_restore')" = 0 ] && has "$OUT" "RESUME 601" && [ "$(done_field 2 9)" = 601 ] || fail "J2: a prompt that holds the generated tokens must reuse the slot prefix (RESUME 601, reused=601) and call no restore: rc $RC $(printf '%s\n' "$LOG" | grep ckpt) $DONES"
echo "RUN  J2: a prompt that holds the 2 generated tokens reuses the slot prefix (RESUME 601, reused=601) and calls no restore (a longer slot prefix wins over the checkpoint)"
# the mutation (data): the row pair.keep.ckpt_min_prompt removed = no checkpoint was saved = no restore: the check of the positive case must FAIL
mkrun "$W/j2m"; grep -v '^pair\.keep\.ckpt_min_prompt ' "$W/j2m/pair.txt" > "$W/j2m/p.tmp"; mv "$W/j2m/p.tmp" "$W/j2m/pair.txt"
two_req "$W/j2m" "$(rng 1 600)" "$(rng 1 600),$(rng 9001 9040)"
if ckpt_reuse_check; then fail "J2: the mutation (the row pair.keep.ckpt_min_prompt removed) was NOT caught by the check of the restore"; fi
echo "MUT  caught (case J2): the pair file without the row gives no restore: $(printf %s "$J2WHY" | tr "\n" " ")" | cut -c1-230

# J3 (U9; the row pair.keep.max_defer 64): the core uses it ONLY while a drafter or model swap drains (Keep::defer, one_serve_keep.hpp:631-634: a request line is queued while q.size() < max_defer, else "ERR busy: ... swap draining").
# A host run of that path needs a swap: begin_swap_drafter reads a DFlash2 safetensors file and its SHA-256 (ink_swapdr.h:137 and :146) and begin_swap_model reads a model file: the host has neither. The behaviour of the core
# is tested by e2/KEEP.sh:675-680 (max_defer 2: 2 lines wait, the third gets "ERR busy: drafter swap draining"), and the value 64 and the name by Q-DATA.sh and I-SEAM.sh. What is left is the chain row -> core, which is
# position based in one_main.cpp (the enum R_* and the table kRows have the same order). A source check: R_MAX_DEFER and R_CKPT_MIN stand at the table position of their row name, and the Keep config takes them.
cat > "$W/rows.py" <<'PY'
import re, sys
path = sys.argv[1]
s = open(path, encoding="utf-8").read()
m = re.search(r"enum \{(.*?)R_N\s*\};", s, re.S)
if not m: print("RULE: no enum with R_N in " + path); sys.exit(1)
names = re.findall(r"\bR_[A-Z0-9_]+", m.group(1))
t = re.search(r"const RowSpec kRows\[R_N\] = \{(.*?)\n\};", s, re.S)
if not t: print("RULE: no table kRows in " + path); sys.exit(1)
keys = re.findall(r'^\s*\{"([^"]+)",', t.group(1), re.M)
if len(keys) != len(names): print("RULE: the enum has %d names and the table kRows has %d rows" % (len(names), len(keys))); sys.exit(1)
want = {"R_MAX_DEFER": "pair.keep.max_defer", "R_CKPT_MIN": "pair.keep.ckpt_min_prompt", "R_PFX_STEP": "pair.keep.pfx_step", "R_PFX_RUNGS": "pair.keep.pfx_rungs", "R_PFX_TAIL": "pair.keep.pfx_tail"}
for n, k in want.items():
    if n not in names: print("RULE: the enum has no " + n); sys.exit(1)
    if keys[names.index(n)] != k: print("RULE: %s is at the table position %d whose row is %s, not %s" % (n, names.index(n), keys[names.index(n)], k)); sys.exit(1)
for field, n in (("max_defer", "R_MAX_DEFER"), ("ckpt_min_prompt", "R_CKPT_MIN")):
    if len(re.findall(r"kcfg\.%s = \(\w+\) R\.n\(%s\);" % (field, n), s)) != 1: print("RULE: kcfg.%s must be set once from R.n(%s)" % (field, n)); sys.exit(1)
if len(re.findall(r"keep\.init\(kcfg, &why\)", s)) != 1: print("RULE: keep.init(kcfg, &why) must stand once"); sys.exit(1)
print("RULES ok: R_MAX_DEFER = table position %d (%s), R_CKPT_MIN = %d (%s); kcfg takes both; keep.init(kcfg)" % (names.index("R_MAX_DEFER"), keys[names.index("R_MAX_DEFER")], names.index("R_CKPT_MIN"), keys[names.index("R_CKPT_MIN")]))
PY
ONEMAIN="$S/src/one/one_main.cpp"
python3 -I -B "$W/rows.py" "$ONEMAIN" > "$W/rows.out" 2>&1 || { cat "$W/rows.out"; fail "J3: the rows of the keeper in $ONEMAIN do not hold"; }
python3 -I -B - "$ONEMAIN" "$W/mut_rows.cpp" <<'PY' || fail "J3: cannot build the mutation of the table"
import sys
s = open(sys.argv[1], encoding="utf-8").read()
a, b = '{"pair.keep.max_defer", ', '{"pair.keep.pfx_tail", '
assert s.count(a) == 1 and s.count(b) == 1
s = s.replace(a, "@@A@@").replace(b, a).replace("@@A@@", b)
open(sys.argv[2], "w", encoding="utf-8").write(s)
PY
if python3 -I -B "$W/rows.py" "$W/mut_rows.cpp" > "$W/rows_m.out" 2>&1; then fail "J3: the mutation (the rows max_defer and pfx_tail swapped in the table) was NOT caught"; fi
echo "SRC  J3: $(sed 's/^RULES ok: //' "$W/rows.out"); the behaviour of max_defer needs a swap file (ink_swapdr.h:137,146), so the core is tested by KEEP.sh:675-680 and the chain here"
echo "MUT  caught (case J3): the table rows max_defer and pfx_tail swapped: $(head -1 "$W/rows_m.out" | cut -c1-150)"

# K (U14 I-SER, RULING-L-DPSSER.md section 3 U14 and section 4): the serial slice of the one main with a stub backend that REFUSES as the card backend does (DRV_V2 = the form "P sessions on ONE card slot",
# ink_cuda_backend.cu:214-220; the 2 refusal texts of :1254 and :1255) and the REAL one main (one_main.cpp, SchedPlan of unit U13) and the REAL ink_main.cpp path (serve_one_loop, Seam::start, Seam::run_main).
# The seam gives the 2 rows pair.sched.ser and pair.sched.ser_slice (sched_rows_from, write_pair_overlay): ser 1 only when the old test holds (INK_DPSSER=1, backend MSF off, P above 1).
sched_state() {   # $1 = the stderr text; prints "ser steps slices parked" of the STATE group sched, or NONE. ID3 K3: with the row pair.sched.keep the group holds 3 more keys (one_main.cpp STATE writer, ID3-U-MAIN-r0.md 7); they are read by sched_keep
    printf '%s' "$1" | python3 -I -c 'import re,sys; m = re.search(r"\"sched\":\{\"via\":\"one\",\"ser\":\"(\d+)\",\"steps\":\"(\d+)\",\"slices\":\"(\d+)\",\"parked\":\"(\d+)\"(?:,\"keep\":\"\d+\",\"keep_cuts\":\"\d+\",\"read_first\":\"\d+\")?\}", sys.stdin.read()); print(" ".join(m.groups()) if m else "NONE")'
}
sched_keep() {   # $1 = the stderr text; prints "keep keep_cuts read_first" of the STATE group sched, or NONE (the group has no key keep: the row pair.sched.keep is absent)
    printf '%s' "$1" | python3 -I -c 'import re,sys; m = re.search(r"\"sched\":\{\"via\":\"one\",\"ser\":\"\d+\",\"steps\":\"\d+\",\"slices\":\"\d+\",\"parked\":\"\d+\",\"keep\":\"(\d+)\",\"keep_cuts\":\"(\d+)\",\"read_first\":\"(\d+)\"\}", sys.stdin.read()); print(" ".join(m.groups()) if m else "NONE")'
}
bind_seq() { printf '%s\n' "$1" | sed -n 's/^dpsser_bind(\([0-9]*\))$/\1/p' | tr '\n' ' ' | sed 's/ $//'; }
step_seq() { printf '%s\n' "$1" | sed -n 's/^step(\([0-9]*\))$/\1/p' | tr '\n' ' ' | sed 's/ $//'; }
kids() { python3 -c 'import sys; print(",".join(str(i) for i in range(int(sys.argv[1]), int(sys.argv[2]) + 1)))' "$1" "$2"; }
two_bgen() {   # $1 = the folder (mkrun done); the rest = the environment of the run. Two sessions, 5 new tokens each (the stub gives token + 1: 4..8 for the prompt 3, 21..25 for the prompt 20). Sets RC, OUT, ERR, LOG.
    local f=$1; shift
    printf 'BGEN 0 5 slot_read=1 3\nBGEN 1 5 slot_read=1 20\nQUIT\n' > "$f/in.txt"
    drive "$f" "$f/in.txt" "$@"
}
both_done() {   # the run ended clean: exit 0, both requests got 5 tokens and BDONE, no ERR line
    [ "$RC" = 0 ] || return 1
    has "$OUT" "BDONE 0 5 length" && has "$OUT" "BDONE 1 5 length" || return 1
    [ "$(printf '%s\n' "$OUT" | grep -c '^BT 0 ')" = 5 ] && [ "$(printf '%s\n' "$OUT" | grep -c '^BT 1 ')" = 5 ] || return 1
    printf '%s\n' "$OUT" | grep -q '^ERR' && return 1
    return 0
}
# the 2 data rows are in the real pair file, ONE time each, with CARRIED comments (the end rule of Q-DATA.sh holds the same; here the run needs them)
for r in 'pair.sched.ser 1' 'pair.sched.ser_slice 0'; do
    [ "$(grep -c "^$r\$" "$S/data/one/pair-msi-stealth16-a1vig-ink.txt")" = 1 ] || fail "K: the real pair file must hold the row '$r' one time (U14)"
done
# K1 the rows on: INK_DPSSER=1, backend MSF off, 2 sessions: the stub is in the one-slot form; the run completes
mkrun "$W/k1"; two_bgen "$W/k1" INK_DPSSER=1 DRV_V2=1
has "$ERR" "[ink-dpsser] v2: 2 sessions on one card slot" || fail "K1: the stub is not in the one-slot form (the precondition of the case): $ERR"
both_done || fail "K1: with the rows the run must complete (both sessions get 5 tokens, BDONE, exit 0, no ERR): rc $RC $OUT $ERR"
! has "$LOG" "refused:" && ! has "$ERR" "DPS-SER v2" || fail "K1: the backend refused a step although the rows are on: $(printf '%s\n' "$LOG" | grep refused) $ERR"
[ "$(sched_state "$ERR")" = "1 10 2 5" ] || fail "K1: the STATE group sched must be 'ser 1, steps 10, slices 2, parked 5' (2 sessions x 5 steps; the old slices: 0 then 1): $(sched_state "$ERR") in $ERR"
[ "$(bind_seq "$LOG")" = "0 0 0 0 0 1 1 1 1 1" ] && [ "$(step_seq "$LOG")" = "0 0 0 0 0 1 1 1 1 1" ] || fail "K1: the bind list and the step list must be slot 0 for each step of request 1, then slot 1 (slice 0 = to the request end, 2 slices): bind '$(bind_seq "$LOG")' step '$(step_seq "$LOG")'"
echo "RUN  K1: INK_DPSSER=1, MSF off, 2 sessions, the stub refuses as the card backend: with the 2 rows the run completes (both sessions 5 tokens, BDONE, no refusal, exit 0); STATE group sched = ser 1 steps 10 slices 2 parked 5; bind list = step list = slot 0 x5 then slot 1 x5"
# K1b U15 (finding S-1): the same 2-slot run with its own temp folder; the run ends clean, then the pair file copy (facts + ".pair", Seam::run_main) must not stay there (the facts file is removed at the same place)
mkrun "$W/k1b"; mkdir -p "$W/k1b/tmp"; two_bgen "$W/k1b" INK_DPSSER=1 DRV_V2=1 TMPDIR="$W/k1b/tmp"
both_done || fail "K1b: the 2-slot run must complete: rc $RC $OUT $ERR"
[ -z "$(ls "$W/k1b/tmp" | grep '^strata-ink-one-.*\.pair$')" ] || fail "K1b: a pair file copy is left in the temp folder after the run: $(ls "$W/k1b/tmp")"
[ -z "$(ls "$W/k1b/tmp")" ] || fail "K1b: a file is left in the temp folder after the run: $(ls "$W/k1b/tmp")"
echo "RUN  K1b: the 2-slot run ends clean (rc 0); no strata-ink-one-*.pair copy and no facts file is left in its temp folder"
# K0 failing first (the state at 0d3c011: the plan hook has no slice; here the seam gives the rows 0 = the same loop): the SAME input must FAIL with the lines of the box fault
kmut() {   # $1 = name, $2 = the old text, $3 = the new text of ink_one_seam.h (one place): builds the driver $M4/drv_$1
    local d="$W/mk_$1"; mkdir -p "$d"
    cp "$SRC" "$d/ink_main.cpp"
    python3 -I -B - "$S/src/inkling2/ink_one_seam.h" "$d/ink_one_seam.h" "$2" "$3" <<'PY' || fail "K: cannot build the mutation $1"
import sys
h = open(sys.argv[1], encoding="utf-8").read()
if h.count(sys.argv[3]) != 1:
    print("the mutation text is not there exactly once: " + sys.argv[3]); sys.exit(3)
open(sys.argv[2], "w", encoding="utf-8").write(h.replace(sys.argv[3], sys.argv[4]))
PY
    $CXX $FL -DINK_ONE_LOOP -DILOOP_MAIN_FILE="\"$d/ink_main.cpp\"" $INC -I"$M4" -c "$M4/drv.cpp" -o "$M4/drv_$1.o" 2> "$M4/drv_$1.txt" || { head -20 "$M4/drv_$1.txt"; fail "K: the mutation $1 does not build"; }
    $CXX -pthread "$M4/drv_$1.o" "$M4/om.o" -o "$M4/drv_$1" 2> "$M4/link_$1.txt" || { head -20 "$M4/link_$1.txt"; fail "K: the mutation $1 does not link"; }
}
kmut norows "    out->ser = 1;" "    out->ser = 0;"
mkrun "$W/k0"; DRV="$M4/drv_norows" two_bgen "$W/k0" INK_DPSSER=1 DRV_V2=1; unset DRV
has "$ERR" "[ink-dpsser] v2: 2 sessions on one card slot" || fail "K0: the stub is not in the one-slot form: $ERR"
has "$OUT" "ERR fatal GPU error: family step failed" || fail "K0: without the rows the run must fail with the box fault line 'ERR fatal GPU error: family step failed': rc $RC $OUT"
has "$ERR" "forward_batch: DPS-SER v2: a step with two sessions" || fail "K0: without the rows the stderr must hold the box line 'forward_batch: DPS-SER v2: a step with two sessions': $ERR"
has "$LOG" "refused: DPS-SER v2: a step with two sessions" || fail "K0: the stub did not refuse a step of two sessions: $LOG"
! both_done || fail "K0: the run without the rows must not complete"
echo "MUT  caught (K0, failing first = the state at 0d3c011): the seam gives ser 0 and the same input FAILS with the box lines: OUT 'ERR fatal GPU error: family step failed', ERR 'forward_batch: DPS-SER v2: a step with two sessions'"
# K2 a slice of 2 steps (INK_DPSSER_SLICE=2): the lead changes each 2 steps; each step is preceded by the bind of its session
mkrun "$W/k2"; two_bgen "$W/k2" INK_DPSSER=1 DRV_V2=1 INK_DPSSER_SLICE=2
both_done || fail "K2: slice 2: the run must complete: rc $RC $OUT $ERR"
[ "$(bind_seq "$LOG")" = "0 0 1 1 0 0 1 1 0 1" ] && [ "$(step_seq "$LOG")" = "0 0 1 1 0 0 1 1 0 1" ] || fail "K2: slice 2: the binds and the steps must run 0 0 1 1 0 0 1 1 0 1: bind '$(bind_seq "$LOG")' step '$(step_seq "$LOG")'"
[ "$(sched_state "$ERR")" = "1 10 6 9" ] || fail "K2: slice 2: the STATE group sched must be 'ser 1, steps 10, slices 6, parked 9 (a step with both sessions active parks one: 9 of 10 steps)': $(sched_state "$ERR")"
! has "$LOG" "refused:" && ! has "$LOG" "implicit_bind" || fail "K2: slice 2: a refusal or an implicit bind: $LOG"
echo "RUN  K2: INK_DPSSER_SLICE=2: binds = steps = 0 0 1 1 0 0 1 1 0 1 (the lead changes each 2 steps, then the end of request 1 hands the lead on); sched ser 1 steps 10 slices 6 parked 9; no refusal"
# K3 the backend MSF is active: the form is off at both sides (cu:214 and ink_serve.h:1090): row 0, no slice, no bind, a joint step
mkrun "$W/k3"; two_bgen "$W/k3" INK_DPSSER=1 DRV_V2=1 DRV_MSF=1
both_done || fail "K3: MSF active: the run must complete with a joint step: rc $RC $OUT $ERR"
! has "$ERR" "[ink-dpsser] v2:" && [ "$(cnt "$LOG" dpsser_bind)" = 0 ] || fail "K3: MSF active: no one-slot form and no bind call expected: $(printf '%s\n' "$LOG" | grep dpsser)"
# ID3 K3 (RULING-ID3-UNITS.md 3 U-WRAP: the seam writes the row pair.sched.keep when MSF is active; U-MAIN item 6: with that row the group sched gets keep, keep_cuts, read_first): the real STATE group of this run is
# "sched":{"via":"one","ser":"0","steps":"0","slices":"0","parked":"2","keep":"2","keep_cuts":"0","read_first":"2"}. No serial slice (ser, steps, slices 0). The 2 parks are the 2 read-first passes of keep_k (the oldest reading slot runs alone,
# OLD ink_serve.h:1190-1195); keep 2 = P (MSF2 off: keep = P), no cut (2 active slots, keep 2).
[ "$(sched_state "$ERR")" = "0 0 0 2" ] || fail "K3: MSF active: the STATE group sched must be 'ser 0, steps 0, slices 0, parked 2' (no serial slice; the 2 parks are the 2 read-first passes): $(sched_state "$ERR")"
[ "$(sched_keep "$ERR")" = "2 0 2" ] || fail "K3: MSF active: the STATE group sched must hold 'keep 2, keep_cuts 0, read_first 2' (the seam wrote pair.sched.keep = P 2; the 2 reading sessions ran one after the other): $(sched_keep "$ERR") in $ERR"
# the same input at P 1 and with the switch off
mkrun "$W/k4"; printf 'BGEN 0 5 slot_read=1 3\nQUIT\n' > "$W/k4/in.txt"; drive "$W/k4" "$W/k4/in.txt" INK_DPSSER=1 DRV_V2=1 DRV_P=1
[ "$RC" = 0 ] && has "$OUT" "BDONE 0 5 length" && [ "$(cnt "$LOG" dpsser_bind)" = 0 ] && [ "$(sched_state "$ERR")" = "0 0 0 0" ] || fail "K4: P 1: row 0, no bind: rc $RC $(sched_state "$ERR") $(printf '%s\n' "$LOG" | grep dpsser) $ERR"
mkrun "$W/k5"; two_bgen "$W/k5" DRV_V2=1
both_done && [ "$(cnt "$LOG" dpsser_bind)" = 0 ] && [ "$(sched_state "$ERR")" = "0 0 0 0" ] || fail "K5: INK_DPSSER unset: row 0, a joint step, no bind: rc $RC $(sched_state "$ERR") $ERR"
echo "RUN  K3 to K5: MSF active, P 1 and INK_DPSSER unset: the seam gives ser 0 (STATE sched ser 0 steps 0), the backend is not in the one-slot form, no dpsser_bind call, the run completes"
# the mutation: boot_facts is not passed to strata_family (the main reads the policy row 1 of the file as it is): case K3 (MSF active) must FAIL
kmut nooverlay '        wrap_->family()->boot_facts = &boot_facts_;' '        wrap_->family()->boot_facts = nullptr;'
mkrun "$W/k3m"; DRV="$M4/drv_nooverlay" two_bgen "$W/k3m" INK_DPSSER=1 DRV_V2=1 DRV_MSF=1; unset DRV
if [ "$(cnt "$LOG" dpsser_bind)" = 0 ] && [ "$(sched_state "$ERR")" = "0 0 0 2" ] && [ "$(sched_keep "$ERR")" = "2 0 2" ]; then fail "K3: the mutation (boot_facts unset) was NOT caught by the MSF case"; fi
echo "MUT  caught (K3): without boot_facts the main reads the policy row 1: with MSF active the slice runs ($(cnt "$LOG" dpsser_bind) dpsser_bind calls, sched $(sched_state "$ERR")), the check wants 0 and 'ser 0'"
# K6 the policy row is not 1 with a backend in the one-slot form: a start fault with the row name, before the first step (not a fatal GPU error)
mkrun "$W/k6"; grep -v '^pair\.sched\.ser ' "$W/k6/pair.txt" > "$W/k6/p.tmp"; mv "$W/k6/p.tmp" "$W/k6/pair.txt"; two_bgen "$W/k6" INK_DPSSER=1 DRV_V2=1
[ "$RC" = 2 ] && has "$ERR" "[one-fault] INK_SEAM" && has "$ERR" "pair.sched.ser" && [ "$(printf '%s\n' "$ERR" | grep -c '^\[one-fault\]')" = 1 ] && ! has "$OUT" "BDONE" && [ "$(cnt "$LOG" step)" = 0 ] || fail "K6: no policy row with the one-slot form: exit 2, ONE [one-fault] INK_SEAM line with the row name, no step: rc $RC $ERR"
mkrun "$W/k6b"; sed -i 's/^pair\.sched\.ser_slice .*/pair.sched.ser_slice 1.5/' "$W/k6b/pair.txt"; two_bgen "$W/k6b" INK_DPSSER=1 DRV_V2=1
[ "$RC" = 2 ] && has "$ERR" "pair.sched.ser_slice" && [ "$(printf '%s\n' "$ERR" | grep -c '^\[one-fault\]')" = 1 ] || fail "K6: ser_slice 1.5: exit 2 and the row name: rc $RC $ERR"
echo "RUN  K6: no row pair.sched.ser with the one-slot form, or ser_slice 1.5: exit 2, ONE [one-fault] INK_SEAM line with the row name, no step reached the backend"
# K7 (test case 4 of the ruling): each admit, keep and reset call of the core for a session that is NOT bound. The stub marks each call for a session that is not bound with the word nb and writes implicit_bind when a call would
# move a state (snapshot, rollback, pfx_restore: cu:1158, :1169, :2786) or refuses (a save: cu:807; a rung: cu:2730). Round 1: 2 sessions with prompts of 600 and 601 tokens (a rung at 512, a checkpoint save at each end of read).
# Round 2 (after both BDONE): the session 0 gets a prompt that holds its saved prefix (599 tokens + 40): the admit of the session 0 calls the checkpoint restore while the session 1 is bound (lazy: cu:936-938).
safe_nb() {   # $1 = the log: 0 when each nb call is an alloc, a reset, a free or a checkpoint restore, and no implicit_bind and no refusal is in the log
    local bad
    bad=$(printf '%s\n' "$1" | grep ' nb$' | sed 's/(.*//' | sort -u | grep -v -x -e alloc -e reset -e free -e ckpt_restore) || true
    [ -z "$bad" ] && ! printf '%s\n' "$1" | grep -q 'implicit_bind\|^refused:'
}
nb_kinds() { printf '%s\n' "$1" | grep ' nb$' | sed 's/(.*//' | sort -u | tr '\n' ' ' | sed 's/ $//'; }
mkrun "$W/k7"; mkfifo "$W/k7/in.fifo"
( printf 'BGEN 0 3 slot_read=1 %s\nBGEN 1 3 slot_read=1 %s\n' "$(kids 1 600)" "$(kids 1000 1600)"
  for _k in $(seq 1 300); do [ "$(grep -c '^BDONE' "$W/k7/out.txt" 2> /dev/null)" = 2 ] && break; sleep 0.1; done
  printf 'BGEN 0 3 slot_read=1 %s,%s\nBGEN 1 3 slot_read=1 %s\nQUIT\n' "$(kids 1 600)" "$(kids 9001 9040)" "$(kids 20000 20100)" ) > "$W/k7/in.fifo" &
kfp=$!
drive "$W/k7" "$W/k7/in.fifo" INK_DPSSER=1 DRV_V2=1
kill "$kfp" 2> /dev/null; wait "$kfp" 2> /dev/null
[ "$RC" = 0 ] && [ "$(printf '%s\n' "$OUT" | grep -c '^BDONE')" = 4 ] || fail "K7: the 2 rounds must complete (4 BDONE lines): rc $RC $OUT $ERR"
has "$OUT" "RESUME 599" && has "$LOG" "ckpt_restore(0,599) nb" || fail "K7: round 2 must reuse the checkpoint of the session 0 while it is NOT bound (ckpt_restore(0,599) nb, RESUME 599): $(printf '%s\n' "$LOG" | grep ckpt) $OUT"
has "$LOG" "park_slot(0,512)" && has "$LOG" "ckpt_save(0,599)" && has "$LOG" "ckpt_save(1,600)" || fail "K7: the rung park_slot and the 2 checkpoint saves must be in the log: $(printf '%s\n' "$LOG" | grep 'park_slot\|ckpt')"
safe_nb "$LOG" || fail "K7: a call for a session that is not bound is not lazy-safe: kinds '$(nb_kinds "$LOG")', $(printf '%s\n' "$LOG" | grep 'implicit_bind\|refused')"
[ "$(nb_kinds "$LOG")" = "alloc ckpt_restore reset" ] || fail "K7: the calls for a session that is not bound must be alloc, ckpt_restore and reset (the admit paths): '$(nb_kinds "$LOG")'"
# (a save, a rung, a snapshot, a rollback and a pfx_restore for a session that is not bound would be marked nb: none was made, because each of them comes after the bind of the plan hook)
K7KINDS=$(nb_kinds "$LOG")
# K7b the same input with a slice of 1 step: the session changes at each step, also in the middle of a read
mkrun "$W/k7b"; mkfifo "$W/k7b/in.fifo"
( printf 'BGEN 0 3 slot_read=1 %s\nBGEN 1 3 slot_read=1 %s\n' "$(kids 1 600)" "$(kids 1000 1600)"
  for _k in $(seq 1 300); do [ "$(grep -c '^BDONE' "$W/k7b/out.txt" 2> /dev/null)" = 2 ] && break; sleep 0.1; done
  printf 'BGEN 0 3 slot_read=1 %s,%s\nBGEN 1 3 slot_read=1 %s\nQUIT\n' "$(kids 1 600)" "$(kids 9001 9040)" "$(kids 20000 20100)" ) > "$W/k7b/in.fifo" &
kfp=$!
drive "$W/k7b" "$W/k7b/in.fifo" INK_DPSSER=1 DRV_V2=1 INK_DPSSER_SLICE=1
kill "$kfp" 2> /dev/null; wait "$kfp" 2> /dev/null
[ "$RC" = 0 ] && [ "$(printf '%s\n' "$OUT" | grep -c '^BDONE')" = 4 ] || fail "K7b: slice 1: the 2 rounds must complete (4 BDONE lines): rc $RC $OUT $ERR"
safe_nb "$LOG" || fail "K7b: slice 1: a call for a session that is not bound is not lazy-safe: kinds '$(nb_kinds "$LOG")', $(printf '%s\n' "$LOG" | grep 'implicit_bind\|refused')"
[ "$(bind_seq "$LOG")" = "$(step_seq "$LOG")" ] || fail "K7b: slice 1: each step must follow the bind of its session: bind '$(bind_seq "$LOG")' step '$(step_seq "$LOG")'"
echo "RUN  K7: test case 4 of the ruling: calls for a session that is NOT bound, 2 rounds with prompts of 600 tokens (rung 512, checkpoint saves, a checkpoint reuse of the parked session 0): the kinds are '$K7KINDS' (the lazy calls of the card: alloc cu:700-703, free :730-732, reset :773-775, restore :936-938); no snapshot, rollback, save, rung or pfx_restore for a session that is not bound; no implicit bind, no refusal; the same with a slice of 1 step"

# I (U6, RULING-ILOOP-FINDINGS 3.2 item 2): binary L cannot do --vision, --slot-cache-mib, --conversation-cache-dir and STRATA_ONE_PFX_DISK: exit 2, ONE fault line that names it, no init
for fl in vision slot conv; do
    mkrun "$W/i_$fl"; printf 'QUIT\n' > "$W/i_$fl/in.txt"; drive "$W/i_$fl" "$W/i_$fl/in.txt" DRV_FLAG=$fl
    [ "$RC" = 2 ] || fail "I: the flag $fl must give exit 2, not $RC: $ERR"
    [ "$(printf '%s\n' "$ERR" | grep -c '^\[one-fault\] INK_SEAM')" = 1 ] || fail "I: the flag $fl must give ONE [one-fault] INK_SEAM line: $ERR"
    [ "$(cnt "$LOG" init)" = 0 ] || fail "I: init ran before the fault of the flag $fl: $LOG"
done
has "$(cat "$W/i_vision/err.txt")" "--vision" && has "$(cat "$W/i_slot/err.txt")" "--slot-cache-mib" && has "$(cat "$W/i_conv/err.txt")" "--conversation-cache-dir" || fail "I: the fault line must name the flag"
mkrun "$W/i_pfx"; printf 'QUIT\n' > "$W/i_pfx/in.txt"; mkdir -p "$W/i_pfx/conv"; drive "$W/i_pfx" "$W/i_pfx/in.txt" STRATA_ONE_PFX_DISK="$W/i_pfx/conv"
[ "$RC" = 2 ] && has "$ERR" "STRATA_ONE_PFX_DISK" && [ "$(printf '%s\n' "$ERR" | grep -c '^\[one-fault\]')" = 1 ] && [ "$(cnt "$LOG" init)" = 0 ] || fail "I: STRATA_ONE_PFX_DISK must give exit 2, ONE fault line naming it, 0 init: rc $RC $ERR"
mkrun "$W/i_off"; printf 'QUIT\n' > "$W/i_off/in.txt"; drive "$W/i_off" "$W/i_off/in.txt" STRATA_ONE_PFX_DISK=0
[ "$RC" = 0 ] || fail "I: STRATA_ONE_PFX_DISK=0 is off and must run: rc $RC $ERR"
echo "RUN  I: --vision, --slot-cache-mib, --conversation-cache-dir and STRATA_ONE_PFX_DISK each give exit 2, ONE [one-fault] INK_SEAM line with its name, 0 init; STRATA_ONE_PFX_DISK=0 runs"

# E1 to E6 (ID3 U-E2E, RULING-ID3-UNITS.md section 3 U-E2E, ESC-ID3-HOLES.md section 2 (E6), ESC-K-ID3.md section 5 (the STATE forms)): the REAL one main, the REAL ink_main.cpp path (serve_one_loop, Seam::start, the hub call of main()
# before the backend: DRV_HUB) with the ID-3 environment of record (desk/qwen4/kit-g2/adopted-set.g2id1.env:21-50: INK_DPSSER, INK_DF2, INK_DF2_NO_DSPARK, INK_MSF, INK_MSFE2, INK_MSF2, STRATA_ONE_DRAFTER=dflash2, STRATA_ONE_SCHED=forest,
# STRATA_ONE_TRACE=1; INK_MSF_K=2 is the K of gate run 6, gate-run6 n2.err:64 and n4.err:64) and the stub with the DFlash2 and MSF calls of the card backend (DRV_DSPARK, DRV_MSF; the lines of the card are in the comments of LStub).
# NOT set here: STRATA_ONE_STRICT=1 (the strict rule reads the files of the package, which the host does not have), the INK_E2 rows, the files of the model. UNVERIFIED: the effect of these switches on the card.
ID3ENV="INK_DPSSER=1 INK_MSF=1 INK_MSFE2=1 INK_MSF2=1 INK_MSF_K=2 INK_DF2=1 INK_DF2_NO_DSPARK=1 STRATA_ONE_DRAFTER=dflash2 STRATA_ONE_SCHED=forest STRATA_ONE_TRACE=1 STRATA_ONE_ALIAS=$S/data/one/one-alias.txt"   # the hub call (DRV_HUB) reads the alias file of the package: here the real file of the tree (the default is the file next to the program)
fcnt() { printf '%s\n' "$1" | grep -cF -- "$2" || true; }   # the count of the lines that hold the fixed text $2
bt_toks() { printf '%s\n' "$OUT" | awk -v s="$1" '$1 == "BT" && $2 == s { printf "%s ", $3 }' | sed 's/ $//'; }   # the tokens of the slot $1, in the order of the output
bdone_drafts() { printf '%s\n' "$OUT" | sed -n "s/^BDONE $1 .* drafts=\([0-9][0-9]*\):\([0-9][0-9]*\).*/\1 \2/p"; }   # "offered accepted" of the BDONE line of the slot $1
state_grp() { printf '%s' "$1" | python3 -I -c 'import re,sys; m = re.search(r"\"" + sys.argv[1] + r"\":\{[^}]*\}", sys.stdin.read()); print(m.group(0) if m else "NONE")' "$2"; }   # the text of the STATE group $2 in the stderr text $1
grp_num() { printf '%s' "$1" | sed -n "s/.*\"$2\":\"\([0-9][0-9]*\)\".*/\1/p"; }   # the number of the key $2 in the group text $1
max_slots_in_call() {   # the most slots that one backend call of the log $1 holds: the passes (fwd), the forest calls (n=) and the fused steps (one slot)
    printf '%s\n' "$1" | awk 'BEGIN { m = 0 }
        /^fwd slots=/ { split($2, a, "="); n = split(a[2], b, ","); if (n > m) m = n }
        /^msf_forest_step_greedy\(n=/ { split($1, a, "="); sub(/ .*/, "", a[2]); n = a[2] + 0; if (n > m) m = n }
        /^dspark_spec_step_greedy\(/ { if (m < 1) m = 1 }
        END { print m }'
}
two_long() {   # $1 = the folder (mkrun done), $2 = the new tokens of each request, $3 = QUIT (a last QUIT line) or EOF (the end of the input ends the run), the rest = the environment. Two requests: prompts of 20 and 30 tokens (the stub gives token + 1: 21.. and 131..). Sets RC, OUT, ERR, LOG.
    local f=$1 n=$2 q=$3; shift 3
    printf 'BGEN 0 %s slot_read=1 %s\nBGEN 1 %s slot_read=1 %s\n' "$n" "$(kids 1 20)" "$n" "$(kids 101 130)" > "$f/in.txt"
    [ "$q" = QUIT ] && printf 'QUIT\n' >> "$f/in.txt"   # the queue depth of an admit counts each line that waits, the QUIT line too; the run with EOF has the depths of the form of case WK5 in MAIN.sh
    drive "$f" "$f/in.txt" "$@"
}
seq_s() { seq -s ' ' "$1" "$2"; }
# The cases E1 to E6 are one function: the run calls it one time; each mutation of the units (below, after the last case) calls it in a subshell with its own driver (DRV) and must make a case fail.
e_block() {
# E1 (the n2 form): the env of record, MSF on, 2 slots, 2 requests with a read of 4 and 5 steps (chunk 8). The forest runs with the fused call of 2 slots.
mkrun "$W/e1"; two_long "$W/e1" 12 QUIT $ID3ENV DRV_MSF=1 DRV_DSPARK=1 DRV_HUB=1 DRV_WORK=1 STRATA_ONE_READ_CHUNK=8
[ "$RC" = 0 ] && has "$OUT" "BDONE 0 12 length" && has "$OUT" "BDONE 1 12 length" && ! printf '%s\n' "$OUT" | grep -q '^ERR' || fail "E1: the 2 requests must end with BDONE and exit 0, no ERR line: rc $RC $OUT $ERR"
[ "$(bt_toks 0)" = "$(seq_s 21 32)" ] && [ "$(bt_toks 1)" = "$(seq_s 131 142)" ] || fail "E1: the tokens must be the tokens of the plain rule (token + 1): slot 0 '$(bt_toks 0)', slot 1 '$(bt_toks 1)'"
for s in 0 1; do
    read -r E1_OFF E1_ACC <<< "$(bdone_drafts $s)"
    [ "${E1_OFF:-0}" -gt 0 ] && [ "${E1_ACC:-0}" -gt 0 ] || fail "E1: the BDONE line of slot $s must hold drafts=<offered>:<accepted> with both above 0: $(printf '%s\n' "$OUT" | grep "^BDONE $s")"
done
[ "$(fcnt "$LOG" 'msf_forest_step_greedy(n=2 slots=0,1)')" -ge 1 ] || fail "E1: the call list must hold msf_forest_step_greedy with 2 requests (slots 0,1): $LOG"
# one df2_read_end(slot, prompt_len) for each read step of the slot (old ink_serve.h:1606). The read of 20 tokens, chunk 8, is 4 steps (8, 8, 3 and a last step of 1 row: the checkpoint save at position 19 splits it); the read of 30 tokens is 5 steps (8, 8, 8, 5, 1).
[ "$(fcnt "$LOG" 'fwd slots=0 ')" = 4 ] && [ "$(fcnt "$LOG" 'fwd slots=1 ')" = 5 ] && [ "$(fcnt "$LOG" 'df2_read_end(0,20)')" = 4 ] && [ "$(fcnt "$LOG" 'df2_read_end(1,30)')" = 5 ] && [ "$(fcnt "$LOG" 'df2_read_end(')" = 9 ] || fail "E1: one df2_read_end call for each read step: 4 calls (0,20) for the 4 steps of slot 0 and 5 calls (1,30) for the 5 steps of slot 1, 9 in all: $(printf '%s\n' "$LOG" | grep 'df2_read_end\|fwd')"
[ "$(fcnt "$LOG" 'dpsser_bind(')" = 0 ] && [ "$(fcnt "$LOG" 'df2_bind_slot(')" -ge 1 ] || fail "E1: with MSF active the bind hook gives df2_bind_slot and never dpsser_bind (also not the no-op of the card, cu:2845): $(printf '%s\n' "$LOG" | grep 'bind')"
[ "$(fcnt "$LOG" 'taps=0')" = 0 ] && [ "$(fcnt "$LOG" 'fwd slots=')" -ge 1 ] || fail "E1: each read pass must hold capture_taps 1 (the drafter is on and the family has the fused calls): $(printf '%s\n' "$LOG" | grep 'fwd ')"
[ -z "$(printf '%s\n' "$LOG" | grep '^fwd slots=[0-9]*,')" ] && ! has "$LOG" "refused:" || fail "E1: the reads run one slot a step (read-first), no joint pass, no refusal: $(printf '%s\n' "$LOG" | grep 'fwd\|refused')"
E1_ORDER=$(printf '%s\n' "$LOG" | awk '/^df2_bind_slot\(1\)$/ { if (!b) b = NR } /^fwd slots=1 / { if (!f) f = NR } END { print (b && f && b < f) ? "ok" : "no:" b ":" f }')
[ "$E1_ORDER" = ok ] || fail "E1: the read of request 2 must be a step of ONE slot (fwd slots=1) after df2_bind_slot(1): $E1_ORDER $(printf '%s\n' "$LOG" | grep 'bind\|fwd')"
E1_SCHED=$(state_grp "$ERR" sched); E1_DRAFT=$(state_grp "$ERR" draft)
[ "$(grp_num "$E1_DRAFT" forest_rounds)" -gt 0 ] || fail "E1: the STATE group draft must hold forest_rounds above 0 (ESC-K-ID3 section 5: a fused forest round counts forest_rounds only): $E1_DRAFT"
has "$E1_DRAFT" '"draft":{"via":"one",' || fail "E1: the group draft must start with \"via\":\"one\" (ID3-U-MAIN-r0.md 7): $E1_DRAFT"
[ "$(grp_num "$E1_SCHED" keep)" = 2 ] || fail "E1: the STATE group sched must hold keep 2 (K of the leg): $E1_SCHED"
echo "RUN  E1: the env of record, MSF on, 2 slots, 2 requests of 12 tokens: BDONE with drafts=$(bdone_drafts 0 | tr ' ' ':') and drafts=$(bdone_drafts 1 | tr ' ' ':'); msf_forest_step_greedy with 2 requests ($(fcnt "$LOG" 'msf_forest_step_greedy(n=2')x); df2_read_end 4 + 5 calls (one for each read step); the read of request 2 = fwd slots=1 after df2_bind_slot(1); no dpsser_bind; $E1_DRAFT; $E1_SCHED"
# E5: the policy name in the STATE line. The hub writes it before the loop (ink_one_sched.h:95-96, ink_main.cpp:769); the one main writes the table at its end (one_main.cpp:614). What binary L writes with the env of record:
E5_NAME=$(printf '%s' "$ERR" | python3 -I -c 'import re,sys; m = re.search(r"\"policy\":\"(\w+)\"", sys.stdin.read()); print(m.group(1) if m else "NONE")')
echo "RUN  E5: the STATE line of binary L (STRATA_ONE_SCHED=forest) holds the group sched: $E1_SCHED"
[ "$E5_NAME" = forest ] || fail "E5: the STATE line must hold \"policy\":\"forest\" (STRATA_ONE_SCHED=forest) beside sched keep 2 in the group sched; it holds policy '$E5_NAME': $E1_SCHED"
has "$E1_SCHED" '"policy":"forest"' && [ "$(grp_num "$E1_SCHED" keep)" = 2 ] || fail "E5: \"policy\":\"forest\" and keep 2 must stand in ONE group sched: $E1_SCHED"
# E1 ends with a clean QUIT (the last line of the input): exit 0 (above); the queue depth of the 2 admits counts the QUIT line: 2, then 1
[ "$(printf '%s\n' "$LOG" | grep '^e2_work ' | tr '\n' ';')" = "e2_work n=1 depth=2;e2_work n=2 depth=1;" ] || fail "E1: with the QUIT line in the queue the work recorder must hold 'n=1 depth=2' then 'n=2 depth=1': $(printf '%s\n' "$LOG" | grep '^e2_work ')"
# E6 (ESC-ID3-HOLES.md 2): the real one main, 2 BGEN lines (no QUIT line): the recorder of ink_e2::e2_work_hook() holds n 1 then 2 at the 2 admits; the depth of the first admit is 1 (the second BGEN line waits in the queue), the depth of the second is 0
mkrun "$W/e6"; two_long "$W/e6" 12 EOF $ID3ENV DRV_MSF=1 DRV_DSPARK=1 DRV_HUB=1 DRV_WORK=1 STRATA_ONE_READ_CHUNK=8
[ "$RC" = 0 ] && [ "$(printf '%s\n' "$OUT" | grep -c '^BDONE')" = 2 ] || fail "E6: the run with 2 BGEN lines must end with 2 BDONE lines and exit 0: rc $RC $OUT $ERR"
E6_LINES=$(printf '%s\n' "$LOG" | grep '^e2_work ' | tr '\n' ';')
[ "$E6_LINES" = "e2_work n=1 depth=1;e2_work n=2 depth=0;" ] || fail "E6: the work recorder must hold 'n=1 depth=1' then 'n=2 depth=0': $E6_LINES"
E6_ORDER=$(printf '%s\n' "$LOG" | awk '/^e2_work n=1 / { if (!w) w = NR } /^reset\(/ { if (!r) r = NR } END { print (w && r && w < r) ? "ok" : "no:" w ":" r }')
[ "$E6_ORDER" = ok ] || fail "E6: the first work call must come before the first slot reset: $E6_ORDER $LOG"
echo "RUN  E6: 2 BGEN lines, the real one main: the work recorder holds $E6_LINES (n 1 then 2; the depth of the first admit is 1); the first work call is before the first slot reset; the run ends with 2 BDONE and exit 0"
# E2 (the n4 form): 4 sessions on 2 card slots (K 2, the park form of cu:200-210). The card refuses a joint pass (cu:1242): the reads and the plain passes run one slot a step; no call holds more than 2 slots; each request ends.
mkrun "$W/e2"; printf 'BGEN 0 8 slot_read=1 %s\nBGEN 1 8 slot_read=1 %s\nBGEN 2 8 slot_read=1 %s\nBGEN 3 8 slot_read=1 %s\nQUIT\n' "$(kids 1 12)" "$(kids 101 112)" "$(kids 201 212)" "$(kids 301 312)" > "$W/e2/in.txt"
drive "$W/e2" "$W/e2/in.txt" $ID3ENV DRV_MSF=1 DRV_DSPARK=1 DRV_HUB=1 DRV_P=4 STRATA_ONE_READ_CHUNK=8
[ "$RC" = 0 ] && [ "$(printf '%s\n' "$OUT" | grep -c '^BDONE')" = 4 ] && ! printf '%s\n' "$OUT" | grep -q '^ERR' && ! has "$LOG" "refused:" || fail "E2: the 4 requests must end with BDONE, exit 0, no ERR line, no refusal of the card rules: rc $RC $OUT $ERR $(printf '%s\n' "$LOG" | grep refused)"
[ "$(bt_toks 0)" = "$(seq_s 13 20)" ] && [ "$(bt_toks 1)" = "$(seq_s 113 120)" ] && [ "$(bt_toks 2)" = "$(seq_s 213 220)" ] && [ "$(bt_toks 3)" = "$(seq_s 313 320)" ] || fail "E2: the tokens must be the tokens of the plain rule: $(bt_toks 0) | $(bt_toks 1) | $(bt_toks 2) | $(bt_toks 3)"
[ "$(max_slots_in_call "$LOG")" -le 2 ] && [ "$(max_slots_in_call "$LOG")" -ge 2 ] || fail "E2: no backend call may hold more than 2 slots (K 2) and the forest call holds 2: the most is $(max_slots_in_call "$LOG"): $LOG"
E2_SCHED=$(state_grp "$ERR" sched); E2_DRAFT=$(state_grp "$ERR" draft)
[ "$(grp_num "$E2_SCHED" keep)" = 2 ] && [ "$(grp_num "$E2_DRAFT" forest_rounds)" -gt 0 ] || fail "E2: sched keep 2 and draft forest_rounds above 0 are wanted: $E2_SCHED $E2_DRAFT"
echo "RUN  E2: the env of record, 4 sessions on 2 card slots (K 2): 4 BDONE, no refusal, the most slots in one backend call = $(max_slots_in_call "$LOG"); $E2_SCHED; $E2_DRAFT"
# E3 (the A1 form): 1 slot, MSF off (the backend has MSF only with more than 1 slot, cu:196): the fused step of one slot, drafts above 0, capture_taps 1 in each read step
mkrun "$W/e3"; printf 'BGEN 0 12 slot_read=1 %s\nQUIT\n' "$(kids 1 20)" > "$W/e3/in.txt"
drive "$W/e3" "$W/e3/in.txt" $ID3ENV DRV_DSPARK=1 DRV_HUB=1 DRV_P=1 STRATA_ONE_READ_CHUNK=8
[ "$RC" = 0 ] && has "$OUT" "BDONE 0 12 length" && ! printf '%s\n' "$OUT" | grep -q '^ERR' || fail "E3: the request must end with BDONE and exit 0: rc $RC $OUT $ERR"
[ "$(bt_toks 0)" = "$(seq_s 21 32)" ] || fail "E3: the tokens must be the tokens of the plain rule: $(bt_toks 0)"
read -r E3_OFF E3_ACC <<< "$(bdone_drafts 0)"
[ "${E3_OFF:-0}" -gt 0 ] && [ "${E3_ACC:-0}" -gt 0 ] || fail "E3: drafts=<offered>:<accepted> above 0: $(printf '%s\n' "$OUT" | grep '^BDONE')"
[ "$(fcnt "$LOG" 'dspark_spec_step_greedy(')" -ge 1 ] && [ "$(fcnt "$LOG" 'msf_forest_step_greedy(')" = 0 ] || fail "E3: the fused step of one slot runs, no forest call: $LOG"
[ "$(fcnt "$LOG" 'fwd slots=0 n=8 taps=1')" = 2 ] && [ "$(fcnt "$LOG" 'fwd slots=0 n=3 taps=1')" = 1 ] && [ "$(fcnt "$LOG" 'fwd slots=0 n=1 taps=1')" = 1 ] && [ "$(fcnt "$LOG" 'fwd slots=')" = 4 ] && [ "$(fcnt "$LOG" 'taps=0')" = 0 ] || fail "E3: the 4 read steps (chunk 8, prompt 20: 8, 8, 3, 1 rows; the checkpoint save at 19 splits the last 4) must hold capture_taps 1, and no step holds capture_taps 0: $(printf '%s\n' "$LOG" | grep 'fwd ')"
E3_DRAFT=$(state_grp "$ERR" draft)
[ "$(grp_num "$E3_DRAFT" fused_rounds)" -gt 0 ] && [ "$(grp_num "$E3_DRAFT" forest_rounds)" = 0 ] && [ "$(fcnt "$ERR" '"keep"')" = 0 ] || fail "E3: a one-slot leg: draft fused_rounds above 0, forest_rounds 0, no key keep in the STATE line (MSF is off, the seam writes no keep row): $E3_DRAFT $(state_grp "$ERR" sched)"
echo "RUN  E3: the A1 form (1 slot, MSF off): BDONE drafts=$E3_OFF:$E3_ACC; dspark_spec_step_greedy x$(fcnt "$LOG" 'dspark_spec_step_greedy('); the 4 read steps hold taps=1, no step holds taps=0; $E3_DRAFT"
# E4 (the ID-2 form): no drafter, no MSF: the STATE line has the bytes of today (the group sched holds the 4 keys of the serial slice and no keep key; no group draft); the backend gets no call of the new kinds
mkrun "$W/e4"; two_bgen "$W/e4" INK_DPSSER=1 DRV_V2=1
both_done || fail "E4: the ID-2 form must complete: rc $RC $OUT $ERR"
[ "$(state_grp "$ERR" sched)" = '"sched":{"via":"one","ser":"1","steps":"10","slices":"2","parked":"5"}' ] && [ "$(state_grp "$ERR" draft)" = NONE ] || fail "E4: the STATE groups of the ID-2 form must be the groups of today: sched with ser, steps, slices, parked only, and no group draft: $(state_grp "$ERR" sched) $(state_grp "$ERR" draft)"
[ -z "$(printf '%s\n' "$LOG" | grep -E '^(fwd|df2_|dspark_|msf_forest)')" ] || fail "E4: no drafter and no MSF: the backend must get no DFlash2 and no MSF call: $(printf '%s\n' "$LOG" | grep -E '^(fwd|df2_|dspark_|msf_forest)')"
echo "RUN  E4: the ID-2 form (INK_DPSSER=1, no drafter, no MSF): the cases K1 to K7 of today pass with no edit; the group sched = $(state_grp "$ERR" sched), no group draft, no DFlash2 or MSF call"
}
e_block

# C26/C27: no custom swap handler. The loaded tree selects the fused kind.
# A classic-only backend must refuse a DF2 restore even if requested at boot.
for leg in both df2_only carrier_only classic_only neither; do
    f="$W/identity_$leg"; mkrun "$f"
    flags=(DRV_DSPARK=1 DRV_HUB=1 DRV_P=1 STRATA_ONE_READ_CHUNK=8)
    if [ "$leg" = carrier_only ]; then flags+=(DRV_NO_MANIFEST=1); fi
    case "$leg" in df2_only|neither) flags+=(DRV_NO_DSPARK=1);; esac
    case "$leg" in classic_only|neither) flags+=(DRV_NO_DF2=1);; esac
    {
        case "$leg" in classic_only|neither) echo 'SWAP_DRAFTER dflash2';; esac
        printf 'BGEN 0 12 slot_read=1 %s\nQUIT\n' "$(kids 1 20)"
    } > "$f/in.txt"
    drive "$f" "$f/in.txt" $ID3ENV "${flags[@]}"
    [ "$RC" = 0 ] && [ "$(bt_toks 0)" = "$(seq_s 21 32)" ] || fail "$leg: token identity: $OUT"
    calls=$(fcnt "$LOG" 'dspark_spec_step_greedy(')
    case "$leg" in
        both|df2_only|carrier_only)
            has "$OUT" 'drafting=dflash2 ' && [ "$calls" -gt 0 ] && [ "$(fcnt "$LOG" 'taps=0')" = 0 ] || fail "$leg: missing DF2: $OUT $LOG" ;;
        classic_only|neither)
            has "$OUT" 'drafting=off ' && has "$OUT" 'SWAPERR unsupported_drafter: dflash2' && ! has "$OUT" 'SWAPOK' &&
                [ "$calls" = 0 ] && [ "$(fcnt "$LOG" 'taps=1')" = 0 ] || fail "$leg: false DF2: $OUT $LOG" ;;
    esac
    echo "RUN  C26/C27 $leg fused=$calls tokens=$(bt_toks 0)"
done

# TD1 to TD3 (unit TRACE-DUP; desk/qwen4/plan/rulings/RULING-TRACE-ONE.md: ONE writer, one line form): the step records of binary L. The stub writes the records of the card backend with the real ink_trace.h (above).
# Each device call of the log gives ONE line LB in the trace file, and each LB is a line of the core loop (with the field S). The family detail lines [ink-trace] T3 and T6 stay, one for each call.
trace_one() {   # $1 = the folder of a run with STRATA_ONE_TRACE=1 (log.txt, err.txt, 1.<pid>.jsonl). Prints the counts and returns 0, or prints the fault and returns 1.
    python3 -I -B - "$1" <<'PY'
import glob, json, re, sys
d = sys.argv[1]
def bad(m):
    print(m); sys.exit(1)
files = glob.glob(d + "/1.*.jsonl")
if len(files) != 1: bad("trace files: %d, expected 1" % len(files))
rec = [json.loads(l) for l in open(files[0], encoding="utf-8")]
log = open(d + "/log.txt", encoding="utf-8").read().split("\n")
err = open(d + "/err.txt", encoding="utf-8", errors="replace").read().split("\n")
fwd = [(int(m.group(2)), len(m.group(1).split(","))) for m in (re.match(r"fwd slots=([0-9,]+) n=(\d+) ", l) for l in log) if m]   # (rows, slots) of each forward_batch
fused = [(int(m.group(3)) + 1, int(m.group(2)), int(m.group(1))) for m in (re.match(r"dspark_spec_step_greedy\(\d+,\d+,(\d+),\d+\)=(\d+) drafted=(\d+)", l) for l in log) if m and int(m.group(2)) > 0]   # (M, emit, p0)
forest = [int(m.group(1)) for m in (re.match(r"forest_ran K=(\d+)", l) for l in log) if m]   # the slots of each forest call that ran
calls = len(fwd) + len(fused) + len(forest)
lb = [r for r in rec if r["tp"] == "LB"]
own = [r for r in lb if "S" not in r]
got = "LB %d (with S %d, without S %d) for %d device calls (forward_batch %d, fused step %d, forest step %d)" % (len(lb), len(lb) - len(own), len(own), calls, len(fwd), len(fused), len(forest))
if own: bad("a family writer beside the core: " + got)
if len(lb) != calls: bad("the count of step records is not the count of device calls: " + got)
plain = [(r["M"], r["S"]) for r in lb if r["kind"] == 0]
if plain != fwd: bad("the records of kind 0 (M, S) are not the forward_batch calls (rows, slots): %s against %s" % (plain, fwd))
one = [(r["M"], r["emit"], r["p0"]) for r in lb if r["kind"] == 2 and r["S"] == 1]
if one != fused: bad("the records of the fused step (M, emit, p0) are not the calls: %s against %s" % (one, fused))
many = [r["S"] for r in lb if r["kind"] == 2 and r["S"] > 1]
if many != forest: bad("the records of the forest step (S) are not the calls: %s against %s" % (many, forest))
ls = [r for r in rec if r["tp"] == "LS"]
if sum(r["steps"] for r in ls) != len(lb) or any(r["lost"] for r in ls): bad("LS: the sum of steps %d against %d LB lines, lost %s" % (sum(r["steps"] for r in ls), len(lb), [r["lost"] for r in ls]))
t3 = sum(1 for l in err if l.startswith("[ink-trace] ") and '"tp":"T3"' in l)
t6 = sum(1 for l in err if l.startswith("[ink-trace] ") and '"tp":"T6"' in l)
if (t3, t6) != (len(fwd), len(fused)): bad("the family detail lines: T3 %d for %d forward_batch calls, T6 %d for %d fused steps" % (t3, len(fwd), t6, len(fused)))
print(got + "; T3 %d, T6 %d" % (t3, t6))
PY
}
mkrun "$W/td1"; two_long "$W/td1" 12 QUIT $ID3ENV DRV_MSF=1 DRV_DSPARK=1 DRV_HUB=1 DRV_WORK=1 STRATA_ONE_READ_CHUNK=8   # the form of E1: the forest of 2 slots
[ "$RC" = 0 ] || fail "TD1: exit $RC: $OUT $ERR"
R=$(trace_one "$W/td1") || fail "TD1: $R"
! has "$R" "forest step 0)" || fail "TD1: no forest call ran: $R"
echo "RUN  TD1 (forest, 2 slots): $R"
mkrun "$W/td2"; printf 'BGEN 0 8 slot_read=1 %s\nBGEN 1 8 slot_read=1 %s\nBGEN 2 8 slot_read=1 %s\nBGEN 3 8 slot_read=1 %s\nQUIT\n' "$(kids 1 12)" "$(kids 101 112)" "$(kids 201 212)" "$(kids 301 312)" > "$W/td2/in.txt"
drive "$W/td2" "$W/td2/in.txt" $ID3ENV DRV_MSF=1 DRV_DSPARK=1 DRV_HUB=1 DRV_P=4 STRATA_ONE_READ_CHUNK=8   # the form of E2: 4 sessions on 2 card slots
[ "$RC" = 0 ] || fail "TD2: exit $RC: $OUT $ERR"
R=$(trace_one "$W/td2") || fail "TD2: $R"
echo "RUN  TD2 (4 sessions, K 2): $R"
mkrun "$W/td3"; printf 'BGEN 0 12 slot_read=1 %s\nQUIT\n' "$(kids 1 20)" > "$W/td3/in.txt"
drive "$W/td3" "$W/td3/in.txt" $ID3ENV DRV_DSPARK=1 DRV_HUB=1 DRV_P=1 STRATA_ONE_READ_CHUNK=8   # the form of E3 (A1): the fused step of one slot
[ "$RC" = 0 ] || fail "TD3: exit $RC: $OUT $ERR"
R=$(trace_one "$W/td3") || fail "TD3: $R"
! has "$R" "fused step 0," || fail "TD3: no fused step ran: $R"
echo "RUN  TD3 (1 slot, fused step): $R"

# E7 (ID3-REH-DIAG): the box run q4-g2-id3-1-REH-20261214-101346 refused request 2 of leg B1: capacity_refused vram_reserve_short free_mib 71, need_mib 0, reserve_mib 96. The seam gave v_clean_b = free_b, so the reserve rule
# counted the runtime memory (88 MiB) on top of the reserve and not inside it (one_place.hpp reserve_rem_b). With the budget of the backend (InkBackend::reserve_budget) the same numbers admit: free 71 >= 96 - (159 - 71).
e7_two() {   # $1 = the folder (mkrun done), the rest = the environment. Two requests; the second line goes in when the first one is done (one slot). Sets RC, OUT, ERR, LOG.
    local f=$1; shift
    mkfifo "$f/in.fifo"
    ( printf 'BGEN 0 6 slot_read=1 %s\n' "$(kids 1 20)"; for _k in $(seq 1 300); do grep -q '^BDONE 0 \|^ERR' "$f/out.txt" 2> /dev/null && break; sleep 0.1; done; printf 'BGEN 0 6 slot_read=1 %s\nQUIT\n' "$(kids 101 130)" ) > "$f/in.fifo" &
    local fp=$!
    drive "$f" "$f/in.fifo" "$@"
    kill "$fp" 2> /dev/null; wait "$fp" 2> /dev/null
}
e7_block() {
# E7a (leg B1: 1 slot, MSF off, the drafter on, no slab to demote): both requests end
rm -rf "$W/e7a" "$W/e7b" "$W/e7c"; mkrun "$W/e7a"; e7_two "$W/e7a" $ID3ENV DRV_DSPARK=1 DRV_HUB=1 DRV_P=1 DRV_REH=1 STRATA_ONE_READ_CHUNK=8
[ "$RC" = 0 ] && [ "$(printf '%s\n' "$OUT" | grep -c '^BDONE 0 6 length')" = 2 ] && ! has "$OUT" "capacity_refused" || fail "E7a: the box numbers of leg B1 (free 71 MiB, reserve 96 MiB, V_clean 159 MiB): request 2 must be admitted: rc $RC $(printf '%s\n' "$OUT" | grep '^ERR\|^BDONE') $(printf '%s\n' "$ERR" | tail -3 | cut -c1-200)"
echo "RUN  E7a: the box numbers of leg B1 (free 71 MiB after request 1, reserve 96 MiB, V_clean 159 MiB): both requests end with BDONE, no capacity_refused"
# E7b (the n2 form: 2 slots, MSF on): the reserve for 2 sessions is 304 MiB (96 + 208), above V_clean; core pool reclaim_n demotes chunks cleanly.
e7_n2() { mkrun "$1"; case " $* " in *" DRV_REH_POOL=1 "*) printf 'pair.pool.init_mib 26\n' >> "$1/pair.txt" ;; esac; printf 'BGEN 0 40 slot_read=1 %s\nBGEN 1 6 slot_read=1 %s\nQUIT\n' "$(kids 1 20)" "$(kids 101 130)" > "$1/in.txt"; local f=$1; shift; drive "$f" "$f/in.txt" $ID3ENV DRV_MSF=1 DRV_DSPARK=1 DRV_HUB=1 STRATA_ONE_READ_CHUNK=8 DRV_REH=1 "$@"; }
e7_n2 "$W/e7b" DRV_REH_SLABS=26 DRV_REH_POOL=1 STRATA_ONE_PLACE_POOL=elastic STRATA_ONE_PLACE_POOL_MIN_MIB=1
[ "$RC" = 0 ] && has "$OUT" "BDONE 0 40 length" && has "$OUT" "BDONE 1 6 length" && ! has "$OUT" "capacity_refused" || fail "E7b: 2 slots with 26 resident slabs: both requests must be admitted: rc $RC $(printf '%s\n' "$OUT" | grep '^ERR\|^BDONE') $(printf '%s\n' "$ERR" | tail -3 | cut -c1-200)"
echo "RUN  E7b: the n2 form (2 slots, MSF on, reserve 304 MiB above V_clean): 26 resident slabs count; both requests end with BDONE, no refusal"
# E7c: with no slab to demote the rule still refuses (the budget is short): the second request gets the ERR line with reserve_mib 304
e7_n2 "$W/e7c" DRV_REH_SLABS=0
has "$OUT" '"free_mib":71,"need_mib":0,"reserve_mib":304' || fail "E7c: 2 slots and no slab to demote: the second request must be refused with free_mib 71 and reserve_mib 304: rc $RC $(printf '%s\n' "$OUT" | grep '^ERR\|^BDONE')"
echo "RUN  E7c: the n2 form with no slab to demote: request 2 is refused (free_mib 71, reserve_mib 304): the rule still refuses when nothing can give room"
# E7d (PREFAULT-gates Fault 1 / PREFAULT-ink Fault 1): n2 with STRATA_ONE_PLACE_POOL unset (Inkling2 default env: fam->work demotes its own elastic chunks)
rm -rf "$W/e7d"; e7_n2 "$W/e7d" DRV_REH_SLABS=26
[ "$RC" = 0 ] && has "$OUT" "BDONE 0 40 length" && has "$OUT" "BDONE 1 6 length" && ! has "$OUT" "capacity_refused" || fail "E7d: 2 slots with 26 resident slabs and STRATA_ONE_PLACE_POOL unset (fam->work demotes): both requests must be admitted: rc $RC $(printf '%s\n' "$OUT" | grep '^ERR\|^BDONE') $(printf '%s\n' "$ERR" | tail -3 | cut -c1-200)"
echo "RUN  E7d: the n2 form with STRATA_ONE_PLACE_POOL unset (Inkling2 default env): fam->work handles demotion; both requests end with BDONE, no refusal"
}
e7_block

# H (ILOOP-FIX12 finding 2): the stub gives effective_max_ctx() 0 before init and 3000 after init (cfg 4096): the slots, the argument --max-context and the STATE line use 3000
mkrun "$W/h"; printf 'GEN 6 5,6\nQUIT\n' > "$W/h/in.txt"
DRVARGS=3000 drive "$W/h" "$W/h/in.txt"
unset DRVARGS
[ "$RC" = 0 ] || fail "H: the run with the effective context 3000: exit $RC: $OUT $ERR"
has "$OUT" "READY 3000" || fail "H: no READY line with the effective context 3000: $OUT"
has "$LOG" "alloc(0,3000)" && has "$LOG" "alloc(1,3000)" || fail "H: the 2 slots must be allocated with the effective context 3000 (the one main got --max-context 3000): $LOG"
has "$ERR" '"max_ctx":"3000"' || fail "H: the STATE line must show max_ctx 3000: $ERR"
[ "$(cnt "$LOG" init)" = 1 ] || fail "H: init must run one time: $LOG"
echo "RUN  H: effective_max_ctx() is 0 before init and 3000 after it (cfg 4096): READY 3000, alloc(0,3000) and alloc(1,3000), STATE max_ctx 3000 (Seam::start reads it after init; serve_one_loop gives the cfg value 4096)"

# ---------------------------------------------------------------- the runtime mutation: init before seam.start must fail run A
if [ "${ILOOP_SKIP_MUTATION:-0}" != 1 ]; then
    python3 -I -B - "$SRC" "$W/mut_rt.cpp" <<'PY' || fail "cannot build the runtime mutation"
import sys
s = open(sys.argv[1], encoding="utf-8").read()
old = "    ink_one_seam::Seam seam;\n"
assert s.count(old) == 1
open(sys.argv[2], "w", encoding="utf-8").write(s.replace(old, "    { std::string e0; backend.init(mf, cfg.bopts, e0); }\n" + old))
PY
    $CXX $FL -DINK_ONE_LOOP -DILOOP_MAIN_FILE="\"$W/mut_rt.cpp\"" $INC -I"$S/src/inkling2" -I"$M4" -c "$M4/drv.cpp" -o "$M4/drv_m.o" 2> "$M4/drv_m.txt" || { head -20 "$M4/drv_m.txt"; fail "the runtime mutation does not build"; }
    $CXX -pthread "$M4/drv_m.o" "$M4/om.o" -o "$M4/drv_m" 2> "$M4/link_m.txt" || { head -20 "$M4/link_m.txt"; fail "the runtime mutation does not link"; }
    DRV="$M4/drv_m" drive "$W/a" "$W/a/in.txt"
    unset DRV
    [ "$(cnt "$LOG" init)" = 2 ] || fail "the runtime mutation (init before seam.start) was NOT visible in the log of the backend: $LOG"
    echo "MUT  caught (run A): init before seam.start = 2 init calls in the log of the backend (the check wants 1)"
    # ILOOP-FIX12 finding 2: a Seam::start that does not read effective_max_ctx() (a scratch copy of the header, found first because the copy of ink_main.cpp is in the same folder) must fail case H
    SEAMH="$S/src/inkling2/ink_one_seam.h"
    python3 -I -B - "$SRC" "$SEAMH" "$W" <<'PY' || fail "cannot build the mutation of case H"
import sys
src, seam, w = sys.argv[1], sys.argv[2], sys.argv[3]
open(w + "/mut_eff.cpp", "w", encoding="utf-8").write(open(src, encoding="utf-8").read())
h = open(seam, encoding="utf-8").read()
old = "const int eff = st_.be->effective_max_ctx();"
assert h.count(old) == 1
open(w + "/ink_one_seam.h", "w", encoding="utf-8").write(h.replace(old, "const int eff = 0;"))
PY
    $CXX $FL -DINK_ONE_LOOP -DILOOP_MAIN_FILE="\"$W/mut_eff.cpp\"" $INC -I"$M4" -c "$M4/drv.cpp" -o "$M4/drv_e.o" 2> "$M4/drv_e.txt" || { head -20 "$M4/drv_e.txt"; fail "the mutation of case H does not build"; }
    $CXX -pthread "$M4/drv_e.o" "$M4/om.o" -o "$M4/drv_e" 2> "$M4/link_e.txt" || { head -20 "$M4/link_e.txt"; fail "the mutation of case H does not link"; }
    DRV="$M4/drv_e" DRVARGS=3000 drive "$W/h" "$W/h/in.txt"
    unset DRV DRVARGS
    has "$OUT" "READY 3000" && fail "the mutation of case H (the effective context is not read) was NOT visible: $OUT"
    has "$OUT" "READY 4096" || fail "the mutation of case H: expected READY 4096, got: $OUT $ERR"
    echo "MUT  caught (case H): Seam::start without effective_max_ctx() gives READY 4096 in place of READY 3000"
    # U9 (case J2): a wrap whose restore call never reaches the backend (ink_one_port.h:364 returns -1 at once: the stub restore is not called) must fail the check of the second request.
    # The copy of ink_main.cpp, a copy of ink_one_seam.h and the changed ink_one_port.h stand in one folder: the quote include finds the copies first.
    MP="$W/mp"; mkdir -p "$MP"
    cp "$SRC" "$MP/ink_main.cpp"; cp "$S/src/inkling2/ink_one_seam.h" "$MP/ink_one_seam.h"
    python3 -I -B - "$S/src/inkling2/ink_one_port.h" "$MP/ink_one_port.h" <<'PY' || fail "cannot build the mutation of case J2 (the port)"
import sys
h = open(sys.argv[1], encoding="utf-8").read()
old = "return w->c_.be->restore_prompt_checkpoint(slot, static_cast<int>(pos)) ? 0 : -1;"
assert h.count(old) == 1
open(sys.argv[2], "w", encoding="utf-8").write(h.replace(old, "return -1;"))
PY
    $CXX $FL -DINK_ONE_LOOP -DILOOP_MAIN_FILE="\"$MP/ink_main.cpp\"" $INC -I"$M4" -c "$M4/drv.cpp" -o "$M4/drv_p.o" 2> "$M4/drv_p.txt" || { head -20 "$M4/drv_p.txt"; fail "the mutation of case J2 does not build"; }
    $CXX -pthread "$M4/drv_p.o" "$M4/om.o" -o "$M4/drv_p" 2> "$M4/link_p.txt" || { head -20 "$M4/link_p.txt"; fail "the mutation of case J2 does not link"; }
    mkrun "$W/j2p"
    DRV="$M4/drv_p" two_req "$W/j2p" "$(rng 1 600)" "$(rng 1 600),$(rng 9001 9040)"
    if ckpt_reuse_check; then fail "the mutation of case J2 (the wrap does not call restore_prompt_checkpoint) was NOT caught"; fi
    echo "MUT  caught (case J2): the wrap without the call of restore_prompt_checkpoint: $(printf %s "$J2WHY" | tr "\n" " ")" | cut -c1-230
    # ID3 U-E2E: one mutation in each merged unit (RULING-ID3-UNITS.md section 3 U-E2E, and U-WORK). Each is a scratch copy of the files of the unit; the driver (and the one main) of the copy runs the cases E1 to E6 in a subshell; a case must fail.
    # A copy of the wrap, the seam, the hub or the sched adapter stands in one folder with a copy of ink_main.cpp (the quote include finds the copies first); a copy of the one main stands with copies of core, opt and trace (with a folder missing, the headers come 2 times: from the copy and from the tree).
    mcopy() {   # $1 = the file, $2 = the copy, $3 = the old text (exactly once), $4 = the new text
        python3 -I -B - "$1" "$2" "$3" "$4" <<'PY' || fail "E mutation: cannot build the copy $2 (the text is not there exactly once: $3)"
import sys
s = open(sys.argv[1], encoding="utf-8").read()
if s.count(sys.argv[3]) != 1:
    sys.exit(3)
open(sys.argv[2], "w", encoding="utf-8").write(s.replace(sys.argv[3], sys.argv[4]))
PY
    }
    e_mut() {   # $1 = name, $2 = the ink_main.cpp that the driver includes, $3 = the one_main.cpp to build: the objects of the run stay when the file is the file of the tree
        local n=$1 mainf=$2 omsrc=$3 blk=${4:-e_block} dobj="$M4/drv.o" oobj="$M4/om.o"
        if [ "$mainf" != "$SRC" ]; then
            dobj="$M4/drv_$n.o"
            $CXX $FL -DINK_ONE_LOOP -DILOOP_MAIN_FILE="\"$mainf\"" $INC -I"$M4" -c "$M4/drv.cpp" -o "$dobj" 2> "$M4/drv_$n.txt" || { head -20 "$M4/drv_$n.txt"; fail "E mutation $n: the driver does not build"; }
        fi
        if [ "$omsrc" != "$S/src/one/one_main.cpp" ]; then
            oobj="$M4/om_$n.o"
            $CXX $FL -DINK_ONE_LOOP -DSTRATA_ONE_NO_MAIN $INC -I"$S/src/one" -c "$omsrc" -o "$oobj" 2> "$M4/om_$n.txt" || { head -20 "$M4/om_$n.txt"; fail "E mutation $n: one_main.cpp does not build"; }
        fi
        $CXX -pthread "$dobj" "$oobj" -o "$M4/drv_$n" 2> "$M4/link_$n.txt" || { head -20 "$M4/link_$n.txt"; fail "E mutation $n: the link fails"; }
        local rc=0
        E_OUT=$( export DRV="$M4/drv_$n"; $blk 2>&1 ) || rc=$?
        [ "$rc" != 0 ] || fail "E mutation $n was NOT caught by the cases of $blk"
        echo "MUT  caught ($blk): $n: $(printf '%s\n' "$E_OUT" | grep '^FAIL I-LOOP' | head -1 | cut -c14-190)"
    }
    EM="$W/em"; mkdir -p "$EM"
    # U-MAIN: no keep_k call in the plan hook (the K cap and the read-first pick)
    mkdir -p "$EM/a"; cp -r "$S/src/one/core" "$S/src/one/opt" "$S/src/one/trace" "$EM/a/"
    mcopy "$S/src/one/one_main.cpp" "$EM/a/one_main.cpp" "sched.keep_k(s, n, sole); " ""
    e_mut u_main_no_keep_k "$SRC" "$EM/a/one_main.cpp"
    # U-MAIN: read_queued not set (no df2_read_end call for a read step)
    mkdir -p "$EM/b"; cp -r "$S/src/one/core" "$S/src/one/opt" "$S/src/one/trace" "$EM/b/"
    mcopy "$S/src/one/one_main.cpp" "$EM/b/one_main.cpp" "step.hooks.read_queued = [&draft](sv::Req& r) { if (draft.hooks.read_end) draft.hooks.read_end(r.slot, r.prompt_len); };" "(void) 0;"
    e_mut u_main_no_read_queued "$SRC" "$EM/b/one_main.cpp"
    # U-FUSED: the tap rule of a family with a fused step removed (a plain pass asks for no tap rows when no port drafter needs them)
    mkdir -p "$EM/c"; cp -r "$S/src/one/core" "$S/src/one/opt" "$S/src/one/trace" "$EM/c/"; cp "$S/src/one/one_main.cpp" "$EM/c/one_main.cpp"
    mcopy "$S/src/one/core/one_serve_draft.hpp" "$EM/c/core/one_serve_draft.hpp" "step_.want_taps = on && (n_tap_ > 0 || (cfg.allow_fused && fam_->fused_step != nullptr));" "step_.want_taps = on && n_tap_ > 0;"
    e_mut u_fused_no_tap_rule "$SRC" "$EM/c/one_main.cpp"
    # U-WRAP: bind = dpsser_bind for all (no df2_bind_slot under MSF)
    mkdir -p "$EM/d"; cp "$SRC" "$EM/d/ink_main.cpp"; cp "$S/src/inkling2/ink_one_seam.h" "$EM/d/"
    mcopy "$S/src/inkling2/ink_one_port.h" "$EM/d/ink_one_port.h" "if (be->msf_active()) be->df2_bind_slot(slot); else be->dpsser_bind(slot);" "be->dpsser_bind(slot);"
    e_mut u_wrap_bind_dpsser "$EM/d/ink_main.cpp" "$S/src/one/one_main.cpp"
    # U-WRAP: the fused forest call not set (the forest runs one slot after the other)
    mkdir -p "$EM/e"; cp "$SRC" "$EM/e/ink_main.cpp"; cp "$S/src/inkling2/ink_one_seam.h" "$EM/e/"
    mcopy "$S/src/inkling2/ink_one_port.h" "$EM/e/ink_one_port.h" "if (c_.draft_ok && c_.forest_slots >= 2) fam_.fused_forest = &Wrap::t_fused_forest;" ""
    e_mut u_wrap_no_fused_forest "$EM/e/ink_main.cpp" "$S/src/one/one_main.cpp"
    # U-WORK: the depth of the work call not kept (the probe of the backend gives 0)
    mkdir -p "$EM/f"; cp "$SRC" "$EM/f/ink_main.cpp"; cp "$S/src/inkling2/ink_one_seam.h" "$EM/f/"
    mcopy "$S/src/inkling2/ink_one_port.h" "$EM/f/ink_one_port.h" "depth_ = depth < 0 ? 0 : depth;" "depth_ = 0; (void) depth;"
    e_mut u_work_depth_zero "$EM/f/ink_main.cpp" "$S/src/one/one_main.cpp"
    # U-WORK: the work call not set in the wrap (no work flag, no recorder call)
    mkdir -p "$EM/g"; cp "$SRC" "$EM/g/ink_main.cpp"; cp "$S/src/inkling2/ink_one_seam.h" "$EM/g/"
    mcopy "$S/src/inkling2/ink_one_port.h" "$EM/g/ink_one_port.h" "fam_.work = &Wrap::t_work;   // ID3 U-WORK" "(void) 0;"
    e_mut u_work_not_set "$EM/g/ink_main.cpp" "$S/src/one/one_main.cpp"
    # E5: the hub does not write the policy name into the STATE table
    mkdir -p "$EM/h"; cp "$SRC" "$EM/h/ink_main.cpp"; cp "$S/src/inkling2/ink_one_hub.h" "$EM/h/"
    mcopy "$S/src/inkling2/ink_one_sched.h" "$EM/h/ink_one_sched.h" 'strata_one_state_str("sched", "policy", one_sched_name(r.policy));' "(void) 0;"
    e_mut e5_no_policy_name "$EM/h/ink_main.cpp" "$S/src/one/one_main.cpp"
    # ID3-REH-DIAG: the seam does not take the budget of the backend (the state at 9e8aee0): E7a gets the refusal of the box
    mkdir -p "$EM/i"; cp "$SRC" "$EM/i/ink_main.cpp"
    mcopy "$S/src/inkling2/ink_one_seam.h" "$EM/i/ink_one_seam.h" "if (st_.be->reserve_budget(&vc, &fb, &resident)) {" "if (false && st_.be->reserve_budget(&vc, &fb, &resident)) {"
    e_mut reh_no_budget "$EM/i/ink_main.cpp" "$S/src/one/one_main.cpp" e7_block
    # ID3-REH-DIAG: the one main fails to reclaim chunks from its expert pool: E7b gets capacity_refused
    mkdir -p "$EM/j"; cp -r "$S/src/one/core" "$S/src/one/opt" "$S/src/one/trace" "$EM/j/"
    mcopy "$S/src/one/one_main.cpp" "$EM/j/one_main.cpp" "if (!e.pools.has_experts() || strata::one::mover::reclaim_n(*e.pools.experts, e.pools.mv, o.n_demote, !e.paged) < o.n_demote)" "if (true)"
    e_mut reh_core_demotes "$SRC" "$EM/j/one_main.cpp" e7_block
fi
echo "PASS I-LOOP"
