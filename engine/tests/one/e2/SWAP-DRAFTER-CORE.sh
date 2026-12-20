#!/bin/bash
# SWAP-DRAFTER-CORE.sh - RED-first host test for ONE Core default SWAP_DRAFTER (O-07, O-17). ASD-STE100.
# Needs g++ and python3 only (no CUDA, no card, no box). Scratch lives under $HOME, never /tmp.
# Tests:
#   D1  Built-in fused/MTP drafter (STRATA_ONE_DRAFTER=mtp-q4, TOY_FUSED=2, TOY_NOPAGE=1):
#       - GEN before swap runs fused drafter (TOYFUSED > 0)
#       - SWAP_DRAFTER off -> SWAPOK (kind=off, drain_ms=), GEN generates identical tokens with 0 fused calls, STATE drafter active=0
#       - SWAP_DRAFTER bogus -> SWAPERR (unsupported_drafter, no drain), GEN still runs with 0 fused calls
#       - SWAP_DRAFTER mtp-q4 foo=bar -> SWAPERR (unknown key)
#       - SWAP_DRAFTER mtp-q4 kind=mtp-q4 id=dr-on -> SWAPOK (kind=mtp-q4, id=dr-on, drain_ms=), GEN resumes fused calls, STATE drafter active=1
#       - SWAP_DRAFTER on -> SWAPOK
#   D2  SWAP_MODEL reload preserves SWAP_DRAFTER behavior (off -> GEN 0 fused -> mtp-q4 -> GEN fused > 0)
#   D3  Lookup drafter (STRATA_ONE_DRAFTER=lookup): off stops draft proposals, lookup kind=lookup re-enables and resets state
#   D4  Comma-separated drafter list (STRATA_ONE_DRAFTER=mtp-q4,lookup): off -> lookup kind=lookup -> mtp-q4 kind=mtp-q4
#   D5  No drafter configured (STRATA_ONE_DRAFTER unset): SWAP_DRAFTER mtp-q4 / on / bogus return SWAPERR (unsupported_drafter)
#   D6  Custom family handler (TOY_CUSTOM_DRAFTER=1 in serve_bind, Inkling2 pattern): core does NOT overwrite family begin_drafter/run_drafter
#   D7  Real DSpark and lookup ports, fused priority, read hooks and conflicting selectors
#   D8  A configured but unavailable lookup cannot claim a fused-only family
set -u
trap '' PIPE
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(cd "$D/../../.." && pwd)
SRC=${ONE_MAIN_SRC:-$S/src/one/one_main.cpp}
BASE_TMP=${SWAP_DRAFTER_TMP:-$HOME}
case "$BASE_TMP" in
  /tmp|/tmp/*) echo "FAIL SWAP-DRAFTER-CORE: scratch must not be under /tmp"; exit 2 ;;
esac
O=$(mktemp -d "$BASE_TMP/.swap_drafter_core.XXXXXX") || exit 2
trap 'rm -rf "$O"' EXIT
F="-std=c++17 -Wall -Wextra -Werror -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -pthread"
NFAIL=0
pass() { echo "CASE $1 PASS"; }
fail() { echo "FAIL SWAP-DRAFTER-CORE: $*"; NFAIL=$((NFAIL + 1)); }

[ -f "$SRC" ] || { echo "FAIL SWAP-DRAFTER-CORE: $SRC does not exist"; exit 2; }

cat > "$O/toy_tu.cpp" <<'CPP'
#define strata_one_family toy_strata_one_family_base
#define strata_one_open_reader toy_open_reader_base
#define strata_one_dev_read toy_dev_read_base
#include "toy_family.hpp"
#undef strata_one_family
#undef strata_one_open_reader
#undef strata_one_dev_read
#include "opt/one_dspark.hpp"
#include <fstream>
#include <sstream>
#include "strata/core/vmm.hpp"
namespace {
std::string g_path;
typedef int (*open_fn)(strata_family*, const strata_reader*, char*, size_t);
typedef int (*serve_bind_fn)(strata_family*, void*, void*, char*, size_t);
open_fn g_base_open = nullptr;
serve_bind_fn g_base_bind = nullptr;
int (*g_base_fused)(strata_family*, int, int32_t, int64_t, const strata_dr_budget*, int32_t*, int, int*, int*) = nullptr;

bool slurp(const std::string& p, std::string* out) {
    std::ifstream in(p);
    if (!in) return false;
    std::stringstream ss;
    ss << in.rdbuf();
    *out = ss.str();
    return true;
}

int w_open(strata_family* f, const strata_reader* file, char* why, size_t nwhy) {
    const int rc = g_base_open(f, file, why, nwhy);
    if (rc != 0) return rc;
    toy::Fam* g = static_cast<toy::Fam*>(f->self);
    std::string txt;
    if (slurp(g_path, &txt)) {
        const size_t k = txt.find("m.vocab ");
        if (k != std::string::npos) {
            const int v = std::atoi(txt.c_str() + k + 8);
            g->V = v;
            g->W = v;
        }
    }
    return 0;
}

int w_fused(strata_family* f, int slot, int32_t anchor, int64_t pos, const strata_dr_budget* b, int32_t* emit, int cap, int* n_emit, int* n_drafted) {
    const int rc = g_base_fused(f, slot, anchor, pos, b, emit, cap, n_emit, n_drafted);
    if (rc == 0) {
        std::printf("TOYFUSED %d\n", static_cast<toy::Fam*>(f->self)->fused_calls);
        std::fflush(stdout);
    }
    return rc;
}

int w_probe(strata_family*, const char* const* shards, int n, strata_one_facts* out, char* why, size_t nwhy) {
    std::string txt;
    if (n < 1 || !slurp(shards[0], &txt)) { std::snprintf(why, nwhy, "toy cannot read"); return -1; }
    std::istringstream ls(txt);
    std::string line;
    while (std::getline(ls, line)) {
        const size_t sp = line.find(' ');
        if (sp != std::string::npos) strata_one_set(out, line.substr(0, sp).c_str(), line.substr(sp + 1).c_str());
    }
    return 0;
}

// The production DSpark port with a deterministic host net. A sampled request
// bypasses fused_step, so both attached ports get real propose calls.
struct Net {
    bool bound() const { return true; }
    int open(const strata_dr_target*, char*, size_t) { return 0; }
    void unbind() {}
    bool ready(int, int64_t) const { return true; }
    int cap(int) const { return 1; }
    int draft(int, int32_t a, int64_t, int32_t* ids, float* conf, int) {
        std::puts("DSPARK");
        ids[0] = (a + 1) % 16;
        conf[0] = 1;
        return 1;
    }
    void observe(int, const strata_dr_taps*, int64_t, int) {}
    void reset(int) {}
};
int w_ds_bind(strata_family*, void*, void* draft, char*, size_t) {
    static one_dspark::Object<Net> ds(Net{}, [](const float*, int n) { return n; });
    auto& d = *static_cast<strata::one::serve::Draft*>(draft);
    d.add(&ds.drafter, nullptr, "dspark");
    d.hooks.read_end = [](int, int) { std::puts("READEND"); };
    return 0;
}

int w_custom_bind(strata_family* f, void* keep, void* draft, char* why, size_t nwhy) {
    if (g_base_bind != nullptr) {
        const int rc = g_base_bind(f, keep, draft, why, nwhy);
        if (rc != 0) return rc;
    }
    strata::one::serve::Keep* k = static_cast<strata::one::serve::Keep*>(keep);
    static std::string custom_id;
    k->swap.begin_drafter = [](const std::string& line, bool, std::string& err) -> bool {
        strata::one::proto::ParsedSwap ps;
        if (!strata::one::proto::parse_swap_cmd(line, ps, err)) return false;
        if (ps.paths.size() == 1 && ps.paths[0] == "off") {
            err = "custom-no-off";
            return false;
        }
        custom_id = ps.id;
        return true;
    };
    k->swap.run_drafter = [](double, std::string& text) -> bool {
        text = "custom-df2 " + custom_id;
        return true;
    };
    return 0;
}
}  // namespace

strata_family* strata_one_family(void) {
    strata_family* f = toy_strata_one_family_base();
    if (std::getenv("TOY_NOPAGE") != nullptr) f->kv_pos_bytes = nullptr;
    if (std::getenv("TOY_NO_VERIFY")) f->verify_max = 1;
    if (std::getenv("TOY_DS")) f->serve_bind = w_ds_bind;
    g_base_open = f->open;
    f->open = w_open;
    f->probe_file = w_probe;
    if (f->fused_step != nullptr) {
        f->drafter_kind = std::getenv("TOY_DS") || std::getenv("TOY_NO_VERIFY") ? "dspark" : "mtp-q4";
        g_base_fused = f->fused_step;
        f->fused_step = w_fused;
    }
    if (std::getenv("TOY_CUSTOM_DRAFTER") != nullptr) {
        g_base_bind = f->serve_bind;
        f->serve_bind = w_custom_bind;
    }
    return f;
}
int strata_one_open_reader(const std::vector<std::string>& shards, strata_reader* out, std::string* why) {
    g_path = shards.empty() ? "" : shards[0];
    return toy_open_reader_base(shards, out, why);
}
bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* room, std::string* why) {
    return toy_dev_read_base(in, room, why);
}
namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 2097152; }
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

# Count calls at the lookup boundary without replacing its implementation.
cat > "$O/main.cpp" <<'CPP'
#include "lookup_spy.hpp"
#include MAIN_SOURCE
CPP
nice -n 19 g++ $F -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$D" -DMAIN_SOURCE=\""$SRC"\" "$O/main.cpp" "$O/toy_tu.cpp" -o "$O/one_swap_dr" 2> "$O/build.err" \
    || { echo "FAIL SWAP-DRAFTER-CORE: compile failed: $(cat "$O/build.err")"; exit 2; }
BIN="$O/one_swap_dr"

mk() {
    local d=$1 vocab=${2:-16} eos=${3:-9}
    mkdir -p "$d"
    printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$d/profile.txt"
    printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$d/pc.txt"
    cat > "$d/pair.txt" <<'EOF'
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
keep.max_defer 8
pair.serve.top_k_cap 128
pair.serve.finite_stride 67
pair.serve.loop_min_len 96
pair.serve.loop_max_period 32
pair.serve.loop_short_period 4
pair.serve.loop_short_reps 24
pair.serve.loop_long_reps 10
pair.serve.top_k_default 64
pair.serve.last_n_default 64
pair.draft.max_draft 3
pair.draft.head_tree 8
pair.draft.head_fused 8
pair.draft.forest 2
EOF
    printf 'arch toy\nnum_hidden_layers 4\nhidden_size 8\nvocab %s\neos_token_id %s\ntoy.width 3\nreserve.m_forest_cap 8\nreserve.t1_stage_mib 33\nreserve.kv_move_visit_kb 3.0\nreserve.drafter_slot_mib 0\nreserve.drafter_kv_step_mib 0\n' "$vocab" "$eos" > "$d/facts.txt"
    printf 'm.vocab %s\nm.eos_token_id %s\nm.toy.width 3\n' "$vocab" "$eos" > "$d/M.bin"
}

mk "$O/A" 16 9
mk "$O/B" 20 11

# Drive all behavioral cases sequentially over interactive pipes (waits for READY / DONE / SWAPOK / SWAPERR / ERR per command).
python3 -I -B - "$BIN" "$O/A" "$O/B" "$D/../battery/swap.py" <<'PY'
import json, os, runpy, subprocess, sys

swap = runpy.run_path(sys.argv[4])
BIN, A, B = sys.argv[1:4]
FAILS = 0


def ok(name):
    print("CASE %s PASS" % name)


def bad(name, msg):
    global FAILS
    print("FAIL SWAP-DRAFTER-CORE: %s: %s" % (name, msg))
    FAILS += 1


def drive(d, cmds, dr="", extra=None):
    env = {
        "STRATA_ONE_PROFILE": os.path.join(d, "profile.txt"),
        "STRATA_ONE_PC": os.path.join(d, "pc.txt"),
        "STRATA_ONE_PAIR": os.path.join(d, "pair.txt"),
        "ASAN_OPTIONS": "detect_leaks=0",
    }
    if dr:
        env["STRATA_ONE_DRAFTER"] = dr
    if extra:
        env.update(extra)
    # Multiple STATE records can fill an unread stderr pipe.
    log = open(os.path.join(d, "engine.log"), "w+")
    def read_log():
        log.seek(0)
        with log:
            return log.read()
    p = subprocess.Popen(
        [BIN, "--serve", "--model", os.path.join(d, "M.bin"), "--model-facts", os.path.join(d, "facts.txt")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
        text=True, bufsize=1, env=env,
    )
    info = []
    while True:
        ln = p.stdout.readline()
        if not ln:
            err = read_log()
            p.wait()
            raise RuntimeError("EOF before READY (rc=%d err=%s)" % (p.returncode, err))
        ln = ln.rstrip("\n")
        info.append(ln)
        if ln.startswith("READY "):
            break
    results = []
    for cmd in cmds:
        p.stdin.write(cmd + "\n")
        p.stdin.flush()
        seg = []
        while True:
            ln = p.stdout.readline()
            if not ln:
                err = read_log()
                p.wait()
                raise RuntimeError("EOF during %s (rc=%d err=%s)" % (cmd, p.returncode, err))
            ln = ln.rstrip("\n")
            seg.append(ln)
            if ln.startswith(("DONE ", "SWAPOK ", "SWAPERR ", "ERR ")):
                results.append(seg)
                break
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.stdin.close()
    rc = p.wait(timeout=15)
    err = read_log()
    trailing = p.stdout.read()
    if trailing:
        raise RuntimeError("unexpected output after final reply: " + trailing)
    return rc, info, results, err.splitlines()


def toks(seg):
    return [l for l in seg if l.startswith("T ")]


def fused(seg):
    return [l for l in seg if l.startswith("TOYFUSED ")]


def drafter_states(err_lines):
    out = []
    for l in err_lines:
        if l.startswith("[one-core] STATE "):
            j = json.loads(l[len("[one-core] STATE "):])
            d = j.get("g", {}).get("drafter")
            if d is not None:
                out.append(d.get("active"))
    return out


# D1: Built-in MTP drafter (mtp-q4, TOY_FUSED=2, TOY_NOPAGE=1)
try:
    rc, _, res, err = drive(
        A,
        [
            "GEN 8 3",
            "SWAP_DRAFTER off id=dr-off",
            "GEN 8 3",
            "SWAP_DRAFTER bogus id=dr-bad",
            "GEN 8 3",
            "SWAP_DRAFTER mtp-q4 foo=bar",
            "SWAP_DRAFTER mtp-q4 kind=mtp-q4 id=dr-on",
            "GEN 8 3",
            "SWAP_DRAFTER on id=dr-on2",
        ],
        dr="mtp-q4",
        extra={"TOY_NOPAGE": "1", "TOY_FUSED": "2"},
    )
    if rc != 0:
        bad("D1", "exit %d: %s" % (rc, "\n".join(err[-10:])))
    elif not fused(res[0]):
        bad("D1", "initial GEN had 0 fused calls: %s" % res[0])
    elif not (res[1][-1].startswith("SWAPOK ") and "kind=off" in res[1][-1] and "id=dr-off" in res[1][-1] and "drain_ms=" in res[1][-1]):
        bad("D1", "SWAP_DRAFTER off reply: %s" % res[1])
    elif fused(res[2]) or toks(res[2]) != toks(res[0]):
        bad("D1", "while off: fused=%d toks_eq=%s" % (len(fused(res[2])), toks(res[2]) == toks(res[0])))
    elif not (res[3][-1].startswith("SWAPERR ") and "unsupported_drafter" in res[3][-1]):
        bad("D1", "SWAP_DRAFTER bogus reply: %s" % res[3])
    elif fused(res[4]) or toks(res[4]) != toks(res[0]):
        bad("D1", "after refused bogus: fused=%d" % len(fused(res[4])))
    elif not (res[5][-1].startswith("SWAPERR ") and "unknown key" in res[5][-1]):
        bad("D1", "unknown key foo=bar reply: %s" % res[5])
    elif not (res[6][-1].startswith("SWAPOK ") and "kind=mtp-q4" in res[6][-1] and "id=dr-on" in res[6][-1] and "drain_ms=" in res[6][-1]):
        bad("D1", "SWAP_DRAFTER mtp-q4 reply: %s" % res[6])
    elif not fused(res[7]) or toks(res[7]) != toks(res[0]):
        bad("D1", "after re-enable: fused=%d toks_eq=%s" % (len(fused(res[7])), toks(res[7]) == toks(res[0])))
    elif not res[8][-1].startswith("SWAPOK "):
        bad("D1", "SWAP_DRAFTER on reply: %s" % res[8])
    elif drafter_states(err) != ["0", "1", "1", "1"]:
        bad("D1", "STATE drafter active sequence expected ['0','1','1','1'], got %s" % drafter_states(err))
    else:
        ok("D1")
except Exception as e:
    bad("D1", str(e))

# D2: SWAP_MODEL reload preserves SWAP_DRAFTER behavior
try:
    rc, _, res, err = drive(
        A,
        [
            "SWAP_MODEL --model %s id=sw-b" % os.path.join(B, "M.bin"),
            "GEN 8 3",
            "SWAP_DRAFTER off id=post-off",
            "GEN 8 3",
            "SWAP_DRAFTER mtp-q4 kind=mtp-q4 id=post-on",
            "GEN 8 3",
        ],
        dr="mtp-q4",
        extra={"TOY_NOPAGE": "1", "TOY_FUSED": "2"},
    )
    if rc != 0:
        bad("D2", "exit %d" % rc)
    elif not (res[0][-1].startswith("SWAPOK ") and res[2][-1].startswith("SWAPOK ") and res[4][-1].startswith("SWAPOK ")):
        bad("D2", "unexpected swap replies: %s / %s / %s" % (res[0][-1], res[2][-1], res[4][-1]))
    elif not fused(res[1]) or fused(res[3]) or not fused(res[5]):
        bad("D2", "bad fused counts: %d %d %d" % (len(fused(res[1])), len(fused(res[3])), len(fused(res[5]))))
    else:
        ok("D2")
except Exception as e:
    bad("D2", str(e))

# D3: Lookup drafter (STRATA_ONE_DRAFTER=lookup)
try:
    rc, _, res, err = drive(
        A,
        [
            "GEN 6 3,4,5,6,7,3,4,5",
            "SWAP_DRAFTER off id=lk-off",
            "GEN 6 3,4,5,6,7,3,4,5",
            "SWAP_DRAFTER lookup kind=lookup id=lk-on",
            "GEN 6 3,4,5,6,7,3,4,5",
        ],
        dr="lookup",
    )
    if rc != 0:
        bad("D3", "exit %d" % rc)
    elif not (res[1][-1].startswith("SWAPOK ") and "kind=off" in res[1][-1]):
        bad("D3", "lookup off reply: %s" % res[1][-1])
    elif not (res[3][-1].startswith("SWAPOK ") and "kind=lookup" in res[3][-1]):
        bad("D3", "lookup on reply: %s" % res[3][-1])
    elif toks(res[2]) != toks(res[0]) or toks(res[4]) != toks(res[0]):
        bad("D3", "tokens differed across lookup toggle")
    else:
        last = json.loads([l for l in err if l.startswith("[one-core] STATE ")][-1][len("[one-core] STATE "):])
        d = last.get("g", {}).get("draft", {})
        if int(d.get("offered", "0")) <= 0 or last.get("g", {}).get("drafter", {}).get("active") != "1":
            bad("D3", "expected offered > 0 and drafter active=1, got %s" % last.get("g"))
        else:
            ok("D3")
except Exception as e:
    bad("D3", str(e))

# D4: Comma-separated drafter list (mtp-q4,lookup)
try:
    rc, _, res, err = drive(
        A,
        [
            "SWAP_DRAFTER off id=m-off",
            "SWAP_DRAFTER lookup kind=lookup id=m-lk",
            "SWAP_DRAFTER mtp-q4 kind=mtp-q4 id=m-mtp",
        ],
        dr="mtp-q4,lookup",
        extra={"TOY_NOPAGE": "1", "TOY_FUSED": "2"},
    )
    if rc == 0 and all(r[-1].startswith("SWAPOK ") for r in res):
        ok("D4")
    else:
        bad("D4", "rc=%d replies=%s" % (rc, [r[-1] for r in res]))
except Exception as e:
    bad("D4", str(e))

# D5: No drafter configured -> SWAP_DRAFTER mtp-q4 / on / bogus return SWAPERR
try:
    rc, _, res, err = drive(
        A,
        ["SWAP_DRAFTER mtp-q4", "SWAP_DRAFTER on", "SWAP_DRAFTER bogus"],
        dr="",
    )
    if rc == 0 and all(r[-1].startswith("SWAPERR ") and "unsupported_drafter" in r[-1] for r in res):
        ok("D5")
    else:
        bad("D5", "rc=%d replies=%s" % (rc, [r[-1] for r in res]))
except Exception as e:
    bad("D5", str(e))

# D6: Custom family handler (Inkling2 pattern) is NOT overwritten
try:
    rc, _, res, err = drive(
        A,
        ["SWAP_DRAFTER /fake/df2.safetensors id=c1", "SWAP_DRAFTER off"],
        dr="mtp-q4",
        extra={"TOY_NOPAGE": "1", "TOY_FUSED": "2", "TOY_CUSTOM_DRAFTER": "1"},
    )
    if rc == 0 and res[0][-1] == "SWAPOK custom-df2 c1" and res[1][-1] == "SWAPERR custom-no-off":
        ok("D6")
    else:
        bad("D6", "rc=%d replies=%s" % (rc, [r[-1] for r in res]))
except Exception as e:
    bad("D6", str(e))

# D7: exercise both priority orders. Every selector is followed by real work.
for base in ("dspark,lookup", "lookup,dspark"):
    try:
        selectors = ["off", "dspark kind=dspark", "dspark kind=lookup", "off kind=dspark",
                     "on kind=off", "dspark kind=dspark kind=lookup", "lookup", "on kind=dspark", "on"]
        # Temperature selects the port path. A one-token support keeps token
        # identity independent of the verifier's rejection-sampling RNG draws.
        cmds = []
        for arg in selectors:
            cmds.extend(["SWAP_DRAFTER " + arg, "GEN 6 3,4,5", "GEN 6 temperature=0.6 top_k=1 seed=42 3,4,5"])
        rc, info, res, err = drive(A, cmds, base, {"TOY_NOPAGE":"1", "TOY_FUSED":"2", "TOY_DS":"1"})
        assert rc == 0, err[-10:]
        assert not any(line.startswith("SWAP") for line in info), info
        replies = []
        rows = []
        for i, arg in enumerate(selectors):
            reply, greedy, sampled = res[3*i:3*i+3]
            assert len(reply) == 1, reply
            replies.append(reply[0])
            counts = [sampled.count(x) for x in ("DSPARK", "LOOKUP", "READEND", "APPEND")] + [len(fused(greedy))]
            rows.append(f"D7 {base} {arg} dspark lookup read_end append fused {counts} {toks(greedy)} {toks(sampled)}")
            for seg, ref in ((greedy, res[1]), (sampled, res[2])):
                assert toks(seg) and toks(seg) == toks(ref) and seg[-1].startswith("DONE "), seg
                assert seg[-1].split()[5] == ref[-1].split()[5], seg
        rows.insert(0, f"D7 replies {replies}")
        print(*rows, sep="\n")
        swap["d7"](base, rows)
        if not FAILS:
            ok("D7 " + base)
    except Exception as e:
        bad("D7 " + base, str(e))

try:
    rc, info, res, err = drive(A, [
        "SWAP_DRAFTER off", "SWAP_DRAFTER lookup", "GEN 8 3",
        "SWAP_DRAFTER dspark kind=dspark", "GEN 8 3",
    ], "dspark,lookup", {"TOY_NOPAGE":"1", "TOY_FUSED":"2", "TOY_NO_VERIFY":"1"})
    row = f"D8 {info} {res}"
    print(row)
    assert rc == 0, err[-10:]
    swap["d8"]([row])
    ok("D8")
except Exception as e:
    bad("D8", str(e))

if FAILS == 0:
    print("PASS SWAP-DRAFTER-CORE")
    sys.exit(0)
sys.exit(1)
PY
