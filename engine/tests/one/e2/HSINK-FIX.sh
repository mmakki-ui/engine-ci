#!/bin/bash
# HSINK-FIX.sh - RED-first host test for FIX-HSINK-86MIB (18 Dec 2026). ASD-STE100.
# Needs g++ and python3 only (no CUDA GPU, no card, no box). Prints PASS HSINK-FIX and exits 0.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(cd "$D/../../.." && pwd)
C="$S/src/one/core"
I="$S/src/inkling2/cuda"
ONE_MAIN="$S/src/one/one_main.cpp"

BASE_TMP=${HSINK_FIX_TMP:-$HOME}
case "$BASE_TMP" in
  /tmp|/tmp/*) echo "FAIL HSINK-FIX: HSINK_FIX_TMP must not be under /tmp"; exit 2 ;;
esac
W=$(mktemp -d "$BASE_TMP/.hsink-fix.XXXXXX")
trap 'rm -rf "$W"' EXIT

NFAIL=0
casepass() { echo "CASE $1 PASS"; }
casefail() { echo "CASE $1 FAIL ($2)"; NFAIL=$((NFAIL + 1)); }

# ---------------------------------------------------------------- CASE 1: ADMIT_WORK_STATE_RESET
# Proves one_admit::work_live_state() retains i_swap=1 after swap unless reset_work_live_state() exists
# and is called by one_main.cpp close_model() (prevents reserve_mib drift 96 -> 112 on reload).
cat > "$W/admit_reset_test.cpp" <<'EOF'
#include <cassert>
#include <cstdio>
#include "one_admit.hpp"

int main() {
    auto& st = one_admit::work_live_state();
    st.n_active.store(2);
    st.c_max.store(32768);
    st.c_alloc.store(16384);
    st.i_t1.store(1);
    st.i_grow.store(1);
    st.i_swap.store(1);
    st.s_cap.store(4);

    one_admit::reset_work_live_state();

    if (st.n_active.load() != 1 ||
        st.c_max.load() != 0 ||
        st.c_alloc.load() != 0 ||
        st.i_t1.load() != 0 ||
        st.i_grow.load() != 0 ||
        st.i_swap.load() != 0 ||
        st.s_cap.load() != 0) {
        std::fprintf(stderr, "work_live_state not reset cleanly\n");
        return 1;
    }
    std::printf("ok admit_reset_test\n");
    return 0;
}
EOF
if nice -n 19 g++ -std=c++20 -O0 -fsanitize=address,undefined -I"$C" "$W/admit_reset_test.cpp" -o "$W/admit_reset_test" > "$W/c1.out" 2>&1 \
   && "$W/admit_reset_test" >> "$W/c1.out" 2>&1 \
   && python3 -I -B - "$ONE_MAIN" <<'PY' >> "$W/c1.out" 2>&1
import re, sys
from pathlib import Path
txt = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
m = re.search(r"\bclose_model\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{", txt)
if not m:
    print("close_model() not found in one_main.cpp")
    sys.exit(1)
depth = 0
body = ""
for i in range(m.end() - 1, len(txt)):
    if txt[i] == "{":
        depth += 1
    elif txt[i] == "}":
        depth -= 1
        if depth == 0:
            body = txt[m.end():i]
            break
if "reset_work_live_state()" not in body:
    print("one_main.cpp close_model() missing one_admit::reset_work_live_state()")
    sys.exit(1)
PY
then
    casepass ADMIT_WORK_STATE_RESET
else
    casefail ADMIT_WORK_STATE_RESET "$(tail -3 "$W/c1.out" | tr '\n' ';')"
fi

# ---------------------------------------------------------------- CASE 2: GRAPH_MEM_TRIM
# Verifies all CUDA graph teardown paths call cudaDeviceGraphMemTrim so graph pools do not stay pinned.
python3 -I -B - "$I" <<'PY' > "$W/c2.out" 2>&1
import re, sys
from pathlib import Path

d = Path(sys.argv[1])
bad = []

def extract_fn(path: Path, pattern: str, anchor: str = ""):
    txt = path.read_text(encoding="utf-8", errors="replace")
    pos0 = txt.find(anchor) if anchor else 0
    if pos0 < 0:
        return None
    m = re.search(pattern, txt[pos0:])
    if not m:
        return None
    start = pos0 + m.end()
    depth = 0
    for i in range(start - 1, len(txt)):
        if txt[i] == "{":
            depth += 1
        elif txt[i] == "}":
            depth -= 1
            if depth == 0:
                return txt[start:i]
    return None

targets = [
    ("ink_runner.cuh", r"void\s+free_all\s*\(\s*\)\s*\{", "struct InkCudaRunner"),
    ("ink_df2gr.cuh", r"void\s+free_all\s*\(\s*\)\s*\{", ""),
    ("ink_df2.cuh", r"void\s+free_all\s*\(\s*\)\s*\{", "struct InkDF2"),
    ("ink_dspark.cuh", r"void\s+free_all\s*\(\s*\)\s*\{", "struct InkDSpark"),
    ("ink_cuda_backend.cu", r"void\s+cleanup\s*\(\s*\)\s*\{", "class InkCudaBackend"),
]
for fname, pat, anc in targets:
    body = extract_fn(d / fname, pat, anc)
    if body is None:
        bad.append(f"{fname}: function matching {pat} not found")
        continue
    if "cudaDeviceGraphMemTrim" not in body:
        bad.append(f"{fname}: missing cudaDeviceGraphMemTrim in teardown")

if bad:
    print("\n".join(bad))
    sys.exit(1)
PY
if [ $? -eq 0 ]; then casepass GRAPH_MEM_TRIM; else casefail GRAPH_MEM_TRIM "$(head -3 "$W/c2.out" | tr '\n' ';')"; fi

# ---------------------------------------------------------------- CASE 3: STATIC_SCRATCH_FREE
# Verifies static CUDA scratch, side streams/events, pinned snap buffers, and d_fg_rel_T are freed on cleanup.
python3 -I -B - "$I" <<'PY' > "$W/c3.out" 2>&1
import re, sys
from pathlib import Path

d = Path(sys.argv[1])
bad = []

moe_txt = (d / "ink_moe_cuda.cuh").read_text(encoding="utf-8", errors="replace")
run_txt = (d / "ink_runner.cuh").read_text(encoding="utf-8", errors="replace")
bk_txt = (d / "ink_cuda_backend.cu").read_text(encoding="utf-8", errors="replace")

def fn_body(txt: str, pat: str, anchor: str = ""):
    pos0 = txt.find(anchor) if anchor else 0
    if pos0 < 0:
        return None
    m = re.search(pat, txt[pos0:])
    if not m:
        return None
    start = pos0 + m.end()
    depth = 0
    for i in range(start - 1, len(txt)):
        if txt[i] == "{":
            depth += 1
        elif txt[i] == "}":
            depth -= 1
            if depth == 0:
                return txt[start:i]
    return None

runner_free = fn_body(run_txt, r"void\s+free_all\s*\(\s*\)\s*\{", "struct InkCudaRunner") or ""
if "fr(d_fg_rel_T)" not in runner_free and "cudaFree(d_fg_rel_T)" not in runner_free:
    bad.append("ink_runner.cuh: InkCudaRunner::free_all() does not free d_fg_rel_T")

hooks = [
    ("ink_sf4xs_free", ("cudaFree",)),
    ("ink_skc_side_free", ("cudaStreamDestroy", "cudaEventDestroy")),
    ("ink_mb_snap_free", ("cudaFreeHost",)),
    ("ink_nact_free", ("cudaFreeHost",)),
]
cleanup_body = fn_body(bk_txt, r"void\s+cleanup\s*\(\s*\)\s*\{") or ""

for fn, needs in hooks:
    body = fn_body(moe_txt, rf"inline\s+void\s+{fn}\s*\(\s*\)\s*(?:noexcept\s*)?\{{")
    if body is None:
        bad.append(f"ink_moe_cuda.cuh: missing {fn}()")
        continue
    for n in needs:
        if n not in body:
            bad.append(f"ink_moe_cuda.cuh: {fn}() missing {n}")
    if f"{fn}()" not in cleanup_body:
        bad.append(f"ink_cuda_backend.cu: cleanup() does not call {fn}()")

# Ensure atexit callbacks do not re-allocate freed pinned buffers after cleanup/cudaDeviceReset.
for atfn, peek_fn in (("ink_mb_poll", "ink_mb_snap_host"), ("ink_nact_dump", "ink_nact_host")):
    body = fn_body(moe_txt, rf"inline\s+void\s+{atfn}\s*\([^)]*\)\s*\{{")
    if body is None:
        bad.append(f"ink_moe_cuda.cuh: missing {atfn}()")
    elif f"{peek_fn}(false)" not in body and "peek" not in body:
        bad.append(f"ink_moe_cuda.cuh: {atfn}() must peek without allocating on atexit")

if bad:
    print("\n".join(bad))
    sys.exit(1)
PY
if [ $? -eq 0 ]; then casepass STATIC_SCRATCH_FREE; else casefail STATIC_SCRATCH_FREE "$(head -3 "$W/c3.out" | tr '\n' ';')"; fi

# ---------------------------------------------------------------- CASE 4: UNLOAD_CONTEXT_RESET
# Verifies unload_model() synchronizes ALL active GPUs, runs cleanup() (without resetting live core VmmPools),
# and reset_device() executes cudaSetDevice() + cudaDeviceReset() strictly AFTER e.pools release in close_model().
python3 -I -B - "$I" <<'PY' > "$W/c4.out" 2>&1
import re, sys
from pathlib import Path

d = Path(sys.argv[1])
bk_txt = (d / "ink_cuda_backend.cu").read_text(encoding="utf-8", errors="replace")

def fn_body(txt: str, pat: str):
    m = re.search(pat, txt)
    if not m:
        return None
    depth = 0
    for i in range(m.end() - 1, len(txt)):
        if txt[i] == "{":
            depth += 1
        elif txt[i] == "}":
            depth -= 1
            if depth == 0:
                return txt[m.end():i]
    return None

u_body = fn_body(bk_txt, r"void\s+unload_model\s*\(\s*\)\s*override\s*\{")
if u_body is None:
    print("unload_model() override not found in ink_cuda_backend.cu")
    sys.exit(1)
if "cleanup()" not in u_body:
    print("unload_model() missing cleanup()")
    sys.exit(1)
if "cudaDeviceReset()" in u_body:
    print("unload_model() must NOT call cudaDeviceReset() before core VmmPools are released (B1)")
    sys.exit(1)
# M1: verify unload_model() loops over all devs[0..ndev-1] to cudaSetDevice + cudaDeviceSynchronize before cleanup()
c_pos = u_body.find("cleanup()")
pre_cleanup = u_body[:c_pos]
if "devs[i]" not in pre_cleanup or "cudaDeviceSynchronize()" not in pre_cleanup:
    print("unload_model() must synchronize every active device in devs[0..ndev-1] before cleanup() (M1)")
    sys.exit(1)

r_body = fn_body(bk_txt, r"void\s+reset_device\s*\(\s*\)\s*override\s*\{")
if r_body is None:
    print("reset_device() override not found in ink_cuda_backend.cu")
    sys.exit(1)
if "cudaDeviceReset()" not in r_body or "cudaSetDevice(" not in r_body:
    print("reset_device() missing cudaSetDevice() + cudaDeviceReset()")
    sys.exit(1)
PY
if [ $? -eq 0 ]; then casepass UNLOAD_CONTEXT_RESET; else casefail UNLOAD_CONTEXT_RESET "$(head -3 "$W/c4.out" | tr '\n' ';')"; fi

# ---------------------------------------------------------------- CASE 5: CLOSE_MODEL_VMM_RESET_ORDER
# Behavioral test: compiles real one_main.cpp + Wrap (ink_one_port.h) + recording VmmPool & InkBackend stubs
# with ASan/UBSan and runs a live SWAP_MODEL under STRATA_ONE_PLACE_POOL=elastic to prove:
#   1. close_loaded() / unload_model() runs first
#   2. VmmPool (e.pools.experts & e.pools.kv) releases ALL VMM chunks/ranges strictly BEFORE cudaDeviceReset()
#   3. fam->post_close_reset() -> InkBackend::reset_device() runs ONLY after live VMM mappings reach 0.
cat > "$W/b1_order.cpp" <<'EOF'
#include "ink_backend.h"
#include "ink_one_port.h"
#include "strata/core/vmm.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

void strata::artifact::StrataFileReader::close() {}

namespace {
std::vector<std::string> g_events;
int g_vmm_live_ranges = 0;
int g_vmm_live_chunks = 0;
bool g_vmm_reset_violation = false;
}

namespace strata::core {
bool vmm_available() { return true; }
uint64_t vmm_granularity() { return 2ULL << 20; }
VmmChunk vmm_chunk_new() { ++g_vmm_live_chunks; return static_cast<VmmChunk>(g_vmm_live_chunks); }
void vmm_chunk_free(VmmChunk h) { if (h != 0 && g_vmm_live_chunks > 0) --g_vmm_live_chunks; }
bool vmm_copy_d2d(void*, const void*, uint64_t) { return true; }

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const uint64_t g = vmm_granularity();
    const uint64_t n = std::max<uint64_t>(1, (bytes + g - 1) / g);
    static uintptr_t next_base = 0x10000000ULL;
    base_ = next_base;
    next_base += n * g;
    h_.assign(static_cast<size_t>(n), 0);
    ++g_vmm_live_ranges;
    return true;
}
void VmmRange::release() {
    if (base_ == 0) return;
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    base_ = 0;
    h_.clear();
    if (g_vmm_live_ranges > 0) --g_vmm_live_ranges;
    g_events.push_back("vmm_release");
}
int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (VmmChunk h : h_) n += (h != 0);
    return n;
}
bool VmmRange::map_one(int64_t i, VmmChunk h) {
    if (i < 0 || i >= chunks()) return false;
    h_[static_cast<size_t>(i)] = h;
    return true;
}
bool VmmRange::set_access(int64_t, int64_t) { return true; }
bool VmmRange::commit_run(int64_t, int64_t) { return true; }
VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    VmmChunk h = h_[static_cast<size_t>(i)];
    h_[static_cast<size_t>(i)] = 0;
    return h;
}
}  // namespace strata::core

namespace {
struct OrderBackend : ink2::InkBackend {
    std::vector<strata_fam_expert_row> erows;
    bool inited = false;
    const char* backend_name() const noexcept override { return "order_stub"; }
    std::string device_info() const override { return "order_stub"; }
    ink2::BackendStats stats() const override {
        ink2::BackendStats s;
        s.kv_dtype = ink2::KvDtype::FP16;
        return s;
    }
    bool init(const ink2::InkModelFile&, const ink2::BackendOpts&, std::string&) override {
        erows.resize(24 * 128);
        for (size_t i = 0; i < erows.size(); ++i) {
            std::memset(&erows[i], 0, sizeof(erows[i]));
            erows[i].key = static_cast<int>(i);
            erows[i].body_off = static_cast<uint64_t>(i) * 4096ULL;
            erows[i].body_bytes = 4096U;
        }
        inited = true;
        one_sched_run_chunk_ref() = 0;
        return true;
    }
    int effective_max_ctx() const override { return 4096; }
    bool alloc_slot(int, int, ink2::KvDtype, std::string&) override { return true; }
    void free_slot(int) override {}
    void reset_slot(int) override {}
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}
    bool forward_batch(const ink2::StepBatch&, float*, ink2::TapCapture*, std::string&) override {
        return true;
    }
    bool expert_port(ExpertPort& out) override {
        out.rows = erows.data();
        out.n_rows = static_cast<int>(erows.size());
        out.sync = []() {};
        out.h2d_reload = [](int, uint64_t, uint32_t) { return true; };
        out.publish = [](const int*, int, const int*, const uint64_t*, int) {};
        out.restore_publish = [](const int*, const uint64_t*, int) {};
        out.set_base = [](void*) {};
        return true;
    }
    void unload_model() override {
        inited = false;
        g_events.push_back("unload_model");
    }
    void reset_device() override {
        if (g_vmm_live_ranges > 0 || g_vmm_live_chunks > 0) g_vmm_reset_violation = true;
        g_events.push_back("reset_device");
    }
    bool selfcheck(std::string&) override { return true; }
};

std::unique_ptr<OrderBackend> g_be;
std::unique_ptr<ink_one_port::Wrap> g_wrap;
ink2::InkModelFile g_mf;
}  // namespace

strata_family* strata_one_family(void) {
    if (!g_wrap) {
        g_be = std::make_unique<OrderBackend>();
        g_mf.path = "a.gguf";
        ink2::BackendOpts opts{};
        std::string err;
        g_be->init(g_mf, opts, err);
        ink_one_port::Cfg cfg;
        cfg.be = g_be.get();
        cfg.model = &g_mf;
        cfg.be_ready = true;
        cfg.reopen = [](std::string&) { return true; };
        (void)g_be->expert_port(cfg.experts);
        g_wrap = std::make_unique<ink_one_port::Wrap>(cfg);
    }
    return g_wrap->family();
}
int strata_one_open_reader(const std::vector<std::string>&, strata_reader* out, std::string*) {
    std::memset(out, 0, sizeof(*out));
    return 0;
}
bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string*) {
    *in = one_admit::AdmitIn{};
    in->free_b = 4096LL << 20;
    in->v_clean_b = 4096LL << 20;
    *pool_room_b = 1024LL << 20;
    return true;
}

extern int strata_one_main(int argc, char** argv);
int main(int argc, char** argv) {
    int rc = strata_one_main(argc, argv);
    if (rc != 0) {
        std::fprintf(stderr, "strata_one_main rc=%d\n", rc);
        return rc;
    }
    int idx_unload = -1, idx_vmm = -1, idx_reset = -1;
    for (int i = 0; i < static_cast<int>(g_events.size()); ++i) {
        if (g_events[i] == "unload_model" && idx_unload < 0) idx_unload = i;
        if (g_events[i] == "vmm_release" && idx_vmm < 0) idx_vmm = i;
        if (g_events[i] == "reset_device" && idx_reset < 0) idx_reset = i;
    }
    if (g_vmm_reset_violation || idx_unload < 0 || idx_vmm < 0 || idx_reset < 0 ||
        !(idx_unload < idx_vmm && idx_vmm < idx_reset)) {
        std::fprintf(stderr, "BAD ORDER: violation=%d unload=%d vmm=%d reset=%d (events=%zu)\n",
                     g_vmm_reset_violation ? 1 : 0, idx_unload, idx_vmm, idx_reset, g_events.size());
        return 1;
    }
    std::printf("ok b1_order unload=%d < vmm_release=%d < reset_device=%d\n", idx_unload, idx_vmm, idx_reset);
    return 0;
}
EOF
mkdir -p "$W/b1_run"
cat > "$W/b1_run/profile.txt" <<'EOT'
FORM|one-profile-1
FAMILY|dense|m.num_hidden_layers>0
EOT
cat > "$W/b1_run/pc.txt" <<'EOT'
pc.gpu.vram_mib 16000
pc.gpu.alloc_gran_mib 8
gpu.alloc_gran_mib 8
gpu.reserve_boot_mib 64
owner.pin_cap_gb 8
EOT
sed 's/^pair.sched.ser 1/pair.sched.ser 0/' "$S/data/one/pair-msi-stealth16-a1vig-ink.txt" > "$W/b1_run/pair.txt"
cp "$S/data/one/gen/ink.model-facts.txt" "$W/b1_run/facts.txt"
touch "$W/b1_run/a.gguf" "$W/b1_run/b.gguf"
if nice -n 19 g++ -std=c++20 -O0 -fsanitize=address,undefined -DSTRATA_ONE_NO_MAIN \
   -I"$S/src/inkling2" -I"$S/src" -I"$S/include" -I"$S/src/one" -I"$S/tests/one/stub" \
   "$S/src/one/one_main.cpp" "$W/b1_order.cpp" -lpthread -o "$W/b1_order" > "$W/c5b1.out" 2>&1 \
   && python3 -I -B - "$W/b1_order" "$W/b1_run" >> "$W/c5b1.out" 2>&1 <<'PY'
import os, subprocess, sys

exe, rdir = sys.argv[1], sys.argv[2]
env = os.environ.copy()
env["ASAN_OPTIONS"] = "detect_leaks=0"
env["STRATA_ONE_PROFILE"] = f"{rdir}/profile.txt"
env["STRATA_ONE_PC"] = f"{rdir}/pc.txt"
env["STRATA_ONE_PAIR"] = f"{rdir}/pair.txt"
env["STRATA_ONE_PLACE_POOL"] = "elastic"

p = subprocess.Popen(
    [exe, "--model", f"{rdir}/a.gguf", "--model-facts", f"{rdir}/facts.txt", "--max-slots", "1", "--max-context", "4096"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1
)
saw_ready = saw_swapok = saw_order = False
for line in p.stdout:
    sys.stdout.write(line)
    if line.startswith("READY ") and not saw_ready:
        saw_ready = True
        p.stdin.write(f"SWAP_MODEL {rdir}/b.gguf\n")
        p.stdin.flush()
    elif line.startswith("SWAPOK ") and not saw_swapok:
        saw_swapok = True
        p.stdin.write("QUIT\n")
        p.stdin.flush()
    elif "ok b1_order" in line:
        saw_order = True
rc = p.wait(timeout=30)
if rc != 0 or not (saw_ready and saw_swapok and saw_order):
    print(f"FAIL driver rc={rc} ready={saw_ready} swapok={saw_swapok} order={saw_order}")
    sys.exit(1)
PY
then
    casepass CLOSE_MODEL_VMM_RESET_ORDER
else
    casefail CLOSE_MODEL_VMM_RESET_ORDER "$(tail -5 "$W/c5b1.out" | tr '\n' ';')"
fi

# ---------------------------------------------------------------- CASE 6: INK_REP_DEV_FREE
# Behavioral test (B2): compiles ink_rep_probe.h against swapstub/cuda_runtime.h with ASan/UBSan,
# verifies ink_rep::dev_free() flushes, frees L.h (0 host bytes leaked), nulls L.h and L.d,
# resets cap=4096 and used=0, works across reload, and is called inside InkCudaBackend::cleanup().
cat > "$W/b2_rep_test.cpp" <<'EOF'
#include <cstdio>
#include "cuda_runtime.h"
#include "ink_rep_probe.h"

int main() {
    for (int cycle = 0; cycle < 2; ++cycle) {
        unsigned long long* d = ink_rep::dev_slot("X", 0, 1, 2);
        if (d == nullptr) {
            std::fprintf(stderr, "cycle %d: dev_slot returned nullptr\n", cycle);
            return 1;
        }
        ink_rep::DevLog& L = ink_rep::dl();
        if (L.h == nullptr || L.d == nullptr || stub_cuda_host_live_bytes() <= 0) {
            std::fprintf(stderr, "cycle %d: expected live mapped pinned buffer\n", cycle);
            return 1;
        }
        L.h[0] = 0x1234ULL;
        ink_rep::dev_free();
        if (L.h != nullptr || L.d != nullptr || L.cap != 4096 || L.used != 0 ||
            !L.ents.empty() || stub_cuda_host_live_bytes() != 0) {
            std::fprintf(stderr, "cycle %d: dev_free left stale state h=%p d=%p cap=%zu used=%zu live=%lld\n",
                         cycle, (void*)L.h, (void*)L.d, L.cap, L.used, stub_cuda_host_live_bytes());
            return 1;
        }
    }
    std::printf("ok ink_rep dev_free\n");
    return 0;
}
EOF
if nice -n 19 g++ -std=c++20 -O0 -fsanitize=address,undefined \
   -I"$S/tests/one/swapstub" -I"$S/src/inkling2" "$W/b2_rep_test.cpp" -o "$W/b2_rep_test" > "$W/c6.out" 2>&1 \
   && "$W/b2_rep_test" >> "$W/c6.out" 2>&1 \
   && python3 -I -B - "$I" "$S/src/inkling2/cuda/ink_moe_cuda.cuh" <<'PY' >> "$W/c6.out" 2>&1
import re, sys
from pathlib import Path

d = Path(sys.argv[1])
bk_txt = (d / "ink_cuda_backend.cu").read_text(encoding="utf-8", errors="replace")
m = re.search(r"void\s+cleanup\s*\(\s*\)\s*\{", bk_txt)
if not m:
    print("cleanup() not found in ink_cuda_backend.cu")
    sys.exit(1)
depth = 0
body = ""
for i in range(m.end() - 1, len(bk_txt)):
    if bk_txt[i] == "{":
        depth += 1
    elif bk_txt[i] == "}":
        depth -= 1
        if depth == 0:
            body = bk_txt[m.end():i]
            break
if "ink_rep::dev_free()" not in body:
    print("cleanup() does not call ink_rep::dev_free()")
    sys.exit(1)

moe_txt = Path(sys.argv[2]).read_text(encoding="utf-8", errors="replace")
m2 = re.search(r"inline\s+void\s+ink_mb_snap_free\s*\(\s*\)\s*(?:noexcept\s*)?\{", moe_txt)
if not m2:
    print("ink_mb_snap_free() not found")
    sys.exit(1)
depth = 0
mb_body = ""
for i in range(m2.end() - 1, len(moe_txt)):
    if moe_txt[i] == "{":
        depth += 1
    elif moe_txt[i] == "}":
        depth -= 1
        if depth == 0:
            mb_body = moe_txt[m2.end():i]
            break
if "ink_mb_snap_done() = false" not in mb_body:
    print("ink_mb_snap_free() missing ink_mb_snap_done() = false (m2)")
    sys.exit(1)
PY
then
    casepass INK_REP_DEV_FREE
else
    casefail INK_REP_DEV_FREE "$(tail -4 "$W/c6.out" | tr '\n' ';')"
fi

# ---------------------------------------------------------------- CASE 7: PRE_KV_WARMUP
# Verifies InkCudaRunner::init() warms cublasGemmEx, cublasGemmStridedBatchedEx, and lazy CUDA modules
# BEFORE Auto Host KV Offload calls ink_cuda_mem_info(&vfree, &vtot, m.primary_gpu).
python3 -I -B - "$I" <<'PY' > "$W/c7.out" 2>&1
import re, sys
from pathlib import Path

d = Path(sys.argv[1])
run_txt = (d / "ink_runner.cuh").read_text(encoding="utf-8", errors="replace")

m = re.search(r"void\s+init\s*\([^)]*\)\s*\{", run_txt)
if not m:
    print("InkCudaRunner::init() not found")
    sys.exit(1)
depth = 0
body = ""
for i in range(m.end() - 1, len(run_txt)):
    if run_txt[i] == "{":
        depth += 1
    elif run_txt[i] == "}":
        depth -= 1
        if depth == 0:
            body = run_txt[m.end():i]
            break

kv_pos = body.find("ink_cuda_mem_info(&vfree, &vtot")
if kv_pos < 0:
    print("Auto Host KV Offload ink_cuda_mem_info(&vfree, &vtot) not found in init()")
    sys.exit(1)

prefix = body[:kv_pos]
bad = []
for sym in ("cublasGemmEx", "cublasGemmStridedBatchedEx", "cudaFuncGetAttributes"):
    if sym not in prefix:
        bad.append(f"init() missing {sym} warmup before Auto Host KV Offload sizing")
if "cudaFree(" not in prefix:
    bad.append("pre-KV warmup must free temporary scratch before Auto Host KV Offload sizing")

if bad:
    print("\n".join(bad))
    sys.exit(1)
PY
if [ $? -eq 0 ]; then casepass PRE_KV_WARMUP; else casefail PRE_KV_WARMUP "$(head -3 "$W/c7.out" | tr '\n' ';')"; fi

if [ "$NFAIL" -eq 0 ]; then
    echo "PASS HSINK-FIX"
    exit 0
fi
echo "FAIL HSINK-FIX ($NFAIL cases failed)"
exit 1
