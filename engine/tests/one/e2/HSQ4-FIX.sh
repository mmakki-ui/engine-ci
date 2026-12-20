#!/bin/bash
# HSQ4-FIX.sh - FIX-HSQ4-24MIB: verify one_main.cpp sets default CUDA module loading (EAGER off Volta,
# LAZY under volta-forever, respecting caller-set CUDA_MODULE_LOADING such as Inkling2) BEFORE sampling
# vram_boot_mib, and qwen4_family_step.cu initializes CUDA context before cudaMemGetInfo so the 24 MiB
# Qwen4/strata_kernels module footprint is loaded before vram_free_boot_mib and not charged as mid-swap loss.
# Needs g++ and python3 only (no card, no box). Scratch lives in $HOME (never /tmp). ASD-STE100.
set -u
trap '' PIPE
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(cd "$D/../../.." && pwd)
ONEMAIN=${ONE_MAIN_SRC:-$S/src/one/one_main.cpp}
Q4STEP=${QWEN4_STEP_SRC:-$S/src/qwen4/qwen4_family_step.cu}

BASE_TMP=${HOME}/.hsq4_fix_tmp
mkdir -p "$BASE_TMP"
T=$(mktemp -d "$BASE_TMP/hsq4.XXXXXX")
trap 'rm -rf "$T"' EXIT

NFAIL=0
casepass() { echo "CASE $1 PASS"; }
casefail() { echo "CASE $1 FAIL ($2)"; NFAIL=$((NFAIL + 1)); }

[ -f "$ONEMAIN" ] || { echo "FAIL HSQ4-FIX: missing $ONEMAIN"; exit 1; }
[ -f "$Q4STEP" ] || { echo "FAIL HSQ4-FIX: missing $Q4STEP"; exit 1; }

# ---- Common fake data files for one_main.cpp (--serve swap harness) ----
mkdir -p "$T/geo/strata/core"
cat > "$T/geo/strata/core/geometry_selected.hpp" <<HPP
#pragma once
#include "$S/include/strata/core/geometries/q4_lite.hpp"
HPP

printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$T/profile.txt"
printf 'pc.gpu.vram_mib 16000\npc.gpu.alloc_gran_mib 2\npc.ram_gb 32\npc.ram_avail_gb 24\npc.owner_min_ram_gb 4\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$T/pc.txt"
printf 'reserve.base_mib 88\nreserve.slot_mib 160\nreserve.graph_cap_slots 2\nreserve.ctx_base_tok 32768\nreserve.ctx_step_mib 0\nreserve.swap_guard_mib 16\nmax_slots 1\nserve.max_ctx 64\nserve.seed 42\nkv.align_tokens 16\nkv_fmt_min_ctx 100000\nkeep.max_defer 8\n' > "$T/pair.txt"
printf 'pair.serve.top_k_cap 128\npair.serve.finite_stride 67\npair.serve.loop_min_len 96\npair.serve.loop_max_period 32\npair.serve.loop_short_period 4\npair.serve.loop_short_reps 24\npair.serve.loop_long_reps 10\npair.serve.top_k_default 64\npair.serve.last_n_default 64\n' >> "$T/pair.txt"
printf 'arch toy\nnum_hidden_layers 4\nhidden_size 8\nvocab 16\neos_token_id 9\ntoy.width 3\nreserve.m_forest_cap 4\nreserve.t1_stage_mib 0\nreserve.kv_move_visit_kb 0\nreserve.drafter_slot_mib 0\nreserve.drafter_kv_step_mib 0\n' > "$T/factsA.txt"
cp "$T/factsA.txt" "$T/factsB.txt"
printf 'm.vocab 16\nm.eos_token_id 9\nm.toy.width 3\nm.name mA\n' > "$T/mA.txt"
printf 'm.vocab 16\nm.eos_token_id 9\nm.toy.width 3\nm.name mB\n' > "$T/mB.txt"

# ---- Case 1 & 2 harness: real one_main.cpp + lazy-vs-eager CUDA module model (15685 boot vs 15661 loaded) ----
cat > "$T/lazy_toy_tu.cpp" <<'CPP'
#define strata_one_family toy_strata_one_family_base
#define strata_one_dev_read toy_dev_read_base
#include "toy_family.hpp"
#undef strata_one_family
#undef strata_one_dev_read
#include "core/one_vmm_pool.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>

namespace {
int (*g_base_step)(strata_family*, const strata_fam_batch*, strata_fam_out*) = nullptr;
bool g_modules_loaded = false;
bool g_ctx_inited = false;
constexpr long long kBaseFreeMib = 15685;   // exact fin-r18k3-hs-q4 boot free before module load
constexpr long long kModuleMib = 24;      // exact fin-r18k3-hs-q4 Qwen4+strata_kernels module footprint

void maybe_init_context() {
    if (!g_ctx_inited) {
        g_ctx_inited = true;
        const char* mode = std::getenv("CUDA_MODULE_LOADING");
        if (mode != nullptr && std::strcmp(mode, "EAGER") == 0) {
            g_modules_loaded = true;
        }
    }
}

int w_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* o) {
    // First kernel launch triggers lazy module load if EAGER did not load them at context creation.
    g_modules_loaded = true;
    return g_base_step(f, b, o);
}

int w_probe(strata_family*, const char* const* shards, int n, strata_one_facts* out, char* why, size_t nwhy) {
    if (n < 1 || shards[0] == nullptr) { std::snprintf(why, nwhy, "bad shard"); return -1; }
    std::FILE* f = std::fopen(shards[0], "rb");
    if (!f) { std::snprintf(why, nwhy, "cannot open"); return -1; }
    char buf[4096];
    size_t nr = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    buf[nr] = '\0';
    std::istringstream ls(buf);
    std::string line;
    while (std::getline(ls, line)) {
        const size_t sp = line.find(' ');
        if (sp != std::string::npos) strata_one_set(out, line.substr(0, sp).c_str(), line.substr(sp + 1).c_str());
    }
    return 0;
}
}  // namespace

strata_family* strata_one_family(void) {
    strata_family* f = toy_strata_one_family_base();
    g_base_step = f->step;
    f->step = w_step;
    f->probe_file = w_probe;
    return f;
}

bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* room, std::string* why) {
    const bool ok = toy_dev_read_base(in, room, why);
    maybe_init_context();
    const long long mod_used = g_modules_loaded ? kModuleMib : 0;
    const long long open_used = toy::fam().opened ? 10584 : 0;
    in->free_b = (kBaseFreeMib - mod_used - open_used) * 1048576LL;
    const char* lg = std::getenv("HSQ4_LOG_ENV");
    if (lg != nullptr && !toy::fam().opened) {
        const char* m = std::getenv("CUDA_MODULE_LOADING");
        std::fprintf(stderr, "[hsq4-probe] CUDA_MODULE_LOADING=%s\n", m != nullptr ? m : "<unset>");
    }
    return ok;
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

if ! nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread \
    -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$D" \
    "$ONEMAIN" "$T/lazy_toy_tu.cpp" -o "$T/hsq4_main" > "$T/main_build.log" 2>&1; then
    cat "$T/main_build.log" | tail -n 30
    casefail "MAIN_MODULE_LOADING_EAGER" "one_main harness failed to build"
else
    # CASE 1: 3-swap fin-r18k3-hs-q4 sequence with CUDA_MODULE_LOADING unset.
    # Base 7f05c11c fails: boot=15685, mid=15661 (24 MiB drop > 16 MiB floor).
    # Fixed one_main sets CUDA_MODULE_LOADING=EAGER before vram_boot_mib: boot=15661, mid=15661 (0 MiB drop).
    mkfifo "$T/in1.fifo"
    : > "$T/out1.txt"; : > "$T/err1.txt"; : > "$T/rc1.txt"
    ( env -u CUDA_MODULE_LOADING -u STRATA_VOLTA_FOREVER HSQ4_LOG_ENV=1 \
        STRATA_ONE_PROFILE="$T/profile.txt" STRATA_ONE_PC="$T/pc.txt" STRATA_ONE_PAIR="$T/pair.txt" \
        timeout 30 "$T/hsq4_main" --model "$T/mA.txt" --model-facts "$T/factsA.txt" --max-slots 1 --max-context 64 \
        < "$T/in1.fifo" > "$T/out1.txt" 2> "$T/err1.txt"; echo $? > "$T/rc1.txt" ) &
    PID1=$!
    exec 7> "$T/in1.fifo"
    wpat() {
        local pat=$1 want=$2 k=0
        until [ "$(grep -c -- "$pat" "$T/out1.txt" 2>/dev/null || true)" -ge "$want" ] || [ $k -ge 200 ]; do sleep 0.05; k=$((k + 1)); done
    }
    wpat '^READY ' 1
    printf 'GEN 4 1,2,3,4\n' >&7; wpat '^DONE ' 1
    printf 'SWAP_MODEL %s\n' "$T/mB.txt" >&7; wpat '^SWAPOK ' 1
    printf 'GEN 4 1,2,3,4\n' >&7; wpat '^DONE ' 2
    printf 'SWAP_MODEL %s\n' "$T/mA.txt" >&7; wpat '^SWAPOK ' 2
    printf 'GEN 4 1,2,3,4\n' >&7; wpat '^DONE ' 3
    printf 'SWAP_MODEL %s\n' "$T/mA.txt" >&7; wpat '^SWAPOK ' 3
    printf 'QUIT\n' >&7
    exec 7>&-
    wait "$PID1"
    rc1=$(cat "$T/rc1.txt" 2>/dev/null || echo 99)
    if [ $rc1 -ne 0 ]; then
        cat "$T/err1.txt" | tail -n 20
        casefail "MAIN_MODULE_LOADING_EAGER" "rc=$rc1"
    else
        c1_res=$(python3 -I -B - "$T/err1.txt" <<'PY'
import json, sys
swaps = []
for line in open(sys.argv[1], encoding="utf-8"):
    if line.startswith("[one-core] STATE ") and '"swap"' in line:
        d = json.loads(line.split("[one-core] STATE ", 1)[1])
        swaps.append(d["g"]["swap"])
if len(swaps) != 3:
    print(f"FAIL expected 3 swap STATE records, got {len(swaps)}")
    sys.exit(1)
for i, s in enumerate(swaps, 1):
    boot = int(s["vram_free_boot_mib"])
    mid = int(s["vram_free_mid_mib"])
    gran = int(s["vmm_gran_b"]) // 1048576
    floor = boot - 8 * gran
    if mid < floor:
        print(f"FAIL swap {i}: vram_free_mid_mib={mid} < floor={floor} (boot={boot}, loss={boot-mid} MiB)")
        sys.exit(1)
print(f"PASS swaps=3 boot={swaps[0]['vram_free_boot_mib']} mid={swaps[0]['vram_free_mid_mib']} loss=0 MiB")
PY
)
        if [ $? -eq 0 ]; then
            casepass "MAIN_MODULE_LOADING_EAGER ($c1_res)"
        else
            casefail "MAIN_MODULE_LOADING_EAGER" "$c1_res"
        fi
    fi

    # CASE 2: Preserve Inkling2's explicit CUDA_MODULE_LOADING=LAZY and enforce LAZY under STRATA_VOLTA_FOREVER=1.
    printf 'QUIT\n' > "$T/in_q.txt"
    env CUDA_MODULE_LOADING=LAZY HSQ4_LOG_ENV=1 \
        STRATA_ONE_PROFILE="$T/profile.txt" STRATA_ONE_PC="$T/pc.txt" STRATA_ONE_PAIR="$T/pair.txt" \
        "$T/hsq4_main" --model "$T/mA.txt" --model-facts "$T/factsA.txt" --max-slots 1 --max-context 64 \
        < "$T/in_q.txt" > "$T/out2a.txt" 2> "$T/err2a.txt"
    rc2a=$?
    env -u CUDA_MODULE_LOADING STRATA_VOLTA_FOREVER=1 HSQ4_LOG_ENV=1 \
        STRATA_ONE_PROFILE="$T/profile.txt" STRATA_ONE_PC="$T/pc.txt" STRATA_ONE_PAIR="$T/pair.txt" \
        "$T/hsq4_main" --model "$T/mA.txt" --model-facts "$T/factsA.txt" --max-slots 1 --max-context 64 \
        < "$T/in_q.txt" > "$T/out2b.txt" 2> "$T/err2b.txt"
    rc2b=$?
    if [ $rc2a -ne 0 ] || [ $rc2b -ne 0 ]; then
        casefail "PRESERVES_INK_AND_VOLTA" "rc2a=$rc2a rc2b=$rc2b"
    elif ! grep -q '^\[hsq4-probe\] CUDA_MODULE_LOADING=LAZY$' "$T/err2a.txt"; then
        casefail "PRESERVES_INK_AND_VOLTA" "explicit CUDA_MODULE_LOADING=LAZY was overwritten: $(grep 'hsq4-probe' "$T/err2a.txt")"
    elif ! grep -q '^\[hsq4-probe\] CUDA_MODULE_LOADING=LAZY$' "$T/err2b.txt"; then
        casefail "PRESERVES_INK_AND_VOLTA" "STRATA_VOLTA_FOREVER=1 did not select LAZY: $(grep 'hsq4-probe' "$T/err2b.txt")"
    elif ! grep -q 'volta-forever detected: setting CUDA_MODULE_LOADING=LAZY' "$T/err2b.txt"; then
        casefail "PRESERVES_INK_AND_VOLTA" "missing volta-forever notice on stderr"
    else
        casepass "PRESERVES_INK_AND_VOLTA"
    fi
fi

# ---- Case 3: real qwen4_family_step.cu strata_one_dev_read context init before cudaMemGetInfo ----
cat > "$T/cuda_runtime.h" <<CPP
#pragma once
#include "$S/tests/one/b3b4cuda/syntax/cuda_runtime.h"
#include <cstdlib>
#include <cstring>
namespace hsq4_cuda {
extern int g_free_null_calls;
extern int g_meminfo_calls;
extern int g_free_before_first_meminfo;
extern bool g_ctx_ready;
extern int g_live_allocs;
extern int g_live_streams;
extern int g_live_hb;
extern int g_live_ple;
inline cudaError_t track_free(void* p) {
    if (p == nullptr) {
        ++g_free_null_calls;
        g_ctx_ready = true;
        return cudaSuccess;
    }
    --g_live_allocs;
    std::free(p);
    return cudaSuccess;
}
inline cudaError_t track_malloc(void** p, size_t n) {
    const size_t cap = (n > (size_t) (4U << 20)) ? (size_t) 4096U : (n ? n : 16U);
    *p = std::malloc(cap);
    if (*p) { std::memset(*p, 0, cap); ++g_live_allocs; return cudaSuccess; }
    return cudaErrorMemoryAllocation;
}
inline cudaError_t track_meminfo(size_t* fr, size_t* tot) {
    if (g_meminfo_calls == 0) g_free_before_first_meminfo = g_free_null_calls;
    ++g_meminfo_calls;
    // Simulate CUDA runtime: when CUDA_MODULE_LOADING=EAGER, EAGER module loading happens on context init
    // (cudaFree(nullptr)), NOT on a bare query if context has not initialized modules yet.
    const char* mode = std::getenv("CUDA_MODULE_LOADING");
    const bool eager = (mode != nullptr && std::strcmp(mode, "EAGER") == 0);
    const size_t mod_b = (eager && g_ctx_ready) ? (24ULL << 20) : 0ULL;
    if (fr) *fr = (15685ULL << 20) - mod_b;
    if (tot) *tot = (16376ULL << 20);
    return cudaSuccess;
}
}
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = (cudaStream_t) 1; ++hsq4_cuda::g_live_streams; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { if (s) --hsq4_cuda::g_live_streams; return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* fr, size_t* tot) { return hsq4_cuda::track_meminfo(fr, tot); }
#undef cudaMalloc
#undef cudaFree
#undef cudaMemset
#undef cudaMemcpy
#undef cudaMemcpyAsync
#define cudaMalloc(p, n) hsq4_cuda::track_malloc((p), (n))
#define cudaFree(p) hsq4_cuda::track_free((p))
#define cudaMemset(p, v, n) ((void)(p), (void)(v), (void)(n), cudaSuccess)
#define cudaMemcpy(d, s, n, k) ((void)(d), (void)(s), (void)(n), (void)(k), cudaSuccess)
#define cudaMemcpyAsync(d, s, n, k, st) ((void)(d), (void)(s), (void)(n), (void)(k), (void)(st), cudaSuccess)
CPP

cat > "$T/q4_step_stubs.cpp" <<'CPP'
#define QWEN4_TRUNK_DEVICE
#define QWEN4_MTP_DEVICE
#include "qwen4_family_step.hpp"
#include "qwen4_mtp.cuh"
#include "qwen4_trunk_ops.hpp"
#include "qwen4_family_mem.hpp"
#include "strata/core/vmm.hpp"
#include <cstdlib>

namespace hsq4_cuda {
int g_free_null_calls = 0;
int g_meminfo_calls = 0;
int g_free_before_first_meminfo = 0;
bool g_ctx_ready = false;
int g_live_allocs = 0;
int g_live_streams = 0;
int g_live_hb = 0;
int g_live_ple = 0;
}

namespace strata::kernels {
int gdn_compiled_state_size() { return 128; }
int gdn_compiled_conv_kernel() { return 4; }
bool native_router_topk_supported(int, int) { return true; }
bool embed_type_supported(int) noexcept { return true; }
uint64_t qsa_decode_attn_scratch_floats(int64_t, const QsaShapes&) { return 64; }
const RopeScaling& rope_scaling() { static RopeScaling r; return r; }
void rope_scaling_set(const RopeScaling&) {}
size_t iq_row_bytes(int, int64_t n) noexcept { return (size_t) n * 2; }
void iq_embed_rows(int, const void*, size_t, const int32_t*, int64_t, int64_t, float*, void*) {}
void broadcast_streams(const float*, float*, int64_t, int, int, void*) {}
void logits_nonfinite_rows(const float*, int, int, uint32_t*, void*) {}
static uint32_t stub_ple_rb(int hd) { return (uint32_t) hd * 2U; }
static void stub_ple_dq(const uint8_t*, float, float*) {}
static void stub_ple_dq_hd(const uint8_t*, float, float*, int) {}
static const PleFormatInfo& stub_ple_fmt() {
    static const PleFormatInfo f{PleFormat::BF16, "BF16", "BF16", 320, false, stub_ple_dq, stub_ple_rb, stub_ple_dq_hd};
    return f;
}
const PleFormatInfo& ple_format_info(PleFormat) { return stub_ple_fmt(); }
const PleFormatInfo* ple_format_for_type(const char*) { return &stub_ple_fmt(); }
bool ple_consts_make(const PleConsts& c, const std::vector<uint64_t>&, const std::vector<uint64_t>&, const std::vector<uint64_t>&, PleConsts& o, std::string&) { o = c; return true; }
bool ple_geometry_valid(const PleConsts&, int64_t, std::string&) { return true; }
PleTable::PleTable() { ++hsq4_cuda::g_live_ple; }
PleTable::~PleTable() { --hsq4_cuda::g_live_ple; }
bool PleTable::open(const std::string&, std::string&, const PleIoOptions&) { return true; }
namespace cpu { int iq256_gather_setting() { return 0; } bool cpu_gather_fast_here() { return false; } }
}

namespace qwen4 {
bool trunk_ops_type_ok(int) { return true; }
bool trunk_state_alloc(const TrunkDims&, TrunkBuffers* out, std::string*) { *out = TrunkBuffers(); return true; }
void trunk_state_free(TrunkBuffers* out) { *out = TrunkBuffers(); }
bool mtp_state_alloc(const TrunkDims&, int, int, int, MtpDevice* out, std::string*) { *out = MtpDevice(); return true; }
void mtp_state_free(MtpDevice* m) { if (m) *m = MtpDevice(); }
HeadBuffers head_logits_init(const TrunkDims&, const void*, long, std::FILE*, std::string*) { return HeadBuffers(); }
void head_logits_free(HeadBuffers* h) { if (h) *h = HeadBuffers(); }
void argmax_rows_f32(const float*, int, int, int*, void*) {}
CudaMtpPrims::~CudaMtpPrims() = default;
bool CudaMtpPrims::bind_slot(int, std::string*) { return true; }
bool CudaMtpPrims::embed(const int32_t*, int, float*, std::string*) { return true; }
void CudaMtpPrims::rms_norm_streams(const float*, const Wt&, float*, int, int, int) {}
void CudaMtpPrims::concat(const float*, const float*, float*, int, int, int) {}
void CudaMtpPrims::argmax(const float*, int, int, int32_t* out_host) { if (out_host) out_host[0] = 0; }
struct CudaMoeBackend::Impl {};
CudaMoeBackend::CudaMoeBackend(const TrunkDims&, const std::vector<const ExpertW*>&, void*, bool) {}
CudaMoeBackend::~CudaMoeBackend() = default;
bool CudaMoeBackend::init(std::string*) { return true; }
bool CudaMoeBackend::fetch_routes(const int32_t*, int, std::vector<int32_t>*, std::string*) { return true; }
bool CudaMoeBackend::alloc_dev(int64_t, uint64_t* base, std::string*) { *base = 0x1000; return true; }
bool CudaMoeBackend::put_dev(uint64_t, const void*, int64_t, std::string*) { return true; }
bool CudaMoeBackend::sync(std::string*) { return true; }
bool CudaMoeBackend::alloc_stage(int, int64_t, uint64_t* base, std::string*) { *base = 0x2000; return true; }
bool CudaMoeBackend::stage_put(uint64_t, const void*, int64_t, std::string*) { return true; }
bool CudaMoeBackend::run_dev(int, const std::vector<DevGroup>&, const float*, int, float*, std::string*) { return true; }
bool CudaMoeBackend::run_lane(const LaneBatch&, const float*, int, float*, std::string*) { return true; }
int CudaMoeBackend::dev_route_max_entries() const { return 0; }
bool CudaMoeBackend::run_dev_resident(int, const float*, int, const int32_t*, uint64_t, int64_t, float*, std::string*) { return true; }
long long CudaMoeBackend::take_calls() { return 0; }
struct CudaTrunkOps::Impl {};
CudaTrunkOps::CudaTrunkOps(const OpsInit&) {}
CudaTrunkOps::~CudaTrunkOps() = default;
bool CudaTrunkOps::init(std::string*) { return true; }
void CudaTrunkOps::begin_step(int, int32_t, int64_t) {}
void CudaTrunkOps::begin_batch(int, const BatchSeg*, int) {}
void CudaTrunkOps::stage_tag(int) {}
bool CudaTrunkOps::can_batch_slots() const { return false; }
void CudaTrunkOps::bind_batch_seg(int) {}
bool CudaTrunkOps::qsa_attention_slots(int, const QsaIo&, const BatchSeg*, int) { return false; }
bool CudaTrunkOps::gdn_step_slots(int, const GdnIo&, const BatchSeg*, int) { return false; }
void CudaTrunkOps::matmul(const Wt&, const float*, float*, int) {}
void CudaTrunkOps::copy_rows(float*, int64_t, const float*, int64_t, int, int) {}
void CudaTrunkOps::norm_rope(const float*, int, const Wt&, float*, int, int, int) {}
void CudaTrunkOps::gate_mul(float*, int64_t, const float*, int64_t, int, int) {}
void CudaTrunkOps::hc_read(const HcArgs&) {}
void CudaTrunkOps::hc_write(float*, const float*, const float*, int, int, int) {}
void CudaTrunkOps::kv_append(int, const float*, const float*, int, int32_t) {}
void CudaTrunkOps::qsa_attention(int, const QsaIo&) {}
void CudaTrunkOps::gdn_step(int, const GdnIo&) {}
void CudaTrunkOps::router_topk(const float*, int32_t*, float*, int) {}
void CudaTrunkOps::swiglu(const float*, const float*, float*, int64_t) {}
void CudaTrunkOps::row_sigmoid_scale(float*, int, const float*, int) {}
void CudaTrunkOps::moe_combine(const float*, const float*, const float*, float*, int) {}
void CudaTrunkOps::ple_gather(const int32_t*, const int32_t*, int, int, float*) {}
void CudaTrunkOps::ple_postops(int, const PleIo&) {}
void CudaTrunkOps::window_commit(int) {}
void CudaTrunkOps::set_window_verify(bool) {}
void CudaTrunkOps::set_graph_scope(bool) {}
bool CudaTrunkOps::bind_slot_state(const std::vector<QsaLayerState>&, const std::vector<GdnLayerState>&, const std::vector<PleLayerState>&, std::string*) { return true; }
long long CudaTrunkOps::take_calls() { return 0; }
void kv_card_set_stream(const KvCard*, void*) {}
void kv_card_set_io_stream(const KvCard*, void*) {}
bool KvCard::open(const KvCardCfg&, std::string*) { return true; }
void KvCard::close() {}
bool KvCard::sync_slot(int, const std::vector<int>&, std::string*) { return true; }
void KvCard::reset_slot(int) {}
const std::vector<QsaLayerState>& KvCard::slot_state(int) const { static const std::vector<QsaLayerState> v; return v; }
bool KvCard::save_slot(int, int64_t, uint8_t*, size_t, size_t*, std::string*) const { return false; }
bool KvCard::restore_slot(int, int64_t, const uint8_t*, size_t, std::string*) { return false; }
}
namespace strata::core {
bool vmm_available() { return true; }
uint64_t vmm_granularity() { return 2097152; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool vmm_copy_d2d(void*, const void*, uint64_t) { return false; }
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
VmmChunk VmmRange::unmap(int64_t) { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return true; }
}
CPP

cat > "$T/q4_step_drv.cpp" <<'CPP'
#include "one/core/one_admit.hpp"
#include "strata/core/volta_forever.hpp"
#include <cstdio>
#include <string>

bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string* why);
namespace hsq4_cuda { extern int g_free_null_calls; extern int g_meminfo_calls; extern int g_free_before_first_meminfo; }

int main() {
    (void) strata::core::apply_default_cuda_module_loading();
    one_admit::AdmitIn in1{}, in2{};
    int64_t room1 = 0, room2 = 0;
    std::string why;
    if (!strata_one_dev_read(&in1, &room1, &why)) { std::fprintf(stderr, "FAIL dev_read 1: %s\n", why.c_str()); return 1; }
    if (!strata_one_dev_read(&in2, &room2, &why)) { std::fprintf(stderr, "FAIL dev_read 2: %s\n", why.c_str()); return 1; }
    if (hsq4_cuda::g_free_before_first_meminfo != 1) {
        std::fprintf(stderr, "FAIL cudaFree(nullptr) calls before first cudaMemGetInfo=%d (want 1)\n", hsq4_cuda::g_free_before_first_meminfo);
        return 1;
    }
    if (hsq4_cuda::g_free_null_calls != 1) {
        std::fprintf(stderr, "FAIL cudaFree(nullptr) called %d times across 2 reads (want 1)\n", hsq4_cuda::g_free_null_calls);
        return 1;
    }
    if (in1.free_b != ((15685LL - 24LL) << 20)) {
        std::fprintf(stderr, "FAIL boot free_b=%lld MiB (want 15661 MiB with EAGER modules loaded upfront)\n",
                     (long long) (in1.free_b >> 20));
        return 1;
    }
    std::printf("PASS free_before_meminfo=%d free_mib=%lld\n", hsq4_cuda::g_free_before_first_meminfo, (long long) (in1.free_b >> 20));
    return 0;
}
CPP

CU_INC=(-I "$T" -I "$S/src/qwen4" -I "$S/src/one" -I "$S/src/one/core" -I "$S/src" -I "$T/geo" -I "$S/include")
if ! nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread "${CU_INC[@]}" -x c++ -c "$Q4STEP" -o "$T/q4s.o" 2> "$T/q4s.err" ||
   ! nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread "${CU_INC[@]}" -c "$T/q4_step_stubs.cpp" -o "$T/q4stubs.o" 2>> "$T/q4s.err" ||
   ! nice -n 19 g++ -std=c++17 -O1 -mavx2 -mfma -mf16c -I "$S/include" -I "$S/src" -I "$S/third_party/strata-llama/ggml/src" -I "$S/third_party/strata-llama/ggml/include" \
       -c "$S/src/kernels/cpu/iq_avx2.cpp" -o "$T/iq_avx2.o" 2>> "$T/q4s.err" ||
   ! nice -n 19 g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread -I "$S/src" -I "$S/include" \
       "$T/q4_step_drv.cpp" "$T/q4s.o" "$T/q4stubs.o" "$T/iq_avx2.o" -o "$T/q4_step_drv" 2>> "$T/q4s.err"; then
    cat "$T/q4s.err" | tail -n 25
    casefail "QWEN4_DEV_READ_CONTEXT_INIT" "build failed"
else
    c3_res=$(env -u CUDA_MODULE_LOADING -u STRATA_VOLTA_FOREVER "$T/q4_step_drv" 2>&1)
    if [ $? -eq 0 ]; then
        casepass "QWEN4_DEV_READ_CONTEXT_INIT ($c3_res)"
    else
        casefail "QWEN4_DEV_READ_CONTEXT_INIT" "$c3_res"
    fi
fi

# ---- Case 4: source contracts (MAIN.sh:516 no bare getenv, apply_default_cuda_module_loading before vram_boot_mib) ----
c4_res=$(python3 -I -B - "$ONEMAIN" "$Q4STEP" <<'PY'
import sys
from pathlib import Path
main_s = Path(sys.argv[1]).read_text(encoding="utf-8")
step_s = Path(sys.argv[2]).read_text(encoding="utf-8")
if "getenv" in main_s:
    print("FAIL one_main.cpp contains bare getenv")
    sys.exit(1)
p_inc = main_s.find("strata/core/volta_forever.hpp")
p_apply = main_s.find("apply_default_cuda_module_loading()")
p_boot = main_s.find("vram_boot_mib = fam->")
if p_inc < 0 or p_apply < 0 or p_boot < 0 or p_apply >= p_boot:
    print(f"FAIL ordering: inc={p_inc} apply={p_apply} boot={p_boot}")
    sys.exit(1)
fn_idx = step_s.find("bool strata_one_dev_read(")
fn_body = step_s[fn_idx:] if fn_idx >= 0 else ""
p_cf = fn_body.find("cudaFree(nullptr)")
p_mi = fn_body.find("cudaMemGetInfo(")
if p_cf < 0 or p_mi < 0 or p_cf >= p_mi:
    print(f"FAIL qwen4 strata_one_dev_read missing cudaFree(nullptr) before cudaMemGetInfo")
    sys.exit(1)
print("PASS contracts ok")
PY
)
if [ $? -eq 0 ]; then
    casepass "SOURCE_CONTRACTS"
else
    casefail "SOURCE_CONTRACTS" "$c4_res"
fi

if [ "$NFAIL" -eq 0 ]; then
    echo "PASS HSQ4-FIX (4 cases)"
    exit 0
else
    echo "FAIL HSQ4-FIX ($NFAIL failed)"
    exit 1
fi
