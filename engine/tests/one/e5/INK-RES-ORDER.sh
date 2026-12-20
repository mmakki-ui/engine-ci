#!/bin/bash
# INK-RES-ORDER.sh - RED-first host test for FIX-INK-RES-ORDER (Fable ESC8 Section 3, 18 Dec 2026).
# Needs g++ and python3 only (no CUDA, no card, no box). Prints PASS INK-RES-ORDER and exits 0.
# Extracts the real restore_prompt_checkpoint, unpark_slot, unpark_rung_ blocks from ink_cuda_backend.cu
# and reserve_checkpoint / reserve_before_restore from ink_kv_ops.cuh and drives real one_plan::plan_reserve_rise.
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../../.." && pwd)
C="$E/src/one/core"
KVOPS="$E/src/inkling2/cuda/ink_kv_ops.cuh"
BK="$E/src/inkling2/cuda/ink_cuda_backend.cu"
PAIR="$E/data/one/pair-msi-stealth16-a1vig-ink.txt"
SCRATCH="${INK_RES_TMP:-$HOME}"
case "$SCRATCH" in
  /tmp|/tmp/*) echo "FAIL INK-RES-ORDER: INK_RES_TMP must not be under /tmp"; exit 2 ;;
esac
T=$(mktemp -d "$SCRATCH/.ink-res-order.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL INK-RES-ORDER: $*"; exit 1; }

[ -f "$KVOPS" ] || fail "missing $KVOPS"
[ -f "$BK" ] || fail "missing $BK"
[ -f "$PAIR" ] || fail "missing $PAIR"
[ -f "$C/one_place.hpp" ] || fail "missing $C/one_place.hpp"
[ -f "$C/one_admit.hpp" ] || fail "missing $C/one_admit.hpp"
[ -f "$C/one_params.hpp" ] || fail "missing $C/one_params.hpp"

# Extract the real C++ reserve + restore methods into C++ includes without mutating repo files.
python3 -I -B - "$KVOPS" "$BK" "$T/extracted.inc" <<'PY' || fail "extract failed"
import sys

kv_src = open(sys.argv[1], encoding="utf-8").read().splitlines()
bk_src = open(sys.argv[2], encoding="utf-8").read().splitlines()

def extract_fn(lines, sig_sub):
    i0 = next((i for i, l in enumerate(lines) if sig_sub in l and "{" in l), None)
    if i0 is None:
        return None
    depth = 0
    started = False
    out = []
    for j in range(i0, len(lines)):
        ln = lines[j]
        out.append(ln)
        for ch in ln:
            if ch == "{":
                depth += 1
                started = True
            elif ch == "}":
                depth -= 1
        if started and depth == 0:
            return "\n".join(out)
    raise RuntimeError(f"unterminated function {sig_sub}")

def extract_until(lines, sig_sub, stop_sub):
    i0 = next((i for i, l in enumerate(lines) if sig_sub in l and "{" in l), None)
    if i0 is None:
        raise RuntimeError(f"missing {sig_sub}")
    out = []
    for j in range(i0, len(lines)):
        out.append(lines[j])
        if stop_sub in lines[j] and j > i0:
            break
    return "\n".join(out)

res_ckpt = extract_fn(kv_src, "void reserve_checkpoint(")
res_restore = extract_fn(kv_src, "int reserve_before_restore(")
restore_head = extract_until(bk_src, "bool restore_prompt_checkpoint(", "cudaMemcpyAsync(d_sconv_snap_")
unpark_head = extract_until(bk_src, "bool unpark_slot(", "if (!parked_image_check(")
unpark_rung_head = extract_until(bk_src, "bool unpark_rung_(", "dps2_copy(rp->im, 1, card_sl);")

with open(sys.argv[3], "w", encoding="utf-8") as f:
    f.write("// Auto-extracted from ink_kv_ops.cuh and ink_cuda_backend.cu\n")
    f.write("struct ExtractedKvOpsBase {\n")
    f.write("    virtual ~ExtractedKvOpsBase() = default;\n")
    f.write("    bool res_ready = true;\n")
    f.write("    int state = 2;\n")
    f.write("    struct { int mode = 0; } test;\n")
    f.write("    int res_n_last = 3;\n")
    f.write("    virtual int ensure_reserve_before_step(int S_new, int64_t C_new, int64_t ring_back_b = 0) = 0;\n")
    f.write(res_ckpt + "\n")
    if res_restore:
        f.write(res_restore + "\n")
    f.write("    void on_step(int pos_max, int) { reserve_checkpoint(pos_max); }\n")
    f.write("};\n")
    # Clean restore_head signature (remove override) and terminate after cudaMemcpyAsync trace point
    rh_lines = restore_head.splitlines()
    rh_lines[0] = rh_lines[0].replace(" override", "")
    f.write("// Restore preamble\n")
    f.write("\n".join(rh_lines[:-1]) + "\n")
    f.write("    trace_h2d_restore(slot, seq_len);\n")
    f.write("    return true;\n}\n\n")
    uh_lines = unpark_head.splitlines()
    uh_lines[0] = uh_lines[0].replace(" override", "")
    f.write("\n".join(uh_lines[:-1]) + "\n")
    f.write("    return restore_prompt_checkpoint(slot, seq_len);\n}\n\n")
    f.write(unpark_rung_head + "\n")
    f.write("    return true;\n}\n")
PY

cat > "$T/ink_res_order_test.cpp" <<'EOF'
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "one_core.hpp"
#include "one_admit.hpp"
#include "one_place.hpp"
#include "one_params.hpp"

// Stubs for symbols referenced by extracted slices of ink_kv_ops.cuh and ink_cuda_backend.cu.
static int g_fails = 0;
#define CHECK(c, ...) do { \
    if (!(c)) { ++g_fails; std::fprintf(stderr, "FAIL line %d: ", __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } \
    else { std::fprintf(stdout, "ok   "); std::fprintf(stdout, __VA_ARGS__); std::fprintf(stdout, "\n"); } \
} while (0)

struct MockHarness;
static MockHarness* g_h = nullptr;

namespace strata { namespace ink { constexpr int kInkVisits = 48; constexpr int kInkSconvCh = 128; } }
namespace ink_one_rows {
inline int e2_align_tokens() { return 512; }
inline int e2_reserve_tokens() { return 256; }
}
namespace ink_trace {
inline bool on() { return false; }
inline bool msf2() { return true; }
inline bool kvoc() { return false; }
inline bool kvseen() { return false; }
inline double now_ms() { return 100.0; }
template <typename... Args> inline void kvseen_step(Args&&...) {}
}

struct StubCudaStream {};
static void* cudaStreamSynchronize(void*) { return nullptr; }
#define INK_CK(x) do { (void)(x); } while (0)

struct ParkedState { virtual ~ParkedState() = default; };
struct PromptCkpt { bool valid = false; int seq_len = 0; };
struct Dps2Im {
    bool has = true;
    int hi = 0;
    bool d_ok = false;
    int d_hi = 0;
    uint8_t* data() { return nullptr; }
};
struct ImageParked : ParkedState { Dps2Im im; int seq_len = 0; };
struct RungParked : ParkedState { Dps2Im im; };

struct StubDspark {
    bool ready = false, nods = true;
    int max_ctx = 32768;
    bool ensure_ctx_cap(int) { return true; }
};
struct StubRunner {
    void* st = nullptr;
    MockHarness* h = nullptr;
    bool ensure_global_kv_cap(int pos);
};

struct MockHarnessBase {
    MockHarnessBase() { g_h = reinterpret_cast<MockHarness*>(this); }
    std::vector<std::string> trace;
    double vfree_mib = 18.0;
    double floor_mib = 16.0;
    int demote_count = 0;
    bool initialized_ = true;
    bool msf_active_ = true;
    struct { bool ls_active = false; } model_;
    void* d_sconv_snap_ = (void*)0x1;
    int max_slots_ = 2;
    int msf2_park_n_ = 4;
    int dps2_n_ = 0;
    int dps2_bound_ = 0;
    std::vector<int> msf2_card_of_{0, 1, -1, -1};
    std::vector<int> msf2_hi_{9300, 8842};
    std::vector<int> card_pos_{9300, 8842};
    std::vector<bool> snap_active_{false, false};
    int dps_bound_ = 0;
    bool tree_snap_ready_ = false;
    std::vector<PromptCkpt> prompt_ckpts_{2};
    StubRunner runner_val_;
    StubRunner* runner_ = &runner_val_;
    std::unique_ptr<StubDspark> dspark_;

    bool dps2_lazy_restore(int, int) { trace.push_back("lazy_restore"); return true; }
    bool msf2_map(int& s) { s = (s >= 0 && s < (int)msf2_card_of_.size()) ? msf2_card_of_[s] : -1; return s >= 0; }
    bool dps2_map(int&) { return true; }
    void reset_slot(int) {}
    bool pfx_ram_ok_() const { return true; }
    bool park_ok_() const { return true; }
    bool can_unpark_rung_(int, int, const ParkedState& st) const { return dynamic_cast<const RungParked*>(&st) != nullptr; }
    void dps2_copy(Dps2Im&, int dir, int slot) { trace.push_back("dps2_copy(" + std::to_string(dir) + "," + std::to_string(slot) + ")"); }
    void trace_h2d_restore(int slot, int seq_len) {
        trace.push_back("ckpt_restore_h2d(slot=" + std::to_string(slot) + ",seq=" + std::to_string(seq_len) + ",vfree=" + std::to_string((int)vfree_mib) + ")");
    }
};

struct MockKvOps;
struct MockBackend : MockHarnessBase {
    MockKvOps* e2_raw = nullptr;
    MockKvOps* e2_ = nullptr;
    bool unpark_rung_hook_skip = true;
    bool unpark_rung_(int slot, int seq_len, ParkedState& st);
    // Extracted methods will be members of MockBackend
    #include "extracted.inc"
};

bool StubRunner::ensure_global_kv_cap(int pos) {
    if (h) reinterpret_cast<MockBackend*>(h)->trace.push_back("ensure_global_kv_cap(" + std::to_string(pos) + ",vfree=" + std::to_string((int)reinterpret_cast<MockBackend*>(h)->vfree_mib) + ")");
    return true;
}

struct MockKvOps : MockBackend::ExtractedKvOpsBase {
    MockBackend* be = nullptr;
    int ensure_reserve_before_step(int S_new, int64_t C_new, int64_t = 0) override {
        one_plan::ReserveState rs;
        rs.v_clean_b = 313LL << 20;
        rs.free_b = static_cast<int64_t>(be->vfree_mib * 1048576.0);
        rs.reserve_b = 304LL << 20;
        rs.g_swap_b = 16LL << 20;
        rs.step_inc_b = 0;
        rs.step_move_b = 0;
        rs.slabs.clear();
        for (int i = 0; i < 6; ++i) {
            one_plan::SlabIn sb;
            sb.bytes = 2LL << 20;
            sb.state = one_plan::kResident;
            rs.slabs.push_back(sb);
        }
        const one_plan::ReserveOut o = one_plan::plan_reserve_rise(rs);
        int done = 0;
        if (o.n_demote > 0) {
            done = std::min(o.n_demote, 6);
            be->vfree_mib += done * 2.0;
            be->demote_count += done;
        }
        be->trace.push_back("reserve(S=" + std::to_string(S_new) + ",C=" + std::to_string(C_new) + ",demote=" + std::to_string(done) + ",vfree=" + std::to_string((int)be->vfree_mib) + ")");
        return done;
    }
};

// Reorder: e2_ inside MockBackend is MockKvOps* (shadow via member pointer set in main)
static int find_idx(const std::vector<std::string>& v, const std::string& sub) {
    for (int i = 0; i < (int)v.size(); ++i) {
        if (v[i].find(sub) != std::string::npos) return i;
    }
    return -1;
}
EOF

# Wait: make sure C++ file compiles cleanly by replacing MockBackend's `e2_` member type and `ExtractedKvOpsBase` visibility!
cat > "$T/build_fix.py" <<'PY'
import sys

p = sys.argv[1]
s = open(p).read()
# Make ExtractedKvOpsBase standalone BEFORE MockBackend so MockBackend::e2_ has concrete type MockKvOps*
PY

cat > "$T/ink_res_order_test.cpp" <<'EOF'
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "one_core.hpp"
#include "one_admit.hpp"
#include "one_place.hpp"
#include "one_params.hpp"

static int g_fails = 0;
#define CHECK(c, ...) do { \
    if (!(c)) { ++g_fails; std::fprintf(stderr, "FAIL line %d: ", __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } \
    else { std::fprintf(stdout, "ok   "); std::fprintf(stdout, __VA_ARGS__); std::fprintf(stdout, "\n"); } \
} while (0)

namespace strata { namespace ink { constexpr int kInkVisits = 48; constexpr int kInkSconvCh = 128; } }
namespace ink_one_rows {
inline int e2_align_tokens() { return 512; }
inline int e2_reserve_tokens() { return 256; }
}
namespace ink_trace {
inline bool on() { return false; }
inline bool msf2() { return true; }
inline bool kvoc() { return false; }
inline bool kvseen() { return false; }
inline double now_ms() { return 100.0; }
template <typename... Args> inline void kvseen_step(Args&&...) {}
}

static void* cudaStreamSynchronize(void*) { return nullptr; }
#define INK_CK(x) do { (void)(x); } while (0)

struct ParkedState { virtual ~ParkedState() = default; };
struct PromptCkpt { bool valid = false; int seq_len = 0; };
struct Dps2Im {
    bool has = true;
    int hi = 0;
    int seq_len = 0;
    bool d_ok = false;
    int d_hi = 0;
};
struct ImageParked : ParkedState { Dps2Im im; };
struct RungParked : ParkedState { Dps2Im im; };

struct StubDspark {
    bool ready = false, nods = true;
    int max_ctx = 32768;
    bool ensure_ctx_cap(int) { return true; }
};

struct TraceSink {
    std::vector<std::string> trace;
    double vfree_mib = 7.9;
    int demote_count = 0;
};

struct StubRunner {
    void* st = nullptr;
    TraceSink* sink = nullptr;
    bool ensure_global_kv_cap(int pos) {
        if (sink) sink->trace.push_back("ensure_global_kv_cap(pos=" + std::to_string(pos) + ",vfree=" + std::to_string((int)(sink->vfree_mib * 10)) + ")");
        return true;
    }
};
EOF

# Rewrite python extractor + main cleanly together
python3 -I -B - "$KVOPS" "$BK" "$T/gen_test.cpp" <<'PY' || fail "generate test failed"
import sys

kv_src = open(sys.argv[1], encoding="utf-8").read().splitlines()
bk_src = open(sys.argv[2], encoding="utf-8").read().splitlines()

def extract_fn(lines, sig_sub):
    i0 = next((i for i, l in enumerate(lines) if sig_sub in l and "{" in l), None)
    if i0 is None:
        return None
    depth = 0
    started = False
    out = []
    for j in range(i0, len(lines)):
        ln = lines[j]
        out.append(ln)
        for ch in ln:
            if ch == "{":
                depth += 1
                started = True
            elif ch == "}":
                depth -= 1
        if started and depth == 0:
            return "\n".join(out)
    raise RuntimeError(f"unterminated {sig_sub}")

def extract_until(lines, sig_sub, stop_sub):
    i0 = next((i for i, l in enumerate(lines) if sig_sub in l and "{" in l), None)
    if i0 is None:
        raise RuntimeError(f"missing {sig_sub}")
    out = []
    for j in range(i0, len(lines)):
        out.append(lines[j])
        if stop_sub in lines[j] and j > i0:
            break
    return "\n".join(out)

res_ckpt = extract_fn(kv_src, "void reserve_checkpoint(")
res_memo = "\n".join(extract_fn(kv_src, sig) for sig in ("int reserve_target(", "void reserve_memo_clear(", "bool reserve_covered(", "void reserve_memo_set("))   # FIX-INK-RESERVE-MEMO
res_restore = extract_fn(kv_src, "int reserve_before_restore(")
restore_head = extract_until(bk_src, "bool restore_prompt_checkpoint(", "cudaMemcpyAsync(d_sconv_snap_")
unpark_head = extract_until(bk_src, "bool unpark_slot(", "if (!parked_image_check(")
unpark_rung_head = extract_until(bk_src, "bool unpark_rung_(", "dps2_copy(rp->im, 1, card_sl);")

rh = restore_head.splitlines()
rh[0] = rh[0].replace(" override", "")
uh = unpark_head.splitlines()
uh[0] = uh[0].replace(" override", "")

hdr = r'''#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "one_core.hpp"
#include "one_admit.hpp"
#include "one_place.hpp"
#include "one_params.hpp"

static int g_fails = 0;
#define CHECK(c, ...) do { \
    if (!(c)) { ++g_fails; std::fprintf(stderr, "FAIL line %d: ", __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } \
    else { std::fprintf(stdout, "ok   "); std::fprintf(stdout, __VA_ARGS__); std::fprintf(stdout, "\n"); } \
} while (0)

namespace strata { namespace ink { constexpr int kInkVisits = 48; constexpr int kInkSconvCh = 128; } }
namespace ink_one_rows {
inline int e2_align_tokens() { return 512; }
inline int e2_reserve_tokens() { return 256; }
inline one_admit::WorkReserveRow live_reserve_row() { one_admit::WorkReserveRow r; r.dyn = true; return r; }   // the covered restore presizes only if dyn (S2 ITEM ink item b); this test has the dynamic reserve
}
namespace ink_trace {
inline bool on() { return false; }
inline bool msf2() { return true; }
inline bool kvoc() { return false; }
inline bool kvseen() { return false; }
inline double now_ms() { return 100.0; }
template <typename... Args> inline void kvseen_step(Args&&...) {}
}

static void* cudaStreamSynchronize(void*) { return nullptr; }
#define INK_CK(x) do { (void)(x); } while (0)

struct ParkedState { virtual ~ParkedState() = default; };
struct PromptCkpt { bool valid = false; int seq_len = 0; };
struct Dps2Im { bool has = true; int hi = 0; int seq_len = 0; bool d_ok = false; int d_hi = 0; };
struct ImageParked : ParkedState { Dps2Im im; };
struct RungParked : ParkedState { Dps2Im im; };
struct StubDspark { bool ready = false, nods = true; int max_ctx = 32768; bool ensure_ctx_cap(int) { return true; } };

struct TraceSink {
    std::vector<std::string> trace;
    double vfree_mib = 7.9;
};

struct StubRunner {
    void* st = nullptr;
    TraceSink* sink = nullptr;
    bool ensure_global_kv_cap(int pos) {
        if (sink) sink->trace.push_back("ensure_global_kv_cap(pos=" + std::to_string(pos) + ",vfree10=" + std::to_string((int)(sink->vfree_mib * 10 + 0.5)) + ")");
        return true;
    }
};

// FIX-INK-RESERVE-MEMO: the restore entry reads the free card bytes; the stub gives 8 MiB.
typedef int cudaError_t;
static const cudaError_t cudaSuccess = 0;
[[maybe_unused]] static cudaError_t ink_cuda_mem_info(size_t* vf, size_t* vt, int) { *vf = 8u << 20; *vt = 1u << 30; return 0; }

struct StubKvOps {
    TraceSink* sink = nullptr;
    bool res_ready = true;
    int state = 2;
    struct { int mode = 0; } test;
    int res_n_last = 3;
    int max_ctx = 1 << 20;
    struct { int primary_gpu = 0; int64_t e2_res_chunks() const { return 4; } } m;
    struct { int kv_dev_ctx = 4096; } r;
    int res_m_target = -1; int res_m_s = -1; int res_m_kv = -1; int64_t res_m_chunks = -1; int64_t res_m_vf = -1;   // the memo of reserve_covered / reserve_memo_set
    int64_t res_plan_vf = -1;   // the free bytes of the last plan read (the step entry takes it)
    void reserve_live_set(int, int64_t) {}
    void reserve_presize_logits(int) {}   // the covered restore calls it (review minor of INKRES15)
    bool res_m_step_demoted = false;
    enum class ReserveEntry { Step, Restore, Rise };
    int ensure_reserve_before_step(int S_new, int64_t C_new, int64_t = 0, ReserveEntry = ReserveEntry::Step) {
        one_plan::ReserveState rs;
        rs.v_clean_b = 313LL << 20;
        rs.free_b = static_cast<int64_t>(sink->vfree_mib * 1048576.0);
        rs.reserve_b = 304LL << 20;
        rs.g_swap_b = 16LL << 20;
        rs.step_inc_b = 0;
        rs.step_move_b = 0;
        for (int i = 0; i < 6; ++i) {
            one_plan::SlabIn sb;
            sb.bytes = 2LL << 20;
            sb.state = one_plan::kResident;
            rs.slabs.push_back(sb);
        }
        const one_plan::ReserveOut o = one_plan::plan_reserve_rise(rs);
        int done = 0;
        if (o.n_demote > 0) {
            done = std::min(o.n_demote, 6);
            sink->vfree_mib += done * 2.0;
        }
        sink->trace.push_back("demote(n=" + std::to_string(done) + ",S=" + std::to_string(S_new) + ",C=" + std::to_string(C_new) + ",vfree10=" + std::to_string((int)(sink->vfree_mib * 10 + 0.5)) + ")");
        return done;
    }
''' + res_memo + "\n" + res_ckpt + "\n" + (res_restore + "\n" if res_restore else "") + r'''    void on_step(int pos_max, int) { reserve_checkpoint(pos_max); }
};

struct StubBackend : TraceSink {
    bool initialized_ = true;
    bool msf_active_ = true;
    struct { bool ls_active = false; } model_;
    void* d_sconv_snap_ = (void*)0x1;
    int max_slots_ = 2;
    int msf2_park_n_ = 4;
    int dps2_n_ = 0;
    int dps2_bound_ = 0;
    std::vector<int> msf2_card_of_{0, 1, -1, -1};
    std::vector<int> msf2_hi_{9300, 8842};
    std::vector<int> card_pos_{9300, 8842};
    std::vector<bool> snap_active_{false, false};
    int dps_bound_ = 0;
    bool tree_snap_ready_ = false;
    std::vector<PromptCkpt> prompt_ckpts_{2};
    StubRunner runner_obj_;
    StubRunner* runner_ = &runner_obj_;
    std::unique_ptr<StubDspark> dspark_;
    std::unique_ptr<StubKvOps> e2_;

    StubBackend() { runner_obj_.sink = this; e2_ = std::make_unique<StubKvOps>(); e2_->sink = this; }
    bool dps2_lazy_restore(int, int) { return true; }
    bool msf2_map(int& s) { s = (s >= 0 && s < (int)msf2_card_of_.size()) ? msf2_card_of_[s] : -1; return s >= 0; }
    bool dps2_map(int&) { return true; }
    void reset_slot(int) {}
    bool pfx_ram_ok_() const { return true; }
    bool can_unpark_rung_(int, int, const ParkedState& st) const { return dynamic_cast<const RungParked*>(&st) != nullptr; }
    void dps2_copy(Dps2Im&, int dir, int slot) {
        trace.push_back("dps2_copy(dir=" + std::to_string(dir) + ",slot=" + std::to_string(slot) + ",vfree10=" + std::to_string((int)(vfree_mib * 10 + 0.5)) + ")");
    }
    bool park_ok_() const { return true; }
''' + "\n".join(rh[:-1]) + r'''
        trace.push_back("ckpt_restore_h2d(slot=" + std::to_string(slot) + ",seq=" + std::to_string(seq_len) + ",vfree10=" + std::to_string((int)(vfree_mib * 10 + 0.5)) + ")");
        return true;
    }
''' + "\n".join(uh[:-1]) + r'''
        return restore_prompt_checkpoint(slot, seq_len);
    }
''' + unpark_rung_head + r'''
        return true;
    }
};

static int find_idx(const std::vector<std::string>& v, const std::string& sub) {
    for (int i = 0; i < (int)v.size(); ++i) {
        if (v[i].find(sub) != std::string::npos) return i;
    }
    return -1;
}

int main(int argc, char** argv) {
    const char* pair_path = (argc > 1) ? argv[1] : "";
    one_admit::work_tracker().reset();
    one_admit::work_tracker().set(0, true);
    one_admit::work_tracker().set(1, true);
    one_admit::work_tracker().set(2, true);

    // Case 1: n4.err:889-892 scenario (slot 1 resident, ckpt_restore seq_len=8842 while vfree=7.9 MiB < 16 MiB)
    {
        StubBackend be;
        be.vfree_mib = 7.9;
        be.e2_->res_n_last = 3;
        // The memo has the SAME target and the same sessions, KV length and slab count, but the free card bytes are BELOW the value after the last plan: the reserve must still run before the restore.
        be.e2_->res_m_target = be.e2_->reserve_target(8842 + 256); be.e2_->res_m_s = 3; be.e2_->res_m_kv = 4096; be.e2_->res_m_chunks = 4; be.e2_->res_m_vf = 1LL << 40;
        be.prompt_ckpts_[1].valid = true;
        be.prompt_ckpts_[1].seq_len = 8842;
        CHECK(be.restore_prompt_checkpoint(1, 8842), "Case 1a: restore_prompt_checkpoint returns true");
        const int idx_dem = find_idx(be.trace, "demote(n=5");
        const int idx_rst = find_idx(be.trace, "ckpt_restore_h2d(");
        CHECK(idx_dem >= 0 && idx_rst >= 0 && idx_dem < idx_rst,
              "Case 1b: reserve demote(5 chunks) runs BEFORE ckpt_restore H2D copies (idx_dem=%d, idx_rst=%d)", idx_dem, idx_rst);
        CHECK(be.trace.size() > (size_t)idx_rst && be.trace[idx_rst].find("vfree10=179") != std::string::npos,
              "Case 1c: ckpt_restore executes with free VRAM lifted to 17.9 MiB >= 16.0 MiB (got: %s)",
              (idx_rst >= 0 ? be.trace[idx_rst].c_str() : "missing"));
        be.e2_->on_step(9344, 503);   // step after ckpt_restore
    }

    // Case 2: unpark_slot (ImageParked) checks reserve BEFORE ensure_global_kv_cap grows card memory
    {
        StubBackend be;
        be.vfree_mib = 7.9;
        be.prompt_ckpts_[0].valid = true;
        be.prompt_ckpts_[0].seq_len = 8842;
        ImageParked ip;
        ip.im.seq_len = 8842;
        CHECK(be.unpark_slot(0, 8842, ip), "Case 2a: unpark_slot(ImageParked) returns true");
        const int idx_dem = find_idx(be.trace, "demote(n=5");
        const int idx_cap = find_idx(be.trace, "ensure_global_kv_cap(");
        CHECK(idx_dem >= 0 && idx_cap >= 0 && idx_dem < idx_cap,
              "Case 2b: reserve demote runs BEFORE ensure_global_kv_cap in unpark_slot (idx_dem=%d, idx_cap=%d)", idx_dem, idx_cap);
    }

    // Case 3: unpark_rung_ (RungParked) checks reserve even when the memo has the same target (the free card bytes fell) BEFORE ensure_global_kv_cap and dps2_copy
    {
        StubBackend be;
        be.vfree_mib = 7.9;
        be.e2_->res_m_target = be.e2_->reserve_target(8842 + 256); be.e2_->res_m_s = 3; be.e2_->res_m_kv = 4096; be.e2_->res_m_chunks = 4; be.e2_->res_m_vf = 1LL << 40;
        RungParked rp;
        rp.im.has = true;
        rp.im.hi = 8842;
        CHECK(be.unpark_rung_(0, 8842, rp), "Case 3a: unpark_rung_(RungParked) returns true");
        const int idx_dem = find_idx(be.trace, "demote(n=5");
        const int idx_cap = find_idx(be.trace, "ensure_global_kv_cap(");
        const int idx_cpy = find_idx(be.trace, "dps2_copy(");
        CHECK(idx_dem >= 0 && idx_cap >= 0 && idx_cpy >= 0 && idx_dem < idx_cap && idx_dem < idx_cpy,
              "Case 3b: reserve demote runs BEFORE ensure_global_kv_cap & dps2_copy in unpark_rung_ (dem=%d cap=%d cpy=%d)",
              idx_dem, idx_cap, idx_cpy);
    }

    // Case 4: verify pair.reserve.slot_mib remains 208 (Fable Section 3.4)
    if (pair_path[0] != '\0') {
        FILE* f = std::fopen(pair_path, "r");
        char buf[512];
        bool found_208 = false;
        while (f && std::fgets(buf, sizeof buf, f)) {
            if (std::strstr(buf, "pair.reserve.slot_mib") && std::strstr(buf, "208")) found_208 = true;
        }
        if (f) std::fclose(f);
        CHECK(found_208, "Case 4: pair.reserve.slot_mib remains 208 (untouched per Fable Section 3.4)");
    }

    std::printf("SUMMARY: %d fail(s)\n", g_fails);
    return g_fails ? 1 : 0;
}
'''

with open(sys.argv[3], "w", encoding="utf-8") as f:
    f.write(hdr)
PY

nice -n 19 g++ -std=c++17 -O2 -I"$C" -I"$E/include" "$T/gen_test.cpp" -o "$T/ink_res_order_test" || fail "compile failed"
"$T/ink_res_order_test" "$PAIR" || fail "host test failed"
echo "PASS INK-RES-ORDER"
