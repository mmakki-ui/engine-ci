#!/usr/bin/env bash
# ONE-MODES.sh - ONE-MAIN-MODES host test (E5-R4-08, E5-R4-09, E5-R4-12): one_main.cpp owns the single int main() and mode table. ASD-STE100.
# Needs g++, python3, and CUDA headers (for ds4_main.cpp). No CUDA run, no card, no box, no nvcc.
# Prints PASS ONE-MODES and exits 0, or prints failures and exits 1.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(cd "$D/../../.." && pwd)            # engine folder
ROOT=$(cd "$S/.." && pwd)               # repo root
CUDA_INC=${CUDA_INC:-/usr/local/cuda-13.0/include}
O=$(mktemp -d "${TMPDIR:-/tmp}/one_modes.XXXXXX") || exit 2
trap 'rm -rf "$O"' EXIT
bad=0
fail_msg() { echo "FAIL ONE-MODES: $*"; bad=$((bad + 1)); }

# ---- Part 1: source & retire rows --------------------------------------------------------------------------------
sed -n 's/^#ONE|//p' "$ROOT/tools/one/data/retire-list.tsv" > "$O/rows.tsv"
if python3 -I "$ROOT/tools/one/clean_check.py" retire --root "$ROOT" --list "$O/rows.tsv" --only E5-R4-08,E5-R4-09,E5-R4-12 > "$O/ret.txt" 2>&1; then
    echo "MODES-SRC retire PASS: E5-R4-08, E5-R4-09, E5-R4-12 closed"
else
    cat "$O/ret.txt"
    fail_msg "retire rows E5-R4-08,E5-R4-09,E5-R4-12 still open"
fi

check_count() {
    local f=$1 pat=$2 want=$3 got
    got=$(grep -c -E "$pat" "$f" || true)
    if [ "$got" != "$want" ]; then
        fail_msg "$f has $got matches for /$pat/, expected $want"
    fi
}
check_count "$S/src/one/one_main.cpp" '^int main\(' 1
check_count "$S/src/inkling2/ink_main.cpp" 'int main\(' 0
check_count "$S/src/dsv41/ds4_main.cpp" 'int main\(' 0
check_count "$S/src/inkling2/CMakeLists.txt" 'STRATA_ONE_NO_MAIN' 0
check_count "$S/src/dsv41/CMakeLists.txt" 'STRATA_ONE_NO_MAIN' 0
grep -q 'kModeTable' "$S/src/one/one_main.cpp" || fail_msg "one_main.cpp does not define kModeTable"
grep -q 'int (\*run_mode)' "$S/src/one/core/one_family.hpp" || fail_msg "one_family.hpp does not define run_mode"

[ "$bad" = 0 ] || exit 1

# ---- Part 2: fake family (toy_family.hpp) through REAL one_main.cpp (int main + mode table + --check fallthrough) ----
cat > "$O/fake_modes.cpp" <<'CPP'
#define strata_one_family toy_strata_one_family_base
#include "toy_family.hpp"
#undef strata_one_family
#include "strata/core/vmm.hpp"
#include <cstdio>
#include <cstring>

namespace {
int fake_run_mode(strata_family*, const char* mode, int argc, char** argv, int* out_rc) {
    if (mode == nullptr) return 0;   // fall through to core (--check / --serve)
    std::printf("FAKE_MODE=%s ARGC=%d", mode, argc);
    for (int i = 1; i < argc; ++i) std::printf(" %s", argv[i]);
    std::printf("\n");
    *out_rc = (std::strcmp(mode, "kld-eval") == 0) ? 7 : 0;
    return 1;
}
}  // namespace

strata_family* strata_one_family(void) {
    strata_family* f = toy_strata_one_family_base();
    f->run_mode = fake_run_mode;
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
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
}
CPP

CXX="nice -n 19 g++ -std=c++17 -O0 -pthread"
if ! $CXX -Wall -Wextra -Werror -I "$S/src/one/core" -I "$S/src/one" -I "$S/src" -I "$S/include" -I "$S/tests/one/e2" \
    "$S/src/one/one_main.cpp" "$O/fake_modes.cpp" -o "$O/fake_modes" 2> "$O/fake_build.err"; then
    cat "$O/fake_build.err"
    fail_msg "fake_modes did not build against real one_main.cpp"
    exit 1
fi

for spec in \
    "info:--info foo.strata" \
    "selfcheck:--selfcheck" \
    "bench:--bench --parallel 2" \
    "dump-ref:--dump-ref out.bin" \
    "kld-eval:--kld-eval ref.bin" \
    "export-tokenizer:--export-tokenizer a.strata outdir" \
    "pack-info:--pack-info --pack pdir" \
    "profile-run:--profile-run 1,2" \
    "spec-eval:--spec-eval 1,2" \
    "score:--score 1,2" \
    "multi-check:--multi-check --parallel 2 --ids 1,2" \
    "encode-image:--encode-image img.rgb" \
    "sampler-test:--sampler-test" \
    "ids:--ids 1,2" \
    "version:--version" \
    "help:--help"; do
    mode=${spec%%:*}
    args=${spec#*:}
    rc=0
    GOT=$(env -i PATH="$PATH" "$O/fake_modes" $args 2>&1) || rc=$?
    WANT="FAKE_MODE=$mode ARGC=$((1 + $(printf '%s\n' "$args" | wc -w))) $args"
    want_rc=0; [ "$mode" = "kld-eval" ] && want_rc=7
    if [ "$rc" != "$want_rc" ] || [ "$GOT" != "$WANT" ]; then
        fail_msg "fake_modes $mode: rc=$rc (want $want_rc) got=[$GOT] want=[$WANT]"
    fi
done

mkdir -p "$O/chk"
printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$O/chk/profile.txt"
printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$O/chk/pc.txt"
printf 'reserve.base_mib 88\nreserve.slot_mib 160\nreserve.graph_cap_slots 2\nreserve.ctx_base_tok 32768\nreserve.ctx_step_mib 0\nreserve.swap_guard_mib 16\nmax_slots 2\nserve.max_ctx 256\nserve.seed 42\nkv.align_tokens 16\nkv_fmt_min_ctx 100000\n' > "$O/chk/pair.txt"
printf 'pair.serve.top_k_cap 128\npair.serve.finite_stride 67\npair.serve.loop_min_len 96\npair.serve.loop_max_period 32\npair.serve.loop_short_period 4\npair.serve.loop_short_reps 24\npair.serve.loop_long_reps 10\npair.serve.top_k_default 64\npair.serve.last_n_default 64\n' >> "$O/chk/pair.txt"
printf 'arch toy\nnum_hidden_layers 4\nhidden_size 8\nvocab 16\neos_token_id 9\ntoy.width 3\nreserve.m_forest_cap 8\nreserve.t1_stage_mib 33\nreserve.kv_move_visit_kb 3.0\nreserve.drafter_slot_mib 0\nreserve.drafter_kv_step_mib 0\n' > "$O/chk/facts.txt"
touch "$O/chk/m.bin"
rc=0
CHK_OUT=$(env -i PATH="$PATH" STRATA_ONE_PROFILE="$O/chk/profile.txt" STRATA_ONE_PC="$O/chk/pc.txt" STRATA_ONE_PAIR="$O/chk/pair.txt" \
    "$O/fake_modes" --model "$O/chk/m.bin" --model-facts "$O/chk/facts.txt" --check 2>&1) || rc=$?
if [ "$rc" != 0 ] || ! printf '%s\n' "$CHK_OUT" | grep -q 'strata-one --check: ok'; then
    fail_msg "fake_modes --check fallthrough failed (rc=$rc): $CHK_OUT"
else
    echo "MODES-FAKE PASS (16 mode table routes + --check fallthrough)"
fi

# ---- Part 3: real ink_main.cpp through REAL one_main.cpp (int main) + direct parity ---------------------------
cat > "$O/ink_drv.cpp" <<'CPP'
#include "ink_main.cpp"
#include "strata/core/vmm.hpp"
void strata::artifact::StrataFileReader::close() {}
bool strata::artifact::StrataFileReader::open(const std::string&, std::string& err) { err = "no model file in host test"; return false; }
bool strata::artifact::StrataFileReader::read_section(uint32_t, std::vector<uint8_t>&, std::string& err) const { err = "no model file in host test"; return false; }
bool strata::artifact::StrataFileReader::read_at(uint64_t, void*, size_t, std::string& err) const { err = "no model file in host test"; return false; }
namespace strata::quant {
bool can_dequant(Type) noexcept { return false; }
bool dequant_row(Type, const void*, float*, int64_t) { return false; }
}
extern "C" {
const char* stbi_failure_reason(void) { return "no image in host test"; }
void stbi_image_free(void*) {}
unsigned char* stbi_load_from_memory(const unsigned char*, int, int*, int*, int*, int) { return nullptr; }
}
namespace ink2 {
struct StubBe : InkBackend {
    const char* backend_name() const noexcept override { return "stub-host"; }
    std::string device_info() const override { return "host0"; }
    ink2::BackendStats stats() const override { return ink2::BackendStats(); }
    bool init(const InkModelFile&, const BackendOpts&, std::string&) override { return true; }
    bool alloc_slot(int, int, KvDtype, std::string&) override { return true; }
    void free_slot(int) override {}
    void reset_slot(int) override {}
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}
    bool forward_batch(const StepBatch&, float*, TapCapture*, std::string&) override { return true; }
    bool selfcheck(std::string&) override { return true; }
};
std::unique_ptr<InkBackend> make_cpu_backend() { return std::make_unique<StubBe>(); }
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
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
}
#ifdef DIRECT_TEST
int strata_one_main(int, char**) { return 0; }
int main(int argc, char** argv) {
    // Call ink_main's run_mode directly without going through one_main.cpp
    int out_rc = 0;
    strata_family* f = strata_one_family();
    if (!f || !f->run_mode) return 99;
    f->run_mode(f, nullptr, argc, argv, &out_rc);
    return out_rc;
}
#endif
CPP

IINC="-I$S/src/inkling2 -I$S/src/one -I$S/src -I$S/include -I$S/tests/one/stub"
IFL="-Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-format-truncation"
if ! $CXX $IFL $IINC -c "$O/ink_drv.cpp" -o "$O/ink_drv.o" 2> "$O/ink_drv.err" \
   || ! $CXX $IFL $IINC -c "$S/src/one/one_main.cpp" -o "$O/one_main_17.o" 2> "$O/om17.err" \
   || ! $CXX "$O/ink_drv.o" "$O/one_main_17.o" -o "$O/ink_one" 2> "$O/ink_link.err" \
   || ! $CXX $IFL -DDIRECT_TEST $IINC "$O/ink_drv.cpp" -o "$O/ink_direct" 2> "$O/ink_dir.err"; then
    cat "$O/ink_drv.err" "$O/om17.err" "$O/ink_link.err" "$O/ink_dir.err" 2>/dev/null | head -20
    fail_msg "ink_main.cpp build through one_main.cpp failed"
else
    for m in "--version" "--help" "--selfcheck"; do
        rc1=0; rc2=0
        OUT1=$(env -i PATH="$PATH" "$O/ink_one" $m 2>&1) || rc1=$?
        OUT2=$(env -i PATH="$PATH" "$O/ink_direct" $m 2>&1) || rc2=$?
        if [ "$rc1" != "$rc2" ] || [ "$OUT1" != "$OUT2" ] || [ -z "$OUT1" ]; then
            fail_msg "ink $m parity failed (rc $rc1 vs $rc2): [$OUT1] != [$OUT2]"
        fi
    done
    env -i PATH="$PATH" "$O/ink_one" --selfcheck | grep -qF '[selfcheck] PASS backend=stub-host (host0)' || fail_msg "ink --selfcheck missing expected output"
    [ "$bad" = 0 ] && echo "MODES-INK PASS (--version, --help, --selfcheck identical through one_main.cpp)"
fi

# ---- Part 4: real ds4_main.cpp through REAL one_main.cpp (int main) + direct parity ---------------------------
if [ -f "$CUDA_INC/cuda_runtime_api.h" ]; then
    python3 -I -B - "$S/tests/one/e5/D-LOOP.sh" "$O" <<'PY' || { fail_msg "extract fake/stubs from D-LOOP.sh"; exit 1; }
import re, sys
s = open(sys.argv[1], encoding="utf-8").read()
for name in ("fake.cpp", "stubs.cpp"):
    m = re.search(r"cat > \"\$O/" + name + r"\" <<'CPP'\n(.*?)\nCPP\n", s, re.S)
    assert m, name
    open(sys.argv[2] + "/" + name, "w", encoding="utf-8").write(m.group(1) + "\n")
PY
    DINC="-I$S/src/dsv41/compat -I$S/src/dsv41 -I$S/include -I$S/third_party/ggml -I$S/src/prefill -I$S/third_party/strata-ggml/ggml/include -I$S/src -isystem $CUDA_INC"
    DDEF='-DSTRATA_DSV41_TQ_CPU=1 -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_PREFILL_FUSED=1 -DSTRATA_PREFILL_MMQ=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERIFY_MAX_T=8 -DDS4_BUILD_ID="host" -DSTRATA_VERSION="0.1.66"'
    CXX20="nice -n 19 g++ -std=c++20 -O0 -pthread"
    mkdir -p "$O/pack"
    truncate -s 128 "$O/pack/m.bin"
    printf 'vocab_size 101\nhidden_size 64\neos_token_id 1\nmodel_dir %s\n' "$O/pack" > "$O/pack/ds4.txt"
    printf 'file 0 m.bin\nt blk.0.attn_q.weight F16 0 0 128 8x8\n' > "$O/pack/tensors.txt"
    printf 'mem.total_gb 64\nmem.avail_gb 60\nowner.min_avail_ram_gb 8\nowner.pin_cap_gb 8\ngpu.vram_mib 16000\ngpu.alloc_gran_mib 8\n' > "$O/pc.txt"
    if ! $CXX20 $DINC $DDEF -c "$S/src/dsv41/ds4_main.cpp" -o "$O/ds_main.o" 2> "$O/ds_m.err" \
       || ! $CXX20 $DINC $DDEF -c "$S/src/one/one_main.cpp" -o "$O/ds_om.o" 2> "$O/ds_om.err" \
       || ! $CXX20 $DINC $DDEF -c "$O/fake.cpp" -o "$O/ds_fake.o" 2> "$O/ds_f.err" \
       || ! $CXX20 $DINC $DDEF -c "$O/stubs.cpp" -o "$O/ds_stubs.o" 2> "$O/ds_s.err" \
       || ! $CXX20 $DINC $DDEF -c "$S/src/spec/suffix_drafter.cpp" -o "$O/ds_suf.o" 2> "$O/ds_suf.err" \
       || ! $CXX20 $DINC $DDEF -c "$S/src/dsv41/compat/src/spec/draft_policy.cpp" -o "$O/ds_pol.o" 2> "$O/ds_pol.err" \
       || ! $CXX20 $DINC $DDEF -c "$S/src/platform/io_priority.cpp" -o "$O/ds_io.o" 2> "$O/ds_io.err" \
       || ! $CXX20 $DINC $DDEF -c "$S/src/dsv41/ds4_packinfo.cpp" -o "$O/ds_pi.o" 2> "$O/ds_pi.err" \
       || ! $CXX20 "$O/ds_main.o" "$O/ds_om.o" "$O/ds_fake.o" "$O/ds_stubs.o" "$O/ds_suf.o" "$O/ds_pol.o" "$O/ds_io.o" "$O/ds_pi.o" -o "$O/ds_one" 2> "$O/ds_link.err"; then
        head -20 "$O/ds_m.err" "$O/ds_om.err" "$O/ds_link.err" 2>/dev/null
        fail_msg "ds4_main.cpp build through one_main.cpp failed"
    else
        # Direct invocation of ds4's run_mode via static driver against ds_main.o
        cat > "$O/ds_direct_drv.cpp" <<'CPP'
#include "one_family.hpp"
strata_family* strata_one_family(void);
int strata_one_main(int, char**) { return 0; }
int main(int argc, char** argv) {
    strata_family* f = strata_one_family();
    if (!f || !f->run_mode) return 99;
    int rc = 0;
    f->run_mode(f, nullptr, argc, argv, &rc);
    return rc;
}
CPP
        if ! $CXX20 -I"$S/src/one/core" -c "$O/ds_direct_drv.cpp" -o "$O/ds_direct_drv.o" 2> "$O/ds_dd.err" \
           || ! $CXX20 "$O/ds_main.o" "$O/ds_direct_drv.o" "$O/ds_fake.o" "$O/ds_stubs.o" "$O/ds_suf.o" "$O/ds_pol.o" "$O/ds_io.o" "$O/ds_pi.o" -o "$O/ds_direct" 2> "$O/ds_dl.err"; then
            cat "$O/ds_dd.err" "$O/ds_dl.err"
            fail_msg "ds_direct link failed"
        else
            DATA="$S/data/one"
            for args in "--version" "--help" "--pack $O/pack --pack-info"; do
                rc1=0; rc2=0
                O1=$(env -i PATH="$PATH" STRATA_ONE_PROFILE="$DATA/one-profile.txt" STRATA_ONE_PC="$O/pc.txt" STRATA_ONE_PAIR="$DATA/pair-msi-stealth16-a1vig-ds.txt" STRATA_ONE_MODEL="$DATA/gen/ds.model-facts.txt" "$O/ds_one" $args 2>&1) || rc1=$?
                O2=$(env -i PATH="$PATH" STRATA_ONE_PROFILE="$DATA/one-profile.txt" STRATA_ONE_PC="$O/pc.txt" STRATA_ONE_PAIR="$DATA/pair-msi-stealth16-a1vig-ds.txt" STRATA_ONE_MODEL="$DATA/gen/ds.model-facts.txt" "$O/ds_direct" $args 2>&1) || rc2=$?
                if [ "$rc1" != 0 ] || [ "$rc1" != "$rc2" ] || [ "$O1" != "$O2" ] || [ -z "$O1" ]; then
                    fail_msg "ds4 [$args] parity failed (rc $rc1 vs $rc2): [$O1] != [$O2]"
                fi
            done
            # --ids: compare deterministic token stdout (stderr carries wall-clock tok/s rate)
            rc1=0; rc2=0
            O1=$(env -i PATH="$PATH" STRATA_ONE_PROFILE="$DATA/one-profile.txt" STRATA_ONE_PC="$O/pc.txt" STRATA_ONE_PAIR="$DATA/pair-msi-stealth16-a1vig-ds.txt" STRATA_ONE_MODEL="$DATA/gen/ds.model-facts.txt" "$O/ds_one" --pack "$O/pack" --ids 20,21,22 --n 3 2>/dev/null) || rc1=$?
            O2=$(env -i PATH="$PATH" STRATA_ONE_PROFILE="$DATA/one-profile.txt" STRATA_ONE_PC="$O/pc.txt" STRATA_ONE_PAIR="$DATA/pair-msi-stealth16-a1vig-ds.txt" STRATA_ONE_MODEL="$DATA/gen/ds.model-facts.txt" "$O/ds_direct" --pack "$O/pack" --ids 20,21,22 --n 3 2>/dev/null) || rc2=$?
            if [ "$rc1" != 0 ] || [ "$rc1" != "$rc2" ] || [ "$O1" != "$O2" ] || [ -z "$O1" ]; then
                fail_msg "ds4 [--ids] parity failed (rc $rc1 vs $rc2): [$O1] != [$O2]"
            fi
            [ "$bad" = 0 ] && echo "MODES-DS4 PASS (--version, --help, --pack-info, --ids identical through one_main.cpp)"
        fi
    fi
else
    echo "SKIP ds4_main mode check: no CUDA headers in $CUDA_INC"
fi

[ "$bad" = 0 ] || exit 1
echo "PASS ONE-MODES"
