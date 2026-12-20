#!/bin/bash
# SWAPMOD-INIT.sh - unit ONE-IMPL-6 (INT-17D-r0.md section 1; BOX-E9-r0.md:64, :107):
# Binary L (-DINK_ONE_LOOP) always swaps models (ink_trace.h:2322 returns true; HS-3 a049ad67, no switch).
# At Seam::start (start of the binary L swap path), note_swap_model_row notes INK_SWAP_MODEL, validates 0 or 1 (other values fault),
# keeps 0 as a noted no-op (preserving today's always-on behavior), and records in STATE that 1 equals always-on behavior.
# Cases:
#   1  INK_SWAP_MODEL=1 + STRATA_ONE_STRICT=1: zero strict fault, read_known=1, STATE swap_model records row=1, equals_always_on=1, always_on=1.
#   2  INK_SWAP_MODEL=0 + STRATA_ONE_STRICT=1: zero strict fault, noted as a no-op (always_on=1, row=0, noop=1, stderr note).
#   3  INK_SWAP_MODEL=2 + STRATA_ONE_STRICT=1: faults exit 2 with [one-fault] line naming INK_SWAP_MODEL.
#   4  Mutation: removing note_swap_model_row from a scratch ink_one_seam.h causes Case 1 to fail with [one-fault] INK_SWAP_MODEL: the set row has no reader.
#   5  Pins: ink_trace.h keeps #ifdef INK_ONE_LOOP inline bool swap_model() { return true; } (no switch added).
# Needs g++ and python3 only (no CUDA, no model, no box). Prints PASS SWAPMOD-INIT and exits 0, or FAIL SWAPMOD-INIT: ... and exits 1.
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
W=$(mktemp -d "${TMPDIR:-$HOME}/swapmod_init.XXXXXX") || exit 2
trap 'rm -rf "$W"' EXIT
fail() { echo "FAIL SWAPMOD-INIT: $*"; exit 1; }
INC="-I$S/src/inkling2 -I$S/src -I$S/include -I$S/tests/one/stub"
FL="-std=c++17 -O0 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-format-truncation -pthread"

cat > "$W/drv.cpp" <<'EOT'
#define main ink_inkling_main_unused
#include "ink_main.cpp"
#undef main
#include "strata/core/vmm.hpp"
#include <cstdio>
#include <cstring>
#include <string>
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
bool strata::artifact::StrataFileReader::open(const std::string&, std::string& err) { err = "no model"; return false; }
bool strata::artifact::StrataFileReader::read_section(uint32_t, std::vector<uint8_t>&, std::string& err) const { err = "no model"; return false; }
bool strata::artifact::StrataFileReader::read_at(uint64_t, void*, size_t, std::string& err) const { err = "no model"; return false; }
namespace ink2 { std::unique_ptr<InkBackend> make_cpu_backend() { return nullptr; } }

namespace strata::quant {
bool can_dequant(Type) noexcept { return false; }
bool dequant_row(Type, const void*, float*, int64_t) { return false; }
}  // namespace strata::quant

extern "C" {
const char* stbi_failure_reason(void) { return "no image"; }
void stbi_image_free(void*) {}
unsigned char* stbi_load_from_memory(const unsigned char*, int, int*, int*, int*, int) { return nullptr; }
}

struct StrictStub : ink2::InkBackend {
    double vfree = 12000.0, vtot = 16000.0;
    ink2::BackendStats bst;
    const char* backend_name() const noexcept override { return "strictstub"; }
    std::string device_info() const override { return "strictstub"; }
    ink2::BackendStats stats() const override { return bst; }
    bool init(const ink2::InkModelFile&, const ink2::BackendOpts&, std::string&) override {
        one_sched_run_chunk_ref() = 0;
        return true;
    }
    size_t kv_bytes_per_position() const override { return 1000; }
    bool vram_free_mib(double* f, double* t) const override { *f = vfree; *t = vtot; return true; }
    void dpsser_bind(int) override {}
    bool dspark_ready() const override { return false; }
    bool msf_is_resident(int) const override { return true; }
    bool alloc_slot(int, int, ink2::KvDtype, std::string&) override { return true; }
    void free_slot(int) override {}
    void reset_slot(int) override {}
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}
    bool forward_batch(const ink2::StepBatch&, float* lg, ink2::TapCapture*, std::string&) override {
        std::memset(lg, 0, sizeof(float));
        return true;
    }
    void h1_set(bool) override {}
    bool h1_get(int, int32_t*, bool*) const override { return false; }
    bool selfcheck(std::string&) override { return true; }
};

int main(int argc, char** argv) {
    if (argc < 2) return 64;
    const std::string mode = argv[1];
    ink2::InkModelFile mf;
    mf.path = "/tmp/fake.gguf";
    mf.m.c.vocab_unpadded = 200058;
    mf.m.c.vocab_padded = 201024;
    mf.m.c.eos_token_id = 200006;
    mf.m.c.eot_token_id = 199999;

    StrictStub be;
    ServeConfig cfg;
    cfg.version = INKLING_VERSION;
    cfg.model_path = mf.path;
    cfg.bopts.max_ctx = 4096;
    cfg.bopts.parallel = 1;
    cfg.draft_mode = "off";

    if (!ink_one_hub::apply(mf, cfg.bopts)) return 2;
    if (mode == "seam_strict") {
        ink_one_seam::Start st;
        st.be = &be;
        st.mf = &mf;
        st.opts = cfg.bopts;
        st.max_ctx = cfg.bopts.max_ctx;
        st.adl = false;
        st.swap_drafter_on = ink_trace::swap();
        st.draft_on = false;
        ink_one_params::Paths pp;
        if (!ink_one_params::resolve_paths(pp)) return 2;
        st.model_facts_base = pp.model;
        st.model_open = [](const std::string&, std::string&) { return true; };
        st.model_close = []() {};
        st.model_probe = [](const std::string&, ink2::InkModelFile&, std::string&) { return true; };
        ink_one_seam::Seam seam;
        std::string why;
        if (seam.start(st, &why) != 0) return strata_one_fault(stderr, "INK_SEAM", why.c_str());
        if (strata_one_read_check(stderr) != 0) return 2;
        const std::string key = std::string("INK_SWAP_") + "MODEL";
        if (!strata_one_read_known(key.c_str())) {
            std::fprintf(stderr, "[one-fault] %s: strata_one_read_known is 0 after Seam::start\n", key.c_str());
            return 2;
        }
        return 0;
    }
    return serve_one_loop(cfg, mf, be);
}
EOT

nice -n 19 g++ $FL $INC -c "$W/drv.cpp" -o "$W/drv.o" 2> "$W/drv.err" || { head -30 "$W/drv.err"; fail "drv.cpp compile"; }
nice -n 19 g++ $FL -DSTRATA_ONE_NO_MAIN $INC -I"$S/src/one" -c "$S/src/one/one_main.cpp" -o "$W/om.o" 2> "$W/om.err" || { head -30 "$W/om.err"; fail "one_main.cpp compile"; }
nice -n 19 g++ -pthread "$W/drv.o" "$W/om.o" -o "$W/drv" 2> "$W/link.err" || { head -30 "$W/link.err"; fail "link failed"; }

cat > "$W/pc.txt" <<'EOF'
pc.gpu.vram_mib 16376
pc.gpu.reserve_boot_mib 200
pc.mem.avail_gb 57.71
pc.cpu.threads 14
owner.pin_cap_gb 8
owner.min_avail_ram_gb 6.0
gpu.alloc_gran_mib 8
EOF

ENV_BASE=(
    STRATA_ONE_PROFILE="$S/data/one/one-profile.txt"
    STRATA_ONE_PC="$W/pc.txt"
    STRATA_ONE_MODEL="$S/data/one/gen/ink.model-facts.txt"
    STRATA_ONE_PAIR="$S/data/one/pair-msi-stealth16-a1vig-ink.txt"
    STRATA_ONE_ALIAS="$S/data/one/one-alias.txt"
    INK_SWAP=1
    STRATA_ONE_STRICT=1
)

# Case 1: INK_SWAP_MODEL=1 -> no fault, STATE records always-on equivalence
env "${ENV_BASE[@]}" INK_SWAP_MODEL=1 "$W/drv" seam_strict > "$W/c1s.out" 2> "$W/c1s.err" || { cat "$W/c1s.err" >&2; fail "Case 1a seam_strict with INK_SWAP_MODEL=1 failed"; }
env "${ENV_BASE[@]}" INK_SWAP_MODEL=1 "$W/drv" serve < <(printf 'QUIT\n') > "$W/c1.out" 2> "$W/c1.err" || { cat "$W/c1.err" >&2; fail "Case 1b serve_one_loop with INK_SWAP_MODEL=1 failed"; }
python3 -I - "$W/c1.err" <<'PY' || fail "Case 1b STATE swap_model check"
import json, sys
err = open(sys.argv[1], encoding="utf-8").read().splitlines()
for l in err:
    if "[one-fault]" in l:
        print("unexpected fault:", l); sys.exit(1)
recs = [json.loads(l[l.index("STATE {") + 6:]).get("g", {}).get("swap_model") for l in err if "STATE {" in l]
recs = [r for r in recs if r is not None]
if not recs:
    print("missing swap_model STATE group"); sys.exit(1)
r = recs[-1]
if r.get("via") != "one" or r.get("always_on") != "1" or r.get("row") != "1" or r.get("equals_always_on") != "1":
    print("unexpected swap_model STATE group:", r); sys.exit(1)
PY

# Case 2: INK_SWAP_MODEL=0 -> no fault, noted as a no-op (keeps today's always-on behavior)
env "${ENV_BASE[@]}" INK_SWAP_MODEL=0 "$W/drv" serve < <(printf 'QUIT\n') > "$W/c2.out" 2> "$W/c2.err" || { cat "$W/c2.err" >&2; fail "Case 2 serve_one_loop with INK_SWAP_MODEL=0 failed"; }
grep -q 'INK_SWAP_MODEL=0 is a no-op in binary L' "$W/c2.err" || { cat "$W/c2.err" >&2; fail "Case 2 did not note INK_SWAP_MODEL=0 as no-op"; }
python3 -I - "$W/c2.err" <<'PY' || fail "Case 2 STATE swap_model check"
import json, sys
err = open(sys.argv[1], encoding="utf-8").read().splitlines()
recs = [json.loads(l[l.index("STATE {") + 6:]).get("g", {}).get("swap_model") for l in err if "STATE {" in l]
recs = [r for r in recs if r is not None]
if not recs or recs[-1].get("row") != "0" or recs[-1].get("always_on") != "1" or recs[-1].get("noop") != "1":
    print("unexpected Case 2 STATE swap_model:", recs); sys.exit(1)
PY

# Case 3: INK_SWAP_MODEL=2 -> fault naming INK_SWAP_MODEL, exit 2
env "${ENV_BASE[@]}" INK_SWAP_MODEL=2 "$W/drv" serve < <(printf 'QUIT\n') > "$W/c3.out" 2> "$W/c3.err"
rc3=$?
[ "$rc3" = 2 ] || { cat "$W/c3.err" >&2; fail "Case 3 INK_SWAP_MODEL=2 expected exit 2, got $rc3"; }
grep -q '\[one-fault\].*INK_SWAP_MODEL' "$W/c3.err" || { cat "$W/c3.err" >&2; fail "Case 3 fault did not name INK_SWAP_MODEL"; }

# Case 4: Mutation (remove note_swap_model_row from ink_one_seam.h) -> strict check MUST FAIL
mkdir -p "$W/mut"
cp "$S/src/inkling2/ink_main.cpp" "$W/mut/ink_main.cpp"
python3 -I - "$S/src/inkling2/ink_one_seam.h" "$W/mut/ink_one_seam.h" <<'PY' || fail "Case 4 mutation setup failed"
import sys
t = open(sys.argv[1], encoding="utf-8").read()
a = t.index("    // SWAPMOD-INIT (INT-17D option a):")
b = t.index("    // Steps 2 of the header text:", a)
t2 = t[:a] + t[b:].replace("if (note_swap_model_row(why) != 0) return -1;", "(void) why;")
if "INK_SWAP_MODEL" in t2:
    print("INK_SWAP_MODEL still present after mutation removal"); sys.exit(1)
open(sys.argv[2], "w", encoding="utf-8").write(t2)
PY
sed 's|"ink_main.cpp"|"'"$W"'/mut/ink_main.cpp"|' "$W/drv.cpp" > "$W/drv_mut.cpp"
nice -n 19 g++ $FL -I"$W/mut" $INC -c "$W/drv_mut.cpp" -o "$W/drv_mut.o" 2> "$W/mut.err" || { head -30 "$W/mut.err"; fail "Case 4 mut compile"; }
nice -n 19 g++ -pthread "$W/drv_mut.o" "$W/om.o" -o "$W/drv_mut" 2> "$W/mutl.err" || { head -30 "$W/mutl.err"; fail "Case 4 mut link"; }
env "${ENV_BASE[@]}" INK_SWAP_MODEL=1 "$W/drv_mut" seam_strict > "$W/c4.out" 2> "$W/c4.err"
rc4=$?
[ "$rc4" = 2 ] && grep -q 'INK_SWAP_MODEL: the set row has no reader' "$W/c4.err" || { cat "$W/c4.err" >&2; fail "Case 4 mutation was NOT caught (rc=$rc4)"; }

# Case 5: Pin check - ink_trace.h still compiles swap_model() unconditionally true (XDEL-DESK removed INK_ONE_LOOP)
python3 -I - "$S/src/inkling2/ink_trace.h" <<'PY' || fail "Case 5 ink_trace.h swap_model() pin check"
import re, sys
tr = open(sys.argv[1], encoding="utf-8").read()
if not re.search(r"(?m)^inline bool swap_model\(\) \{ return true; \}", tr):
    sys.exit(1)
PY

echo "PASS SWAPMOD-INIT"
