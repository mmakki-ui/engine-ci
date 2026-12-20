#!/bin/bash
# HSDS-FIX.sh - unit FIX-HSDS-R18K: verify DeepSeek hot-swap VRAM release hooks, stream/event teardown, ctxdraft/policy swap reset, and hs-sup canonical set validation. ASD-STE100.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(cd "$D/../../.." && pwd)
R=$(cd "$S/.." && pwd)
V=$S/src/dsv41
SUP=$R/tools/one/joblib/sup
ONE=$R/tools/one/joblib/one
JL=$R/tools/one/joblib

BASE_TMP=${TMPDIR:-$HOME/.hsds_fix_tmp}
case "$BASE_TMP" in /tmp|/tmp/*) BASE_TMP=$HOME/.hsds_fix_tmp ;; esac
mkdir -p "$BASE_TMP"
W=$(mktemp -d "$BASE_TMP/hsds_fix.XXXXXX")
trap 'rm -rf "$W"' EXIT

NFAIL=0
casepass() { echo "CASE $1 PASS"; }
casefail() { echo "CASE $1 FAIL ($2)"; NFAIL=$((NFAIL + 1)); }

# ---------------------------------------------------------------- SCRATCH_RELEASE_HOOKS
python3 -I -B - "$V" <<'PY' > "$W/c1.out" 2>&1
import re, sys
from pathlib import Path

v = Path(sys.argv[1])
bad = []

hdr_checks = [
    (v / "compat/strata/dsv41/exl3.hpp", "void release_scratch();"),
    (v / "ds4_gguf.cuh", "void release_scratch();"),
    (v / "ds4_iq.cuh", "void release_scratch();"),
    (v / "ds4_kernels.cuh", "void release_scratch();"),
]
for p, need in hdr_checks:
    txt = p.read_text(encoding="utf-8", errors="replace")
    if need not in txt:
        bad.append(f"{p.name} missing declaration: {need}")

def_checks = [
    (v / "vendor/exl3.cu", "void release_scratch()", "g_scratch.clear()", "legacy::release_scratch()"),
    (v / "vendor/exl3_legacy.cu", "void release_scratch()", "g_scratch.clear()"),
    (v / "ds4_gguf.cu", "void release_scratch()", "g_scratch.clear()"),
    (v / "ds4_iq.cu", "void release_scratch()", "g_light.clear()"),
    (v / "ds4_kernels.cu", "void release_scratch()", "split_scratch"),
]
for p, *needs in def_checks:
    txt = p.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"void\s+release_scratch\s*\(\s*\)\s*\{", txt)
    if not m:
        bad.append(f"{p.name} missing release_scratch() definition")
        continue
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
    if "cudaFree" not in body:
        bad.append(f"{p.name} release_scratch() does not free device memory")
    for n in needs[1:]:
        if n not in body:
            bad.append(f"{p.name} release_scratch() missing {n}")

exl3_txt = (v / "vendor/exl3.cu").read_text(encoding="utf-8", errors="replace")
if "t_ep" not in exl3_txt or "g_epoch" not in exl3_txt:
    bad.append("vendor/exl3.cu thread_local scratch cache lacks release epoch invalidation")

model_txt = (v / "ds4_model.cu").read_text(encoding="utf-8", errors="replace")
m = re.search(r"~Impl\s*\(\s*\)\s*\{", model_txt)
body = ""
if m:
    depth = 0
    for i in range(m.end() - 1, len(model_txt)):
        if model_txt[i] == "{":
            depth += 1
        elif model_txt[i] == "}":
            depth -= 1
            if depth == 0:
                body = model_txt[m.end():i]
                break

drop_pos = body.find("ag_graph.drop_all()")
for call in ("x3::release_scratch()", "gg::release_scratch()", "gg::iq::release_scratch()", "release_scratch()"):
    pos = body.rfind(call)
    if pos < 0:
        bad.append(f"~Impl does not call {call}")
    elif drop_pos < 0 or pos < drop_pos:
        bad.append(f"~Impl calls {call} before ag_graph.drop_all()")

if bad:
    print("\n".join(bad))
    sys.exit(1)
PY
if [ $? -eq 0 ]; then casepass SCRATCH_RELEASE_HOOKS; else casefail SCRATCH_RELEASE_HOOKS "$(head -3 "$W/c1.out" | tr '\n' ';')"; fi

# ---------------------------------------------------------------- STREAM_EVENT_TEARDOWN
python3 -I -B - "$V/ds4_model.cu" <<'PY' > "$W/c2.out" 2>&1
import re, sys

txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
m = re.search(r"~Impl\s*\(\s*\)\s*\{", txt)
body = ""
if m:
    depth = 0
    for i in range(m.end() - 1, len(txt)):
        if txt[i] == "{":
            depth += 1
        elif txt[i] == "}":
            depth -= 1
            if depth == 0:
                body = txt[m.end():i]
                break

bad = []
sync_need = ("->cs", "->us", "->pl_ds", "rc_cs", "xp_st", "B.st")
for tok in sync_need:
    if not re.search(r"cudaStreamSynchronize\s*\([^)]*" + re.escape(tok), body):
        bad.append(f"~Impl does not synchronize stream {tok}")

destroy_need = (
    "d.ev2", "d.ev_out", "s.ev_ckv", "s.ev_ik", "ev_seed",
    "->cs", "->us", "->pl_ds", "->filled", "->freed",
    "->emb_ev", "->eg_ev", "->stage_ev", "->ring_fill", "->ring_free",
    "->dma_ev", "->pl_ev0", "->pl_ev1", "->pl_lt",
    "xp_st", "rc_cs", "rc_go", "l.rc_ev", "B.st",
    "chunk_done", "rl_ev", "lp_ev", "ek_pool",
)
for tok in destroy_need:
    if not re.search(r"cuda(Stream|Event)Destroy\s*\([^;\n]*" + re.escape(tok), body) and tok not in body:
        bad.append(f"~Impl does not destroy handle {tok}")
    elif not re.search(r"cuda(Stream|Event)Destroy", body):
        bad.append("missing cudaStreamDestroy/cudaEventDestroy")

# verify each destroy token appears near a Destroy call inside ~Impl
for tok in destroy_need:
    ok = False
    for line in body.splitlines():
        if tok in line and ("Destroy" in line or "for (" in line or "for(" in line):
            pass
    pat_direct = re.search(r"(Stream|Event)Destroy\s*\([^)]*" + re.escape(tok), body)
    pat_loop = re.search(r"for\s*\([^;\n]*" + re.escape(tok) + r"[^\n]*\)\s*(?:\{[^}]*|[^\n]*)Destroy", body)
    pat_loop2 = re.search(r"for\s*\([^\n]*" + re.escape(tok) + r".{0,240}Destroy", body, re.S)
    if not (pat_direct or pat_loop or pat_loop2):
        bad.append(f"~Impl missing Destroy call for {tok}")

if bad:
    print("\n".join(bad))
    sys.exit(1)
PY
if [ $? -eq 0 ]; then casepass STREAM_EVENT_TEARDOWN; else casefail STREAM_EVENT_TEARDOWN "$(head -3 "$W/c2.out" | tr '\n' ';')"; fi

# ---------------------------------------------------------------- MAIN_SWAP_RESET
python3 -I -B - "$V/ds4_main.cpp" <<'PY' > "$W/c3a.out" 2>&1
import re, sys

src = open(sys.argv[1], encoding="utf-8", errors="replace").read()
hm = re.search(r"st\.on_swap_open\s*=\s*\[resolve_drafter\]\s*\(const std::string& next_pack, const std::vector<int>& stops\)\s*\{(.*?)\n    \};", src, re.S)
hook = hm.group(1) if hm else ""
bad = []
for need in (
    "g_ctx.eos = stops;",
    "g_no_draft = &g_ctx.eos;",
    "g_ctx.stop_tok.clear();",
    "g_ctx.stop_n = 0;",
    "g_ctx.learned = 0;",
    "g_ctx.pol.reset();",
    "g_ctx.sfx.a.reset();",
    "g_ctx.sfx.b.reset();",
    "g_ctx.shadow.abandon();",
    "g_ctx.last_cancel = false;",
    "g_ctx.last_prompt = 0;",
    "g_ctx.req = 0;",
    "ctx_stops_load(next_pack);",
    "resolve_drafter();",
):
    if need not in hook:
        bad.append("st.on_swap_open missing: " + need)

if bad:
    print("\n".join(bad))
    sys.exit(1)
PY
c3a_rc=$?

cat > "$W/main_reset_test.cpp" <<'CPP'
#include <cassert>
#include <memory>
#include <vector>
#include "strata/spec/draft_policy.hpp"

static void seed_policy(strata::spec::DraftPolicy& p) {
    static const double q_plain[4] = {0.63, 0.76, 0.87, 0.93};
    static const int len[4] = {3, 6, 12, 24};
    for (int b = 0; b < 4; ++b)
        for (int i = 0; i < 12; ++i)
            p.observe(true, 2, p.lookup_rate(len[b]) < q_plain[b] ? 1 : 0, len[b], 0.0);
}

int main() {
    auto pol = std::make_unique<strata::spec::DraftPolicy>(3);
    pol->set_robust(true);
    seed_policy(*pol);
    const double boot_rate = pol->lookup_rate(6);

    for (int i = 0; i < 32; ++i) {
        pol->set_context(6124);
        pol->observe(true, 3, 0, 6, 40.0);
    }
    const double dirty_rate = pol->lookup_rate(6);
    assert(dirty_rate < boot_rate);

    pol.reset();
    pol.reset(new strata::spec::DraftPolicy(3));
    pol->set_robust(true);
    seed_policy(*pol);
    assert(pol->lookup_rate(6) == boot_rate);
    return 0;
}
CPP
c3b_rc=1
if nice -n 19 g++ -std=c++20 -fsanitize=address,undefined -I "$V/compat" -I "$S/include" \
    "$W/main_reset_test.cpp" "$V/compat/src/spec/draft_policy.cpp" -o "$W/main_reset_test" >"$W/c3b.build" 2>&1; then
    nice -n 19 "$W/main_reset_test" >"$W/c3b.run" 2>&1 && c3b_rc=0
fi
if [ "$c3a_rc" = 0 ] && [ "$c3b_rc" = 0 ]; then
    casepass MAIN_SWAP_RESET
else
    casefail MAIN_SWAP_RESET "$(cat "$W/c3a.out" "$W/c3b.build" "$W/c3b.run" 2>/dev/null | head -3 | tr '\n' ';')"
fi

# ---------------------------------------------------------------- HSSUP_CANON_SET
c4_msg=""
if grep -q 'jl_need_set.*"" *|| *true' "$SUP/job-hs-sup.sh"; then
    c4_msg="job-hs-sup.sh still has empty canon bypass"
fi

# Prepare isolated joblib/one/sup workspace using the real v17 set file
mkdir -p "$W/bin" "$W/out"
for cmd in nvidia-smi pgrep; do
    cat > "$W/bin/$cmd" <<'SH'
#!/bin/sh
exit 0
SH
    chmod +x "$W/bin/$cmd"
done

printf 'fake-q4-bin\n' > "$W/q4.bin"
printf 'fake-ink-bin\n' > "$W/ink.bin"
printf 'fake-s1\n' > "$W/q4_1.gguf"
printf 'fake-s2\n' > "$W/q4_2.gguf"
printf 'fake-sq15\n' > "$W/sq15.strata"
Q4_BSHA=$(sha256sum "$W/q4.bin" | awk '{print $1}')
I2_BSHA=$(sha256sum "$W/ink.bin" | awk '{print $1}')
S1_SHA=$(sha256sum "$W/q4_1.gguf" | awk '{print $1}')
S2_SHA=$(sha256sum "$W/q4_2.gguf" | awk '{print $1}')
SQ_SHA=$(sha256sum "$W/sq15.strata" | awk '{print $1}')

SET_ORIG="$ONE/set-candidates/adopted-set.inkling2.v17.env"
cp "$SET_ORIG" "$W/good.env"
cp "$SET_ORIG" "$W/bad_switch.env"
sed -i '/^INK_E2=/d' "$W/bad_switch.env"
cp "$SET_ORIG" "$W/bad_sha.env"
printf '# extra comment changing sha16\n' >> "$W/bad_sha.env"

LIBPIN=$(sha256sum "$JL/JOBLIB.SHA256" | cut -c1-16)
export W Q4_BSHA I2_BSHA S1_SHA S2_SHA SQ_SHA

for kind in good bad_switch bad_sha; do
python3 -I -B - "$SUP/swap-sup.json" "$W/plan_$kind.json" "$kind" <<'PY'
import json, os, sys
p = json.load(open(sys.argv[1]))
w = os.environ["W"]
kind = sys.argv[3]
p["qwen4"]["bin"] = f"{w}/q4.bin"
p["qwen4"]["bin_sha256"] = os.environ["Q4_BSHA"]
p["qwen4"]["files"] = [
    {"name": "q4_s1", "path": f"{w}/q4_1.gguf", "sha256": os.environ["S1_SHA"]},
    {"name": "q4_s2", "path": f"{w}/q4_2.gguf", "sha256": os.environ["S2_SHA"]},
]
p["inkling2"]["bin"] = f"{w}/ink.bin"
p["inkling2"]["bin_sha256"] = os.environ["I2_BSHA"]
p["inkling2"]["files"] = [
    {"name": "sq15", "path": f"{w}/sq15.strata", "sha256": os.environ["SQ_SHA"]},
]
p["pc_state"]["env_file"] = f"{w}/{kind}.env"
p.setdefault("engine", {}).setdefault("set", {})["file"] = f"{w}/{kind}.env"
json.dump(p, open(sys.argv[2], "w"), indent=2)
PY
done

# Stub python driver run action after preflight succeeds cleanly
cp -r "$SUP" "$W/sup"
cp "$SUP/job-hs-sup.sh" "$W/sup/job-hs-sup.sh"
cat > "$W/stub_run.sh" <<'SH'
#!/usr/bin/env bash
set -u
echo "STUB_PREFLIGHT_OK"
exit 0
SH

set +e
good_out=$(PATH="$W/bin:$PATH" JL_DIR="$JL" ONE_DIR="$ONE" REPO_ROOT="$R" OUT_BASE="$W/out" \
    SKIP_BOX_GUARDS=0 DESK_RUN=0 INK_DRY=0 JL_PREFLIGHT=1 \
    bash "$SUP/job-hs-sup.sh" hs-sup-5 "$W/plan_good.json" "$LIBPIN" 2>&1)
good_rc=$?

bad_sw_out=$(PATH="$W/bin:$PATH" JL_DIR="$JL" ONE_DIR="$ONE" REPO_ROOT="$R" OUT_BASE="$W/out" \
    SKIP_BOX_GUARDS=0 DESK_RUN=0 INK_DRY=0 JL_PREFLIGHT=1 \
    bash "$SUP/job-hs-sup.sh" hs-sup-5 "$W/plan_bad_switch.json" "$LIBPIN" 2>&1)
bad_sw_rc=$?

bad_sha_out=$(PATH="$W/bin:$PATH" JL_DIR="$JL" ONE_DIR="$ONE" REPO_ROOT="$R" OUT_BASE="$W/out" \
    SKIP_BOX_GUARDS=0 DESK_RUN=0 INK_DRY=0 JL_PREFLIGHT=1 \
    bash "$SUP/job-hs-sup.sh" hs-sup-5 "$W/plan_bad_sha.json" "$LIBPIN" 2>&1)
bad_sha_rc=$?
set -e

if echo "$good_out" | grep -q "set file switches are not the canonical list"; then
    c4_msg="${c4_msg:+$c4_msg; }good v17 set refused canonical check (rc=$good_rc)"
elif [ "$good_rc" -ne 0 ]; then
    c4_msg="${c4_msg:+$c4_msg; }good v17 set failed preflight (rc=$good_rc): $(echo "$good_out" | tail -n 2 | tr '\n' ' ')"
fi
if [ "$bad_sha_rc" -ne 3 ]; then
    c4_msg="${c4_msg:+$c4_msg; }tampered sha16 not refused exit 3 (rc=$bad_sha_rc)"
fi
if [ "$bad_sw_rc" -ne 3 ]; then
    c4_msg="${c4_msg:+$c4_msg; }missing switch not refused exit 3 (rc=$bad_sw_rc)"
fi
if ! (cd "$SUP" && sha256sum -c --quiet KIT.sha256 && sha256sum -c --quiet SHA256SUMS); then
    c4_msg="${c4_msg:+$c4_msg; }KIT.sha256 or SHA256SUMS pin mismatch"
fi

if [ -z "$c4_msg" ]; then
    casepass HSSUP_CANON_SET
else
    casefail HSSUP_CANON_SET "$c4_msg"
fi

# ---------------------------------------------------------------- POST_CLOSE_RESET
c5_msg=""
python3 -I -B - "$D/../e5/D-LOOP.sh" "$W" <<'PY'
import re, sys
s = open(sys.argv[1], encoding="utf-8").read()
for name in ("fake.cpp", "stubs.cpp"):
    m = re.search(r"cat > \"\$O/" + name + r"\" <<'CPP'\n(.*?)\nCPP\n", s, re.S)
    assert m, name
    txt = m.group(1)
    if name == "fake.cpp":
        txt = txt.replace(
            'std::string Model::describe() const { return "fake model\\n"; }',
            'std::string Model::describe() const { return "ds4: CUDA0 layers [0, 39] + head: fake\\nds4: placement hash deadbeefcafebabe\\n"; }'
        )
        if "void Model::reset_devices" in txt:
            txt = txt.replace(
                "void Model::reset_devices(const std::vector<int>&) const {}",
                'void Model::reset_devices(const std::vector<int>&) const { std::fprintf(stderr, "ds4-test: reset_devices called\\n"); }'
            )
        else:
            txt = txt.replace(
                "void Model::unload() {}",
                'void Model::unload() {}\nvoid Model::reset_devices(const std::vector<int>&) const { std::fprintf(stderr, "ds4-test: reset_devices called\\n"); }'
            )
    open(sys.argv[2] + "/" + name, "w", encoding="utf-8").write(txt + "\n")
PY
cat > "$W/post_close_reset_test.cpp" <<'CPP'
#include <cassert>
#include <string>
#include <vector>

#include "ds4_family.hpp"

int main() {
    strata::ds4::Model m;
    int resets = 0;
    std::vector<std::string> order;
    ds4_family::Cfg cfg;
    cfg.model = &m;
    cfg.loaded = true;
    cfg.opts.pack = "/tmp/pA";
    cfg.opts.profile = "/tmp/pA/expert-profile.bin";
    cfg.stops = {1};
    cfg.on_post_close_reset = [&]() {
        ++resets;
        order.push_back("post_close_reset");
    };
    ds4_family::Family fam(cfg);
    strata_family* port = fam.port();
    assert(port->post_close_reset != nullptr);

    // Calling post_close_reset while still loaded must be a no-op
    port->post_close_reset(port);
    assert(resets == 0);

    // Simulate one_main.cpp close_model() order: close -> VmmPool release -> post_close_reset
    port->close(port);
    order.push_back("pool_release");
    port->post_close_reset(port);

    assert(resets == 1);
    assert(order.size() == 2 && order[0] == "pool_release" && order[1] == "post_close_reset");

    // Calling post_close_reset after reload resets cleanly again after close
    strata_one_facts ok{nullptr, 0, 0};
    strata_one_set(&ok, "m.vocab", "101");
    strata_one_set(&ok, "m.head_dim", "512");
    strata_one_set(&ok, "m.index_head_dim", "128");
    char why[128]{};
    assert(port->accepts(port, &ok, why, sizeof why) == 0);
    assert(port->open(port, nullptr, why, sizeof why) == 0);
    port->post_close_reset(port);
    assert(resets == 1);
    port->close(port);
    port->post_close_reset(port);
    assert(resets == 2);
    strata_one_facts_free(&ok);
    return 0;
}
CPP
if ! nice -n 19 g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer \
    -I "$V" -I "$S/src/one" -I "$S/src" -I "$S/include" \
    "$W/post_close_reset_test.cpp" "$W/fake.cpp" -o "$W/post_close_reset_test" >"$W/c5.build" 2>&1; then
    c5_msg="build failed: $(tail -n 4 "$W/c5.build" | tr '\n' ';')"
elif ! ASAN_OPTIONS=detect_leaks=1 nice -n 19 "$W/post_close_reset_test" >"$W/c5.run" 2>&1; then
    c5_msg="runtime check failed: $(tail -n 3 "$W/c5.run" | tr '\n' ';')"
fi
if ! python3 -I -B - "$V/ds4_model.cu" "$V/ds4_family.hpp" "$V/ds4_one_seam.hpp" "$V/ds4_main.cpp" "$S/src/one/one_main.cpp" "$V/ds4_one_prep.hpp" <<'PY' > "$W/c5b.out" 2>&1; then
import os, re, sys
model_src = open(sys.argv[1], encoding="utf-8", errors="replace").read()
fam_src = open(sys.argv[2], encoding="utf-8", errors="replace").read()
seam_src = open(sys.argv[3], encoding="utf-8", errors="replace").read()
main_src = open(sys.argv[4], encoding="utf-8", errors="replace").read()
om_src = open(sys.argv[5], encoding="utf-8", errors="replace").read()
prep_path = sys.argv[6]
bad = []
if "f_.post_close_reset = &Family::cb_post_close_reset;" not in fam_src:
    bad.append("ds4_family.hpp does not wire f_.post_close_reset")
if "c.on_post_close_reset = s.post_close_reset;" not in seam_src:
    bad.append("ds4_one_seam.hpp does not wire post_close_reset")
if "st.post_close_reset" not in main_src or "reset_devices(" not in main_src:
    bad.append("ds4_main.cpp does not wire st.post_close_reset -> m.reset_devices")
if not os.path.isfile(prep_path):
    bad.append("ds4_one_prep.hpp missing")
    prep_src = ""
else:
    prep_src = open(prep_path, encoding="utf-8", errors="replace").read()
m = re.search(r"void\s+Model::reset_devices\s*\([^)]*\)\s*const\s*\{(.*?)\n\}", model_src, re.S)
if not m:
    bad.append("ds4_model.cu missing Model::reset_devices")
else:
    rb = m.group(1)
    if "prepare_devices(" not in rb:
        bad.append("Model::reset_devices does not call shared prepare_devices()")
for need in ("cudaDeviceSynchronize()", "cudaDeviceReset()", "cudaDeviceScheduleBlockingSync", "cudaFree(nullptr)"):
    if need not in prep_src:
        bad.append("ds4_one_prep.hpp missing: " + need)
if "p2_pool" not in model_src.split("~Impl()")[1].split("template <class T>")[0]:
    bad.append("~Impl() does not destroy p2_pool events")
if "e.pools.experts.reset();" not in om_src or om_src.find("e.pools.experts.reset()") > om_src.find("fam->post_close_reset"):
    bad.append("one_main.cpp post_close_reset ordering violation")
if bad:
    print("\n".join(bad))
    sys.exit(1)
PY
    c5_msg="${c5_msg:+$c5_msg; }$(cat "$W/c5b.out" | head -3 | tr '\n' ';')"
fi
if [ -z "$c5_msg" ]; then
    casepass POST_CLOSE_RESET
else
    casefail POST_CLOSE_RESET "$c5_msg"
fi

# ---------------------------------------------------------------- BOOT_LAZY_CTX_MATCH
c6_msg=""
cat > "$W/boot_lazy_test.cpp" <<'CPP'
#include <cassert>
#include <cstdlib>
#include <string>
#include "strata/core/volta_forever.hpp"

int main() {
    unsetenv("CUDA_MODULE_LOADING");
    assert(strata::core::apply_cuda_module_loading(nullptr, stderr) == 2);
    assert(std::string(std::getenv("CUDA_MODULE_LOADING")) == "LAZY");

    unsetenv("CUDA_MODULE_LOADING");
    assert(strata::core::apply_cuda_module_loading("", stderr) == 2);
    assert(std::string(std::getenv("CUDA_MODULE_LOADING")) == "LAZY");

    unsetenv("CUDA_MODULE_LOADING");
    assert(strata::core::apply_cuda_module_loading("1", stderr) == 2);
    assert(std::string(std::getenv("CUDA_MODULE_LOADING")) == "LAZY");

    unsetenv("CUDA_MODULE_LOADING");
    const int rc0 = strata::core::apply_cuda_module_loading("0", stderr);
    const char* got0 = std::getenv("CUDA_MODULE_LOADING");
    assert(got0 != nullptr);
    assert(rc0 == (strata::core::volta_forever_active() ? 1 : 0));
    assert(std::string(got0) == (strata::core::volta_forever_active() ? "LAZY" : "EAGER"));

    setenv("CUDA_MODULE_LOADING", "EAGER", 1);
    assert(strata::core::apply_cuda_module_loading("1", stderr) == 0);
    assert(std::string(std::getenv("CUDA_MODULE_LOADING")) == "EAGER");

    assert(strata::core::apply_cuda_module_loading("2", nullptr) == -1);
    return 0;
}
CPP
if ! nice -n 19 g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined \
    -I "$S/include" "$W/boot_lazy_test.cpp" -o "$W/boot_lazy_test" >"$W/c6.build" 2>&1; then
    c6_msg="build failed: $(head -2 "$W/c6.build" | tr '\n' ';')"
elif ! ASAN_OPTIONS=detect_leaks=1 nice -n 19 "$W/boot_lazy_test" >"$W/c6.run" 2>&1; then
    c6_msg="runtime check failed: $(tail -n 3 "$W/c6.run" | tr '\n' ';')"
fi
if ! python3 -I -B - "$V/ds4_main.cpp" "$V/ds4_one_prep.hpp" <<'PY' > "$W/c6b.out" 2>&1; then
import os, re, sys
main_src = open(sys.argv[1], encoding="utf-8", errors="replace").read()
prep_path = sys.argv[2]
bad = []
if not os.path.isfile(prep_path):
    bad.append("ds4_one_prep.hpp missing")
    print("\n".join(bad))
    sys.exit(1)
prep_src = open(prep_path, encoding="utf-8", errors="replace").read()
if "apply_default_cuda_module_loading()" in main_src or "apply_default_cuda_module_loading()" in prep_src:
    bad.append("still calls apply_default_cuda_module_loading() (sets EAGER on RTX 4090)")
if "prepare_devices(" not in main_src:
    bad.append("ds4_main.cpp does not call shared prepare_devices()")
p_prep = main_src.find("prepare_devices(")
p_boot = main_src.find("ds4_one_seam::load_booting(")
if p_prep < 0 or p_boot < 0 or p_prep > p_boot:
    bad.append("ds4_main.cpp does not call prepare_devices() before load_booting()")
m_lz = re.search(r'apply_cuda_module_loading\s*\(\s*lazy_sw\s*,\s*log\s*\)', prep_src)
if not m_lz:
    bad.append("ds4_one_prep.hpp does not call apply_cuda_module_loading(lazy_sw, log)")
else:
    s0 = m_lz.start()
    p_flg = prep_src.find("cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)", s0)
    p_dev = prep_src.find("cudaSetDevice(", s0)
    p_fre = prep_src.find("cudaFree(nullptr)", s0)
    if p_flg < 0 or p_dev < 0 or p_fre < 0 or not (s0 < p_dev < p_flg < p_fre):
        bad.append("ds4_one_prep.hpp order must be apply_cuda_module_loading -> cudaSetDevice -> cudaSetDeviceFlags -> cudaFree(nullptr)")
if 'n != "CUDA_MODULE_LOADING"' not in main_src:
    bad.append("ds4_main.cpp does not keep CUDA_MODULE_LOADING out of st.made_env across hide_env()")
if bad:
    print("\n".join(bad))
    sys.exit(1)
PY
    c6_msg="${c6_msg:+$c6_msg; }$(cat "$W/c6b.out" | head -3 | tr '\n' ';')"
fi
if [ -z "$c6_msg" ]; then
    casepass BOOT_LAZY_CTX_MATCH
else
    casefail BOOT_LAZY_CTX_MATCH "$c6_msg"
fi

# ---------------------------------------------------------------- PROFILE_READONLY_CLOSE
c8_msg=""
if ! python3 -I -B - "$ONE/swap-ds.json" "$V/ds4_model.cu" <<'PY' > "$W/c8b.out" 2>&1; then
import json, sys
plan = json.load(open(sys.argv[1], encoding="utf-8"))
args = plan.get("engine", {}).get("args", [])
bad = []
if "--profile-readonly" not in args:
    bad.append("tools/one/joblib/one/swap-ds.json missing --profile-readonly in engine.args")
elif "--expert-profile" in args:
    idx = args.index("--expert-profile")
    if "--profile-readonly" not in args[idx:]:
        bad.append("tools/one/joblib/one/swap-ds.json places --profile-readonly before --expert-profile")
msrc = open(sys.argv[2], encoding="utf-8", errors="replace").read()
if "if (o.profile.empty() || o.profile_readonly) return;" not in msrc:
    bad.append("ds4_model.cu save_profile() missing o.profile_readonly guard")
if bad:
    print("\n".join(bad))
    sys.exit(1)
PY
    c8_msg="$(cat "$W/c8b.out" | head -3 | tr '\n' ';')"
fi
cat > "$W/prof_fake.cpp" <<'CPP'
#include <cstdio>
#include <string>
#include <vector>
#include "ds4_model.hpp"
CPP
python3 -I -B - "$W/fake.cpp" "$W/prof_fake.cpp" <<'PY'
import sys
txt = open(sys.argv[1], encoding="utf-8").read()
txt = txt.replace(
    "struct Model::Impl {\n",
    "struct Model::Impl {\n    Options opts;\n    int writes = 0;\n"
)
txt = txt.replace(
    "p_->seqs = o.seqs;",
    "p_->opts = o;\n    p_->seqs = o.seqs;"
)
txt = txt.replace(
    "void Model::save_profile() const {}",
    'void Model::save_profile() const {\n'
    '    if (p_->opts.profile.empty() || p_->opts.profile_readonly) return;\n'
    '    FILE* f = std::fopen(p_->opts.profile.c_str(), "wb");\n'
    '    if (f) { const char buf[] = "MODIFIED"; std::fwrite(buf, 1, sizeof(buf) - 1, f); std::fclose(f); }\n'
    '}'
)
open(sys.argv[2], "w", encoding="utf-8").write(txt)
PY
cat > "$W/profile_readonly_test.cpp" <<'CPP'
#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>
#include "ds4_family.hpp"

static std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string prof = std::string(argv[1]) + "/neutral.profile";
    const std::string orig = "NEUTRAL-ORIGINAL-BYTES-0123456789";
    {
        std::ofstream f(prof, std::ios::binary);
        f.write(orig.data(), (std::streamsize) orig.size());
    }
    strata_one_facts ok{nullptr, 0, 0};
    strata_one_set(&ok, "m.vocab", "101");
    strata_one_set(&ok, "m.head_dim", "512");
    strata_one_set(&ok, "m.index_head_dim", "128");
    char why[128]{};

    strata::ds4::Model m;
    strata::ds4::Options o;
    o.pack = "/tmp/pA";
    o.profile = prof;
    o.profile_readonly = true;
    std::string err;
    assert(m.load(o, err));

    ds4_family::Cfg cfg_ro;
    cfg_ro.model = &m;
    cfg_ro.loaded = true;
    cfg_ro.opts = o;
    cfg_ro.stops = {1};
    ds4_family::Family fam_ro(cfg_ro);
    assert(fam_ro.port()->accepts(fam_ro.port(), &ok, why, sizeof why) == 0);
    assert(fam_ro.port()->open(fam_ro.port(), nullptr, why, sizeof why) == 0);
    fam_ro.port()->close(fam_ro.port());
    assert(slurp(prof) == orig);

    o.profile_readonly = false;
    assert(m.load(o, err));
    ds4_family::Cfg cfg_rw;
    cfg_rw.model = &m;
    cfg_rw.loaded = true;
    cfg_rw.opts = o;
    cfg_rw.stops = {1};
    ds4_family::Family fam_rw(cfg_rw);
    assert(fam_rw.port()->accepts(fam_rw.port(), &ok, why, sizeof why) == 0);
    assert(fam_rw.port()->open(fam_rw.port(), nullptr, why, sizeof why) == 0);
    fam_rw.port()->close(fam_rw.port());
    assert(slurp(prof) == "MODIFIED");
    strata_one_facts_free(&ok);
    return 0;
}
CPP
if ! nice -n 19 g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer \
    -I "$V" -I "$S/src/one" -I "$S/src" -I "$S/include" \
    "$W/profile_readonly_test.cpp" "$W/prof_fake.cpp" -o "$W/profile_readonly_test" >"$W/c8.build" 2>&1; then
    c8_msg="${c8_msg:+$c8_msg; }build failed: $(tail -n 4 "$W/c8.build" | tr '\n' ';')"
elif ! ASAN_OPTIONS=detect_leaks=1 nice -n 19 "$W/profile_readonly_test" "$W" >"$W/c8.run" 2>&1; then
    c8_msg="${c8_msg:+$c8_msg; }runtime check failed: $(tail -n 3 "$W/c8.run" | tr '\n' ';')"
fi
if [ -z "$c8_msg" ]; then
    casepass PROFILE_READONLY_CLOSE
else
    casefail PROFILE_READONLY_CLOSE "$c8_msg"
fi

# ---------------------------------------------------------------- RELOAD_PLACE_HASH_LOG
c7_msg=""
CUDA_INC=${CUDA_INC:-/usr/local/cuda-13.0/include}
if [ -f "$CUDA_INC/cuda_runtime_api.h" ]; then
    DINC="-I$V/compat -I$V -I$S/include -I$S/third_party/ggml -I$S/src/prefill -I$S/third_party/strata-ggml/ggml/include -I$S/src -isystem $CUDA_INC"
    DDEF='-DSTRATA_DSV41_TQ_CPU=1 -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_PREFILL_FUSED=1 -DSTRATA_PREFILL_MMQ=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERIFY_MAX_T=8 -DDS4_BUILD_ID="host" -DSTRATA_VERSION="0.1.66"'
    CXX20="nice -n 19 g++ -std=c++20 -O0 -pthread"
    mkdir -p "$W/packB"
    truncate -s 128 "$W/packB/m.bin"
    printf 'vocab_size 101\nhead_dim 512\nindex_head_dim 128\nhidden_size 64\neos_token_id 1\nmodel_dir %s\n' "$W/packB" > "$W/packB/ds4.txt"
    printf 'file 0 m.bin\nt blk.0.attn_q.weight F16 0 0 128 8x8\n' > "$W/packB/tensors.txt"
    printf 'mem.total_gb 64\nmem.avail_gb 60\nowner.min_avail_ram_gb 8\nowner.pin_cap_gb 8\ngpu.vram_mib 16000\ngpu.alloc_gran_mib 8\n' > "$W/pc_r.txt"
    if ! $CXX20 $DINC $DDEF -c "$V/ds4_main.cpp" -o "$W/r_main.o" 2>"$W/c7.err" \
       || ! $CXX20 $DINC $DDEF -c "$S/src/one/one_main.cpp" -o "$W/r_om.o" 2>>"$W/c7.err" \
       || ! $CXX20 $DINC $DDEF -c "$W/fake.cpp" -o "$W/r_fake.o" 2>>"$W/c7.err" \
       || ! $CXX20 $DINC $DDEF -c "$W/stubs.cpp" -o "$W/r_stubs.o" 2>>"$W/c7.err" \
       || ! $CXX20 $DINC $DDEF -c "$S/src/spec/suffix_drafter.cpp" -o "$W/r_suf.o" 2>>"$W/c7.err" \
       || ! $CXX20 $DINC $DDEF -c "$V/compat/src/spec/draft_policy.cpp" -o "$W/r_pol.o" 2>>"$W/c7.err" \
       || ! $CXX20 $DINC $DDEF -c "$S/src/platform/io_priority.cpp" -o "$W/r_io.o" 2>>"$W/c7.err" \
       || ! $CXX20 $DINC $DDEF -c "$V/ds4_packinfo.cpp" -o "$W/r_pi.o" 2>>"$W/c7.err" \
       || ! $CXX20 "$W/r_main.o" "$W/r_om.o" "$W/r_fake.o" "$W/r_stubs.o" "$W/r_suf.o" "$W/r_pol.o" "$W/r_io.o" "$W/r_pi.o" -o "$W/r_one" 2>>"$W/c7.err"; then
        c7_msg="e2e swap harness build failed: $(grep -m2 'error:' "$W/c7.err" | tr '\n' ';')"
    else
        DATA="$S/data/one"
        set +e
        python3 -I -B - "$W/r_one" "$W/packB" "$DATA" "$W/pc_r.txt" "$W/c7.out" "$W/c7.runerr" <<'PY'
import os, subprocess, sys
exe, packb, data, pcr, out_p, err_p = sys.argv[1:7]
env = {
    "PATH": os.environ.get("PATH", ""),
    "DS4_PLACE_HASH": "1",
    "STRATA_ONE_PROFILE": f"{data}/one-profile.txt",
    "STRATA_ONE_PC": pcr,
    "STRATA_ONE_PAIR": f"{data}/pair-msi-stealth16-a1vig-ds.txt",
    "STRATA_ONE_MODEL": f"{data}/gen/ds.model-facts.txt",
}
with open(err_p, "w", encoding="utf-8") as ef, open(out_p, "w", encoding="utf-8") as of:
    p = subprocess.Popen(
        ["nice", "-n", "19", exe, "--pack", packb, "--serve"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=ef, env=env, text=True, bufsize=1,
    )
    def send_until(cmd, stop_prefixes):
        p.stdin.write(cmd + "\n")
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                return None
            of.write(line)
            of.flush()
            if any(line.startswith(pref) for pref in stop_prefixes):
                return line
    send_until("GEN 4 20,21,22", ("DONE ", "ERR "))
    send_until(f"SWAP_MODEL {packb}", ("SWAPOK ", "SWAPERR "))
    send_until("GEN 4 20,21,22", ("DONE ", "ERR "))
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.stdin.close()
    rc = p.wait(timeout=15)
    sys.exit(rc)
PY
        c7_rc=$?
        set -e
        if [ "$c7_rc" != 0 ] || ! grep -q "SWAPOK " "$W/c7.out"; then
            c7_msg="swap did not succeed (rc=$c7_rc): $(tail -n 3 "$W/c7.out" "$W/c7.runerr" | tr '\n' ';')"
        else
            n_hash=$(grep -c "ds4: placement hash deadbeefcafebabe" "$W/c7.runerr" || true)
            if [ "$n_hash" -lt 2 ]; then
                c7_msg="placement hash logged $n_hash time(s), expected >=2 (boot and reload)"
            fi
            if ! grep -q "ds4-test: reset_devices called" "$W/c7.runerr"; then
                c7_msg="${c7_msg:+$c7_msg; }reset_devices was not invoked during SWAP_MODEL"
            fi
        fi
    fi
else
    c7_msg="missing CUDA_INC=$CUDA_INC"
fi
if [ -z "$c7_msg" ]; then
    casepass RELOAD_PLACE_HASH_LOG
else
    casefail RELOAD_PLACE_HASH_LOG "$c7_msg"
fi

# ---------------------------------------------------------------- SHARED_PREP_BOOT_RELOAD
c9_msg=""
if [ ! -f "$V/ds4_one_prep.hpp" ]; then
    c9_msg="missing $V/ds4_one_prep.hpp"
else
    mkdir -p "$W/stub_inc"
    cat > "$W/stub_inc/cuda_runtime_api.h" <<'H'
#pragma once
#include <string>
#include <vector>
using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
constexpr unsigned int cudaDeviceScheduleBlockingSync = 4;
struct FakeCudaLog {
    std::vector<std::string> ops;
};
inline FakeCudaLog& fake_cuda_log() {
    static FakeCudaLog g;
    return g;
}
inline cudaError_t cudaSetDevice(int dev) {
    fake_cuda_log().ops.push_back("set_dev:" + std::to_string(dev));
    return cudaSuccess;
}
inline cudaError_t cudaDeviceSynchronize() {
    fake_cuda_log().ops.push_back("sync");
    return cudaSuccess;
}
inline cudaError_t cudaDeviceReset() {
    fake_cuda_log().ops.push_back("reset");
    return cudaSuccess;
}
inline cudaError_t cudaSetDeviceFlags(unsigned int flags) {
    fake_cuda_log().ops.push_back("flags:" + std::to_string(flags));
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) {
    fake_cuda_log().ops.push_back(std::string("free:") + (p == nullptr ? "null" : "ptr"));
    return cudaSuccess;
}
inline const char* cudaGetErrorString(cudaError_t) { return "ok"; }
inline cudaError_t cudaGetDeviceCount(int* n) {
    if (n) *n = 1;
    return cudaSuccess;
}
H
    cat > "$W/shared_prep_test.cpp" <<'CPP'
#include <cassert>
#include <cstdlib>
#include <string>
#include <vector>
#include "cuda_runtime_api.h"
#include "ds4_one_prep.hpp"

int main() {
    // Boot path: apply LAZY, select unique GPUs, set blocking sync flags, cudaFree(nullptr), ZERO resets.
    unsetenv("CUDA_MODULE_LOADING");
    unsetenv("DS4_SYNC_BLOCKING");
    fake_cuda_log().ops.clear();
    const std::vector<int> gpus = {1, 1, 0};
    assert(strata::ds4::prepare_devices(gpus, true, nullptr, &strata::ds4::cuda_device_count, true, "1", true, stderr));
    assert(std::string(std::getenv("CUDA_MODULE_LOADING")) == "LAZY");
    const std::vector<std::string> expect_boot = {
        "set_dev:1", "flags:4", "free:null",
        "set_dev:0", "flags:4", "free:null",
        "set_dev:1"
    };
    assert(fake_cuda_log().ops == expect_boot);

    // Bad STRATA_ONE_CUDA_LAZY must return false (exit 2 at caller).
    assert(!strata::ds4::prepare_devices(gpus, true, nullptr, nullptr, true, "2", true, stderr));

    // Non-serve boot path (init_ctx=false): no cudaFree(nullptr).
    fake_cuda_log().ops.clear();
    assert(strata::ds4::prepare_devices({}, false, nullptr, nullptr, true, "1", false, stderr));
    const std::vector<std::string> expect_nonserve = {"set_dev:0", "flags:4", "set_dev:0"};
    assert(fake_cuda_log().ops == expect_nonserve);

    // Reload path: sync + reset per unique GPU, then set blocking sync + cudaFree(nullptr) per unique GPU, re-select primary.
    fake_cuda_log().ops.clear();
    assert(strata::ds4::prepare_devices(gpus, true, &strata::ds4::reset_cuda_device, &strata::ds4::cuda_device_count, false, nullptr, false, stderr));
    const std::vector<std::string> expect_reload = {
        "set_dev:1", "sync", "reset",
        "set_dev:0", "sync", "reset",
        "set_dev:1", "flags:4", "free:null",
        "set_dev:0", "flags:4", "free:null",
        "set_dev:1"
    };
    assert(fake_cuda_log().ops == expect_reload);
    return 0;
}
CPP
    if ! nice -n 19 g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
        -I "$W/stub_inc" -I "$V" -I "$S/include" "$W/shared_prep_test.cpp" -o "$W/shared_prep_test" >"$W/c9.build" 2>&1; then
        c9_msg="build failed: $(tail -n 4 "$W/c9.build" | tr '\n' ';')"
    elif ! ASAN_OPTIONS=detect_leaks=1 nice -n 19 "$W/shared_prep_test" >"$W/c9.run" 2>&1; then
        c9_msg="runtime failed: $(tail -n 3 "$W/c9.run" | tr '\n' ';')"
    fi
    if ! python3 -I -B - "$V/ds4_main.cpp" "$V/ds4_model.cu" <<'PY' > "$W/c9b.out" 2>&1; then
import re, sys
main_src = open(sys.argv[1], encoding="utf-8", errors="replace").read()
model_src = open(sys.argv[2], encoding="utf-8", errors="replace").read()
bad = []
if main_src.count("prepare_devices(") != 1:
    bad.append("ds4_main.cpp must call prepare_devices() exactly once")
if "cudaSetDeviceFlags(" in main_src:
    bad.append("ds4_main.cpp still calls cudaSetDeviceFlags() inline instead of shared prepare_devices()")
m = re.search(r"void\s+Model::reset_devices\s*\([^)]*\)\s*const\s*\{(.*?)\n\}", model_src, re.S)
if not m or "prepare_devices(" not in m.group(1):
    bad.append("Model::reset_devices does not call shared prepare_devices()")
elif "cudaDeviceReset(" in m.group(1):
    bad.append("Model::reset_devices still duplicates cudaDeviceReset() inline")
if bad:
    print("\n".join(bad))
    sys.exit(1)
PY
        c9_msg="${c9_msg:+$c9_msg; }$(cat "$W/c9b.out" | head -3 | tr '\n' ';')"
    fi
fi
if [ -z "$c9_msg" ]; then
    casepass SHARED_PREP_BOOT_RELOAD
else
    casefail SHARED_PREP_BOOT_RELOAD "$c9_msg"
fi

# ---------------------------------------------------------------- LOAD_STATE3_PROOF
c10_msg=""
cat > "$W/load_state3_test.cpp" <<'CPP'
#include <cassert>
#include <cstdio>
#include <string>
#include "one/core/one_state.hpp"

static std::string capture_emit(const char* tmp_path) {
    FILE* f = std::fopen(tmp_path, "w+");
    assert(f != nullptr);
    strata_one_state_emit(f);
    std::fflush(f);
    std::rewind(f);
    std::string out;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), f)) out += buf;
    std::fclose(f);
    return out;
}

int main(int argc, char** argv) {
    assert(argc >= 2);
    strata_one_state_reset();
    for (int i = 0; i < 85; ++i) {
        char k[32];
        std::snprintf(k, sizeof(k), "k%d", i);
        strata_one_state_num("other", k, (double) i);
    }
    // Simulate boot + 2 reloads calling the exact 6 ds4_load keys.
    for (int round = 0; round < 3; ++round) {
        strata_one_state_group_via("ds4_load");
        strata_one_state_num("ds4_load", "free_prep_mib", 15685);
        strata_one_state_num("ds4_load", "free_room_mib", 9225);
        strata_one_state_num("ds4_load", "free_load_mib", 568);
        strata_one_state_num("ds4_load", "room_mib", 8625);
        strata_one_state_num("ds4_load", "vram_experts", 1049);
        strata_one_state_str("ds4_load", "placement_hash", "db6571fad886e094");
        assert(strata_one_st()->dropped == 0);
        const std::string line = capture_emit(argv[1]);
        assert(line.find("\"ds4_load\":{\"via\":\"one\",\"free_prep_mib\":\"15685\"") != std::string::npos);
        assert(line.find("\"free_room_mib\":\"9225\"") != std::string::npos);
        assert(line.find("\"free_load_mib\":\"568\"") != std::string::npos);
        assert(line.find("\"room_mib\":\"8625\"") != std::string::npos);
        assert(line.find("\"vram_experts\":\"1049\"") != std::string::npos);
        assert(line.find("\"placement_hash\":\"db6571fad886e094\"") != std::string::npos);
    }
    return 0;
}
CPP
if ! nice -n 19 g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
    -I "$S/src" "$W/load_state3_test.cpp" -o "$W/load_state3_test" >"$W/c10.build" 2>&1; then
    c10_msg="build failed: $(tail -n 4 "$W/c10.build" | tr '\n' ';')"
elif ! ASAN_OPTIONS=detect_leaks=1 nice -n 19 "$W/load_state3_test" "$W/c10_state.json" >"$W/c10.run" 2>&1; then
    c10_msg="runtime failed: $(tail -n 3 "$W/c10.run" | tr '\n' ';')"
fi
if ! python3 -I -B - "$V/ds4_model.cu" <<'PY' > "$W/c10b.out" 2>&1; then
import re, sys
src = open(sys.argv[1], encoding="utf-8", errors="replace").read()
bad = []
if "uint64_t place_hash_u64() const" not in src:
    bad.append("ds4_model.cu missing shared place_hash_u64() helper")
if src.count("place_hash_u64()") < 3:
    bad.append("place_hash_u64() must be declared once and called in both describe() and Model::load()")
for f in ("load_free_prep_mib", "load_free_room_mib", "load_free_load_mib", "load_room_mib"):
    if f not in src:
        bad.append(f"ds4_model.cu missing field {f}")
m = re.search(r"bool\s+load\s*\([^)]*\)\s*\{(.*?)\n\s*reset\(\);\s*(.*?)\n\s*start_warm\(\);", src, re.S)
if not m:
    bad.append("ds4_model.cu load() missing reset() ... start_warm() section")
else:
    post = m.group(2)
    for k in ("ds4_load", "free_prep_mib", "free_room_mib", "free_load_mib", "room_mib", "vram_experts", "placement_hash"):
        if f'"{k}"' not in post:
            bad.append(f"ds4_model.cu does not emit STATE key {k} before start_warm()")
m_pe = re.search(r"bool\s+place_experts\s*\([^)]*\)\s*\{(.*?)\n    \}", src, re.S)
if not m_pe or "load_free_room_mib" not in m_pe.group(1) or "load_room_mib" not in m_pe.group(1):
    bad.append("place_experts() does not record load_free_room_mib and load_room_mib")
if bad:
    print("\n".join(bad))
    sys.exit(1)
PY
    c10_msg="${c10_msg:+$c10_msg; }$(cat "$W/c10b.out" | head -3 | tr '\n' ';')"
fi
if [ -z "$c10_msg" ]; then
    casepass LOAD_STATE3_PROOF
else
    casefail LOAD_STATE3_PROOF "$c10_msg"
fi

# ---------------------------------------------------------------- BUDGET_PIN_RELOAD
c11_msg=""
if [ ! -f "$V/ds4_one_budget.hpp" ]; then
    c11_msg="missing $V/ds4_one_budget.hpp"
else
    mkdir -p "$W/packA_real"
    ln -sfn "$W/packA_real" "$W/packA_link"
    mkdir -p "$W/packB_real"
    cat > "$W/budget_pin_test.cpp" <<'CPP'
#include <cassert>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>
#include "ds4_one_budget.hpp"

static std::string slurp_and_clear(FILE* f, const char* path) {
    std::fflush(f);
    std::fclose(f);
    FILE* r = std::fopen(path, "r");
    assert(r != nullptr);
    std::string out;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), r)) out += buf;
    std::fclose(r);
    return out;
}

int main(int argc, char** argv) {
    assert(argc == 4);
    const std::string packA_real = argv[1];
    const std::string packA_link = argv[2];
    const std::string packB_real = argv[3];
    const std::string log_path = packA_real + "/budget.log";
    constexpr double kMiB = 1048576.0;

    ds4_one_budget::global_store().clear();

    // First load: untouched (boot stays 8625 MiB).
    FILE* lf = std::fopen(log_path.c_str(), "w");
    assert(lf != nullptr);
    const auto k0 = ds4_one_budget::make_key(packA_real, 0x1111222233334444ULL, 0, 1.0, 600);
    assert(ds4_one_budget::resolve(k0, 8625.0 * kMiB, lf) == 8625.0 * kMiB);
    assert(slurp_and_clear(lf, log_path.c_str()).empty());

    // (a) Second load with MORE room or EQUAL room returns stored first-load budget with no warning.
    lf = std::fopen(log_path.c_str(), "w");
    assert(ds4_one_budget::resolve(k0, 8627.0 * kMiB, lf) == 8625.0 * kMiB);
    assert(ds4_one_budget::resolve(k0, 8625.0 * kMiB, lf) == 8625.0 * kMiB);
    // Symlink path to the same pack resolves to the same canonical pack_id.
    const auto k0_link = ds4_one_budget::make_key(packA_link, 0x1111222233334444ULL, 0, 1.0, 600);
    assert(ds4_one_budget::resolve(k0_link, 8627.0 * kMiB, lf) == 8625.0 * kMiB);
    assert(slurp_and_clear(lf, log_path.c_str()).empty());

    // (b) Second load with LESS room returns current lower budget AND emits log line with both values.
    lf = std::fopen(log_path.c_str(), "w");
    assert(ds4_one_budget::resolve(k0, 8500.0 * kMiB, lf) == 8500.0 * kMiB);
    const std::string warn = slurp_and_clear(lf, log_path.c_str());
    assert(warn.find("8500.00") != std::string::npos);
    assert(warn.find("8625.00") != std::string::npos);

    // Reload after a transient drop still compares against first load (8625), not the lower transient (8500).
    lf = std::fopen(log_path.c_str(), "w");
    assert(ds4_one_budget::resolve(k0, 8627.0 * kMiB, lf) == 8625.0 * kMiB);
    assert(slurp_and_clear(lf, log_path.c_str()).empty());

    // (c) Any differing key dimension does NOT reuse the stored budget.
    lf = std::fopen(log_path.c_str(), "w");
    assert(ds4_one_budget::resolve(ds4_one_budget::make_key(packB_real, 0x1111222233334444ULL, 0, 1.0, 600), 8700.0 * kMiB, lf) == 8700.0 * kMiB);
    assert(ds4_one_budget::resolve(ds4_one_budget::make_key(packA_real, 0x9999999999999999ULL, 0, 1.0, 600), 8701.0 * kMiB, lf) == 8701.0 * kMiB);
    assert(ds4_one_budget::resolve(ds4_one_budget::make_key(packA_real, 0x1111222233334444ULL, 1, 1.0, 600), 8702.0 * kMiB, lf) == 8702.0 * kMiB);
    assert(ds4_one_budget::resolve(ds4_one_budget::make_key(packA_real, 0x1111222233334444ULL, 0, 0.9, 600), 8703.0 * kMiB, lf) == 8703.0 * kMiB);
    assert(ds4_one_budget::resolve(ds4_one_budget::make_key(packA_real, 0x1111222233334444ULL, 0, 1.0, 640), 8704.0 * kMiB, lf) == 8704.0 * kMiB);
    assert(slurp_and_clear(lf, log_path.c_str()).empty());

    // Concurrent calls remain ASan/thread-safe.
    std::vector<std::thread> th;
    for (int t = 0; t < 4; ++t) {
        th.emplace_back([&, t] {
            const auto kt = ds4_one_budget::make_key(packA_real, 0x1111222233334444ULL, 0, 1.0, 600 + (t % 2));
            const double got = ds4_one_budget::resolve(kt, 8800.0 * kMiB, nullptr);
            assert(got == 8625.0 * kMiB || got == 8800.0 * kMiB);
        });
    }
    for (auto& x : th) x.join();
    ds4_one_budget::global_store().clear();
    return 0;
}
CPP
    if ! nice -n 19 g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -pthread -fsanitize=address,undefined \
        -I "$V" "$W/budget_pin_test.cpp" -o "$W/budget_pin_test" >"$W/c11.build" 2>&1; then
        c11_msg="build failed: $(tail -n 4 "$W/c11.build" | tr '\n' ';')"
    elif ! ASAN_OPTIONS=detect_leaks=1 nice -n 19 "$W/budget_pin_test" "$W/packA_real" "$W/packA_link" "$W/packB_real" >"$W/c11.run" 2>&1; then
        c11_msg="runtime failed: $(tail -n 3 "$W/c11.run" | tr '\n' ';')"
    fi
fi
if [ -z "$c11_msg" ]; then
    casepass BUDGET_PIN_RELOAD
else
    casefail BUDGET_PIN_RELOAD "$c11_msg"
fi

# ---------------------------------------------------------------- LOAD_ALLOC_STAGE5
c12_msg=""
cat > "$W/load_alloc_stage5_test.cpp" <<'CPP'
#include <cassert>
#include <cstdio>
#include <string>
#include "one/core/one_state.hpp"

int main(int argc, char** argv) {
    assert(argc == 2);
    strata_one_state_reset();
    for (int i = 0; i < 88; ++i) {
        char k[32];
        std::snprintf(k, sizeof(k), "k%d", i);
        strata_one_state_num("other", k, (long long) i);
    }
    strata_one_state_group_via("ds4_load");
    strata_one_state_num("ds4_load", "free_prep_mib", 15685);
    strata_one_state_num("ds4_load", "free_s1_prep_mib", 15590);
    strata_one_state_num("ds4_load", "free_s2_dalloc_mib", 12100);
    strata_one_state_num("ds4_load", "free_s3_dense_mib", 10400);
    strata_one_state_num("ds4_load", "free_s4_seqs_mib", 10100);
    strata_one_state_num("ds4_load", "free_s5_chunks_mib", 9225);
    strata_one_state_num("ds4_load", "own_alloc_b", 6773790720LL);
    strata_one_state_num("ds4_load", "free_room_mib", 9225);
    strata_one_state_num("ds4_load", "free_load_mib", 568);
    strata_one_state_num("ds4_load", "room_mib", 8625);
    strata_one_state_num("ds4_load", "vram_experts", 1049);
    strata_one_state_str("ds4_load", "placement_hash", "db6571fad886e094");
    assert(strata_one_st()->dropped == 0);

    FILE* f = std::fopen(argv[1], "w+");
    assert(f != nullptr);
    strata_one_state_emit(f);
    std::fflush(f);
    std::rewind(f);
    std::string out;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), f)) out += buf;
    std::fclose(f);
    for (const char* key : {"own_alloc_b", "free_s1_prep_mib", "free_s2_dalloc_mib", "free_s3_dense_mib", "free_s4_seqs_mib", "free_s5_chunks_mib"}) {
        assert(out.find(std::string("\"") + key + "\":") != std::string::npos);
    }
    return 0;
}
CPP
if ! nice -n 19 g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
    -I "$S/src" "$W/load_alloc_stage5_test.cpp" -o "$W/load_alloc_stage5_test" >"$W/c12.build" 2>&1; then
    c12_msg="build failed: $(tail -n 4 "$W/c12.build" | tr '\n' ';')"
elif ! ASAN_OPTIONS=detect_leaks=1 nice -n 19 "$W/load_alloc_stage5_test" "$W/c12_state.json" >"$W/c12.run" 2>&1; then
    c12_msg="runtime failed: $(tail -n 3 "$W/c12.run" | tr '\n' ';')"
fi
if ! python3 -I -B - "$V/ds4_model.cu" <<'PY' > "$W/c12b.out" 2>&1; then
import re, sys
src = open(sys.argv[1], encoding="utf-8", errors="replace").read()
bad = []
stages = [
    "load_free_prep_mib",
    "load_free_s1_prep_mib",
    "load_free_s2_dalloc_mib",
    "load_free_s3_dense_mib",
    "load_free_s4_seqs_mib",
    "load_free_s5_chunks_mib",
    "load_own_alloc_b",
]
pos = []
for f in stages:
    m = re.search(rf"\b{f}\s*=", src)
    if not m:
        bad.append(f"ds4_model.cu missing field {f}")
    else:
        # locate assignment inside load() / place_experts() after initializations
        all_m = list(re.finditer(rf"\b{f}\s*=\s*(?!0\b|-1\b)", src))
        if not all_m:
            bad.append(f"ds4_model.cu missing runtime capture assignment to {f}")
        else:
            pos.append((f, all_m[0].start()))
if len(pos) == len(stages):
    for a, b in zip(pos, pos[1:]):
        if a[1] >= b[1]:
            bad.append(f"stage capture order wrong: {a[0]} ({a[1]}) not before {b[0]} ({b[1]})")
m_pe = re.search(r"bool\s+place_experts\s*\([^)]*\)\s*\{(.*?)\n    \}", src, re.S)
if not m_pe:
    bad.append("ds4_model.cu missing place_experts()")
else:
    pe = m_pe.group(1)
    if "ds4_one_budget::resolve(" not in pe or "ds4_one_budget::make_key(" not in pe:
        bad.append("place_experts() does not call ds4_one_budget::resolve(ds4_one_budget::make_key(...))")
    else:
        p_res = pe.find("ds4_one_budget::resolve(")
        p_room = pe.find("load_room_mib =")
        p_fnv = pe.find("strata_op_global()->fnv")
        if p_fnv < 0:
            bad.append("place_experts() missing strata_op_global()->fnv in make_key")
        if p_room < 0 or p_res > p_room:
            bad.append("place_experts() must resolve budget before recording load_room_mib")
    if "d.weights + d.caches + d.scratch" not in pe:
        bad.append("place_experts() does not compute own_alloc_b as d.weights + d.caches + d.scratch")
m_ld = re.search(r"bool\s+load\s*\([^)]*\)\s*\{(.*?)\n\s*reset\(\);\s*(.*?)\n\s*start_warm\(\);", src, re.S)
if not m_ld:
    bad.append("ds4_model.cu load() missing reset() ... start_warm() section")
else:
    post = m_ld.group(2)
    for k in ("own_alloc_b", "free_s1_prep_mib", "free_s2_dalloc_mib", "free_s3_dense_mib", "free_s4_seqs_mib", "free_s5_chunks_mib"):
        if f'"{k}"' not in post:
            bad.append(f"ds4_model.cu does not emit STATE key {k} before start_warm()")
if bad:
    print("\n".join(bad))
    sys.exit(1)
PY
    c12_msg="${c12_msg:+$c12_msg; }$(cat "$W/c12b.out" | head -3 | tr '\n' ';')"
fi
if [ -z "$c12_msg" ]; then
    casepass LOAD_ALLOC_STAGE5
else
    casefail LOAD_ALLOC_STAGE5 "$c12_msg"
fi

if [ "$NFAIL" -eq 0 ]; then
    echo "PASS HSDS-FIX"
    exit 0
fi
echo "FAIL HSDS-FIX: $NFAIL case(s) failed"
exit 1
