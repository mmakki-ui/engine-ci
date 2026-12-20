#!/usr/bin/env bash
# Desk test for HS-KIT-SUP (Job 5: Qwen4 -> Inkling2 -> Qwen4 via server.py).
# Uses serve.test_hotswap.FAKE verbatim (no new fake HTTP server).
# ASD-STE100 clean; runs strictly on desk.
set -euo pipefail

SUP_DIR="$(cd "$(dirname "$0")" && pwd)"
JL_DIR="$(cd "$SUP_DIR/.." && pwd)"
REPO_ROOT="$(cd "$JL_DIR/../../.." && pwd)"
ONE_DIR="$JL_DIR/one"
PY_EXTRA="/redacted/hssup-pylib"

export PYTHONPATH="$REPO_ROOT/terminal${PY_EXTRA:+:$PY_EXTRA}"

PASS_COUNT=0
FAIL_COUNT=0

ok() {
    PASS_COUNT=$((PASS_COUNT + 1))
    printf 'PASS [%02d]: %s\n' "$PASS_COUNT" "$1"
}

fail() {
    FAIL_COUNT=$((FAIL_COUNT + 1))
    printf 'FAIL [%02d]: %s\n' "$FAIL_COUNT" "$1" >&2
}

check_rc() {
    local desc="$1" expect_rc="$2"
    shift 2
    set +e
    local out
    out=$("$@" 2>&1)
    local rc=$?
    set -e
    if [ "$rc" -eq "$expect_rc" ]; then
        ok "$desc (rc=$rc)"
    else
        fail "$desc (expected rc=$expect_rc, got rc=$rc): $out"
    fi
}

echo "=== HS-KIT-SUP desk test ==="

# 1. File presence and syntax checks
for f in \
    "$SUP_DIR/job-hs-sup.sh" \
    "$SUP_DIR/hs_sup_driver.py" \
    "$SUP_DIR/swap-sup.json" \
    "$SUP_DIR/hs-sup-5.fields.json" \
    "$SUP_DIR/hs-sup-5-reh.fields.json" \
    "$SUP_DIR/hs-sup-5.pred.jsonl" \
    "$SUP_DIR/KIT.sha256" \
    "$SUP_DIR/SHA256SUMS" \
    "$SUP_DIR/q_hs_sup.sh"; do
    if [ -s "$f" ]; then
        ok "file present: $(basename "$f")"
    else
        fail "file missing or empty: $f"
    fi
done

if [ "$FAIL_COUNT" -gt 0 ]; then
    echo "Summary: PASS=$PASS_COUNT FAIL=$FAIL_COUNT"
    exit 1
fi

check_rc "bash -n job-hs-sup.sh" 0 bash -n "$SUP_DIR/job-hs-sup.sh"
check_rc "bash -n q_hs_sup.sh" 0 bash -n "$SUP_DIR/q_hs_sup.sh"
check_rc "py_compile hs_sup_driver.py" 0 python3 -m py_compile "$SUP_DIR/hs_sup_driver.py"

# 2. Lints, prediction gate, and kit SHA verification
check_rc "job_lint script job-hs-sup.sh" 0 python3 "$JL_DIR/job_lint.py" script "$SUP_DIR/job-hs-sup.sh"
check_rc "job_lint fields real and reh" 0 python3 "$JL_DIR/job_lint.py" fields "$SUP_DIR/hs-sup-5.fields.json" "$SUP_DIR/hs-sup-5-reh.fields.json" --map "/data/apps/qwen4/kit-hs-sup-r0=$SUP_DIR"
check_rc "pred_gate check" 0 python3 "$JL_DIR/pred_gate.py" "$SUP_DIR/hs-sup-5.fields.json" "$SUP_DIR/hs-sup-5-reh.fields.json" --map "/data/apps/qwen4/kit-hs-sup-r0=$SUP_DIR"
check_rc "KIT.sha256 check" 0 bash -c "cd '$SUP_DIR' && sha256sum -c KIT.sha256"
check_rc "SHA256SUMS check" 0 bash -c "cd '$SUP_DIR' && sha256sum -c SHA256SUMS"
check_rc "plan check swap-sup.json" 0 python3 "$SUP_DIR/hs_sup_driver.py" check "$SUP_DIR/swap-sup.json"

# 3. Build fake workspace using serve.test_hotswap.FAKE (verbatim, no new fake HTTP server)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hskit-sup-test.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP/out" "$TMP/q4/pkg" "$TMP/q4/gguf" "$TMP/ink/pkg" "$TMP/ink/gguf" \
         "$TMP/tok_q4" "$TMP/tok_ink" "$TMP/pc" "$TMP/cfg"

# Extract serve.test_hotswap.FAKE to fake binary paths
python3 - "$TMP" <<'PY'
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(sys.argv[0]).parent) if sys.argv[0] else ".")
from serve.test_hotswap import FAKE
from tools.strata_tokenizer import bytes_to_unicode

t = pathlib.Path(sys.argv[1])
b2u = bytes_to_unicode()
base_vocab = {v: k for k, v in b2u.items()}  # 0..255 byte tokens

def write_tok(d: pathlib.Path, pre: str, extra: list[tuple[str, int]], special_ids: dict[str, int], tmpl: str):
    vocab = dict(base_vocab)
    types = [1] * 256
    idx = 256
    for tok, ty in extra:
        vocab[tok] = idx
        types.append(ty)
        idx += 1
    (d / "vocab.json").write_text(json.dumps(vocab))
    (d / "merges.txt").write_text("a b")
    (d / "token_type.json").write_text(json.dumps(types))
    (d / "tokenizer.json").write_text(json.dumps({"pre": pre, "special_ids": special_ids}))
    (d / "chat_template.jinja").write_text(tmpl)

# Qwen4 fake tokenizer: 256=<|im_end|>, 257=<|endoftext|>, 258=<think>, 259=</think>
write_tok(
    t / "tok_q4",
    "qwen35",
    [("<|im_end|>", 3), ("<|endoftext|>", 3), ("<think>", 4), ("</think>", 4)],
    {"eos": 256, "eos2": 257, "think_start": 258, "think_end": 259},
    "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant:\n",
)
# Inkling2 fake tokenizer: 256=<|end|>, no think tokens; includes inkling dialect marker in chat_template.jinja
write_tok(
    t / "tok_ink",
    "inkling2",
    [("<|end|>", 3)],
    {"eos": 256},
    "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}<|content_invoke_tool_json|>",
)

# Make FAKE executable wrappers using serve.test_hotswap.FAKE verbatim with python3 shebang
for bin_path in [t / "q4/pkg/strata-qwen4", t / "ink/pkg/strata-inkling"]:
    bin_path.write_text("#!/usr/bin/env python3\n" + FAKE.lstrip("\n"))
    bin_path.chmod(0o755)

# Write fake GGUF shards / SQ-15 strata file
(t / "q4/gguf/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf").write_bytes(b"GGUF-Q4-SHARD-1\n")
(t / "q4/gguf/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf").write_bytes(b"GGUF-Q4-SHARD-2\n")
(t / "ink/gguf/SQ-15.strata").write_bytes(b"STRATA-INK-SQ15\n")
(t / "q4/pkg/qwen4.model-facts.txt").write_text("family=qwen4\n")
(t / "ink/pkg/ink.model-facts.txt").write_text("family=inkling2\n")
(t / "q4/pkg/one-profile.txt").write_text("name=q4-test\n")
(t / "q4/pkg/pair-msi-stealth16-a1vig-q4.txt").write_text("pair.kv.range_mib 96\n")
(t / "ink/pkg/one-profile.txt").write_text("name=ink-test\n")
(t / "ink/pkg/pair-msi-stealth16-a1vig-ink.txt").write_text("name=ink-pair\n")

# Fake native model specs for FAKE script
# Qwen4 emits think tokens: <think>(258) "Plan 1 2 3 4 5 6 7 8 9" </think>(259) "Answer"
# 30 tokens * 0.45s = 13.5s > QUEUE_BEAT_S (10.0s) so Req 2 gets >= 1 SSE keepalive during swap
q4_native = {
    "name": "qwen4-q3k-fake",
    "family": "qwen4",
    "ctx": 4096,
    "slots": 1,
    "batch_slots": 1,
    "slot_read": 0,
    "eos": 256,
    "eos2": 257,
    "default_thinking": True,
    "think_start": 258,
    "think_end": 259,
    "hold_tok": 0,
    # FAKE emits b"hm" + [think_end] + list(reply.encode()) + [eos]
    # ~28 bytes * 0.48s = ~13.4s > QUEUE_BEAT_S (10.0s) so Req 2 gets >= 1 SSE keepalive during swap
    "reply": "Plan 1 2 3 4 5 6 7 Answer ok",
}
ink_native = {
    "name": "inkling2-sq15-fake",
    "family": "inkling2",
    "ctx": 8192,
    "slots": 1,
    "batch_slots": 1,
    "slot_read": 0,
    "eos": 256,
    "eos2": -1,
    "default_thinking": False,
    "think_start": 0,
    "think_end": 32,
    "hold_tok": 0,
    "reply": "OK",
}
q4_nothink = dict(q4_native, default_thinking=False, think_start=0, think_end=0, reply="NoThinkAnswer")
q4_failstart = dict(q4_native, fail_start=1)
# Qwen4 truncated stream variant (stops early without eos? FAKE always sends DONE, so test partial/error flag or fail)

(t / "cfg/q4.native.json").write_text(json.dumps(q4_native))
(t / "cfg/ink.native.json").write_text(json.dumps(ink_native))
(t / "cfg/q4_nothink.native.json").write_text(json.dumps(q4_nothink))
(t / "cfg/q4_failstart.native.json").write_text(json.dumps(q4_failstart))
PY

Q4_BIN_SHA=$(sha256sum "$TMP/q4/pkg/strata-qwen4" | awk '{print $1}')
INK_BIN_SHA=$(sha256sum "$TMP/ink/pkg/strata-inkling" | awk '{print $1}')
S1_SHA=$(sha256sum "$TMP/q4/gguf/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf" | awk '{print $1}')
S2_SHA=$(sha256sum "$TMP/q4/gguf/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf" | awk '{print $1}')
INK_MODEL_SHA=$(sha256sum "$TMP/ink/gguf/SQ-15.strata" | awk '{print $1}')
ENV_PIN_FILE="$TMP/pc/adopted.env"
cat >"$ENV_PIN_FILE" <<'EOF'
# desk test env
INK_TEST_PIN=1
EOF

# Write a desk test plan overriding binary paths, model paths, SHAs, tokenizer dirs, and fake --native args
cat >"$TMP/test-plan.json" <<JSON
{
  "job_id": "hs-sup-5",
  "mode": "sup-switch",
  "card_min_est": "3 to 4 min (ESTIMATE: desk fake)",
  "qwen4": {
    "tag": "qwen4-one-y-int17c",
    "family": "qwen4",
    "arch": "qwen4exp",
    "bin": "$TMP/q4/pkg/strata-qwen4",
    "bin_sha256": "$Q4_BIN_SHA",
    "facts": "$TMP/q4/pkg/qwen4.model-facts.txt",
    "profile": "$TMP/q4/pkg/one-profile.txt",
    "pair": "$TMP/q4/pkg/pair-msi-stealth16-a1vig-q4.txt",
    "tokenizer": "$TMP/tok_q4",
    "native_spec": "$TMP/cfg/q4.native.json",
    "delay_s": 0.48,
    "model_id": "qwen4-q3k",
    "env": {"STRATA_NO_PRESET": "1"},
    "sampling": {"temperature": 0.0},
    "extra_args": ["--native", "$TMP/cfg/q4.native.json", "--model", "$TMP/q4/gguf/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf", "--model", "$TMP/q4/gguf/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf", "--trace", "$TMP/trace_q4.jsonl", "--delay", "0.48"],
    "files": [
      {"name": "q4-s1", "path": "$TMP/q4/gguf/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf", "sha256": "$S1_SHA"},
      {"name": "q4-s2", "path": "$TMP/q4/gguf/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf", "sha256": "$S2_SHA"}
    ]
  },
  "inkling2": {
    "tag": "ink-one-y-int17cl",
    "family": "inkling2",
    "arch": "inkling2_loop",
    "bin": "$TMP/ink/pkg/strata-inkling",
    "bin_sha256": "$INK_BIN_SHA",
    "facts": "$TMP/ink/pkg/ink.model-facts.txt",
    "profile": "$TMP/ink/pkg/one-profile.txt",
    "pair": "$TMP/ink/pkg/pair-msi-stealth16-a1vig-ink.txt",
    "tokenizer": "$TMP/tok_ink",
    "native_spec": "$TMP/cfg/ink.native.json",
    "delay_s": 0.05,
    "model_id": "inkling2-sq15",
    "env": {"STRATA_NO_PRESET": "1"},
    "extra_args": ["--native", "$TMP/cfg/ink.native.json", "--model", "$TMP/ink/gguf/SQ-15.strata", "--trace", "$TMP/trace_ink.jsonl", "--delay", "0.05"],
    "files": [
      {"name": "ink-sq15", "path": "$TMP/ink/gguf/SQ-15.strata", "sha256": "$INK_MODEL_SHA"}
    ]
  },
  "pc_state": {
    "env_file": "$ENV_PIN_FILE",
    "rows": [{"k": "INK_TEST_PIN", "v": "1"}]
  },
  "server": {
    "host": "127.0.0.1",
    "port": 0,
    "queue_beat_expect": 1,
    "req1_prompt": "Think step by step and count to three.",
    "req2_prompt": "Reply with OK only.",
    "req3_prompt": "Think carefully and name one color."
  }
}
JSON

# 4. DRY runs (both direct INK_DRY=1 and q_hs_sup.sh DESK_RUN=1 DRY=1)
DRY_OUT=$(INK_DRY=1 PLAN="$TMP/test-plan.json" OUT_BASE="$TMP/out" \
    bash "$SUP_DIR/job-hs-sup.sh" 2>&1) || {
    fail "job-hs-sup.sh INK_DRY=1 failed: $DRY_OUT"
}
if [ "${FAIL_COUNT:-0}" -eq 0 ]; then
    ok "job-hs-sup.sh INK_DRY=1 rc=0"
fi

check_rc "q_hs_sup.sh DRY=1 DESK_RUN=1 REHEARSE=1" 0 \
    env DRY=1 DESK_RUN=1 REHEARSE=1 PLAN="$TMP/test-plan.json" OUT_BASE="$TMP/out" \
    bash "$SUP_DIR/q_hs_sup.sh"

check_rc "q_hs_sup.sh DRY=1 DESK_RUN=1 REHEARSE=0" 0 \
    env DRY=1 DESK_RUN=1 REHEARSE=0 PLAN="$TMP/test-plan.json" OUT_BASE="$TMP/out" \
    bash "$SUP_DIR/q_hs_sup.sh"

# 5. Refusal tests: UNVERIFIED, bad LIBPIN, missing plan, fans off
python3 - "$SUP_DIR/swap-sup.json" "$TMP/bad-unverified.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
d["qwen4"]["files"][0]["sha256"] = "UNVERIFIED"
pathlib.Path(sys.argv[2]).write_text(json.dumps(d))
PY
check_rc "refuse UNVERIFIED sha256" 2 python3 "$SUP_DIR/hs_sup_driver.py" check "$TMP/bad-unverified.json"
python3 - "$SUP_DIR/swap-sup.json" "$TMP/bad-63hex.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
d["inkling2"]["bin_sha256"] = "b6bdc95995e3316ced0eb5dd23755dbb0ec01f2eacb50839f7a650d25de122"  # F6 63-char truncated sha
pathlib.Path(sys.argv[2]).write_text(json.dumps(d))
PY
check_rc "refuse F6 63-char inkling2 bin_sha256" 2 python3 "$SUP_DIR/hs_sup_driver.py" check "$TMP/bad-63hex.json"
python3 - "$SUP_DIR/swap-sup.json" "$TMP/bad-f1-temp.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
d["qwen4"]["sampling"]["temperature"] = 0.6  # F1 non-zero temperature
pathlib.Path(sys.argv[2]).write_text(json.dumps(d))
PY
check_rc "refuse F1 nonzero qwen4 sampling temperature" 2 python3 "$SUP_DIR/hs_sup_driver.py" check "$TMP/bad-f1-temp.json"
python3 - "$SUP_DIR/swap-sup.json" "$TMP/bad-f1-nosamp.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
d["qwen4"].pop("sampling", None)
pathlib.Path(sys.argv[2]).write_text(json.dumps(d))
PY
check_rc "refuse F1 missing qwen4 sampling dict" 2 python3 "$SUP_DIR/hs_sup_driver.py" check "$TMP/bad-f1-nosamp.json"
python3 - "$SUP_DIR/swap-sup.json" "$TMP/bad-f1-notemp.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
d["qwen4"]["sampling"] = {}
pathlib.Path(sys.argv[2]).write_text(json.dumps(d))
PY
check_rc "refuse F1 missing qwen4 sampling temperature" 2 python3 "$SUP_DIR/hs_sup_driver.py" check "$TMP/bad-f1-notemp.json"
python3 - "$SUP_DIR/swap-sup.json" "$TMP/bad-f1-strtemp.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
d["qwen4"]["sampling"]["temperature"] = "cold"
pathlib.Path(sys.argv[2]).write_text(json.dumps(d))
PY
check_rc "refuse F1 non-numeric qwen4 sampling temperature" 2 python3 "$SUP_DIR/hs_sup_driver.py" check "$TMP/bad-f1-strtemp.json"
python3 - "$SUP_DIR/swap-sup.json" "$TMP/bad-f4-noenv.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
d["inkling2"].pop("env", None)
pathlib.Path(sys.argv[2]).write_text(json.dumps(d))
PY
check_rc "refuse F4 missing env dict" 2 python3 "$SUP_DIR/hs_sup_driver.py" check "$TMP/bad-f4-noenv.json"
python3 - "$SUP_DIR/swap-sup.json" "$TMP/bad-f4-nopreset.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
d["qwen4"]["env"].pop("STRATA_NO_PRESET", None)
pathlib.Path(sys.argv[2]).write_text(json.dumps(d))
PY
check_rc "refuse F4 missing STRATA_NO_PRESET" 2 python3 "$SUP_DIR/hs_sup_driver.py" check "$TMP/bad-f4-nopreset.json"
python3 - "$SUP_DIR/swap-sup.json" "$TMP/bad-f4-flag.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
d["qwen4"]["extra_args"].append("--kv-resident")  # F4 forbidden flag
pathlib.Path(sys.argv[2]).write_text(json.dumps(d))
PY
check_rc "refuse F4 forbidden flag --kv-resident" 2 python3 "$SUP_DIR/hs_sup_driver.py" check "$TMP/bad-f4-flag.json"
python3 - "$SUP_DIR/swap-sup.json" "$TMP/bad-f5-tok.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
d["qwen4"].pop("tokenizer", None)  # F5 missing tokenizer for real GGUF mode
pathlib.Path(sys.argv[2]).write_text(json.dumps(d))
PY
check_rc "refuse F5 missing qwen4 tokenizer in real mode" 2 python3 "$SUP_DIR/hs_sup_driver.py" check "$TMP/bad-f5-tok.json"
check_rc "refuse missing plan" 2 python3 "$SUP_DIR/hs_sup_driver.py" check "$TMP/does-not-exist.json"
check_rc "refuse bad LIBPIN" 3 env INK_DRY=0 LIBPIN=deadbeef00000000 PLAN="$TMP/test-plan.json" OUT_BASE="$TMP/out" \
    bash "$SUP_DIR/job-hs-sup.sh"
check_rc "refuse fans off exit 4 (NO DATA)" 4 env INK_DRY=0 SKIP_FAN_ON=1 FAKE_FANS_OFF=1 DESK_RUN=1 \
    PLAN="$TMP/test-plan.json" OUT_BASE="$TMP/out" \
    bash "$SUP_DIR/job-hs-sup.sh"

# 6. Full happy path with real terminal/serve/server.py + FAKE pipe engines
set +e
RUN_OUT=$(env DESK_RUN=1 REHEARSE=1 PLAN="$TMP/test-plan.json" OUT_BASE="$TMP/out" \
    SKIP_BOX_GUARDS=1 bash "$SUP_DIR/job-hs-sup.sh" 2>&1)
RUN_RC=$?
set -e
if [ "$RUN_RC" -eq 0 ] && printf '%s\n' "$RUN_OUT" | grep -q 'JOB VERDICT: PASS'; then
    ok "full job-hs-sup.sh happy path PASS (Job 5: Q4 -> Ink -> Q4)"
else
    fail "full job-hs-sup.sh happy path failed (rc=$RUN_RC): $RUN_OUT"
fi

# Verify all 6 Job 5 pass rows exist in rows.tsv / sup_score.json
LATEST_OUT=$(ls -1dt "$TMP/out/hs-sup-5"/hs-sup-5-* 2>/dev/null | head -n1 || true)
if [ -n "$LATEST_OUT" ] && [ -s "$LATEST_OUT/sup/sup_score.json" ]; then
    python3 - "$LATEST_OUT/sup/sup_score.json" <<'PY'
import json, sys
s = json.loads(open(sys.argv[1]).read())
rows = {r["id"]: r for r in s.get("rows", [])}
req = [
    "REQ1_UNCUT",
    "SWAP1_B2_INK",
    "REQ2_KEEPALIVE_INK",
    "SWAP2_B2_Q4",
    "REQ3_THINK_RELOADED",
    "ZERO_LEAKED_PROCS",
]
missing = [k for k in req if not rows.get(k, {}).get("pass")]
if missing or not s.get("verdict_pass"):
    raise SystemExit(f"missing/failed rows: {missing}; score={s}")
print("VERIFIED ALL 6 JOB 5 PASS ROWS")
PY
    ok "all 6 Job 5 pass rows verified in sup_score.json"
else
    fail "sup_score.json missing under $TMP/out/hs-sup-5"
fi

# 7. Negative / failure-injection tests via hs_sup_driver.py run
# 7a. Swap 2 target fails to start (fail_start=1 on return Q4)
python3 - "$TMP/test-plan.json" "$TMP/fail-swap2.json" "$TMP/cfg/q4_failstart.native.json" "$TMP/out/fail-swap2" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
d["qwen4"]["extra_args"] = d["qwen4"]["extra_args"][:-1] + ["0.02"]
d["qwen4_return"] = dict(d["qwen4"])
d["qwen4_return"]["extra_args"] = ["--native", sys.argv[3]] + d["qwen4"]["extra_args"][2:-1] + ["0.02"]
pathlib.Path(sys.argv[2]).write_text(json.dumps(d))
pathlib.Path(sys.argv[4]).mkdir(parents=True, exist_ok=True)
PY
check_rc "fail injection: swap 2 rollback fails verdict" 1 \
    python3 "$SUP_DIR/hs_sup_driver.py" run "$TMP/fail-swap2.json" --out "$TMP/out/fail-swap2"

# 7b. Req 3 returns without thinking tokens
python3 - "$TMP/test-plan.json" "$TMP/fail-req3.json" "$TMP/cfg/q4_nothink.native.json" "$TMP/out/fail-req3" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
d["qwen4"]["extra_args"] = d["qwen4"]["extra_args"][:-1] + ["0.02"]
d["qwen4_return"] = dict(d["qwen4"])
d["qwen4_return"]["extra_args"] = ["--native", sys.argv[3]] + d["qwen4"]["extra_args"][2:-1] + ["0.02"]
pathlib.Path(sys.argv[2]).write_text(json.dumps(d))
pathlib.Path(sys.argv[4]).mkdir(parents=True, exist_ok=True)
PY
check_rc "fail injection: req 3 missing thinking fails verdict" 1 \
    python3 "$SUP_DIR/hs_sup_driver.py" run "$TMP/fail-req3.json" --out "$TMP/out/fail-req3"

# 7c. Zero SSE keepalive detected -> fails REQ2_KEEPALIVE_INK
python3 - "$TMP/test-plan.json" "$TMP/fail-keepalive.json" "$TMP/out/fail-keepalive" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
d["qwen4"]["extra_args"] = d["qwen4"]["extra_args"][:-1] + ["0.02"]
pathlib.Path(sys.argv[2]).write_text(json.dumps(d))
pathlib.Path(sys.argv[3]).mkdir(parents=True, exist_ok=True)
PY
check_rc "fail injection: 0 keepalive fails verdict" 1 \
    python3 "$SUP_DIR/hs_sup_driver.py" run "$TMP/fail-keepalive.json" --out "$TMP/out/fail-keepalive"

# 7d. Leaked PID in score -> fails ZERO_LEAKED_PROCS
mkdir -p "$TMP/out/fail-leak/sup"
cp "$LATEST_OUT/sup/sup_trace.json" "$TMP/out/fail-leak/sup/sup_trace.json"
python3 - "$TMP/out/fail-leak/sup/sup_trace.json" <<'PY'
import json, sys
d = json.loads(open(sys.argv[1]).read())
d["leaked_pids"] = [99999]
open(sys.argv[1], "w").write(json.dumps(d))
PY
check_rc "fail injection: leaked pid fails score" 1 \
    python3 "$SUP_DIR/hs_sup_driver.py" score "$TMP/test-plan.json" "$TMP/out/fail-leak"

echo "Summary: PASS=$PASS_COUNT FAIL=$FAIL_COUNT"
[ "$FAIL_COUNT" -eq 0 ]
