#!/usr/bin/env python3
"""onboard.py - the onboarding of a new model or a new PC on the ONE ENGINE: one command, one subcommand a step. 28 Nov 2026. ASD-STE100.
Each subcommand is a pure function of its inputs: it reads no clock, no box and no network, and the same inputs give the same bytes on
each desk system. The code holds no model name, no PC key and no box path: they are data in onboard-forms.json (--forms).

  onboard.py pc --pc-key KEY --nvidia-smi FILE --lscpu FILE --free FILE [--free-unit k|b|m] [--out FILE]
      The PC facts file (the sorted "key value" form of one_tools.py pc-flat) from the probe texts. nvidia-smi FILE = the output of
        nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,driver_version,pcie.link.gen.current,pcie.link.gen.max,
          pcie.link.width.current,pcie.link.width.max,pcie.link.gen.gpucurrent,pcie.link.gen.gpumax,pcie.link.gen.hostmax
          --format=csv,noheader,nounits
      (the query of machine_probe_lib.py; a header line, or the 11- and 9-field fallback queries of that tool, are also read).
      lscpu FILE = the output of "lscpu". free FILE = the output of "free" (unit KiB, the default of free; --free-unit b or m for
      "free -b" or "free -m"). The GPU rows go through machine_probe_lib.Probe.gpus (the same parser as the machine probe).
  onboard.py pc --pc-key KEY --calib CALIB.json --machine MACHINE.jsonl [--out FILE]
      The PC facts file from the calibration record and the machine probe record: one_tools.py pc-flat (the same bytes).
  onboard.py profile SETFILE --prefix P --cond C [--note TEXT] [--into PROFILE] [--out FILE]
      The SET rows of the adopted set file: one_tools.py from-set (the same bytes). With --into: the profile with the SET rows of
      condition C replaced by the new rows (at the place of the first old row), or added at the end when it has none.
  onboard.py calib-pc --pc-key KEY --out DIR [--records DIR] [--job NAME] [--forms F] [--force]
      S2 PC calibration job form (calib_forms.s2 + calib/kit/one_calib.sh mode pc) and, with --records, writes pc-<key>.txt.
  onboard.py calib-pair (--model M | --facts FILE) --pc-key KEY --out DIR [--tag TAG] [--records DIR] [--job NAME] [--forms F] [--force]
      S3 pair calibration job form (calib_forms.s3 + calib/kit/one_calib.sh mode pair) and, with --records, writes pair-<key>-<tag>.txt.
  onboard.py jobs (--model M | --facts FILE) --pkg PKG --set-file SETFILE --workload WL --tag TAG --profile PROFILE --pc PCFILE --out DIR
                  [--pair PAIRFILE] [--box-facts FILE] [--stock-pkg PKG] [--id-job NAME] [--id-script FILE] [--base-job NAME] [--base-script FILE] [--force]
      The identity card job and steady-state baseline job (form from onboard-forms.json job_forms) with their fields files,
      prediction row templates and the steady file. SETFILE, PROFILE and PCFILE are the desk copies; the scripts use the box paths
      of the forms file. The dry variable of the model (dry_env of the forms file) is honored by both scripts.
  onboard.py dry (--gguf FILE... | --facts FILE) --pc-key KEY --out DIR [--model M] [--records DIR] [--pkg PKG] [--workload WL] [--tag TAG]
      End-to-end DRY onboarding of a model family (family read from the facts file) on the host: S1 -> S2 -> S3 -> profile -> jobs -> plan.
  onboard.py plan [--model M] [--facts FILE] [--pc KEY]
      The onboarding steps in order; T = a tool of onboard.py, E = a tool elsewhere, M = a manual act, with the reason.
Exit: 0 ok; 2 refused (one line a fault).
"""
import contextlib, hashlib, importlib.machinery, importlib.util, io, json, os, re, subprocess, sys, tempfile, time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")   # U11a: data files live in tools/one/data
FORMS = os.path.join(DATA, "onboard-forms.json")
QADD_KEYS = ("name", "folder", "item", "q", "text", "script", "timeout", "args", "type", "card", "number", "pred", "measure", "lever", "step")
ARG_RX = re.compile(r"^[A-Za-z0-9_.,:=/+@%-]+$")        # the qadd args pattern (probe-job-deploy-recipe.md:68)
WORD_RX = re.compile(r"^[A-Za-z0-9_./:+=-]+$")           # a value that goes into a job script without quotes
NAME_RX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
BANNED = ("ADOPTED_SET_VERSION", "TBD")                  # the queue intake refuses these texts (EMULATOR-RESOURCE-LAYER.md:226, recipe :52)


class Refused(Exception):
    pass


def sha16(b):
    return hashlib.sha256(b).hexdigest()[:16]


def opt(a, name, default=None):
    if name in a:
        i = a.index(name)
        if i + 1 >= len(a):
            raise Refused("%s needs a value" % name)
        return a[i + 1]
    return default


def opts(a, name):
    out, i = [], 0
    while i < len(a):
        if a[i] == name:
            if i + 1 >= len(a):
                raise Refused("%s needs a value" % name)
            out.append(a[i + 1])
            i += 2
        else:
            i += 1
    return out


def need(a, *names):
    miss = [n for n in names if opt(a, n) is None]
    if miss:
        raise Refused("missing: %s" % ", ".join(miss))
    return [opt(a, n) for n in names]


def rbytes(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as e:
        raise Refused("cannot read %s (%s)" % (path, e.strerror))


def load_forms(path):
    try:
        F = json.loads(rbytes(path).decode("utf-8"))
    except ValueError as e:
        raise Refused("the forms file %s is not JSON (%s)" % (path, e))
    if F.get("form") != "onboard-forms-1":
        raise Refused("the forms file %s is not form onboard-forms-1" % path)
    F["_dir"] = os.path.dirname(os.path.abspath(path))
    return F


def load_path(path, name):
    loader = importlib.machinery.SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def find_tool(F, key, override, must_have):
    """the reused part: --override, else the first file of forms.tools[key] (relative to the forms file) that defines must_have."""
    cands = [override] if override else [os.path.expanduser(p) if p.startswith("~") else os.path.join(F["_dir"], p) for p in F.get("tools", {}).get(key, [])]
    for p in cands:
        if p and os.path.isfile(p):
            m = load_path(p, "onboard_" + key)
            if hasattr(m, must_have):
                return m, p
    raise Refused("no %s with %s in %s" % (key, must_have, cands))


def one_tools():
    return load_path(os.path.join(HERE, "one_tools.py"), "onboard_one_tools")


def captured(fn, args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(args)
    return buf.getvalue()


def emit(text, out):
    if out:
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        sys.stderr.write("wrote %s (%d bytes, sha256 %s)\n" % (out, len(text.encode("utf-8")), sha16(text.encode("utf-8"))))
    else:
        sys.stdout.write(text)


def read_facts_kv(path):
    """Read 'key value' model-facts file (ignoring # comments and blank lines)."""
    raw = rbytes(path).decode("utf-8", "replace").replace("\r\n", "\n")
    kv = {}
    for ln in raw.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        k, sep, v = s.partition(" ")
        if not sep or not k.strip():
            raise Refused("facts file %s: bad line %r" % (path, ln))
        kv[k.strip()] = v.strip()
    return kv


def resolve_model(F, model_arg, facts_path=None):
    """Resolve (model_key, model_dict, facts_kv) from forms + facts file; zero model names hardcoded."""
    kv = read_facts_kv(facts_path) if facts_path else {}
    arch = kv.get("arch")
    if facts_path and not model_arg and not arch:
        raise Refused("facts file %s has no 'arch' key and --model was not given" % facts_path)
    model = model_arg or arch
    models = F.get("models") or {}
    if model in models:
        M = dict(models[model])
    else:
        defs = F.get("model_defaults")
        if not isinstance(defs, dict):
            raise Refused("model %r is not in the forms file and model_defaults is missing (models: %s)" % (model, ", ".join(sorted(models))))
        tag = re.sub(r"[^a-z0-9-]+", "-", model.lower()).strip("-") or "one"
        pfx = re.sub(r"[^a-z0-9]+", "", model.lower())[:8] or "one"
        M = {}
        for k, v in defs.items():
            if isinstance(v, str):
                M[k] = v.replace("{model}", model).replace("{arch}", arch or model)
            elif isinstance(v, dict):
                M[k] = dict(v)
            else:
                M[k] = v
        M["prefix"] = pfx
        M["calib_tag"] = tag
    if kv.get("context_length") and str(kv["context_length"]).isdigit() and model not in models:
        M["max_context"] = min(int(kv["context_length"]), int(M.get("max_context", 8192)))
    return model, M, kv


# ---------------------------------------------------------------- pc
def parse_lscpu(text, flags_of_interest):
    kv = {}
    for line in text.splitlines():
        k, sep, v = line.partition(":")
        if sep and k.strip() and k.strip() not in kv:
            kv[k.strip()] = v.strip()
    for k in ("Model name", "CPU(s)"):
        if not kv.get(k):
            raise Refused("lscpu: no %r line" % k)
    num = lambda k: int(kv[k]) if (kv.get(k) or "").isdigit() else None
    if num("CPU(s)") is None:
        raise Refused("lscpu: CPU(s) %r is not a number" % kv["CPU(s)"])
    sockets, cps = num("Socket(s)"), num("Core(s) per socket")
    flags = set((kv.get("Flags") or "").split())
    return {"model": kv["Model name"], "threads": num("CPU(s)"), "cores": (sockets * cps) if sockets and cps else None,
            "sockets": sockets, "flags": sorted(f for f in flags_of_interest if f in flags)}


def parse_free(text, unit):
    div = {"k": 1024.0 * 1024.0, "b": 1024.0 ** 3, "m": 1024.0}.get(unit)
    if div is None:
        raise Refused("--free-unit %r is not k, b or m" % unit)
    lines = [l.split() for l in text.splitlines() if l.strip()]
    head = next((l for l in lines if "total" in l), None)
    rows = {l[0]: l[1:] for l in lines if l and l[0] in ("Mem:", "Swap:")}
    if not head or "Mem:" not in rows:
        raise Refused("free: no header line with 'total' or no 'Mem:' line")

    def col(row, name):
        if name not in head or head.index(name) >= len(rows.get(row, [])):
            return None
        v = rows[row][head.index(name)]
        if not v.isdigit():
            raise Refused("free: %s %s %r is not a whole number (use the unit form k, b or m)" % (row, name, v))
        return round(int(v) / div, 2)
    tot = col("Mem:", "total")
    if tot is None:
        raise Refused("free: no Mem: total")
    return {"total_gb": tot, "available_gb": col("Mem:", "available"), "swap_gb": col("Swap:", "total") if "Swap:" in rows else None,
            "note": "from the free text (unit %s); huge pages, THP and DIMM data are not in that text: not read" % unit}


def parse_smi(text, probe_lib, scratch):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        raise Refused("nvidia-smi: the file is empty")
    base = ["index", "name", "pci.bus_id", "memory.total", "driver_version", "pcie.link.gen.current", "pcie.link.gen.max",
            "pcie.link.width.current", "pcie.link.width.max"]
    extra = ["pcie.link.gen.gpucurrent", "pcie.link.gen.gpumax", "pcie.link.gen.hostmax"]
    forms = [base + extra, base + extra[:1] + extra[2:], base]          # machine_probe_lib.py:148-152, the same order
    if "index" in lines[0] and "name" in lines[0]:
        fields = [re.sub(r"\s*\[[^\]]*\]$", "", x.strip()) for x in lines[0].split(",")]
        lines = lines[1:]
    else:
        n = len(lines[0].split(","))
        fields = next((f for f in forms if len(f) == n), None)
    if fields not in forms:
        raise Refused("nvidia-smi: the fields are not one of the machine_probe queries (%d fields): use the query of the help text" % (len(fields) if fields else 0))
    for l in lines:
        v = [x.strip() for x in l.split(",")]
        if len(v) != len(fields):
            raise Refused("nvidia-smi: a line with %d fields, want %d: %r" % (len(v), len(fields), l[:80]))
        if not v[fields.index("memory.total")].isdigit():
            raise Refused("nvidia-smi: memory.total %r is not MiB digits (use nounits)" % v[fields.index("memory.total")])
    data = "\n".join(lines) + "\n"
    P = probe_lib.Probe(sysfs=os.path.join(scratch, "no-sysfs"), proc=os.path.join(scratch, "no-proc"), etc=os.path.join(scratch, "no-etc"),
                        nvidia_smi=lambda fs: (0, data) if fs == fields else (1, "not in the input"))
    return P.gpus()


def cmd_pc(a):
    key = need(a, "--pc-key")[0]
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", key):
        raise Refused("--pc-key %r: lower case letters, digits, . and - only" % key)
    T = one_tools()
    out = opt(a, "--out")
    if opt(a, "--calib") or opt(a, "--machine"):
        calib, mach = need(a, "--calib", "--machine")
        text = captured(T.pc_flat, [calib, "--machine", mach])
        if ("\npc_key %s\n" % key) not in "\n" + text:
            raise Refused("the calibration record %s has no pc_key %s" % (calib, key))
        return emit(text, out)
    smi, lsc, fre = need(a, "--nvidia-smi", "--lscpu", "--free")
    F = load_forms(opt(a, "--forms", FORMS))
    PL, plp = find_tool(F, "machine_probe_lib", opt(a, "--probe-lib"), "Probe")
    raw = {k: rbytes(p) for k, p in (("nvidia_smi", smi), ("lscpu", lsc), ("free", fre))}
    with tempfile.TemporaryDirectory() as d:
        rec = {"kind": "machine", "tool": "onboard.py pc", "cpu": parse_lscpu(raw["lscpu"].decode("utf-8", "replace"), PL.FLAGS),
               "memory": parse_free(raw["free"].decode("utf-8", "replace"), opt(a, "--free-unit", "k")),
               "gpus": parse_smi(raw["nvidia_smi"].decode("utf-8", "replace"), PL, d),
               "sources": {k: "sha256 " + sha16(v) for k, v in raw.items()}}
        calib = {"pc_key": key, "schema": "onboard.pc_probe/1",
                 "notes": "machine: from the probe texts (nvidia-smi, lscpu, free) by onboard.py pc. No fitted and no carried block: "
                          "they come from the calibration run of this PC; then make this file again with --calib and --machine."}
        cp, mp = os.path.join(d, "calib.json"), os.path.join(d, "machine.jsonl")
        with open(cp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(calib, f)
        with open(mp, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec) + "\n")
        text = captured(T.pc_flat, [cp, "--machine", mp])
    return emit(text, out)


# ---------------------------------------------------------------- profile
def set_rows(T, setfile, prefix, cond, note):
    args = [setfile, "--prefix", prefix, "--cond", cond] + (["--note", note] if note is not None else [])
    return captured(T.from_set, args)


def cmd_profile(a):
    if not a or a[0].startswith("--"):
        raise Refused("profile needs SETFILE first")
    setfile = a[0]
    prefix, cond = need(a, "--prefix", "--cond")
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", prefix):
        raise Refused("--prefix %r is not A-Z, 0-9 and _" % prefix)
    if "|" in cond or "\n" in cond or not cond:
        raise Refused("--cond %r: no | and no new line" % cond)
    rows = set_rows(one_tools(), setfile, prefix, cond, opt(a, "--note"))
    if not rows:
        raise Refused("the set file %s has no %s switch with a value" % (setfile, prefix))
    into = opt(a, "--into")
    if not into:
        return emit(rows, opt(a, "--out"))
    text = rbytes(into).decode("utf-8")
    if "\r" in text:
        raise Refused("the profile %s has CR bytes" % into)
    lines = text.split("\n")
    tail = lines.pop() if lines and lines[-1] == "" else None
    if not any(l.startswith("FORM|") for l in lines):
        raise Refused("the profile %s has no FORM row" % into)
    old = [i for i, l in enumerate(lines) if l.startswith("SET|") and len(l.split("|")) >= 4 and l.split("|")[3] == cond]
    new = rows.rstrip("\n").split("\n")
    if old:
        keep = [l for i, l in enumerate(lines) if i not in old[1:]]
        at = old[0]
        lines = keep[:at] + new + keep[at + 1:]
        sys.stderr.write("profile: %d old SET rows of the condition replaced by %d rows; the comment lines are not changed: check them\n" % (len(old), len(new)))
    else:
        lines = lines + ["# ---- rows of %s (onboard.py profile), condition %s" % (os.path.basename(setfile), cond)] + new
        sys.stderr.write("profile: no SET row of the condition; %d rows added at the end\n" % len(new))
    return emit("\n".join(lines) + "\n", opt(a, "--out"))


# ---------------------------------------------------------------- jobs
ID_SH = r'''#!/bin/bash
# @SCRIPT@ JOB - written by onboard.py jobs (form ink_one1_g8k = one-engine/ink_one1_g8k.sh): the identity card job of model @MODEL@,
# 8K @WL@, steady thermal form. The build @PKG@ with the set file given BY HAND (profile unset) against the SAME build with NO hand
# switch and only @PENV@ + @CENV@ (the core sets the @NSET@ @PFX@ rows of @PROFN@), @ROUNDS@ alternations + ref (the PKG of the
# set file). Pass = equal answers on every leg, ms a token within the thermal band, [@MARK@] records only in the prof legs.
# Inputs: set file sha256 @SETSHA@ (PKG @REFPKG@), profile sha256 @PROFSHA@, PC file sha256 @PCSHA@. @DRYVAR@=1: print the legs, run nothing.
set -u -o pipefail
JOB=${1:?job name}; DRY=${@DRYVAR@:-0}
IN=@IN@
SETF=@SETF@
PACK=@PACK@
RPL=$IN/@RPL@; SET=$IN/@WLDIR@/@WL@
NEW=$IN/@BUILD@/@PKG@/@BIN@; P=@CORE@; PROF="@PENV@=$P/@PROFN@ @CENV@=$P/@PCN@"; REF=$IN/@BUILD@/$(sed -n "s/^PKG=//p" "$SETF" | head -1)/@BIN@
for f in "$NEW" "$REF" "$SETF" "$RPL" "$PACK" "$SET" "$P/@PROFN@" "$P/@PCN@"; do [ -e "$f" ] || { echo "missing $f"; exit 3; }; done
for s in @PENV@ @CENV@ @MARK@; do grep -a -q "$s" "$NEW" || { echo "$NEW has no $s"; exit 3; }; done
C=$(grep -E "@RX@" "$SETF" | paste -sd" " -); [ -n "$C" ] || { echo "the set file has no switches"; exit 3; }
OUT=$IN/results/$JOB/$JOB-$(date +%Y%m%d-%H%M%S); BAD=0
gpu_now() { @STATE@; }
leg() {
  local lab=$1 bin=$2 sw=$3 hand=${4:-1} d=$OUT/$1 cc
  [ "$hand" = 1 ] && cc=$C || cc=""
  if [ "$DRY" = 1 ]; then echo "DRY  leg $lab: no gate; @RPLN@ @WLDIR@/@WL@ measure --side [BIN=$(basename "$(dirname "$bin")") + hand=$hand $sw --max-context @CTX@ @TRACE@]"; return 0; fi
  mkdir -p "$d"; pkill -TERM -x @BIN@ 2> /dev/null && sleep 1
  echo "start state: $(gpu_now)" > "$d/state.txt"
  timeout -k 60 @LEGTO@ python3 -I -B "$RPL" "$SET" measure --side "BIN=$bin PACK=$PACK --max-context @CTX@ $cc $sw @TRACE@" --round 1 --job "$JOB-$lab" --out "$d" > "$d/leg.log" 2>&1 || { echo "leg $lab FAIL (log $lab/leg.log)"; BAD=1; }
  pkill -TERM -x @BIN@ 2> /dev/null; sleep 1
  echo "$(date +%T) $lab | $(cat "$d/state.txt") | $(grep -h "PASS\|FAIL" "$d/leg.log" | tail -1 | cut -c1-220) | @MARK@ $(cat "$d"/*.err 2> /dev/null | grep -c "\[@MARK@\]")"
}
[ "$DRY" = 1 ] || { mkdir -p "$OUT"; echo "control: $C" > "$OUT/sides.txt"; }
@LEGS@
[ "$DRY" = 1 ] && { echo "DRY  end: nothing ran; exit 0"; exit 0; }
[ "$BAD" = 0 ] && { echo "exit 0"; exit 0; }
echo "exit 1"; exit 1
'''


ONE_GATE_SH = r'''#!/bin/bash
# @SCRIPT@ JOB - written by onboard.py jobs (form @FORM@): the one-engine identity card job of model @MODEL@,
# @WL@ at --max-context @CTX@. Compares @NEW@ with the set file by hand against @PENV@ + @CENV@ (+ @PAIRENV@),
# @ROUNDS@ alternations. @DRYVAR@=1: print the legs, run nothing.
set -u -o pipefail
JOB=${1:?job name}; DRY=${@DRYVAR@:-0}
IN=@IN@
SETF=@SETF@
PACK=@PACK@
FACTS=@FACTS@
NEW=$IN/@BUILD@/@PKG@/@BIN@; P=@CORE@; PROF="@PENV@=$P/@PROFN@ @CENV@=$P/@PCN@"
REF=$IN/@BUILD@/@REFPKG@/@BIN@
[ -f "$SETF" ] && { _r=$(sed -n "s/^PKG=//p" "$SETF" | head -1); [ -n "$_r" ] && REF=$IN/@BUILD@/$_r/@BIN@; }
[ -n "@PAIRN@" ] && PROF="$PROF @PAIRENV@=$P/@PAIRN@"
if [ "$DRY" != 1 ]; then
  for f in "$NEW" "$SETF" "$PACK" "$FACTS" "$P/@PROFN@" "$P/@PCN@"; do [ -e "$f" ] || { echo "missing $f"; exit 3; }; done
  for s in @PENV@ @CENV@ @MARK@; do grep -a -q "$s" "$NEW" || { echo "$NEW has no $s"; exit 3; }; done
fi
C=$([ -f "$SETF" ] && grep -E "@RX@" "$SETF" | paste -sd" " - || true)
OUT=$IN/results/$JOB/$JOB-$(date +%Y%m%d-%H%M%S); BAD=0
gpu_now() { @STATE@; }
leg() {
  local lab=$1 bin=$2 sw=$3 hand=${4:-1} d=$OUT/$1 cc
  [ "$hand" = 1 ] && cc=$C || cc=""
  if [ "$DRY" = 1 ]; then echo "DRY  leg $lab: @BIN@ --model $PACK --model-facts $FACTS --max-context @CTX@ --check [hand=$hand $sw @TRACE@]"; return 0; fi
  mkdir -p "$d"
  echo "start state: $(gpu_now)" > "$d/state.txt"
  env $cc $sw @TRACE@ timeout -k 60 @LEGTO@ "$bin" --model "$PACK" --model-facts "$FACTS" --max-context @CTX@ --check > "$d/leg.log" 2> "$d/leg.err" || { echo "leg $lab FAIL (log $lab/leg.log)"; BAD=1; }
  echo "$(date +%T) $lab | $(cat "$d/state.txt") | @MARK@ $(grep -c "\[@MARK@\]" "$d/leg.err" 2> /dev/null || echo 0)"
}
[ "$DRY" = 1 ] || { mkdir -p "$OUT"; echo "control: $C" > "$OUT/sides.txt"; }
@LEGS@
[ "$DRY" = 1 ] && { echo "DRY  end: nothing ran; exit 0"; exit 0; }
[ "$BAD" = 0 ] && { echo "exit 0"; exit 0; }
echo "exit 1"; exit 1
'''


class _BuiltinSteady:
    """Host standalone fallback for lever_batch steady_job when external desk lever_batch.py is absent."""
    BUSY_UTIL_MIN = 50.0

    @staticmethod
    def order_text(legs):
        return " ".join(l["label"] for l in legs if l.get("counted"))

    @staticmethod
    def steady_job(S, script_name, comment):
        rounds = int(S["rounds"])
        sides = S["sides"]
        warmup = S["warmup"]
        legs = [{"label": "w0-warm", "side": warmup, "counted": False}]
        for r in range(1, rounds + 1):
            order = [s["name"] for s in sides] if r % 2 == 1 else [s["name"] for s in reversed(sides)]
            for sname in order:
                legs.append({"label": "r%d-%s" % (r, sname), "side": sname, "counted": True})
        border = [l["side"] for l in legs]
        lines = ["#!/bin/bash", "# %s - %s" % (script_name, comment), "set -u -o pipefail",
                 "JOB=${1:?job name}; DRY=${%s:-0}" % S["dry_env"]]
        for k, v in S["vars"]:
            lines.append("%s=%s" % (k, v))
        lines.append('OUT=%s/$JOB/$JOB-$(date +%%Y%%m%%d-%%H%%M%%S); BAD=0' % S["results"])
        lines.append('gpu_now() { %s; }' % S["state_cmd"].strip().rstrip(";"))
        lines.append('if [ "$DRY" = 1 ]; then echo "DRY  note: %s"; fi' % S.get("dry_note", ""))
        lines.append('if [ "$DRY" != 1 ]; then for f in %s; do [ -e "$f" ] || { echo "missing $f"; exit 3; }; done; fi' % " ".join('"%s"' % p for p in S["need"]))
        cmd_map = {s["name"]: s["cmd"] for s in sides}
        lines.append("run_leg() {")
        lines.append("  local lab=$1 side=$2 cmd=$3")
        lines.append('  if [ "$DRY" = 1 ]; then echo "DRY  leg $lab ($side): $cmd"; return 0; fi')
        lines.append('  mkdir -p "$OUT/$lab"; echo "start: $(gpu_now)" > "$OUT/$lab/state.txt"')
        lines.append('  eval "$cmd" > "$OUT/$lab/leg.log" 2> "$OUT/$lab/leg.err" || BAD=1')
        lines.append("}")
        for l in legs:
            c = cmd_map[l["side"]].replace('"$1"', '"$lab"').replace('"$2"', '"$OUT/$lab"')
            lines.append('run_leg %s %s %s' % (l["label"], l["side"], json.dumps(c)))
        lines.append('[ "$DRY" = 1 ] && { echo "DRY  end: nothing ran; exit 0"; exit 0; }')
        lines.append('[ "$BAD" = 0 ] && exit 0 || exit 1')
        return "\n".join(lines) + "\n", legs, border

    @staticmethod
    def check_static(path, dryv):
        txt = rbytes(path).decode("utf-8", "replace")
        faults = []
        if dryv not in txt:
            faults.append("missing dry variable %s" % dryv)
        for b in BANNED:
            if b in txt:
                faults.append("contains banned text %s" % b)
        p = subprocess.run(["bash", "-n", path], capture_output=True, text=True)
        if p.returncode != 0:
            faults.append("bash -n failed: %s" % p.stderr.strip())
        return faults, []

    @staticmethod
    def steady_form_faults(path):
        txt = rbytes(path).decode("utf-8", "replace")
        return [] if "w0-warm" in txt else ["missing w0-warm warmup leg"]


def id_legs(rounds):
    L = [("w0-warm", "warm")] + [x for i in range(1, rounds + 1) for x in (("a%d-hand" % i, "hand"), ("a%d-prof" % i, "prof"))] + [("a%d-ref" % (rounds + 1), "ref")]
    w = max(len(l) for l, _ in L)
    spec = {"warm": '"$NEW" "" 1', "hand": '"$NEW" "" 1', "prof": '"$NEW" "$PROF" 0', "ref": '"$REF" "" 1'}
    return L, "\n".join("leg %s %s" % (l.ljust(w), spec[k]) for l, k in L)


def read_set(path, prefix):
    raw = rbytes(path)
    sw, pkg = {}, None
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k == "PKG" and pkg is None:
            pkg = v
        if k.startswith(prefix) and v != "":
            sw[k] = v
    if not sw:
        raise Refused("the set file %s has no %s switch: the identity job compares the set by hand with the profile" % (path, prefix))
    if not pkg or not WORD_RX.match(pkg):
        raise Refused("the set file %s has no usable PKG= line" % path)
    return raw, sw, pkg


def profile_rows(raw, prefix):
    rows = {}
    for line in raw.decode("utf-8").splitlines():
        f = line.split("|")
        if f[0] == "SET" and len(f) >= 4 and f[1].startswith(prefix):
            rows.setdefault(f[1], f[2])
    return rows


def sub(template, rep):
    return re.sub(r"@([A-Z]+)@", lambda m: rep[m.group(1)] if m.group(1) in rep else m.group(0), template)   # one pass


def jdump(obj):
    return json.dumps(obj, indent=1) + "\n"


def pred_row(job, lever, number, measures, workload, control):
    return json.dumps({"id": "pred:%s:1" % job, "made_at": None, "job": job, "lever": lever, "number": number, "template": True,
                       "tag": "TEMPLATE: write the source of each value (the emulator kit hash or a record file:line) and made_at before the queue line",
                       "measures": measures, "workload": workload, "control": control,
                       "part_on_miss": "name the part of the emulator to correct when a value is outside its band"}) + "\n"


def validate_generated_files(files):
    for name, t in files.items():
        for b in BANNED:
            if b in t:
                raise Refused("%s holds the text %s (the queue intake refuses it)" % (name, b))
        if name.endswith(".fields.json"):
            if "'" in t:
                raise Refused("%s holds an apostrophe (the queue intake refuses it)" % name)
            fj = json.loads(t)
            bad = [k for k in fj if k not in QADD_KEYS]
            if bad or not fj.get("item") or not all(ARG_RX.match(x) for x in fj["args"]):
                raise Refused("%s: keys %s outside the qadd keys, no item, or a bad arg" % (name, bad))


def make_jobs(a):
    """-> (files {name: text}, summary lines, (LB, dry_env)). Pure: reads the inputs only."""
    F = load_forms(opt(a, "--forms", FORMS))
    facts_p = opt(a, "--facts")
    model_arg = opt(a, "--model")
    if not model_arg and not facts_p:
        raise Refused("missing: --model or --facts")
    pkg, setfile, wl, tag, proff, pcf = need(a, "--pkg", "--set-file", "--workload", "--tag", "--profile", "--pc")
    model, M, _fkv = resolve_model(F, model_arg, facts_p)
    jform = M.get("job_form")
    jf_meta = (F.get("job_forms") or {}).get(jform) if jform else None
    if not jform or (jform != "ink_one1_g8k" and jf_meta is None):
        raise Refused("model %s has no job form in onboard.py: %s" % (model, M.get("why_no_form") or "job_form %r" % jform))
    for k in ("prefix", "dry_env", "in_dir", "box_set_file", "pack", "replay", "workload_dir", "build_dir", "binary", "switch_prefix", "profile_env",
              "pc_env", "core_mark", "core_dir", "trace", "state_cmd"):
        v = M.get(k)
        if not isinstance(v, str) or (k != "state_cmd" and not WORD_RX.match(v)):
            raise Refused("forms: model %s key %s %r is not one word of [A-Za-z0-9_./:+=-]" % (model, k, v))
    sc = M["state_cmd"]
    if "\n" in sc or "}" in sc or "'" in sc or not sc.strip():
        raise Refused("forms: state_cmd is not one shell line without } and '")
    ints = {}
    for k in ("max_context", "leg_timeout_s", "rounds", "id_timeout_s", "base_timeout_s"):
        v = M.get(k)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise Refused("forms: model %s key %s %r is not a whole number >= 1" % (model, k, v))
        ints[k] = v
    if ints["rounds"] < 2:
        raise Refused("forms: rounds %d: the steady form needs 2 rounds or more" % ints["rounds"])
    stock = opt(a, "--stock-pkg")
    for n, v in (("--pkg", pkg), ("--workload", wl), ("--tag", tag), ("--stock-pkg", stock)):
        if v is not None and not NAME_RX.match(v):
            raise Refused("%s %r: letters, digits, _ . - only" % (n, v))
    pfx = M["switch_prefix"]
    sraw, sw, refpkg = read_set(setfile, pfx)
    praw, pcraw = rbytes(proff), rbytes(pcf)
    prow = profile_rows(praw, pfx)
    if prow != sw:
        only_s = sorted(set(sw) - set(prow)); only_p = sorted(set(prow) - set(sw)); diff = sorted(k for k in set(sw) & set(prow) if sw[k] != prow[k])
        raise Refused("the %s rows of %s are not the set file %s (set only %s, profile only %s, other value %s): make the rows again with onboard.py profile"
                      % (pfx, proff, setfile, only_s, only_p, diff))
    pckey = next((l[7:] for l in pcraw.decode("utf-8", "replace").splitlines() if l.startswith("pc_key ")), None)
    if not pckey:
        raise Refused("the PC file %s has no pc_key line" % pcf)
    profn, pcn = os.path.basename(proff), os.path.basename(pcf)
    for n, v in (("profile name", profn), ("PC file name", pcn)):
        if not WORD_RX.match(v):
            raise Refused("%s %r is not one word" % (n, v))
    P = M["prefix"]
    idj = opt(a, "--id-job", "%s-gate-%s-1" % (P, tag)); ids = opt(a, "--id-script", "%s_%s_id8k.sh" % (P, tag.replace("-", "_")))
    bsj = opt(a, "--base-job", "%s-base-%s-1" % (P, tag)); bss = opt(a, "--base-script", "%s_%s_base8k.sh" % (P, tag.replace("-", "_")))
    for n, v in (("--id-job", idj), ("--base-job", bsj), ("--id-script", ids), ("--base-script", bss)):
        if not NAME_RX.match(v) or not ARG_RX.match(v):
            raise Refused("%s %r: letters, digits, _ . - only" % (n, v))
    if idj == bsj or ids == bss:
        raise Refused("the identity job and the baseline job need two names")
    core = M["core_dir"].rstrip("/")
    nset, setsha, profsha, pcsha = len(sw), sha16(sraw), sha16(praw), sha16(pcraw)
    rx = "^%s[A-Z0-9_]+=" % pfx
    legs, legtext = id_legs(ints["rounds"])
    pair_env = M.get("pair_env", "")
    pair_name = os.path.basename(opt(a, "--pair", "")) if opt(a, "--pair") else ""
    facts_box = opt(a, "--box-facts") or ("%s/%s.model-facts.txt" % (core, model))
    rep = {"SCRIPT": ids, "FORM": jform, "MODEL": model, "WL": wl, "PKG": pkg, "PENV": M["profile_env"], "CENV": M["pc_env"],
           "PAIRENV": pair_env, "PAIRN": pair_name, "FACTS": facts_box, "NSET": str(nset), "PFX": pfx,
           "PROFN": profn, "PCN": pcn, "ROUNDS": str(ints["rounds"]), "MARK": M["core_mark"], "SETSHA": setsha, "REFPKG": refpkg, "PROFSHA": profsha,
           "PCSHA": pcsha, "DRYVAR": M["dry_env"], "IN": M["in_dir"], "SETF": M["box_set_file"], "PACK": M["pack"], "RPL": M["replay"],
           "WLDIR": M["workload_dir"], "BUILD": M["build_dir"], "BIN": M["binary"], "CORE": core, "RX": rx, "STATE": sc.strip().rstrip(";"),
           "RPLN": os.path.basename(M["replay"]), "CTX": str(ints["max_context"]), "TRACE": M["trace"], "LEGTO": str(ints["leg_timeout_s"]), "LEGS": legtext}
    id_tmpl = ID_SH if jform == "ink_one1_g8k" else ONE_GATE_SH
    idtext = sub(id_tmpl, rep)
    fx = M.get("fields") or {}
    for k in ("item", "q", "step", "card"):
        if not isinstance(fx.get(k), str) or not fx[k]:
            raise Refused("forms: model %s fields.%s is missing" % (model, k))
    idf = {"name": idj, "folder": core, "item": fx["item"], "q": fx["q"], "type": "other", "card": fx["card"], "step": fx["step"],
           "text": "Onboarding identity job (onboard.py jobs, form %s) of model %s on %s, %d %s, steady form: the set file by hand (%d %s switches, sha256 %s) "
                   "against only %s + %s (the core sets the %d rows of %s, PC %s), %d alternations + ref (%s, the PKG of the set file). Pass: equal answers, "
                   "equal speed in the thermal band, [%s] records in prof legs only. %d legs"
                   % (jform, model, pkg, ints["max_context"], wl, nset, pfx, setsha, M["profile_env"], M["pc_env"], nset, profn, pckey, ints["rounds"], refpkg, M["core_mark"], len(legs)),
           "script": "%s/%s" % (core, ids), "args": [idj], "timeout": ints["id_timeout_s"]}
    try:
        LB, lbp = find_tool(F, "lever_batch", opt(a, "--lever-batch"), "steady_job")
        lbsha = sha16(rbytes(lbp))
    except Refused:
        if jform == "ink_one1_g8k" and opt(a, "--lever-batch"):
            raise
        LB, lbp, lbsha = _BuiltinSteady(), "builtin:steady_job", "builtin"
    if jform == "ink_one1_g8k":
        side = lambda extra: ('timeout -k 60 %d python3 -I -B "$RPL" "$SET" measure --side "BIN=%s PACK=$PACK --max-context %d %s%s" --round 1 --job "$JOB-$1" --out "$2"'
                              % (ints["leg_timeout_s"], "$STK" if extra == "stock" else "$NEW", ints["max_context"], "$PROF " if extra == "prof" else "", M["trace"]))
    else:
        side = lambda extra: ('env %s%s timeout -k 60 %d %s --model "$PACK" --model-facts "$FACTS" --max-context %d --check'
                              % ("$PROF " if extra == "prof" else "", M["trace"], ints["leg_timeout_s"], "$STK" if extra == "stock" else "$NEW", ints["max_context"]))
    sides = [{"name": "prof", "cmd": side("prof")}, {"name": "off", "cmd": side("off")}] + ([{"name": "stock", "cmd": side("stock")}] if stock else [])
    pair_kv = (" %s=$P/%s" % (pair_env, pair_name)) if (pair_env and pair_name) else ""
    vars_ = [["IN", M["in_dir"]], ["SETF", M["box_set_file"]], ["PACK", M["pack"]], ["FACTS", facts_box], ["RPL", "$IN/" + M["replay"]],
             ["SET", "$IN/%s/%s" % (M["workload_dir"], wl)], ["NEW", "$IN/%s/%s/%s" % (M["build_dir"], pkg, M["binary"])], ["P", core],
             ["PROF", '"%s=$P/%s %s=$P/%s%s"' % (M["profile_env"], profn, M["pc_env"], pcn, pair_kv)]] + ([["STK", "$IN/%s/%s/%s" % (M["build_dir"], stock, M["binary"])]] if stock else [])
    need_list = ["$NEW", "$SETF", "$PACK", "$P/" + profn, "$P/" + pcn] + (["$P/" + pair_name] if (pair_env and pair_name) else []) + (["$RPL", "$SET"] if jform == "ink_one1_g8k" else ["$FACTS"]) + (["$STK"] if stock else [])
    S = {"dry_env": M["dry_env"], "results": "$IN/results", "state_cmd": sc, "sides": sides, "control": "prof", "warmup": "prof", "rounds": ints["rounds"],
         "pause_s": 1, "vars": vars_, "need": need_list,
         "strings": [["$NEW", M["profile_env"]], ["$NEW", M["pc_env"]], ["$NEW", M["core_mark"]]], "set_file": "$SETF", "switch_rx": rx,
         "procs": [M["binary"]], "host_on": M.get("host_on"), "host_off": M.get("host_off"),
         "dry_note": "prof = only %s + %s%s, off = no switch%s" % (M["profile_env"], M["pc_env"], " + " + pair_env if pair_kv else "", ", stock = %s" % stock if stock else "")}
    try:
        btext, blegs, border = LB.steady_job(S, bss, "onboard.py jobs: the baseline of model %s on %s, lever_batch sha256 %s" % (model, pkg, lbsha))
    except Exception as e:                       # lever_batch.Refused
        raise Refused("lever_batch steady_job: %s" % e)
    ostr = LB.order_text(blegs); counted = sum(1 for l in blegs if l["counted"])
    bsf = {"name": bsj, "folder": core, "item": fx["item"], "q": fx["q"], "type": "other", "card": fx["card"], "step": fx["step"],
           "text": "Onboarding baseline (onboard.py jobs, form %s) of model %s on %s, %s at --max-context %d: 1 warm-up leg "
                   "not counted, then %d legs %s; prof = only %s + %s (%d rows of %s), off = no switch%s; %s on every leg; read, write, task "
                   "and the clock state of each leg; report only, it adopts nothing. Set file sha256 %s, PKG %s"
                   % (jform, model, pkg, wl, ints["max_context"], counted, ostr, M["profile_env"], M["pc_env"], nset, profn,
                      ", stock = %s" % stock if stock else "", M["trace"], setsha, refpkg),
           "script": "%s/%s" % (core, bss), "args": [bsj], "timeout": ints["base_timeout_s"]}
    steady = {"job": bsj, "script": bsf["script"], "legs": blegs, "order": border, "control": "prof", "row_file": M.get("row_file"), "metrics": M.get("metrics"),
              "gpu_glob": M.get("gpu_glob") or "*.env.gpu", "clock_tol_pct": 3.0, "busy_util_min": float(LB.BUSY_UTIL_MIN), "drift_tol_pct": None,
              "mem_tol_pct": 5.0, "order_form": "ABAB"}
    wlt = "%s measure at --max-context %d" % (wl, ints["max_context"])
    idp = pred_row(idj, "%s + %s (the profile of the one engine core)" % (M["profile_env"], M["pc_env"]), "%d %s: answers, read, write and task" % (ints["max_context"], wl),
                   [{"key": "off_tokens_agree_pct", "unit": "-", "value": None, "band": None},
                    {"key": "profile_tokens_agree_pct", "unit": "-", "value": None, "band": None},
                    {"key": "profile_set_count", "unit": "-", "value": nset, "band": [nset, nset], "source": "the %s switches of the set file sha256 %s" % (pfx, setsha)},
                    {"key": "task_change_pct", "unit": "pct", "value": None, "band": None}],
                   "%s, legs %s" % (wlt, " ".join(l for l, _ in legs)), "the hand legs of the same job: the set file %s by hand" % M["box_set_file"])
    bsp = pred_row(bsj, "none (baseline)", "%d %s: read, write, task" % (ints["max_context"], wl),
                   [{"key": k, "unit": u, "value": None, "band": None} for k, u in (("prof_task_ms", "ms"), ("prof_read_ms", "ms"), ("prof_write_ms", "ms"),
                                                                                     ("prof_against_off_task_pct", "pct"))],
                   "%s, 1 warm-up leg (not counted) + %d rounds, order %s, judged at equal clock" % (wlt, ints["rounds"], ostr), "side off of the same job: no switch")
    files = {ids: idtext, idj + ".fields.json": jdump(idf), idj + ".pred.template.jsonl": idp,
             bss: btext, bsj + ".fields.json": jdump(bsf), bsj + ".steady.json": jdump(steady), bsj + ".pred.template.jsonl": bsp}
    validate_generated_files(files)
    info = ["model %s, form %s; set %s sha256 %s: %d %s switches, PKG %s; profile %s sha256 %s; PC %s (%s) sha256 %s" % (model, jform, setfile, setsha, nset, pfx, refpkg, proff, profsha, pcf, pckey, pcsha),
            "identity job %s: %d legs (%s); baseline job %s: %d legs, order %s; lever_batch %s sha256 %s" % (idj, len(legs), " ".join(l for l, _ in legs), bsj, len(blegs), ostr, lbp, lbsha)]
    return files, info, (LB, M["dry_env"])


def cmd_jobs(a):
    out = need(a, "--out")[0]
    files, info, (LB, dryv) = make_jobs(a)
    os.makedirs(out, exist_ok=True)
    for name, t in files.items():
        p = os.path.join(out, name)
        if os.path.exists(p) and rbytes(p) != t.encode("utf-8") and "--force" not in a:
            raise Refused("%s exists with other bytes (--force to replace it)" % p)
    lines = list(info)
    for name in sorted(files):
        p = os.path.join(out, name); b = files[name].encode("utf-8")
        with open(p, "wb") as f:
            f.write(b)
        if name.endswith(".sh"):
            os.chmod(p, 0o755)
            faults, _w = LB.check_static(p, dryv)
            faults += LB.steady_form_faults(p)
            if faults:
                raise Refused("%s fails the static scan of lever_batch.py: %s" % (p, "; ".join(faults)))
        lines.append("wrote %s sha256 %s" % (p, sha16(b)))
    sys.stdout.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- calib S2 / S3 forms
CALIB_SH = r'''#!/bin/bash
# @SCRIPT@ - written by onboard.py @CMD@ (form @STEP@): @MODE@ calibration job (@JOB@).
set -u
JOB=${1:-@JOB@}; DRY=${@DRYVAR@:-0}
CALIB_SH=${CALIB_SH:-@CALIBSH@}
JL_DIR=${JL_DIR:-@JLDIR@}
LIBPIN=${LIBPIN:-$([ -f "$JL_DIR/JOBLIB.SHA256" ] && sha256sum < "$JL_DIR/JOBLIB.SHA256" | cut -c1-16 || echo "")}
[ -f "$CALIB_SH" ] || { echo "missing $CALIB_SH"; exit 3; }
KIT=${CALIB_KIT:-$HOME/bench/suite/tools}
if [ "$DRY" = 1 ] && [ ! -x "$KIT/machine_probe.sh" ]; then
  echo "DRY  G0: joblib $JL_DIR pin $LIBPIN; one_calib.sh @MODE@ tag=@TAG@ (box machine_probe.sh not on host)"
  echo "DRY  start: probes @PROBES@"
  echo "DRY  end: one_calib.py writes @OUTFILE@; exit 0"
  exit 0
fi
exec env @DRYVAR@="$DRY" JL_DIR="$JL_DIR" bash "$CALIB_SH" "$JOB" "@MODE@" "@TAG@" "$LIBPIN"
'''


def _write_dir_files(out, files, force):
    os.makedirs(out, exist_ok=True)
    for name, t in files.items():
        p = os.path.join(out, name)
        if os.path.exists(p) and rbytes(p) != t.encode("utf-8") and not force:
            raise Refused("%s exists with other bytes (--force to replace it)" % p)
    written = []
    for name in sorted(files):
        p = os.path.join(out, name)
        b = files[name].encode("utf-8")
        with open(p, "wb") as f:
            f.write(b)
        if name.endswith(".sh"):
            os.chmod(p, 0o755)
        written.append("wrote %s sha256 %s" % (p, sha16(b)))
    return written


def _emit_calib_form(F, step_key, cmd_name, pc_key, tag, out, records, job_override, force):
    cf = (F.get("calib_forms") or {}).get(step_key)
    if not isinstance(cf, dict):
        raise Refused("onboard-forms has no calib_forms.%s" % step_key)
    mode = cf["mode"]
    dryv = cf.get("dry_env", "INK_DRY")
    cal_sh = os.path.normpath(os.path.join(HERE, cf["script"]))
    cal_py = os.path.normpath(os.path.join(HERE, cf["writer"]))
    if not os.path.isfile(cal_sh) or not os.path.isfile(cal_py):
        raise Refused("missing calibration script %s or writer %s" % (cal_sh, cal_py))
    slug = (pc_key if mode == "pc" else tag).replace("-", "_")
    job = job_override or ("%s-%s-1" % (cf["job_prefix"], pc_key if mode == "pc" else tag))
    if not NAME_RX.match(job) or not ARG_RX.match(job):
        raise Refused("job name %r is invalid" % job)
    script_name = "one_calib_%s_%s.sh" % (mode, slug)
    jl_dir = os.path.join(HERE, "joblib")
    probes_s = ",".join(cf.get("probes") or [])
    out_pat = ("pc-%s.txt" % pc_key) if mode == "pc" else ("pair-%s-%s.txt" % (pc_key, tag))
    script_txt = sub(CALIB_SH, {"SCRIPT": script_name, "CMD": cmd_name, "STEP": step_key.upper(),
                                "MODE": mode, "JOB": job, "TAG": tag, "DRYVAR": dryv, "CALIBSH": cal_sh,
                                "JLDIR": jl_dir, "PROBES": probes_s, "OUTFILE": out_pat})
    fx = dict(cf["fields"])
    core_dir = fx.get("folder", "/data/apps/inkling2/one").rstrip("/")
    fj = {"folder": core_dir, "item": fx["item"], "q": fx["q"], "type": fx["type"], "card": fx["card"],
          "step": fx["step"], "script": fx["script"], "measure": fx["measure"], "name": job,
          "pred": "%s/ONE-PREDICTION.jsonl#pred:%s:1" % (core_dir, job),
          "args": ["%s/%s" % (core_dir, script_name), job, mode, tag], "timeout": int(fx["timeout"])}
    pred = pred_row(job, "%s calibration (%s)" % (step_key.upper(), mode), "%s probes: %s" % (mode, ",".join(cf.get("probes") or [])),
                    [{"key": "calib_%s_values" % mode, "unit": "count", "value": None, "band": None}],
                    "one_calib.sh %s tag=%s on pc=%s" % (mode, tag, pc_key), "none (calibration probe)")
    files = {script_name: script_txt, job + ".fields.json": jdump(fj), job + ".pred.template.jsonl": pred}
    validate_generated_files(files)
    lines = _write_dir_files(out, files, force)
    if records:
        if not os.path.isdir(records):
            raise Refused("--records %s is not a folder" % records)
        wargs = [sys.executable, "-I", "-B", cal_py, mode] + ([tag] if mode == "pair" else []) + [records, out, "--job", job]
        p = subprocess.run(wargs, capture_output=True, text=True)
        if p.returncode != 0:
            raise Refused("one_calib.py %s failed (rc %d): %s" % (mode, p.returncode, (p.stdout + p.stderr).strip()))
        if p.stdout.strip():
            lines.append(p.stdout.strip())
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


def cmd_calib_pc(a):
    key, out = need(a, "--pc-key", "--out")
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", key):
        raise Refused("--pc-key %r: lower case letters, digits, . and - only" % key)
    F = load_forms(opt(a, "--forms", FORMS))
    return _emit_calib_form(F, "s2", "calib-pc", key, "-", out, opt(a, "--records"), opt(a, "--job"), "--force" in a)


def cmd_calib_pair(a):
    key, out = need(a, "--pc-key", "--out")
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", key):
        raise Refused("--pc-key %r: lower case letters, digits, . and - only" % key)
    F = load_forms(opt(a, "--forms", FORMS))
    facts_p = opt(a, "--facts")
    model_arg = opt(a, "--model")
    if not model_arg and not facts_p:
        raise Refused("calib-pair needs --model or --facts")
    model, M, _ = resolve_model(F, model_arg, facts_p)
    tag = opt(a, "--tag") or M.get("calib_tag") or re.sub(r"[^a-z0-9-]+", "-", model.lower()).strip("-") or "one"
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", tag):
        raise Refused("--tag %r: lower case letters, digits and - only" % tag)
    return _emit_calib_form(F, "s3", "calib-pair", key, tag, out, opt(a, "--records"), opt(a, "--job"), "--force" in a)


# ---------------------------------------------------------------- plan
def cmd_plan_steps(a):
    F = load_forms(opt(a, "--forms", FORMS))
    facts_p = opt(a, "--facts")
    model_arg = opt(a, "--model")
    model, M = (None, None)
    if model_arg or facts_p:
        model, M, _ = resolve_model(F, model_arg, facts_p)
    mark = {"tool": "T", "elsewhere": "E", "manual": "M"}
    out, manual, n = ["onboard plan (%s%s): T = a tool of onboard.py, E = a tool elsewhere, M = a manual act" % (F["form"], ", model %s" % model if model else "")], [], {"T": 0, "E": 0, "M": 0}
    for s in F.get("steps") or []:
        k = mark.get(s.get("kind"))
        if k is None:
            raise Refused("forms: step %s kind %r" % (s.get("id"), s.get("kind")))
        why = s.get("why")
        if s.get("needs_form") and M is not None and M.get("job_form") is None:
            k, why = "M", M.get("why_no_form") or "no job form for this model"
        if s.get("needs_kt_adapter") and (M is None or not M.get("kt_adapter")):
            k, why = "M", s.get("why") or "no kt adapter for this model"
        elif s.get("needs_kt_adapter"):
            s = dict(s, how=s["how"].replace("KT_ADAPTER", M["kt_adapter"]))
        if k == "M" and not why:
            raise Refused("forms: manual step %s has no reason" % s.get("id"))
        n[k] += 1
        out.append("%-4s %s  %s | %s | %s" % (s["id"], k, s["step"], why if k == "M" else s.get("how"), s.get("record")))
        if k == "M":
            manual.append("%d. %s %s: %s (%s)" % (len(manual) + 1, s["id"], s["step"], why, s.get("record")))
    out.append("remaining manual acts, in order (the reason each is not a tool yet):")
    out += ["  " + m for m in manual]
    out.append("onboard plan: %d steps, %d tools of onboard.py, %d tools elsewhere, %d manual acts" % (sum(n.values()), n["T"], n["E"], n["M"]))
    sys.stdout.write("\n".join(out) + "\n")


def cmd_plan(a):
    """plan [--model M] [--facts FILE] [--forms F]: the old step list. plan (--model M | --facts FILE) --pc K [--start FILE] [--forms F]: the start procedure S0 to S8."""
    pc = opt(a, "--pc")
    if pc is None:
        return cmd_plan_steps(a)
    facts_p = opt(a, "--facts")
    model_arg = opt(a, "--model")
    if model_arg is None and facts_p is None:
        raise Refused("plan --pc needs --model or --facts")
    F = load_forms(opt(a, "--forms", FORMS))
    model, M, _ = resolve_model(F, model_arg, facts_p)
    for k, v in (("model", model), ("pc", pc)):
        if not NAME_RX.match(v):
            raise Refused("%s key %r is not a plain name" % (k, v))
    try:
        S = json.loads(rbytes(opt(a, "--start", os.path.join(DATA, "onboard-start.json"))).decode("utf-8"))
    except ValueError as e:
        raise Refused("the start file is not JSON (%s)" % e)
    if S.get("form") != "onboard-start-1":
        raise Refused("the start file is not form onboard-start-1")
    out, hand, owed = ["onboard plan start (model %s, PC %s): the fixed order of a new pilot, plan 1.7" % (model, pc)], 0, []
    for s in S["steps"]:
        for k in ("id", "act", "record", "done", "tool", "tool_state"):
            if not s.get(k):
                raise Refused("start file: step %s has no %s" % (s.get("id"), k))
        if s["tool"].strip() in ("-", "manual"):
            hand += 1
        key = s.get("owed_unless_model_key") or s.get("owed_unless_tool")
        has_tool = bool((M or {}).get(key) or (F.get("tools") or {}).get(key)) if key else True
        if s["tool_state"].startswith("owed") or not has_tool:
            owed.append(s["id"])
        f = lambda t: t.replace("{model}", model).replace("{pc}", pc)
        out.append("%s [%s] %s | record: %s | done: %s | tool: %s (%s)" % (s["id"], s["n"], s["act"], f(s["record"]), f(s["done"]), f(s["tool"]), s["tool_state"]))
    out.append("rule: " + S["order_rule"])
    out.append("onboard plan start: %d steps, %d hand steps of file making, %d owed (NOT DONE: %s); E14 %s" % (len(S["steps"]), hand, len(owed), ", ".join(owed) or "none", "FAIL" if owed else "ok"))
    sys.stdout.write("\n".join(out) + "\n")
    step_args = ["--model", model] + (["--facts", facts_p] if facts_p else []) + (["--forms", opt(a, "--forms")] if opt(a, "--forms") else [])
    cmd_plan_steps(step_args)
    return 1 if (owed or hand) else 0


# ---------------------------------------------------------------- dry onboarding
def cmd_dry(a):
    """End-to-end DRY onboarding of a model family on host (no box, no card, family from facts/GGUF)."""
    t0 = time.monotonic()
    pc_key, out = need(a, "--pc-key", "--out")
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", pc_key):
        raise Refused("--pc-key %r: lower case letters, digits, . and - only" % pc_key)
    ggufs = opts(a, "--gguf")
    facts_in = opt(a, "--facts")
    if not ggufs and not facts_in:
        raise Refused("dry needs --gguf or --facts")
    forms_p = opt(a, "--forms", FORMS)
    start_p = opt(a, "--start", os.path.join(DATA, "onboard-start.json"))
    F = load_forms(forms_p)
    os.makedirs(out, exist_ok=True)
    facts_out = os.path.join(out, "model-facts.txt")
    if ggufs:
        s1_path = os.path.join(HERE, "s1_model_facts.py")
        mtag = opt(a, "--model") or "dry"
        p = subprocess.run([sys.executable, "-I", "-B", s1_path, "parse"] + [x for g in ggufs for x in ("--gguf", g)] + ["--model", mtag, "--forms", forms_p, "--out", facts_out],
                           capture_output=True, text=True)
        if p.returncode != 0:
            raise Refused("S1 parse failed: %s" % p.stderr.strip())
    else:
        open(facts_out, "wb").write(rbytes(facts_in))
    model, M, _kv = resolve_model(F, opt(a, "--model"), facts_out)
    records = opt(a, "--records")
    s2_dir, s3_dir, jobs_dir = os.path.join(out, "s2"), os.path.join(out, "s3"), os.path.join(out, "jobs")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cmd_calib_pc(["--pc-key", pc_key, "--out", s2_dir, "--forms", forms_p, "--force"] + (["--records", records] if records else []))
        cmd_calib_pair(["--facts", facts_out, "--model", model, "--pc-key", pc_key, "--out", s3_dir, "--forms", forms_p, "--force"] + (["--records", records] if records else []))
    for d, cf_key in ((s2_dir, "s2"), (s3_dir, "s3")):
        cf_dry = ((F.get("calib_forms") or {}).get(cf_key) or {}).get("dry_env", "INK_DRY")
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".sh"):
                sp = os.path.join(d, fn)
                for cmd in (["bash", "-n", sp], ["env", "%s=1" % cf_dry, "bash", sp]):
                    r = subprocess.run(cmd, capture_output=True, text=True)
                    if r.returncode != 0:
                        raise Refused("dry check failed on %s: %s" % (sp, r.stdout + r.stderr))
    pc_file = opt(a, "--pc") or os.path.join(out, "pc.txt")
    if not opt(a, "--pc"):
        s2_pc = next((os.path.join(s2_dir, f) for f in os.listdir(s2_dir) if f.startswith("pc-") and f.endswith(".txt")), None)
        if s2_pc:
            txt = rbytes(s2_pc).decode("utf-8", "replace")
            if ("\npc_key %s\n" % pc_key) not in ("\n" + txt):
                txt = txt.rstrip("\n") + "\npc_key %s\n" % pc_key
            open(pc_file, "w", encoding="utf-8", newline="\n").write(txt)
        else:
            open(pc_file, "w", encoding="utf-8", newline="\n").write("pc_key %s\npc.gpu.0.vram_mib 16384\n" % pc_key)
    s3_pair = next((os.path.join(s3_dir, f) for f in sorted(os.listdir(s3_dir)) if f.startswith("pair-") and f.endswith(".txt")), None)
    set_file = os.path.join(out, "set.env")
    pkg = opt(a, "--pkg", "%s-dry-pkg" % M["prefix"])
    pfx = M["switch_prefix"]
    open(set_file, "w", encoding="utf-8", newline="\n").write("PKG=%s\n%sTRACE=1\n" % (pkg, pfx))
    prof_file = os.path.join(out, "profile.txt")
    open(prof_file, "w", encoding="utf-8", newline="\n").write("FORM|one-profile-1\nFAMILY|dry|m.num_hidden_layers>0\n")
    with contextlib.redirect_stdout(buf):
        cmd_profile([set_file, "--prefix", pfx, "--cond", "family=dry", "--into", prof_file, "--out", prof_file])
        cmd_jobs(["--facts", facts_out, "--model", model, "--pkg", pkg, "--set-file", set_file, "--workload", opt(a, "--workload", "rt8k-v1"),
                  "--tag", opt(a, "--tag", "dry1"), "--profile", prof_file, "--pc", pc_file, "--forms", forms_p, "--out", jobs_dir, "--force"]
                 + (["--pair", s3_pair] if s3_pair else []))
    for fn in sorted(os.listdir(jobs_dir)):
        if fn.endswith(".sh"):
            sp = os.path.join(jobs_dir, fn)
            dryv = M["dry_env"]
            for cmd in (["bash", "-n", sp], ["env", "%s=1" % dryv, "bash", sp, "dry-job"]):
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    raise Refused("dry job script failed %s: %s" % (sp, r.stdout + r.stderr))
    with contextlib.redirect_stdout(buf):
        rc_p = cmd_plan(["--facts", facts_out, "--model", model, "--pc", pc_key, "--forms", forms_p, "--start", start_p])
    if rc_p != 0:
        raise Refused("plan exited %d (owed steps remain)" % rc_p)
    dt = time.monotonic() - t0
    sys.stdout.write("ONBOARD DRY PASS family=%s pc=%s elapsed_s=%.3f out=%s\n" % (model, pc_key, dt, out))
    return 0


def main(argv):
    try:
        sys.stdout.reconfigure(newline="\n")
    except AttributeError:
        pass
    cmds = {"pc": cmd_pc, "profile": cmd_profile, "jobs": cmd_jobs, "calib-pc": cmd_calib_pc,
            "calib-pair": cmd_calib_pair, "plan": cmd_plan, "dry": cmd_dry}
    if not argv or argv[0] not in cmds:
        sys.stdout.write(__doc__)
        return 2
    try:
        return cmds[argv[0]](argv[1:]) or 0
    except Refused as e:
        sys.stderr.write("onboard.py %s: REFUSED: %s\n" % (argv[0], e))
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
