#!/usr/bin/env python3
"""kitab_dspark_probe.py - KITAB probe and scorer for DeepSeek ONE-loop ParkStore write+restore. ASD-STE100.

Subcommands:
  plan       Print the smoke plan (DRY=1 safe, exit 0) and exit 0.
  preflight  Check whether the target binary, pair file, and env can run ParkStore (exit 0 ready, 2 blocked).
  score      Score a finished run pair (cold vs warm/restored) on W > 0, G > 0, and token key equality.
"""
import argparse
import json
import os
import re
import sys

RX_WRITTEN = re.compile(r"written to the conversation cache \(([^;]+);\s*[\d.]+ MiB")
RX_READ = re.compile(r"read from the conversation cache \(([\d.]+) MiB")


def _read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _read_jsonl(path):
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))
    except (OSError, ValueError):
        return []
    return rows


def _answer_keys(reqs):
    keys = []
    for q in reqs:
        keys.append({
            "n": q.get("n"),
            "finish": q.get("finish"),
            "answer_tokens": q.get("answer_tokens"),
            "content": q.get("content") if "content" in q else q.get("text"),
        })
    return keys


def cmd_plan(args):
    print("DRY  dspark-probe: pkg=%s pfx_disk=%s slot_keep=%s" % (args.pkg, args.pfx_disk, args.slot_keep))
    print("DRY  run 1 (cold write): STRATA_DS4_SLOT_KEEP=%s STRATA_ONE_PFX_DISK=%s u0ds_tee -> write cache files (expect W > 0)" % (
        args.slot_keep, args.pfx_disk))
    print("DRY  run 2 (warm restore): STRATA_DS4_SLOT_KEEP=%s STRATA_ONE_PFX_DISK=%s u0ds_tee -> restore from cache (expect G > 0, keys equal run 1)" % (
        args.slot_keep, args.pfx_disk))
    print("DRY  note: run preflight with the target main, family and pair file before card dispatch")
    return 0


def cmd_preflight(args):
    blockers = []
    if args.slot_keep != "1":
        blockers.append("STRATA_DS4_SLOT_KEEP=%s (need 1)" % args.slot_keep)
    if not args.pfx_disk or args.pfx_disk == "0" or not os.path.isabs(args.pfx_disk):
        blockers.append("STRATA_ONE_PFX_DISK=%r (need absolute folder)" % args.pfx_disk)

    def supplied(flag, path):
        if path is None:
            return None
        if not os.path.isfile(path):
            blockers.append("missing input: %s %r" % (flag, path))
            return None
        content = _read_text(path)
        if not content.strip():
            blockers.append("unreadable or empty input: %s %r" % (flag, path))
            return None
        return content

    src = supplied("--ds-main", args.ds_main)
    if src is not None:
        if 'on("STRATA_DS4_SLOT_KEEP")' in src:
            blockers.append("ds4_main.cpp one_loop_refusal refuses STRATA_DS4_SLOT_KEEP")
        if "conv_disk_dir()" in src and "one_loop_refusal" in src:
            blockers.append("ds4_main.cpp one_loop_refusal refuses STRATA_ONE_PFX_DISK")

    fsrc = supplied("--ds-family", args.ds_family)
    if fsrc is not None:
        # This is a source check, not proof of execution. Ignore inactive
        # examples in comments and literals, including continued line comments.
        code = re.sub(r'//[^\n]*|/\*.*?(?:\*/|\Z)|"(?:\\.|[^"\\])*"|'
                      r"'(?:\\.|[^'\\])*'", " ", re.sub(r"\\\r?\n", "", fsrc), flags=re.S)
        missing = [name for name in ("slot_save", "slot_load")
                   if not re.search(r"->\s*" + name + r"\s*\(", code)]
        if '"checkpoint_tag"' in fsrc and "slot_save" in missing:
            blockers.append("ds4_family.hpp exports 8-byte checkpoint_tag instead of slot_save/slot_load ParkPort")
        elif missing:
            blockers.append("ds4_family.hpp lacks " + ", ".join(missing))

    psrc = supplied("--pair-file", args.pair_file)
    if psrc is not None:
        caps = [row[1:] for line in psrc.splitlines()
                if (row := line.partition("#")[0].split()) and row[0] == "pair.park.cap_mib"]
        if len(caps) != 1 or len(caps[0]) != 1 or not re.fullmatch(r"[1-9][0-9]*", caps[0][0]):
            blockers.append("pair file needs one positive pair.park.cap_mib")

    out = {"ready": len(blockers) == 0, "blockers": blockers}
    print(json.dumps(out, sort_keys=True))
    return 0 if out["ready"] else 2


def cmd_score(args):
    cold_reqs = _read_jsonl(os.path.join(args.cold_dir, "requests.jsonl"))
    warm_reqs = _read_jsonl(os.path.join(args.warm_dir, "requests.jsonl"))
    cold_store = _read_json(os.path.join(args.cold_dir, "store_end.json")) or {}
    warm_log = _read_text(os.path.join(args.warm_dir, "engine.log"))
    cold_log = _read_text(os.path.join(args.cold_dir, "engine.log"))

    w_bytes = int(cold_store.get("store_bytes") or 0)
    w_files = int(cold_store.get("store_files") or 0)
    w_logs = len(RX_WRITTEN.findall(cold_log))

    warm_store = _read_json(os.path.join(args.warm_dir, "store_end.json")) or {}
    g_logs = RX_READ.findall(warm_log)
    g_bytes = int(warm_store.get("restored_bytes") or 0)
    if g_bytes == 0 and g_logs:
        g_bytes = max(1, round(float(g_logs[0]) * 1048576.0))

    k_cold = _answer_keys(cold_reqs)
    k_warm = _answer_keys(warm_reqs)
    keys_equal = bool(k_cold) and k_cold == k_warm

    failures = []
    if w_bytes <= 0 or w_files <= 0:
        failures.append("write W=%d store_files=%d (need > 0)" % (w_bytes, w_files))
    if g_bytes <= 0 and not g_logs:
        failures.append("restore G=%d read_logs=%d (need > 0)" % (g_bytes, len(g_logs)))
    if not keys_equal:
        failures.append("keys differ or requests missing (cold=%d warm=%d)" % (len(k_cold), len(k_warm)))

    verdict = {
        "pass": len(failures) == 0,
        "W_bytes": w_bytes,
        "W_files": w_files,
        "W_log_hits": w_logs,
        "G_bytes": g_bytes,
        "G_log_hits": len(g_logs),
        "keys_equal": keys_equal,
        "failures": failures,
    }
    print(json.dumps(verdict, sort_keys=True))
    return 0 if verdict["pass"] else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--pkg", default="dsv41-one-y-int18")
    p_plan.add_argument("--pfx-disk", default="/data/apps/one-engine/kitab-dspark/pfx-disk")
    p_plan.add_argument("--slot-keep", default="1")
    p_plan.set_defaults(fn=cmd_plan)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--pfx-disk", default="")
    p_pre.add_argument("--slot-keep", default="0")
    p_pre.add_argument("--ds-main")
    p_pre.add_argument("--ds-family")
    p_pre.add_argument("--pair-file")
    p_pre.set_defaults(fn=cmd_preflight)

    p_sc = sub.add_parser("score")
    p_sc.add_argument("--cold-dir", required=True)
    p_sc.add_argument("--warm-dir", required=True)
    p_sc.set_defaults(fn=cmd_score)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
