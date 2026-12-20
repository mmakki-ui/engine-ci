#!/usr/bin/env python3
"""HTTP client and supervisor runner for HS-KIT-SUP (Job 5: Qwen4 <-> Inkling2).

Calls tools/one/joblib/one/one_swap_driver.py for shared plan/path/sha/pc helpers
and adds only the HTTP supervisor lifecycle and Job 5 stream/swap checks.
ASD-STE100 clean.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
JL_DIR = HERE.parent
ONE_DIR = JL_DIR / "one"
REPO_ROOT = JL_DIR.parent.parent.parent

if str(ONE_DIR) not in sys.path:
    sys.path.insert(0, str(ONE_DIR))

import one_swap_driver as osd  # noqa: E402

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _walk_unverified(obj: Any, path: str = "") -> list[str]:
    """Return dotted paths whose string value contains UNVERIFIED."""
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(_walk_unverified(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_walk_unverified(v, f"{path}[{i}]"))
    elif isinstance(obj, str) and "UNVERIFIED" in obj:
        hits.append(f"{path}={obj}")
    return hits


def _fill_obj(plan: dict[str, Any], obj: Any) -> Any:
    """Recursively expand one_swap_driver placeholders in strings."""
    if isinstance(obj, str):
        return osd.fill(plan, obj) if "root" in plan else obj
    if isinstance(obj, list):
        return [_fill_obj(plan, x) for x in obj]
    if isinstance(obj, dict):
        return {k: _fill_obj(plan, v) for k, v in obj.items()}
    return obj


def _validate_sup_side(side: dict[str, Any], label: str) -> list[str]:
    """Validate one supervisor engine side block."""
    errs: list[str] = []
    for req in ("tag", "bin", "bin_sha256", "model_id", "family", "files"):
        if not side.get(req):
            errs.append(f"{label}.{req}: missing")
    bsha = str(side.get("bin_sha256", "")).lower()
    if bsha and not HEX64_RE.match(bsha):
        errs.append(f"{label}.bin_sha256: invalid sha256 ({bsha})")
    # F4 guard: STRATA_NO_PRESET=1 required and reject incompatible flags
    env = side.get("env")
    if not isinstance(env, dict) or str(env.get("STRATA_NO_PRESET", "")) != "1":
        errs.append(f"{label}.env.STRATA_NO_PRESET: must be 1 (F4)")
    for bad_flag in ("--kv-resident", "--batch", "--vision"):
        if bad_flag in (side.get("extra_args") or []):
            errs.append(f"{label}.extra_args: forbidden flag {bad_flag} (F4)")
    # F1 guard: qwen4 with mtp-q4 drafter must pin sampling.temperature=0.0
    if label.startswith("qwen4"):
        sampling = side.get("sampling")
        if not isinstance(sampling, dict):
            errs.append(f"{label}.sampling: missing (F1 requires temperature=0.0)")
        else:
            temp = sampling.get("temperature")
            if temp is None or isinstance(temp, bool):
                errs.append(f"{label}.sampling.temperature: missing (F1)")
            else:
                try:
                    if float(temp) != 0.0:
                        errs.append(f"{label}.sampling.temperature: must be 0.0 (F1)")
                except (TypeError, ValueError):
                    errs.append(f"{label}.sampling.temperature: non-numeric ({temp}) (F1)")
    # F5 guard: real qwen4 GGUF mode requires an explicit tokenizer folder
    if label.startswith("qwen4") and not side.get("native_spec") and not side.get("tokenizer"):
        errs.append(f"{label}.tokenizer: missing for real GGUF mode (F5)")
    files = side.get("files") or []
    if not isinstance(files, list) or not files:
        errs.append(f"{label}.files: must be a non-empty list")
    else:
        for i, fentry in enumerate(files):
            fpath = fentry.get("path", "")
            fsha = str(fentry.get("sha256", "")).lower()
            if not fpath:
                errs.append(f"{label}.files[{i}].path: missing")
            if not HEX64_RE.match(fsha):
                errs.append(f"{label}.files[{i}].sha256: invalid sha256 ({fsha})")
    return errs


def cmd_check(plan_path: str) -> int:
    """Validate swap-sup plan JSON and delegate shared checks to one_swap_driver."""
    try:
        plan = osd.load(plan_path)
    except Exception as exc:
        print(f"REFUSED: cannot load {plan_path}: {exc}", file=sys.stderr)
        return 2

    bad = _walk_unverified(plan)
    if bad:
        print(f"REFUSED: unverified entries in {plan_path}: {', '.join(bad)}", file=sys.stderr)
        return 2

    errs: list[str] = []
    if plan.get("form") == "one-swap-1" and "root" in plan and "engine" in plan:
        try:
            errs.extend(osd.check(plan_path))
        except SystemExit as exc:
            if exc.code:
                return int(exc.code)
        except Exception as exc:
            errs.append(f"one_swap_driver.check: {exc}")

    for side in ("qwen4", "inkling2"):
        if side not in plan or not isinstance(plan[side], dict):
            errs.append(f"missing object section '{side}'")
        else:
            errs.extend(_validate_sup_side(plan[side], side))

    if "qwen4_return" in plan and isinstance(plan["qwen4_return"], dict):
        errs.extend(_validate_sup_side(plan["qwen4_return"], "qwen4_return"))

    if not isinstance(plan.get("server"), dict):
        errs.append("missing object section 'server'")

    if errs:
        for e in errs:
            print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    print(f"OK: {plan_path} valid for HS-KIT-SUP (qwen4 + inkling2)")
    return 0


def cmd_get(plan_path: str, key: str) -> int:
    """Resolve dotted key from plan, expanding {root}/{job}/{file:...} via osd.fill."""
    plan = osd.load(plan_path)
    cur: Any = plan
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            if "root" in plan:
                return int(osd.get(plan_path, key))
            print(f"ERROR: key not found: {key}", file=sys.stderr)
            return 2
    out = _fill_obj(plan, cur)
    if isinstance(out, (dict, list)):
        print(json.dumps(out))
    else:
        print(out)
    return 0


def cmd_plan(plan_path: str) -> int:
    """Print deterministic Job 5 plan summary and estimated card duration."""
    rc = cmd_check(plan_path)
    if rc != 0:
        return rc
    plan = _fill_obj(osd.load(plan_path), osd.load(plan_path))
    q4 = plan["qwen4"]
    ink = plan["inkling2"]
    print(f"job_id: {plan.get('job_id', 'hs-sup-5')}")
    print(f"card_min_est: {plan.get('card_min_est', '3 to 4 min (ESTIMATE)')}")
    print(f"qwen4: tag={q4['tag']} bin={q4['bin']} sha={q4['bin_sha256'][:16]} files={len(q4['files'])}")
    print(f"inkling2: tag={ink['tag']} bin={ink['bin']} sha={ink['bin_sha256'][:16]} files={len(ink['files'])}")
    if plan.get("form") == "one-swap-1" and "root" in plan and "engine" in plan:
        osd.dry_plan(plan_path)
    return 0


def _pick_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _side_to_server_cfg(plan: dict[str, Any], side: dict[str, Any]) -> dict[str, Any]:
    """Translate plan side block into terminal/serve/server.py strata engine config JSON."""
    s_filled = _fill_obj(plan, side)
    env_map: dict[str, str] = {"STRATA_NO_PRESET": "1"}
    raw_env = s_filled.get("env") or {}
    if isinstance(raw_env, dict):
        for k, v in raw_env.items():
            env_map[str(k)] = str(v)
    if s_filled.get("ld_library_path"):
        cur_ld = env_map.get("LD_LIBRARY_PATH", "")
        add_ld = str(s_filled["ld_library_path"])
        env_map["LD_LIBRARY_PATH"] = f"{add_ld}:{cur_ld}" if cur_ld else add_ld

    cfg: dict[str, Any] = {
        "exe": str(s_filled["bin"]),
        "args": [str(a) for a in (s_filled.get("extra_args") or [])],
        "model": str(s_filled["model_id"]),
        "model_name": str(s_filled["model_id"]),
        "family": str(s_filled["family"]),
        "env": env_map,
    }
    if s_filled.get("arch"):
        cfg["arch"] = str(s_filled["arch"])
    if s_filled.get("tokenizer"):
        cfg["tokenizer"] = str(s_filled["tokenizer"])
    if s_filled.get("sampling"):
        cfg["sampling"] = dict(s_filled["sampling"])
    return cfg


def _swap_payload_for_side(plan: dict[str, Any], side: dict[str, Any], cfg_path: Path, swap_id: str, wait: bool) -> dict[str, Any]:
    """Build POST /v1/admin/swap-model body supporting single or multi-shard targets."""
    s_filled = _fill_obj(plan, side)
    files = s_filled["files"]
    if len(files) == 1:
        path_val: Any = str(files[0]["path"])
        sha_val: Any = str(files[0]["sha256"]).lower()
    else:
        path_val = [str(f["path"]) for f in files]
        sha_val = [str(f["sha256"]).lower() for f in files]
    return {
        "path": path_val,
        "sha256": sha_val,
        "config": str(cfg_path),
        "wait": bool(wait),
        "id": swap_id,
    }


def _http_json(
    host: str, port: int, method: str, path: str,
    body: dict[str, Any] | None = None, timeout_s: float = 120.0,
    *, post_trace: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        headers = {}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(payload))
        conn.request(method, path, body=payload, headers=headers)
        if post_trace is not None:
            post_trace["sent_ts"] = time.monotonic()
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            data = {"raw": raw}
        return resp.status, data
    finally:
        conn.close()


def _stream_chat(
    host: str,
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
    enable_thinking: bool | None,
    timeout_s: float,
    first_chunk_evt: threading.Event | None = None,
) -> dict[str, Any]:
    """Send streaming /v1/chat/completions request and collect SSE content, reasoning, keepalives."""
    req_body: dict[str, Any] = {
        "model": model,
        "stream": True,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if enable_thinking is not None:
        req_body["enable_thinking"] = bool(enable_thinking)
        req_body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
        req_body["reasoning_effort"] = "high" if enable_thinking else "none"

    raw_bytes = json.dumps(req_body).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    res: dict[str, Any] = {
        "http_status": 0,
        "done": False,
        "keepalives": 0,
        "data_chunks": 0,
        "content": "",
        "reasoning": "",
        "finish_reason": None,
        "error": None,
        "first_chunk_ts": None,
        "done_ts": None,
    }
    buf = ""
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=raw_bytes,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(raw_bytes)),
            },
        )
        resp = conn.getresponse()
        res["http_status"] = resp.status
        if resp.status != 200:
            res["error"] = resp.read().decode("utf-8", errors="replace")
            if first_chunk_evt is not None:
                first_chunk_evt.set()
            return res

        while True:
            chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
            if not chunk:
                break
            # Events in the same read arrived together, even if the POST thread
            # runs between parsing the first event and the terminal event.
            chunk_ts = time.monotonic()
            buf += chunk.decode("utf-8", errors="replace")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                line = line.rstrip("\r")
                if not line:
                    continue
                if line.startswith(":"):
                    if "keep-alive" in line or "keepalive" in line:
                        res["keepalives"] += 1
                    continue
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    res["done"] = True
                    if res["done_ts"] is None:
                        res["done_ts"] = chunk_ts
                    continue
                try:
                    ev = json.loads(payload_str)
                except json.JSONDecodeError as exc:
                    res["error"] = f"bad SSE JSON: {exc}"
                    continue
                res["data_chunks"] += 1
                if res["first_chunk_ts"] is None:
                    res["first_chunk_ts"] = chunk_ts
                    if first_chunk_evt is not None:
                        first_chunk_evt.set()
                if isinstance(ev, dict) and "error" in ev:
                    res["error"] = str(ev["error"])
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if isinstance(delta.get("content"), str):
                        res["content"] += delta["content"]
                    if isinstance(delta.get("reasoning_content"), str):
                        res["reasoning"] += delta["reasoning_content"]
                    if choices[0].get("finish_reason"):
                        res.setdefault("finish_ts", chunk_ts)
                        res["finish_reason"] = choices[0]["finish_reason"]
        return res
    except Exception as exc:
        res["error"] = f"stream exception: {exc}"
        if first_chunk_evt is not None:
            first_chunk_evt.set()
        return res
    finally:
        conn.close()


def _wait_server_ready(host: str, port: int, ready_file: Path, proc: subprocess.Popen[str], timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with rc={proc.returncode}")
        if ready_file.is_file():
            try:
                st, data = _http_json(host, port, "GET", "/v1/status", timeout_s=5.0)
                if st == 200 and data.get("model"):
                    return data
            except Exception:
                pass
        time.sleep(0.15)
    raise TimeoutError(f"server did not become ready within {timeout_s}s")


def _wait_swap_idle(host: str, port: int, timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        st, data = _http_json(host, port, "GET", "/v1/admin/swap-status", timeout_s=10.0)
        if st == 200:
            last = data
            if data.get("state") == "idle":
                return data
        time.sleep(0.2)
    raise TimeoutError(f"swap did not return to idle within {timeout_s}s: last={last}")


def _wait_for_stream(started: threading.Event, thread: threading.Thread, timeout_s: float) -> bool:
    # A completed request can leave the first-chunk event set.
    return started.wait(timeout=min(timeout_s, 60.0)) and thread.is_alive()


def _find_leaked_pids(marker: str) -> list[int] | None:
    """Scan process table for any leftover child processes referencing our run directory."""
    my_pid = os.getpid()
    leaks: list[int] = []
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,ppid=,args="], text=True)
    except Exception:
        return None
    if not out or not out.strip():
        return None
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
            return None
        pid_s, _ppid_s, args = parts
        pid = int(pid_s)
        if pid == my_pid:
            continue
        if marker in args:
            leaks.append(pid)
    return leaks


def _stop_server(proc: subprocess.Popen[str] | None, sup_dir: Path) -> list[int] | None:
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait(timeout=5.0)
    time.sleep(0.2)
    return _find_leaked_pids(str(sup_dir))


def score(plan_path: str, out_dir: str) -> int:
    """Score Job 5 trace against all F2 section 6.2 (:332) pass criteria."""
    plan = _fill_obj(osd.load(plan_path), osd.load(plan_path))
    out_p = Path(out_dir)
    sup_dir = out_p / "sup"
    trace_path = sup_dir / "sup_trace.json"
    if not trace_path.is_file():
        print(f"FAIL: missing {trace_path}", file=sys.stderr)
        return 1

    tr = json.loads(trace_path.read_text(encoding="utf-8"))
    srv = plan.get("server") or {}
    q4_families = {str(plan["qwen4"]["family"])}
    if plan["qwen4"].get("arch"):
        q4_families.add(str(plan["qwen4"]["arch"]))
    if plan.get("qwen4_return"):
        q4_families.add(str(plan["qwen4_return"]["family"]))
        if plan["qwen4_return"].get("arch"):
            q4_families.add(str(plan["qwen4_return"]["arch"]))
    ink_families = {str(plan["inkling2"]["family"])}
    if plan["inkling2"].get("arch"):
        ink_families.add(str(plan["inkling2"]["arch"]))
    beat_expect = int(srv.get("queue_beat_expect", 1))

    req1 = tr.get("req1") or {}
    req2 = tr.get("req2") or {}
    req3 = tr.get("req3") or {}
    sw1_post = tr.get("swap1_post") or {}
    sw1_st = tr.get("swap1_status") or {}
    sw2_post = tr.get("swap2_post") or {}
    sw2_st = tr.get("swap2_status") or {}
    leaked = tr.get("leaked_pids")

    # Recheck the observed interval on replay. EOF can lag the final chunk.
    first, sent = req1.get("first_chunk_ts"), sw1_post.get("sent_ts")
    finish, done = req1.get("finish_ts"), req1.get("done_ts")
    overlap = (
        tr.get("req1_wait_ok") is True
        and all(type(t) is int or (type(t) is float and math.isfinite(t)) for t in (first, sent, finish, done))
        and first < sent < finish <= done
    )
    r1_ok = (
        overlap
        and req1.get("http_status") == 200
        and bool(req1.get("done"))
        and req1.get("error") is None
        and req1.get("finish_reason") in ("stop", "length")
        and bool((req1.get("content", "") + req1.get("reasoning", "")).strip())
    )
    sw1_ok = (
        sw1_post.get("http_status") in (200, 202)
        and sw1_st.get("state") == "idle"
        and sw1_st.get("error") is None
        and not sw1_st.get("rolled_back")
        and sw1_st.get("family") in ink_families
    )
    r2_no_think = (
        not req2.get("reasoning", "").strip()
        and "<think>" not in req2.get("content", "")
        and "</think>" not in req2.get("content", "")
    )
    r2_ok = (
        req2.get("http_status") == 200
        and bool(req2.get("done"))
        and req2.get("error") is None
        and int(req2.get("keepalives", 0)) >= beat_expect
        and bool(req2.get("content", "").strip())
        and r2_no_think
        and sw1_ok
    )
    sw2_ok = (
        sw2_post.get("http_status") == 200
        and sw2_post.get("body", {}).get("status") == "done"
        and sw2_st.get("state") == "idle"
        and sw2_st.get("error") is None
        and not sw2_st.get("rolled_back")
        and sw2_st.get("family") in q4_families
    )
    r3_think_seen = (
        bool(req3.get("reasoning", "").strip())
        or ("<think>" in req3.get("content", "") and "</think>" in req3.get("content", ""))
    )
    r3_ok = (
        req3.get("http_status") == 200
        and bool(req3.get("done"))
        and req3.get("error") is None
        and bool((req3.get("content", "") + req3.get("reasoning", "")).strip())
        and r3_think_seen
    )
    leak_ok = leaked == []
    no_data = set()
    if not overlap:
        no_data.add("REQ1_UNCUT")
    if not isinstance(leaked, list):
        no_data.add("ZERO_LEAKED_PROCS")

    rows = [
        {"id": "REQ1_UNCUT", "pass": r1_ok, "detail": f"overlap={overlap} http={req1.get('http_status')} done={req1.get('done')} finish={req1.get('finish_reason')} err={req1.get('error')}"},
        {"id": "SWAP1_B2_INK", "pass": sw1_ok, "detail": f"post={sw1_post.get('http_status')} family={sw1_st.get('family')} err={sw1_st.get('error')} rolled_back={sw1_st.get('rolled_back')}"},
        {"id": "REQ2_KEEPALIVE_INK", "pass": r2_ok, "detail": f"http={req2.get('http_status')} keepalives={req2.get('keepalives')} no_think={r2_no_think} err={req2.get('error')}"},
        {"id": "SWAP2_B2_Q4", "pass": sw2_ok, "detail": f"post={sw2_post.get('http_status')} family={sw2_st.get('family')} err={sw2_st.get('error')} rolled_back={sw2_st.get('rolled_back')}"},
        {"id": "REQ3_THINK_RELOADED", "pass": r3_ok, "detail": f"http={req3.get('http_status')} done={req3.get('done')} think_seen={r3_think_seen} err={req3.get('error')}"},
        {"id": "ZERO_LEAKED_PROCS", "pass": leak_ok, "detail": f"leaked_pids={leaked}"},
    ]
    for row in rows:
        row["verdict"] = "NO DATA" if row["id"] in no_data else ("PASS" if row["pass"] else "FAIL")
    verdict_pass = all(r["pass"] for r in rows)
    result = {
        "job_id": plan.get("job_id", "hs-sup-5"),
        "verdict_pass": verdict_pass,
        "verdict": "NO DATA" if no_data else ("PASS" if verdict_pass else "FAIL"),
        "rows": rows,
        "card_min_est": plan.get("card_min_est", ""),
    }
    (sup_dir / "sup_score.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    rows_tsv = out_p / "rows.tsv"
    lines = []
    for r in rows:
        lines.append(f"sup\t{r['id']}\t{r['verdict']}\t{r['detail']}\n")
    with open(rows_tsv, "a", encoding="utf-8") as fh:
        fh.writelines(lines)

    for r in rows:
        print(f"ROW {r['id']}: {r['verdict']} ({r['detail']})")
    print(f"JOB VERDICT: {result['verdict']}")
    if no_data:
        return 4
    return 0 if verdict_pass else 1


def cmd_run(plan_path: str, out_dir: str, repo_root: Path, dry: bool = False) -> int:
    """Execute supervisor switch Job 5 (Qwen4 -> Inkling2 -> Qwen4) via terminal/serve/server.py."""
    rc = cmd_check(plan_path)
    if rc != 0:
        return rc
    plan = _fill_obj(osd.load(plan_path), osd.load(plan_path))
    out_p = Path(out_dir)
    sup_dir = out_p / "sup"
    sup_dir.mkdir(parents=True, exist_ok=True)

    q4_side = plan["qwen4"]
    ink_side = plan["inkling2"]
    q4_ret_side = plan.get("qwen4_return", q4_side)

    q4_cfg_path = sup_dir / "qwen4.cfg.json"
    ink_cfg_path = sup_dir / "ink.cfg.json"
    q4_ret_cfg_path = sup_dir / "qwen4_return.cfg.json"

    q4_cfg_path.write_text(json.dumps(_side_to_server_cfg(plan, q4_side), indent=2) + "\n", encoding="utf-8")
    ink_cfg_path.write_text(json.dumps(_side_to_server_cfg(plan, ink_side), indent=2) + "\n", encoding="utf-8")
    q4_ret_cfg_path.write_text(json.dumps(_side_to_server_cfg(plan, q4_ret_side), indent=2) + "\n", encoding="utf-8")

    if dry:
        print(f"DRY: wrote {q4_cfg_path}, {ink_cfg_path}, {q4_ret_cfg_path}; skipped starting server.py")
        return 0

    srv_cfg = plan["server"]
    host = str(srv_cfg.get("host", "127.0.0.1"))
    port = int(srv_cfg.get("port", 0))
    if port == 0:
        port = _pick_free_port(host)

    ready_file = sup_dir / "server.ready.json"
    server_log = sup_dir / "server.log"
    term_dir = repo_root / "terminal"

    srv_env = os.environ.copy()
    srv_env["STRATA_NO_PRESET"] = "1"
    py_parts = [str(term_dir)]
    extra_py = srv_env.get("PYTHONPATH", "")
    if extra_py:
        py_parts.append(extra_py)
    if Path("/redacted/hssup-pylib").is_dir():
        py_parts.append("/redacted/hssup-pylib")
    srv_env["PYTHONPATH"] = ":".join(py_parts)

    cmd = [
        sys.executable,
        "-B",
        "-m",
        "serve.server",
        "--engine",
        "strata",
        "--config",
        str(q4_cfg_path),
        "--host",
        host,
        "--port",
        str(port),
        "--ready-file",
        str(ready_file),
        "--offline",
    ]

    proc: subprocess.Popen[str] | None = None
    trace: dict[str, Any] = {"host": host, "port": port, "sup_dir": str(sup_dir)}
    with open(server_log, "w", encoding="utf-8") as log_fh:
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(term_dir),
                env=srv_env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            init_status = _wait_server_ready(host, port, ready_file, proc, float(srv_cfg.get("ready_timeout_s", 180)))
            trace["initial_status"] = init_status

            req_timeout = float(srv_cfg.get("req_timeout_s", 180))
            swap_timeout = float(srv_cfg.get("swap_timeout_s", 180))

            # Request 1 (thinking ON on Qwen4) runs while Swap 1 triggers mid-stream
            r1_started = threading.Event()
            r1_holder: dict[str, Any] = {}
            r2_holder: dict[str, Any] = {}

            def _run_r1() -> None:
                r1_holder["res"] = _stream_chat(
                    host,
                    port,
                    str(q4_side["model_id"]),
                    str(srv_cfg.get("req1_prompt", "Think step by step and summarize.")),
                    int(srv_cfg.get("req1_max_tokens", 96)),
                    True,
                    req_timeout,
                    first_chunk_evt=r1_started,
                )

            t1 = threading.Thread(target=_run_r1, daemon=True)
            t1.start()
            sw1_body = _swap_payload_for_side(plan, ink_side, ink_cfg_path, "swap1-q4-to-ink", wait=False)
            trace["req1_wait_ok"] = _wait_for_stream(r1_started, t1, req_timeout)
            if not trace["req1_wait_ok"]:
                raise RuntimeError("request 1 timed out or ended before swap 1")

            # Record the POST after sending it, before waiting for the reply.
            post = trace["swap1_post"] = {}
            post["http_status"], post["body"] = _http_json(
                host, port, "POST", "/v1/admin/swap-model", sw1_body, timeout_s=30.0, post_trace=post
            )

            # Start concurrent Request 2 (enable_thinking=False) immediately after Swap 1 enters drain/swap
            time.sleep(0.15)

            def _run_r2() -> None:
                r2_holder["res"] = _stream_chat(
                    host,
                    port,
                    str(ink_side["model_id"]),
                    str(srv_cfg.get("req2_prompt", "Reply OK.")),
                    int(srv_cfg.get("req2_max_tokens", 32)),
                    False,
                    req_timeout,
                )

            t2 = threading.Thread(target=_run_r2, daemon=True)
            t2.start()

            t1.join(timeout=req_timeout)
            sw1_final = _wait_swap_idle(host, port, swap_timeout)
            trace["swap1_status"] = sw1_final
            t2.join(timeout=req_timeout)

            trace["req1"] = r1_holder.get("res", {"error": "req1 thread did not complete"})
            trace["req2"] = r2_holder.get("res", {"error": "req2 thread did not complete"})

            # Swap 2 back to Qwen4 (wait=True so return load finishes before Request 3)
            sw2_body = _swap_payload_for_side(plan, q4_ret_side, q4_ret_cfg_path, "swap2-ink-to-q4", wait=True)
            sw2_rc, sw2_resp = _http_json(host, port, "POST", "/v1/admin/swap-model", sw2_body, timeout_s=swap_timeout)
            trace["swap2_post"] = {"http_status": sw2_rc, "body": sw2_resp}
            sw2_final = _wait_swap_idle(host, port, swap_timeout)
            trace["swap2_status"] = sw2_final

            # Request 3 (thinking ON on reloaded Qwen4)
            trace["req3"] = _stream_chat(
                host,
                port,
                str(q4_ret_side["model_id"]),
                str(srv_cfg.get("req3_prompt", "Think carefully.")),
                int(srv_cfg.get("req3_max_tokens", 96)),
                True,
                req_timeout,
            )
        except Exception as exc:
            trace["runner_error"] = str(exc)
        finally:
            trace["leaked_pids"] = _stop_server(proc, sup_dir)

    (sup_dir / "sup_trace.json").write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
    return score(plan_path, out_dir)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HS-KIT-SUP driver (calls one_swap_driver)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check")
    p_chk.add_argument("plan")

    p_get = sub.add_parser("get")
    p_get.add_argument("plan")
    p_get.add_argument("key")

    p_pln = sub.add_parser("plan")
    p_pln.add_argument("plan")

    p_run = sub.add_parser("run")
    p_run.add_argument("plan")
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--repo-root", default=str(REPO_ROOT))
    p_run.add_argument("--dry", action="store_true")

    p_scr = sub.add_parser("score")
    p_scr.add_argument("plan")
    p_scr.add_argument("out_dir")

    args = ap.parse_args(argv)
    if args.cmd == "check":
        return cmd_check(args.plan)
    if args.cmd == "get":
        return cmd_get(args.plan, args.key)
    if args.cmd == "plan":
        return cmd_plan(args.plan)
    if args.cmd == "run":
        return cmd_run(args.plan, args.out, Path(args.repo_root), dry=args.dry)
    if args.cmd == "score":
        return score(args.plan, args.out_dir)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
