"""Q4STRICT host cases for START-Q4. Merge streams to check protocol order."""
import json
import os
import subprocess
import sys
from pathlib import Path

root, facts = sys.argv[1:]
model = root + "/toy_q3_k.gguf"
cmd = [root + "/start_q4", "--model", model, "--model-facts", facts, "--max-context", "32768"]
gen = "GEN 4 1,2,3,4\n"
first = "BGEN 0 1 1,2,3,4\n"
ongoing = "BGEN 0 2 1,2,3,4\n"
mtp = "mtp-q4"


def check(name, request, expected, rc=0, strict="1", slots=1, mode="", draft=False,
          bad=0, dropped=0, fault="", **extra):
    env = dict(os.environ, STRATA_ONE_STRICT=strict, STRATA_ONE_TRACE=root + "/" + name,
               STRATA_ONE_TRACE_LEVEL="2", **extra)
    env.pop("STRATA_ONE_DRAFTER", None)
    if draft:
        env["STRATA_ONE_DRAFTER"] = mtp
    if mode:
        env["TEST_Q4_STEP"] = mode
    # EOF lets idle run a pending swap. QUIT would cancel it.
    p = subprocess.run(cmd + ["--max-slots", str(slots)], input=request, text=True,
                       timeout=30, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode != rc:
        print(name, "expected", rc, "got", p.returncode, flush=True)
        print(p.stdout, flush=True)
    events, states, exits = [], [], []
    summaries = 0
    for line in p.stdout.splitlines():
        if line.startswith("[one-core] STATE"):
            events.append("STATE")
            state = json.loads(line.split(" ", 2)[2])
            states.append(state)
            assert state["tp"] == "STATE" and state["v"] == 1 and state["n"] > 0
            g = state["g"]
            assert g["main"]["max_slots"] == str(slots) and g["main"]["via"] == "one"
            if strict != "0":
                assert g["trace"]["req"] == str(summaries) and g["trace"]["lost"] == "0", line
                assert g["trace"]["via"] == "one" and g["trace"]["level"] == "2"
                changed = summaries and mode
                active = draft and not (name == "swap_off" and len(states) > 1)
                assert "drafter" in g, line
                d = g["drafter"]
                assert d["via"] == ("wrong" if changed == "via" else "one")
                assert d["kind"] == ("wrong" if changed == "kind" else mtp if active else "off")
                assert d["active"] == str(int(changed == "parity" or (active and changed != "active")))
        elif line.startswith("[one-core] {"):
            row = json.loads(line.split(" ", 1)[1])
            if row["tp"] == "EXIT":
                events.append("EXIT")
                exits.append(row["rc"])
        elif line.startswith("[one-trace] {") and json.loads(line.split(" ", 1)[1])["tp"] == "LS":
            summaries += 1
            events.append("LS")
        elif line.startswith("[one-fault]"):
            events.append("FAULT")
        elif line.startswith(("READY ", "DONE ", "BADM ", "BDONE ", "ERR ", "SWAPERR ", "SWAPOK ")):
            events.append(line.split()[0])
    print(name, p.returncode, *events, flush=True)
    assert p.returncode == rc and events == expected.split(), p.stdout
    assert exits == ([rc] if rc else []) and "AddressSanitizer" not in p.stdout, p.stdout
    assert fault in p.stdout, p.stdout
    for i, state in enumerate(states):
        failure = (name in ("rollback", "restore_want") and i == 1) or (rc == 2 or name == "disabled") and i == len(states) - 1
        assert state["bad"] == (bad if failure else 0), state
        assert state["dropped"] == (dropped if failure else 0), state
    return p.stdout, states


check("disabled", gen, "READY LS DONE STATE", strict="0", mode="bad", bad=1)
# Strict profile resolution needs both lane facts even with the lane off.
# Use toy facts only here. Keep a separate negative control without those rows.
pair = Path(root, "strict-pair.txt")
rows = Path(os.environ["STRATA_ONE_PAIR"]).read_text().splitlines()
toy_rows = {"pair.lane.row", "pair.lane.ref_bytes", "pair.pool.slots_max"}
base = "\n".join(r for r in rows if not r.split() or r.split()[0] not in toy_rows) + "\n"
base += "pair.pool.slots_max 2\n"  # permit both toy slots to use the expert pool
pair.write_text(base)
os.environ["STRATA_ONE_PAIR"] = str(pair)
check("incomplete_pair", gen, "FAULT FAULT FAULT EXIT", 2, fault="@pair.lane.row missing")
pair.write_text(base + "pair.lane.row 1,1,1,1,1,1,1\npair.lane.ref_bytes 1\n")
check("unread", gen, "STATE FAULT EXIT", 2, fault="no reader", STRATA_ONE_Q4_NO_READER="1")
check("invalid", gen, "STATE FAULT EXIT", 2, strict="invalid", fault="not 0 or 1")
for prefix in ("INK_", "DS4_", "STRATA_ONE_"):
    check(prefix, gen, "STATE FAULT EXIT", 2, fault="too long", **{prefix + "x"*96: "1"})
solo = "STATE READY LS STATE DONE STATE"
check("solo", gen, solo, **{"OTHER_" + "x"*96: "1"})
check("mtp", gen, solo, draft=True)
check("terminal", first, "STATE READY LS STATE DONE BADM STATE")
check("ongoing", ongoing, "STATE READY DONE BADM LS STATE BDONE STATE")
check("slot_read", "BGEN 0 2 slot_read=1 1,2,3,4\n", "STATE READY DONE BADM LS STATE BDONE STATE")
check("multi", first + "BGEN 1 1 2,3,4,5\n", "STATE READY LS STATE DONE BADM LS STATE DONE BADM STATE", slots=2)
assert " cancel " in check("cancel", "GEN 100 1,2,3,4\nSTOP\n", solo)[0]
assert "ERR bad pin" in check("prepare", "GEN 2 pin=1 1,2,3,4\n" + gen,
                               "STATE READY STATE ERR LS STATE DONE STATE")[0]
check("prebegin", "BGEN 3 1 1,2,3\n", "STATE READY ERR STATE")
check("fault", gen, "STATE READY LS STATE ERR STATE", mode="fault", fault="ERR request fault")
for name, line, mode in [("solo", gen, "bad"), ("terminal", first, "bad"), ("fault", gen, "bad_fault")]:
    check(name + "_bad", line, "STATE READY LS STATE FAULT EXIT", 2, mode=mode, bad=1, fault="state main.max_slots")
check("ongoing_bad", ongoing, "STATE READY DONE BADM LS STATE FAULT EXIT", 2, mode="bad", bad=1)
for mode, why in [("active", "drafter.active"), ("kind", "drafter.kind"), ("parity", "drafter.active"),
                  ("via", "no via=one"), ("missing", "unreported"), ("reader", "registry of read keys"),
                  ("state", "state table is full"), ("wants", "state table is full")]:
    check(mode, gen, "STATE READY LS STATE FAULT EXIT", 2, mode=mode, draft=mode in ("active", "kind"),
          bad=int(mode in ("active", "kind", "parity", "missing")), dropped=int(mode in ("state", "wants")), fault=why)
check("swap_off", "SWAP_DRAFTER off\n" + gen, "STATE READY STATE SWAPOK LS STATE DONE STATE", draft=True)
swap = f"SWAP_MODEL {model}\n"
_, states = check("reload", swap + gen, "STATE READY STATE STATE SWAPOK LS STATE DONE STATE", TEST_Q4_SWAP="ok")
assert sum("swap" in s["g"] for s in states) == 1
check("rollback", swap + gen, "STATE READY STATE FAULT STATE SWAPERR LS STATE DONE STATE",
      TEST_Q4_SWAP="bad", bad=1, fault="rolled_back=1")
check("restore_want", swap + gen, "STATE READY STATE FAULT STATE SWAPERR LS STATE FAULT EXIT",
      2, TEST_Q4_SWAP="bad", mode="parity", bad=1, fault="state drafter.active")


def state_of(line):
    return json.loads(line.split(" ", 2)[2])


def ordered(kinds, strict, fail_at):
    env = dict(os.environ, STRATA_ONE_DRAFTER=kinds, STRATA_ONE_STRICT=str(strict),
               TEST_Q4_SWAP="fail" if fail_at else "ok", TEST_Q4_PORTS="1")
    print("Q4 pair", kinds, strict, fail_at or "reload", flush=True)
    errors = []
    with subprocess.Popen(cmd + ["--max-slots", "2"], text=True, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
        def exchange(command, terminal, expected, n, swaps=0):
            if command:
                print(command, file=p.stdin, flush=True)
            rows, states = [], []
            for line in p.stdout:
                rows.append(line.strip())
                if line.startswith("[one-core] STATE "):
                    states.append(state_of(line))
                if line.startswith(terminal):
                    break
            else:
                raise AssertionError([r for r in rows if r.startswith("[one-fault]")] or rows[-3:])
            assert len(states) == n and sum("swap" in s["g"] for s in states) == swaps, rows
            for s in states:
                d = s["g"]["drafter"]
                got = (d["kind"], d["active"], d["via"], s["bad"], s["dropped"])
                if got != (expected, str(int(expected != "off")), "one", 0, 0):
                    errors.append((command, expected, got))
            assert not any("AddressSanitizer" in r or "[one-fault]" in r for r in rows), rows
            return rows

        def generate(kind):
            rows = exchange(gen.strip(), "DONE ", kind, strict)
            ports = [{"MTP": mtp, "LOOKUP": "lookup"}[r] for r in rows if r in ("LOOKUP", "MTP")]
            order = [] if kind == "off" else kind.split(",")
            ids = [int(r.split()[1]) for r in rows if r.startswith("T ")]
            print("Q4 GEN", kind, ports, ids, rows[-1], flush=True)
            assert ids == [5, 6, 7, 8] and " length " in rows[-1], rows
            if bool(ports) != bool(order) or (order and ports != order * (len(ports) // len(order))):
                errors.append((kind, ports))
            if rows.count("APPEND") != int("lookup" in order):
                errors.append((kind, "append", rows.count("APPEND")))

        def select(target, kind):
            rows = exchange(f"SWAP_DRAFTER {target} id=probe", "SWAP", kind, 1)
            assert rows[-1].startswith(f"SWAPOK drafter={kind} kind={kind} id=probe drain_ms="), rows
            generate(kind)

        try:
            boot = exchange("", "READY ", kinds, strict)
            assert any(r.startswith("INFO ") and "drafting=" + kinds in r.split() for r in boot), boot
            generate(kinds)
            if fail_at:
                select(fail_at, fail_at)
                reply = exchange(swap.strip(), "SWAP", fail_at, strict)[-1]
                assert reply.startswith("SWAPERR ") and "injected load failure" in reply and "rolled_back=1" in reply, reply
                generate(fail_at)
                select("on", kinds)
            else:
                select("lookup", "lookup")
                for arg in ("lookpu", "lookup kind=mtp-q4", ",".join(reversed(kinds.split(",")))):
                    reply = exchange("SWAP_DRAFTER " + arg, "SWAP", "lookup", 0)[-1]
                    assert reply.startswith("SWAPERR unsupported_drafter") and "drain_ms=" not in reply, reply
                    generate("lookup")
                select(mtp, mtp)
                select("off", "off")
                select("on", kinds)
                select(kinds, kinds)
                select("off", "off")
                reply = exchange(swap.strip(), "SWAP", kinds, strict + 1, 1)[-1]
                assert reply.startswith("SWAPOK ") and "drafting=" + kinds in reply.split(), reply
                generate(kinds)
            exchange("QUIT", "[one-core] STATE ", kinds, 1)
            assert p.wait(timeout=10) == 0
        finally:
            if p.poll() is None:
                p.communicate("QUIT\n", timeout=10)
    assert not errors, errors


failures = []
for kinds in ("mtp-q4,lookup", "lookup,mtp-q4"):
    for strict in (1, 0):
        for failed in ("", "lookup", "off"):
            try:
                ordered(kinds, strict, failed)
            except AssertionError as exc:
                failures.append((kinds, strict, failed))
                print("Q4 FAIL", failures[-1], str(exc)[:900], flush=True)
assert not failures, failures
for kind in ("lookpu", "mtp-q4,lookpu", "mtp-q4,mtp-q4", "lookup,lookup"):
    p = subprocess.run(cmd + ["--max-slots", "2"], text=True, input="", timeout=30, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, env=dict(os.environ, STRATA_ONE_STRICT="1", STRATA_ONE_DRAFTER=kind))
    why = "unknown drafter kind" if "lookpu" in kind else "bad STRATA_ONE_DRAFTER list"
    assert p.returncode == 2 and why in p.stdout and "READY " not in p.stdout and '"tp":"OPEN"' not in p.stdout, p.stdout
    print("Q4 rejected", kind, why)
for observed in ("lookup,mtp-q4", "mtp-q4", "lookup", "mtp-q4,lookpu"):
    p = subprocess.run(cmd + ["--max-slots", "2"], input=gen, text=True, timeout=30,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       env=dict(os.environ, STRATA_ONE_STRICT="1", STRATA_ONE_DRAFTER="mtp-q4,lookup",
                                TEST_Q4_STEP="pair", TEST_OBSERVED=observed))
    rows = p.stdout.splitlines()
    boot, bad = [state_of(r) for r in rows if r.startswith("[one-core] STATE ")]
    assert boot["bad"] == boot["dropped"] == bad["dropped"] == 0 and bad["bad"] == 1, rows
    assert bad["g"]["drafter"]["kind"] == observed and p.returncode == 2, rows
    fault, = [r for r in rows if r.startswith("[one-fault]")]
    assert "state drafter.kind" in fault and "needs mtp-q4,lookup" in fault, rows
    assert any(r.startswith("READY ") for r in rows) and not any(r.startswith(("DONE ", "ERR ")) for r in rows), rows
    print("Q4 mutation", observed, fault)
print("PASS Q4STRICT")
