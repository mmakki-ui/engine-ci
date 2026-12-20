#!/usr/bin/env python3
"""one_tools.py - the desk tools of ONE ENGINE merge step 1 (core1). 28 Nov 2026. ASD-STE100. They only read and print.
  one_tools.py pc-flat CALIB.json [--machine MACHINE.jsonl]
      The PC facts file of STRATA_ONE_PC: "key value" lines from a PC calibration record (emu.pc_calibration/1) and, with
      --machine, from the last record of a machine_probe file (keys "machine.<...>"). A list of plain values becomes "a,b,c".
  one_tools.py from-set SETFILE --prefix INK_ --cond COND [--note TEXT]
      SET rows of a profile from an adopted-set file (NAME=VALUE lines). Only the names with the prefix are switches.
  one_tools.py resolve PROFILE [--pc PCFILE] [--early A,B] [--env NAME=VALUE ...] fact=value ...
      What the engine sets for these facts (the Python port of core/one_core.hpp that the self-test compares with the C code).
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def flat(prefix, v, out):
    if isinstance(v, dict):
        for k in v:
            flat(prefix + "." + str(k) if prefix else str(k), v[k], out)
    elif isinstance(v, list):
        if all(not isinstance(x, (dict, list)) for x in v):
            out[prefix] = ",".join(one(x) for x in v)
        else:
            for i, x in enumerate(v):
                flat("%s.%d" % (prefix, i), x, out)
    else:
        out[prefix] = one(v)


def one(v):
    if v is True:
        return "1"
    if v is False:
        return "0"
    if v is None:
        return "-"
    return " ".join(str(v).split())


def pc_flat(args):
    out = {}
    flat("", json.load(open(args[0], encoding="utf-8")), out)
    if "--machine" in args:
        lines = [l for l in open(args[args.index("--machine") + 1], encoding="utf-8").read().splitlines() if l.strip()]
        flat("machine", json.loads(lines[-1]), out)
    for k in sorted(out):
        if k and " " not in k and out[k] != "":
            print("%s %s" % (k, out[k]))


def from_set(args):
    src = args[0]
    prefix = args[args.index("--prefix") + 1]
    cond = args[args.index("--cond") + 1]
    raw = open(src, "rb").read()
    note = args[args.index("--note") + 1] if "--note" in args else "%s sha256 %s" % (os.path.basename(src), hashlib.sha256(raw).hexdigest()[:16])
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.startswith(prefix) and value != "":
            print("SET|%s|%s|%s|%s" % (name, value, cond, note))


def resolve(args):
    sys.dont_write_bytecode = True
    sys.path.insert(0, HERE)
    import one_core1_selftest as S
    profile = args[0]
    pc = args[args.index("--pc") + 1] if "--pc" in args else None
    early = args[args.index("--early") + 1] if "--early" in args else ""
    env, facts, skip = {}, {}, set()
    for i, a in enumerate(args):
        if a in ("--pc", "--early", "--env"):
            skip.add(i + 1)
        if a == "--env":
            k, v = args[i + 1].split("=", 1)
            env[k] = v
    for i, a in enumerate(args[1:], 1):
        if i in skip or a.startswith("--"):
            continue
        k, v = a.split("=", 1)
        facts[k] = v
    rc, family, sets, log = S.port_apply(open(profile, "rb").read(), facts, early, env,
                                         open(pc, "rb").read() if pc else None, profile)
    print("\n".join(log))
    sys.exit(0 if rc == 0 else 2)


def main():
    sys.stdout.reconfigure(newline="\n")   # the same bytes on each desk system
    if len(sys.argv) < 3 or sys.argv[1] not in ("pc-flat", "from-set", "resolve"):
        sys.exit(__doc__)
    {"pc-flat": pc_flat, "from-set": from_set, "resolve": resolve}[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
