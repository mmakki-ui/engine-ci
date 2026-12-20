#!/usr/bin/env python3
"""test_s1_qwen4.py - desk test of unit U-B3b-1 (step B3b, DESIGN-QWEN4.md section 5, "3. Host test"). ASD-STE100.
Needs python3 and g++ only: no CUDA, no box, no model. It writes only in a temporary folder (honors TMPDIR).

  python3 -I -B tools/one/test_s1_qwen4.py [TREE]

Checks:
  1. engine/tests/one/qwen4_loader_guard_test.cpp is built (-Wall -Wextra -Werror) and run: the 2-shard toy GGUF loads with 0 Qwen4 constants,
     a missing tensor exits 2, a changed m.hidden_size makes qwen4_one_sizes::guard print [one-fault] and exit 2.
  2. s1_model_facts.py: per_layer_token_embd.weight (Q8_0) is role ple (not embed); ggml=22 (IQ2_S) is accepted on ffn_down_exps (GPU_EXPERT_DN);
     the extended keys (ssm.*, hc.*, rope.sections, ple.*, vocab_size, eos_token_id, pad_token_id) are read.
  3. one_gen.py gen: the layout key machine.gpus.0.sm_count (one_tools.py pc-flat --machine form) matches in a synthetic pc.txt fixture
     (pc-box-combined.txt has no sm_count); the old key gpu0.sm_count does not match any more.
  4. gen/qwen4_sizes.gen.h is byte equal to the output of one_gen.py sizes from the layout and the facts file in the same folder.
  5. engine/data/one/one-alias.txt has all 33 Qwen4 ONE names exactly once, including the device route switch with domain 0,1.
Exit 0 = all pass; 1 = a check failed.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.abspath(os.path.join(HERE, "..", ".."))
ENGINE = os.path.join(TREE, "engine")
GEN = os.path.join(ENGINE, "src", "qwen4", "gen")
FAIL = 0


def ck(name, cond, detail=""):
    global FAIL
    print(("ok   " if cond else "FAIL ") + name + ((" :: " + detail) if (detail and not cond) else ""))
    if not cond:
        FAIL += 1


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run(args, **kw):
    return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, **kw)


def main():
    with tempfile.TemporaryDirectory(prefix="s1_qwen4_", dir=os.environ.get("TMPDIR")) as td:
        # ---- 1. the C++ host test ----
        exe = os.path.join(td, "qwen4_loader_guard_test")
        cc = os.environ.get("CXX", "g++")
        if shutil.which(cc) is None:
            ck("g++ is on the PATH", False, cc)
        else:
            b = run([cc, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread", "-I", os.path.join(ENGINE, "src"), "-I", os.path.join(ENGINE, "include"),
                     os.path.join(ENGINE, "tests", "one", "qwen4_loader_guard_test.cpp"), "-o", exe])
            ck("qwen4_loader_guard_test.cpp builds with -Wall -Wextra -Werror", b.returncode == 0, b.stderr[-800:])
            if b.returncode == 0:
                r = run([exe, os.path.join(ENGINE, "src"), os.path.join(td, "cpp")])
                sys.stdout.write("".join("     | " + ln + "\n" for ln in r.stdout.splitlines()))
                ck("qwen4_loader_guard_test exits 0 and prints ALL PASS", r.returncode == 0 and "ALL PASS" in r.stdout, r.stderr[-500:])

        # ---- 2. s1_model_facts.py ----
        s1 = load(os.path.join(HERE, "s1_model_facts.py"), "s1_model_facts_mod")
        ck("tensor_role(per_layer_token_embd.weight) is ple", s1.tensor_role("per_layer_token_embd.weight") == "ple")
        ck("tensor_role(token_embd.weight) and output.weight stay embed", s1.tensor_role("token_embd.weight") == "embed" and s1.tensor_role("output.weight") == "embed")
        ck("22 (IQ2_S) is in GPU_EXPERT_DN", 22 in s1.GPU_EXPERT_DN and 22 in s1.GPU_EXPERT_GU)
        g = os.path.join(td, "q.gguf")
        s1._build_synthetic_gguf(g, s1._sample_qwen4_kvs(), [
            ("per_layer_token_embd.weight", [128, 1000], 8, 0),
            ("blk.0.ffn_gate_exps.weight", [2048, 1024, 256], 22, 64),
            ("blk.0.ffn_up_exps.weight", [2048, 1024, 256], 22, 128),
            ("blk.0.ffn_down_exps.weight", [1024, 2048, 256], 22, 192),
            ("blk.40.ffn_down_shexp.weight", [1024, 2048], 12, 256),
            ("blk.40.index_k_proj.weight", [2048, 128], 30, 320),
        ])
        facts, _ = s1.extract_facts([g], "qwen4")
        ck("parse: fmt.role.ple = Q8_0 and no fmt.role.embed", facts.get("fmt.role.ple") == "Q8_0" and "fmt.role.embed" not in facts, str(sorted(facts)))
        ck("parse: ffn_down_exps IQ2_S (22) accepted, tensor types IQ2_S,Q4_K,Q8_0,BF16", facts.get("fmt.role.expert_dn") == "IQ2_S" and facts.get("fmt.tensor_types") == "BF16,IQ2_S,Q4_K,Q8_0", facts.get("fmt.tensor_types", ""))
        want = {"full_attn_interval": "4", "hc.count": "4", "hc.low_rank": "8", "ssm.conv_kernel": "4", "ssm.group_count": "2", "ssm.inner_size": "64", "ssm.state_size": "16",
                "ssm.time_step_rank": "4", "rope.sections": "3,3,2,0", "ple.layers": "1", "ple.head_offsets": "0,11", "ple.head_vocab_sizes": "11,13", "ple.layer_multipliers": "5,7,9",
                "vocab_size": "1000", "eos_token_id": "2", "pad_token_id": "0"}
        bad = {k: facts.get(k) for k in want if facts.get(k) != want[k]}
        ck("parse: the 16 extended facts are read", not bad, str(bad))
        # the vocabulary size from the token list when the key vocab_size is absent
        kv2 = [k for k in s1._sample_qwen4_kvs() if k[0] != "qwen4exp.vocab_size"]
        g2 = os.path.join(td, "q2.gguf")
        s1._build_synthetic_gguf(g2, kv2, [("blk.0.attn_norm.weight", [2048], 0, 0)])
        f2, _ = s1.extract_facts([g2], "qwen4")
        ck("parse: with no vocab_size key the fact is absent (the token list is read only when the file has it)", "vocab_size" not in f2)
        ck("check-header still maps the 24 base keys (extended keys are known)", s1.QWEN4_KEY_MAP and len(s1.QWEN4_KEY_MAP) == 24)

        # ---- 3. one_gen.py gen: the pc key machine.gpus.0.sm_count ----
        layout = os.path.join(GEN, "qwen4.layout.json")
        facts_p = os.path.join(GEN, "qwen4.model-facts.txt")
        ones = load(os.path.join(HERE, "one_tools.py"), "one_tools_mod")
        flat = {}
        ones.flat("machine", {"gpus": [{"sm_count": 176}]}, flat)
        ck("one_tools.flat gives machine.gpus.0.sm_count from a machine record", flat.get("machine.gpus.0.sm_count") == "176", str(flat))
        L = json.load(open(layout, encoding="utf-8"))
        keys = [w["key"] for p in L["picks"] for r in p["rules"] for w in r["when"] if w["src"] == "pc"]
        ck("the layout pick key is machine.gpus.0.sm_count (and gpu0.sm_count is gone)", keys == ["machine.gpus.0.sm_count"], str(keys))
        sp = os.path.join(td, "set.txt")
        open(sp, "w").write("")

        def tile(pc_lines):
            pc = os.path.join(td, "pc.txt")
            open(pc, "w", newline="\n").write("\n".join(pc_lines) + "\n")
            out = os.path.join(td, "gen_out")
            shutil.rmtree(out, ignore_errors=True)
            r = run([sys.executable, "-I", "-B", os.path.join(HERE, "one_gen.py"), "gen", "--layout", layout, "--model-facts", facts_p, "--set", sp, "--pc", pc, "--out", out])
            if r.returncode != 0:
                return "rc%d:%s" % (r.returncode, r.stderr.strip())
            for ln in open(os.path.join(out, "one_build.gen.h"), encoding="utf-8").read().splitlines():
                if "kOneBuildExpertTile" in ln:
                    return ln.split("=")[1].strip(" ;")
            return "no line"
        ck("one_gen gen: machine.gpus.0.sm_count 176 -> kOneBuildExpertTile 256 (the rule matches)", tile(["pc_key synthbox", "machine.gpus.0.sm_count 176"]) == "256")
        ck("one_gen gen: machine.gpus.0.sm_count 128 -> the default 128", tile(["pc_key synthbox", "machine.gpus.0.sm_count 128"]) == "128")
        ck("one_gen gen: the old key gpu0.sm_count 176 no longer matches -> 128", tile(["pc_key synthbox", "gpu0.sm_count 176"]) == "128")
        ck("one_gen gen: no sm_count key (as pc-box-combined.txt) -> 128", tile(["pc_key synthbox", "machine.gpus.0.name synth"]) == "128")

        # ---- 4. the generated sizes header ----
        out_h = os.path.join(td, "qwen4_sizes.gen.h")
        r = run([sys.executable, "-I", "-B", os.path.join(HERE, "one_gen.py"), "sizes", "--layout", layout, "--model-facts", facts_p, "--out", out_h])
        same = r.returncode == 0 and open(out_h, "rb").read() == open(os.path.join(GEN, "qwen4_sizes.gen.h"), "rb").read()
        ck("gen/qwen4_sizes.gen.h equals the output of one_gen.py sizes", same, r.stderr[-400:])
        txt = open(os.path.join(GEN, "qwen4_sizes.gen.h"), encoding="utf-8").read()
        ck("the generated header has the extended rows (SsmRank, HcCount, HcLowRank, Vocab, FullAttnInterval) in the guard", all(x in txt for x in ('"m.ssm.time_step_rank"', '"m.hc.count"', '"m.hc.low_rank"', '"m.vocab_size"', '"m.full_attn_interval"')))

        # ---- 5. the alias rows ----
        rows = [ln.split("|") for ln in open(os.path.join(ENGINE, "data", "one", "one-alias.txt"), encoding="utf-8").read().splitlines() if ln.startswith("ONE|")]
        q = [x for x in rows if len(x) == 4 and x[3] == "qwen4"]
        names = sorted(x[1] for x in q)
        wantn = sorted("STRATA_ONE_" + n for n in ("PROFILE", "PC", "PLACE", "PIN", "HUGE", "STAGE", "LEND", "ROUTE"))
        ck("one-alias.txt has the 8 ONE rows with the tag qwen4 that the design names, each one time", all(names.count(n) == 1 for n in wantn), str(names))
        lane_n = sorted("STRATA_ONE_LANE" + n for n in ("", "_THREADS", "_CFG", "_FREE", "_LPE", "_WAIT", "_SPIN_US", "_PROBE"))   # U-B3b-2: the 8 lane switches
        ple_n = ["STRATA_ONE_PLE_IO", "STRATA_ONE_PLE_WARM", "STRATA_ONE_CUDA_GRAPH"]   # U-B3b-3: the 2 switches of the PLE table; U-B3b-4: the switch of the CUDA graph
        mtp_n = ["STRATA_ONE_DRAFTER", "STRATA_ONE_DRAFT_RULE", "STRATA_ONE_KV_FMT", "STRATA_ONE_KV_FIRST", "STRATA_ONE_PFX"]   # U-B3b-5: the 5 drafter / KV / prefix switches that had no ONE row with the tag * (the 6 others already have one: no duplicate)
        sch_n = ["STRATA_ONE_SCHED", "STRATA_ONE_READ_CHUNK"]   # U-B3b-6: the 2 switches of the multi-slot batch step
        trc_n = ["STRATA_ONE_TRACE", "STRATA_ONE_TRACE_LEVEL", "STRATA_ONE_TRACE_RING", "STRATA_ONE_TRACE_SEED", "STRATA_ONE_PICK_OUT"]   # U-B3c-1: the 5 switches of the structured trace
        route = "STRATA_ONE_ROUTE_DEV"   # one_mover.hpp, route_dev::mode()
        expected = sorted(wantn + ["STRATA_ONE_AOT", route] + lane_n + ple_n + mtp_n + sch_n + trc_n)
        ck("all 33 qwen4 ONE names occur exactly once",
           names == expected and len(set(names)) == 33, str(names))
        route_rows = [x for x in rows if x[1] == route]
        ck("the device route switch has one qwen4 row with domain 0,1",
           route_rows == [["ONE", route, "0,1", "qwen4"]], str(route_rows))
        star = {x[1] for x in rows if len(x) == 4 and x[3] == "*"}
        ck("none of the 8 switches had a ONE row with the tag * (so the rows are not duplicates)", not (star & set(wantn)), str(star & set(wantn)))
    print("test_s1_qwen4: %s" % ("ALL PASS" if FAIL == 0 else "%d FAIL" % FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
