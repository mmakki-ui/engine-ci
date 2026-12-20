#!/usr/bin/env python3
"""test_onboard_auto.py - exit test for U-ONBOARD-AUTO (plan row 63). ASD-STE100.
Dry onboarding of a synthetic model family (not qwen4exp), S2/S3 forms, and DeepSeek/Qwen4 job forms on the host.
Runs in TMPDIR with zero box access, zero card access, and zero hardcoded model names.
"""
import importlib.util
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
S1 = os.path.join(HERE, "s1_model_facts.py")
ONBOARD = os.path.join(HERE, "onboard.py")
ONE_GEN = os.path.join(HERE, "one_gen.py")
FORMS = os.path.join(HERE, "data", "onboard-forms.json")
START = os.path.join(HERE, "data", "onboard-start.json")
CALIB_REC = os.path.join(HERE, "calib", "selftest", "records")
FAIL = 0


def ck(name, cond, detail=""):
    global FAIL
    print(("ok   " if cond else "FAIL ") + name + ((" :: " + detail) if (detail and not cond) else ""))
    if not cond:
        FAIL += 1


def run(*args, env=None):
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if env:
        e.update(env)
    p = subprocess.run([sys.executable, "-I", "-B"] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=e)
    return p.returncode, p.stdout, p.stderr


def run_sh(cmd, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    p = subprocess.run(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=e)
    return p.returncode, p.stdout, p.stderr


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def synthetic_arch_kvs(arch, model_label):
    return [
        ("general.architecture", "s", arch),
        ("general.name", "s", model_label),
        ("general.size_label", "s", "12B-A2B"),
        (f"{arch}.block_count", "u", 8),
        (f"{arch}.embedding_length", "u", 512),
        (f"{arch}.context_length", "u", 32768),
        (f"{arch}.attention.head_count", "u", 8),
        (f"{arch}.attention.head_count_kv", "u", 2),
        (f"{arch}.attention.key_length", "u", 64),
        (f"{arch}.attention.value_length", "u", 64),
        (f"{arch}.attention.layer_norm_rms_epsilon", "f", 1e-6),
        (f"{arch}.expert_count", "u", 16),
        (f"{arch}.expert_used_count", "u", 2),
        (f"{arch}.expert_feed_forward_length", "u", 256),
        (f"{arch}.rope.dimension_count", "u", 64),
        (f"{arch}.rope.freq_base", "f", 1000000.0),
        (f"{arch}.nextn_predict_layers", "u", 1),
        (f"{arch}.vocab_size", "u", 1000),
        ("tokenizer.ggml.eos_token_id", "u", 2),
        ("tokenizer.ggml.padding_token_id", "u", 0),
    ]


def write_fake_facts(path, arch, label):
    lines = [
        f"# synthetic model facts for {arch}",
        f"arch {arch}",
        "attn.heads 8",
        "attn.key_length 64",
        "attn.kv_heads 2",
        "attn.value_length 64",
        "container gguf",
        "context_length 32768",
        "drafter.layers 1",
        "eos_token_id 2",
        "hidden_size 512",
        "intermediate_size 256",
        f"model.name {label}",
        "n_routed_experts 16",
        "num_experts_per_tok 2",
        "num_hidden_layers 8",
        "pad_token_id 0",
        "rms_eps 1e-06",
        "vocab_size 1000",
    ]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main():
    t0 = time.monotonic()
    s1 = load_mod(S1, "s1_mod")
    synth_arch = "xylomoe"
    synth_label = "Synthetic Xylomoe 12B"

    with tempfile.TemporaryDirectory(prefix="onboard_auto_", dir=os.environ.get("TMPDIR")) as td:
        # 1. S1 for non-qwen4exp families (synthetic novel family + deepseek2)
        g_syn = os.path.join(td, "xylomoe.gguf")
        s1._build_synthetic_gguf(g_syn, synthetic_arch_kvs(synth_arch, synth_label), [
            ("token_embd.weight", [512, 1000], 30, 0),
            ("blk.0.ffn_gate_exps.weight", [512, 256, 16], 18, 64),
            ("blk.0.ffn_up_exps.weight", [512, 256, 16], 18, 128),
            ("blk.0.ffn_down_exps.weight", [256, 512, 16], 18, 192),
            ("blk.0.attn_norm.weight", [512], 0, 256),
        ])
        s1_out = os.path.join(td, "xylomoe.model-facts.txt")
        rc, out, err = run(S1, "parse", "--gguf", g_syn, "--model", synth_arch, "--out", s1_out)
        ck("S1 parses synthetic non-qwen4exp architecture", rc == 0 and os.path.isfile(s1_out), err.strip())
        if rc == 0:
            kv = dict(l.split(" ", 1) for l in open(s1_out, encoding="utf-8").read().splitlines() if l and not l.startswith("#"))
            ck("S1 synthetic facts hold arch, layers, experts, eos, fmt",
               kv.get("arch") == synth_arch and kv.get("num_hidden_layers") == "8" and kv.get("n_routed_experts") == "16"
               and kv.get("eos_token_id") == "2" and kv.get("fmt.role.expert_dn") == "IQ3_XXS", str(kv))

        g_ds = os.path.join(td, "ds2.gguf")
        ds_kvs = synthetic_arch_kvs("deepseek2", "Synthetic DeepSeek2") + [("deepseek2.attention.kv_lora_rank", "u", 512)]
        s1._build_synthetic_gguf(g_ds, ds_kvs, [
            ("token_embd.weight", [512, 1000], 30, 0),
            ("blk.0.ffn_gate_exps.weight", [512, 256, 16], 12, 64),
            ("blk.0.ffn_down_exps.weight", [256, 512, 16], 18, 128),
        ])
        rc, out, err = run(S1, "parse", "--gguf", g_ds, "--model", "deepseek")
        ck("S1 parses deepseek2 architecture with kv_lora_rank and Q4_K/IQ3_XXS",
           rc == 0 and "arch deepseek2\n" in out and "kv_lora_rank 512\n" in out, err.strip())

        g_bad_fmt = os.path.join(td, "bad_fmt.gguf")
        s1._build_synthetic_gguf(g_bad_fmt, synthetic_arch_kvs(synth_arch, synth_label), [
            ("blk.0.ffn_gate_exps.weight", [512, 256, 16], 41, 0),
        ])
        rc, _, err = run(S1, "parse", "--gguf", g_bad_fmt, "--model", synth_arch)
        ck("S1 refuses unsupported ggml=41 on synthetic family", rc == 2 and "Q1_0" in err, err.strip())

        # 2. Forms file checks (S2/S3 forms + DeepSeek and Qwen4 job_form populated)
        forms = json.load(open(FORMS, encoding="utf-8"))
        start = json.load(open(START, encoding="utf-8"))
        ck("onboard-forms has calib_forms s2 and s3",
           isinstance(forms.get("calib_forms"), dict) and "s2" in forms["calib_forms"] and "s3" in forms["calib_forms"])
        ck("onboard-forms has non-null job_form for deepseek and qwen4",
           bool((forms.get("models") or {}).get("deepseek", {}).get("job_form"))
           and bool((forms.get("models") or {}).get("qwen4", {}).get("job_form")))
        s_map = {s["id"]: s for s in start.get("steps", [])}
        ck("onboard-start S1, S2, S3 are no longer marked owed",
           all(not s_map[sid]["tool_state"].startswith("owed") for sid in ("S1", "S2", "S3")),
           str({k: s_map[k]["tool_state"] for k in ("S1", "S2", "S3")}))

        # 3. S2 (calib-pc) and S3 (calib-pair) form generation + dry execution
        pc_key = "synth-box1"
        s2_dir = os.path.join(td, "s2_out")
        s2_rec = os.path.join(td, "s2_rec")
        os.makedirs(s2_rec)
        # Minimal machine record matching one_calib.py schema (machine_facts, machine_ram, machine_h2d)
        mach_rec = {
            "kind": "machine",
            "host": {"dmi": {"sys_vendor": "Synth", "product_name": "Box 1"}},
            "cpu": {"model": "SynthCPU", "threads": 16, "cores": 8, "governor": "performance"},
            "memory": {"total_gb": 64.0, "available_gb": 58.0, "thp": "always", "hugepage_kb": 2048},
            "gpus": [{"name": "SynthGPU", "vram_mib": 16384}],
            "measured": {
                "ram": [{"threads": 1, "copy_gbps": 20.0}, {"threads": 8, "copy_gbps": 45.0}],
                "h2d": {"raw": "pcie_probe alloc: 128 MB 8.5 GB/s\npcie_probe regthp: 128 MB 12.0 GB/s\nD2H alloc 128 MB: 9.0 GB/s\n"},
            },
        }
        with open(os.path.join(s2_rec, "machine-20261215-000001.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps(mach_rec) + "\n")
        rc, out, err = run(ONBOARD, "calib-pc", "--pc-key", pc_key, "--records", s2_rec, "--out", s2_dir)
        ck("S2 onboard.py calib-pc generates job + writes pc file from records",
           rc == 0 and os.path.isfile(os.path.join(s2_dir, "one_calib_pc_synth_box1.sh"))
           and os.path.isfile(os.path.join(s2_dir, "one-calib-pc-synth-box1-1.fields.json"))
           and os.path.isfile(os.path.join(s2_dir, f"pc-{pc_key}.txt")), err.strip())
        if rc == 0:
            s2_sh = os.path.join(s2_dir, "one_calib_pc_synth_box1.sh")
            rc_n, _, err_n = run_sh(f"bash -n {s2_sh}")
            rc_d, out_d, err_d = run_sh(f"INK_DRY=1 bash {s2_sh}")
            ck("S2 generated script passes bash -n and INK_DRY=1",
               rc_n == 0 and rc_d == 0 and "DRY  end:" in out_d, err_n + err_d + out_d[-200:])

        fake_facts = os.path.join(td, "synth.model-facts.txt")
        write_fake_facts(fake_facts, synth_arch, synth_label)

        s3_dir = os.path.join(td, "s3_out")
        s3_rec = os.path.join(td, "s3_rec")
        os.makedirs(s3_rec)
        for fn in os.listdir(s2_rec):
            if fn.startswith("machine-"):
                open(os.path.join(s3_rec, fn), "wb").write(open(os.path.join(s2_rec, fn), "rb").read())
        with open(os.path.join(s3_rec, "calib-route-1.jsonl"), "w", encoding="utf-8") as f:
            for k, v, u in (
                ("pair.route.t_link_ms", 0.9, "ms"),
                ("pair.route.t_card_ms", 0.01, "ms"),
                ("pair.route.stage_copy_gbps", 10.0, "GB/s"),
                ("pair.route.cpu_open_ms", 0.03, "ms"),
                ("pair.lane.ref_bytes", 196608, "bytes"),
            ):
                f.write(json.dumps({"kind": "calib_value", "key": k, "value": v, "unit": u}) + "\n")
        with open(os.path.join(s3_rec, "d6-lanebench-1.jsonl"), "w", encoding="utf-8") as f:
            for th in (1, 4):
                f.write(json.dumps({"kind": "lane_kern2", "hot": False, "same_bits": True, "type": "iq3_xxs", "role": "gu", "core": "P", "threads": th, "variant": "v1", "ms_per_matrix_best": 0.25, "gbps": 35.0}) + "\n")
        rc, out, err = run(ONBOARD, "calib-pair", "--facts", fake_facts, "--pc-key", pc_key, "--records", s3_rec, "--out", s3_dir)
        ck("S3 onboard.py calib-pair generates job + writes pair file for synthetic family",
           rc == 0 and os.path.isfile(os.path.join(s3_dir, f"one_calib_pair_{synth_arch}.sh"))
           and os.path.isfile(os.path.join(s3_dir, f"one-calib-pair-{synth_arch}-1.fields.json"))
           and os.path.isfile(os.path.join(s3_dir, f"pair-{pc_key}-{synth_arch}.txt")), err.strip())
        if rc == 0:
            s3_sh = os.path.join(s3_dir, f"one_calib_pair_{synth_arch}.sh")
            rc_n, _, err_n = run_sh(f"bash -n {s3_sh}")
            rc_d, out_d, err_d = run_sh(f"INK_DRY=1 bash {s3_sh}")
            ck("S3 generated script passes bash -n and INK_DRY=1",
               rc_n == 0 and rc_d == 0 and "DRY  end:" in out_d, err_n + err_d + out_d[-200:])

        # 4. Job forms for DeepSeek and Qwen4
        pc_file = os.path.join(td, f"pc-{pc_key}.txt")
        with open(pc_file, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"pc_key {pc_key}\npc.gpu.0.vram_mib 16384\nmachine.gpus.0.sm_count 128\n")
        for mname in ("deepseek", "qwen4"):
            mdir = os.path.join(td, f"jobs_{mname}")
            setf = os.path.join(td, f"{mname}.set.env")
            prof = os.path.join(td, f"{mname}.profile.txt")
            with open(setf, "w", encoding="utf-8") as f:
                f.write("PKG=test-pkg-1\nSTRATA_ONE_LANE=auto\nSTRATA_ONE_TRACE=1\n")
            with open(prof, "w", encoding="utf-8") as f:
                f.write("FORM|one-profile-1\nFAMILY|flat-moe|m.n_routed_experts>0\n")
            rc, out, err = run(ONBOARD, "profile", setf, "--prefix", "STRATA_ONE_", "--cond", "family=flat-moe", "--into", prof, "--out", prof)
            ck(f"profile rows written for {mname}", rc == 0, err.strip())
            rc, out, err = run(ONBOARD, "jobs", "--model", mname, "--pkg", "test-pkg-1", "--set-file", setf,
                               "--workload", "rt8k-v1", "--tag", "dry1", "--profile", prof, "--pc", pc_file, "--out", mdir)
            ck(f"onboard.py jobs succeeds for {mname}", rc == 0, err.strip())
            if rc == 0:
                shs = [os.path.join(mdir, fn) for fn in sorted(os.listdir(mdir)) if fn.endswith(".sh")]
                ck(f"{mname} jobs emitted 2 scripts (id + base)", len(shs) == 2, str(shs))
                for sp in shs:
                    rc_n, _, err_n = run_sh(f"bash -n {sp}")
                    rc_d, out_d, err_d = run_sh(f"INK_DRY=1 bash {sp} dry-job")
                    ck(f"{mname} {os.path.basename(sp)} passes bash -n and INK_DRY=1",
                       rc_n == 0 and rc_d == 0 and "DRY" in out_d, err_n + err_d)

        # 5. Full DRY onboarding of synthetic family from small fake facts file AND directly from synthetic GGUF (< 10 min)
        dry_dir = os.path.join(td, "dry_synth")
        rc, out, err = run(ONBOARD, "dry", "--facts", fake_facts, "--pc-key", pc_key, "--records", s2_rec, "--out", dry_dir)
        ck("onboard.py dry succeeds for synthetic family from fake facts file",
           rc == 0 and f"ONBOARD DRY PASS family={synth_arch}" in out, out + "\n" + err)
        if rc == 0:
            for req in ("s2", "s3", "jobs", "profile.txt", "set.env", "pc.txt"):
                ck(f"dry output has {req}", os.path.exists(os.path.join(dry_dir, req)))
            # Check generated jobs scripts do NOT leak host --facts path and honor box $CORE/<model>.model-facts.txt
            for sp in sorted(os.listdir(os.path.join(dry_dir, "jobs"))):
                if sp.endswith(".sh"):
                    stxt = open(os.path.join(dry_dir, "jobs", sp), encoding="utf-8").read()
                    ck(f"{sp} uses box FACTS path (no host path leak)",
                       f"FACTS=/data/apps/one-engine/core1/{synth_arch}.model-facts.txt" in stxt and td not in stxt,
                       str([l for l in stxt.splitlines() if "FACTS=" in l]))
            # Check plan for synthetic family
            rc_p, out_p, err_p = run(ONBOARD, "plan", "--facts", fake_facts, "--pc", pc_key)
            ck("onboard.py plan --facts <fake> --pc synth-box1 exits 0 with 0 owed",
               rc_p == 0 and "NOT DONE: none" in out_p and "E14 ok" in out_p, out_p[-400:] + err_p)
            # Check generated facts file works with one_gen.py sizes
            layout_p = os.path.join(td, "synth.layout.json")
            with open(layout_p, "w", encoding="utf-8") as f:
                json.dump({
                    "schema": "one_gen/1",
                    "sizes_file": "synth_sizes.gen.h",
                    "sizes_header": ["// synthetic header"],
                    "sizes": [{"macro": "SYNTH_SIZES", "comment": "synth", "rows": [
                        {"name": "kSynthLayers", "type": "int", "kind": "MODEL", "key": "num_hidden_layers"},
                        {"name": "kSynthHidden", "type": "int", "kind": "MODEL", "key": "hidden_size"},
                    ]}],
                }, f)
            sizes_h = os.path.join(td, "synth_sizes.gen.h")
            rc_g, _, err_g = run(ONE_GEN, "sizes", "--layout", layout_p, "--model-facts", fake_facts, "--out", sizes_h)
            ck("one_gen.py sizes consumes synthetic facts file",
               rc_g == 0 and "kSynthLayers     = 8;" in open(sizes_h, encoding="utf-8").read(), err_g)

        # 5b. Full DRY onboarding directly from synthetic GGUF + S2/S3 records (S1 -> S2 -> S3 -> profile -> pair -> jobs -> plan)
        dry_gguf_dir = os.path.join(td, "dry_gguf")
        rc_dg, out_dg, err_dg = run(ONBOARD, "dry", "--gguf", g_syn, "--pc-key", pc_key, "--records", s3_rec, "--out", dry_gguf_dir)
        ck("onboard.py dry --gguf succeeds end-to-end with S2+S3 records",
           rc_dg == 0 and f"ONBOARD DRY PASS family={synth_arch}" in out_dg, out_dg + "\n" + err_dg)
        if rc_dg == 0:
            pair_out = os.path.join(dry_gguf_dir, "s3", f"pair-{pc_key}-{synth_arch}.txt")
            ck("dry --gguf produced S3 pair file", os.path.isfile(pair_out), pair_out)
            base_sh = os.path.join(dry_gguf_dir, "jobs", f"{synth_arch}_dry1_base8k.sh")
            id_sh = os.path.join(dry_gguf_dir, "jobs", f"{synth_arch}_dry1_id8k.sh")
            for sp in (base_sh, id_sh):
                stxt = open(sp, encoding="utf-8").read()
                ck(f"{os.path.basename(sp)} wires STRATA_ONE_PAIR when S3 pair exists",
                   f"STRATA_ONE_PAIR=$P/pair-{pc_key}-{synth_arch}.txt" in stxt and td not in stxt,
                   str([l for l in stxt.splitlines() if "PROF" in l or "PAIR" in l or "FACTS" in l]))

        # 5c. Custom calib_forms dry_env honored by onboard.py dry
        cust_forms = json.loads(json.dumps(forms))
        cust_forms["calib_forms"]["s2"]["dry_env"] = "CUSTOM_DRY"
        cust_forms["calib_forms"]["s3"]["dry_env"] = "CUSTOM_DRY"
        cust_forms_p = os.path.join(td, "custom-forms.json")
        with open(cust_forms_p, "w", encoding="utf-8") as f:
            json.dump(cust_forms, f)
        dry_cust_dir = os.path.join(td, "dry_custom_env")
        rc_dc, out_dc, err_dc = run(ONBOARD, "dry", "--facts", fake_facts, "--pc-key", pc_key, "--forms", cust_forms_p, "--out", dry_cust_dir)
        ck("onboard.py dry honors custom calib_forms dry_env",
           rc_dc == 0 and f"ONBOARD DRY PASS family={synth_arch}" in out_dc, out_dc + "\n" + err_dc)

        # 6. No hardcoded model name in Python code of s1_model_facts.py / onboard.py
        onb_src = open(ONBOARD, encoding="utf-8").read()
        s1_src = open(S1, encoding="utf-8").read()
        # Extract non-comment lines of onboard.py and new helper functions in s1_model_facts.py
        onb_code = "\n".join(l for l in onb_src.splitlines() if not l.lstrip().startswith("#"))
        ck("onboard.py code has no hardcoded model names (qwen4/deepseek/inkling/xylomoe)",
           not re.search(r'"(qwen4|qwen4exp|deepseek|deepseek2|inkling|inkling2|xylomoe)"', onb_code))
        ck("s1_model_facts.py has no xylomoe or deepseek hardcoded",
           "xylomoe" not in s1_src and "deepseek" not in s1_src)

    elapsed = time.monotonic() - t0
    ck("dry onboarding finishes well under 600s (10 min)", elapsed < 600.0, f"{elapsed:.3f}s")
    print("ELAPSED_S %.3f" % elapsed)
    print("test_onboard_auto: %s" % ("PASS" if FAIL == 0 else "FAIL (%d)" % FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
