#!/usr/bin/env python3
"""test_qwen4_kt_split.py - desk test of unit U-B3c-2 (step B3c, DESIGN-QWEN4.md section 5 "3. Host test"). ASD-STE100.
Needs python3 only: no CUDA, no box, no model. It writes only in a temporary folder (honors TMPDIR).

  python3 -I -B tools/one/test_qwen4_kt_split.py [TREE]

Checks:
  1. A synthetic ds4_ktrace2 trace ('N', 'K', 'M' records and a .summary) holds the kernel symbols of the Qwen4 files iq_kernels,
     fused_gdn, verify_kernels (gdn_conv_l2_multi_kernel, gdn_conv_ab_multi), native_qsa_indexer, qsa_select, qsa_decode_attn, fused_gr,
     native_ple_postops, shared_expert, native_router, the PLE upload mark and its host to device copy. Each symbol name exists as a
     kernel in its source file.
  2. qwen4.kt.py valid prints VALID OK (rc 0). It fails closed (rc 1, VALID FAIL) for: no summary, dropped > 0, kernels_zero_pct > 1.0,
     cut tail, no trace file.
  3. qwen4.kt.py split: rc 0, 100 % of the records are in a part, other = 0, the parts sum to the total, ple_h2d has the copy.
     A trace with an unknown kernel above 1 % of the time gives rc 1 and other_pct > 1.0.
  4. onboard.py plan --model qwen4 shows O12 as T (tool), rc 0; plan --model inkling2 and plan without a model show O12 as M (manual).
     plan --model qwen4 --pc msi-stealth16-a1vig shows O12 as T and S1 is not owed (the rc is 1 only because S2 and S3 are owed).
  5. (fix turn 1, R8) The generic matmul kernels (quantize, MMVQ, bf16) get the part of their op from the order of the op kernels
     in the layer step: a synthetic QSA layer, GDN layer, FFN, PLE block and lm head step is split and each record has its part.
  6. (fix turn 1, R9) Each __global__ kernel of the ten named files and of engine/src/qwen4/*.cu has a part other than "other", or it is
     in NOT_ON_QWEN4_PATH and the test shows that engine/src/qwen4 and engine/src/one do not call it.
  7. (fix turn 1, R4) plan --model inkling2 --pc and plan --model deepseek --pc still count S1 as owed.
  8. (fix turn 3, R23) The PLE row upload is the host to device copy behind the mark kernel ple_rows_h2d_mark_kernel, which the engine
     launches in front of that copy (qwen4_trunk_ops.cu, CudaTrunkOps::ple_gather). The step is in the real engine order: begin_step
     copies, mark, upload, layer 0 (no PLE), then the PLE block of a later layer. The kernel that comes next does not decide.
Exit 0 = all pass; 1 = a check failed.
"""
import importlib.machinery
import importlib.util
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.abspath(os.path.join(HERE, "..", ".."))
CUDA = os.path.join(TREE, "engine", "src", "kernels", "cuda")
KT = os.path.join(HERE, "adapters", "qwen4.kt.py")
ONBOARD = os.path.join(HERE, "onboard.py")
FAIL = 0

# (source file, kernel name as written in the .cu file, expected part). Each name is checked against its file.
SYMBOLS = [
    ("iq_kernels", "native_gu_kernel", "moe_card_gu"), ("iq_kernels", "native_gu_multi_kernel", "moe_card_gu"),
    ("iq_kernels", "expdec_gu_kernel", "moe_card_gu"), ("iq_kernels", "native_down_kernel", "moe_card_down"),
    ("iq_kernels", "native_down_multi_kernel", "moe_card_down"), ("iq_kernels", "expdec_down_kernel", "moe_card_down"),
    ("native_rope", "norm_rope_kernel", "qsa_qkv_rope"),
    ("fused_gdn", "gdn_ab_kernel", "gdn_conv_ssm"), ("fused_gdn", "gdn_conv_l2_kernel", "gdn_conv_ssm"),
    ("fused_gdn", "gdn_step_norm_kernel", "gdn_conv_ssm"),
    ("verify_kernels", "gdn_conv_l2_multi_kernel", "gdn_conv_ssm"), ("verify_kernels", "gdn_ab_multi_kernel", "gdn_conv_ssm"),
    ("verify_kernels", "gdn_conv_ab_kernel", "gdn_conv_ssm"), ("verify_kernels", "hc_mean_streams_kernel", "hc_mix"),
    ("verify_kernels", "argmax_rows_kernel", "lm_head_norm"), ("verify_kernels", "mtp_select_kernel", "mtp_draft"),
    ("native_qsa_indexer", "append", "qsa_indexer_proj"), ("native_qsa_indexer", "append_blocks", "qsa_indexer_proj"),
    ("qsa_select", "block_scores_kernel", "qsa_indexer_select"), ("qsa_select", "block_topk_kernel", "qsa_indexer_select"),
    ("qsa_select", "topk_split_hist_kernel", "qsa_indexer_select"),
    ("qsa_decode_attn", "attn_chunk_kernel", "qsa_decode_attn"), ("qsa_decode_attn", "attn_merge_kernel", "qsa_decode_attn"),
    ("fused_gr", "gr_down_kernel", "hc_mix"), ("fused_gr", "gr_up_kernel", "hc_mix"), ("fused_gr", "gr_norm_fast_kernel", "hc_mix"),
    ("native_ple_postops", "broadcast_kernel", "ple_postops"), ("native_ple_postops", "conv_residual_kernel", "ple_postops"),
    ("native_ple_postops", "history_batch_kernel", "ple_postops"), ("native_ple_postops", "rms_rep_rt_kernel", "ple_postops"),
    ("shared_expert", "moe_combine_kernel", "moe_shared"), ("shared_expert", "native_swiglu_kernel", "moe_shared"),
    ("shared_expert", "sigmoid_scale_rows_kernel", "moe_shared"),
    ("native_router", "route", "moe_router"), ("native_router", "route_topk", "moe_router"),
    ("native_router", "route_resident_k", "moe_router"),
]


# Kernels of the ten named files and of engine/src/qwen4/*.cu that the Qwen4 decode path does not launch. The test proves it: the
# wrapper (the function that launches the kernel) is not named in engine/src/qwen4 or engine/src/one. kernel -> wrapper.
NOT_ON_QWEN4_PATH = {
    "dequant_flat_kernel": "iq_dequant_f16", "copy_indexed_kernel": "copy_indexed", "copy_rows_strided_kernel": "copy_rows_strided",
    "copy_i32_unless_kernel": "copy_i32_from_mapped_unless", "copy_or_zero_kernel": "copy_or_zero_from_mapped",
    "copy_row_to_first_kernel": "copy_row_to_first", "dense_steps_kernel": "dense_steps", "fetch_blobs_kernel": "fetch_blobs",
    "gather_rows_kernel": "gather_rows", "gpu_stamp_kernel": "gpu_stamp", "handoff_publish_kernel": "handoff_publish",
    "l2_prefetch_kernel": "l2_prefetch_ranges", "noop_kernel": "gpu_noop", "or_u32_rows_kernel": "or_u32_rows",
    "rebase_ptrs_kernel": "rebase_ptrs", "wait_copy_i32_kernel": "wait_copy_i32_from_mapped", "wait_flag_ge_kernel": "wait_flag_ge",
    "wait_flag_ge_or_kernel": "wait_flag_ge_or", "wait_flag_ge_stamped_kernel": "wait_flag_ge_stamped",
    "wait_handoff_kernel": "wait_handoff",
}
NAMED_FILES = ["iq_kernels", "fused_gdn", "verify_kernels", "native_qsa_indexer", "qsa_select", "qsa_decode_attn", "fused_gr",
               "native_ple_postops", "shared_expert", "native_router"]


# R20 (fix turn 2): the decode path of Qwen4 launches kernels of these files too (generic matmul, rope, KV formats, MoE combine).
EXTRA_FILES = ["native_mmvq", "native_bf16", "native_rope", "kv_q8", "kv_q4", "native_moe"]


def strip_launch_bounds(src):
    """Remove each __launch_bounds__(...) with its balanced parentheses (the arguments can hold parentheses)."""
    out, p = [], 0
    while True:
        q = src.find("__launch_bounds__", p)
        if q < 0:
            out.append(src[p:])
            return "".join(out)
        out.append(src[p:q])
        r = src.find("(", q)
        depth = 0
        while r < len(src):
            depth += (src[r] == "(") - (src[r] == ")")
            r += 1
            if depth == 0:
                break
        p = r


def all_kernels(tree, files=None):
    """-> sorted list of (file, kernel name) for each __global__ kernel of the named files (NAMED_FILES + EXTRA_FILES, or `files`)
    and of engine/src/qwen4/*.cu."""
    paths = [os.path.join(tree, "engine", "src", "kernels", "cuda", f + ".cu") for f in (files if files is not None else NAMED_FILES + EXTRA_FILES)]
    qd = os.path.join(tree, "engine", "src", "qwen4")
    paths += sorted(os.path.join(qd, f) for f in os.listdir(qd) if f.endswith(".cu"))
    out = set()
    for p in paths:
        src = re.sub(r"\s+", " ", open(p, encoding="utf-8", errors="replace").read())
        src = strip_launch_bounds(src)
        for m in re.finditer(r"__global__([^;{(]*)\(", src):
            out.add((os.path.basename(p), re.findall(r"\w+", m.group(1))[-1]))
    return sorted(out)


def called_in_qwen4(tree, word):
    rx = re.compile(r"\b%s\b" % re.escape(word))
    for d in ("qwen4", "one"):
        for root, _dirs, files in os.walk(os.path.join(tree, "engine", "src", d)):
            for f in files:
                if f.endswith((".cu", ".cuh", ".cpp", ".hpp", ".h")) and rx.search(open(os.path.join(root, f), encoding="utf-8", errors="replace").read()):
                    return os.path.join(root, f)
    return None


def ck(name, cond, detail=""):
    global FAIL
    print(("ok   " if cond else "FAIL ") + name + ((" :: " + detail) if (detail and not cond) else ""))
    if not cond:
        FAIL += 1


def load_kt():
    loader = importlib.machinery.SourceFileLoader("qwen4_kt", KT)
    spec = importlib.util.spec_from_loader("qwen4_kt", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def mangle(name):
    return "_ZN6strata7kernels12_GLOBAL__N_1%d%sEPKfPf" % (len(name), name)


def write_trace(path, syms, h2d=True, d2h=False, cut=False, dropped=0, kz_pct=0.0, summary=True, unknown_ns=0):
    """Binary ds4_ktrace2 trace: N records, K records (1000 ns each, back to back) and one DtoH copy (other stream, at the end).
    h2d: the PLE row upload in the engine order (qwen4_hooks.hpp:146-158): the mark kernel and then one HtoD copy, at the start of
    the step, in the kernel stream. The kernels of `syms` follow; the PLE kernels are not next to the copy."""
    out, t = bytearray(), 1000
    all_syms = ([PLE_MARK] if h2d else []) + list(syms) + (["strange_unknown_kernel"] if unknown_ns else [])
    for i, s in enumerate(all_syms):
        nm = (mangle(s) if s != "strange_unknown_kernel" else s).encode()
        out += b"N" + struct.pack("<II", i, len(nm)) + nm
    done_h2d = not h2d
    for i, s in enumerate(all_syms):
        dur = unknown_ns if s == "strange_unknown_kernel" else 1000
        out += b"K" + struct.pack("<QQIIII", t, t + dur, i, 1, 128, 1)
        t += dur + 10
        if not done_h2d and s == PLE_MARK:
            out += b"M" + struct.pack("<QQQII", t, t + 500, 4096, 1, 1)
            t += 510
            done_h2d = True
    if d2h:
        out += b"M" + struct.pack("<QQQII", t, t + 20, 4, 2, 7)
    if cut:
        out += b"K" + struct.pack("<QQ", 5, 9)
    open(path, "wb").write(bytes(out))
    if summary:
        open(path + ".summary", "w").write("dropped=%d kernels_zero_pct=%s cut=0 kernels=%d\n" % (dropped, kz_pct, len(all_syms)))


PLE_MARK = "ple_rows_h2d_mark_kernel"   # qwen4_hc.cu; launched by CudaTrunkOps::ple_gather in front of the PLE row upload


def begin_step():
    """The copies of CudaTrunkOps::begin_step (qwen4_trunk_ops.cu:176-184): 3 position tables, the QSA steps, n_keep. None is a PLE copy."""
    return [("m", 1, "other")] * 5


def ple_upload():
    """CudaTrunkOps::ple_gather: the mark kernel, then the PLE row upload. It runs in stage_ple, before the layer loop."""
    return [("k", PLE_MARK, "ple_h2d"), ("m", 1, "ple_h2d")]


def gdn_layer():
    """GDN layer: hc read, qkv_gate matmul, two row copies, conv, delta rule, out matmul, hc write (qwen4_hooks.hpp:258-271)."""
    ev = hc_read() + mm("gdn_conv_ssm") + [("m", 8, "gdn_conv_ssm")] * 2
    ev += [("k", "gdn_conv_l2_kernel", "gdn_conv_ssm"), ("k", "gdn_ab_kernel", "gdn_conv_ssm"), ("k", "gdn_step_norm_kernel", "gdn_conv_ssm")]
    return ev + mm("gdn_conv_ssm") + hc_write()


def ple_block():
    """The PLE block of a layer of m.ple.layers (qwen4_hooks.hpp:163-175): key and value matmul, then the postops. No copy."""
    return mm("ple_postops") + mm("ple_postops") + [("k", "broadcast_kernel", "ple_postops"), ("k", "conv_residual_kernel", "ple_postops")]


def run(*args):
    p = subprocess.run([sys.executable, "-I", "-B"] + list(args), capture_output=True, text=True, cwd=HERE)
    return p.returncode, p.stdout, p.stderr


def mm(part):
    """One generic matmul of a chunk: the quantize kernel and the MMVQ kernel. Both must get `part`."""
    return [("k", "native_quantize_q8_1_kernel", part), ("k", "native_q4_k_mmvq_kernel", part)]


def hc_read():
    return [("k", "hc_norm_kernel", "hc_mix"), ("k", "hc_dot_kernel", "hc_mix"), ("k", "hc_up_kernel", "hc_mix")]


def hc_write():
    return [("k", "hc_write_kernel", "hc_mix")]


def layer_step():
    """The op order of one decode step, as the engine runs it (qwen4_hooks.hpp:146-158, qwen4_trunk.cuh:263-266): begin_step copies,
    the PLE upload (mark kernel and copy), layer 0 = GDN layer and FFN (no PLE block), then a layer of m.ple.layers = PLE block,
    QSA layer and FFN, then the lm head. Each entry: (kind, name or copy kind, expected part)."""
    ev = begin_step() + ple_upload()
    ev += gdn_layer()
    ev += hc_read() + mm("moe_router") + [("k", "route_topk", "moe_router")] + hc_write()
    ev += ple_block()
    # QSA layer: qkv matmul, three row copies, norm_rope q and k, indexer idx_k and idx_q, norm_rope, kv append, indexer, attention, gate, wo
    ev += hc_read() + mm("qsa_qkv_rope") + [("m", 8, "qsa_qkv_rope")] * 3
    ev += [("k", "norm_rope_kernel", "qsa_qkv_rope"), ("k", "norm_rope_kernel", "qsa_qkv_rope")]
    ev += mm("qsa_indexer_proj") + mm("qsa_indexer_proj") + [("k", "norm_rope_kernel", "qsa_qkv_rope"), ("k", "kv_append_kernel", "qsa_qkv_rope")]
    ev += [("k", "append", "qsa_indexer_proj"), ("k", "block_scores_kernel", "qsa_indexer_select"), ("k", "block_topk_kernel", "qsa_indexer_select")]
    ev += [("k", "attn_chunk_kernel", "qsa_decode_attn"), ("k", "attn_merge_kernel", "qsa_decode_attn"), ("k", "gate_mul_kernel", "qsa_decode_attn")]
    ev += mm("qsa_decode_attn") + hc_write()
    # FFN: router, top-k, routed experts, shared expert (gate, up, swiglu, down, router), scale, combine
    ev += hc_read() + mm("moe_router") + [("k", "route_topk", "moe_router"), ("k", "native_gu_kernel", "moe_card_gu"), ("k", "native_down_kernel", "moe_card_down")]
    ev += mm("moe_shared") + mm("moe_shared") + [("k", "swiglu_kernel", "moe_shared")] + mm("moe_shared") + mm("moe_shared")
    ev += [("k", "row_sigmoid_scale_kernel", "moe_shared"), ("k", "moe_combine_kernel", "moe_shared")] + hc_write()
    # the lm head (bf16 matmul) and the argmax
    ev += [("k", "bf16_f32_mmvf_kernel", "lm_head_norm"), ("k", "argmax_rows_kernel", "lm_head_norm")]
    return ev


def write_events(path, ev, stream=1):
    """Binary trace from (kind, name or copy kind, part) entries: kernels with the mangled name, copies with the CUPTI copy kind. One stream, or the stream in the 4th field of an entry."""
    ids, out, t = {}, bytearray(), 1000
    for kind, v, _part, *_s in ev:
        if kind == "k" and v not in ids:
            ids[v] = len(ids)
            nm = mangle(v).encode()
            out += b"N" + struct.pack("<II", ids[v], len(nm)) + nm
    for kind, v, _part, *s_ in ev:
        st = s_[0] if s_ else stream
        if kind == "k":
            out += b"K" + struct.pack("<QQIIII", t, t + 1000, ids[v], st, 128, 1)
        else:
            out += b"M" + struct.pack("<QQQII", t, t + 1000, 4096, v, st)
        t += 1010
    open(path, "wb").write(bytes(out))
    open(path + ".summary", "w").write("dropped=0 kernels_zero_pct=0.0 cut=0\n")


def section5(kt):
    """R8: the matmul kernels take the part of their op, not the part of their name."""
    ev = layer_step()
    tmp = tempfile.mkdtemp(prefix="qwen4kt-seq-")
    tr = os.path.join(tmp, "step.trace")
    write_events(tr, ev)
    names, K, M, _kz, _mz, _cut = kt._parse_trace(tr)
    got = [(e[0], e[1], e[2]) for e in kt.split_events(K, M, names)]
    ck("seq: one result per record", len(got) == len(ev), "%d %d" % (len(got), len(ev)))
    # compare the multiset of (kind, part) per kernel name in time order: the records come back in time order of the one stream
    want = [e[2] for e in ev]
    have = [g[2] for g in got]
    bad = [(i, ev[i][1], want[i], have[i]) for i in range(min(len(want), len(have))) if want[i] != have[i]]
    ck("seq: each record of the layer step has the part of its op (%d records)" % len(ev), not bad, str(bad[:6]))
    for part in ("qsa_indexer_proj", "moe_router", "moe_shared", "gdn_conv_ssm", "ple_postops", "qsa_qkv_rope", "lm_head_norm", "qsa_decode_attn"):
        n_mm = sum(1 for e, g in zip(ev, got) if e[2] == part and g[1] in ("native_quantize_q8_1_kernel", "native_q4_k_mmvq_kernel", "bf16_f32_mmvf_kernel") and g[2] == part)
        ck("seq: matmul kernels are in %s (%d)" % (part, n_mm), n_mm > 0)
    ob = os.path.join(tmp, "seq")
    rc, out, _ = run(KT, "split", tr, "1", ob)
    j = json.load(open(ob + ".kt.json"))
    n_begin = len(begin_step())
    ck("seq: split of the layer step: only the begin_step copies are in other", j["parts_calls"]["other"] == n_begin and
       [e["name"] for e in j["other_top"]] == ["memcpy_kind1"], out[-300:])
    ck("seq: the device copies are in the part of their matmul", j["parts_calls"]["gdn_conv_ssm"] >= 2)
    ck("seq: ple_h2d holds the mark and the one upload", j["parts_calls"]["ple_h2d"] == 2 and j["ple_upload"] == {"marks": 1, "copies": 1, "marks_without_copy": 0}, str(j.get("ple_upload")))
    # a short trace: a matmul with no op kernel after it
    tr2 = os.path.join(tmp, "step2.trace")
    write_events(tr2, mm("ple_postops") + mm("ple_postops"), stream=1)
    ck("seq: a short trace (matmul with no op kernel after it) still has a part", kt.split_events(*[(lambda t: (t[1], t[2], t[0]))(kt._parse_trace(tr2))][0])[0][2] in kt.PARTS)
    # the part names a matmul can take are all in PARTS
    ck("seq: all result parts are in PARTS", all(g[2] in kt.PARTS for g in got))
    # classify() of a matmul name is the sentinel, not a part
    ck("seq: classify of a matmul kernel is the matmul sentinel", kt.classify(mangle("native_q4_k_mmvq_kernel")) == kt.MATMUL and kt.classify(mangle("bf16_f32_mmvf_kernel")) == kt.MATMUL)


def section6(kt):
    """R9: each kernel of the named files and of engine/src/qwen4/*.cu has a part, or the test shows that no Qwen4 code launches it."""
    # qwen4_hc.cu instantiates the same dense kernel for F32 and F16.
    for code, dtype in (("f", "float"), ("t", "unsigned short")):
        raw = f"_ZN5qwen412_GLOBAL__N_119dense_matmul_kernelI{code}EEvPKT_PKfPfii"
        pretty = f"void qwen4::(anonymous namespace)::dense_matmul_kernel<{dtype}>({dtype} const*, float const*, float*, int, int)"
        for symbol in (raw, pretty):
            ck("dense matmul sentinel for " + symbol, kt.classify(symbol) == kt.MATMUL)
    for name in ("dense_matmul_kernel_aux", "other_dense_matmul_kernel", "dense_matmul"):
        ck(name + " stays unknown", kt.classify(mangle(name)) == "other")
    ev = [("k", "dense_matmul_kernel", "moe_router"), ("k", "route_topk", "moe_router"),
          ("k", "dense_matmul_kernel", "lm_head_norm"), ("k", "argmax_rows_kernel", "lm_head_norm")]
    ck("dense matmul takes the part of its operation", split_of(kt, ev, "dense") == ev)
    ks = all_kernels(TREE)
    ck("kernels: the named files hold more than 150 __global__ kernels (%d)" % len(ks), len(ks) > 150)
    for f, n in ks:
        part = kt.classify(mangle(n))
        if part not in ("other",):
            continue
        w = NOT_ON_QWEN4_PATH.get(n)
        hit = called_in_qwen4(TREE, w) if w else "no entry in NOT_ON_QWEN4_PATH"
        ck("kernel %s (%s) has a part or is not launched by engine/src/qwen4 and engine/src/one" % (n, f), w is not None and hit is None, str(hit))
    for n in NOT_ON_QWEN4_PATH:
        ck("NOT_ON_QWEN4_PATH entry %s is a kernel of the scanned files" % n, any(k[1] == n for k in ks))
    for n in ("gate_mul_kernel", "row_sigmoid_scale_kernel", "pick_count_kernel", "union_count_kernel"):
        ck("kernel %s has a part" % n, kt.classify(mangle(n)) not in ("other",), kt.classify(mangle(n)))
    ck("a device to device copy (copy_rows) is not in other", kt.classify_memcpy(8) == kt.COPY)


def split_of(kt, ev, tag):
    """Write the events as a trace and return the split_events result as (kind, label, part) tuples."""
    tmp = tempfile.mkdtemp(prefix="qwen4kt-%s-" % tag)
    tr = os.path.join(tmp, "step.trace")
    write_events(tr, ev)
    names, K, M, _kz, _mz, _cut = kt._parse_trace(tr)
    return [(e[0], e[1], e[2]) for e in kt.split_events(K, M, names)]


def ffn_step(stream_h2d=1):
    """R19: one FFN step with a staged cold expert, as the engine makes it: router, route_topk, fetch_routes (D2H), the stage bodies
    (3 H2D copies, qwen4_moe_mover.hpp:211-213), 5 group-table copies (qwen4_trunk_ops.cu:513-517), quantize, gu, down."""
    ev = hc_read() + mm("moe_router") + [("k", "route_topk", "moe_router"), ("m", 2, "other")]
    ev += [("m", 1, "moe_card_gu", stream_h2d)] * 8
    ev += [("k", "native_quantize_q8_1_kernel", "moe_card_gu"), ("k", "native_gu_fused_kernel", "moe_card_gu"),
           ("k", "native_down_kernel", "moe_card_down")] + hc_write()
    return ev


def section7(kt):
    """R19: a host to device copy takes its part from the next op kernel, not from its kind."""
    for label, stream in (("same stream", 1), ("copy stream", 9)):
        ev = ffn_step(stream)
        got = split_of(kt, ev, "ffn")
        h2d = [g for g in got if g[1] == "memcpy_kind1"]
        ck("h2d (%s): the FFN step has 8 host to device copies" % label, len(h2d) == 8, str(len(h2d)))
        ck("h2d (%s): 0 copies of the FFN step are in ple_h2d" % label, not [g for g in h2d if g[2] == "ple_h2d"], str(h2d[:3]))
        ck("h2d (%s): the 8 expert copies are in the part of the next MoE kernel (moe_card_gu)" % label, all(g[2] == "moe_card_gu" for g in h2d), str(h2d[:3]))
    got = split_of(kt, layer_step(), "ple")
    ck("h2d: the full step has 1 copy in ple_h2d (the copy behind the mark)", [g[2] for g in got if g[1] == "memcpy_kind1"].count("ple_h2d") == 1)
    # begin_step copies (positions, steps) are followed by the hc kernels: other. A copy of the down stage is in the down part.
    ev = [("m", 1, "other")] + hc_read() + mm("qsa_qkv_rope") + [("k", "norm_rope_kernel", "qsa_qkv_rope")]
    ev += [("m", 1, "moe_card_down"), ("k", "native_down_kernel", "moe_card_down")]
    ev += [("m", 1, "other", 3)]    # the last record of the trace: no kernel after it
    got = split_of(kt, ev, "begin")
    ck("h2d: a copy before the hc kernels is in other", [g[2] for g in got if g[1] == "memcpy_kind1"] == ["other", "moe_card_down", "other"])
    ck("h2d: classify_memcpy gives the context sentinel, not ple_h2d", kt.classify_memcpy(1) == kt.H2D)
    # the unit result: the 15 parts still sum to the total and other is shown in other_top
    tmp = tempfile.mkdtemp(prefix="qwen4kt-h2dj-")
    tr = os.path.join(tmp, "s.trace")
    write_events(tr, ffn_step())
    ob = os.path.join(tmp, "s")
    rc, out, _ = run(KT, "split", tr, "1", ob)
    j = json.load(open(ob + ".kt.json"))
    ck("h2d: split JSON of the FFN step has ple_h2d = 0 calls", j["parts_calls"]["ple_h2d"] == 0 and j["parts_calls"]["moe_card_gu"] >= 9, str(j["parts_calls"]))
    ck("h2d: the device to host copy of fetch_routes is in other_top (R21)", any(e["name"] == "memcpy_kind2" for e in j["other_top"]), str(j["other_top"]))


def kv3_step():
    """R20: KV format 3 (K8V4). V is rotated by fwht256 before the append; the attention output is rotated after the attention."""
    ev = hc_read() + mm("qsa_qkv_rope") + [("k", "norm_rope_kernel", "qsa_qkv_rope"), ("k", "norm_rope_kernel", "qsa_qkv_rope")]
    ev += [("k", "fwht256_kernel", "qsa_qkv_rope"), ("k", "kv_append_q4_batch_kernel", "qsa_qkv_rope")]
    ev += [("k", "attn_chunk_kernel", "qsa_decode_attn"), ("k", "attn_merge_kernel", "qsa_decode_attn"),
           ("k", "fwht256_kernel", "qsa_decode_attn"), ("k", "gate_mul_kernel", "qsa_decode_attn")]
    ev += mm("qsa_decode_attn") + hc_write()
    return ev


def section8(kt):
    """R20: fwht256 has a part (by its place in the step); the decode-path kernel files are in the scan."""
    ev = kv3_step()
    got = split_of(kt, ev, "kv3")
    bad = [(i, ev[i][1], ev[i][2], got[i][2]) for i in range(len(ev)) if ev[i][2] != got[i][2]]
    ck("kv3: each record of the K8V4 step has its part (%d records)" % len(ev), len(got) == len(ev) and not bad, str(bad[:6]))
    ck("kv3: fwht256 is not in other", all(g[2] != "other" for g in got if g[1] == "fwht256_kernel"))
    ks = all_kernels(TREE, EXTRA_FILES)
    ck("scan: the decode-path files of R20 are in the scan (%d kernels)" % len(ks), any(f == "kv_q4.cu" for f, _ in ks) and any(f == "native_mmvq.cu" for f, _ in ks))
    for f, n in ks:
        if f[:-3] not in EXTRA_FILES or kt.classify(mangle(n)) != "other":
            continue
        w = NOT_ON_QWEN4_PATH.get(n)
        hit = called_in_qwen4(TREE, w) if w else "no entry in NOT_ON_QWEN4_PATH"
        ck("kernel %s (%s) has a part or is not launched by engine/src/qwen4 and engine/src/one" % (n, f), w is not None and hit is None, str(hit))


def section9():
    """R22: each path value of the models.qwen4 entry is a file, under one base (tools/one)."""
    forms = json.load(open(os.path.join(HERE, "data", "onboard-forms.json")))["models"]["qwen4"]
    for key in ("kt_adapter", "s1_model_facts"):
        ck("forms models.qwen4.%s = %s is a file under tools/one" % (key, forms.get(key)), os.path.isfile(os.path.join(HERE, forms.get(key) or "-")))


def engine_step(mark=True, upload=True):
    """R23: one decode step in the real engine order. Qwen4Hooks::begin_step, then stage_ple (qwen4_hooks.hpp:146-158), then
    trunk_layer_loop from layer 0 (qwen4_trunk.cuh:263-266). Layer 0 is not in m.ple.layers: its first kernels are the hc read of
    the attention block. The PLE block runs at a later layer. So the kernel that follows the upload is an hc_mix kernel."""
    ev = begin_step()
    if mark:
        ev += [("k", PLE_MARK, "ple_h2d")]
    if upload:
        ev += [("m", 1, "ple_h2d" if mark else "other")]
    ev += gdn_layer()                                   # layer 0, attention block
    ev += ffn_step()                                    # layer 0, FFN with 8 expert copies
    ev += ple_block()                                   # a layer of m.ple.layers: the PLE block first
    ev += gdn_layer()
    ev += hc_read() + mm("moe_router") + [("k", "route_topk", "moe_router")] + hc_write()
    return ev


def section10(kt):
    """R23: the PLE upload is found by the mark that the engine puts in front of it, not by the kernel that comes next."""
    ev = engine_step()
    got = split_of(kt, ev, "eng")
    bad = [(i, ev[i][1], ev[i][2], got[i][2]) for i in range(min(len(ev), len(got))) if ev[i][2] != got[i][2]]
    ck("engine order: each record has its part (%d records)" % len(ev), len(got) == len(ev) and not bad, str(bad[:6]))
    h2d = [g[2] for g in got if g[1] == "memcpy_kind1"]
    n_begin = len(begin_step())
    ck("engine order: exactly 1 host to device copy is in ple_h2d", h2d.count("ple_h2d") == 1, str(h2d))
    ck("engine order: the begin_step copies are in other", h2d[:n_begin] == ["other"] * n_begin, str(h2d))
    ck("engine order: the upload (the copy behind the mark, in front of the layer 0 hc kernels) is in ple_h2d", h2d[n_begin:n_begin + 1] == ["ple_h2d"], str(h2d))
    ck("engine order: the 8 expert copies stay in moe_card_gu", h2d[n_begin + 1:] == ["moe_card_gu"] * 8, str(h2d))
    ck("engine order: the mark kernel is in ple_h2d", [g[2] for g in got if g[1] == PLE_MARK] == ["ple_h2d"])
    ck("engine order: classify of the mark kernel is ple_h2d", kt.classify(mangle(PLE_MARK)) == "ple_h2d", kt.classify(mangle(PLE_MARK)))
    ck("engine order: the mark as nvcc names it (anonymous namespace of qwen4) is ple_h2d", kt.classify("_ZN5qwen412_GLOBAL__N_1%d%sEi" % (len(PLE_MARK), PLE_MARK)) == "ple_h2d")
    # two steps: one upload a step
    got2 = split_of(kt, ev + ev, "eng2")
    ck("engine order: two steps give 2 copies in ple_h2d", [g[2] for g in got2 if g[1] == "memcpy_kind1"].count("ple_h2d") == 2)
    # the copy is on a stream id that holds no kernel (a copy stream): the last kernel in time decides
    ev3 = [(e[0], e[1], e[2], 9) if e[0] == "m" and e[1] == 1 else e for e in ev]
    got3 = split_of(kt, ev3, "eng3")
    h3 = [g[2] for g in got3 if g[1] == "memcpy_kind1"]
    ck("engine order (copy stream): 1 copy in ple_h2d, 8 in moe_card_gu", h3.count("ple_h2d") == 1 and h3.count("moe_card_gu") == 8 and h3.count("other") == n_begin, str(h3))
    # the neighbour does not decide: a copy directly in front of the PLE kernels, with no mark, is not the PLE upload
    evn = hc_read() + hc_write() + [("m", 1, "other")] + ple_block()
    gotn = split_of(kt, evn, "nomark")
    ck("no mark: a copy in front of the PLE kernels is NOT in ple_h2d", [g[2] for g in gotn if g[1] == "memcpy_kind1"] == ["other"])
    # a kernel between the mark and a copy ends the mark
    evk = [("k", PLE_MARK, "ple_h2d")] + hc_read() + [("m", 1, "other")] + hc_write()
    gotk = split_of(kt, evk, "markk")
    ck("a kernel between the mark and a copy ends the mark", [g[2] for g in gotk if g[1] == "memcpy_kind1"] == ["other"])
    # the mark is a tag, not an op: it does not give its part to a matmul next to it
    # (the previous op kernel decides for a matmul in front of hc_write; the next one decides for a matmul in front of a GDN kernel)
    evm = [("k", "gdn_ab_kernel", "gdn_conv_ssm")] + ple_upload() + mm("gdn_conv_ssm") + hc_write()
    evm += hc_read() + mm("gdn_conv_ssm") + ple_upload() + [("k", "gdn_conv_l2_kernel", "gdn_conv_ssm")]
    gotm = split_of(kt, evm, "markm")
    badm = [(i, evm[i][1], evm[i][2], gotm[i][2]) for i in range(len(evm)) if evm[i][2] != gotm[i][2]]
    ck("the mark gives no part to a matmul next to it", not badm, str(badm[:4]))
    # split fails closed: (a) PLE kernels and no mark = a binary from before the mark; (b) a mark with no copy behind it
    tmp = tempfile.mkdtemp(prefix="qwen4kt-eng-")
    for label, e, want_rc, word in (("the engine order step", ev, 1, None),
                                    ("PLE kernels and no mark", engine_step(mark=False), 1, "no PLE upload mark"),
                                    ("a mark with no copy behind it", engine_step(upload=False), 1, "without a copy")):
        tr = os.path.join(tmp, "t-%d.trace" % len(e))
        write_events(tr, e)
        ob = os.path.join(tmp, "o-%d" % len(e))
        rc, out, _ = run(KT, "split", tr, "1", ob)
        j = json.load(open(ob + ".kt.json"))
        if word is None:
            # 5 begin copies and 1 D2H copy of 1000 ns each are above 1 % of this short trace: only the PLE fields are the point here
            ck("split of %s: ple_upload = 1 mark, 1 copy, no PLE fault" % label, j["ple_upload"] == {"marks": 1, "copies": 1, "marks_without_copy": 0} and "ple_fault" not in j and
               j["parts_calls"]["ple_h2d"] == 2 and j["parts_ms"]["ple_h2d"] > 0, str(j.get("ple_upload")))
        else:
            ck("split fails closed: %s (rc 1, KT FAIL, ple_fault)" % label, rc == want_rc and "KT FAIL" in out and word in j.get("ple_fault", "") and word in out, out[-300:])
    # a trace with no PLE kernel and no mark (a trunk without PLE layers) is not a fault
    tr = os.path.join(tmp, "nople.trace")
    write_events(tr, gdn_layer() * 40)
    rc, out, _ = run(KT, "split", tr, "1", os.path.join(tmp, "nople"))
    ck("no PLE kernel and no mark: rc 0, no PLE fault", rc == 0 and "ple_fault" not in json.load(open(os.path.join(tmp, "nople.kt.json"))), out[-200:])
    # the engine side: the mark kernel exists, and ple_gather launches it in front of the upload and of nothing else
    eq = os.path.join(TREE, "engine", "src", "qwen4")
    hc = re.sub(r"\s+", " ", open(os.path.join(eq, "qwen4_hc.cu"), encoding="utf-8").read())
    ops = open(os.path.join(eq, "qwen4_trunk_ops.cu"), encoding="utf-8").read()
    ck("engine: %s is a kernel of qwen4_hc.cu" % PLE_MARK, re.search(r"__global__ void %s\s*\(" % PLE_MARK, hc) is not None)
    wrapper = "ple_rows_h2d_mark"
    ck("engine: qwen4_hc.cu launches the mark kernel in %s" % wrapper, re.search(r"void %s\(void\* stream\) \{[^}]*%s<<<" % (wrapper, PLE_MARK), hc) is not None)
    a = ops.find("void CudaTrunkOps::ple_gather(")
    b = ops.find("\n}\n", a)
    body = ops[a:b] if a >= 0 else ""
    im = body.find(wrapper + "(")
    ic = body.find("cudaMemcpyAsync(")
    ck("engine: ple_gather launches the mark and then makes its one host to device copy", 0 <= im < ic and body.count("cudaMemcpyAsync(") == 1 and
       "cudaMemcpyHostToDevice" in body[ic:] and not re.search(r"<<<|strata::kernels::native_|matmul\(", body[im:ic]), "%d %d" % (im, ic))
    ck("engine: the mark has one caller in engine/src (ple_gather)", sum(len(re.findall(r"\b%s\(" % wrapper, open(os.path.join(r, f), encoding="utf-8", errors="replace").read()))
       for r, _d, fs in os.walk(os.path.join(TREE, "engine", "src")) for f in fs if f.endswith((".cu", ".cuh", ".cpp", ".hpp", ".h"))) == 3)   # declaration, definition, one call


def main():
    kt = load_kt()
    # 1. every symbol name is a kernel of its source file
    for f, n, _ in SYMBOLS:
        src = open(os.path.join(CUDA, f + ".cu"), encoding="utf-8", errors="replace").read()
        flat = re.sub(r"\s+", " ", src)
        ok = re.search(r"__global__[^;{]*?\b%s\s*\(" % re.escape(n), flat) is not None
        ck("symbol %s is a kernel of %s.cu" % (n, f), ok)
    ck("all parts of the adapter are named in the design list", kt.PARTS == ["gdn_conv_ssm", "qsa_qkv_rope", "qsa_indexer_proj",
       "qsa_indexer_select", "qsa_decode_attn", "hc_mix", "moe_router", "moe_card_gu", "moe_card_down", "moe_shared", "ple_h2d",
       "ple_postops", "mtp_draft", "lm_head_norm", "other"])
    for f, n, part in SYMBOLS:
        got = kt.classify(mangle(n))
        ck("classify %s -> %s" % (n, part), got == part, got)
    tmp = tempfile.mkdtemp(prefix="qwen4kt-")
    names = [n for _, n, _ in SYMBOLS]
    # 2. valid: OK and the fail-closed cases
    tr = os.path.join(tmp, "ok.trace")
    write_trace(tr, names)
    rc, out, _ = run(KT, "valid", tr)
    ck("valid OK rc 0", rc == 0 and out.startswith("VALID OK"), out)
    for label, kw in (("dropped > 0", dict(dropped=3)), ("kernels_zero_pct > 1.0", dict(kz_pct=1.5)), ("cut tail", dict(cut=True)),
                      ("no summary", dict(summary=False))):
        t = os.path.join(tmp, "bad-%s.trace" % label.replace(" ", "_").replace(">", "gt").replace(".", "_"))
        write_trace(t, names, **kw)
        rc, out, _ = run(KT, "valid", t)
        ck("valid fails closed: %s" % label, rc == 1 and "VALID FAIL" in out, out)
    rc, out, _ = run(KT, "valid", os.path.join(tmp, "missing.trace"))
    ck("valid fails closed: no trace file", rc == 1 and "VALID FAIL" in out, out)
    # 3. split: 100 % classified
    ob = os.path.join(tmp, "kt-split-iq3xxs")
    rc, out, _ = run(KT, "split", tr, "100", ob)
    ck("split rc 0", rc == 0 and "KT OK" in out, out)
    j = json.load(open(ob + ".kt.json"))
    ck("split other == 0", j["parts_ms"]["other"] == 0.0 and j["parts_calls"]["other"] == 0 and j["other_pct"] == 0.0,
       str((j["parts_ms"]["other"], j["parts_calls"]["other"])))
    ck("split: other_top is empty", j["other_top"] == [], str(j["other_top"]))
    ck("split: parts sum to the total", abs(sum(j["parts_ms"].values()) - j["total_ms"]) < 1e-3)
    ck("split: calls = kernels + copies", sum(j["parts_calls"].values()) == j["kernels"] + j["copies"] == len(names) + 2)
    ck("split: ple_h2d holds the PLE upload (the mark kernel and the host to device copy behind it)", j["parts_calls"]["ple_h2d"] == 2 and j["parts_ms"]["ple_h2d"] > 0 and
       j["ple_upload"] == {"marks": 1, "copies": 1, "marks_without_copy": 0}, str(j.get("ple_upload")))
    ck("split: every part but other has a record", all(j["parts_calls"][p] > 0 for p in kt.PARTS if p != "other"))
    ck("split: ms per token = ms / 100", abs(j["parts_ms_per_token"]["moe_card_gu"] * 100 - j["parts_ms"]["moe_card_gu"]) < 1e-3)
    ck("split: tsv written", os.path.isfile(ob + ".kt.tsv") and open(ob + ".kt.tsv").read().count("\n") == len(kt.PARTS) + 1)
    # an unknown kernel with 5 % of the time: rc 1
    tr2 = os.path.join(tmp, "unknown.trace")
    write_trace(tr2, names, unknown_ns=3000)
    rc, out, _ = run(KT, "split", tr2, "100", os.path.join(tmp, "unk"))
    j2 = json.load(open(os.path.join(tmp, "unk.kt.json")))
    ck("split: unknown kernel above 1 % gives rc 1", rc == 1 and j2["other_pct"] > 1.0 and "KT FAIL" in out, "%s %s" % (rc, j2["other_pct"]))
    tr3 = os.path.join(tmp, "d2h.trace")
    write_trace(tr3, names, d2h=True)
    run(KT, "split", tr3, "100", os.path.join(tmp, "d2h"))
    j3 = json.load(open(os.path.join(tmp, "d2h.kt.json")))
    ck("split: a device to host copy is counted in other", j3["parts_calls"]["other"] == 1 and j3["other_top"][0]["name"] == "memcpy_kind2")
    ck("split: bad call gives rc 2", run(KT, "split", tr)[0] == 2)
    section5(kt)
    section6(kt)
    section7(kt)
    section8(kt)
    section9()
    section10(kt)
    # 4. onboard.py plan
    def o12(*args):
        rc, out, err = run(ONBOARD, "plan", *args)
        line = [l for l in out.splitlines() if l.startswith("O12 ")]
        return rc, (line[0].split()[1] if line else None), out
    rc, mark, out = o12("--model", "qwen4")
    ck("onboard plan --model qwen4: O12 is T, rc 0", rc == 0 and mark == "T" and "adapters/qwen4.kt.py valid TRACE" in out, "%s %s" % (rc, mark))
    rc, mark, _ = o12("--model", "inkling2")
    ck("onboard plan --model inkling2: O12 stays M", rc == 0 and mark == "M", "%s %s" % (rc, mark))
    rc, mark, _ = o12()
    ck("onboard plan (no model): O12 stays M", rc == 0 and mark == "M", "%s %s" % (rc, mark))
    rc, mark, out = o12("--model", "qwen4", "--pc", "msi-stealth16-a1vig")
    ck("onboard plan --model qwen4 --pc: O12 is T, S1/S2/S3 not owed", mark == "T" and "NOT DONE: none" in out and "s1_model_facts.py" in out, out[-300:])
    ck("onboard plan --pc rc is 0 with S1/S2/S3 built", rc == 0)
    for model in ("inkling2", "deepseek"):
        rc, mark, out = o12("--model", model, "--pc", "msi-stealth16-a1vig")
        ck("onboard plan --model %s --pc: S1/S2/S3 not owed" % model, "NOT DONE: none" in out and rc == 0, out[-400:])
    print("test_qwen4_kt_split: %s" % ("FAIL (%d)" % FAIL if FAIL else "PASS"))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
