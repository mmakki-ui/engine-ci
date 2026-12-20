#!/usr/bin/env python3
"""qwen4.kt.py - read ds4_ktrace2 records of the Qwen4 engine (strata-qwen4). ASD-STE100.
Usage: qwen4.kt.py valid TRACE | split TRACE GEN OUTBASE.

U-B3c-2 (DESIGN-QWEN4.md section 5, O12). The tracer is the LD_PRELOAD library ds4_ktrace2.so (no new STRATA_ONE_* switch).
Fix turn 3 (R23): the engine launches the mark kernel ple_rows_h2d_mark_kernel (qwen4_hc.cu) in front of the PLE row upload
(CudaTrunkOps::ple_gather, qwen4_trunk_ops.cu). A copy record has no name, so this mark is the name of the upload in the trace.
The binary reader follows adapters/inkling2.kt.py (box-mirror/bench/suite/tools/adapters/inkling2.kt.py:17-65):
  'N' <II id len> + name bytes   kernel symbol (mangled)
  'K' <QQIIII>  start end name_id (and 3 more words: stream, grid, block)
  'M' <QQQII>   start end bytes kind stream   (kind 1 = host to device, 2 = device to host, 8 = device to device)
Python 3 standard library only. It reads no clock, no box and no network.

valid TRACE  : rc 0 and "VALID OK" when TRACE.summary exists, dropped = 0, kernels_zero_pct <= 1.0 and the trace has no cut tail.
               rc 1 and "VALID FAIL" in each other case (fail closed).
split TRACE GEN OUTBASE : each kernel and each memcpy goes to exactly one part of PARTS. It writes OUTBASE.kt.json and OUTBASE.kt.tsv.
               rc 0 when other_pct <= OTHER_MAX_PCT (1.0 %), rc 1 when it is more, rc 2 for a bad call.
               rc 1 also for a PLE fault (the JSON field "ple_fault"): PLE kernels with no upload mark, or a mark with no copy.
               GEN = the number of generated tokens (0 = not known: the per token column is then 0).
"""
import bisect
import json
import os
import re
import struct
import sys
from collections import defaultdict

sys.dont_write_bytecode = True

OTHER_MAX_PCT = 1.0
KERNELS_ZERO_MAX_PCT = 1.0
MEMCPY_H2D = 1
MEMCPY_D2D = 8        # CUPTI copy kind 8 = device to device (copy_rows of the trunk: cudaMemcpy2DAsync)
MATMUL = "(matmul)"   # a kernel of the generic matmul (quantize, MMVQ, bf16): its part is the part of its op (see split_events)
COPY = "(d2d copy)"   # a device to device copy: it takes the part of the matmul in front of it
FWHT = "(fwht)"       # fwht256_kernel (KV format 3): its part comes from the next op kernel (see fwht_part)
H2D = "(h2d copy)"    # a host to device copy: the PLE upload when it is behind the mark kernel, else see h2d_part
PLE_MARK_PART = "ple_h2d"   # the part of the mark kernel; no other kernel rule gives this part
SENTINELS = (MATMUL, COPY, FWHT, H2D)

PARTS = ["gdn_conv_ssm", "qsa_qkv_rope", "qsa_indexer_proj", "qsa_indexer_select", "qsa_decode_attn", "hc_mix", "moe_router",
         "moe_card_gu", "moe_card_down", "moe_shared", "ple_h2d", "ple_postops", "mtp_draft", "lm_head_norm", "other"]

# Rules for the kernel name (lower case, short form). The first rule that matches wins, so a rule is exclusive of the later ones.
# The names come from engine/src/kernels/cuda/*.cu (the files named in DESIGN-QWEN4.md U-B3c-2). A name in an anonymous namespace
# has no file mark, so the rule is on the name; a name that no rule knows goes to "other" and shows in "other_top" of the JSON file.
RULES = [
    # The mark of the PLE row upload (qwen4_hc.cu: ple_rows_h2d_mark_kernel). It is a tag, not an op: see split_events.
    (PLE_MARK_PART, r"^ple_rows_h2d_mark"),
    ("ple_postops", r"^(broadcast(_batch)?_kernel|conv_residual(_batch)?_kernel|history_batch(_snap)?_kernel|history_advance_kernel|"
                    r"rms_rep_rt_kernel|bcast_kernel|add3_kernel|gnorm_kernel|gate_kernel|ple_)"),
    ("mtp_draft", r"^(mtp_|tap_|kv_ring|iota_pos|topk_merge|topk_part|select_kernel|conv_quant|quant_rows|rms_quant|swiglu_quant|"
                  r"rope_inv|rope_table|q[48]_tile|norm_rope_qk|row_top_prob|dflash)"),
    ("gdn_conv_ssm", r"^(gdn_|conv_silu|conv_kernel|l2_norm|beta_sigmoid|gate_softplus|out_norm|step$|sconv)"),
    ("qsa_indexer_select", r"^(block_scores|block_topk|topk_split|tp_|topk_kernel|qsa_index_kernel|scalar_score)"),
    ("qsa_indexer_proj", r"^(append|indexer_key_append)"),
    ("qsa_decode_attn", r"^(attn_chunk|attn_merge|attend$|qsa_attend|qsa_gate_apply|kv_gather|gate$|gate_mul|qsa_)"),
    ("qsa_qkv_rope", r"^(norm$|norm_grouped|norm_rope|apply$|rope_neox|kv_append|q8_v70)"),
    ("moe_router", r"^(route|router_top|resident_|ident_hits|map_ids|window_ids|route_marginal|route_tail|pick_count|union_count)"),
    ("moe_shared", r"^(native_swiglu|swiglu_kernel|native_scalar_sigmoid|scalar_gate|sigmoid_scale_rows|row_sigmoid_scale|scale_rows|"
                   r"scale_kernel|to_f16|moe_combine|combine)"),
    ("hc_mix", r"^(gr_|hc_|fused_gr|persist_kernel|broadcast_streams|add_streams|pre_gated|post(_multi)?$|down_silu|weighted_rms_norm|"
               r"res_patch|attn_res|mlp_res|cvec)"),
    ("moe_card_down", r"(^|_)down(_|$)|expdec_down|s2[67]_down|sm86_down"),
    ("moe_card_gu", r"(^|_)gu(_|$)|expdec_gu|s2[67]_gu|swiglu_(q8_1_)?entries|s26_swiglu|gemm_iq|nib_|hadamard_rows|i8_put_record"),
    ("lm_head_norm", r"^(argmax|sampler|logits_|rms_norm_weighted|embedding_gather|embed_rows|to_bf16|force_token|coupled_)"),
]
RX = [(p, re.compile(rx)) for p, rx in RULES]
# The generic matmul (CudaTrunkOps::matmul, qwen4_trunk_ops.cu:188-212) runs the same quantize, MMVQ and bf16 kernels for about 10 ops
# (PLE key and value, QSA qkv, indexer idx_k and idx_q, wo, GDN qkv_gate and out, router, shared expert, lm head). A name cannot tell the op.
MATMUL_RX = re.compile(r"mmvq|^(native_)?quantize_q8_1|bf16_gemv|mmvf|_packed_kernel|warp_rows_kernel|q8_1_interleave")
FWHT_RX = re.compile(r"^fwht256")


def valid(path):
    try:
        d = dict(x.split("=", 1) for x in open(path + ".summary").read().split() if "=" in x)
        ok = int(d.get("dropped", "1")) == 0 and float(d.get("kernels_zero_pct", "100")) <= KERNELS_ZERO_MAX_PCT and int(d.get("cut", "0")) == 0
    except (OSError, ValueError):
        print("VALID FAIL: no usable tracer summary")
        return 1
    try:
        cut = _parse_trace(path)[5]
    except OSError:
        print("VALID FAIL: no trace file")
        return 1
    except SystemExit as e:
        print("VALID FAIL: %s" % e)
        return 1
    if cut:
        ok = False
        d["cut_tail"] = "1"
    print("VALID %s: %s" % ("OK" if ok else "FAIL", " ".join("%s=%s" % kv for kv in d.items())))
    return 0 if ok else 1


def _parse_trace(path):
    """-> (names, K, M, kz, mz, cut). The same record format as inkling2.kt.py _parse_trace."""
    data = open(path, "rb").read()
    names, K, M = {}, [], []
    kz = mz = cut = 0
    p = 0
    while p < len(data):
        t = data[p:p + 1]
        p += 1
        try:
            if t == b"N":
                i, n = struct.unpack_from("<II", data, p)
                p += 8
                if p + n > len(data):
                    cut = 1
                    break
                names[i] = data[p:p + n].decode(errors="replace")
                p += n
            elif t == b"K":
                r = struct.unpack_from("<QQIIII", data, p)
                p += 32
                if r[0] and r[1] >= r[0]:
                    K.append(r)
                else:
                    kz += 1
            elif t == b"M":
                r = struct.unpack_from("<QQQII", data, p)
                p += 32
                if r[0] and r[1] >= r[0]:
                    M.append(r)
                else:
                    mz += 1
            else:
                raise SystemExit("bad record type at byte %d" % (p - 1))
        except struct.error:
            cut = 1
            break
    K.sort()
    M.sort()
    return names, K, M, kz, mz, cut


def short(s):
    """The last name of a mangled C++ symbol (or of a demangled one)."""
    if s.startswith("_Z"):
        q, nested, parts = 2, s[2:3] == "N", []
        if nested:
            q = 3
        while q < len(s) and s[q].isdigit():
            m = re.match(r"\d+", s[q:])
            length = int(m.group())
            q += len(m.group())
            parts.append(s[q:q + length])
            q += length
            if not nested:
                break
        if parts:
            return parts[-1] if nested else parts[0]
    # Demanglers put this namespace before the kernel's template arguments.
    s = s.replace("(anonymous namespace)::", "")
    base = re.split(r"[<(]", s, 1)[0].strip().split("::")[-1].split()[-1:] or [s]
    return base[0] if base[0] else s[:60]


def classify(symbol):
    """kernel symbol -> one part of PARTS by its name; MATMUL for a kernel of the generic matmul, FWHT for fwht256; "other" when no rule matches."""
    name = short(symbol)
    n = name.lower()
    if name == "dense_matmul_kernel" or MATMUL_RX.search(n):
        return MATMUL
    if FWHT_RX.search(n):
        return FWHT
    for part, rx in RX:
        if rx.search(n):
            return part
    return "other"


def classify_memcpy(kind):
    """memcpy kind -> part. A device to device copy is COPY (the part of the matmul in front of it). A host to device copy is H2D:
    the engine has many such copies and only one is the PLE row upload (CudaTrunkOps::ple_gather), so the kind cannot tell the part
    (see split_events). Each other copy (device to host: fetch_routes, run_lane, the MTP argmax) is "other"."""
    if kind == MEMCPY_H2D:
        return H2D
    return COPY if kind == MEMCPY_D2D else "other"


def matmul_part(prev, nxt):
    """The part of a matmul segment (matmul kernels and the device copies that split their result) from the parts of the
    op kernels around it in the same stream. prev = the part of the last op kernel before it (None = none), nxt = of the next one.
    The layer step (qwen4_hooks.hpp:170-264) fixes the order:
      PLE key, value  -> next is ple_postops                          -> ple_postops
      QSA qkv         -> prev hc_mix,           next norm_rope        -> qsa_qkv_rope
      indexer idx_k,q -> prev norm_rope (qkv),  next norm_rope        -> qsa_indexer_proj
      QSA wo          -> prev gate_mul (attn),  next hc_write         -> qsa_decode_attn   (open point for Fable: no own part)
      GDN qkv_gate    -> next gdn kernel                              -> gdn_conv_ssm
      GDN out         -> prev gdn kernel,       next hc_write         -> gdn_conv_ssm
      router          -> next router_topk                             -> moe_router
      shared expert   -> next swiglu or row_sigmoid_scale             -> moe_shared
      lm head         -> next argmax                                  -> lm_head_norm
    So: the next op kernel decides, except (a) next = norm_rope after norm_rope = indexer projections, (b) next = hc_write: the
    previous op kernel decides. No model constant: only the order of the op kernels."""
    if nxt is None or nxt == "other":
        return prev or "other"
    if nxt == "qsa_qkv_rope" and prev == "qsa_qkv_rope":
        return "qsa_indexer_proj"
    if nxt == "hc_mix":
        return prev or "hc_mix"
    return nxt


def fwht_part(prev, nxt):
    """fwht256_kernel (kv_q4.cu) runs twice in KV format 3 (K8V4, qwen4_kv_fmt.hpp:7): on V before the append (next op kernel =
    kv_append = qsa_qkv_rope) and on the attention output after the attention (next = gate_mul or hc_write). Open point for Fable:
    the design list has no part for the rotation; it goes to the part of its neighbour."""
    return "qsa_qkv_rope" if nxt == "qsa_qkv_rope" else "qsa_decode_attn"


def h2d_part(part):
    """A host to device copy that is NOT behind the PLE mark: the expert bodies and the group tables go with the MoE card kernel
    that comes next. Each other host to device copy (begin_step positions, lane results, MTP token ids) is "other". The PLE row
    upload never gets its part here: the kernel that comes after it is the hc read of layer 0 (the PLE block runs at a layer of
    m.ple.layers, qwen4_trunk.cuh:263-266), so the next kernel cannot name it. The mark names it (see split_events)."""
    return part if part in ("moe_card_gu", "moe_card_down") else "other"


def split_events(K, M, names):
    """-> list of (kind, label, part, ms) for each kernel and copy, one stream at a time, in time order. See split_records."""
    return [tuple(e[2:]) for e in split_records(K, M, names)]


def split_records(K, M, names):
    """-> list of [stream, start ns, kind, label, part, ms] for each kernel and copy. Matmul kernels and device copies get their part from matmul_part,
    fwht256 from fwht_part. A host to device copy is the PLE row upload (ple_h2d) when the last kernel in front of it is the mark
    kernel (same stream; when its stream holds no kernel in front of it, the last kernel of any stream in time). This is the order
    that the engine makes: ple_gather launches the mark and then makes the copy, with no kernel between them. Each other host to
    device copy gets h2d_part of the next op kernel (same stream, else the next in time). The mark is a tag: it is no op kernel
    for the rules of the matmul, fwht and expert copies."""
    ev = []
    for k in K:
        sym = names.get(k[2], "?")
        ev.append([k[3], k[0], "k", short(sym), classify(sym), (k[1] - k[0]) / 1e6])
    for m in M:
        ev.append([m[4], m[0], "m", "memcpy_kind%d" % m[3], classify_memcpy(m[3]), (m[1] - m[0]) / 1e6])
    ev.sort(key=lambda e: (e[0], e[1]))   # one stream at a time, in time order
    n = len(ev)

    def op(e):   # a kernel record that already has a part of its own (the PLE mark is a tag, not an op)
        return e[2] == "k" and e[4] not in SENTINELS and e[4] != "other" and e[4] != PLE_MARK_PART

    out = []
    i = 0
    while i < n:
        if ev[i][4] not in (MATMUL, COPY, FWHT):
            out.append(list(ev[i]))
            i += 1
            continue
        j = i + 1
        if ev[i][4] != FWHT:
            while j < n and ev[j][0] == ev[i][0] and ev[j][4] in (MATMUL, COPY):
                j += 1
        p = i - 1
        while p >= 0 and ev[p][0] == ev[i][0] and not op(ev[p]):
            p -= 1
        prev = ev[p][4] if p >= 0 and ev[p][0] == ev[i][0] else None
        q = j
        while q < n and ev[q][0] == ev[i][0] and not op(ev[q]):
            q += 1
        nxt = ev[q][4] if q < n and ev[q][0] == ev[i][0] else None
        part = fwht_part(prev, nxt) if ev[i][4] == FWHT else matmul_part(prev, nxt)
        for e in ev[i:j]:
            out.append(e[:4] + [part, e[5]])
        i = j
    # host to device copies. First the PLE upload: the last kernel in front of the copy is the mark kernel.
    allk = sorted((e[1], e[4]) for e in out if e[2] == "k")
    allk_starts = [k[0] for k in allk]
    last_k, cur_stream = None, None
    for e in out:
        if e[0] != cur_stream:
            cur_stream, last_k = e[0], None
        if e[2] == "k":
            last_k = e[4]
        elif e[4] == H2D:
            before = last_k
            if before is None:   # no kernel in front of the copy in its stream: the last kernel of any stream in time
                t = bisect.bisect_right(allk_starts, e[1]) - 1
                before = allk[t][1] if t >= 0 else None
            if before == PLE_MARK_PART:
                e[4] = PLE_MARK_PART
    # each other host to device copy: the next kernel with a part, in the same stream; else the next kernel of any stream by time
    kern = sorted((e[1], e[4]) for e in out if op(e))
    starts = [k[0] for k in kern]
    for idx, e in enumerate(out):
        if e[4] != H2D:
            continue
        r = idx + 1
        while r < len(out) and out[r][0] == e[0] and not op(out[r]):
            r += 1
        if r < len(out) and out[r][0] == e[0]:
            nxt = out[r][4]
        else:
            t = bisect.bisect_left(starts, e[1])
            nxt = kern[t][1] if t < len(kern) else None
        e[4] = h2d_part(nxt)
    return out


def ple_upload_check(records):
    """-> (counts, fault text or None) for the PLE upload. records = the split_records result. The check keeps ple_h2d from a silent 0:
    a trace with PLE kernels and no mark is from an engine binary without the mark; a mark with no copy behind it shows that the
    record order is not the order of the engine calls."""
    marks = sum(1 for e in records if e[2] == "k" and e[4] == PLE_MARK_PART)
    copies = sum(1 for e in records if e[2] == "m" and e[4] == PLE_MARK_PART)
    ple_kernels = sum(1 for e in records if e[2] == "k" and e[4] == "ple_postops")
    lone, open_mark = 0, False   # a mark with no upload before the next mark (or the end of the trace), in time order
    for e in sorted((e for e in records if e[4] == PLE_MARK_PART), key=lambda e: e[1]):
        if e[2] == "k":
            lone += 1 if open_mark else 0
            open_mark = True
        else:
            open_mark = False
    lone += 1 if open_mark else 0
    fault = None
    if ple_kernels > 0 and marks == 0:
        fault = "PLE kernels and no PLE upload mark (ple_rows_h2d_mark_kernel): the engine binary is from before the mark; ple_h2d is not known"
    elif lone > 0:
        fault = "%d PLE upload mark(s) without a copy behind the mark: ple_h2d is not complete" % lone
    return {"marks": marks, "copies": copies, "marks_without_copy": lone}, fault


def split(path, gen, ob):
    names, K, M, kz, mz, cut = _parse_trace(path)
    ms, calls, kern = defaultdict(float), defaultdict(int), defaultdict(lambda: [0, 0.0, ""])
    records = split_records(K, M, names)
    ple_counts, ple_fault = ple_upload_check(records)
    for _stream, _start, _kind, label, part, d in records:
        ms[part] += d
        calls[part] += 1
        e = kern[(label, part)]
        e[0] += 1
        e[1] += d
        e[2] = part
    total = sum(ms.values())
    # exhaustive and exclusive: the parts sum to the total, each record is in one part
    assert abs(sum(ms[p] for p in PARTS) - total) < 1e-9 and sum(calls.values()) == len(K) + len(M)
    pct = {p: (round(100.0 * ms[p] / total, 3) if total > 0 else 0.0) for p in PARTS}
    other_pct = pct["other"]
    res = {"trace": path, "kernels": len(K), "copies": len(M), "zero_kernels": kz, "zero_copies": mz, "cut_tail": cut, "names": len(names),
           "gen_tokens": gen, "total_ms": round(total, 4),
           "parts_ms": {p: round(ms[p], 4) for p in PARTS},
           "parts_pct": pct,
           "parts_calls": {p: calls[p] for p in PARTS},
           "parts_ms_per_token": {p: (round(ms[p] / gen, 5) if gen > 0 else 0.0) for p in PARTS},
           "other_pct": other_pct, "other_max_pct": OTHER_MAX_PCT, "ple_upload": ple_counts,
           "other_top": [{"name": n[0], "calls": v[0], "ms": round(v[1], 4)}
                         for n, v in sorted(((n, v) for n, v in kern.items() if v[2] == "other"), key=lambda kv: -kv[1][1])[:20]]}
    try:
        res["tracer_summary"] = open(path + ".summary").read().strip()
    except OSError:
        res["tracer_summary"] = None
    ok = total > 0 and other_pct <= OTHER_MAX_PCT and ple_fault is None
    if total <= 0:
        res["error"] = "no kernel or copy record in the trace"
    if ple_fault is not None:
        res["ple_fault"] = ple_fault
    with open(ob + ".kt.json.part", "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    os.replace(ob + ".kt.json.part", ob + ".kt.json")
    with open(ob + ".kt.tsv.part", "w") as fh:
        fh.write("part\tms\tpct\tcalls\tms_per_token\n")
        for p in PARTS:
            fh.write("%s\t%.4f\t%.3f\t%d\t%.5f\n" % (p, ms[p], pct[p], calls[p], res["parts_ms_per_token"][p]))
    os.replace(ob + ".kt.tsv.part", ob + ".kt.tsv")
    print("KT %s: %d kernels, %d copies, total %.3f ms, other_pct %.3f (max %.1f)" % ("OK" if ok else "FAIL", len(K), len(M), total, other_pct, OTHER_MAX_PCT))
    for p in PARTS:
        print("    %-19s %10.3f ms %7.3f %% %7d calls" % (p, ms[p], pct[p], calls[p]))
    if res["other_top"]:
        print("    other, top: %s" % ", ".join("%s %.3f ms" % (e["name"], e["ms"]) for e in res["other_top"][:5]))
    print("    PLE upload: %d marks, %d copies behind a mark%s" % (ple_counts["marks"], ple_counts["copies"], (" :: FAULT: " + ple_fault) if ple_fault else ""))
    print("    this reader: %d zero-time kernels, %d zero-time copies, cut tail %d" % (kz, mz, cut))
    return 0 if ok else 1


def main(argv):
    if len(argv) == 3 and argv[1] == "valid":
        return valid(argv[2])
    if len(argv) == 5 and argv[1] == "split":
        try:
            return split(argv[2], int(argv[3]), argv[4])
        except (OSError, ValueError, SystemExit) as e:
            print("KT FAIL: %s" % e)
            return 1
    print(__doc__.strip(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
