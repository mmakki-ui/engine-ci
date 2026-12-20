#!/usr/bin/env python3
"""s1_model_facts.py - S1 (N1) GGUF model-facts parser & kernel-format checker (START-PROCEDURE.md:16, :27; B0-21).
ASD-STE100. Pure function of its inputs: reads no clock, no box, no network. Same inputs produce the same bytes.

Subcommands:
  s1_model_facts.py parse --gguf FILE [--gguf FILE ...] --model KEY [--forms FILE] [--schema FILE] [--out FILE] [--json]
      Read GGUF v3 header(s), extract model facts with 0 typed sizes, check every tensor ggml type against
      the card (GPU) and CPU kernel tables, and emit sorted "key value" lines (one_gen.py / one_facts.hpp form).
      Refuses with exit code 2 if any ggml type is unknown, any weight format lacks a GPU or CPU kernel entry,
      or any required architecture metadata key is missing.
  s1_model_facts.py check-header --header FILE [--model KEY] [--forms FILE] [--schema FILE]
      Verify a GGUF header key-list dump (e.g. desk/qwen4/box-reads/read4-gguf-header.txt) against the S1
      architecture schema map (0 unmapped keys, 0 typed sizes).
  s1_model_facts.py tables
      Print the ggml type table (gguf_reader.hpp:56-136, :227) and card/CPU kernel tables with source cites.
  s1_model_facts.py selftest
      Run self-tests in a temporary folder (honors TMPDIR; 0 hardcoded /tmp writes).

Exit: 0 ok; 2 refused (explicit refusal line on stderr).
"""
import json
import os
import re
import struct
import sys
import tempfile

sys.dont_write_bytecode = True

GGUF_MAGIC = 0x46554747  # "GGUF" little-endian (gguf_reader.hpp:495)
GGUF_VERSION = 3         # gguf_reader.hpp:497

# ggml type id -> (name, block_elems, block_bytes) from gguf_reader.hpp:56-136, :140-281.
# None for geometry means ggml_type_name() names it, while block_geometry() returns false.
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", None, None),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    29: ("IQ1_M", 256, 56),   # gguf_reader.hpp:227; iq_kernels.cu:3587
    30: ("BF16", 1, 2),
    34: ("TQ1_0", None, None),
    35: ("TQ2_0", None, None),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", None, None),
    42: ("Q2_0", 64, 18),
    143: ("PTQ1_0", 128, 28),
    144: ("TQ2_T", 128, 34),
    145: ("TQK6", 128, 26),
    146: ("TQK7", 128, 30),
    147: ("TQP5", 128, 42),
    148: ("TQP6", 128, 50),
    149: ("TQP7", 128, 58),
}

# Card (GPU) kernel tables verified in engine/src/kernels/cuda/iq_kernels.cu:927-938, :3646-3653, :5652.
GPU_EXPERT_GU = {16, 17, 18, 19, 20, 21, 22, 23, 29, 42, 10, 11, 12, 13, 6, 2, 3, 8, 40, 144, 145, 147, 148, 149}
GPU_EXPERT_DN = {18, 20, 21, 22, 23, 42, 7, 6, 10, 11, 12, 2, 3, 8, 13, 40, 144, 146, 147, 148, 149}   # U-B3b-1: 22 (IQ2_S, GSQ-RCO IQ2_S ffn_down_exps); U-B3b-2: X(22) is in STRATA_D_FMTS (iq_kernels.cu:935, :937)
GPU_MMVQ = {16, 17, 18, 20, 21, 22, 23, 29, 42, 10, 11, 12, 13, 7, 6, 2, 3, 8, 40, 144, 145, 146, 147, 148, 149}
GPU_EMBED = GPU_MMVQ | {14, 30}
GPU_DENSE = {0, 1, 30, 8, 24}  # F32, F16, BF16, Q8_0, I8 (dense/norm/PLE)

# CPU kernel tables verified in:
# - engine/src/one/fmt/uqk/rows_uqk.hpp:97 (one_uqk)
# - engine/src/one/fmt/iqk/rows_iqk_bridge.cpp:33-34 (one_iqk)
# - engine/src/kernels/cpu/iq_avx2.cpp:538 (iq256x_supported)
# - engine/src/kernels/cpu/iq_avx1.cpp:402-404 (iq128_down_supported)
# - engine/src/kernels/cpu/native_expert.cpp:287, :401 (kq256_supported, nvfp4)
# - engine/src/kernels/cpu/expert.cpp:1 (Q2_0)
# - engine/src/kernels/cpu/tq_cpu.cpp:140-143 (tq_supported)
CPU_ONE_UQK = {2, 6, 8, 10, 11, 12, 13, 14, 23}
CPU_ONE_IQK = {16, 17, 29}
CPU_EXPERT_EXTRA = {7, 18, 20, 21, 22, 40, 42, 144, 145, 146, 147, 148, 149}
CPU_EXPERT_ALL = CPU_ONE_UQK | CPU_ONE_IQK | CPU_EXPERT_EXTRA
CPU_DENSE = {0, 1, 30, 8, 24}

# qwen4exp GGUF metadata schema map from desk/qwen4/box-reads/read4-gguf-header.txt:9-33
# Maps GGUF metadata key -> canonical model-facts.txt key.
QWEN4_KEY_MAP = {
    "qwen4exp.block_count": "num_hidden_layers",
    "qwen4exp.embedding_length": "hidden_size",
    "qwen4exp.embedding_length_per_layer_input": "ple.dim",
    "qwen4exp.context_length": "context_length",
    "qwen4exp.attention.head_count": "attn.heads",
    "qwen4exp.attention.head_count_kv": "attn.kv_heads",
    "qwen4exp.attention.key_length": "attn.key_length",
    "qwen4exp.attention.value_length": "attn.value_length",
    "qwen4exp.attention.layer_norm_rms_epsilon": "rms_eps",
    "qwen4exp.attention.indexer.head_count": "indexer.heads",
    "qwen4exp.attention.indexer.key_length": "indexer.key_length",
    "qwen4exp.attention.indexer.top_k": "indexer.top_k",
    "qwen4exp.expert_count": "n_routed_experts",
    "qwen4exp.expert_used_count": "num_experts_per_tok",
    "qwen4exp.expert_feed_forward_length": "intermediate_size",
    "qwen4exp.expert_shared_feed_forward_length": "shared_intermediate_size",
    "qwen4exp.rope.dimension_count": "rope.dim",
    "qwen4exp.rope.freq_base": "rope.freq_base",
    "qwen4exp.nextn_predict_layers": "drafter.layers",
    "qwen4exp.ple.conv_kernel": "ple.conv_kernel",
    "qwen4exp.ple.eos_token_id": "ple.eos_token_id",
    "qwen4exp.ple.heads_per_ngram": "ple.heads_per_ngram",
    "qwen4exp.ple.image_token_id": "ple.image_token_id",
    "qwen4exp.ple.ngram_size": "ple.ngram_size",
}

# U-B3b-1: the extended keys (GDN / HyperConnection / PLE tables / token ids), key names as in the real shard-1 header dump
# desk/qwen4/prof-results/q4-prof-1/LL-GSQ3.gguf-metadata.txt:18-69. 0 typed sizes: each value is read from the file.
# REQUIRED: the loader of the model stops without them (ssm.* and hyper_connection.* are checked non-zero, rope.dimension_sections is a required array).
QWEN4_KEY_EXT_REQUIRED = {
    "qwen4exp.hyper_connection.count": "hc.count",
    "qwen4exp.hyper_connection.low_rank": "hc.low_rank",
    "qwen4exp.rope.dimension_sections": "rope.sections",
    "qwen4exp.ssm.conv_kernel": "ssm.conv_kernel",
    "qwen4exp.ssm.group_count": "ssm.group_count",
    "qwen4exp.ssm.inner_size": "ssm.inner_size",
    "qwen4exp.ssm.state_size": "ssm.state_size",
    "qwen4exp.ssm.time_step_rank": "ssm.time_step_rank",
}
# OPTIONAL: written when the file has the key (a list becomes "a,b,c"). vocab_size: the key qwen4exp.vocab_size, else the length of tokenizer.ggml.tokens.
QWEN4_KEY_EXT_OPTIONAL = {
    "qwen4exp.full_attention_interval": "full_attn_interval",
    "qwen4exp.ple.layers": "ple.layers",
    "qwen4exp.ple.head_offsets": "ple.head_offsets",
    "qwen4exp.ple.head_vocab_sizes": "ple.head_vocab_sizes",
    "qwen4exp.ple.layer_multipliers": "ple.layer_multipliers",
    "qwen4exp.vocab_size": "vocab_size",
    "tokenizer.ggml.eos_token_id": "eos_token_id",
    "tokenizer.ggml.padding_token_id": "pad_token_id",
}
VOCAB_TOKENS_KEY = "tokenizer.ggml.tokens"
DEFAULT_FORMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "onboard-forms.json")


def load_gguf_schema(forms_path=None, schema_path=None):
    """Load generic GGUF schema and per-arch required suffixes from data JSON (no model names in code)."""
    path = schema_path or forms_path or DEFAULT_FORMS
    try:
        doc = json.loads(open(path, encoding="utf-8").read())
    except (OSError, ValueError) as e:
        raise Refused("cannot read GGUF schema %s: %s" % (path, e))
    sc = doc.get("gguf_schema") if "gguf_schema" in doc else doc
    if not isinstance(sc, dict) or "base_required" not in sc:
        raise Refused("%s has no gguf_schema.base_required" % path)
    return (
        sc["base_required"],
        sc.get("common_optional") or {},
        sc.get("global_optional") or {},
        sc.get("vocab_tokens_key") or VOCAB_TOKENS_KEY,
        sc.get("arch_required") or {},
    )


class Refused(Exception):
    pass


class _Arr(list):
    """A metadata array. The list holds the kept items; .total is the count in the file (a long string array keeps only 64 items)."""
    total = 0


class _Cursor:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def need(self, n):
        if n < 0 or self.pos + n > len(self.data):
            raise Refused("GGUF: unexpected end of file in header")

    def read_fmt(self, fmt):
        sz = struct.calcsize(fmt)
        self.need(sz)
        val = struct.unpack_from(fmt, self.data, self.pos)[0]
        self.pos += sz
        return val

    def read_str(self):
        n = self.read_fmt("<Q")
        if n > (1 << 24):
            raise Refused("GGUF: implausible string length %d" % n)
        self.need(n)
        raw = self.data[self.pos:self.pos + n]
        self.pos += n
        return raw.decode("utf-8", "replace")


def _read_meta_value(c, mtype, depth=0):
    if depth > 2:
        raise Refused("GGUF: array nesting too deep")
    fmt_map = {
        0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
        6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d",
    }
    if mtype in fmt_map:
        v = c.read_fmt(fmt_map[mtype])
        return bool(v) if mtype == 7 else v
    if mtype == 8:
        return c.read_str()
    if mtype == 9:
        et = c.read_fmt("<I")
        cnt = c.read_fmt("<Q")
        if cnt > (1 << 24):
            raise Refused("GGUF: implausible array length %d" % cnt)
        keep = cnt if (et not in (8, 9) and cnt <= 1024) else min(cnt, 64)
        items = _Arr()
        items.total = cnt
        for i in range(cnt):
            e = _read_meta_value(c, et, depth + 1)
            if i < keep:
                items.append(e)
        return items
    raise Refused("GGUF: unknown metadata value type %d" % mtype)


def read_gguf_header(path):
    """Parse GGUF v3 header (metadata + tensor directory) matching gguf_reader.hpp:492-537."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        raise Refused("cannot read %s: %s" % (path, e))
    c = _Cursor(data)
    magic = c.read_fmt("<I")
    if magic != GGUF_MAGIC:
        raise Refused("%s: not a GGUF file (bad magic 0x%08x)" % (path, magic))
    ver = c.read_fmt("<I")
    if ver != GGUF_VERSION:
        raise Refused("%s: GGUF v%d, S1 handles v%d" % (path, ver, GGUF_VERSION))
    n_tensors = c.read_fmt("<Q")
    n_kv = c.read_fmt("<Q")
    meta = {}
    for _ in range(n_kv):
        k = c.read_str()
        mt = c.read_fmt("<I")
        meta[k] = _read_meta_value(c, mt)
    tensors = []
    seen = set()
    for _ in range(n_tensors):
        name = c.read_str()
        if name in seen:
            raise Refused("%s: duplicate tensor name %r" % (path, name))
        seen.add(name)
        nd = c.read_fmt("<I")
        if nd == 0 or nd > 4:
            raise Refused("%s: bad n_dims %d for %s" % (path, nd, name))
        shape = [c.read_fmt("<Q") for _ in range(nd)]
        ttype = c.read_fmt("<I")
        offset = c.read_fmt("<Q")
        tensors.append({"name": name, "shape": shape, "type": ttype, "offset": offset})
    return {"path": path, "version": ver, "meta": meta, "tensors": tensors}


def tensor_role(name):
    if "ffn_gate_exps" in name or "ffn_up_exps" in name:
        return "expert_gu"
    if "ffn_down_exps" in name:
        return "expert_dn"
    if "ple" in name or "per_layer" in name:   # U-B3b-1: before token_embd, because per_layer_token_embd.weight holds "token_embd" (B2-RICO-FACTS.md:34)
        return "ple"
    if "token_embd" in name or name == "output.weight":
        return "embed"
    return "dense"


def check_tensor_format(t, model, path):
    """Validate ggml type id and check against both card (GPU) and CPU kernel tables (Rule S1)."""
    tid = t["type"]
    if tid not in GGML_TYPES:
        raise Refused("REFUSED: unknown ggml type id %d on tensor %s in %s (not in gguf_reader.hpp:56-136, :227)" % (tid, t["name"], path))
    tname, _be, _bb = GGML_TYPES[tid]
    role = tensor_role(t["name"])
    gpu_ok = False
    cpu_ok = False
    if role == "expert_gu":
        gpu_ok = tid in GPU_EXPERT_GU
        cpu_ok = tid in CPU_EXPERT_ALL
    elif role == "expert_dn":
        gpu_ok = tid in GPU_EXPERT_DN
        cpu_ok = tid in CPU_EXPERT_ALL
    elif role == "embed":
        gpu_ok = tid in GPU_EMBED or tid in GPU_DENSE
        cpu_ok = tid in CPU_DENSE or tid in CPU_EXPERT_ALL
    elif role == "ple":
        gpu_ok = tid in GPU_DENSE or tid in GPU_EMBED
        cpu_ok = tid in CPU_DENSE or tid in CPU_EXPERT_ALL
    else:
        gpu_ok = tid in GPU_DENSE or tid in GPU_MMVQ
        cpu_ok = tid in CPU_DENSE or tid in CPU_EXPERT_ALL
    if not gpu_ok or not cpu_ok:
        missing = []
        if not gpu_ok:
            missing.append("card kernel table")
        if not cpu_ok:
            missing.append("CPU kernel table")
        raise Refused(
            "REFUSED: format %s (ggml=%d, role=%s, tensor=%s) of model %s has no entry in the %s. A kernel is owed (a build)."
            % (tname, tid, role, t["name"], model, " or ".join(missing))
        )
    return tname, role


def format_num(v):
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def format_ext(gkey, val):
    """A scalar becomes its text; an array of plain numbers becomes "a,b,c" (the whole array: a short numeric array is kept whole by the reader)."""
    if isinstance(val, _Arr):
        if len(val) != val.total or not val:
            raise Refused("metadata key %s: the array is empty or was cut (%d of %d items)" % (gkey, len(val), val.total))
        if any(isinstance(x, (str, list, dict)) for x in val):
            raise Refused("metadata key %s: an array of numbers is needed" % gkey)
        return ",".join(format_num(x) for x in val)
    if isinstance(val, (list, dict)) or val == "":
        raise Refused("metadata key %s has a bad value %r" % (gkey, val))
    return format_num(val)


def extract_facts(gguf_paths, model, forms_path=None, schema_path=None):
    if not gguf_paths:
        raise Refused("at least one --gguf file is required")
    meta = {}
    tensors = []
    seen_tensors = set()
    for p in gguf_paths:
        g = read_gguf_header(p)
        for k, v in g["meta"].items():
            if k in meta and meta[k] != v and not k.startswith("split."):
                raise Refused("conflicting metadata key %s across shards" % k)
            meta[k] = v
        for t in g["tensors"]:
            if t["name"] in seen_tensors:
                raise Refused("duplicate tensor %s across shards" % t["name"])
            seen_tensors.add(t["name"])
            tname, role = check_tensor_format(t, model, p)
            tensors.append((t["name"], tname, role, t["type"]))
    arch = meta.get("general.architecture")
    if not arch or not isinstance(arch, str):
        raise Refused("missing required GGUF metadata key general.architecture (0 typed sizes)")
    base_req, common_opt, global_opt, vocab_key, arch_req = load_gguf_schema(forms_path, schema_path)
    req_map = dict(base_req)
    for suf in arch_req.get(arch, []):
        if suf not in req_map:
            req_map[suf] = common_opt.get(suf, suf)
    miss = ["%s.%s" % (arch, suf) for suf in sorted(req_map) if ("%s.%s" % (arch, suf)) not in meta]
    if miss:
        raise Refused("missing required %s metadata key(s): %s (0 typed sizes)" % (arch, ", ".join(miss)))

    facts = {
        "container": "gguf",
        "arch": str(arch),
        "model.name": str(meta.get("general.name", model)),
    }
    if "general.size_label" in meta:
        facts["model.size_label"] = str(meta["general.size_label"])

    seen_meta = set()
    for suf, fkey in sorted(req_map.items()):
        gkey = "%s.%s" % (arch, suf)
        seen_meta.add(gkey)
        facts[fkey] = format_ext(gkey, meta[gkey])
    for suf, fkey in sorted(common_opt.items()):
        gkey = "%s.%s" % (arch, suf)
        if gkey in meta and gkey not in seen_meta:
            seen_meta.add(gkey)
            facts[fkey] = format_ext(gkey, meta[gkey])
    prefix = arch + "."
    for gkey in sorted(meta):
        if gkey.startswith(prefix) and gkey not in seen_meta:
            val = meta[gkey]
            suf = gkey[len(prefix):]
            if isinstance(val, _Arr) and len(val) == val.total and val and not any(isinstance(x, (str, list, dict)) for x in val):
                facts.setdefault(suf, format_ext(gkey, val))
            elif not isinstance(val, (list, dict, str)) and val != "":
                facts.setdefault(suf, format_num(val))
    for gkey, fkey in sorted(global_opt.items()):
        if gkey in meta:
            facts[fkey] = format_ext(gkey, meta[gkey])
    if "vocab_size" not in facts and vocab_key in meta and isinstance(meta[vocab_key], _Arr):
        facts["vocab_size"] = str(meta[vocab_key].total)

    by_role = {}
    all_types = set()
    for _n, tn, role, _tid in tensors:
        all_types.add(tn)
        by_role.setdefault(role, set()).add(tn)
    facts["fmt.tensor_types"] = ",".join(sorted(all_types)) if all_types else "none"
    for role in sorted(by_role):
        facts["fmt.role.%s" % role] = ",".join(sorted(by_role[role]))
    return facts, tensors


def parse_header_key_dump(path):
    """Parse GGUF header key dump (no numeric values) for any general.architecture."""
    try:
        text = open(path, encoding="utf-8", errors="replace").read()
    except OSError as e:
        raise Refused("cannot read header dump %s: %s" % (path, e))
    if "\r" in text:
        text = text.replace("\r\n", "\n")
    meta = {}
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s or s in ("--", "==="):
            continue
        if re.match(r"^\d+:general\.", s):
            k = s.split(":", 1)[1]
            if i + 1 < len(lines) and lines[i + 1].startswith("%d-" % (int(s.split(":", 1)[0]) + 1)):
                meta[k] = lines[i + 1].split("-", 1)[1].strip()
    arch = meta.get("general.architecture")
    prefix = (arch + ".") if arch else None
    keys = []
    for ln in lines:
        s = ln.strip()
        if prefix and s.startswith(prefix):
            keys.append(s)
    return meta, keys


def check_header_dump(path, model, forms_path=None, schema_path=None):
    meta, keys = parse_header_key_dump(path)
    arch = meta.get("general.architecture")
    if not arch:
        raise Refused("%s: general.architecture is missing" % path)
    base_req, common_opt, _global_opt, _vk, arch_req = load_gguf_schema(forms_path, schema_path)
    known = set(base_req) | set(common_opt)
    req_suf = set(base_req) | set(arch_req.get(arch, []))
    unmapped = [k for k in keys if k[len(arch) + 1:] not in known]
    missing = ["%s.%s" % (arch, suf) for suf in sorted(req_suf) if ("%s.%s" % (arch, suf)) not in keys]
    if unmapped or missing:
        raise Refused("%s: unmapped=%s missing=%s" % (path, unmapped, missing))
    return {
        "model": model,
        "general.architecture": arch,
        "general.name": meta.get("general.name"),
        "general.size_label": meta.get("general.size_label"),
        "mapped_keys": len(keys),
        "typed_sizes": 0,
        "values_state": "UNVERIFIED (key-name dump only; GGUF binary required for values and tensor types)",
    }


def opt(a, name, default=None):
    if name in a:
        i = a.index(name)
        if i + 1 >= len(a):
            raise Refused("%s needs a value" % name)
        v = a[i + 1]
        del a[i:i + 2]
        return v
    return default


def opts(a, name):
    out = []
    while name in a:
        i = a.index(name)
        if i + 1 >= len(a):
            raise Refused("%s needs a value" % name)
        out.append(a[i + 1])
        del a[i:i + 2]
    return out


# ------------------------------------------------------------------ selftest helpers
def _pack_kv_str(k, v):
    kb, vb = k.encode("utf-8"), v.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb


def _pack_kv_u32(k, v):
    kb = k.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, v)


def _pack_kv_f32(k, v):
    kb = k.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<If", 6, v)


def _pack_kv_arr_u32(k, vals):
    kb = k.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IIQ", 9, 4, len(vals)) + b"".join(struct.pack("<I", v) for v in vals)


def _build_synthetic_gguf(path, kvs, tensors, magic=GGUF_MAGIC, version=GGUF_VERSION):
    """Write a minimal GGUF v3 header file in TMPDIR for desk self-tests."""
    hdr = bytearray(struct.pack("<IIQQ", magic, version, len(tensors), len(kvs)))
    for k, kind, v in kvs:
        if kind == "s":
            hdr += _pack_kv_str(k, v)
        elif kind == "u":
            hdr += _pack_kv_u32(k, v)
        elif kind == "f":
            hdr += _pack_kv_f32(k, v)
        elif kind == "a":
            hdr += _pack_kv_arr_u32(k, v)
    for tname, shape, tid, off in tensors:
        nb = tname.encode("utf-8")
        hdr += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(shape))
        for d in shape:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", tid, off)
    with open(path, "wb") as f:
        f.write(bytes(hdr))


def _sample_qwen4_kvs():
    # Synthetic non-real placeholder numbers used strictly in temporary self-test fixtures.
    return [
        ("general.architecture", "s", "qwen4exp"),
        ("general.name", "s", "Synthetic-Qwen4-Test"),
        ("general.size_label", "s", "test"),
        ("qwen4exp.block_count", "u", 40),
        ("qwen4exp.embedding_length", "u", 2048),
        ("qwen4exp.embedding_length_per_layer_input", "u", 256),
        ("qwen4exp.context_length", "u", 131072),
        ("qwen4exp.attention.head_count", "u", 16),
        ("qwen4exp.attention.head_count_kv", "u", 4),
        ("qwen4exp.attention.key_length", "u", 128),
        ("qwen4exp.attention.value_length", "u", 128),
        ("qwen4exp.attention.layer_norm_rms_epsilon", "f", 1e-6),
        ("qwen4exp.attention.indexer.head_count", "u", 4),
        ("qwen4exp.attention.indexer.key_length", "u", 64),
        ("qwen4exp.attention.indexer.top_k", "u", 64),
        ("qwen4exp.expert_count", "u", 256),
        ("qwen4exp.expert_used_count", "u", 8),
        ("qwen4exp.expert_feed_forward_length", "u", 1024),
        ("qwen4exp.expert_shared_feed_forward_length", "u", 1024),
        ("qwen4exp.rope.dimension_count", "u", 64),
        ("qwen4exp.rope.freq_base", "f", 1000000.0),
        ("qwen4exp.nextn_predict_layers", "u", 1),
        ("qwen4exp.ple.conv_kernel", "u", 4),
        ("qwen4exp.ple.eos_token_id", "u", 2),
        ("qwen4exp.ple.heads_per_ngram", "u", 2),
        ("qwen4exp.ple.image_token_id", "u", 3),
        ("qwen4exp.ple.ngram_size", "u", 3),
        # U-B3b-1 extended keys (synthetic numbers)
        ("qwen4exp.hyper_connection.count", "u", 4),
        ("qwen4exp.hyper_connection.low_rank", "u", 8),
        ("qwen4exp.rope.dimension_sections", "a", [3, 3, 2, 0]),
        ("qwen4exp.ssm.conv_kernel", "u", 4),
        ("qwen4exp.ssm.group_count", "u", 2),
        ("qwen4exp.ssm.inner_size", "u", 64),
        ("qwen4exp.ssm.state_size", "u", 16),
        ("qwen4exp.ssm.time_step_rank", "u", 4),
        ("qwen4exp.full_attention_interval", "u", 4),
        ("qwen4exp.ple.layers", "a", [1]),
        ("qwen4exp.ple.head_offsets", "a", [0, 11]),
        ("qwen4exp.ple.head_vocab_sizes", "a", [11, 13]),
        ("qwen4exp.ple.layer_multipliers", "a", [5, 7, 9]),
        ("qwen4exp.vocab_size", "u", 1000),
        ("tokenizer.ggml.eos_token_id", "u", 2),
        ("tokenizer.ggml.padding_token_id", "u", 0),
    ]


def selftest():
    bad = 0

    def ck(name, cond):
        nonlocal bad
        print(("ok   " if cond else "FAIL ") + name)
        if not cond:
            bad += 1

    with tempfile.TemporaryDirectory(prefix="s1_selftest_") as td:
        # 1. Valid synthetic GGUF v3 with supported IQ3_XXS (18), Q8_0 (8), BF16 (30), F32 (0)
        g_ok = os.path.join(td, "ok.gguf")
        _build_synthetic_gguf(g_ok, _sample_qwen4_kvs(), [
            ("token_embd.weight", [2048, 1000], 30, 0),
            ("blk.0.ffn_gate_exps.weight", [2048, 1024, 256], 18, 64),
            ("blk.0.ffn_up_exps.weight", [2048, 1024, 256], 18, 128),
            ("blk.0.ffn_down_exps.weight", [1024, 2048, 256], 18, 192),
            ("blk.0.ffn_gate_shexp.weight", [2048, 1024], 8, 256),
            ("blk.0.attn_norm.weight", [2048], 0, 320),
        ])
        facts, _ = extract_facts([g_ok], "qwen4")
        ck("valid synthetic GGUF v3 extracts all 24 qwen4exp facts", len(facts) >= 28 and facts["fmt.role.expert_dn"] == "IQ3_XXS")

        # 2. one_gen.read_kv compatibility
        here = os.path.dirname(os.path.abspath(__file__))
        one_gen_path = os.path.join(here, "one_gen.py")
        if os.path.isfile(one_gen_path):
            import importlib.util
            spec = importlib.util.spec_from_file_location("one_gen_mod", one_gen_path)
            og = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(og)
            kv_bytes = "".join("%s %s\n" % (k, facts[k]) for k in sorted(facts)).encode("utf-8")
            parsed_kv = og.read_kv(kv_bytes, "selftest.model-facts.txt", " ")
            ck("emitted facts parse cleanly via one_gen.read_kv", parsed_kv["num_hidden_layers"] == "40" and parsed_kv["container"] == "gguf")

        # 3. Multi-shard GGUF v3
        s0 = os.path.join(td, "shard0.gguf")
        s1 = os.path.join(td, "shard1.gguf")
        _build_synthetic_gguf(s0, _sample_qwen4_kvs() + [("split.no", "u", 0), ("split.count", "u", 2)], [
            ("blk.0.ffn_gate_exps.weight", [2048, 1024, 256], 18, 0),
        ])
        _build_synthetic_gguf(s1, [("split.no", "u", 1), ("split.count", "u", 2)], [
            ("blk.0.ffn_down_exps.weight", [1024, 2048, 256], 18, 0),
        ])
        facts_ms, tens_ms = extract_facts([s0, s1], "qwen4")
        ck("multi-shard GGUF v3 merges metadata and tensors", len(tens_ms) == 2 and facts_ms["n_routed_experts"] == "256")

        # 4. Unknown ggml type id -> Refused (rc 2)
        g_unk = os.path.join(td, "unk.gguf")
        _build_synthetic_gguf(g_unk, _sample_qwen4_kvs(), [("blk.0.ffn_gate_exps.weight", [2048, 1024, 256], 99, 0)])
        got_unk = False
        try:
            extract_facts([g_unk], "qwen4")
        except Refused as e:
            got_unk = "unknown ggml type id 99" in str(e)
        ck("unknown ggml type id 99 refused", got_unk)

        # 5. Known ggml type missing GPU and CPU kernel (41 Q1_0) -> Refused (rc 2)
        g_nokern = os.path.join(td, "q1_0.gguf")
        _build_synthetic_gguf(g_nokern, _sample_qwen4_kvs(), [("blk.0.ffn_gate_exps.weight", [2048, 1024, 256], 41, 0)])
        got_nokern = False
        try:
            extract_facts([g_nokern], "qwen4")
        except Refused as e:
            got_nokern = "Q1_0" in str(e) and "card kernel table" in str(e) and "CPU kernel table" in str(e)
        ck("Q1_0 (ggml=41) refused for missing card and CPU kernel", got_nokern)

        # 6. Role-specific missing GPU down kernel (17 IQ2_XS on ffn_down_exps) -> Refused (rc 2)
        g_iq2dn = os.path.join(td, "iq2xs_dn.gguf")
        _build_synthetic_gguf(g_iq2dn, _sample_qwen4_kvs(), [("blk.0.ffn_down_exps.weight", [1024, 2048, 256], 17, 0)])
        got_iq2dn = False
        try:
            extract_facts([g_iq2dn], "qwen4")
        except Refused as e:
            got_iq2dn = "IQ2_XS" in str(e) and "card kernel table" in str(e)
        ck("IQ2_XS (ggml=17) on ffn_down_exps refused (missing in STRATA_D_FMTS)", got_iq2dn)

        # 7. Missing required qwen4exp key -> Refused (0 typed sizes)
        g_miss = os.path.join(td, "miss.gguf")
        _build_synthetic_gguf(g_miss, [kv for kv in _sample_qwen4_kvs() if kv[0] != "qwen4exp.ple.ngram_size"], [])
        got_miss = False
        try:
            extract_facts([g_miss], "qwen4")
        except Refused as e:
            got_miss = "qwen4exp.ple.ngram_size" in str(e) and "0 typed sizes" in str(e)
        ck("missing metadata key refused (0 typed sizes)", got_miss)

        # 7b. U-B3b-1: the extended keys are read; a missing required extended key is refused
        ck("extended facts: ssm.time_step_rank, hc.count, rope.sections, ple.head_offsets, vocab_size, eos_token_id",
           facts["ssm.time_step_rank"] == "4" and facts["hc.count"] == "4" and facts["rope.sections"] == "3,3,2,0"
           and facts["ple.head_offsets"] == "0,11" and facts["vocab_size"] == "1000" and facts["eos_token_id"] == "2")
        g_miss2 = os.path.join(td, "miss2.gguf")
        _build_synthetic_gguf(g_miss2, [kv for kv in _sample_qwen4_kvs() if kv[0] != "qwen4exp.ssm.time_step_rank"], [])
        got_miss2 = False
        try:
            extract_facts([g_miss2], "qwen4")
        except Refused as e:
            got_miss2 = "qwen4exp.ssm.time_step_rank" in str(e)
        ck("missing required extended key refused", got_miss2)

        # 7c. U-B3b-1: per_layer_token_embd.weight (Q8_0) is role ple, not embed; IQ2_S (22) is accepted on ffn_down_exps
        ck("tensor_role: per_layer_token_embd.weight is ple", tensor_role("per_layer_token_embd.weight") == "ple" and tensor_role("token_embd.weight") == "embed")
        g_ple = os.path.join(td, "ple.gguf")
        _build_synthetic_gguf(g_ple, _sample_qwen4_kvs(), [
            ("per_layer_token_embd.weight", [128, 1000], 8, 0),
            ("blk.0.ffn_down_exps.weight", [1024, 2048, 256], 22, 64),
        ])
        facts_ple, _ = extract_facts([g_ple], "qwen4")
        ck("fmt.role.ple is Q8_0 and IQ2_S (22) ffn_down_exps is accepted", facts_ple.get("fmt.role.ple") == "Q8_0" and facts_ple.get("fmt.role.expert_dn") == "IQ2_S" and "fmt.role.embed" not in facts_ple)

        # 8. Bad magic -> Refused
        g_bad = os.path.join(td, "bad.gguf")
        _build_synthetic_gguf(g_bad, [], [], magic=0x12345678)
        got_bad = False
        try:
            extract_facts([g_bad], "qwen4")
        except Refused as e:
            got_bad = "bad magic" in str(e)
        ck("bad GGUF magic refused", got_bad)

        # 9. Non-qwen4exp generic synthetic architecture
        g_other = os.path.join(td, "other.gguf")
        _build_synthetic_gguf(g_other, [
            ("general.architecture", "s", "synth_arch_v1"),
            ("general.name", "s", "Synth-Model-1"),
            ("synth_arch_v1.block_count", "u", 6),
            ("synth_arch_v1.embedding_length", "u", 512),
            ("synth_arch_v1.context_length", "u", 8192),
            ("synth_arch_v1.attention.head_count", "u", 8),
            ("synth_arch_v1.attention.head_count_kv", "u", 2),
            ("synth_arch_v1.attention.layer_norm_rms_epsilon", "f", 1e-6),
            ("synth_arch_v1.expert_count", "u", 16),
            ("synth_arch_v1.custom_flag", "u", 7),
        ], [("blk.0.ffn_gate_exps.weight", [512, 256, 16], 18, 0)])
        f_other, _ = extract_facts([g_other], "synth_arch_v1")
        ck("non-qwen4exp synthetic architecture parses without hardcoded arch check",
           f_other.get("arch") == "synth_arch_v1" and f_other.get("num_hidden_layers") == "6" and f_other.get("custom_flag") == "7")

    print("s1_model_facts selftest: %d bad" % bad)
    return 2 if bad else 0


def cmd_parse(a):
    ggufs = opts(a, "--gguf")
    model = opt(a, "--model")
    forms = opt(a, "--forms")
    schema = opt(a, "--schema")
    out = opt(a, "--out")
    as_json = "--json" in a
    if as_json:
        a.remove("--json")
    if not model:
        raise Refused("missing --model")
    facts, tensors = extract_facts(ggufs, model, forms_path=forms, schema_path=schema)
    if as_json:
        text = json.dumps({"model": model, "facts": facts, "tensor_count": len(tensors)}, indent=1, sort_keys=True) + "\n"
    else:
        text = "".join("%s %s\n" % (k, facts[k]) for k in sorted(facts))
    if out:
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    return 0


def cmd_check_header(a):
    hdr = opt(a, "--header")
    model = opt(a, "--model", "qwen4")
    forms = opt(a, "--forms")
    schema = opt(a, "--schema")
    if not hdr:
        raise Refused("missing --header")
    info = check_header_dump(hdr, model, forms_path=forms, schema_path=schema)
    sys.stdout.write(json.dumps(info, indent=1) + "\n")
    return 0


def cmd_tables():
    doc = {
        "ggml_types": {str(k): {"name": v[0], "block_elems": v[1], "block_bytes": v[2]} for k, v in sorted(GGML_TYPES.items())},
        "gpu_expert_gu": sorted(GPU_EXPERT_GU),
        "gpu_expert_dn": sorted(GPU_EXPERT_DN),
        "gpu_mmvq": sorted(GPU_MMVQ),
        "cpu_one_uqk": sorted(CPU_ONE_UQK),
        "cpu_one_iqk": sorted(CPU_ONE_IQK),
        "cpu_expert_all": sorted(CPU_EXPERT_ALL),
    }
    sys.stdout.write(json.dumps(doc, indent=1) + "\n")
    return 0


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    try:
        sys.stdout.reconfigure(newline="\n")
    except AttributeError:
        pass
    if not a or a[0] in ("-h", "--help", "help"):
        sys.stdout.write(__doc__)
        return 0
    cmd = a.pop(0)
    try:
        if cmd == "parse":
            return cmd_parse(a)
        if cmd == "check-header":
            return cmd_check_header(a)
        if cmd == "tables":
            return cmd_tables()
        if cmd == "selftest":
            return selftest()
        raise Refused("unknown command %r" % cmd)
    except Refused as e:
        sys.stderr.write("s1_model_facts.py %s: %s\n" % (cmd, e))
        return 2


if __name__ == "__main__":
    sys.exit(main())
