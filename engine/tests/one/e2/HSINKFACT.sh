#!/bin/bash
# S06. Probe sparse native packs through the real reader and family hook, without a backend.
set -eu
E=$(cd "$(dirname "$0")/../../.." && pwd)
W=$(mktemp -d "${TMPDIR:-$HOME}/hsinkfact.XXXXXX")
trap 'rm -rf "$W"' EXIT
cd "$W"
ulimit -c 0
# MXFP8 expert tensors and scales, plus a trunk tensor outside the expert byte count.
python3 -I -B - <<'PYTHON'
import json, struct
header = {}
offset = 0
for layer in range(24):
    for name, rows, cols in [('w13', 2304, 2304), ('w2', 2304, 1152)]:
        for suffix, width in [('weight', cols), ('weight_scale', cols // 32)]:
            end = offset + 128 * rows * width
            header[f'model.llm.layers.{layer}.mlp.experts.{name}_{suffix}'] = dict(
                dtype='U8' if suffix == 'weight_scale' else 'F8_E4M3',
                shape=[128, rows, width], data_offsets=[offset, end])
            offset = end
header['model.llm.norm.weight'] = dict(dtype='F32', shape=[2304], data_offsets=[offset, offset+9216])
data = json.dumps(header).encode()
with open('model.safetensors', 'wb') as f:
    f.write(struct.pack('<Q', len(data)) + data)
    f.truncate(f.tell() + offset + 9216)
PYTHON
cat > probe.cpp <<'CPP'
#include "ink_one_port.h"
#include <cassert>
#include <fstream>
#include <map>
#include <zstd.h>

using namespace strata::artifact;
using namespace strata::quant::sk;
using Rows = std::map<std::string, std::string>;

// Section 0 and 3 are read by InkModelFile::open. Leave the weight pages sparse.
static uint64_t pack(const char* path, SkCode code, const char* fmt, int hidden = 2304, bool incomplete = false) {
    const std::string json = R"({"config":{"text_config":{"num_hidden_layers":24,"n_routed_experts":128,"hidden_size":)"
        + std::to_string(hidden) + R"(,"intermediate_size":1152,"num_attention_heads":24,"num_key_value_heads":8,"head_dim":128}},
        "trunk_tensors":[{"name":"weight","format":")" + fmt + R"(","shape":[256],"offset":0,"bytes":512}]})";
    char compressed[4096];
    const size_t n = ZSTD_compress(compressed, sizeof compressed, json.data(), json.size(), 1);
    assert(!ZSTD_isError(n));
    std::vector<StrataExpertEntry> dir(24 * 128 - incomplete);
    uint64_t total = 0;
    for (size_t i = 0; i < dir.size(); ++i) {
        auto& e = dir[i];
        e.expert_id = i % 128;
        const auto q = i == 0 ? SkCode::S2_K : code;  // nonuniform directory
        e.gu_code_id = e.dn_code_id = static_cast<uint8_t>(q);
        e.body_offset = total;
        e.body_bytes = 3 * (2304 * 1152 / QK_S) * superblock_bytes(q);
        e.dn_offset = 2 * (e.body_bytes / 3);
        total += e.body_bytes;
    }
    StrataSectionEntry sections[6]{};
    for (unsigned i = 0; i < 6; ++i) sections[i].section_id = i;
    sections[0].file_offset = 4096; sections[0].byte_length = n;
    sections[1].file_offset = 8192; sections[1].byte_length = 512;
    sections[3].file_offset = 12288; sections[3].byte_length = dir.size() * sizeof(dir[0]);
    sections[4].file_offset = 27 * 4096; sections[4].byte_length = total;
    std::ofstream file(path, std::ios::binary);
    file.write("STRATA\0\1\1\0\0\0\0\0\6\0", 16).write(reinterpret_cast<char*>(sections), sizeof sections);
    file.seekp(4096).write(compressed, n);
    file.seekp(12288).write(reinterpret_cast<char*>(dir.data()), sections[3].byte_length);
    file.seekp(sections[4].file_offset + total - 1).put(0);
    assert(file.good());
    return total;
}

int main() {
    const auto a = pack("a.strata", SkCode::S3_K, "S6_K");
    const auto b = pack("b.strata", SkCode::S4_K, "BF16");
    pack("wrong.strata", SkCode::S3_K, "S6_K", 2048);
    pack("short.strata", SkCode::S3_K, "S6_K", 2304, true);
    ink2::InkModelFile live;
    std::string err;
    assert(live.open("a.strata", err));
    ink_one_port::Cfg cfg;
    cfg.model = &live;
    cfg.probe = [](const std::string& p, ink2::InkModelFile& target, std::string& why) {
        return target.open(p, why);
    };
    ink_one_port::Wrap wrap(cfg);
    auto* fam = wrap.family();
    auto probe = [&](const char* path, const char* refusal = nullptr) {
        strata_one_facts f{};
        char why[256]{};
        const int rc = fam->probe_file(fam, &path, 1, &f, why, sizeof why);
        std::printf("probe %s rc=%d %s\n", path, rc, why);
        assert(refusal ? rc != 0 && std::strstr(why, refusal) : rc == 0);
        Rows rows;
        for (int i = 0; i < f.n; ++i) rows[f.a[i].k] = f.a[i].v;
        strata_one_facts_free(&f);
        assert(live.path == "a.strata" && live.rd.is_open() && live.m.trunk.at("weight").fmt == ink2::F_S6);
        return rows;
    };
    auto check = [](Rows rows, uint64_t expected, bool first) {
        std::printf("expert_bytes=%s expected=%llu experts_gb=%s container=%s s6k=%s bf16=%s\n",
                    rows["m.expert_bytes"].c_str(), (unsigned long long)expected, rows["m.experts_gb"].c_str(),
                    rows["m.container"].c_str(), rows["m.fmt.s6k"].c_str(), rows["m.fmt.bf16"].c_str());
        assert(rows["m.expert_bytes"] == std::to_string(expected));
        assert(std::stod(rows.at("m.experts_gb")) == double(expected) / (1ULL << 30));
        assert(rows["m.container"] == "strata" && rows["m.fmt.sf4"] == "1" && rows["m.fmt.sk"] == "1");
        assert(rows["m.fmt.s6k"] == (first ? "1" : "0") && rows["m.fmt.bf16"] == (first ? "0" : "1"));
        for (auto key : {"m.fmt.gguf_int", "m.fmt.f32", "m.fmt.mx8", "m.fmt.q8row"}) assert(rows[key] == "0");
    };
    const auto before = probe("a.strata");
    check(before, a, true);
    check(probe("b.strata"), b, false);
    assert(probe("a.strata") == before);
    const auto st = probe("model.safetensors");
    assert(st.at("m.container") == "safetensors" && st.at("m.fmt.f32") == "1");
    assert(st.at("m.fmt.sk") == "0" && st.at("m.fmt.sf4") == "0" && st.at("m.fmt.gguf_int") == "0");
    assert(st.at("m.expert_bytes") == std::to_string(24ULL * 128 * 3 * 2304 * 1152 / 32 * 33));
    probe("wrong.strata", "m.hidden_size");
    probe("short.strata", "expert");
    assert(probe("a.strata") == before);
    std::printf("CASE A-B-A identity (%zu rows), unchanged live model\n", before.size());
}
CPP
g++ -std=c++17 -O0 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-format-truncation -pthread \
    -I"$E/src/inkling2" -I"$E/src" -I"$E/include" -I"$E/tests/one/stub" -I"$E/third_party/zstd-dec" \
    probe.cpp "$E/src/artifact/strata_reader.cpp" "$E/src/quant/dequant.cpp" -l:libzstd.so.1 -o probe
stdbuf -oL ./probe
echo "PASS HSINKFACT"
