// engine/src/inkling2/ink_main.cpp - Standalone `strata-inkling` Shape-Engine Binary for Inkling-2-Mini (.strata v1.1)
// Supports: --version, --info, --export-tokenizer, --selfcheck, --bench (--parallel 1|4|8|32|64), --kld-eval, --serve, and direct CLI generation.
// MIT License - Copyright (c) 2026 Strata contributors
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "ink_backend.h"
#include "ink_batch.h"
#include "ink_manifest.h"
#include "ink_vision.h"
#include "ink_one_hub.h"   // one/hub: the one include of the ONE ENGINE adapters (core1, core3, then the packages)
// One serve loop: the serve mode always runs the ONE main (src/one/one_main.cpp).
// This file is the ONE translation unit that defines the 3 build symbols of one_main.cpp (strata_one_family, strata_one_open_reader, strata_one_dev_read).
#define INK_ONE_SEAM_SYMBOLS 1
#include "ink_one_seam.h"
#include "../one/core/one_proto.hpp"
#include "../one/core/one_sample.hpp"
#include "strata/core/volta_forever.hpp"

using namespace ink2;

#ifndef INKLING_VERSION
#define INKLING_VERSION "0.1.66"
#endif

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int cmd_export_tokenizer(const std::string& file, const std::string& dir) {
    InkModelFile mf;
    std::string err;
    if (!mf.open(file, err, /*keep_tokenizer=*/true)) {
        fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    std::filesystem::create_directories(dir);
    auto write_str = [&](const std::string& name, const std::string& content) -> bool {
        if (content.empty()) return true;
        std::string path = dir + "/" + name;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f || std::fwrite(content.data(), 1, content.size(), f) != content.size()) {
            fprintf(stderr, "cannot write %s\n", path.c_str());
            if (f) std::fclose(f);
            return false;
        }
        std::fclose(f);
        return true;
    };
    if (!write_str("chat_template.jinja", mf.m.chat_template)) return 1;
    if (!write_str("tokenizer.hf.json", mf.m.tokenizer_json)) return 1;
    printf("format=%s chat_template: %zu bytes, tokenizer_json: %zu bytes\n",
           source_kind_name(mf.kind), mf.m.chat_template.size(), mf.m.tokenizer_json.size());
    return 0;
}

static int cmd_info(const std::string& file, const std::string& vision, const std::string& dspark_path) {
    std::string err;
    // Check VisionShard (.strata) first
    if (!SafetensorsAdapter::is_safetensors_path(file) && !GgufAdapter::is_gguf_path(file)) {
        strata::artifact::StrataFileReader rd;
        if (!rd.open(file, err)) {
            fprintf(stderr, "open: %s\n", err.c_str());
            return 1;
        }
        if (rd.header().profile == strata::artifact::StrataProfile::VisionShard) {
            rd.close();
            VisionShardInfo vi;
            if (!vision_probe(file, vi, err)) {
                fprintf(stderr, "vision shard: %s\n", err.c_str());
                return 1;
            }
            printf("arch=inkling2_vision layers=%d hidden=%d out_hidden=%d patch=%d merge=%d tensors=%zu image_pad=%d\n",
                   vi.c.layers, vi.c.hidden, vi.c.out_hidden, vi.c.patch, vi.c.merge, vi.T.size(), vi.c.image_token);
            return 0;
        }
    }
    InkModelFile mf;
    if (!mf.open(file, err, /*keep_tokenizer=*/false, dspark_path)) {
        fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    const InkManifest& m = mf.m;
    int images = 1;
    if (!vision.empty()) {
        VisionShardInfo vi;
        std::string verr;
        images = vision_probe(vision, vi, verr) ? 1 : 0;
        if (!images) fprintf(stderr, "vision shard: %s\n", verr.c_str());
    }
    printf("arch=inkling2_loop format=%s build=%s layers=%d visits=%d hidden=%d vocab=%d experts=%d eos=%d drafter=%s images=%d image_pad=%d parallel=%d\n",
           source_kind_name(mf.kind),
           m.build.empty() ? "unknown" : m.build.c_str(),
           m.c.n_phys, m.c.n_visits, m.c.hidden, m.c.vocab_unpadded, m.c.n_experts, m.c.eos_token_id,
           m.dspark.present ? "dspark" : "none", images, m.c.image_token_id, kMaxParallelSlots);
    return 0;
}

static int cmd_selfcheck(const std::string& model_path, bool force_cpu, bool verify_hash, const BackendOpts& bopts) {
    auto backend = make_default_backend(force_cpu, &bopts);
    std::string err;
    InkModelFile mf;
    if (!model_path.empty()) {
        if (!mf.open(model_path, err, false, bopts.dspark_path)) {
            fprintf(stderr, "[selfcheck] FAIL open: %s\n", err.c_str());
            return 1;
        }
        if (!ink_one_hub::apply(mf, bopts)) return 2;
        if (verify_hash) {
            printf("[selfcheck] Verifying SHA-256 of Sections 0..5...\n");
            if (!mf.verify_sections(err, true)) {
                fprintf(stderr, "[selfcheck] FAIL hash: %s\n", err.c_str());
                return 1;
            }
        }
        if (!backend->init(mf, bopts, err)) {
            fprintf(stderr, "[selfcheck] FAIL init: %s\n", err.c_str());
            return 1;
        }
    }
    if (!backend->selfcheck(err)) {
        fprintf(stderr, "[selfcheck] FAIL: %s\n", err.c_str());
        return 1;
    }
    printf("[selfcheck] PASS backend=%s (%s)\n", backend->backend_name(), backend->device_info().c_str());
    return 0;
}

static int cmd_bench(const std::string& model_path, const BackendOpts& bopts, int prompt_len, int gen_len, bool force_cpu, bool use_dspark) {
    InkModelFile mf;
    std::string err;
    if (!mf.open(model_path, err, false, bopts.dspark_path)) {
        fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    if (!ink_one_hub::apply(mf, bopts)) return 2;
    BackendOpts bo = bopts;
    bo.enable_dspark = use_dspark;
    if (prompt_len + gen_len > bo.max_ctx) {
        bo.max_ctx = prompt_len + gen_len + 16;
    }
    auto backend = make_default_backend(force_cpu, &bo);
    if (!backend->init(mf, bo, err)) {
        fprintf(stderr, "init: %s\n", err.c_str());
        return 1;
    }
    const int eff_ctx = (backend->effective_max_ctx() > 0) ? backend->effective_max_ctx() : bo.max_ctx;
    if (prompt_len >= eff_ctx) {
        fprintf(stderr, "[bench] clamping prompt_len %d -> %d to fit effective max_ctx=%d\n", prompt_len, std::max(1, eff_ctx - 1), eff_ctx);
        prompt_len = std::max(1, eff_ctx - 1);
    }
    const int max_dec_steps = std::max(0, eff_ctx - prompt_len);
    if (gen_len > max_dec_steps) {
        fprintf(stderr, "[bench] clamping gen_len %d -> %d to fit effective max_ctx=%d (prompt=%d)\n",
                gen_len, max_dec_steps, eff_ctx, prompt_len);
        gen_len = max_dec_steps;
    }
    const int P = std::max(1, std::min(kMaxParallelSlots, bo.parallel));
    const int V = mf.m.c.vocab_unpadded;
    for (int s = 0; s < P; ++s) {
        if (!backend->alloc_slot(s, eff_ctx, bo.kv_dtype, err)) {
            fprintf(stderr, "alloc_slot %d: %s\n", s, err.c_str());
            return 1;
        }
    }
    // Synthetic prompt per slot
    std::vector<int32_t> next_tok(P, 100);
    std::vector<float> logits(static_cast<size_t>(P) * V);
    StepBatch batch;
    double t_pf0 = now_s();
    for (int p0 = 0; p0 < prompt_len; p0 += bo.chunk) {
        int len = std::min(bo.chunk, prompt_len - p0);
        batch.clear();
        batch.capture_taps = use_dspark;
        for (int s = 0; s < P; ++s) {
            for (int k = 0; k < len; ++k) {
                bool is_last = (p0 + k == prompt_len - 1);
                batch.push(s, p0 + k, 100 + ((s * 31 + p0 + k) % 1000), is_last);
            }
        }
        if (!backend->forward_batch(batch, (p0 + len == prompt_len) ? logits.data() : nullptr, nullptr, err)) {
            fprintf(stderr, "bench prefill err: %s\n", err.c_str());
            return 1;
        }
    }
    double pf_s = now_s() - t_pf0;
    for (int s = 0; s < P; ++s) {
        const float* lg = logits.data() + static_cast<size_t>(s) * V;
        int32_t best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        next_tok[s] = best;
    }

    double t_dec0 = now_s();
    int total_gen = 0;
    if (use_dspark && P == 1) {
        int cur_pos = prompt_len;
        while (total_gen < gen_len && cur_pos < eff_ctx) {
            const int rem = std::min(gen_len - total_gen, eff_ctx - cur_pos);
            if (rem >= 2 && cur_pos + 12 < eff_ctx) {
                int32_t emitted[16]{};
                int drafted = 0;
                const int n_emit = backend->dspark_spec_step_greedy(
                    0, next_tok[0], cur_pos, rem, emitted, &drafted, err);
                if (n_emit < 0) { fprintf(stderr, "bench spec err: %s\n", err.c_str()); return 1; }
                if (n_emit > 0) {
                    next_tok[0] = emitted[n_emit - 1];
                    cur_pos += n_emit;
                    total_gen += n_emit;
                    continue;
                }
            }
            batch.clear();
            batch.capture_taps = true;
            batch.push(0, cur_pos++, next_tok[0], true);
            if (!backend->forward_batch(batch, logits.data(), nullptr, err)) {
                fprintf(stderr, "bench decode err: %s\n", err.c_str());
                return 1;
            }
            int32_t best = 0;
            for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
            next_tok[0] = best;
            ++total_gen;
        }
    } else {
        for (int step = 0; step < gen_len; ++step) {
            batch.clear();
            batch.capture_taps = use_dspark;
            for (int s = 0; s < P; ++s) batch.push(s, prompt_len + step, next_tok[s], true);
            if (!backend->forward_batch(batch, logits.data(), nullptr, err)) {
                fprintf(stderr, "bench decode err: %s\n", err.c_str());
                return 1;
            }
            for (int s = 0; s < P; ++s) {
                const float* lg = logits.data() + static_cast<size_t>(s) * V;
                int32_t best = 0;
                for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
                next_tok[s] = best;
                ++total_gen;
            }
        }
    }
    double dec_s = now_s() - t_dec0;
    double ppts = (P * prompt_len) / std::max(pf_s, 1e-9);
    double tps_agg = total_gen / std::max(dec_s, 1e-9);
    printf("[bench] backend=%s format=%s parallel=%d gpus=%d kv=%s prompt=%d gen=%d | prefill=%.1f ppts (%.2fs) | decode=%.1f tps agg (%.1f tps/slot, %.2fs)\n",
           backend->backend_name(), source_kind_name(mf.kind), P, bo.gpus, kv_dtype_name(backend->stats().kv_dtype),
           prompt_len, gen_len, ppts, pf_s, tps_agg, tps_agg / P, dec_s);
    return 0;
}

// ---- Q1 begin: long-document mode helpers (the host test x5/Q1 includes the whole file with main renamed) ----
// Source: FABLE-RULING-K16Q-5DEC.md section 2, compared with upstream ff17a139f (long-document KL mode) and 2d96ef73c (adds <iterator>), read in the WSL clone ~/or-work/upstream-strata. Differences from upstream: see x5/Q1/REPORT.md.
// Reference file, full form (the parent): int32 n_tok (> 1), int32 V, int32 ids[n_tok], float logits[n_tok * V].
// Reference file, row form: int32 -n_tok, int32 V, int32 tail, int32 stride, int32 ids[n_tok], float logits[m * V].
// The m scored rows are the positions q1_kld_rows(n_tok, tail, stride). Row j of the logits holds position rows[j].
struct Q1Hdr {
    int32_t n = 0, V = 0, tail = 0, stride = 0;
    bool row = false;
};

// Strict positive integer: digits only, 1..INT32_MAX. Returns false for anything else.
static bool q1_parse_pos_int(const char* s, int32_t& out) {
    if (!s || !*s) return false;
    long long v = 0;
    for (const char* p = s; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        v = v * 10 + (*p - '0');
        if (v > INT32_MAX) return false;
    }
    if (v < 1) return false;
    out = static_cast<int32_t>(v);
    return true;
}

// Scored positions t in [0, n-2] (position t predicts token t+1): the last min(tail, n-1) positions, every stride-th one.
static std::vector<int32_t> q1_kld_rows(int32_t n, int32_t tail, int32_t stride) {
    std::vector<int32_t> r;
    if (n < 2 || tail < 1 || stride < 1) return r;
    const int64_t first = static_cast<int64_t>(n) - 1 - std::min<int64_t>(tail, n - 1);
    for (int64_t t = first; t <= static_cast<int64_t>(n) - 2; t += stride) r.push_back(static_cast<int32_t>(t));
    return r;
}

// Read the whole file of --prompt-ids @FILE; trailing white space is dropped. Returns false when it cannot be read.
static bool q1_read_ids_file(const std::string& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    if (in.bad()) return false;
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ' || out.back() == '\t')) out.pop_back();
    return true;
}

// Chunks [begin, end) of n tokens; chunk <= 0 gives one chunk of all n tokens.
static std::vector<std::pair<int32_t, int32_t>> q1_chunks(int32_t n, int32_t chunk) {
    std::vector<std::pair<int32_t, int32_t>> c;
    const int32_t step = chunk > 0 ? chunk : std::max<int32_t>(n, 1);
    for (int64_t b = 0; b < n; b += step) c.emplace_back(static_cast<int32_t>(b), static_cast<int32_t>(std::min<int64_t>(n, b + step)));
    return c;
}

// Header read. 0 = ok, 1 = invalid or short. Full form needs n_tok > 1 (as the parent); row form needs -n_tok >= 2, tail >= 1, stride >= 1.
static int q1_read_header(FILE* f, Q1Hdr& h) {
    int32_t n_tok = 0, V = 0;
    if (std::fread(&n_tok, 4, 1, f) != 1 || std::fread(&V, 4, 1, f) != 1) return 1;
    if (n_tok > 1) { h.n = n_tok; h.V = V; h.row = false; h.tail = 0; h.stride = 0; return 0; }
    if (n_tok < -1 && n_tok != INT32_MIN) {   // INT32_MIN: -n_tok overflows, so it is invalid
        int32_t tail = 0, stride = 0;
        if (std::fread(&tail, 4, 1, f) != 1 || std::fread(&stride, 4, 1, f) != 1) return 1;
        if (tail < 1 || stride < 1) return 1;
        h.n = -n_tok; h.V = V; h.row = true; h.tail = tail; h.stride = stride;
        return 0;
    }
    return 1;
}

static bool q1_write_header(FILE* f, const Q1Hdr& h) {
    const int32_t n_tok = h.row ? -h.n : h.n;
    bool ok = std::fwrite(&n_tok, 4, 1, f) == 1 && std::fwrite(&h.V, 4, 1, f) == 1;
    if (h.row) ok = ok && std::fwrite(&h.tail, 4, 1, f) == 1 && std::fwrite(&h.stride, 4, 1, f) == 1;
    return ok;
}

// Forward of ids in chunks on slot 0. want[i] = 1 asks for the logits row of position i. The rows land in out in position order
// (compact, as forward_batch gives them). out may be null when no row is wanted. One chunk = the whole list = the parent call.
static bool q1_forward(InkBackend& backend, const std::vector<int32_t>& ids, const std::vector<uint8_t>& want,
                       int32_t chunk, float* out, int32_t V, std::string& err) {
    size_t off = 0;
    for (const auto& c : q1_chunks(static_cast<int32_t>(ids.size()), chunk)) {
        StepBatch batch;
        for (int32_t i = c.first; i < c.second; ++i) batch.push(0, i, ids[i], want[i] != 0);
        const int cnt = batch.count_logits();
        if (!backend.forward_batch(batch, cnt > 0 ? out + off * static_cast<size_t>(V) : nullptr, nullptr, err)) return false;
        off += static_cast<size_t>(cnt);
    }
    return true;
}

// Sums of the KLD score. Row j of ref_lg and of got_lg (V floats each) is the position rows[j]. Same loop as the parent.
struct Q1Score { double kld_sum = 0.0, nll_sum = 0.0; int top1_ok = 0; };
static Q1Score q1_kld_score(const std::vector<int32_t>& rows, const std::vector<int32_t>& ids,
                            const float* ref_lg, const float* got_lg, int V) {
    Q1Score s;
    for (size_t j = 0; j < rows.size(); ++j) {
        const int t = rows[j];
        const float* p_lg = ref_lg + j * static_cast<size_t>(V);
        const float* q_lg = got_lg + j * static_cast<size_t>(V);
        float mp = p_lg[0], mq = q_lg[0];
        int bp = 0, bq = 0;
        for (int v = 1; v < V; ++v) {
            if (p_lg[v] > mp) { mp = p_lg[v]; bp = v; }
            if (q_lg[v] > mq) { mq = q_lg[v]; bq = v; }
        }
        if (bp == bq) ++s.top1_ok;
        double zp = 0.0, zq = 0.0;
        for (int v = 0; v < V; ++v) { zp += std::exp(p_lg[v] - mp); zq += std::exp(q_lg[v] - mq); }
        double lzp = mp + std::log(zp), lzq = mq + std::log(zq);
        double kld = 0.0;
        for (int v = 0; v < V; ++v) {
            double lp = p_lg[v] - lzp;
            double lq = q_lg[v] - lzq;
            double pv = std::exp(lp);
            kld += pv * (lp - lq);
        }
        s.kld_sum += kld;
        s.nll_sum += -(q_lg[ids[t + 1]] - lzq);
    }
    return s;
}
// ---- Q1 end ----

// Teacher-forced KLD/PPL/Top-1 evaluation against a binary reference file (header forms: see the Q1 region above).
// kld_chunk = 0: one forward of all tokens (the parent). kld_chunk > 0: forward in chunks of that many tokens.
static int cmd_kld_eval(const std::string& model_path, const std::string& ref_path, const BackendOpts& bopts, bool force_cpu,
                        int32_t kld_chunk) {
    FILE* f = std::fopen(ref_path.c_str(), "rb");
    if (!f) { fprintf(stderr, "kld-eval: cannot open %s\n", ref_path.c_str()); return 1; }
    Q1Hdr h;
    if (q1_read_header(f, h) != 0) {
        fprintf(stderr, "kld-eval: invalid reference header\n");
        std::fclose(f);
        return 1;
    }
    const int32_t n_tok = h.n, V_ref = h.V;
    std::vector<int32_t> rows;                                   // scored positions
    if (h.row) rows = q1_kld_rows(n_tok, h.tail, h.stride);
    else for (int32_t t = 0; t < n_tok - 1; ++t) rows.push_back(t);
    std::vector<int32_t> ids(n_tok);
    std::vector<float> ref_lg(static_cast<size_t>(h.row ? rows.size() : static_cast<size_t>(n_tok)) * V_ref);
    if (std::fread(ids.data(), 4, n_tok, f) != static_cast<size_t>(n_tok) ||
        std::fread(ref_lg.data(), 4, ref_lg.size(), f) != ref_lg.size()) {
        fprintf(stderr, "kld-eval: truncated reference file\n");
        std::fclose(f);
        return 1;
    }
    std::fclose(f);

    InkModelFile mf;
    std::string err;
    if (!mf.open(model_path, err, false, bopts.dspark_path)) { fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    if (!ink_one_hub::apply(mf, bopts)) return 2;
    auto backend = make_default_backend(force_cpu, &bopts);
    if (!backend->init(mf, bopts, err) || !backend->alloc_slot(0, bopts.max_ctx, bopts.kv_dtype, err)) {
        fprintf(stderr, "init: %s\n", err.c_str());
        return 1;
    }
    const int V = mf.m.c.vocab_unpadded;
    if (V != V_ref) { fprintf(stderr, "vocab mismatch %d vs %d\n", V, V_ref); return 1; }

    // No flag and a full header = the parent: all n rows wanted, one forward. Else only the scored rows are wanted.
    const bool parent_form = !h.row && kld_chunk == 0;
    std::vector<uint8_t> want(static_cast<size_t>(n_tok), parent_form ? 1 : 0);
    if (!parent_form) for (int32_t t : rows) want[t] = 1;
    std::vector<float> got_lg(static_cast<size_t>(parent_form ? static_cast<size_t>(n_tok) : rows.size()) * V);
    if (!q1_forward(*backend, ids, want, kld_chunk, got_lg.data(), V, err)) {
        fprintf(stderr, "forward: %s\n", err.c_str());
        return 1;
    }

    const Q1Score sc = q1_kld_score(rows, ids, ref_lg.data(), got_lg.data(), V);
    const double kld_sum = sc.kld_sum, nll_sum = sc.nll_sum;
    const int top1_ok = sc.top1_ok;
    const int n_eval = static_cast<int>(rows.size());
    printf("[kld-eval] n=%d | Mean KLD=%.6f | Top-1=%.2f%% | PPL=%.3f\n",
           n_eval, kld_sum / n_eval, 100.0 * top1_ok / n_eval, std::exp(nll_sum / n_eval));
    return 0;
}

// Dump teacher-forced FP32 reference logits for --kld-eval parity checks across formats & backends.
// No --kld-tail and no --kld-stride: the full header (the parent). Either flag: the row header (tail unset = whole document, stride unset = 1).
static int cmd_dump_ref(const std::string& model_path, const std::string& out_path,
                        const std::string& prompt_ids_str, const BackendOpts& bopts, bool force_cpu,
                        int32_t kld_tail, int32_t kld_stride, int32_t kld_chunk) {
    InkModelFile mf;
    std::string err;
    if (!mf.open(model_path, err, false, bopts.dspark_path)) { fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    if (!ink_one_hub::apply(mf, bopts)) return 2;
    auto backend = make_default_backend(force_cpu, &bopts);
    if (!backend->init(mf, bopts, err) || !backend->alloc_slot(0, bopts.max_ctx, bopts.kv_dtype, err)) {
        fprintf(stderr, "init: %s\n", err.c_str());
        return 1;
    }
    std::vector<int32_t> ids;
    if (!prompt_ids_str.empty()) {
        if (!strata::one::proto::parse_id_list(prompt_ids_str, ids, err)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
    } else {
        ids = {1, 2, 3, 4, 5, 6, 7, 8};
    }
    Q1Hdr h;
    h.n = static_cast<int32_t>(ids.size());
    h.V = mf.m.c.vocab_unpadded;
    h.row = kld_tail > 0 || kld_stride > 0;
    std::vector<int32_t> rows;
    if (h.row) {
        if (h.n < 2) { fprintf(stderr, "dump-ref: row form needs 2 or more ids\n"); return 2; }
        h.tail = std::min<int32_t>(kld_tail > 0 ? kld_tail : h.n - 1, h.n - 1);
        h.stride = kld_stride > 0 ? kld_stride : 1;
        rows = q1_kld_rows(h.n, h.tail, h.stride);
    }
    const int32_t n_tok = h.n;
    const int32_t V = h.V;
    std::vector<uint8_t> want(static_cast<size_t>(n_tok), h.row ? 0 : 1);
    if (h.row) for (int32_t t : rows) want[t] = 1;
    std::vector<float> logits(static_cast<size_t>(h.row ? rows.size() : static_cast<size_t>(n_tok)) * V);
    if (!q1_forward(*backend, ids, want, kld_chunk, logits.data(), V, err)) {
        fprintf(stderr, "forward: %s\n", err.c_str());
        return 1;
    }
    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) { fprintf(stderr, "dump-ref: cannot write %s\n", out_path.c_str()); return 1; }
    q1_write_header(f, h);
    std::fwrite(ids.data(), 4, n_tok, f);
    std::fwrite(logits.data(), 4, logits.size(), f);
    std::fclose(f);
    printf("[dump-ref] wrote %s (n_tok=%d, V=%d, backend=%s)\n", out_path.c_str(), n_tok, V, backend->backend_name());
    return 0;
}

struct ServeConfig {
    std::string model_path;
    std::string vision_path;
    BackendOpts bopts;
    std::string draft_mode = "auto";  // auto | dspark | off
    bool force_cpu = false;
    bool anti_loop = true;
    int64_t slot_cache_bytes = 0;
    int park_min_tokens = 512;
    std::string conv_cache_dir;
    int64_t conv_cache_bytes = 0;
    std::string version = "0.1.66";
};

// The serve mode always runs the ONE main (src/one/one_main.cpp). The caller has done: options, ink_one_hub::apply, the backend OBJECT and mf.open.
// Order: 1. Seam::start (it REPLACES backend->init: NO init before it). 2. ink_one_hub::strict_after_load. 3. Seam::run_main.
// NO seam.bind here: the core calls it through the family port call serve_bind (RULING-ISEAM-HOLES.md 1.2, unit U2b). A fault = ONE [one-fault] line, exit 2.
// The old loop features that the core has no part for (--vision, the slot cache, the conversation cache, STRATA_ONE_PFX_DISK) are a fault: ONE [one-fault] line and exit 2, no silent change.
static int serve_one_loop(const ServeConfig& cfg, InkModelFile& mf, InkBackend& backend) {
    ink_one_seam::Start st;
    st.be = &backend;
    st.mf = &mf;
    st.opts = cfg.bopts;
    st.max_ctx = cfg.bopts.max_ctx;   // the value of the caller; Seam::start reads effective_max_ctx() AFTER init (a backend knows it only then) and uses it when it is above 0
    st.adl = ink_trace::adl();
    st.swap_drafter_on = ink_trace::swap();
    st.draft_on = cfg.draft_mode != "off";
    ink_one_params::Paths pp;
    if (!ink_one_params::resolve_paths(pp)) return 2;   // the alias rows say why (one [one-fault] line)
    if (pp.model == nullptr || *pp.model == '\0') return strata_one_fault(stderr, "INK_SEAM", "STRATA_ONE_MODEL must name the model facts file of the package (ink.model-facts.txt)");
    st.model_facts_base = pp.model;
    st.model_open = [&mf, &cfg](const std::string& path, std::string& err) { return mf.open(path, err, false, cfg.bopts.dspark_path); };
    st.model_close = [&mf]() { mf.close(); };
    st.model_probe = [&cfg](const std::string& path, InkModelFile& out, std::string& err) { return out.open(path, err, false, cfg.bopts.dspark_path); };   // HS-3: probe_file of the family reads the manifest of the next file in a local object
    {   // RULING-ILOOP-FINDINGS 3.2 item 2: binary L has no part for the vision shard, the slot cache and the conversation folder. A set flag or switch is ONE fault and exit 2 before seam.start (no silent other behavior).
        const char* bad = !cfg.vision_path.empty() ? "--vision" : cfg.slot_cache_bytes > 0 ? "--slot-cache-mib" : !cfg.conv_cache_dir.empty() ? "--conversation-cache-dir" :
                          cfg.conv_cache_bytes > 0 ? "--conversation-cache-gb" : !strata::one::conv_disk_dir().empty() ? "STRATA_ONE_PFX_DISK" : nullptr;
        if (bad != nullptr) return strata_one_fault(stderr, "INK_SEAM", (std::string(bad) + " is set, and binary L (INK_ONE_LOOP) has no part for it: use the old binary").c_str());
    }
    ink_one_seam::Seam seam;
    std::string why;
    if (seam.start(st, &why) != 0) return strata_one_fault(stderr, "INK_SEAM", why.c_str());
    ink_one_hub::strict_after_load();   // one/strictink: the same call, the same place after the load as the parent (rc 2 on a fault)
    return seam.run_main(std::vector<std::string>(1, cfg.model_path));
}

static int ink_cli(int argc, char** argv) {
#if defined(INKLING_ENABLE_CUDA) || defined(INKLING_ENABLE_EP_CUDA)
    {   // one/u9a2: STRATA_ONE_CUDA_LAZY unset, empty or 1 = LAZY on every GPU (the parent, ink5def); 0 = LAZY only under volta-forever; bad = exit 2
        const int lz = strata::core::apply_cuda_module_loading(strata_one_env("STRATA_ONE_CUDA_LAZY"), stderr);
        if (lz < 0) return 2;
        if (lz == 1) std::fprintf(stderr, "[inkling] volta-forever detected: setting CUDA_MODULE_LOADING=LAZY\n");
        if (lz == 2) std::fprintf(stderr, "[inkling] CUDA_MODULE_LOADING not set: setting LAZY\n");
    }
#endif
    ServeConfig cfg;
    cfg.version = INKLING_VERSION;
    bool mode_serve = false, mode_bench = false, mode_selfcheck = false, mode_info = false, mode_export = false;
    bool verify_hash = false;
    std::string info_file, export_file, export_dir, kld_ref, dump_ref, prompt_ids_str;
    int32_t kld_tail = 0, kld_stride = 0, kld_chunk = 0;   // Q1: 0 = flag not given
    int bench_prompt = 64, bench_gen = 32;
    float cli_temp = 0.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "missing value after %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--version") {
            printf("strata-inkling %s\n", INKLING_VERSION);
            return 0;
        } else if (a == "--info") {
            mode_info = true; info_file = next();
        } else if (a == "--export-tokenizer") {
            mode_export = true; export_file = next(); export_dir = next();
        } else if (a == "--serve") {
            mode_serve = true;
        } else if (a == "--bench") {
            mode_bench = true;
        } else if (a == "--selfcheck") {
            mode_selfcheck = true;
        } else if (a == "--verify-hash") {
            verify_hash = true;
        } else if (a == "--kld-eval") {
            kld_ref = next();
        } else if (a == "--dump-ref") {
            dump_ref = next();
        } else if (a == "--native" || a == "--model") {
            cfg.model_path = next();
        } else if (a == "--vision") {
            cfg.vision_path = next();
            cfg.bopts.vision_path = cfg.vision_path;
        } else if (a == "--max-context" || a == "--ctx") {
            cfg.bopts.max_ctx = std::atoi(next().c_str());
        } else if (a == "--parallel" || a == "--batch" || a == "--slots") {
            cfg.bopts.parallel = std::max(1, std::min(kMaxParallelSlots, std::atoi(next().c_str())));
        } else if (a == "--slot-cache-mib") {
            // one/conv (UB-T3, upstream 21699a4c0): host RAM for conversations parked before another request overwrites their slot (with --serve; 0 = off, the default)
            cfg.slot_cache_bytes = std::max<long long>(0, std::atoll(next().c_str())) * 1048576LL;
        } else if (a == "--conversation-cache-dir") {
            // one/conv (UB-T3, upstream efafdee95): folder of the conversation files; alias of STRATA_ONE_PFX_DISK (the flag wins). The cap is the adapter default when --conversation-cache-gb is not given.
            cfg.conv_cache_dir = next();
        } else if (a == "--conversation-cache-gb") {
            cfg.conv_cache_bytes = static_cast<long long>(std::max(0.0, std::atof(next().c_str())) * 1073741824.0);
        } else if (a == "--chunk") {
            cfg.bopts.chunk = std::max(1, std::atoi(next().c_str()));
        } else if (a == "--kv-dtype" || a == "--kv") {
            std::string kv = next();
            if (kv == "fp8" || kv == "fp8_e4m3") { cfg.bopts.kv_dtype = KvDtype::FP8_E4M3; cfg.bopts.kv_dtype_auto = false; }
            else if (kv == "fp16" || kv == "f16") { cfg.bopts.kv_dtype = KvDtype::FP16; cfg.bopts.kv_dtype_auto = false; }
            else if (kv == "k8v8" || kv == "i8" || kv == "q8") { cfg.bopts.kv_dtype = KvDtype::K8V8; cfg.bopts.kv_dtype_auto = false; }
            else if (kv == "k8v4") { cfg.bopts.kv_dtype = KvDtype::K8V4; cfg.bopts.kv_dtype_auto = false; }
            else { cfg.bopts.kv_dtype_auto = true; }
        } else if (a == "--kv-offload") {
            cfg.bopts.kv_offload = next();
        } else if (a == "--draft") {
            cfg.draft_mode = next();
            cfg.bopts.enable_dspark = (cfg.draft_mode != "off");
        } else if (a == "--dspark") {
            cfg.bopts.dspark_path = next();
        } else if (a == "--vram-experts-gb") {
            cfg.bopts.vram_experts_gb = std::atof(next().c_str());
        } else if (a == "--ram-experts-gb") {
            cfg.bopts.ram_experts_gb = std::atof(next().c_str());
        } else if (a == "--ssd-experts") {
            cfg.bopts.ssd_experts = true;
        } else if (a == "--vram-reserve-mib") {
            cfg.bopts.vram_reserve_mib = std::atoi(next().c_str());
        } else if (a == "--cpu-threads") {
            cfg.bopts.cpu_threads = std::atoi(next().c_str());
        } else if (a == "--gpu") {
            cfg.bopts.gpu_index = std::atoi(next().c_str());
        } else if (a == "--gpus" || a == "--devices") {
            std::string spec = next();
            if (spec.find(',') != std::string::npos || a == "--devices") {
                cfg.bopts.gpu_ids.clear();
                for (size_t pos = 0; pos < spec.size();) {
                    size_t q = spec.find(',', pos);
                    if (q == std::string::npos) q = spec.size();
                    if (q > pos) {
                        int id = std::atoi(spec.substr(pos, q - pos).c_str());
                        if (id >= 0 && std::find(cfg.bopts.gpu_ids.begin(), cfg.bopts.gpu_ids.end(), id) == cfg.bopts.gpu_ids.end()) {
                            cfg.bopts.gpu_ids.push_back(id);
                        }
                    }
                    pos = q + 1;
                }
                if (!cfg.bopts.gpu_ids.empty()) {
                    cfg.bopts.gpu_index = cfg.bopts.gpu_ids[0];
                    cfg.bopts.gpus = static_cast<int>(cfg.bopts.gpu_ids.size());
                } else {
                    cfg.bopts.gpus = 1;
                }
            } else {
                cfg.bopts.gpu_ids.clear();
                cfg.bopts.gpus = std::max(1, std::atoi(spec.c_str()));
            }
        } else if (a == "--ep-split") {
            cfg.bopts.ep_split = std::atof(next().c_str());
        } else if (a == "--layer-split") {
            cfg.bopts.layer_split = next();
        } else if (a == "--threads") {
            cfg.bopts.threads = std::atoi(next().c_str());
        } else if (a == "--cpu") {
            cfg.force_cpu = true;
        } else if (a == "--prompt-len") {
            bench_prompt = std::atoi(next().c_str());
        } else if (a == "--gen") {
            bench_gen = std::atoi(next().c_str());
        } else if (a == "--prompt-ids") {
            prompt_ids_str = next();
            if (!prompt_ids_str.empty() && prompt_ids_str[0] == '@') {   // Q1: --prompt-ids @FILE reads the id list from a file
                const std::string path = prompt_ids_str.substr(1);
                if (!q1_read_ids_file(path, prompt_ids_str)) { fprintf(stderr, "--prompt-ids: cannot read %s\n", path.c_str()); return 2; }
                if (prompt_ids_str.empty()) { fprintf(stderr, "--prompt-ids: %s holds no ids\n", path.c_str()); return 2; }   // empty file: no silent default
            }
        } else if (a == "--kld-tail" || a == "--kld-stride" || a == "--kld-chunk") {   // Q1: positive integers; a bad value exits 2
            int32_t& dst = a == "--kld-tail" ? kld_tail : (a == "--kld-stride" ? kld_stride : kld_chunk);
            const std::string v = next();
            if (!q1_parse_pos_int(v.c_str(), dst)) { fprintf(stderr, "%s: need a positive integer, got '%s'\n", a.c_str(), v.c_str()); return 2; }
        } else if (a == "--temp") {
            cli_temp = static_cast<float>(std::atof(next().c_str()));
        } else if (a == "--no-anti-loop") {
            cfg.anti_loop = false;
        } else if (a == "--help" || a == "-h") {
            printf("strata-inkling %s - Unified Inkling-2-Mini (.strata v1.1 / HF safetensors / .gguf) Shape Engine\n"
                   "  --version\n"
                   "  --info PATH [--vision VISION] [--dspark PATH]\n"
                   "  --export-tokenizer PATH OUT_DIR\n"
                   "  --selfcheck [--native PATH] [--verify-hash] [--cpu] [--gpus 1|2] [--kv fp16|fp8|k8v8|k8v4]\n"
                   "  --bench --native PATH [--parallel 1..64] [--gpus 1..4] [--layer-split auto|K1,K2,...] [--ep-split F] [--vram-experts-gb F] [--ram-experts-gb F] [--ssd-experts] [--vram-reserve-mib N] [--cpu-threads N] [--kv auto|fp16|fp8|k8v8|k8v4] [--kv-offload auto|on|off] [--prompt-len N] [--gen N]\n"
                   "  --kld-eval REF.bin --native PATH [--kld-chunk N]\n"
                   "  --dump-ref OUT.bin --native PATH [--prompt-ids IDS|@FILE] [--kld-tail N] [--kld-stride N] [--kld-chunk N]\n"
                   "  --serve --native PATH [--vision VISION] [--dspark PATH] [--max-context N] [--parallel 1..64] [--gpus 1..4] [--layer-split auto|K1,K2,...] [--kv auto|fp16|fp8|k8v8|k8v4] [--kv-offload auto|on|off] [--draft auto|dspark|off]\n",
                   INKLING_VERSION);
            return 0;
        } else {
            fprintf(stderr, "unknown option: %s\n", a.c_str());
            return 2;
        }
    }

    // one/x5-u8d2: apply() follows on the paths that reach mf.open(); the 4 early modes (selfcheck, bench, kld-eval, dump-ref) call the hub too (95731c6); only --info and --export do not
    const bool hub_follows = !mode_info && !mode_export;
    if (!ink_one_params::pre_open(cfg.model_path, hub_follows)) return 2;   // one/core5: early header peek before IK2_EP_SPLIT/IK2_GPUS
    // Read optional IK2_EP_SPLIT and IK2_GPUS env overrides (#6506)
    if (const char* ep_env = strata_one_params_active() ? strata_one_params_get("IK2_EP_SPLIT") : std::getenv("IK2_EP_SPLIT"); ep_env && *ep_env) {   // one/core5
        double v = std::atof(ep_env);
        if (v > 0.0 && v < 1.0) cfg.bopts.ep_split = v;
    }
    if (cfg.bopts.gpus == 1 && cfg.bopts.gpu_ids.empty()) {
        if (const char* g_env = strata_one_params_active() ? strata_one_params_get("IK2_GPUS") : std::getenv("IK2_GPUS"); g_env && *g_env) {   // one/core5
            std::string spec(g_env);
            if (spec.find(',') != std::string::npos) {
                for (size_t pos = 0; pos < spec.size();) {
                    size_t q = spec.find(',', pos);
                    if (q == std::string::npos) q = spec.size();
                    if (q > pos) {
                        int id = std::atoi(spec.substr(pos, q - pos).c_str());
                        if (id >= 0 && std::find(cfg.bopts.gpu_ids.begin(), cfg.bopts.gpu_ids.end(), id) == cfg.bopts.gpu_ids.end()) {
                            cfg.bopts.gpu_ids.push_back(id);
                        }
                    }
                    pos = q + 1;
                }
                if (!cfg.bopts.gpu_ids.empty()) {
                    cfg.bopts.gpu_index = cfg.bopts.gpu_ids[0];
                    cfg.bopts.gpus = static_cast<int>(cfg.bopts.gpu_ids.size());
                }
            } else {
                cfg.bopts.gpus = std::max(1, std::atoi(g_env));
            }
        }
    }

    // Auto-select FP8_E4M3 KV when parallel >= 16 unless user explicitly forced a format
    if (cfg.bopts.kv_dtype_auto && cfg.bopts.parallel >= 16) {
        cfg.bopts.kv_dtype = KvDtype::FP8_E4M3;
    }

    if ((kld_tail || kld_stride || kld_chunk) && kld_ref.empty() && dump_ref.empty()) {   // Q1: the 3 flags act on --kld-eval and --dump-ref only
        fprintf(stderr, "--kld-tail, --kld-stride and --kld-chunk need --dump-ref or --kld-eval\n");
        return 2;
    }
    if ((kld_tail || kld_stride) && (dump_ref.empty() || !kld_ref.empty())) {   // Q1: tail and stride act on --dump-ref only; --kld-eval reads them from the reference header (also refused when both modes are given)
        fprintf(stderr, "--kld-tail and --kld-stride need --dump-ref without --kld-eval (--kld-eval reads them from the reference header)\n");
        return 2;
    }
    if (mode_info) return cmd_info(info_file, cfg.vision_path, cfg.bopts.dspark_path);
    if (mode_export) return cmd_export_tokenizer(export_file, export_dir);
    if (mode_selfcheck) return cmd_selfcheck(cfg.model_path, cfg.force_cpu, verify_hash, cfg.bopts);
    if (!kld_ref.empty()) return cmd_kld_eval(cfg.model_path, kld_ref, cfg.bopts, cfg.force_cpu, kld_chunk);
    if (!dump_ref.empty()) return cmd_dump_ref(cfg.model_path, dump_ref, prompt_ids_str, cfg.bopts, cfg.force_cpu, kld_tail, kld_stride, kld_chunk);
    if (mode_bench) return cmd_bench(cfg.model_path, cfg.bopts, bench_prompt, bench_gen, cfg.force_cpu, cfg.bopts.enable_dspark);

    if (cfg.model_path.empty()) {
        fprintf(stderr, "error: --native <model.strata|hf_dir|model.gguf> is required\n");
        return 2;
    }

    InkModelFile mf;
    std::string err;
    if (!mf.open(cfg.model_path, err, false, cfg.bopts.dspark_path)) {
        fprintf(mode_serve ? stdout : stderr, "%sopen: %s\n", mode_serve ? "ERR " : "", err.c_str());
        if (mode_serve) fflush(stdout);
        return 1;
    }

    if (!ink_one_hub::apply(mf, cfg.bopts)) return 2;   // one/hub: core1, core3, then each package; off = true at once
    auto backend = make_default_backend(cfg.force_cpu, &cfg.bopts);
    if (mode_serve) return serve_one_loop(cfg, mf, *backend);   // Seam::start in place of backend->init, strict_after_load, the one main
    if (!backend->init(mf, cfg.bopts, err)) {
        fprintf(stderr, "init: %s\n", err.c_str());
        return 1;
    }
    ink_one_hub::strict_after_load();   // one/strictink: STRATA_ONE_STRICT=1 runs the strict rule after the load (rc 2 on a fault); unset = no change

    // Direct CLI generation mode
    if (!backend->alloc_slot(0, cfg.bopts.max_ctx, cfg.bopts.kv_dtype, err)) {
        fprintf(stderr, "alloc_slot: %s\n", err.c_str());
        return 1;
    }
    std::vector<int32_t> ids;
    if (!prompt_ids_str.empty()) {
        if (!strata::one::proto::parse_id_list(prompt_ids_str, ids, err)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
    } else {
        ids = {200002, 200004, 100, 200010, 200000, 200004, 101, 200010, 200001, 200004};
    }
    const int V = mf.m.c.vocab_unpadded;
    std::vector<float> logits(V);
    StepBatch batch;
    batch.capture_taps = cfg.bopts.enable_dspark;
    for (size_t i = 0; i < ids.size(); ++i) batch.push(0, static_cast<int>(i), ids[i], i + 1 == ids.size());
    if (!backend->forward_batch(batch, logits.data(), nullptr, err)) {
        fprintf(stderr, "prefill: %s\n", err.c_str());
        return 1;
    }
    strata::one::sample::SampleOpts so;
    so.temperature = cli_temp;
    std::mt19937_64 rng(42);
    std::vector<int32_t> hist = ids;
    int pos = static_cast<int>(ids.size());
    for (int g = 0; g < bench_gen; ++g) {
        int32_t tok = strata::one::sample::sample_logits(logits.data(), V, so, hist, rng);
        printf("%d%s", tok, (g + 1 == bench_gen) ? "\n" : ",");
        fflush(stdout);
        hist.push_back(tok);
        if (tok == mf.m.c.eos_token_id || tok == mf.m.c.eot_token_id) break;
        batch.clear();
        batch.push(0, pos++, tok, true);
        if (!backend->forward_batch(batch, logits.data(), nullptr, err)) {
            fprintf(stderr, "decode: %s\n", err.c_str());
            return 1;
        }
    }
    return 0;
}

namespace {
int ink_run_mode(strata_family*, [[maybe_unused]] const char* mode, int argc, char** argv, int* out_rc) {
    *out_rc = ink_cli(argc, argv);
    return 1;
}
struct InkModesReg {
    strata_family f{};
    InkModesReg() {
        f.run_mode = &ink_run_mode;
        ink_one_seam::Seam::modes_slot() = &f;
    }
} g_ink_modes_reg;
}  // namespace
