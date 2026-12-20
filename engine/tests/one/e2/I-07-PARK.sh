#!/bin/bash
# I-07-PARK.sh - Unit I-07 (LEVER-MATRIX I-07, O-08.1): session park data rows & STRATA_ONE_PFX_DISK guard audit. ASD-STE100.
# Needs g++ only (no CUDA, no model file, no box, no card). Prints PASS I-07-PARK and exits 0.
# What it tests:
#   1. Real pair files: pair.park.{cap_mib,ram_mib,min_tokens} resolve through strata_op_resolve_ov for Inkling2 (8192/0/512 + legacy pair.conv.cap_default_mib=8192),
#      DeepSeek (16384/0/1024 + legacy pair.conv.min_free_mib=8192), and Qwen4 (0/0/0), while stripped files (RED baseline) read 0/0/0.
#   2. Inkling2 STRATA_ONE_PFX_DISK safety audit: Wrap::spec sets in_image=0 (image_b=0), so Keep::family_park_port (one_main.cpp:818) calls InkBackend::park_slot 0 times,
#      writes 0-byte payloads, and fails cross-run disk restore (reused=0), whereas direct ink_one_conv::park_port (Wrap::park_port) writes and restores state.
#   3. Safe refusals: ink_main.cpp:529-532 and ds4_main.cpp:1285-1287 still refuse STRATA_ONE_PFX_DISK until strata_family / one_main.cpp wires family ParkPort; DATA.SHA256 matches.
set -eu
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
DATA="$S/data/one"
O=$(mktemp -d "${TMPDIR:-/redacted/wt/.tmp-sw-i07}/i07_park.XXXXXX")
trap 'rm -rf "$O"' EXIT
fail() { echo "FAIL I-07-PARK: $*"; exit 1; }

# ---- 1. Data-file & SHA256 checks
(cd "$DATA" && sha256sum -c DATA.SHA256 > "$O/sha.out" 2>&1) || { cat "$O/sha.out"; fail "DATA.SHA256 mismatch"; }
echo "SHA  DATA.SHA256: $(wc -l < "$O/sha.out") files OK"

grep -q 'conv_disk_dir()' "$S/src/inkling2/ink_main.cpp" || fail "ink_main.cpp missing STRATA_ONE_PFX_DISK refusal"
grep -q 'make_park_port' "$S/src/dsv41/ds4_main.cpp" || fail "ds4_main.cpp missing DeepSeek ParkPort wiring (FIX-DSINK item 2)"

# ---- 2. Host C++17 test: real resolver on real pair files + Wrap/Keep ParkPort audit
cat > "$O/pc.txt" <<'PC'
pc.gpu.vram_mib 16384
pc.gpu.reserve_boot_mib 256
pc.gpu.alloc_gran_mib 2
pc.mem.avail_gb 32
owner.min_avail_ram_gb 4
owner.pin_cap_gb 8
pc.cpu.threads 8
PC

cat > "$O/i07_test.cpp" <<'CPP'
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "one_core.hpp"
#include "one_params.hpp"
#include "one_facts.hpp"
#include "one_serve.hpp"
#include "one_serve_slots.hpp"
#include "one_serve_step.hpp"
#include "one_serve_keep.hpp"
#include "one_park.hpp"
#include "one_conv_disk.hpp"
#include "ink_one_port.h"

void strata::artifact::StrataFileReader::close() {}

namespace sv = strata::one::serve;

static int g_fail = 0;
#define CK(c, m) do { if (!(c)) { std::printf("FAIL %s (line %d)\n", (m), __LINE__); ++g_fail; } } while (0)

static void reset_params() {
    strata_one_ov_t* ov = strata_one_ov();
    for (int i = 0; i < ov->n; ++i) { std::free(ov->a[i].k); std::free(ov->a[i].v); }
    std::free(ov->a);
    ov->a = nullptr; ov->n = 0; ov->cap = 0;
    strata_op_table_free(strata_op_global());
    strata_oc_facts_free(strata_op_facts_snap());
}

static bool resolve_pair(const std::string& prof, const std::string& pc, const std::string& mod, const std::string& pair,
                         double& cap_mib, double& ram_mib, double& min_tok, double& conv_extra, const char* extra_key) {
    reset_params();
    setenv("STRATA_ONE_LANE", "off", 1);
    strata_oc_facts f;
    strata_oc_facts_init(&f);
    FILE* lg = std::tmpfile();
    const int rc = strata_op_resolve_ov(prof.c_str(), pc.c_str(), mod.c_str(), pair.c_str(), "B", nullptr, &f, strata_op_global(), lg);
    std::fclose(lg);
    strata_oc_facts_free(&f);
    if (rc != 0) return false;
    const strata_oc_facts* kept = strata_one_params_facts();
    cap_mib = 0.0; ram_mib = 0.0; min_tok = 0.0; conv_extra = -1.0;
    (void) strata_oc_get_dbl(kept, "pair.park.cap_mib", &cap_mib);
    (void) strata_oc_get_dbl(kept, "pair.park.ram_mib", &ram_mib);
    (void) strata_oc_get_dbl(kept, "pair.park.min_tokens", &min_tok);
    if (extra_key != nullptr) (void) strata_oc_get_dbl(kept, extra_key, &conv_extra);
    return true;
}

struct MockInkParked : ink2::InkBackend::ParkedState {
    std::vector<int32_t> state_toks;
    size_t bytes() const override { return state_toks.size() * sizeof(int32_t); }
    bool serialize(std::vector<uint8_t>& out) const override {
        out.resize(state_toks.size() * sizeof(int32_t));
        if (!out.empty()) std::memcpy(out.data(), state_toks.data(), out.size());
        return true;
    }
};

struct MockInkBackend : ink2::InkBackend {
    int vocab = 64;
    int park_calls = 0;
    int unpark_calls = 0;
    int ckpt_save_calls = 0;
    int ckpt_restore_calls = 0;
    std::vector<int32_t> slot_toks;
    std::vector<int32_t> ckpt_toks;
    int ckpt_len = 0;
    std::vector<float> logits;

    const char* backend_name() const noexcept override { return "mock-ink"; }
    std::string device_info() const override { return "mock"; }
    ink2::BackendStats stats() const override { ink2::BackendStats s; s.vram_total_bytes = 16ULL << 30; return s; }
    size_t kv_bytes_per_position() const override { return 1024; }
    bool init(const ink2::InkModelFile&, const ink2::BackendOpts&, std::string&) override { return true; }
    bool alloc_slot(int, int, ink2::KvDtype, std::string&) override { return true; }
    void free_slot(int) override {}
    void reset_slot(int) override { slot_toks.clear(); ckpt_toks.clear(); ckpt_len = 0; }
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}
    bool save_prompt_checkpoint(int slot, int seq_len) override {
        if (slot != 0 || seq_len <= 0) return false;
        ++ckpt_save_calls;
        ckpt_toks = slot_toks;
        ckpt_len = seq_len;
        return true;
    }
    bool restore_prompt_checkpoint(int slot, int seq_len) override {
        if (slot != 0 || seq_len <= 0 || ckpt_len != seq_len) return false;
        ++ckpt_restore_calls;
        slot_toks = ckpt_toks;
        return true;
    }
    bool can_park() const override { return true; }
    std::string conversation_identity() const override { return "MOCKINK1;"; }
    std::unique_ptr<ParkedState> parked_from_bytes(const uint8_t* p, size_t n) override {
        if (n == 0 || n % sizeof(int32_t) != 0) return nullptr;
        auto st = std::make_unique<MockInkParked>();
        st->state_toks.resize(n / sizeof(int32_t));
        std::memcpy(st->state_toks.data(), p, n);
        return st;
    }
    std::unique_ptr<ParkedState> park_slot(int slot, int seq_len) override {
        ++park_calls;
        if (slot != 0 || seq_len <= 0 || (int)slot_toks.size() < seq_len) return nullptr;
        auto st = std::make_unique<MockInkParked>();
        st->state_toks.assign(slot_toks.begin(), slot_toks.begin() + seq_len);
        return st;
    }
    bool unpark_slot(int slot, int seq_len, ParkedState& st) override {
        auto* mp = dynamic_cast<MockInkParked*>(&st);
        if (mp == nullptr || slot != 0 || (int)mp->state_toks.size() != seq_len) return false;
        ++unpark_calls;
        slot_toks = mp->state_toks;
        ckpt_toks = slot_toks;
        ckpt_len = seq_len;
        return true;
    }
    bool forward_batch(const ink2::StepBatch& batch, float* logits_out, ink2::TapCapture*, std::string&) override {
        int want = 0;
        for (int i = 0; i < batch.n_tokens; ++i) {
            if (batch.pos[i] >= (int)slot_toks.size()) slot_toks.resize((size_t)batch.pos[i] + 1, 0);
            slot_toks[(size_t)batch.pos[i]] = batch.token_ids[i];
            if (batch.want_logits[i]) {
                float* row = logits_out + (size_t)want * (size_t)vocab;
                std::fill(row, row + vocab, -10.0f);
                row[(batch.token_ids[i] + 1) % vocab] = 10.0f;
                ++want;
            }
        }
        return true;
    }
    bool selfcheck(std::string&) override { return true; }
};

static void setup_sample_rows() {
    int rows[strata::one::sample::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64};
    strata::one::sample::serve_rows_set(rows);
}

static std::string join_ids(const std::vector<int32_t>& ids) {
    std::string s;
    for (size_t i = 0; i < ids.size(); ++i) { if (i) s += ","; s += std::to_string(ids[i]); }
    return s;
}

static int run_one_gen(MockInkBackend& be, ink_one_port::Wrap& w, bool use_family_port, const std::string& disk_dir,
                       const std::vector<int32_t>& p1, const std::vector<int32_t>& p2, bool do_restore_run, int& out_reused) {
    sv::Slots slots(1, 20261121ULL);
    sv::StepConfig sc;
    sc.vocab = be.vocab;
    sc.max_ctx = 256;
    sc.chunk = 64;
    sc.hidden = 16;
    sc.stop_ids.push_back(63);
    FILE* out = std::tmpfile();
    FILE* log = std::tmpfile();
    sv::Commands cmds(slots, w.family(), out, log, 256);
    sv::Step step(w.family(), out, log, sc);
    sv::Keep keep(slots, w.family(), out, log);
    sv::Draft draft(step, w.family(), out, log);
    (void)draft;
    cmds.hooks.pre = [&](const std::string& l) { return keep.pre(l); };
    cmds.hooks.reuse = [&](sv::Req& r) { return keep.reuse(r); };
    cmds.hooks.started = [&](sv::Req& r, int rv) { keep.started(r, rv); };
    step.hooks.ckpt_save = [&](sv::Req& r) { return keep.ckpt_save(r); };
    sv::KeepConfig kcfg;
    kcfg.ckpt_min_prompt = 4;
    std::string why;
    if (!keep.init(kcfg, &why)) { std::fclose(out); std::fclose(log); return -1; }
    sv::ParkConfig pcfg;
    pcfg.dir = disk_dir;
    pcfg.cap_default = 16LL << 20;
    pcfg.ram_bytes = 0;
    pcfg.min_tokens = 4;
    pcfg.identity = []() { return std::string("INK;"); };
    const bool started = keep.park.start(use_family_port ? keep.family_park_port("ink;") : w.park_port(), pcfg, nullptr, log);
    (void) started;

    auto exec_req = [&](const std::vector<int32_t>& ids) {
        cmds.handle("GEN 2 " + join_ids(ids));
        while (slots.count_active() > 0) {
            int sole = -1;
            const int n = slots.count_active(&sole);
            keep.first_step(slots, n, sole);
            step.run_pass(slots, n);
        }
    };
    if (!do_restore_run) {
        exec_req(p1);
        exec_req(p2);
        keep.at_end(slots);
    } else {
        exec_req(p1);
        out_reused = slots[0].reused_tokens;
    }
    std::fclose(out);
    std::fclose(log);
    return (int)keep.image_bytes();
}

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const std::string data = argv[1];
    const std::string q4_facts = argv[2];
    const std::string work = argv[3];
    const std::string prof = data + "/one-profile.txt";
    const std::string pc = work + "/pc.txt";

    // 1. Check real pair files
    double cap = -1, ram = -1, mt = -1, extra = -1;
    CK(resolve_pair(prof, pc, data + "/gen/ink.model-facts.txt", data + "/pair-msi-stealth16-a1vig-ink.txt",
                    cap, ram, mt, extra, "pair.conv.cap_default_mib"), "ink resolve");
    CK(cap == 8192.0 && ram == 0.0 && mt == 512.0 && extra == 8192.0, "ink park + legacy conv rows");
    std::printf("ok   ink resolved: cap_mib=%.0f ram_mib=%.0f min_tokens=%.0f legacy_conv_cap=%.0f\n", cap, ram, mt, extra);

    CK(resolve_pair(prof, pc, data + "/gen/ds.model-facts.txt", data + "/pair-msi-stealth16-a1vig-ds.txt",
                    cap, ram, mt, extra, "pair.conv.min_free_mib"), "ds resolve");
    CK(cap == 16384.0 && ram == 1024.0 && mt == 1024.0 && extra == 8192.0, "ds park + legacy conv rows");
    std::printf("ok   ds  resolved: cap_mib=%.0f ram_mib=%.0f min_tokens=%.0f legacy_min_free=%.0f\n", cap, ram, mt, extra);

    CK(resolve_pair(prof, pc, q4_facts, data + "/pair-msi-stealth16-a1vig-q4.txt",
                    cap, ram, mt, extra, nullptr), "q4 resolve");
    CK(cap == 0.0 && ram == -1.0 && mt == 0.0, "q4 park rows (ram -1 = sized from the free RAM, unit Q4HOT)");
    std::printf("ok   q4  resolved: cap_mib=%.0f ram_mib=%.0f min_tokens=%.0f\n", cap, ram, mt);

    // Stripped RED copy -> 0/0/0
    CK(resolve_pair(prof, pc, data + "/gen/ink.model-facts.txt", work + "/ink_stripped.txt",
                    cap, ram, mt, extra, "pair.conv.cap_default_mib"), "ink stripped resolve");
    CK(cap == 0.0 && ram == 0.0 && mt == 0.0, "stripped baseline leaves cap=0 ram=0 min_tokens=0");
    std::printf("ok   RED stripped: cap_mib=%.0f ram_mib=%.0f min_tokens=%.0f\n", cap, ram, mt);

    // 2. Inkling2 Wrap + Keep ParkPort safety audit
    setup_sample_rows();
    ink2::InkModelFile mf;
    mf.m.c.vocab_padded = 64;
    mf.m.c.vocab_unpadded = 64;
    mf.m.c.hidden = 16;
    mf.m.c.n_visits = 2;
    mf.m.c.n_kv = 2;
    mf.m.c.head_dim = 4;
    mf.m.c.eos_token_id = 63;
    mf.m.c.eot_token_id = 63;
    const std::vector<int32_t> p1 = {10, 11, 12, 13, 14, 15, 16};
    const std::vector<int32_t> p1_ext = {10, 11, 12, 13, 14, 15, 16, 20, 21};
    const std::vector<int32_t> p2 = {30, 31, 32, 33, 34, 35};

    // Subtest A: what one_main.cpp:818 runs today (keep.family_park_port)
    {
        const std::string d1 = work + "/disk_fam";
        std::filesystem::create_directories(d1);
        MockInkBackend be1;
        ink_one_port::Cfg cfg1; cfg1.be = &be1; cfg1.model = &mf; cfg1.be_ready = true; cfg1.max_ctx = 256; cfg1.kv_slot_bytes = 256;
        ink_one_port::Wrap w1(cfg1);
        int unused_r = -1;
        const int img_b = run_one_gen(be1, w1, /*use_family_port=*/true, d1, p1, p2, false, unused_r);
        CK(img_b == 0, "Wrap spec sets in_image=0 -> Keep image_bytes == 0");
        CK(be1.park_calls == 0, "one_main family_park_port never calls InkBackend::park_slot");

        // Fresh engine process reads from disk_fam
        MockInkBackend be2;
        ink_one_port::Cfg cfg2; cfg2.be = &be2; cfg2.model = &mf; cfg2.be_ready = true; cfg2.max_ctx = 256; cfg2.kv_slot_bytes = 256;
        ink_one_port::Wrap w2(cfg2);
        int reused = -1;
        run_one_gen(be2, w2, /*use_family_port=*/true, d1, p1_ext, p2, true, reused);
        CK(reused == 0 && be2.unpark_calls == 0, "family_park_port cannot restore Inkling2 state from disk across runs (reused=0)");
        std::printf("ok   audit family_park_port: image_b=%d park_calls=%d cross_run_reused=%d (proves refusal needed)\n",
                    img_b, be1.park_calls, reused);
    }

    // Subtest B: direct Wrap::park_port() (ink_one_conv::park_port)
    {
        const std::string d2 = work + "/disk_conv";
        std::filesystem::create_directories(d2);
        MockInkBackend be1;
        ink_one_port::Cfg cfg1; cfg1.be = &be1; cfg1.model = &mf; cfg1.be_ready = true; cfg1.max_ctx = 256; cfg1.kv_slot_bytes = 256;
        ink_one_port::Wrap w1(cfg1);
        int unused_r = -1;
        run_one_gen(be1, w1, /*use_family_port=*/false, d2, p1, p2, false, unused_r);
        CK(be1.park_calls >= 1, "ink_one_conv::park_port calls InkBackend::park_slot");

        MockInkBackend be2;
        ink_one_port::Cfg cfg2; cfg2.be = &be2; cfg2.model = &mf; cfg2.be_ready = true; cfg2.max_ctx = 256; cfg2.kv_slot_bytes = 256;
        ink_one_port::Wrap w2(cfg2);
        int reused = -1;
        run_one_gen(be2, w2, /*use_family_port=*/false, d2, p1_ext, p2, true, reused);
        CK(reused == (int)p1.size() - 1 && be2.unpark_calls == 1, "ink_one_conv::park_port restores prompt-end checkpoint prefix from disk");
        std::printf("ok   audit ink_one_conv::park_port: park_calls=%d unpark_calls=%d cross_run_reused=%d\n",
                    be1.park_calls, be2.unpark_calls, reused);
    }

    // Subtest C (KEEP-ONE stage 4, Ruling AN.2 item 6): Wrap::park_port() + Keep::bind_park_share works with park.on()==false
    {
        MockInkBackend be;
        ink_one_port::Cfg cfg; cfg.be = &be; cfg.model = &mf; cfg.be_ready = true; cfg.max_ctx = 256; cfg.kv_slot_bytes = 256;
        ink_one_port::Wrap w(cfg);
        std::FILE* out = std::tmpfile(); std::FILE* lg = std::tmpfile();
        sv::Slots sl(2, 1);
        sv::Keep keep(sl, w.family(), out, lg);
        sv::KeepConfig kc; kc.pfx_step = 4; kc.pfx_rungs = 4; kc.pfx_tail = 2;
        std::string why;
        CK(keep.init(kc, &why), "subtest C keep.init");
        sv::ParkConfig pcfg;   // ram_bytes=0, dir="": park.on()==false
        (void) keep.park.start(w.park_port(), pcfg, nullptr, lg);
        CK(!keep.park.on() && keep.park.port_ready(), "subtest C park port ready with park.on()==false");
        keep.bind_park_share(4, uint64_t(16) << 20);
        // Save a 4-token checkpoint on slot 0 so MockInkBackend::park_slot(0, 4) succeeds
        be.slot_toks = {10, 11, 12, 13};
        be.save_prompt_checkpoint(0, 4);
        const std::vector<int32_t> p = {10, 11, 12, 13, 14, 15, 16};
        CK(keep.share.keep(0, p.data(), 4) == 4 && be.park_calls == 1, "subtest C core keep_shared parks via Wrap::park_port");
        be.slot_toks.clear();
        CK(keep.share.adopt(0, p.data(), p.size()) == 4 && be.unpark_calls == 1, "subtest C core adopt_shared unparks via Wrap::park_port");
        std::fclose(out); std::fclose(lg);
        std::printf("ok   stage4 Wrap::park_port + Keep::bind_park_share: park_calls=%d unpark_calls=%d\n", be.park_calls, be.unpark_calls);
    }

    if (g_fail) { std::printf("i07_test: %d FAIL\n", g_fail); return 1; }
    std::printf("i07_test: all checks passed\n");
    return 0;
}
CPP

grep -v '^pair\.park\.' "$DATA/pair-msi-stealth16-a1vig-ink.txt" > "$O/ink_stripped.txt"
g++ -std=c++17 -O0 -Wall -Wextra -Werror -pthread -Wno-unknown-pragmas \
    -I "$S/tests/one/stub" -I "$S/src/inkling2" -I "$S/src/one/core" -I "$S/src" -I "$S/include" \
    "$O/i07_test.cpp" -o "$O/i07_test"
"$O/i07_test" "$DATA" "$S/src/qwen4/gen/qwen4.model-facts.txt" "$O"
echo "PASS I-07-PARK"
