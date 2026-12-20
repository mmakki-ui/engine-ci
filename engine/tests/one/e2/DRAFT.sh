#!/bin/bash
# DRAFT.sh - E2 unit FIX-13: host test of one_serve_draft.hpp + one_chain.hpp multi-slot MTP drafting (n = 2 and n = 4).
# Needs g++ only (no CUDA, no card). Reads real engine/data/one/pair-msi-stealth16-a1vig-q4.txt and one-alias.txt.
# C04: the shipped zero forest runs plain for parallel requests. Also test a forced forest with both port forms.
set -e
unset STRATA_ONE_DRAFT_NODES  # Resolve both ports from this fixture's profile.
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
O=$(mktemp -d "${TMPDIR:-/tmp}/e2_draft.XXXXXX")
trap 'rm -rf "$O"' EXIT
F="-std=c++17 -O1 -Wall -Wextra -Werror -pthread"
INC="-I$S/src/one -I$S/src -I$S/include"
PAIR="$S/data/one/pair-msi-stealth16-a1vig-q4.txt"
ALIAS="$S/data/one/one-alias.txt"
[ -f "$PAIR" ] || { echo "FAIL DRAFT: $PAIR does not exist"; exit 1; }
[ -f "$ALIAS" ] || { echo "FAIL DRAFT: $ALIAS does not exist"; exit 1; }

# Write a minimal profile with cost and depth rows for 2-slot and 4-slot checks.
cat > "$O/profile.txt" <<'EOF'
FORM|one-profile-1
FAMILY|flat-moe|m.n_routed_experts>0
SET|STRATA_ONE_DRAFT_NODES|4|m.drafter.layers>0,m.arch=qwen4exp,r.parallel<=2,r.ctx<=8192|two slots
SET|STRATA_ONE_DRAFT_NODES|2|m.drafter.layers>0,m.arch=qwen4exp,r.parallel<=4,r.ctx<=8192|four slots
EOF

cat > "$O/draft_multi.cpp" <<'CPP'
#include "core/one_serve_draft.hpp"
#include "core/one_sample.hpp"
#include "opt/one_chain.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace sv = strata::one::serve;
namespace sm = strata::one::sample;
namespace proto = strata::one::proto;

static const int kV = 16;
static const int kStop = 15;
static const int kTapShift = 1000;

static std::string read_pair_val(const char* path, const char* key) {
    std::ifstream in(path);
    std::string line;
    const std::string pre = std::string(key) + " ";
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.compare(0, pre.size(), pre) == 0) return line.substr(pre.size());
    }
    return "";
}

struct MultiFam {
    strata_family fam;
    int verify_max = 8;
    int max_slots = 4;
    int step_calls = 0;
    int max_batch_n = 0;
    int tap_clobbers = 0;
    int kv_clobbers = 0;
    int head_calls = 0;
    int head_rows = 0;
    int verify_calls = 0;
    int head_max_n = 0;
    int observe_calls = 0;
    int catch_calls = 0;
    std::map<int, std::map<int64_t, int32_t>> kv_tok;
    std::map<int, int64_t> kv_keep;
    std::vector<float> lg;
    std::vector<float> tapbuf;
    const void* tp[1] = {nullptr};

    MultiFam();
};

static MultiFam* mf_of(strata_family* f) { return static_cast<MultiFam*>(f->self); }
static int mf_accepts(strata_family*, const strata_one_facts*, char*, size_t) { return 0; }
static int mf_open(strata_family*, const strata_reader*, char*, size_t) { return 0; }
static void mf_close(strata_family*) {}
static const strata_fam_state* mf_spec(strata_family*, int* n) { *n = 0; return nullptr; }
static int mf_slot_open(strata_family* f, int slot) {
    MultiFam* m = mf_of(f);
    m->kv_tok[slot].clear();
    m->kv_keep[slot] = 0;
    return 0;
}
static void mf_slot_reset(strata_family* f, int slot) {
    MultiFam* m = mf_of(f);
    m->kv_tok[slot].clear();
    m->kv_keep[slot] = 0;
}
static int mf_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
    MultiFam* m = mf_of(f);
    ++m->step_calls;
    if (b->n && b->rows[0].verify) ++m->verify_calls;
    if (b->n > m->max_batch_n) m->max_batch_n = b->n;
    int nw = 0;
    for (int i = 0; i < b->n; ++i) {
        const strata_fam_row& r = b->rows[i];
        if (r.slot < 0 || r.slot >= m->max_slots || r.pos < 0) ++m->kv_clobbers;
        if (r.pos < m->kv_keep[r.slot]) ++m->kv_clobbers;
        m->kv_tok[r.slot][r.pos] = r.tok;
        if (r.want_logits) ++nw;
    }
    m->lg.assign(static_cast<size_t>(nw) * kV, 0.0f);
    int k = 0;
    for (int i = 0; i < b->n; ++i) {
        if (!b->rows[i].want_logits) continue;
        float* row = &m->lg[static_cast<size_t>(k) * kV];
        for (int v = 0; v < kV; ++v) row[v] = 0.0f;
        row[(b->rows[i].tok + 1) % kV] = 50.0f;
        ++k;
    }
    m->tapbuf.assign(static_cast<size_t>(b->n), 0.0f);
    for (int i = 0; i < b->n; ++i) {
        m->tapbuf[static_cast<size_t>(i)] = static_cast<float>(b->rows[i].slot * kTapShift + b->rows[i].pos);
    }
    m->tp[0] = m->tapbuf.data();
    std::memset(out, 0, sizeof *out);
    out->logits = m->lg.data();
    out->n_logits = nw;
    if (b->want_taps) {
        out->taps.n_taps = 1;
        out->taps.tap_width = 1;
        out->taps.ptrs = m->tp;
    }
    return 0;
}
static int mf_commit(strata_family* f, int slot, int n_keep) {
    MultiFam* m = mf_of(f);
    if (n_keep < 1) return -1;
    const int64_t keep0 = m->kv_keep[slot];
    for (int k = 0; k < n_keep; ++k) {
        if (m->kv_tok[slot].find(keep0 + k) == m->kv_tok[slot].end()) ++m->kv_clobbers;
    }
    m->kv_keep[slot] = keep0 + n_keep;
    return 0;
}
static int mf_save(strata_family*, int, int64_t, void*) { return -1; }
static int mf_restore(strata_family*, int, int64_t, const void*) { return -1; }
static int mf_head(strata_family* f, const int* slots, const int64_t* pos, const int32_t* tok, int n, int, int32_t* next) {
    MultiFam* m = mf_of(f);
    ++m->head_calls;
    m->head_rows += n;
    if (n > m->head_max_n) m->head_max_n = n;
    for (int i = 0; i < n; ++i) {
        if (slots[i] < 0 || slots[i] >= m->max_slots || pos[i] < 0) ++m->kv_clobbers;
        next[i] = (tok[i] + 1) % kV;
    }
    return 0;
}
static int mf_observe(strata_family* f, int slot, const strata_dr_taps* taps, int64_t p0, int n) {
    MultiFam* m = mf_of(f);
    ++m->observe_calls;
    if (taps == nullptr || taps->n_taps < 1 || taps->ptrs == nullptr || taps->ptrs[0] == nullptr) {
        ++m->tap_clobbers;
        return -1;
    }
    const float* p = static_cast<const float*>(taps->ptrs[0]);
    for (int i = 0; i < n; ++i) {
        const float want = static_cast<float>(slot * kTapShift + (p0 + i));
        if (p[i] != want) ++m->tap_clobbers;
    }
    return 0;
}
static int mf_catch_up(strata_family* f, int, int64_t) {
    ++mf_of(f)->catch_calls;
    return 0;
}

MultiFam::MultiFam() {
    std::memset(&fam, 0, sizeof fam);
    fam.verify_max = verify_max;
    fam.accepts = &mf_accepts;
    fam.open = &mf_open;
    fam.close = &mf_close;
    fam.spec = &mf_spec;
    fam.slot_open = &mf_slot_open;
    fam.slot_reset = &mf_slot_reset;
    fam.step = &mf_step;
    fam.commit = &mf_commit;
    fam.save = &mf_save;
    fam.restore = &mf_restore;
    fam.chain_head = &mf_head;
    fam.chain_observe = &mf_observe;
    fam.chain_catch_up = &mf_catch_up;
    fam.self = this;
}

struct Facts {
    strata_oc_facts f;
    Facts() { strata_oc_facts_init(&f); }
    ~Facts() { strata_oc_facts_free(&f); }
    void s(const char* k, const char* v) { strata_oc_set(&f, k, v); }
};

static std::vector<std::vector<int>> run_n(int n_slots, int forest_cfg, int max_draft_cfg, const char* profile_path, bool use_batch, bool with_drafter,
                                           long long* out_offered, long long* out_accepted, long long* out_forest, MultiFam* fam_out,
                                           long long* out_batches, long long* out_batch_slots) {
    MultiFam mf;
    mf.max_slots = n_slots;
    mf.fam.verify_max = 8;

    std::FILE* out = std::tmpfile();
    std::FILE* log = std::tmpfile();
    sv::Slots slots(n_slots, 42);
    sv::StepConfig sc;
    sc.vocab = kV;
    sc.max_ctx = 64;
    sc.chunk = 8;
    sc.admit_min = 0;
    sc.anti_loop = false;
    sc.stop_ids = {kStop};

    sv::Commands cmd(slots, &mf.fam, out, log, 64);
    sv::Step step(&mf.fam, out, log, sc);
    sv::Draft draft(step, &mf.fam, out, log);
    draft.cfg.max_draft = max_draft_cfg;
    draft.cfg.head_tree = 8;
    draft.cfg.head_fused = 8;
    draft.cfg.forest = forest_cfg;
    draft.cfg.tap_elem_bytes = static_cast<int>(sizeof(float));
    draft.on = with_drafter;

    Facts fx;
    fx.s("m.n_routed_experts", "256");
    fx.s("m.drafter.layers", "1");
    fx.s("m.arch", "qwen4exp");
    fx.s("m.reserve.m_forest_cap", "8");
    fx.s("pair.draft.verify_tok_b", "1024000");

    one_chain::cfg cc;
    cc.max_slots = n_slots;
    cc.win_cap = 8;
    cc.profile_path = profile_path;
    cc.engine = "toy";
    cc.kind = "mtp-q4";
    cc.rows_default = 8;
    cc.per_tok_default = 1000;
    one_chain::chain ch(&mf.fam, &fx.f, cc, log);
    strata_dr_needs fn;
    std::memset(&fn, 0, sizeof fn);
    fn.n_taps = 1;
    fn.tap_ids[0] = -1;
    fn.tap_width = 1;
    fn.tap_positions = STRATA_DR_TAP_STEP;
    fn.kv_kind = STRATA_DR_KV_GROW;
    fn.kv_bytes_pos = 1024;
    fn.vocab_size = kV;
    fn.hidden_size = 64;
    if (with_drafter) {
        if (ch.open(fn, nullptr) != 0) {
            std::printf("FAIL DRAFT: chain.open failed\n");
            std::exit(1);
        }
#ifdef TEST_BATCH_PORT
        draft.add(ch.port(), ch.batch());
#else
        draft.add(ch.port());
#endif
        if (ch.on_regime(n_slots, 4096, 1LL << 30) != 0 || ch.live_nodes() != (n_slots == 2 ? 4 : 2)) {
            std::printf("FAIL DRAFT: wrong profile or live nodes for n=%d\n", n_slots);
            std::exit(1);
        }
    }

    for (int s = 0; s < n_slots; ++s) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "BGEN %d 8 %d,%d,%d", s, s + 1, s + 2, s + 3);
        if (!cmd.handle(buf)) {
            std::printf("FAIL DRAFT: BGEN failed on slot %d\n", s);
            std::exit(1);
        }
    }

    sv::SchedPlan sched;
    sched.keep = n_slots;
    for (int iter = 0; iter < 64; ++iter) {
        slots.unpark_all();
        int sole = -1;
        int n = slots.count_active(&sole);
        if (n == 0) break;
        sched.keep_k(slots, n, sole);
        const int r = draft.run(slots, n, sole);
        if (r == sv::kDraftFatal) {
            std::printf("FAIL DRAFT: fatal at iter %d\n", iter);
            std::exit(1);
        }
        if (r == sv::kDraftNo) {
            if (step.run_pass(slots, n) != 0) {
                std::printf("FAIL DRAFT: run_pass failed\n");
                std::exit(1);
            }
            draft.after_pass(slots, step.last_slots());
        }
    }

    if (draft.fused_rounds || draft.depth_lowerings || draft.rounds != mf.verify_calls ||
        draft.forest_rounds != draft.rounds || draft.offered != mf.head_rows ||
        draft.accepted != draft.offered || ch.batches() != mf.head_calls || ch.batch_slots() != mf.head_rows) {
        std::printf("FAIL DRAFT: n=%d forest=%d counters disagree with head/verify calls\n", n_slots, forest_cfg);
        std::exit(1);
    }
    if (out_offered) *out_offered = draft.offered;
    if (out_accepted) *out_accepted = draft.accepted;
    if (out_forest) *out_forest = draft.forest_rounds;
    if (fam_out) *fam_out = mf;
    if (out_batches) *out_batches = ch.batches();
    if (out_batch_slots) *out_batch_slots = ch.batch_slots();

    std::rewind(out);
    std::vector<std::vector<int>> toks(static_cast<size_t>(n_slots));
    std::vector<bool> done(n_slots);
    long long offered = 0, accepted = 0;
    auto check = [](bool valid, const char* field) {
        if (!valid) { std::printf("FAIL DRAFT: invalid %s\n", field); std::exit(1); }
    };
    char buf[256];
    while (std::fgets(buf, sizeof buf, out) != nullptr) {
        const std::string line(buf);
        if (line.rfind("PP ", 0) == 0) continue;
        int sl = 0, tok = 0;
        std::istringstream row(line);
        std::string kind;
        row >> kind;
        // The BADM after T and DONE identifies the first token's slot.
        if (kind == "T") {
            check((row >> tok) && tok >= 0 && line == proto::line_t(tok) + "\n", "T");
            check(std::fgets(buf, sizeof buf, out) != nullptr, "missing DONE");
            const std::string admit(buf);
            check(std::fgets(buf, sizeof buf, out) != nullptr, "missing BADM");
            std::istringstream slot(buf);
            check((slot >> kind >> sl) && sl >= 0 && sl < n_slots && toks[sl].empty() &&
                  proto::line_badm(sl, true) + "\n" == buf, "BADM");
            check(admit == proto::fmt("DONE 1 3 %.1f 0.0 admit 0 0 0\n", slots[sl].prompt_ms), "DONE");
            toks[sl].push_back(tok);
            continue;
        }
        check((row >> sl) && sl >= 0 && sl < n_slots && !toks[sl].empty() && !done[sl], "slot or order");
        if (kind == "BT") {
            check((row >> tok) && toks[sl].size() < 8 && line == proto::line_bt(sl, tok) + "\n", "BT");
            toks[sl].push_back(tok);
        } else {
            int count = 0;
            std::string reason;
            double ms = 0;
            const auto& rq = slots[sl];
            check(kind == "BDONE" && (row >> count >> reason >> ms) && std::isfinite(ms) && ms >= 0 &&
                  count == 8 && reason == "length" && toks[sl].size() == 8, "BDONE");
            std::string expected = proto::fmt("BDONE %d 8 length %.1f read=%.1f", sl, ms, rq.prompt_ms);
            if (rq.drafts_offered)
                expected += proto::fmt(" drafts=%d:%d", rq.drafts_offered, rq.drafts_accepted);
            check(line == expected + "\n" && rq.drafts_offered == rq.drafts_accepted &&
                  rq.drafts_offered * n_slots == draft.offered, "BDONE counters");
            done[sl] = true;
            offered += rq.drafts_offered;
            accepted += rq.drafts_accepted;
        }
    }
    for (bool complete : done) check(complete, "missing BDONE");
    check(offered == draft.offered && accepted == draft.accepted, "BDONE totals");
    (void) use_batch;
    std::fclose(out);
    std::fclose(log);
    return toks;
}

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const char* pair_path = argv[1];
    const char* alias_path = argv[2];
    const char* profile_path = argv[3];
    setenv("STRATA_ONE_ALIAS", alias_path, 1);
    setenv("STRATA_ONE_DRAFTER", "mtp-q4", 1);
    {
        const int sr[sm::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64};
        sm::serve_rows_set(sr);
    }

    const std::string f_str = read_pair_val(pair_path, "pair.draft.forest");
    const std::string d_str = read_pair_val(pair_path, "pair.draft.max_draft");
    if (f_str.empty() || d_str.empty()) {
        std::printf("FAIL DRAFT: missing pair.draft.forest or pair.draft.max_draft\n");
        return 1;
    }
    const int forest_default = std::atoi(f_str.c_str());
    const int max_draft_cfg = std::atoi(d_str.c_str());
    if (f_str != "0") {
        std::printf("FAIL DRAFT: AB.3 pair.draft.forest default must be 0, got %d\n", forest_default);
        return 1;
    }
    const int forest_cfg = 4;

    for (int n : {2, 4}) {
        long long off = 0, acc = 0, frounds = 0, batches = 0, bslots = 0;
        MultiFam fam_dr, fam_plain;
        const auto toks_dr = run_n(n, forest_cfg, max_draft_cfg, profile_path, false, true, &off, &acc, &frounds, &fam_dr, &batches, &bslots);
        const auto toks_pl = run_n(n, forest_cfg, max_draft_cfg, profile_path, false, false, nullptr, nullptr, nullptr, &fam_plain, nullptr, nullptr);
        long long off0 = 0, acc0 = 0, fr0 = 0, batches0 = 0, bslots0 = 0;
        MultiFam fam0;
        const auto toks0 = run_n(n, forest_default, max_draft_cfg, profile_path, false, true,
                                 &off0, &acc0, &fr0, &fam0, &batches0, &bslots0);
        if (off0 || acc0 || fr0 || batches0 || bslots0 || fam0.head_max_n || fam0.tap_clobbers ||
            fam0.kv_clobbers || !fam0.observe_calls || toks0 != toks_pl) {
            std::printf("FAIL DRAFT: n=%d default must observe taps and run plain without drafts or clobbers\n", n);
            return 1;
        }
        for (int s = 0; s < n; ++s) {
            std::vector<int> expected;
            for (int i = 0; i < 8; ++i) expected.push_back(s + 4 + i);
            if (toks_pl[s] != expected) {
                std::printf("FAIL DRAFT: n=%d slot=%d incomplete or wrong plain tokens\n", n, s);
                return 1;
            }
        }
        std::printf("ok   default n=%d offered=%lld accepted=%lld forest_rounds=%lld width=%d\n",
                    n, off0, acc0, fr0, fam0.head_max_n);

        if (off <= 0 || acc <= 0 || frounds <= 0) {
            std::printf("FAIL DRAFT: n=%d mtp-q4 drafts_offered=%lld drafts_accepted=%lld forest_rounds=%lld (pair.draft.forest=%d)\n",
                        n, off, acc, frounds, forest_cfg);
            return 1;
        }
        if (fam_dr.tap_clobbers != 0 || fam_dr.kv_clobbers != 0) {
            std::printf("FAIL DRAFT: n=%d clobbers tap=%d kv=%d\n", n, fam_dr.tap_clobbers, fam_dr.kv_clobbers);
            return 1;
        }
        if (fam_dr.max_batch_n > 8) {
            std::printf("FAIL DRAFT: n=%d verify batch %d exceeds verify_max 8\n", n, fam_dr.max_batch_n);
            return 1;
        }
        if (toks_dr != toks_pl) {
            std::printf("FAIL DRAFT: n=%d drafted tokens differ from drafter-off baseline\n", n);
            return 1;
        }
#ifdef TEST_BATCH_PORT
        if (batches <= 0 || bslots != batches * n || fam_dr.head_max_n != n) {
            std::printf("FAIL DRAFT: n=%d batch port did not batch chain_head (batches=%lld bslots=%lld head_max_n=%d)\n",
                        n, batches, bslots, fam_dr.head_max_n);
            return 1;
        }
        std::printf("ok   batch n=%d: offered=%lld accepted=%lld forest_rounds=%lld head_max_n=%d batches=%lld\n",
                    n, off, acc, frounds, fam_dr.head_max_n, batches);
#else
        if (fam_dr.head_max_n != 1 || batches != bslots) {
            std::printf("FAIL DRAFT: n=%d expected scalar chain heads\n", n);
            return 1;
        }
        std::printf("ok   multi n=%d: offered=%lld accepted=%lld forest_rounds=%lld max_batch_n=%d\n",
                    n, off, acc, frounds, fam_dr.max_batch_n);
#endif
    }

    // Fallback check: when slots have room == 1 (depth < 1), plain(slots) runs and forest_rounds stays 0.
    {
        MultiFam mf;
        mf.fam.verify_max = 8;
        std::FILE* out = std::tmpfile();
        std::FILE* log = std::tmpfile();
        sv::Slots slots(2, 42);
        sv::StepConfig sc;
        sc.vocab = kV; sc.max_ctx = 64; sc.chunk = 8; sc.admit_min = 0; sc.anti_loop = false; sc.stop_ids = {kStop};
        sv::Commands cmd(slots, &mf.fam, out, log, 64);
        sv::Step step(&mf.fam, out, log, sc);
        sv::Draft draft(step, &mf.fam, out, log);
        draft.cfg.max_draft = max_draft_cfg;
        draft.cfg.head_tree = 8;
        draft.cfg.head_fused = 8;
        draft.cfg.forest = forest_cfg;
        draft.cfg.tap_elem_bytes = static_cast<int>(sizeof(float));
        draft.on = true;
        Facts fx;
        fx.s("m.n_routed_experts", "256");
        fx.s("m.drafter.layers", "1");
        fx.s("m.arch", "qwen4exp");
        fx.s("m.reserve.m_forest_cap", "8");
        fx.s("pair.draft.verify_tok_b", "1024000");
        one_chain::cfg cc;
        cc.max_slots = 2; cc.win_cap = 8; cc.profile_path = profile_path; cc.engine = "toy"; cc.kind = "mtp-q4";
        cc.rows_default = 8; cc.per_tok_default = 1000;
        one_chain::chain ch(&mf.fam, &fx.f, cc, log);
        strata_dr_needs fn;
        std::memset(&fn, 0, sizeof fn);
        fn.n_taps = 1; fn.tap_ids[0] = -1; fn.tap_width = 1; fn.tap_positions = STRATA_DR_TAP_STEP;
        fn.kv_kind = STRATA_DR_KV_GROW; fn.kv_bytes_pos = 1024; fn.vocab_size = kV; fn.hidden_size = 64;
        if (ch.open(fn, nullptr) != 0) { std::printf("FAIL DRAFT: fallback chain.open failed\n"); return 1; }
#ifdef TEST_BATCH_PORT
        draft.add(ch.port(), ch.batch());
#else
        draft.add(ch.port());
#endif
        if (ch.on_regime(2, 4096, 1LL << 30) != 0 || ch.live_nodes() != 4) { std::printf("FAIL DRAFT: fallback profile\n"); return 1; }
        if (!cmd.handle("BGEN 0 2 1,2") || !cmd.handle("BGEN 1 2 3,4")) { std::printf("FAIL DRAFT: BGEN 2 failed\n"); return 1; }
        int sole = -1;
        step.want_taps = true;
        if (step.run_pass(slots, slots.count_active(&sole)) != 0 ||
            slots[0].room() != 1 || slots[1].room() != 1) {
            std::printf("FAIL DRAFT: did not reach room=1 in both slots\n");
            return 1;
        }
        draft.after_pass(slots, step.last_slots());
        const int r = draft.run(slots, slots.count_active(&sole), sole);
        if (r != sv::kDraftNo || draft.forest_rounds || draft.fused_rounds || draft.rounds ||
            draft.offered || draft.accepted || ch.batches() || ch.batch_slots() || mf.head_calls ||
            mf.verify_calls || mf.tap_clobbers || mf.kv_clobbers) {
            std::printf("FAIL DRAFT: room=1 fallback gave rc=%d forest_rounds=%lld (expected kDraftNo and 0)\n", r, draft.forest_rounds);
            return 1;
        }
        std::fclose(out);
        std::fclose(log);
        std::printf("ok   room=1 fallback keeps forest_rounds=0\n");
    }

    return 0;
}
CPP

g++ $F $INC "$O/draft_multi.cpp" -o "$O/draft_multi" || { echo "FAIL DRAFT: build draft_multi"; exit 1; }
"$O/draft_multi" "$PAIR" "$ALIAS" "$O/profile.txt" || exit 1

g++ $F $INC -DTEST_BATCH_PORT "$O/draft_multi.cpp" -o "$O/draft_batch" || { echo "FAIL DRAFT: build draft_batch (one_chain::batch missing)"; exit 1; }
"$O/draft_batch" "$PAIR" "$ALIAS" "$O/profile.txt" || exit 1

echo "PASS DRAFT"
