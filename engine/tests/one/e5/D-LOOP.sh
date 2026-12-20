#!/bin/bash
# D-LOOP.sh - E5 unit D-LOOP: host test of the DeepSeek build on the ONE main (DS4_ONE_BIN=L). ASD-STE100.
# Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 6 row D-LOOP. Form: engine/tests/one/e5/D-FAM.sh.
# It builds the REAL engine/src/dsv41/ds4_main.cpp two times over ONE fake of strata::ds4::Model: "old" (no define: the old loop) and "one"
# (-DDS4_ONE_LOOP with the real src/one/one_main.cpp, -DSTRATA_ONE_NO_MAIN: the CMake form of DS4_ONE_BIN=L). The data files are the real ones of
# engine/data/one (profile, DeepSeek pair file, DeepSeek model facts). The old binary is the reference of each greedy token.
# Needs g++ and the CUDA headers (declarations only: CUDA_INC, default /usr/local/cuda-13.0/include). No CUDA run, no model, no box.
# Cases:
#   A  the draft-length rule: dspark_keep_count = the loop that the old code held, on random inputs.
#   B  drafter off (--dspark off): old = one, and the one main ran (INFO engine=one, no verify pass).
#   C  context drafts, STRATA_ONE_DRAFTER=lookup and the switch unset (the old default): old = one, rounds verified, the fused path of the core ran,
#      and (B-3) both run the core lookup. The round counts are compared with DS4_CTXDRAFT_POLICY=0: the policy reads the clock.
#   D  DSpark, one conversation, an end token inside a draft window: old = one, the request ends with "stop", no fault.
#   E  DSpark, 2 conversations (BGEN): each slot = the old binary alone; one verify pass for both windows.
#   F  reuse: a continued prompt reads only its new tokens; a prompt that changes an earlier token reads from 0 (no checkpoint row).
#   K  the restore point of the request (tail=<pos>): a later prompt reads from it.
#   L  the restore point INSIDE one read run (the port call save_inside): the same model calls as the old loop; a family that declines stops the read.
#   G  refusals: each switch of the old loop that the one loop has no part for, a missing data row, pair.serve.anti_loop 1: exit 2 and the name.
#   H  data: DATA.SHA256 is right; each D-LOOP row stands one time with a source comment above it.
#   I  (B-4) the one main resolves the data files again: it reads no name of the hub as a user row, the card reserve comes from the data rows, a user
#      value stays a user value, and the DeepSeek code sees the same environment as in the old binary.
#   J  (B-2) the switch unset = the parent: g++ -E -P of ds4_main.cpp with the headers of each tree. The only differences that pass are the lines of
#      D-LOOP.ordered.diff (unit MOVE-TRACE: the trace lines). DLOOP_PARENT: the parent commit (default: the
#      parent of the first commit that holds DS4_ONE_LOOP in src/dsv41).
#      U-DS-LANE-CFG (15 Dec 2026, plan rows 36 and 39: DS-007 and DS-053 close): the file D-LOOP.ordered.diff now also holds the new core lines that
#      ds4_main.cpp sees through its includes: one_lend_tail_fits and one_lend_tail_take (core/one_lend.hpp) and one_huge_stage_mode (core/one_huge.hpp:
#      the stage buffer is the core buffer when STRATA_ONE_HUGE is unset); rows DS-009 to DS-012: the lane set in core/one_lane.hpp (Cfg, cfg_sets,
#      copy_fits, fits_ram, TuneRows, tune_rows, tune_measure, tune_run, and pick_threads without its default gain). They are the only change; any other
#      line still fails case J (a statement added to ds4_main.cpp was tested: FAIL J). Needs git (read only).
#      U-ADAPT-DS4 (15 Dec 2026, plan row 41): the file D-LOOP.ordered.diff now also holds the lines of the DeepSeek rule headers that ds4_main.cpp sees through its
#      includes: ds4_experts_rule.hpp (experts_per_word and the rules of the chunk, the ring and the slab take their numbers as arguments: the structs ChunkRows,
#      StageRows, SlabRows), ds4_ring_link.hpp (LinkRows), ds4_one_rows.hpp (new: the reader of the data rows of the pair file, included last in the hub) and
#      ds4_one_conv.hpp (min_free_default), ds4_model.hpp (the default of reserve_mib is -1 = not given). ds4_main.cpp changed by 2 lines: the guard of the conversation
#      file reads ds4_one_conv::min_free_default() (the row pair.conv.min_free_mib), and o.reserve_mib takes the row pair.dsload.reserve_mib after the hub when no --reserve-mib was
#      given. Group 4: the rules fast_attn_default, dspark_cum_value, dq_old_default and copy_pin_default take a row of the pair instead of the name of a GPU or the number 0.5 (ds4_experts_rule.hpp),
#      the table of rows holds 5 more rows, and dspark_cum_default of ds4_main.cpp reads the row pair.draft.cum_min (2 lines). They are the only change; any other line still fails case J.
#      MOVER-DS (15 Dec 2026, plan row 38: DS-058 to DS-067 close): ds4_one_pool.hpp includes core/one_mover.hpp and bridges Hooks via HookBridge;
#      D-LOOP.ordered.diff holds the resulting one_mover.hpp / one_family.hpp / one_stage_ring.hpp / HookBridge lines.
#      DS-STAGE-CORE (16 Dec 2026, row DS-002): one_stage_ring.hpp holds the 17 lines of the pick stage (pick_wants, pick_slot, pick_copy_part, pick_fix; the DeepSeek stager moved into the core), so D-LOOP.ordered.diff holds 17 more lines (written with DLOOP_WRITE_ORDERED).
# It prints PASS D-LOOP and exits 0, or it prints the failed check and exits 1. Run from any folder in WSL or Linux.
# ONE_DLOOP_MAIN / ONE_DLOOP_DATA: the ds4_main.cpp and the data folder under test (the files of the parent commit give the failing-first run).
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
MAIN=${ONE_DLOOP_MAIN:-$S/src/dsv41/ds4_main.cpp}
DATA=${ONE_DLOOP_DATA:-$S/data/one}
CUDA_INC=${CUDA_INC:-/usr/local/cuda-13.0/include}
O=${TMPDIR:-/tmp}/d_loop_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
fail() { echo "FAIL D-LOOP: $*"; exit 1; }
[ -f "$MAIN" ] || fail "$MAIN does not exist"
[ -f "$CUDA_INC/cuda_runtime_api.h" ] || fail "no CUDA headers in $CUDA_INC (set CUDA_INC)"

INC="-I $S/src/dsv41/compat -I $S/src/dsv41 -I $S/include -I $S/third_party/ggml -I $S/src/prefill -I $S/third_party/strata-ggml/ggml/include -I $S/src -isystem $CUDA_INC"
DEF='-DSTRATA_DSV41_TQ_CPU=1 -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_PREFILL_FUSED=1 -DSTRATA_PREFILL_MMQ=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERIFY_MAX_T=8 -DDS4_BUILD_ID="host" -DSTRATA_VERSION="0"'
CXX="nice -n 19 g++ -std=c++20 -O0 -pthread"

# ---- case A: the one body of the draft-length rule -----------------------------------------------------------------------------------------------------------
cat > "$O/keep.cpp" <<'CPP'
#include "ds4_experts_rule.hpp"
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>
int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (int t = 0; t < 100000; ++t) {
        const int nd = (int) (rng() % 9), room = (int) (rng() % 12), depth = 1 + (int) (rng() % 9);
        std::vector<float> conf((size_t) nd);
        for (float& c : conf) c = u(rng);
        const float conf_min = u(rng), cum_min = (t & 1) ? 0.0f : u(rng);
        // the loop of ds4_main.cpp before D-LOOP (round() and the multi path)
        int keep = 0;
        float cum = 1.0f;
        while (keep < nd && keep < room - 1 && keep < depth && conf[(size_t) keep] >= conf_min && (cum *= conf[(size_t) keep]) >= cum_min) ++keep;
        const int got = strata::ds4::dspark_keep_count(conf.data(), std::min({nd, room - 1, depth}), conf_min, cum_min);
        if (got != keep) { std::printf("FAIL D-LOOP A: run %d: %d, the old loop %d\n", t, got, keep); return 1; }
    }
    std::printf("A ok\n");
    return 0;
}
CPP

# ---- the fake model ------------------------------------------------------------------------------------------------------------------------------------------
# Each rule copies the real code; the line of the source stands beside it (paths under engine/src/dsv41, commit 63c3839).
cat > "$O/fake.cpp" <<'CPP'
#include "ds4_model.hpp"
#include "one/core/one_state.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <unistd.h>
static const int kV = 101;   // the vocabulary of the fake; 1 = the end token of --eos 1
static int env_int(const char* k, int d) { const char* v = std::getenv(k); return v != nullptr && v[0] != 0 ? std::atoi(v) : d; }
// the model: a cycle of 23 tokens (so a context draft finds matches); FAKE_EOSLEN = L: after L tokens comes the end token 1
static int next_of(const std::vector<int>& t) {
    if (env_int("FAKE_EOSLEN", 0) == (int) t.size()) return 1;
    const int last = t.back();
    return 20 + ((last - 19) % 23 + 23) % 23;
}
namespace strata::ds4 {
struct FConv { std::vector<int32_t> toks; long long ck[2] = {-1, -1}; std::vector<long long> marks; };
struct FWin { int seq = 0; int r0 = 0; int n = 0; long long p0 = 0; bool open = false; };
struct Model::Impl {
    int seqs = 1, bound = 0, block = 0;
    long long max_ctx = 4096;
    std::vector<FConv> c = std::vector<FConv>(8);
    std::vector<std::vector<int>> rows;   // the tokens of the conversation up to each logits row of the last call
    int n_logits = 0, fed_n = 0;
    std::vector<FWin> win;
    std::vector<int> mrows;
    int steps = 0, feeds = 0, multis = 0, specs = 0, verifies = 0, verifies1 = 0, drafts = 0, drafts_multi = 0, restores = 0, checkpoints = 0, begins = 0, resets = 0, markreads = 0;
    FConv& conv() { return c[(size_t) bound]; }
};
static std::vector<int> as_int(const std::vector<int32_t>& v) { return std::vector<int>(v.begin(), v.end()); }
Model::Model() : p_(new Impl) {}
Model::~Model() {
    Impl& f = *p_;
    if (f.steps + f.feeds + f.multis == 0) return;
    for (int s = 0; s < f.seqs; ++s) {
        std::fprintf(stderr, "CONV %d:", s);
        for (int t : f.c[(size_t) s].toks) std::fprintf(stderr, " %d", t);
        std::fprintf(stderr, "\n");
    }
    std::fprintf(stderr, "CALLS steps=%d feeds=%d multis=%d specs=%d verifies=%d verify1=%d drafts=%d drafts_multi=%d checkpoints=%d restores=%d begins=%d marks=%d\n",
                 f.steps, f.feeds, f.multis, f.specs, f.verifies, f.verifies1, f.drafts, f.drafts_multi, f.checkpoints, f.restores, f.begins, f.markreads);
}
bool Model::load(const Options& o, std::string& why) {   // ds4_model.cu:3103
    static int loads = 0;
    ++loads;
    const char* fail_pack = std::getenv("FAKE_FAIL_PACK");
    if (fail_pack && o.pack == fail_pack) { why = "injected load failure"; return false; }
    p_->seqs = o.seqs;
    p_->max_ctx = o.max_context;
    p_->block = o.dspark ? env_int("FAKE_BLOCK", 0) : 0;
    if (loads > 1 && env_int("FAKE_LOSE_BLOCK", 0)) p_->block = 0;
    return true;
}
void Model::unload() {}   // HS-4: the family unloads at its close; the fake keeps its state, so the lines of ~Model stay as before
void Model::reset_devices(const std::vector<int>&) const {}
std::string Model::describe() const { return "fake model\n"; }
std::vector<std::string> Model::info_lines() const { return {"INFO model=fake"}; }
int64_t Model::max_context() const { return p_->max_ctx; }
int Model::vocab() const { return kV; }
int Model::dim() const { return 64; }
int64_t Model::pos() const { return (int64_t) p_->conv().toks.size(); }
const std::vector<int32_t>& Model::tokens() const { return p_->conv().toks; }
int Model::seq_count() const { return p_->seqs; }                                             // ds4_model.cu:8610
void Model::seq_bind(int s) { if (p_->seqs > 1 && s >= 0 && s < p_->seqs) p_->bound = s; }    // ds4_model.cu:8656
int Model::seq_bound() const { return p_->bound; }
int64_t Model::seq_pos(int s) const { return (int64_t) p_->c[(size_t) (p_->seqs > 1 ? s : p_->bound)].toks.size(); }   // ds4_model.cu:8663
const std::vector<int32_t>& Model::seq_tokens(int s) const { return p_->c[(size_t) (p_->seqs > 1 ? s : p_->bound)].toks; }
void Model::reset() { ++p_->resets; p_->conv() = FConv(); }                                   // ds4_model.cu:8668
void Model::checkpoint(int slot) { ++p_->checkpoints; p_->conv().ck[slot] = (long long) p_->conv().toks.size(); }   // ds4_model.cu:8693
int64_t Model::restorable(int64_t limit) const {                                              // ds4_model.cu:8764: the latest at or before limit
    long long best = -1;
    for (long long c : p_->conv().ck) if (c >= 0 && c <= limit && c <= (long long) p_->conv().toks.size() && c > best) best = c;
    for (long long c : p_->conv().marks) if (c <= limit && c <= (long long) p_->conv().toks.size() && c > best) best = c;   // ds4_model.cu:8756 check_at: the restore points count too
    return best;
}
bool Model::restore(int64_t limit) {                                                          // ds4_model.cu:8800: the rest is cut by position
    const long long at = restorable(limit);
    if (at < 0) return false;
    ++p_->restores;
    p_->conv().toks.resize((size_t) at);
    return true;
}
size_t Model::check_bytes() const { return 1234; }
std::vector<KvSource> Model::kv_sources() const { return {KvSource{2, 10, 6}, KvSource{4, 8, 0}}; }
std::vector<int64_t> Model::check_positions() const { return {}; }
int Model::marks_cap() const { return 4; }
void Model::mark(bool) { ++p_->checkpoints; p_->conv().marks.push_back((long long) p_->conv().toks.size()); }
void Model::pin() {}
uint64_t Model::slot_save(std::vector<uint8_t>&, std::string& err, int64_t) { err = "not in the fake"; return 0; }
bool Model::slot_load(const uint8_t*, size_t, int64_t, std::string&) { return false; }
std::string Model::slot_identity() const { return "fake"; }
bool Model::step(int token, bool logits, std::string&) {                                      // ds4_model.cu:14579
    ++p_->steps;
    p_->conv().toks.push_back(token);
    p_->rows.clear();
    p_->n_logits = logits ? 1 : 0;
    if (logits) p_->rows.push_back(as_int(p_->conv().toks));
    return true;
}
static void take(Model::Impl& f, const int* tokens, int n, int logits_rows) {                  // ds4_model.cu:15831: the last logits_rows rows get logits
    f.rows.clear();
    for (int i = 0; i < n; ++i) {
        f.conv().toks.push_back(tokens[i]);
        if (i >= n - logits_rows) f.rows.push_back(as_int(f.conv().toks));
    }
    f.n_logits = logits_rows;
    f.fed_n = n;
}
bool Model::feed(const int* tokens, int n, int logits_rows, std::string&, int) {               // ds4_model.cu:19897
    ++p_->feeds;
    take(*p_, tokens, n, logits_rows);
    return true;
}
bool Model::feed_mark(const int* tokens, int n, int logits_rows, int slot, std::string&) {     // ds4_model.cu:19913: ONE read call, a checkpoint before the last token
    ++p_->feeds;
    if (n > 1) take(*p_, tokens, n - 1, 0);
    checkpoint(slot);
    take(*p_, tokens + n - 1, 1, logits_rows);
    p_->fed_n = n;
    return true;
}
// ds4_model.cu:19932: ONE read call that keeps each restore point `inner` on the way (positions inside the read), then feed_mark's checkpoint and last token
bool Model::feed_marks(const int* tokens, int n, int logits_rows, int slot, const std::vector<std::pair<int64_t, bool>>& inner, std::string& err) {
    if (inner.empty()) return feed_mark(tokens, n, logits_rows, slot, err);
    const long long p0 = (long long) p_->conv().toks.size();
    for (size_t j = 0; j < inner.size(); ++j)
        if (inner[j].first <= p0 || inner[j].first >= p0 + n - 1 || (j > 0 && inner[j].first <= inner[j - 1].first)) {
            err = "feed_marks: a restore point that is not inside the read, or out of order";
            return false;
        }
    ++p_->feeds;
    ++p_->markreads;
    int done = 0;
    for (const auto& m : inner) {
        const int to = (int) (m.first - p0);
        take(*p_, tokens + done, to - done, 0);
        done = to;
        p_->conv().marks.push_back(m.first);
    }
    if (n - 1 > done) take(*p_, tokens + done, n - 1 - done, 0);
    checkpoint(slot);
    take(*p_, tokens + n - 1, 1, logits_rows);
    p_->fed_n = n;
    return true;
}
bool Model::marks_inside(int n, const std::vector<int64_t>& rel) const {                      // ds4_model.cu:19968, with no cost rule
    if (rel.empty() || rel.front() <= 0 || rel.back() >= n - 1) return false;
    const char* v = std::getenv("STRATA_DS4_MARKS_INSIDE");
    return v == nullptr || std::atoi(v) != 0;
}
int Model::fed() const { return p_->fed_n; }
bool Model::cancelled() const { return false; }
int Model::feed_unit() const { return 1 << 20; }
int Model::prompt_chunk() const { return 0; }
int Model::pipeline_stages() const { return 1; }
void Model::set_progress(std::function<void(int64_t)>) {}
void Model::set_cancel(std::function<bool()>) {}
void Model::set_yield(std::function<bool()>) {}
bool Model::logits(std::vector<float>& out) {                                                  // ds4_model.cu:19799
    const int n = p_->n_logits > 0 ? p_->n_logits : 1;
    out.assign((size_t) n * kV, 0.0f);
    for (int i = 0; i < p_->n_logits; ++i) out[(size_t) i * kV + (size_t) next_of(p_->rows[(size_t) i])] = 1.0f;
    return true;
}
int Model::sample(float, float, int, float, uint64_t, uint64_t) { return next_of(p_->rows.back()); }   // greedy: the pick of the last logits row
void Model::set_penalties(int, float, float, float) {}
int Model::draft_block() const { return p_->block; }                                           // ds4_model.cu:20024
int Model::ctx_rows() const { return env_int("DS4_CTXDRAFT", 0) != 0 ? 8 : 0; }              // ds4_model.cu:14416 (8 at most)
static void draft_of(int block, const std::vector<int>& toks, int y, std::vector<int>& d, std::vector<float>& c) {
    std::vector<int> t = toks;
    const int good = (int) (t.size() % (size_t) (block + 1));   // some rounds reject a draft
    t.push_back(y);
    d.clear();
    c.clear();
    for (int k = 0; k < block; ++k) {
        const int right = next_of(t);
        d.push_back(k < good ? right : (right + 3) % kV);
        c.push_back(0.95f - 0.01f * (float) k);
        t.push_back(right);
    }
}
bool Model::draft(int y, std::vector<int>& d, std::vector<float>& c, std::string&, float, float, int, float, uint64_t, uint64_t) {   // ds4_model.cu:13974
    ++p_->drafts;
    if (env_int("FAKE_OBSERVE", 0)) std::fprintf(stderr, "DRAFT\n");
    if (env_int("FAKE_BAD_ACTIVE", 0)) strata_one_state_num("drafter", "active", 0);
    draft_of(p_->block, as_int(p_->conv().toks), y, d, c);
    return true;
}
// ds4_model.cu:14434 (verify): the state keeps y and the drafts that match; next = the pick after them
bool Model::verify(int y, const std::vector<int>& drafts, float, float, int, float, uint64_t, uint64_t, int& accepted, int& next, std::string& err) {
    if (p_->block == 0 && env_int("DS4_CTXDRAFT", 0) == 0) { err = "verify without its backups"; return false; }
    ++p_->verifies1;
    if (env_int("FAKE_OBSERVE", 0)) std::fprintf(stderr, "VERIFY1\n");
    p_->conv().toks.push_back(y);
    accepted = 0;
    while (accepted < (int) drafts.size() && next_of(as_int(p_->conv().toks)) == drafts[(size_t) accepted]) p_->conv().toks.push_back(drafts[(size_t) accepted++]);
    next = next_of(as_int(p_->conv().toks));
    return true;
}
// ds4_model.cu:19511 (step_runs): no --parallel is an error; distinct conversations; at most 16 rows; verify windows need the DSpark drafter
static bool run_rows(Model::Impl& f, const int* seqs, const int* const* toks, const int* lens, int n, bool spec, std::string& err) {
    if (f.seqs == 1) { err = "one conversation (no --parallel)"; return false; }
    int T = 0;
    for (int i = 0; i < n; ++i) T += lens[i] > 0 ? lens[i] : 17;
    if (n < 1 || T > 16) { err = "a multi step of too many rows"; return false; }
    if (spec && (f.block == 0 || n > f.seqs)) { err = "a multi step's verify windows without their backups"; return false; }
    for (int i = 0; i < n; ++i)
        for (int u = 0; u < i; ++u)
            if (seqs[u] == seqs[i]) { err = "a conversation twice in a multi step"; return false; }
    f.rows.clear();
    f.mrows.clear();
    f.win.clear();
    for (int i = 0; i < n; ++i) {
        FConv& q = f.c[(size_t) seqs[i]];
        f.win.push_back(FWin{seqs[i], (int) f.rows.size(), lens[i], (long long) q.toks.size(), spec});
        for (int j = 0; j < lens[i]; ++j) {
            q.toks.push_back(toks[i][j]);
            f.rows.push_back(as_int(q.toks));
            f.mrows.push_back(seqs[i]);
        }
    }
    f.n_logits = T;
    return true;
}
bool Model::step_multi(const int* seqs, const int* tokens, int n, std::string& err) {          // ds4_model.cu:19485
    ++p_->multis;
    std::vector<const int*> tp((size_t) n);
    std::vector<int> lens((size_t) n, 1);
    for (int i = 0; i < n; ++i) tp[(size_t) i] = tokens + i;
    return run_rows(*p_, seqs, tp.data(), lens.data(), n, false, err);
}
bool Model::step_multi_spec(const int* seqs, const int* const* toks, const int* lens, int n, std::string& err) {
    ++p_->specs;
    return run_rows(*p_, seqs, toks, lens, n, true, err);
}
int Model::sample_multi(int row, float, float, int, float, uint64_t, uint64_t) { return row >= 0 && row < (int) p_->rows.size() ? next_of(p_->rows[(size_t) row]) : -1; }
bool Model::verify_multi(int i, const std::vector<int>& drafts, float, float, int, float, uint64_t, uint64_t, int& accepted, int& next, std::string& err) {   // ds4_model.cu:19641
    ++p_->verifies;
    if (i < 0 || i >= (int) p_->win.size() || !p_->win[(size_t) i].open) { err = "verify_multi: no verify window"; return false; }
    FWin& r = p_->win[(size_t) i];
    const int n = r.n - 1;
    if ((int) drafts.size() < n) { err = "verify_multi: too few drafts"; return false; }
    r.open = false;
    int m = 0;
    while (m < n && next_of(p_->rows[(size_t) (r.r0 + m)]) == drafts[(size_t) m]) ++m;
    next = next_of(p_->rows[(size_t) (r.r0 + m)]);
    p_->c[(size_t) r.seq].toks.resize((size_t) (r.p0 + m + 1));   // ds4_model.cu:19733 rollback_run
    accepted = m;
    return true;
}
int Model::verify_max() const { return 16; }                                                   // ds4_model.cu:20073 (kWin)
bool Model::can_draft_multi(const int*, int n) const { return n >= 2 && p_->seqs >= 2 && p_->block > 0; }
bool Model::draft_multi(const int* seqs, const int* ys, int n, std::vector<std::vector<int>>& d, std::vector<std::vector<float>>& c, std::string&) {
    ++p_->drafts_multi;
    d.assign((size_t) n, {});
    c.assign((size_t) n, {});
    for (int i = 0; i < n; ++i) draft_of(p_->block, as_int(p_->c[(size_t) seqs[i]].toks), ys[i], d[(size_t) i], c[(size_t) i]);
    return true;
}
bool Model::roll_take(int) { return false; }
bool Model::step_multi_roll(const int*, const int*, int, int, const std::function<int(int, int)>&, const std::function<void(int, const float*)>&, int*, std::string&) { return false; }
void Model::begin_request() {   // and once: the DS4_ and STRATA_ names of the environment, as the DeepSeek code reads them at a request
    if (++p_->begins != 1) return;
    std::vector<std::string> v;
    for (char** e = environ; e != nullptr && *e != nullptr; ++e)
        if (std::strncmp(*e, "DS4_", 4) == 0 || std::strncmp(*e, "STRATA_", 7) == 0) v.push_back(*e);
    std::sort(v.begin(), v.end());
    for (const std::string& x : v) std::fprintf(stderr, "ENV %s\n", x.c_str());
}
void Model::settle_idle(const std::atomic<bool>&) {}
bool Model::router_nonfinite() { return false; }
bool Model::gpus_are_gfx12() const { return false; }
int Model::image_token() const { return -1; }
bool Model::encode_image(const uint8_t*, int, int, std::vector<uint16_t>&, std::string&) { return false; }
void Model::set_images(std::vector<Image>) {}
void Model::vision_idle() {}
bool Model::vision_lazy() const { return false; }
void Model::save_profile() const {}
const Stats& Model::stats() const { static Stats s; return s; }
}  // namespace strata::ds4
CPP

# ---- the stubs of the card calls and of the CPU lane kernels that ds4_main.cpp names (no case calls a kernel) --------------------------------------------------
cat > "$O/stubs.cpp" <<'CPP'
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include "ds4_gguf_cpu.hpp"
#include "../one/fmt/iqk/rows_iqk.hpp"
#include "strata/core/vmm.hpp"
extern "C" {
cudaError_t cudaSetDeviceFlags(unsigned int) { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "stub"; }
cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t cudaSetDevice(int) { return cudaSuccess; }
cudaError_t cudaFree(void*) { return cudaSuccess; }
cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = (size_t) 8 << 30; *t = (size_t) 16 << 30; return cudaSuccess; }
}
#define NO_KERNEL() do { std::fprintf(stderr, "a CPU lane kernel ran in the host test\n"); std::abort(); } while (0)
namespace strata::ds4::gguf {
void iq_cpu_quant(int, const float*, int, void*) { NO_KERNEL(); }
void iq_cpu_gate_up(const IqCpu&, const uint8_t*, const uint8_t*, const void* const*, int, float* const*, int, int, float) { NO_KERNEL(); }
void iq_cpu_down(const IqCpu&, const uint8_t*, const void* const*, int, float* const*, int, int) { NO_KERNEL(); }
void mx_quant_blocks(const float*, int, int, void*, int) { NO_KERNEL(); }
void mx_rows(const uint8_t*, size_t, int, int, int, const void* const*, int, float* const*) { NO_KERNEL(); }
bool iq_cpu_fmt(int, int, int, int, IqCpu&, std::string&) { return false; }
}
namespace strata::ds4::gguf::iq {
bool supported(int) { return false; }
const char* name(int) { return "stub"; }
}
int one_iqk_ok(int) { return 0; }
int one_iqk_max_n(void) { return 0; }
size_t one_iqk_act_bytes(int) { return 0; }
void one_iqk_from_q8k(const void*, int, void*) { NO_KERNEL(); }
int one_iqk_rows(int, int, const void*, size_t, int, const void*, size_t, int, float*, size_t) { NO_KERNEL(); }
// A host build has no card: the virtual memory calls of strata::core say "not available".
namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool vmm_copy_d2d(void*, const void*, uint64_t) { return false; }
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
VmmChunk VmmRange::unmap(int64_t) { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
}
CPP

$CXX -Wall -Wextra -Werror -I "$S/src/dsv41" "$O/keep.cpp" -o "$O/keep" || fail "the build of case A"
"$O/keep" || fail "case A"

build() {   # $1 = object name; the rest = flags and the source
    local out=$1; shift
    $CXX $INC $DEF "$@" -c -o "$O/$out.o" 2> "$O/$out.err" || { grep -m10 error "$O/$out.err"; fail "the build of $out"; }
}
build main_one "$MAIN"
build one_main "$S/src/one/one_main.cpp"
build fake "$O/fake.cpp"
build stubs "$O/stubs.cpp"
build suffix "$S/src/spec/suffix_drafter.cpp"
build policy "$S/src/dsv41/compat/src/spec/draft_policy.cpp"
build io "$S/src/platform/io_priority.cpp"
build packinfo "$S/src/dsv41/ds4_packinfo.cpp"
COMMON="$O/fake.o $O/stubs.o $O/suffix.o $O/policy.o $O/io.o $O/packinfo.o"
$CXX "$O/main_one.o" "$O/one_main.o" $COMMON -o "$O/ds_one" || fail "the link of the one-loop binary"

# ---- the runs ------------------------------------------------------------------------------------------------------------------------------------------------
mkdir -p "$O/pack"
# The pack file of the fake: the facts of the loaded model. It stands over the data file (the vocabulary of the fake is 101).
printf 'vocab_size 101\nhidden_size 64\neos_token_id 1\n' > "$O/pack/ds4.txt"
printf 'mem.total_gb 64\nmem.avail_gb 60\nowner.min_avail_ram_gb 8\nowner.pin_cap_gb 8\ngpu.vram_mib 16000\ngpu.alloc_gran_mib 8\n' > "$O/pc.txt"
PAIR=$DATA/pair-msi-stealth16-a1vig-ds.txt
FACTS=$DATA/gen/ds.model-facts.txt
PROFILE=$DATA/one-profile.txt
# run <binary> <name> <env words> -- <args>; stdin = the request lines. Sets RC, OUT, ERR.
run() {
    local bin=$1 name=$2; shift 2
    local -a envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    RC=0
    env -i PATH="$PATH" TMPDIR="$O" STRATA_ONE_PROFILE="$PROFILE" STRATA_ONE_PC="$O/pc.txt" STRATA_ONE_PAIR="${PAIR_RUN:-$PAIR}" STRATA_ONE_MODEL="${FACTS_RUN-$FACTS}" "${envs[@]}" \
        timeout 120 "$O/$bin" --serve --pack "$O/pack" --max-context 4096 --eos 1 "$@" > "$O/$name.out" 2> "$O/$name.err" || RC=$?
    OUT=$(cat "$O/$name.out"); ERR=$(cat "$O/$name.err")
}
ok() { [ "$RC" = 0 ] || fail "$1: exit $RC: $(printf '%s' "$ERR" | tail -15) $(printf '%s' "$OUT" | tail -5)"; }
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }
words() { echo $*; }
tline() { printf '%s\n' "$1" | grep '^T ' | awk '{print $2}' | tr '\n' ' '; }
btline() { printf '%s\n' "$1" | grep "^BT $2 " | awk '{print $3}' | tr '\n' ' '; }
calls() { printf '%s\n' "$1" | grep '^CALLS' | tail -1; }
count() { calls "$1" | tr ' ' '\n' | grep "^$2=" | cut -d= -f2; }
dones() { printf '%s\n' "$1" | grep '^DONE\|^BDONE' | tr '\n' ' '; }
csv() { echo "$*" | tr ' ' ','; }
cyc() {   # $1 = the count of tokens of the cycle, from the token $2
    local i t=$2; for ((i = 0; i < $1; i++)); do printf '%d ' "$t"; t=$(( 20 + (t - 19) % 23 )); done
}
P1=$(csv $(cyc 60 20))
P2=$(csv $(cyc 33 31))
feed() { local l; for l in "$@"; do printf '%s\n' "$l"; sleep 0.7; done; printf 'QUIT\n'; }

# B: drafter off
run ds_one b_one -- --dspark off < <(feed "GEN 40 $P1" "GEN 12 $P2"); ok "B one"
B_ONE=$(tline "$OUT")
[ "$(words $B_ONE | wc -w)" = 52 ] || fail "B one gave '$B_ONE', not 52 tokens: $ERR"
has "$OUT" "engine=one" || fail "B: --serve did not run the ONE main (no INFO engine=one): $(printf '%s' "$OUT" | head -5)"
has "$OUT" "drafting=off" || fail "B one: the INFO line does not say drafting=off"
has "$OUT" "INFO model=fake" || fail "B one: the INFO lines of the model are not there"
[ "$(count "$ERR" verify1)/$(count "$ERR" verifies)" = "0/0" ] || fail "B one: a verify pass with no drafter: $(calls "$ERR")"

# C: context drafts
run ds_one c_one STRATA_ONE_DRAFTER=lookup -- < <(feed "GEN 40 $P1" "GEN 12 $P2"); ok "C one"
has "$OUT" "engine=one" || fail "C one: not the ONE main"
[ "$(tline "$OUT")" = "$B_ONE" ] || fail "C context drafts: one '$(tline "$OUT")' != B_ONE '$B_ONE': $ERR"
[ "$(count "$ERR" verify1)" -gt 0 ] || fail "C one made no context round: $(calls "$ERR")"
has "$ERR" '"fused_rounds":"' && ! has "$ERR" '"fused_rounds":"0"' || fail "C one: the fused path of the core did not run: $(printf '%s' "$ERR" | grep STATE | tail -1)"
run ds_one c_def -- < <(feed "GEN 40 $P1" "GEN 12 $P2"); ok "C one, the switch unset"
has "$OUT" "drafting=lookup" || fail "C switch unset: the one loop does not draft as the old loop: $(printf '%s' "$OUT" | grep INFO)"
[ "$(tline "$OUT")" = "$B_ONE" ] || fail "C switch unset: one '$(tline "$OUT")' != B_ONE '$B_ONE'"
[ "$(count "$ERR" verify1)" -gt 0 ] || fail "C switch unset made no context round: $(calls "$ERR")"
has "$ERR" '"port_lookup":"suffix"' || fail "C switch unset: the context drafts do not run on the core lookup (no port_lookup in STATE): $(printf '%s' "$ERR" | grep STATE | tail -1)"
# the round counts with no clock in them: DS4_CTXDRAFT_POLICY=0 (a user value)
run ds_one c_one0 STRATA_ONE_DRAFTER=lookup DS4_CTXDRAFT_POLICY=0 -- < <(feed "GEN 40 $P1" "GEN 12 $P2"); ok "C one, policy 0"
[ "$(count "$ERR" verify1)" -gt 0 ] || fail "C policy 0 made no context round: $(calls "$ERR")"
C0="$(count "$ERR" verify1)/$(count "$ERR" steps)"
run ds_one c_def0 DS4_CTXDRAFT_POLICY=0 -- < <(feed "GEN 40 $P1" "GEN 12 $P2"); ok "C one, the switch unset, policy 0"
[ "$(tline "$OUT")" = "$B_ONE" ] || fail "C policy 0, switch unset: one '$(tline "$OUT")' != B_ONE '$B_ONE'"
[ "$(count "$ERR" verify1)/$(count "$ERR" steps)" = "$C0" ] || fail "C policy 0, switch unset: rounds/steps $(count "$ERR" verify1)/$(count "$ERR" steps), with the switch $C0"

# D: DSpark, one conversation, the end token 1 inside a window
P=$(cyc 30 20); PD=$(csv $P)
run ds_one d_one FAKE_BLOCK=5 FAKE_EOSLEN=47 STRATA_ONE_DRAFTER=dspark -- < <(feed "GEN 40 $PD" "GEN 6 $P2"); ok "D one"
[ "$(printf '%s\n' "$OUT" | grep -c '^DONE')" = 2 ] || fail "D one: not 2 DONE lines: $OUT"
has "$(printf '%s\n' "$OUT" | grep '^DONE' | head -1)" "stop" || fail "D one: the first request did not end with stop: $(dones "$OUT")"
has "$ERR" "one-fault" && fail "D one: a fault line: $(printf '%s\n' "$ERR" | grep one-fault)"
[ "$(count "$ERR" verify1)" -gt 0 ] && [ "$(count "$ERR" specs)" = 0 ] || fail "D one: not the single-conversation DSpark round: $(calls "$ERR")"
has "$OUT" "drafting=dspark" || fail "D one: the INFO line does not say drafting=dspark"
# H05: one GEN per process so CALLS measures exactly that leg, including
# the real fused round of the one-conversation seam (no batch port).
D_REF=$(printf '%s\n' "$OUT" | awk '/^DONE /{exit} /^T /{print $2}')
# The strict hub checks at request end. Include a generation before any
# model swap, then repeat after STATE was cleared by reload and rollback.
mkdir "$O/fail-pack"
cp "$O/pack/ds4.txt" "$O/fail-pack/ds4.txt"
# The host fake omits these two CUDA readers. All other profile rows and strict checks stand.
grep -vE "^SET\|(DS4_EG_LAYER|DS4_CARD28A)\|" "$PROFILE" > "$O/strict-profile.txt"
cp "$DATA/one-alias.txt" "$O/"
env -i PATH="$PATH" TMPDIR="$O" STRATA_ONE_PROFILE="$O/strict-profile.txt" STRATA_ONE_PC="$O/pc.txt" \
    STRATA_ONE_PAIR="$PAIR" STRATA_ONE_MODEL="$FACTS" \
    FAKE_EOSLEN=47 FAKE_OBSERVE=1 FAKE_FAIL_PACK="$O/fail-pack" \
    timeout 120 python3 -IB "$D/ds_drafter_swaps.py" "$O" "$PD"
env -i PATH="$PATH" TMPDIR="$O" STRATA_ONE_PROFILE="$O/strict-profile.txt" STRATA_ONE_PC="$O/pc.txt" \
    STRATA_ONE_PAIR="$PAIR" STRATA_ONE_MODEL="$FACTS" STRATA_ONE_STRICT=1 \
    FAKE_BLOCK=5 FAKE_EOSLEN=47 FAKE_OBSERVE=1 FAKE_FAIL_PACK="$O/fail-pack" STRATA_ONE_DRAFTER=dspark \
    timeout 120 python3 -IB - "$O" "$PD" <<'PY'
import json, os, subprocess, sys
root, prompt = sys.argv[1:]
pack = root + "/pack"
cmd = [root + "/ds_one", "--serve", "--pack", pack, "--max-context", "4096", "--eos", "1", "--dspark", "on"]
reference = list(range(27, 43)) + [20, 1]

def run(bad=False, lose=False):
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, env=dict(os.environ, FAKE_BAD_ACTIVE=str(int(bad)), FAKE_LOSE_BLOCK=str(int(lose)))) as p:
        def read(command, prefix, kind=None):
            if command:
                print(command, file=p.stdin, flush=True)
            rows, states = [], []
            for line in p.stdout:
                rows.append(line.strip())
                if line.startswith("[one-core] STATE "):
                    states.append(json.loads(line.split(" ", 2)[2]))
                if line.startswith(prefix):
                    break
            else:
                raise AssertionError(rows[-12:])
            if kind:
                assert len(states) == 1, rows
                s = states[0]
                d = s["g"]["drafter"]
                assert (d["via"], d["active"], d["kind"]) == ("one", str(int(kind != "off")), kind), d
                assert s["bad"] == s["dropped"] == 0, s
                assert ("swap" in s["g"]) == command.startswith("SWAP_MODEL"), s
            print("DS strict", command.split(" 40 ")[0] or "boot", rows[-1], kind, flush=True)
            return rows

        def gen(kind):
            rows = read("GEN 40 " + prompt, "DONE ", kind)
            ids = [int(r.split()[1]) for r in rows if r.startswith("T ")]
            assert ids == reference and " stop " in rows[-1], rows
            n = rows.count("DRAFT")
            assert n == rows.count("VERIFY1") and (n > 0) == (kind == "dspark"), rows
            print("DS drafts/verify1", n, ids)

        try:
            assert any("drafting=dspark" in r for r in read("", "READY "))
            if lose:
                read("SWAP_DRAFTER on", "SWAPOK drafter=dspark kind=dspark ", "dspark")
                failure = read("SWAP_MODEL " + root + "/fail-pack", "SWAP")
                assert any("injected load failure" in r for r in failure[:-1]), failure
                assert "cannot restore drafter dspark" in failure[-1] and "rolled_back=0" in failure[-1], failure
                read("GEN 40 " + prompt, "ERR engine_unloaded")
                return
            if bad:
                rows = read("GEN 40 " + prompt, "[one-fault] ")
                assert "state drafter.active" in rows[-1] and not any(r.startswith("DONE ") for r in rows), rows
                state, = [json.loads(r.split(" ", 2)[2]) for r in rows if r.startswith("[one-core] STATE ")]
                assert state["bad"] == 1 and state["dropped"] == 0, state
                assert p.wait() == 2
                return
            for phase in ("fresh", "reload", "rollback"):
                if phase == "reload":
                    reply = read("SWAP_MODEL " + pack, "SWAP", "dspark")[-1]
                    assert reply.startswith("SWAPOK ") and "drafting=dspark" in reply, reply
                    gen("dspark")
                read("SWAP_DRAFTER off", "SWAPOK drafter=off kind=off ", "off")
                if phase == "rollback":
                    failure = read("SWAP_MODEL " + root + "/fail-pack", "SWAP")
                    assert any("injected load failure" in r for r in failure[:-1]), failure
                    assert failure[-1].startswith("SWAPERR the family spec:") and "rolled_back=1" in failure[-1], failure
                gen("off")
                refused = read("SWAP_DRAFTER dsparx", "SWAPERR unsupported_drafter")
                assert not any("drain_ms=" in r or " STATE " in r for r in refused), refused
                gen("off")
                read("SWAP_DRAFTER on", "SWAPOK drafter=dspark kind=dspark ", "dspark")
                gen("dspark")
        finally:
            if p.poll() is None:
                p.communicate("QUIT\n", timeout=10)
        assert p.returncode == 0

run()
run(bad=True)
run(lose=True)
PY
for leg in off dspark absent; do
    block=5
    args=("SWAP_DRAFTER off id=d-off")
    if [ "$leg" != off ]; then args+=("SWAP_DRAFTER dspark kind=dspark id=d-on"); fi
    if [ "$leg" = absent ]; then block=0; fi
    run ds_one "d_$leg" FAKE_BLOCK="$block" FAKE_EOSLEN=47 STRATA_ONE_DRAFTER=dspark -- --dspark on < <(feed "${args[@]}" "GEN 40 $PD")
    ok "D $leg"
    echo "D $leg $(calls "$ERR") $(dones "$OUT") $(tline "$OUT")"
    has "$OUT" "SWAPOK drafter=off kind=off id=d-off " || fail "D $leg: off reply $OUT"
    if [ "$leg" = absent ]; then
        has "$OUT" "drafting=off" && has "$OUT" "SWAPERR unsupported_drafter" || fail "D absent: missing block advertised as live: $OUT"
    elif [ "$leg" = dspark ]; then
        has "$OUT" "SWAPOK drafter=dspark kind=dspark id=d-on " || fail "D restore: $OUT"
    fi
    if [ "$leg" = dspark ]; then
        [ "$(count "$ERR" drafts)" -gt 0 ] && [ "$(count "$ERR" verify1)" -gt 0 ] || fail "D restore: $(calls "$ERR")"
    else
        [ "$(count "$ERR" drafts)" = 0 ] && [ "$(count "$ERR" verify1)" = 0 ] || fail "D $leg: $(calls "$ERR")"
    fi
    [ "$(printf '%s\n' "$OUT" | awk '/^T /{print $2}')" = "$D_REF" ] && has "$(dones "$OUT")" " stop " || fail "D $leg: tokens or finish: $OUT"
done
# C26: readable DF2P, single conversation, context backups available.
# The host fake binds no net or tap. Also try a header with the wrong hidden size.
python3 -I -B - "$O" <<'PY'
import pathlib, struct, sys
for hidden in (64, 65):
    rows = (f"cfg hidden {hidden}\ncfg vocab 101\ncfg taps 0\ncfg block 2\n"
            "cfg mask_token 1\nt w f32 1 1 0 4\n").encode()
    (pathlib.Path(sys.argv[1]) / f"{hidden}.df2").write_bytes(
        struct.pack("<4sII", b"DF2P", 1, len(rows)) + rows + bytes(4))
PY
for dim in 64 65; do
    run ds_one "df2_$dim" FAKE_BLOCK=0 FAKE_EOSLEN=47 STRATA_ONE_DRAFTER=dflash2 STRATA_ONE_DRAFTER_FILE="$O/$dim.df2" -- \
        < <(feed "GEN 40 $PD" "SWAP_DRAFTER off" "SWAP_DRAFTER dflash2 kind=dflash2" "GEN 40 $PD" "SWAP_DRAFTER on")
    ok "C26 $dim"
    echo "C26 $dim $(calls "$ERR") $(dones "$OUT") $(tline "$OUT")"
    printf '%s\n' "$OUT" | grep -E '^(INFO engine|SWAP)'
    has "$ERR" "ds4 dflash2 pack: hidden $dim," || fail "C26 missing DF2 header: $ERR"
    if [ "$dim" = 64 ]; then reason="no DFlash2 net and tap source"; else reason="cfg hidden is not the target hidden size"; fi
    has "$ERR" "$reason" || fail "C26 not exercised: $ERR"
    has "$OUT" "drafting=off" && has "$OUT" "SWAPOK drafter=off kind=off " || fail "C26 unavailable pack advertised"
    [ "$(printf '%s\n' "$OUT" | grep -c '^SWAPOK ')" = 1 ] && \
        [ "$(printf '%s\n' "$OUT" | grep -c '^SWAPERR unsupported_drafter: ')" = 2 ] || fail "C26 unavailable restore accepted"
    [ "$(count "$ERR" drafts)/$(count "$ERR" verify1)" = 0/0 ] && \
        [ "$(printf '%s\n' "$OUT" | grep -c '^DONE .* stop 0 0 ')" = 2 ] && \
        [ "$(printf '%s\n' "$OUT" | awk '/^T /{print $2}')" = "$(printf '%s\n%s' "$D_REF" "$D_REF")" ] || fail "C26 changed execution: $OUT"
done
echo "CASE C26 PASS"
# D, the mutation: without the cut of the draft window at an end token, the same run must fail (the core cannot cut a window that the model kept)
sed 's/g_no_draft != nullptr \&\& i < keep;/g_no_draft != nullptr \&\& i < 0;/' "$MAIN" > "$O/ds4_main_nocut.cpp"
cmp -s "$MAIN" "$O/ds4_main_nocut.cpp" && fail "D mutation: the line of the cut is not in $MAIN"
build main_nocut -I "$(dirname "$MAIN")" "$O/ds4_main_nocut.cpp"
$CXX "$O/main_nocut.o" "$O/one_main.o" $COMMON -o "$O/ds_nocut" || fail "the link of the mutation"
run ds_nocut d_mut FAKE_BLOCK=5 FAKE_EOSLEN=47 STRATA_ONE_DRAFTER=dspark -- < <(feed "GEN 40 $PD")
[ "$RC" != 0 ] || fail "D mutation: the run with no cut passed, so case D does not put an end token inside a window"

# E: DSpark, 2 conversations
Q0=$(csv $(cyc 30 22)); Q1=$(csv $(cyc 45 35))
run ds_one e_ref0 FAKE_BLOCK=5 STRATA_ONE_DRAFTER=dspark -- < <(feed "GEN 36 $Q0"); ok "E ref 0"; E0=$(tline "$OUT")
run ds_one e_ref1 FAKE_BLOCK=5 STRATA_ONE_DRAFTER=dspark -- < <(feed "GEN 33 $Q1"); ok "E ref 1"; E1=$(tline "$OUT")
run ds_one e_one FAKE_BLOCK=5 STRATA_ONE_DRAFTER=dspark -- --parallel 2 < <(printf 'BGEN 0 36 slot_read=1 %s\nBGEN 1 33 slot_read=1 %s\n' "$Q0" "$Q1"; sleep 2; printf 'QUIT\n'); ok "E one"
[ "$(btline "$OUT" 0)" = "$E0" ] || fail "E slot 0: '$(btline "$OUT" 0)' != '$E0': $ERR"
[ "$(btline "$OUT" 1)" = "$E1" ] || fail "E slot 1: '$(btline "$OUT" 1)' != '$E1': $ERR"
[ "$(count "$ERR" specs)" -gt 0 ] && [ "$(count "$ERR" drafts_multi)" -gt 0 ] || fail "E: no verify pass for both windows: $(calls "$ERR")"
run ds_one e_off -- --parallel 2 --dspark off < <(printf 'BGEN 0 36 slot_read=1 %s\nBGEN 1 33 slot_read=1 %s\n' "$Q0" "$Q1"; sleep 2; printf 'QUIT\n'); ok "E one, drafter off"
[ "$(btline "$OUT" 0)/$(btline "$OUT" 1)" = "$E0/$E1" ] || fail "E drafter off: '$(btline "$OUT" 0)/$(btline "$OUT" 1)'"
[ "$(count "$ERR" specs)/$(count "$ERR" verify1)" = "0/0" ] || fail "E drafter off: a verify pass: $(calls "$ERR")"

# F: reuse
R1=$(csv $B_ONE)
F1="GEN 8 $P1"
run ds_one f_first -- < <(feed "$F1"); ok "F first"
A1=$(csv $(tline "$OUT"))
F2="GEN 6 $P1,$A1,25,26"
F3="GEN 6 $P1,$A1,25,77"
run ds_one f_one -- < <(feed "$F1" "$F2" "$F3"); ok "F one"
# prompt 60: the second prompt (70 = 60 + 8 + 2) reads in place from 67 (the 60 + 7 fed rows); with pair.keep.ckpt_min_prompt 2 (Ruling AL.2), the third restores prompt-end checkpoint 69
[ "$(words $(printf '%s\n' "$OUT" | grep '^DONE' | awk '{print $NF}'))" = "0 67 69" ] || fail "F: reused counts '$(printf '%s\n' "$OUT" | grep '^DONE' | awk '{print $NF}' | tr '\n' ' ')' != 0 67 69: $OUT"
[ "$(count "$ERR" restores)" -ge 1 ] && [ "$(count "$ERR" checkpoints)" -ge 1 ] || fail "F: expected checkpoint and restore with pair.keep.ckpt_min_prompt 2: $(calls "$ERR")"

# K: the restore point of the request (tail=<pos>; the launcher sends it for DeepSeek, STRATA_DS4_RESTORE_TAIL). With C1 multi-checkpoint list (ckpt_slots 7), both prompt-end and tail=40 are kept.
T1=$(csv $(cyc 60 20))
T2=$(csv $(cyc 50 20) 77 78 79 80 81 82)   # the first 50 tokens of T1, then other tokens: it cannot continue the conversation
run ds_one k_fresh -- --dspark off < <(feed "GEN 6 $T2"); ok "K fresh"; K_FRESH=$(tline "$OUT")
run ds_one k_one -- --dspark off < <(feed "GEN 6 tail=40 $T1" "GEN 6 $T2"); ok "K one"
[ "$(words $(printf '%s\n' "$OUT" | grep '^DONE' | awk '{print $NF}'))" = "0 40" ] || fail "K: reused counts '$(printf '%s\n' "$OUT" | grep '^DONE' | awk '{print $NF}' | tr '\n' ' ')' != 0 40 (the restore point tail=40): $(calls "$ERR")"
[ "$(tline "$OUT" | awk '{for (i = NF - 5; i <= NF; i++) printf "%s ", $i}')" = "$K_FRESH" ] || fail "K: after the restore '$(tline "$OUT")' does not end with the fresh read '$K_FRESH'"
# K, the guard: a single-slot pair (ckpt_slots 1) with a prompt-end checkpoint keeps only prompt-end (Inkling2, Qwen4: no change); the tail key then does nothing
{ grep -v '^pair.keep.ckpt_' "$PAIR"; printf 'pair.keep.ckpt_min_prompt 16\npair.keep.ckpt_slots 1\n'; } > "$O/pair_ck.txt"
PAIR_RUN="$O/pair_ck.txt" run ds_one k_ck -- --dspark off < <(feed "GEN 6 tail=40 $T1" "GEN 6 $T2"); ok "K with a single-slot prompt-end checkpoint row"
[ "$(words $(printf '%s\n' "$OUT" | grep '^DONE' | awk '{print $NF}'))" = "0 0" ] || fail "K guard: reused counts '$(printf '%s\n' "$OUT" | grep '^DONE' | awk '{print $NF}' | tr '\n' ' ')' != 0 0 (the single prompt-end checkpoint at 59 is after the common 50)"

# L: the restore point INSIDE one read run (ESC-DS-RESTORE). The one loop asks the family (save_inside). L1: the 2 lines of case K.
reused() { words $(printf '%s\n' "$1" | grep '^DONE' | awk '{print $NF}'); }
run ds_one l_one -- --dspark off < <(feed "GEN 6 tail=40 $T1" "GEN 6 $T2"); ok "L one"
L_ONE=$(tline "$OUT")
[ "$(reused "$OUT")" = "0 40" ] || fail "L1: reused counts '$(reused "$OUT")' != 0 40: $(calls "$ERR")"
[ "$(count "$ERR" marks)" -ge 1 ] && [ "$(count "$ERR" restores)" = 1 ] && [ "$(count "$ERR" checkpoints)" -ge 1 ] || fail "L1: expected marks>=1 restores=1 checkpoints>=1, got $(calls "$ERR")"
# L2: the family declines (marks_inside false): the read stops at the point, as case K did before this change
run ds_one l_off STRATA_DS4_MARKS_INSIDE=0 -- --dspark off < <(feed "GEN 6 tail=40 $T1" "GEN 6 $T2"); ok "L one, the family declines"
[ "$(reused "$OUT")" = "0 40" ] || fail "L2: reused counts '$(reused "$OUT")' != 0 40: $(calls "$ERR")"
[ "$(tline "$OUT")" = "$L_ONE" ] || fail "L2: one '$(tline "$OUT")' != L_ONE '$L_ONE'"
[ "$(count "$ERR" checkpoints)" -ge 1 ] && [ "$(count "$ERR" restores)" = 1 ] && [ "$(count "$ERR" marks)" = 0 ] || fail "L2: not checkpoints>=1, 1 restore and no feed_marks: $(calls "$ERR")"

# G: refusals (exit 2 and the name, before the first request)
refused() {   # $1 = the name in the fault line; the rest: env words -- args
    local name=$1; shift
    run ds_one g "$@" < /dev/null
    [ "$RC" = 2 ] && has "$ERR" "$name" || fail "G $name: exit $RC: $(printf '%s' "$ERR" | grep -m3 'one-fault')"
}
# FIX-DSINK item 2: STRATA_DS4_SLOT_KEEP=1 and STRATA_ONE_PFX_DISK now bind DeepSeek ParkPort cleanly (exit 0)
run ds_one g_keep STRATA_DS4_SLOT_KEEP=1 -- < /dev/null; ok "G STRATA_DS4_SLOT_KEEP=1 accepted"
run ds_one g_disk STRATA_ONE_PFX_DISK="$O/conv" -- < /dev/null; ok "G STRATA_ONE_PFX_DISK accepted"
refused STRATA_DS4_REUSE STRATA_DS4_REUSE=0 --
refused STRATA_DS4_READ_PIECES STRATA_DS4_READ_PIECES=1 --
refused DS4_ILV_ROLL DS4_ILV_ROLL=1 --
refused STRATA_ONE_SCHED STRATA_ONE_SCHED=ser --
refused "--vision on" -- --vision on
refused --vision-resident -- --vision-resident
FACTS_RUN="" refused STRATA_ONE_MODEL --
grep -v '^pair.serve.seed ' "$PAIR" > "$O/pair_noseed.txt"; PAIR_RUN="$O/pair_noseed.txt" refused pair.serve.seed --
grep -v '^reserve.m_forest_cap ' "$FACTS" > "$O/facts_nocap.txt"; FACTS_RUN="$O/facts_nocap.txt" refused m.reserve.m_forest_cap --
{ cat "$PAIR"; printf 'pair.serve.anti_loop 1\n'; } > "$O/pair_loop.txt"; PAIR_RUN="$O/pair_loop.txt" refused pair.serve.anti_loop --
run ds_one g_dr FAKE_BLOCK=5 STRATA_ONE_DRAFTER=dspark -- --dspark off < /dev/null
[ "$RC" = 2 ] || fail "G STRATA_ONE_DRAFTER=dspark with --dspark off: exit $RC: $ERR"
refused "STRATA_ONE_DRAFTER=lookup conflicts with --dspark off" STRATA_ONE_DRAFTER=lookup -- --dspark off

# H: the data files
( cd "$DATA" && sha256sum --quiet -c DATA.SHA256 ) || fail "H DATA.SHA256 does not match the data files"
block=$(sed -n '/^# ---- E5 D-LOOP/,$p' "$PAIR")
[ "$(awk '$1 == "pair.keep.ckpt_min_prompt" { print $2; exit }' "$PAIR")" = 2 ] || fail "H pair.keep.ckpt_min_prompt must be 2 (Ruling AL.2)"
[ "$(awk '$1 == "pair.keep.ckpt_slots" { print $2; exit }' "$PAIR")" = 7 ] || fail "H pair.keep.ckpt_slots must be 7 (Ruling AL.2)"
for k in pair.serve.seed pair.serve.read_chunk pair.sched.keep pair.draft.max_draft pair.draft.head_tree pair.draft.head_fused pair.draft.forest; do
    [ "$(grep -c "^$k " "$PAIR")" = 1 ] || fail "H the row $k does not stand one time in the DeepSeek pair file"
    n=${k##*.}; [ "$n" = keep ] && n=sched.keep
    printf '%s\n' "$block" | grep -q "^# .*\b$n\b" || fail "H the row $k has no source comment in the D-LOOP block"
done
# Reading slots share the step budget (one_serve_step.hpp:273-278). Cover all readers of each DeepSeek rung
# together, plus the independent O-12.4 floor below. A split makes each piece compute its own last rows
# because the core sets after to 0 (M3 deferred, FABLE-DSREAD-M3-1335, D-FAM DSREAD cancel).
DSFACTS=${ONE_DLOOP_DSFACTS:-$S/../tools/one/emu/opt/facts/ds.facts.json}
[ -f "$DSFACTS" ] || fail "H the DeepSeek rung data $DSFACTS does not exist"
RCHUNK=$(awk '$1 == "pair.serve.read_chunk" { print $2; exit }' "$PAIR")
python3 - "$DSFACTS" "$RCHUNK" <<'PYTHON' || fail "H DeepSeek read budget check failed for $DSFACTS"
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as facts:
        data = json.load(facts)
    chunk = int(sys.argv[2])
except (OSError, ValueError) as error:
    sys.exit(str(error))

dims = data.get("dims") if isinstance(data, dict) else None
if not isinstance(dims, dict) or not dims:
    sys.exit("expected a nonempty dims object")
for name, rung in dims.items():
    if not isinstance(rung, dict):
        sys.exit(f"{name}: expected a rung object")
    for key in ("ctx", "sessions"):
        if type(rung.get(key)) is not int or rung[key] <= 0:
            sys.exit(f"{name}: expected a positive integer {key}")
    required = rung["sessions"] * rung["ctx"]
    if chunk < required:
        sys.exit(f"{name}: pair.serve.read_chunk ({chunk}) must be >= sessions * ctx "
                 f"({rung['sessions']} * {rung['ctx']} = {required})")
PYTHON
[ "$RCHUNK" -ge 409600 ] || fail "H pair.serve.read_chunk ($RCHUNK) must be >= 409600 (the O-12.4 floor: the 400K rung, so each prompt is one m.feed call: YOCO layer-skipping on 111K (PREFAULT-gates Fault 6) and the bit-exact 400K read (S1 s1a fin-s1a-ds-ctx400k run-3 != run-1 at 131072))"
[ "$(grep -c '^reserve.m_forest_cap ' "$FACTS")" = 1 ] || fail "H reserve.m_forest_cap does not stand one time in the DeepSeek facts"

# I: B-4: a PC data file with the boot reserve row. The reserve of the one main comes from the data row, not from a name that the hub published.
{ cat "$O/pc.txt"; printf 'gpu.reserve_boot_mib 96\n'; } > "$O/pc_boot.txt"
envl() { printf '%s\n' "$1" | grep '^ENV ' | grep -v '^ENV STRATA_ONE_RESERVE_MIB='; }
resv() { printf '%s\n' "$1" | grep -o '"reserve":{[^}]*}' | tail -1; }
run ds_one i_one STRATA_ONE_PC="$O/pc_boot.txt" -- < <(feed "GEN 12 $P2"); ok "I one"
I_ENV=$(envl "$ERR")
has "$I_ENV" "ENV DS4_CTXDRAFT_POLICY=1" || fail "I one: no DS4_ name of the profile in the environment of the model: $I_ENV"
has "$ERR" '"src":"user"' && fail "I the one main read a name of the hub as a user row: $(printf '%s\n' "$ERR" | grep -m4 '"src":"user"' | cut -c1-200)"
has "$(resv "$ERR")" '"src":"auto:pc.gpu.reserve_boot_mib"' || fail "I the reserve of the one main is not the data row: $(resv "$ERR")"
has "$(resv "$ERR")" '"reserve_mib":"96"' || fail "I the reserve of the one main is not 96 MiB: $(resv "$ERR")"
run ds_one i_user STRATA_ONE_PC="$O/pc_boot.txt" STRATA_ONE_RESERVE_MIB=300 DS4_CTXDRAFT_MAX=5 -- < <(feed "GEN 12 $P2"); ok "I user values"
has "$(resv "$ERR")" '"src":"user"' && has "$(resv "$ERR")" '"reserve_mib":"300"' || fail "I a user reserve is lost: $(resv "$ERR")"
[ "$(printf '%s\n' "$ERR" | grep -c '"name":"DS4_CTXDRAFT_MAX","val":"5","tier":1,"class":"A","src":"user"')" = 2 ] || fail "I the user value DS4_CTXDRAFT_MAX=5 is not a user row in both resolves: $(printf '%s\n' "$ERR" | grep 'DS4_CTXDRAFT_MAX' | cut -c1-200)"

echo "PASS D-LOOP"
