#!/bin/bash
# D-FAM.sh - E5 unit D-FAM: host test of engine/src/dsv41/ds4_family.hpp, the DeepSeek family of the ONE engine. ASD-STE100.
# Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 6 row D-FAM; form of engine/tests/one/e4/Q-FAM.sh (the real one_main.cpp with ONE family).
# Needs g++ only (no CUDA, no model, no box). The model is a fake of strata::ds4::Model: the test defines the methods of ds4_model.hpp that the family calls.
# Each rule of the fake copies the real code; the line of the source stands beside it (paths under engine/src/dsv41, commit e0ddfea).
# Cases:
#   A (unit): the port calls; accepts; open and spec; slots; step (which model call each batch form gets, the contract faults); verify and commit;
#      save and restore; the DSpark drafter behind the drafter port.
#   B (MAIN, the real src/one/one_main.cpp + this family + the fake): --check, a removed row, serve runs of 1 and 2 conversations, reuse and checkpoint,
#      and the drafter on (added by a test seam): the output with drafts is the output without drafts, and each conversation holds exactly its tokens.
#   C (source rules): no environment read, no optional port call that DeepSeek declines, no second sampler, scheduler or KV pool.
# It prints PASS D-FAM and exits 0, or it prints the failed check and exits 1. Run from any folder in WSL or Linux.
# ONE_DFAM_SRC (default src/dsv41/ds4_family.hpp): the file under test; a path that does not exist gives the failing-first run.
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
SRC=${ONE_DFAM_SRC:-$S/src/dsv41/ds4_family.hpp}
O=${TMPDIR:-/tmp}/d_fam_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
F="-std=c++17 -Wall -Wextra -Werror -pthread"
INC="-I $S/src/one -I $S/src -I $S/src/dsv41 -I $S/include"
fail() { echo "FAIL D-FAM: $*"; exit 1; }

[ -f "$SRC" ] || fail "$SRC does not exist"

# C: the private serve queue and slot format stay in archive/retire.
for header in ds4_evt.hpp ds4_slotmeta.hpp; do
    path="$S/src/dsv41/$header"
    [ ! -e "$path" ] && [ ! -L "$path" ] || fail "C retired header in active sources: $header"
done

# ---- the fake model ------------------------------------------------------------------------------------------------------------------------------------------
cat > "$O/fake.hpp" <<'CPP'
#pragma once
#include <atomic>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>
#include DFAM_HDR

static const int kV = 101;   // the vocabulary of the fake; 100 is the end token, which the fake never picks

struct FConv { std::vector<int> toks; long long ck = -1; std::vector<int> ck_toks; };
struct FWin { int seq = 0; int r0 = 0; int n = 0; long long p0 = 0; bool open = false; };
struct Fake {
    int seqs = 2, bound = 0, block = 7;
    long long max_ctx = 256;
    std::vector<FConv> c = std::vector<FConv>(8);
    std::vector<std::vector<int>> rows;   // for each logits row of the last call: the tokens of its conversation up to that row
    int n_logits = 0, fed_n = 0, pen_n = 0;
    std::vector<FWin> win;
    std::vector<int> mrows, forced;
    int steps = 0, feeds = 0, multis = 0, specs = 0, verifies = 0, picks = 0, drafts = 0, drafts_multi = 0, resets = 0, loads = 0, profiles = 0, unloads = 0;
    int restores = 0, checkpoints = 0, last_multi = 0, last_spec_rows = 0;
    int lie = 0;            // 1: sample_multi gives a token that is not the pick (the guard of commit must see it)
    bool can_multi = true;
    bool fault_multi = false;   // FIX-DSSAMPLE: step_multi gives a request fault (ds4_req_fault.hpp kRequestFaultTag)
    int reads = 0;          // FIX-DSSAMPLE: the calls of logits() (a read of the logits rows to the host)
    int nan_row = -1;       // FIX-DSSAMPLE r2: logits() puts a NaN into this row of the last call (-1: none)
    int good = -1;          // the count of right drafts; -1: the length of the conversation mod 9
    int cap = 4;            // marks_cap (ds4_model.cu:8720: 4 by default)
    bool inside = true;     // what marks_inside says for a point inside the read
    int fed_marks = 0;      // the count of feed_marks calls
    long long mark_at = -1; // the last point that feed_marks kept
    // DSREAD: what each feed() call got (n, after) and the rows its upper layers skip, by the rule of forward_chunks (ds4_model.cu:14823-14825)
    std::vector<std::pair<int, int>> feed_log;
    std::vector<std::pair<long long, int>> skip_log;   // (the position of the piece, its skipped rows)
    int yoco_keep = 300;    // rows kept through every layer (ds4_model.cu:14755; the model computes it from the layers)
    std::string last_load, last_profile;
    std::function<void()> on_load, on_unload;   // HS-4 fix: a test books the card and the pin ledger at a load and gives them back at an unload, as the real model does (e2/SWAP-DS4.sh)
};
static std::map<const strata::ds4::Model*, Fake>& fakes() { static std::map<const strata::ds4::Model*, Fake> m; return m; }

static int next_of(const std::vector<int>& t) {
    const long long L = (long long) t.size(), last = t[(size_t) L - 1], prev = L >= 2 ? t[(size_t) L - 2] : 0;
    return (int) ((last * 31 + L * 7 + prev * 13) % (kV - 1));
}

struct strata::ds4::Model::Impl {};
namespace strata::ds4 {
Model::Model() : p_(new Impl) { fakes()[this] = Fake(); }   // a new model on the stack can have the address of an old one
Model::~Model() = default;
static Fake& F(const Model* m) { return fakes()[m]; }
static FConv& conv(Fake& f) { return f.c[(size_t) f.bound]; }
static void put(Fake& f, FConv& q, int tok) { q.toks.push_back(tok); (void) f; }

bool Model::load(const Options& o, std::string& err) {   // ds4_model.cu:3103
    Fake& f = F(this);
    ++f.loads;
    f.last_load = o.pack;
    f.last_profile = o.profile;
    if (o.pack == "bad") { err = "no pack"; return false; }
    if (f.on_load) f.on_load();
    return true;
}
void Model::unload() { Fake& f = F(this); ++f.unloads; if (f.on_unload) f.on_unload(); }   // HS-4: the family unloads at its close
int64_t Model::max_context() const { return F(this).max_ctx; }
int Model::vocab() const { return kV; }
int Model::seq_count() const { return F(this).seqs; }          // ds4_model.cu:8610
void Model::seq_bind(int s) {                                  // ds4_model.cu:8656 (no --parallel: nothing)
    Fake& f = F(this);
    if (f.seqs > 1 && s >= 0 && s < f.seqs) f.bound = s;
}
int64_t Model::seq_pos(int s) const {                          // ds4_model.cu:8663
    Fake& f = F(this);
    return (int64_t) f.c[(size_t) (f.seqs > 1 ? s : f.bound)].toks.size();
}
void Model::reset() {                                          // ds4_model.cu:8668: the position and the checkpoints go
    Fake& f = F(this);
    ++f.resets;
    conv(f) = FConv();
}
void Model::checkpoint(int) {                                  // ds4_model.cu:8693
    Fake& f = F(this);
    ++f.checkpoints;
    conv(f).ck = (long long) conv(f).toks.size();
    conv(f).ck_toks = conv(f).toks;
}
void Model::mark(bool) { checkpoint(0); }
void Model::pin() {}
int64_t Model::restorable(int64_t limit) const {               // ds4_model.cu:8764
    Fake& f = F(this);
    const FConv& q = f.c[(size_t) f.bound];
    return (q.ck >= 0 && q.ck <= limit && q.ck <= (long long) q.toks.size()) ? q.ck : -1;
}
bool Model::restore(int64_t limit) {                           // ds4_model.cu:8800
    if (restorable(limit) < 0) return false;
    Fake& f = F(this);
    ++f.restores;
    conv(f).toks = conv(f).ck_toks;
    return true;
}
size_t Model::check_bytes() const { return 1234; }             // ds4_model.cu:8794
std::vector<KvSource> Model::kv_sources() const {              // ds4_model.cu:4312
    return std::vector<KvSource>{KvSource{2, 10, 6}, KvSource{4, 8, 0}};
}
bool Model::step(int token, bool logits, std::string&) {       // ds4_model.cu:14579
    Fake& f = F(this);
    ++f.steps;
    put(f, conv(f), token);
    f.rows.clear();
    f.n_logits = logits ? 1 : 0;
    if (logits) f.rows.push_back(conv(f).toks);
    return true;
}
bool Model::feed(const int* tokens, int n, int logits_rows, std::string&, int after) {   // ds4_model.cu:19897, :15831: the last logits_rows rows get logits
    Fake& f = F(this);
    ++f.feeds;
    f.feed_log.push_back({n, after});
    {   // the skip of forward_chunks, copied: skip = min(n - 1, n + after - keep); used only from 1024 rows (kYocoMin, ds4_model.cu:1197)
        const int skip = std::min(n - 1, n + after - f.yoco_keep);
        f.skip_log.push_back({(long long) conv(f).toks.size(), skip >= 1024 ? skip : 0});
    }
    f.rows.clear();
    for (int i = 0; i < n; ++i) {
        put(f, conv(f), tokens[i]);
        if (i >= n - logits_rows) f.rows.push_back(conv(f).toks);
    }
    f.n_logits = logits_rows;
    f.fed_n = n;
    return true;
}
int Model::fed() const { return F(this).fed_n; }
bool Model::cancelled() const { return false; }
bool Model::logits(std::vector<float>& out) {                  // ds4_model.cu:19799: max(1, n_logits) rows of vocab floats
    Fake& f = F(this);
    ++f.reads;
    const int n = f.n_logits > 0 ? f.n_logits : 1;
    out.assign((size_t) n * kV, 0.0f);
    for (int i = 0; i < f.n_logits; ++i) out[(size_t) i * kV + (size_t) next_of(f.rows[(size_t) i])] = 1.0f;
    if (f.nan_row >= 0 && f.nan_row < f.n_logits) out[(size_t) f.nan_row * kV] = std::nanf("");
    return true;
}
// ds4_model.cu:19511-19590 (step_runs): no --parallel is an error; distinct conversations; at most 16 rows (ds4_kernels.cuh:18)
static bool run_rows(Fake& f, const int* seqs, const int* const* toks, const int* lens, int n, bool spec, std::string& err) {
    if (f.seqs == 1) { err = "one conversation (no --parallel)"; return false; }
    int T = 0;
    for (int i = 0; i < n; ++i) T += lens[i] > 0 ? lens[i] : 17;
    if (n < 1 || T > 16) { err = "a multi step of too many rows"; return false; }
    if (spec && (f.block == 0 || n > f.seqs)) { err = "a multi step's verify windows without their backups"; return false; }
    for (int i = 0; i < n; ++i)
        for (int u = 0; u < i; ++u)
            if (seqs[u] == seqs[i]) { err = "a conversation twice in a multi step"; return false; }
    f.rows.clear(); f.mrows.clear(); f.win.clear();
    for (int i = 0; i < n; ++i) {
        FConv& q = f.c[(size_t) seqs[i]];
        f.win.push_back(FWin{seqs[i], (int) f.rows.size(), lens[i], (long long) q.toks.size(), spec});
        for (int j = 0; j < lens[i]; ++j) {
            put(f, q, toks[i][j]);
            f.rows.push_back(q.toks);
            f.mrows.push_back(seqs[i]);
        }
    }
    f.n_logits = T;
    return true;
}
bool Model::step_multi(const int* seqs, const int* tokens, int n, std::string& err) {   // ds4_model.cu:19485
    Fake& f = F(this);
    ++f.multis;
    f.last_multi = n;
    if (f.fault_multi) { err = "request fault: lost read"; return false; }
    std::vector<const int*> tp((size_t) n);
    std::vector<int> lens((size_t) n, 1);
    for (int i = 0; i < n; ++i) tp[(size_t) i] = tokens + i;
    return run_rows(f, seqs, tp.data(), lens.data(), n, false, err);
}
bool Model::step_multi_spec(const int* seqs, const int* const* toks, const int* lens, int n, std::string& err) {   // ds4_model.cu:19511
    Fake& f = F(this);
    ++f.specs;
    f.last_spec_rows = 0;
    for (int i = 0; i < n; ++i) f.last_spec_rows += lens[i];
    return run_rows(f, seqs, toks, lens, n, true, err);
}
void Model::set_penalties(int last_n, float repeat, float freq, float present) {   // ds4_model.cu:20005
    F(this).pen_n = (last_n > 0 && (repeat != 1.0f || freq != 0.0f || present != 0.0f)) ? last_n : 0;
}
int Model::sample_multi(int row, float temperature, float, int, float, uint64_t, uint64_t) {   // ds4_model.cu:19774
    Fake& f = F(this);
    ++f.picks;
    if (row < 0 || row >= (int) f.mrows.size() || row >= f.n_logits || temperature > 0.0f || f.pen_n != 0) return -1;
    const int t = next_of(f.rows[(size_t) row]);      // the greedy rule: the larger value, on a tie the lower index (ds4_model.cu:1584)
    return f.lie != 0 ? (t + 1) % (kV - 1) : t;
}
// ds4_model.cu:19641 (verify_multi) and :19733 (rollback_run): the rows up to the first draft that is not the pick stay, plus one
bool Model::verify_multi(int i, const std::vector<int>& drafts, float temperature, float, int, float, uint64_t, uint64_t, int& accepted, int& next, std::string& err) {
    Fake& f = F(this);
    ++f.verifies;
    if (i < 0 || i >= (int) f.win.size() || !f.win[(size_t) i].open) { err = "verify_multi: no verify window"; return false; }
    FWin& r = f.win[(size_t) i];
    const int n = r.n - 1;
    if ((int) drafts.size() < n || temperature > 0.0f || f.pen_n != 0) { err = "verify_multi: bad drafts"; return false; }
    r.open = false;
    f.forced = drafts;
    int m = 0;
    while (m < n && next_of(f.rows[(size_t) (r.r0 + m)]) == drafts[(size_t) m]) ++m;
    next = next_of(f.rows[(size_t) (r.r0 + m)]);
    f.c[(size_t) r.seq].toks.resize((size_t) (r.p0 + m + 1));
    accepted = m;
    return true;
}
int Model::verify_max() const { return 16; }                   // ds4_model.cu:20073 (kWin)
int Model::draft_block() const { return F(this).block; }
static void draft_of(Fake& f, const FConv& q, int y, std::vector<int>& d, std::vector<float>& c) {
    std::vector<int> t = q.toks;
    const int good = f.good >= 0 ? f.good : (int) (t.size() % 9);
    t.push_back(y);
    d.clear(); c.clear();
    for (int k = 0; k < f.block; ++k) {
        const int right = next_of(t);
        d.push_back(k < good ? right : (right + 1) % (kV - 1));
        c.push_back(0.9f - 0.01f * (float) k);
        t.push_back(right);
    }
}
bool Model::draft(int y, std::vector<int>& drafts, std::vector<float>& conf, std::string&, float, float, int, float, uint64_t, uint64_t) {   // ds4_model.cu:13974
    Fake& f = F(this);
    ++f.drafts;
    draft_of(f, conv(f), y, drafts, conf);
    return true;
}
bool Model::can_draft_multi(const int*, int n) const {         // ds4_model.cu:14165: 2 or more conversations (the fake lets 8 pass)
    Fake& f = F(this);
    return f.can_multi && n >= 2 && f.seqs >= 2 && f.block > 0;
}
bool Model::draft_multi(const int* seqs, const int* ys, int n, std::vector<std::vector<int>>& d, std::vector<std::vector<float>>& c, std::string& err) {   // ds4_model.cu:14176
    Fake& f = F(this);
    ++f.drafts_multi;
    if (!can_draft_multi(seqs, n)) { err = "draft_multi: these conversations do not draft in one pass"; return false; }
    d.assign((size_t) n, {}); c.assign((size_t) n, {});
    for (int i = 0; i < n; ++i) draft_of(f, f.c[(size_t) seqs[i]], ys[i], d[(size_t) i], c[(size_t) i]);
    return true;
}
void Model::save_profile() const { ++F(this).profiles; }
int Model::marks_cap() const { return F(this).cap; }
bool Model::marks_inside(int n, const std::vector<int64_t>& rel) const {   // ds4_model.cu:19968, with no cost rule
    return F(this).inside && !rel.empty() && rel.front() > 0 && rel.back() < n - 1;
}
bool Model::feed_marks(const int* tokens, int n, int logits_rows, int, const std::vector<std::pair<int64_t, bool>>& inner, std::string&) {   // ds4_model.cu:19932
    Fake& f = F(this);
    ++f.fed_marks;
    f.rows.clear();
    for (int i = 0; i < n; ++i) {
        if (!inner.empty() && (long long) conv(f).toks.size() == inner.front().first) {   // the state at the point is kept
            f.mark_at = conv(f).ck = inner.front().first;
            conv(f).ck_toks = conv(f).toks;
        } else if (inner.empty() && i == n - 1) {   // ds4_model.cu:17892: empty inner delegates to feed_mark (ck before last token)
            f.mark_at = conv(f).ck = (long long) conv(f).toks.size();
            conv(f).ck_toks = conv(f).toks;
        }
        put(f, conv(f), tokens[i]);
        if (i >= n - logits_rows) f.rows.push_back(conv(f).toks);
    }
    f.n_logits = logits_rows;
    f.fed_n = n;
    return true;
}
}  // namespace strata::ds4
CPP

# ---- case A: the unit test ------------------------------------------------------------------------------------------------------------------------------------
cat > "$O/famtest.cpp" <<'CPP'
#include "fake.hpp"
#include "core/one_serve_draft.hpp"
#include "core/one_serve_keep.hpp"
#include "core/one_session_mem.hpp"
#include <cstring>
static int bad = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL D-FAM A: %s (line %d)\n", msg, __LINE__); ++bad; } } while (0)
static std::string slurp(std::FILE* f) { std::rewind(f); std::string s; char b[512]; size_t n; while ((n = std::fread(b, 1, sizeof b, f)) > 0) s.append(b, n); return s; }
static strata_one_facts facts(std::initializer_list<std::pair<const char*, const char*>> kv) {
    strata_one_facts f; std::memset(&f, 0, sizeof f);
    for (const auto& p : kv) strata_one_set(&f, p.first, p.second);
    return f;
}
static strata_fam_row row(int slot, long long pos, int tok, int want, int verify = 0, int embed = 0) {
    strata_fam_row r; std::memset(&r, 0, sizeof r); r.slot = slot; r.pos = pos; r.tok = tok; r.want_logits = want; r.verify = verify; r.embed_row1 = embed; return r;
}
static int run(strata_family* f, const std::vector<strata_fam_row>& v, strata_fam_out* out, int n_pass = 1) {
    strata_fam_batch b; std::memset(&b, 0, sizeof b); b.n = (int) v.size(); b.rows = v.data(); b.n_pass = n_pass; b.want_taps = 1;
    return f->step(f, &b, out);
}
static int argmax(const strata_fam_out& o, int k) {
    int best = 0;
    for (int i = 1; i < kV; ++i) if (o.logits[(size_t) k * kV + i] > o.logits[(size_t) k * kV + best]) best = i;
    return best;
}
static std::vector<int> plus(std::vector<int> t, std::initializer_list<int> more) { t.insert(t.end(), more); return t; }

int main() {
    std::FILE* lg = std::tmpfile();
    strata::ds4::Model m;
    Fake& k = fakes()[&m];
    ds4_family::Cfg c;
    c.model = &m; c.opts.pack = "the-pack"; c.log = lg;
    ds4_family::Family fam(c);
    strata_family* f = fam.port();
    // 1. the port
    CHECK(strata_fam_valid(f) == 1, "each required call is set");
    CHECK(f->experts == nullptr && f->fused_step == nullptr && f->kv_pos_bytes == nullptr && f->serve_bind == nullptr, "the calls that DeepSeek declines are NULL");
    CHECK(f->chain_head == nullptr && f->chain_observe == nullptr && f->chain_catch_up == nullptr, "DeepSeek has no chain call");
    // 2. accepts
    char why[300] = "";
    strata_one_facts ok = facts({{"m.head_dim", "512"}, {"m.index_head_dim", "128"}, {"m.vocab", "101"}});
    {
        int n = -1;
        CHECK(f->open(f, nullptr, why, sizeof why) == -1 && k.loads == 0, "open before accepts is refused");
        {   // HS-4: the core calls spec before open (one_main.cpp:432, :548), so spec loads a model that is not loaded; a load that fails gives NULL and leaves nothing loaded
            ds4_family::Cfg cb; strata::ds4::Model mb; Fake& kb = fakes()[&mb];
            cb.model = &mb; cb.opts.pack = "bad"; cb.log = lg;
            ds4_family::Family fb(cb);
            CHECK(fb.port()->spec(fb.port(), &n) == nullptr && n == 0 && kb.loads == 1 && kb.unloads == 1 && !fb.loaded(), "spec: a model that does not load gives NULL and is unloaded again");
        }
    }
    CHECK(f->accepts(f, &ok, why, sizeof why) == 0, "the DeepSeek facts are accepted");
    struct Bad { strata_one_facts x; const char* name; };
    Bad bads[] = {
        {facts({{"m.index_head_dim", "128"}, {"m.vocab", "101"}}), "m.head_dim"},
        {facts({{"m.head_dim", "512"}, {"m.vocab", "101"}}), "m.index_head_dim"},
        {facts({{"m.head_dim", "256"}, {"m.index_head_dim", "128"}, {"m.vocab", "101"}}), "m.head_dim"},
        {facts({{"m.head_dim", "512"}, {"m.index_head_dim", "64"}, {"m.vocab", "101"}}), "m.index_head_dim"},
        {facts({{"m.head_dim", "512"}, {"m.index_head_dim", "128"}}), "m.vocab"}};
    for (Bad& b : bads) {
        why[0] = '\0';
        CHECK(f->accepts(f, &b.x, why, sizeof why) != 0 && std::string(why).find(b.name) != std::string::npos, "a missing or different row is refused with its name");
    }
    {   // m.vocab_unpadded is the width of one logits row when it is there (one_main.cpp): the model must have that width
        strata_one_facts x = facts({{"m.head_dim", "512"}, {"m.index_head_dim", "128"}, {"m.vocab", "128"}, {"m.vocab_unpadded", "100"}});
        CHECK(f->accepts(f, &x, why, sizeof why) == 0, "the padded facts are accepted");
        why[0] = '\0';
        CHECK(f->open(f, nullptr, why, sizeof why) == -1 && std::string(why).find("m.vocab") != std::string::npos, "a vocabulary that is not the model vocabulary is refused at open");
        CHECK(k.loads == 1 && k.unloads == 1, "a refused open unloads the model that it loaded (HS-4: a failure path leaves nothing loaded)");
    }
    CHECK(f->accepts(f, &ok, why, sizeof why) == 0, "accepted again");
    CHECK(f->open(f, nullptr, why, sizeof why) == 0 && k.loads == 2 && k.last_load == "the-pack", "open loads the model again with the options (the refused open had unloaded it)");
    CHECK(f->open(f, nullptr, why, sizeof why) == 0 && k.loads == 2, "a loaded model is not loaded again");
    // 3. spec
    int n = 0;
    const strata_fam_state* sp = f->spec(f, &n);
    CHECK(sp != nullptr && n == 3, "3 state kinds");
    if (sp != nullptr && n == 3) {
        CHECK(std::string(sp[0].name) == "window_and_groups" && sp[0].bytes_slot == 1234 && sp[0].rollback == STRATA_FAM_RB_RING_BACKUP && sp[0].in_image == 0, "the rings");
        // 256 positions: source 1 (ratio 2) 128 rows x 16 bytes, source 2 (ratio 4) 64 rows x 8 bytes
        CHECK(std::string(sp[1].name) == "compressed_kv" && sp[1].bytes_slot == 128 * 16 + 64 * 8 && sp[1].rollback == STRATA_FAM_RB_LENGTH && sp[1].in_image == 0, "the KV bytes");
        CHECK(std::string(sp[2].name) == "checkpoint_tag" && sp[2].bytes_slot == 8 && sp[2].in_image == 1, "the tag is the image");
    }
    strata::one::MemState ms;
    std::string mw;
    CHECK(strata::one::mem_state_from_spec(f, &ms, &mw) && ms.image_b == 8, "the core takes the spec rows");
    // 4. slots
    f->max_ctx = 256;
    CHECK(f->slot_open(f, 0) == 0 && f->slot_open(f, 1) == 0, "2 conversations, 2 slots");
    CHECK(f->slot_open(f, 2) == -1 && f->slot_open(f, -1) == -1, "a slot that is not a conversation is refused");
    f->max_ctx = 257;
    CHECK(f->slot_open(f, 0) == -1, "a core context above the model context is refused");
    f->max_ctx = 256;
    CHECK(f->slot_open(f, 0) == 0, "open again");
    // 5. step: the model call of each batch form
    strata_fam_out out;
    std::vector<int> t0, t1;
    CHECK(run(f, {row(0, 0, 3, 0), row(0, 1, 4, 0), row(0, 2, 5, 0), row(0, 3, 6, 0), row(0, 4, 7, 1)}, &out) == 0 && k.feeds == 1 && k.steps == 0 && k.multis == 0, "a read chunk is a feed");
    t0 = {3, 4, 5, 6, 7};
    CHECK(out.n_logits == 1 && out.tok == nullptr && out.finite == nullptr && out.taps.n_taps == 0 && argmax(out, 0) == next_of(t0), "its logits row is the last row");
    CHECK(run(f, {row(1, 0, 8, 1)}, &out) == 0 && k.steps == 1 && k.multis == 0, "one row of one conversation is a step");
    t1 = {8};
    CHECK(out.n_logits == 1 && argmax(out, 0) == next_of(t1), "its logits row");
    CHECK(run(f, {row(0, 5, 9, 1), row(1, 1, 10, 1)}, &out) == 0 && k.multis == 1 && k.last_multi == 2, "one row of 2 conversations is a step_multi");
    t0 = plus(t0, {9}); t1 = plus(t1, {10});
    CHECK(out.n_logits == 2 && argmax(out, 0) == next_of(t0) && argmax(out, 1) == next_of(t1), "the rows are in the order of the batch");
    CHECK(run(f, {row(1, 2, 11, 1), row(0, 6, 12, 0), row(0, 7, 13, 1)}, &out) == 0 && k.feeds == 2 && k.steps == 2, "a decode row beside a read chunk");
    t1 = plus(t1, {11}); t0 = plus(t0, {12, 13});
    CHECK(out.n_logits == 2 && argmax(out, 0) == next_of(t1) && argmax(out, 1) == next_of(t0), "the order of the batch holds across 2 model calls");
    {   // the contract: a fault runs no model call
        const int calls = k.steps + k.feeds + k.multis + k.specs;
        CHECK(run(f, {row(0, 9, 1, 1)}, &out) == -1, "a position that is not the end of the conversation");
        CHECK(run(f, {row(0, 8, 1, 0), row(0, 10, 1, 1)}, &out) == -1, "a gap in a run");
        CHECK(run(f, {row(2, 0, 1, 1)}, &out) == -1, "a slot that is not open");
        CHECK(run(f, {row(0, 8, 1, 3)}, &out) == -1, "want_logits 3");
        CHECK(run(f, {row(0, 8, 1, 1, 2)}, &out) == -1, "verify 2");
        CHECK(run(f, {row(0, 8, 1, 1, 0, 1)}, &out) == -1, "an image row");
        CHECK(run(f, {row(0, 8, 101, 1)}, &out) == -1, "a token out of the vocabulary");
        CHECK(run(f, {row(0, 8, 1, 1)}, &out, 2) == -1, "n_pass 2");
        CHECK(run(f, {row(0, 8, 1, 0), row(1, 3, 1, 1), row(0, 9, 1, 1)}, &out) == -1, "the rows of a slot apart");
        CHECK(run(f, {row(0, 8, 1, 1), row(0, 9, 1, 1)}, &out) == -1, "logits on a row of a read chunk that is not the last");
        CHECK(run(f, {row(0, 8, 1, 0), row(0, 9, 1, 1, 1)}, &out) == -1, "2 values of verify in one slot");
        CHECK(run(f, {}, &out) == -1, "no rows");
        k.max_ctx = 8;
        CHECK(run(f, {row(0, 8, 1, 1)}, &out) == -1, "the context is full");
        k.max_ctx = 256;
        CHECK(k.steps + k.feeds + k.multis + k.specs == calls && (int) k.c[0].toks.size() == 8, "no fault reached the model");
    }
    // 6. verify and commit
    const std::vector<int> b0 = t0, b1 = t1;
    auto window = [&](int slot, const std::vector<int>& base, int len, int good) {   // the anchor, then `good` right tokens, then wrong ones
        std::vector<strata_fam_row> v;
        std::vector<int> t = base;
        int tok = 20 + slot;
        for (int i = 0; i < len; ++i) {
            v.push_back(row(slot, (long long) base.size() + i, tok, 1, 1));
            t.push_back(tok);
            tok = i < good ? next_of(t) : (next_of(t) + 1) % (kV - 1);
        }
        return v;
    };
    auto joined = [](std::vector<strata_fam_row> a, const std::vector<strata_fam_row>& b) { a.insert(a.end(), b.begin(), b.end()); return a; };
    CHECK(run(f, joined(window(0, b0, 5, 2), window(1, b1, 4, 3)), &out) == 0 && k.specs == 1 && k.last_spec_rows == 9, "2 windows are ONE step_multi_spec");
    CHECK(out.n_logits == 9, "a logits row for each verify row");
    {
        std::vector<int> t = b0;
        t.push_back(20);
        CHECK(argmax(out, 0) == next_of(t), "row 0 of window 0");
        std::vector<int> u = b1;
        u.push_back(21);
        CHECK(argmax(out, 5) == next_of(u), "row 0 of window 1");
    }
    CHECK(f->commit(f, 0, 3) == 0 && k.c[0].toks.size() == b0.size() + 3, "commit 3 of 5: the conversation holds 3 rows");
    CHECK(k.forced.size() == 4 && k.forced[0] >= 0 && k.forced[1] >= 0 && k.forced[2] == -1 && k.forced[3] == -1, "the drafts of the verdict: 2 picks, then no token");
    CHECK(f->commit(f, 0, 3) == -1, "a second commit of the window");
    CHECK(f->commit(f, 1, 4) == 0 && k.c[1].toks.size() == b1.size() + 4, "commit all rows of window 1");
    t0.assign(k.c[0].toks.begin(), k.c[0].toks.end()); t1.assign(k.c[1].toks.begin(), k.c[1].toks.end());
    CHECK(run(f, window(0, t0, 3, 0), &out) == 0, "a window of one slot");
    CHECK(f->commit(f, 0, 0) == -1 && f->commit(f, 0, 4) == -1 && k.c[0].toks.size() == t0.size() + 3, "n_keep 0 and n_keep above the window are refused");
    CHECK(f->commit(f, 0, 1) == 0 && k.c[0].toks.size() == t0.size() + 1, "commit of the anchor only");
    t0.assign(k.c[0].toks.begin(), k.c[0].toks.end());
    CHECK(run(f, window(0, t0, 3, 2), &out) == 0, "a window");
    CHECK(run(f, {row(1, (long long) t1.size(), 1, 1)}, &out) == 0 && f->commit(f, 0, 1) == -1, "a later step drops the window: no commit");
    f->slot_reset(f, 0); t0.clear();
    CHECK(k.c[0].toks.empty(), "slot_reset empties the conversation");
    CHECK(run(f, {row(0, 0, 2, 1)}, &out) == 0, "read");
    t0 = {2}; t1.assign(k.c[1].toks.begin(), k.c[1].toks.end());
    {   // a window of 1 row (the drafter gave nothing) is a plain row: no verify pass, commit 1 needs no model call
        const int sp0 = k.specs, ve = k.verifies, mu = k.multis;
        CHECK(run(f, {row(0, 1, 3, 1, 1), row(1, (long long) t1.size(), 4, 1, 1)}, &out) == 0 && k.specs == sp0 && k.multis == mu + 1, "windows of 1 row are a step_multi");
        CHECK(f->commit(f, 0, 1) == 0 && f->commit(f, 1, 1) == 0 && k.verifies == ve, "their commit");
        t0.assign(k.c[0].toks.begin(), k.c[0].toks.end()); t1.assign(k.c[1].toks.begin(), k.c[1].toks.end());
        CHECK(run(f, joined(window(0, t0, 1, 0), window(1, t1, 3, 1)), &out) == 0 && k.specs == sp0 + 1 && k.last_spec_rows == 4, "a 1-row window beside a long one is in the same pass");
        CHECK(f->commit(f, 0, 1) == 0 && f->commit(f, 1, 2) == 0 && k.c[0].toks.size() == t0.size() + 1 && k.c[1].toks.size() == t1.size() + 2, "their commits");
        t0.assign(k.c[0].toks.begin(), k.c[0].toks.end()); t1.assign(k.c[1].toks.begin(), k.c[1].toks.end());
    }
    {   // the limits of a verify pass
        const int sp0 = k.specs;
        CHECK(run(f, joined(window(0, t0, 9, 9), window(1, t1, 8, 8)), &out) == -1 && k.specs == sp0, "17 verify rows are refused before the model");
        k.block = 0;
        CHECK(run(f, window(0, t0, 2, 1), &out) == -1 && k.specs == sp0, "no DSpark drafter: no window");
        k.block = 7;
        k.lie = 1;
        CHECK(run(f, window(0, t0, 4, 3), &out) == 0, "a window");
        CHECK(f->commit(f, 0, 3) == -1, "a verdict that keeps another count of rows is a fault");
        k.lie = 0;
        f->slot_reset(f, 0); t0.clear();
    }
    // 7. save and restore
    {
        unsigned char img[8] = {0}, img2[8] = {0};
        CHECK(run(f, {row(0, 0, 2, 0), row(0, 1, 3, 0), row(0, 2, 4, 1)}, &out) == 0, "read 3");
        CHECK(f->save(f, 0, 2, img) == -1 && k.checkpoints == 0, "save at a position that is not the end declines");
        CHECK(f->save(f, 0, 3, img) == 0 && k.checkpoints == 1, "save at the end");
        CHECK(run(f, {row(0, 3, 5, 1)}, &out) == 0, "decode");
        CHECK(f->restore(f, 0, 2, img) == -1 && k.c[0].toks.size() == 4, "no checkpoint at 2: nothing changes");
        CHECK(f->restore(f, 0, 3, img) == 0 && k.c[0].toks.size() == 3 && k.restores == 1, "restore to 3");
        CHECK(f->save(f, 0, 3, img2) == 0, "a newer checkpoint");
        CHECK(f->restore(f, 0, 3, img) == -1 && k.restores == 1, "the tag of an older checkpoint is refused");
        CHECK(f->restore(f, 0, 3, img2) == 0, "the newer tag");
        f->slot_reset(f, 0);
        CHECK(f->restore(f, 0, 3, img2) == -1, "after slot_reset the tag is refused");
        CHECK(f->save(f, 0, 0, nullptr) == -1 && f->restore(f, 0, 0, nullptr) == -1, "no image buffer: decline");
    }
    // 7b. save_inside: the restore point inside the next read run (ESC-DS-RESTORE)
    {
        unsigned char img[8] = {0};
        f->slot_reset(f, 0);
        CHECK(run(f, {row(0, 0, 2, 0), row(0, 1, 3, 1)}, &out) == 0, "read 2");
        CHECK(f->save_inside != nullptr, "DeepSeek gives save_inside");
        if (f->save_inside == nullptr) { std::printf("D-FAM A: no save_inside member: stop\n"); return 1; }
        CHECK(f->save_inside(f, 0, 1, 5, 4, img) == -1, "a read that does not start at the end of the conversation: decline");
        CHECK(f->save_inside(f, 0, 2, 5, 4, nullptr) == -1, "no image buffer: decline");
        CHECK(f->save_inside(f, 2, 2, 5, 4, img) == -1, "a slot that is not open: decline");
        k.cap = 0;
        CHECK(f->save_inside(f, 0, 2, 5, 4, img) == -1, "the model keeps no restore point (STRATA_DS4_RESTORE_POINTS=0): decline");
        k.cap = 4;
        k.inside = false;
        CHECK(f->save_inside(f, 0, 2, 5, 4, img) == -1, "marks_inside says no: decline");
        k.inside = true;
        CHECK(f->save_inside(f, 0, 2, 5, 4, img) == 0 && k.fed_marks == 0, "accepted, no model call yet");
        CHECK(run(f, {row(0, 2, 4, 0), row(0, 3, 5, 0), row(0, 4, 6, 0), row(0, 5, 7, 0), row(0, 6, 8, 1)}, &out) == 0 && k.fed_marks == 1 && k.mark_at == 4,
              "the read run keeps the point inside (feed_marks in place of feed)");
        CHECK(out.n_logits == 1 && argmax(out, 0) == next_of({2, 3, 4, 5, 6, 7, 8}), "its logits row is the last row");
        CHECK(f->restore(f, 0, 4, img) == 0 && k.c[0].toks.size() == 4, "restore to the point");
        CHECK(run(f, {row(0, 4, 6, 0), row(0, 5, 7, 1)}, &out) == 0 && k.fed_marks == 1, "the point is used one time: the next read is a feed");
        CHECK(f->save_inside(f, 0, 6, 3, 7, img) == 0, "accepted again");
        const int calls = k.steps + k.feeds + k.fed_marks;
        CHECK(run(f, {row(0, 6, 1, 0), row(0, 7, 1, 1)}, &out) == -1 && k.steps + k.feeds + k.fed_marks == calls, "a read of another row count: a fault before any model call");
        f->slot_reset(f, 0);
    }
    // 7b. DSREAD (T12 dsctx review M3): the family passes the after of a piece to m.feed (ds4_model.cu:14823). This part tests the family mechanism
    //     only, with after values that the test sets. The core sets after 0 on every piece (M3 deferred, ruling FABLE-DSREAD-M3-1335): see the Step reads below.
    {
        k.max_ctx = 8192; f->max_ctx = 8192;
        f->slot_reset(f, 0);
        const int N = 5200, keep = k.yoco_keep;
        const std::vector<int> pieces = {1700, 1700, 1800};   // each piece is above kYocoMin (1024): its skip is used
        // the one read: the model gets one feed of N rows with after 0
        k.feed_log.clear(); k.skip_log.clear();
        std::vector<strata_fam_row> one;
        for (int i = 0; i < N; ++i) { strata_fam_row r = row(0, i, 3 + i % 50, i == N - 1 ? 1 : 0); r.after = 0; one.push_back(r); }
        strata_fam_out o1;
        CHECK(run(f, one, &o1) == 0 && k.feed_log.size() == 1 && k.feed_log[0].first == N && k.feed_log[0].second == 0, "DSREAD: the one read is one feed with after 0");
        if (k.skip_log.empty()) { std::printf("FAIL D-FAM A: DSREAD the one read made no feed (log: %s)\n", slurp(lg).c_str()); return 1; }
        const long long skipped_one = k.skip_log[0].second;
        CHECK(skipped_one == N - keep, "DSREAD: the one read skips N - keep rows");
        // the split read: the test gives the rows of each piece the tokens of the pieces after it (the mechanism for the M3 fix of the pilot)
        f->slot_reset(f, 0);
        k.feed_log.clear(); k.skip_log.clear();
        int pos = 0, left = N;
        for (size_t pi = 0; pi < pieces.size(); ++pi) {
            const int n = pieces[pi];
            left -= n;
            std::vector<strata_fam_row> piece;
            for (int i = 0; i < n; ++i) { strata_fam_row r = row(0, pos + i, 3 + (pos + i) % 50, pos + i == N - 1 ? 1 : 0); r.after = left; piece.push_back(r); }
            strata_fam_out o2;
            CHECK(run(f, piece, &o2) == 0, "DSREAD: a piece of the split read runs");
            pos += n;
        }
        bool same_after = k.feed_log.size() == pieces.size();
        for (size_t pi = 0; same_after && pi < pieces.size(); ++pi) {
            int later = 0;
            for (size_t pj = pi + 1; pj < pieces.size(); ++pj) later += pieces[pj];
            same_after = k.feed_log[pi].first == pieces[pi] && k.feed_log[pi].second == later;
        }
        CHECK(same_after, "DSREAD: each piece gets m.feed with after = the tokens of the later pieces");
        // the rows through every layer: the one read keeps `keep` of them. A piece keeps its last row (the model's own cap, n - 1) and nothing more,
        // so the split read keeps keep + (pieces - 1) rows at most; with after 0 each piece would keep keep rows (3 * 300).
        if (k.skip_log.size() != pieces.size()) { std::printf("FAIL D-FAM A: DSREAD the split read made %d feeds, not %d\n", (int) k.skip_log.size(), (int) pieces.size()); return 1; }
        long long kept_split = 0;
        for (size_t pi = 0; pi < pieces.size(); ++pi) kept_split += pieces[pi] - k.skip_log[pi].second;
        CHECK(kept_split <= keep + (long long) pieces.size() - 1, "DSREAD: the split read keeps the rows of the end of the prompt only (one skip as the one read)");
        CHECK(kept_split >= keep, "DSREAD: the split read keeps at least the rows that the one read keeps");
        // the last piece skips as the one read does from the first row of its kept window
        CHECK(k.skip_log[2].second == pieces[2] - keep, "DSREAD: the last piece keeps its last keep rows");
        namespace sv = strata::one::serve;
        { const int rows7[] = {128, 7, 96, 32, 4, 24, 10, 64, 64}; CHECK(strata::one::sample::serve_rows_set(rows7) == -1, "DSREAD the serve rows"); }
        // A mixed piece must fault before the model reads any of its rows.
        f->slot_reset(f, 0);
        auto mixed = row(0, 1, 4, 0);
        mixed.after = 1;
        const int feeds = k.feeds;
        CHECK(run(f, {row(0, 0, 3, 0), mixed}, &out) == -1 && k.feeds == feeds,
              "DSREAD: reject two values of after in one piece before feed");
        // Run the real Step with a 20-token prompt and a budget of 8.
        auto read = [&](int checkpoint, int kept, int shared = 0) {
            f->slot_reset(f, 0);
            k.feed_log.clear();
            std::FILE* so = std::tmpfile();
            sv::StepConfig sc;
            sc.vocab = kV; sc.max_ctx = 8192; sc.chunk = 8; sc.stop_ids = {100};
            sv::Slots slots(2, 42);
            sv::Step step(f, so, lg, sc);
            sv::Req& rq = slots[0];
            rq.active = true; rq.admitted = true; rq.slot = 0; rq.max_new = 1; rq.t_start = 1.0;
            rq.prompt_len = 20; rq.prefill_pos = 0; rq.cur_pos = 0;
            for (int i = 0; i < 20; ++i) rq.prompt_ids.push_back(3 + i);
            rq.ckpt_pending = checkpoint > 0;
            rq.ckpt_at = checkpoint;
            rq.ckpt_shared = shared;
            sv::Keep keeper(slots, f, so, lg);
            int64_t kept_pos = 0;
            keeper.share.keep = [&](int, const int32_t*, int64_t n) { return kept_pos = n; };
            step.hooks.read_fed = [&](sv::Req& r, int n, int active) { keeper.read_fed(r, n, active); };
            if (kept) {
                keeper.cfg.pfx_step = kept;
                keeper.cfg.pfx_rungs = 1;
                keeper.share.adopt = [](int, const int32_t*, size_t) { return 0; };
                rq.pfx_pending = true;
                keeper.first_step(slots, 1, 0);
                step.hooks.read_take = [&](sv::Req& r, int n) { return keeper.limit_take(r, n, 1); };
            }
            bool fatal = false;
            for (int pass = 0; pass < 10 && !fatal && slots[0].reading(); ++pass) { slots.unpark_all(); fatal = step.run_pass(slots, 1) != 0; }
            CHECK(kept_pos == (kept ? kept : shared), "DSREAD: KEEP saved the expected prefix");
            CHECK(!fatal && !rq.reading(), "DSREAD: the core finished the read");
            std::fclose(so);
            return k.feed_log;
        };
        using Feeds = std::vector<std::pair<int, int>>;
        // M3 deferred by ruling FABLE-DSREAD-M3-1335: the core gives after 0 to every read piece (one_serve_step.hpp, the set point of after).
        // The cut positions do not change; only the after value of each piece is 0.
        CHECK(read(0, 0) == Feeds({{8, 0}, {8, 0}, {4, 0}}), "DSREAD: ordinary pieces get after 0 (M3 deferred)");
        const auto ck = read(6, 0);
        const bool saved = ck == Feeds({{6, 0}, {8, 0}, {6, 0}});
        std::printf("%s D-FAM A: DSREAD ckpt_at=6 first feed n=%d after=%d\n", saved ? "PASS" : "FAIL",
                    ck.empty() ? -1 : ck.front().first, ck.empty() ? -1 : ck.front().second);
        if (!saved) ++bad;
        const Feeds exact = {{8, 0}, {8, 0}, {4, 0}};
        CHECK(read(8, 0) == exact, "DSREAD: a checkpoint exactly on the budget gets after 0");
        CHECK(read(0, 6) == Feeds({{6, 0}, {8, 0}, {6, 0}}), "DSREAD: read_take cuts at a kept start, after 0");
        CHECK(read(0, 8) == exact && read(0, 0, 8) == exact, "DSREAD: exact rung and named start get after 0");
        const Feeds near = {{8, 0}, {2, 0}, {8, 0}, {2, 0}};
        CHECK(read(10, 0) == near && read(0, 10) == near, "DSREAD: a save point after the budget cuts the next piece, after 0");
        // Ruling FABLE-DSREAD-M3-1335 condition 3 (review DSREAD-R2 B-NEW): a request cancelled after piece 1 of the 20/8 read leaves cached_prefix
        // (Step::finish does not clear it); the next request with the same prefix reuses it (Keep::reuse, "full"). With after 0 on every fed piece,
        // each reused row is computed through every layer, so the reused prefix is correct.
        {
            f->slot_reset(f, 0);
            k.feed_log.clear();
            std::FILE* so = std::tmpfile();
            sv::StepConfig sc;
            sc.vocab = kV; sc.max_ctx = 8192; sc.chunk = 8; sc.stop_ids = {100};
            sv::Slots slots(2, 42);
            sv::Step step(f, so, lg, sc);
            sv::Keep keeper(slots, f, so, lg);
            step.hooks.read_fed = [&](sv::Req& r, int n, int active) { keeper.read_fed(r, n, active); };
            auto begin_req = [&]() {
                sv::Req& rq = slots[0];
                rq.active = true; rq.admitted = true; rq.cancelled = false; rq.slot = 0; rq.max_new = 1; rq.t_start = 1.0;
                rq.prompt_len = 20;
                rq.prompt_ids.clear();
                for (int i = 0; i < 20; ++i) rq.prompt_ids.push_back(3 + i);
            };
            begin_req();
            slots.start_read(slots[0], 0);
            CHECK(step.run_pass(slots, 1) == 0 && slots[0].prefill_pos == 8, "DSREAD cancel: piece 1 of the 20/8 read is fed");
            CHECK(slots.cancel_slot(0) && slots[0].cancelled, "DSREAD cancel: BSTOP sets the cancel flag during the read");
            step.finish(slots[0], "cancel");   // the call of Commands::cancel_pass for a cancelled active request (one_serve_slots.hpp cancel_pass)
            CHECK(!slots[0].active && slots[0].cached_prefix.size() == 8, "DSREAD cancel: the cancelled request leaves 8 tokens in cached_prefix");
            begin_req();
            const int reused = keeper.reuse(slots[0]);
            CHECK(reused == 8, "DSREAD cancel: the next request with the same prefix reuses the 8 tokens of the cancelled read");
            slots.start_read(slots[0], reused);
            bool fatal = false;
            for (int pass = 0; pass < 10 && !fatal && slots[0].reading(); ++pass) fatal = step.run_pass(slots, 1) != 0;
            CHECK(!fatal && !slots[0].reading(), "DSREAD cancel: the read of the next request ends from the reused prefix");
            bool all_zero = !k.feed_log.empty();
            for (const auto& fe : k.feed_log) all_zero = all_zero && fe.second == 0;
            std::printf("%s D-FAM A: DSREAD cancel reuse=%d feeds=%d first after=%d (all fed pieces need after 0)\n", all_zero && reused == 8 ? "PASS" : "FAIL",
                        reused, (int) k.feed_log.size(), k.feed_log.empty() ? -1 : k.feed_log.front().second);
            if (!all_zero) ++bad;
            CHECK(k.feed_log == Feeds({{8, 0}, {8, 0}, {4, 0}}), "DSREAD cancel: the pieces of both requests are 8, 8, 4 with after 0");
            std::fclose(so);
        }
        f->slot_reset(f, 0);
        k.max_ctx = 256; f->max_ctx = 256;
    }
    // 8. close
    f->close(f);
    CHECK(k.profiles == 1, "close writes the expert profile");
    CHECK(run(f, {row(0, 0, 1, 1)}, &out) == -1, "after close a step is refused");
    CHECK(slurp(lg).find("[one-fault] DS4_FAMILY: step:") != std::string::npos, "a fault is one [one-fault] line with the call name");
    // 9. one conversation (no --parallel): plain rows work, a window is refused
    {
        strata::ds4::Model m1;
        Fake& k1 = fakes()[&m1];
        k1.seqs = 1;
        ds4_family::Cfg c1;
        c1.model = &m1; c1.loaded = true; c1.log = lg;
        ds4_family::Family f1(c1);
        strata_family* p = f1.port();
        int nn = 0;
        CHECK(p->spec(p, &nn) != nullptr && nn == 3, "a model that the caller loaded has its spec rows before open");
        CHECK(p->accepts(p, &ok, why, sizeof why) == 0 && p->open(p, nullptr, why, sizeof why) == 0 && k1.loads == 0, "open does not load it again");
        p->max_ctx = 256;
        CHECK(p->slot_open(p, 0) == 0 && p->slot_open(p, 1) == -1, "1 conversation");
        CHECK(run(p, {row(0, 0, 2, 0), row(0, 1, 3, 1)}, &out) == 0 && run(p, {row(0, 2, 4, 1)}, &out) == 0 && k1.multis == 0, "read and step");
        CHECK(run(p, {row(0, 3, 5, 1, 1)}, &out) == 0 && p->commit(p, 0, 1) == 0, "a window of 1 row");
        CHECK(run(p, {row(0, 4, 5, 1, 1), row(0, 5, 6, 1, 1)}, &out) == -1 && k1.specs == 0, "a window of 2 rows needs 2 conversations");
        ds4_family::Drafter d1(&m1, [](const float*, int nk) { return nk; }, lg);
        int32_t tok[16]; int16_t par[16]; uint8_t dep[16], src[16]; float scr[16];
        strata_dr_tree t = {0, 16, tok, par, dep, scr, src};
        strata_dr_budget b; std::memset(&b, 0, sizeof b); b.max_depth = 7; b.max_nodes = 8; b.chain_only = 1;
        CHECK(d1.port()->propose(d1.port(), 0, 5, 4, &b, &t) == 0 && k1.drafts == 0, "with 1 conversation the drafter gives no draft");
        CHECK(d1.port()->open(d1.port(), nullptr, nullptr, why, sizeof why) == -1 && std::string(why) == "no DSpark drafter, or a model with one conversation (Options::seqs)",
              "the refusal text names the checks of the net only (the keep rule is a check of the object, with its own text)");
    }
    // 10. the drafter port
    {
        strata::ds4::Model m2;
        Fake& k2 = fakes()[&m2];
        k2.seqs = 4;
        k2.good = 3;
        std::vector<float> seen;
        ds4_family::Drafter d(&m2, [&seen](const float* conf, int nk) { seen.assign(conf, conf + nk); int keep = 0; while (keep < nk && conf[keep] >= 0.865f) ++keep; return keep; }, lg);
        strata_drafter* p = d.port();
        strata_drafter_batch* bt = d.batch();
        CHECK(p->needs != nullptr && p->needs->n_taps == 0 && bt->base == p && bt->max_batch == 4 && bt->propose_batch != nullptr, "no taps; a batch of the conversations");
        CHECK(p->open(p, nullptr, nullptr, why, sizeof why) == 0, "open");
        int32_t tok[4][16]; int16_t par[4][16]; uint8_t dep[4][16], src[4][16]; float scr[4][16];
        strata_dr_tree t[4];
        for (int i = 0; i < 4; ++i) t[i] = {0, 16, tok[i], par[i], dep[i], scr[i], src[i]};
        strata_dr_budget b; std::memset(&b, 0, sizeof b); b.max_depth = 7; b.max_nodes = 8; b.chain_only = 1;
        CHECK(p->propose(p, 1, 5, 0, &b, &t[0]) == 5, "the keep rule of the caller cuts to 4 drafts (conf 0.90 .. 0.87)");
        CHECK(seen.size() == 7 && t[0].n == 5 && t[0].tok[0] == 5 && t[0].parent[4] == 3 && t[0].depth[4] == 4 && k2.bound == 1, "the chain of the bound conversation");
        CHECK(t[0].score[1] > 0.89f && t[0].score[2] < t[0].score[1] && t[0].score[4] > 0.0f, "the score is the product of the confidences");
        CHECK(strata_dr_tree_valid(&t[0]) == 1 && strata_dr_cut(&t[0], &b) == 5, "the core cut keeps the chain");
        CHECK(p->propose(p, 1, 5, 3, &b, &t[0]) == 0, "an anchor that is not at the end of the conversation: no draft");
        strata_dr_req req[4];
        for (int i = 0; i < 4; ++i) { req[i].slot = i; req[i].anchor_tok = 5 + i; req[i].anchor_pos = 0; }
        int okv[4] = {0};
        k2.good = 7;
        ds4_family::Drafter all(&m2, [](const float*, int nk) { return nk; }, lg);
        CHECK(all.batch()->propose_batch(all.port(), req, 4, &b, t, okv) == 4 && k2.drafts_multi == 1, "4 conversations draft in ONE pass");
        CHECK(t[0].n == 4 && t[3].n == 4 && okv[3] == 1, "the share of one window: 16 / 4 - 1 = 3 drafts");
        CHECK(all.batch()->propose_batch(all.port(), req, 2, &b, t, okv) == 2 && t[1].n == 8, "2 conversations: 7 drafts");
        k2.can_multi = false;
        const int before = k2.drafts;
        CHECK(all.batch()->propose_batch(all.port(), req, 2, &b, t, okv) == 2 && k2.drafts == before + 2, "no one-pass draft: one after the other, with the same share");
        ds4_family::Drafter none(&m2, ds4_family::Drafter::Keep(), lg);
        CHECK(none.port()->propose(none.port(), 0, 5, 0, &b, &t[0]) == 0 && none.port()->open(none.port(), nullptr, nullptr, why, sizeof why) == -1, "no keep rule: no draft");
        k2.block = 0;
        CHECK(all.port()->propose(all.port(), 0, 5, 0, &b, &t[0]) == 0, "no DSpark drafter loaded: no draft");
    }
    // 11. the forest round of the real core (core/one_serve_draft.hpp) over the family and the drafter: 2 conversations in ONE verify pass, then 2 commits.
    //     The serve loop of this base parks all slots but the oldest while fewer than 2 slots can draft, so the test sets 2 decoding requests itself.
    {
        namespace sv = strata::one::serve;
        const int rows7[] = {128, 7, 96, 32, 4, 24, 10, 64, 64};
        CHECK(strata::one::sample::serve_rows_set(rows7) == -1, "the serve rows");
        strata::ds4::Model m3;
        Fake& k3 = fakes()[&m3];
        ds4_family::Cfg c3;
        c3.model = &m3; c3.loaded = true; c3.log = lg;
        ds4_family::Family f3(c3);
        strata_family* p = f3.port();
        CHECK(p->accepts(p, &ok, why, sizeof why) == 0 && p->open(p, nullptr, why, sizeof why) == 0, "open");
        p->max_ctx = 256;
        CHECK(p->slot_open(p, 0) == 0 && p->slot_open(p, 1) == 0, "2 slots");
        const std::vector<int> prompt[2] = {{3, 4, 5}, {40, 41, 42}};
        std::vector<int> want[2];
        const int kMaxNew = 40;
        for (int s = 0; s < 2; ++s) {
            std::vector<int> t = prompt[s];
            for (int i = 0; i < kMaxNew; ++i) { t.push_back(next_of(t)); want[s].push_back(t.back()); }
            std::vector<strata_fam_row> v;
            for (size_t i = 0; i < prompt[s].size(); ++i) v.push_back(row(s, (long long) i, prompt[s][i], i + 1 == prompt[s].size() ? 1 : 0));
            CHECK(run(p, v, &out) == 0, "the prompt read");
        }
        std::FILE* so = std::tmpfile();
        sv::StepConfig sc;
        sc.vocab = kV; sc.max_ctx = 256; sc.chunk = 8; sc.stop_ids = {100};
        sv::Slots slots(2, 42);
        sv::Step step(p, so, lg, sc);
        sv::Draft draft(step, p, so, lg);
        ds4_family::Drafter d3(&m3, [](const float*, int nk) { return nk; }, lg);
        draft.add(d3.port(), d3.batch());
        draft.cfg.max_draft = 7; draft.cfg.head_tree = 16; draft.cfg.head_fused = 16; draft.cfg.forest = 2; draft.cfg.tap_elem_bytes = 0;
        draft.on = true;
        for (int s = 0; s < 2; ++s) {
            sv::Req& rq = slots[s];
            rq.active = true; rq.admitted = true; rq.slot = s; rq.max_new = kMaxNew; rq.generated = 1; rq.t_start = 1.0 + s;
            rq.prompt_len = rq.prefill_pos = rq.cur_pos = (int) prompt[s].size();
            rq.next_tok = want[s][0];
            rq.gen_ids = {want[s][0]}; rq.hist = {want[s][0]};
            rq.cached_prefix.assign(prompt[s].begin(), prompt[s].end());
        }
        int passes = 0;
        bool fatal = false;
        for (; passes < 200 && !fatal; ++passes) {
            slots.unpark_all();
            int sole = -1;
            const int active = slots.count_active(&sole);
            if (active == 0) break;
            const int r = draft.run(slots, active, sole);
            if (r < 0) fatal = true;
            else if (r == sv::kDraftNo) fatal = step.run_pass(slots, active) != 0;
        }
        CHECK(!fatal && passes < 200, "the loop ends with no fault");
        CHECK(draft.forest_rounds > 0 && k3.drafts_multi > 0 && draft.accepted > 0, "forest rounds ran with one-pass drafts and accepted tokens");
        CHECK(k3.verifies >= 2 * draft.forest_rounds - 2, "one verdict for each window");
        for (int s = 0; s < 2; ++s) {
            CHECK(slots[s].gen_ids == std::vector<int32_t>(want[s].begin(), want[s].end()), "the tokens with drafts are the tokens of the reference");
            std::vector<int> held = prompt[s];
            held.insert(held.end(), want[s].begin(), want[s].end() - 1);
            CHECK(k3.c[(size_t) s].toks == held, "the conversation holds the prompt and the fed tokens, and no rejected row");
        }
        std::fclose(so);
    }
    // 12. FIX-DSSAMPLE (MERGE-REVIEW-18DEC-r0 ranks 1, 6, 7): the card token of a multi step, the request fault with want_taps 1, the read_first row.
    {
        strata::ds4::Model m5;
        Fake& k5 = fakes()[&m5];
        ds4_family::Cfg c5;
        c5.model = &m5; c5.loaded = true; c5.log = lg;
        ds4_family::Family f5(c5);
        strata_family* p = f5.port();
        CHECK(p->accepts(p, &ok, why, sizeof why) == 0 && p->open(p, nullptr, why, sizeof why) == 0, "FIX open");
        p->max_ctx = 256;
        CHECK(p->slot_open(p, 0) == 0 && p->slot_open(p, 1) == 0, "FIX 2 slots");
        strata_fam_out o5;
        std::memset(&o5, 0, sizeof o5);
        const std::vector<int> pr[2] = {{3, 4, 5}, {40, 41, 42}};
        for (int s = 0; s < 2; ++s)
            CHECK(run(p, {row(s, 0, pr[s][0], 0), row(s, 1, pr[s][1], 0), row(s, 2, pr[s][2], 1)}, &o5) == 0, "FIX the prompt read");
        std::vector<int> n0 = pr[0], n1 = pr[1];
        const int a0 = next_of(n0), a1 = next_of(n1);
        // rank 1: 2 greedy rows that ask for the card token: no logits read to the host, a card token and a finite flag for each row
        const int reads0 = k5.reads, picks0 = k5.picks;
        CHECK(run(p, {row(0, 3, a0, 2), row(1, 3, a1, 2)}, &o5) == 0 && o5.n_logits == 2, "FIX card step");
        CHECK(o5.tok != nullptr && o5.finite != nullptr && k5.reads == reads0 + 1 && k5.picks == picks0 + 2, "FIX card token: ONE read of the logits rows for the finite rule, 2 card picks");
        n0.push_back(a0); n1.push_back(a1);
        CHECK(o5.tok != nullptr && o5.tok[0] == next_of(n0) && o5.tok[1] == next_of(n1) && o5.finite != nullptr && o5.finite[0] == 1 && o5.finite[1] == 1, "FIX the card token is the greedy token of the row");
        // r2 (rv1 major): the finite flag is the rule of finite_logits over the row, not a constant. A NaN in row 1: finite[1] = 0, finite[0] = 1, the token still comes from the card.
        {
            const int e0 = next_of(n0), e1 = next_of(n1);
            k5.nan_row = 1;
            const int rd = k5.reads;
            CHECK(run(p, {row(0, 4, e0, 2), row(1, 4, e1, 2)}, &o5) == 0 && o5.tok != nullptr && o5.finite != nullptr && k5.reads == rd + 1, "FIX nan step");
            CHECK(o5.finite != nullptr && o5.tok != nullptr && o5.finite[0] == 1 && o5.finite[1] == 0 && o5.tok[0] >= 0 && o5.tok[1] >= 0, "FIX finite flag follows finite_logits: NaN row 1 is not finite");
            k5.nan_row = -1;
            n0.push_back(e0); n1.push_back(e1);
            // the model state is the same as before the NaN step for the next checks: the fake keeps the conversation; take the next rows from it
        }
        // a mixed step: one row asks for the card token, one asks for the host logits
        const int b0 = next_of(n0), b1 = next_of(n1);
        const int reads1 = k5.reads;
        CHECK(run(p, {row(0, 5, b0, 2), row(1, 5, b1, 1)}, &o5) == 0 && o5.tok != nullptr && o5.tok[0] >= 0 && o5.tok[1] == -1 && k5.reads == reads1 + 1, "FIX mixed step: one host read");
        n0.push_back(b0); n1.push_back(b1);
        CHECK(o5.logits != nullptr && o5.tok != nullptr && argmax(o5, 1) == next_of(n1) && o5.tok[0] == next_of(n0), "FIX mixed step: the host row and the card row");
        // rows that ask for the host logits only: no card token, as before
        const int c0 = next_of(n0), c1 = next_of(n1);
        CHECK(run(p, {row(0, 6, c0, 1), row(1, 6, c1, 1)}, &o5) == 0 && o5.tok == nullptr && argmax(o5, 0) == next_of(plus(n0, {c0})), "FIX want_logits 1: host rows, tok NULL");
        n0.push_back(c0); n1.push_back(c1);
        // rank 6: a request fault of a plain multi step with want_taps 1 (run() sets 1) ends the requests, not the process
        k5.fault_multi = true;
        const int d0 = next_of(n0), d1 = next_of(n1);
        CHECK(run(p, {row(0, 7, d0, 1), row(1, 7, d1, 1)}, &o5) == STRATA_FAM_STEP_FAULT && o5.n_faults == 2 && o5.faults[0].slot == 0 && o5.faults[1].slot == 1 &&
                  o5.faults[0].code == STRATA_FAM_FAULT_REQUEST, "FIX request fault with want_taps 1");
        k5.fault_multi = false;
    }
    {   // rank 7: the read rule is a data row. read_first 0 (the old rule): the oldest slot that can draft runs alone and the other slot waits. read_first 1: ONE plain pass for all.
        namespace sv = strata::one::serve;
        for (int rf = 0; rf < 2; ++rf) {
            strata::ds4::Model m6;
            Fake& k6 = fakes()[&m6];
            ds4_family::Cfg c6;
            c6.model = &m6; c6.loaded = true; c6.log = lg;
            ds4_family::Family f6(c6);
            strata_family* p = f6.port();
            CHECK(p->accepts(p, &ok, why, sizeof why) == 0 && p->open(p, nullptr, why, sizeof why) == 0, "RF open");
            p->max_ctx = 256;
            CHECK(p->slot_open(p, 0) == 0 && p->slot_open(p, 1) == 0, "RF 2 slots");
            strata_fam_out o6;
            std::memset(&o6, 0, sizeof o6);
            const std::vector<int> pr = {3, 4, 5};
            CHECK(run(p, {row(0, 0, pr[0], 0), row(0, 1, pr[1], 0), row(0, 2, pr[2], 1)}, &o6) == 0, "RF the prompt read of slot 0");
            std::FILE* so = std::tmpfile();
            sv::StepConfig sc;
            sc.vocab = kV; sc.max_ctx = 256; sc.chunk = 8; sc.stop_ids = {100};
            sv::Slots slots(2, 42);
            sv::Step step(p, so, lg, sc);
            sv::Draft draft(step, p, so, lg);
            ds4_family::Drafter d6(&m6, [](const float*, int nk) { return nk; }, lg);
            draft.add(d6.port(), d6.batch());
            draft.cfg.max_draft = 7; draft.cfg.head_tree = 16; draft.cfg.head_fused = 16; draft.cfg.forest = 2; draft.cfg.tap_elem_bytes = 0;
            draft.cfg.read_first = rf != 0;
            draft.on = true;
            sv::Req& r0 = slots[0];   // decoding, can draft
            r0.active = true; r0.admitted = true; r0.slot = 0; r0.max_new = 40; r0.generated = 1; r0.t_start = 1.0;
            r0.prompt_len = r0.prefill_pos = r0.cur_pos = 3;
            r0.next_tok = next_of(pr);
            r0.gen_ids = {r0.next_tok}; r0.hist = {r0.next_tok};
            r0.cached_prefix.assign(pr.begin(), pr.end());
            sv::Req& r1 = slots[1];   // reads its prompt
            r1.active = true; r1.admitted = true; r1.slot = 1; r1.max_new = 40; r1.t_start = 2.0;
            r1.prompt_len = 6; r1.prefill_pos = 0; r1.cur_pos = 0;
            CHECK(r1.reading() && !r0.reading(), "RF slot 1 reads");
            slots.unpark_all();
            const int vr = k6.verifies + k6.specs;
            const int r = draft.run(slots, 2, -1);
            if (rf == 1) CHECK(r == sv::kDraftNo && k6.verifies + k6.specs == vr, "read_first 1: a plain pass for all slots");
            else CHECK(r != sv::kDraftNo && r != sv::kDraftFatal && k6.specs > 0, "read_first 0: the oldest slot ran drafted alone");
            std::fclose(so);
        }
    }
    if (bad != 0) { std::printf("FAIL D-FAM A: %d checks failed\n", bad); return 1; }
    std::printf("A ok\n");
    return 0;
}
CPP
g++ $F $INC -DDFAM_HDR="\"$SRC\"" -I "$O" "$O/famtest.cpp" -o "$O/famtest" || fail "the build of the unit test (A)"
"$O/famtest" || fail "case A: the unit test failed (the lines above)"

# ---- case B: the real one_main.cpp with the DeepSeek family and the fake model -------------------------------------------------------------------------------
cat > "$O/main_tu.cpp" <<'CPP'
#include "fake.hpp"
#include "core/one_admit.hpp"
#include "core/one_serve_draft.hpp"
#include "strata/core/vmm.hpp"
#include <cstdlib>
// A host build has no card: the virtual memory calls that VmmPool needs link here and say "not available" (the family has no experts and no paged KV).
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
}  // namespace strata::core

static strata::ds4::Model* g_model = nullptr;
static void dump() {   // the state of the fake at the end: each conversation and the model calls
    Fake& k = fakes()[g_model];
    for (int s = 0; s < k.seqs; ++s) {
        std::fprintf(stderr, "CONV %d:", s);
        for (int t : k.c[(size_t) s].toks) std::fprintf(stderr, " %d", t);
        std::fprintf(stderr, "\n");
    }
    std::fprintf(stderr, "CALLS steps=%d feeds=%d multis=%d specs=%d verifies=%d drafts=%d drafts_multi=%d checkpoints=%d restores=%d\n",
                 k.steps, k.feeds, k.multis, k.specs, k.verifies, k.drafts, k.drafts_multi, k.checkpoints, k.restores);
}
// TEST SEAM ONLY: the one main adds the chain drafter of a family only; unit D-LOOP owns the real add of the DSpark drafter. Here the port call serve_bind does it.
// The switch `on` cannot be set in serve_bind: the one main then reads the name of STRATA_ONE_DRAFTER (not set) for its INFO line. So the first admit sets it.
static ds4_family::Drafter* g_drafter = nullptr;
static strata::one::serve::Draft* g_draft = nullptr;
static int test_bind(strata_family*, void*, void* draft, char*, size_t) {
    g_draft = static_cast<strata::one::serve::Draft*>(draft);
    g_draft->add(g_drafter->port(), g_drafter->batch());
    g_draft->cfg.max_draft = 7; g_draft->cfg.head_tree = 16; g_draft->cfg.head_fused = 16; g_draft->cfg.forest = 2; g_draft->cfg.tap_elem_bytes = 0;
    return 0;
}
strata_family* strata_one_family(void) {
    static strata::ds4::Model model;
    g_model = &model;
    const char* seqs = std::getenv("FAKE_SEQS");
    fakes()[g_model].seqs = seqs != nullptr && seqs[0] != 0 ? std::atoi(seqs) : 2;
    static ds4_family::Cfg c;
    c.model = &model;
    c.loaded = true;
    static ds4_family::Family fam(c);
    static ds4_family::Drafter drafter(&model, [](const float* conf, int n) { int keep = 0; while (keep < n && conf[keep] >= 0.5f) ++keep; return keep; });
    const char* on = std::getenv("FAKE_DRAFT");
    if (on != nullptr && on[0] == '1') { g_drafter = &drafter; fam.port()->serve_bind = &test_bind; }
    static bool atexit_set = false;
    if (!atexit_set) { atexit_set = true; std::atexit(dump); }
    return fam.port();
}
int strata_one_open_reader(const std::vector<std::string>&, strata_reader* out, std::string*) {
    std::memset(out, 0, sizeof(*out));
    out->container = "gguf";
    out->close = [](strata_reader*) {};
    return 0;
}
bool strata_one_dev_read(one_admit::AdmitIn* in, int64_t* pool_room_b, std::string*) {
    const int64_t MiB = 1048576;
    in->v_clean_b = 15000 * MiB;
    in->free_b = 15000 * MiB;
    *pool_room_b = 64 * MiB;
    if (g_draft != nullptr) g_draft->on = true;   // the admit of a request (the test seam above)
    return true;
}
CPP
g++ $F $INC -DDFAM_HDR="\"$SRC\"" -I "$O" "$S/src/one/one_main.cpp" "$O/main_tu.cpp" -o "$O/one_main_ds" || fail "the build of one_main.cpp with the DeepSeek family (B)"

mk() {   # $1 = folder; $2 = a key to remove from the facts ("" = none); $3 = a key whose value is replaced; $4 = the new value
    mkdir -p "$1"
    printf 'FORM|one-profile-1\nFAMILY|dense|m.num_hidden_layers>0\n' > "$1/profile.txt"
    printf 'pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n' > "$1/pc.txt"
    printf 'reserve.base_mib 88\nreserve.slot_mib 160\nreserve.graph_cap_slots 2\nreserve.ctx_base_tok 32768\nreserve.ctx_step_mib 0\nreserve.swap_guard_mib 16\nmax_slots 2\nserve.max_ctx 256\nserve.seed 42\nkeep.ckpt_min_prompt 2\n' > "$1/pair.txt"
    printf 'pair.serve.top_k_cap 128\npair.serve.finite_stride 7\npair.serve.loop_min_len 96\npair.serve.loop_max_period 32\npair.serve.loop_short_period 4\npair.serve.loop_short_reps 24\npair.serve.loop_long_reps 10\npair.serve.top_k_default 64\npair.serve.last_n_default 64\n' >> "$1/pair.txt"
    printf 'num_hidden_layers 4\nhead_dim 512\nindex_head_dim 128\nvocab 101\nhidden_size 64\neos_token_id 100\nreserve.m_forest_cap 8\nreserve.t1_stage_mib 33\nreserve.kv_move_visit_kb 3.0\nreserve.drafter_slot_mib 0\nreserve.drafter_kv_step_mib 0\n' > "$1/facts.txt"
    if [ -n "$2" ]; then grep -v "^$2 " "$1/facts.txt" > "$1/f.tmp" || true; mv "$1/f.tmp" "$1/facts.txt"; fi
    if [ -n "$3" ]; then sed -i "s/^$3 .*/$3 $4/" "$1/facts.txt"; fi
}
run() {   # $1 = folder; the rest = the arguments; stdin = the lines. Sets RC, OUT, ERR.
    local dir=$1; shift
    RC=0
    env -i STRATA_ONE_PROFILE="$dir/profile.txt" STRATA_ONE_PC="$dir/pc.txt" STRATA_ONE_PAIR="$dir/pair.txt" FAKE_DRAFT="${FAKE_DRAFT:-}" FAKE_SEQS="${FAKE_SEQS:-}" timeout 60 "$O/one_main_ds" --model "$dir/m.bin" --model-facts "$dir/facts.txt" "$@" > "$dir/out.txt" 2> "$dir/err.txt" || RC=$?
    OUT=$(cat "$dir/out.txt"); ERR=$(cat "$dir/err.txt")
}
has() { case "$1" in *"$2"*) return 0;; esac; return 1; }
ref() {   # $1 = count of tokens; $2 = the prompt ids "a b c": the reference of the fake, one token each line
    local n=$1; local -a t=($2); local i L last prev nx
    for ((i = 0; i < n; i++)); do
        L=${#t[@]}; last=${t[L-1]}; prev=0; if [ "$L" -ge 2 ]; then prev=${t[L-2]}; fi
        nx=$(( (last * 31 + L * 7 + prev * 13) % 100 )); t+=("$nx"); echo "$nx"
    done
}
csv() { echo "$*" | tr ' ' ','; }
tline() { printf '%s\n' "$OUT" | grep '^T ' | awk '{print $2}' | tr '\n' ' '; }
btline() { printf '%s\n' "$OUT" | grep "^BT $1 " | awk '{print $3}' | tr '\n' ' '; }
conv() { printf '%s\n' "$ERR" | grep "^CONV $1:" | cut -d: -f2 | sed 's/^ //'; }
words() { echo $*; }

# B1 --check: the STATE line. state_slot_b = 1234 + 2560 + 8
mk "$O/a" "" ""
run "$O/a" --check < /dev/null
[ "$RC" = 0 ] || fail "B --check exit $RC: $ERR $OUT"
for kv in '"paged":"0"' '"chain":"0"' '"experts":"0"' '"state_rows":"3"' '"state_slot_b":"3802"' '"image_b":"8"' '"vocab":"101"' '"max_slots":"2"'; do
    has "$OUT" "$kv" || fail "B the STATE line lacks $kv: $OUT"
done
# B2 a row that is missing or differs: exit 2 and its name
for r in head_dim index_head_dim; do
    mk "$O/r_$r" "$r" ""
    run "$O/r_$r" --check < /dev/null
    if [ "$RC" != 2 ] || ! has "$ERR" "m.$r"; then fail "B row m.$r removed: exit $RC, $ERR"; fi
done
mk "$O/r_v" "" "head_dim" "256"
run "$O/r_v" --check < /dev/null
if [ "$RC" != 2 ] || ! has "$ERR" "m.head_dim"; then fail "B m.head_dim=256: exit $RC, $ERR"; fi

# B3 one request; then a request that continues it (the rows stay); then a request that changes the last prompt token (the checkpoint comes back)
P1="5 6 7 9"
R1=$(words $(ref 6 "$P1"))
P2="$P1 $R1 11"
R2=$(words $(ref 4 "$P2"))
P3="20 21 22 23"
R3=$(words $(ref 3 "$P3"))
P4="20 21 22 30 31"
R4=$(words $(ref 3 "$P4"))
serve4() { printf 'GEN 6 %s\n' "$(csv $P1)"; sleep 0.5; printf 'GEN 4 %s\n' "$(csv $P2)"; sleep 0.5; printf 'GEN 3 %s\n' "$(csv $P3)"; sleep 0.5; printf 'GEN 3 %s\n' "$(csv $P4)"; sleep 0.5; printf 'QUIT\n'; }
for seqs in 2 1; do
    mk "$O/s$seqs" "" ""
    if [ "$seqs" = 1 ]; then sed -i 's/^max_slots 2$/max_slots 1/' "$O/s$seqs/pair.txt"; fi
    FAKE_SEQS=$seqs run "$O/s$seqs" < <(serve4)
    [ "$RC" = 0 ] || fail "B serve ($seqs conversations) exit $RC: $OUT $ERR"
    [ "$(words $(tline))" = "$R1 $R2 $R3 $R4" ] || fail "B serve ($seqs): tokens $(tline) != $R1 $R2 $R3 $R4: $OUT"
    reused=$(printf '%s\n' "$OUT" | grep '^DONE' | awk '{print $NF}' | tr '\n' ' ')
    [ "$(words $reused)" = "0 9 0 3" ] || fail "B serve ($seqs): reused counts '$reused' != 0 9 0 3 (in place, then the checkpoint): $OUT $ERR"
    has "$ERR" "restores=1" || fail "B serve ($seqs): no checkpoint restore: $ERR"
    [ "$(conv 0)" = "$P4 $(echo $R4 | awk '{print $1, $2}')" ] || fail "B serve ($seqs): the conversation is '$(conv 0)'"
done

# B4 2 conversations at once: without the drafter (the reference), then with it
Q0="3 4 5"
Q1="40 41 42 43 44 45"
E0=$(words $(ref 40 "$Q0"))
E1=$(words $(ref 33 "$Q1"))
both() { printf 'BGEN 0 40 slot_read=1 %s\nBGEN 1 33 slot_read=1 %s\n' "$(csv $Q0)" "$(csv $Q1)"; sleep 1.5; printf 'QUIT\n'; }
drop_last() { local -a a=($*); echo "${a[@]:0:${#a[@]}-1}"; }
mk "$O/m" "" ""
run "$O/m" < <(both)
[ "$RC" = 0 ] || fail "B 2 conversations exit $RC: $OUT $ERR"
[ "$(words $(btline 0))" = "$E0" ] || fail "B 2 conversations, slot 0: $(btline 0) != $E0"
[ "$(words $(btline 1))" = "$E1" ] || fail "B 2 conversations, slot 1: $(btline 1) != $E1"
has "$ERR" "specs=0 verifies=0" || fail "B without a drafter no verify pass runs: $ERR"
[ "$(conv 0)" = "$Q0 $(drop_last $E0)" ] || fail "B slot 0 holds '$(conv 0)'"
[ "$(conv 1)" = "$Q1 $(drop_last $E1)" ] || fail "B slot 1 holds '$(conv 1)'"
mk "$O/d" "" ""
FAKE_DRAFT=1 run "$O/d" < <(both)
[ "$RC" = 0 ] || fail "B the drafter run exit $RC: $OUT $ERR"
[ "$(words $(btline 0))" = "$E0" ] || fail "B with drafts, slot 0: $(btline 0) != $E0: $ERR"
[ "$(words $(btline 1))" = "$E1" ] || fail "B with drafts, slot 1: $(btline 1) != $E1: $ERR"
calls=$(printf '%s\n' "$ERR" | grep '^CALLS')
# (no drafts_multi here: with pair.draft.forest 2 this base parks each slot but the oldest while fewer than 2 slots can draft; case A, part 11, runs the forest round)
for z in "specs=0 " "verifies=0 " "drafts=0 "; do if has "$calls " "$z"; then fail "B the drafter run made no $z call: $calls"; fi; done
has "$OUT" "drafts=" || fail "B the BDONE lines give no draft count: $OUT"
# each conversation holds its prompt and its tokens (the last token is not fed); a verify window never leaves a rejected row
check_conv() {   # $1 = the slot; $2 = prompt; $3 = the tokens out
    local have want
    have=$(conv "$1"); want="$2 $(drop_last $3)"
    case "$want $(echo $3 | awk '{print $NF}')" in "$have"*) ;; *) fail "B with drafts, slot $1 holds '$have', the tokens are '$want'";; esac
}
check_conv 0 "$Q0" "$E0"
check_conv 1 "$Q1" "$E1"

# B5 the drafter with one request: the round of one slot
mk "$O/e" "" ""
E5=$(words $(ref 30 "$P1"))
FAKE_DRAFT=1 run "$O/e" < <(printf 'GEN 30 %s\n' "$(csv $P1)"; sleep 1; printf 'QUIT\n')
[ "$RC" = 0 ] || fail "B the drafter run of 1 request exit $RC: $OUT $ERR"
[ "$(words $(tline))" = "$E5" ] || fail "B the drafter run of 1 request: $(tline) != $E5: $ERR"
if has "$ERR" "specs=0 "; then fail "B the drafter run of 1 request made no verify pass: $ERR"; fi

# ---- DSREAD: the copy of the skip rule in the fake stands in the real model (ds4_model.cu forward_chunks)
if [ -f "$S/src/dsv41/ds4_model.cu" ]; then
    grep -q "int skip = std::min(n - 1, n + after - keep);" "$S/src/dsv41/ds4_model.cu" || fail "DSREAD the skip rule of the fake is not the rule of ds4_model.cu forward_chunks any more"
fi
grep -q "r.after" "$SRC" || fail "DSREAD the family does not read the after of a row"

# ---- case C: the source rules --------------------------------------------------------------------------------------------------------------------------------
code=$(sed 's://.*::' "$SRC")
for bad in 'getenv' 'f_\.fused_step' 'f_\.experts' 'f_\.chain_' 'f_\.kv_pos_bytes' 'f_\.serve_bind' 'sample_logits' 'verify_draft_logits' 'VmmPool' 'one_sched' 'class [A-Za-z]*Sched' '0\.5f'; do
    if printf '%s\n' "$code" | grep -q -- "$bad"; then fail "C the header holds '$bad'"; fi
done

echo "PASS D-FAM"
