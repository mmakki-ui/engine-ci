#!/bin/bash
# CHAIN.sh - E2 unit CHAIN: host test of engine/src/one/opt/one_chain.hpp. ASD-STE100.
# Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 6 row CHAIN. Needs g++ only (no CUDA, no model, no box).
# What it does: it checks that the removed names are gone, builds the header alone (syntax check), then a test with a toy strata_family
# (the 3 chain calls of core/one_family.hpp), the REAL strata_dr_resolve_nodes_live and the REAL kind row mtp-q4 of engine/data/one/one-alias.txt, and runs it.
# Ruling: desk/qwen4/plan/rulings/ESC-PORT-HOLES.md section 2.3 (unit CHAIN-FIX). The test makes no alias file of its own.
# It prints "PASS CHAIN" and exits 0, or it prints the failed check and exits 1. Run from any folder in WSL or Linux.
# The numbers: the cost rows and the alphas of the depth rule are the numbers of engine/tests/one/qwen4_mtp_drafter_test.cpp:251-252 (commit bb3fd89), and the
# depth rows are the depth cases of desk/qwen4/plan/e1/C5.md (the batch of step d holds the slots with depth >= d: Table C row 468-498). The hand values are in the comments.
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
C=$S/src/one/core
P=$S/src/one/opt
O=${TMPDIR:-/tmp}/one_chain_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
F="-std=c++17 -Wall -Wextra -Werror -pthread"

# 0 the names that the ruling removes are not in the header (section 2.3 items 1, 4, 7)
for w in resolve_live chain_head_fn "struct head" "struct kv" pos0 slot_reset prepare_write set_len; do
    if grep -q -- "$w" "$P/one_chain.hpp"; then echo "FAIL CHAIN: one_chain.hpp still holds '$w'"; exit 1; fi
done
ALIAS=$S/data/one/one-alias.txt
[ -f "$ALIAS" ] || { echo "FAIL CHAIN: $ALIAS does not exist"; exit 1; }
grep -q '^KIND|mtp-q4|gguf|0|1|$' "$ALIAS" || { echo "FAIL CHAIN: the row KIND|mtp-q4|gguf|0|1| is not in $ALIAS"; exit 1; }

# 1 the header alone: it must hold all of its own includes
printf '#include "one_chain.hpp"\nint main() { return 0; }\n' > "$O/alone.cpp"
g++ $F -I "$C" -I "$P" "$O/alone.cpp" -o "$O/alone"

# 2 the test
cat > "$O/chain_test.cpp" <<'CPP'
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "one_chain.hpp"

static int fails = 0;
#define CHECK(c, m) do { if (c) std::printf("ok   %s\n", m); else { std::printf("FAIL %s (line %d)\n", m, __LINE__); ++fails; } } while (0)

namespace {
bool has(const std::string& s, const std::string& t) { return s.find(t) != std::string::npos; }
struct Log {   // a log file that the test reads back
    FILE* f;
    Log() : f(std::tmpfile()) {}
    ~Log() { if (f) std::fclose(f); }
    std::string str() {
        std::fflush(f);
        std::rewind(f);
        std::string s;
        char b[512];
        size_t n;
        while ((n = std::fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
        return s;
    }
};
struct Facts {
    strata_oc_facts f;
    Facts() { strata_oc_facts_init(&f); }
    ~Facts() { strata_oc_facts_free(&f); }
    void s(const char* k, const char* v) { strata_oc_set(&f, k, v); }
};
struct Tree {   // a chain tree with its own arrays
    std::vector<int32_t> tok; std::vector<int16_t> par; std::vector<uint8_t> dep, src; std::vector<float> sc;
    strata_dr_tree t;
    explicit Tree(int cap) : tok((size_t) cap, 0), par((size_t) cap, 0), dep((size_t) cap, 0), src((size_t) cap, 0), sc((size_t) cap, 0.f) {
        t.n = 0; t.cap = cap; t.tok = tok.data(); t.parent = par.data(); t.depth = dep.data(); t.score = sc.data(); t.src = src.data();
    }
    Tree(const Tree&) = delete;
};

// ---- the toy family: the port strata_family of core/one_family.hpp with the 3 chain calls. Each call writes one event to `ev`. ----
// The chain must call chain_head, chain_observe and chain_catch_up only. A call of step, commit, slot_reset or slot_open is a fault of the chain: the test counts them.
std::string g_profile;                       // the profile file of the live depth (data of this test; the function under test is the real one)
struct Fam {
    strata_family f;
    struct Call { int step; std::vector<int> slots; std::vector<int64_t> pos; std::vector<int32_t> tok; };
    std::vector<Call> calls;
    int fail_step = 0;                       // the chain_head call that fails (0 = none)
    int observe_n = 0, observe_rc = 0, observe_rows = 0, observe_slot = -1, observe_ntaps = 0; int64_t observe_p0 = -1; const void* observe_ptr = nullptr;
    int catch_n = 0, catch_rc = 0, catch_slot = -1; int64_t catch_end = -1, catch_fail_end = -1;   // catch_fail_end: the call with this end fails
    int n_step = 0, n_commit = 0, n_reset = 0, n_slot_open = 0;       // the calls that the chain must NOT make
    std::vector<std::string> ev;             // "H<step>" head, "O<slot>:<p0>x<n>" observe, "C<slot>:<end>" catch-up (in the order of the calls)
    Fam();
};
Fam* of(strata_family* f) { return static_cast<Fam*>(f->self); }
std::string evs(char k, int slot, int64_t a, int n = -1) {
    char b[96];
    if (n < 0) std::snprintf(b, sizeof b, "%c%d:%lld", k, slot, (long long) a);
    else std::snprintf(b, sizeof b, "%c%d:%lldx%d", k, slot, (long long) a, n);
    return b;
}
int fam_head(strata_family* f, const int* slots, const int64_t* pos, const int32_t* tok, int n, int step, int32_t* next) {
    Fam* m = of(f);
    Fam::Call c;
    c.step = step;
    for (int i = 0; i < n; ++i) { c.slots.push_back(slots[i]); c.pos.push_back(pos[i]); c.tok.push_back(tok[i]); next[i] = tok[i] + 1; }   // the toy head: the next token is the token + 1
    m->calls.push_back(c);
    m->ev.push_back("H" + std::to_string(step));
    return step == m->fail_step ? -1 : 0;
}
int fam_observe(strata_family* f, int slot, const strata_dr_taps* taps, int64_t p0, int n) {
    Fam* m = of(f);
    ++m->observe_n; m->observe_slot = slot; m->observe_p0 = p0; m->observe_rows = n;
    m->observe_ntaps = taps != nullptr ? taps->n_taps : -1;
    m->observe_ptr = taps != nullptr && taps->ptrs != nullptr ? taps->ptrs[0] : nullptr;
    m->ev.push_back(evs('O', slot, p0, n));
    return m->observe_rc;
}
int fam_catch_up(strata_family* f, int slot, int64_t end) {
    Fam* m = of(f);
    ++m->catch_n; m->catch_slot = slot; m->catch_end = end;
    m->ev.push_back(evs('C', slot, end));
    return end == m->catch_fail_end ? -1 : m->catch_rc;
}
// the required calls: the toy sets them so that strata_fam_valid holds; the chain never calls them
int fam_accepts(strata_family*, const strata_one_facts*, char*, size_t) { return 0; }
int fam_open(strata_family*, const strata_reader*, char*, size_t) { return 0; }
void fam_close(strata_family*) {}
const strata_fam_state* fam_spec(strata_family*, int* n) { *n = 0; return nullptr; }
int fam_slot_open(strata_family* f, int) { ++of(f)->n_slot_open; return 0; }
void fam_slot_reset(strata_family* f, int) { ++of(f)->n_reset; }
int fam_step(strata_family* f, const strata_fam_batch*, strata_fam_out*) { ++of(f)->n_step; return 0; }
int fam_commit(strata_family* f, int, int) { ++of(f)->n_commit; return 0; }
int fam_save(strata_family*, int, int64_t, void*) { return -1; }
int fam_restore(strata_family*, int, int64_t, const void*) { return -1; }
Fam::Fam() {
    std::memset(&f, 0, sizeof f);
    f.accepts = &fam_accepts; f.open = &fam_open; f.close = &fam_close; f.spec = &fam_spec; f.slot_open = &fam_slot_open; f.slot_reset = &fam_slot_reset;
    f.step = &fam_step; f.commit = &fam_commit; f.save = &fam_save; f.restore = &fam_restore;
    f.chain_head = &fam_head; f.chain_observe = &fam_observe; f.chain_catch_up = &fam_catch_up;
    f.self = this;
}
bool no_other_call(const Fam& m) { return m.n_step == 0 && m.n_commit == 0 && m.n_reset == 0 && m.n_slot_open == 0; }

one_chain::cfg make_cfg() {
    one_chain::cfg c;
    c.max_slots = 4; c.win_cap = 8; c.profile_path = g_profile.c_str(); c.engine = "toy"; c.kind = "mtp-q4";
    c.rows_default = 16; c.per_tok_default = 1000;
    return c;
}
strata_dr_needs make_needs() {
    strata_dr_needs n;
    std::memset(&n, 0, sizeof n);
    n.n_taps = 1; n.tap_ids[0] = -1; n.tap_width = 64; n.tap_positions = STRATA_DR_TAP_STEP; n.needs_embed = 1; n.needs_head = 1;
    n.kv_kind = STRATA_DR_KV_GROW; n.kv_bytes_pos = 4096; n.card_fixed_bytes = 12345; n.vocab_size = 1000; n.hidden_size = 64;
    n.forms = 99; n.per_slot_state = 0; n.block = 7; n.sampled = 1;   // the chain must overwrite these four
    return n;
}
void cost_facts(Facts& c) {   // engine/tests/one/qwen4_mtp_drafter_test.cpp:251-252 (bb3fd89)
    c.s("pair.draft.fixed_us", "100"); c.s("pair.verify.fixed_us", "10000"); c.s("pair.verify.node_us", "300"); c.s("pair.mtp.draft_step_us", "800");
    c.s("pair.mtp.alpha_1", "0.8"); c.s("pair.mtp.alpha_2", "0.6"); c.s("pair.mtp.alpha_3", "0.5"); c.s("pair.mtp.alpha_4", "0.4");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: chain_test <scratch dir> <engine/data/one/one-alias.txt>\n"); return 2; }
    const std::string tmp = argv[1];
    std::string why;
    // The REAL alias file (the row KIND|mtp-q4|gguf|0|1|) and the REAL live depth function. The profile is the data of the test: 2 rows of the form of the profile of the core.
    setenv("STRATA_ONE_ALIAS", argv[2], 1);
    setenv("STRATA_ONE_DRAFTER", "mtp-q4", 1);
    g_profile = tmp + "/profile.txt";
    {
        FILE* pf = std::fopen(g_profile.c_str(), "wb");
        std::fputs("FORM|one-profile-1\n"
                   "FAMILY|flat-moe|m.n_routed_experts>0\n"
                   "SET|STRATA_ONE_DRAFT_NODES|5|m.drafter.layers>0,m.arch=qwen4exp,r.parallel<=1,r.ctx<=8192|row A (d = 4)\n"
                   "SET|STRATA_ONE_DRAFT_NODES|3|m.drafter.layers>0,m.arch=qwen4exp,r.parallel<=4,r.ctx<=131072|row B (d = 2)\n", pf);
        std::fclose(pf);
    }

    // ===== case 1: the depth rule on numbers (hand values) =====
    {
        Facts c; cost_facts(c);
        one_chain::cost mc;
        CHECK(one_chain::cost_from_facts(&c.f, &mc, &why) && mc.known() && mc.n_alpha == 4, "case 1: the cost rows are read (4 alphas)");
        CHECK(std::fabs(one_chain::joint(mc, 1) - 0.8) < 1e-12 && std::fabs(one_chain::joint(mc, 3) - 0.24) < 1e-12 && one_chain::joint(mc, 0) == 1.0, "case 1: joint = 0.8, 0.8 x 0.6 x 0.5 = 0.24, joint(0) = 1");
        CHECK(std::fabs(one_chain::joint(mc, 6) - 0.8 * 0.6 * 0.5 * 0.4 * 0.4 * 0.4) < 1e-12, "case 1: beyond alpha_4 the last alpha stands");
        // rate(d) = (1 + sum joint) / (100 + 800 d + 10000 + 300 (1 + d)): d0 9.709e-5, d1 1.5652e-4, d2 1.8095e-4, d3 1.8394e-4, d4 1.7676e-4, d5 1.6694e-4, d6 1.5704e-4
        CHECK(one_chain::best_depth(mc, 0) == 0 && one_chain::best_depth(mc, 1) == 1 && one_chain::best_depth(mc, 2) == 2 && one_chain::best_depth(mc, 3) == 3, "case 1: best depth for d_max 0, 1, 2, 3 = 0, 1, 2, 3 (the rate rises to d = 3)");
        CHECK(one_chain::best_depth(mc, 4) == 3 && one_chain::best_depth(mc, 6) == 3, "case 1: best depth for d_max 4 and 6 = 3 (the rate falls after d = 3)");
        one_chain::cost dear = mc; dear.draft_step_us = 1e6;
        one_chain::cost cheap = mc; cheap.draft_step_us = 1.0; cheap.draft_fixed_us = 0;   // hand: d4 2.274e-4 > d3 2.2494e-4 > d5 2.2486e-4
        one_chain::cost none;
        CHECK(one_chain::best_depth(dear, 6) == 0, "case 1: a very dear draft step gives depth 0");
        CHECK(one_chain::best_depth(cheap, 6) == 4, "case 1: a cheap draft step gives depth 4");
        one_chain::cost tie;   // hand: draft_fixed 0, step 100, verify_fixed 100, node 100, alpha_1 = 1: rate(0) = 1/200 = rate(1) = 2/400: a tie goes to the lower depth
        tie.draft_step_us = 100; tie.verify_fixed_us = 100; tie.verify_node_us = 100; tie.alpha[0] = 1.0; tie.n_alpha = 1;
        CHECK(one_chain::best_depth(tie, 1) == 0, "case 1: a tie of the rate goes to the lower depth");
        CHECK(one_chain::best_depth(none, 4) == 4 && one_chain::best_depth(none, -1) == 0, "case 1: no cost rows: the depth of the row stands");
        c.s("pair.mtp.alpha_2", "1.5");
        CHECK(!one_chain::cost_from_facts(&c.f, &mc, &why) && has(why, "pair.mtp.alpha_2"), "case 1: an alpha above 1 is a fault that names the fact");
        Facts gap; gap.s("pair.mtp.alpha_1", "0.5"); gap.s("pair.mtp.alpha_3", "0.5");
        CHECK(!one_chain::cost_from_facts(&gap.f, &mc, &why) && has(why, "pair.mtp.alpha_3"), "case 1: alpha_3 without alpha_2 is a fault");

        // d_fit: rows 5 (S = 1), forest 20, window, room (engine/tests/one/qwen4_mtp_drafter_test.cpp:233-248)
        Facts r; r.s("m.reserve.m_solo", "5"); r.s("m.reserve.m_forest_cap", "20");
        CHECK(one_chain::d_fit(&r.f, 16, 1000, 1, -1, 16, &why) == 4, "case 1: d_fit S = 1: 5 rows -> d = 4");
        CHECK(one_chain::d_fit(&r.f, 16, 1000, 4, -1, 16, &why) == 4, "case 1: d_fit S = 4: 20 / 4 = 5 rows -> d = 4");
        CHECK(one_chain::d_fit(&r.f, 16, 1000, 9, -1, 16, &why) == 1, "case 1: d_fit S = 9: 20 / 9 = 2 rows -> d = 1");
        CHECK(one_chain::d_fit(&r.f, 16, 1000, 20, -1, 16, &why) == 0, "case 1: d_fit S = 20: 1 row -> d = 0");
        CHECK(one_chain::d_fit(&r.f, 16, 1000, 1, -1, 3, &why) == 2, "case 1: d_fit: the window cap 3 gives d = 2");
        CHECK(one_chain::d_fit(&r.f, 16, 1000, 1, 3000, 16, &why) == 2 && one_chain::d_fit(&r.f, 16, 1000, 1, 2999, 16, &why) == 1, "case 1: d_fit: the room of 3 rows gives d = 2, one byte less gives d = 1");
        CHECK(one_chain::d_fit(&r.f, 16, 1000, 2, 3000, 16, &why) == 0 && one_chain::d_fit(&r.f, 16, 1000, 2, 4000, 16, &why) == 1, "case 1: d_fit: two slots share the room");
        r.s("m.reserve.verify_tok_kib", "1");
        CHECK(one_chain::d_fit(&r.f, 16, 1000, 1, 3 * 1024, 16, &why) == 2, "case 1: d_fit: the row verify_tok_kib replaces per_tok_default");
        Facts bad; bad.s("m.reserve.m_solo", "0");
        CHECK(one_chain::d_fit(&bad.f, 16, 1000, 1, -1, 16, &why) == -1 && has(why, "m.reserve.m_solo"), "case 1: d_fit: a row that is not valid is a fault that names it");
        Facts none_rows;
        CHECK(one_chain::d_fit(&none_rows.f, 16, 1000, 1, -1, 16, &why) == 15, "case 1: d_fit: no row, rows_default 16 -> d = 15");
        CHECK(one_chain::d_fit(&r.f, 16, 1000, 0, -1, 16, &why) == -1, "case 1: d_fit: S = 0 is a fault");
    }

    // ===== case 2: open: the kind rows (the real alias file), the needs, the records, the refusals =====
    {
        Facts f; cost_facts(f);
        { Fam m; Log lg; one_chain::chain ch(&m.f, &f.f, make_cfg(), lg.f);
          strata_one_state_reset();
          const int rc = ch.open(make_needs(), nullptr);
          const std::string t = lg.str();
          CHECK(rc == 0, "case 2: the kind row mtp-q4 (supported) of the real alias file opens the chain");
          CHECK(ch.needs()->forms == STRATA_DR_FORM_CHAIN && ch.needs()->per_slot_state == 1 && ch.needs()->block == 0 && ch.needs()->sampled == 0, "case 2: the chain sets forms = chain, per_slot_state = 1, block = 0, sampled = 0");
          CHECK(ch.needs()->card_fixed_bytes == 12345 && ch.needs()->vocab_size == 1000 && ch.needs()->kv_bytes_pos == 4096, "case 2: the other needs are the needs of the family");
          CHECK(has(t, "\"tp\":\"OPEN\",\"engine\":\"toy\",\"kind\":\"mtp-q4\"") && has(t, "\"card_bytes\":12345") && has(t, "\"form\":\"chain\"") && has(t, "\"verify_exact\":1"), "case 2: one [one-drafter] OPEN record with the engine, the kind, the card bytes, the form chain");
          const char* sk = strata_one_state_get("drafter", "kind"); const char* sa = strata_one_state_get("drafter", "active"); const char* se = strata_one_state_get("drafter", "engine"); const char* sv = strata_one_state_get("drafter", "via");
          CHECK(sk && sa && se && sv && std::string(sk) == "mtp-q4" && std::string(sa) == "1" && std::string(se) == "toy" && std::string(sv) == "one", "case 2: the STATE group drafter: via one, engine toy, kind mtp-q4, active 1");
          CHECK(no_other_call(m) && m.calls.empty() && m.ev.empty(), "case 2: open calls no call of the family"); }
        // drop: 0 = none, 1 = chain_head, 2 = chain_observe, 3 = chain_catch_up, 4 = no family (a null pointer)
        struct Case { const char* name; const char* kind; const char* fam_refuse; int slots, win, drop; const char* want; };
        const Case cases[] = {
            {"unknown kind", "mtp-none", nullptr, 4, 8, 0, "no KIND row for mtp-none"},
            {"retired stub kind (not in the core table)", "dflash", nullptr, 4, 8, 0, "no KIND row for dflash"},
            {"no chain_head", "mtp-q4", nullptr, 4, 8, 1, "chain_head"},
            {"no chain_observe (all 3 or none)", "mtp-q4", nullptr, 4, 8, 2, "chain_observe"},
            {"no chain_catch_up (all 3 or none)", "mtp-q4", nullptr, 4, 8, 3, "chain_catch_up"},
            {"no family", "mtp-q4", nullptr, 4, 8, 4, "chain_head"},
            {"the family refuses", "mtp-q4", "the dims do not fit", 4, 8, 0, "the dims do not fit"},
            {"max_slots 0", "mtp-q4", nullptr, 0, 8, 0, "max_slots < 1"},
            {"win_cap 1", "mtp-q4", nullptr, 4, 1, 0, "win_cap < 2"},
        };
        for (const Case& k : cases) {
            Fam m; Log lg; one_chain::cfg c = make_cfg(); c.kind = k.kind; c.max_slots = k.slots; c.win_cap = k.win;
            if (k.drop == 1) m.f.chain_head = nullptr;
            if (k.drop == 2) m.f.chain_observe = nullptr;
            if (k.drop == 3) m.f.chain_catch_up = nullptr;
            one_chain::chain ch(k.drop == 4 ? nullptr : &m.f, &f.f, c, lg.f);
            const int rc = ch.open(make_needs(), k.fam_refuse);
            const std::string t = lg.str();
            const std::string msg = std::string("case 2: refused: ") + k.name;
            CHECK(rc == -1 && has(t, "\"tp\":\"REFUSED\"") && has(t, k.want) && has(t, "[one-fault] one-drafter:"), msg.c_str());
        }
        { Fam m; Log lg; Facts g; cost_facts(g); g.s("pair.mtp.alpha_2", "9"); one_chain::chain ch(&m.f, &g.f, make_cfg(), lg.f);
          CHECK(ch.open(make_needs(), nullptr) == -1 && has(lg.str(), "pair.mtp.alpha_2"), "case 2: refused: a bad cost row names the fact"); }
    }

    // ===== case 3: the live depth (on_regime) and the depth of a slot =====
    Facts rows; cost_facts(rows); rows.s("m.reserve.m_solo", "5"); rows.s("m.reserve.m_forest_cap", "20");
    rows.s("m.arch", "qwen4exp"); rows.s("m.drafter.layers", "1"); rows.s("m.n_routed_experts", "256");   // the facts that the 2 profile rows read
    rows.s("pair.reserve_mib", "7");   // U-ADAPT-CORE: the pair file of Qwen4 carries a reserve row; STRICT with no reserve data is a fault of the profile resolve (one_params.hpp), so the strict case needs one
    {
        Fam m; Log lg; one_chain::chain ch(&m.f, &rows.f, make_cfg(), lg.f);
        CHECK(ch.open(make_needs(), nullptr) == 0, "case 3: open");
        CHECK(ch.on_regime(1, 4096, -1) == 0 && ch.live_nodes() == 5 && ch.d_fit_now() == 4, "case 3: (1, 4K): the profile row A gives 5 nodes, d_fit 4 (the real strata_dr_resolve_nodes_live)");
        CHECK(has(lg.str(), "\"tp\":\"NODES\",\"src\":\"profile\",\"parallel\":1,\"ctx\":4096,\"row_nodes\":5,\"d_fit\":4,\"nodes\":5,\"clamped\":0"), "case 3: the core writes its [one-drafter] NODES record (source profile)");
        CHECK(ch.on_regime(1, 100000, -1) == 0 && ch.live_nodes() == 3, "case 3: (1, 100K): the row gives 3 nodes");
        CHECK(ch.on_regime(4, 32000, -1) == 0 && ch.live_nodes() == 3 && ch.d_fit_now() == 4, "case 3: (4, 32K): 3 nodes, d_fit 4");
        CHECK(ch.on_regime(9, 131072, -1) == 1 && ch.live_nodes() == 2 && ch.d_fit_now() == 1, "case 3: (9, 128K): no row, not strict: 1 + d_fit = 2 nodes, return 1");
        CHECK(ch.on_regime(1, 4096, 2000) == 0 && ch.live_nodes() == 2 && ch.d_fit_now() == 1, "case 3: (1, 4K) with a room of 2 rows: d_fit 1, the row of 5 nodes is clamped to 2");
        CHECK(ch.regime_changes() == 5, "case 3: 5 regime changes counted");
        CHECK(ch.on_regime(0, 1, -1) == -1 && has(lg.str(), "S is below 1"), "case 3: a fault of d_fit gives -1");
        setenv("STRATA_ONE_STRICT", "1", 1);
        CHECK(ch.on_regime(9, 131072, -1) == -1 && has(lg.str(), "[one-fault] one-drafter: missing or invalid STRATA_ONE_DRAFT_NODES row for (r.parallel=9, r.ctx=131072)"), "case 3: no row and STRATA_ONE_STRICT=1: the live depth call of the core gives -1 and its [one-fault] line");
        unsetenv("STRATA_ONE_STRICT");
        setenv("STRATA_ONE_DRAFT_NODES", "3", 1);
        CHECK(ch.on_regime(1, 4096, -1) == 0 && ch.live_nodes() == 3, "case 3: the user value STRATA_ONE_DRAFT_NODES=3 wins over the profile row (the core rule)");
        setenv("STRATA_ONE_DRAFT_NODES", "65", 1);
        CHECK(ch.on_regime(1, 4096, -1) == -1 && has(lg.str(), "STRATA_ONE_DRAFT_NODES=\"65\" is not in 1.."), "case 3: the user value 65 is a fault of the core");
        unsetenv("STRATA_ONE_DRAFT_NODES");
        CHECK(ch.on_regime(1, 4096, -1) == 0 && ch.live_nodes() == 5, "case 3: back to (1, 4K): the depth is evaluated again");
        strata_dr_rule_state()->on = 0;
        CHECK(ch.resolve_slot_depth(0, 100) == 4, "case 3: the rule off: the live depth 4");
        strata_dr_rule_state()->on = 1; strata_dr_rule_state()->plain_ctx = 2048; strata_dr_rule_state()->hybrid = 1; strata_dr_rule_state()->user_on = 0;
        CHECK(ch.resolve_slot_depth(0, 100) == 3, "case 3: the rule on: the cost cut gives 3 for a live depth of 4 (hand value of case 1)");
        CHECK(ch.resolve_slot_depth(0, 2047) == 3 && ch.resolve_slot_depth(0, 2048) == 0 && ch.resolve_slot_depth(0, 5000) == 0, "case 3: the plain-step rule: depth 0 from the context 2048 on a hybrid card");
        std::memset(strata_dr_rule_state(), 0, sizeof(strata_dr_rule));
        Fam m2; Log lg2; Facts nf; one_chain::chain c2(&m2.f, &nf.f, make_cfg(), lg2.f);
        CHECK(c2.resolve_slot_depth(0, 1) == 0, "case 3: live_nodes 1 (no regime yet): depth 0");
    }

    // ===== case 4: the chain loop: the batch of step d holds the slots with depth >= d =====
    {
        Fam m; Log lg; one_chain::chain ch(&m.f, &rows.f, make_cfg(), lg.f);
        ch.open(make_needs(), nullptr);
        for (int s = 0; s < 4; ++s) ch.open_slot(s, &why);
        const int slots[4] = {0, 1, 2, 3};
        const int64_t apos[4] = {100, 200, 300, 400};
        const int32_t atok[4] = {10, 20, 30, 40};
        const int depth[4] = {3, 1, 0, 2};
        std::vector<std::unique_ptr<Tree>> tr;
        std::vector<strata_dr_tree> arr;
        for (int i = 0; i < 4; ++i) { tr.emplace_back(new Tree(8)); arr.push_back(tr.back()->t); }
        CHECK(ch.draft_step(slots, 4, apos, atok, depth, arr.data(), &why), "case 4: draft_step over 4 slots with the depths 3, 1, 0, 2");
        CHECK(m.calls.size() == 3 && m.calls[0].step == 1 && m.calls[1].step == 2 && m.calls[2].step == 3, "case 4: chain_head is called 3 times: the steps 1, 2, 3");
        CHECK(m.calls[0].slots == std::vector<int>({0, 1, 3}) && m.calls[0].pos == std::vector<int64_t>({100, 200, 400}) && m.calls[0].tok == std::vector<int32_t>({10, 20, 40}), "case 4: step 1: the slots 0, 1, 3 (depth >= 1) with the anchor position and the anchor token");
        CHECK(m.calls[1].slots == std::vector<int>({0, 3}) && m.calls[1].pos == std::vector<int64_t>({100, 400}) && m.calls[1].tok == std::vector<int32_t>({11, 41}), "case 4: step 2: the batch shrinks to the slots 0, 3 (depth >= 2); the token is the draft of step 1");
        CHECK(m.calls[2].slots == std::vector<int>({0}) && m.calls[2].tok == std::vector<int32_t>({12}), "case 4: step 3: the slot 0 only (depth 3)");
        CHECK(ch.batches() == 3 && ch.batch_slots() == 6 && ch.steps() == 4 && ch.nodes() == 10, "case 4: the counters: 3 batches, 6 slot rows, 4 steps, 10 nodes (4 + 2 + 1 + 3)");
        bool chain_ok = arr[0].n == 4 && arr[1].n == 2 && arr[2].n == 1 && arr[3].n == 3;
        for (int i = 0; i < 4; ++i) for (int k = 0; k < arr[i].n; ++k) {
            chain_ok = chain_ok && arr[i].tok[k] == atok[i] + k && arr[i].depth[k] == k && arr[i].parent[k] == (k == 0 ? -1 : k - 1);
        }
        CHECK(chain_ok, "case 4: each tree is a chain: tok = anchor + k, parent k - 1, depth k, n = 1 + depth");
        one_chain::cost mc; one_chain::cost_from_facts(&rows.f, &mc, &why);
        CHECK(std::fabs(arr[0].score[1] - 0.8f) < 1e-6 && std::fabs(arr[0].score[3] - 0.24f) < 1e-6 && arr[0].score[0] == 1.0f && std::fabs(arr[3].score[2] - (float) (0.8 * 0.6)) < 1e-6, "case 4: the score of a node is the joint survival: 0.8, 0.8 x 0.6, 0.24");
        CHECK(no_other_call(m) && m.observe_n == 0 && m.catch_n == 0 && m.ev == std::vector<std::string>({"H1", "H2", "H3"}), "case 4: the chain calls chain_head 3 times and no other call (no room call, no step, no commit, no slot call)");
        CHECK(ch.anchor_pos(0) == 100 && ch.anchor_tok(3) == 40 && ch.slot_at(0)->depth == 3, "case 4: the slot keeps its anchor and its depth");

        // the faults of the loop (C5.md Table C row 450-458: depth against win_cap and the tree cap)
        const int d8[1] = {8}; const int s0[1] = {0}; const int64_t p0[1] = {100}; const int32_t t0[1] = {10};
        Tree big(8); strata_dr_tree b1[1] = {big.t};
        CHECK(!ch.draft_step(s0, 1, p0, t0, d8, b1, &why) && has(why, "win_cap"), "case 4: fault: depth 8 with win_cap 8 (1 + depth > win_cap)");
        const int d3[1] = {3}; Tree small(3); strata_dr_tree b2[1] = {small.t};
        CHECK(!ch.draft_step(s0, 1, p0, t0, d3, b2, &why) && has(why, "no room"), "case 4: fault: a tree of 3 nodes for depth 3");
        const int dm[1] = {-1};
        CHECK(!ch.draft_step(s0, 1, p0, t0, dm, b1, &why) && has(why, "win_cap"), "case 4: fault: a depth below 0");
        ch.close_slot(3);
        const int s3[1] = {3}; const int d1[1] = {1};
        CHECK(!ch.draft_step(s3, 1, p0, t0, d1, b1, &why) && has(why, "slot 3 is not open"), "case 4: fault: a slot that is not open");
        m.calls.clear(); m.fail_step = 2;
        const int sd[2] = {0, 1}; const int64_t pd[2] = {100, 200}; const int32_t td[2] = {10, 20}; const int dd[2] = {3, 3};
        Tree x0(8), x1(8); strata_dr_tree b3[2] = {x0.t, x1.t};
        CHECK(!ch.draft_step(sd, 2, pd, td, dd, b3, &why) && has(why, "chain_head failed at step 2") && m.calls.size() == 2, "case 4: fault: a chain_head that fails at step 2 stops the loop and names the step");
    }

    // ===== case 5: the result: ONE owner of the commit =====
    {
        Fam m; Log lg; one_chain::chain ch(&m.f, &rows.f, make_cfg(), lg.f);
        ch.open(make_needs(), nullptr);
        ch.on_regime(1, 4096, -1);
        for (int s = 0; s < 3; ++s) ch.open_slot(s, &why);
        const int slots[3] = {0, 1, 2};
        const int64_t apos[3] = {100, 200, 300};
        const int32_t atok[3] = {10, 20, 30};
        const int depth[3] = {3, 2, 0};
        std::vector<std::unique_ptr<Tree>> tr; std::vector<strata_dr_tree> arr;
        for (int i = 0; i < 3; ++i) { tr.emplace_back(new Tree(8)); arr.push_back(tr.back()->t); }
        CHECK(ch.draft_step(slots, 3, apos, atok, depth, arr.data(), &why), "case 5: draft_step over 3 slots (depth 3, 2, 0)");
        strata_drafter* d = ch.port();
        int path2[2] = {0, 1};
        d->result(d, 0, &arr[0], path2, 2);
        CHECK(ch.anchor_pos(0) == 102 && ch.emitted() == 2, "case 5: result with n_emit 2 on depth 3: the anchor moves 100 -> 102");
        CHECK(no_other_call(m) && m.catch_n == 0 && m.observe_n == 0, "case 5: result calls no commit, no step, no catch-up (the commit and the rewind belong to the loop)");
        int path4[4] = {0, 1, 2, 3};
        d->result(d, 1, &arr[1], path4, 4);
        CHECK(ch.anchor_pos(1) == 200 && has(lg.str(), "keeps 4 rows of a window of 3") && ch.emitted() == 2, "case 5: result with n_emit 4 on depth 2: a fault, the slot does not move");
        int pathb[2] = {0, 2};
        d->result(d, 1, &arr[1], pathb, 2);
        CHECK(ch.anchor_pos(1) == 200 && has(lg.str(), "the path of a chain is the nodes 0, 1, 2"), "case 5: a path that is not 0, 1, 2 is a fault");
        d->result(d, 2, &arr[2], path2, 1);   // depth 0: the round ran no head: the catch-up rows
        CHECK(ch.anchor_pos(2) == 301 && m.catch_n == 1 && m.catch_slot == 2 && m.catch_end == 301, "case 5: depth 0, rule off: catch_up(slot 2, 301)");
        // plain step: no catch-up from the context 2048 on a hybrid card
        strata_dr_rule_state()->on = 1; strata_dr_rule_state()->plain_ctx = 2048; strata_dr_rule_state()->hybrid = 1;
        const int64_t far[1] = {5000}; const int32_t ft[1] = {1}; const int s2[1] = {2}; const int d0[1] = {0};
        Tree f1(8); strata_dr_tree b4[1] = {f1.t};
        ch.draft_step(s2, 1, far, ft, d0, b4, &why);
        const int before = m.catch_n;
        d->result(d, 2, &b4[0], path2, 1);
        CHECK(m.catch_n == before && ch.anchor_pos(2) == 5001, "case 5: depth 0 on a plain step (context 5000): no catch-up");
        std::memset(strata_dr_rule_state(), 0, sizeof(strata_dr_rule));
        m.catch_rc = -1;
        ch.draft_step(s2, 1, far, ft, d0, b4, &why);
        CHECK(!ch.keep_window(2, 1, -1, &why) && has(why, "refused the catch-up"), "case 5: a catch_up that fails is a fault of keep_window");
        // new_tok >= 0 sets the anchor token; -1 keeps it
        Fam m3; Log lg3; one_chain::chain c3(&m3.f, &rows.f, make_cfg(), lg3.f);
        c3.open(make_needs(), nullptr); c3.open_slot(0, &why);
        Tree g(8); strata_dr_tree b5[1] = {g.t}; const int s00[1] = {0}; const int d2[1] = {2}; const int64_t p5[1] = {50}; const int32_t t5[1] = {5};
        c3.draft_step(s00, 1, p5, t5, d2, b5, &why);
        CHECK(c3.keep_window(0, 2, 99, &why) && c3.anchor_tok(0) == 99 && c3.anchor_pos(0) == 52, "case 5: keep_window with a verify token sets the anchor token and moves the anchor");
        CHECK(c3.keep_window(0, 0, -1, &why) == false, "case 5: keep_window with n_keep 0 is a fault");
        CHECK(no_other_call(m) && no_other_call(m3), "case 5: no case of keep_window calls commit, step or slot_reset");
    }

    // ===== case 6: the port verbs: propose (clamps and the cut rule), observe, reset, save, restore, open, close =====
    {
        Fam m; Log lg; one_chain::chain ch(&m.f, &rows.f, make_cfg(), lg.f);
        ch.open(make_needs(), nullptr);
        ch.on_regime(1, 4096, -1);   // 5 nodes: the live depth 4
        ch.open_slot(0, &why);
        strata_drafter* d = ch.port();
        Tree t(8);
        strata_dr_budget none; std::memset(&none, 0, sizeof none);
        CHECK(d->propose(d, 0, 10, 100, nullptr, &t.t) == 5 && t.t.n == 5 && t.tok[4] == 14, "case 6: propose: the live depth 4: 5 nodes, tokens 10 .. 14");
        CHECK(d->propose(d, 0, 10, 100, &none, &t.t) == 5, "case 6: propose with an empty budget: 5 nodes");
        strata_dr_budget b = none; b.max_depth = 2;
        CHECK(d->propose(d, 0, 10, 100, &b, &t.t) == 3 && t.t.n == 3, "case 6: propose with max_depth 2: 3 nodes");
        b = none; b.max_nodes = 2;
        CHECK(d->propose(d, 0, 10, 100, &b, &t.t) == 2, "case 6: propose with max_nodes 2: 2 nodes");
        b = none; b.max_nodes = 1;
        CHECK(d->propose(d, 0, 10, 100, &b, &t.t) == 0 && t.t.n == 1, "case 6: propose with max_nodes 1: no draft (return 0), the tree holds the anchor");
        b = none; b.max_depth = 3; b.node_us = 300; b.fixed_us = 10000; b.draft_us = 100; b.chain_only = 0;
        CHECK(d->propose(d, 0, 10, 100, &b, &t.t) == 4 && t.t.n == 4 && t.tok[3] == 13, "case 6: the cut rule of the core keeps the chain of depth 3 (budget with a node cost)");
        Tree s3(3);
        CHECK(d->propose(d, 0, 10, 100, nullptr, &s3.t) == 3, "case 6: a tree of 3 nodes: the depth is clamped to 2");
        strata_dr_rule_state()->on = 1; strata_dr_rule_state()->plain_ctx = 2048; strata_dr_rule_state()->hybrid = 1;
        CHECK(d->propose(d, 0, 10, 100, nullptr, &t.t) == 4, "case 6: the rule on: the cost cut gives depth 3: 4 nodes");
        CHECK(d->propose(d, 0, 10, 5000, nullptr, &t.t) == 0 && t.t.n == 1, "case 6: a plain step (context 5000): no draft");
        std::memset(strata_dr_rule_state(), 0, sizeof(strata_dr_rule));
        m.fail_step = 1;
        CHECK(d->propose(d, 0, 10, 100, nullptr, &t.t) == 0 && has(lg.str(), "[one-drafter] FAULT: mtp-q4 slot 0: chain_head failed at step 1"), "case 6: a chain_head that fails: return 0 and one FAULT line");
        m.fail_step = 0;
        CHECK(d->propose(d, 3, 10, 100, nullptr, &t.t) == 0 && has(lg.str(), "slot 3 is not open"), "case 6: a slot that is not open: return 0 and one FAULT line");
        CHECK(d->propose(d, 0, 10, 100, nullptr, nullptr) == 0, "case 6: no tree: return 0");

        // observe
        float rowsf[8] = {0};
        const void* ptrs[1] = {rowsf};
        strata_dr_taps taps; taps.n_taps = 1; taps.tap_width = 2; taps.ptrs = ptrs;
        d->observe(d, 0, &taps, 50, 4);
        CHECK(m.observe_n == 1 && m.observe_slot == 0 && m.observe_ptr == rowsf && m.observe_ntaps == 1 && m.observe_p0 == 50 && m.observe_rows == 4, "case 6: observe gives the strata_dr_taps (the tap rows), p0 and n to chain_observe");
        d->observe(d, 0, nullptr, 50, 4);
        CHECK(m.observe_n == 1 && has(lg.str(), "mtp-q4 observe: no tap"), "case 6: observe with no tap: one FAULT line, no call");
        d->observe(d, 2, &taps, 50, 4);
        CHECK(m.observe_n == 1 && has(lg.str(), "slot 2 is not open"), "case 6: observe on a slot that is not open: FAULT, no call");
        d->observe(d, 0, &taps, 50, 0);
        CHECK(m.observe_n == 1 && has(lg.str(), "observe: no rows"), "case 6: observe with 0 rows: FAULT, no call");
        m.observe_rc = -1;
        d->observe(d, 0, &taps, 54, 2);
        CHECK(m.observe_n == 2 && has(lg.str(), "observe at 54 (2 rows): the family refused the tap rows"), "case 6: a family that refuses the tap rows: one FAULT line");

        // reset, save, restore
        d->reset(d, 0);
        CHECK(m.n_reset == 0 && ch.slot_at(0)->open && ch.slot_at(0)->depth == 0 && !ch.slot_at(0)->proposed, "case 6: reset closes and opens the chain slot; it calls no slot_reset (the loop resets the family: the required call)");
        ch.close_slot(0); ch.open_slot(0, &why);
        CHECK(m.n_reset == 0 && no_other_call(m), "case 6: open_slot and close_slot change the chain fields only");
        CHECK(d->save(d, 0, 0, nullptr) == -1 && d->restore(d, 0, 0, nullptr) == -1, "case 6: save and restore return -1");

        // open: the fit of the target
        strata_dr_target tg; std::memset(&tg, 0, sizeof tg);
        tg.vocab_size = 1000; tg.hidden_size = 64; tg.n_taps = 1; tg.tap_ids[0] = 5;
        char w[200];
        CHECK(d->open(d, nullptr, &tg, w, sizeof w) == 0, "case 6: open: the target fits the needs");
        tg.vocab_size = 1001;
        CHECK(d->open(d, nullptr, &tg, w, sizeof w) == -1 && has(w, "vocab mismatch"), "case 6: open: a vocab that differs is refused with the reason");

        // close: the RUN record
        d->close(d);
        const std::string t2 = lg.str();
        CHECK(has(t2, "\"tp\":\"RUN\",\"engine\":\"toy\",\"kind\":\"mtp-q4\",\"steps\":") && has(t2, "\"verify_exact\":1"), "case 6: close writes one RUN record");
    }

    // ===== case 7: the order of the tap calls in observe (ESC-PORT-HOLES section 2.3 item 5) and the flag `proposed` =====
    {
        typedef std::vector<std::string> V;
        std::memset(strata_dr_rule_state(), 0, sizeof(strata_dr_rule));
        Fam m; Log lg; one_chain::chain ch(&m.f, &rows.f, make_cfg(), lg.f);
        ch.open(make_needs(), nullptr);
        ch.on_regime(1, 4096, -1);   // 5 nodes: the live depth 4
        ch.open_slot(0, &why);
        strata_drafter* d = ch.port();
        float rowsf[8] = {0};
        const void* ptrs[1] = {rowsf};
        strata_dr_taps taps; taps.n_taps = 1; taps.tap_width = 2; taps.ptrs = ptrs;
        Tree t(8);

        // a prompt chunk: no propose before. Order: the gap rule catch_up(p0), chain_observe, then the prefill rule catch_up(p0 + n).
        d->observe(d, 0, &taps, 0, 4);
        CHECK(m.ev == V({"C0:0", "O0:0x4", "C0:4"}) && !ch.slot_at(0)->proposed, "case 7: a prompt chunk (no propose): catch_up(p0), observe, catch_up(p0 + n)");
        m.ev.clear();

        // a decode round: propose at the anchor 4 (depth 4), then the verify window at p0 = 4 with 5 rows: the gap rule and observe only
        CHECK(d->propose(d, 0, 10, 4, nullptr, &t.t) == 5 && ch.slot_at(0)->proposed, "case 7: propose sets the flag proposed");
        m.ev.clear();
        d->observe(d, 0, &taps, 4, 5);
        CHECK(m.ev == V({"C0:4", "O0:4x5"}), "case 7: a verify window at the anchor: catch_up(p0), observe; no catch_up(p0 + n)");
        m.ev.clear();
        int path3[3] = {0, 1, 2};
        d->result(d, 0, &t.t, path3, 3);
        CHECK(!ch.slot_at(0)->proposed && ch.anchor_pos(0) == 7 && m.ev.empty() && no_other_call(m), "case 7: result clears proposed, moves the anchor 4 -> 7, calls nothing of the family");

        // the same position with no propose (the flag is clear): the rows are plain rows again
        d->observe(d, 0, &taps, 7, 2);
        CHECK(m.ev == V({"C0:7", "O0:7x2", "C0:9"}), "case 7: after result the flag is clear: plain rows");
        m.ev.clear();

        // propose, then rows at another position than the anchor: plain rows
        CHECK(d->propose(d, 0, 10, 100, nullptr, &t.t) == 5, "case 7: propose at the anchor 100");
        m.ev.clear();
        d->observe(d, 0, &taps, 50, 4);
        CHECK(m.ev == V({"C0:50", "O0:50x4", "C0:54"}), "case 7: proposed, but p0 is not the anchor position: plain rows");
        m.ev.clear();

        // the plain-step rule (a hybrid card, context from 2048): no gap catch_up; the prefill rule has no such guard
        strata_dr_rule_state()->on = 1; strata_dr_rule_state()->plain_ctx = 2048; strata_dr_rule_state()->hybrid = 1;
        ch.close_slot(0); ch.open_slot(0, &why);
        d->observe(d, 0, &taps, 5000, 3);
        CHECK(m.ev == V({"O0:5000x3", "C0:5003"}), "case 7: the plain-step rule: no gap catch_up at p0 = 5000");
        m.ev.clear();
        std::memset(strata_dr_rule_state(), 0, sizeof(strata_dr_rule));

        // the failures stop the order at the failed call and name the family
        m.catch_rc = -1;
        d->observe(d, 0, &taps, 20, 2);
        CHECK(m.ev == V({"C0:20"}) && has(lg.str(), "the family refused the catch-up rows"), "case 7: a gap catch_up that fails stops observe before chain_observe: one FAULT line");
        m.ev.clear(); m.catch_rc = 0; m.observe_rc = -1;
        d->observe(d, 0, &taps, 20, 2);
        CHECK(m.ev == V({"C0:20", "O0:20x2"}), "case 7: a chain_observe that fails stops observe before the prefill catch_up");
        m.ev.clear(); m.observe_rc = 0; m.catch_rc = 0;
        // the prefill catch_up (p0 + n) that fails: the 2 calls before it ran
        Fam m2; Log lg2; one_chain::chain c2(&m2.f, &rows.f, make_cfg(), lg2.f);
        c2.open(make_needs(), nullptr); c2.open_slot(1, &why);
        strata_drafter* d2 = c2.port();
        m2.catch_fail_end = 24;
        d2->observe(d2, 1, &taps, 20, 4);
        CHECK(m2.ev == V({"C1:20", "O1:20x4", "C1:24"}) && has(lg2.str(), "the family refused the catch-up rows"), "case 7: a prefill catch_up that fails: one FAULT line, after the 2 calls before it");
        CHECK(no_other_call(m) && no_other_call(m2), "case 7: the chain made no call of step, commit, slot_reset or slot_open");
    }

    // ===== case 8 (Q4-MTP-FIX, fault A): no pair.mtp.alpha_k row: the chain keeps the depth that the profile row gives =====
    // reviews/BOX-Q4ROWS-r0.md section 7.2. The Qwen4 pair file has no cost row and no alpha row (no number is made up: q4-calib-1 measures them later). Before the fix the score of each
    // node was joint = 0, the cut rule of the core (chain_only: the best path by the sum of the scores, ties: first node) kept the root only, propose wrote one FAULT line and gave 0 nodes.
    // The comments of the chain say that an absent row leaves the profile depth standing (one_chain.hpp best_depth, propose). The serve loop cuts the tree once more (one_serve_draft.hpp round, chain_only 1).
    {
        Facts nf; nf.s("m.reserve.m_solo", "5"); nf.s("m.reserve.m_forest_cap", "20");
        nf.s("m.arch", "qwen4exp"); nf.s("m.drafter.layers", "1"); nf.s("m.n_routed_experts", "256");   // the facts of the 2 profile rows, and no cost row, no alpha row
        strata_dr_budget sb; std::memset(&sb, 0, sizeof sb);   // the budget of the serve loop for depth 4 (one_serve_draft.hpp budget())
        sb.max_depth = 4; sb.max_nodes = 5; sb.chain_only = 1;
        Fam m; Log lg; one_chain::chain ch(&m.f, &nf.f, make_cfg(), lg.f);
        CHECK(ch.open(make_needs(), nullptr) == 0 && !ch.cost_rows().known() && ch.cost_rows().n_alpha == 0, "case 8: no cost row and no alpha row: the chain opens, the cost is not known");
        CHECK(ch.on_regime(1, 4096, -1) == 0 && ch.live_nodes() == 5, "case 8: the profile row A gives 5 nodes (d = 4)");
        ch.open_slot(0, &why);
        strata_drafter* d = ch.port();
        strata_dr_rule_state()->on = 1; strata_dr_rule_state()->plain_ctx = 2048; strata_dr_rule_state()->hybrid = 1;   // the cost rule is on and finds no cost
        CHECK(ch.resolve_slot_depth(0, 100) == 4, "case 8: the cost rule on with no cost row: the depth of the profile row stands (4)");
        std::memset(strata_dr_rule_state(), 0, sizeof(strata_dr_rule));
        Tree t(8);
        CHECK(d->propose(d, 0, 10, 100, nullptr, &t.t) == 5 && t.t.n == 5 && !has(lg.str(), "FAULT"), "case 8: propose with no budget gives the whole chain (5 nodes) and writes no FAULT line");
        CHECK(d->propose(d, 0, 10, 100, &sb, &t.t) == 5 && t.t.n == 5 && !has(lg.str(), "FAULT"), "case 8: propose with the budget of the serve loop (chain_only 1, depth 4): 5 nodes, no FAULT line, the cut of the core does not change the chain");
        CHECK(strata_dr_cut(&t.t, &sb) == 5 && t.t.n == 5 && t.tok[4] == 14, "case 8: the cut of the serve loop (one_serve_draft.hpp) keeps the 5 nodes (tokens 10 .. 14)");
        CHECK(t.sc[0] == 1.0f && t.sc[1] == 1.0f && t.sc[2] == 1.0f && t.sc[3] == 1.0f && t.sc[4] == 1.0f, "case 8: no estimate: every node scores 1.0 (the rank of the lookup port, core/one_lookup.hpp), not 0");
        Tree s3(3);
        CHECK(d->propose(d, 0, 10, 100, &sb, &s3.t) == 3 && s3.t.n == 3, "case 8: a tree of 3 nodes: the depth is clamped to 2, the chain keeps its 3 nodes");
        // 2 slots: the batch of one round (the verify window of each slot keeps its depth)
        ch.open_slot(1, &why);
        Tree t1(8);
        CHECK(d->propose(d, 1, 20, 200, &sb, &t1.t) == 5 && t1.t.n == 5 && !has(lg.str(), "FAULT"), "case 8: the second slot has its whole chain too");

        // a measured alpha of 0 (a row that is given, with no cost row): the score has a floor above 0, so that the cut keeps the length that the depth rule chose (core/one_dspark.hpp chain())
        Facts zf; zf.s("m.reserve.m_solo", "5"); zf.s("m.reserve.m_forest_cap", "20"); zf.s("m.arch", "qwen4exp"); zf.s("m.drafter.layers", "1"); zf.s("m.n_routed_experts", "256");
        zf.s("pair.mtp.alpha_1", "0.5"); zf.s("pair.mtp.alpha_2", "0.5"); zf.s("pair.mtp.alpha_3", "0"); zf.s("pair.mtp.alpha_4", "0");
        Fam mz; Log lz; one_chain::chain cz(&mz.f, &zf.f, make_cfg(), lz.f);
        cz.open(make_needs(), nullptr); cz.on_regime(1, 4096, -1); cz.open_slot(0, &why);
        strata_drafter* dz = cz.port();
        Tree tz(8);
        CHECK(dz->propose(dz, 0, 10, 100, &sb, &tz.t) == 5 && tz.t.n == 5 && !has(lz.str(), "FAULT"), "case 8: alpha_3 = alpha_4 = 0 measured, no cost row: the chain keeps its 5 nodes (the cut of the core does not end it)");
        CHECK(std::fabs(tz.sc[1] - 0.5f) < 1e-6 && std::fabs(tz.sc[2] - 0.25f) < 1e-6 && tz.sc[3] > 0.0f && tz.sc[4] > 0.0f, "case 8: the scores of a measured chain stay joint survival 0.5, 0.25; a joint of 0 gets a floor above 0");
        // the 4 alpha rows of case 4 give the same scores as before (case 4 checks the values 0.8, 0.48, 0.24)
        Fam m4; Log l4; one_chain::chain c4(&m4.f, &rows.f, make_cfg(), l4.f);
        c4.open(make_needs(), nullptr); c4.on_regime(1, 4096, -1); c4.open_slot(0, &why);
        strata_drafter* d4 = c4.port();
        Tree t4(8);
        CHECK(d4->propose(d4, 0, 10, 100, &sb, &t4.t) == 5 && std::fabs(t4.sc[1] - 0.8f) < 1e-6 && std::fabs(t4.sc[2] - 0.48f) < 1e-6 && std::fabs(t4.sc[4] - (float) (0.8 * 0.6 * 0.5 * 0.4)) < 1e-6, "case 8: with the 4 alpha rows the scores are the joint survival (0.8, 0.48, ..., 0.096)");
    }

    // ===== case 9 (Q4-MTP-FIX, observation C): the chain owns the text of its cfg =====
    // reviews/BOX-Q4ROWS-r0.md section 7.3. one_main.cpp:577 gave cc.kind = fam_kind.c_str(); fam_kind is a local std::string that ends at :616, the chain lives on and prints the kind later
    // (the FAULT lines, the RUN record). Here the text of the kind, of the engine and of the profile path ends after the constructor, as in one_main.cpp. With ASAN a read of that text is a fault.
    {
        char* kbuf = new char[16]; std::memcpy(kbuf, "mtp-q4", 7);
        char* ebuf = new char[16]; std::memcpy(ebuf, "toy", 4);
        char* pbuf = new char[256]; std::snprintf(pbuf, 256, "%s", g_profile.c_str());
        Fam m; Log lg;
        one_chain::cfg c = make_cfg(); c.kind = kbuf; c.engine = ebuf; c.profile_path = pbuf;
        one_chain::chain ch(&m.f, &rows.f, c, lg.f);
        std::memset(kbuf, 'X', 6); std::memset(ebuf, 'Y', 3); std::memset(pbuf, 'Z', 8);   // the owner of the text ends: its bytes are not the text any more
#if defined(__SANITIZE_ADDRESS__)
        delete[] kbuf; delete[] ebuf; delete[] pbuf; kbuf = ebuf = pbuf = nullptr;     // ASAN: the chain must not read the old text at all
#endif
        CHECK(ch.open(make_needs(), nullptr) == 0, "case 9: open: the kind row mtp-q4 is found after the text of the cfg ended");
        const std::string t = lg.str();
        CHECK(has(t, "\"tp\":\"OPEN\",\"engine\":\"toy\",\"kind\":\"mtp-q4\""), "case 9: the OPEN record names the engine toy and the kind mtp-q4");
        CHECK(ch.on_regime(1, 4096, -1) == 0 && ch.live_nodes() == 5, "case 9: the profile path is still the path of the file: the live depth is read from it (5 nodes)");
        ch.open_slot(0, &why);
        strata_drafter* d = ch.port();
        m.fail_step = 1;
        Tree tr(8);
        CHECK(d->propose(d, 0, 10, 100, nullptr, &tr.t) == 0 && has(lg.str(), "[one-drafter] FAULT: mtp-q4 slot 0: chain_head failed at step 1"), "case 9: a FAULT line after the owner ended names the kind (FAULT: mtp-q4 slot 0), not an empty text");
        d->close(d);
        CHECK(has(lg.str(), "\"tp\":\"RUN\",\"engine\":\"toy\",\"kind\":\"mtp-q4\""), "case 9: the RUN record names the engine and the kind");
        const char* sk = strata_one_state_get("drafter", "kind");
        CHECK(sk != nullptr && std::string(sk) == "mtp-q4", "case 9: the STATE row drafter.kind is mtp-q4");
        // cfg_ points into the strings of its own chain: a copy would point into the strings of the other chain
        CHECK(!std::is_copy_constructible<one_chain::chain>::value && !std::is_copy_assignable<one_chain::chain>::value, "case 9: the chain is not copyable (its cfg points to its own strings)");
        delete[] kbuf; delete[] ebuf; delete[] pbuf;
    }

    // ===== case 10 (U-CHAINKEEP): merged tree deeper than chain window vs own-tree impossible count =====
    {
        Fam m; Log lg; one_chain::chain ch(&m.f, &rows.f, make_cfg(), lg.f);
        ch.open(make_needs(), nullptr);
        ch.on_regime(1, 4096, -1);
        ch.open_slot(0, &why);
        ch.open_slot(1, &why);
        strata_drafter* d = ch.port();
        Tree own(8);
        const int s0[1] = {0}; const int64_t p0[1] = {100}; const int32_t t0[1] = {10}; const int d3[1] = {3};
        CHECK(ch.draft_step(s0, 1, p0, t0, d3, &own.t, &why) && own.t.n == 4, "case 10: solo chain depth 3 gives 4 nodes");
        Tree mt(12);
        mt.t.n = 8;
        for (int i = 0; i < 8; ++i) {
            mt.tok[i] = 10 + i; mt.par[i] = (int16_t) (i - 1); mt.dep[i] = (uint8_t) i;
            mt.sc[i] = 1.0f; mt.src[i] = (uint8_t) (i < 4 ? 0 : 1);
        }
        int path10[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        // Merged tree of 8 nodes, kept 6 (> chain window 4): must succeed without FAULT, anchor_pos advances 100 -> 106
        d->result(d, 0, &mt.t, path10, 6);
        CHECK(ch.anchor_pos(0) == 106 && ch.emitted() == 6 && !has(lg.str(), "FAULT"), "case 10: merged tree (n=8) with n_emit=6 (> D+1=4): no FAULT, anchor 100 -> 106");
        // Merged tree of 8 nodes, kept 8: must succeed, anchor_pos advances 106 -> 114
        d->result(d, 0, &mt.t, path10, 8);
        CHECK(ch.anchor_pos(0) == 114 && ch.emitted() == 14 && !has(lg.str(), "FAULT"), "case 10: merged tree (n=8) with n_emit=8: no FAULT, anchor 106 -> 114");
        // Merged tree of 8 nodes, impossible n_emit=9 (> t->n): must FAULT, state unchanged
        d->result(d, 0, &mt.t, path10, 9);
        CHECK(ch.anchor_pos(0) == 114 && ch.emitted() == 14 && has(lg.str(), "keeps 9 rows of a window of 8"), "case 10: merged tree (n=8) with n_emit=9 (> t->n): FAULT, state unchanged");
        // Own tree of 4 nodes, impossible n_emit=5 (> t->n): must still FAULT
        Log lg2; one_chain::chain ch2(&m.f, &rows.f, make_cfg(), lg2.f);
        ch2.open(make_needs(), nullptr); ch2.open_slot(0, &why);
        Tree own2(8);
        ch2.draft_step(s0, 1, p0, t0, d3, &own2.t, &why);
        strata_drafter* d2 = ch2.port();
        d2->result(d2, 0, &own2.t, path10, 5);
        CHECK(ch2.anchor_pos(0) == 100 && ch2.emitted() == 0 && has(lg2.str(), "keeps 5 rows of a window of 4"), "case 10: own tree (n=4) with n_emit=5: still FAULTs");
        // Null tree, impossible n_emit=5 (> D+1=4): must FAULT
        Log lg3; one_chain::chain ch3(&m.f, &rows.f, make_cfg(), lg3.f);
        ch3.open(make_needs(), nullptr); ch3.open_slot(0, &why);
        Tree own3(8);
        ch3.draft_step(s0, 1, p0, t0, d3, &own3.t, &why);
        strata_drafter* d3p = ch3.port();
        d3p->result(d3p, 0, nullptr, path10, 5);
        CHECK(ch3.anchor_pos(0) == 100 && ch3.emitted() == 0 && has(lg3.str(), "keeps 5 rows of a window of 4"), "case 10: null tree with n_emit=5 (> D+1=4): FAULTs");
        // Empty tree (t->n=0) with n_emit=1: must FAULT
        Tree empty_t(4); empty_t.t.n = 0;
        Log lg4; one_chain::chain ch4(&m.f, &rows.f, make_cfg(), lg4.f);
        ch4.open(make_needs(), nullptr); ch4.open_slot(0, &why);
        ch4.draft_step(s0, 1, p0, t0, d3, &own3.t, &why);
        strata_drafter* d4p = ch4.port();
        d4p->result(d4p, 0, &empty_t.t, path10, 1);
        CHECK(ch4.anchor_pos(0) == 100 && has(lg4.str(), "keeps 1 rows of a window of 0"), "case 10: empty tree (t->n=0) with n_emit=1: FAULTs");
        // n_emit=0 on valid merged tree: must FAULT
        d->result(d, 0, &mt.t, path10, 0);
        CHECK(ch.anchor_pos(0) == 114 && has(lg.str(), "keeps 0 rows of a window of 8"), "case 10: n_emit=0 on merged tree: FAULTs");
        // Depth 0 merged with lookup (mt.t.n=8, n_emit=5): anchor advances +5 and catch_up runs to 205
        const int s1[1] = {1}; const int64_t p1[1] = {200}; const int d0[1] = {0};
        Tree zt(8);
        ch.draft_step(s1, 1, p1, t0, d0, &zt.t, &why);
        const int catch_before = m.catch_n;
        d->result(d, 1, &mt.t, path10, 5);
        CHECK(ch.anchor_pos(1) == 205 && m.catch_n == catch_before + 1 && m.catch_slot == 1 && m.catch_end == 205, "case 10: depth 0 merged (n_emit=5): anchor 200 -> 205 and catch_up(1, 205)");
    }

    if (fails != 0) { std::printf("FAIL CHAIN: %d checks failed\n", fails); return 1; }
    std::printf("all checks ok\n");
    return 0;
}
CPP

g++ $F -I "$C" -I "$P" "$O/chain_test.cpp" -o "$O/chain_test"
"$O/chain_test" "$O" "$ALIAS"
# the same test with ASAN (Q4-MTP-FIX observation C: a read of a text that ended is a fault of the sanitizer)
g++ $F -fsanitize=address -fno-omit-frame-pointer -I "$C" -I "$P" "$O/chain_test.cpp" -o "$O/chain_test_asan"
ASAN_OPTIONS=detect_leaks=0 "$O/chain_test_asan" "$O" "$ALIAS" > "$O/asan.out" 2>&1 || { tail -30 "$O/asan.out"; echo "FAIL CHAIN: the ASAN build of the test failed"; exit 1; }
grep -q '^all checks ok$' "$O/asan.out" || { tail -30 "$O/asan.out"; echo "FAIL CHAIN: the ASAN build of the test did not end with all checks ok"; exit 1; }
echo "ok   ASAN build of the test: all checks ok"
echo "PASS CHAIN"
