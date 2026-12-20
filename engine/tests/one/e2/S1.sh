#!/bin/bash
# S1.sh - unit S1 SLOTS (step E2 wave 2): host test of engine/src/one/core/one_serve_slots.hpp (the slot table, the command intake and STOP of the one serve loop).
# Needs g++ only (no CUDA). Prints PASS S1 and exits 0. The command lines are the forms of desk/qwen4/plan/e1/C2.md table 1 (file:line in the comments).
# A toy family (a toy form of the PORT struct, as PORT.sh does) takes the slot calls. ASD-STE100.
set -e
D=$(cd "$(dirname "$0")" && pwd)
C=$D/../../../src/one/core
O=${TMPDIR:-/tmp}/s1_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
[ -f "$C/one_serve_slots.hpp" ] || { echo "FAIL S1: engine/src/one/core/one_serve_slots.hpp does not exist"; exit 1; }
cat > "$O/s1_test.cpp" <<'EOT'
#include "one_serve_slots.hpp"
#include <chrono>
#include <csignal>
#include <fcntl.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>
#include <thread>
#include <unistd.h>

namespace sv = strata::one::serve;
namespace pr = strata::one::proto;
static int g_fail = 0;
static void on_usr1(int) {}
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

/* ---- the toy family: only the slot calls count; the other required calls are empty ---- */
struct Toy { int n_open = 0; int n_reset = 0; int last_reset = -1; int refuse_open_at = -1; };
static int toy_accepts(strata_family*, const strata_one_facts*, char*, size_t) { return 0; }
static int toy_open(strata_family*, const strata_reader*, char*, size_t) { return 0; }
static void toy_close(strata_family*) {}
static const strata_fam_state* toy_spec(strata_family*, int* n) { *n = 0; return nullptr; }
static int toy_slot_open(strata_family* f, int slot) {
    Toy* t = static_cast<Toy*>(f->self);
    ++t->n_open;
    return slot == t->refuse_open_at ? -1 : 0;
}
static void toy_slot_reset(strata_family* f, int slot) { Toy* t = static_cast<Toy*>(f->self); ++t->n_reset; t->last_reset = slot; }
static int toy_step(strata_family*, const strata_fam_batch*, strata_fam_out*) { return 0; }
static int toy_commit(strata_family*, int, int) { return 0; }
static int toy_save(strata_family*, int, int64_t, void*) { return -1; }
static int toy_restore(strata_family*, int, int64_t, const void*) { return -1; }
static strata_family make_toy(Toy* t) {
    strata_family f;
    std::memset(&f, 0, sizeof f);
    f.accepts = toy_accepts; f.open = toy_open; f.close = toy_close; f.spec = toy_spec; f.slot_open = toy_slot_open;
    f.slot_reset = toy_slot_reset; f.step = toy_step; f.commit = toy_commit; f.save = toy_save; f.restore = toy_restore;
    f.self = t;
    return f;
}

/* The text that a FILE got since the last call; the file is cleared. */
static std::string take(std::FILE* f) {
    std::fflush(f);
    long n = std::ftell(f);
    std::string s(static_cast<size_t>(n), '\0');
    std::rewind(f);
    if (n > 0 && std::fread(&s[0], 1, static_cast<size_t>(n), f) != static_cast<size_t>(n)) s.clear();
    std::rewind(f);
    if (ftruncate(fileno(f), 0) != 0) s.clear();
    return s;
}

static const uint64_t kSeed = 7001;   /* a test value: the table has no default seed of its own */

int main() {
    Toy toy;
    strata_family fam = make_toy(&toy);
    std::FILE* out = std::tmpfile();
    std::FILE* log = std::tmpfile();
    CHECK(out != nullptr && log != nullptr);

    /* ---- slot_open for each slot; a refusal gives the ERR line and the fault code ---- */
    {
        sv::Slots s(3, kSeed);
        CHECK(s.size() == 3 && s[0].slot == 0 && s[1].slot == 1 && s[2].slot == 2 && !s[0].active);
        CHECK(s.open(&fam, out) == 0 && toy.n_open == 3 && take(out).empty());
        toy.n_open = 0; toy.refuse_open_at = 1;
        CHECK(s.open(&fam, out) == 1 && toy.n_open == 2 && take(out) == "ERR alloc_slot 1: refused\n");   /* slots 0 and 1 asked; the loop stops at the refusal */
        toy.refuse_open_at = -1;
    }

    /* ---- the command intake: C2.md table 1 forms ---- */
    sv::Slots slots(3, kSeed);
    sv::Commands cmd(slots, &fam, out, log, 64);
    toy.n_reset = 0;

    /* C2.md:16 GEN <max_new> [k=v] <ids>: solo request in slot 0; C2.md:84 an unknown key is skipped and its name goes to the log */
    CHECK(cmd.handle("GEN 4 temperature=0.5 zz_typo=1 5,6,7"));
    {
        const sv::Req& r = slots[0];
        CHECK(r.active && r.is_solo && r.slot == 0 && r.max_new == 4 && r.generated == 0);
        CHECK(r.prompt_len == 3 && r.prefill_pos == 0 && r.cur_pos == 0 && r.next_tok == -1);
        CHECK((r.prompt_ids == std::vector<int32_t>{5, 6, 7}) && r.hist == r.prompt_ids && r.gen_ids.empty());
        CHECK(r.s.temperature > 0.49f && r.s.temperature < 0.51f);
        CHECK(!r.cancelled && !r.admitted && r.t_start > 0.0 && r.reused_tokens == 0 && !r.pfx_pending && r.pfx_tokens == 0);
        std::mt19937_64 ref(kSeed);   /* seed 0 on the wire: the seed of the table */
        std::mt19937_64 mine = r.rng;
        CHECK(mine() == ref());
        CHECK(take(out).empty());
        CHECK(take(log).find("zz_typo") != std::string::npos);
        CHECK(toy.n_reset == 1 && toy.last_reset == 0);   /* no reuse hook: the slot starts clean through the family */
    }

    /* C2.md:18 BGEN <slot> <max_new> [k=v] <ids> with slot_read=1: the admit lines at once (IS:894-898 of the old loop) */
    CHECK(cmd.handle("BGEN 2 8 slot_read=1 seed=77 9,9,9,9"));
    {
        const sv::Req& r = slots[2];
        CHECK(r.active && !r.is_solo && r.slot == 2 && r.prompt_len == 4 && r.slot_read && r.admitted);
        std::mt19937_64 ref(77);
        std::mt19937_64 mine = r.rng;
        CHECK(mine() == ref());
        CHECK(take(out) == "DONE 0 4 0.0 0.0 admit 0 0 0\nBADM 2 1\n");
    }
    /* BGEN with no slot_read: no line now (the first token line comes with the step, unit S2) */
    CHECK(cmd.handle("BGEN 1 8 1,2"));
    CHECK(slots[1].active && !slots[1].admitted && take(out).empty());
    CHECK(slots.count_active() == 3);

    /* errors: the texts of the old loop, as lines ERR */
    CHECK(cmd.handle("BGEN 1 8 1,2") && take(out) == "ERR BGEN: slot 1 is busy\n");
    CHECK(cmd.handle("BGEN 7 4 1") && take(out) == "ERR BGEN: slot 7 out of range 0..2\n");
    CHECK(cmd.handle("BGEN -1 4 1") && take(out) == "ERR BGEN: slot -1 out of range 0..2\n");
    CHECK(cmd.handle("GEN 4 1,2") && take(out) == "ERR BGEN: slot 0 is busy\n");   /* GEN is slot 0 (as the old loop) */
    CHECK(cmd.handle("GEN 4") && take(out) == "ERR expected: GEN <max_new> [k=v ...] <ids>\n");
    CHECK(cmd.handle("GEN 4 1,x") && take(out) == "ERR bad token id list\n");
    CHECK(cmd.handle("GENI 4 f.png 1,2") && take(out) == "ERR unknown command\n");   /* C2.md:17: not in the base set */
    CHECK(cmd.handle("GENERATE r1 4 1,2") && take(out) == "ERR unknown command\n");   /* C2.md:29, :122: CAN GO */
    CHECK(cmd.handle("HELLO") && take(out) == "ERR unknown command\n");               /* C2.md:31: no pre hook set */
    CHECK(cmd.handle("") && take(out).empty());
    CHECK(cmd.handle("BYIELD 3") && take(out).empty());                               /* C2.md:23: a no-op */

    /* C2.md:21 STOP: the solo requests only; C2.md:22 BSTOP <slot>: one slot; a bad slot and an idle slot are ignored */
    CHECK(cmd.handle("STOP") && slots[0].cancelled && !slots[1].cancelled && !slots[2].cancelled);
    CHECK(cmd.handle("BSTOP 2") && slots[2].cancelled && !slots[1].cancelled);
    CHECK(cmd.handle("BSTOP 9") && cmd.handle("BSTOP -1") && cmd.handle("BSTOP x") && !slots[1].cancelled && slots[0].cancelled);
    CHECK(take(out).empty());
    {   /* the cancel pass calls the finish functor for each active and cancelled request */
        std::vector<std::string> seen;
        cmd.cancel_pass([&](sv::Req& r, const char* why) { seen.push_back(std::to_string(r.slot) + ":" + why); r.active = false; });
        CHECK((seen == std::vector<std::string>{"0:cancel", "2:cancel"}));
        CHECK(slots.count_active() == 1 && !slots[0].active && slots[1].active && !slots[2].active);
        int sole = -1;
        CHECK(slots.count_active(&sole) == 1 && sole == 1);
    }

    /* C2.md:20 BCO <slot> <ids>: a free slot is reset and answers BCOK; a bad or busy line gives no line (as the old loop) */
    toy.n_reset = 0;
    slots[0].cached_prefix = {1, 2};
    CHECK(cmd.handle("BCO 0 3,4,5") && take(out) == "BCOK 0 3\n" && toy.n_reset == 1 && toy.last_reset == 0 && slots[0].cached_prefix.empty());
    CHECK(cmd.handle("BCO 1 3,4") && take(out).empty() && toy.n_reset == 1);   /* slot 1 is active */
    CHECK(cmd.handle("BCO 0") && cmd.handle("BCO 9 1,2") && cmd.handle("BCO 0 a,b") && take(out).empty() && toy.n_reset == 1);

    /* park and unpark (the loop top of the old loop), the rows for the core scheduler */
    slots[0].active = true; slots[0].t_start = 5.0; slots[0].prefill_pos = 0; slots[0].prompt_len = 3;
    slots[1].t_start = 2.0; slots[1].prefill_pos = 2; slots[1].prompt_len = 2;
    slots.park(1);
    CHECK(!slots[1].active && slots.parked(1) && !slots.parked(0) && slots.count_active() == 1);
    slots.unpark_all();
    CHECK(slots[1].active && !slots.parked(1) && slots.count_active() == 2);
    {
        std::vector<one_sched_slot> rows;
        slots.fill_sched(rows);
        CHECK(rows.size() == 3 && rows[0].active == 1 && rows[0].reading == 1 && rows[1].active == 1 && rows[1].reading == 0 && rows[2].active == 0);
        CHECK(rows[0].resident == 1 && rows[0].t_start == 5.0 && rows[1].t_start == 2.0);
        CHECK(one_sched_oldest(rows.data(), 3, 0, nullptr) == 1);   /* the core rule picks the older request */
    }

    /* ---- the hooks of the family and of the other units ---- */
    {
        sv::Slots s2(2, kSeed);
        sv::Commands c2(s2, &fam, out, log, 4);   /* max_ctx 4 */
        std::vector<std::string> trail;
        /* a prompt that is too long: the text of the old loop, the slot stays free */
        CHECK(c2.handle("GEN 2 1,2,3,4") && take(out) == "ERR prompt length out of range (1..3)\n" && !s2[0].active);
        /* a prompt hook (the family expands image tokens); a refusal gives its text */
        c2.hooks.prompt = [&](const pr::ParsedGen& pg, sv::Req& r, std::string& err) {
            trail.push_back("prompt");
            if (pg.ids.size() == 1 && pg.ids[0] == 99) { err = "image: not available"; return false; }
            r.prompt_ids = pg.ids; r.prompt_ids.push_back(0);
            return true;
        };
        CHECK(c2.handle("GEN 2 99") && take(out) == "ERR image: not available\n" && !s2[0].active);
        CHECK(c2.handle("GEN 2 5") && s2[0].active && s2[0].prompt_len == 2 && s2[0].hist == (std::vector<int32_t>{5, 0}));
        take(out); s2[0].active = false;
        /* the accept hook: a refusal gives its text and frees the slot; call order prompt, accept, reuse, started */
        c2.hooks.accept = [&](sv::Req&, std::string& err) { trail.push_back("accept"); err = "kv: the card holds less"; return false; };
        trail.clear();
        CHECK(c2.handle("GEN 2 5") && take(out) == "ERR kv: the card holds less\n" && !s2[0].active && trail.size() == 2 && trail[0] == "prompt" && trail[1] == "accept");
        c2.hooks.accept = [&](sv::Req&, std::string&) { trail.push_back("accept"); return true; };
        c2.hooks.reuse = [&](sv::Req& r) { trail.push_back("reuse"); r.cached_prefix = {5}; return 1; };
        c2.hooks.started = [&](sv::Req& r, int reuse) { trail.push_back("started"); r.ckpt_pending = true; r.pfx_pending = (reuse == 1); };
        trail.clear(); toy.n_reset = 0;
        CHECK(c2.handle("GEN 2 5") && take(out) == "RESUME 1\n");   /* C2.md:45 RESUME <n>; no reset when the prefix is reused */
        CHECK(s2[0].reused_tokens == 1 && s2[0].prefill_pos == 1 && s2[0].cur_pos == 1 && toy.n_reset == 0);
        CHECK(s2[0].ckpt_pending && s2[0].pfx_pending && s2[0].pfx_tokens == 0 && s2[0].cached_prefix.size() == 1);   /* started runs after the table sets the read position */
        CHECK((trail == std::vector<std::string>{"prompt", "accept", "reuse", "started"}));
        /* a pre hook takes the lines of the family; the others go on */
        std::vector<std::string> got;
        c2.hooks.pre = [&](const std::string& l) { got.push_back(l); return l == "HELLO"; };
        CHECK(c2.handle("HELLO") && c2.handle("QUIT") == false && c2.quit_requested());
        CHECK(got.size() == 1 && take(out).empty());
        CHECK(c2.handle("nonsense") && c2.quit_requested());   /* the pre hook is asked first; the quit flag stays */
        CHECK(got.size() == 2 && take(out) == "ERR unknown command\n");
    }

    /* ---- ESC-PORT-HOLES.md 2.5: the image rows of a prompt (Req::embed_idx and Req::embeds), filled by the hook prompt ---- */
    {
        const strata_fam_row zero_row = strata_fam_row();   /* the field embed_row1 of the port is 0 for a token row (the S2 merge sets k + 1) */
        CHECK(zero_row.embed_row1 == 0);
        sv::Req fresh;
        CHECK(fresh.embed_idx.empty() && fresh.embeds.empty());   /* a new row holds no image */
        /* no prompt hook: the prompt is a text, so the image rows are empty (unit KEEP reads embed_idx.empty() as the old images.empty()) */
        sv::Slots s6(1, kSeed);
        sv::Commands c6(s6, &fam, out, log, 16);
        c6.hidden = 2;   /* the hidden size of the toy image rows: the admit checks the rows against it (review B1) */
        s6[0].embed_idx = {9, 9}; s6[0].embeds = {1.f, 2.f};   /* a leftover of an earlier request */
        CHECK(c6.handle("GEN 2 5,6,7") && s6[0].active && s6[0].embed_idx.empty() && s6[0].embeds.empty());
        take(out); s6[0].active = false;
        /* a prompt hook that gives 1 image row (hidden size 2) for the token id 50: -1 = a token row, 0 = row 0 of embeds */
        c6.hooks.prompt = [&](const pr::ParsedGen& pg, sv::Req& r, std::string&) {
            r.prompt_ids = pg.ids;
            if (!pg.ids.empty() && pg.ids[0] == 50) {
                r.embed_idx.assign(pg.ids.size(), -1);
                r.embed_idx[0] = 0;
                r.embeds = {0.25f, -0.5f};
            }
            return true;
        };
        CHECK(c6.handle("GEN 2 50,6,7") && s6[0].active && s6[0].prompt_len == 3);
        CHECK((s6[0].embed_idx == std::vector<int32_t>{0, -1, -1}) && s6[0].embed_idx.size() == static_cast<size_t>(s6[0].prompt_len));
        CHECK((s6[0].embeds == std::vector<float>{0.25f, -0.5f}));
        CHECK(s6[0].prefill_pos == 0 && s6[0].hist == s6[0].prompt_ids);   /* the image rows do not change the read position or the history */
        take(out); s6[0].active = false;
        /* the next request of the slot has no image: the table clears both fields before the hook runs (begin) */
        CHECK(c6.handle("GEN 2 5,6") && s6[0].active && s6[0].embed_idx.empty() && s6[0].embeds.empty());
        take(out);
    }

    /* ---- review E2-WAVE23 B1: the image rows are checked at the ADMIT (Commands::prepare), over the WHOLE prompt.
     * A bad request gives ONE ERR line, the slot stays free, and NO DONE and NO BADM follow (the old form, ink_serve.h:619-634; server.py reads ERR only). ---- */
    {
        struct Bad { const char* what; std::vector<int32_t> idx; std::vector<float> emb; const char* err; };
        const std::vector<Bad> bad = {
            {"short index",     {-1, -1, -1},        {1.f, 2.f},                 "ERR bad request: embed_idx has 3 entries for a prompt of 4 tokens\n"},
            {"long index",      {-1, -1, -1, -1, 0}, {1.f, 2.f},                 "ERR bad request: embed_idx has 5 entries for a prompt of 4 tokens\n"},
            {"k too big",       {-1, 2, -1, -1},     {1.f, 2.f, 3.f, 4.f},       "ERR bad request: embed_idx[1] = 2 is not -1 and not below the 2 rows of embeds\n"},
            {"k below -1",      {-1, -1, -2, -1},    {1.f, 2.f},                 "ERR bad request: embed_idx[2] = -2 is not -1 and not below the 1 rows of embeds\n"},
            {"k at the end",    {-1, -1, -1, 5},     {1.f, 2.f},                 "ERR bad request: embed_idx[3] = 5 is not -1 and not below the 1 rows of embeds\n"},   /* the whole prompt, not a chunk */
            {"k with no rows",  {0, -1, -1, -1},     {},                         "ERR bad request: embed_idx[0] = 0 is not -1 and not below the 0 rows of embeds\n"},
            {"odd float count", {-1, 0, -1, -1},     {1.f, 2.f, 3.f, 4.f, 5.f},  "ERR bad request: embeds has 5 floats, not a multiple of the hidden size 2\n"},
            {"no index",        {},                  {1.f, 2.f},                 "ERR bad request: embeds without embed_idx\n"},
        };
        sv::Slots s7(2, kSeed);
        sv::Commands c7(s7, &fam, out, log, 16);
        c7.hidden = 2;
        int n_accept = 0, n_reuse = 0;
        const Bad* cur = &bad[0];
        c7.hooks.prompt = [&](const pr::ParsedGen& pg, sv::Req& r, std::string&) { r.prompt_ids = pg.ids; r.embed_idx = cur->idx; r.embeds = cur->emb; return true; };
        c7.hooks.accept = [&](sv::Req&, std::string&) { ++n_accept; return true; };
        c7.hooks.reuse = [&](sv::Req&) { ++n_reuse; return 0; };
        for (const Bad& b : bad) {
            cur = &b;
            toy.n_reset = 0; n_accept = n_reuse = 0;
            const bool ok_gen = c7.handle("GEN 3 1,2,3,4");
            const std::string got = take(out);
            if (got != b.err) std::printf("INFO case %s (GEN): got \"%s\"\n", b.what, got.c_str());
            CHECK(ok_gen && got == b.err);                                                  /* ONE ERR line: no DONE, no BADM */
            CHECK(!s7[0].active && n_accept == 0 && n_reuse == 0 && toy.n_reset == 0);       /* the slot is free; no later step of the admit ran; no slot reset */
            const bool ok_bgen = c7.handle("BGEN 1 3 slot_read=1 1,2,3,4");
            const std::string got2 = take(out);
            if (got2 != b.err) std::printf("INFO case %s (BGEN): got \"%s\"\n", b.what, got2.c_str());
            CHECK(ok_bgen && got2 == b.err);                                                /* slot_read=1: still ONE ERR line, no DONE and no BADM */
            CHECK(!s7[1].active && !s7[1].admitted && n_accept == 0 && toy.n_reset == 0);
        }
        /* the slot is free: a good request goes in at once (a row of an image, and a text prompt with an index of -1 only) */
        Bad good = {"good", {-1, 0, -1, -1}, {1.f, 2.f}, ""};
        cur = &good;
        CHECK(c7.handle("GEN 3 1,2,3,4") && take(out).empty() && s7[0].active && n_accept == 1 && n_reuse == 1);
        s7[0].active = false;
        Bad text = {"text", {-1, -1, -1, -1}, {}, ""};
        cur = &text;
        CHECK(c7.handle("GEN 3 1,2,3,4") && take(out).empty() && s7[0].active);
        s7[0].active = false;
        /* image rows with no hidden size in the command table: a refusal of the request (one ERR line), not a division by 0 */
        c7.hidden = 0;
        cur = &good;
        CHECK(c7.handle("GEN 3 1,2,3,4") && take(out) == "ERR bad request: the hidden size of the image rows is not set\n" && !s7[0].active);
        /* a prompt with no image field: no check, no hidden size needed */
        c7.hooks.prompt = nullptr;
        CHECK(c7.handle("GEN 3 1,2,3,4") && take(out).empty() && s7[0].active);
    }

    /* ---- review E2-WAVE23 N6: a request with no started hook does not keep ckpt_pending of the last request of the slot ---- */
    {
        sv::Slots s8(1, kSeed);
        sv::Commands c8(s8, &fam, out, log, 16);
        s8[0].ckpt_pending = true;   /* a leftover (a cancelled read keeps it) */
        CHECK(c8.handle("GEN 2 1,2,3") && s8[0].active && !s8[0].ckpt_pending);
        take(out);
    }

    /* ---- the reader thread, pump and the end rules (the loop top of the old loop) ---- */
    {
        sv::Slots s3(2, kSeed);
        sv::Commands c3(s3, &fam, out, log, 64);
        std::istringstream* ss = new std::istringstream("GEN 2 1,2\nSTOP\r\nQUIT\n");   /* never freed: the reader thread can run after the test */
        sv::Intake& in = sv::Intake::create(*ss);
        for (int i = 0; i < 2000 && in.depth() < 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(in.depth() == 3);
        CHECK(c3.pump(in) == 0);   /* idle: wait for the first line, then all that is queued: GEN, STOP, QUIT */
        CHECK(s3[0].active && s3[0].cancelled && c3.quit_requested() && in.depth() == 0);
        c3.cancel_pass([&](sv::Req& r, const char* why) { CHECK(std::strcmp(why, "cancel") == 0); r.active = false; });
        CHECK(s3.count_active() == 0 && c3.idle_end(in) && c3.pump(in) == 1);   /* idle and quit: the loop ends */
    }
    {
        sv::Slots s4(1, kSeed);
        sv::Commands c4(s4, &fam, out, log, 64);
        std::istringstream* ss = new std::istringstream("");
        sv::Intake& in = sv::Intake::create(*ss);
        CHECK(c4.pump(in) == 1);   /* idle, no line, end of input: the loop ends */
        for (int i = 0; i < 2000 && !in.is_eof(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(in.is_eof() && c4.idle_end(in));
    }
    {   /* an active slot: pump reads what is queued and never waits */
        sv::Slots s5(1, kSeed);
        sv::Commands c5(s5, &fam, out, log, 64);
        std::istringstream* ss = new std::istringstream("GEN 3 4,5\n");
        sv::Intake& in = sv::Intake::create(*ss);
        for (int i = 0; i < 2000 && in.depth() < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(c5.pump(in) == 0 && s5[0].active);
        CHECK(c5.pump(in) == 0 && s5[0].active);   /* nothing queued, slot active: returns at once */
    }

    /* ---- Q4FIX2 (review S-1, S-3): the reader of a file descriptor. The one main reads fd 0 with it, so no thread holds the stdin lock of the C library. ---- */
    {   /* the lines as std::getline gives them (a \r is cut); the reader reads no line after QUIT, also with the input still open */
        int p[2] = {-1, -1};
        CHECK(pipe(p) == 0);
        const char* text = "GEN 2 1,2\r\nSTOP\nQUIT\nBGEN 1 2 3\n";
        CHECK(write(p[1], text, std::strlen(text)) == (ssize_t) std::strlen(text));
        sv::Intake& in = sv::Intake::create_fd(p[0]);
        std::string l;
        CHECK(in.wait_next(l) && l == "GEN 2 1,2");
        CHECK(in.wait_next(l) && l == "STOP");
        CHECK(in.wait_next(l) && l == "QUIT");
        CHECK(in.is_eof());
        CHECK(!in.wait_next(l));
    }
    {   /* a last line with no \n, then the end of the input */
        int p[2] = {-1, -1};
        CHECK(pipe(p) == 0);
        CHECK(write(p[1], "GEN 4 1,2", 9) == 9);
        close(p[1]);
        sv::Intake& in = sv::Intake::create_fd(p[0]);
        std::string l;
        CHECK(in.wait_next(l) && l == "GEN 4 1,2");
        CHECK(!in.wait_next(l));
    }
    {   /* EINTR: a signal with no SA_RESTART comes to the reader thread (the main thread blocks it after the reader started): the reader reads again */
        struct sigaction sa, old;
        std::memset(&sa, 0, sizeof sa);
        sa.sa_handler = on_usr1;
        CHECK(sigaction(SIGUSR1, &sa, &old) == 0);
        int p[2] = {-1, -1};
        CHECK(pipe(p) == 0);
        sv::Intake& in = sv::Intake::create_fd(p[0]);
        sigset_t set;
        sigemptyset(&set);
        sigaddset(&set, SIGUSR1);
        CHECK(pthread_sigmask(SIG_BLOCK, &set, nullptr) == 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));   /* the reader waits in read() */
        CHECK(kill(getpid(), SIGUSR1) == 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK(write(p[1], "AFTER\n", 6) == 6);
        std::string l;
        CHECK(in.wait_next(l) && l == "AFTER");
    }
    {   /* a real read error is written to the log, then the input counts as ended (the input is a folder: read() gives EISDIR) */
        std::FILE* cap = std::tmpfile();
        CHECK(cap != nullptr);
        std::fflush(stderr);
        const int keep = dup(2);
        CHECK(dup2(fileno(cap), 2) == 2);
        sv::Intake& in = sv::Intake::create_fd(open("/", O_RDONLY));
        std::string l;
        const bool got = in.wait_next(l);
        std::fflush(stderr);
        CHECK(dup2(keep, 2) == 2);
        close(keep);
        CHECK(!got);
        char buf[256] = {0};
        std::rewind(cap);
        CHECK(std::fread(buf, 1, sizeof buf - 1, cap) > 0);
        CHECK(std::strstr(buf, "read of the input failed") != nullptr);
        std::fclose(cap);
    }

    std::fclose(out); std::fclose(log);
    if (g_fail) { std::printf("s1_test: %d check(s) failed\n", g_fail); return 1; }
    std::printf("s1_test: all checks passed\n");
    return 0;
}
EOT
g++ -std=c++17 -Wall -Wextra -Werror -pthread -I "$C" "$O/s1_test.cpp" -o "$O/s1_test"
"$O/s1_test"
echo "PASS S1"
