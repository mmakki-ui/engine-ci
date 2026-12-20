#!/bin/bash
# KEEP-END-SKIP.sh - CFIX rank 5: pair.keep.ckpt_end_skip. With the row 1 no prompt_len save follows the prompt_len - 1 save; with 0 both saves stay. ASD-STE100.
# Needs g++ only (no CUDA, no card, no box). Scratch in $HOME (zero /tmp). Prints PASS KEEP-END-SKIP and exits 0.
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../../.." && pwd)
C="$E/src/one/core"
T=$(mktemp -d "${HOME}/tmp-keep-end-skip.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL KEEP-END-SKIP: $*"; exit 1; }

cat > "$T/keep_end_skip_test.cpp" <<'CPP'
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "one_serve_keep.hpp"
#include "one_serve_slots.hpp"
#include "one_serve_step.hpp"

namespace sv = strata::one::serve;
static int g_fail = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); ++g_fail; } } while (0)

/* The field ckpt_end_skip is set only if the core has it (the test also runs on the commit before the fix: it then fails on the check, not on the compile). */
template <class K> static auto set_skip(K& k, int v, int) -> decltype(k.ckpt_end_skip = v, void()) { k.ckpt_end_skip = v; }
template <class K> static void set_skip(K&, int, long) {}

/* A family without save_inside (the Qwen4 form): save needs the slot position = pos. */
struct Fam {
    strata_family fam{};
    strata_fam_state spec_row{};
    int slot_pos = 0;
    std::vector<int64_t> saved;
    static Fam* of(strata_family* f) { return static_cast<Fam*>(f->self); }
    static const strata_fam_state* cb_spec(strata_family* f, int* n) { if (n != nullptr) *n = 1; return &of(f)->spec_row; }
    static void cb_slot_reset(strata_family* f, int) { of(f)->slot_pos = 0; }
    static int cb_save(strata_family* f, int, int64_t pos, void* image) {
        Fam* s = of(f);
        if (s->slot_pos != pos || image == nullptr) return -1;
        s->saved.push_back(pos);
        return 0;
    }
    static int cb_restore(strata_family*, int, int64_t, const void*) { return 0; }
    static int cb_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
        Fam* s = of(f);
        s->slot_pos = static_cast<int>(b->rows[b->n - 1].pos) + 1;
        static float lg[16];
        std::memset(lg, 0, sizeof(lg));
        lg[1] = 1.0f;
        out->logits = lg;
        out->n_logits = 0;
        for (int i = 0; i < b->n; ++i) if (b->rows[i].want_logits != STRATA_FAM_WANT_NONE) ++out->n_logits;
        return 0;
    }
    static int cb_commit(strata_family*, int, int) { return 0; }
    Fam() {
        std::memset(&spec_row, 0, sizeof(spec_row));
        spec_row.name = "tag"; spec_row.bytes_slot = 8; spec_row.rollback = STRATA_FAM_RB_LENGTH; spec_row.in_image = 1;
        std::memset(&fam, 0, sizeof(fam));
        fam.self = this; fam.spec = &Fam::cb_spec; fam.slot_reset = &Fam::cb_slot_reset; fam.save = &Fam::cb_save;
        fam.restore = &Fam::cb_restore; fam.step = &Fam::cb_step; fam.commit = &Fam::cb_commit;
    }
};

static std::vector<int32_t> make_prompt(int len) {
    std::vector<int32_t> p((size_t) len, 1);
    for (int i = 0; i < len; ++i) p[(size_t) i] = (i % 13) + 1;
    return p;
}

/* One request of `len` tokens; returns the saved positions. */
static std::vector<int64_t> run_one(int skip, int len, FILE* out, FILE* logf) {
    Fam tf;
    sv::Slots slots(1, 0);
    sv::Keep keep(slots, &tf.fam, out, logf);
    sv::KeepConfig kc;
    kc.ckpt_min_prompt = 16; kc.ckpt_slots = 4; kc.pfx_step = 0; kc.pfx_rungs = 0; kc.pfx_tail = 1; kc.pfx_floor = 1024;
    set_skip(kc, skip, 0);
    std::string why;
    CHECK(keep.init(kc, &why), "keep init");
    sv::StepConfig sc;
    sc.chunk = 131072; sc.max_ctx = 409600; sc.vocab = 16;
    sv::Step step(&tf.fam, out, logf, sc);
    step.hooks.ckpt_save = [&](sv::Req& rq) { return keep.ckpt_save(rq); };
    step.hooks.read_fed = [&](sv::Req& rq, int fed, int na) { keep.read_fed(rq, fed, na); };
    sv::Req& rq = slots[0];
    rq.active = true; rq.slot = 0;
    rq.prompt_ids = make_prompt(len); rq.prompt_len = len; rq.prefill_pos = 0; rq.max_new = 1; rq.is_solo = true;
    keep.started(rq, 0);
    for (int it = 0; it < 8 && rq.active && rq.reading(); ++it) CHECK(step.run_pass(slots, 1) == 0, "step pass");
    CHECK(rq.prefill_pos == len, "all tokens read");
    return tf.saved;
}

int main(int argc, char** argv) {
    FILE* out = std::fopen(argc > 1 ? argv[1] : "keep_end_skip.out", "w");
    if (out == nullptr) return 1;
    { const int sr[strata::one::sample::kServeRowN] = {16, 1, 96, 32, 4, 24, 10, 64, 64}; strata::one::sample::serve_rows_set(sr); }
    const std::vector<int64_t> off = run_one(0, 100, out, stderr);
    CHECK(std::count(off.begin(), off.end(), 99) == 1 && std::count(off.begin(), off.end(), 100) == 1, "row 0: both saves, at 99 and at 100 (old behavior)");
    CHECK(off.size() == 2, "row 0: exactly 2 saves");
    const std::vector<int64_t> on = run_one(1, 100, out, stderr);
    CHECK(std::count(on.begin(), on.end(), 99) == 1, "row 1: the prompt_len - 1 save stays");
    CHECK(std::count(on.begin(), on.end(), 100) == 0, "row 1: no prompt_len save when the prompt_len - 1 save exists");
    CHECK(on.size() == 1, "row 1: exactly 1 save");
    std::fclose(out);
    if (g_fail != 0) { std::printf("FAIL KEEP-END-SKIP: %d failure(s)\n", g_fail); return 1; }
    std::printf("PASS KEEP-END-SKIP\n");
    return 0;
}
CPP

nice -n 19 g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer -D_GLIBCXX_ASSERTIONS \
    -I"$C" -I"$E/src" -I"$E/include" "$T/keep_end_skip_test.cpp" -o "$T/keep_end_skip_test" || fail "compile"
"$T/keep_end_skip_test" "$T/out.txt" || fail "run"
