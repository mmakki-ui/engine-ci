#!/bin/bash
# KEEP-MARKS-E2.sh - Regression tests for CD-1 (cb_save_inside stale in_n abort) and CD-3 (multi-chunk interior ckpt_marks). ASD-STE100.
# Needs g++ only (no CUDA, no card, no box). Uses -fsanitize=address,undefined. Scratch in $HOME (zero /tmp).
# Prints PASS KEEP-MARKS-E2 and exits 0.
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../../.." && pwd)
C="$E/src/one/core"
T=$(mktemp -d "${HOME}/tmp-keep-marks-e2.XXXXXX")
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL KEEP-MARKS-E2: $*"; exit 1; }

cat > "$T/keep_marks_e2_test.cpp" <<'CPP'
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "one_serve_keep.hpp"
#include "one_serve_slots.hpp"
#include "one_serve_step.hpp"

namespace sv = strata::one::serve;

static int g_fail = 0;
static const char* g_case = "init";
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL [%s]: %s (%s:%d)\n", g_case, msg, __FILE__, __LINE__); ++g_fail; } } while (0)

/* Mirrors ds4_family.hpp Slot::in_n / in_pos0 / in_marks + strict do_step() mismatch check. */
struct StrictFam {
    strata_family fam{};
    strata_fam_state spec_row{};
    int vocab = 16;
    int slot_pos = 0;
    int in_n = 0;
    int64_t in_pos0 = 0;
    bool in_has_end = false;
    std::vector<int64_t> in_marks;
    std::vector<int64_t> save_inside_calls;
    std::vector<int64_t> saved_positions;
    std::set<int64_t> decline_inside;
    uint64_t tags = 0;
    bool step_mismatch = false;

    static StrictFam* of(strata_family* f) { return static_cast<StrictFam*>(f->self); }

    static const strata_fam_state* cb_spec(strata_family* f, int* n) {
        if (n != nullptr) *n = 1;
        return &of(f)->spec_row;
    }
    static void cb_slot_reset(strata_family* f, int) {
        StrictFam* s = of(f);
        s->slot_pos = 0;
        s->in_n = 0;
        s->in_pos0 = 0;
        s->in_marks.clear();
    }
    static int cb_save(strata_family* f, int, int64_t pos, void* image) {
        StrictFam* s = of(f);
        if (s->slot_pos != pos || image == nullptr) return -1;
        uint64_t tag = ++s->tags;
        std::memcpy(image, &tag, sizeof(tag));
        s->saved_positions.push_back(pos);
        return 0;
    }
    static int cb_save_inside(strata_family* f, int, int64_t pos0, int n, int64_t pos, void* image) {
        StrictFam* s = of(f);
        s->save_inside_calls.push_back(pos);
        if (image == nullptr || s->slot_pos != pos0) return -1;
        if (s->in_n != n || s->in_pos0 != pos0) {
            s->in_marks.clear();
            s->in_has_end = false;
            s->in_n = 0;
            s->in_pos0 = 0;
        }
        if (s->decline_inside.count(pos) != 0) return -1;
        const bool at_end = (n >= 2 && pos == pos0 + n - 1);
        if (at_end) {
            s->in_has_end = true;
        } else {
            if (pos <= pos0 || pos >= pos0 + n - 1) return -1;
            if (std::find(s->in_marks.begin(), s->in_marks.end(), pos) == s->in_marks.end())
                s->in_marks.push_back(pos);
        }
        s->in_n = n;
        s->in_pos0 = pos0;
        uint64_t tag = ++s->tags;
        std::memcpy(image, &tag, sizeof(tag));
        return 0;
    }
    static int cb_restore(strata_family*, int, int64_t, const void*) { return 0; }
    static int cb_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
        StrictFam* s = of(f);
        if (s->in_n != 0) {
            if (b->n != s->in_n || b->rows[0].pos != s->in_pos0 ||
                b->rows[b->n - 1].want_logits == STRATA_FAM_WANT_NONE) {
                s->step_mismatch = true;
                return -1;
            }
            for (int64_t mp : s->in_marks) s->saved_positions.push_back(mp);
            if (s->in_has_end) s->saved_positions.push_back(s->in_pos0 + s->in_n - 1);
            s->in_n = 0;
            s->in_pos0 = 0;
            s->in_has_end = false;
            s->in_marks.clear();
        }
        s->slot_pos = static_cast<int>(b->rows[b->n - 1].pos) + 1;
        static float lg[16];
        std::memset(lg, 0, sizeof(lg));
        lg[1] = 1.0f;
        out->logits = lg;
        out->n_logits = 0;
        for (int i = 0; i < b->n; ++i)
            if (b->rows[i].want_logits != STRATA_FAM_WANT_NONE) ++out->n_logits;
        return 0;
    }
    static int cb_commit(strata_family*, int, int) { return 0; }

    StrictFam() {
        std::memset(&spec_row, 0, sizeof(spec_row));
        spec_row.name = "tag";
        spec_row.bytes_slot = 8;
        spec_row.rollback = STRATA_FAM_RB_LENGTH;
        spec_row.in_image = 1;
        std::memset(&fam, 0, sizeof(fam));
        fam.self = this;
        fam.spec = &StrictFam::cb_spec;
        fam.slot_reset = &StrictFam::cb_slot_reset;
        fam.save = &StrictFam::cb_save;
        fam.save_inside = &StrictFam::cb_save_inside;
        fam.restore = &StrictFam::cb_restore;
        fam.step = &StrictFam::cb_step;
        fam.commit = &StrictFam::cb_commit;
    }
};

static std::vector<int32_t> make_prompt(int len) {
    std::vector<int32_t> p(static_cast<size_t>(len), 1);
    for (int i = 0; i < len; ++i) p[static_cast<size_t>(i)] = (i % 13) + 1;
    return p;
}

static sv::KeepConfig make_keep_cfg(int ckpt_slots) {
    sv::KeepConfig kc;
    kc.ckpt_min_prompt = 2;
    kc.ckpt_slots = ckpt_slots;
    kc.pfx_step = 0;
    kc.pfx_rungs = 0;
    kc.pfx_tail = 1;
    kc.pfx_floor = 1024;
    return kc;
}

static void test_cd1a_primary_declined_after_secondary(FILE* out, FILE* logf) {
    g_case = "cd1a_primary_declined";
    StrictFam tf;
    sv::Slots slots(1, 0);
    sv::Keep keep(slots, &tf.fam, out, logf);
    std::string why;
    CHECK(keep.init(make_keep_cfg(7), &why), "keep init");

    sv::Req& rq = slots[0];
    rq.active = true;
    rq.slot = 0;
    rq.prompt_ids = make_prompt(100);
    rq.prompt_len = 100;
    rq.prefill_pos = 0;
    rq.marks = {30, 60};
    rq.max_new = 4;
    keep.started(rq, 0);
    /* Force primary = 60 while secondary = 30 remains in ckpt_marks (old loop called 30 first and aborted). */
    rq.ckpt_at = 60;
    rq.ckpt_pending = true;
    tf.decline_inside.insert(60);

    CHECK(!keep.ckpt_save_inside(rq, 100), "primary 60 decline must return false");
    CHECK(tf.save_inside_calls.size() == 1 && tf.save_inside_calls[0] == 60, "must try primary 60 first before secondary 30");
    CHECK(tf.in_n == 0 && tf.in_marks.empty(), "zero stale in_n/in_marks after decline");
    CHECK(!rq.ckpt_marks.empty(), "future/unprocessed marks kept");
}

static void test_cd1b_want_end_declined(FILE* out, FILE* logf) {
    g_case = "cd1b_want_end_declined";
    StrictFam tf;
    sv::Slots slots(1, 0);
    sv::Keep keep(slots, &tf.fam, out, logf);
    std::string why;
    CHECK(keep.init(make_keep_cfg(7), &why), "keep init");

    sv::Req& rq = slots[0];
    rq.active = true;
    rq.slot = 0;
    rq.prompt_ids = make_prompt(100);
    rq.prompt_len = 100;
    rq.prefill_pos = 0;
    rq.ckpt_marks = {30};
    rq.ckpt_at = 0;
    rq.ckpt_pending = true;
    tf.decline_inside.insert(99);

    CHECK(!keep.ckpt_save_inside(rq, 100), "want_end 99 decline must return false");
    CHECK(tf.save_inside_calls.size() == 1 && tf.save_inside_calls[0] == 99, "must try primary 99 first before secondary 30");
    CHECK(tf.in_n == 0 && tf.in_marks.empty(), "zero stale in_n/in_marks");
}

static void test_cd1c_primary_ok_secondary_declined(FILE* out, FILE* logf) {
    g_case = "cd1c_primary_ok_secondary_declined";
    StrictFam tf;
    sv::Slots slots(1, 0);
    sv::Keep keep(slots, &tf.fam, out, logf);
    std::string why;
    CHECK(keep.init(make_keep_cfg(7), &why), "keep init");

    sv::Req& rq = slots[0];
    rq.active = true;
    rq.slot = 0;
    rq.prompt_ids = make_prompt(100);
    rq.prompt_len = 100;
    rq.prefill_pos = 0;
    rq.marks = {30, 60};
    rq.max_new = 4;
    keep.started(rq, 0);
    tf.decline_inside.insert(60);

    CHECK(keep.ckpt_save_inside(rq, 100), "primary 30 accepted -> must return true even if secondary 60 declined");
    CHECK(tf.in_n == 100 && tf.in_marks.size() == 1 && tf.in_marks[0] == 30, "in_n matches 100 and only 30 queued");

    strata_fam_row row[100];
    for (int i = 0; i < 100; ++i) {
        row[i] = strata_fam_row{0, i, 1, i == 99 ? STRATA_FAM_WANT_LOGITS : STRATA_FAM_WANT_NONE, 0, 0, 0};
    }
    strata_fam_batch b{100, row, 1, nullptr, 0};
    strata_fam_out fout{};
    CHECK(StrictFam::cb_step(&tf.fam, &b, &fout) == 0 && !tf.step_mismatch, "step succeeds with matching in_n");
    CHECK(std::find(tf.saved_positions.begin(), tf.saved_positions.end(), 30) != tf.saved_positions.end(), "mark 30 saved");
}

static void test_cd1d_stale_chunk_reset_and_dedup() {
    g_case = "cd1d_stale_reset_dedup";
    StrictFam tf;
    uint8_t img[8];
    CHECK(StrictFam::cb_save_inside(&tf.fam, 0, 0, 100, 30, img) == 0, "first accept");
    CHECK(StrictFam::cb_save_inside(&tf.fam, 0, 0, 100, 30, img) == 0, "duplicate accept");
    CHECK(tf.in_marks.size() == 1, "dedup keeps 1 mark");
    tf.decline_inside.insert(20);
    CHECK(StrictFam::cb_save_inside(&tf.fam, 0, 0, 60, 20, img) == -1, "decline on new chunk size");
    CHECK(tf.in_n == 0 && tf.in_pos0 == 0 && tf.in_marks.empty(), "stale (0,100) cleared on new chunk decline");
}

static void test_cd3a_multichunk_400k_all_marks_saved(FILE* out, FILE* logf) {
    g_case = "cd3a_multichunk_400k";
    StrictFam tf;
    sv::Slots slots(1, 0);
    sv::Keep keep(slots, &tf.fam, out, logf);
    std::string why;
    CHECK(keep.init(make_keep_cfg(7), &why), "keep init");

    sv::StepConfig sc;
    sc.chunk = 131072;
    sc.max_ctx = 409600;
    sc.vocab = tf.vocab;
    sv::Step step(&tf.fam, out, logf, sc);
    step.hooks.ckpt_save = [&](sv::Req& rq) { return keep.ckpt_save(rq); };
    step.hooks.ckpt_save_inside = [&](sv::Req& rq, int n) { return keep.ckpt_save_inside(rq, n); };
    step.hooks.read_fed = [&](sv::Req& rq, int fed, int na) { keep.read_fed(rq, fed, na); };

    sv::Req& rq = slots[0];
    rq.active = true;
    rq.slot = 0;
    rq.prompt_ids = make_prompt(409600);
    rq.prompt_len = 409600;
    rq.prefill_pos = 0;
    rq.marks = {50000, 180000, 350000};
    rq.max_new = 1;
    rq.is_solo = true;
    keep.started(rq, 0);

    for (int iter = 0; iter < 8 && rq.active && rq.reading(); ++iter) {
        int rc = step.run_pass(slots, 1);
        CHECK(rc == 0 && !tf.step_mismatch, "step pass succeeded with zero mismatch");
    }
    CHECK(rq.prefill_pos == 409600, "all 409600 tokens read");
    for (int64_t want : {int64_t(50000), int64_t(180000), int64_t(350000), int64_t(409599)}) {
        CHECK(std::find(tf.saved_positions.begin(), tf.saved_positions.end(), want) != tf.saved_positions.end(),
              "expected interior/end mark saved");
    }
}

static void test_cd3b_nonfinal_preserves_future_marks(FILE* out, FILE* logf) {
    g_case = "cd3b_nonfinal_preserves_future";
    StrictFam tf;
    sv::Slots slots(1, 0);
    sv::Keep keep(slots, &tf.fam, out, logf);
    std::string why;
    CHECK(keep.init(make_keep_cfg(7), &why), "keep init");

    sv::Req& rq = slots[0];
    rq.active = true;
    rq.slot = 0;
    rq.prompt_ids = make_prompt(409600);
    rq.prompt_len = 409600;
    rq.prefill_pos = 0;
    rq.marks = {50000, 200000};
    rq.max_new = 1;
    keep.started(rq, 0);

    CHECK(keep.ckpt_save_inside(rq, 131072), "non-final chunk saves 50000");
    CHECK(rq.ckpt_marks.size() == 1 && rq.ckpt_marks[0] == 200000, "future mark 200000 preserved");
    CHECK(rq.ckpt_at == 200000 && rq.ckpt_pending, "ckpt_at re-armed to 200000");
}

static void test_cd3c_skipped_past_mark_logged(FILE* out, const char* log_path) {
    g_case = "cd3c_skipped_past_mark_logged";
    StrictFam tf;
    sv::Slots slots(1, 0);
    FILE* logf = std::fopen(log_path, "w+");
    CHECK(logf != nullptr, "open scratch log");
    if (logf == nullptr) return;
    sv::Keep keep(slots, &tf.fam, out, logf);
    std::string why;
    CHECK(keep.init(make_keep_cfg(7), &why), "keep init");

    sv::Req& rq = slots[0];
    rq.active = true;
    rq.slot = 0;
    rq.prompt_ids = make_prompt(100);
    rq.prompt_len = 100;
    rq.prefill_pos = 30;
    tf.slot_pos = 30;
    rq.ckpt_marks = {10, 60};
    rq.ckpt_at = 60;
    rq.ckpt_pending = true;

    CHECK(keep.ckpt_save_inside(rq, 70), "save_inside accepts 60");
    std::fflush(logf);
    std::rewind(logf);
    char buf[512] = {};
    const size_t nr = std::fread(buf, 1, sizeof(buf) - 1, logf);
    (void) nr;
    std::fclose(logf);
    CHECK(std::strstr(buf, "skipped past mark 10") != nullptr, "past mark 10 must be logged, not silently dropped");
}

int main(int argc, char** argv) {
    const char* out_path = (argc > 1) ? argv[1] : "keep_marks_e2.out";
    const char* log_path = (argc > 2) ? argv[2] : "keep_marks_e2.log";
    FILE* out = std::fopen(out_path, "w");
    if (out == nullptr) return 1;
    { const int sr[strata::one::sample::kServeRowN] = {16, 1, 96, 32, 4, 24, 10, 64, 64}; strata::one::sample::serve_rows_set(sr); }
    test_cd1a_primary_declined_after_secondary(out, stderr);
    test_cd1b_want_end_declined(out, stderr);
    test_cd1c_primary_ok_secondary_declined(out, stderr);
    test_cd1d_stale_chunk_reset_and_dedup();
    test_cd3a_multichunk_400k_all_marks_saved(out, stderr);
    test_cd3b_nonfinal_preserves_future_marks(out, stderr);
    test_cd3c_skipped_past_mark_logged(out, log_path);
    std::fclose(out);
    if (g_fail != 0) {
        std::printf("FAIL KEEP-MARKS-E2: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS KEEP-MARKS-E2\n");
    return 0;
}
CPP

nice -n 19 g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer -D_GLIBCXX_ASSERTIONS \
    -I"$C" -I"$E/src" -I"$E/include" "$T/keep_marks_e2_test.cpp" -o "$T/keep_marks_e2_test" || fail "compile"
"$T/keep_marks_e2_test" "$T/out.txt" "$T/cd3c.log" || fail "run"
