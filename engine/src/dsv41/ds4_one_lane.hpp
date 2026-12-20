// ds4_one_lane.hpp - WP6F, 29 Nov 2026: the DeepSeek adapter of the one CPU lane (WP6b: the common switches live in core/one_lane_common.hpp). ASD-STE100.
// Host code only. WP0 adds one include line and one call line to ds4_one_hub.hpp (RANGE-REQUEST.wp6.md).
// The ONE switch is STRATA_ONE_LANE (unset = the parent path, 0 = off, 1 = on, auto = the auto rule of the pair rates). It is read in ONE place: strata::one::lane::on() (core/one_lane.hpp).
// With the switch on, the loops of the DeepSeek CPU experts (cpu_experts_mx and cpu_experts_iq; the EXL3 loop is OWED, see ds4_lane_fmts.hpp) start with an `if (lane::on())` block: it builds the groups
// of the entries and runs the core expert job. The parent text below each block runs with the switch unset. The old names DS4_LANE_* are alias rows of the overlay.
// What is specific to DeepSeek here: STRATA_ONE_LANE_KERN (a number 0..2 -> DS4_LANE_KERN2) and the registration of the format rows.
// THREADS, WAIT, OVERLAP are the core switches of core/one_lane_common.hpp (the same code as Inkling2).
// The call sites that read DS4_PREP_OVERLAP, DS4_GPU_WAIT, STRATA_DS4_LANE_FREE and STRATA_DS4_CPU_LANE (ds4_model.cu 1290, 1293, 7810, 7830, 7853, 10229)
// read them through ::strata::one::lane::env, and --cpu-threads through ::strata::one::lane::resolve_threads (WP6 edits inside its ranges).
// U10a (5 Dec 2026): DeepSeek ships ON by the DATA row STRATA_ONE_LANE=1 (engine=ds4) of the profile. The row "auto" has no DeepSeek pair rows (PAIR_LANE, LANE_BYTES, LANE_REF_PICKS), so auto gives NO VERDICT = off (state line why). The "0.54 ms gap"
// (c1 legs pa1 53.315 ms against pa0 52.773 ms, plain step median) is not a code gap: the same-config parent runs differ by 0.576 ms (52.773, 53.000, 53.349) and pa1 against the parent anchor pre.s0 is -0.034 ms;
// the c1 binary had no LANEFIX pin (no "PIN workers" text in it). Evidence and tests: desk EXIT/x5/U10a/REPORT.md.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifndef _WIN32
#include <unistd.h>   // WP6e: before one_core.hpp: one_state.hpp (WP2, line 334) declares `extern char** environ;` with C++ linkage; a later unistd.h then fails (reported to WP2)
#endif

#include "../one/core/one_core.hpp"
#include "../one/core/one_drafter.hpp"   // strata_dr_map_env
#include "../one/core/one_lane.hpp"
#include "../one/core/one_lane_common.hpp"
#include "../one/core/one_params.hpp"   // U-DS-LANE-CFG: strata_op_pair_facts
#include "ds4_lane_fmts.hpp"   // WP6F: the DeepSeek format rows of the one interface (MXFP4, IQ1_M, IQ2_XS, IQ2_XXS)

namespace ds4_one_lane {

// U-DS-LANE-CFG (row DS-012): the rows of the CPU lane tuning, pair.lane.tune.*, from the pair file of the run (STRATA_ONE_PROFILE and STRATA_ONE_PAIR, the same
// files that the hub loads for the drafter rule). No file, no row or a wrong row: ok() is false and why names the row; tune_lane then keeps the first way.
inline strata::one::lane::TuneRows tune_rows() {
    strata_one_facts f = {nullptr, 0, 0};
    if (strata_op_pair_facts(&f, strata_one_env("STRATA_ONE_PROFILE"), strata_one_env("STRATA_ONE_PAIR"), stderr) != 0) {
        strata_one_facts_free(&f);
        strata::one::lane::TuneRows r;
        r.why = "pair.lane.tune.* (the pair file cannot be read)";
        return r;
    }
    const strata::one::lane::TuneRows r = strata::one::lane::tune_rows(&f);
    strata_one_facts_free(&f);
    return r;
}

inline bool apply() {
    if (!strata::one::lane::any_set()) return true;   // off = the parent path
    if (!strata::one::lane::apply_common("DS4_LANE_WAIT", "DS4_PREP_OVERLAP")) return false;   // the old names of DeepSeek, as data
    const char* sw = strata_one_env("STRATA_ONE_LANE");
    const char* kern = strata_one_env("STRATA_ONE_LANE_KERN");
    int on = -2;                                    // -2 not decided, -1 no verdict, 0 off, 1 on
    const char* why = "switch";
    if (strata::one::lane::set(sw)) {
        if (std::strcmp(sw, "1") == 0) on = 1;
        else if (std::strcmp(sw, "0") == 0) on = 0;
        else if (std::strcmp(sw, "auto") == 0) {
            on = strata::one::lane::decide_auto(&why);
            strata::one::lane::set_auto_verdict(on);   // lane::on() reads it
        } else {
            std::fprintf(stderr, "[one-fault] STRATA_ONE_LANE=\"%s\" is not 0, 1 or auto\n", sw);
            return false;
        }
    }
    if (strata::one::lane::set(kern) && std::strcmp(kern, "iqk") == 0) {   // one/gap-laneparts (L12): KERN=iqk selects the iqk rows (rows_iqk.hpp)
        if (!strata::one::cpu::iqk::ok(ds4_lane_fmts::kTypeIq1M) || !strata::one::cpu::iqk::ok(ds4_lane_fmts::kTypeIq2Xs) || !strata::one::cpu::iqk::ok(ds4_lane_fmts::kTypeIq2Xxs)) {
            std::fprintf(stderr, "[one-fault] STRATA_ONE_LANE_KERN=iqk: this build has no iqk rows\n");
            return false;
        }
        strata_one_setenv("STRATA_ONE_LANE_IQK", "1");
    } else if (strata::one::lane::set(kern)) {
        char* e = nullptr;
        const long n = std::strtol(kern, &e, 10);
        if (e == kern || *e != '\0' || n < 0 || n > 2) {
            std::fprintf(stderr, "[one-fault] STRATA_ONE_LANE_KERN=\"%s\" is not 0, 1 or 2\n", kern);
            return false;
        }
        if (strata_dr_map_env("STRATA_ONE_LANE_KERN", "DS4_LANE_KERN2", kern, stderr) != 0) return false;
    }
    if (on == 1 && !ds4_lane_fmts::ensure_rows(ds4_lane_fmts::kMxfp4Id)) return false;   // the format rows of the table
    strata::one::lane::state_line(stderr, "ds4", on < 0 ? 0 : on, why, strata::one::lane::env_threads(), 0, 0, "MXFP4,IQ1_M,IQ2_XS,IQ2_XXS", 0ULL);
    if (on == 1) strata::one::lane::state_at_exit("ds4", "MXFP4,IQ1_M,IQ2_XS,IQ2_XXS");
    return true;
}

}  // namespace ds4_one_lane
