#!/bin/bash
# T11, changed by S2 Q4STAGE (ruling FABLE-Q4-STAGEQ-1300, ASTRA-STAGEQ-r0.md).
# Part 1: the shipped Qwen4 pair has NO pair.route.max_stage row (stage 64 failed the top1 bar).
#         The family reader resolves the shipped pair with max_stage 0 and no fault; the core
#         rate decision then runs no probe and routes a cold pick to the CPU lane.
# Part 2: the stage route mechanism on a TEMP COPY of the pair with the row max_stage 64 added
#         by this test (the data file of the engine is not changed). Synthetic timings check
#         both verdicts without a card.
set -eu
E=$(cd "$(dirname "$0")/../../.." && pwd)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
PAIR=${ONE_QD_PAIR:-$E/data/one/pair-msi-stealth16-a1vig-q4.txt}
fail() { echo "FAIL Q-ROUTE: $*"; exit 1; }
n_row=$(grep -c -E "^[[:space:]]*pair\.route\.max_stage([[:space:]]|$)" "$PAIR" || true)
[ "$n_row" = 0 ] || fail "the shipped Qwen4 pair has $n_row pair.route.max_stage row(s); ruling FABLE-Q4-STAGEQ-1300 takes the row out"
grep -q -E "^# pair\.route\.max_stage is ABSENT on purpose \(ruling FABLE-Q4-STAGEQ-1300" "$PAIR" \
    || fail "the shipped Qwen4 pair has no comment line that records the absent row and its ruling"
echo "Q-ROUTE 1: the shipped Qwen4 pair has no pair.route.max_stage row and records the ruling"
cat > "$T/route.cpp" <<'CPP'
#include "qwen4_family_step.hpp"
#include <cassert>
#include <cstring>

namespace R = strata::one::rate;
struct Probe {
    bool gain;
    int room;
    int bodies() const { return room; }
    double cpu_ms(int n, int) const { return n; }
    double stage_ms(int n, int) const { return n * 0.01; }
    double card_ms(int n) const { return n * 0.01; }
    double disk_ms() const { return 0; }
    double token_ms(const OnePairRates& r) const { return gain && r.max_stage ? 1 : 2; }
};
int main(int argc, char** argv) {
    assert(argc == 7);
    const long long want = std::atoll(argv[6]);
    const bool shipped = std::strcmp(argv[5], "shipped") == 0;
    strata_oc_facts f;
    strata_oc_facts_init(&f);
    if (strata_op_resolve(argv[1], argv[2], argv[3], argv[4], "B", &f, strata_op_global(), stderr)) return 1;
    auto facts = strata_one_params_facts();
    qwen4::StepRows rows;
    std::string why;
    if (!qwen4::step_rows_read(facts, &rows, &why)) {
        std::fprintf(stderr, "FAIL Q-ROUTE: step_rows_read refused the pair: %s\n", why.c_str());
        return 1;
    }
    // ESC-Q-EXP group 4 permits an absent cap for stage-off controls; a cap that is not whole is refused with its name.
    strata_oc_facts control;
    strata_oc_facts_init(&control);
    qwen4::StepRows off;
    assert(qwen4::step_rows_read(&control, &off, &why) && off.max_stage == 0);
    strata_oc_set(&control, "pair.route.max_stage", "1.5");
    assert(!qwen4::step_rows_read(&control, &off, &why));
    assert(why.find("pair.route.max_stage") != std::string::npos);
    strata_oc_facts_free(&control);
    const auto slots = rows.max_stage;
    if (slots != want) {
        std::fprintf(stderr, "FAIL Q-ROUTE: the %s pair resolves max_stage %lld, expected %lld\n", argv[5], slots, want);
        return 1;
    }
    R::Rows w;
    assert(R::rows_read(facts, &w, stderr));
    if (shipped) {
        // max_stage 0: the core probe does not run (room 0) and the verdict is max_stage 0; the family rates
        // (qwen4_family_exp.hpp:52 exp_rates, with the 7 lane rates of Q-EXP.sh and a stage rate) give no stage
        // slot, and the router sends a cold pick to the CPU lane, with no fault.
        Probe p{true, 0};
        OnePairRates r{};
        r.t_link = 1;
        r.max_stage = 9;
        assert(R::start(p, w, "shipped", 1024, (int) slots, &f, &r, stderr) == R::kNoProbe);
        assert(r.max_stage == 0);
        OnePairRates fr{};
        assert(qwen4::exp_rates("1,3000,0.01,0.05,10000,0.001,0", "0.05", slots, &fr) && fr.max_stage == 0);
        assert(strata::one::mover::step_stage_slots(&fr) == 0);
        OneColdPick cold{0, 1, 2, 1024};
        int route = -1;
        assert(strata::one::mover::route_step(&cold, 1, 1, &fr, &route) == 0);
        assert(route == ONE_CPU);
        strata_oc_facts_free(&f);
        std::printf("PASS Q-ROUTE shipped max_stage=0: no probe, no stage slot, CPU route, no fault\n");
        return 0;
    }
    double picks, cap;
    assert(strata_oc_get_dbl(facts, "m.num_experts_per_tok", &picks));
    assert(strata_oc_get_dbl(facts, "m.reserve.m_forest_cap", &cap));
    assert(slots <= picks * cap); // card_ms must fit probe_bufs
    for (bool gain : {false, true}) {
        Probe p{gain, static_cast<int>(slots)};
        OnePairRates r{};
        r.t_link = 1;
        assert(R::start(p, w, gain ? "fast" : "slow", 1024, slots, &f, &r, stderr) == R::kMeasured);
        assert(r.max_stage == (gain ? slots : 0));
        OneColdPick cold{0, 1, 2, 1024};
        int route = -1;
        assert(strata::one::mover::route_step(&cold, 1, 1, &r, &route) == 0);
        assert(route == (gain ? ONE_STAGE : ONE_CPU));
    }
    strata_oc_facts_free(&f);
    std::printf("PASS Q-ROUTE slots=%lld CPU and STAGE\n", slots);
}
CPP
g++ -std=c++17 -pthread -I"$E/src/one" -I"$E/src" -I"$E/src/qwen4" -I"$E/include" "$T/route.cpp" -o "$T/route"
echo 'gpu.alloc_gran_mib 8' > "$T/pc"
PROF=${ONE_QD_PROFILE:-$E/data/one/one-profile.txt}
FACTS=${ONE_QD_FACTS:-$E/src/qwen4/gen/qwen4.model-facts.txt}
env -i STRATA_ONE_LANE=off "$T/route" "$PROF" "$T/pc" "$FACTS" "$PAIR" shipped 0 || fail "part 1: the shipped pair"
cp "$PAIR" "$T/pair_stage.txt"
printf '\n# Q-ROUTE.sh part 2: the stage cap of the test copy (the data file of the engine is not changed)\npair.route.max_stage 64\n' >> "$T/pair_stage.txt"
env -i STRATA_ONE_LANE=off "$T/route" "$PROF" "$T/pc" "$FACTS" "$T/pair_stage.txt" stage 64 || fail "part 2: the stage copy"
echo "PASS Q-ROUTE"
