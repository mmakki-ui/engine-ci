#!/bin/bash
# DSPARK-KIND-FACTS.sh - RED-first host test for FIX-DSPARK-RES Commit 1 (Part B). ASD-STE100.
# Verifies ink_one_params::apply() and ink_one_seam::fill_boot_facts() preserve active m.drafter.kind
# ("dspark" in a dspark run, "dflash2" in a dflash2 run) after strata_oc_load_three reads ink.model-facts.txt:23.
set -u
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../../.." && pwd)
SCRATCH=${DSPARK_TMP:-$HOME}
case "$SCRATCH" in
  /tmp|/tmp/*) echo "FAIL DSPARK-KIND-FACTS: scratch must not be in /tmp"; exit 2 ;;
esac
W=$(mktemp -d "$SCRATCH/.dspark-kind-facts.XXXXXX")
export TMPDIR="$W"
trap 'rm -rf "$W"' EXIT

V_INC="$E/src/inkling2"
C_INC="$E/src/one/core"
cat > "$W/test_kind.cpp" <<'CPP'
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "inkling2/ink_one_params.h"
#include "inkling2/ink_one_seam.h"

void strata::artifact::StrataFileReader::close() {}

static int g_fails = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { ++g_fails; std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); } \
    else { std::fprintf(stdout, "ok   %s\n", (msg)); } \
} while (0)

static void set_paths(const std::string& data_dir, const std::string& pc_file) {
    setenv("STRATA_ONE_PROFILE", (data_dir + "/one-profile.txt").c_str(), 1);
    setenv("STRATA_ONE_PC", pc_file.c_str(), 1);
    setenv("STRATA_ONE_MODEL", (data_dir + "/gen/ink.model-facts.txt").c_str(), 1);
    setenv("STRATA_ONE_PAIR", (data_dir + "/pair-msi-stealth16-a1vig-ink.txt").c_str(), 1);
}

static std::string seam_resolved_kind(const std::string& data_dir, const std::string& pc_file,
                                      const ink2::InkModelFile& mf, bool draft_on = true) {
    strata_one_facts bf = {};
    ink_one_seam::SchedRows sr;
    ink_one_seam::fill_boot_facts(mf, sr, &bf, draft_on);
    strata_oc_facts extra;
    strata_oc_facts_init(&extra);
    for (int i = 0; i < bf.n; ++i) strata_oc_set(&extra, bf.a[i].k, bf.a[i].v);
    strata_oc_facts out;
    strata_oc_facts_init(&out);
    strata_op_table tab = {0, nullptr, 0, 0, {0}, 'A', 0ULL, 0, 0, 0, 0, 0, 0};
    const int rc = strata_op_resolve_ov(
        (data_dir + "/one-profile.txt").c_str(),
        pc_file.c_str(),
        (data_dir + "/gen/ink.model-facts.txt").c_str(),
        (data_dir + "/pair-msi-stealth16-a1vig-ink.txt").c_str(),
        "B", extra.n > 0 ? &extra : nullptr, &out, &tab, stderr);
    const char* got = (rc == 0) ? strata_oc_get(&out, "m.drafter.kind") : nullptr;
    std::string res = got != nullptr ? got : "(null)";
    strata_op_table_free(&tab);
    strata_oc_facts_free(&out);
    strata_oc_facts_free(&extra);
    strata_one_facts_free(&bf);
    return res;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: test_kind <engine/data/one> <scratch>\n");
        return 2;
    }
    const std::string data_dir = argv[1];
    const std::string scratch = argv[2];
    const std::string pc_file = scratch + "/pc.txt";
    {
        FILE* f = std::fopen(pc_file.c_str(), "wb");
        std::fputs("pc.gpu.vram_mib 16000\ngpu.alloc_gran_mib 8\ngpu.reserve_boot_mib 64\n", f);
        std::fclose(f);
    }

    ink2::InkModelFile mf;
    mf.kind = ink2::ModelSourceKind::Strata;
    mf.m.c.n_phys = 24;
    mf.m.c.n_experts = 128;
    mf.m.c.top_k = 8;
    mf.m.c.hidden = 2304;
    mf.m.c.vocab_unpadded = 200058;
    mf.m.c.core_start = 6;
    mf.m.c.core_end = 18;
    mf.m.c.num_passes = 3;
    mf.m.c.gate_rank = 64;
    mf.m.c.is_swa.assign(24, 0);
    mf.m.dspark.present = true;

    ink2::BackendOpts bopts;
    bopts.max_ctx = 32768;
    bopts.parallel = 1;

    set_paths(data_dir, pc_file);

    // Case 1: dsB run (STRATA_ONE_DRAFTER=dspark, INK_DF2=0, INK_DF2_NO_DSPARK=0)
    setenv("STRATA_ONE_DRAFTER", "dspark", 1);
    setenv("INK_DF2", "0", 1);
    setenv("INK_DF2_NO_DSPARK", "0", 1);
    CHECK(ink_one_params::apply(mf, bopts), "apply(dspark) returns true");
    const strata_oc_facts* pf1 = strata_one_params_facts();
    const char* dk1 = pf1 != nullptr ? strata_oc_get(pf1, "m.drafter.kind") : nullptr;
    std::printf("  apply(dspark) -> m.drafter.kind=%s\n", dk1 ? dk1 : "(null)");
    CHECK(dk1 != nullptr && std::strcmp(dk1, "dspark") == 0,
          "ink_one_params::apply preserves m.drafter.kind == dspark after ink.model-facts.txt");
    const std::string sk1 = seam_resolved_kind(data_dir, pc_file, mf);
    std::printf("  seam(dspark)  -> m.drafter.kind=%s\n", sk1.c_str());
    CHECK(sk1 == "dspark", "ink_one_seam::fill_boot_facts preserves m.drafter.kind == dspark");

    // Case 2: dflash2 run (STRATA_ONE_DRAFTER=dflash2, INK_DF2=1, INK_DF2_NO_DSPARK=1)
    strata_op_table_free(strata_op_global());
    setenv("STRATA_ONE_DRAFTER", "dflash2", 1);
    setenv("INK_DF2", "1", 1);
    setenv("INK_DF2_NO_DSPARK", "1", 1);
    CHECK(ink_one_params::apply(mf, bopts), "apply(dflash2) returns true");
    const strata_oc_facts* pf2 = strata_one_params_facts();
    const char* dk2 = pf2 != nullptr ? strata_oc_get(pf2, "m.drafter.kind") : nullptr;
    std::printf("  apply(dflash2) -> m.drafter.kind=%s\n", dk2 ? dk2 : "(null)");
    CHECK(dk2 != nullptr && std::strcmp(dk2, "dflash2") == 0,
          "ink_one_params::apply sets m.drafter.kind == dflash2");
    const std::string sk2 = seam_resolved_kind(data_dir, pc_file, mf);
    std::printf("  seam(dflash2)  -> m.drafter.kind=%s\n", sk2.c_str());
    CHECK(sk2 == "dflash2", "ink_one_seam::fill_boot_facts preserves m.drafter.kind == dflash2");

    // Case 3: STRATA_ONE_DRAFTER unset, INK_DF2=0, dspark present -> dspark
    strata_op_table_free(strata_op_global());
    unsetenv("STRATA_ONE_DRAFTER");
    unsetenv("INK_ONE_DRAFTER");
    setenv("INK_DF2", "0", 1);
    setenv("INK_DF2_NO_DSPARK", "0", 1);
    CHECK(ink_one_params::apply(mf, bopts), "apply(dspark implicit) returns true");
    const strata_oc_facts* pf3 = strata_one_params_facts();
    const char* dk3 = pf3 != nullptr ? strata_oc_get(pf3, "m.drafter.kind") : nullptr;
    std::printf("  apply(implicit dspark) -> m.drafter.kind=%s\n", dk3 ? dk3 : "(null)");
    CHECK(dk3 != nullptr && std::strcmp(dk3, "dspark") == 0,
          "ink_one_params::apply gives m.drafter.kind == dspark when dspark present and DF2=0");

    // Case 4 (FIX-DSPARK-RES-R1 BLOCKING-1): --draft off (enable_dspark=false, draft_on=false) overrides dspark.present -> "off"
    strata_op_table_free(strata_op_global());
    unsetenv("STRATA_ONE_DRAFTER");
    unsetenv("INK_ONE_DRAFTER");
    setenv("INK_DF2", "0", 1);
    setenv("INK_DF2_NO_DSPARK", "0", 1);
    ink2::BackendOpts bopts_off = bopts;
    bopts_off.enable_dspark = false;
    CHECK(ink_one_params::apply(mf, bopts_off), "apply(--draft off) returns true");
    const strata_oc_facts* pf4 = strata_one_params_facts();
    const char* dk4 = pf4 != nullptr ? strata_oc_get(pf4, "m.drafter.kind") : nullptr;
    std::printf("  apply(--draft off) -> m.drafter.kind=%s\n", dk4 ? dk4 : "(null)");
    CHECK(dk4 != nullptr && std::strcmp(dk4, "off") == 0,
          "ink_one_params::apply gives m.drafter.kind == off when enable_dspark=false");
    const std::string sk4 = seam_resolved_kind(data_dir, pc_file, mf, false);
    std::printf("  seam(--draft off)  -> m.drafter.kind=%s\n", sk4.c_str());
    CHECK(sk4 == "off", "ink_one_seam::fill_boot_facts gives m.drafter.kind == off when draft_on=false");

    strata_op_table_free(strata_op_global());
    return g_fails == 0 ? 0 : 1;
}
CPP

if ! nice -n 19 g++ -std=c++17 -Wall -Wextra -Werror -pthread \
    -I "$E/src" -I "$V_INC" -I "$C_INC" -I "$E/include" -I "$E/tests/one/stub" \
    "$W/test_kind.cpp" -o "$W/test_kind" 2>"$W/build.txt"; then
    cat "$W/build.txt"
    echo "FAIL DSPARK-KIND-FACTS: build failed"
    exit 1
fi

nice -n 19 "$W/test_kind" "$E/data/one" "$W" || exit 1
echo "PASS DSPARK-KIND-FACTS"
