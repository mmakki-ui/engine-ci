// ds4_pc_floor_test.cpp - DS-SMOKE-DIAG host test (14 Dec 2026). ASD-STE100. Run by ds4_pc_floor.sh. Args: <engine/data/one> <work dir that holds pc.txt>.
// The real start path of DeepSeek (ds4_one::apply -> strata_op_resolve) with the shipped profile and pair file, a PC file from the PC data of record,
// STRATA_ONE_STRICT=1 and STRATA_ONE_LANE=auto (the smoke set of record). It must not stop.
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "one_core.hpp"
#include "one_alias.hpp"
#include "one_params.hpp"
#include "dsv41/ds4_one.hpp"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main(int argc, char** argv) {
    if (argc < 3) return 64;
    const std::string data = argv[1], work = argv[2], pack = work + "/pack";
    ::mkdir(pack.c_str(), 0755);
    // Rows of the box pack /data/models/strata/packs/deepseek-v4.1-flash-ista-das-coder/ds4.txt (sha16 2c56abde5d141bc6).
    FILE* f = std::fopen((pack + "/ds4.txt").c_str(), "wb");
    if (f == nullptr) return 64;
    std::fputs("num_hidden_layers 40\nhead_dim 512\nn_routed_experts 192\nnum_experts_per_tok 6\nhc_mult 4\nindex_head_dim 128\nformat gguf\n", f);
    std::fclose(f);
    setenv("STRATA_ONE_PROFILE", (data + "/one-profile.txt").c_str(), 1);
    setenv("STRATA_ONE_PAIR", (data + "/pair-msi-stealth16-a1vig-ds.txt").c_str(), 1);
    setenv("STRATA_ONE_PC", (work + "/pc.txt").c_str(), 1);
    setenv("STRATA_ONE_STRICT", "1", 1);
    setenv("STRATA_ONE_LANE", "auto", 1);
    unsetenv("STRATA_ONE_MODEL");
    unsetenv("STRATA_ONE_CLASS_MAX");
    unsetenv("STRATA_ONE_STORE_GB");
    unsetenv("DS4_STORE_GB");

    CHECK(ds4_one::apply(pack, 131072, 1));
    // The auto store size = floor(pc.mem.avail_gb 57.71 - owner.min_avail_ram_gb 6.0) = 51.
    const char* v = strata_one_ov_get("STRATA_ONE_STORE_GB");
    CHECK(v != nullptr && std::strcmp(v, "51") == 0);

    std::printf(fails ? "FAILED %d\n" : "ds4_pc_floor_test OK\n", fails);
    return fails ? 1 : 0;
}
