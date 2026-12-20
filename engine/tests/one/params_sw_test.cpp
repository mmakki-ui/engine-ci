// params_sw_test.cpp - L1 host test: auto rows of one_params.hpp take engine switch names from DATA (facts r.sw.* / r.swv.*);
// DeepSeek sets the PC probe one-names (one-alias.txt:152, :385, :386) while Inkling2 keeps STRATA_ONE_HUGE/_DIRECT_DMA/_IO_PCORES unset (= parent).
// g++ -std=c++17 -Wall -Wextra -Werror -I <tree>/engine/src -I <tree>/engine/src/one/core. ASD-STE100.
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

static void clear_ov() {
    strata_one_ov_t* o = strata_one_ov();
    for (int i = 0; i < o->n; ++i) { std::free(o->a[i].k); std::free(o->a[i].v); }
    o->n = 0;
}
static void wr(const std::string& p, const char* t) {
    FILE* f = std::fopen(p.c_str(), "wb");
    if (f != nullptr) { std::fputs(t, f); std::fclose(f); }
}
static const char* val(const strata_op_table* t, const char* k) {
    for (int i = 0; i < t->n; ++i) if (std::strcmp(t->a[i].name, k) == 0) return t->a[i].val;
    return nullptr;
}
static void set_ink_switch_names(strata_oc_facts* f) {
    strata_oc_set(f, "r.sw.pair.verify.fixed_us", "INK_DF2_VFIX_US");
    strata_oc_set(f, "r.sw.pair.verify.node_us", "INK_DF2_VNODE_US");
    strata_oc_set(f, "r.sw.pair.draft.fixed_us", "INK_DF2_TFIX_US");
    strata_oc_set(f, "r.sw.m.expert_profile", "INK_E2_PROFILE");
    strata_oc_set(f, "r.sw.m.drafter.file", "INK_DF2_FILE");
}
static int resolve(const std::string& d, const char* eng, const char* pc, int mode, strata_op_table* out) {
    wr(d + "/prof.txt", "FORM|one-profile-1\nFAMILY|any|m.n_layers>0\n");
    wr(d + "/pc.txt", pc);
    wr(d + "/model.txt", "n_layers 4\nexpert_profile /x/profile.bin\ndrafter.file /x/drafter.st\n");
    wr(d + "/pair.txt", "verify.fixed_us 15310\nverify.node_us 2368\ndraft.fixed_us 6000\n");
    strata_oc_facts f;
    strata_oc_facts_init(&f);
    strata_oc_set(&f, "engine", eng);
    if (mode == 1) set_ink_switch_names(&f);
    if (mode == 2) ds4_one::set_switch_names(&f);
    const int rc = strata_op_resolve((d + "/prof.txt").c_str(), (d + "/pc.txt").c_str(), (d + "/model.txt").c_str(), (d + "/pair.txt").c_str(), "B", &f, out, stderr);
    strata_oc_facts_free(&f);
    return rc;
}

int main(int argc, char** argv) {
    if (argc < 2) return 64;
    const std::string d = argv[1];
    ::mkdir(d.c_str(), 0755);
    unsetenv("STRATA_ONE_HUGE");
    unsetenv("STRATA_ONE_DIRECT_DMA");
    unsetenv("STRATA_ONE_IO_PCORES");
    clear_ov();

    strata_op_table t;
    std::memset(&t, 0, sizeof t);

    // 1. No adapter switch-name facts (engine=any): neither INK_* nor DS4_* nor STRATA_ONE_HUGE/_DIRECT_DMA/_IO_PCORES is emitted (unset = parent).
    CHECK(resolve(d, "any", "probe.stage_thp 1\nprobe.direct_dma 1\nprobe.io_pcores 0\n", 0, &t) == 0);
    CHECK(val(&t, "STRATA_ONE_HUGE") == nullptr && val(&t, "STRATA_ONE_DIRECT_DMA") == nullptr && val(&t, "STRATA_ONE_IO_PCORES") == nullptr);
    CHECK(val(&t, "DS4_STAGE_THP") == nullptr && val(&t, "DS4_DIRECT_DMA") == nullptr && val(&t, "DS4_IO_PCORES") == nullptr);
    CHECK(val(&t, "INK_DF2_VFIX_US") == nullptr && val(&t, "INK_DF2_FILE") == nullptr && val(&t, "INK_E2_PROFILE") == nullptr);

    // 2. Inkling2 facts (mode 1): pair/model auto rows get INK_* names; pc.probe.* produces NO STRATA_ONE_HUGE/_DIRECT_DMA/_IO_PCORES in table or overlay!
    clear_ov();
    CHECK(resolve(d, "ink", "probe.stage_thp 1\nprobe.direct_dma 1\nprobe.io_pcores 0\n", 1, strata_op_global()) == 0);
    CHECK(val(strata_op_global(), "INK_DF2_VFIX_US") != nullptr && std::strcmp(val(strata_op_global(), "INK_DF2_VFIX_US"), "15310") == 0);
    CHECK(val(strata_op_global(), "INK_DF2_VNODE_US") != nullptr && std::strcmp(val(strata_op_global(), "INK_DF2_VNODE_US"), "2368") == 0);
    CHECK(val(strata_op_global(), "INK_DF2_TFIX_US") != nullptr && std::strcmp(val(strata_op_global(), "INK_DF2_TFIX_US"), "6000") == 0);
    CHECK(val(strata_op_global(), "INK_E2_PROFILE") != nullptr && std::strcmp(val(strata_op_global(), "INK_E2_PROFILE"), "/x/profile.bin") == 0);
    CHECK(val(strata_op_global(), "INK_DF2_FILE") != nullptr && std::strcmp(val(strata_op_global(), "INK_DF2_FILE"), "/x/drafter.st") == 0);
    CHECK(val(strata_op_global(), "STRATA_ONE_HUGE") == nullptr);
    CHECK(val(strata_op_global(), "STRATA_ONE_DIRECT_DMA") == nullptr);
    CHECK(val(strata_op_global(), "STRATA_ONE_IO_PCORES") == nullptr);
    CHECK(strata_one_ov_get("STRATA_ONE_HUGE") == nullptr);
    CHECK(strata_one_ov_get("STRATA_ONE_DIRECT_DMA") == nullptr);
    CHECK(strata_one_ov_get("STRATA_ONE_IO_PCORES") == nullptr);

    // 3. DeepSeek facts (mode 2): PC verdicts get the one names of one-alias.txt:152, :385, :386; no INK_* or DS4_* row.
    CHECK(resolve(d, "ds4", "probe.stage_thp 1\nprobe.direct_dma 1\nprobe.io_pcores 0\n", 2, &t) == 0);
    CHECK(val(&t, "STRATA_ONE_HUGE") != nullptr && std::strcmp(val(&t, "STRATA_ONE_HUGE"), "allow4k") == 0);
    CHECK(val(&t, "STRATA_ONE_DIRECT_DMA") != nullptr && std::strcmp(val(&t, "STRATA_ONE_DIRECT_DMA"), "1") == 0);
    CHECK(val(&t, "STRATA_ONE_IO_PCORES") != nullptr && std::strcmp(val(&t, "STRATA_ONE_IO_PCORES"), "0") == 0);
    CHECK(val(&t, "DS4_STAGE_THP") == nullptr && val(&t, "DS4_DIRECT_DMA") == nullptr && val(&t, "DS4_IO_PCORES") == nullptr);
    CHECK(val(&t, "INK_DF2_VFIX_US") == nullptr && val(&t, "INK_E2_PROFILE") == nullptr);

    // 4. Verdict 0 for stage_thp = no row (unset = the parent = off).
    CHECK(resolve(d, "ds4", "probe.stage_thp 0\n", 2, &t) == 0);
    CHECK(val(&t, "STRATA_ONE_HUGE") == nullptr);

    // 5. Real ds4_one::apply writes the probe one-names into the global overlay when STRATA_ONE_PROFILE and STRATA_ONE_PC are set.
    const std::string pack = d + "/pack";
    ::mkdir(pack.c_str(), 0755);
    wr(pack + "/ds4.txt", "num_hidden_layers 61\nn_routed_experts 256\nhead_dim 512\nindex_head_dim 128\n");
    wr(d + "/ds_prof.txt", "FORM|one-profile-1\nFAMILY|flat-moe|m.n_routed_experts>0\n");
    wr(d + "/ds_pc.txt", "probe.stage_thp 1\nprobe.direct_dma 1\nprobe.io_pcores 0\n");
    clear_ov();
    setenv("STRATA_ONE_PROFILE", (d + "/ds_prof.txt").c_str(), 1);
    setenv("STRATA_ONE_PC", (d + "/ds_pc.txt").c_str(), 1);
    unsetenv("STRATA_ONE_MODEL");
    unsetenv("STRATA_ONE_PAIR");
    unsetenv("STRATA_ONE_CLASS_MAX");
    CHECK(ds4_one::apply(pack, 8192, 1));
    CHECK(strata_one_ov_get("STRATA_ONE_HUGE") != nullptr && std::strcmp(strata_one_ov_get("STRATA_ONE_HUGE"), "allow4k") == 0);
    CHECK(strata_one_ov_get("STRATA_ONE_DIRECT_DMA") != nullptr && std::strcmp(strata_one_ov_get("STRATA_ONE_DIRECT_DMA"), "1") == 0);
    CHECK(strata_one_ov_get("STRATA_ONE_IO_PCORES") != nullptr && std::strcmp(strata_one_ov_get("STRATA_ONE_IO_PCORES"), "0") == 0);

    // 6. Alias map of one-alias.txt:152 gives the old text: allow4k -> 1; strict -> no old text.
    char o[16];
    CHECK(strata_one_alias_map("strict>-,shrink>-,allow4k>1", "allow4k", 1, o, sizeof o) == 1 && std::strcmp(o, "1") == 0);
    CHECK(strata_one_alias_map("strict>-,shrink>-,allow4k>1", "strict", 1, o, sizeof o) == 0);

    strata_op_table_free(&t);
    std::printf(fails ? "FAILED %d\n" : "params_sw_test OK\n", fails);
    return fails ? 1 : 0;
}
