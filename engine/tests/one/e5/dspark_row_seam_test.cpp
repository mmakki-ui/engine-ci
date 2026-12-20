// DSPARK-PARK, call site 1: ds4_one_seam.hpp bind_keep sends the row pair.park.oversize_keep to the core.
// The test builds the real Seam over a fake strata::ds4::Model, sets the kept facts (the row), calls the family serve_bind with a real Keep and Draft,
// and reads the cap of keep.park. A bind_keep that does not call pcfg.set_oversize_keep_row(over_keep) leaves the store default 64: this test then fails.
// ASD-STE100. Host test, g++ only, no CUDA.
#define DS4_ONE_SEAM_SYMBOLS 1
#include "ds4_one_seam.hpp"
#include "strata/core/vmm.hpp"
#include "core/one_place.hpp"
#include "core/one_serve_step.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

static const int kV = 32;
struct FConv { std::vector<int> toks; long long ck = -1; std::vector<int> ckt; };
struct FakeDs {
    int seqs = 2, bound = 0, n_logits = 0, fed_n = 0;
    std::vector<FConv> c = std::vector<FConv>(4);
};
static std::map<const strata::ds4::Model*, FakeDs>& gf() { static std::map<const strata::ds4::Model*, FakeDs> m; return m; }
static FakeDs& F(const strata::ds4::Model* m) { return gf()[m]; }
struct strata::ds4::Model::Impl {};
namespace strata::ds4 {
Model::Model() : p_(new Impl) { gf()[this] = FakeDs(); }
Model::~Model() = default;
bool Model::load(const Options& o, std::string&) { F(this).seqs = o.seqs; return true; }
void Model::unload() {}
int64_t Model::max_context() const { return 256; }
int Model::vocab() const { return kV; }
int Model::seq_count() const { return F(this).seqs; }
void Model::seq_bind(int s) { if (F(this).seqs > 1 && s >= 0 && s < F(this).seqs) F(this).bound = s; }
int64_t Model::seq_pos(int s) const { return (int64_t)F(this).c[(size_t)(F(this).seqs > 1 ? s : F(this).bound)].toks.size(); }
void Model::reset() { F(this).c[(size_t)F(this).bound] = FConv(); }
void Model::checkpoint(int) {}
void Model::mark(bool) {}
void Model::pin() {}
int64_t Model::restorable(int64_t) const { return -1; }
bool Model::restore(int64_t) { return false; }
size_t Model::check_bytes() const { return 1234; }
std::vector<KvSource> Model::kv_sources() const { return {KvSource{2, 8, 0}}; }
bool Model::step(int, bool, std::string&) { return true; }
bool Model::feed(const int*, int, int, std::string&, int) { return true; }
int Model::fed() const { return 0; }
bool Model::cancelled() const { return false; }
bool Model::logits(std::vector<float>&) { return true; }
bool Model::step_multi(const int*, const int*, int, std::string&) { return false; }
bool Model::step_multi_spec(const int*, const int* const*, const int*, int, std::string&) { return false; }
void Model::set_penalties(int, float, float, float) {}
int Model::sample_multi(int, float, float, int, float, uint64_t, uint64_t) { return 0; }
bool Model::verify_multi(int, const std::vector<int>&, float, float, int, float, uint64_t, uint64_t, int&, int&, std::string&) { return false; }
int Model::verify_max() const { return 16; }
int Model::draft_block() const { return 0; }
bool Model::draft(int, std::vector<int>&, std::vector<float>&, std::string&, float, float, int, float, uint64_t, uint64_t) { return false; }
bool Model::can_draft_multi(const int*, int) const { return false; }
bool Model::draft_multi(const int*, const int*, int, std::vector<std::vector<int>>&, std::vector<std::vector<float>>&, std::string&) { return false; }
void Model::begin_request() {}
void Model::settle_idle(const std::atomic<bool>&) {}
std::vector<std::string> Model::info_lines() const { return {}; }
void Model::save_profile() const {}
int Model::marks_cap() const { return 4; }
bool Model::marks_inside(int, const std::vector<int64_t>&) const { return false; }
bool Model::feed_marks(const int*, int, int, int, const std::vector<std::pair<int64_t, bool>>&, std::string&) { return false; }
bool Model::router_nonfinite() { return false; }
}  // namespace strata::ds4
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

int strata_one_main(int, char**) { return 0; }   // the seam declares it; this test never starts the one main

namespace sv = strata::one::serve;
static int g_fail = 0;
#define CK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL dspark_row_seam_test:%d: %s\n", __LINE__, (msg)); ++g_fail; } else { std::fprintf(stdout, "ok   %s\n", (msg)); } } while (0)

// One bind of the seam: the kept facts hold row_text (NULL = no row), the park port can park. Returns the cap of keep.park, or 0 when the bind failed.
static size_t bind_cap(const char* row_text) {
    strata_oc_facts f;
    strata_oc_facts_init(&f);
    strata_oc_set(&f, "pair.park.cap_mib", "0");
    if (row_text != nullptr) strata_oc_set(&f, "pair.park.oversize_keep", row_text);
    strata_op_facts_snap_set(&f);
    strata_oc_facts_free(&f);
    strata::ds4::Model m;
    strata::ds4::Options o;
    o.seqs = 2;
    o.max_context = 256;
    std::string e;
    m.load(o, e);
    ds4_one_seam::Start st;
    st.model = &m;
    st.pack = "x.gguf";
    st.max_slots = 2;
    st.max_ctx = 256;
    st.park_port.can_park = []() { return true; };   // bind_keep returns at once when the family cannot park
    ds4_one_seam::Seam seam(st);
    strata_family* fam = seam.family();
    sv::Slots slots(2, 20261121);
    sv::Keep keep(slots, fam, nullptr, nullptr);
    sv::StepConfig sc;
    sv::Step step(fam, stdout, stderr, sc);
    sv::Draft draft(step, fam, stdout, stderr);
    char why[256] = {};
    if (fam->serve_bind == nullptr || fam->serve_bind(fam, &keep, &draft, why, sizeof why) != 0) return 0;
    return keep.park.oversize_keep_cap();
}

int main() {
    CK(bind_cap("7") == 7, "seam call site: the row pair.park.oversize_keep 7 reaches the park store (cap 7)");
    CK(bind_cap("200") == 200, "seam call site: the row value 200 reaches the park store (cap 200)");
    CK(bind_cap(nullptr) == 64, "seam call site: no row keeps the store default 64");
    if (g_fail) { std::fprintf(stderr, "dspark_row_seam_test: %d failed\n", g_fail); return 1; }
    return 0;
}
