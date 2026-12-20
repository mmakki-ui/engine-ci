// ink_mover_port_test.cpp - INK-MOVER-CORE Gap 2 (Gap a): verifies Wrap::experts() (defaulted NULL when unset, bound to core Mover when configured) + promote_to_budget. ASD-STE100.
// Host test (no CUDA, uses fake strata::core::vmm_*).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "ink_one_port.h"
#include "one/core/one_mover.hpp"

namespace strata::core {
static uint64_t g_gran = 1024;
static unsigned long long g_next = 0;
static int64_t g_os_left = -1;   // < 0 = unlimited; >= 0 = SHORT cap on vmm_chunk_new()
bool vmm_available() { return true; }
uint64_t vmm_granularity() { return g_gran; }
VmmChunk vmm_chunk_new() { if (g_os_left == 0) return 0; if (g_os_left > 0) --g_os_left; return ++g_next; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t bytes) { h_.assign((size_t)((bytes + g_gran - 1) / g_gran), 0); base_ = 0x100000; return true; }
void VmmRange::release() { h_.clear(); base_ = 0; }
int64_t VmmRange::mapped_count() const { int64_t n = 0; for (auto h : h_) n += (h != 0); return n; }
VmmChunk VmmRange::unmap(int64_t i) { if (!mapped(i)) return 0; VmmChunk h = h_[(size_t)i]; h_[(size_t)i] = 0; return h; }
bool VmmRange::map_one(int64_t i, VmmChunk h) { h_[(size_t)i] = h; return true; }
bool VmmRange::set_access(int64_t, int64_t) { return true; }
bool VmmRange::commit_run(int64_t, int64_t) { return true; }
}  // namespace strata::core

void strata::artifact::StrataFileReader::close() {}

namespace {
struct StubBe final : ink2::InkBackend {
    const char* backend_name() const noexcept override { return "stub"; }
    std::string device_info() const override { return "stub"; }
    ink2::BackendStats stats() const override { return {}; }
    bool init(const ink2::InkModelFile&, const ink2::BackendOpts&, std::string&) override { return true; }
    bool alloc_slot(int, int, ink2::KvDtype, std::string&) override { return true; }
    void free_slot(int) override {}
    void reset_slot(int) override {}
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}
    bool forward_batch(const ink2::StepBatch&, float*, ink2::TapCapture*, std::string&) override { return true; }
    bool selfcheck(std::string&) override { return true; }
};

int fails = 0;
#define CHECK(c, msg) do { if (!(c)) { ++fails; std::printf("FAIL line %d: %s\n", __LINE__, msg); } else { std::printf("ok   %s\n", msg); } } while (0)
}  // namespace

int main() {
    StubBe be;
    ink2::InkModelFile mf{};
    mf.m.c.n_phys = 2;
    mf.m.c.n_experts = 4;
    mf.m.c.top_k = 2;
    mf.m.c.vocab_unpadded = 64;

    // 1. Default Cfg keeps experts == nullptr
    {
        ink_one_port::Cfg c;
        c.be = &be;
        c.model = &mf;
        ink_one_port::Wrap w(c);
        CHECK(w.family()->experts == nullptr, "default Cfg leaves fam->experts NULL");
    }

    // 2. Populated Cfg::experts binds cleanly into core Mover + VmmPool + promote_to_budget
    const int n_exp = 8;
    const uint64_t body_b = 512;
    std::vector<strata_fam_expert_row> rows((size_t)n_exp);
    for (int k = 0; k < n_exp; ++k) {
        rows[(size_t)k] = strata_fam_expert_row{k, (uint64_t)k * body_b, body_b, 0, 0};
    }
    std::vector<uint8_t> tier((size_t)n_exp, 0);
    std::vector<uint64_t> desc_off((size_t)n_exp, 0);
    int syncs = 0, reloads = 0, pubs = 0, rpubs = 0;

    ink_one_port::Cfg c;
    c.be = &be;
    c.model = &mf;
    c.experts.rows = rows.data();
    c.experts.n_rows = n_exp;
    c.experts.sync = [&]() { ++syncs; };
    c.experts.h2d_reload = [&](int key, uint64_t off, uint32_t bytes) {
        ++reloads;
        desc_off[(size_t)key] = off;
        return bytes == body_b;
    };
    c.experts.publish = [&](const int* ev, int nev, const int* mk, const uint64_t* mo, int nm) {
        ++pubs;
        for (int i = 0; i < nev; ++i) tier[(size_t)ev[i]] = 1;
        for (int i = 0; i < nm; ++i) desc_off[(size_t)mk[i]] = mo[i];
    };
    c.experts.restore_publish = [&](const int* k, const uint64_t* o, int n) {
        ++rpubs;
        for (int i = 0; i < n; ++i) {
            tier[(size_t)k[i]] = 0;
            desc_off[(size_t)k[i]] = o[i];
        }
    };

    ink_one_port::Wrap w(c);
    CHECK(w.family()->experts != nullptr, "populated Cfg::experts sets fam->experts");

    strata::one::mover::Mover mv;
    char why[128] = "";
    CHECK(mv.bind(w.family(), why, sizeof(why)) == 0, "Mover::bind accepts Wrap::family() with experts()");

    strata::one::VmmPool pool;
    strata::one::mover::Dims dims{2, 4, 2};
    const uint64_t total_b = (uint64_t)n_exp * body_b;   // 4096 bytes = 4 chunks
    CHECK(strata::one::mover::init_pool(pool, mv, dims, total_b, total_b, 1024), "init_pool maps 4 chunks");
    int bad_key = -1;
    CHECK(strata::one::mover::first_fill(pool, mv, &bad_key) == n_exp && bad_key == -1, "first_fill loads all 8 experts");

    const int64_t reclaimed = strata::one::mover::reclaim_n(pool, mv, 2, false);
    CHECK(reclaimed == 2 && pool.donated_chunk_count() == 2, "reclaim_n unmaps 2 tail chunks and donates them");
    CHECK(tier[6] == 1 && tier[7] == 1 && tier[0] == 0, "publish marks tail experts evicted (tier 1)");

    // free_b = 1600, reserve_b = 512 -> avail = 1088 -> fits 1 chunk (1024 B)
    const int64_t promo1 = strata::one::mover::promote_to_budget(pool, mv, 1600, 512, 0);
    CHECK(promo1 == 1 && pool.donated_chunk_count() == 1, "promote_to_budget regrows 1 chunk within free-reserve budget");
    CHECK(tier[5] == 0 && tier[7] == 1, "highest evicted chunk restored before tailmost");

    // free_b = 4096, reserve_b = 512 -> avail = 3584 -> fits remaining 1 donated chunk
    const int64_t promo2 = strata::one::mover::promote_to_budget(pool, mv, 4096, 512, 0);
    CHECK(promo2 == 1 && pool.donated_chunk_count() == 0 && tier[7] == 0, "promote_to_budget restores remaining chunk");

    // 3. Gap 3 (c): InkE2 unified VMM chunk pool (release_to_os = true, allow_os_alloc = true, hot min_keep prefix)
    {
        const uint64_t e2_hot_b = 2048;   // 2 chunks pinned hot prefix
        const int e2_n = 12;              // 4 hot (2048 B) + 8 tail (4096 B) = 6 chunks
        std::vector<strata_fam_expert_row> erows((size_t)e2_n);
        for (int k = 0; k < e2_n; ++k) {
            erows[(size_t)k] = strata_fam_expert_row{k, (uint64_t)k * body_b, body_b, 0, 0};
        }
        std::vector<uint8_t> etier((size_t)e2_n, 0);
        std::vector<uint64_t> edesc((size_t)e2_n, 0);
        bool fail_reload_tail = false;
        ink_one_port::Cfg ec;
        ec.be = &be;
        ec.model = &mf;
        ec.experts.rows = erows.data();
        ec.experts.n_rows = e2_n;
        ec.experts.sync = [&]() {};
        ec.experts.h2d_reload = [&](int key, uint64_t off, uint32_t bytes) {
            if (fail_reload_tail && key >= 10) return false;
            edesc[(size_t)key] = off;
            return bytes == body_b;
        };
        ec.experts.publish = [&](const int* ev, int nev, const int* mk, const uint64_t* mo, int nm) {
            for (int i = 0; i < nev; ++i) etier[(size_t)ev[i]] = 1;
            for (int i = 0; i < nm; ++i) edesc[(size_t)mk[i]] = mo[i];
        };
        ec.experts.restore_publish = [&](const int* k, const uint64_t* o, int n) {
            for (int i = 0; i < n; ++i) {
                etier[(size_t)k[i]] = 0;
                edesc[(size_t)k[i]] = o[i];
            }
        };
        ink_one_port::Wrap ew(ec);
        strata::one::mover::Mover emv;
        CHECK(emv.bind(ew.family(), why, sizeof(why)) == 0, "E2 VMM pack binds to core Mover");

        strata::one::VmmPool epool;
        const uint64_t etot = (uint64_t)e2_n * body_b;
        CHECK(strata::one::mover::init_pool(epool, emv, dims, etot, etot, e2_hot_b), "E2 VMM pool maps 6 chunks with 2-chunk hot floor");
        int ebad = -1;
        CHECK(strata::one::mover::first_fill(epool, emv, &ebad) == e2_n && ebad == -1, "E2 VMM first_fill loads all 12 experts");

        // Reclaim 5 chunks -> clamped by 2-chunk hot floor -> evicts 4 chunks (release_to_os = true, 0 donated chunks held)
        const int64_t ev_ch = strata::one::mover::reclaim_n(epool, emv, 5, true);
        CHECK(ev_ch == 4 && epool.mapped_chunks() == 2 && epool.donated_chunk_count() == 0,
              "E2 VMM reclaim_n releases tail chunks to OS and stops at hot prefix floor");
        CHECK(etier[0] == 0 && etier[3] == 0 && etier[4] == 1 && etier[11] == 1,
              "E2 hot prefix stays tier 0 while cold tail becomes tier 1");

        // Promote back within free-reserve budget using allow_os_alloc = true (no slab cudaMalloc/cudaFree)
        const int64_t p_os = strata::one::mover::promote_to_budget(epool, emv, 3200, 1000, 0, true);
        CHECK(p_os == 2 && epool.mapped_chunks() == 4, "E2 promote_to_budget(allow_os_alloc=true) maps 2 OS chunks");
        CHECK(etier[4] == 0 && etier[7] == 0 && etier[8] == 1, "E2 hottest evicted tail chunks restored to card");

        // 4. SHORT case (INK-POOL-r0.md:104): OS gives fewer chunks than requested (partial regrow), then h2d_reload fails.
        strata::core::g_os_left = 1;
        const int64_t p_short_os = strata::one::mover::promote_to_budget(epool, emv, 4096, 0, 0, true);
        CHECK(p_short_os == 1 && epool.mapped_chunks() == 5,
              "SHORT OS shortage stops after partial 1-chunk regrow without rollback corruption");
        CHECK(etier[8] == 0 && etier[9] == 0 && etier[10] == 1,
              "SHORT partial regrow publishes restored chunk cleanly while unmapped chunk stays evicted");

        strata::core::g_os_left = -1;
        fail_reload_tail = true;
        const int64_t p_short_dma = strata::one::mover::promote_to_budget(epool, emv, 4096, 0, 0, true);
        CHECK(p_short_dma == 1 && epool.mapped_chunks() == 6 && epool.resident_count() == 10 &&
              etier[10] == 1 && etier[11] == 1,
              "SHORT failed h2d_reload maps chunk cleanly but leaves uncopied experts non-resident (tier 1)");
    }

    std::printf(fails == 0 ? "PASS ink_mover_port_test: 0 fault(s)\n" : "FAIL ink_mover_port_test: %d fault(s)\n", fails);
    return fails == 0 ? 0 : 1;
}
