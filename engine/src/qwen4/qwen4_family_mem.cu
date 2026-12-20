// qwen4_family_mem.cu - E4 unit Q-MEM (ruling desk/qwen4/plan/rulings/ESC-Q-MEM.md section 4.2 and 4.4). ASD-STE100. Device calls only.
// KvCard: the device state of the slots of the Qwen4 family. It is the lift of qwen4_mtp.cu:88-173 WITHOUT the pool arrays of :114-119: the KV pages are the range of the core
// (port field kv_base), so this file allocates no page. It allocates the state that is not paged: the page table of each slot, the indexer state of each slot and layer, the window
// snapshots, and the 3 scratch arrays. It calls cudaMalloc, cudaMemset, cudaMemcpy, cudaFree and no kernel.
// STATUS: NOT compiled by nvcc and NOT run (no nvcc and no card on the desk). g++ -fsyntax-only (tests/one/e4/Q-MEM.sh case E) checks the calls against the real headers and the CUDA stub.
// OWED ON THE BOX: the nvcc compile of this file and the run on the card (the E4 build job).
#define QWEN4_TRUNK_DEVICE 1
#define QWEN4_MTP_DEVICE 1
#include "qwen4/qwen4_family_mem.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

namespace qwen4 {
namespace {

// The ONE cudaMalloc of this file: a zero filled device block that the caller frees through `owned`. false: `why` names the buffer.
bool dev_zero(void** p, int64_t bytes, std::vector<void*>* owned, int64_t* total, const char* name, std::string* why) {
    *p = nullptr;
    if (bytes <= 0) return true;
    if (cudaMalloc(p, (size_t) bytes) != cudaSuccess || cudaMemset(*p, 0, (size_t) bytes) != cudaSuccess) {
        cudaGetLastError();
        if (*p != nullptr) cudaFree(*p);
        *p = nullptr;
        if (why != nullptr) *why = std::string("cudaMalloc of ") + name + " (" + std::to_string((long long) bytes) + " bytes) failed";
        return false;
    }
    owned->push_back(*p);
    *total += bytes;
    return true;
}

struct KvAsync {
    void* stream = nullptr;
    void* io_stream = nullptr;   // CFIX rank 4: the family stream of the image copies (save_slot); set once at open, not only in a graph scope
    std::vector<void*> host_owned;
    std::vector<int32_t*> pt_stage;
};
std::unordered_map<const KvCard*, KvAsync>& kv_async_map() {
    static std::unordered_map<const KvCard*, KvAsync> m;
    return m;
}

}  // namespace

void kv_card_set_stream(const KvCard* kv, void* stream) {
    if (kv != nullptr) kv_async_map()[kv].stream = stream;
}

void kv_card_set_io_stream(const KvCard* kv, void* stream) {
    if (kv != nullptr) kv_async_map()[kv].io_stream = stream;
}

bool KvCard::open(const KvCardCfg& c, std::string* why) {
    namespace K = strata::kernels;
    close();
    auto bad = [&](const std::string& s) { close(); if (why != nullptr) *why = s; return false; };
    // 1. the range of the core
    if (c.kv_base == nullptr)
        return bad("the core gave no KV range (strata_family.kv_base is NULL): the row pair.kv.range_mib is missing or the card has no virtual memory");
    // 2. the checks of qwen4_mtp.cu:96-100
    const K::QsaShapes& sh = c.shapes;
    if (c.align < 1 || c.max_slots < 1 || c.win_rows < 1 || c.max_ctx < 1 || c.snap_b < 1)
        return bad("KvCardCfg: align, max_slots, win_rows, max_ctx and snap_b must be positive");
    if (sh.page_size < 1 || sh.idx_block < 1 || sh.n_head_kv != c.d.attn_kv_heads || sh.head_dim != c.d.attn_key_len || sh.idx_dim != c.d.idx_key_len)
        return bad("QsaShapes do not match the dims (m.attn.kv_heads, m.attn.key_length, m.indexer.key_length) or have no page size / indexer block");
    if (sh.page_size != sh.idx_block) return bad("the page size of the QSA shapes is not the indexer block (one page = one indexer block)");
    if (c.align % sh.idx_block != 0) return bad("a block (align positions) is not a whole number of indexer blocks");
    // 3. the address rule
    std::string w;
    if (!kv_layout(c.d, c.fmt, (int) sh.page_size, c.align, c.table_block_b, &layout_, &w)) return bad(w);
    cfg_ = c;
    // 4. the sizes: a slot never holds more than max_ctx positions
    const int64_t max_cells = c.max_ctx;
    const KvScratch sc = kv_scratch(c.d, sh, max_cells);   // the ONE copy of the 3 scratch formulas (qwen4_family_mem.hpp)
    max_blocks_ = sc.max_blocks;
    const int64_t cap = sc.cap;
    n_pages_ = (max_cells + sh.page_size - 1) / sh.page_size;
    // 5. the 3 scratch arrays (one time) and the state of each slot
    int64_t total = 0;
    void *scores = nullptr, *ids = nullptr, *attn = nullptr;
    if (!dev_zero(&scores, sc.scores_b, &owned_, &total, "selection scores", &w) ||
        !dev_zero(&ids, sc.ids_b, &owned_, &total, "selection ids", &w) ||
        !dev_zero(&attn, sc.attn_b, &owned_, &total, "attention scratch", &w))
        return bad(w);
    const int n_layers = layout_.n_layers;
    for (int s = 0; s < c.max_slots; ++s) {
        void* pt = nullptr;
        if (!dev_zero(&pt, n_pages_ * (int64_t) sizeof(int32_t), &owned_, &total, "page table", &w)) return bad(w);
        page_table_.push_back(static_cast<int32_t*>(pt));
        void* stage = nullptr;   // L7: the pinned host stage of this page table (the async copy of sync_slot reads it)
        if (cudaHostAlloc(&stage, (size_t) (n_pages_ * (int64_t) sizeof(int32_t)), cudaHostAllocDefault) != cudaSuccess) { cudaGetLastError(); return bad("cudaHostAlloc of the page table stage failed"); }
        KvAsync& ka = kv_async_map()[this];
        ka.host_owned.push_back(stage);
        ka.pt_stage.push_back(static_cast<int32_t*>(stage));
        std::memset(stage, 0, (size_t) (n_pages_ * (int64_t) sizeof(int32_t)));
        state_.emplace_back();
        for (int l = 0; l < n_layers; ++l) {
            void *tail = nullptr, *dead = nullptr, *pooled = nullptr, *bpos = nullptr, *snap = nullptr;
            if (!dev_zero(&tail, (sh.idx_block - 1) * sh.idx_dim * (int64_t) sizeof(float), &owned_, &total, "indexer tail", &w) ||
                !dev_zero(&dead, sh.idx_dim * (int64_t) sizeof(float), &owned_, &total, "indexer dead key", &w) ||
                !dev_zero(&pooled, max_blocks_ * sh.idx_dim * (int64_t) sizeof(float), &owned_, &total, "indexer pooled keys", &w) ||
                !dev_zero(&bpos, (int64_t) sizeof(int32_t), &owned_, &total, "indexer block_pos", &w) ||
                !dev_zero(&snap, (int64_t) c.win_rows * c.snap_b, &owned_, &total, "indexer snapshots", &w))
                return bad(w);
            // 6. the base pointers of the arrays of this layer: inside the range of the core
            void* arr[4] = {nullptr, nullptr, nullptr, nullptr};
            for (int a = 0; a < layout_.parts.n; ++a) arr[a] = static_cast<uint8_t*>(c.kv_base) + kv_arr_off(layout_, l, a);
            QsaLayerState st;
            st.shapes = sh;
            qsa_state_set_pools(&st, layout_.parts, arr);
            st.page_table = static_cast<int32_t*>(pt);
            st.idx.tail = static_cast<float*>(tail); st.idx.dead = static_cast<float*>(dead); st.idx.pooled = static_cast<float*>(pooled); st.idx.block_pos = static_cast<int32_t*>(bpos);
            st.max_cells = max_cells; st.max_blocks = max_blocks_; st.cap = cap;
            st.scores = static_cast<float*>(scores); st.ids = static_cast<int32_t*>(ids); st.attn_scratch = static_cast<float*>(attn);
            st.idx_snap = static_cast<uint8_t*>(snap);
            state_.back().push_back(st);
        }
    }
    synced_.assign((size_t) c.max_slots, std::vector<int>());
    synced_ok_.assign((size_t) c.max_slots, 0);
    bytes_ = total;
    open_ = true;
    return true;
}

void KvCard::close() {
    for (void* p : owned_) cudaFree(p);
    owned_.clear();
    auto it = kv_async_map().find(this);
    if (it != kv_async_map().end()) {
        for (void* p : it->second.host_owned) cudaFreeHost(p);
        it->second.host_owned.clear();
        it->second.pt_stage.clear();
    }
    page_table_.clear();
    state_.clear();
    synced_.clear();
    synced_ok_.clear();
    layout_ = KvLayout();
    cfg_ = KvCardCfg();
    n_pages_ = 0; max_blocks_ = 0; bytes_ = 0;
    open_ = false;
}

bool KvCard::sync_slot(int slot, const std::vector<int>& blocks, std::string* why) {
    if (!open_ || slot < 0 || slot >= (int) page_table_.size()) { if (why != nullptr) *why = "sync_slot: slot " + std::to_string(slot) + " has no page table"; return false; }
    if (synced_ok_[(size_t) slot] != 0 && synced_[(size_t) slot] == blocks) return true;   // the table of the slot is the table of the core
    std::vector<int32_t> pt;
    if (!kv_page_table(layout_, blocks, n_pages_, &pt, why)) return false;
    const auto ka = kv_async_map().find(this);
    cudaError_t ce = cudaSuccess;
    if (ka == kv_async_map().end() || ka->second.stream == nullptr) {
        // The plain step (graph row off, the default): the blocking copy of the Qwen4 trace T3 (TRACE-Q4 R1).
        ce = strata_ot_wait([&] { return cudaMemcpy(page_table_[(size_t) slot], pt.data(), pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice); });
    } else {
        // L7: a captured or replayed step (kv_card_set_stream from CardDev::set_graph_scope): the copy is ASYNC from a pinned stage on the stream of the family. It holds no host wait, so a graph capture of the step can hold it.
        if ((int64_t) pt.size() > n_pages_) { synced_ok_[(size_t) slot] = 0; if (why != nullptr) *why = "sync_slot: the page table of slot " + std::to_string(slot) + " has " + std::to_string(pt.size()) + " entries, the card holds " + std::to_string((long long) n_pages_); return false; }
        std::memcpy(ka->second.pt_stage[(size_t) slot], pt.data(), pt.size() * sizeof(int32_t));
        ce = cudaMemcpyAsync(page_table_[(size_t) slot], ka->second.pt_stage[(size_t) slot], pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, static_cast<cudaStream_t>(ka->second.stream));
    }
    if (ce != cudaSuccess) {
        cudaGetLastError();
        synced_ok_[(size_t) slot] = 0;
        if (why != nullptr) *why = "sync_slot: the copy of the page table to the card failed";
        return false;
    }
    synced_[(size_t) slot] = blocks;
    synced_ok_[(size_t) slot] = 1;
    return true;
}

void KvCard::reset_slot(int slot) {
    if (!open_ || slot < 0 || slot >= (int) state_.size()) return;
    const strata::kernels::QsaShapes& sh = cfg_.shapes;
    for (const QsaLayerState& st : state_[(size_t) slot]) {
        cudaMemset(st.idx.tail, 0, (size_t) ((sh.idx_block - 1) * sh.idx_dim * (int64_t) sizeof(float)));
        cudaMemset(st.idx.dead, 0, (size_t) (sh.idx_dim * (int64_t) sizeof(float)));
        cudaMemset(st.idx.pooled, 0, (size_t) (max_blocks_ * sh.idx_dim * (int64_t) sizeof(float)));
        cudaMemset(st.idx.block_pos, 0, sizeof(int32_t));
    }
}

const std::vector<QsaLayerState>& KvCard::slot_state(int slot) const { return state_.at((size_t) slot); }

int64_t KvCard::image_blocks(int64_t pos) const {
    if (!open_ || cfg_.shapes.idx_block < 1) return 0;
    // A step before the length pos writes the pooled rows 0 .. pos / idx_block (qsa.cu:220-222: the row b + 1 gets the dead key); two rows more are the same slack as max_blocks_ (max_ctx / idx_block + 2).
    const int64_t p = pos < 0 ? 0 : pos;
    return std::min<int64_t>(max_blocks_, p / (int64_t) cfg_.shapes.idx_block + 2);
}

size_t KvCard::image_bytes(int64_t pos) const {
    if (!open_) return 0;
    const strata::kernels::QsaShapes& sh = cfg_.shapes;
    const size_t layer_b = (size_t) (sh.idx_block - 1) * (size_t) sh.idx_dim * sizeof(float) + (size_t) sh.idx_dim * sizeof(float) +
                           (size_t) image_blocks(pos) * (size_t) sh.idx_dim * sizeof(float) + sizeof(int32_t);
    return layer_b * (state_.empty() ? 0 : state_[0].size());
}

bool KvCard::save_slot(int slot, int64_t pos, uint8_t* dst, size_t cap, size_t* n, std::string* why) const {
    if (!open_ || dst == nullptr || n == nullptr || slot < 0 || slot >= (int) state_.size()) {
        if (why != nullptr) *why = "save_slot: bad slot or unopened KvCard";
        return false;
    }
    const strata::kernels::QsaShapes& sh = cfg_.shapes;
    const size_t tail_b = (size_t) (sh.idx_block - 1) * (size_t) sh.idx_dim * sizeof(float);
    const size_t dead_b = (size_t) sh.idx_dim * sizeof(float);
    const size_t pooled_b = (size_t) image_blocks(pos) * (size_t) sh.idx_dim * sizeof(float);
    const size_t bpos_b = sizeof(int32_t);
    const size_t layer_b = tail_b + dead_b + pooled_b + bpos_b;
    const auto& ls = state_[(size_t) slot];
    if (ls.size() * layer_b > cap) {
        if (why != nullptr) *why = "save_slot: the indexer image is larger than the room of the image";
        return false;
    }
    // The family stream (kv_card_set_io_stream) when it is set: the copies of the layers queue on it and one wait ends them. The destination is the image itself (no temp vector, no second copy).
    const auto ka = kv_async_map().find(this);
    cudaStream_t const st = (ka == kv_async_map().end() || ka->second.io_stream == nullptr) ? nullptr : static_cast<cudaStream_t>(ka->second.io_stream);
    size_t off = 0;
    for (const QsaLayerState& s : ls) {
        if (cudaMemcpyAsync(dst + off, s.idx.tail, tail_b, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(dst + off + tail_b, s.idx.dead, dead_b, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(dst + off + tail_b + dead_b, s.idx.pooled, pooled_b, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(dst + off + tail_b + dead_b + pooled_b, s.idx.block_pos, bpos_b, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            cudaGetLastError();
            if (why != nullptr) *why = "save_slot: copy of indexer state from card failed";
            return false;
        }
        off += layer_b;
    }
    if (strata_ot_wait([&] { return cudaStreamSynchronize(st); }) != cudaSuccess) {
        cudaGetLastError();
        if (why != nullptr) *why = "save_slot: wait failed";
        return false;
    }
    *n = off;
    return true;
}

bool KvCard::restore_slot(int slot, int64_t pos, const uint8_t* src, size_t n, std::string* why) {
    if (!open_ || src == nullptr || slot < 0 || slot >= (int) state_.size()) {
        if (why != nullptr) *why = "restore_slot: bad slot or unopened KvCard";
        return false;
    }
    const strata::kernels::QsaShapes& sh = cfg_.shapes;
    const size_t tail_b = (size_t) (sh.idx_block - 1) * (size_t) sh.idx_dim * sizeof(float);
    const size_t dead_b = (size_t) sh.idx_dim * sizeof(float);
    const size_t row_b = (size_t) sh.idx_dim * sizeof(float);
    const size_t pooled_b = (size_t) image_blocks(pos) * row_b;
    const size_t pooled_all_b = (size_t) max_blocks_ * row_b;
    const size_t bpos_b = sizeof(int32_t);
    const size_t layer_b = tail_b + dead_b + pooled_b + bpos_b;
    auto& ls = state_[(size_t) slot];
    if (n != ls.size() * layer_b) {
        if (why != nullptr) *why = "restore_slot: indexer image size mismatch";
        return false;
    }
    size_t off = 0;
    for (const QsaLayerState& st : ls) {
        if (cudaMemcpyAsync(st.idx.tail, src + off, tail_b, cudaMemcpyHostToDevice, nullptr) != cudaSuccess ||
            cudaMemcpyAsync(st.idx.dead, src + off + tail_b, dead_b, cudaMemcpyHostToDevice, nullptr) != cudaSuccess ||
            cudaMemcpyAsync(st.idx.pooled, src + off + tail_b + dead_b, pooled_b, cudaMemcpyHostToDevice, nullptr) != cudaSuccess ||
            cudaMemcpyAsync(st.idx.block_pos, src + off + tail_b + dead_b + pooled_b, bpos_b, cudaMemcpyHostToDevice, nullptr) != cudaSuccess) {
            cudaGetLastError();
            if (why != nullptr) *why = "restore_slot: copy of indexer state to card failed";
            return false;
        }
        // The rows after the image are zero, as reset_slot leaves them: the slot may hold the rows of an older, longer state.
        if (pooled_all_b > pooled_b && cudaMemset(st.idx.pooled + (size_t) image_blocks(pos) * (size_t) sh.idx_dim, 0, pooled_all_b - pooled_b) != cudaSuccess) {
            cudaGetLastError();
            if (why != nullptr) *why = "restore_slot: clear of the indexer rows after the image failed";
            return false;
        }
        if (cudaMemset(st.idx_snap, 0, (size_t) cfg_.win_rows * (size_t) cfg_.snap_b) != cudaSuccess) {
            cudaGetLastError();
            if (why != nullptr) *why = "restore_slot: clear of indexer snapshots failed";
            return false;
        }
        off += layer_b;
    }
    if (strata_ot_wait([&] { return cudaStreamSynchronize(nullptr); }) != cudaSuccess) {
        cudaGetLastError();
        if (why != nullptr) *why = "restore_slot: wait failed";
        return false;
    }
    synced_ok_[(size_t) slot] = 0;
    synced_[(size_t) slot].clear();
    return true;
}

}  // namespace qwen4
