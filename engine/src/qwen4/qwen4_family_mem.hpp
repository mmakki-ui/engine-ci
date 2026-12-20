// qwen4_family_mem.hpp - E4 unit Q-MEM (plan step E4; ruling desk/qwen4/plan/rulings/ESC-Q-MEM.md sections 1, 4). ASD-STE100. Host header, C++17, no card type.
// The 3 parts of the memory of the Qwen4 family. Unit Q-STEP writes the ONE class that fills FamilyOps (CardOps); it holds these 3 parts as members and calls them. This header is the join.
//   KvLayout    the address rule: where each page of each layer and array lies inside one block of the KV range of the core (port field kv_base, block id b = kv_base + b * block bytes).
//   KvCard      the device state of the slots (declared here, defined in qwen4_family_mem.cu): the page table of each slot, the indexer state and the scratch. The KV pages are the range of the core.
//   HeadState   the state of the MTP head of each slot: the tap window, the head KV length, the rows of the last step. It calls the existing MtpEngine (qwen4_mtp.cuh).
// Not built (ruling section 4): the copy of a block and the 3 image calls of the kept start. The kept-start share of Qwen4 is OFF. No second pool, block table, mover or store: the core owns them.
// This file does not include qwen4_family.hpp (the family includes this file).
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "qwen4_kv_fmt.hpp"
#include "qwen4_trunk.cuh"
#include "qwen4_trunk_ops.hpp"
#include "qwen4_mtp.cuh"

namespace qwen4 {

// ======================================================================= 4.1 the address rule =====================================================================
struct KvLayout {
    KvParts parts;             // kv_fmt_parts(d, fmt)
    int     n_layers = 0;      // n_qsa_layers(d) + d.drafter_layers
    int     page_size = 0;     // cells of one page
    int     block_pages = 0;   // align / page_size
    int64_t cell_b = 0;        // parts.per_cell[0]; each array has this value
    int64_t page_b = 0;        // page_size * cell_b
    int64_t block_b = 0;       // align * n_layers * parts.n * cell_b
    int64_t pages_block = 0;   // n_layers * parts.n * block_pages = block_b / page_b
};

// true: each array of the format has the same cell bytes (the QSA kernels have one page rule for all arrays of a layer: K/qsa.cu:132-134).
// false: `why` names the cause. A format that kv_fmt_parts refuses gives its text.
inline bool kv_range_serves(const TrunkDims& d, int fmt, std::string* why) {
    KvParts p;
    std::string w;
    if (!kv_fmt_parts(d, fmt, &p, &w)) { if (why != nullptr) *why = w; return false; }
    for (int a = 1; a < p.n; ++a) {
        if (p.per_cell[a] != p.per_cell[0]) {
            if (why != nullptr)
                *why = "the KV format " + std::to_string(fmt) + " is not served on the KV range of the core: its arrays have different cell bytes and the QSA kernels have no page pitch (unit KV-PITCH)";
            return false;
        }
    }
    return true;
}

// Refuses: kv_range_serves false; page_size < 1; align % page_size != 0; table_block_b != block_b.
inline bool kv_layout(const TrunkDims& d, int fmt, int page_size, int align, int64_t table_block_b, KvLayout* out, std::string* why) {
    auto bad = [&](const std::string& s) { if (why != nullptr) *why = s; return false; };
    *out = KvLayout();
    std::string w;
    if (!kv_range_serves(d, fmt, &w)) return bad(w);
    if (page_size < 1) return bad("the KV page size " + std::to_string(page_size) + " is below 1");
    if (align < 1 || align % page_size != 0) return bad("the block of " + std::to_string(align) + " positions is not a whole number of pages of " + std::to_string(page_size) + " cells");
    KvLayout L;
    if (!kv_fmt_parts(d, fmt, &L.parts, &w)) return bad(w);
    L.n_layers = (int) (n_qsa_layers(d) + d.drafter_layers);
    if (L.n_layers < 1) return bad("the layer table holds no paged layer");
    L.page_size = page_size;
    L.block_pages = align / page_size;
    L.cell_b = L.parts.per_cell[0];
    L.page_b = (int64_t) page_size * L.cell_b;
    L.block_b = (int64_t) align * L.n_layers * L.parts.n * L.cell_b;
    L.pages_block = (int64_t) L.n_layers * L.parts.n * L.block_pages;
    if (table_block_b != L.block_b)
        return bad("the block of the core table has " + std::to_string((long long) table_block_b) + " bytes, the layout has " + std::to_string((long long) L.block_b) +
                   ": kv_pos_bytes and the layout differ");
    *out = L;
    return true;
}

// The bytes from kv_base to the base pointer of array `arr` of paged layer `layer` (the pointer that qsa_state_set_pools gets).
inline int64_t kv_arr_off(const KvLayout& L, int layer, int arr) { return ((int64_t) layer * L.parts.n + arr) * L.block_pages * L.page_b; }
// The page table value of page `page` (0 .. block_pages - 1) of the block id `block`.
inline int64_t kv_page_id(const KvLayout& L, int block, int page) { return (int64_t) block * L.pages_block + page; }

// pt gets n_pages entries (the caller sizes it: ceil(max_ctx / page_size)). Entry k * block_pages + p = kv_page_id(L, blocks[k], p) for each block of the slot.
// The other entries are 0 and are never read (the capacity checks of HeadState and of Q-STEP). The last block of a slot may hold more pages than the table: those pages are not written.
// Refuses: a block id below 0; a block that starts after the last entry; a value above INT32_MAX.
inline bool kv_page_table(const KvLayout& L, const std::vector<int>& blocks, int64_t n_pages, std::vector<int32_t>* pt, std::string* why) {
    auto bad = [&](const std::string& s) { if (why != nullptr) *why = s; return false; };
    pt->clear();
    if (L.block_pages < 1 || n_pages < 1) return bad("kv_page_table: the layout or the page count is empty");
    pt->assign((size_t) n_pages, 0);
    for (size_t k = 0; k < blocks.size(); ++k) {
        if (blocks[k] < 0) return bad("kv_page_table: block id " + std::to_string(blocks[k]) + " is negative");
        if ((int64_t) k * L.block_pages >= n_pages)
            return bad("kv_page_table: the slot owns " + std::to_string(blocks.size()) + " blocks, the table holds " + std::to_string((long long) n_pages) + " pages");
        for (int p = 0; p < L.block_pages; ++p) {
            const int64_t at = (int64_t) k * L.block_pages + p;
            if (at >= n_pages) break;
            const int64_t id = kv_page_id(L, blocks[k], p);
            if (id > (int64_t) std::numeric_limits<int32_t>::max())
                return bad("kv_page_table: the page id " + std::to_string((long long) id) + " of block " + std::to_string(blocks[k]) + " is above INT32_MAX");
            (*pt)[(size_t) at] = (int32_t) id;
        }
    }
    return true;
}

// ======================================================================= 4.2 the device state of the slots ========================================================
struct KvCardCfg {
    TrunkDims d; strata::kernels::QsaShapes shapes;   // shapes.page_size = shapes.idx_block (ruling fact 11)
    int fmt = 0, align = 0, max_slots = 0, win_rows = 0;
    int64_t max_ctx = 0, table_block_b = 0, snap_b = 0;   // snap_b = qsa_idx_snap_bytes(shapes) (the caller is a device file)
    void* kv_base = nullptr;
};

// The 3 scratch arrays that all slots of KvCard share (the ONE copy of these formulas; KvCard::open allocates them and strata_one_dev_read leaves the room for them):
//   scores = n_tok * max_blocks floats, ids = n_tok * cap int32, attn = n_tok * qsa_decode_attn_scratch_floats(cap) floats,
//   with n_tok = d.m_forest_cap, max_blocks = max_ctx / idx_block + 2 and cap = qsa_selection_width(max_ctx).
struct KvScratch {
    int64_t max_blocks = 0, cap = 0, scores_b = 0, ids_b = 0, attn_b = 0;
    int64_t total() const { return scores_b + ids_b + attn_b; }
};
inline KvScratch kv_scratch(const TrunkDims& d, const strata::kernels::QsaShapes& s, int64_t max_ctx) {
    KvScratch r;
    r.max_blocks = max_ctx / s.idx_block + 2;
    r.cap = strata::kernels::qsa_selection_width(max_ctx, s);
    const int64_t n_tok = d.batch_cap();
    r.scores_b = n_tok * r.max_blocks * (int64_t) sizeof(float);
    r.ids_b = n_tok * r.cap * (int64_t) sizeof(int32_t);
    r.attn_b = n_tok * (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(r.cap, s) * (int64_t) sizeof(float);
    return r;
}

// The bytes of the state of one slot that KvCard allocates: for each paged layer tail, dead, pooled, block_pos and the window snapshots; and the page table.
// = L * ((idx_block - 1) * I * 4 + I * 4 + (max_ctx / idx_block + 2) * I * 4 + 4 + win_rows * snap_b) + ceil(max_ctx / idx_block) * 4,
//   with L = n_qsa_layers(d) + d.drafter_layers and I = d.idx_key_len. The page size is idx_block (ruling fact 11).
inline int64_t kv_slot_state_bytes(const TrunkDims& d, int idx_block, int64_t max_ctx, int win_rows, int64_t snap_b) {
    if (idx_block < 1 || max_ctx < 1 || win_rows < 1 || snap_b < 1) return 0;
    const int64_t F = (int64_t) sizeof(float), I = d.idx_key_len, L = n_qsa_layers(d) + d.drafter_layers;
    const int64_t layer_b = ((int64_t) (idx_block - 1) * I * F) + I * F + (max_ctx / idx_block + 2) * I * F + (int64_t) sizeof(int32_t) + (int64_t) win_rows * snap_b;
    return L * layer_b + ((max_ctx + idx_block - 1) / idx_block) * (int64_t) sizeof(int32_t);
}
// The MTP head of one slot (the tap window, the chain stream, the previous stream; qwen4_mtp.cu:66): Q-STEP calls it in FamilyOps::head_state_bytes.
inline int64_t head_slot_state_bytes(const TrunkDims& d, int win_cap) { return ((int64_t) win_cap + 2) * d.hc_dim() * (int64_t) sizeof(float); }

// Defined in qwen4_family_mem.cu: it holds the card calls. The pointers are device addresses; this header holds no card type.
class KvCard {
public:
    KvCard() = default;
    KvCard(const KvCard&) = delete;
    KvCard& operator=(const KvCard&) = delete;
    ~KvCard() { close(); }
    bool open(const KvCardCfg& c, std::string* why);
    void close();
    bool sync_slot(int slot, const std::vector<int>& blocks, std::string* why);   // kv_page_table and one copy to the card; no work when the block list of the slot did not change
    void reset_slot(int slot);                                                    // tail, dead, pooled and block_pos of each layer of the slot are zero again
    const std::vector<QsaLayerState>& slot_state(int slot) const;                 // n_layers entries: the trunk QSA layers in layer order, then the MTP block
    // CFIX rank 4: the image of the indexer state holds, for each layer, tail, dead, the first image_blocks(pos) pooled rows and block_pos. The rows after them are not written by a step before the length pos.
    // image_bytes(pos) = the bytes of that image (0 when the object is not open). save_slot writes them straight into dst (cap bytes) and sets *n; restore_slot needs n = image_bytes(pos) and clears the pooled rows after them.
    int64_t image_blocks(int64_t pos) const;
    size_t image_bytes(int64_t pos) const;
    bool save_slot(int slot, int64_t pos, uint8_t* dst, size_t cap, size_t* n, std::string* why) const;
    bool restore_slot(int slot, int64_t pos, const uint8_t* src, size_t n, std::string* why);
    const KvLayout& layout() const { return layout_; }
    int64_t bytes() const { return bytes_; }                                      // all device bytes of this object
private:
    friend struct KvCardTestAccess;   // the host test tests/one/e4/Q4-SAVE.sh sets the state of a slot without a card
    KvCardCfg cfg_;
    KvLayout layout_;
    int64_t n_pages_ = 0, max_blocks_ = 0;
    int64_t bytes_ = 0;
    bool open_ = false;
    std::vector<void*> owned_;                               // every allocation of this object
    std::vector<int32_t*> page_table_;                       // one table for each slot
    std::vector<std::vector<QsaLayerState>> state_;          // [slot][layer]
    std::vector<std::vector<int>> synced_;                   // the block list that the table of each slot holds
    std::vector<char> synced_ok_;
};

// ======================================================================= 4.3 the head state =======================================================================
// The state of the MTP head of each slot. The chain fields (anchor_pos, anchor_tok, depth) are in the core chain and are not kept here. It reads no block table and makes no room call:
// the trunk step wrote the same positions before and the core Step made their room (ruling fact 7). The kept-start share is OFF, so no block is shared.
class HeadState {
public:
    HeadState(MtpEngine& eng, int max_slots, int win_cap, int64_t hc_dim) : eng_(eng), win_cap_(win_cap), hc_dim_(hc_dim), sl_((size_t) std::max(0, max_slots)) {}

    // The window is empty, the previous stream is not valid, the head KV length is 0 and no rows are noted.
    void reset(int slot) { if (in_range(slot)) sl_[(size_t) slot] = Slot(); }
    // The tokens of the rows of the last step of the slot (positions p0 .. p0 + n - 1). It replaces the note before.
    void note_rows(int slot, int64_t p0, const int32_t* tok, int n) {
        if (!in_range(slot)) return;
        Slot& s = sl_[(size_t) slot];
        s.note_p0 = p0;
        s.note_tok.clear();
        if (tok != nullptr && n > 0) s.note_tok.assign(tok, tok + n);
    }
    int64_t note_p0(int slot) const { return in_range(slot) ? sl_[(size_t) slot].note_p0 : 0; }
    // The slot keeps the positions 0 .. new_len - 1: the head KV length and the window are cut to it.
    void rewind(int slot, int64_t new_len) {
        if (!in_range(slot)) return;
        Slot& s = sl_[(size_t) slot];
        s.len = std::min(s.len, new_len);
        if (new_len < s.tap_p0) { s.tap_p0 = new_len; s.tap_n = 0; s.win_tok.clear(); s.prev_valid = false; return; }
        if (s.tap_p0 + s.tap_n > new_len) {
            s.tap_n = (int) std::max<int64_t>(0, new_len - s.tap_p0);
            s.win_tok.resize((size_t) s.tap_n);
        }
    }
    // The tap rows of the rows p0 .. p0 + n - 1 (the trunk stream after the last layer; device pointer, hc_dim values each). The rows must be the rows of the last step (the note).
    bool observe(int slot, const float* taps, int64_t p0, int n, int64_t capacity, std::string* why) {
        Slot* s = at(slot, why);
        if (s == nullptr) return false;
        if (n < 1) return fail(why, "chain_observe: no rows");
        if (p0 < s->note_p0 || p0 + n > s->note_p0 + (int64_t) s->note_tok.size())
            return fail(why, "chain_observe: the rows are not the rows of the last step of the slot");
        for (int off = 0; off < n; off += win_cap_) {
            const int m = std::min(win_cap_, n - off);
            const int64_t q0 = p0 + off;
            const bool contig = (s->tap_p0 + s->tap_n == q0);
            if (contig && s->tap_n > 0) {
                if (!eng_.keep_prev_tap(slot, s->tap_n - 1, why)) return false;
                s->prev_valid = true;
            } else if (!contig) {
                s->prev_valid = false;
                s->len = std::min(s->len, q0);
            }
            if (!eng_.store_taps(slot, taps + (int64_t) off * hc_dim_, m, why)) return false;
            s->tap_p0 = q0;
            s->tap_n = m;
            const size_t i0 = (size_t) (q0 - s->note_p0);
            s->win_tok.assign(s->note_tok.begin() + (std::ptrdiff_t) i0, s->note_tok.begin() + (std::ptrdiff_t) i0 + m);
            if (off + m < n && !catch_up(slot, q0 + m, capacity, why)) return false;   // the head KV of a part must exist before the window goes
        }
        return true;
    }
    // The head KV rows len .. end - 1, from the window. capacity = SessionMem::capacity(slot).
    bool catch_up(int slot, int64_t end, int64_t capacity, std::string* why) {
        Slot* s = at(slot, why);
        if (s == nullptr) return false;
        if (s->len >= end || s->tap_n == 0) return true;
        if (end > capacity)
            return fail(why, "the head KV has no block for position " + std::to_string((long long) (end - 1)) + " (the slot holds " + std::to_string((long long) capacity) + " positions)");
        MtpSeg sg;
        sg.slot = slot;
        sg.need_tok = false;
        for (int64_t q = s->len; q < end; ++q) {
            if (q < s->tap_p0 || q - s->tap_p0 >= (int64_t) s->win_tok.size())
                return fail(why, "the token of position " + std::to_string((long long) q) + " is not in the window");
            MtpRow r;
            r.slot = slot; r.pos = q; r.tok = s->win_tok[(size_t) (q - s->tap_p0)];
            if (!tap_for(*s, q, &r.tap_row, why)) return false;
            sg.rows.push_back(r);
        }
        std::vector<MtpSeg> segs(1, sg);
        std::vector<int32_t> nt;
        if (!eng_.run_batch(segs, &nt, why)) return false;
        s->len = end;
        return true;
    }
    // Step `step` (1 = the first) of the draft chain for n slots: one head pass for all slots. next_tok[i] = the greedy token after the row at position anchor_pos[i] + step - 1.
    bool head(const int* slots, const int64_t* anchor_pos, const int32_t* tok, const int64_t* capacity, int n, int step, int32_t* next_tok, std::string* why) {
        if (n < 0 || step < 1) return fail(why, "head: n " + std::to_string(n) + ", step " + std::to_string(step));
        if (n > 0 && (slots == nullptr || anchor_pos == nullptr || tok == nullptr || capacity == nullptr || next_tok == nullptr))
            return fail(why, "head: null argument");
        std::vector<MtpSeg> segs;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) {
                if (slots[j] == slots[i]) return fail(why, "head: duplicate slot " + std::to_string(slots[i]));
            }
            Slot* s = at(slots[i], why);
            if (s == nullptr) return false;
            if (anchor_pos[i] + step > capacity[i])
                return fail(why, "the head row at position " + std::to_string((long long) (anchor_pos[i] + step - 1)) + " of slot " + std::to_string(slots[i]) + " has no block (the slot holds " +
                                 std::to_string((long long) capacity[i]) + " positions): the verify window is prepared after the propose");
            MtpSeg sg;
            sg.slot = slots[i];
            if (step == 1) {
                const int64_t q0 = std::min<int64_t>(s->len, anchor_pos[i]);
                for (int64_t q = q0; q <= anchor_pos[i]; ++q) {
                    MtpRow r;
                    r.slot = slots[i]; r.pos = q;
                    const int64_t ti = q - s->tap_p0;
                    if (q == anchor_pos[i]) r.tok = tok[i];
                    else if (ti >= 0 && ti < (int64_t) s->win_tok.size()) r.tok = s->win_tok[(size_t) ti];
                    else return fail(why, "the token of position " + std::to_string((long long) q) + " is not in the window");
                    if (!tap_for(*s, q, &r.tap_row, why)) return false;
                    sg.rows.push_back(r);
                }
            } else {
                MtpRow r;
                r.slot = slots[i]; r.pos = anchor_pos[i] + step - 1; r.tok = tok[i]; r.tap_row = kTapChain;
                sg.rows.push_back(r);
            }
            segs.push_back(std::move(sg));
        }
        if (n == 0) return true;
        std::vector<int32_t> nt;
        if (!eng_.run_batch(segs, &nt, why)) return false;
        if ((int) nt.size() != n) return fail(why, "head: the engine gave " + std::to_string(nt.size()) + " tokens for " + std::to_string(n) + " slots");
        for (int i = 0; i < n; ++i) {
            next_tok[i] = nt[(size_t) i];
            Slot& s = sl_[(size_t) slots[i]];
            s.len = std::max<int64_t>(s.len, anchor_pos[i] + step);
        }
        return true;
    }
    int64_t len(int slot) const { return in_range(slot) ? sl_[(size_t) slot].len : 0; }
    void export_meta(int slot, std::vector<uint8_t>* out) const {
        out->clear();
        if (!in_range(slot)) return;
        const Slot& s = sl_[(size_t) slot];
        const int32_t tn = (int32_t) s.win_tok.size();
        const uint8_t pv = s.prev_valid ? 1 : 0;
        out->resize(sizeof(int64_t) + sizeof(int32_t) + 1 + (size_t) tn * sizeof(int32_t));
        uint8_t* p = out->data();
        std::memcpy(p, &s.tap_p0, sizeof(int64_t)); p += sizeof(int64_t);
        std::memcpy(p, &tn, sizeof(int32_t)); p += sizeof(int32_t);
        *p++ = pv;
        if (tn > 0) std::memcpy(p, s.win_tok.data(), (size_t) tn * sizeof(int32_t));
    }
    bool import_meta(int slot, int64_t pos, const uint8_t* src, size_t n) {
        if (!in_range(slot) || src == nullptr) return false;
        const size_t hdr = sizeof(int64_t) + sizeof(int32_t) + 1;
        if (n < hdr) return false;
        int64_t tp0 = 0; int32_t tn = 0;
        std::memcpy(&tp0, src, sizeof(int64_t));
        std::memcpy(&tn, src + sizeof(int64_t), sizeof(int32_t));
        const uint8_t pv = src[sizeof(int64_t) + sizeof(int32_t)];
        if (tn < 0 || tn > win_cap_ || n != hdr + (size_t) tn * sizeof(int32_t)) return false;
        Slot& s = sl_[(size_t) slot];
        s = Slot();
        s.len = pos;
        s.tap_p0 = tp0;
        s.tap_n = tn;
        s.prev_valid = pv != 0;
        if (tn > 0) {
            s.win_tok.resize((size_t) tn);
            std::memcpy(s.win_tok.data(), src + hdr, (size_t) tn * sizeof(int32_t));
        }
        return true;
    }
    int64_t tap_p0(int slot) const { return in_range(slot) ? sl_[(size_t) slot].tap_p0 : 0; }
    int tap_n(int slot) const { return in_range(slot) ? sl_[(size_t) slot].tap_n : 0; }

private:
    struct Slot {
        int64_t len = 0;                  // the positions 0 .. len - 1 hold a valid head KV
        int64_t tap_p0 = 0;               // the position of window row 0
        int tap_n = 0;                    // the rows of the window that are valid
        std::vector<int32_t> win_tok;     // the tokens of the valid window rows
        bool prev_valid = false;          // the stream of the row before the window is kept (kTapPrev)
        int64_t note_p0 = 0;              // the position of the first noted row
        std::vector<int32_t> note_tok;    // the tokens of the rows of the last step
    };
    bool in_range(int slot) const { return slot >= 0 && slot < (int) sl_.size(); }
    static bool fail(std::string* why, const std::string& s) { if (why != nullptr) *why = s; return false; }
    Slot* at(int slot, std::string* why) {
        if (!in_range(slot)) { fail(why, "slot " + std::to_string(slot) + " is out of range of the head state"); return nullptr; }
        return &sl_[(size_t) slot];
    }
    // The tap source of position q: the previous stream is the trunk row at q - 1 (qwen4_mtp.cuh:663-670).
    static bool tap_for(const Slot& s, int64_t q, int* tap_row, std::string* why) {
        const int64_t r = q - 1 - s.tap_p0;
        if (q == 0) { *tap_row = kTapZero; return true; }
        if (r >= 0 && r < s.tap_n) { *tap_row = (int) r; return true; }
        if (r == -1 && s.prev_valid) { *tap_row = kTapPrev; return true; }
        if (r == -1) { *tap_row = kTapZero; return true; }   // an adopted prefix has no stored stream before its first row: zeros (draft quality only, never the output)
        return fail(why, "the MTP KV has a gap at position " + std::to_string((long long) q) + " that the tap window does not cover");
    }

    MtpEngine& eng_;
    int win_cap_;
    int64_t hc_dim_;
    std::vector<Slot> sl_;
};

}  // namespace qwen4
