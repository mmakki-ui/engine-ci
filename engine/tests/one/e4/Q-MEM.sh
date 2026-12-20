#!/bin/bash
# Q-MEM.sh - E4 unit Q-MEM: host test of engine/src/qwen4/qwen4_family_mem.hpp (KvLayout, HeadState, the state sizes) and the syntax check of qwen4_family_mem.cu (KvCard). ASD-STE100.
# Ruling: desk/qwen4/plan/rulings/ESC-Q-MEM.md section 4 (the design is fixed there). Form of engine/tests/one/e4/Q-FAM.sh (g++ only: no card, no model, no box, no nvcc).
# Cases:
#   A (layout)  the numbers of section 4.1 from the real facts file of Qwen4; on a small layout the byte of each cell by the kernel formula of src/kernels/cuda/qsa.cu:132-134:
#               each (block, layer, array, head, cell, byte) has its own byte, all bytes are inside its block, a block has no hole. A format that the range does not serve, a wrong
#               table block size and a page id above INT32_MAX are refused with the text.
#   B (head)    HeadState with a recording MtpEngine: a prompt chunk, step 1, step d, rewind, a second request on the same slot, a window that does not follow, the capacity,
#               a chunk of 2 * win_cap + 1 rows, rows that are not the noted rows.
#   C (bytes)   kv_slot_state_bytes and head_slot_state_bytes against an arithmetic that this test writes.
#   D (source)  the header has no card word, no getenv, no literal number of 3 digits, no class *Pool; the .cu has no pool_blocks, layer_arr, copy_block and ONE cudaMalloc call.
#   E (syntax)  g++ -fsyntax-only of the .cu with the stub of the card header (the command of tests/one/b3b4cuda/run_syntax.sh:13).
#   G (scratch) kv_scratch (the ONE copy of the 3 scratch formulas of KvCard::open and strata_one_dev_read, review E4-GROUP-r1 F3): the parts and the total against an arithmetic of this test
#               (the kernel width and scratch floats are stubbed); case D: the .cu of the family step holds no scratch formula and both callers call kv_scratch.
#   F (family)  e4/Q-FAM.sh passes with the new numbers (kv_pos_b = K and V only).
#   M (mutations) 3 changes of a copy of the header; each must make case A or B fail: pages_block with one page more (A); rewind with no cut of the window (B); the capacity check removed (B).
# It prints PASS Q-MEM and exits 0, or it prints the failed check and exits 1. Run from any folder in WSL or Linux.
# ONE_QMEM_SRC (default src/qwen4/qwen4_family_mem.hpp): the header under test; a path that does not exist gives the failing-first run. ONE_QMEM_CU: the same for the .cu. ONE_QMEM_STEP: the same for src/qwen4/qwen4_family_step.cu.
set -e
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)            # the engine folder
SRC=${ONE_QMEM_SRC:-$S/src/qwen4/qwen4_family_mem.hpp}
CU=${ONE_QMEM_CU:-$S/src/qwen4/qwen4_family_mem.cu}
STEPCU=${ONE_QMEM_STEP:-$S/src/qwen4/qwen4_family_step.cu}
O=${TMPDIR:-/tmp}/q_mem_test.$$
mkdir -p "$O"; trap 'rm -rf "$O"' EXIT
F="-std=c++17 -Wall -Wextra -Werror -pthread"
INC="-I $S/src/one -I $S/src -I $S/src/qwen4 -I $S/include"
fail() { echo "FAIL Q-MEM: $*"; exit 1; }

[ -f "$SRC" ] || fail "$SRC does not exist"
[ -f "$CU" ] || fail "$CU does not exist"
[ -f "$STEPCU" ] || fail "$STEPCU does not exist"
GENFACTS=$S/src/qwen4/gen/qwen4.model-facts.txt
[ -f "$GENFACTS" ] || fail "$GENFACTS does not exist"

# the facts of the test: the real Qwen4 facts file + the rows m.reserve.m_forest_cap and m.indexer.block (the test sets its own values; the form of Q-FAM.sh)
grep -v -E "^(reserve\.m_forest_cap|indexer\.block) " "$GENFACTS" > "$O/facts.txt" || true
printf 'reserve.m_forest_cap 8\nindexer.block 4\n' >> "$O/facts.txt"

# ---- the unit test: cases A, B and C ----------------------------------------------------------------------------------------------------------------------------
cat > "$O/memtest.cpp" <<'CPP'
#include QMEM_HDR
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>
using namespace qwen4;
static int bad = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL Q-MEM %s: %s (line %d)\n", CASE, msg, __LINE__); ++bad; } } while (0)
static const char* CASE = "?";

// the facts as trunk_dims_from_facts reads them: key value lines, the keys without the prefix "m." (the file form of qwen4.model-facts.txt)
struct Facts {
    std::map<std::string, std::string> m;
    explicit Facts(const char* path) {
        std::ifstream in(path); std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            const size_t sp = line.find(' ');
            if (sp == std::string::npos) continue;
            m[line.substr(0, sp)] = line.substr(sp + 1);
        }
    }
    const std::string* get(const std::string& k) const { auto it = m.find(k); return it == m.end() ? nullptr : &it->second; }
    long long num(const std::string& k, long long dflt = -1) const { const std::string* s = get(k); return s == nullptr ? dflt : std::atoll(s->c_str()); }
    std::vector<long long> list(const std::string& k) const {
        std::vector<long long> out; const std::string* s = get(k);
        if (s == nullptr) return out;
        const char* p = s->c_str();
        while (*p != '\0') { char* e = nullptr; const long long v = std::strtoll(p, &e, 10); if (e == p) break; out.push_back(v); p = e; if (*p == ',') ++p; }
        return out;
    }
};
static bool has(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }

// The kernel library is not linked in this host test: the one scratch function that kv_scratch calls is stubbed with a known formula of cap and the shapes.
namespace strata { namespace kernels {
uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) { return (uint64_t) (cap * 3 + s.n_head_kv * 7 + 5); }
} }

// ---- case A: the layout ---------------------------------------------------------------------------------------------------------------------------------------------
// The kernel rule of the card, src/kernels/cuda/qsa.cu:132-134: page = table[pos / page_size]; row = (page * kv_heads + h) * page_size + (pos % page_size); the cell vector of head h
// is head_dim fp16 values from row * head_dim of the base pointer of the array. This is the byte of the first value of that vector.
static int64_t kernel_byte(const KvLayout& L, const std::vector<int32_t>& pt, int layer, int arr, int64_t kv_heads, int64_t head_bytes, int h, int64_t pos) {
    const long long page = (long long) pt[(size_t) (pos / L.page_size)];
    const long long row = (page * kv_heads + h) * L.page_size + (pos % L.page_size);
    return kv_arr_off(L, layer, arr) + row * head_bytes;
}
static void small_layout(int kv_heads) {
    TrunkDims d;                       // 4 trunk layers, a QSA layer at 1 and 3 (the rule il % 2 == 1), 1 drafter layer: 3 paged layers
    d.n_trunk = 4; d.full_attn_interval = 2; d.drafter_layers = 1; d.num_hidden_layers = 5;
    d.attn_kv_heads = kv_heads; d.attn_key_len = 4; d.attn_value_len = 4;
    const int page_size = 2, align = 8;
    const int64_t cell = (int64_t) kv_heads * 4 * 2;   // fp16: kv_heads x 4 values x 2 bytes
    const int64_t block_b = (int64_t) align * 3 * 2 * cell;
    KvLayout L; std::string w;
    CHECK(kv_layout(d, 0, page_size, align, block_b, &L, &w), ("the small layout is refused: " + w).c_str());
    CHECK(L.n_layers == 3 && L.block_pages == 4 && L.cell_b == cell && L.page_b == 2 * cell && L.block_b == block_b && L.pages_block == 24, "small layout numbers");
    CHECK(L.pages_block * L.page_b == L.block_b, "pages_block x page_b = block_b");
    const std::vector<int> blocks = {2, 0, 1};   // the blocks of one slot, not in the order of their ids
    const int64_t n_pages = 12;
    std::vector<int32_t> pt;
    CHECK(kv_page_table(L, blocks, n_pages, &pt, &w), ("the page table is refused: " + w).c_str());
    for (size_t k = 0; k < blocks.size(); ++k)
        for (int p = 0; p < L.block_pages; ++p)
            CHECK(pt[k * (size_t) L.block_pages + (size_t) p] == (int32_t) ((int64_t) blocks[k] * 24 + p), "page table entry = block id x pages_block + page");
    // every byte of the 3 blocks: marked once. Block id b covers [b * block_b, (b + 1) * block_b) of the range.
    std::vector<int> mark((size_t) (3 * block_b), 0);
    bool outside = false;
    for (size_t k = 0; k < blocks.size(); ++k) {
        const int64_t lo = (int64_t) blocks[k] * block_b, hi = lo + block_b;
        for (int layer = 0; layer < 3; ++layer)
            for (int arr = 0; arr < 2; ++arr)
                for (int h = 0; h < kv_heads; ++h)
                    for (int64_t c = 0; c < align; ++c) {
                        const int64_t pos = (int64_t) k * align + c;
                        const int64_t b0 = kernel_byte(L, pt, layer, arr, kv_heads, 4 * 2, h, pos);
                        for (int64_t by = 0; by < 4 * 2; ++by) {
                            const int64_t at = b0 + by;
                            if (at < lo || at >= hi) { outside = true; continue; }
                            ++mark[(size_t) at];
                        }
                    }
    }
    int dup = 0, hole = 0;
    for (int m : mark) { if (m > 1) ++dup; if (m == 0) ++hole; }
    CHECK(!outside, "a byte of a cell lies outside its block");
    CHECK(dup == 0, "two cells share a byte");
    CHECK(hole == 0, "a block has a hole (a byte that no cell uses)");
}
static void case_a(const Facts& fx) {
    CASE = "A";
    TrunkDims d; std::string w;
    CHECK(trunk_dims_from_facts(fx, fx.num("reserve.m_forest_cap"), d, &w), ("the dims of the real facts: " + w).c_str());
    // the pilot file: 11 paged layers (10 QSA layers of the trunk + the MTP block), cell_b 1024, page_size 4, align 256 (desk/qwen4/plan/e1/C8.md:31)
    KvLayout L;
    CHECK(kv_layout(d, 0, 4, 256, 5767168, &L, &w), ("the pilot layout is refused: " + w).c_str());
    CHECK(L.n_layers == 11, "pilot: 11 paged layers");
    CHECK(L.parts.n == 2 && L.cell_b == 1024, "pilot: 2 arrays of 1024 bytes a cell");
    CHECK(L.page_b == 4096, "pilot: page_b 4096");
    CHECK(L.block_pages == 64, "pilot: block_pages 64");
    CHECK(L.pages_block == 1408, "pilot: pages_block 1408");
    CHECK(L.block_b == 5767168, "pilot: block_b 5767168");
    CHECK(kv_arr_off(L, 0, 0) == 0 && kv_arr_off(L, 0, 1) == 64 * 4096 && kv_arr_off(L, 1, 0) == 2 * 64 * 4096 && kv_arr_off(L, 10, 1) == 21 * 64 * 4096, "pilot: the offset of the arrays");
    CHECK(kv_page_id(L, 7, 3) == 7 * 1408 + 3, "pilot: the page id");
    CHECK(kv_range_serves(d, 0, &w), "format 0 is served");
    // the refusals, each with its text
    w.clear();
    CHECK(!kv_layout(d, 0, 4, 256, 5767168 + 1, &L, &w) && has(w, "the block of the core table has 5767169 bytes, the layout has 5767168") && has(w, "kv_pos_bytes and the layout differ"), "a wrong table block size is refused with the text");
    for (int f = 1; f <= 3; ++f) {
        w.clear();
        CHECK(!kv_range_serves(d, f, &w) && has(w, "is not served on the KV range of the core") && has(w, "KV-PITCH"), "a quantised format is refused with the text");
        w.clear();
        CHECK(!kv_layout(d, f, 4, 256, 5767168, &L, &w) && has(w, "KV-PITCH"), "kv_layout refuses a quantised format");
    }
    w.clear();
    CHECK(!kv_range_serves(d, 4, &w) && has(w, "not in 0 .. 3"), "a format that kv_fmt_parts refuses gives its text");
    {
        TrunkDims e = d; e.attn_value_len = 128; w.clear();   // key_length != value_length: the 2 arrays have different cell bytes
        CHECK(!kv_range_serves(e, 0, &w) && has(w, "different cell bytes"), "key_length != value_length is refused with the text");
    }
    w.clear();
    CHECK(!kv_layout(d, 0, 0, 256, 5767168, &L, &w) && !w.empty(), "page_size 0 is refused");
    w.clear();
    CHECK(!kv_layout(d, 0, 4, 254, 5767168, &L, &w) && !w.empty(), "align not a multiple of page_size is refused");
    // a page id above INT32_MAX: block 1526000 x pages_block 1408 = 2148608000
    {
        KvLayout P; std::vector<int32_t> pt;
        CHECK(kv_layout(d, 0, 4, 256, 5767168, &P, &w), "pilot layout again");
        w.clear();
        CHECK(!kv_page_table(P, std::vector<int>{1526000}, 64, &pt, &w) && has(w, "INT32_MAX"), "a page id above INT32_MAX is refused");
        w.clear();
        CHECK(kv_page_table(P, std::vector<int>{1000}, 64, &pt, &w) && pt[63] == 1000 * 1408 + 63, "a page id below INT32_MAX is served");
        w.clear();
        CHECK(!kv_page_table(P, std::vector<int>{-1}, 64, &pt, &w), "a negative block id is refused");
        w.clear();
        CHECK(!kv_page_table(P, std::vector<int>{1, 2}, 64, &pt, &w), "a slot with more blocks than the table holds is refused");
        w.clear();
        CHECK(kv_page_table(P, std::vector<int>{3, 4}, 100, &pt, &w) && pt.size() == 100 && pt[64] == 4 * 1408 && pt[99] == 4 * 1408 + 35, "the last block may hold more pages than the table: they are not written");
    }
    small_layout(1);
    small_layout(2);
}

// ---- case B: HeadState with a recording engine ----------------------------------------------------------------------------------------------------------------------
struct Rec : MtpEngine {
    struct Call { std::string what; int slot = 0; int n = 0; const float* taps = nullptr; std::vector<MtpSeg> segs; };
    std::vector<Call> calls;
    bool store_taps(int slot, const float* taps, int n, std::string*) override { Call c; c.what = "store"; c.slot = slot; c.n = n; c.taps = taps; calls.push_back(c); return true; }
    bool keep_prev_tap(int slot, int row, std::string*) override { Call c; c.what = "keep"; c.slot = slot; c.n = row; calls.push_back(c); return true; }
    bool run_batch(const std::vector<MtpSeg>& segs, std::vector<int32_t>* next_tok, std::string*) override {
        Call c; c.what = "run"; c.segs = segs; calls.push_back(c);
        next_tok->clear();
        for (const MtpSeg& s : segs) next_tok->push_back((int32_t) (1000 + s.rows.back().pos));   // the token that follows the last row: 1000 + its position
        return true;
    }
    std::string names() const { std::string s; for (const Call& c : calls) s += c.what + ","; return s; }
};
static bool rows_are(const MtpSeg& sg, std::vector<std::vector<long long>> want) {   // each want: {pos, tok, tap_row}
    if (sg.rows.size() != want.size()) return false;
    for (size_t i = 0; i < want.size(); ++i)
        if (sg.rows[i].pos != want[i][0] || sg.rows[i].tok != want[i][1] || sg.rows[i].tap_row != (int) want[i][2]) return false;
    return true;
}
static void case_b() {
    CASE = "B";
    const int64_t kHc = 3; const int kWin = 4; const int64_t kCap = 100;
    float taps[64] = {0};
    std::string w;
    // B1 a prompt chunk of 3 rows at positions 0 .. 2: observe stores the window; the catch-up makes the rows 0 .. 2 (the tap source of position 0 is zero, then the rows of the window)
    {
        Rec r; HeadState hs(r, 2, kWin, kHc);
        const int32_t t[3] = {11, 12, 13};
        hs.note_rows(0, 0, t, 3);
        CHECK(hs.note_p0(0) == 0, "note_p0");
        CHECK(hs.observe(0, taps, 0, 3, kCap, &w), ("observe of a prompt chunk: " + w).c_str());
        CHECK(r.names() == "store,", "a one-part chunk: store_taps only (the last part has no catch-up in observe)");
        CHECK(r.calls[0].taps == taps && r.calls[0].n == 3, "store_taps got the rows");
        CHECK(hs.tap_p0(0) == 0 && hs.tap_n(0) == 3 && hs.len(0) == 0, "window 0 .. 2, head KV length 0");
        CHECK(hs.catch_up(0, 3, kCap, &w), ("catch_up: " + w).c_str());
        CHECK(r.names() == "store,run," && r.calls[1].segs.size() == 1 && !r.calls[1].segs[0].need_tok && r.calls[1].segs[0].slot == 0, "catch-up: one segment, need_tok false");
        CHECK(rows_are(r.calls[1].segs[0], {{0, 11, kTapZero}, {1, 12, 0}, {2, 13, 1}}), "catch-up rows 0 .. 2: tap sources zero, then rows 0 and 1");
        CHECK(hs.len(0) == 3, "head KV length 3");
        CHECK(hs.catch_up(0, 3, kCap, &w) && r.names() == "store,run,", "catch_up with nothing to do changes nothing");
        // B2 step 1 of a draft round: the verify window of 3 rows at 3 .. 5 was observed, 2 rows are kept (n_keep 2): rewind to note_p0 + 2
        const int32_t v[3] = {20, 21, 22};
        hs.note_rows(0, 3, v, 3);
        CHECK(hs.observe(0, taps + 6, 3, 3, kCap, &w), ("observe of a window: " + w).c_str());
        CHECK(r.names() == "store,run,keep,store," && r.calls[2].n == 2 && r.calls[3].taps == taps + 6, "a window that follows: keep_prev_tap of the last row, then store_taps");
        hs.rewind(0, hs.note_p0(0) + 2);
        CHECK(hs.len(0) == 3 && hs.tap_p0(0) == 3 && hs.tap_n(0) == 2, "rewind: the window is cut to the 2 kept rows");
        r.calls.clear();
        const int slots[1] = {0}; const int64_t anchor[1] = {5}; const int32_t tok[1] = {30}; const int64_t cap[1] = {kCap}; int32_t nt[1] = {-1};
        CHECK(hs.head(slots, anchor, tok, cap, 1, 1, nt, &w), ("head step 1: " + w).c_str());
        CHECK(r.names() == "run," && r.calls[0].segs.size() == 1 && r.calls[0].segs[0].need_tok, "step 1: one pass, need_tok true");
        CHECK(rows_are(r.calls[0].segs[0], {{3, 20, kTapPrev}, {4, 21, 0}, {5, 30, 1}}), "step 1: the catch-up rows 3 and 4 and the anchor row 5");
        CHECK(nt[0] == 1005 && hs.len(0) == 6, "step 1: the token of the engine and head KV length 6");
        r.calls.clear();
        const int32_t tok2[1] = {nt[0]};
        CHECK(hs.head(slots, anchor, tok2, cap, 1, 2, nt, &w), ("head step 2: " + w).c_str());
        CHECK(rows_are(r.calls[0].segs[0], {{6, 1005, kTapChain}}) && nt[0] == 1006 && hs.len(0) == 7, "step 2: one row at anchor + 1 from the chain stream");
        // rewind below the window start: the window is empty and the previous stream is not valid
        hs.rewind(0, 2);
        CHECK(hs.len(0) == 2 && hs.tap_p0(0) == 2 && hs.tap_n(0) == 0, "rewind below the window start");
        // B4 a window that does not follow: positions 20 .. 21 while the last window ended at 2: the window is replaced and the hole stays
        const int32_t h2[2] = {50, 51};
        hs.note_rows(0, 20, h2, 2);
        r.calls.clear();
        CHECK(hs.observe(0, taps, 20, 2, kCap, &w), "a window that does not follow is taken");
        CHECK(r.names() == "store," && hs.tap_p0(0) == 20 && hs.tap_n(0) == 2 && hs.len(0) == 2, "the window is replaced, the head KV length stays");
        w.clear();
        CHECK(!hs.catch_up(0, 22, kCap, &w) && has(w, "is not in the window"), "a catch-up over the hole is refused");
        CHECK(r.names() == "store,", "the refused catch-up ran no row");
    }
    // B3 a second request on the same slot with no reset: it starts where the window ended and is not refused
    {
        Rec r; HeadState hs(r, 1, kWin, kHc);
        const int32_t a[2] = {1, 2};
        hs.note_rows(0, 0, a, 2);
        CHECK(hs.observe(0, taps, 0, 2, kCap, &w) && hs.catch_up(0, 2, kCap, &w), "request 1");
        const int32_t b[3] = {3, 4, 5};
        hs.note_rows(0, 2, b, 3);
        w.clear();
        CHECK(hs.observe(0, taps, 2, 3, kCap, &w), ("request 2 on the same slot is not refused: " + w).c_str());
        CHECK(hs.catch_up(0, 5, kCap, &w) && hs.len(0) == 5, "request 2: the catch-up follows the window");
        CHECK(rows_are(r.calls.back().segs[0], {{2, 3, kTapPrev}, {3, 4, 0}, {4, 5, 1}}), "request 2: the first row takes the stream that request 1 kept, then its own window rows");
        hs.reset(0);
        CHECK(hs.len(0) == 0 && hs.tap_n(0) == 0 && hs.tap_p0(0) == 0, "reset: window empty, length 0");
    }
    // B5 the capacity: head and catch_up above it give false and run nothing
    {
        Rec r; HeadState hs(r, 1, kWin, kHc);
        const int32_t a[3] = {1, 2, 3};
        hs.note_rows(0, 0, a, 3);
        CHECK(hs.observe(0, taps, 0, 3, 3, &w), "observe");
        w.clear();
        CHECK(!hs.catch_up(0, 3 + 1, 3, &w) && has(w, "has no block for position 3") && has(w, "the slot holds 3 positions"), "catch_up above the capacity is refused with the text");
        CHECK(hs.catch_up(0, 3, 3, &w), "catch_up to the capacity is served");
        const size_t before = r.calls.size();
        const int slots[1] = {0}; const int64_t anchor[1] = {3}; const int32_t tok[1] = {9}; const int64_t cap[1] = {3}; int32_t nt[1] = {-1};
        w.clear();
        CHECK(!hs.head(slots, anchor, tok, cap, 1, 1, nt, &w) && has(w, "has no block") && has(w, "position 3 of slot 0"), "head above the capacity is refused with the text");
        CHECK(r.calls.size() == before, "the refused head ran no row");
        const int64_t anchor2[1] = {2};
        w.clear();
        CHECK(!hs.head(slots, anchor2, tok, cap, 1, 2, nt, &w) && has(w, "has no block"), "step 2 above the capacity is refused");
        CHECK(hs.head(slots, anchor2, tok, cap, 1, 1, nt, &w), "head at the last position of the capacity is served");
    }
    // B6 a chunk of 2 * win_cap + 1 = 9 rows is cut in 3 parts of 4, 4 and 1 rows: a catch-up between the parts
    {
        Rec r; HeadState hs(r, 2, kWin, kHc);
        int32_t t[9]; for (int i = 0; i < 9; ++i) t[i] = 100 + i;
        hs.note_rows(1, 0, t, 9);
        CHECK(hs.observe(1, taps, 0, 9, kCap, &w), ("observe of 9 rows: " + w).c_str());
        CHECK(r.names() == "store,run,keep,store,run,keep,store,", "9 rows in 3 parts: store, catch-up, keep, store, catch-up, keep, store");
        CHECK(r.calls[0].taps == taps && r.calls[0].n == 4 && r.calls[3].taps == taps + 4 * kHc && r.calls[3].n == 4 && r.calls[6].taps == taps + 8 * kHc && r.calls[6].n == 1, "the parts take the taps at the offsets 0, 4 and 8 rows");
        CHECK(rows_are(r.calls[1].segs[0], {{0, 100, kTapZero}, {1, 101, 0}, {2, 102, 1}, {3, 103, 2}}), "the catch-up of part 1");
        CHECK(rows_are(r.calls[4].segs[0], {{4, 104, kTapPrev}, {5, 105, 0}, {6, 106, 1}, {7, 107, 2}}), "the catch-up of part 2 (the stream of row 3 is the previous stream)");
        CHECK(r.calls[2].n == 3 && r.calls[5].n == 3, "keep_prev_tap of the last row of the part that goes");
        CHECK(hs.len(1) == 8 && hs.tap_p0(1) == 8 && hs.tap_n(1) == 1, "after 9 rows: length 8, window = row 8");
    }
    // B7 rows that are not the noted rows
    {
        Rec r; HeadState hs(r, 1, kWin, kHc);
        const int32_t a[3] = {1, 2, 3};
        hs.note_rows(0, 5, a, 3);
        w.clear();
        CHECK(!hs.observe(0, taps, 7, 3, kCap, &w) && has(w, "not the rows of the last step"), "rows above the note are refused");
        w.clear();
        CHECK(!hs.observe(0, taps, 4, 2, kCap, &w) && has(w, "not the rows of the last step"), "rows below the note are refused");
        CHECK(r.calls.empty(), "a refused observe ran nothing");
        CHECK(hs.observe(0, taps, 6, 2, kCap, &w) && hs.tap_p0(0) == 6 && hs.tap_n(0) == 2, "a part of the noted rows is served");
        hs.note_rows(0, 20, a, 1);
        w.clear();
        CHECK(!hs.observe(0, taps, 5, 1, kCap, &w), "the note is replaced by the next note");
    }
}

// ---- case C: the state bytes ----------------------------------------------------------------------------------------------------------------------------------------
static void case_c(const Facts& fx) {
    CASE = "C";
    TrunkDims d; std::string w;
    CHECK(trunk_dims_from_facts(fx, fx.num("reserve.m_forest_cap"), d, &w), "dims");
    // pilot: 11 layers; I = 128; idx_block 4; max_ctx 1024; 8 window rows; snap_b = 3 * 128 * 4 + 128 * 4 + 4 = 2052
    //   tail 1536; dead 512; pooled (256 + 2) * 512 = 132096; block_pos 4; snapshots 8 * 2052 = 16416: one layer 150564; 11 layers 1656204; page table 256 * 4 = 1024
    CHECK(kv_slot_state_bytes(d, 4, 1024, 8, 2052) == 1656204 + 1024, "kv_slot_state_bytes of the pilot file");
    // max_ctx not a multiple of idx_block: pooled (250 + 2) * 512 = 129024; one layer 1536 + 512 + 129024 + 4 + 16416 = 147492; 11 layers 1622412; page table ceil(1001 / 4) = 251 * 4 = 1004
    CHECK(kv_slot_state_bytes(d, 4, 1001, 8, 2052) == 1622412 + 1004, "kv_slot_state_bytes with a max_ctx that is not a multiple of the block");
    CHECK(kv_slot_state_bytes(d, 0, 1024, 8, 2052) == 0 && kv_slot_state_bytes(d, 4, 0, 8, 2052) == 0 && kv_slot_state_bytes(d, 4, 1024, 0, 2052) == 0, "a bad argument gives 0");
    // hc_dim = 4 * 2048 = 8192; (8 + 2) rows of 8192 floats of 4 bytes
    CHECK(head_slot_state_bytes(d, 8) == 10 * 8192 * 4, "head_slot_state_bytes = (win_cap + 2) x hc_dim x 4");
}

// ---- case G: kv_scratch, the one copy of the scratch formulas (F3) --------------------------------------------------------------------------------------------------
static void case_g(const Facts& fx) {
    CASE = "G";
    TrunkDims d; std::string w;
    CHECK(trunk_dims_from_facts(fx, fx.num("reserve.m_forest_cap"), d, &w), "dims");
    strata::kernels::QsaShapes sh;
    sh.n_head_kv = d.attn_kv_heads; sh.head_dim = d.attn_key_len; sh.idx_dim = d.idx_key_len; sh.idx_block = 4; sh.page_size = 4; sh.idx_top_k = 2048;
    // max_ctx 32768: max_blocks = 32768 / 4 + 2 = 8194; cap = min(32768, 2048 + 4 - 1) = 2051; n_tok = 8 (m_forest_cap of the facts of this test)
    KvScratch a = kv_scratch(d, sh, 32768);
    const int64_t n_tok = d.m_forest_cap;
    CHECK(n_tok == 8, "the test facts hold m_forest_cap 8");
    CHECK(a.max_blocks == 8194 && a.cap == 2051, "max_blocks and cap of max_ctx 32768");
    CHECK(a.scores_b == n_tok * 8194 * 4, "scores bytes = n_tok * max_blocks * 4");
    CHECK(a.ids_b == n_tok * 2051 * 4, "ids bytes = n_tok * cap * 4");
    CHECK(a.attn_b == n_tok * (2051 * 3 + sh.n_head_kv * 7 + 5) * 4, "attention scratch bytes = n_tok * qsa_decode_attn_scratch_floats(cap) * 4");
    CHECK(a.total() == a.scores_b + a.ids_b + a.attn_b, "total is the sum of the 3 arrays");
    // a context below the selection budget: cap = max_ctx; max_ctx not a multiple of the block: 1001 / 4 + 2 = 252
    KvScratch b = kv_scratch(d, sh, 1001);
    CHECK(b.max_blocks == 252 && b.cap == 1001, "max_blocks and cap of max_ctx 1001");
    CHECK(b.total() == n_tok * 252 * 4 + n_tok * 1001 * 4 + n_tok * (1001 * 3 + sh.n_head_kv * 7 + 5) * 4, "total of max_ctx 1001");
    // MS-CORE review point 3: kv_scratch counts batch_cap() rows when step_cap > m_forest_cap (read_chunk 32 + max_slots 4 = 36).
    TrunkDims d2 = d;
    d2.step_cap = 36;
    KvScratch c = kv_scratch(d2, sh, 32768);
    CHECK(c.scores_b == 36LL * 8194 * 4 && c.ids_b == 36LL * 2051 * 4 && c.attn_b == 36LL * (2051 * 3 + sh.n_head_kv * 7 + 5) * 4, "kv_scratch uses batch_cap() rows when step_cap > m_forest_cap");
    // the 2 callers (KvCard::open and strata_one_dev_read through CardOps::kv_scratch_bytes) call this one function, so they cannot differ: case D checks the 2 call sites.
}

int main() {
    Facts fx(FACTS_FILE);
    case_a(fx);
    case_b();
    case_c(fx);
    case_g(fx);
    if (bad != 0) { std::printf("FAIL Q-MEM: %d checks failed\n", bad); return 1; }
    std::printf("memtest OK\n");
    return 0;
}
CPP

build_test() {   # $1 = the header, $2 = the output name; sets nothing; returns the g++ status
    g++ $F $INC -DQMEM_HDR="\"$1\"" -DFACTS_FILE="\"$O/facts.txt\"" "$O/memtest.cpp" -o "$2"
}
build_test "$SRC" "$O/memtest" || fail "the build of the unit test (A, B, C)"
"$O/memtest" || fail "the unit test (A, B, C) did not pass"

# ---- case D: the source rules ---------------------------------------------------------------------------------------------------------------------------------------
HCODE="$O/hdr_code.txt"; CCODE="$O/cu_code.txt"
sed 's#//.*$##' "$SRC" > "$HCODE"
sed 's#//.*$##' "$CU" > "$CCODE"
if grep -qiE 'cuda|nvcc|__global__|<<<' "$HCODE"; then fail "D the header holds a card word: $(grep -niE 'cuda|nvcc|__global__|<<<' "$HCODE" | head -3)"; fi
[ "$(grep -c 'getenv' "$HCODE")" = 0 ] || fail "D the header reads the environment with getenv"
if grep -qE '[^A-Za-z_0-9.][0-9]{3,}[^0-9A-Za-z_]' "$HCODE"; then fail "D the header holds a literal number of 3 digits: $(grep -nE '[^A-Za-z_0-9.][0-9]{3,}[^0-9A-Za-z_]' "$HCODE" | head -3)"; fi
if grep -qE 'class +[A-Za-z0-9_]*Pool' "$HCODE"; then fail "D the header holds a class *Pool (the core owns the pool)"; fi
if grep -q 'qwen4_family.hpp' "$HCODE"; then fail "D the header includes qwen4_family.hpp (the family includes the header)"; fi
for w in pool_blocks layer_arr copy_block; do
    if grep -q -- "$w" "$CCODE"; then fail "D the .cu holds '$w' (the pool arrays and the copy of a block are not built)"; fi
done
[ "$(grep -c 'cudaMalloc(' "$CCODE")" = 1 ] || fail "D cudaMalloc( must stand in ONE function of the .cu: $(grep -c 'cudaMalloc(' "$CCODE") places"
if grep -qE '<<<|__global__' "$CCODE"; then fail "D the .cu holds a kernel (it makes device calls only)"; fi
grep -q 'define QWEN4_TRUNK_DEVICE' "$CCODE" && grep -q 'define QWEN4_MTP_DEVICE' "$CCODE" || fail "D the .cu does not define QWEN4_TRUNK_DEVICE and QWEN4_MTP_DEVICE"

# the 2 callers of the scratch formulas: both call kv_scratch( and neither holds a formula of its own (F3)
CALLS_MEM=$(grep -c 'kv_scratch(' "$CCODE" || true)
STEPCODE="$O/step_code.txt"; sed 's#//.*$##' "$STEPCU" > "$STEPCODE"
CALLS_STEP=$(grep -c 'kv_scratch(' "$STEPCODE" || true)
[ "$CALLS_MEM" -ge 1 ] || fail "D KvCard::open (the .cu) does not call kv_scratch( : $CALLS_MEM calls"
[ "$CALLS_STEP" -ge 1 ] || fail "D strata_one_dev_read (the step .cu) does not call kv_scratch( : $CALLS_STEP calls"
if grep -qE 'qsa_selection_width|qsa_decode_attn_scratch_floats' "$CCODE"; then fail "D the .cu holds a scratch formula (qsa_selection_width or qsa_decode_attn_scratch_floats): it must call kv_scratch: $(grep -nE 'qsa_selection_width|qsa_decode_attn_scratch_floats' "$CCODE" | head -2)"; fi
if grep -qE 'qsa_decode_attn_scratch_floats' "$STEPCODE"; then fail "D the step .cu holds a scratch formula (qsa_decode_attn_scratch_floats): it must call kv_scratch: $(grep -nE 'qsa_decode_attn_scratch_floats' "$STEPCODE" | head -2)"; fi

# ---- case E: the syntax check of the .cu ----------------------------------------------------------------------------------------------------------------------------
g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -x c++ -I "$S/src" -I "$S/include" -I "$S/tests/one/b3b4cuda/syntax" "$CU" || fail "E g++ -fsyntax-only of $CU"
echo "Q-MEM E: $(basename "$CU") OK (g++ -fsyntax-only)"

# ---- case M: the mutations (each must make the unit test fail; the mutated copy must build) --------------------------------------------------------------------------
mutate() {   # $1 = name; $2 = sed expression; $3 = a text that the unit test must print
    local name=$1 expr=$2 want=$3
    sed "$expr" "$SRC" > "$O/mut_$name.hpp"
    if cmp -s "$SRC" "$O/mut_$name.hpp"; then fail "M $name: the sed expression changed nothing"; fi
    build_test "$O/mut_$name.hpp" "$O/mut_$name" || fail "M $name: the mutated header does not build"
    local rc=0
    "$O/mut_$name" > "$O/mut_$name.out" 2>&1 || rc=$?
    [ "$rc" != 0 ] || fail "M $name: the unit test PASSED with the mutation (the test does not see it)"
    grep -q -- "$want" "$O/mut_$name.out" || fail "M $name: the unit test failed, but not in the case that the mutation must break ($want): $(head -3 "$O/mut_$name.out")"
    echo "Q-MEM M: mutation $name is caught: $(grep -m1 -- "$want" "$O/mut_$name.out")"
}
mutate pages_block 's/L.pages_block = (int64_t) L.n_layers \* L.parts.n \* L.block_pages;/L.pages_block = (int64_t) L.n_layers * L.parts.n * L.block_pages + 1;/' "FAIL Q-MEM A"
mutate rewind_cut 's/s.tap_n = (int) std::max<int64_t>(0, new_len - s.tap_p0);/(void) new_len;/' "FAIL Q-MEM B"
mutate scratch_ids 's/r.ids_b = n_tok \* r.cap \* (int64_t) sizeof(int32_t);/r.ids_b = n_tok * r.cap * (int64_t) sizeof(int32_t) + 1;/' "FAIL Q-MEM G"
mutate capacity 's/if (end > capacity)/if (false \&\& end > capacity)/; s/if (anchor_pos\[i\] + step > capacity\[i\])/if (false \&\& anchor_pos[i] + step > capacity[i])/' "FAIL Q-MEM B"

# ---- case F: the family test with the new numbers -------------------------------------------------------------------------------------------------------------------
bash "$D/Q-FAM.sh" > "$O/qfam.out" 2>&1 || fail "F Q-FAM.sh did not pass: $(tail -3 "$O/qfam.out")"
grep -q '^PASS Q-FAM' "$O/qfam.out" || fail "F Q-FAM.sh printed no PASS line"
echo "Q-MEM F: Q-FAM.sh $(tail -1 "$O/qfam.out")"
echo "PASS Q-MEM"
