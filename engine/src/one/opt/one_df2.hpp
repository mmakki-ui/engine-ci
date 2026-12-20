/* core/one_df2.hpp - one/ds-df2-eng: the model-independent DFlash2 piece of the ONE ENGINE core (29 Nov 2026). ASD-STE100.
 * Host code only. Compiles as C11 and as C++17. Holds no engine type, no model name, no model constant (STANDING-RULES 7).
 * The SAME bytes go in each tree that has core/one_drafter.hpp.
 *
 * WHAT IS HERE (no second DFlash2 network: the network compute stays in ONE place, the upstream Strata drafter
 * engine/src/core/dflash2.cpp + kernels/cuda/dflash2.cu, reached through the net verbs below):
 *   1 the reader of the DF2P v1 pack index, the SAME form that Dflash2Drafter::load reads (core/dflash2.cpp:193-229):
 *     12 bytes "DF2P", u32 1, u32 index bytes; index lines "cfg <key> <value>" and "t <name> <dtype> <rows> <cols> <off> <bytes>".
 *     The sizes are DATA of the file: hidden, layers, heads, kv_heads, head_dim, inter, window, conv_group, rank, mask_token,
 *     vocab, taps (the tap layers of the target), block (rows a block: the anchor + the masks; no row = refused here; the real
 *     Flash-Next pack on the box has "cfg block 8", read 29 Nov 23:5x; rev2 Dflash2Drafter::load reads the row too).
 *   2 the fit of a pack to a target (hidden = target hidden, each tap layer < target layers, vocab <= target vocab).
 *   2b (rev2) the fit of a pack to the kernels: one_df2_kernel_fit with the kernel facts from the caller; the GEMM width and
 *     the dynamic-convolution rows of a pack (Dflash2Drafter sizes its buffers and strides with them: 12800 and 640 on the parent pack).
 *   3 the drafter port object of kind dflash2 (core/one_drafter.hpp strata_drafter verbs): observe = the committed rows' taps
 *     (gather from the engine tap source, at the pack's tap layers), propose = one block (anchor + masks) through the net,
 *     a chain tree of at most block - 1 drafts. A gap in the observed positions starts a new epoch (net reset): the drafter
 *     never reads the rows of another sequence. Rejected drafts leave nothing: only committed rows are observed.
 * The engine gives two things (data, not code of this file): the tap source (rows of hidden states at the tap layers) and
 * the net (the device drafter, or a host stand-in in a desk test). The verify stays the engine's own verify.
 *   4 (C++ only, at the end of the file; E5 unit DRAFT, 14 Dec 2026) the port in the TREE form, namespace one_df2: the net of the engine makes trees
 *     (one slot, or several in one pass), the engine gives the tap rows itself. Moved from the family adapter that held it, with no change of behaviour.
 *     The family gives the target facts and the header check of its pack file as data.
 */
#ifndef STRATA_ONE_DF2_HPP
#define STRATA_ONE_DF2_HPP

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/one_drafter.hpp"
#include "../core/one_place.hpp"

typedef struct one_df2_dims {
    int hidden, layers, heads, kv_heads, head_dim, inter, window, conv_group, rank, mask_token, block;
    long long vocab;
    int n_taps;
    int taps[STRATA_DR_MAX_TAPS];
    int n_tensors;
    unsigned long long index_bytes, data_bytes, file_bytes;
} one_df2_dims;

static inline void one_df2_why(char* why, size_t nwhy, const char* s) {
    if (why != NULL && nwhy > 0) { strncpy(why, s, nwhy - 1); why[nwhy - 1] = '\0'; }
}

/* Read the DF2P v1 index of path. 0: d holds the sizes; -1: why holds the reason (nothing else changes). */
static inline int one_df2_read_header(const char* path, one_df2_dims* d, char* why, size_t nwhy) {
    FILE* f;
    uint32_t hdr[3];
    char* idx;
    size_t i, n;
    unsigned long long end = 0;
    long long fsz;
    memset(d, 0, sizeof(*d));
    d->block = 0;   /* no cfg block row: refused below (the real pack has the row) */
    if (path == NULL || *path == '\0') { one_df2_why(why, nwhy, "STRATA_ONE_DRAFTER_FILE is not set"); return -1; }
    f = fopen(path, "rb");
    if (f == NULL) { one_df2_why(why, nwhy, "cannot open the DF2 file"); return -1; }
    if (fread(hdr, 4, 3, f) != 3 || memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1 || hdr[2] == 0 || hdr[2] > (64u << 20)) {
        fclose(f); one_df2_why(why, nwhy, "not a DF2P v1 pack (the header of core/dflash2.cpp:194)"); return -1;
    }
    n = (size_t) hdr[2];
    idx = (char*) malloc(n + 1);
    if (idx == NULL || fread(idx, 1, n, f) != n) { free(idx); fclose(f); one_df2_why(why, nwhy, "the pack index is cut short"); return -1; }
    idx[n] = '\0';
    fseek(f, 0, SEEK_END);
    fsz = (long long) ftell(f);
    fclose(f);
    d->index_bytes = (unsigned long long) n;
    for (i = 0; i < n;) {
        char line[600], a[256], b[64], c[256];
        long long v1, v2, v3, v4;
        size_t j = i, len;
        while (j < n && idx[j] != '\n') ++j;
        len = j - i;
        if (j >= n) break;   /* the same rule as core/dflash2.cpp:200: a last line with no '\n' is not read */
        if (len < sizeof line) {
            memcpy(line, idx + i, len);
            line[len] = '\0';
            if (sscanf(line, "cfg %63s %255s", b, c) == 2) {
                if (strcmp(b, "hidden") == 0) d->hidden = atoi(c);
                else if (strcmp(b, "layers") == 0) d->layers = atoi(c);
                else if (strcmp(b, "heads") == 0) d->heads = atoi(c);
                else if (strcmp(b, "kv_heads") == 0) d->kv_heads = atoi(c);
                else if (strcmp(b, "head_dim") == 0) d->head_dim = atoi(c);
                else if (strcmp(b, "inter") == 0) d->inter = atoi(c);
                else if (strcmp(b, "window") == 0) d->window = atoi(c);
                else if (strcmp(b, "conv_group") == 0) d->conv_group = atoi(c);
                else if (strcmp(b, "rank") == 0) d->rank = atoi(c);
                else if (strcmp(b, "mask_token") == 0) d->mask_token = atoi(c);
                else if (strcmp(b, "vocab") == 0) d->vocab = atoll(c);
                else if (strcmp(b, "block") == 0) d->block = atoi(c);
                else if (strcmp(b, "taps") == 0) {
                    const int nt = strata_dr_parse_taps(c, d->taps, STRATA_DR_MAX_TAPS);
                    if (nt <= 0) { free(idx); one_df2_why(why, nwhy, "bad cfg taps row"); return -1; }
                    d->n_taps = nt;
                }
            } else if (sscanf(line, "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
                if (v1 < 0 || v2 < 0 || v3 < 0 || v4 < 0) { free(idx); one_df2_why(why, nwhy, "a tensor row with a negative size"); return -1; }
                ++d->n_tensors;
                if ((unsigned long long) (v3 + v4) > end) end = (unsigned long long) (v3 + v4);
            }
        }
        i = j + 1;
    }
    free(idx);
    d->data_bytes = end;
    d->file_bytes = fsz > 0 ? (unsigned long long) fsz : 0ULL;
    if (d->n_tensors == 0) { one_df2_why(why, nwhy, "the pack has no tensor rows"); return -1; }
    if (12ULL + d->index_bytes + end > d->file_bytes) { one_df2_why(why, nwhy, "the pack is shorter than its index"); return -1; }
    if (d->hidden <= 0 || d->vocab <= 0 || d->n_taps <= 0) { one_df2_why(why, nwhy, "the pack has no hidden, vocab or taps row"); return -1; }
    const int max_block = (int) one_row("pair.df2.max_block");
    if (d->block < 2 || (max_block >= 2 && d->block > max_block)) { one_df2_why(why, nwhy, "cfg block is missing or out of range"); return -1; }
    if (d->mask_token < 0 || (long long) d->mask_token >= d->vocab) { one_df2_why(why, nwhy, "cfg mask_token is not a token of the pack vocab"); return -1; }
    return 0;
}

/* The fit of the pack to the target. 0: fits; -1: why. target_layers <= 0: the layer check is not made (the engine has no count). */
static inline int one_df2_fit(const one_df2_dims* d, int target_hidden, int target_layers, long long target_vocab, char* why, size_t nwhy) {
    int i;
    if (d->hidden != target_hidden) { one_df2_why(why, nwhy, "cfg hidden is not the target hidden size"); return -1; }
    if (d->vocab > target_vocab) { one_df2_why(why, nwhy, "cfg vocab is larger than the target vocab"); return -1; }
    for (i = 0; i < d->n_taps; ++i)
        if (d->taps[i] < 0 || (target_layers > 0 && d->taps[i] >= target_layers)) { one_df2_why(why, nwhy, "a tap layer is not a layer of the target"); return -1; }
    return 0;
}

/* ---- the kernel side (rev2): the facts of the DFlash2 kernels are given by the caller (strata/kernels/dflash2.hpp), never written here ---- */
typedef struct one_df2_kfacts {
    int kv_heads, gqa, head_dim;   /* the attention kernels (kDf2Kv, kDf2Gqa, kDf2Hd) */
    int rank;                      /* df2_select */
    int gemm_in_mult;              /* df2_gemm: n_in a multiple of this */
    int max_hidden;                /* df2_conv_rms_quant: the largest H (df2_conv_rms_j(H) != 0) */
    int rows;                      /* kRows: the block rows of the graphs */
    int ring;                      /* kRing: K/V slots a layer */
    int max_layers;                /* the ring arrays */
} one_df2_kfacts;

/* The widest GEMM input of the drafter: the fc input (taps x hidden), inter, heads x head_dim, hidden. */
static inline unsigned long long one_df2_gemm_width(const one_df2_dims* d) {
    unsigned long long w = (unsigned long long) d->n_taps * (unsigned long long) d->hidden, x;
    x = (unsigned long long) (d->inter > 0 ? d->inter : 0); if (x > w) w = x;
    x = (unsigned long long) d->heads * (unsigned long long) d->head_dim; if (x > w) w = x;
    x = (unsigned long long) d->hidden; if (x > w) w = x;
    return w;
}
/* The rows of one dynamic-convolution projection (2 convolutions x 2 taps x hidden / conv_group). 0: no conv_group. */
static inline int one_df2_dyn_rows(const one_df2_dims* d) { return d->conv_group > 0 ? 4 * (d->hidden / d->conv_group) : 0; }

/* The fit of the pack sizes to the kernels. 0: the kernels take the pack; -1: why. */
static inline int one_df2_kernel_fit(const one_df2_dims* d, const one_df2_kfacts* k, char* why, size_t nwhy) {
    if (d->kv_heads != k->kv_heads || d->heads != k->kv_heads * k->gqa || d->head_dim != k->head_dim) {
        one_df2_why(why, nwhy, "the attention kernels take other kv_heads, heads or head_dim"); return -1;
    }
    if (d->rank != k->rank) { one_df2_why(why, nwhy, "the selector kernel takes another rank"); return -1; }
    if (d->n_taps <= 0 || d->hidden < k->gemm_in_mult || d->hidden % k->gemm_in_mult != 0 || d->inter % k->gemm_in_mult != 0) {
        one_df2_why(why, nwhy, "hidden and inter must be multiples of the GEMM input step, and taps not empty"); return -1;
    }
    if (d->conv_group < 1 || d->hidden % d->conv_group != 0) { one_df2_why(why, nwhy, "hidden is not a multiple of conv_group"); return -1; }
    if (d->hidden > k->max_hidden) { one_df2_why(why, nwhy, "hidden is larger than the fused norm kernel takes"); return -1; }
    if (d->layers < 1 || d->layers > k->max_layers) { one_df2_why(why, nwhy, "layers is not in 1..the ring arrays"); return -1; }
    if (d->block != k->rows) { one_df2_why(why, nwhy, "cfg block is not the block rows of the kernels"); return -1; }
    const int ring_margin = (int) one_row("pair.df2.ring_margin");
    if (d->window + ring_margin > k->ring) { one_df2_why(why, nwhy, "window + margin is larger than the ring"); return -1; }
    return 0;
}

/* ---- the engine side (data of the engine, given at bind) ---- */
/* The tap source: rows [p0, p0 + n) of the hidden states at the tap layers, written as out[row][tap][hidden] (F32). 0 = OK. */
typedef int (*one_df2_tap_fn)(void* ctx, const int* layers, int n_taps, int hidden, int64_t p0, int n, float* out);
/* rev3: the lowest position the tap source holds now (optional; NULL: every committed row). A source that keeps only the recent rows
 * (a prompt gives only its last rows) says so here: observe skips the rows below it and starts a new epoch there. */
typedef int64_t (*one_df2_low_fn)(void* ctx);
/* The net: the DFlash2 network (Dflash2Drafter on the card; a stand-in in a desk test). */
typedef struct one_df2_net {
    void* self;
    int  (*ingest)(void* self, const float* taps, int64_t p0, int n);             /* committed rows, [n][n_taps][hidden] */
    int  (*draft)(void* self, int32_t anchor, int64_t anchor_pos, int n_draft, int32_t* out, float* conf);   /* drafts made */
    void (*reset)(void* self);
} one_df2_net;

typedef struct one_df2_port {
    strata_drafter base;
    strata_dr_needs needs;
    one_df2_dims dims;
    one_df2_net net;
    one_df2_tap_fn tap;
    void* tap_ctx;
    one_df2_low_fn low;   /* rev3: optional (calloc: NULL) */
    int64_t next_pos;   /* the first position the net has not seen (-1: new epoch) */
    long long epochs, rows, proposals, drafts;
    float* buf;         /* [block][n_taps][hidden] staging of the gather */
    int32_t* draft_ids; /* [block] staging of draft tokens */
    float* draft_conf;  /* [block] staging of draft confidences */
} one_df2_port;

static inline void one_df2_port_reset(strata_drafter* s, int slot) {
    one_df2_port* p = (one_df2_port*) s->self;
    (void) slot;
    if (p->net.reset != NULL) p->net.reset(p->net.self);
    p->next_pos = -1;
    ++p->epochs;
}

/* observe: the engine committed rows [p0, p0 + n): gather their taps and give them to the net, block rows at a time. A gap or
 * a step back starts a new epoch. taps == NULL: the rows come from the tap source. */
static inline void one_df2_port_observe(strata_drafter* s, int slot, const strata_dr_taps* taps, int64_t p0, int n) {
    one_df2_port* p = (one_df2_port*) s->self;
    int done = 0;
    (void) taps;
    if (n <= 0 || p->tap == NULL || p->net.ingest == NULL) return;
    if (p->low != NULL) {   /* rev3: the rows below the lowest held one are not given */
        const int64_t lo = p->low(p->tap_ctx);
        if (p0 < lo) {
            const int64_t skip = lo - p0;
            if (skip >= n) return;
            p0 += skip; n -= (int) skip;
        }
    }
    if (p->next_pos >= 0 && p0 != p->next_pos) {
        if (p0 < p->next_pos && p0 + n > p->next_pos) {   /* the first rows the net already holds: skip them */
            const int64_t skip = p->next_pos - p0;
            p0 += skip; n -= (int) skip;
        } else {   /* a gap or a step back: a new epoch */
            one_df2_port_reset(s, slot);
        }
    }
    while (done < n) {
        const int m = (n - done) < p->dims.block ? (n - done) : p->dims.block;
        if (p->tap(p->tap_ctx, p->dims.taps, p->dims.n_taps, p->dims.hidden, p0 + done, m, p->buf) != 0 ||
            p->net.ingest(p->net.self, p->buf, p0 + done, m) != 0) {
            one_df2_port_reset(s, slot);   /* a failed gather: the net starts again at the next observe */
            return;
        }
        done += m;
        p->rows += m;
    }
    p->next_pos = p0 + n;
}

/* propose: one block through the net; the drafts as a chain tree (node 0 = the anchor). Returns nodes (1: no draft). */
static inline int one_df2_port_propose(strata_drafter* s, int slot, int32_t anchor_tok, int64_t anchor_pos, const strata_dr_budget* b, strata_dr_tree* out) {
    one_df2_port* p = (one_df2_port*) s->self;
    int32_t* d = p->draft_ids;
    float* c = p->draft_conf;
    int k = p->dims.block - 1, got, i;
    (void) slot;
    if (b != NULL && b->max_depth < k) k = b->max_depth;
    if (b != NULL && b->max_nodes - 1 < k) k = b->max_nodes - 1;
    if (out->cap - 1 < k) k = out->cap - 1;
    out->n = 1;
    out->tok[0] = anchor_tok; out->parent[0] = -1; out->depth[0] = 0; out->score[0] = 1.0f; out->src[0] = 0;
    if (k <= 0 || d == NULL || c == NULL || p->net.draft == NULL || p->next_pos != anchor_pos) return 1;   /* the net must hold every row before the anchor */
    got = p->net.draft(p->net.self, anchor_tok, anchor_pos, k, d, c);
    if (got < 0) got = 0;
    if (got > k) got = k;
    ++p->proposals;
    for (i = 0; i < got; ++i) {
        if (d[i] < 0 || (long long) d[i] >= p->dims.vocab) break;   /* never a token outside the pack vocab */
        out->tok[i + 1] = d[i];
        out->parent[i + 1] = (int16_t) i;
        out->depth[i + 1] = (uint8_t) (i + 1);
        out->score[i + 1] = out->score[i] * c[i];
        out->src[i + 1] = 0;
        ++out->n;
    }
    p->drafts += out->n - 1;
    return out->n;
}

static inline void one_df2_port_result(strata_drafter* s, int slot, const strata_dr_tree* t, const int* path, int n_emit) {
    (void) s; (void) slot; (void) t; (void) path; (void) n_emit;   /* committed rows arrive through observe */
}

static inline void one_df2_port_close(strata_drafter* s) {
    one_df2_port* p = (one_df2_port*) s->self;
    free(p->draft_ids);
    free(p->draft_conf);
    free(p->buf);
    free(p);
}

/* Make the port of a pack with these sizes. NULL: no memory. The needs are data from the pack. */
static inline strata_drafter* one_df2_port_make(const one_df2_dims* d, one_df2_net net, one_df2_tap_fn tap, void* tap_ctx) {
    one_df2_port* p = (one_df2_port*) calloc(1, sizeof(one_df2_port));
    int i;
    if (p == NULL) return NULL;
    p->buf = (float*) malloc((size_t) d->block * (size_t) d->n_taps * (size_t) d->hidden * sizeof(float));
    p->draft_ids = (int32_t*) malloc((size_t) d->block * sizeof(int32_t));
    p->draft_conf = (float*) malloc((size_t) d->block * sizeof(float));
    if (p->buf == NULL || p->draft_ids == NULL || p->draft_conf == NULL) {
        free(p->draft_ids); free(p->draft_conf); free(p->buf); free(p); return NULL;
    }
    p->dims = *d;
    p->net = net;
    p->tap = tap;
    p->tap_ctx = tap_ctx;
    p->next_pos = -1;
    p->needs.n_taps = d->n_taps;
    for (i = 0; i < d->n_taps; ++i) p->needs.tap_ids[i] = d->taps[i];
    p->needs.tap_width = d->hidden;
    p->needs.tap_positions = STRATA_DR_TAP_ALL;
    p->needs.needs_embed = 1;
    p->needs.needs_head = 1;
    p->needs.kv_kind = STRATA_DR_KV_RING;
    p->needs.kv_window = d->window;
    p->needs.card_fixed_bytes = d->data_bytes;
    p->needs.per_slot_state = 1;
    p->needs.forms = STRATA_DR_FORM_CHAIN;
    p->needs.block = d->block;
    p->needs.vocab_size = (int) d->vocab;
    p->needs.hidden_size = d->hidden;
    p->base.needs = &p->needs;
    p->base.propose = one_df2_port_propose;
    p->base.observe = one_df2_port_observe;
    p->base.result = one_df2_port_result;
    p->base.reset = one_df2_port_reset;
    p->base.close = one_df2_port_close;
    p->base.self = p;
    return &p->base;
}

#ifdef __cplusplus
/* ---------------------------------------------------------------------------------------------------------------------------------------------------
 * THE TREE FORM (E5 unit DRAFT, ruling desk/qwen4/plan/rulings/ONE-MOVES-14dec.md section 4: "the tree form goes into O/one_df2.hpp").
 * One port object for each engine whose net makes trees: the drafter verbs, the batch verb (one/opt/one_drafter_batch.hpp), the lookup rows inside the
 * tree (lever LKT, core/one_lookup.hpp) and the [one-drafter] records.
 * NetT, the net of the engine:  bool init(const std::string& path);  void bind_ring(int slot);
 *   bool draft_tree(int32_t anchor_tok, int anchor_pos, int max_nodes, TreeSpecT& out);
 *   void draft_trees_batched(const int* slots, const int32_t* toks, const int* pos, int n, int max_nodes, TreeSpecT* out, bool* ok);
 *   void ingest_taps_from(const TapPtrsT& taps, int p0, int n);  void after_step(int m, int n_emit);  void reset_slot(int slot);
 *   void ckpt_save(std::vector<uint8_t>& image, int seq_len);  void ckpt_restore(const std::vector<uint8_t>& image, int seq_len);
 * TreeSpecT: int M; tok[], parent[], depth[]; void build().   TapPtrsT: int n; p[] (const float*).
 * The family gives: the target facts (t.engine = the engine name of the records, a string that lives as long as the port; t.max_tree_depth = the most
 * drafts after the anchor), the header check of its pack file (inspect) and the name of the net in the refusal line (net_name).
 * ------------------------------------------------------------------------------------------------------------------------------------------------- */
#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "one_drafter_batch.hpp"   /* the batch verb */
#include "../core/one_lookup.hpp"  /* the lookup rows inside the tree (lever LKT) */

namespace one_df2 {

/* The header check of a pack file of the family (its tensor names and formats): needs is filled from the file and the two tap lists (the override of the
 * profile, then the list of the target). 0 = ok; -1 = why holds the reason. */
typedef int (*inspect_fn)(const strata_reader* rd, strata_dr_needs* needs, const int* taps_override, int n_override, const int* target_taps, int n_target,
                          char* why, size_t nwhy);

/* Pure round-trip conversions between the tree spec of an engine and strata_dr_tree (DRAFTERS-DESIGN.md section 3.1). */
template <class TreeSpec>
inline void spec_to_tree(const TreeSpec& src, strata_dr_tree* dst, uint8_t src_id) {
    const int n = std::max(0, std::min(src.M, dst->cap));
    dst->n = n;
    for (int i = 0; i < n; ++i) {
        dst->tok[i] = src.tok[i];
        dst->parent[i] = static_cast<int16_t>(src.parent[i]);
        dst->depth[i] = src.depth[i];
        dst->score[i] = (i == 0) ? 1.0f : 0.0f;
        dst->src[i] = src_id;
    }
}

template <class TreeSpec>
inline void tree_to_spec(const strata_dr_tree& src, TreeSpec& dst) {
    dst = TreeSpec{};
    const int cap = static_cast<int>(sizeof(dst.tok) / sizeof(dst.tok[0]));
    const int n = std::max(0, std::min(src.n, cap));
    dst.M = n;
    for (int i = 0; i < n; ++i) {
        dst.tok[i] = src.tok[i];
        dst.parent[i] = static_cast<int8_t>(src.parent[i]);
        dst.depth[i] = src.depth[i];
    }
    if (n > 0) dst.build();
}

template <class NetT, class TreeSpecT, class TapPtrsT>
struct TreePort {
    strata_drafter port{};
    strata_reader rd{};
    strata_dr_needs needs{};
    strata_dr_target target{};
    strata_dr_cfg cfg{};
    NetT* net = nullptr;
    inspect_fn inspect = nullptr;
    const char* net_name = "the net";
    std::string path;
    bool open_ok = false;
    int verify_exact = 0;
    long long n_steps = 0, n_nodes = 0, n_emit = 0, n_fallback = 0;

    int32_t tok_buf[STRATA_DR_MAX_TREE] = {};
    int16_t par_buf[STRATA_DR_MAX_TREE] = {};
    uint8_t dep_buf[STRATA_DR_MAX_TREE] = {};
    float   scr_buf[STRATA_DR_MAX_TREE] = {};
    uint8_t src_buf[STRATA_DR_MAX_TREE] = {};
    strata_dr_tree cur_tree{};
    one_lookup_port* lkt = nullptr;   // WP9C lever LKT: lookup rows in the tree (STRATA_ONE_DRAFTER_LKT=1; null = off = the parent tree)

    bool active() const { return open_ok && net != nullptr; }

    void bind_tree_bufs() {
        cur_tree.n = 0;
        cur_tree.cap = STRATA_DR_MAX_TREE;
        cur_tree.tok = tok_buf;
        cur_tree.parent = par_buf;
        cur_tree.depth = dep_buf;
        cur_tree.score = scr_buf;
        cur_tree.src = src_buf;
    }

    static int cb_open(strata_drafter* d, const strata_reader* file, const strata_dr_target* t, char* why, size_t nwhy) {
        auto* self = static_cast<TreePort*>(d->self);
        if (self == nullptr || self->net == nullptr || self->inspect == nullptr || file == nullptr || t == nullptr) {
            strata_rd_why(why, nwhy, "port open: missing state or reader");
            return -1;
        }
        if (self->inspect(file, &self->needs,
                          self->cfg.n_taps > 0 ? self->cfg.tap_ids : nullptr, self->cfg.n_taps,
                          t->n_taps > 0 ? t->tap_ids : nullptr, t->n_taps,
                          why, nwhy) != 0) return -1;
        if (strata_dr_fit_target(&self->needs, t, why, nwhy) != 0) return -1;
        if (!self->net->init(self->path)) {
            if (why != nullptr && nwhy > 0) std::snprintf(why, nwhy, "%s::init refused", self->net_name);
            return -1;
        }
        return 0;
    }

    static int cb_propose(strata_drafter* d, int slot, int32_t anchor_tok, int64_t anchor_pos,   // one/core3b: the slot binds its ring
                          const strata_dr_budget* b, strata_dr_tree* out) {
        auto* self = static_cast<TreePort*>(d->self);
        if (self == nullptr || self->net == nullptr || b == nullptr || out == nullptr) return 0;
        if (strata_dr_rule_plain(static_cast<long long>(anchor_pos))) return 0;   // B10 (UB-T10): a plain step by context; rule unset = 0 = the parent
        if (slot >= 0) self->net->bind_ring(slot);   // one/core3b: as the parent loop arm (bind_ring returns at once for the bound slot and for no rings)
        TreeSpecT tmp{};
        if (!self->net->draft_tree(anchor_tok, static_cast<int>(anchor_pos), b->max_nodes, tmp)) {
            ++self->n_fallback;
            return 0;
        }
        spec_to_tree(tmp, out, 0);
        if (!strata_dr_tree_valid(out)) return 0;
        if (strata_dr_cut(out, b) < 1) return 0;
        return out->n;
    }

    static void cb_observe(strata_drafter* d, int slot, const strata_dr_taps* taps, int64_t p0, int n) {   // one/core3b: the slot binds its ring
        auto* self = static_cast<TreePort*>(d->self);
        if (self == nullptr || self->net == nullptr || taps == nullptr || taps->ptrs == nullptr) return;
        if (slot >= 0) self->net->bind_ring(slot);   // one/core3b: as the parent step 5 (bind, then ingest)
        TapPtrsT tp{};
        const int cap = static_cast<int>(sizeof(tp.p) / sizeof(tp.p[0]));
        tp.n = std::max(0, std::min(taps->n_taps, cap));
        for (int i = 0; i < tp.n; ++i) tp.p[i] = static_cast<const float*>(taps->ptrs[i]);
        self->net->ingest_taps_from(tp, static_cast<int>(p0), n);
    }

    static void cb_result(strata_drafter* d, int slot, const strata_dr_tree* t, const int* /*path*/, int n_emit) {   // one/core3b: the slot binds its ring
        auto* self = static_cast<TreePort*>(d->self);
        if (self == nullptr || self->net == nullptr) return;
        if (slot >= 0) self->net->bind_ring(slot);   // one/core3b: after_step counts on the bound ring
        const int m = (t != nullptr) ? t->n : 1;
        self->net->after_step(m, n_emit);
        ++self->n_steps;
        self->n_nodes += m;
        self->n_emit += n_emit;
        if ((self->n_steps & 255) == 0) {
            strata_dr_rec_run(stderr, self->target.engine, "dflash2", self->n_steps, self->n_nodes, self->n_emit, self->n_fallback, self->verify_exact);
        }
    }

    static void cb_reset(strata_drafter* d, int slot) {
        auto* self = static_cast<TreePort*>(d->self);
        if (self != nullptr && self->net != nullptr) self->net->reset_slot(slot);
    }

    static int cb_save(strata_drafter* d, int /*slot*/, int64_t pos, void* image) {
        auto* self = static_cast<TreePort*>(d->self);
        if (self == nullptr || self->net == nullptr || image == nullptr) return -1;
        auto* vec = static_cast<std::vector<uint8_t>*>(image);
        self->net->ckpt_save(*vec, static_cast<int>(pos));
        return vec->empty() ? -1 : 0;
    }

    static int cb_restore(strata_drafter* d, int /*slot*/, int64_t pos, const void* image) {
        auto* self = static_cast<TreePort*>(d->self);
        if (self == nullptr || self->net == nullptr || image == nullptr) return -1;
        const auto* vec = static_cast<const std::vector<uint8_t>*>(image);
        self->net->ckpt_restore(*vec, static_cast<int>(pos));
        return 0;
    }

    static void cb_close(strata_drafter* d) {
        auto* self = static_cast<TreePort*>(d->self);
        if (self == nullptr) return;
        if (self->open_ok) {
            strata_dr_rec_run(stderr, self->target.engine, "dflash2", self->n_steps, self->n_nodes, self->n_emit, self->n_fallback, self->verify_exact);
        }
        if (self->open_ok) strata_dr_rec_batch(stderr, self->target.engine, "dflash2", &self->bstat);   // one/core3b: the batch counters of the run
        if (self->rd.close != nullptr) self->rd.close(&self->rd);
        self->open_ok = false;
        self->net = nullptr;
    }

    // Open the port over the net of the engine with the pack file. t: the facts of the target; t.verify_exact: the verify of the engine is exact.
    bool open_net(const std::string& file_path, NetT* d, const strata_dr_target& t, inspect_fn check) {
        close();
        net = d;
        inspect = check;
        path = file_path;
        verify_exact = t.verify_exact ? 1 : 0;
        n_steps = n_nodes = n_emit = n_fallback = 0;
        bind_tree_bufs();
        if (strata_dr_cfg_load(&cfg, stderr) != 0) { net = nullptr; return false; }

        target = t;
        if (one_lp_lkt_on()) {
            const int lkt_min = one_lp_lkt_min();
            const int lkt_row = static_cast<int>(one_row("pair.lookup.lkt_max"));
            const int lkt_max = std::max(lkt_min, lkt_row > 0 ? lkt_row : STRATA_DR_MAX_TREE);
            lkt = one_lp_open("suffix", lkt_min, lkt_max, 0, std::max(1, t.max_slots));   // WP9C LKT
        }

        std::memset(&port, 0, sizeof(port));
        port.needs = &needs;
        port.open = &TreePort::cb_open;
        port.propose = &TreePort::cb_propose;
        port.observe = &TreePort::cb_observe;
        port.result = &TreePort::cb_result;
        port.reset = &TreePort::cb_reset;
        port.save = &TreePort::cb_save;
        port.restore = &TreePort::cb_restore;
        port.close = &TreePort::cb_close;
        bport.base = &port;   // one/core3b
        const int mb = strata_dr_max_batch();
        bport.max_batch = mb > 0 ? mb : std::numeric_limits<int>::max();   // one/core3b
        bport.propose_batch = &TreePort::cb_propose_batch;   // one/core3b
        bstat = strata_dr_batch_stat{};   // one/core3b
        port.self = this;

        char why[256] = {};
        if (strata_rd_open_safetensors(path.c_str(), &rd, why, sizeof(why)) != 0) {
            strata_dr_rec_refused(stderr, target.engine, "dflash2", path.c_str(), why);
            net = nullptr;
            return false;
        }
        if (port.open(&port, &rd, &target, why, sizeof(why)) != 0) {
            strata_dr_rec_refused(stderr, target.engine, "dflash2", path.c_str(), why);
            if (rd.close != nullptr) rd.close(&rd);
            net = nullptr;
            return false;
        }
        open_ok = true;
        const char* form_s = (cfg.form == STRATA_DR_FORM_CHAIN) ? "chain" : "tree";
        const int lim_nodes = (cfg.max_nodes > 0) ? std::min(cfg.max_nodes, t.max_tree_nodes) : t.max_tree_nodes;
        strata_dr_rec_open(stderr, target.engine, "dflash2", path.c_str(), &needs, form_s, lim_nodes, verify_exact);
        return true;
    }

    // ---- one/core3b: the batched propose of the forest step (one/opt/one_drafter_batch.hpp; FABLE-REVIEW-BATCHED-PROPOSE.md 6.2).
    // K tree buffers (Fable R15): request index i of one forest step uses buffer i. The N1 buffer cur_tree stays.
    struct BatchBuf {
        int32_t tok[STRATA_DR_MAX_TREE] = {};
        int16_t par[STRATA_DR_MAX_TREE] = {};
        uint8_t dep[STRATA_DR_MAX_TREE] = {};
        float   scr[STRATA_DR_MAX_TREE] = {};
        uint8_t src[STRATA_DR_MAX_TREE] = {};
    };
    std::vector<BatchBuf> bbuf_;   // one/core3b
    std::vector<strata_dr_tree> btree_;   // one/core3b
    strata_drafter_batch bport{};   // one/core3b
    strata_dr_batch_stat bstat{};   // one/core3b

    void bind_batch_buf(int i) {   // one/core3b
        const size_t idx = static_cast<size_t>(i);
        btree_[idx].n = 0;
        btree_[idx].cap = STRATA_DR_MAX_TREE;
        btree_[idx].tok = bbuf_[idx].tok;
        btree_[idx].parent = bbuf_[idx].par;
        btree_[idx].depth = bbuf_[idx].dep;
        btree_[idx].score = bbuf_[idx].scr;
        btree_[idx].src = bbuf_[idx].src;
    }

    void ensure_batch(size_t need) {
        if (need <= btree_.size()) return;
        const size_t prev = btree_.size();
        bbuf_.resize(need);
        btree_.resize(need);
        for (size_t i = 0; i < prev; ++i) {
            btree_[i].tok = bbuf_[i].tok;
            btree_[i].parent = bbuf_[i].par;
            btree_[i].depth = bbuf_[i].dep;
            btree_[i].score = bbuf_[i].scr;
            btree_[i].src = bbuf_[i].src;
        }
        for (size_t i = prev; i < need; ++i) bind_batch_buf(static_cast<int>(i));
    }

    // one/core3b: the batch verb = one draft_trees_batched pass. It sets every ok flag to 0 first (draft_trees_batched can return
    // before it writes out_ok when it does not run) and it NEVER returns -1 (Fable R2: the parent batch arm has no
    // per-slot loop after it). No cut here (Fable R4): the net ran its planner.
    static int cb_propose_batch(strata_drafter* d, const strata_dr_req* reqs, int n, const strata_dr_budget* b,
                                strata_dr_tree* out, int* ok) {
        const int mb = strata_dr_max_batch();
        if (ok != nullptr) {
            for (int i = 0; i < n && (mb <= 0 || i < mb); ++i) ok[i] = 0;
        }
        auto* self = static_cast<TreePort*>(d != nullptr ? d->self : nullptr);
        if (self == nullptr || self->net == nullptr || reqs == nullptr || b == nullptr || out == nullptr || ok == nullptr) return 0;
        if (n < 1 || (mb > 0 && n > mb)) return 0;
        std::vector<uint8_t> plain(static_cast<size_t>(n), 0);   // B10 (UB-T10): a plain step by context for the slot (its ok stays 0); rule unset = none
        int np = 0;
        for (int i = 0; i < n; ++i) {
            plain[static_cast<size_t>(i)] = strata_dr_rule_plain(static_cast<long long>(reqs[i].anchor_pos)) != 0 ? 1 : 0;
            if (plain[static_cast<size_t>(i)]) ++np;
        }
        if (np == n) return 0;
        std::vector<int> sl(static_cast<size_t>(n), 0);
        std::vector<int32_t> tk(static_cast<size_t>(n), 0);
        std::vector<int> ps(static_cast<size_t>(n), 0);
        std::unique_ptr<bool[]> bo(new bool[static_cast<size_t>(n)]());
        std::vector<TreeSpecT> tr(static_cast<size_t>(n));
        std::vector<int> idx(static_cast<size_t>(n), 0);   // B10: the non-plain slots, packed in order
        int m = 0;
        for (int i = 0; i < n; ++i) {
            if (plain[static_cast<size_t>(i)]) continue;
            idx[static_cast<size_t>(m)] = i;
            sl[static_cast<size_t>(m)] = reqs[i].slot;
            tk[static_cast<size_t>(m)] = reqs[i].anchor_tok;
            ps[static_cast<size_t>(m)] = static_cast<int>(reqs[i].anchor_pos);
            ++m;
        }
        self->net->draft_trees_batched(sl.data(), tk.data(), ps.data(), m, b->max_nodes, tr.data(), bo.get());
        int c = 0;
        for (int j = 0; j < m; ++j) {
            if (!bo[static_cast<size_t>(j)]) continue;
            spec_to_tree(tr[static_cast<size_t>(j)], &out[idx[static_cast<size_t>(j)]], 0);
            ok[idx[static_cast<size_t>(j)]] = 1;
            ++c;
        }
        return c;
    }

    // one/core3b: step 1 of the forest step. allow_kernel = the batch arm of the engine; else the per-slot loop through
    // propose (bind, draft_tree, the same cut as the N1 path). The ok flags are false before any call (Fable R2).
    int propose_n_to_specs(const int* slots, const int32_t* toks, const int* pos, int n, int per_tree, bool allow_kernel,
                           TreeSpecT* out, bool* ok_out, int first) {
        if (ok_out != nullptr) {
            for (int i = 0; i < n; ++i) ok_out[i] = false;
        }
        if (!active() || slots == nullptr || toks == nullptr || pos == nullptr || out == nullptr || ok_out == nullptr) return 0;
        const int mb = strata_dr_max_batch();
        if (n < 1 || first < 0 || (mb > 0 && first + n > mb)) return 0;
        ensure_batch(static_cast<size_t>(first + n));
        std::vector<strata_dr_req> rq(static_cast<size_t>(n));
        std::vector<int> okv(static_cast<size_t>(n), 0);
        for (int i = 0; i < n; ++i) {
            rq[static_cast<size_t>(i)].slot = slots[i];
            rq[static_cast<size_t>(i)].anchor_tok = toks[i];
            rq[static_cast<size_t>(i)].anchor_pos = static_cast<int64_t>(pos[i]);
            bind_batch_buf(first + i);
        }
        strata_dr_budget b{};
        b.max_nodes = (cfg.max_nodes > 0) ? std::min(per_tree, cfg.max_nodes) : per_tree;
        b.max_depth = target.max_tree_depth;
        b.chain_only = 0;   // STRATA_ONE_DRAFT_FORM=chain is refused by the apply() of the family
        b.draft_us = 0.0;
        b.fixed_us = 0.0;
        b.node_us = 0.0;
        int used = 0;
        const int r = strata_dr_propose_n(&bport, rq.data(), n, &b, allow_kernel ? 1 : 0, &btree_[static_cast<size_t>(first)], okv.data(), &used, &bstat);
        if ((bstat.calls & 63) == 1) strata_dr_rec_batch(stderr, target.engine, "dflash2", &bstat);
        if (r < 0) return 0;
        for (int i = 0; i < n; ++i) {
            if (okv[static_cast<size_t>(i)] == 0) continue;
            tree_to_spec(btree_[static_cast<size_t>(first + i)], out[i]);
            ok_out[i] = true;
        }
        return r;
    }

    // one/core3b: the per-slot loop arm, one request (index idx of the forest step) at a time.
    bool propose_one_to_spec(int idx, int slot, int32_t anchor_tok, int anchor_pos, int per_tree, TreeSpecT& out) {
        bool ok = false;
        propose_n_to_specs(&slot, &anchor_tok, &anchor_pos, 1, per_tree, false, &out, &ok, idx);
        return ok;
    }

    // one/core3b: step 5, the result of ONE selected tree (Fable R14), from the buffer of its request (R15). m = the M of the
    // parent after_step(lt.M, n_emit). The path is NULL: the net does not read it (Fable R13).
    void on_result_slot(int idx, int slot, int m, int n_emit) {
        if (!active()) return;
        strata_dr_tree t{};
        if (idx >= 0 && static_cast<size_t>(idx) < btree_.size()) t = btree_[static_cast<size_t>(idx)];
        t.n = m;
        port.result(&port, slot, &t, nullptr, n_emit);
        ++bstat.trees_used;
        bstat.nodes += m;
        bstat.emit += n_emit;
    }

    bool propose_to_spec(int slot, int32_t anchor_tok, int anchor_pos, int max_nodes, TreeSpecT& out) {
        if (!active()) return false;
        bind_tree_bufs();
        strata_dr_budget b{};
        b.max_nodes = (cfg.max_nodes > 0) ? std::min(max_nodes, cfg.max_nodes) : max_nodes;
        b.max_depth = target.max_tree_depth;
        b.chain_only = (cfg.form == STRATA_DR_FORM_CHAIN) ? 1 : 0;
        b.draft_us = 0.0;
        b.fixed_us = 0.0;
        b.node_us = 0.0;   // the net already ran its planner inside draft_tree; no second cut -> exact port identity
        const int n = port.propose(&port, slot, anchor_tok, static_cast<int64_t>(anchor_pos), &b, &cur_tree);
        if (n < 1) return false;
        if (lkt != nullptr) one_lp_lkt_merge(lkt, slot, &cur_tree, &b, one_lp_lkt_min());   // WP9C LKT: lookup rows join the tree; the verify decides
        tree_to_spec(cur_tree, out);
        return true;
    }

    void on_observe(int slot, const TapPtrsT& taps, int p0, int n) {
        if (!active()) return;
        const void* ptrs[STRATA_DR_MAX_TAPS] = {};
        const int nt = std::max(0, std::min(taps.n, STRATA_DR_MAX_TAPS));
        for (int i = 0; i < nt; ++i) ptrs[i] = static_cast<const void*>(taps.p[i]);
        const strata_dr_taps dt = {nt, target.hidden_size, ptrs};
        port.observe(&port, slot, &dt, static_cast<int64_t>(p0), n);
    }

    void on_result(int slot, const int32_t* path, int n_emit) {
        if (!active()) return;
        int ipath[STRATA_DR_MAX_TREE] = {};
        const int ne = std::max(0, std::min(n_emit, STRATA_DR_MAX_TREE));
        for (int i = 0; i < ne; ++i) ipath[i] = static_cast<int>(path[i]);
        if (lkt != nullptr) lkt->base.result(&lkt->base, slot, &cur_tree, ipath, n_emit);   // WP9C LKT: the emitted path goes into the lookup history
        port.result(&port, slot, &cur_tree, ipath, n_emit);
    }

    // WP9C LKT: the prompt tokens of a slot enter the lookup history (the backend calls it after the prefill; box-owed). No-op when LKT is off.
    void lkt_seed(int slot, const int32_t* t, size_t n) { if (lkt != nullptr) one_lp_append(lkt, slot, t, n); }
    void lkt_reset(int slot) { if (lkt != nullptr) one_lp_reset(lkt, slot); }
    void close() {
        one_lp_free(lkt);
        lkt = nullptr;
        if (port.close != nullptr && (open_ok || rd.self != nullptr)) port.close(&port);
        open_ok = false;
        net = nullptr;
    }
};

}  // namespace one_df2
#endif /* __cplusplus */

#endif /* STRATA_ONE_DF2_HPP */
