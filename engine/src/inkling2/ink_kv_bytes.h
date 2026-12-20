// engine/src/inkling2/ink_kv_bytes.h - the K/V BYTES of one slot of the host backends (CPU, dual-GPU EP). ASD-STE100.
// HOST-I (row E5-R3-INK-030): the PAGED BLOCK TABLE is the core one (one/core/one_session_mem.hpp SessionMem). The core owns the table; this family file
// owns the bytes of a block and the codecs (FP16, FP8_E4M3, K8V8, K8V4; moved from ink_batch.h with no change). A block holds kKvPageTokens positions.
// The table has 2 slots: kGlob = the global positions, kSwa = the positions of the SWA ring (pos % swa_win).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../one/core/one_session_mem.hpp"   // SessionMem: the paged block table
#include "ink_batch.h"                       // KvDtype, kKvPageTokens, the float codecs

namespace ink2 {

struct InkKvBytes {
    static constexpr int kGroupSize = 64;
    static constexpr int kGlob = 0, kSwa = 1;
    // The bytes of one visit of one block. Empty until the first write of this visit in this block.
    struct Page {
        std::vector<uint8_t> k, v;
        std::vector<float> ks, vs;
    };
    using SwaImage = std::vector<std::vector<Page>>;   // [ring page][SWA visit]

    KvDtype dtype = KvDtype::FP16;
    int kv_dim = 1024;
    int swa_win = 1024;
    int n_swa_visits = 40;
    int n_glob_visits = 8;
    int seq_len = 0;
    strata::one::SessionMem mem;
    std::vector<std::vector<Page>> blocks;             // [block id of mem][visit]

    // Each page stores kKvPageTokens rows:
    //   FP16: kv_dim * 2 B for K, kv_dim * 2 B for V
    //   FP8_E4M3: kv_dim B for K, kv_dim B for V; 1 float scale/token
    //   K8V8: kv_dim B int8 K, kv_dim B int8 V; (kv_dim/64) float scales/token
    //   K8V4: kv_dim B int8 K, (kv_dim/2) B packed u4 V; (kv_dim/64) scales for K, 2*(kv_dim/64) (scale, min) for V
    void init(int n_swa, int n_glob, int kv_d, int swa_w, KvDtype dt) {
        dtype = dt;
        kv_dim = kv_d;
        swa_win = swa_w;
        n_swa_visits = n_swa;
        n_glob_visits = n_glob;
        seq_len = 0;
        blocks.clear();
        strata::one::SessionMem::Cfg c;
        c.align = kKvPageTokens;
        c.pos_b[0] = 1;                       // host memory has no room limit here: the table counts positions only
        c.max_slots = 2;
        c.room_b = INT64_MAX / 2;
        std::string why;
        if (!mem.init(c, &why) || !mem.open_slot(kGlob, 1, &why) || !mem.open_slot(kSwa, 1, &why)) die(why);
    }

    void reset() { seq_len = 0; }

    size_t k_row_bytes() const noexcept {
        return (dtype == KvDtype::FP16) ? static_cast<size_t>(kv_dim) * 2u : static_cast<size_t>(kv_dim);
    }
    size_t v_row_bytes() const noexcept {
        if (dtype == KvDtype::FP16) return static_cast<size_t>(kv_dim) * 2u;
        if (dtype == KvDtype::K8V4) return static_cast<size_t>(kv_dim) / 2u;
        return static_cast<size_t>(kv_dim);
    }
    size_t k_scales_per_tok() const noexcept {
        if (dtype == KvDtype::FP16) return 0u;
        if (dtype == KvDtype::FP8_E4M3) return 1u;
        return static_cast<size_t>((kv_dim + kGroupSize - 1) / kGroupSize);
    }
    size_t v_scales_per_tok() const noexcept {
        if (dtype == KvDtype::FP16) return 0u;
        if (dtype == KvDtype::FP8_E4M3) return 1u;
        if (dtype == KvDtype::K8V4) return 2u * static_cast<size_t>((kv_dim + kGroupSize - 1) / kGroupSize);
        return static_cast<size_t>((kv_dim + kGroupSize - 1) / kGroupSize);
    }

    void write_k_vec(uint8_t* page, float* scales, int slot_in_page, const float* src) const noexcept {
        if (dtype == KvDtype::FP16) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) dst[i] = f32_to_fp16(src[i]);
        } else if (dtype == KvDtype::FP8_E4M3) {
            float amax = 0.0f;
            for (int i = 0; i < kv_dim; ++i) amax = std::max(amax, std::fabs(src[i]));
            const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
            const float inv = 1.0f / sc;
            scales[slot_in_page] = sc;
            uint8_t* dst = page + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) dst[i] = f32_to_fp8_e4m3(src[i] * inv);
        } else {
            // K8V8 & K8V4 both store K as symmetric per-64 INT8 with FP16-rounded scale
            const int ng = (kv_dim + kGroupSize - 1) / kGroupSize;
            float* sc_row = scales + static_cast<size_t>(slot_in_page) * ng;
            int8_t* dst = reinterpret_cast<int8_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int g = 0; g < ng; ++g) {
                const int i0 = g * kGroupSize;
                const int i1 = std::min(kv_dim, i0 + kGroupSize);
                float amax = 0.0f;
                for (int i = i0; i < i1; ++i) amax = std::max(amax, std::fabs(src[i]));
                const float sc = fp16_to_f32(f32_to_fp16(amax / 127.0f));
                sc_row[g] = sc;
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                for (int i = i0; i < i1; ++i) {
                    int q = static_cast<int>(std::nearbyintf(src[i] * inv));
                    dst[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
                }
            }
        }
    }

    void write_v_vec(uint8_t* page, float* scales, int slot_in_page, const float* src) const noexcept {
        if (dtype != KvDtype::K8V4) {
            write_k_vec(page, scales, slot_in_page, src);
            return;
        }
        // K8V4 V path: per-64 asymmetric 4-bit (0..15) with FP16-rounded (scale, min)
        const int ng = (kv_dim + kGroupSize - 1) / kGroupSize;
        float* sc_row = scales + static_cast<size_t>(slot_in_page) * (2u * ng);
        uint8_t* dst = page + static_cast<size_t>(slot_in_page) * (kv_dim / 2);
        for (int g = 0; g < ng; ++g) {
            const int i0 = g * kGroupSize;
            const int i1 = std::min(kv_dim, i0 + kGroupSize);
            float vmin = src[i0], vmax = src[i0];
            for (int i = i0 + 1; i < i1; ++i) {
                vmin = std::min(vmin, src[i]);
                vmax = std::max(vmax, src[i]);
            }
            const float sc = fp16_to_f32(f32_to_fp16((vmax - vmin) / 15.0f));
            const float mn = fp16_to_f32(f32_to_fp16(vmin));
            sc_row[2 * g + 0] = sc;
            sc_row[2 * g + 1] = mn;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (int i = i0; i < i1; i += 2) {
                int q0 = std::clamp(static_cast<int>(std::nearbyintf((src[i] - mn) * inv)), 0, 15);
                int q1 = (i + 1 < i1) ? std::clamp(static_cast<int>(std::nearbyintf((src[i + 1] - mn) * inv)), 0, 15) : 0;
                dst[i / 2] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }

    void read_k_vec(const uint8_t* page, const float* scales, int slot_in_page, float* dst) const noexcept {
        if (dtype == KvDtype::FP16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) dst[i] = fp16_to_f32(src[i]);
        } else if (dtype == KvDtype::FP8_E4M3) {
            const float sc = scales[slot_in_page];
            const uint8_t* src = page + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) dst[i] = fp8_e4m3_to_f32(src[i]) * sc;
        } else {
            const int ng = (kv_dim + kGroupSize - 1) / kGroupSize;
            const float* sc_row = scales + static_cast<size_t>(slot_in_page) * ng;
            const int8_t* src = reinterpret_cast<const int8_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int g = 0; g < ng; ++g) {
                const int i0 = g * kGroupSize;
                const int i1 = std::min(kv_dim, i0 + kGroupSize);
                const float sc = sc_row[g];
                for (int i = i0; i < i1; ++i) dst[i] = static_cast<float>(src[i]) * sc;
            }
        }
    }

    void read_v_vec(const uint8_t* page, const float* scales, int slot_in_page, float* dst) const noexcept {
        if (dtype != KvDtype::K8V4) {
            read_k_vec(page, scales, slot_in_page, dst);
            return;
        }
        const int ng = (kv_dim + kGroupSize - 1) / kGroupSize;
        const float* sc_row = scales + static_cast<size_t>(slot_in_page) * (2u * ng);
        const uint8_t* src = page + static_cast<size_t>(slot_in_page) * (kv_dim / 2);
        for (int g = 0; g < ng; ++g) {
            const int i0 = g * kGroupSize;
            const int i1 = std::min(kv_dim, i0 + kGroupSize);
            const float sc = sc_row[2 * g + 0];
            const float mn = sc_row[2 * g + 1];
            for (int i = i0; i < i1; i += 2) {
                const uint8_t b = src[i / 2];
                dst[i] = static_cast<float>(b & 0x0Fu) * sc + mn;
                if (i + 1 < i1) dst[i + 1] = static_cast<float>((b >> 4) & 0x0Fu) * sc + mn;
            }
        }
    }

    void store_swa(int swa_slot, int pos, const float* k, const float* v) {
        const int rpos = pos % swa_win;
        store(page(kSwa, rpos, swa_slot), rpos % kKvPageTokens, k, v);
    }

    void load_swa(int swa_slot, int pos, float* k, float* v) const {
        const int rpos = pos % swa_win;
        load(page_at(kSwa, rpos, swa_slot), rpos % kKvPageTokens, k, v);
    }

    void store_global(int glob_slot, int pos, const float* k, const float* v) {
        store(page(kGlob, pos, glob_slot), pos % kKvPageTokens, k, v);
    }

    void load_global(int glob_slot, int pos, float* k, float* v) const {
        load(page_at(kGlob, pos, glob_slot), pos % kKvPageTokens, k, v);
    }

    // The prompt-end checkpoint keeps the SWA ring only (the global rows stay): a copy of each ring page, and the same copy back.
    SwaImage swa_save() const {
        SwaImage img;
        for (int id : mem.blocks(kSwa)) img.push_back(blocks[static_cast<size_t>(id)]);
        return img;
    }
    void swa_restore(const SwaImage& img) {
        const std::vector<int>& ids = mem.blocks(kSwa);
        for (size_t i = 0; i < ids.size(); ++i) blocks[static_cast<size_t>(ids[i])] = i < img.size() ? img[i] : std::vector<Page>();
    }

private:
    [[noreturn]] static void die(const std::string& why) {
        std::fprintf(stderr, "[ink-kv] the K/V block table: %s\n", why.c_str());
        std::abort();
    }
    // The page of position pos for a write: the core table gives the block (on demand), the block gives the visit.
    Page& page(int table, int pos, int visit) {
        std::string why;
        if (!mem.ensure(table, static_cast<int64_t>(pos) + 1, &why)) die(why);
        const size_t id = static_cast<size_t>(mem.blocks(table)[static_cast<size_t>(pos / kKvPageTokens)]);
        if (id >= blocks.size()) blocks.resize(id + 1);
        std::vector<Page>& blk = blocks[id];
        if (blk.size() <= static_cast<size_t>(visit)) blk.resize(static_cast<size_t>(table == kSwa ? n_swa_visits : n_glob_visits));
        return blk[static_cast<size_t>(visit)];
    }
    const Page& page_at(int table, int pos, int visit) const {
        return blocks[static_cast<size_t>(mem.blocks(table)[static_cast<size_t>(pos / kKvPageTokens)])][static_cast<size_t>(visit)];
    }
    void store(Page& p, int off, const float* k, const float* v) {
        if (p.k.empty()) {
            p.k.resize(static_cast<size_t>(kKvPageTokens) * k_row_bytes());
            p.v.resize(static_cast<size_t>(kKvPageTokens) * v_row_bytes());
            if (k_scales_per_tok() > 0) p.ks.assign(static_cast<size_t>(kKvPageTokens) * k_scales_per_tok(), 1.0f);
            if (v_scales_per_tok() > 0) p.vs.assign(static_cast<size_t>(kKvPageTokens) * v_scales_per_tok(), 1.0f);
        }
        write_k_vec(p.k.data(), p.ks.empty() ? nullptr : p.ks.data(), off, k);
        write_v_vec(p.v.data(), p.vs.empty() ? nullptr : p.vs.data(), off, v);
    }
    void load(const Page& p, int off, float* k, float* v) const {
        read_k_vec(p.k.data(), p.ks.empty() ? nullptr : p.ks.data(), off, k);
        read_v_vec(p.v.data(), p.vs.empty() ? nullptr : p.vs.data(), off, v);
    }
};

}  // namespace ink2
