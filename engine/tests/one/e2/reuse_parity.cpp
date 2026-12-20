// reuse_parity.cpp - Generic 3-port-form replay and identity harness for KEEP-ONE (Ruling AL.3). ASD-STE100.
// Contains no family name. Exercises the real core (Slots, Commands, Step, Keep, ParkStore, SessionMem, MemImages)
// behind a counting model for each of the 3 port forms:
//   tag-image    : 8-byte checkpoint tag in model (ck[0..2] + marks) + save_inside + full-state ParkPort
//   whole-image  : full state image bytes per checkpoint + Keep::family_park_port (C2 form b)
//   paged-table  : SessionMem paged KV blocks + MemImages + Keep::bind_mem (C2 form a)

#include "one_serve_keep.hpp"
#include "one_serve_step.hpp"
#include "one_serve_slots.hpp"
#include "one_session_mem.hpp"
#include "one_proto.hpp"
#include "one_sample.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <unistd.h>

namespace sv = strata::one::serve;
namespace pr = strata::one::proto;

static const int kVocab = 128;

// SFINAE adapters so the exact same harness compiles on unmodified 34ce9c50 (Stage 1 RED) and after Stages 2-5.
template <class C, class = void> struct HasCkptSlots : std::false_type {};
template <class C> struct HasCkptSlots<C, std::void_t<decltype(std::declval<C&>().ckpt_slots)>> : std::true_type {};
template <class C> static void set_ckpt_slots(C& c, int v) { if constexpr (HasCkptSlots<C>::value) c.ckpt_slots = v; else (void)c, (void)v; }

template <class K, class = void> struct HasBindParkShare : std::false_type {};
template <class K> struct HasBindParkShare<K, std::void_t<decltype(std::declval<K&>().bind_park_share(0, 0ull))>> : std::true_type {};
template <class K> static bool try_bind_park_share(K& k, int keep_max, uint64_t budget_b) {
    if constexpr (HasBindParkShare<K>::value) { k.bind_park_share(keep_max, budget_b); return true; }
    else { (void)k; (void)keep_max; (void)budget_b; return false; }
}

static std::map<std::string, double> load_pair_file(const std::string& path) {
    std::map<std::string, double> m;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string k;
        double v = 0.0;
        if (ls >> k >> v) m[k] = v;
    }
    return m;
}
static double get_row(const std::map<std::string, double>& m, const std::string& k, double dflt = 0.0) {
    auto it = m.find(k);
    return it == m.end() ? dflt : it->second;
}

// ---- Generic counting model supporting all 3 port forms ----
enum class PortForm { kTagImage, kWholeImage, kPagedTable };

struct CountingModel {
    PortForm form = PortForm::kTagImage;
    int max_slots = 2;
    int64_t max_ctx = 131072;
    bool split_sensitive = false;   // identity test: alters last-token logit if prompt read was split across calls

    struct Check { int64_t pos = -1; bool shared = false; uint64_t used = 0; };
    struct SlotState {
        std::vector<int32_t> toks;
        Check ck[3];                 // tag-image form: ck[0]=prompt_end, ck[1]=prompt_len-1, ck[2]=pinned anchor
        std::vector<Check> mk;
        uint64_t mark_clock = 0;
        std::vector<std::pair<int64_t, uint64_t>> live_tags;
        int64_t last_pos = -1;
        bool pin_next = true;
        bool did_feed_mark = false;
        int in_n = 0;
        int64_t in_pos0 = 0;
        std::vector<std::pair<int64_t, bool>> in_marks;
        int read_splits = 0;
    };

    std::vector<SlotState> slots;
    std::vector<float> logits;
    strata_fam_state spec_row = {"state", 8, STRATA_FAM_RB_LENGTH, 1};
    strata_family fam{};
    uint64_t next_tag = 0;
    int read_calls = 0;
    int step_calls = 0;
    int save_calls = 0;
    int save_inside_calls = 0;
    int restore_calls = 0;

    void init(PortForm f, int n_slots, int64_t ctx) {
        form = f;
        max_slots = n_slots;
        max_ctx = ctx;
        slots.assign(static_cast<size_t>(n_slots), SlotState());
        spec_row = {"state", f == PortForm::kTagImage ? 8ull : 16ull, STRATA_FAM_RB_LENGTH, 1};
        std::memset(&fam, 0, sizeof(fam));
        fam.accepts = &cb_accepts;
        fam.open = &cb_open;
        fam.close = &cb_close;
        fam.spec = &cb_spec;
        fam.slot_open = &cb_slot_open;
        fam.slot_reset = &cb_slot_reset;
        fam.step = &cb_step;
        fam.commit = &cb_commit;
        fam.save = &cb_save;
        fam.restore = &cb_restore;
        if (f == PortForm::kTagImage) fam.save_inside = &cb_save_inside;
        fam.max_slots = n_slots;
        fam.max_ctx = ctx;
        fam.self = this;
    }

    static CountingModel* of(strata_family* f) { return static_cast<CountingModel*>(f->self); }
    static int cb_accepts(strata_family*, const strata_one_facts*, char*, size_t) { return 0; }
    static int cb_open(strata_family*, const strata_reader*, char*, size_t) { return 0; }
    static void cb_close(strata_family*) {}
    static const strata_fam_state* cb_spec(strata_family* f, int* n) {
        CountingModel* s = of(f);
        if (n) *n = 1;
        return &s->spec_row;
    }
    static int cb_slot_open(strata_family* f, int slot) {
        CountingModel* s = of(f);
        if (slot < 0 || slot >= s->max_slots) return -1;
        s->slots[static_cast<size_t>(slot)] = SlotState();
        return 0;
    }
    static void cb_slot_reset(strata_family* f, int slot) {
        CountingModel* s = of(f);
        if (slot >= 0 && slot < s->max_slots) s->slots[static_cast<size_t>(slot)] = SlotState();
    }
    static int cb_commit(strata_family*, int, int) { return 0; }

    static void add_mark(SlotState& x, int64_t at, bool shared) {
        if (at <= 0) return;
        for (Check& m : x.mk) {
            if (m.pos == at) { m.shared = m.shared || shared; m.used = ++x.mark_clock; return; }
        }
        if (x.mk.size() >= 4) {
            size_t v = 0;
            bool have_u = false;
            for (size_t i = 0; i < x.mk.size(); ++i) {
                if (!x.mk[i].shared) {
                    if (!have_u || x.mk[i].used < x.mk[v].used) { v = i; have_u = true; }
                } else if (!have_u && x.mk[i].used < x.mk[v].used) {
                    v = i;
                }
            }
            x.mk[v] = Check{at, shared, ++x.mark_clock};
        } else {
            x.mk.push_back(Check{at, shared, ++x.mark_clock});
        }
    }

    static int64_t restorable(const SlotState& x, int64_t limit) {
        const int64_t pos = static_cast<int64_t>(x.toks.size());
        int64_t best = -1;
        for (const Check& c : x.ck) if (c.pos >= 0 && c.pos <= limit && c.pos <= pos && c.pos > best) best = c.pos;
        for (const Check& c : x.mk) if (c.pos >= 0 && c.pos <= limit && c.pos <= pos && c.pos > best) best = c.pos;
        return best;
    }

    static uint64_t hash_prefix(const std::vector<int32_t>& t, size_t n) {
        uint64_t h = 14695981039346656037ull;
        for (size_t i = 0; i < n && i < t.size(); ++i) h = (h ^ static_cast<uint64_t>(t[i])) * 1099511628211ull;
        return h;
    }

    static uint64_t set_live_tag(CountingModel* s, SlotState& x, int64_t pos) {
        const uint64_t tag = ++s->next_tag;
        for (auto& kv : x.live_tags) if (kv.first == pos) { kv.second = tag; return tag; }
        x.live_tags.push_back({pos, tag});
        return tag;
    }

    static int cb_save(strata_family* f, int slot, int64_t pos, void* image) {
        CountingModel* s = of(f);
        if (slot < 0 || slot >= s->max_slots || image == nullptr) return -1;
        SlotState& x = s->slots[static_cast<size_t>(slot)];
        if (static_cast<int64_t>(x.toks.size()) != pos) return -1;
        ++s->save_calls;
        if (s->form == PortForm::kTagImage) {
            x.ck[0].pos = pos;
            if (pos > 0) add_mark(x, pos, false);
            if (x.did_feed_mark) {
                if (x.pin_next && x.ck[1].pos > 0) x.ck[2] = x.ck[1];
                x.did_feed_mark = false;
                x.pin_next = false;
            }
            const uint64_t tag = set_live_tag(s, x, pos);
            std::memcpy(image, &tag, 8);
            return 0;
        }
        // whole-image or paged-table: serialize position + content hash as the self-contained state image
        const uint64_t h = hash_prefix(x.toks, static_cast<size_t>(pos));
        std::memcpy(image, &pos, 8);
        std::memcpy(static_cast<uint8_t*>(image) + 8, &h, 8);
        return 0;
    }

    static int cb_save_inside(strata_family* f, int slot, int64_t pos0, int n, int64_t pos, void* image) {
        CountingModel* s = of(f);
        if (s->form != PortForm::kTagImage || slot < 0 || slot >= s->max_slots || image == nullptr) return -1;
        SlotState& x = s->slots[static_cast<size_t>(slot)];
        if (static_cast<int64_t>(x.toks.size()) != pos0) return -1;
        const bool at_end = (n >= 2 && pos == pos0 + n - 1);
        if (x.in_n != 0 && (x.in_n != n || x.in_pos0 != pos0)) { x.in_n = 0; x.in_marks.clear(); }
        if (!at_end) {
            if (pos <= pos0 || pos >= pos0 + n - 1) { x.in_n = 0; x.in_marks.clear(); return -1; }
            const bool sh = (pos0 == 0 && x.in_marks.empty());
            x.in_marks.push_back({pos, sh});
        }
        x.in_n = n;
        x.in_pos0 = pos0;
        ++s->save_inside_calls;
        const uint64_t tag = set_live_tag(s, x, pos);
        std::memcpy(image, &tag, 8);
        return 0;
    }

    static int cb_restore(strata_family* f, int slot, int64_t pos, const void* image) {
        CountingModel* s = of(f);
        if (slot < 0 || slot >= s->max_slots || image == nullptr) return -1;
        SlotState& x = s->slots[static_cast<size_t>(slot)];
        if (s->form == PortForm::kTagImage) {
            uint64_t tag = 0;
            std::memcpy(&tag, image, 8);
            bool ok_tag = false;
            for (const auto& kv : x.live_tags) if (kv.first == pos && kv.second == tag) { ok_tag = true; break; }
            if (!ok_tag || restorable(x, pos) != pos) return -1;
            x.toks.resize(static_cast<size_t>(pos));
            for (Check& c : x.ck) if (c.pos > pos) c.pos = -1;
            x.mk.erase(std::remove_if(x.mk.begin(), x.mk.end(), [pos](const Check& c) { return c.pos > pos; }), x.mk.end());
            x.live_tags.erase(std::remove_if(x.live_tags.begin(), x.live_tags.end(), [pos](const std::pair<int64_t, uint64_t>& kv) { return kv.first > pos; }), x.live_tags.end());
            x.pin_next = true;
            x.did_feed_mark = false;
            x.last_pos = pos;
            x.read_splits = 0;
            ++s->restore_calls;
            return 0;
        }
        int64_t ipos = -1;
        uint64_t ih = 0;
        std::memcpy(&ipos, image, 8);
        std::memcpy(&ih, static_cast<const uint8_t*>(image) + 8, 8);
        if (ipos != pos || pos < 0) return -1;
        if (static_cast<int64_t>(x.toks.size()) >= pos) {
            if (hash_prefix(x.toks, static_cast<size_t>(pos)) != ih) return -1;
            x.toks.resize(static_cast<size_t>(pos));
        } else {
            // whole-image unpark into an empty slot: resize placeholder state to pos (tokens are checked by Keep's prefix)
            x.toks.assign(static_cast<size_t>(pos), 0);
        }
        x.read_splits = 0;
        ++s->restore_calls;
        return 0;
    }

    static int cb_step(strata_family* f, const strata_fam_batch* b, strata_fam_out* out) {
        CountingModel* s = of(f);
        int n_want = 0;
        for (int i = 0; i < b->n; ++i) if (b->rows[i].want_logits != STRATA_FAM_WANT_NONE) ++n_want;
        s->logits.assign(static_cast<size_t>(n_want) * kVocab, -10.0f);
        int wi = 0;
        int i = 0;
        while (i < b->n) {
            const int slot = b->rows[i].slot;
            int j = i;
            while (j < b->n && b->rows[j].slot == slot) ++j;
            const int cnt = j - i;
            SlotState& x = s->slots[static_cast<size_t>(slot)];
            if (cnt > 1) {
                ++s->read_calls;
                ++x.read_splits;
                if (x.in_n != 0) {
                    if (b->rows[i].pos == 0) x.pin_next = true;
                    x.did_feed_mark = true;
                    std::sort(x.in_marks.begin(), x.in_marks.end());
                    for (const auto& mp : x.in_marks) add_mark(x, mp.first, mp.second);
                    x.ck[1].pos = b->rows[i].pos + cnt - 1;
                    x.in_n = 0;
                    x.in_marks.clear();
                }
            } else {
                ++s->step_calls;
            }
            for (int k = i; k < j; ++k) {
                x.toks.push_back(b->rows[k].tok);
                if (b->rows[k].want_logits != STRATA_FAM_WANT_NONE) {
                    uint32_t h = 2166136261u;
                    for (int32_t t : x.toks) h = (h ^ static_cast<uint32_t>(t)) * 16777619u;
                    const bool split_flag = s->split_sensitive && ((cnt == 1 && x.read_splits > 0) || (cnt > 1 && x.read_splits > 1));
                    if (split_flag) h ^= 0x5Au;
                    const int pick = 10 + static_cast<int>(h % 90u);
                    s->logits[static_cast<size_t>(wi) * kVocab + static_cast<size_t>(pick)] = 10.0f;
                    ++wi;
                    if (cnt == 1) x.read_splits = 0;
                }
            }
            x.last_pos = static_cast<int64_t>(x.toks.size());
            i = j;
        }
        std::memset(out, 0, sizeof(*out));
        out->logits = s->logits.data();
        out->n_logits = n_want;
        return 0;
    }

    // Full-state ParkPort for tag-image form (mirrors SlotParkedState)
    struct TagParked : sv::ParkedState {
        SlotState st;
        int whole_pos = 0;
        std::vector<int> cks;
        size_t bytes() const override { return 4096 + st.toks.size() * 4; }
        std::vector<int> checkpoints() const override { return cks; }
        std::unique_ptr<sv::ParkedState> clone() const { return std::unique_ptr<sv::ParkedState>(new TagParked(*this)); }
    };

    sv::ParkPort make_tag_park_port() {
        sv::ParkPort p;
        p.park_full_prefix = true;
        p.can_park = []() { return true; };
        p.layout_identity = []() { return std::string("tag-image;"); };
        p.park = [this](int slot, int n) -> std::unique_ptr<sv::ParkedState> {
            if (slot < 0 || slot >= max_slots || n <= 0) return nullptr;
            const SlotState& x = slots[static_cast<size_t>(slot)];
            const int cur = static_cast<int>(x.toks.size());
            if (cur <= 0 || n > cur) return nullptr;
            if (n < cur && restorable(x, n) != n) return nullptr;
            auto tp = std::make_unique<TagParked>();
            tp->st = x;
            tp->st.toks.resize(static_cast<size_t>(n));
            for (Check& c : tp->st.ck) if (c.pos > n) c.pos = -1;
            tp->st.mk.erase(std::remove_if(tp->st.mk.begin(), tp->st.mk.end(), [n](const Check& c) { return c.pos > n; }), tp->st.mk.end());
            tp->whole_pos = n;
            for (const Check& c : tp->st.ck) if (c.pos > 0 && c.pos < n) tp->cks.push_back(static_cast<int>(c.pos));
            for (const Check& c : tp->st.mk) if (c.pos > 0 && c.pos < n) tp->cks.push_back(static_cast<int>(c.pos));
            std::sort(tp->cks.rbegin(), tp->cks.rend());
            tp->cks.erase(std::unique(tp->cks.begin(), tp->cks.end()), tp->cks.end());
            return tp;
        };
        p.unpark = [this](int slot, int n, sv::ParkedState& st) -> bool {
            auto* tp = dynamic_cast<TagParked*>(&st);
            if (tp == nullptr || slot < 0 || slot >= max_slots || n <= 0 || n > tp->whole_pos) return false;
            SlotState& x = slots[static_cast<size_t>(slot)];
            x = tp->st;
            x.live_tags.clear();
            if (n < tp->whole_pos) {
                if (restorable(x, n) != n) return false;
                x.toks.resize(static_cast<size_t>(n));
                for (Check& c : x.ck) if (c.pos > n) c.pos = -1;
                x.mk.erase(std::remove_if(x.mk.begin(), x.mk.end(), [n](const Check& c) { return c.pos > n; }), x.mk.end());
            }
            // Refresh tags for all restored checkpoints so Keep's rebuilt checkpoint list can restore them
            for (const Check& c : x.ck) if (c.pos > 0 && c.pos <= n) (void) set_live_tag(this, x, c.pos);
            for (const Check& c : x.mk) if (c.pos > 0 && c.pos <= n) (void) set_live_tag(this, x, c.pos);
            x.pin_next = true;
            x.did_feed_mark = false;
            x.last_pos = n;
            return static_cast<int>(x.toks.size()) == n;
        };
        return p;
    }

    // Whole-image ParkPort for whole-image form (parks exact state at any position <= seq_pos)
    struct WholeParked : sv::ParkedState {
        std::vector<int32_t> toks;
        uint64_t h = 0;
        size_t bytes() const override { return 4096 + toks.size() * 4; }
        std::unique_ptr<sv::ParkedState> clone() const { return std::unique_ptr<sv::ParkedState>(new WholeParked(*this)); }
    };

    sv::ParkPort make_whole_park_port() {
        sv::ParkPort p;
        p.park_full_prefix = false;
        p.can_park = []() { return true; };
        p.layout_identity = []() { return std::string("whole-image;"); };
        p.park = [this](int slot, int n) -> std::unique_ptr<sv::ParkedState> {
            if (slot < 0 || slot >= max_slots || n <= 0) return nullptr;
            const SlotState& x = slots[static_cast<size_t>(slot)];
            if (static_cast<int>(x.toks.size()) < n) return nullptr;
            auto wp = std::make_unique<WholeParked>();
            wp->toks.assign(x.toks.begin(), x.toks.begin() + n);
            wp->h = hash_prefix(wp->toks, static_cast<size_t>(n));
            return wp;
        };
        p.unpark = [this](int slot, int n, sv::ParkedState& st) -> bool {
            auto* wp = dynamic_cast<WholeParked*>(&st);
            if (wp == nullptr || slot < 0 || slot >= max_slots || static_cast<int>(wp->toks.size()) != n) return false;
            SlotState& x = slots[static_cast<size_t>(slot)];
            x = SlotState();
            x.toks = wp->toks;
            x.last_pos = n;
            return true;
        };
        return p;
    }
};

struct TraceReq {
    int id = 0, http_n = 0, slot = 0, common = 0, prompt_len = 0, gen = 0, pin = 0, tail = 0, expect_reused = 0, measured = 0;
    std::string src;
    std::string source_kind;   /* STORED, DESIGN, or SELF (Ruling AQ.2) */
};

struct TraceFile {
    PortForm form = PortForm::kTagImage;
    std::string form_name;
    int slots = 2;
    int64_t max_ctx = 16384;
    int shared_len = 0;
    int64_t park_ram_mib = 0;
    int park_min = 0;
    std::vector<TraceReq> reqs;
};

static bool load_trace(const std::string& path, TraceFile& tf) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> f;
        size_t p = 0;
        while (p <= line.size()) {
            size_t q = line.find('|', p);
            if (q == std::string::npos) { f.push_back(line.substr(p)); break; }
            f.push_back(line.substr(p, q - p));
            p = q + 1;
        }
        if (f.empty()) continue;
        if (f[0] == "FORM" && f.size() >= 2) {
            tf.form_name = f[1];
            if (f[1] == "tag-image") tf.form = PortForm::kTagImage;
            else if (f[1] == "whole-image") tf.form = PortForm::kWholeImage;
            else if (f[1] == "paged-table") tf.form = PortForm::kPagedTable;
            else return false;
            for (size_t i = 2; i < f.size(); ++i) {
                size_t eq = f[i].find('=');
                if (eq == std::string::npos) continue;
                const std::string k = f[i].substr(0, eq), v = f[i].substr(eq + 1);
                if (k == "slots") tf.slots = std::atoi(v.c_str());
                else if (k == "max_ctx") tf.max_ctx = std::atoll(v.c_str());
                else if (k == "shared_len") tf.shared_len = std::atoi(v.c_str());
                else if (k == "park_ram_mib") tf.park_ram_mib = std::atoll(v.c_str());
                else if (k == "park_min") tf.park_min = std::atoi(v.c_str());
            }
        } else if (f[0] == "REQ" && f.size() >= 12) {
            TraceReq r;
            r.id = std::atoi(f[1].c_str());
            r.http_n = std::atoi(f[2].c_str());
            r.slot = std::atoi(f[3].c_str());
            r.src = f[4];
            r.common = std::atoi(f[5].c_str());
            r.prompt_len = std::atoi(f[6].c_str());
            r.gen = std::atoi(f[7].c_str());
            r.pin = std::atoi(f[8].c_str());
            r.tail = std::atoi(f[9].c_str());
            r.expect_reused = std::atoi(f[10].c_str());
            r.measured = std::atoi(f[11].c_str());
            if (f.size() >= 13) {
                const size_t col = f[12].find(':');
                r.source_kind = (col == std::string::npos) ? f[12] : f[12].substr(0, col);
            } else {
                r.source_kind = "STORED";
            }
            tf.reqs.push_back(r);
        }
    }
    return !tf.reqs.empty();
}

static std::vector<int32_t> extend_toks(const std::vector<int32_t>& base, int target_len, int salt) {
    std::vector<int32_t> v = base;
    if (static_cast<int>(v.size()) > target_len) v.resize(static_cast<size_t>(target_len));
    while (static_cast<int>(v.size()) < target_len) {
        const int idx = static_cast<int>(v.size());
        v.push_back(20 + ((idx * 7 + salt * 19) % 97));
    }
    return v;
}

struct ReqCounts {
    int id = 0;
    int rung_saves = 0;
    int ckpt_saves = 0;
    int restores = 0;
    int parks = 0;
    int unparks = 0;
    int reused_tokens = 0;
};

static std::string derive_counts_path(const std::string& trace_path) {
    const size_t sl = trace_path.find_last_of('/');
    const std::string dir = (sl == std::string::npos) ? "" : trace_path.substr(0, sl + 1);
    const std::string base = (sl == std::string::npos) ? trace_path : trace_path.substr(sl + 1);
    if (base.rfind("form_", 0) == 0) return dir + "counts_" + base.substr(5);
    return trace_path + ".counts.tsv";
}

static bool load_counts(const std::string& path, std::vector<ReqCounts>& out) {
    out.clear();
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> f;
        size_t p = 0;
        while (p <= line.size()) {
            size_t q = line.find('|', p);
            if (q == std::string::npos) { f.push_back(line.substr(p)); break; }
            f.push_back(line.substr(p, q - p));
            p = q + 1;
        }
        if (f.size() >= 8 && f[0] == "CNT") {
            ReqCounts c;
            c.id = std::atoi(f[1].c_str());
            c.rung_saves = std::atoi(f[2].c_str());
            c.ckpt_saves = std::atoi(f[3].c_str());
            c.restores = std::atoi(f[4].c_str());
            c.parks = std::atoi(f[5].c_str());
            c.unparks = std::atoi(f[6].c_str());
            c.reused_tokens = std::atoi(f[7].c_str());
            out.push_back(c);
        }
    }
    return !out.empty();
}

static int run_replay(const std::string& trace_path, const std::string& pair_path, bool force_park_off = false, bool dump_counts = false) {
    TraceFile tf;
    if (!load_trace(trace_path, tf)) { std::fprintf(stderr, "FAIL: cannot load %s\n", trace_path.c_str()); return 1; }
    const auto rows = load_pair_file(pair_path);

    CountingModel cm;
    cm.init(tf.form, tf.slots, tf.max_ctx);
    strata_family* fp = &cm.fam;

    std::FILE* out = std::tmpfile();
    std::FILE* log = std::tmpfile();
    sv::Slots slots(tf.slots, 20261121u);
    sv::Commands cmd(slots, fp, out, log, static_cast<int>(tf.max_ctx));

    sv::StepConfig sc;
    sc.vocab = kVocab;
    sc.hidden = 64;
    sc.max_ctx = static_cast<int>(tf.max_ctx);
    sc.chunk = static_cast<int>(get_row(rows, "pair.serve.read_chunk", 512));
    sc.read_slot_rows = static_cast<int>(get_row(rows, "pair.serve.read_slot_rows", 0));
    sc.stop_ids = {1};
    sv::Step step(fp, out, log, sc);
    sv::Keep keep(slots, fp, out, log);

    sv::KeepConfig kc;
    kc.ckpt_min_prompt = static_cast<int>(get_row(rows, "pair.keep.ckpt_min_prompt", 0));
    set_ckpt_slots(kc, static_cast<int>(get_row(rows, "pair.keep.ckpt_slots", 1)));
    kc.pfx_step = static_cast<int>(get_row(rows, "pair.keep.pfx_step", 0));
    kc.pfx_rungs = static_cast<int>(get_row(rows, "pair.keep.pfx_rungs", 0));
    kc.pfx_tail = static_cast<int>(get_row(rows, "pair.keep.pfx_tail", 0));
    kc.pfx_floor = static_cast<int>(get_row(rows, "pair.keep.pfx_floor", 0));
    std::string why;
    if (!keep.init(kc, &why)) { std::fprintf(stderr, "FAIL keep.init: %s\n", why.c_str()); return 1; }

    strata::one::SessionMem mem;
    strata::one::MemImages imgs;
    const int pfx_keep_max = static_cast<int>(get_row(rows, "pair.keep.pfx_keep_max", 0));
    const uint64_t pfx_budget_b = static_cast<uint64_t>(get_row(rows, "pair.keep.pfx_budget_mib", 0) * 1048576.0);
    ReqCounts* cur_counts = nullptr;
    bool in_share_call = false;
    auto wrap_share = [&]() {
        if (keep.share.keep) {
            auto orig = keep.share.keep;
            keep.share.keep = [orig, &cur_counts, &in_share_call](int slot, const int32_t* tok, int64_t n) -> int64_t {
                in_share_call = true;
                const int64_t r = orig(slot, tok, n);
                in_share_call = false;
                if (r > 0 && cur_counts != nullptr) ++cur_counts->rung_saves;
                return r;
            };
        }
        if (keep.share.adopt) {
            auto orig = keep.share.adopt;
            keep.share.adopt = [orig, &cur_counts, &in_share_call](int slot, const int32_t* prompt, size_t np) -> int64_t {
                in_share_call = true;
                const int64_t r = orig(slot, prompt, np);
                in_share_call = false;
                if (r > 0 && cur_counts != nullptr) ++cur_counts->restores;
                return r;
            };
        }
        if (keep.share.adopt_over) {
            auto orig = keep.share.adopt_over;
            keep.share.adopt_over = [orig, &cur_counts, &in_share_call](int slot, const int32_t* prompt, size_t np) -> int64_t {
                in_share_call = true;
                const int64_t r = orig(slot, prompt, np);
                in_share_call = false;
                if (r > 0 && cur_counts != nullptr) ++cur_counts->restores;
                return r;
            };
        }
    };

    if (tf.form == PortForm::kPagedTable) {
        strata::one::SessionMem::Cfg mc;
        mc.align = static_cast<int>(get_row(rows, "pair.kv.align_tokens", 256));
        for (int f = 0; f < 4; ++f) mc.pos_b[f] = 16;
        mc.max_slots = tf.slots;
        mc.room_b = int64_t(64) << 20;
        mc.fmt = 0;
        mc.dev_fmt = -1;
        mc.min_ctx = 0;
        mc.prefix_on = (kc.pfx_step > 0);
        mc.pfx_floor = static_cast<int>(get_row(rows, "pair.keep.pfx_floor", 0));
        mc.pfx_tail = std::max(1, kc.pfx_tail);
        mc.pfx_keep_max = std::max(1, pfx_keep_max > 0 ? pfx_keep_max : 4);
        mc.pfx_budget_b = pfx_budget_b > 0 ? pfx_budget_b : (uint64_t(48) << 20);
        mc.engine = "one";
        imgs.bind(&mc, fp, keep.image_bytes());
        if (!mem.init(mc, &why)) { std::fprintf(stderr, "FAIL mem.init: %s\n", why.c_str()); return 1; }
        for (int s = 0; s < tf.slots; ++s) if (!mem.open_slot(s, tf.max_ctx, &why)) return 1;
        keep.bind_mem(mem, tf.max_ctx);
        wrap_share();
        step.mem = &mem;
        step.copy_block = [](int, int) { return true; };
        step.hooks.read_take = [&keep, &slots](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
    } else {
        sv::ParkConfig pc;
        const int64_t pair_ram_mib = static_cast<int64_t>(get_row(rows, "pair.park.ram_mib", 0));
        const int pair_min_tok = static_cast<int>(get_row(rows, "pair.park.min_tokens", 1));
        pc.ram_bytes = force_park_off ? 0 : (pair_ram_mib > 0 ? pair_ram_mib : tf.park_ram_mib) * 1048576ll;
        pc.min_tokens = std::max(1, pair_min_tok > 0 ? pair_min_tok : tf.park_min);
        pc.identity = [&tf]() { return tf.form_name + ";"; };
        sv::ParkPort pp = (tf.form == PortForm::kTagImage) ? cm.make_tag_park_port() : cm.make_whole_park_port();
        auto orig_park = pp.park;
        auto orig_unpark = pp.unpark;
        pp.park = [orig_park, &cur_counts, &in_share_call](int slot, int n) -> std::unique_ptr<sv::ParkedState> {
            std::unique_ptr<sv::ParkedState> r = orig_park ? orig_park(slot, n) : nullptr;
            if (r && cur_counts != nullptr && !in_share_call) ++cur_counts->parks;
            return r;
        };
        pp.unpark = [orig_unpark, &cur_counts, &in_share_call](int slot, int n, sv::ParkedState& st) -> bool {
            const bool ok = orig_unpark ? orig_unpark(slot, n, st) : false;
            if (ok && cur_counts != nullptr && !in_share_call) ++cur_counts->unparks;
            return ok;
        };
        /* Ruling AN.2 item 4: always bind the family ParkPort; ram_bytes == 0 keeps park.on() == false while shared starts remain active via pfx rows. */
        (void) keep.park.start(pp, pc, nullptr, log);
        if (kc.pfx_step > 0 || pfx_keep_max > 0) {
            const int km = pfx_keep_max > 0 ? pfx_keep_max : std::max(1, kc.pfx_rungs);
            const uint64_t kb = pfx_budget_b > 0 ? pfx_budget_b : (uint64_t(2048) << 20);
            (void) try_bind_park_share(keep, km, kb);
            wrap_share();
            if (kc.pfx_step > 0) {
                step.hooks.read_take = [&keep, &slots](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
            }
        }
    }

    cmd.hooks.reuse = [&keep](sv::Req& r) { return keep.reuse(r); };
    cmd.hooks.started = [&keep](sv::Req& r, int u) { keep.started(r, u); };
    step.hooks.ckpt_save = [&keep](sv::Req& r) { return keep.ckpt_save(r); };
    step.hooks.ckpt_save_inside = [&keep](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
    step.hooks.read_fed = [&keep](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };
    step.hooks.poisoned = [&keep](sv::Req& r) { keep.poisoned(r); };

    const std::vector<int32_t> shared_pfx = extend_toks({}, tf.shared_len, 1);
    std::map<int, std::vector<int32_t>> prompts_by_id;
    std::map<int, std::vector<int32_t>> convs_by_id;

    int tracked = 0, passed = 0, zero_fails = 0;
    int src_stored = 0, src_design = 0, src_self = 0;
    int64_t got_read_sum = 0, exp_read_sum = 0;
    int64_t meas_reused = 0, meas_read = 0;
    std::vector<ReqCounts> got_counts;

    for (const TraceReq& tr : tf.reqs) {
        std::vector<int32_t> base;
        if (tr.src == "S") {
            base.assign(shared_pfx.begin(), shared_pfx.begin() + std::min<int>(tr.common, static_cast<int>(shared_pfx.size())));
        } else if (tr.src == "N") {
            base.clear();
        } else if (!tr.src.empty() && tr.src[0] == 'P') {
            const int pid = std::atoi(tr.src.c_str() + 1);
            const auto& prev = prompts_by_id[pid];
            base.assign(prev.begin(), prev.begin() + std::min<int>(tr.common, static_cast<int>(prev.size())));
        } else if (!tr.src.empty() && tr.src[0] == 'G') {
            const int gid = std::atoi(tr.src.c_str() + 1);
            const auto& prev = convs_by_id[gid];
            base.assign(prev.begin(), prev.begin() + std::min<int>(tr.common, static_cast<int>(prev.size())));
        } else if (!tr.src.empty() && tr.src[0] == 'C') {
            const int cs = std::atoi(tr.src.c_str() + 1);
            const auto& cp = slots[cs].cached_prefix;
            base.assign(cp.begin(), cp.begin() + std::min<int>(tr.common, static_cast<int>(cp.size())));
        }
        const std::vector<int32_t> prompt = extend_toks(base, tr.prompt_len, 100 + tr.id);
        prompts_by_id[tr.id] = prompt;

        std::ostringstream oss;
        if (tf.slots > 1) oss << "BGEN " << tr.slot << " " << tr.gen;
        else oss << "GEN " << tr.gen;
        if (tr.pin > 0) oss << " pin=" << tr.pin;
        if (tr.tail > 0) oss << " tail=" << tr.tail;
        oss << " ";
        for (size_t i = 0; i < prompt.size(); ++i) { if (i) oss << ','; oss << prompt[i]; }

        ReqCounts rc_req;
        rc_req.id = tr.id;
        cur_counts = &rc_req;
        const int save0 = cm.save_calls + cm.save_inside_calls;
        const int res0 = cm.restore_calls;

        if (!cmd.handle(oss.str())) { cur_counts = nullptr; std::fprintf(stderr, "FAIL cmd.handle req %d\n", tr.id); return 1; }
        int guard = 0;
        while (slots[tr.slot].active && ++guard < 8000) {
            int sole = -1;
            const int na = slots.count_active(&sole);
            keep.first_step(slots, na, sole);
            if (step.run_pass(slots, na) != 0) { cur_counts = nullptr; std::fprintf(stderr, "FAIL run_pass req %d\n", tr.id); return 1; }
        }
        const int got = slots[tr.slot].reused_tokens;
        rc_req.ckpt_saves = (cm.save_calls + cm.save_inside_calls) - save0;
        rc_req.restores += (cm.restore_calls - res0);
        rc_req.reused_tokens = got;
        cur_counts = nullptr;
        got_counts.push_back(rc_req);
        convs_by_id[tr.id] = slots[tr.slot].cached_prefix;
        if (tr.http_n > 0) {
            ++tracked;
            if (tr.source_kind == "STORED") ++src_stored;
            else if (tr.source_kind == "DESIGN") ++src_design;
            else if (tr.source_kind == "SELF") ++src_self;
            got_read_sum += (tr.prompt_len - got);
            exp_read_sum += (tr.prompt_len - tr.expect_reused);
            if (tr.measured) { meas_reused += got; meas_read += (tr.prompt_len - got); }
            const bool zero_fail = (tr.expect_reused > 0 && got == 0);
            if (zero_fail) ++zero_fails;
            const int target = force_park_off ? std::min(tr.expect_reused, tf.shared_len > 0 ? tf.shared_len : tr.expect_reused) : tr.expect_reused;
            if (!zero_fail && got >= target - 1) {
                ++passed;
            } else {
                std::fprintf(stderr, "MISMATCH [%s%s] req=%d http=%d prompt=%d expect=%d got=%d\n",
                             tf.form_name.c_str(), force_park_off ? ":park-off" : "", tr.id, tr.http_n, tr.prompt_len, target, got);
            }
        }
    }

    const bool park_was_off = !keep.park.on();
    const size_t shared_kept = keep.park.shared_count();
    std::fclose(out);
    std::fclose(log);

    ReqCounts tot;
    for (const ReqCounts& c : got_counts) {
        tot.rung_saves += c.rung_saves;
        tot.ckpt_saves += c.ckpt_saves;
        tot.restores += c.restores;
        tot.parks += c.parks;
        tot.unparks += c.unparks;
        tot.reused_tokens += c.reused_tokens;
    }

    if (dump_counts && !force_park_off) {
        std::printf("DUMP_COUNTS [%s] (%zu requests)\n", tf.form_name.c_str(), got_counts.size());
        for (const ReqCounts& c : got_counts) {
            std::printf("CNT|%d|%d|%d|%d|%d|%d|%d\n", c.id, c.rung_saves, c.ckpt_saves, c.restores, c.parks, c.unparks, c.reused_tokens);
        }
    }

    int count_fails = 0;
    if (!force_park_off && !dump_counts) {
        const std::string cpath = derive_counts_path(trace_path);
        std::vector<ReqCounts> exp_counts;
        if (!load_counts(cpath, exp_counts)) {
            std::fprintf(stderr, "COUNT-MISMATCH [%s]: cannot load expected counts record %s\n", tf.form_name.c_str(), cpath.c_str());
            ++count_fails;
        } else if (exp_counts.size() != got_counts.size()) {
            std::fprintf(stderr, "COUNT-MISMATCH [%s]: count rows %zu != %zu (%s)\n",
                         tf.form_name.c_str(), got_counts.size(), exp_counts.size(), cpath.c_str());
            ++count_fails;
        } else {
            for (size_t k = 0; k < got_counts.size(); ++k) {
                const ReqCounts& g = got_counts[k];
                const ReqCounts& e = exp_counts[k];
                if (g.id != e.id || g.rung_saves != e.rung_saves || g.ckpt_saves != e.ckpt_saves ||
                    g.restores != e.restores || g.parks != e.parks || g.unparks != e.unparks ||
                    g.reused_tokens != e.reused_tokens) {
                    std::fprintf(stderr,
                                 "COUNT-MISMATCH [%s] req=%d (expect id=%d): rung_saves=%d(expect %d) ckpt_saves=%d(expect %d) restores=%d(expect %d) parks=%d(expect %d) unparks=%d(expect %d) reused_tokens=%d(expect %d)\n",
                                 tf.form_name.c_str(), g.id, e.id,
                                 g.rung_saves, e.rung_saves, g.ckpt_saves, e.ckpt_saves,
                                 g.restores, e.restores, g.parks, e.parks, g.unparks, e.unparks,
                                 g.reused_tokens, e.reused_tokens);
                    ++count_fails;
                }
            }
        }
    }

    const bool sum_ok = force_park_off ? (zero_fails == 0) : (got_read_sum <= exp_read_sum + tracked);
    const bool all_ok = (passed == tracked && zero_fails == 0 && sum_ok && count_fails == 0 && (!force_park_off || (park_was_off && shared_kept > 0)));
    if (force_park_off) {
        std::printf("REPLAY [%s:park-off]: %d of %d passed (zero_fails=%d, read_sum=%lld, ref_park_on=%lld+%d, meas_reused=%lld, meas_read=%lld, counts rung=%d ckpt=%d restore=%d park=%d unpark=%d reused=%d, sources STORED=%d DESIGN=%d SELF=%d, %s) -> %s\n",
                    tf.form_name.c_str(), passed, tracked, zero_fails,
                    static_cast<long long>(got_read_sum), static_cast<long long>(exp_read_sum), tracked,
                    static_cast<long long>(meas_reused), static_cast<long long>(meas_read),
                    tot.rung_saves, tot.ckpt_saves, tot.restores, tot.parks, tot.unparks, tot.reused_tokens,
                    src_stored, src_design, src_self,
                    park_was_off ? "park_on=0" : "park_on=1",
                    all_ok ? "PASS" : "FAIL");
    } else {
        std::printf("REPLAY [%s]: %d of %d passed (zero_fails=%d, read_sum=%lld <= %lld+%d, meas_reused=%lld, meas_read=%lld, counts rung=%d ckpt=%d restore=%d park=%d unpark=%d reused=%d count_fails=%d, sources STORED=%d DESIGN=%d SELF=%d) -> %s\n",
                    tf.form_name.c_str(), passed, tracked, zero_fails,
                    static_cast<long long>(got_read_sum), static_cast<long long>(exp_read_sum), tracked,
                    static_cast<long long>(meas_reused), static_cast<long long>(meas_read),
                    tot.rung_saves, tot.ckpt_saves, tot.restores, tot.parks, tot.unparks, tot.reused_tokens, count_fails,
                    src_stored, src_design, src_self,
                    all_ok ? "PASS" : "FAIL");
    }
    return all_ok ? 0 : 1;
}

/* Ruling AN.2 item 5: cancel in the middle of a read, then the earlier prompt comes again.
 * Uses real Keep, Slots, Commands, and Step behind the port form (zero family names). */
static int run_cancel_mid_read(const std::string& trace_path, const std::string& pair_path) {
    TraceFile tf;
    if (!load_trace(trace_path, tf)) return 1;
    const auto rows = load_pair_file(pair_path);
    const int ckpt_min = static_cast<int>(get_row(rows, "pair.keep.ckpt_min_prompt", 0));
    if (ckpt_min <= 0) return 0;   /* checkpoint off in pair file */
    const int ckpt_slots = std::max(1, static_cast<int>(get_row(rows, "pair.keep.ckpt_slots", 1)));

    CountingModel cm;
    cm.init(tf.form, 1, 8192);
    strata_family* fp = &cm.fam;
    std::FILE* out = std::tmpfile();
    std::FILE* log = std::tmpfile();
    sv::Slots slots(1, 20261121u);
    sv::Commands cmd(slots, fp, out, log, 8192);

    sv::StepConfig sc;
    sc.vocab = kVocab;
    sc.hidden = 64;
    sc.max_ctx = 8192;
    sc.chunk = 256;   /* multi-chunk read so cancel fires strictly mid-read */
    sc.stop_ids = {1};
    sv::Step step(fp, out, log, sc);
    sv::Keep keep(slots, fp, out, log);

    sv::KeepConfig kc;
    kc.ckpt_min_prompt = ckpt_min;
    set_ckpt_slots(kc, ckpt_slots);
    std::string why;
    if (!keep.init(kc, &why)) { std::fclose(out); std::fclose(log); return 1; }

    strata::one::SessionMem mem;
    strata::one::MemImages imgs;
    if (tf.form == PortForm::kPagedTable) {
        strata::one::SessionMem::Cfg mc;
        mc.align = 256;
        for (int f = 0; f < 4; ++f) mc.pos_b[f] = 16;
        mc.max_slots = 1;
        mc.room_b = int64_t(16) << 20;
        mc.engine = "one";
        imgs.bind(&mc, fp, keep.image_bytes());
        if (!mem.init(mc, &why) || !mem.open_slot(0, 8192, &why)) { std::fclose(out); std::fclose(log); return 1; }
        keep.bind_mem(mem, 8192);
        step.mem = &mem;
        step.copy_block = [](int, int) { return true; };
    }
    cmd.hooks.reuse = [&keep](sv::Req& r) { return keep.reuse(r); };
    cmd.hooks.started = [&keep](sv::Req& r, int u) { keep.started(r, u); };
    step.hooks.ckpt_save = [&keep](sv::Req& r) { return keep.ckpt_save(r); };
    step.hooks.ckpt_save_inside = [&keep](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
    step.hooks.read_fed = [&keep](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };
    step.hooks.poisoned = [&keep](sv::Req& r) { keep.poisoned(r); };

    auto run_gen = [&](const std::vector<int32_t>& prompt, int gen, int cancel_after_steps) -> int {
        std::ostringstream oss;
        oss << "GEN " << gen << " ";
        for (size_t i = 0; i < prompt.size(); ++i) { if (i) oss << ','; oss << prompt[i]; }
        if (!cmd.handle(oss.str())) return -1;
        int steps = 0;
        while (slots[0].active && steps < 4000) {
            int sole = -1;
            const int na = slots.count_active(&sole);
            keep.first_step(slots, na, sole);
            if (step.run_pass(slots, na) != 0) return -1;
            ++steps;
            if (cancel_after_steps > 0 && steps == cancel_after_steps && slots[0].reading()) {
                cmd.handle("STOP");
                cmd.cancel_pass([&](sv::Req& r, const char* w) { step.finish(r, w); });
                break;
            }
        }
        return slots[0].reused_tokens;
    };

    /* Subcase 1: prompt A finishes (600 + 20 gen = 620), prompt B starts from A (or full_match 620), cancelled mid-read, then prompt C returns to A. */
    const std::vector<int32_t> pA = extend_toks({}, 600, 11);
    if (run_gen(pA, 20, 0) != 0) { std::fclose(out); std::fclose(log); return 1; }
    const std::vector<int32_t> conv_after_A = slots[0].cached_prefix;   /* 620 tokens */
    const std::vector<int32_t> pB = extend_toks(conv_after_A, 1500, 22);
    const int rB = run_gen(pB, 10, 1);   /* full_match 620, read 1 chunk (256 toks), STOP mid-read */
    const std::vector<int32_t> pC = extend_toks(pA, 700, 33);   /* earlier prompt A + new turn */
    const int rC = run_gen(pC, 5, 0);
    const int expC = (ckpt_slots > 1) ? 600 : 599;
    bool ok = (rB == static_cast<int>(conv_after_A.size()) && rC >= expC);

    /* Subcase 2 (multi-checkpoint): continuation from full_match cancelled mid-read preserves full conversation before cancelled read (ds4_main.cpp:1693). */
    int rD = 0;
    if (ok && ckpt_slots > 1) {
        const std::vector<int32_t> conv_after_C = slots[0].cached_prefix;   /* 705 tokens */
        const std::vector<int32_t> pB2 = extend_toks(conv_after_C, 1600, 44);
        const int rB2 = run_gen(pB2, 10, 1);   /* full_match 705, read 256 toks, STOP mid-read */
        const std::vector<int32_t> pD = extend_toks(conv_after_C, 800, 55);   /* continues conv_after_C */
        rD = run_gen(pD, 5, 0);
        ok = ok && (rB2 == static_cast<int>(conv_after_C.size()) && rD == static_cast<int>(conv_after_C.size()));
    }
    std::fclose(out);
    std::fclose(log);
    std::printf("CANCEL-MID-READ [%s]: rB=%d rC=%d (expect>=%d) rD=%d -> %s\n",
                tf.form_name.c_str(), rB, rC, expC, rD, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/* Ruling AL.4 stage 5: identity case for each port form.
 * One standalone conversation produces identical token rows with checkpoint + shared-start rows ON vs OFF.
 * For tag-image (save_inside), also verifies single-pass read (read_splits == 1) with no tail-window split. */
static int run_identity(const std::string& trace_path, const std::string& pair_path) {
    TraceFile tf;
    if (!load_trace(trace_path, tf)) return 1;
    const auto rows = load_pair_file(pair_path);

    auto run_one = [&](bool rows_on, std::vector<int32_t>& gen_out, int& splits_out) -> bool {
        CountingModel cm;
        cm.init(tf.form, 1, 8192);
        cm.split_sensitive = (tf.form == PortForm::kTagImage);
        strata_family* fp = &cm.fam;
        std::FILE* out = std::tmpfile();
        std::FILE* log = std::tmpfile();
        sv::Slots slots(1, 20261121u);
        sv::Commands cmd(slots, fp, out, log, 8192);

        sv::StepConfig sc;
        sc.vocab = kVocab;
        sc.hidden = 64;
        sc.max_ctx = 8192;
        sc.chunk = std::max(2048, static_cast<int>(get_row(rows, "pair.serve.read_chunk", 2048)));
        sc.stop_ids = {1};
        sv::Step step(fp, out, log, sc);
        sv::Keep keep(slots, fp, out, log);

        sv::KeepConfig kc;
        if (rows_on) {
            kc.ckpt_min_prompt = static_cast<int>(get_row(rows, "pair.keep.ckpt_min_prompt", 0));
            set_ckpt_slots(kc, static_cast<int>(get_row(rows, "pair.keep.ckpt_slots", 1)));
            kc.pfx_step = static_cast<int>(get_row(rows, "pair.keep.pfx_step", 0));
            kc.pfx_rungs = static_cast<int>(get_row(rows, "pair.keep.pfx_rungs", 0));
            kc.pfx_tail = static_cast<int>(get_row(rows, "pair.keep.pfx_tail", 0));
            kc.pfx_floor = static_cast<int>(get_row(rows, "pair.keep.pfx_floor", 0));
        }
        std::string why;
        if (!keep.init(kc, &why)) { std::fclose(out); std::fclose(log); return false; }

        strata::one::SessionMem mem;
        strata::one::MemImages imgs;
        const int pfx_keep_max = rows_on ? static_cast<int>(get_row(rows, "pair.keep.pfx_keep_max", 0)) : 0;
        const uint64_t pfx_budget_b = rows_on ? static_cast<uint64_t>(get_row(rows, "pair.keep.pfx_budget_mib", 0) * 1048576.0) : 0;

        if (tf.form == PortForm::kPagedTable) {
            strata::one::SessionMem::Cfg mc;
            mc.align = static_cast<int>(get_row(rows, "pair.kv.align_tokens", 256));
            for (int f = 0; f < 4; ++f) mc.pos_b[f] = 16;
            mc.max_slots = 1;
            mc.room_b = int64_t(16) << 20;
            mc.prefix_on = rows_on && (kc.pfx_step > 0);
            mc.pfx_floor = kc.pfx_floor;
            mc.pfx_tail = std::max(1, kc.pfx_tail);
            mc.pfx_keep_max = std::max(1, pfx_keep_max > 0 ? pfx_keep_max : 4);
            mc.pfx_budget_b = pfx_budget_b > 0 ? pfx_budget_b : (uint64_t(48) << 20);
            mc.engine = "one";
            imgs.bind(&mc, fp, keep.image_bytes());
            if (!mem.init(mc, &why) || !mem.open_slot(0, 8192, &why)) { std::fclose(out); std::fclose(log); return false; }
            keep.bind_mem(mem, 8192);
            step.mem = &mem;
            step.copy_block = [](int, int) { return true; };
            if (rows_on && kc.pfx_step > 0)
                step.hooks.read_take = [&keep, &slots](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
        } else if (rows_on) {
            sv::ParkConfig pc;
            const int64_t pair_ram_mib = static_cast<int64_t>(get_row(rows, "pair.park.ram_mib", 0));
            pc.ram_bytes = pair_ram_mib * 1048576ll;
            pc.min_tokens = std::max(1, static_cast<int>(get_row(rows, "pair.park.min_tokens", 1)));
            pc.identity = [&tf]() { return tf.form_name + ";"; };
            const sv::ParkPort pp = (tf.form == PortForm::kTagImage) ? cm.make_tag_park_port() : cm.make_whole_park_port();
            (void) keep.park.start(pp, pc, nullptr, log);
            if (kc.pfx_step > 0 || pfx_keep_max > 0) {
                const int km = pfx_keep_max > 0 ? pfx_keep_max : std::max(1, kc.pfx_rungs);
                const uint64_t kb = pfx_budget_b > 0 ? pfx_budget_b : (uint64_t(2048) << 20);
                (void) try_bind_park_share(keep, km, kb);
                if (kc.pfx_step > 0)
                    step.hooks.read_take = [&keep, &slots](sv::Req& r, int take) { return keep.limit_take(r, take, slots.count_active()); };
            }
        }

        cmd.hooks.reuse = [&keep](sv::Req& r) { return keep.reuse(r); };
        cmd.hooks.started = [&keep](sv::Req& r, int u) { keep.started(r, u); };
        step.hooks.ckpt_save = [&keep](sv::Req& r) { return keep.ckpt_save(r); };
        step.hooks.ckpt_save_inside = [&keep](sv::Req& r, int n) { return keep.ckpt_save_inside(r, n); };
        step.hooks.read_fed = [&keep](sv::Req& r, int fed, int na) { keep.read_fed(r, fed, na); };
        step.hooks.poisoned = [&keep](sv::Req& r) { keep.poisoned(r); };

        const std::vector<int32_t> prompt = extend_toks({}, 1024, 777);
        std::ostringstream oss;
        oss << "GEN 32";
        if (rows_on && tf.form == PortForm::kTagImage) oss << " shared=512 tail=768 marks=512,768";
        oss << " ";
        for (size_t i = 0; i < prompt.size(); ++i) { if (i) oss << ','; oss << prompt[i]; }
        if (!cmd.handle(oss.str())) { std::fclose(out); std::fclose(log); return false; }
        int guard = 0;
        while (slots[0].active && ++guard < 4000) {
            int sole = -1;
            const int na = slots.count_active(&sole);
            keep.first_step(slots, na, sole);
            if (step.run_pass(slots, na) != 0) { std::fclose(out); std::fclose(log); return false; }
        }
        gen_out = slots[0].gen_ids;
        splits_out = cm.read_calls;
        std::fclose(out);
        std::fclose(log);
        return gen_out.size() == 32;
    };

    std::vector<int32_t> gen_off, gen_on;
    int sp_off = 0, sp_on = 0;
    const bool ok_off = run_one(false, gen_off, sp_off);
    const bool ok_on = run_one(true, gen_on, sp_on);
    const bool single_pass_ok = (tf.form != PortForm::kTagImage) || (sp_on == 1 && sp_off == 1);
    const bool ok = ok_off && ok_on && (gen_off == gen_on) && single_pass_ok;
    std::printf("IDENTITY [%s]: tokens=%zu equal=%d read_splits(off=%d,on=%d) -> %s\n",
                tf.form_name.c_str(), gen_on.size(), (gen_off == gen_on) ? 1 : 0, sp_off, sp_on, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    const int sr[strata::one::sample::kServeRowN] = {128, 67, 96, 32, 4, 24, 10, 64, 64};
    strata::one::sample::serve_rows_set(sr);

    bool dump_counts = false;
    int arg0 = 1;
    if (argc >= 2 && std::strcmp(argv[1], "--dump-counts") == 0) {
        dump_counts = true;
        arg0 = 2;
    }
    if (argc - arg0 < 2 || ((argc - arg0) % 2) != 0) {
        std::fprintf(stderr, "usage: reuse_parity [--dump-counts] <trace1.tsv> <pair1.txt> [<trace2.tsv> <pair2.txt> ...]\n");
        return 2;
    }
    int fails = 0;
    for (int i = arg0; i + 1 < argc; i += 2) {
        if (run_replay(argv[i], argv[i + 1], false, dump_counts) != 0) ++fails;
        /* Ruling AN.2 item 4: verify C2 form (b) shared starts still work when park.on() == false (e.g. STRATA_DS4_SLOT_KEEP=0). */
        TraceFile probe;
        if (load_trace(argv[i], probe) && probe.form == PortForm::kTagImage) {
            if (run_replay(argv[i], argv[i + 1], true, dump_counts) != 0) ++fails;
        }
        if (!dump_counts) {
            if (run_cancel_mid_read(argv[i], argv[i + 1]) != 0) ++fails;
            if (run_identity(argv[i], argv[i + 1]) != 0) ++fails;
        }
    }
    if (fails != 0) {
        std::printf("FAIL REUSE-PARITY (%d form(s) failed)\n", fails);
        return 1;
    }
    std::printf("PASS REUSE-PARITY\n");
    return 0;
}
