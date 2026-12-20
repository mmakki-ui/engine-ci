/* core/one_proto.hpp - one/e2 unit PROTO: the line dialect of `strata --serve`, in one place for every family. ASD-STE100.
 * Host code only (C++17). No model name, no PC value, no env read, no state, no thread.
 * Part 1 (the parser): GEN and BGEN lines. Lifted from the parser of the Inkling2 serve header (ParsedGen, parse_id_list, parse_gen_cmd:
 *   lines 256-351 of commit bb8cce3) and its percent decoder (pct_decode, lines 85-98 of the vision header there); the 3 changes of decision D6 follow.
 *   The test engine/tests/one/e2/PROTO.sh builds the old body from git and proves that both parsers give the same fields for 20 server lines.
 * Part 2 (the writers): the text of the lines out (T, BT, PP, RESUME, DONE, BDONE, BADM, BCOK, ERR, READY, INFO), from the proto() calls of the same file.
 * Part 3 (the swap, unit HS-1): the parser of the lines SWAP_MODEL and SWAP_DRAFTER (parse_swap_cmd), the parser of BSTOP <slot> (parse_bstop) and the writers SWAPOK and SWAPERR. The commands
 *   are old (the base set of the Inkling2 dialect); the form changes: the model is given as the repeatable option --model of one_main.cpp, there is no digest (the CALLER checks the bytes:
 *   the front and the kit), and the keys facts=, pair=, kind= and id= can follow. Keep (one_serve_keep.hpp) holds the swap.
 * The rules (decision D6 of desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 5, key rule of desk/qwen4/plan/e1/C2.md line 84):
 *   1. The dialect is the base set of `strata --serve`. No new command. A line with another command word is an error (the caller prints ERR).
 *   2. An unknown key is SKIPPED (its name goes to `skipped`); it is not an error. A key typo is visible in `skipped`, not fatal.
 *   3. The ids are the first word after max_new that has no '=' (the old parser took the last word). A word after the ids is not read;
 *      each such word goes to `skipped` as it stands (ruling N3 of desk/qwen4/plan/rulings/ESC-PORT-HOLES.md), so a client fault shows in the place of a key typo.
 * The parser holds the values that the client sent in the sampler options of one_sample.hpp. The sampler owns the clamp of top_k and the use of the values.
 * One owner of each part: the serve loop calls these functions; it holds no second parser and no second line text. */
#ifndef STRATA_ONE_PROTO_HPP
#define STRATA_ONE_PROTO_HPP

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "one_sample.hpp"   // SampleOpts: one struct for the keys on the wire and the sampler (no second copy)

namespace strata {
namespace one {
namespace proto {

struct ParsedGen {
    std::string cmd;                    // GEN or BGEN
    int slot = 0;                       // BGEN <slot> ...; 0 for GEN
    int max_new = 0;   // U-ADAPT-CORE: no default; the parser sets it from the request line (GEN and BGEN need the number: "bad max_new" otherwise)
    sample::SampleOpts s;               // the values that the client sent; the wire defaults are the defaults of the sampler options
    std::vector<int32_t> ids;
    std::vector<std::string> images;    // image=<path>, percent-decoded
    bool prefill_only = false;          // prefill=1
    bool slot_read = false;             // slot_read=1
    int tail = 0;                       // tail=<pos>: the restore point that the client asks for (the launcher sends it for DeepSeek); 0 = none. KEEP
    int shared = 0;                     // shared=<pos>: exact shared-start position (Ruling AN.1 / C2-C3); 0 = none
    int pin = 0;                        // pin=<pos>: pinned shared-start position when shared= is absent (Ruling AN.1 / ds4_main.cpp:1682); 0 = none
    std::vector<int> marks;             // marks=<pos>,...: request restore-point positions (Ruling AN.1 / C1)
    std::vector<std::string> skipped;   // the key names that the parser did not read (rule 2) and the words after the ids (rule 3), in line order
};

inline std::string pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() && std::isxdigit(static_cast<unsigned char>(s[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            o += static_cast<char>(std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16));
            i += 2;
        } else {
            o += s[i];
        }
    }
    return o;
}

/* The inverse of pct_decode for a word of a protocol line: a space or another control byte (<= 0x20), 0x7f and "%" become %XX, so that the word stays ONE word and decodes to the same bytes (SWAPOK model=). */
inline std::string pct_encode(const std::string& s) {
    static const char hex[] = "0123456789ABCDEF";
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c <= 0x20 || c == 0x7f || c == '%') { o += '%'; o += hex[c >> 4]; o += hex[c & 15]; }
        else o += s[i];
    }
    return o;
}

inline bool parse_id_list(const std::string& s, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    size_t p = 0;
    while (p < s.size()) {
        char* ee = nullptr;
        long v = std::strtol(s.c_str() + p, &ee, 10);
        if (ee == s.c_str() + p) {
            err = "bad token id list";
            return false;
        }
        out.push_back(static_cast<int32_t>(v));
        p = static_cast<size_t>(ee - s.c_str());
        if (p < s.size() && s[p] == ',') ++p;
    }
    return !out.empty();
}

/* A whole decimal number: an optional sign and digits, nothing else (no space, no fraction, no tail), inside the range of int. The key hold uses it. */
inline bool parse_whole_int(const std::string& s, int& out) {
    if (s.empty()) return false;
    const size_t d0 = (s[0] == '-' || s[0] == '+') ? 1 : 0;
    if (d0 >= s.size() || !std::isdigit(static_cast<unsigned char>(s[d0]))) return false;
    char* e = nullptr;
    errno = 0;
    const long v = std::strtol(s.c_str(), &e, 10);
    if (*e != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) return false;
    out = static_cast<int>(v);
    return true;
}

/* Parse one GEN or BGEN line. True: `r` is full. False: `err` holds the text for the ERR line (empty line: false and no text). */
inline bool parse_gen_cmd(const std::string& line, ParsedGen& r, std::string& err) {
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.empty()) return false;
    r.cmd = w[0];
    size_t arg_idx = 1;
    if (r.cmd == "BGEN") {
        if (w.size() < 4) { err = "expected: BGEN <slot> <max_new> [k=v ...] <ids>"; return false; }
        r.slot = std::atoi(w[1].c_str());
        arg_idx = 2;
    } else if (r.cmd == "GEN") {
        if (w.size() < 3) { err = "expected: GEN <max_new> [k=v ...] <ids>"; return false; }
        r.slot = 0;
        arg_idx = 1;
    } else {
        err = "unknown command " + r.cmd;
        return false;
    }
    char* e = nullptr;
    long mn = std::strtol(w[arg_idx].c_str(), &e, 10);
    if (*e || mn < 0) { err = "bad max_new"; return false; }
    r.max_new = static_cast<int>(mn);

    size_t k = arg_idx + 1;
    for (; k < w.size(); ++k) {
        size_t eq = w[k].find('=');
        if (eq == std::string::npos) break;   // rule 3: the first word without '=' holds the ids
        std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        double d = std::atof(val.c_str());
        if (key == "temperature") r.s.temperature = static_cast<float>(d);
        else if (key == "top_p") r.s.top_p = static_cast<float>(d);
        else if (key == "top_k") r.s.top_k = static_cast<int>(d);
        else if (key == "min_p") r.s.min_p = static_cast<float>(d);
        else if (key == "penalty_repeat") r.s.rep = static_cast<float>(d);
        else if (key == "penalty_freq") r.s.freq = static_cast<float>(d);
        else if (key == "penalty_present") r.s.pres = static_cast<float>(d);
        else if (key == "penalty_last_n") r.s.last_n = static_cast<int>(d);
        else if (key == "pen_from") r.s.pen_from = static_cast<int>(d);
        else if (key == "seed") r.s.seed = std::strtoull(val.c_str(), nullptr, 10);
        else if (key == "prefill") r.prefill_only = (d != 0.0);
        else if (key == "slot_read") r.slot_read = (d != 0.0);
        else if (key == "logprobs") {
            int lp = -1;
            if (parse_whole_int(val, lp)) r.s.logprobs = (lp < 0) ? -1 : std::min(lp, 20);
            else r.skipped.push_back(key);
        }
        else if (key == "tail") {
            int tv = 0;
            if (!parse_whole_int(val, tv) || tv < 0) { err = "bad tail"; return false; }
            r.tail = tv;
        } else if (key == "shared") {
            int sv = 0;
            if (!parse_whole_int(val, sv) || sv < 0) { err = "bad shared"; return false; }
            r.shared = sv;
        } else if (key == "pin") {
            int pv = 0;
            if (!parse_whole_int(val, pv) || pv < 0) { err = "bad pin"; return false; }
            r.pin = pv;
        } else if (key == "ckpt") {
            /* Ruling AN.1 / KEEPREVIEW M3: restore-point family key not served by core must give ERR, never drop in silence. */
            err = "unsupported key ckpt";
            return false;
        } else if (key == "marks") {
            if (val.empty()) { err = "bad marks"; return false; }
            size_t mp = 0;
            while (mp < val.size()) {
                size_t cm = val.find(',', mp);
                const std::string item = (cm == std::string::npos) ? val.substr(mp) : val.substr(mp, cm - mp);
                int mv = 0;
                if (!parse_whole_int(item, mv) || mv <= 0) { err = "bad marks"; return false; }
                r.marks.push_back(mv);
                if (cm == std::string::npos) break;
                mp = cm + 1;
                if (mp == val.size()) { err = "bad marks"; return false; }
            }
        }
        else if (key == "image") r.images.push_back(pct_decode(val));
        else if (key == "hold") {
            /* hold=N:ID. Both parts must be whole numbers, else the key is not read: it goes to `skipped` as an unknown key does (rule 2), and the request has no hold.
             * The other keys never refuse a bad value, so this key does not refuse it either. Numbers that are read are kept as sent. A pair that is no hold
             * (N <= 0 or ID < 0) is judged in ONE place, SampleOpts::hold_armed (the reference ignores such a key too). */
            int hn = 0, hid = 0;
            const size_t col = val.find(':');
            if (col != std::string::npos && parse_whole_int(val.substr(0, col), hn) && parse_whole_int(val.substr(col + 1), hid)) {
                r.s.hold_budget = hn;
                r.s.hold_token_id = hid;
            } else {
                r.skipped.push_back(key);
            }
        } else {
            r.skipped.push_back(key);   // rule 2: skipped, with its name kept
        }
    }
    if (k >= w.size()) { err = "expected: " + r.cmd + " ... <ids>"; return false; }
    if (!parse_id_list(w[k], r.ids, err)) return false;
    for (size_t t = k + 1; t < w.size(); ++t) r.skipped.push_back(w[t]);   // rule 3: a word after the ids is not read, and it is not lost
    return true;
}

/* Parse one SWAP_MODEL or SWAP_DRAFTER line (the swap of the HOT SWAP unit HS-1). The words of the line are divided by spaces:
 *   SWAP_MODEL   (--model <path> [--model <path> ...] | <path>) [facts=<path>] [pair=<path>] [id=<tag>]
 *   SWAP_DRAFTER (off | <path>) [kind=<dkind>] [id=<tag>]
 * The form of --model is the form of the repeatable option --model of one_main.cpp (parse_args): one path for each shard, in line order; a pack directory is ONE path. One path alone may
 * stand with no --model. A path or a value is percent-decoded (%20 is a space, %3D is "="): a short path that holds "=" must be written %3D, or it is read as a key. The engine reads no
 * file to check the bytes: the CALLER (the front, the kit) checks them before it sends the line. id: an opaque tag of 1..128 printable non-space ASCII bytes for the log; it is not decoded and not read as a digest.
 * The other keys go to kv in line order. True: `r` is full. False: `err` holds the text of the SWAPERR line (bad_args: ...). */
struct ParsedSwap {
    std::string cmd;                   // SWAP_MODEL or SWAP_DRAFTER
    std::vector<std::string> paths;    // SWAP_MODEL: the shards or the pack directory; SWAP_DRAFTER: one word (a path, or off)
    std::string id;                    // empty: none on the line
    std::vector<std::pair<std::string, std::string> > kv;   // facts=, pair=, kind= ...: the other keys
};

inline bool parse_swap_cmd(const std::string& line, ParsedSwap& r, std::string& err) {
    std::vector<std::string> w;
    for (size_t i = 0; i < line.size();) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.empty() || (w[0] != "SWAP_MODEL" && w[0] != "SWAP_DRAFTER")) { err = "bad_args: expected SWAP_MODEL or SWAP_DRAFTER <path> [key=value ...]"; return false; }
    ParsedSwap p;
    p.cmd = w[0];
    const bool model = w[0] == "SWAP_MODEL";
    bool opt_form = false, short_form = false;   // the 2 forms of the path: --model <path> (any count) or one path with no option
    for (size_t k = 1; k < w.size(); ++k) {
        const size_t eq = w[k].find('=');
        if (model && w[k] == "--model") {
            if (short_form || k + 1 >= w.size()) { err = short_form ? "bad_args: --model after a path" : "bad_args: --model needs a path"; return false; }
            opt_form = true;
            p.paths.push_back(pct_decode(w[++k]));
        } else if (eq == std::string::npos) {
            if (opt_form || short_form) { err = "bad_args: unexpected token " + w[k]; return false; }
            short_form = true;
            p.paths.push_back(pct_decode(w[k]));
        } else if (eq == 0) {
            err = "bad_args: unexpected token " + w[k];
            return false;
        } else if (w[k].substr(0, eq) == "id") {
            p.id = w[k].substr(eq + 1);
            if (p.id.empty() || p.id.size() > 128 ||
                std::any_of(p.id.begin(), p.id.end(), [](unsigned char c) { return c < '!' || c > '~'; })) {
                err = "bad_args: bad id";
                return false;
            }
        } else {
            p.kv.push_back(std::make_pair(w[k].substr(0, eq), pct_decode(w[k].substr(eq + 1))));
        }
    }
    if (p.paths.empty()) { err = "bad_args: missing path"; return false; }
    for (const std::string& q : p.paths) if (q.find('\0') != std::string::npos) { err = "bad_args: bad path"; return false; }   // a decoded %00 would cut the path
    r = p;
    return true;
}

/* BSTOP <slot>: the slot is a whole number 0 <= slot < n_slots and nothing else. True: slot is set. False: the line is no BSTOP of a slot ("BSTOP x" is not slot 0: the old atoi read it so
 * and cancelled the running request and the held BGEN of the slot 0), `slot` is not changed, and the caller ignores the line. The one parser for Commands::handle and Keep::cancel_held. */
inline bool parse_bstop(const std::string& line, int n_slots, int& slot) {
    int s = 0;
    if (line.rfind("BSTOP ", 0) != 0 || !parse_whole_int(line.substr(6), s) || s < 0 || s >= n_slots) return false;
    slot = s;
    return true;
}

/* ---- the lines out: the text without the newline ---- */

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 1, 2)))
#endif
inline std::string fmt(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    va_list ap2;
    va_copy(ap2, ap);
    int n = std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    std::string out;
    if (n < 0) {
        out = "";
    } else if (static_cast<size_t>(n) < sizeof(buf)) {
        out.assign(buf, static_cast<size_t>(n));
    } else {
        out.resize(static_cast<size_t>(n) + 1);
        std::vsnprintf(&out[0], out.size(), f, ap2);
        out.resize(static_cast<size_t>(n));
    }
    va_end(ap2);
    return out;
}

inline std::string line_t(int32_t tok) { return fmt("T %d", static_cast<int>(tok)); }
/* LP <logprob> [id:logprob ...]: raw pre-penalty, pre-temperature log-probabilities for the chosen token and top-K alternatives (generate.cpp:261-299). */
inline std::string line_lp(const float* lg, int V, int32_t tok, int k) {
    if (lg == nullptr || V <= 0 || tok < 0 || tok >= V) return "LP nan";
    float mx = lg[0];
    for (int v = 1; v < V; ++v) mx = std::max(mx, lg[v]);
    if (!std::isfinite(mx)) return "LP nan";
    double se = 0.0;
    for (int v = 0; v < V; ++v) se += std::exp(static_cast<double>(lg[v]) - static_cast<double>(mx));
    if (!(se > 0.0) || !std::isfinite(se)) return "LP nan";
    const double lse = static_cast<double>(mx) + std::log(se);
    std::string o = fmt("LP %.6f", static_cast<double>(lg[tok]) - lse);
    if (k > 0) {
        std::vector<int> ord(static_cast<size_t>(V));
        std::iota(ord.begin(), ord.end(), 0);
        const int kk = std::min(k, V);
        std::partial_sort(ord.begin(), ord.begin() + kk, ord.end(),
                          [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
        for (int j = 0; j < kk; ++j)
            o += fmt(" %d:%.6f", ord[static_cast<size_t>(j)], static_cast<double>(lg[ord[static_cast<size_t>(j)]]) - lse);
    }
    return o;
}
inline std::string line_bt(int slot, int32_t tok) { return fmt("BT %d %d", slot, static_cast<int>(tok)); }
inline std::string line_pp(int done, int total, double ms, double tok_s) { return fmt("PP %d %d %.1f %.1f", done, total, ms, tok_s); }
inline std::string line_resume(int n) { return fmt("RESUME %d", n); }
inline std::string line_badm(int slot, bool admitted) { return fmt("BADM %d %d", slot, admitted ? 1 : 0); }
inline std::string line_bcok(int slot, size_t n) { return fmt("BCOK %d %zu", slot, n); }
inline std::string line_err(const std::string& text) { return "ERR " + text; }
inline std::string line_swapok(const std::string& text) { return "SWAPOK " + text; }
inline std::string line_swaperr(const std::string& text) { return "SWAPERR " + text; }
/* READY <max_ctx> and the words of the dialect that the server reads (stop, hold, holdb). */
inline std::string line_ready(int max_ctx) { return fmt("READY %d stop hold holdb", max_ctx); }
inline std::string line_info(const std::vector<std::pair<std::string, std::string> >& kv) {
    std::string o = "INFO";
    for (size_t i = 0; i < kv.size(); ++i) o += " " + kv[i].first + "=" + kv[i].second;
    return o;
}

/* The fields of a solo DONE line. A not admitted BGEN request sends this line with decode_ms = 0 (the server reads it by length). */
struct DoneFields {
    int generated = 0;
    int prompt_len = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
    const char* reason = "";
    int drafts_accepted = 0;
    int drafts_offered = 0;
    int reused = 0;
};
inline std::string line_done(const DoneFields& d) {
    return fmt("DONE %d %d %.1f %.1f %s %d %d %d", d.generated, d.prompt_len, d.prompt_ms, d.decode_ms, d.reason, d.drafts_accepted, d.drafts_offered, d.reused);
}
/* BDONE <slot> <n> <reason> <decode_ms> read=<ms> [drafts=<offered>:<accepted>]; the drafts field stands only when drafts_offered > 0. */
inline std::string line_bdone(int slot, int generated, const char* reason, double decode_ms, double read_ms, int drafts_offered, int drafts_accepted) {
    std::string o = fmt("BDONE %d %d %s %.1f read=%.1f", slot, generated, reason, decode_ms, read_ms);
    if (drafts_offered > 0) o += fmt(" drafts=%d:%d", drafts_offered, drafts_accepted);
    return o;
}

/* One line, one newline, one flush: the server reads a line when it gets the newline. */
inline void emit(std::FILE* f, const std::string& line) {
    std::fputs(line.c_str(), f);
    std::fputc('\n', f);
    std::fflush(f);
}

}  // namespace proto
}  // namespace one
}  // namespace strata

#endif  // STRATA_ONE_PROTO_HPP
