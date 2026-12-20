// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_main.cpp - maya-ds4: DeepSeek-V4.1-Flash on Maya.
//
//   maya-ds4 --pack <model>/maya-ds4 --ids 0,128803,... --n 16          greedy tokens after the ids
//   maya-ds4 --pack ... --ids ... --dump-logits out.f32                every position's logits (the oracle's check)
//   maya-ds4 --pack ... --serve                                       Maya's engine protocol on stdin / stdout
//
// --serve speaks what serve/server.py's StrataEngine expects: INFO lines, then `READY <context> stop`; per request
// `GEN <max_new> [key=value ...] <id,id,...>` answered by `T <id>` lines and `DONE <generated> <prompt> <prompt ms>
// <decode ms> <stop|length|cancel> 0 0 <reused> 0 0`; `STOP` ends a request early, `QUIT` the engine.  A prompt that
// continues the state (the conversation so far) reuses it; one that only shares the last prompt's start goes back to
// that prompt's end; anything else starts over.  `GENI <max_new> [keys] <file> <ids>` carries the prompt's pictures
// (the file: see read_pics); the state is shared only where the same picture sits at the same place.  With
// STRATA_DS4_SLOT_KEEP=1 the conversations are kept when another one takes the model (a slot each: the state, the
// compressed KV included), and across runs in STRATA_DS4_SLOT_DIR - so a request that does not continue the state but
// does continue a kept conversation reads only its new tokens.
// `shared=N` (or `pin=N`) on a GEN marks the first N prompt tokens as a start other requests share (a system prompt and
// its tools): the read stops there for a restore point, so a request behind the same start - another agent - goes back
// to it instead of reading it again (also without slots).  `marks=a,b,..` and `tail=P` ask for more restore points (the
// start of the last user message, a point near the prompt's tail; ds4_marks.hpp, STRATA_DS4_RESTORE_POINTS of them at
// most a conversation, 4; 0: none kept), where a prompt that leaves the conversation after one goes back to it instead
// of further.  STRATA_DS4_REUSE=0 turns every reuse off (each request reads its whole prompt).
#if defined(__APPLE__)
#include <execinfo.h>
#include <csignal>
#include <unistd.h>
#include <libproc.h>   // proc_pid_rusage: the bytes this process had the storage read (io_read_bytes)
#endif
#include "ds4_env_tag.hpp"   // U8c: binary tag of the alias-row reader
#include "ds4_launch.h"   // ds4_dbg
#include <cuda_runtime_api.h>   // (lane-v6: cudaSetDeviceFlags)
#include "ds4_marks.hpp"
#include "ds4_model.hpp"
#include "ds4_req_fault.hpp"   // U5c HOLD-FAULT: is_request_fault
#include "../one/core/one_vram_guard_cuda.hpp"   // one/b2 UB-T2: the VRAM guard start (STRATA_ONE_VRAM_GUARD; unset = no effect)
#include "strata/core/volta_forever.hpp"         // apply_cuda_module_loading() before first CUDA runtime init
#include "ds4_one_prep.hpp"                      // shared boot + reload device preparation
#include "ds4_experts_rule.hpp"
#include "ds4_os.hpp"
#include "strata/platform/io_priority.hpp"
#include "ds4_packinfo.hpp"
#include "../one/core/one_state.hpp"   // one/wp2: strata_one_fatal_exit
#include "ds4_one_hub.hpp"   // one/hub: the one include of the ONE ENGINE adapters (core1, core3, then the packages)
#include "ds4_one_pfx.hpp"   // one/core2: the prefix decision of the ONE ENGINE core (STRATA_ONE_PFX; unset = no effect)
#include "ds4_one_pool.hpp"   // one/B1c: the elastic pool adapter (STRATA_ONE_PLACE_POOL; unset = the parent path)
#include "ds4_one_conv.hpp"   // one/conv (UB-T3, B3c): the DeepSeek adapter of the core conversation disk cache (STRATA_ONE_PFX_DISK; unset = no effect)
#include "strata/spec/draft_policy.hpp"     // (lane-v31: Strata's own, src/spec - the window that pays, DS4_CTXDRAFT_POLICY=1)
#include "strata/spec/suffix_drafter.hpp"   // (lane-v31: Strata's own, src/spec - the context drafts' index)
// --serve always runs the ONE main of the core; this file defines its 3 build symbols
#define DS4_ONE_SEAM_SYMBOLS
#include "ds4_one_seam.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <filesystem>
#include <memory>
#include <cstdio>
#include <fstream>
#include <functional>
#include <sstream>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#include <cerrno>
#endif

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the bytes this process had the storage read for it (Linux's /proc/self/io, macOS's rusage; -1 where there is none): the
// Monitor's disk reads a token, the experts read in place from the model's files included
long long io_read_bytes() {
#ifdef __linux__
    std::FILE* f = std::fopen("/proc/self/io", "r");
    if (f == nullptr) return -1;
    char line[128];
    long long v = -1;
    while (std::fgets(line, sizeof line, f) != nullptr)
        if (std::sscanf(line, "read_bytes: %lld", &v) == 1) break;
    std::fclose(f);
    return v;
#elif defined(__APPLE__)
    // (the same number `iotop`/Activity Monitor's "Bytes read" shows: every read the storage did for this process, the
    // page cache's misses of the experts read in place included; a page-cache hit counts no storage read, which is what
    // the 60 tps go/no-go needs)
    struct rusage_info_v4 ri;
    std::memset(&ri, 0, sizeof ri);
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t*) &ri) != 0) return -1;
    return (long long) ri.ri_diskio_bytesread;
#else
    return -1;
#endif
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    const char* p = s.c_str();
    while (*p) {
        char* e = nullptr;
        const long x = std::strtol(p, &e, 10);
        if (e == p) break;
        v.push_back((int) x);
        p = e;
        while (*p == ',' || *p == ' ') ++p;
    }
    return v;
}

void usage() {
    std::fprintf(stderr,
                 "maya-ds4 --pack <model>/maya-ds4 [--gpus 0,1,...] [--max-context N] [--reserve-mib N]\n"
                 "           [--vram-experts F] [--cpu-threads N] [--expert-profile FILE|none] [--profile-readonly] [--ssd-cache GB] [--ssd-policy lru|lfu|lfulru] [--no-expert-cache] [--verbose]\n"
                 "           [--tp N] [--threads on|off] [--prefill-chunk N] [--dspark on|off|none|auto] [--dspark-block N] [--dspark-conf F] [--experts N|auto]\n"
                 "           [--vision on|off] [--vision-resident (--serve: keep the picture tower on the card; default: in RAM between pictures)] [--mmap-experts on|off|auto] [--parallel N (--serve: N conversations at once)]\n"
                 "           (--ids I,J,... [--images FILE] [--n N] [--dump-logits FILE] | --serve\n"
                 "           | --encode-image FILE.rgb --size WxH --dump-image OUT\n"
                 "           | --pack-info)\n");
}

// The drafts between two stats: each draft position (1st, 2nd, ..) - how often it was verified with every draft
// before it kept, and how often it was kept then
std::string per_position(const strata::ds4::Stats& s0, const strata::ds4::Stats& s1) {
    std::string pp = "per position (kept / reached):";
    for (int i = 0; i < 8; ++i) {
        const long long r = s1.draft_reached[i] - s0.draft_reached[i], k = s1.draft_kept[i] - s0.draft_kept[i];
        if (r <= 0) break;
        char b[64];
        std::snprintf(b, sizeof b, " %d: %lld/%lld %.0f%%", i + 1, k, r, 100.0 * (double) k / (double) r);
        pp += b;
    }
    return pp;
}

static std::FILE* g_round_log = nullptr;
static std::string g_round_tag;
static int g_spec_depth = 64;   // --dspark-depth: at most this many drafts a round
static std::vector<float> g_round_conf;
static int g_round_nd = 0;

// The drafts' cut on the product of their confidences (DeepInfer's cumulative rule): a draft is verified while the chance
// that it and every draft before it are kept stays at least this - a long window whose later drafts are likely lost is
// not verified whole.  STRATA_DS4_DSPARK_CUM=F, a request's dspark_cum key; 0: off, only the floor on each draft's own
// confidence (dspark_conf).  0.5 is the default on gfx1200 / gfx1201 (RDNA4: R9700, RX 9000) only: measured on 4x R9700, DeepSeek 2.25 bpw,
// six 128-token decodes an arm in one load - 71.7 -> 76.9 tok/s (medians), the same ids.  Project Maya ran 0.5 on a Radeon 8065S (Strix Halo,
// gfx1151: +6.5% decode, the same tokens), but that is a single datapoint on a box the 0.2.7 defaults have not been tested on, so
// Strix keeps 0 until it is; the CUDA measurements in 0.2.7 had it flat, so CUDA keeps 0.  STRATA_DS4_DSPARK_CUM overrides everywhere.
float dspark_cum_default(const strata::ds4::Model&) {
    static const char* const e = std::getenv("STRATA_DS4_DSPARK_CUM");
    return strata::ds4::dspark_cum_value(e != nullptr, e != nullptr ? (float) std::atof(e) : 0.0f, (float) ds4_one_rows::row("pair.draft.cum_min"),
                                         strata::ds4::defaults_026());   // U-ADAPT-DS4: the row of the pair (0 on the CUDA PC)
}

// One round of decoding after `tok` (the token at pos(), not fed yet): with the drafter, its drafts while their
// confidence holds (at most `room` - 1 of them), verified together; else a plain step.  `out` gets the tokens that follow
// tok (the accepted drafts, then the trunk's next), the last of them the next round's tok.
struct RoundTimes {   // DS4_ROUND_TIMES: where a decode round's time goes (ms, summed), printed at exit
    double draft = 0, verify = 0, step = 0;
    unsigned long long draft_d = 0, verify_d = 0, step_d = 0;
    long rounds = 0, spec_rounds = 0, steps = 0;
    ~RoundTimes() {
        if (ds4_dbg("DS4_ROUND_TIMES") && rounds > 0)
            std::fprintf(stderr, "rounds: %ld (%ld speculative, %ld plain steps): draft %.1f ms (%.2f a round), verify %.1f ms (%.2f), plain step %.1f ms (%.2f)\n",
                         rounds, spec_rounds, steps, draft, spec_rounds ? draft / (double) spec_rounds : 0.0, verify, spec_rounds ? verify / (double) spec_rounds : 0.0,
                         step, steps ? step / (double) steps : 0.0);
        if (ds4_dbg("DS4_ROUND_TIMES") && rounds > 0)
            std::fprintf(stderr, "dispatches a round: draft %.0f, verify %.0f, plain step %.0f\n", spec_rounds ? (double) draft_d / (double) spec_rounds : 0.0, spec_rounds ? (double) verify_d / (double) spec_rounds : 0.0, steps ? (double) step_d / (double) steps : 0.0);
    }
} g_rt;
#if defined(STRATA_METAL)
extern "C" unsigned long long ds4_dispatch_seq();
#endif
#if defined(STRATA_METAL)
extern "C" void ds4_timeline_gate(int);
#endif
static void tl_gate(bool open) {
#if defined(STRATA_METAL)
    static const bool only_draft = std::getenv("DS4_TL_DRAFT") != nullptr;
    if (only_draft) ds4_timeline_gate(open ? 1 : 0);
#endif
}
static unsigned long long rt_seq() {
#if defined(STRATA_METAL)
    return ds4_dispatch_seq();
#else
    return 0;
#endif
}
static double rt_now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- lane-v31 (DS4_CTXDRAFT=1; unset or 0: none of this runs and round() is the base's): drafts from the context.  The tokens that
// followed the longest earlier occurrence of the answer's last tokens (this request's prompt + answer so far; Strata's own
// SuffixDrafter, src/spec) are verified with Model::verify - the DSpark path - instead of a plain step, when the match is at least
// DS4_CTXDRAFT_MIN tokens (3) long; at most DS4_CTXDRAFT_MAX drafts a round (2; never more than Model::ctx_rows() - 1).  No match: the
// plain step.  Only without a loaded DSpark drafter and with one conversation.  The drafter's history is the model's own token list
// (rebuilt whenever it is not a prefix of it, and at every request's start): nothing of another conversation is ever proposed, and
// rejected drafts never enter it.  A draft is never an EOS token, so the state after an answer holds what a plain decode leaves.
// DS4_CTXDRAFT_POLICY=1: Strata's DraftPolicy picks the window (0 .. the proposal) by expected tokens per measured ms, a plain step
// its "MTP window" of one row; its acceptance by match length starts from the desk measurement on the 33 recorded agent requests
// (bench-cpulane/ctxdraft/strata-drafter/results.md), not from the generic engine's priors, which were too high for this work.
// DS4_CTXDRAFT_AGREE=1: only the leading tokens the top 2-3 matches agree on are proposed (the desk's variant b: fewer rounds, fewer
// rejected rows - each of which is full CPU-lane expert work here).  DS4_CTXDRAFT_SEED=R (a test): every draft replaced by token 0,
// so every window is rejected.
// DS4_CTXDRAFT_LOG=<file> (unset: nothing): one CSV line a decode step appended while the context drafts are live - wall time, request,
// context position, verify / plain, the match found (0: none; under DS4_CTXDRAFT_MIN: found, not proposed), drafts proposed, kept,
// window rows, the step's ms (what DraftPolicy would observe) and whether the agreement rule trimmed the longest match's proposal -
// and two '#' lines an engine start (the switches, the columns).  64 KB buffered, flushed at each request's end: about 0.2 us a step;
// with AGREE it also keeps the plain drafter beside the agreement one (16 MiB at 128k, one more lookup a step) to know the trim.
struct CtxIndex {   // a: Strata's SuffixDrafter (the longest match), b: its agreement variant (DS4_CTXDRAFT_AGREE=1, core rule suffix_agree); both: AGREE + the log
    std::unique_ptr<ds4_one_dr::Lookup> a;
    std::unique_ptr<ds4_one_dr::Lookup> b;   // the agreement variant: the core lookup (rule suffix_agree) on both paths
    bool made() const { return a != nullptr || b != nullptr; }
    // (a's floor is the drafter's own 3 tokens: round() applies DS4_CTXDRAFT_MIN itself, so a shorter match is still seen for the log)
    void make(bool agree, bool both, int need, size_t tokens) {
        if (agree) b.reset(new ds4_one_dr::Lookup("suffix_agree", need, 64, tokens));
        if (!agree || both) a.reset(new ds4_one_dr::Lookup("suffix", 3, 64, tokens));
    }
    size_t size() const { return a ? a->size() : b->size(); }
    ds4_one_dr::HistView history() const { return a ? a->history() : b->history(); }   // one owner: the core history
    void reset() {
        if (a) a->reset();
        if (b) b->reset();
    }
    void append(const int32_t* t, size_t n) {
        if (a) a->append(t, n);
        if (b) b->append(t, n);
    }
};
struct CtxDraft {
    bool on = false, policy = false, agree = false, seed_reject = false;
    int cap = 2, need = 3;
    std::vector<int> eos{1};
    // lane-v35 (DS4_CTXDRAFT_STOPS=0: off): the tokens a client may end an answer at - the pack's control tokens, DS4_CTXDRAFT_STOP's and
    // the learned ones.  A draft is never one of them and no draft is made right after one, so the state never runs past the token the
    // client stopped at (the next prompt then continues it in place, as after plain decoding)
    bool stop_on = true;
    std::vector<unsigned char> stop_tok;   // by token id: 1 = a draft stops here
    int stop_n = 0, learned = 0;
    bool last_cancel = false;              // the last request was ended by the client's STOP while the drafts were live
    size_t last_prompt = 0;                // that request's prompt tokens
    bool is_stop(int t) const { return t >= 0 && (size_t) t < stop_tok.size() && stop_tok[(size_t) t] != 0; }
    void add_stop(int t) {
        if (t < 0 || t > (1 << 24)) return;
        if ((size_t) t >= stop_tok.size()) stop_tok.resize((size_t) t + 1, 0);
        if (stop_tok[(size_t) t] == 0) {
            stop_tok[(size_t) t] = 1;
            ++stop_n;
        }
    }
    CtxIndex sfx;
    std::unique_ptr<strata::spec::DraftPolicy> pol;
    std::FILE* log = nullptr;   // DS4_CTXDRAFT_LOG
    long req = 0;               // requests since the start (the log's request column)
    int l_match = 0, l_trim = 0;   // this round's lookup, for the plain step's log line
    // this request: rounds that looked, that matched, that the policy declined; the matches' lengths; drafts offered / kept
    long lookups = 0, matched = 0, declined = 0, probes = 0;   // (lane-v37 probes: single-draft windows on a declined match length)
    long shadows = 0;                     // (lane-v37b: declined lookups whose drafts were checked against the plain steps' tokens)
    strata::spec::ShadowWindow shadow;    // (lane-v37b: the declined proposal being followed, DS4_CTXDRAFT_SHADOW)
    bool dump = false;                    // (lane-v37b DS4_CTXDRAFT_DUMP=1: the policy's estimates and costs after every request)
    long long match_sum = 0, offered = 0, kept = 0;
    double index_ms = 0.0;
    double v0 = 0.0, s0 = 0.0;   // g_rt at the request's start
    long vr0 = 0, st0 = 0;
    CtxDraft() {}   // one/m1: no switch is read at static init (rule 5a); main() calls init() after the hub apply
    void init() {   // one/m1: the body of the old constructor, unchanged
        const char* v = std::getenv("DS4_CTXDRAFT");
        on = v != nullptr && std::atoi(v) != 0;
        if (const char* a = std::getenv("DS4_CTXDRAFT_MAX")) cap = std::atoi(a);
        if (const char* a = std::getenv("DS4_CTXDRAFT_MIN")) need = std::atoi(a);
        cap = std::min(7, std::max(1, cap));
        need = std::max(3, need);   // (SuffixDrafter's own floor)
        const char* p = std::getenv("DS4_CTXDRAFT_POLICY");
        policy = on && p != nullptr && std::atoi(p) != 0;
        const char* g = std::getenv("DS4_CTXDRAFT_AGREE");
        agree = on && g != nullptr && std::atoi(g) != 0;
        const char* s = std::getenv("DS4_CTXDRAFT_SEED");
        seed_reject = on && s != nullptr && std::strcmp(s, "R") == 0;
        const char* dp = std::getenv("DS4_CTXDRAFT_DUMP");
        dump = on && dp != nullptr && std::atoi(dp) != 0;   // (lane-v37b)
    }
};
static CtxDraft g_ctx;
// lane-v35: the tokens a context draft stops at, once at serve's start - the pack's control tokens (tokenizer/token_type.json: one
// number a token, every type other than 1), the --eos list and DS4_CTXDRAFT_STOP=id,id
static void ctx_stops_load(const std::string& pack) {
    if (!g_ctx.on) return;
    if (const char* v = std::getenv("DS4_CTXDRAFT_STOPS"); v != nullptr && std::atoi(v) == 0) {
        g_ctx.stop_on = false;
        std::fprintf(stderr, "ds4: lane-v35 (DS4_CTXDRAFT_STOPS=0): context drafts may run past the token a client stops an answer at (lane-v34's drafts)\n");
        return;
    }
    int n_ctl = 0, n_tok = 0, n_env = 0;
    {
        std::ifstream f(pack + "/tokenizer/token_type.json");
        std::stringstream ss;
        if (f) ss << f.rdbuf();
        const std::string s = ss.str();
        for (size_t i = 0; i < s.size();) {
            if (s[i] < '0' || s[i] > '9') {
                ++i;
                continue;
            }
            long v = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') v = v * 10 + (s[i++] - '0');
            if (v != 1) {
                g_ctx.add_stop(n_tok);
                ++n_ctl;
            }
            ++n_tok;
        }
    }
    for (int e : g_ctx.eos) g_ctx.add_stop(e);
    if (const char* v = std::getenv("DS4_CTXDRAFT_STOP"))
        for (int e : parse_ids(v)) {
            g_ctx.add_stop(e);
            ++n_env;
        }
    std::fprintf(stderr, "ds4: lane-v35 (DS4_CTXDRAFT_STOPS): a context draft is never a token a client may end an answer at, and none is made right after one: "
                         "%d control tokens of the pack's %d (tokenizer/token_type.json%s), %d from DS4_CTXDRAFT_STOP; a token the client stops at is learned\n",
                 n_ctl, n_tok, n_tok == 0 ? ": NOT READ" : "", n_env);
}
// the rows a context-draft window may have here (0: not live - off, a DSpark drafter loaded, --parallel, or no backups)
static int ctx_rows(const strata::ds4::Model& m) {
    if (!g_ctx.on || m.draft_block() > 0 || m.seq_count() > 1) return 0;
    return m.ctx_rows();
}
static bool ctx_live(const strata::ds4::Model& m) { return ctx_rows(m) > 1; }
// DraftPolicy's lookup acceptance by match length (its buckets: under 6, 12, 24 tokens, longer), moved from its own priors (0.75 /
// 0.88 / 0.93 / 0.96) to about what the desk measured here - 0.63 / 0.76 / 0.87 / 0.93, with agreement 0.74 / 0.88 / 0.93 / 0.97 -
// by 12 made-up outcomes a bucket (no time: a round of 0 ms prices nothing); the real rounds go on from there
static void ctx_seed_policy(strata::spec::DraftPolicy& p, bool agree) {
    static const double q_plain[4] = {0.63, 0.76, 0.87, 0.93}, q_agree[4] = {0.74, 0.88, 0.93, 0.97};
    static const int len[4] = {3, 6, 12, 24};
    for (int b = 0; b < 4; ++b)
        for (int i = 0; i < 12; ++i) p.observe(true, 2, p.lookup_rate(len[b]) < (agree ? q_agree : q_plain)[b] ? 1 : 0, len[b], 0.0);
}
// the step log's token column (G1; the e12 gate legs set DS4_TRACE_T=1), set once by ctx_say: the token ids a step emitted as an 11th column
// (ids joined by ':') and the header's version 2. One conversation only (--parallel 1). The times of a run are in the ONE trace.
static bool g_t1_g1 = false;
static constexpr int kT1Toks = 64;
static std::string toks_col(const int32_t* toks, int n) {   // ",id:id:..."
    std::string s(",");
    char buf[16];
    for (int i = 0; i < n; ++i) {
        std::snprintf(buf, sizeof buf, i ? ":%d" : "%d", (int) toks[i]);
        s += buf;
    }
    return s;
}
static void ctx_log(long long pos, const char* kind, int match, int proposed, int kept, int rows, double ms, int trim,
                    const int32_t* toks = nullptr, int n_toks = 0) {
    if (g_ctx.log == nullptr) return;
    const double t = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    if (!g_t1_g1 || toks == nullptr) {
        std::fprintf(g_ctx.log, "%.3f,%ld,%lld,%s,%d,%d,%d,%d,%.3f,%d\n", t, g_ctx.req, pos, kind, match, proposed, kept, rows, ms, trim);
        return;
    }
    std::fprintf(g_ctx.log, "%.3f,%ld,%lld,%s,%d,%d,%d,%d,%.3f,%d%s\n", t, g_ctx.req, pos, kind, match, proposed, kept, rows, ms, trim,
                 toks_col(toks, n_toks).c_str());
}
static void ctx_say(const strata::ds4::Model& m) {   // once, at the start
    if (!g_ctx.on) return;
    const int rows = ctx_rows(m);
    const char* tv = std::getenv("DS4_TRACE_T");
    g_t1_g1 = m.seq_count() <= 1 && tv != nullptr && (std::max(0, std::atoi(tv)) & 1) != 0;   // (G1: the token column)
    if (const char* lp = std::getenv("DS4_CTXDRAFT_LOG"); rows > 1 && lp != nullptr && *lp != 0 && g_ctx.log == nullptr) {
        g_ctx.log = std::fopen(lp, "ab");
        if (g_ctx.log == nullptr) {
            std::fprintf(stderr, "ds4: lane-v31 DS4_CTXDRAFT_LOG: cannot open %s - no log\n", lp);
        } else {
            std::setvbuf(g_ctx.log, nullptr, _IOFBF, 1 << 16);
            std::fprintf(g_ctx.log, "# ctxdraft-log %d start=%.3f max=%d rows=%d min=%d agree=%d policy=%d seed=%d attn_split=%s rows26=%s\n", g_t1_g1 ? 2 : 1,
                         std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(), std::min(g_ctx.cap, rows - 1),
                         rows, g_ctx.need, g_ctx.agree ? 1 : 0, g_ctx.policy ? 1 : 0, g_ctx.seed_reject ? 1 : 0,
                         std::getenv("DS4_ATTN_SPLIT") ? std::getenv("DS4_ATTN_SPLIT") : "-", std::getenv("DS4_ROWS26") ? std::getenv("DS4_ROWS26") : "-");
            std::fprintf(g_ctx.log, "# t,req,pos,kind,match,proposed,kept,rows,ms,agree_trim%s\n", g_t1_g1 ? ",toks" : "");
            std::fflush(g_ctx.log);
            std::fprintf(stderr, "ds4: lane-v31 DS4_CTXDRAFT_LOG=%s: one line a decode step (flushed a request)\n", lp);
        }
    }
    if (rows > 1)
        std::fprintf(stderr,"ds4: lane-v31 DS4_CTXDRAFT=1: context drafts%s, at most %d a round, a match of %d+ tokens, %s, %s (DS4_CTXDRAFT_MAX %d "
                             "asked, verify windows of up to %d rows take the decode step's kernels; DS4_CTXDRAFT_MIN %d; verify only on a match)\n",
                     g_ctx.seed_reject ? " SEED=R (a test: every draft replaced by token 0)" : "", std::min(g_ctx.cap, rows - 1), g_ctx.need,
                     g_ctx.policy ? "the window by DraftPolicy (DS4_CTXDRAFT_POLICY=1)" : "the fixed rule",
                     g_ctx.agree ? "AGREE=1: only what the top matches agree on" : "the longest match", g_ctx.cap, rows, g_ctx.need);
    else
        std::fprintf(stderr, "ds4: lane-v31 DS4_CTXDRAFT=1 is off: %s\n",
                     m.draft_block() > 0 ? "the DSpark drafter is loaded (its drafts are used)"
                                         : m.seq_count() > 1 ? "not with --parallel" : "no verify window of 2 rows on the decode step's kernels");
}
static void ctx_begin(const strata::ds4::Model& m) {   // a request starts: nothing of the last one is kept
    if (!ctx_live(m)) return;
    g_ctx.sfx.reset();
    ++g_ctx.req;
    g_ctx.l_match = g_ctx.l_trim = 0;
    g_ctx.lookups = g_ctx.matched = g_ctx.declined = g_ctx.probes = g_ctx.shadows = 0;
    g_ctx.shadow.abandon();   // (lane-v37b: nothing followed across requests)
    g_ctx.match_sum = g_ctx.offered = g_ctx.kept = 0;
    g_ctx.index_ms = 0.0;
    g_ctx.v0 = g_rt.verify;
    g_ctx.s0 = g_rt.step;
    g_ctx.vr0 = g_rt.spec_rounds;
    g_ctx.st0 = g_rt.steps;
}
static void ctx_report(const strata::ds4::Model& m) {   // a request ends: its rounds of each kind and their time
    if (!ctx_live(m)) return;
    if (g_ctx.log != nullptr) std::fflush(g_ctx.log);
    const long vr = g_rt.spec_rounds - g_ctx.vr0, st = g_rt.steps - g_ctx.st0;
    if (g_ctx.dump && g_ctx.pol) {   // lane-v37b (DS4_CTXDRAFT_DUMP=1): the policy's state after this request (before its line: one read finds both)
        const strata::spec::DraftPolicy& pl = *g_ctx.pol;
        std::fprintf(stderr, "maya ds4 serve: context-draft policy (lane-v37b DS4_CTXDRAFT_DUMP): q by match length <6 %.3f (n %.1f), <12 %.3f "
                     "(n %.1f), <24 %.3f (n %.1f), 24+ %.3f (n %.1f); shadow weight %.2f; costs %s\n", pl.lookup_rate(3), pl.lookup_evidence(3),
                     pl.lookup_rate(6), pl.lookup_evidence(6), pl.lookup_rate(12), pl.lookup_evidence(12), pl.lookup_rate(24), pl.lookup_evidence(24),
                     pl.shadow(), pl.cost_table_text().c_str());
    }
    std::fprintf(stderr,
                 "maya ds4 serve: context drafts (lane-v31): %ld rounds verified, %ld plain steps (%ld lookups, %ld matched, %ld declined by the "
                 "policy; mean match %.1f tokens); %lld of %lld offered drafts kept, %.2f tokens a verified round; verify %.2f ms a round, "
                 "plain step %.2f ms; index %.1f ms; probes %ld\n",
                 vr, st, g_ctx.lookups, g_ctx.matched, g_ctx.declined, g_ctx.matched ? (double) g_ctx.match_sum / (double) g_ctx.matched : 0.0,
                 g_ctx.kept, g_ctx.offered, vr ? (double) (g_ctx.kept + vr) / (double) vr : 0.0, vr ? (g_rt.verify - g_ctx.v0) / (double) vr : 0.0,
                 st ? (g_rt.step - g_ctx.s0) / (double) st : 0.0, g_ctx.index_ms, g_ctx.probes);
}
// serve_one_loop sets g_no_draft (NULL = no cut): a DSpark window stops before the first draft in this list, so no token of the list is
// inside a window. The core cannot cut a window that the model kept (family.commit of DeepSeek has no window after a round).
static const std::vector<int>* g_no_draft = nullptr;
bool round(strata::ds4::Model& m, int tok, int room, bool spec, float conf_min, float temperature, float top_p, int top_k,
           float min_p, unsigned long long seed, unsigned long long& counter, std::vector<int>& out, int& offered,
           int& accepted, std::string& err, float cum_min = -1.0f) {
    out.clear();
    offered = accepted = 0;
    if (spec && room > 1 && m.draft_block() > 0) {
        std::vector<int> drafts;
        std::vector<float> conf;
        ++g_rt.rounds;
        static const bool tl_init = (tl_gate(false), true);
        (void) tl_init;
        tl_gate(true);
        const double rt0 = rt_now();
        const unsigned long long rs0 = rt_seq();
        if (!m.draft(tok, drafts, conf, err, temperature, top_p, top_k, min_p, seed, counter)) return false;
        g_rt.draft += rt_now() - rt0;
        tl_gate(false);
        g_rt.draft_d += rt_seq() - rs0;
        g_round_conf = conf;
        g_round_nd = (int) drafts.size();
        if (cum_min < 0) cum_min = dspark_cum_default(m);
        int keep = strata::ds4::dspark_keep_count(conf.data(), std::min({(int) drafts.size(), room - 1, g_spec_depth}), conf_min, cum_min);
        for (int i = 0; g_no_draft != nullptr && i < keep; ++i)
            if (std::find(g_no_draft->begin(), g_no_draft->end(), drafts[(size_t) i]) != g_no_draft->end()) keep = i;   // the window stops before it
        if (keep > 0) {
            drafts.resize((size_t) keep);
            int acc = 0, next = -1;
            const double rt1 = rt_now();
            const unsigned long long rs1 = rt_seq();
            if (!m.verify(tok, drafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
            g_rt.verify += rt_now() - rt1;
            g_rt.verify_d += rt_seq() - rs1;
            ++g_rt.spec_rounds;
            if (g_round_log != nullptr) {   // DS4_ROUND_LOG: tag, drafts offered, accepted, the confidences
                std::fprintf(g_round_log, "%s\t%d\t%d", g_round_tag.c_str(), keep, acc);
                for (int i = 0; i < keep; ++i) std::fprintf(g_round_log, "\t%.4f", g_round_conf[(size_t) i]);
                std::fprintf(g_round_log, "\n");
            }
            counter += (unsigned long long) acc + 1;
            for (int i = 0; i < acc; ++i) out.push_back(drafts[(size_t) i]);
            out.push_back(next);
            offered = keep;
            accepted = acc;
            return true;
        }
    }
    // one/ds-df2-eng (STRATA_ONE_DRAFTER=dflash2, core/one_df2.hpp): the DFlash2 drafts, verified by the same verify() as DSpark's;
    // unset: df2_live() is false at its first line (the parent path). No drafts: the context drafts below, then the plain step.
    if (spec && room > 1 && m.draft_block() == 0 && m.seq_count() == 1 && ds4_one_dr::df2_live(m.dim(), m.vocab())) {
        const int rows = m.ctx_rows();
        std::vector<int> drafts;
        int k = rows > 1 ? ds4_one_dr::df2_drafts(m.tokens(), (int64_t) m.pos(), (int32_t) tok, std::min(rows - 1, room - 1), drafts) : 0;
        for (int i = 0; i < k; ++i)   // (never an EOS as a draft, as the context drafts: the trunk alone ends an answer)
            if (std::find(g_ctx.eos.begin(), g_ctx.eos.end(), drafts[(size_t) i]) != g_ctx.eos.end() || (g_ctx.stop_on && g_ctx.is_stop(drafts[(size_t) i]))) {
                k = i;
                break;
            }
        if (g_ctx.stop_on && g_ctx.is_stop(tok)) k = 0;
        if (k > 0) {
            drafts.resize((size_t) k);
            int acc = 0, next = -1;
            ++g_rt.rounds;
            const double rt1 = rt_now();
            if (!m.verify(tok, drafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
            g_rt.verify += rt_now() - rt1;
            ++g_rt.spec_rounds;
            if (g_round_log != nullptr) std::fprintf(g_round_log, "%s\t%d\t%d\tdf2\n", g_round_tag.c_str(), k, acc);
            counter += (unsigned long long) acc + 1;
            for (int i = 0; i < acc; ++i) out.push_back(drafts[(size_t) i]);
            out.push_back(next);
            offered = k;
            accepted = acc;
            return true;
        }
    }
    // lane-v31 (DS4_CTXDRAFT=1): no DSpark drafter - the context's drafts, verified only when the context matches
    if (g_ctx.on && spec && room > 1 && ds4_one_dr::df2_lookup_beside()) {   // one/ds-df2-eng rev2: beside dflash2 only with STRATA_ONE_DRAFTER_LKT=1 (one switch value = one drafter)
        const int rows = ctx_rows(m);
        if (rows > 1) {
            const double tc0 = rt_now();
            const std::vector<int32_t>& h = m.tokens();   // (what the state holds: the prompt and every committed token before tok)
            const int kcap = std::min(g_ctx.cap, rows - 1);
            if (!g_ctx.sfx.made()) g_ctx.sfx.make(g_ctx.agree, g_ctx.log != nullptr, g_ctx.need, (size_t) m.max_context() + 4096);   // (sized as the generic engine's)
            if (g_ctx.policy && !g_ctx.pol) {
                g_ctx.pol.reset(new strata::spec::DraftPolicy(kcap + 1));
                g_ctx.pol->set_robust(true);
                ctx_seed_policy(*g_ctx.pol, g_ctx.agree);
                // lane-v37 (DS4_CTXDRAFT_PROBE=N, default 8; 0: the policy as before): a match length declined N times in a row is tried again
                const char* pe = std::getenv("DS4_CTXDRAFT_PROBE");
                const int every = pe != nullptr ? std::atoi(pe) : 8;
                g_ctx.pol->set_decline_probe(every);
                std::fprintf(stderr, "ds4: lane-v37 (DS4_CTXDRAFT_PROBE): %s\n", every > 0 ? "a match length the policy declined that many times in a row "
                             "is tried again with one draft" : "off - the policy as before");
                if (every > 0) std::fprintf(stderr, "ds4: lane-v37 probe every %d declined lookups of a match length\n", every);
                // lane-v37b (DS4_CTXDRAFT_SHADOW=1; unset or 0: lane-v37 as is, the parent): a declined lookup's drafts are checked against the
                // tokens the plain steps then produce - its length's acceptance learned without a verify round (weight 1: as a window)
                const char* se = std::getenv("DS4_CTXDRAFT_SHADOW");
                const bool sh_on = se != nullptr && std::atoi(se) != 0;   // (one/dslanehist: default off = the parent)
                g_ctx.pol->set_shadow(sh_on ? 1.0 : 0.0);
                if (sh_on) std::fprintf(stderr, "ds4: lane-v37b (DS4_CTXDRAFT_SHADOW): %s\n", sh_on ? "a declined lookup's drafts are compared with the "
                             "tokens the plain steps then produce, each such window counted as one that ran" : "off - lane-v37 as is");
            }
            CtxIndex& sfx = g_ctx.sfx;
            if (sfx.size() > h.size() || (sfx.size() > 0 && std::memcmp(sfx.history().data(), h.data(), sfx.size() * sizeof(int32_t)) != 0))
                sfx.reset();   // (the state went back or changed: another conversation, a restore)
            if (sfx.size() < h.size()) {
                const size_t have = sfx.size();
                sfx.append(h.data() + have, h.size() - have);
            }
            g_ctx.index_ms += rt_now() - tc0;
            const int kmax = std::min(kcap, room - 1);
            const long long pos0 = (long long) m.pos();
            int32_t y = (int32_t) tok, buf[8], lbuf[8];
            int k = 0, match = 0, k_long = -1;
            if (sfx.a) {   // the longest match; one shorter than DS4_CTXDRAFT_MIN is found (for the log) and not proposed
                k = sfx.a->propose_after(&y, 1, kmax, sfx.b ? lbuf : buf);
                match = sfx.a->last_match();
                if (match < g_ctx.need) k = 0;
            }
            if (sfx.b) {   // DS4_CTXDRAFT_AGREE=1: only what the top matches agree on (beside a: the log's "trimmed")
                if (sfx.a) k_long = k;
                k = sfx.b->propose_after(&y, 1, kmax, buf);
                if (k > 0) match = sfx.b->last_match();
            }
            const int trim = k_long >= 0 && k < k_long ? 1 : 0;
            g_ctx.l_match = match;
            g_ctx.l_trim = trim;
            ++g_ctx.lookups;
            for (int i = 0; i < k; ++i)   // (never an EOS as a draft: the trunk alone ends an answer, as in a plain decode)
                if (std::find(g_ctx.eos.begin(), g_ctx.eos.end(), (int) buf[i]) != g_ctx.eos.end()) {
                    k = i;
                    break;
                }
            if (g_ctx.stop_on && k > 0) {   // (lane-v35: the state never runs past a token the client may stop at - see CtxDraft)
                if (g_ctx.is_stop(tok)) k = 0;   // (right after one: a plain step, so a STOP that is on its way finds plain decoding's state)
                for (int i = 0; i < k; ++i)
                    if (g_ctx.is_stop((int) buf[i])) {   // (never drafted: it arrives as the trunk's own next token, the round's last)
                        k = i;
                        break;
                    }
            }
            if (k > 0 && g_ctx.pol) {   // the window that pays here: 1 .. k drafts, or none (the plain step)
                g_ctx.pol->set_context((long long) m.pos());
                const strata::spec::DraftPolicy::Pick pk = g_ctx.pol->choose(1, k, match);
                const int k_prop = k;   // (lane-v37b: the proposal before the policy's window)
                k = pk.lookup ? std::min(k, pk.t - 1) : 0;
                if (k == 0) {
                    ++g_ctx.declined;
                    g_ctx.pol->declined(match);   // (lane-v37: counts toward the next probe of this match length)
                    if (g_ctx.pol->shadow() > 0.0 && !g_ctx.shadow.active()) {   // (lane-v37b: its drafts followed against the plain steps)
                        int32_t sd[8];
                        for (int i = 0; i < k_prop; ++i) sd[i] = g_ctx.seed_reject ? 0 : buf[i];
                        g_ctx.shadow.start(match, sd, k_prop, pos0, (int32_t) tok);
                    }
                }
                if (pk.probe && k > 0) ++g_ctx.probes;
            }
            if (k > 0) {
                g_ctx.shadow.abandon();   // (lane-v37b: a verify round ends the shadow being followed, no observation)
                std::vector<int> drafts(buf, buf + k);
                if (g_ctx.seed_reject)
                    for (int& d : drafts) d = 0;
                int acc = 0, next = -1;
                ++g_rt.rounds;
                const double rt1 = rt_now();
                if (!m.verify(tok, drafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
                const double vms = rt_now() - rt1;
                g_rt.verify += vms;
                ++g_rt.spec_rounds;
                ++g_ctx.matched;
                g_ctx.match_sum += match;
                g_ctx.offered += k;
                g_ctx.kept += acc;
                if (g_ctx.pol) g_ctx.pol->observe(true, k + 1, acc, match, vms);
                {   // (trace/t1 G1: the drafts kept, then the trunk's own token)
                    int32_t t1_toks[kT1Toks];
                    int t1_n = 0;
                    if (g_t1_g1) {
                        for (int i = 0; i < acc && t1_n < kT1Toks - 1; ++i) t1_toks[t1_n++] = (int32_t) drafts[(size_t) i];
                        t1_toks[t1_n++] = (int32_t) next;
                    }
                    ctx_log(pos0, "verify", match, k, acc, k + 1, vms, trim, g_t1_g1 ? t1_toks : nullptr, t1_n);
                }
                g_ctx.l_match = g_ctx.l_trim = 0;
                if (g_round_log != nullptr) std::fprintf(g_round_log, "%s\t%d\t%d\tctx\t%d\n", g_round_tag.c_str(), k, acc, match);
                counter += (unsigned long long) acc + 1;
                for (int i = 0; i < acc; ++i) out.push_back(drafts[(size_t) i]);
                out.push_back(next);
                offered = k;
                accepted = acc;
                return true;
            }
        }
    }
    const double rt2 = rt_now();
    const unsigned long long rs2 = rt_seq();
    if (!m.step(tok, true, err)) return false;
    out.push_back(m.sample(temperature, top_p, top_k, min_p, seed, counter++));
    g_rt.step += rt_now() - rt2;
    g_rt.step_d += rt_seq() - rs2;
    ++g_rt.steps;
    if (g_ctx.pol || g_ctx.log != nullptr) {   // (lane-v31: a window of one row, one token - for the policy and the log)
        const double pms = rt_now() - rt2;
        if (g_ctx.pol) {
            g_ctx.pol->set_context((long long) m.pos() - 1);   // (review N-5: priced in this step's own context bucket)
            g_ctx.pol->observe(false, 1, 0, 0, pms);
            if (g_ctx.shadow.active()) {   // (lane-v37b: this step's token against the declined drafts being followed; after its time)
                const int y = out.back();
                const bool ends = y < 0 || g_ctx.is_stop(y) || std::find(g_ctx.eos.begin(), g_ctx.eos.end(), y) != g_ctx.eos.end();
                if (!ctx_live(m))
                    g_ctx.shadow.abandon();
                else if (g_ctx.shadow.feed(*g_ctx.pol, (long long) m.pos() - 1, (int32_t) tok, (int32_t) y, ends) >= 0)
                    ++g_ctx.shadows;
            }
        }
        {   // (trace/t1 G1: the token this step emitted)
            const bool t1_has = g_t1_g1 && !out.empty();   // (out.back() only when G1 is on and there is a token)
            const int32_t t1_tok = t1_has ? (int32_t) out.back() : 0;
            ctx_log((long long) m.pos() - 1, "plain", g_ctx.l_match, 0, 0, 1, pms, g_ctx.l_trim, t1_has ? &t1_tok : nullptr, t1_has ? 1 : 0);
        }
        g_ctx.l_match = g_ctx.l_trim = 0;
    }
    return true;
}

// A prompt's picture: where its span starts, its pixels (the server's resize: RGB rows, both sides multiples of the
// patch size), a hash of them; once encoded, its span's rows
struct Pic {
    int64_t start = 0;
    int width = 0, height = 0;
    uint64_t hash = 0;
    size_t len = 0;   // the span (0: not known yet)
    std::vector<uint8_t> rgb;
};

// GENI's file: int32 'DSI1', int32 count, then per picture int64 start, int32 width, int32 height and its
// height x width x 3 RGB bytes, in prompt order
namespace {
// After a fatal GPU error (an illegal memory access, a launch failure, a hardware exception) the device context is gone: every later
// CUDA / HIP call of this process fails, so an engine that keeps serving only turns each request into an error until someone restarts
// it (#4350, an unattended agent loop is dead).  The engine says so on stdout and exits; the server starts it again on the next
// request, like any engine death, and fails only the request in flight with a 503 (retryable).
bool gpu_fatal_text(const std::string& e) {
    static const char* const k[] = {"illegal memory access", "unspecified launch failure", "hardware exception", "illegal instruction",
                                    "misaligned address", "device-side assert", "uncorrectable ECC", "launch timed out",
                                    "launch failure", "device lost", "ERROR_DEVICE_LOST"};
    for (const char* w : k)
        if (e.find(w) != std::string::npos) return true;
    return false;
}
[[noreturn]] void die_gpu_fatal(const std::string& e) {
    std::fprintf(stderr, "ds4: fatal GPU error (%s): the GPU context cannot be used again, so the engine ends and the server starts it again\n",
                 e.c_str());
    std::fflush(stderr);
    std::printf("ERR fatal GPU error: %s\n", e.c_str());
    std::fflush(stdout);
    if (strata_one_env("STRATA_ONE_FAST_EXIT") != nullptr) strata_one_fatal_exit(3);   // one/wp2: the new switch; unset = the parent line below
    std::_Exit(3);   // (not a clean unwind: freeing device memory on a dead context can hang, as the Qwen engine's #224 exit knows)
}
}  // namespace

bool read_pics(const std::string& path, std::vector<Pic>& v, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "cannot open the pictures' file " + path;
        return false;
    }
    char magic[4] = {};
    int32_t n = 0;
    bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "DSI1", 4) == 0 && std::fread(&n, 4, 1, f) == 1 &&
              n >= 0 && n <= 4096;
    for (int i = 0; ok && i < n; ++i) {
        Pic p;
        int32_t wh[2] = {};
        ok = std::fread(&p.start, 8, 1, f) == 1 && std::fread(wh, 4, 2, f) == 2 && wh[0] > 0 && wh[1] > 0 &&
             (int64_t) wh[0] * wh[1] <= (64 << 20);
        if (!ok) break;
        p.width = wh[0], p.height = wh[1];
        p.rgb.resize((size_t) p.width * p.height * 3);
        ok = std::fread(p.rgb.data(), 1, p.rgb.size(), f) == p.rgb.size();
        uint64_t h = 1469598103934665603ull;   // FNV-1a over the size and the pixels
        for (int32_t x : wh)
            for (int b = 0; b < 4; ++b) h = (h ^ (uint8_t) (x >> (8 * b))) * 1099511628211ull;
        for (uint8_t b : p.rgb) h = (h ^ b) * 1099511628211ull;
        p.hash = h;
        v.push_back(std::move(p));
    }
    std::fclose(f);
    if (!ok) err = path + ": not a pictures' file (DSI1)";
    return ok;
}

// ---- Strata addition: teacher-forced scoring (the quality gate) -------------------------------------------------
// --score IDS.json --score-out RUN.tsv: every segment of a tools/quant_quality.py ids file (name + ids) is read through
// the model from a fresh state; per position the log-probability of the text's next token and the 64 most likely
// tokens go out in the STRATA_LOGPOS row format that `quant_quality.py compare` reads (natural logs, full-vocabulary
// log-softmax in double).  RUN.tsv.seg.json lists each segment's first line and size.
struct ScoreSeg {
    std::string name;
    std::vector<int> ids;
};

bool read_score_ids(const std::string& path, std::vector<ScoreSeg>& segs, std::string& err, int vocab = 0) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = path + ": cannot open";
        return false;
    }
    std::string s;
    char buf[1 << 16];
    size_t k;
    while ((k = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, k);
    std::fclose(f);
    size_t p = 0;
    for (;;) {
        const size_t n0 = s.find("\"name\"", p);
        if (n0 == std::string::npos) break;
        const size_t q0 = s.find('"', s.find(':', n0) + 1);
        const size_t q1 = s.find('"', q0 + 1);
        const size_t i0 = s.find("\"ids\"", q1);
        if (q0 == std::string::npos || q1 == std::string::npos || i0 == std::string::npos) break;
        const size_t b0 = s.find('[', i0), b1 = s.find(']', b0);
        if (b0 == std::string::npos || b1 == std::string::npos) break;
        ScoreSeg g;
        g.name = s.substr(q0 + 1, q1 - q0 - 1);
        g.ids = parse_ids(s.substr(b0 + 1, b1 - b0 - 1));
        segs.push_back(std::move(g));
        p = b1;
    }
    if (segs.empty()) {
        err = path + ": no segments (expected quant_quality.py's ids file)";
        return false;
    }
    // an ids file made with another model's tokenizer (the committed data/quant_quality/v1/set.ids.json is Qwen's: ids up to 248,069)
    // reads as nonsense here, or fails deep in a run: refuse it up front, naming the segment (the model's vocabulary: m.vocab())
    for (const ScoreSeg& g : segs)
        for (size_t i = 0; vocab > 0 && i < g.ids.size(); ++i)
            if (g.ids[i] < 0 || g.ids[i] >= vocab) {
                err = path + ": segment '" + g.name + "' has token id " + std::to_string(g.ids[i]) + " at position " + std::to_string(i) +
                      ", outside this model's vocabulary (0.." + std::to_string(vocab - 1) +
                      "): the ids file was made with another tokenizer (DeepSeek ids: tools/quant_quality.py ids with the pack's tokenizer folder)";
                return false;
            }
    return true;
}

int score(strata::ds4::Model& m, const std::string& ids_path, const std::string& out_path, int window, int eos) {
    std::vector<ScoreSeg> segs;
    std::string err;
    if (!read_score_ids(ids_path, segs, err, m.vocab())) {
        std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
        return 1;
    }
    // DS4_SCORE_PREFIX=N (a test of the long-prompt layer skip): the segments are joined into one stream, its first N
    // tokens are read as one prompt (logits of the last row only: the path a long prompt takes, where the skip applies)
    // and only the positions after them are scored, in windows
    const long long prefix_n = std::getenv("DS4_SCORE_PREFIX") ? std::atoll(std::getenv("DS4_SCORE_PREFIX")) : 0;
    if (prefix_n > 0 && segs.size() > 1) {
        ScoreSeg all;
        all.name = "concat";
        for (const ScoreSeg& sg : segs) all.ids.insert(all.ids.end(), sg.ids.begin(), sg.ids.end());
        segs.assign(1, all);
    }
    std::FILE* out = std::fopen(out_path.c_str(), "wb");
    std::FILE* sj = std::fopen((out_path + ".seg.json").c_str(), "wb");
    if (out == nullptr || sj == nullptr) {
        std::fprintf(stderr, "strata-dsv41: cannot write %s\n", out_path.c_str());
        return 1;
    }
    std::fprintf(sj, "{\"segments\": [");
    const int V = m.vocab();
    long long line = 0;
    std::vector<float> lg;
    std::vector<int> order;
    const double t0 = now_ms();
    for (size_t si = 0; si < segs.size(); ++si) {
        const std::vector<int>& ids = segs[si].ids;
        m.reset();
        const long long first = line;
        double sum_nll = 0.0;
        long long top1 = 0, cnt = 0;
        size_t a0 = 0;
        if (prefix_n > 0 && (size_t) prefix_n + 1 < ids.size()) {
            a0 = (size_t) prefix_n;
            if (!m.feed(ids.data(), (int) a0, 1, err)) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
                return 1;
            }
        }
        for (size_t a = a0; a + 1 < ids.size();) {
            const int T = (int) std::min<size_t>((size_t) window, ids.size() - 1 - a);   // (positions a .. a+T-1 are scored)
            if (!m.feed(ids.data() + a, T, T, err) || !m.logits(lg) || lg.size() < (size_t) T * (size_t) V) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.empty() ? "no logits" : err.c_str());
                return 1;
            }
            for (int t = 0; t < T; ++t) {
                const float* r = lg.data() + (size_t) t * (size_t) V;
                float mx = r[0];
                for (int v = 1; v < V; ++v) mx = std::max(mx, r[v]);
                double z = 0.0;
                for (int v = 0; v < V; ++v) z += std::exp((double) (r[v] - mx));
                const double lz = std::log(z) + (double) mx;
                order.resize((size_t) V);
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + 64, order.end(), [&](int x, int y) {
                    return r[x] > r[y] || (r[x] == r[y] && x < y);
                });
                const int tgt = ids[a + (size_t) t + 1];
                const double lt = (double) r[tgt] - lz;
                const double la = (double) r[order[0]] - lz;
                const double le = eos >= 0 && eos < V ? (double) r[eos] - lz : -1e30;
                // logp(target) with the end token left out of the distribution, as the engine's row has it
                const double lt_ne = tgt == eos ? lt : std::log(std::max(1e-300, std::exp(lt) / std::max(1e-300, 1.0 - std::exp(le))));
                std::fprintf(out, "%zu\t%d\t%.6f\t%d\t%.6f\t%d\t%.6f\t%.6f", a + (size_t) t, tgt, lt, order[0], la,
                             order[0] == tgt ? 1 : 0, le, lt_ne);
                for (int j = 0; j < 64; ++j) std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) r[order[(size_t) j]] - lz);
                std::fprintf(out, "\n");
                ++line;
                ++cnt;
                top1 += order[0] == tgt;
                sum_nll -= lt;
            }
            a += (size_t) T;
        }
        std::fprintf(sj, "%s{\"name\": \"%s\", \"first_line\": %lld, \"end_line\": %lld, \"n\": %lld, \"ppl\": %.6f, \"top1\": %.6f}", si ? ", " : "",
                     segs[si].name.c_str(), first, first + cnt, cnt, std::exp(sum_nll / (double) std::max(1LL, cnt)),
                     (double) top1 / (double) std::max(1LL, cnt));
        std::fprintf(stderr, "score %s: %lld positions, ppl %.4f, top-1 %.4f (%.0f s)\n", segs[si].name.c_str(), cnt,
                     std::exp(sum_nll / (double) std::max(1LL, cnt)), (double) top1 / (double) std::max(1LL, cnt),
                     (now_ms() - t0) / 1000.0);
        std::fflush(out);
    }
    std::fprintf(sj, "]}\n");
    std::fclose(sj);
    std::fclose(out);
    return 0;
}
// ---- Strata H100 addition: profile run -------------------------------------------------------------------------
// --profile-run IDS.json: every segment is fed through the model from a fresh state (no logits); the engine's expert
// profile (--expert-profile FILE, counts a layer and expert) and DS4_TRACE collect the routing.  The profile is saved
// every 10 segments.  --window sets the chunk (a chunked prompt path above 16).
int profile_run(strata::ds4::Model& m, const std::string& ids_path, int window) {
    std::vector<ScoreSeg> segs;
    std::string err;
    if (!read_score_ids(ids_path, segs, err, m.vocab())) {
        std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
        return 1;
    }
    const double t0 = now_ms();
    long long tot = 0;
    for (size_t si = 0; si < segs.size(); ++si) {
        const std::vector<int>& ids = segs[si].ids;
        m.reset();
        for (size_t a = 0; a < ids.size();) {
            const int T = (int) std::min<size_t>((size_t) window, ids.size() - a);
            if (!m.feed(ids.data() + a, T, 0, err)) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
                return 1;
            }
            a += (size_t) T;
        }
        tot += (long long) ids.size();
        std::fprintf(stderr, "profile-run %zu/%zu %s: %zu tokens, %lld in all, %.0f s, %.1f tok/s\n", si + 1, segs.size(),
                     segs[si].name.c_str(), ids.size(), tot, (now_ms() - t0) / 1000.0, 1000.0 * (double) tot / (now_ms() - t0));
        if ((si + 1) % 10 == 0) m.save_profile();
    }
    m.save_profile();
    return 0;
}
// ---- Strata H100 addition: DSpark acceptance log ---------------------------------------------------------------
// --spec-eval IDS.json --n N: each segment is a prompt: fed from reset, then N greedy tokens decoded with the drafter, every
// draft verified (--dspark-conf 0); DS4_ROUND_LOG=file gets a line a round (segment name, drafts, accepted, confidences).
int spec_eval(strata::ds4::Model& m, const std::string& ids_path, int n, int window, float conf_min, bool spec) {
    std::vector<ScoreSeg> segs;
    std::string err;
    if (!read_score_ids(ids_path, segs, err, m.vocab())) {
        std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
        return 1;
    }
    if (const char* f = std::getenv("DS4_ROUND_LOG")) g_round_log = std::fopen(f, "wb");
    const double t0 = now_ms();
    for (size_t si = 0; si < segs.size(); ++si) {
        const std::vector<int>& ids = segs[si].ids;
        g_round_tag = segs[si].name;
        m.reset();
        for (size_t a = 0; a < ids.size();) {
            const int T = (int) std::min<size_t>((size_t) window, ids.size() - a);
            const bool last = a + (size_t) T == ids.size();
            if (!m.feed(ids.data() + a, T, last ? 1 : 0, err)) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
                return 1;
            }
            a += (size_t) T;
        }
        unsigned long long counter = 0;
        int tok = m.sample(0.0f, 1.0f, 1, 0.0f, 1, counter++);
        std::vector<int> got;
        int emitted = 1;
        long long rounds = 0, acc_all = 0;
        bool stop = false;
        while (emitted < n && !stop) {
            int off = 0, acc = 0;
            if (!round(m, tok, n - emitted, spec, conf_min, 0.0f, 1.0f, 1, 0.0f, 1, counter, got, off, acc, err)) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
                return 1;
            }
            ++rounds;
            acc_all += acc;
            for (int t : got) {
                ++emitted;
                if (t == 1) stop = true;
            }
            tok = got.back();
        }
        std::fprintf(stderr, "spec-eval %zu/%zu %s: prompt %zu, %d tokens, %lld rounds, %.2f tokens a round, accepted %lld (%.0f s)\n", si + 1,
                     segs.size(), segs[si].name.c_str(), ids.size(), emitted, rounds, (double) (emitted - 1) / (double) std::max(1LL, rounds),
                     acc_all, (now_ms() - t0) / 1000.0);
        if (g_round_log != nullptr) std::fflush(g_round_log);
    }
    return 0;
}
// --multi-check (tests, with --parallel N): N conversations - the first len - 5 i tokens of the --ids prompt each -
// decode n greedy tokens alone (a plain step at a time, one conversation after another), then all of them together
// (Model::step_multi).  Each row's logits must be its own step's alone bit for bit, its tokens the same.  (The times
// are the steps' alone and together on tiers the first pass warmed; the server's real questions are the measure.)
int check_multi(strata::ds4::Model& m, const std::vector<int>& ids, int n) {
    const int N = m.seq_count(), V = m.vocab();
    std::string err;
    std::vector<std::vector<int>> prompts((size_t) N);
    for (int i = 0; i < N; ++i) {
        const size_t len = ids.size() > (size_t) (5 * i + 2) ? ids.size() - (size_t) (5 * i) : ids.size();
        prompts[(size_t) i].assign(ids.begin(), ids.begin() + (long) len);
    }
    const auto prompt = [&](int i) -> bool {
        m.seq_bind(i);
        m.reset();
        const std::vector<int>& p = prompts[(size_t) i];
        for (size_t done = 0; done < p.size();) {
            const size_t k = std::min<size_t>((size_t) m.feed_unit(), p.size() - done);
            if (!m.feed(p.data() + done, (int) k, done + k == p.size() ? 1 : 0, err)) return false;
            done += k;
        }
        return true;
    };
    std::vector<std::vector<int>> alone((size_t) N), together((size_t) N);
    std::vector<std::vector<std::vector<float>>> lg_alone((size_t) N);
    std::vector<float> lg;
    double ms_alone = 0, ms_together = 0;
    for (int i = 0; i < N; ++i) {
        if (!prompt(i)) {
            std::fprintf(stderr, "multi check: %s\n", err.c_str());
            return 1;
        }
        int tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
        alone[(size_t) i].push_back(tok);
        const double t0 = now_ms();
        for (int k = 1; k < n; ++k) {
            if (!m.step(tok, true, err) || !m.logits(lg)) {
                std::fprintf(stderr, "multi check: %s\n", err.c_str());
                return 1;
            }
            lg_alone[(size_t) i].push_back(lg);
            tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
            alone[(size_t) i].push_back(tok);
        }
        ms_alone += now_ms() - t0;
    }
    for (int i = 0; i < N; ++i) {
        if (!prompt(i)) {
            std::fprintf(stderr, "multi check: %s\n", err.c_str());
            return 1;
        }
        together[(size_t) i].push_back(m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0));
    }
    long long rows = 0, same_rows = 0;
    double max_d = 0;
    std::vector<int> sv((size_t) N), tv((size_t) N);
    // lane-v41 (DS4_ILV_ROLL=1): together as the server's rolling words run them (Model::step_multi_roll), every row's logits
    // handed out before its token is taken - the same comparison, row by row.  As the server runs them: several rolls, the answers
    // ending at different words (conversation i once after n - 1 - 3 i of its tokens, then on again in the next roll, as a new
    // request on the same conversation) and the last one declining a token once (-1) - so the empty requests, a round with fewer
    // live rows and the -1 path all run; a conversation left alone takes its own step, as the server's lone answer does
    bool rolled = false;
    if (std::getenv("DS4_ILV_ROLL") != nullptr && std::atoi(std::getenv("DS4_ILV_ROLL")) != 0 && m.roll_take(N)) {
        std::vector<int> brk((size_t) N, 0), declined((size_t) N, 0), rs, rv, pend;
        for (int i = 0; i < N; ++i) brk[(size_t) i] = std::max(2, n - 1 - 3 * i);
        long long rolls = 0, lone = 0;
        const double t0 = now_ms();
        for (;;) {
            rs.clear();
            rv.clear();
            for (int i = 0; i < N; ++i)
                if (together[(size_t) i].size() < (size_t) n) {
                    rs.push_back(i);
                    rv.push_back(together[(size_t) i].back());
                }
            if (rs.empty()) break;
            const int nr = (int) rs.size();
            const auto on_logits = [&](int r, const float* b) {
                const int i = rs[(size_t) r];
                const size_t k = together[(size_t) i].size();   // (the logits after its token k - 1)
                if (k < 1 || k >= (size_t) n || together[(size_t) i][k - 1] != alone[(size_t) i][k - 1]) return;
                const float* a = lg_alone[(size_t) i][k - 1].data();
                ++rows;
                if (std::memcmp(a, b, (size_t) V * 4) == 0) ++same_rows;
                else
                    for (int v = 0; v < V; ++v) max_d = std::max(max_d, (double) std::fabs(a[v] - b[v]));
            };
            if (nr == 1) {   // (alone: its own step)
                const int i = rs[0];
                m.seq_bind(i);
                if (!m.step(rv[0], true, err) || !m.logits(lg) || lg.size() < (size_t) V) {
                    std::fprintf(stderr, "multi check: %s\n", err.empty() ? "no logits" : err.c_str());
                    return 1;
                }
                on_logits(0, lg.data());
                together[(size_t) i].push_back(m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0));
                ++lone;
                continue;
            }
            const auto on_tok = [&](int r, int t) -> int {
                const int i = rs[(size_t) r];
                together[(size_t) i].push_back(t);
                const size_t k = together[(size_t) i].size();
                if (k >= (size_t) n) return 0;
                if (i == N - 1 && !declined[(size_t) i] && k == (size_t) (n / 2)) {   // (kept by the caller, fed in the next roll)
                    declined[(size_t) i] = 1;
                    return -1;
                }
                if (brk[(size_t) i] > 0 && k >= (size_t) brk[(size_t) i]) {   // (this answer ends here; the conversation goes on next roll)
                    brk[(size_t) i] = 0;
                    return 0;
                }
                return 1;
            };
            pend.assign((size_t) nr, -1);
            if (!m.step_multi_roll(rs.data(), rv.data(), nr, n, on_tok, on_logits, pend.data(), err)) {
                std::fprintf(stderr, "multi check: %s\n", err.c_str());
                return 1;
            }
            ++rolls;
            for (int r = 0; r < nr; ++r)
                if (pend[(size_t) r] >= 0 && together[(size_t) rs[(size_t) r]].size() < (size_t) n)
                    together[(size_t) rs[(size_t) r]].push_back(pend[(size_t) r]);
        }
        ms_together += now_ms() - t0;
        std::printf("multi check: lane-v41 rolled %d conversations in %lld rolls, %lld lone steps (Model::step_multi_roll; answers ended at "
                    "different words, a token declined once)\n", N, rolls, lone);
        rolled = true;
    }
    for (int k = 1; k < n && !rolled; ++k) {
        for (int i = 0; i < N; ++i) {
            sv[(size_t) i] = i;
            tv[(size_t) i] = together[(size_t) i].back();
        }
        const double t0 = now_ms();
        if (!m.step_multi(sv.data(), tv.data(), N, err) || !m.logits(lg) || lg.size() < (size_t) N * V) {
            std::fprintf(stderr, "multi check: %s\n", err.empty() ? "no logits" : err.c_str());
            return 1;
        }
        for (int i = 0; i < N; ++i) together[(size_t) i].push_back(m.sample_multi(i, 0.0f, 1.0f, 0, 0.0f, 0, 0));
        ms_together += now_ms() - t0;
        for (int i = 0; i < N; ++i) {   // (while the tokens agree: the same history, so the same logits are due)
            if (together[(size_t) i][(size_t) k - 1] != alone[(size_t) i][(size_t) k - 1]) continue;
            const float* a = lg_alone[(size_t) i][(size_t) k - 1].data();
            const float* b = lg.data() + (size_t) i * V;
            ++rows;
            if (std::memcmp(a, b, (size_t) V * 4) == 0) ++same_rows;
            else
                for (int v = 0; v < V; ++v) max_d = std::max(max_d, (double) std::fabs(a[v] - b[v]));
        }
    }
    bool tokens_same = true;
    for (int i = 0; i < N; ++i) {
        size_t d = 0;
        while (d < alone[(size_t) i].size() && alone[(size_t) i][d] == together[(size_t) i][d]) ++d;
        const bool same = d == alone[(size_t) i].size();
        tokens_same = tokens_same && same;
        std::printf("multi check: conversation %d (%zu prompt tokens): %d tokens %s", i, prompts[(size_t) i].size(), n,
                    same ? "the same alone and together\n" : "");
        if (!same) std::printf("differ from token %zu on\n", d);
    }
    const double steps = (double) (n - 1);
    std::printf("multi check: %d conversations x %d tokens: logits bit for bit in %lld of %lld rows (max |d| %.3g); "
                "tokens the same: %s; alone %.2f tok/s, together %.2f tok/s in all (x%.2f)\n",
                N, n, same_rows, rows, max_d, tokens_same ? "yes" : "NO",
                ms_alone > 0 ? 1000.0 * steps * N / ms_alone : 0.0, ms_together > 0 ? 1000.0 * steps * N / ms_together : 0.0,
                ms_together > 0 ? ms_alone / ms_together : 0.0);
    // ... then with the drafter, greedy, so the tokens alone are due again - every draft verified, whatever its
    // confidence, so rejected windows are undone often: each conversation alone (draft / verify, one conversation's
    // rounds), then together (step_multi_spec / verify_multi, as the server's rounds, each conversation's drafts its
    // share of a window) with the drafts made one conversation after another, then in one drafter pass (draft_multi)
    bool spec_same = true;
    double ms_spec_alone = 0;
    for (int pass = 0; pass < 3 && m.draft_block() > 0; ++pass) {
        std::vector<std::vector<int>> spec_t((size_t) N);
        long long offered = 0, kept = 0, rounds = 0, one_pass = 0;
        double ms_spec = 0;
        for (int i = 0; i < N; ++i) {
            if (!prompt(i)) {
                std::fprintf(stderr, "multi check: %s\n", err.c_str());
                return 1;
            }
            spec_t[(size_t) i].push_back(m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0));
        }
        if (pass == 0)
            for (int i = 0; i < N; ++i) {
                std::vector<int>& got = spec_t[(size_t) i];
                m.seq_bind(i);
                const double t0 = now_ms();
                while ((int) got.size() < n) {
                    const int room = std::min(m.verify_max(), n - (int) got.size());
                    std::vector<int> drafts;
                    std::vector<float> conf;
                    int acc = 0, next = -1;
                    if (room > 1 && !m.draft(got.back(), drafts, conf, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    if ((int) drafts.size() > room - 1) drafts.resize((size_t) std::max(0, room - 1));
                    if (drafts.empty()) {
                        if (!m.step(got.back(), true, err)) {
                            std::fprintf(stderr, "multi check: %s\n", err.c_str());
                            return 1;
                        }
                        next = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
                    } else if (!m.verify(got.back(), drafts, 0.0f, 1.0f, 0, 0.0f, 0, 0, acc, next, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    got.insert(got.end(), drafts.begin(), drafts.begin() + acc);
                    got.push_back(next);
                    offered += (long long) drafts.size();
                    kept += acc;
                    ++rounds;
                }
                ms_spec += now_ms() - t0;
            }
        else {
            const int share = m.verify_max() / N;
            const double t0 = now_ms();
            for (;;) {
                std::vector<int> sv;
                for (int i = 0; i < N; ++i)
                    if ((int) spec_t[(size_t) i].size() < n) sv.push_back(i);
                if (sv.empty()) break;
                const int k = (int) sv.size();
                std::vector<std::vector<int>> rws((size_t) k), drafts((size_t) k);
                std::vector<const int*> tp((size_t) k);
                std::vector<int> lens((size_t) k), dsv, dys, dix;
                for (int j = 0; j < k; ++j) {
                    const std::vector<int>& got = spec_t[(size_t) sv[(size_t) j]];
                    if (std::min(share, n - (int) got.size()) > 1) {
                        dsv.push_back(sv[(size_t) j]);
                        dys.push_back(got.back());
                        dix.push_back(j);
                    }
                }
                const int nd = (int) dsv.size();
                if (pass == 2 && nd > 1 && m.can_draft_multi(dsv.data(), nd)) {
                    std::vector<std::vector<int>> dd;
                    std::vector<std::vector<float>> cc;
                    if (!m.draft_multi(dsv.data(), dys.data(), nd, dd, cc, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    for (int j = 0; j < nd; ++j) drafts[(size_t) dix[(size_t) j]] = dd[(size_t) j];
                    ++one_pass;
                } else
                    for (int j = 0; j < nd; ++j) {
                        std::vector<float> conf;
                        m.seq_bind(dsv[(size_t) j]);
                        if (!m.draft(dys[(size_t) j], drafts[(size_t) dix[(size_t) j]], conf, err)) {
                            std::fprintf(stderr, "multi check: %s\n", err.c_str());
                            return 1;
                        }
                    }
                for (int j = 0; j < k; ++j) {
                    const std::vector<int>& got = spec_t[(size_t) sv[(size_t) j]];
                    const int room = std::min(share, n - (int) got.size());
                    if ((int) drafts[(size_t) j].size() > room - 1) drafts[(size_t) j].resize((size_t) std::max(0, room - 1));
                    rws[(size_t) j].push_back(got.back());
                    rws[(size_t) j].insert(rws[(size_t) j].end(), drafts[(size_t) j].begin(), drafts[(size_t) j].end());
                    tp[(size_t) j] = rws[(size_t) j].data();
                    lens[(size_t) j] = (int) rws[(size_t) j].size();
                }
                if (!m.step_multi_spec(sv.data(), tp.data(), lens.data(), k, err)) {
                    std::fprintf(stderr, "multi check: %s\n", err.c_str());
                    return 1;
                }
                for (int j = 0; j < k; ++j) {
                    int acc = 0, next = -1;
                    if (!m.verify_multi(j, drafts[(size_t) j], 0.0f, 1.0f, 0, 0.0f, 0, 0, acc, next, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    std::vector<int>& got = spec_t[(size_t) sv[(size_t) j]];
                    got.insert(got.end(), drafts[(size_t) j].begin(), drafts[(size_t) j].begin() + acc);
                    got.push_back(next);
                    offered += (long long) drafts[(size_t) j].size();
                    kept += acc;
                }
                ++rounds;
            }
            ms_spec = now_ms() - t0;
        }
        if (pass == 0) ms_spec_alone = ms_spec;
        bool same_all = true;
        for (int i = 0; i < N; ++i) {
            size_t d = 0;
            while (d < alone[(size_t) i].size() && alone[(size_t) i][d] == spec_t[(size_t) i][d]) ++d;
            const bool same = d == alone[(size_t) i].size();
            same_all = same_all && same;
            if (!same) std::printf("multi check: conversation %d with the drafter (pass %d): differs from token %zu on\n", i, pass, d);
        }
        spec_same = spec_same && same_all;
        static const char* const what[3] = {"alone with the drafter", "together, drafts one after another",
                                            "together, drafts in one pass"};
        std::printf("multi check: %d conversations x %d tokens %s: tokens the same: %s; %lld rounds%s, drafts %lld of "
                    "%lld kept; %.2f tok/s in all (x%.2f over together without, x%.2f over alone with the drafter)\n",
                    N, n, what[pass], same_all ? "yes" : "NO", rounds,
                    pass == 2 ? (" (" + std::to_string(one_pass) + " drafted in one pass)").c_str() : "", kept, offered,
                    ms_spec > 0 ? 1000.0 * steps * N / ms_spec : 0.0, ms_spec > 0 ? ms_together / ms_spec : 0.0,
                    ms_spec > 0 ? ms_spec_alone / ms_spec : 0.0);
    }
    return tokens_same && spec_same && same_rows == rows ? 0 : 1;
}

// ---- D-LOOP: --serve runs the ONE main of the core (src/one/one_main.cpp) through ds4_one_seam.hpp. ----

// The switches of the old loop that the one loop has no part for: ONE fault line and exit 2 before the load (no silent other behavior; the form
// of ink_main.cpp serve_one_loop).
const char* one_loop_refusal(bool vision_asked, bool vision_resident) {
    const auto on = [](const char* k) {
        const char* v = std::getenv(k);
        return v != nullptr && std::atoi(v) != 0;
    };
    const char* reuse = std::getenv("STRATA_DS4_REUSE");
    const char* sched = strata_one_env("STRATA_ONE_SCHED");
    return reuse != nullptr && std::atoi(reuse) == 0 ? "STRATA_DS4_REUSE=0"
         : on("STRATA_DS4_READ_PIECES") ? "STRATA_DS4_READ_PIECES"
         : on("DS4_ILV_ROLL") ? "DS4_ILV_ROLL"
         : std::getenv("DS4_SERVE_DUMP") != nullptr ? "DS4_SERVE_DUMP"
         : sched != nullptr && (std::strcmp(sched, "ser") == 0 || std::strcmp(sched, "lcp") == 0) ? "STRATA_ONE_SCHED=ser or lcp"
         : vision_resident ? "--vision-resident"
         : vision_asked ? "--vision on"
         : nullptr;
}

// The free video memory now. One owner: the Start of the seam (the card reads of the one main) and the load of main() (the boot baseline: ds4_one_seam::load_booting) call this one.
bool dev_free_cuda(int64_t* free_b, std::string* why) {
    strata::one::vg::VramCudaDev d{0};
    if (cudaGetDevice(&d.dev) != cudaSuccess) d.dev = 0;
    size_t f = 0, t = 0;
    if (!strata::one::vg::vram_cuda_mem(&d, &f, &t)) {
        if (why != nullptr) *why = "cudaMemGetInfo failed";
        return false;
    }
    *free_b = (int64_t) f;
    return true;
}

// The acts of this file that the one loop calls (ds4_one_seam.hpp), then the ONE main. The model is loaded.
// HS-4 (hot swap): `o` are the options of the load (a swap loads the next pack with them) and eos_given says that --eos was on the command line. Without --eos the stop ids are
// those of <pack>/ds4.txt (else the list of the main), as the facts file of the seam holds them.
// HS4-B1: `boot` is the card state from before the load (main() read it with load_booting): the one main takes it as the boot baseline of the swap rows.
int serve_one_loop(strata::ds4::Model& m, const std::string& eos_list, bool spec, float conf_min, const std::string& pack, int max_slots,
                   const strata::ds4::Options& o, bool eos_given, const ds4_one_seam::Boot& boot) {
    const std::vector<int> eos = eos_given ? parse_ids(eos_list) : ds4_family::pack_stops(pack, parse_ids(eos_list));
    g_ctx.eos = eos;       // as serve() (lane-v31: a context draft is never one of these)
    g_no_draft = &g_ctx.eos;   // a DSpark window of round() stops before an end token too
    ctx_stops_load(pack);  // as serve() (lane-v35)
    {   // as serve(): the one KV decision of the core with the layer table of the model (STRATA_ONE_KV_FMT unset = no output)
        const std::vector<strata_kv_layer> kvt = ds4_one_pfx::kv_table(m.kv_sources());
        (void) ds4_one_pfx::kv_decide(kvt.data(), static_cast<int>(kvt.size()), 0);
    }
    const size_t nseq = (size_t) std::max(1, m.seq_count());
    std::vector<char> cool(nseq, 0);                  // a round whose drafts were all below the floor: the next one does without the drafter
    std::vector<unsigned long long> counter(nseq, 0);
    ds4_one_seam::Start st;
    st.model = &m;
    st.park_port = ds4_family::make_park_port(&m);
    st.spec = spec;
    // one decode round, as serve() runs it: the greedy picks and no penalty (the core sends only such rows here; the others sample on the host)
    st.round = [&](int slot, int tok, int room, std::vector<int>& out, int& offered, std::string& err) {
        m.set_penalties(0, 1.0f, 0.0f, 0.0f);
        int off = 0, acc = 0;
        const bool try_spec = spec && cool[(size_t) slot] == 0;
        if (!round(m, tok, room, try_spec, conf_min, 0.0f, 1.0f, 64, 0.0f, 0, counter[(size_t) slot], out, off, acc, err)) return false;
        cool[(size_t) slot] = try_spec && off == 0 && !ctx_live(m) ? 1 : 0;
        offered = off;
        return true;
    };
    st.req_start = [&](int slot) {
        cool[(size_t) slot] = 0;
        ctx_begin(m);
    };
    st.req_end = [&](int) {   // (the seam runs the strict line of the hub before this)
        ctx_report(m);
        m.save_profile();
    };
    st.model_error = [](const std::string& e) {
        if (gpu_fatal_text(e)) die_gpu_fatal(e);
    };
    st.keep = [&m, conf_min](const float* conf, int n) {
        return strata::ds4::dspark_keep_count(conf, std::min(n, g_spec_depth), conf_min, dspark_cum_default(m));
    };
    // The core drafts only when STRATA_ONE_DRAFTER names a kind. serve() drafts with no such switch (DSpark when loaded, else the context drafts of
    // DS4_CTXDRAFT), so an unset switch gets the name of what serve() would run. --dspark off: no draft, as serve().
    const char* named = strata_dr_env_drafter();
    if (spec && (m.draft_block() > 0 || g_ctx.on) && (named == nullptr || named[0] == '\0')) {
        const char* kind = m.draft_block() > 0 ? "dspark" : "lookup";
        strata_one_setenv("STRATA_ONE_DRAFTER", kind);
        std::fprintf(stderr, "ds4: STRATA_ONE_DRAFTER is unset: %s, as the old loop drafts here\n", kind);
        // B-3: as ds4_one_dr::apply() for a named kind (it ran before the load, with the switch unset): the context drafts run on the core lookup
        // (one_lookup.hpp), not on the classes of the old loop, and the STATE group "drafter" stands.
        if (m.draft_block() == 0) ds4_one_dr::lookup_by_one() = true;
        ds4_one_wp2::report_drafter(true, true, nullptr);
    }
static const strata::ds4::Model* g_loop_model = nullptr;

    // B-4: the names that the hub or the load put into the OS environment. The one main resolves the data files again: these are no user rows there.
    for (const std::string& n : ds4_one_hub::env_names())
        if (n != "CUDA_MODULE_LOADING" && ds4_one_hub::user_env_names().count(n) == 0) st.made_env.push_back(n);
    st.pack = pack;
    const char* facts = strata_one_env("STRATA_ONE_MODEL");
    st.facts_base = facts != nullptr ? facts : "";
    st.eos = eos;
    st.eos_given = eos_given;
    st.opts = o;
    st.on_swap_open = [](const std::string& next_pack, const std::vector<int>& stops) {   // a swap loaded the model of another pack: the stop ids and context-draft state are its own
        g_ctx.eos = stops;
        g_no_draft = &g_ctx.eos;
        g_ctx.stop_tok.clear();
        g_ctx.stop_n = 0;
        g_ctx.learned = 0;   // (the tokens that clients stopped at were of the old pack)
        g_ctx.pol.reset();
        g_ctx.sfx.a.reset();
        g_ctx.sfx.b.reset();
        g_ctx.shadow.abandon();
        g_ctx.last_cancel = false;
        g_ctx.last_prompt = 0;
        g_ctx.req = 0;
        ctx_stops_load(next_pack);
        if (g_loop_model != nullptr) std::fprintf(stderr, "%s", g_loop_model->describe().c_str());
    };
    st.max_slots = max_slots;
    st.max_ctx = m.max_context();
    st.dev_free = dev_free_cuda;
    st.boot = boot;
    st.post_close_reset = [&m, &o]() { m.reset_devices(o.gpus); };
    ds4_one_seam::Seam seam(st);
    g_loop_model = &m;
    std::string why;
    const int rc = seam.run_main(std::vector<std::string>(), &why);
    g_loop_model = nullptr;
    if (rc == 2 && !why.empty()) return strata_one_fault(stderr, "DS4_SEAM", why.c_str());   // the facts file; the one main writes its own fault lines
    return rc;
}

}  // namespace

#ifndef DS4_BUILD_ID
#define DS4_BUILD_ID "unknown"
#endif

// arch step 1 (build-work/ENGINE-ARCHITECTURE-OFFLOAD-v2.md; review RC-6 - print only): one start line, the build and every DS4_* /
// STRATA_DS4_* switch the environment sets, with its value as every read site sees it (the engine sets, puts or unsets none: the
// lint env_write in lints/ checks that).  No switch is read or converted here.
#if !defined(_WIN32)
extern char** environ;
#endif
static void ds4_config_line() {
#if defined(_WIN32)
    char** env = _environ;
#else
    char** env = environ;
#endif
    std::vector<std::string> on;
    for (char** e = env; e != nullptr && *e != nullptr; ++e)
        if (std::strncmp(*e, "DS4_", 4) == 0 || std::strncmp(*e, "STRATA_DS4_", 11) == 0) on.emplace_back(*e);
    std::sort(on.begin(), on.end());
    std::string s;
    for (const std::string& x : on) s += " " + x;
    std::fprintf(stderr, "ds4 config: build %s; %zu DS4_* / STRATA_DS4_* switches set:%s\n", DS4_BUILD_ID, on.size(), on.empty() ? " none" : s.c_str());
}

#if defined(STRATA_METAL)
#include "sampler_stat.inc"
#endif
static int ds4_cli(int argc, char** argv) {
    strata::ds4::os::fine_timer();
    strata::platform::restore_normal_io_priority();   // #4733
#if defined(STRATA_METAL)
    if (argc > 1 && std::string(argv[1]) == "--sampler-test") return sampler_stat::run(argc - 1, argv + 1);   // (the sampler's statistics harness)
#endif
#if defined(__APPLE__)
    if (std::getenv("DS4_BT")) {   // a crash prints where it was (no debugger on the Mac box)
        signal(SIGSEGV, [](int) { void* fr[40]; const int n = backtrace(fr, 40); backtrace_symbols_fd(fr, n, 2); _exit(139); });
        signal(SIGBUS, [](int) { void* fr[40]; const int n = backtrace(fr, 40); backtrace_symbols_fd(fr, n, 2); _exit(138); });
        signal(SIGABRT, [](int) { void* fr[40]; const int n = backtrace(fr, 40); backtrace_symbols_fd(fr, n, 2); _exit(134); });
    }
#endif
    strata::ds4::Options o;
    std::string ids_s, dump, eos = "1";
    int n = 0, window = 0;   // (0: the model's feed unit - a whole prompt on the chunked path; 16 for the scoring runs)
    bool spec = true;
    float temp = 0.0f;   // the CLI's sampling (0: greedy)
    unsigned long long cli_seed = 1;
    bool serve_mode = false, multi_check = false, vision_resident = false, vision_lazy_asked = false;   // (--vision-lazy: the default now, still accepted)
    bool pack_info_mode = false;
    std::string images, enc_rgb, enc_out;
    std::string score_ids, score_out, prof_ids, spec_ids;
    int enc_w = 0, enc_h = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--pack") o.pack = val("--pack");
        else if (a == "--gpus") {
            for (int g : parse_ids(val("--gpus"))) o.gpus.push_back(g);
        } else if (a == "--max-context") o.max_context = std::atoll(val("--max-context").c_str());
        else if (a == "--reserve-mib") o.reserve_mib = std::atoll(val("--reserve-mib").c_str());
        else if (a == "--vram-experts") { o.vram_experts = std::atof(val("--vram-experts").c_str()); o.vram_experts_auto = false; }
        else if (a == "--cpu-threads") o.cpu_threads = std::atoi(val("--cpu-threads").c_str());
        else if (a == "--expert-profile") o.profile = val("--expert-profile");
        else if (a == "--profile-readonly") o.profile_readonly = true;   // (read the placement, never write the counts back)
        else if (a == "--ssd-cache") o.ssd_cache_gb = std::atof(val("--ssd-cache").c_str());
        else if (a == "--ssd-policy") {
            const std::string v = val("--ssd-policy");
            o.ssd_policy = v == "lfu" ? 1 : v == "lfulru" ? 2 : 0;
        }
        else if (a == "--eos") eos = val("--eos");
        else if (a == "--no-expert-cache") o.expert_cache = false;
        else if (a == "--dspark") {
            const std::string v = val("--dspark");
            spec = v != "off";
            o.dspark = v != "none";   // none: not even loaded
            o.dspark_auto = v == "auto";
        } else if (a == "--dspark-conf") o.dspark_conf = (float) std::atof(val("--dspark-conf").c_str());
        else if (a == "--experts") {
            const std::string v = val("--experts");
            o.experts = v == "auto" ? -1 : std::max(1, std::atoi(v.c_str()));
        }
        else if (a == "--dspark-block") o.dspark_block = std::max(0, std::atoi(val("--dspark-block").c_str()));
        else if (a == "--dspark-depth") g_spec_depth = std::max(1, std::atoi(val("--dspark-depth").c_str()));
        else if (a == "--tp") o.tp = std::max(1, std::atoi(val("--tp").c_str()));
        else if (a == "--prefill-chunk") o.prefill_chunk = std::max(0, std::atoi(val("--prefill-chunk").c_str()));
        else if (a == "--threads") o.threads = val("--threads") != "off";
        else if (a == "--vision") o.vision = val("--vision") != "off";
        else if (a == "--vision-resident") vision_resident = true;
        else if (a == "--vision-lazy") (void) (vision_lazy_asked = true);
        else if (a == "--mmap-experts") {
            const std::string v = val("--mmap-experts");
            o.mmap_experts = v == "on" ? 1 : v == "off" ? 0 : -1;
        } else if (a == "--images") images = val("--images");
        else if (a == "--encode-image") enc_rgb = val("--encode-image");
        else if (a == "--dump-image") enc_out = val("--dump-image");
        else if (a == "--size") {
            const std::string v = val("--size");
            enc_w = std::atoi(v.c_str());
            enc_h = v.find('x') != std::string::npos ? std::atoi(v.c_str() + v.find('x') + 1) : 0;
        }
        else if (a == "--temperature") temp = (float) std::atof(val("--temperature").c_str());
        else if (a == "--seed") cli_seed = std::strtoull(val("--seed").c_str(), nullptr, 10);
        else if (a == "--verbose" || a == "-v") {
            o.verbose = true;
            std::fprintf(stderr, "ds4: build %s (%s)\n", DS4_BUILD_ID, STRATA_VERSION);
        } else if (a == "--version") {
            std::printf("strata-dsv41 %s build %s\n", STRATA_VERSION, DS4_BUILD_ID);
            return 0;
        }
        else if (a == "--ids") ids_s = val("--ids");
        else if (a == "--n") n = std::atoi(val("--n").c_str());
        else if (a == "--window") window = std::max(1, std::atoi(val("--window").c_str()));   // (> 16: the chunked prompt path)
        else if (a == "--dump-logits") dump = val("--dump-logits");
        else if (a == "--score") score_ids = val("--score");
        else if (a == "--score-out") score_out = val("--score-out");
        else if (a == "--profile-run") prof_ids = val("--profile-run");
        else if (a == "--spec-eval") spec_ids = val("--spec-eval");
        else if (a == "--serve") serve_mode = true;
        else if (a == "--parallel") {   // (--serve: conversations at once)
            o.seqs = std::atoi(val("--parallel").c_str());
            if (o.seqs < 1 || o.seqs > 8) {
                std::fprintf(stderr, "--parallel takes 1 to 8\n");
                return 2;
            }
        }
        else if (a == "--multi-check") multi_check = true;   // (tests: --parallel's rows against each alone)
        else if (a == "--pack-info") pack_info_mode = true;
        else if (a == "--layer-split") (void) val("--layer-split");   // the server's (this engine balances its own split)
        else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (pack_info_mode) {   // the pack's description only: no device, no weights, no lock
        if (o.pack.empty()) {
            usage();
            return 2;
        }
        return strata::ds4::pack_info(o.pack, stdout);
    }
    if (multi_check && (o.seqs < 2 || ids_s.empty())) {
        std::fprintf(stderr, "--multi-check needs --parallel 2..8 and --ids\n");
        return 2;
    }
    if (o.pack.empty() || (!serve_mode && ids_s.empty() && enc_rgb.empty() && score_ids.empty() && prof_ids.empty() && spec_ids.empty())) {
        usage();
        return 2;
    }
    if (o.profile.empty()) o.profile = o.pack + "/expert-profile.bin";   // "none": no profile
    if (o.profile == "none") o.profile.clear();
    o.vision_only = !enc_rgb.empty();
    o.vision_lazy = serve_mode && !vision_resident && !o.vision_only;   // (--vision-lazy is the same as the default; kept for configs that name it)
    if (!ds4_one_hub::apply(o.pack, (long long) o.max_context, o.seqs)) return 2;   // one/hub: core1, core3, then each package; before the config line
    if (o.reserve_mib < 0) o.reserve_mib = (int64_t) ds4_one_rows::rowi("pair.dsload.reserve_mib");   // U-ADAPT-DS4: no --reserve-mib: the row of the pair file (CARRIED 600, the old default of ds4_model.hpp)
    if (!ds4_one_pool::apply(o.seqs)) return 2;   // one/B1c: STRATA_ONE_PLACE_POOL (unset = the parent path; a bad value: exit 2; elastic: the model decides at load, el_decide in ds4_model.cu)
    if (serve_mode) {   // D-LOOP: after the hub (a profile row can set a switch), before the load
        bool vision_asked = false;   // the last --vision is not off (the one loop has no picture path)
        for (int i = 1; i + 1 < argc; ++i)
            if (std::strcmp(argv[i], "--vision") == 0) vision_asked = std::strcmp(argv[i + 1], "off") != 0;
        if (const char* bad = one_loop_refusal(vision_asked, vision_resident))
            return strata_one_fault(stderr, "DS4_SEAM", (std::string(bad) + " is set, and the one loop (DS4_ONE_BIN=L) has no part for it: use the old binary").c_str());
        if (const char* d = strata_dr_env_drafter(); !spec && d != nullptr && d[0] != '\0')   // S-2: one rule for each drafter kind
            return strata_one_fault(stderr, "DS4_SEAM", (std::string("STRATA_ONE_DRAFTER=") + d + " conflicts with --dspark off (no draft of any kind)").c_str());
        if (strata_one_env("STRATA_ONE_MODEL") == nullptr)
            return strata_one_fault(stderr, "DS4_SEAM", "STRATA_ONE_MODEL must name the model facts file of the package (ds.model-facts.txt)");
        o.vision = false;
        o.vision_lazy = false;
        std::fprintf(stderr, "ds4: the one loop has no picture path: the vision tower is not loaded (GENI is refused)\n");
    }
    g_ctx.init();   // one/m1: the context-draft switches are read AFTER the hub (alias rows, profile SET rows, STRATA_ONE_DRAFTER=lookup)
    if (ds4_one_dr::want_dspark()) {   // one/m1: STRATA_ONE_DRAFTER names dspark = --dspark on (the checkpoint mtp.* blocks)
        if (!spec || !o.dspark) {
            std::fprintf(stderr, "[one-fault] STRATA_ONE_DRAFTER=dspark conflicts with --dspark %s\n", !o.dspark ? "none" : "off");
            return 2;
        }
        o.dspark_auto = false;
    }
    ds4_one_dr::report_read_time(g_ctx.on, g_ctx.cap, g_ctx.need, o.dspark, o.dspark_auto, spec);   // one/m1: STATE group drafter_rt
    ds4_config_line();   // (arch step 1: print only)
    ds4_one_conv::validate();   // one/conv (UB-T3, B3c): a bad STRATA_ONE_PFX_DISK exits 2 here, also without --serve
    strata::ds4::Model m;
    std::string err;
    if (!strata::ds4::prepare_devices(o.gpus, serve_mode, nullptr, nullptr, /*apply_lazy=*/true,
                                      strata_one_env("STRATA_ONE_CUDA_LAZY"), /*log_flags=*/true, stderr)) {
        return 2;
    }
    ds4_one_seam::Boot boot;   // HS4-B1: the card state from before the load, for the boot baseline of the swap rows (load_booting reads it, then loads)
    if (!(serve_mode ? ds4_one_seam::load_booting(m, o, err, dev_free_cuda, &boot) : m.load(o, err))) {
        std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
        return 1;
    }
    ds4_one_hub::strict_after_load();   // R1F item 3: STRATA_ONE_STRICT=1 runs the strict rule after the load (exit 2 on a fault); unset = no change (as ink_main.cpp:722)
    if (!o.vision_only) std::fprintf(stderr, "%s", m.describe().c_str());
    if (!o.vision_only) ctx_say(m);   // (lane-v31)
    if (const char* idle = std::getenv("DS4_TEST_IDLE_MS")) std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(idle)));   // (tests: a person typing)
    if (serve_mode) {   // D-LOOP: the ONE main of the core
        bool eos_given = false;   // HS-4: --eos on the command line (the default list "1" is not a choice of the user)
        for (int i = 1; i < argc; ++i)
            if (std::strcmp(argv[i], "--eos") == 0) eos_given = true;
        return serve_one_loop(m, eos, spec, o.dspark_conf, o.pack, o.seqs, o, eos_given, boot);
    }
    const int window_given = window;
    if (window == 0) window = 16;   // (the scoring / profiling runs; the plain run below takes the model's feed unit)
    if (!prof_ids.empty()) return profile_run(m, prof_ids, window);
    if (!spec_ids.empty()) return spec_eval(m, spec_ids, n, window, o.dspark_conf, spec);
    if (!score_ids.empty()) return score(m, score_ids, score_out.empty() ? score_ids + ".tsv" : score_out, window, std::atoi(eos.c_str()));

    if (!enc_rgb.empty()) {   // the vision tower alone: a picture's span rows (BF16 [rows][dim]) into --dump-image
        std::vector<uint8_t> px((size_t) std::max(0, enc_w) * std::max(0, enc_h) * 3);
        std::FILE* f = std::fopen(enc_rgb.c_str(), "rb");
        const bool got = f != nullptr && !px.empty() && std::fread(px.data(), 1, px.size(), f) == px.size();
        if (f != nullptr) std::fclose(f);
        if (!got) {
            std::fprintf(stderr, "maya-ds4: %s: expected %d x %d RGB bytes (--size WxH)\n", enc_rgb.c_str(), enc_w, enc_h);
            return 1;
        }
        std::vector<uint16_t> span;
        for (int k = 0; k < 2; ++k) {   // (the second: warm)
            const double te = now_ms();
            if (!m.encode_image(px.data(), enc_w, enc_h, span, err)) {
                std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "vision: %d x %d pixels -> a span of %zu rows in %.0f ms\n", enc_w, enc_h,
                         span.size() / (size_t) m.dim(), now_ms() - te);
        }
        std::FILE* o2 = enc_out.empty() ? nullptr : std::fopen(enc_out.c_str(), "wb");
        if (o2 != nullptr) {
            std::fwrite(span.data(), 2, span.size(), o2);
            std::fclose(o2);
        }
        return 0;
    }
    if (!ids_s.empty() && ids_s[0] == '@') {   // --ids @file: the ids in a file (a command line is 32 KB on Windows)
        std::ifstream idf(ids_s.substr(1));
        std::stringstream ss;
        ss << idf.rdbuf();
        ids_s = ss.str();
    }
    const std::vector<int> ids = parse_ids(ids_s);
    if (multi_check) return check_multi(m, ids, std::max(2, n));
    if (!images.empty()) {   // --images: a GENI file's pictures, for the prompt's spans
        std::vector<Pic> pics;
        if (!read_pics(images, pics, err)) {
            std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
            return 1;
        }
        std::vector<strata::ds4::Image> imgs;
        for (const Pic& q : pics) {
            auto rows = std::make_shared<std::vector<uint16_t>>();
            const double te = now_ms();
            if (!m.encode_image(q.rgb.data(), q.width, q.height, *rows, err)) {
                std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "picture at %lld: %d x %d pixels, %zu tokens, %.0f ms\n", (long long) q.start, q.width,
                         q.height, rows->size() / (size_t) m.dim(), now_ms() - te);
            imgs.push_back({q.start, rows});
        }
        m.set_images(std::move(imgs));
    }
    std::FILE* df = dump.empty() ? nullptr : std::fopen(dump.c_str(), "wb");
    std::vector<float> lg;
    if (window_given == 0) window = df != nullptr ? 16 : std::max(16, std::min(m.feed_unit(), 1 << 30));
    m.begin_request();
    const double t0 = now_ms();
    for (size_t a = 0; a < ids.size();) {
        const int T = (int) std::min<size_t>((size_t) window, ids.size() - a);
        const bool last = a + (size_t) T == ids.size();
        const double tf0 = now_ms();
        if (!m.feed(ids.data() + a, T, df != nullptr ? T : (last ? 1 : 0), err)) {
            std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
            return 1;
        }
        if (std::getenv("DS4_FEEDLOG") != nullptr)   // each feed's time: the incremental turn (--window W: a long prefix, then a short one)
            std::fprintf(stderr, "feed at %zu: %d tokens in %.0f ms (%.1f tok/s)\n", a, T, now_ms() - tf0, 1000.0 * T / (now_ms() - tf0));
        if (df != nullptr && m.logits(lg)) std::fwrite(lg.data(), 4, lg.size(), df);
        a += (size_t) T;
    }
    m.set_images({});
    const double t1 = now_ms();
    std::fprintf(stderr, "prompt: %zu tokens in %.0f ms (%.2f tok/s, windows of %d)\n", ids.size(), t1 - t0,
                 1000.0 * (double) ids.size() / (t1 - t0), window);
#if defined(STRATA_METAL)
    if (ds4_dbg("DS4_SEQ_LOG")) std::fprintf(stderr, "dispatch seq after the prompt: %llu\n", ds4_dispatch_seq());
#endif
    const strata::ds4::Stats s0 = m.stats();
    if (s0.eg_rows > 0)
        std::fprintf(stderr, "prompt's Engram rows: %lld, %.1f%% without a read (repeats and the row cache), %lld read\n",
                     (long long) s0.eg_rows, 100.0 * (double) s0.eg_hits / (double) s0.eg_rows, (long long) s0.eg_reads);
    const long long io0 = io_read_bytes();
    std::vector<int> out;
    std::vector<double> tok_ms;   // (DS4_TOKLOG: each token's time since the one before - the latency ledger)
    double t_prev = t1;
    unsigned long long counter = 0;
    long long d_off = 0, d_acc = 0, rounds = 0;
    bool cool = false;
    if (n > 0) {
        int tok = m.sample(temp, 1.0f, temp > 0 ? 64 : 1, 0.0f, cli_seed, counter++);
        std::vector<int> got;
        for (;;) {
            if (tok < 0) {   // (a sample's CUDA error, printed by the sampler)
                std::fprintf(stderr, "strata-dsv41: the sample failed\n");
                return 1;
            }
            out.push_back(tok);
            {
                const double tn = now_ms();
                tok_ms.push_back(tn - t_prev);
                t_prev = tn;
            }
            std::printf("%d,", tok);
            std::fflush(stdout);
            if (ds4_dbg("DS4_PROGRESS") && out.size() % 200 == 0) {   // (sustained-run time series)
                static double tp = now_ms();
                static size_t np = 0;
                const double tn = now_ms();
                std::fprintf(stderr, "progress %zu tokens: %.2f tok/s over the last %zu\n", out.size(), 1000.0 * (double) (out.size() - np) / (tn - tp), out.size() - np);
                tp = tn;
                np = out.size();
            }
            if ((tok == 1 && std::getenv("DS4_NO_EOS") == nullptr) || (int) out.size() >= n) break;   // (DS4_NO_EOS: decode n tokens whatever)
            if (got.empty()) {
                int off = 0, acc = 0;
                const bool try_spec = spec && !cool;
                if (!round(m, tok, n - (int) out.size(), try_spec, o.dspark_conf, temp, 1.0f, temp > 0 ? 64 : 1, 0.0f,
                           cli_seed, counter, got, off, acc, err)) {
                    std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                    return 1;
                }
                d_off += off;
                d_acc += acc;
                ++rounds;
                cool = try_spec && off == 0 && !ctx_live(m);   // (lane-v31)
                std::reverse(got.begin(), got.end());
            }
            tok = got.back();
            got.pop_back();
        }
        std::printf("\n");
        if (df != nullptr && m.logits(lg)) std::fwrite(lg.data(), 4, lg.size(), df);
    }
    if (spec && rounds > 0) {
        const auto& s1 = m.stats();
        const double nv = (double) std::max<int64_t>(1, s1.drafts_rounds - s0.drafts_rounds);
        std::fprintf(stderr, "dspark: %lld rounds, %lld drafts offered, %lld accepted (%.2f tokens a round); drafting "
                             "%.2f ms a round, verifying %.1f ms in all (%lld windows)\n",
                     rounds, d_off, d_acc, (double) out.size() / (double) rounds, (s1.draft_ms - s0.draft_ms) / nv,
                     s1.verify_ms - s0.verify_ms, (long long) (s1.drafts_offered > 0 ? 0 : 0));
        std::fprintf(stderr, "dspark %s\n", per_position(s0, s1).c_str());
    }
    if (std::getenv("DS4_TOKLOG") != nullptr && tok_ms.size() > 8) {   // the decode's tokens after the first (which carries the prompt's tail)
        std::vector<double> v(tok_ms.begin() + 1, tok_ms.end());
        std::sort(v.begin(), v.end());
        std::fprintf(stderr, "token latency ms: p50 %.0f p95 %.0f p99 %.0f max %.0f mean %.0f (%zu tokens)\n", v[v.size() / 2],
                     v[(size_t) ((double) v.size() * 0.95)], v[(size_t) ((double) v.size() * 0.99)], v.back(),
                     std::accumulate(v.begin(), v.end(), 0.0) / (double) v.size(), v.size());
    }
    const double t2 = now_ms();
    const auto& s = m.stats();
    const double nt = std::max<double>(1.0, (double) (s.tokens - s0.tokens));
    std::fprintf(stderr, "decode: %zu tokens in %.0f ms (%.2f tok/s); CPU lane: %lld of %lld experts, streamed to the GPU: "
                         "%lld; the cache moved %lld (%lld in all)\n", out.size(), t2 - t1,
                 out.size() > 1 ? 1000.0 * (double) (out.size() - 1) / (t2 - t1) : 0.0,
                 (long long) (s.cpu_experts - s0.cpu_experts), (long long) (s.experts - s0.experts),
                 (long long) (s.stream_experts - s0.stream_experts), (long long) (s.swaps - s0.swaps),
                 (long long) s.swaps);
    std::fprintf(stderr, "decode per token: layers %.2f ms (of it: routing waits %.2f, CPU lane %.2f, the rest host launches), "
                         "head wait %.2f, Engram reads %.2f\n",
                 (s.layer_ms - s0.layer_ms) / nt, (s.gpu_wait_ms - s0.gpu_wait_ms) / nt, (s.cpu_ms - s0.cpu_ms) / nt,
                 (s.head_ms - s0.head_ms) / nt, (s.engram_ms - s0.engram_ms) / nt);
    if (s.eg_rows > s0.eg_rows) {   // the Engram rows: how many the row cache served, the reads' time behind the layers
        const double rows = (double) (s.eg_rows - s0.eg_rows);
        std::fprintf(stderr, "Engram per token: %.0f rows, %.1f%% without a read (the row cache holds %lld of %lld), "
                             "%.1f read, the reads %.2f ms from asking to the last one (left to wait: %.2f)\n",
                     rows / nt, 100.0 * (double) (s.eg_hits - s0.eg_hits) / rows, (long long) s.eg_cached,
                     (long long) s.eg_cache_cap, (double) (s.eg_reads - s0.eg_reads) / nt, (s.eg_io_ms - s0.eg_io_ms) / nt,
                     (s.engram_ms - s0.engram_ms) / nt);
    }
    const long long io1 = io_read_bytes();
    if (io0 >= 0 && io1 >= 0)
        std::fprintf(stderr, "decode reads from the disk: %.1f MB a token\n", (double) (io1 - io0) / 1e6 / nt);
    if (s.skipped > s0.skipped)   // STRATA_DS4_DISK_SKIP_W
        std::fprintf(stderr, "decode left out %.1f experts a token not in RAM (%.1f%% of the routed)\n",
                     (double) (s.skipped - s0.skipped) / nt,
                     100.0 * (double) (s.skipped - s0.skipped) / std::max<double>(1.0, (double) (s.experts - s0.experts)));
    if (s.store_slots_max > 0) {   // --ssd-cache
        const double h = (double) (s.store_hits - s0.store_hits), m = (double) (s.store_misses - s0.store_misses);
        std::fprintf(stderr,
                     "store: %.1f%% of the CPU lane's experts were in RAM (%.1f hits, %.1f misses a token); read %.1f MB a token "
                     "(demand and guesses), the CPU lane waited %.1f ms a token for them; %lld prefetched, %lld used, %lld given up "
                     "unused; slots %lld of %lld, %lld evictions, %lld failed reads; the GPU computed %.1f experts a token from the store "
                     "(%lld slots visible)\n",
                     100.0 * h / std::max(1.0, h + m), h / nt, m / nt, (double) (s.store_bytes - s0.store_bytes) / 1e6 / nt,
                     (s.store_wait_ms - s0.store_wait_ms) / nt, (long long) (s.store_prefetched - s0.store_prefetched),
                     (long long) (s.store_pf_used - s0.store_pf_used), (long long) (s.store_pf_wasted - s0.store_pf_wasted),
                     (long long) s.store_slots, (long long) s.store_slots_max, (long long) (s.store_evictions - s0.store_evictions),
                     (long long) (s.store_fails - s0.store_fails), (double) (s.store_zc - s0.store_zc) / nt,
                     (long long) s.store_zc_visible);
    }
    if (s.skip_on >= 0)
        std::fprintf(stderr, "DISK_SKIP auto: %s at the end, %lld switches\n", s.skip_on ? "on" : "off",
                     (long long) s.skip_switches);
    if (s.ahead_picks > s0.ahead_picks) {   // lookahead
        const double p = (double) (s.ahead_picks - s0.ahead_picks), c = (double) (s.ahead_cold - s0.ahead_cold);
        std::fprintf(stderr, "lookahead: the guesses a layer before held %.1f%% of the picks (their top k %.1f%%, two layers "
                             "before %.1f%%); file-read picks asked for early %.1f%% (%lld of %lld); %.1f experts asked "
                             "for early a token\n",
                     100.0 * (double) (s.ahead_hit - s0.ahead_hit) / p, 100.0 * (double) (s.ahead_hit_k - s0.ahead_hit_k) / p,
                     100.0 * (double) (s.ahead_hit2 - s0.ahead_hit2) / p,
                     c > 0 ? 100.0 * (double) (s.ahead_cold_hit - s0.ahead_cold_hit) / c : 0.0,
                     (long long) (s.ahead_cold_hit - s0.ahead_cold_hit), (long long) (s.ahead_cold - s0.ahead_cold),
                     (double) (s.ahead_pf - s0.ahead_pf) / nt);
        std::string rk = "lookahead: picked by the guess's rank (1 ..):";
        for (int i = 0; i < 16; ++i) {
            const long long n = (long long) (s.ahead_rank_n[i] - s0.ahead_rank_n[i]);
            if (n <= 0) break;
            char b[24];
            std::snprintf(b, sizeof b, " %.0f%%", 100.0 * (double) (s.ahead_rank_hit[i] - s0.ahead_rank_hit[i]) / (double) n);
            rk += b;
        }
        std::fprintf(stderr, "%s\n", rk.c_str());
    }
    if (s.prof_tokens > s0.prof_tokens) {   // DS4_PROF
        const double pt = (double) (s.prof_tokens - s0.prof_tokens);
        double sum = 0;
        for (int i = 0; i < 6; ++i) sum += (s.prof_ms[i] - s0.prof_ms[i]) / pt;
        std::fprintf(stderr, "GPU per token (DS4_PROF): %.2f ms - between layers %.2f, attention %.2f, routing + shared "
                             "expert %.2f, experts gate/up %.2f, waiting for the CPU lane %.2f, down + post %.2f\n", sum,
                     (s.prof_ms[0] - s0.prof_ms[0]) / pt, (s.prof_ms[1] - s0.prof_ms[1]) / pt,
                     (s.prof_ms[2] - s0.prof_ms[2]) / pt, (s.prof_ms[3] - s0.prof_ms[3]) / pt,
                     (s.prof_ms[4] - s0.prof_ms[4]) / pt, (s.prof_ms[5] - s0.prof_ms[5]) / pt);
    }
    if (df != nullptr) std::fclose(df);
    m.save_profile();
    return 0;
}

namespace {
int ds4_run_mode(strata_family*, [[maybe_unused]] const char* mode, int argc, char** argv, int* out_rc) {
    *out_rc = ds4_cli(argc, argv);
    return 1;
}
struct Ds4ModesReg {
    strata_family f{};
    Ds4ModesReg() {
        f.run_mode = &ds4_run_mode;
        ds4_one_seam::Seam::modes_slot() = &f;
    }
} g_ds4_modes_reg;
}  // namespace
