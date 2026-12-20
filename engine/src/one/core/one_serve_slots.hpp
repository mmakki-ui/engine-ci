/* core/one_serve_slots.hpp - one/e2 unit S1 SLOTS: the slot table, the command intake and STOP of the one serve loop. ASD-STE100.
 * Host code only (C++17). No model name, no PC value, no env read, no engine type. The family is the PORT struct of core/one_family.hpp.
 * Design: desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 2 (part SERVE) and section 6 (unit S1). The line forms: core/one_proto.hpp.
 *
 * Lifted from the serve header of Inkling2 (inkling2/ink_serve.h; the old file stays as it is until unit I-LOOP). Each lifted body keeps its behavior:
 *   Intake    <- class ServeInput                      (lines 354-414)       the reader thread and the queue
 *   Req       <- struct ActiveReq                      (lines 416-450)       one row of the slot table (the fields that every family needs)
 *   Slots     <- the slot vector (line 523), the alloc loop (493-500), dps_parked and its unpark (901, 909-911), the active count (935-940),
 *                the first and last part of prepare_req (598-615 and 749-761 in part)
 *   Commands  <- handle_line: QUIT 773, STOP 786-789, BSTOP 790-794, BYIELD 801-804, BCO 841-856, GEN and BGEN 857-896, unknown 897;
 *                the prepare_req body in order (596-761; the model parts are hooks); the loop top 912-933 and the end test (line 1059)
 * The base set of the dialect is GEN, BGEN, BCO, STOP, BSTOP, BYIELD and QUIT (design decision D6); the extras
 * (HELLO, STATS, CANCEL, GENERATE, SWAP_*; old lines 774-800 and 805-840) are not here: a family takes them through hooks.pre
 * (C2.md:122 lists them as "CAN GO").
 * Differences from the old bodies, each on purpose: GEN and BGEN use the one parser of core/one_proto.hpp (unknown key skipped, ids = the first
 * word without "="); the seed of a request that sends none is an argument of Slots (the old body had the number in the code); a slot row
 * knows its own number from the start; the checkpoint rule (ckpt_pending) and the shared-prefix rule (pfx_pending) are set by hooks.started,
 * so the numbers of those rules stay in the unit KEEP and the family; the failed slot_open line has the reason "refused" (the port gives no text).
 *
 * Who owns what (the other units call these members; none of them writes a second copy):
 *   S1 (this file)  the slot rows, the intake, the cancel flags, the admit of a request up to its first read position, the park flags.
 *   S2 STEP         the batch of rows, the step, the sample, the output lines of tokens, PP and DONE: it reads and writes Req and calls cancel_pass.
 *   S3 DRAFT        the propose, verify, accept and commit: it reads and writes Req (hist, gen_ids, cur_pos, next_tok, drafts_*).
 *   KEEP            the prefix, checkpoint, park and swap: it fills hooks.reuse and hooks.started and owns cached_prefix and prompt_ckpt_prefix.
 * The core scheduler (core/one_sched.hpp) takes its input from Slots::fill_sched; this file holds no scheduler rule.
 * The image rows of a request (Req::embed_idx and Req::embeds, filled by hooks.prompt) are checked at the admit, over the whole prompt, by check_image_rows with
 * Commands::hidden (review E2-WAVE23 B1): a bad request gives ONE ERR line, the slot stays free and no DONE or BADM follows (the form of the server; old ink_serve.h:619-634).
 * Not in this file, on purpose: the last-request lines (DONE, BDONE; S2), the images of a request and the lookup state of a request
 * (the family keeps them in arrays by slot number, set from hooks.prompt and hooks.started), the slot limit (the caller gives the count). */
#ifndef STRATA_ONE_SERVE_SLOTS_HPP
#define STRATA_ONE_SERVE_SLOTS_HPP

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <istream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
#include <io.h>       // _read: the reader of fd 0
#else
#include <unistd.h>   // read: the reader of fd 0
#endif

#include "one_state.hpp"
#include "one_clock.hpp"     // now_s
#include "one_family.hpp"    // strata_family: slot_open and slot_reset
#include "one_proto.hpp"     // ParsedGen, parse_gen_cmd, parse_id_list, the line writers, emit
#include "one_sample.hpp"    // SampleOpts (inside Req)
#include "one_sched.hpp"     // one_sched_slot: the rows of the core scheduler

namespace strata {
namespace one {
namespace serve {

inline bool strict_enabled(const strata_family* fam) {
    if (!fam || !fam->strict_chain_kind) return false;
    const char* v = strata_one_env_read("STRATA_ONE_STRICT");
    return v && *v && strcmp(v, "0") != 0;   // invalid values must reach the strict rule
}

inline int strict_checkpoint() {
    strata_one_state_emit(stderr);   // synchronize the live counters before comparing wants
    return strata_one_strict(stderr);
}

inline void strict_request_end(const strata_family* fam) {
    if (strict_enabled(fam) && strict_checkpoint() != 0) strata_one_fatal_exit(2);
}

/* ---- the reader thread: lifted from the old ServeInput ---- */
/* One line a read. A "\r" or "\n" at the end of a line is cut. Every line goes to the queue; the loop reads it in order.
 * The old class also set an atomic flag when it read the line "STOP"; no code read the flag, so it is not lifted (it is removed).
 * Two sources: a file descriptor (create_fd: the one main reads fd 0) and a std::istream (create: the host tests).
 * The descriptor reader holds no lock of the C library. A std::getline on std::cin holds the stdin lock while it waits and exit() then waits for that lock, so a client that keeps the input open
 * saw no end of the program, after QUIT and after each fatal exit. A read that a signal stops (EINTR) starts again; a different read error gives one log line and the input counts as ended.
 * The thread is detached and can run after the owner returns (it ends at the end of the input or after the line QUIT). So the object lives on the heap and is
 * never freed: on the stack, its mutex and condition variable die at the return and the thread then touches them (old fault: exit -11
 * after QUIT). Use Intake::create_fd or Intake::create. */
class Intake {
public:
    static Intake& create(std::istream& in) { return started(new Intake(&in, -1)); }
    static Intake& create_fd(int fd) { return started(new Intake(nullptr, fd)); }

    bool poll(std::string& out) {
        std::lock_guard<std::mutex> lk(m_);
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }

    /* Wait for a line. False: the input ended and the queue is empty. */
    bool wait_next(std::string& out) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [this] { return !q_.empty() || eof_; });
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }

    /* The request lines that wait in the queue now: the source of the queue depth for the card reserve rule. Safe from any thread. */
    int depth() {
        std::lock_guard<std::mutex> lk(m_);
        return static_cast<int>(q_.size());
    }

    bool is_eof() {
        std::lock_guard<std::mutex> lk(m_);
        return eof_ && q_.empty();
    }

    /* Arm idle settle under m_: true if no line waits and input has not ended (idle_cancel_ becomes false; reader sets it true on the next line or EOF). */
    bool arm_idle() {
        std::lock_guard<std::mutex> lk(m_);
        if (!q_.empty() || eof_) {
            idle_cancel_.store(true, std::memory_order_release);
            return false;
        }
        idle_cancel_.store(false, std::memory_order_release);
        return true;
    }

    const std::atomic<bool>& idle_cancel() const { return idle_cancel_; }

private:
    Intake(std::istream* in, int fd) : in_(in), fd_(fd) {}
    static Intake& started(Intake* p) {
        p->start();
        return *p;
    }

    /* The next line of the source, with no "\n" (the last line may have none). False: the input ended. Only the reader thread calls it. */
    bool next_line(std::string& line) {
        if (in_ != nullptr) return static_cast<bool>(std::getline(*in_, line));
        size_t from = 0;   // the bytes of buf_ before this index hold no "\n"
        for (;;) {
            const size_t nl = buf_.find('\n', from);
            if (nl != std::string::npos) {
                line.assign(buf_, 0, nl);
                buf_.erase(0, nl + 1);
                return true;
            }
            from = buf_.size();
            if (ended_) break;
            char chunk[4096];
#if defined(_WIN32)
            const int n = _read(fd_, chunk, static_cast<unsigned>(sizeof chunk));
#else
            const ssize_t n = ::read(fd_, chunk, sizeof chunk);
#endif
            if (n > 0) {
                buf_.append(chunk, static_cast<size_t>(n));
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) {
                std::fprintf(stderr, "[one-serve] read of the input failed: %s (errno %d): the input counts as ended\n", std::strerror(errno), errno);
                std::fflush(stderr);
            }
            ended_ = true;
        }
        if (buf_.empty()) return false;
        line.swap(buf_);
        buf_.clear();
        return true;
    }

    void start() {
        th_ = std::thread([this] {
            std::string line;
            while (next_line(line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                const bool last = line == "QUIT";   // Commands::pump reads no line after it
                std::lock_guard<std::mutex> lk(m_);
                q_.push_back(std::move(line));
                idle_cancel_.store(true, std::memory_order_release);
                if (last) {   // the line and the end in one lock: who sees QUIT sees the end of the input too
                    eof_ = true;
                    cv_.notify_all();
                    return;
                }
                cv_.notify_one();
            }
            std::lock_guard<std::mutex> lk(m_);
            eof_ = true;
            idle_cancel_.store(true, std::memory_order_release);
            cv_.notify_all();
        });
        th_.detach();
    }

    std::istream* in_;   // NULL: the source is fd_
    int fd_;
    std::string buf_;      // the bytes of fd_ that are in no line yet (reader thread only)
    bool ended_ = false;   // fd_ gave its end or an error: it is not read again (reader thread only)
    std::thread th_;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    bool eof_ = false;
    std::atomic<bool> idle_cancel_{true};
};

/* ---- one row of the slot table: lifted from the old ActiveReq ---- */
/* Not here (the family keeps them by slot number): the lookup state, the request id of the GENERATE extra.
 * The image rows of the prompt are here (embed_idx, embeds): unit KEEP must see them, and unit S2 merges them into the batch. */
struct Req {
    bool active = false;
    bool is_solo = false;               // GEN (BGEN: false)
    int slot = 0;
    int max_new = 0;
    int generated = 0;
    int prompt_len = 0;
    int prefill_pos = 0;                // next prompt token index to feed
    int cur_pos = 0;                    // next decode position in the slot
    int32_t next_tok = -1;              // token ready to feed in a decode step
    sample::SampleOpts s;
    std::mt19937_64 rng;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> embed_idx;   // [prompt_len] or empty. -1: a token row. k >= 0: the input is row k of embeds (the hook prompt fills it)
    std::vector<float>   embeds;      // rows of m.hidden_size floats (the hook prompt fills it; the family makes the values)
    std::vector<int32_t> hist;
    std::vector<int32_t> gen_ids;
    std::vector<int32_t> cached_prefix;        // tokens that sit in the slot state now (KEEP)
    std::vector<int32_t> prompt_ckpt_prefix;   // checkpoint prefix, saved in the read (prompt end, or the restore point of the request) (KEEP)
    int reused_tokens = 0;                     // prefix tokens that this request reuses
    int tail = 0;                              // the restore point of the request line (tail=<pos>); 0 = none
    int shared = 0;                            // shared=<pos>: exact shared-start position (Ruling AN.1); 0 = none
    int pin = 0;                               // pin=<pos>: pinned shared-start position (Ruling AN.1); 0 = none
    std::vector<int> marks;                    // marks=<pos>,...: request restore points (Ruling AN.1)
    std::vector<int> ckpt_marks;               // KEEP: sorted pending interior restore points for this read
    int ckpt_shared = 0;                       // KEEP: active named shared-start position for this read (0 = use pfx_step rungs)
    int ckpt_at = 0;                           // KEEP: the checkpoint position of this read; 0 = the prompt end (prompt_len - 1)
    bool ckpt_pending = false;                 // KEEP: the read stops at the checkpoint position to save the checkpoint
    bool pfx_pending = false;                  // KEEP: the read starts at position 0 and the shared-prefix test runs at its first step
    int pfx_tokens = 0;                        // KEEP: the positions that came from the shared prefix image
    double t_start = 0.0;
    double prompt_ms = 0.0;
    double decode_t0 = 0.0;
    int drafts_offered = 0;
    int drafts_accepted = 0;
    bool cancelled = false;
    bool admitted = false;
    bool slot_read = false;
    bool prefill_only = false;                 // prefill=1: read the prompt, stop with 0 generated tokens
    bool hold_on = false;                      // the thinking budget hold=N:ID is ON: set at the admit (Slots::begin), cleared by push_token when the token ID is emitted

    bool reading() const noexcept { return prefill_pos < prompt_len; }              // a slot that is in its prompt read
    bool decoding() const noexcept { return active && prefill_pos >= prompt_len; }  // a slot that makes tokens

    /* THE HOLD (the thinking budget hold=N:ID). The contract is the reference of Strata (engine/include/strata/core/serve_stop_bound.hpp:50-58): the hold is ON from the
     * admit; the token ID turns it OFF for the rest of the request; while it is ON, the request ends with the reason hold when generated >= N and generated < max_new.
     * push_token is the ONE place where a token joins the request: the plain pass, the first token, the verify round and the fused step call it (no second copy of the rule).
     * It returns true when the hold ends the request after this token (the caller applies the order of the reference: stop, length, hold). */
    bool push_token(int32_t tok) {
        hist.push_back(tok);
        gen_ids.push_back(tok);
        ++generated;
        if (hold_on && tok == s.hold_token_id) hold_on = false;
        return hold_on && generated >= s.hold_budget && generated < max_new;
    }
    /* The tokens that the request may still emit before the loop must decide again: up to max_new, or only up to the hold while it is ON (serve_hold_remaining).
     * A drafted window takes at most this many tokens, so the hold never falls inside it and the family never has to cut a window that it has kept whole.
     * prefill=1 makes no token: the room is 0, so Draft::run makes no draft for the request (the plain pass ends it). */
    int room() const noexcept { return prefill_only ? 0 : (hold_on ? std::min(max_new, s.hold_budget) : max_new) - generated; }
};

/* The checks of the image rows of a request, over the positions p0 .. p0 + n - 1 of the prompt. The ONE body of the 4 tests:
 *   1  embeds with no embed_idx    2  embed_idx.size() != prompt_len    3  embeds.size() is not a multiple of hidden    4  an entry is below -1 or not below the row count.
 * hidden: the float count of one image row (a data row of the model; the caller gives it). has_img: the range has an image row.
 * Commands::prepare calls it for the whole prompt at the admit (a fault = one ERR line, the slot stays free); Step::run_pass calls it for each read chunk
 * (a fault there = the rows changed after the admit: a fault of the caller). The caller must give hidden > 0. */
inline bool check_image_rows(const Req& rq, int hidden, int p0, int n, bool& has_img, std::string& why) {
    has_img = false;
    if (rq.embed_idx.empty()) { why = "embeds without embed_idx"; return false; }
    if (static_cast<int>(rq.embed_idx.size()) != rq.prompt_len) {
        why = proto::fmt("embed_idx has %d entries for a prompt of %d tokens", static_cast<int>(rq.embed_idx.size()), rq.prompt_len);
        return false;
    }
    if (rq.embeds.size() % static_cast<size_t>(hidden) != 0) {
        why = proto::fmt("embeds has %d floats, not a multiple of the hidden size %d", static_cast<int>(rq.embeds.size()), hidden);
        return false;
    }
    const int rows = static_cast<int>(rq.embeds.size() / static_cast<size_t>(hidden));
    for (int k = 0; k < n; ++k) {
        const int p_i = p0 + k;
        const int32_t v = rq.embed_idx[static_cast<size_t>(p_i)];
        if (v < -1 || v >= rows) {
            why = proto::fmt("embed_idx[%d] = %d is not -1 and not below the %d rows of embeds", p_i, v, rows);
            return false;
        }
        if (v >= 0) has_img = true;
    }
    return true;
}

/* ---- the slot table ---- */
class Slots {
public:
    /* n slots. default_seed: the seed of a request that sends none (a data row of the model; the table holds no value of its own). */
    Slots(int n, uint64_t default_seed) : reqs_(static_cast<size_t>(n > 0 ? n : 0)), parked_(reqs_.size(), 0), default_seed_(default_seed) {
        for (size_t s = 0; s < reqs_.size(); ++s) reqs_[s].slot = static_cast<int>(s);
    }

    int size() const { return static_cast<int>(reqs_.size()); }
    Req& operator[](int s) { return reqs_[static_cast<size_t>(s)]; }
    const Req& operator[](int s) const { return reqs_[static_cast<size_t>(s)]; }

    /* The family makes the state of each slot. 0: all done. 1: a refusal; the ERR line is written (the caller exits with 1).
     * Old text: "ERR alloc_slot <s>: <reason>". The port gives no reason text, so the reason is "refused". */
    int open(strata_family* fam, std::FILE* out) {
        for (int s = 0; s < size(); ++s) {
            if (fam->slot_open(fam, s) != 0) {
                proto::emit(out, proto::line_err(proto::fmt("alloc_slot %d: refused", s)));
                return 1;
            }
        }
        return 0;
    }

    /* The count of active slots; *sole = the last active slot (-1: none). */
    int count_active(int* sole = nullptr) const {
        int n = 0, last = -1;
        for (int s = 0; s < size(); ++s) if (reqs_[static_cast<size_t>(s)].active) { ++n; last = s; }
        if (sole != nullptr) *sole = last;
        return n;
    }
    bool any_active() const { return count_active() > 0; }

    /* A parked slot waits for one step: it is not active, and unpark_all makes it active again at the top of the loop. */
    void park(int s) { reqs_[static_cast<size_t>(s)].active = false; parked_[static_cast<size_t>(s)] = 1; }
    bool parked(int s) const { return parked_[static_cast<size_t>(s)] != 0; }
    void unpark_all() {
        for (size_t s = 0; s < reqs_.size(); ++s) if (parked_[s]) { reqs_[s].active = true; parked_[s] = 0; }
    }

    /* The rows for the core scheduler (one_sched_slot): active, reading (the prompt is not read yet), resident (1: the caller sets it
     * where it matters), t_start. The scheduler rules decide; this table only shows its rows. */
    void fill_sched(std::vector<one_sched_slot>& v) const {
        v.assign(reqs_.size(), one_sched_slot());
        for (size_t s = 0; s < reqs_.size(); ++s) {
            v[s].active = reqs_[s].active ? 1 : 0;
            v[s].reading = reqs_[s].reading() ? 1 : 0;
            v[s].resident = 1;
            v[s].t_start = reqs_[s].t_start;
        }
    }

    /* STOP: each active solo request gets the cancel flag. True: there was one (a line that waits for a swap is cancelled only when this is false: Commands::handle). */
    bool cancel_solo() { bool hit = false; for (Req& r : reqs_) if (r.active && r.is_solo) { r.cancelled = true; hit = true; } return hit; }
    /* BSTOP <slot>: a slot that is out of range or not active is ignored (false). */
    bool cancel_slot(int s) {
        if (s < 0 || s >= size() || !reqs_[static_cast<size_t>(s)].active) return false;
        reqs_[static_cast<size_t>(s)].cancelled = true;
        return true;
    }
    /* A new model has its own default seed (the data row pair.serve.seed): the swap sets it again. A request that sends a seed keeps its own. */
    void set_default_seed(uint64_t s) { default_seed_ = s; }

    /* The first part of a request (old prepare_req, lines 598-619): the row gets the fields of the line. The prompt comes after. */
    void begin(const proto::ParsedGen& pg, Req& rq, double now) {
        rq.active = true;
        rq.is_solo = (pg.cmd == "GEN");
        rq.slot = pg.slot;
        rq.max_new = pg.max_new;
        rq.generated = 0;
        rq.s = pg.s;
        rq.hold_on = rq.s.hold_armed();
        rq.rng.seed(pg.s.seed ? pg.s.seed : default_seed_);
        rq.cancelled = false;
        rq.admitted = false;
        rq.slot_read = pg.slot_read && pg.s.logprobs < 0;   // the one owner of the rule: a request with logprobs=K takes the plain admit, T and LP lines first (generate.cpp:19284)
        rq.prefill_only = pg.prefill_only;
        rq.tail = pg.tail;
        rq.shared = pg.shared;
        rq.pin = pg.pin;
        rq.marks = pg.marks;
        rq.drafts_offered = 0;
        rq.drafts_accepted = 0;
        rq.t_start = now;
        rq.prompt_ms = 0.0;
        rq.decode_t0 = 0.0;
        rq.gen_ids.clear();
        rq.embed_idx.clear();   // the hook prompt fills the image rows of this request again
        rq.embeds.clear();
    }

    /* The last part of a request (old prepare_req, lines 745-753): the read starts at position `reuse`. It clears ckpt_pending and pfx_pending: hooks.started sets them. */
    void start_read(Req& rq, int reuse) {
        rq.reused_tokens = reuse;
        rq.prefill_pos = reuse;
        rq.cur_pos = reuse;
        rq.hist = rq.prompt_ids;
        rq.next_tok = -1;
        rq.ckpt_pending = false;   // review N6: a leftover of the last request of the slot is not kept; hooks.started sets it again (KEEP)
        rq.ckpt_at = 0;
        rq.ckpt_marks.clear();
        rq.ckpt_shared = 0;
        rq.pfx_pending = false;
        rq.pfx_tokens = 0;
    }

private:
    std::vector<Req> reqs_;
    std::vector<char> parked_;
    uint64_t default_seed_;
};

/* ---- the calls that the family and the other units give the intake (each one optional) ---- */
struct Hooks {
    /* A line that belongs to the family (an extra command, a drain queue). True: the family took it. It is asked before BCO, GEN and BGEN. */
    std::function<bool(const std::string& line)> pre;
    /* The prompt of a request: the family makes req.prompt_ids from pg.ids (it expands the image tokens, it counts the request in its trace).
     * False: the text in err goes to the ERR line and the slot stays free. No hook: prompt_ids = pg.ids. */
    std::function<bool(const proto::ParsedGen& pg, Req& req, std::string& err)> prompt;
    /* After the length check and the check of the image rows: the request is accepted here (the room refusal of the card, the work flag of the reserve rule).
     * False: the text in err goes to the ERR line and the slot stays free. */
    std::function<bool(Req& req, std::string& err)> accept;
    /* The prefix decision (unit KEEP): it returns the count of prompt tokens that the slot state holds already, and it resets the slot
     * itself when it returns 0. No hook: the slot is reset through the family and nothing is reused. */
    std::function<int(Req& req)> reuse;
    /* The read position is set. The family and KEEP set their per-request fields here (ckpt_pending, pfx_pending, the lookup state, the trace record). */
    std::function<void(Req& req, int reuse)> started;
    /* True: a swap waits for the end of the drain (Keep::swap_pending). With no active slot, pump then does not wait for a line: the loop goes on to the idle hook, which runs the
     * swap (finding F1 of Fable: a request, SWAP_MODEL and no more input line left the swap in wait_next for ever). It is read only when no slot is active. No hook: pump waits as before. */
    std::function<bool()> busy;
};

/* ---- the command intake: lifted from handle_line and the loop top of the old loop ---- */
class Commands {
public:
    Hooks hooks;
    int max_ctx;   // the longest prompt is max_ctx - 1; the caller sets it again when a model swap changes it
    int hidden = 0;   // the float count of one image row (m.hidden_size, a data row; MAIN sets it, also in StepConfig::hidden); needed only when a request has image rows

    /* out: the lines to the server. log: the lines for the log file (NULL: none). */
    Commands(Slots& slots, strata_family* fam, std::FILE* out, std::FILE* log, int max_ctx_in)
        : max_ctx(max_ctx_in), slots_(slots), fam_(fam), out_(out), log_(log) {}

    bool quit_requested() const { return quit_; }

    /* One line of the server. False: the line was QUIT; the loop ends when its work is done. */
    bool handle(const std::string& line) {
        if (line.empty()) return true;
        if (line == "QUIT") { quit_ = true; return false; }
        /* STOP and BSTOP find no running request: the pre hook gets the line, for a request line that waits for a swap (Keep::pre); it ignores the line when nothing waits.
         * BSTOP takes a whole slot number 0 <= slot < slots (proto::parse_bstop): any other word after BSTOP is no slot and the line does nothing ("BSTOP x" was slot 0). */
        if (line == "STOP") { if (!slots_.cancel_solo() && hooks.pre) hooks.pre(line); return true; }
        if (line.rfind("BSTOP ", 0) == 0) { int s = 0; if (proto::parse_bstop(line, slots_.size(), s) && !slots_.cancel_slot(s) && hooks.pre) hooks.pre(line); return true; }
        if (line.rfind("BYIELD ", 0) == 0) return true;   // the old loop did nothing here; the word stays for the server
        if (hooks.pre && hooks.pre(line)) return true;
        if (line.rfind("BCO ", 0) == 0) { coalesce(line); return true; }
        if (line.rfind("GEN ", 0) == 0 || line.rfind("BGEN ", 0) == 0) { generate(line); return true; }
        proto::emit(out_, proto::line_err("unknown command"));
        return true;
    }

    /* The top of the loop (old lines 912-929): read the queue. With no active slot it waits for a line, else it reads what is queued and
     * does not wait. 1: the loop ends now (QUIT with no work, or the input ended with no work). 0: go on. */
    int pump(Intake& in) {
        std::string line;
        if (!slots_.any_active()) {
            if (quit_) return 1;
            if (!hooks.busy || !hooks.busy()) {   // a swap waits (hooks.busy): no wait for a line, the loop runs the swap in hooks.idle
                if (!in.wait_next(line)) return 1;
                handle(line);
            }
            while (!quit_ && in.poll(line)) handle(line);
        } else {
            while (!quit_ && in.poll(line)) handle(line);
        }
        return 0;
    }

    /* True when a swap or deferred line waits (hooks.busy). */
    bool is_busy() const { return hooks.busy && hooks.busy(); }

    /* Old lines 930-934: each active request with the cancel flag ends with the reason "cancel" (finish is unit S2: it writes the last lines). */
    template <class Finish>
    void cancel_pass(Finish finish) {
        for (int s = 0; s < slots_.size(); ++s) {
            Req& rq = slots_[s];
            if (rq.active && rq.cancelled) finish(rq, "cancel");
        }
    }

    /* Old lines 1031-1033: no active slot and no more work to come. */
    bool idle_end(Intake& in) const { return quit_ || in.is_eof(); }

private:
    /* BCO <slot> <ids>: a free slot gets a clean state; a line with a fault gives no line (as the old loop). */
    void coalesce(const std::string& line) {
        size_t sp = line.find(' ', 4);
        if (sp == std::string::npos) return;
        const int s = std::atoi(line.substr(4, sp - 4).c_str());
        std::vector<int32_t> cids;
        std::string cerr;
        if (s >= 0 && s < slots_.size() && !slots_[s].active && proto::parse_id_list(line.substr(sp + 1), cids, cerr)) {
            fam_->slot_reset(fam_, s);
            slots_[s].cached_prefix.clear();
            proto::emit(out_, proto::line_bcok(s, cids.size()));
        }
    }

    /* GEN and BGEN (old lines 856-900). */
    void generate(const std::string& line) {
        proto::ParsedGen pg;
        std::string perr;
        if (!proto::parse_gen_cmd(line, pg, perr)) {
            proto::emit(out_, proto::line_err(perr));
            return;
        }
        if (log_ != nullptr) for (const std::string& k : pg.skipped) std::fprintf(log_, "[one-serve] key skipped: %s\n", k.c_str());
        const int P = slots_.size();
        if (pg.slot < 0 || pg.slot >= P) {
            proto::emit(out_, proto::line_err(proto::fmt("BGEN: slot %d out of range 0..%d", pg.slot, P - 1)));
            return;
        }
        if (slots_[pg.slot].active) {
            proto::emit(out_, proto::line_err(proto::fmt("BGEN: slot %d is busy", pg.slot)));
            return;
        }
        if (!prepare(pg, slots_[pg.slot], perr)) {
            strict_request_end(fam_);   // begin ran, but no work or successful trace to finish
            proto::emit(out_, proto::line_err(perr));
            return;
        }
        if (pg.cmd == "BGEN" && slots_[pg.slot].slot_read && pg.max_new > 0 && !pg.prefill_only) {
            // Zero head-of-line admit: the server gets its control lines at once, and all requests then read and decode together in one batch.
            proto::DoneFields d;
            d.prompt_len = slots_[pg.slot].prompt_len;
            d.reason = "admit";
            d.reused = slots_[pg.slot].reused_tokens;
            proto::emit(out_, proto::line_done(d));
            proto::emit(out_, proto::line_badm(pg.slot, true));
            slots_[pg.slot].admitted = true;
        }
    }

    /* The admit of a request (old prepare_req). The order of the calls is the order of the old body. */
    bool prepare(const proto::ParsedGen& pg, Req& rq, std::string& err) {
        slots_.begin(pg, rq, now_s());
        if (hooks.prompt) {
            if (!hooks.prompt(pg, rq, err)) { rq.active = false; return false; }
        } else {
            rq.prompt_ids = pg.ids;
        }
        rq.prompt_len = static_cast<int>(rq.prompt_ids.size());
        if (rq.prompt_len <= 0 || rq.prompt_len >= max_ctx) {
            err = "prompt length out of range (1.." + std::to_string(max_ctx - 1) + ")";
            rq.active = false;
            return false;
        }
        // The image rows are checked here, over the whole prompt (review E2-WAVE23 B1). A fault is a refusal of the request: ONE ERR line, no DONE, no BADM, the slot stays
        // free (the old form, ink_serve.h:619-634; the server reads an ERR line as the end of the request). Step::run_pass repeats the check per chunk as a fault of the caller.
        if (!rq.embed_idx.empty() || !rq.embeds.empty()) {
            bool has_img = false;
            std::string why;
            if (hidden <= 0) why = "the hidden size of the image rows is not set";
            else if (check_image_rows(rq, hidden, 0, rq.prompt_len, has_img, why)) why.clear();
            if (!why.empty()) {
                err = "bad request: " + why;
                rq.active = false;
                return false;
            }
        }
        if (hooks.accept && !hooks.accept(rq, err)) { rq.active = false; return false; }
        int reuse = 0;
        if (hooks.reuse) {
            reuse = hooks.reuse(rq);
        } else {
            fam_->slot_reset(fam_, rq.slot);
            rq.cached_prefix.clear();
            rq.prompt_ckpt_prefix.clear();
        }
        if (reuse > 0) proto::emit(out_, proto::line_resume(reuse));
        slots_.start_read(rq, reuse);
        if (hooks.started) hooks.started(rq, reuse);
        return true;
    }

    Slots& slots_;
    strata_family* fam_;
    std::FILE* out_;
    std::FILE* log_;
    bool quit_ = false;
};

}  // namespace serve
}  // namespace one
}  // namespace strata

#endif  // STRATA_ONE_SERVE_SLOTS_HPP
