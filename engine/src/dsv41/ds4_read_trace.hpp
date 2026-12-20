// src/dsv41/ds4_read_trace.hpp - the DeepSeek read-path records on the ONE trace (one/core/one_trace.hpp). ASD-STE100.
// Unit MOVE-TRACE (14 Dec 2026): the family has no trace file, buffer, event pool or switch of its own. Each site in ds4_model.cu gives one LE
// record to the ONE ring. The records are family detail: they are written at STRATA_ONE_TRACE_LEVEL=3 only (with STRATA_ONE_TRACE set). A long
// prompt read makes many records: set STRATA_ONE_TRACE_RING large enough (the LS line counts the lost records).
// The times are host times (the core writer has no GPU timing event). The sites did not change, so no output bit changes, on or off.
//
// Only an item (20) and the host point kLend carries a byte size in "bytes": the LS byte sum adds these. Each other "bytes"
// below is a count, an index or a time: its record does not add to the sum (strata_ot_event_value, MOVES-NEON-r0 F-TR-1).
//
// The LE fields by code ("ev"; the core takes 0 to 2 and 7). ns -1 = not known.
//   16 host point   layer -1, eid = Pt, bytes = a, ns = b. tier 1 (the lend pool's making): ns = the age of the point at the record.
//   17 layer        layer, eid = chunk, tier 0 begin (why = rows; tier 1: index keys only), tier 2 end (ns = its time)
//   18 wait         layer, eid = kind (0 an io job of a RAM copy at the head, 1 a file read at the head, 2 a staging slot's DMA, 3 the bounds)
//   19 layer's flow layer, tier 0: eid = guesses, bytes = items, ns = time since the flow began; tier 1: eid = guesses not picked
//   20 item         layer, eid = expert, tier = kind letter (R RAM copy, F file read, P pinned RAM tier, D pinned slot, C cache, M direct),
//                   why = 1 guess, 2 guess not picked, 4 lent; bytes copied; ns = its io time (first start to last end)
//   21 span         layer, eid = rows, tier = B (batch of streamed experts) or V (VRAM share), bytes = items or slots, ns = time since enqueue
//   22 route pick   layer, eid = expert, tier = Loc (+16 zero copy), why = 1 host-routed window, 4 during a window read; bytes = token
#pragma once

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "../one/core/one_trace.hpp"

namespace strata::ds4::rtrace {

enum Ev : int { kEvPt = 16, kEvLayer = 17, kEvWait = 18, kEvFlow = 19, kEvItem = 20, kEvSpan = 21, kEvPick = 22 };

inline int64_t ns() {
    return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline int64_t ms_to_ns(double ms) { return (int64_t) std::llround(ms * 1e6); }
inline bool detail_on() { return strata_ot_on() && strata_ot_global()->level >= 3; }

// a pick's place at its route (card / RAM store: ready, reads under way / file / RAM tier; +16 zero copy)
enum : uint8_t { kLocCard = 0, kLocRamReady = 1, kLocRamLoading = 2, kLocFile = 3, kLocRamTier = 4, kLocZeroCopy = 16 };

// host points (eid of code 16)
enum Pt : int {
    kFcEnter = 0,   // forward_chunks entered (a = n tokens)
    kWarmEnd,       // warm_end: the last read's decode warm-up thread joined
    kCacheDrain,    // borrow_begin: the expert cache's swaps drained
    kRcDrain,       // borrow_begin: the recent slots drained
    kLend,          // borrow_begin: the room laid out, zeroed and synchronised (a = lent bytes, b = VRAM experts out of the read's set)
    kTl,            // forward_chunks' own clock starts (a = chunks, b = rows a chunk)
    kSubmit,        // the device threads given the run (a = layer-major)
    kDevEnter,      // run_dev_chunks entered (device thread)
    kDevSync,       // its streams synchronised
    kDevSpec0,      // the first layer's likely experts queued and pumped
    kEgWait,        // a chunk's Engram rows ready (a = chunk, b = ns waited for them)
    kEmbDone,       // a chunk's embedding rows copied on the host (a = chunk)
    kDevDone,       // run_dev_chunks' chunks all enqueued (device thread)
    kAllIdle,       // forward_chunks saw every device thread idle (its 50 ms poll; a = ns the flow's io threads were busy in the run, summed)
    kBackSync,      // borrow_end: the streams synchronised, before the read-back
    kBackRead,      // borrow_end: the read-back threads joined (a = ns of file reads, b = ns of copies, summed over threads)
    kBackJobs,      // borrow_end: counted (a = experts read back, b = bytes)
    kBackEnd,       // borrow_end returned
    kHeadSync,      // the head device's stream synchronised (the logits)
    kProfDone,      // DS4_PROF's prompt table collected and printed (nothing when off)
    kStatsDone,     // DS4_FLOW_STATS' line printed (nothing when off)
    kCacheTick,     // pm_learn / cache_tick done
    kSettle,        // lm_end / cache_settle done
    kWarmAfter,     // warm_after: the decode warm-up thread started
    kSeed,          // seed_drafter done
    kFcExit,        // forward_chunks' checkpoints kept, returning (the success path)
    kWinEnter,      // a window of a window read (feed_windows: reads under 96 tokens, resume reads) entered (a = T, b = its index in the read)
    kWinEnq,        //   its layers about to be enqueued
    kWinSync,       //   the card done (the head's stream synchronised)
    kWinExit,       //   returning
    kWinCkpt,       //   a checkpoint or mark between two window calls of one read (feed_mark, feed_marks) done
    kNPt
};

// the adapter of the read-path sites: each call is one record of the ONE ring (the ring takes several writer threads). The layer of a layer's
// records is the one layer_begin opened (the device thread alone writes it).
struct Records {
    bool on = false;
    int layer = -1;
    int64_t t_layer = 0, t_sync0 = 0;

    void put(int ev, int il, int eid, int tier, int why, long long bytes, long long dur) {
        if (!on) return;
        const bool size = ev == kEvItem || (ev == kEvPt && eid == kLend);   // bytes copied, lent bytes
        if (size) strata_ot_event(ev, il, eid, tier, why, bytes, dur);
        else strata_ot_event_value(ev, il, eid, tier, why, bytes, dur);
    }
    int rec(cudaStream_t) { return -1; }   // no GPU timing event: the ONE trace records host times
    void pt(int p, int64_t a = 0, int64_t b = 0) { put(kEvPt, -1, p, 0, 0, a, b); }
    void pt_at(int p, int64_t t, int64_t a = 0, int64_t = 0) { put(kEvPt, -1, p, 1, 0, a, ns() - t); }
    void run_begin(int n) { pt(kFcEnter, n); }
    void run_base(cudaStream_t, int dev_id) { pt(kDevSync, dev_id); }
    void layer_begin(int k, int il, int T, bool kv_only, cudaStream_t) {
        layer = il;
        t_layer = ns();
        t_sync0 = 0;
        put(kEvLayer, il, k, kv_only ? 1 : 0, T, 0, 0);
    }
    void layer_gpu(int, cudaStream_t) {}
    void layer_sync(int which) {   // 0: before the host waits for the bounds, 1: the bounds are back
        if (which == 0) t_sync0 = ns();
        else if (t_sync0 != 0) put(kEvWait, layer, 3, 0, 0, 0, ns() - t_sync0);
    }
    void fl_begin(int64_t t_fl0, int64_t lb, int64_t le, int n_spec) { put(kEvFlow, layer, n_spec, 0, 0, le - lb, ns() - t_fl0); }
    void fl_wait(int kind, double ms) { put(kEvWait, layer, kind, 0, 0, 0, ms_to_ns(ms)); }
    void fl_harvest() {}
    // (the sites' argument list: the item's stamps of the push, the io jobs and the DMA, and the event indices, are not recorded)
    void item(int64_t, int il, int e, char kind, bool spec, bool unpicked, bool lent, uint32_t bytes, int64_t, int64_t, int64_t t_io0, int64_t t_io1,
              int64_t, int, int) {
        put(kEvItem, il, e, kind, (spec ? 1 : 0) | (unpicked ? 2 : 0) | (lent ? 4 : 0), bytes, t_io0 > 0 && t_io1 >= t_io0 ? t_io1 - t_io0 : -1);
    }
    void fl_close(int unpicked) { put(kEvFlow, layer, unpicked, 1, 0, 0, 0); }
    void span(char kind, int64_t a, int64_t b, int rows, int64_t t_enq, int, int) { put(kEvSpan, layer, rows, kind, 0, b - a, ns() - t_enq); }
    void layer_end(cudaStream_t) { put(kEvLayer, layer, 0, 2, 0, 0, t_layer != 0 ? ns() - t_layer : -1); }
};

}  // namespace strata::ds4::rtrace
