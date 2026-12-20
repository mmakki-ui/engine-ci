/* core/one_trace.hpp - one/wp10: unified host trace ring + byte/VRAM ledger (ported from batch47/lane_trace.hpp).
 * Host code only. Compiles as C11 and C++17 (gcc -std=c11 -Wall -Wextra -Werror -Wc++-compat).
 * Zero model names, zero PC numbers, zero env writes (SR 7).
 */
#ifndef STRATA_ONE_TRACE_HPP
#define STRATA_ONE_TRACE_HPP

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__linux__) || defined(__unix__)
#include <unistd.h>
#endif
#include "one_state.hpp"   /* U-B3a-2 (B0-09): the STATE group "trace" (a header of the same folder) */

#ifdef __cplusplus
extern "C" {
#endif

#define STRATA_OT_VER 1
#define STRATA_OT_HAS_STEP_ONE 1 /* TRACE-CORE: this header has strata_ot_step_one, strata_ot_launch_add and strata_ot_wait (a test family tells an old core from a new one) */

/* one/wp10: the ring takes SEVERAL writer threads (a lane worker and the lend-back thread feed it at once). One spin lock guards a put
 * (a few ns when free); head, tail and lost are read and written with acquire/release, so the one flush thread reads only whole records.
 * No GNU builtins (not GCC, not clang): the macros are plain, a single writer only (a note, not a silent claim: the box uses GCC). */
#if defined(__GNUC__) || defined(__clang__)
#define STRATA_OT_LD(p) __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define STRATA_OT_ST(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#define STRATA_OT_LOCK(s) while (__atomic_exchange_n(&(s)->lk, 1, __ATOMIC_ACQUIRE)) { }
#define STRATA_OT_UNLOCK(s) __atomic_store_n(&(s)->lk, 0, __ATOMIC_RELEASE)
#else
#define STRATA_OT_LD(p) (*(p))
#define STRATA_OT_ST(p, v) (*(p) = (v))
#define STRATA_OT_LOCK(s) ((void) 0)
#define STRATA_OT_UNLOCK(s) ((void) 0)
#endif

enum strata_ot_tp {
    STRATA_OT_LB = 1, /* step or read chunk */
    STRATA_OT_LG = 2, /* graph capture/replay */
    STRATA_OT_LC = 3, /* lane call */
    STRATA_OT_LE = 4, /* tier / byte-ledger event */
    STRATA_OT_LM = 5  /* memory / VRAM ledger snapshot */
};

#define STRATA_OT_LW 6 /* one/t1c: a lane worker round (main engine) */
#define STRATA_OT_LJ 7 /* one/t1c: a lane job (main engine) */

typedef struct strata_ot_rec {
    uint8_t tp;
    uint8_t a;
    uint8_t b;
    uint8_t c;
    int32_t i[7];
    int64_t t[8];
} strata_ot_rec;

typedef struct strata_ot_state {
    int on;
    int level;
    int seed;
    uint32_t cap;
    uint32_t head;
    uint32_t tail;
    uint64_t lost;
    strata_ot_rec* ring;
    FILE* fp;
    long long seq;
    long long req;
    int64_t epoch0_ns;
    int64_t req_t0_ns;
    double last_vram_free_mib;
    double last_pin_new_mib;
    char path[512];
    int lk;      /* one/wp10: the put lock */
    int ext_end; /* one/wp10: 1 = the engine passes the counts at the request end (strata_ot_request_end): the ring form stops */
    int64_t link_wait_ns; /* one/wp10e: the time the host waited for a copy over the link since the last summary (both engines feed it) */
    int64_t link_bytes;   /* one/wp10e: the bytes that crossed the link in those copies (tier-1 reads and stream copies) */
    int64_t link_n;       /* one/wp10e: the number of feeds; 0 = no feed = the LS line has no link field (the old line) */
    int64_t ple_gather_ns; /* U-B3c-1: the PLE (per-layer embedding) host gather time since the last summary (model neutral: any engine may feed it) */
    int64_t ple_h2d_b;     /* U-B3c-1: the bytes that the PLE host-to-device copies moved */
    int64_t ple_h2d_ns;    /* U-B3c-1: the time of those copies (CUDA events, measured by the caller) */
    int64_t ple_postop_ns; /* U-B3c-1: the time of the PLE post-operations on the card (CUDA events, measured by the caller) */
    int64_t ple_n;         /* U-B3c-1: the number of feeds; 0 = no feed = the LS line has no ple field (the old line) */
    /* TRACE-CORE (RULING-TRACE-ONE 8.1): running totals for the step record LB of the core loop. The "seen" fields hold the totals at the last step record:
     * the record gets the difference. The family feeds the totals through strata_ot_launch_add and strata_ot_wait (the link counter). */
    int64_t launch_tot;    /* the sum of the launch counts that the family fed */
    int64_t launch_feeds;  /* the number of launch feeds; 0 = the family gave no count (LB n_launch = -1) */
    int64_t wait_tot_ns;   /* the sum of the host waits (the link counter feeds it) */
    int64_t wait_tot_n;    /* the number of host waits; 0 = the family gave no wait (LB n_host_wait and host_wait_ns = -1) */
    int64_t launch_seen;   /* launch_tot at the last step record */
    int64_t wait_seen_ns;  /* wait_tot_ns at the last step record */
    int64_t wait_seen_n;   /* wait_tot_n at the last step record */
    /* STORE-TRACE (D19): running totals of store wait and lane wait since the last LS summary.
     * Store: any family with a store (core/one_store.hpp) feeds store_wait_ns, store_bytes, store_hits, store_misses.
     * Lane wait: the card or host wait for the CPU lane. No feed since last LS (n == 0) = no field on LS. Trace off = no work. */
    int64_t store_wait_ns;
    int64_t store_bytes;
    int64_t store_hits;
    int64_t store_misses;
    int64_t store_n;
    int64_t lane_wait_ns;
    int64_t lane_wait_n;
    /* G4A-E2: decode-only vs prefill separation for store wait and lane wait (default 0 = decode/legacy).
     * Zero prefill feeds since the last LS = byte-identical LS line. */
    int in_prefill;
    int64_t prefill_store_wait_ns;
    int64_t prefill_store_bytes;
    int64_t prefill_store_hits;
    int64_t prefill_store_misses;
    int64_t prefill_store_n;
    int64_t prefill_lane_wait_ns;
    int64_t prefill_lane_wait_n;
} strata_ot_state;

#ifdef __cplusplus
inline strata_ot_state* strata_ot_global(void) {
    static strata_ot_state s = { 0, 2, 0, 65536u, 0u, 0u, 0ULL, NULL, NULL, 0LL, 0LL, 0LL, 0LL, 0.0, 0.0, {0}, 0, 0, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL };
    return &s;
}
#else
static inline strata_ot_state* strata_ot_global(void) {
    static strata_ot_state s = { 0, 2, 0, 65536u, 0u, 0u, 0ULL, NULL, NULL, 0LL, 0LL, 0LL, 0LL, 0.0, 0.0, {0}, 0, 0, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL };
    return &s;
}
#endif

static inline int strata_ot_on(void) {
    return strata_ot_global()->on;
}

/* U-B3a-2 (B0-09, E4): the STATE group "trace" = the ring of the process: via, level, ring size, records put, records lost, request count.
 * strata_ot_init_state puts this function on the sync list when the ring is on. A ring that is off writes no group. */
STRATA_ONE_FN void one_trace_state_sync(void) {
    const strata_ot_state* s = strata_ot_global();
    if (!s->on || s->ring == NULL) return;
    strata_one_state_group_via("trace");
    strata_one_state_num("trace", "level", s->level);
    strata_one_state_num("trace", "ring", (long long) s->cap);
    strata_one_state_num("trace", "records", (long long) STRATA_OT_LD(&s->head));
    strata_one_state_num("trace", "lost", (long long) s->lost);
    strata_one_state_num("trace", "req", s->req);
}

static inline int64_t strata_ot_now_ns(void) {
#if defined(CLOCK_REALTIME)
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) == 0) {
        return (int64_t) ts.tv_sec * 1000000000LL + (int64_t) ts.tv_nsec;
    }
#endif
    return (int64_t) time(NULL) * 1000000000LL;
}

static inline void strata_ot_close(strata_ot_state* s) {
    if (s->fp != NULL) {
        fclose(s->fp);
        s->fp = NULL;
    }
    free(s->ring);
    s->ring = NULL;
    s->on = 0;
    s->head = 0u;
    s->tail = 0u;
    s->lost = 0ULL;
    s->seq = 0LL;
    s->req = 0LL;
    s->store_wait_ns = 0LL;
    s->store_bytes = 0LL;
    s->store_hits = 0LL;
    s->store_misses = 0LL;
    s->store_n = 0LL;
    s->lane_wait_ns = 0LL;
    s->lane_wait_n = 0LL;
    s->in_prefill = 0;
    s->prefill_store_wait_ns = 0LL;
    s->prefill_store_bytes = 0LL;
    s->prefill_store_hits = 0LL;
    s->prefill_store_misses = 0LL;
    s->prefill_store_n = 0LL;
    s->prefill_lane_wait_ns = 0LL;
    s->prefill_lane_wait_n = 0LL;
}

static inline int strata_ot_parse_int_strict(const char* val, long long lo, long long hi, long long* out) {
    char* end = NULL;
    long long n;
    if (val == NULL || *val == '\0') return 0;
    n = strtoll(val, &end, 10);
    if (end == val || *end != '\0' || n < lo || n > hi) return -1;
    *out = n;
    return 1;
}

/* Initialize state `s`. Returns 0 on success (off or on), -1 on invalid switch/file fault (caller exits 2). */
static inline int strata_ot_init_state(strata_ot_state* s,
                                       const char* base_path,
                                       const char* level_str,
                                       const char* ring_str,
                                       const char* seed_str,
                                       FILE* log) {
    long long lvl = 2, rcap = 65536, sd = 0;
    long pid = 0;
    int r;

    strata_ot_close(s);
    if (base_path == NULL || *base_path == '\0') return 0; /* off = zero work */

    if (level_str != NULL && *level_str != '\0') {
        r = strata_ot_parse_int_strict(level_str, 1, 3, &lvl);
        if (r < 0) {
            if (log != NULL) fprintf(log, "[one-fault] invalid STRATA_ONE_TRACE_LEVEL=%s (must be 1..3)\n", level_str);
            return -1;
        }
    }
    if (ring_str != NULL && *ring_str != '\0') {
        r = strata_ot_parse_int_strict(ring_str, 16, 16777216, &rcap);
        if (r < 0) {
            if (log != NULL) fprintf(log, "[one-fault] invalid STRATA_ONE_TRACE_RING=%s (must be 16..16777216)\n", ring_str);
            return -1;
        }
    }
    if (seed_str != NULL && *seed_str != '\0') {
        r = strata_ot_parse_int_strict(seed_str, 0, 2, &sd);
        if (r < 0) {
            if (log != NULL) fprintf(log, "[one-fault] invalid STRATA_ONE_TRACE_SEED=%s (must be 0..2)\n", seed_str);
            return -1;
        }
    }

#if defined(__linux__) || defined(__unix__)
    pid = (long) getpid();
#endif
    snprintf(s->path, sizeof(s->path), "%s.%ld.jsonl", base_path, pid);
    s->fp = fopen(s->path, "w");
    if (s->fp == NULL) {
        if (log != NULL) fprintf(log, "[one-fault] cannot open trace file: %s\n", s->path);
        return -1;
    }
    s->ring = (strata_ot_rec*) calloc((size_t) rcap, sizeof(strata_ot_rec));
    if (s->ring == NULL) {
        fclose(s->fp);
        s->fp = NULL;
        if (log != NULL) fprintf(log, "[one-fault] out of memory for trace ring\n");
        return -1;
    }
    s->level = (int) lvl;
    s->cap = (uint32_t) rcap;
    s->seed = (int) sd;
    s->epoch0_ns = strata_ot_now_ns();
    s->req_t0_ns = s->epoch0_ns;
    s->on = 1;
    strata_one_sync_add(one_trace_state_sync);
    fprintf(s->fp,
            "{\"v\":%d,\"seq\":%lld,\"tp\":\"LH\",\"t_ns\":%lld,\"req\":0,\"level\":%d,\"ring\":%u,\"seed\":%d,\"pid\":%ld}\n",
            STRATA_OT_VER, s->seq++, (long long) s->epoch0_ns, s->level, s->cap, s->seed, pid);
    fflush(s->fp);
    if (log != NULL) {
        fprintf(log, "[one-trace] {\"v\":%d,\"tp\":\"ON\",\"path\":\"%s\",\"level\":%d,\"ring\":%u,\"seed\":%d}\n",
                STRATA_OT_VER, s->path, s->level, s->cap, s->seed);
    }
    return 0;
}

static inline void strata_ot_put(strata_ot_state* s, const strata_ot_rec* x) {
    uint32_t h;
    if (!s->on || s->ring == NULL) return;
    STRATA_OT_LOCK(s);
    h = s->head; /* only a writer under the lock changes head */
    if (s->seed == 1) {
        ++s->lost; /* seeded drop fault: gate must catch lost > 0 */
    } else if ((uint32_t) (h - STRATA_OT_LD(&s->tail)) >= s->cap) {
        ++s->lost;
    } else {
        s->ring[h % s->cap] = *x;
        STRATA_OT_ST(&s->head, h + 1u); /* publish the record */
    }
    STRATA_OT_UNLOCK(s);
}

static inline void strata_ot_step_s(strata_ot_state* s, int kind, int M, long long p0, long long dur_ns, int emit, int mode) {
    strata_ot_rec x;
    int64_t t1;
    if (!s->on) return;
    memset(&x, 0, sizeof(x));
    t1 = strata_ot_now_ns();
    x.tp = (uint8_t) STRATA_OT_LB;
    x.i[0] = kind;
    x.i[1] = M;
    x.i[2] = emit;
    x.i[3] = mode;
    x.t[0] = t1;
    x.t[1] = t1 - (int64_t) dur_ns;
    x.t[2] = (int64_t) p0;
    strata_ot_put(s, &x);
}

/* TRACE-CORE (RULING-TRACE-ONE 8.1): the step record LB of the CORE loop (every family). Same record as strata_ot_step_s, and:
 *   i[4] = S (the slots of the step; at least 1, so a core record is told from a family record, which has i[4] = 0);
 *   i[5] = the launches fed since the last step record (-1 = the family fed no launch count);
 *   i[6] = the host waits since the last step record, t[3] = their time in ns (-1 and -1 = the family fed no wait).
 * The 3 "seen" totals move to the totals, so the next record takes a new difference. The family calls nothing at the step end. */
static inline void strata_ot_step_one_s(strata_ot_state* s, int kind, int M, int S, long long p0, long long dur_ns, int emit, int mode) {
    strata_ot_rec x;
    int64_t t1;
    if (!s->on) return;
    memset(&x, 0, sizeof(x));
    t1 = strata_ot_now_ns();
    x.tp = (uint8_t) STRATA_OT_LB;
    x.i[0] = kind;
    x.i[1] = M;
    x.i[2] = emit;
    x.i[3] = mode;
    x.i[4] = S > 0 ? S : 1;
    x.t[0] = t1;
    x.t[1] = t1 - (int64_t) dur_ns;
    x.t[2] = (int64_t) p0;
    STRATA_OT_LOCK(s);
    if (s->launch_feeds > 0) x.i[5] = (int32_t) (s->launch_tot - s->launch_seen); else x.i[5] = -1;
    if (s->wait_tot_n > 0) {
        x.i[6] = (int32_t) (s->wait_tot_n - s->wait_seen_n);
        x.t[3] = s->wait_tot_ns - s->wait_seen_ns;
    } else {
        x.i[6] = -1;
        x.t[3] = -1;
    }
    s->launch_seen = s->launch_tot;
    s->wait_seen_ns = s->wait_tot_ns;
    s->wait_seen_n = s->wait_tot_n;
    STRATA_OT_UNLOCK(s);
    strata_ot_put(s, &x);
}

/* One LE record. no_size = 1: the value is NOT a byte size (a count, an index or a time). The LE line is the same line; the LS byte sum does
 * not add the value (MOVES-NEON-r0 F-TR-1). no_size stands in i[2], which an LE record did not use. */
static inline void strata_ot_le_s(strata_ot_state* s, int ev, int layer, int eid, int tier, int why, long long bytes, long long ns, int no_size) {
    strata_ot_rec x;
    if (!s->on || s->level < 2) return;
    memset(&x, 0, sizeof(x));
    x.tp = (uint8_t) STRATA_OT_LE;
    x.a = (uint8_t) ev;
    x.b = (uint8_t) tier;
    x.c = (uint8_t) why;
    x.i[0] = layer;
    x.i[1] = eid;
    x.i[2] = no_size;
    x.t[0] = strata_ot_now_ns();
    x.t[1] = (int64_t) bytes;
    x.t[2] = (int64_t) ns;
    strata_ot_put(s, &x);
}

static inline void strata_ot_event_s(strata_ot_state* s, int ev, int layer, int eid, int tier, int why, long long bytes, long long ns) {
    strata_ot_le_s(s, ev, layer, eid, tier, why, bytes, ns, 0);
}

static inline void strata_ot_mem_s(strata_ot_state* s, double vf_mib, double pin_mib,
                                   long long exp_card, long long exp_t1, long long exp_host,
                                   int kv_dev, int kv_host) {
    strata_ot_rec x;
    if (!s->on) return;
    memset(&x, 0, sizeof(x));
    x.tp = (uint8_t) STRATA_OT_LM;
    x.i[0] = kv_dev;
    x.i[1] = kv_host;
    x.t[0] = strata_ot_now_ns();
    x.t[1] = (int64_t) (vf_mib * 1000.0);
    x.t[2] = (int64_t) (pin_mib * 1000.0);
    x.t[3] = (int64_t) exp_card;
    x.t[4] = (int64_t) exp_t1;
    x.t[5] = (int64_t) exp_host;
    STRATA_OT_LOCK(s);
    s->last_vram_free_mib = vf_mib;
    s->last_pin_new_mib = pin_mib;
    STRATA_OT_UNLOCK(s);
    strata_ot_put(s, &x);
}

/* one/wp10e: the link counter, ONE implementation for both engines. wait_ns = the time the host waited for a copy over the link (a negative or zero
 * value adds nothing to the time); bytes = the bytes that crossed it (a negative value adds nothing). The next summary prints the sums as
 * "link_wait_ms", "link_bytes", "link_n" and clears them. No feed since the last summary = no field. Trace off = no work. */
static inline void strata_ot_link_add_s(strata_ot_state* s, long long wait_ns, long long bytes) {
    if (!s->on) return;
    STRATA_OT_LOCK(s);
    if (wait_ns > 0) s->link_wait_ns += (int64_t) wait_ns;
    if (bytes > 0) s->link_bytes += (int64_t) bytes;
    ++s->link_n;
    if (wait_ns > 0) s->wait_tot_ns += (int64_t) wait_ns;   /* TRACE-CORE: the running host-wait total for the step record (never cleared; the step record takes the difference) */
    ++s->wait_tot_n;
    STRATA_OT_UNLOCK(s);
}
static inline void strata_ot_link_add(long long wait_ns, long long bytes) {
    strata_ot_link_add_s(strata_ot_global(), wait_ns, bytes);
}

/* TRACE-CORE (RULING-TRACE-ONE 8.1): the launch counter, the form of the link counter. n = the device calls that the family made (a count above 0 adds to the total).
 * The step record of the core loop (strata_ot_step_one) prints the difference of the total between 2 step records. Trace off = no work. */
static inline void strata_ot_launch_add_s(strata_ot_state* s, long long n) {
    if (!s->on) return;
    STRATA_OT_LOCK(s);
    if (n > 0) s->launch_tot += (int64_t) n;
    ++s->launch_feeds;
    STRATA_OT_UNLOCK(s);
}
static inline void strata_ot_launch_add(long long n) {
    strata_ot_launch_add_s(strata_ot_global(), n);
}

/* U-B3c-1: the PLE counter, the same form as the link counter and as model neutral (no model name, no PLE size, no PC number: the caller gives the numbers it measured).
 * gather_ns = host time of the row gather; h2d_b / h2d_ns = bytes and CUDA-event time of the host-to-device copy; postop_ns = CUDA-event time of the PLE post-operations.
 * A negative value adds nothing. The next summary prints the sums as "ple_gather_ms", "ple_h2d_b", "ple_h2d_ms", "ple_postop_ms", "ple_n" and clears them.
 * No feed since the last summary = no field (the old line, byte for byte). Trace off = no work. */
static inline void strata_ot_ple_add_s(strata_ot_state* s, long long gather_ns, long long h2d_b, long long h2d_ns, long long postop_ns) {
    if (!s->on) return;
    STRATA_OT_LOCK(s);
    if (gather_ns > 0) s->ple_gather_ns += (int64_t) gather_ns;
    if (h2d_b > 0) s->ple_h2d_b += (int64_t) h2d_b;
    if (h2d_ns > 0) s->ple_h2d_ns += (int64_t) h2d_ns;
    if (postop_ns > 0) s->ple_postop_ns += (int64_t) postop_ns;
    ++s->ple_n;
    STRATA_OT_UNLOCK(s);
}
static inline void strata_ot_ple_add(long long gather_ns, long long h2d_b, long long h2d_ns, long long postop_ns) {
    strata_ot_ple_add_s(strata_ot_global(), gather_ns, h2d_b, h2d_ns, postop_ns);
}

/* G4A-E2: mark the current call scope as prefill (on != 0) or decode (on == 0) so store_wait_ms / lane_wait_ms
 * stay decode-only while prefill counters remain observable in separate LS fields. Returns the previous value. */
static inline int strata_ot_prefill_set_s(strata_ot_state* s, int on) {
    int prev;
    if (!s->on) return 0;
    STRATA_OT_LOCK(s);
    prev = s->in_prefill;
    s->in_prefill = on ? 1 : 0;
    STRATA_OT_UNLOCK(s);
    return prev;
}
static inline int strata_ot_prefill_set(int on) {
    return strata_ot_prefill_set_s(strata_ot_global(), on);
}

/* STORE-TRACE (D19): the store counter, ONE for every family with a store (core/one_store.hpp).
 * wait_ns = ns waited for store slots; bytes = bytes read; hits / misses = slot hits / misses (negative adds nothing).
 * The next LS summary prints "store_wait_ms", "store_bytes", "store_hits", "store_misses", "store_n" and clears them
 * (or "prefill_store_*" when strata_ot_prefill_set(1) is active).
 * No feed since the last summary = no field (the old line, byte for byte). Trace off = no work. */
static inline void strata_ot_store_add_s(strata_ot_state* s, long long wait_ns, long long bytes, long long hits, long long misses) {
    if (!s->on) return;
    STRATA_OT_LOCK(s);
    if (s->in_prefill) {
        if (wait_ns > 0) s->prefill_store_wait_ns += (int64_t) wait_ns;
        if (bytes > 0) s->prefill_store_bytes += (int64_t) bytes;
        if (hits > 0) s->prefill_store_hits += (int64_t) hits;
        if (misses > 0) s->prefill_store_misses += (int64_t) misses;
        ++s->prefill_store_n;
    } else {
        if (wait_ns > 0) s->store_wait_ns += (int64_t) wait_ns;
        if (bytes > 0) s->store_bytes += (int64_t) bytes;
        if (hits > 0) s->store_hits += (int64_t) hits;
        if (misses > 0) s->store_misses += (int64_t) misses;
        ++s->store_n;
    }
    STRATA_OT_UNLOCK(s);
}
static inline void strata_ot_store_add(long long wait_ns, long long bytes, long long hits, long long misses) {
    strata_ot_store_add_s(strata_ot_global(), wait_ns, bytes, hits, misses);
}

/* STORE-TRACE (D19): the lane-wait counter, ONE for every family with a CPU lane.
 * wait_ns = ns the card or host waited for the CPU lane (negative or zero adds nothing to the time).
 * The next LS summary prints "lane_wait_ms", "lane_wait_n" and clears them
 * (or "prefill_lane_wait_*" when strata_ot_prefill_set(1) is active).
 * No feed since the last summary = no field (the old line, byte for byte). Trace off = no work. */
static inline void strata_ot_lane_wait_add_s(strata_ot_state* s, long long wait_ns) {
    if (!s->on) return;
    STRATA_OT_LOCK(s);
    if (s->in_prefill) {
        if (wait_ns > 0) s->prefill_lane_wait_ns += (int64_t) wait_ns;
        ++s->prefill_lane_wait_n;
    } else {
        if (wait_ns > 0) s->lane_wait_ns += (int64_t) wait_ns;
        ++s->lane_wait_n;
    }
    STRATA_OT_UNLOCK(s);
}
static inline void strata_ot_lane_wait_add(long long wait_ns) {
    strata_ot_lane_wait_add_s(strata_ot_global(), wait_ns);
}

/* one/t1c: the lane records of the MAIN engine (U1_LTRM hooks through core/one_trace_lane.hpp) in the ONE ring. tp LG 2, LC 3 (enum above),
 * LW 6, LJ 7. The flush prints them in the lane_trace.hpp form (no ring and tid fields: one ring). The LS line gets the lane sums ONLY when
 * lane records were in the ring since the last summary; no lane record = the old LS line, byte for byte. C11 and C++17. */
typedef struct strata_ot_lane_sum {
    long long n, n_lc, n_lw, n_lj, n_lg, jobs, bytes, lane, idle, idle_max, plan, own, join, wake, wake_max, wakes, slept, task, reach;
} strata_ot_lane_sum;

static inline void strata_ot_lane_zero(strata_ot_lane_sum* m) {
    memset(m, 0, sizeof(*m));
}

/* Returns 1 when x is a lane record (printed here), else 0 (the old branches print it). An LE record of ev 7 (reach) adds to the sum. */
static inline int strata_ot_lane_print(strata_ot_state* s, const strata_ot_rec* x, long long q, long long req, strata_ot_lane_sum* m) {
    if (x->tp == STRATA_OT_LE) {
        if (x->a == 7) m->reach += (long long) x->t[2];
        return 0;
    }
    if (x->tp == STRATA_OT_LG) {
        ++m->n; ++m->n_lg;
        fprintf(s->fp, "{\"v\":%d,\"seq\":%lld,\"tp\":\"LG\",\"t_ns\":%lld,\"req\":%lld,\"cpu\":%d,\"graph\":%d,\"why\":%d,\"key\":%d,\"cap_ns\":%lld}\n",
                STRATA_OT_VER, q, (long long) x->t[0], req, x->i[6], x->i[0], x->i[1], x->i[2], (long long) x->t[1]);
        return 1;
    }
    if (x->tp == STRATA_OT_LC) {
        const long long idle = (long long) x->t[6], lane = x->t[1] != 0 ? (long long) (x->t[0] - x->t[1]) : 0LL;
        ++m->n; ++m->n_lc;
        m->jobs += (long long) x->i[3];
        if (idle > 0) { m->idle += idle; if (idle > m->idle_max) m->idle_max = idle; }
        m->lane += lane;
        if (x->t[2] != 0 && x->t[1] != 0) m->plan += (long long) (x->t[2] - x->t[1]);
        if (x->t[4] != 0 && x->t[3] != 0) m->own += (long long) (x->t[4] - x->t[3]);
        if (x->t[5] != 0 && x->t[4] != 0) m->join += (long long) (x->t[5] - x->t[4]);
        if (x->a != 4) m->bytes += (long long) x->t[7];
        fprintf(s->fp, "{\"v\":%d,\"seq\":%lld,\"tp\":\"LC\",\"t_ns\":%lld,\"req\":%lld,\"cpu\":%d,\"call\":%d,\"mode\":%d,\"phase\":%d,\"layer\":%d,\"M\":%d,\"jobs\":%d,\"entries\":%d,"
                       "\"sleepers\":%d,\"idle_ns\":%lld,\"idle_how\":\"%s\",\"seen_ns\":%lld,\"plan_ns\":%lld,\"pub_ns\":%lld,\"own_ns\":%lld,\"join_ns\":%lld,\"ack_ns\":%lld,\"%s\":%lld}\n",
                STRATA_OT_VER, q, (long long) x->t[0], req, x->i[6], x->i[0], (int) x->a, (int) x->b, x->i[1], x->i[2], x->i[3], x->i[4], x->i[5], idle,
                idle < 0 ? "none" : (x->a <= 2 && idle > 15000000LL ? "sleep100" : "spin"), (long long) x->t[1], (long long) x->t[2], (long long) x->t[3],
                (long long) x->t[4], (long long) x->t[5], (long long) x->t[0], x->a == 4 ? "cache_hits" : "bytes", (long long) x->t[7]);
        return 1;
    }
    if (x->tp == STRATA_OT_LW) {
        ++m->n; ++m->n_lw;
        if (x->b) ++m->slept;
        if (x->t[2] >= 0) { m->wake += (long long) x->t[2]; ++m->wakes; if ((long long) x->t[2] > m->wake_max) m->wake_max = (long long) x->t[2]; }
        fprintf(s->fp, "{\"v\":%d,\"seq\":%lld,\"tp\":\"LW\",\"t_ns\":%lld,\"req\":%lld,\"cpu\":%d,\"call\":%d,\"mode\":%d,\"slot\":%d,\"wake_ns\":%lld,\"slept\":%d,"
                       "\"start_ns\":%lld,\"finish_ns\":%lld,\"done_ord\":%d}\n",
                STRATA_OT_VER, q, (long long) x->t[0], req, x->i[6], x->i[0], (int) x->a, x->i[1], (long long) x->t[2], (int) x->b, (long long) x->t[1],
                (long long) x->t[0], x->i[2]);
        return 1;
    }
    if (x->tp == STRATA_OT_LJ) {
        ++m->n; ++m->n_lj;
        m->task += (long long) (x->t[0] - x->t[1] - x->t[2]);
        fprintf(s->fp, "{\"v\":%d,\"seq\":%lld,\"tp\":\"LJ\",\"t_ns\":%lld,\"req\":%lld,\"cpu\":%d,\"call\":%d,\"slot\":%d,\"task\":%d,\"job\":%d,\"layer\":%d,\"eid\":%d,"
                       "\"bytes\":%lld,\"phase\":%d,\"r0\":%lld,\"r1\":%lld,\"t0_ns\":%lld,\"t1_ns\":%lld,\"wait_ns\":%lld,\"ord\":%d}\n",
                STRATA_OT_VER, q, (long long) x->t[0], req, x->i[6], x->i[0], x->i[1], x->i[2], (int) x->b, x->i[3], x->i[4], (long long) x->t[3], (int) x->a,
                (long long) x->t[4], (long long) x->t[5], (long long) x->t[1], (long long) x->t[0], (long long) x->t[2], x->i[5]);
        return 1;
    }
    return 0;
}

/* The lane sums at the end of the LS line, ONLY after lane records (m->n > 0). */
static inline void strata_ot_lane_ls(char* ls, size_t cap, const strata_ot_lane_sum* m) {
    size_t ln;
    if (m->n <= 0) return;
    ln = strlen(ls);
    if (ln == 0 || ls[ln - 1] != '}' || ln + 700 >= cap) return;
    snprintf(ls + ln - 1, cap - ln + 1,
             ",\"calls\":%lld,\"jobs\":%lld,\"lane_bytes\":%lld,\"lane_ns\":%lld,\"idle_ns\":%lld,\"idle_max_ns\":%lld,\"plan_ns\":%lld,\"own_ns\":%lld,\"join_ns\":%lld,"
             "\"reach_wait_ns\":%lld,\"wake_ns\":%lld,\"wake_max_ns\":%lld,\"wakes\":%lld,\"slept\":%lld,\"rounds\":%lld,\"tasks\":%lld,\"task_ns\":%lld,\"graphs\":%lld}",
             m->n_lc, m->jobs, m->bytes, m->lane, m->idle, m->idle_max, m->plan, m->own, m->join, m->reach, m->wake, m->wake_max, m->wakes, m->slept,
             m->n_lw, m->n_lj, m->task, m->n_lg);
}

static inline void strata_ot_flush_s(strata_ot_state* s, long long tokens, long long prompt, FILE* log) {
    uint32_t k, head_snap;
    double last_vf, last_pin;
    long long n_lb = 0, n_le = 0, n_lm = 0, sum_bytes = 0, sum_step_ns = 0, sum_emit = 0;
    unsigned long long lost;
    int64_t t1;
    long long req;
    char ls[2048];   /* one/t1c: room for the lane sums (the old line fits as before) */
    long long lk_ns = 0, lk_b = 0, lk_n = 0;
    long long pl_g = 0, pl_b = 0, pl_h = 0, pl_p = 0, pl_n = 0;   /* U-B3c-1 */
    long long st_ns = 0, st_b = 0, st_h = 0, st_m = 0, st_n = 0;   /* STORE-TRACE (D19) */
    long long lw_ns = 0, lw_n = 0;                                 /* STORE-TRACE (D19) */
    long long pf_st_ns = 0, pf_st_b = 0, pf_st_h = 0, pf_st_m = 0, pf_st_n = 0;   /* G4A-E2 */
    long long pf_lw_ns = 0, pf_lw_n = 0;                                          /* G4A-E2 */
    strata_ot_lane_sum lsum;   /* one/t1c */
    strata_ot_lane_zero(&lsum);

    if (!s->on || s->fp == NULL) return;
    req = ++s->req;
    head_snap = STRATA_OT_LD(&s->head);
    for (k = s->tail; k != head_snap; ++k) {
        const strata_ot_rec* x = &s->ring[k % s->cap];
        long long q = s->seq++;
        if (strata_ot_lane_print(s, x, q, req, &lsum)) continue;   /* one/t1c: LG LC LW LJ */
        if (x->tp == STRATA_OT_LB) {
            ++n_lb;
            sum_emit += (long long) x->i[2];
            sum_step_ns += (long long) (x->t[0] - x->t[1]);
            if (x->i[4] > 0) {   /* TRACE-CORE: a core step record (S >= 1): the line of the family form and the 4 new fields at the end */
                fprintf(s->fp,
                        "{\"v\":%d,\"seq\":%lld,\"tp\":\"LB\",\"t_ns\":%lld,\"req\":%lld,\"kind\":%d,\"M\":%d,\"emit\":%d,\"mode\":%d,\"t0_ns\":%lld,\"t1_ns\":%lld,\"p0\":%lld,"
                        "\"S\":%d,\"n_launch\":%d,\"n_host_wait\":%d,\"host_wait_ns\":%lld}\n",
                        STRATA_OT_VER, q, (long long) x->t[0], req, x->i[0], x->i[1], x->i[2], x->i[3],
                        (long long) x->t[1], (long long) x->t[0], (long long) x->t[2],
                        x->i[4], x->i[5], x->i[6], (long long) x->t[3]);
            } else {
                fprintf(s->fp,
                        "{\"v\":%d,\"seq\":%lld,\"tp\":\"LB\",\"t_ns\":%lld,\"req\":%lld,\"kind\":%d,\"M\":%d,\"emit\":%d,\"mode\":%d,\"t0_ns\":%lld,\"t1_ns\":%lld,\"p0\":%lld}\n",
                        STRATA_OT_VER, q, (long long) x->t[0], req, x->i[0], x->i[1], x->i[2], x->i[3],
                        (long long) x->t[1], (long long) x->t[0], (long long) x->t[2]);
            }
        } else if (x->tp == STRATA_OT_LE) {
            ++n_le;
            if (x->i[2] == 0) sum_bytes += (long long) x->t[1];   /* F-TR-1: byte sizes only */
            fprintf(s->fp,
                    "{\"v\":%d,\"seq\":%lld,\"tp\":\"LE\",\"t_ns\":%lld,\"req\":%lld,\"ev\":%d,\"layer\":%d,\"eid\":%d,\"tier\":%d,\"why\":%d,\"bytes\":%lld,\"ns\":%lld}\n",
                    STRATA_OT_VER, q, (long long) x->t[0], req, (int) x->a, x->i[0], x->i[1], (int) x->b, (int) x->c,
                    (long long) x->t[1], (long long) x->t[2]);
        } else if (x->tp == STRATA_OT_LM) {
            ++n_lm;
            fprintf(s->fp,
                    "{\"v\":%d,\"seq\":%lld,\"tp\":\"LM\",\"t_ns\":%lld,\"req\":%lld,\"vf_mib\":%.3f,\"pin_mib\":%.3f,\"exp_card\":%lld,\"exp_t1\":%lld,\"exp_host\":%lld,\"kv_dev\":%d,\"kv_host\":%d}\n",
                    STRATA_OT_VER, q, (long long) x->t[0], req, (double) x->t[1] * 1e-3, (double) x->t[2] * 1e-3,
                    (long long) x->t[3], (long long) x->t[4], (long long) x->t[5], x->i[0], x->i[1]);
        }
    }
    STRATA_OT_ST(&s->tail, head_snap);
    if (tokens < 0) tokens = sum_emit; /* one/wp10: tokens < 0 = the sum of the emit fields of the request */
    STRATA_OT_LOCK(s);
    lost = (unsigned long long) s->lost;
    s->lost = 0ULL;
    last_vf = s->last_vram_free_mib;
    last_pin = s->last_pin_new_mib;
    lk_ns = (long long) s->link_wait_ns; lk_b = (long long) s->link_bytes; lk_n = (long long) s->link_n;   /* one/wp10e */
    s->link_wait_ns = 0; s->link_bytes = 0; s->link_n = 0;
    pl_g = (long long) s->ple_gather_ns; pl_b = (long long) s->ple_h2d_b; pl_h = (long long) s->ple_h2d_ns; pl_p = (long long) s->ple_postop_ns; pl_n = (long long) s->ple_n;   /* U-B3c-1 */
    s->ple_gather_ns = 0; s->ple_h2d_b = 0; s->ple_h2d_ns = 0; s->ple_postop_ns = 0; s->ple_n = 0;
    st_ns = (long long) s->store_wait_ns; st_b = (long long) s->store_bytes; st_h = (long long) s->store_hits; st_m = (long long) s->store_misses; st_n = (long long) s->store_n;   /* STORE-TRACE (D19) */
    s->store_wait_ns = 0; s->store_bytes = 0; s->store_hits = 0; s->store_misses = 0; s->store_n = 0;
    lw_ns = (long long) s->lane_wait_ns; lw_n = (long long) s->lane_wait_n;   /* STORE-TRACE (D19) */
    s->lane_wait_ns = 0; s->lane_wait_n = 0;
    pf_st_ns = (long long) s->prefill_store_wait_ns; pf_st_b = (long long) s->prefill_store_bytes;   /* G4A-E2 */
    pf_st_h = (long long) s->prefill_store_hits; pf_st_m = (long long) s->prefill_store_misses; pf_st_n = (long long) s->prefill_store_n;
    s->prefill_store_wait_ns = 0; s->prefill_store_bytes = 0; s->prefill_store_hits = 0; s->prefill_store_misses = 0; s->prefill_store_n = 0;
    pf_lw_ns = (long long) s->prefill_lane_wait_ns; pf_lw_n = (long long) s->prefill_lane_wait_n;
    s->prefill_lane_wait_ns = 0; s->prefill_lane_wait_n = 0;
    STRATA_OT_UNLOCK(s);
    t1 = strata_ot_now_ns();
    if (s->seed == 2) {
        /* seeded silent-LS fault: gate must catch missing LS line */
        fflush(s->fp);
        s->req_t0_ns = t1;
        return;
    }
    snprintf(ls, sizeof(ls),
             "{\"v\":%d,\"seq\":%lld,\"tp\":\"LS\",\"t_ns\":%lld,\"req\":%lld,\"t0_ns\":%lld,\"t1_ns\":%lld,\"tokens\":%lld,\"prompt\":%lld,\"steps\":%lld,\"events\":%lld,\"mem_snaps\":%lld,\"bytes\":%lld,\"step_ns\":%lld,\"vf_mib\":%.3f,\"pin_mib\":%.3f,\"lost\":%llu}",
             STRATA_OT_VER, s->seq++, (long long) t1, req, (long long) s->req_t0_ns, (long long) t1,
             tokens, prompt, n_lb, n_le, n_lm, sum_bytes, sum_step_ns,
             last_vf, last_pin, lost);
    if (lk_n > 0) {   /* one/wp10e: the link fields only after a feed; the line without a feed is the old line */
        const size_t ln = strlen(ls);
        if (ln > 0 && ln + 96 < sizeof(ls) && ls[ln - 1] == '}')
            snprintf(ls + ln - 1, sizeof(ls) - ln + 1, ",\"link_wait_ms\":%.3f,\"link_bytes\":%lld,\"link_n\":%lld}", (double) lk_ns * 1e-6, lk_b, lk_n);
    }
    if (pl_n > 0) {   /* U-B3c-1: the PLE fields only after a feed; the line without a feed is the old line */
        const size_t ln = strlen(ls);
        if (ln > 0 && ln + 160 < sizeof(ls) && ls[ln - 1] == '}')
            snprintf(ls + ln - 1, sizeof(ls) - ln + 1, ",\"ple_gather_ms\":%.3f,\"ple_h2d_b\":%lld,\"ple_h2d_ms\":%.3f,\"ple_postop_ms\":%.3f,\"ple_n\":%lld}",
                     (double) pl_g * 1e-6, pl_b, (double) pl_h * 1e-6, (double) pl_p * 1e-6, pl_n);
    }
    if (st_n > 0) {   /* STORE-TRACE (D19): the store fields only after a feed; the line without a feed is the old line */
        const size_t ln = strlen(ls);
        if (ln > 0 && ln + 160 < sizeof(ls) && ls[ln - 1] == '}')
            snprintf(ls + ln - 1, sizeof(ls) - ln + 1,
                     ",\"store_wait_ms\":%.3f,\"store_bytes\":%lld,\"store_hits\":%lld,\"store_misses\":%lld,\"store_n\":%lld}",
                     (double) st_ns * 1e-6, st_b, st_h, st_m, st_n);
    }
    if (lw_n > 0) {   /* STORE-TRACE (D19): the lane-wait fields only after a feed; the line without a feed is the old line */
        const size_t ln = strlen(ls);
        if (ln > 0 && ln + 80 < sizeof(ls) && ls[ln - 1] == '}')
            snprintf(ls + ln - 1, sizeof(ls) - ln + 1,
                     ",\"lane_wait_ms\":%.3f,\"lane_wait_n\":%lld}",
                     (double) lw_ns * 1e-6, lw_n);
    }
    if (pf_st_n > 0) {   /* G4A-E2: prefill store fields only after a prefill feed */
        const size_t ln = strlen(ls);
        if (ln > 0 && ln + 200 < sizeof(ls) && ls[ln - 1] == '}')
            snprintf(ls + ln - 1, sizeof(ls) - ln + 1,
                     ",\"prefill_store_wait_ms\":%.3f,\"prefill_store_bytes\":%lld,\"prefill_store_hits\":%lld,\"prefill_store_misses\":%lld,\"prefill_store_n\":%lld}",
                     (double) pf_st_ns * 1e-6, pf_st_b, pf_st_h, pf_st_m, pf_st_n);
    }
    if (pf_lw_n > 0) {   /* G4A-E2: prefill lane-wait fields only after a prefill feed */
        const size_t ln = strlen(ls);
        if (ln > 0 && ln + 100 < sizeof(ls) && ls[ln - 1] == '}')
            snprintf(ls + ln - 1, sizeof(ls) - ln + 1,
                     ",\"prefill_lane_wait_ms\":%.3f,\"prefill_lane_wait_n\":%lld}",
                     (double) pf_lw_ns * 1e-6, pf_lw_n);
    }
    strata_ot_lane_ls(ls, sizeof(ls), &lsum);   /* one/t1c: no lane record = no field */
    fprintf(s->fp, "%s\n", ls);
    fflush(s->fp);
    if (log != NULL) fprintf(log, "[one-trace] %s\n", ls);
    s->req_t0_ns = t1;
}

static inline void strata_ot_step(int kind, int M, long long p0, long long dur_ns, int emit, int mode) {
    strata_ot_step_s(strata_ot_global(), kind, M, p0, dur_ns, emit, mode);
}

/* TRACE-CORE: the step record of the core loop (every family); see strata_ot_step_one_s. */
static inline void strata_ot_step_one(int kind, int M, int S, long long p0, long long dur_ns, int emit, int mode) {
    strata_ot_step_one_s(strata_ot_global(), kind, M, S, p0, dur_ns, emit, mode);
}

static inline void strata_ot_event(int ev, int layer, int eid, int tier, int why, long long bytes, long long ns) {
    strata_ot_event_s(strata_ot_global(), ev, layer, eid, tier, why, bytes, ns);
}

/* An LE record whose value is a count, an index or a time: the line shows it in "bytes", the LS byte sum does not add it (F-TR-1). */
static inline void strata_ot_event_value(int ev, int layer, int eid, int tier, int why, long long value, long long ns) {
    strata_ot_le_s(strata_ot_global(), ev, layer, eid, tier, why, value, ns, 1);
}

static inline void strata_ot_mem(double vf_mib, double pin_mib, long long exp_card, long long exp_t1, long long exp_host,
                                 int kv_dev, int kv_host) {
    strata_ot_mem_s(strata_ot_global(), vf_mib, pin_mib, exp_card, exp_t1, exp_host, kv_dev, kv_host);
}

static inline void strata_ot_request_end(long long tokens, long long prompt) {
    STRATA_OT_ST(&strata_ot_global()->ext_end, 1);
    strata_ot_flush_s(strata_ot_global(), tokens, prompt, stderr);
}

/* one/wp10: the request end without a count from the caller (tokens = sum of emit, prompt = -1 = unknown). */
static inline void strata_ot_request_end_ring(void) {
    if (STRATA_OT_LD(&strata_ot_global()->ext_end)) return; /* the engine passes the counts: no second summary */
    strata_ot_flush_s(strata_ot_global(), -1, -1, stderr);
}

/* one/wp10: at process exit, flush the records that no request end took (nothing to flush = no line). */
static inline void strata_ot_flush_exit(void) {
    strata_ot_state* s = strata_ot_global();
    if (s->on && STRATA_OT_LD(&s->head) != STRATA_OT_LD(&s->tail)) strata_ot_flush_s(s, -1, -1, stderr);
}

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
/* TRACE-CORE (RULING-TRACE-ONE 8.1): the host-wait clock, ONE for every family. A family wraps each of its wait calls: strata_ot_wait([&] { return cudaStreamSynchronize(x); }).
 * Trace off = it calls f and returns its result (no clock read). Trace on = 2 clock reads around f, then strata_ot_link_add(ns, 0): the link counter and the running
 * wait total of the step record. The result of f goes back as it is (also a void result). The time holds the card work that the wait drains, not only the wait call. */
template <class F>
static inline auto strata_ot_wait(F&& f) -> decltype(f()) {
    if (!strata_ot_on()) return f();
    struct Clock {
        int64_t t0;
        Clock() : t0(strata_ot_now_ns()) {}
        ~Clock() { strata_ot_link_add((long long) (strata_ot_now_ns() - t0), 0); }
    } clock_;
    return f();
}
#endif

#endif /* STRATA_ONE_TRACE_HPP */
