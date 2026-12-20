/* core/one_kv.hpp - one/kv: the KV cache rules of the ONE ENGINE core (consolidation package WP7, 29 Nov 2026).
 * The SAME bytes are in the Inkling2 tree and in the DeepSeek tree. Host code only. It compiles as C and as C++ (no C++ type).
 * It holds no engine type, no model constant and no PC constant: the threshold is DATA (the fact pair.kv_fmt_min_ctx) and the
 * compiled default is an argument. This file reads no environment variable: the adapter of an engine gives the switch text.
 * Switches (axis 1, plan 2.4): STRATA_ONE_KV_FIRST=0/1/2 (the KV stays on the card; 1 = a step of 17..127 tokens counts as decode, old name INK_KVT;
 *   2 = also the KV plan for all steps, the elastic init and the slab demotion, old name INK_KVOC: one/kvoc, WP7c) and
 *   STRATA_ONE_KV_FMT=0..3 (the KV format: 0 FP16, 1 K8V8 core global, 2 K8V8 all global, 3 K8V4 core global; old name INK_KVC1).
 * Value rule: unset or empty = -1 (the engine runs its parent switches). A value out of range, or not a decimal number:
 *   one fault line through strata_one_fault, then exit 2 (the one fault rule). The same rule is in core/one_prefix.hpp.
 * Rules (pure functions): trigger(fmt, pos_max, min_ctx) = 1 when fmt > 0 and the real length pos_max + 1 is min_ctx or more.
 * STATE (core/one_state.hpp): group "kv", fields fmt, first, min_ctx, kv_dev, kv_host. kv_dev and kv_host are the context
 *   positions of the KV on the card and in host memory (the fields of the [ink-kvc1] RUN record).
 */
#ifndef STRATA_ONE_KV_HPP
#define STRATA_ONE_KV_HPP

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#include "one_core.hpp"
#include "one_facts.hpp"
#include "one_state.hpp"
#include "one_place.hpp"   /* U-ADAPT-CORE: one_row (the kept data row pair.kv.pool_floor_mib) */

#define STRATA_KV_CTX_MAX 1048576LL   /* the upper limit of a context threshold (the range of the parent INK_KVC1_MIN_CTX) */

static inline void strata_kv_die(FILE* log, const char* sw, const char* why) {
    strata_one_fault(log != NULL ? log : stderr, sw, why);
    strata_one_fatal_exit(2);
    exit(2);
}

/* -1: unset or empty. A decimal number in lo..hi: the number. Else: strata_kv_die (exit 2). extra: text for the message after the range (SW1: "" or " or the word auto"). */
static inline int strata_kv_value_x(const char* s, const char* name, int lo, int hi, const char* extra, FILE* log) {
    long long v = 0;
    const char* p;
    char why[160];
    if (s == NULL || *s == '\0') return -1;
    for (p = s; *p >= '0' && *p <= '9' && p - s < 9; ++p) v = v * 10 + (*p - '0');
    if (*p != '\0' || v < lo || v > hi) {
        snprintf(why, sizeof why, "the value \"%.64s\" is not a number from %d to %d%s: stop (exit 2)", s, lo, hi, extra);
        strata_kv_die(log, name, why);
    }
    return (int) v;
}
static inline int strata_kv_value(const char* s, const char* name, int lo, int hi, FILE* log) { return strata_kv_value_x(s, name, lo, hi, "", log); }

static inline int strata_kv_first(const char* s, FILE* log) { return strata_kv_value(s, "STRATA_ONE_KV_FIRST", 0, 2, log); }   /* one/kvoc (WP7c): 0 off, 1 KVT, 2 KVOC */
/* U10c (UB-T7): the word "auto" is a value of STRATA_ONE_KV_FMT (STRATA_KV_FMT_AUTO = -2): the engine takes the KV type from one_kv_decide. */
#define STRATA_KV_FMT_AUTO (-2)
static inline int strata_kv_fmt(const char* s, FILE* log) {
    if (s != NULL && s[0] == 'a' && s[1] == 'u' && s[2] == 't' && s[3] == 'o' && s[4] == '\0') return STRATA_KV_FMT_AUTO;
    return strata_kv_value_x(s, "STRATA_ONE_KV_FMT", 0, 3, " or the word auto", log);   /* SW1 (U10c MINOR 3): the message names auto */
}
/* 1 when a core KV switch value is set (0..3 or auto); -1 is unset. */
static inline int strata_kv_is_set(int v) { return v != -1; }

/* The context threshold: the fact pair.kv_fmt_min_ctx, else dflt. A fact out of 0..STRATA_KV_CTX_MAX: exit 2. */
static inline long long strata_kv_min_ctx(const strata_one_facts* f, long long dflt, FILE* log) {
    const long long v = f != NULL ? strata_one_fact_num(f, "pair.kv_fmt_min_ctx", dflt) : dflt;   /* f NULL: no facts, the default (strata_one_get reads f->n) */
    if (v < 0 || v > STRATA_KV_CTX_MAX) strata_kv_die(log, "pair.kv_fmt_min_ctx", "the fact is not a number from 0 to 1048576: stop (exit 2)");
    return v;
}

/* 1: the format is on (fmt > 0) and the real length pos_max + 1 is min_ctx or more (the rule of ink_e2.h:8, 16385 = 8K stays FP16). */
static inline int strata_kv_trigger(int fmt, long long pos_max, long long min_ctx) {
    return fmt > 0 && pos_max + 1 >= min_ctx;
}

static inline void strata_kv_state(int fmt, int first, long long min_ctx, long long kv_dev, long long kv_host) {
    strata_one_state_group_via("kv");   /* U-B3a-2 (B0-09): this group is written by the one core */
    strata_one_state_num("kv", "fmt", fmt);
    strata_one_state_num("kv", "first", first);
    strata_one_state_num("kv", "min_ctx", min_ctx);
    strata_one_state_num("kv", "kv_dev", kv_dev);
    strata_one_state_num("kv", "kv_host", kv_host);
}

/* The effective value at a call site of an engine: the core switch when it is set (>= 0), else the parent value of the engine. */
/* U10c: auto and the parent value (INK_KVC1) are exclusive: auto = no quantised KV format (0); the parent value does not leak. */
static inline int strata_kv_pick(int core, int parent) { return core >= 0 ? core : (core == STRATA_KV_FMT_AUTO ? 0 : parent); }

typedef struct strata_kv_cfg { int first; int fmt; long long min_ctx; } strata_kv_cfg;

/* The one start call of an engine (WP7 rev 3, E4). The adapter gives the switch texts, the facts (NULL: none), the compiled default
 * threshold and fmt_max = the highest KV format that the engine has a kernel for (data of the engine: Inkling2 3, DeepSeek 0).
 * Both switches unset: returns 0, writes first = -1, fmt = -1, min_ctx = dflt, prints nothing (the parent path, byte-equal).
 * A switch set: a bad value, or fmt above fmt_max, or a bad threshold: one [one-fault] line, exit 2. Else: STATE kv via=one, engine,
 * fmt, first, min_ctx (a switch that is unset has no field); returns 1. */
static inline int strata_kv_start(const char* engine, const char* first_txt, const char* fmt_txt, const strata_one_facts* f,
                                  long long dflt, int fmt_max, int first_max, strata_kv_cfg* out, FILE* log) {   /* first_max: the highest first value of the engine (one/kvoc) */
    strata_kv_cfg c;
    char why[160];
    c.first = strata_kv_first(first_txt, log);
    c.fmt = strata_kv_fmt(fmt_txt, log);
    c.min_ctx = dflt;
    if (c.first > first_max) {
        snprintf(why, sizeof why, "the engine %.32s has no KV first value %d (highest %d): stop (exit 2)", engine != NULL ? engine : "?", c.first, first_max);
        strata_kv_die(log, "STRATA_ONE_KV_FIRST", why);
    }
    if (c.fmt > fmt_max) {
        snprintf(why, sizeof why, "the engine %.32s has no KV format %d (highest %d): stop (exit 2)", engine != NULL ? engine : "?", c.fmt, fmt_max);
        strata_kv_die(log, "STRATA_ONE_KV_FMT", why);
    }
    if (out != NULL) *out = c;
    if (!strata_kv_is_set(c.first) && !strata_kv_is_set(c.fmt)) return 0;   /* U10c: auto (-2) counts as set */
    c.min_ctx = strata_kv_min_ctx(f, dflt, log);
    if (out != NULL) *out = c;
    strata_one_state_group_via("kv");
    strata_one_state_str("kv", "engine", engine != NULL ? engine : "?");
    if (c.fmt == STRATA_KV_FMT_AUTO) strata_one_state_str("kv", "fmt", "auto");
    else if (c.fmt >= 0) strata_one_state_num("kv", "fmt", c.fmt);
    if (c.first >= 0) strata_one_state_num("kv", "first", c.first);
    strata_one_state_num("kv", "min_ctx", c.min_ctx);
    return 1;
}

/* The placement of the KV: positions on the card and in host memory. The engine calls it where it places its KV. */
static inline void strata_kv_place(long long kv_dev, long long kv_host) {
    strata_one_state_num("kv", "kv_dev", kv_dev);
    strata_one_state_num("kv", "kv_host", kv_host);
}

/* one/b1a (UB-T1, FABLE-PLAN-2040 19.12 B1a): the KV side of the elastic pool (body: core/one_vmm_pool.hpp, switch rows: core/one_place.hpp one_pool_start).
 * The KV of one slot stays on the card and grows in virtual memory. When the card has no more free memory, whole chunks of the cold tail of the pool
 * go to the KV. These are pure rules (upstream 52954a6a0 elastic_free_room, elastic_fits_max_ctx, kv_vmm_missing_chunks / elastic_make_room; 0fb8ce7ae).
 * floor_b = the free memory that the card keeps (upstream 256 MiB, STRATA_KV_POOL_FLOOR_DFLT: the adapter may give another value as DATA). */
/* U-ADAPT-CORE: the floor is the row pair.kv.pool_floor_mib (the box carries 256: upstream). No row reads 0 = no floor. The macro name stays: the Inkling2 files use it in an expression. */
static inline unsigned long long strata_kv_pool_floor_dflt(void) { return (unsigned long long) one_row("pair.kv.pool_floor_mib") << 20; }
#define STRATA_KV_POOL_FLOOR_DFLT strata_kv_pool_floor_dflt()

/* The free memory that the KV may use: what is above the floor. */
static inline unsigned long long strata_kv_pool_free_room(unsigned long long avail, unsigned long long floor_b) {
    return avail > floor_b ? avail - floor_b : 0ULL;
}
/* 1 when a KV of ctx positions fits on the card with the pool tail given up: (free room + reclaimable) / per_pos >= ctx (per_pos 0 counts as 1). */
static inline int strata_kv_pool_fits(unsigned long long avail, unsigned long long floor_b, unsigned long long reclaimable, unsigned long long per_pos, long long ctx) {
    const unsigned long long have = strata_kv_pool_free_room(avail, floor_b) + reclaimable;
    if (ctx < 0) return 1;
    return have / (per_pos > 0ULL ? per_pos : 1ULL) >= (unsigned long long) ctx;
}
/* The chunks that the pool must still give to the KV: missing - donated - the chunks that the free room covers (>= 0). granularity 0: 0. */
static inline long long strata_kv_pool_need_chunks(long long missing, long long donated, unsigned long long avail, unsigned long long floor_b, unsigned long long gran) {
    long long need;
    if (gran == 0ULL) return 0;
    need = missing - donated;
    if (need <= 0) return 0;
    need -= (long long) (strata_kv_pool_free_room(avail, floor_b) / gran);
    return need > 0 ? need : 0;
}
/* 0fb8ce7ae: the first eviction arms the engine of the adapter, whose buffers take the free memory that the KV had counted on. The pool then gives
 * min(arm_bytes, free) more, in chunks (rounded up). Calls after the first one: the adapter gives 0. */
static inline long long strata_kv_pool_arm_loss_chunks(unsigned long long arm_bytes, unsigned long long vfree, unsigned long long gran) {
    const unsigned long long b = arm_bytes < vfree ? arm_bytes : vfree;
    return gran == 0ULL ? 0 : (long long) ((b + gran - 1ULL) / gran);
}
/* STATE kv: the chunks that went to the KV and the experts that stay on the card and on the host. */
static inline void strata_kv_pool_note(long long chunks_to_kv, long long experts_card, long long experts_host) {
    strata_one_state_num("kv", "pool_chunks", chunks_to_kv);
    strata_one_state_num("kv", "pool_card", experts_card);
    strata_one_state_num("kv", "pool_host", experts_host);
}


/* ---------------------------------------------------------------------------------------------------------------------------------
 * U10c (FABLE-PLAN-2040 19.12 U10c; UB-T7 = upstream ff17a139f, 4ce01c3f0): THE ONE KV DECISION, one_kv_decide.
 * Three parts. All are host code, pure functions, with no model name and no PC constant (the engine gives every number as data).
 *  1. strata_kv_auto_rule: the type rule of "--kv auto" (a C port of ink_kv_auto_rule of 4ce01c3f0: FP8 where the backend has it, else FP16).
 *  2. strata_kv_plan: the KV bytes of a position, from a LAYER TABLE of the model (the layers with a KV, from data: a hybrid model has a KV in some layers only).
 *  3. one_kv_decide: STRATA_ONE_KV_FMT -> the fmt and the type. Unset: the parent value, nothing printed. 0..3: that value (the engine
 *     keeps its own type rule). auto: the type of rule 1. A bad value is exit 2 (strata_kv_value).
 * ------------------------------------------------------------------------------------------------------------------------------- */

typedef struct strata_kv_auto_in {
    int has_fp8;                  /* the engine can store the KV as FP8 on this machine (data of the adapter) */
    int parallel;                 /* the slots */
    long long vram_bytes;         /* the card memory; 0 = unknown or shared: the card clause does not apply */
    int fp8_by_default;           /* FP8 is the default of this backend (upstream: CUDA) */
    int fp8_from_slots;           /* when FP8 is not the default: FP8 from this slot count on; 0 = never */
    long long fp8_slots_card_cap; /* ... only on a card of at most this much memory; 0 = any card */
    const char* fp16_why;         /* the sentence when FP16 is the default of the backend (NULL: the standard text) */
    const char* no_fp8_why;       /* the sentence when the engine cannot store FP8 (NULL: the standard text) */
} strata_kv_auto_in;

typedef struct strata_kv_auto_out { int fp8; char why[96]; } strata_kv_auto_out;

static inline strata_kv_auto_out strata_kv_auto_rule(const strata_kv_auto_in* in) {
    strata_kv_auto_out o;
    o.fp8 = 0;
    o.why[0] = '\0';
    if (in == NULL || !in->has_fp8) {
        snprintf(o.why, sizeof o.why, "%.80s", (in != NULL && in->no_fp8_why != NULL) ? in->no_fp8_why : "FP8 K/V is not available on this engine");
        return o;
    }
    if (in->fp8_by_default) {
        o.fp8 = 1;
        snprintf(o.why, sizeof o.why, "default");
        return o;
    }
    if (in->fp8_from_slots > 0 && in->parallel >= in->fp8_from_slots &&
        (in->fp8_slots_card_cap == 0 || in->vram_bytes == 0 || in->vram_bytes <= in->fp8_slots_card_cap)) {
        o.fp8 = 1;
        snprintf(o.why, sizeof o.why, "--parallel %d >= %d", in->parallel, in->fp8_from_slots);
        return o;
    }
    snprintf(o.why, sizeof o.why, "%.80s", in->fp16_why != NULL ? in->fp16_why : "FP16 is the default of this backend");
    return o;
}

/* One layer of the table of the model. bytes_fp16 = the K and V bytes of ONE position in FP16 (0 = the layer has no KV).
 * cls = which formats shrink it: 0 never (a ring or a state), 1 core global, 2 other global (the classes of STRATA_ONE_KV_FMT 1..3). */
typedef struct strata_kv_layer { long long bytes_fp16; int cls; } strata_kv_layer;

typedef struct strata_kv_plan_out {
    int n_kv_layers;              /* the layers with bytes_fp16 > 0 */
    long long bytes_pos;          /* the KV bytes of one position with the type chosen */
    long long bytes_pos_fp16;     /* the same with FP16 */
    long long max_pos;            /* the positions that fit room_bytes (0 when room_bytes <= 0 or bytes_pos = 0) */
} strata_kv_plan_out;

/* Bytes of one layer: fp8 = every layer with a KV at 8 bit (upstream FP8; the scale bytes are NOT counted: unverified, bound);
 * else fmt 1 and 3 shrink class 1, fmt 2 shrinks class 1 and 2; fmt 1 and 2 = K8V8 = half, fmt 3 = K8V4 = 12/32 of FP16. */
static inline long long strata_kv_layer_bytes(const strata_kv_layer* l, int fmt, int fp8) {
    int q = 0;
    if (l->bytes_fp16 <= 0) return 0;
    if (fp8) return (l->bytes_fp16 + 1) / 2;
    if (fmt == 1 || fmt == 3) q = (l->cls == 1);
    else if (fmt == 2) q = (l->cls == 1 || l->cls == 2);
    if (!q) return l->bytes_fp16;
    return fmt == 3 ? (l->bytes_fp16 * 12 + 31) / 32 : (l->bytes_fp16 + 1) / 2;
}

static inline void strata_kv_plan(const strata_kv_layer* L, int n, int fmt, int fp8, long long room_bytes, strata_kv_plan_out* out) {
    int i;
    strata_kv_plan_out p;
    p.n_kv_layers = 0; p.bytes_pos = 0; p.bytes_pos_fp16 = 0; p.max_pos = 0;
    for (i = 0; L != NULL && i < n; ++i) {
        if (L[i].bytes_fp16 <= 0) continue;
        ++p.n_kv_layers;
        p.bytes_pos_fp16 += L[i].bytes_fp16;
        p.bytes_pos += strata_kv_layer_bytes(&L[i], fmt, fp8);
    }
    if (room_bytes > 0 && p.bytes_pos > 0) p.max_pos = room_bytes / p.bytes_pos;
    if (out != NULL) *out = p;
}

typedef struct strata_kv_move_plan {
    int d0;
    int d1;
    int keep_rows;
    int h2d_start;
    int h2d_rows;
    int d2h_start;
    int d2h_rows;
    long long host_off;
} strata_kv_move_plan;

static inline strata_kv_move_plan strata_kv_plan_move(int d0, int d1, int base, int max_ctx, int hiwater, int has_host) {
    strata_kv_move_plan p;
    const int hw = hiwater < max_ctx ? hiwater : max_ctx;
    int dc = d1 < base ? base : (d1 > max_ctx ? max_ctx : d1);
    p.d0 = d0;
    p.d1 = dc;
    p.keep_rows = d0 < dc ? d0 : dc;
    p.h2d_start = 0;
    p.h2d_rows = 0;
    p.d2h_start = 0;
    p.d2h_rows = 0;
    p.host_off = (long long) (dc - base);
    if (has_host) {
        if (dc > d0) {
            const int hi = dc < hw ? dc : hw;
            p.h2d_start = d0;
            p.h2d_rows = hi > d0 ? hi - d0 : 0;
        } else if (dc < d0) {
            const int hi = d0 < hw ? d0 : hw;
            p.d2h_start = dc;
            p.d2h_rows = hi > dc ? hi - dc : 0;
        }
    }
    return p;
}

static inline int strata_kv_kvt_clamp(int batch_m, int read_m, int max_m, int pos_max, int kv_dev_ctx) {
    return (batch_m > read_m && batch_m < max_m && pos_max >= kv_dev_ctx) ? 1 : 0;
}

typedef struct one_kv_in {
    const char* engine;                 /* the name for the STATE line */
    const char* backend;                /* the word in the start-up line, e.g. "cuda" */
    int core_fmt;                       /* strata_kv_fmt(...): -1 unset, 0..3, STRATA_KV_FMT_AUTO */
    int parent_fmt;                     /* the parent value (the engine value, or 0) */
    strata_kv_auto_in auto_in;          /* the facts of the engine for the auto rule */
    const strata_kv_layer* layers;      /* the layer table of the model (data); NULL: no plan */
    int n_layers;
    long long room_bytes;               /* the card room for the KV (0 = unknown) */
    int type_now;                       /* -1: the plan uses the decision; 0 or 1: the plan uses the type the engine really runs (FP16 or FP8) */
    int quiet;                          /* 1: no start-up line (a second call of the same run, with the layer table) */
} one_kv_in;

typedef struct one_kv_out {
    int fmt;                            /* the effective fmt: the core value, else the parent value */
    int fp8;                            /* -1: not decided (the engine keeps its own type rule); 0 FP16; 1 FP8: only with auto */
    int source;                         /* 0 parent (switch unset), 1 core value 0..3, 2 auto */
    char why[96];
    strata_kv_plan_out plan;
} one_kv_out;

/* The one KV decision. Unset: source 0, fmt = parent, fp8 = -1, no output (the parent path, byte-equal). A value 0..3: source 1.
 * auto: source 2, fp8 from the rule, ONE start-up line "[kv] <backend>: K/V cache fp8|fp16 (auto: <why>)" and STATE kv fp8, kv_layers, bytes_pos. */
static inline void one_kv_decide(const one_kv_in* in, one_kv_out* out, FILE* log) {
    one_kv_out o;
    int fp8_for_plan;
    if (in == NULL) {   /* SW1 (U10c MINOR 3): no input = the parent decision: source 0, fmt 0, no plan, no output */
        o.fmt = 0; o.fp8 = -1; o.source = 0; o.why[0] = '\0';
        strata_kv_plan(NULL, 0, 0, 0, 0, &o.plan);
        if (out != NULL) *out = o;
        return;
    }
    o.fmt = in->parent_fmt; o.fp8 = -1; o.source = 0; o.why[0] = '\0';
    if (in->core_fmt >= 0) { o.fmt = in->core_fmt; o.source = 1; }
    else if (in->core_fmt == STRATA_KV_FMT_AUTO) {
        const strata_kv_auto_out a = strata_kv_auto_rule(&in->auto_in);
        o.source = 2; o.fp8 = a.fp8; o.fmt = 0;   /* the parent value does not leak into the plan or the trigger */
        snprintf(o.why, sizeof o.why, "%s", a.why);
    }
    fp8_for_plan = in->type_now >= 0 ? in->type_now == 1 : o.fp8 == 1;
    strata_kv_plan(in->layers, in->n_layers, o.fmt, fp8_for_plan, in->room_bytes, &o.plan);
    if (o.source != 0 && in->layers != NULL) {   /* the plan fields only with a layer table (a table of 0 layers is a table) */
        strata_one_state_num("kv", "kv_layers", o.plan.n_kv_layers);
        strata_one_state_num("kv", "bytes_pos", o.plan.bytes_pos);
    }
    if (o.source == 2 && !in->quiet) {
        strata_one_state_num("kv", "fp8", o.fp8);
        fprintf(log != NULL ? log : stderr, "[kv] %s: K/V cache %s (auto: %s)\n", in->backend != NULL ? in->backend : "?", o.fp8 ? "fp8" : "fp16", o.why);
    }
    if (out != NULL) *out = o;
}
#endif /* STRATA_ONE_KV_HPP */
