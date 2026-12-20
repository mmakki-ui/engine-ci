/* core/one_huge.hpp - WP4 body of the huge-page rule and the pin ledger (consolidation, 29 Nov 2026). ASD-STE100.
 * Frozen interface: FABLE-CONSOLIDATION-BUILD-PLAN.md 2.1 (the declarations below are the frozen lines, unchanged).
 * Rule: FABLE-ARCH-EXPERT-PLACEMENT.md 3.6. Origin of the body: the parent code of the Inkling2 arena (hugetlbfs, then THP with the smaps count),
 * the DeepSeek thp_halloc and stage_alloc, and the Inkling2 pin ledger (the 8 GB ledger). That parent code is not in the tree now.
 * ds4_model.cu has no thp_halloc and no stage_alloc (thp_halloc: removed by ROWGUARD MN-2, 1e19229e; stage_alloc: 0 hits at c1ab9989). Callers now: ink_hybrid.cuh e2_alloc_arena (:1240),
 * ds4_model.cu stage_core call (:4247), ink_trace.h kPinCapBytes (:2815).
 * The body is plain C (compiles as C and as C++, no CUDA). It is called from the init path (one thread).
 * Off = the parent path: a mode of -1 (STRATA_ONE_HUGE unset) never changes a result (one_huge_parent_fault, one_huge_soft_ok). */
#ifndef STRATA_ONE_HUGE_HPP
#define STRATA_ONE_HUGE_HPP
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__has_include)
#if __has_include("one_state.hpp")
#include "one_state.hpp"
#define ONE_HUGE_HAS_STATE 1
#endif
#endif
#if defined(__has_include)
#if __has_include("one_params.hpp")
#include "one_params.hpp"   /* the PC profile table: the row STRATA_ONE_PIN_CAP_BYTES (one_params.hpp:285-288, owner.pin_cap_gb) */
#define ONE_HUGE_HAS_PARAMS 1
#endif
#endif
#if defined(__has_include)
#if __has_include("one_facts.hpp")
#include "one_facts.hpp"   /* U-B3a-2 (B0-09): strata_one_fact_num, for the PC row pc.mem.free_2m_blocks */
#define ONE_HUGE_HAS_FACTS 1
#endif
#endif
enum { ONE_HUGE_STRICT = 0, ONE_HUGE_SHRINK = 1, ONE_HUGE_ALLOW4K = 2 };   /* one_huge_req.mode */
enum { ONE_HUGE_FULL = 0, ONE_HUGE_SHRUNK = 1, ONE_HUGE_PIN4K = 2, ONE_HUGE_FAULT = 3 };   /* one_huge_res.kind: FULL, SHRINK, PIN4K, FAULT */
typedef struct { size_t bytes; int mode; const char* owner; } one_huge_req;
typedef struct { void* p; size_t got, blocks_need, blocks_got; int kind; char why[160]; } one_huge_res;
#ifdef __cplusplus
extern "C" {
#endif
int    one_huge_alloc(const one_huge_req* req, one_huge_res* res);
void   one_huge_free(one_huge_res* res);
double one_pin_ledger_gb(void);   /* one ledger for each pin of each lever; cap = owner.pin_cap_gb */
#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#define ONE_HUGE_FN inline
#else
#define ONE_HUGE_FN
#endif
#if defined(__linux__)
#include <sys/mman.h>
#ifndef MAP_HUGETLB
#define MAP_HUGETLB 0x40000
#endif
#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25   /* Linux 6.1 and later; an older kernel returns -1 and the collapse adds nothing */
#endif
#endif

#define ONE_HUGE_BLOCK ((size_t)2 << 20)          /* 2 MB */

typedef struct { char owner[32]; long long bytes; } one_huge_own;
typedef struct { void* base; size_t len; char owner[32]; } one_huge_blk;
/* U-B3a-2 (B0-09, design item 5): the data row pc.mem.free_2m_blocks of the PC file (STRATA_ONE_PC; the calib kit writes it). Returns the number of free
 * 2 MB blocks that the PC file gives, or -1 (no PC file, no row, or no facts reader in the tree). No constant: the row is data. It never changes a
 * result: one_huge_alloc names it in the reason text when the THP count is short, so that a shortage is read against the measured free blocks. */
ONE_HUGE_FN long long one_huge_free_blocks_row(void) {
#ifdef ONE_HUGE_HAS_FACTS
    const char* path = strata_one_env("STRATA_ONE_PC");
    strata_one_facts f;
    long long v;
    if (path == NULL || path[0] == '\0') return -1;
    memset(&f, 0, sizeof f);
    if (strata_one_load_kv(&f, path, "pc.") < 0) { strata_one_facts_free(&f); return -1; }
    v = strata_one_fact_num(&f, "pc.mem.free_2m_blocks", -1);
    strata_one_facts_free(&f);
    return v;
#else
    return -1;
#endif
}

/* levport: two test hooks (NULL = the real madvise and the real smaps count). A host test sets them to make a 2 MB shortage that one collapse cures. */
typedef int (*one_huge_madv_fn)(void* base, size_t len);
typedef long long (*one_huge_count_fn)(size_t lo, size_t hi);   /* AnonHugePages in kB of [lo, hi) */
typedef struct { one_huge_own own[8]; one_huge_blk blk[64]; long long cap; one_huge_madv_fn madv_hook; one_huge_count_fn count_hook; } one_huge_st;

/* The cap of the ONE pin ledger for both engines. The profile row STRATA_ONE_PIN_CAP_BYTES (bytes, from the data row owner.pin_cap_gb) gives it: the PC
 * of the owner says how much it lets the levers pin, and the code adds no upper limit (U-ADAPT-CORE: the 8 GB constant of the box is the VALUE of that row
 * in the PC file of the box, owner.pin_cap_gb 8). Row unset, table off, bad value (not a number, <= 0) or no one_params.hpp in the tree = 0: no pin is
 * booked (the ledger fails closed). Read once, at the first use of the ledger (the profile loads at the start). */
ONE_HUGE_FN long long one_huge_cap_default(void) {
#ifdef ONE_HUGE_HAS_PARAMS
    const char* v;
    char* end = NULL;
    long long n;
    static int said = 0;   /* ROWGUARD (rank 25): the ledger fails closed, and it says why (one line, once) */
    if (!strata_one_params_active()) return 0;
    v = strata_one_params_get("STRATA_ONE_PIN_CAP_BYTES");
    if (v == NULL || *v == '\0') {
        if (!said) { said = 1; fprintf(stderr, "[one-pin] WARNING pin ledger: the PC row owner.pin_cap_gb is missing: the pin cap is 0 and no pin is booked. Add the row to the PC file.\n"); }
        return 0;
    }
    n = strtoll(v, &end, 10);
    if (end == v || *end != '\0' || n <= 0) {
        if (!said) { said = 1; fprintf(stderr, "[one-pin] WARNING pin ledger: STRATA_ONE_PIN_CAP_BYTES=\"%s\" is not a number above 0: the pin cap is 0 and no pin is booked.\n", v); }
        return 0;
    }
    return n;
#else
    return 0;
#endif
}

ONE_HUGE_FN one_huge_st* one_huge_state(void) {
    static one_huge_st s;
    if (s.cap == 0) s.cap = one_huge_cap_default();
    return &s;
}
ONE_HUGE_FN void one_huge_reset(void) { one_huge_st* s = one_huge_state(); memset(s, 0, sizeof *s); }   /* test use */
/* owner.pin_cap_gb: a data row, no formula and no upper limit in the code (as ink_e2.h:125-131). A value <= 0 keeps the cap. */
ONE_HUGE_FN void one_huge_cap_set_gb(double gb) {
    one_huge_st* s = one_huge_state();
    if (!(gb > 0.0)) return;
    s->cap = (long long)(gb * 1e9);
}
ONE_HUGE_FN long long one_pin_total(void) {
    one_huge_st* s = one_huge_state();
    long long t = 0;
    int i;
    for (i = 0; i < 8; ++i) t += s->own[i].bytes;
    return t;
}
ONE_HUGE_FN double one_pin_ledger_gb(void) { return (double)one_pin_total() / 1e9; }
ONE_HUGE_FN long long one_pin_owner_bytes(const char* owner) {
    one_huge_st* s = one_huge_state();
    int i;
    for (i = 0; i < 8; ++i) if (s->own[i].owner[0] && strncmp(s->own[i].owner, owner, 31) == 0) return s->own[i].bytes;
    return 0;
}
/* All owners share the one cap. Returns 1 when the bytes fit (the ledger grows), else 0 (the ledger does not change). */
ONE_HUGE_FN int one_pin_reserve(const char* owner, long long bytes) {
    one_huge_st* s = one_huge_state();
    int i, slot = -1;
    if (bytes < 0 || owner == NULL || owner[0] == 0) return 0;
    if (one_pin_total() + bytes > s->cap) return 0;
    for (i = 0; i < 8; ++i) {
        if (s->own[i].owner[0] && strncmp(s->own[i].owner, owner, 31) == 0) { slot = i; break; }
        if (slot < 0 && s->own[i].owner[0] == 0) slot = i;
    }
    if (slot < 0) return 0;
    if (s->own[slot].owner[0] == 0) { strncpy(s->own[slot].owner, owner, 31); s->own[slot].owner[31] = 0; }
    s->own[slot].bytes += bytes;
    return 1;
}
ONE_HUGE_FN void one_pin_release(const char* owner, long long bytes) {
    one_huge_st* s = one_huge_state();
    int i;
    for (i = 0; i < 8; ++i) {
        if (s->own[i].owner[0] && strncmp(s->own[i].owner, owner, 31) == 0) {
            s->own[i].bytes -= bytes;
            if (s->own[i].bytes <= 0) { s->own[i].bytes = 0; s->own[i].owner[0] = 0; }
            return;
        }
    }
}

/* STRATA_ONE_HUGE: unset or empty = -1 (the parent path), strict / shrink / allow4k, other text = -2 (a fault of the caller). */
ONE_HUGE_FN int one_huge_mode_parse(const char* s) {
    if (s == NULL || s[0] == 0) return -1;
    if (strcmp(s, "strict") == 0) return ONE_HUGE_STRICT;
    if (strcmp(s, "shrink") == 0) return ONE_HUGE_SHRINK;
    if (strcmp(s, "allow4k") == 0) return ONE_HUGE_ALLOW4K;
    return -2;
}
ONE_HUGE_FN const char* one_huge_mode_name(int m) { return m == ONE_HUGE_STRICT ? "strict" : m == ONE_HUGE_SHRINK ? "shrink" : m == ONE_HUGE_ALLOW4K ? "allow4k" : "parent"; }
ONE_HUGE_FN const char* one_huge_kind_name(int k) { return k == ONE_HUGE_FULL ? "FULL" : k == ONE_HUGE_SHRUNK ? "SHRINK" : k == ONE_HUGE_PIN4K ? "PIN4K" : "FAULT"; }
/* DeepSeek fail-soft line (the old thp_halloc line, removed from ds4_model.cu): the parent path (mode -1) and allow4k go on with 4 KB pinned memory. */
ONE_HUGE_FN int one_huge_soft_ok(int mode) { return mode == -1 || mode == ONE_HUGE_ALLOW4K; }
/* The mode of a stage buffer (unit U-DS-LANE-CFG, row DS-007: the DeepSeek stage is the core buffer in every run). STRATA_ONE_HUGE unset (-1) = allow4k:
 * the rule that one_huge_soft_ok gives the parent path - 2 MB pages when the kernel has them, else 4 KB pinned pages. A mode that is set stands.
 * -2 (a wrong value) stays -2: the caller faults. The adopted sets already set allow4k (adopted-set.dsv41.v10.env:34). */
ONE_HUGE_FN int one_huge_stage_mode(int mode) { return mode == -1 ? ONE_HUGE_ALLOW4K : mode; }

/* THE STATE RULE (FAEP 3.6). need, got: 2 MB blocks. reg_ok: the registration with the driver worked. Returns the kind and the
 * blocks to use. Never a silent standby: each outcome is one of the four kinds, with a reason text. */
ONE_HUGE_FN int one_huge_decide(size_t need, size_t got, int mode, int reg_ok, size_t* use, const char** why) {
    size_t u = 0;
    const char* w = "";
    int k = ONE_HUGE_FAULT;
    if (need == 0) { w = "no block needed"; }
    else if (got >= need) {
        if (reg_ok) { k = ONE_HUGE_FULL; u = need; w = "all blocks obtained"; }
        else w = "all blocks obtained, the registration refused";
    } else if (mode == ONE_HUGE_ALLOW4K) {
        if (reg_ok) { k = ONE_HUGE_PIN4K; u = need; w = "short of 2 MB blocks, pinned 4 KB pages (the link is slower)"; }
        else w = "short of 2 MB blocks, the 4 KB pages were not registered";
    } else if (mode == ONE_HUGE_SHRINK) {
        if (got > 0 && reg_ok) { k = ONE_HUGE_SHRUNK; u = got; w = "short of 2 MB blocks, the size is cut to the blocks obtained"; }
        else w = got == 0 ? "short of 2 MB blocks, none obtained" : "short of 2 MB blocks, the registration refused";
    } else w = "short of 2 MB blocks, strict mode";
    if (use) *use = u;
    if (why) *why = w;
    return k;
}

/* The STATE record huge{need, got, kind, mode}: one line on stderr, and the state calls of WP2 when core/one_state.hpp is there. */
ONE_HUGE_FN void one_huge_record(const one_huge_res* r, const char* owner, int mode) {
    fprintf(stderr, "[one-huge] STATE huge{owner=%s,need=%zu,got=%zu,kind=%s,mode=%s,why=%s}\n", owner, r->blocks_need, r->blocks_got,
            one_huge_kind_name(r->kind), one_huge_mode_name(mode), r->why);
#ifdef ONE_HUGE_HAS_STATE
    {
        char g[64];
        snprintf(g, sizeof g, "huge.%s", owner);
        strata_one_state_group_via(g);   /* U-B3a-2 (B0-09): the group huge.<owner> says via=one */
        strata_one_state_num(g, "need", (long long)r->blocks_need);
        strata_one_state_num(g, "got", (long long)r->blocks_got);
        strata_one_state_str(g, "kind", one_huge_kind_name(r->kind));
        strata_one_state_str(g, "mode", one_huge_mode_name(mode));
    }
#endif
}

/* The test of a parent allocator that already counted its blocks (the Inkling2 arena, ink_hybrid.cuh:1089). Returns 1 when the
 * allocation must FAIL. mode -1: the parent verdict, byte for byte. A mode set: the rule and one record. SHRINK cannot be
 * realised by the Inkling2 arena (its size comes from the planner): the record names it and the arena is refused. */
ONE_HUGE_FN int one_huge_parent_fault(int mode, int parent_ok, size_t need, size_t got, int reg_ok, const char* owner, const char* via) {
    size_t use = 0;
    const char* why = "";
    int k;
    one_huge_res r;
    if (mode < 0) return !parent_ok;
    k = one_huge_decide(need, got, mode, reg_ok, &use, &why);
    memset(&r, 0, sizeof r);
    r.blocks_need = need; r.blocks_got = got; r.got = use * ONE_HUGE_BLOCK; r.kind = k;
    snprintf(r.why, sizeof r.why, "%s (%s)", why, via ? via : "");
    one_huge_record(&r, owner, mode);
    return k == ONE_HUGE_FAULT || k == ONE_HUGE_SHRUNK;
}


/* STRICT = no silent degrade (FAEP 3.6): the STATE record of the FAULT, then the exit path: strata_one_fatal_exit(2) of WP2 when
 * core/one_state.hpp is there, else flush and _Exit(2). Any other mode returns 0 at once (the caller keeps its parent path). */
#if defined(__linux__)
#include <unistd.h>
#endif
ONE_HUGE_FN int one_huge_strict_exit(int mode, const char* owner, const char* why) {
    one_huge_res r;
    if (mode != ONE_HUGE_STRICT) return 0;
    memset(&r, 0, sizeof r);
    r.kind = ONE_HUGE_FAULT;
    snprintf(r.why, sizeof r.why, "%s", why ? why : "");
    one_huge_record(&r, owner, mode);
#ifdef ONE_HUGE_HAS_STATE
    strata_one_fatal_exit(2);
#endif
    fflush(stdout);
    fflush(stderr);
#if defined(__linux__)
    _exit(2);
#else
    exit(2);
#endif
    return 2;
}

#if defined(__linux__)
/* AnonHugePages (kB) of the mappings that overlap [lo, hi): /proc/self/smaps (the same count as the old Inkling2 arena and the old thp_halloc). */
ONE_HUGE_FN long long one_huge_anon_huge_kb(size_t lo, size_t hi) {
    FILE* f = fopen("/proc/self/smaps", "r");
    char line[512];
    int on = 0;
    long long sum = 0;
    if (f == NULL) return 0;
    while (fgets(line, sizeof line, f) != NULL) {
        unsigned long long a = 0, b = 0;
        char dash = 0;
        if (sscanf(line, "%llx%c%llx", &a, &dash, &b) == 3 && dash == '-') { on = a < hi && b > lo; continue; }
        if (on && strncmp(line, "AnonHugePages:", 14) == 0) sum += strtoll(line + 14, NULL, 10);
    }
    fclose(f);
    return sum;
}
#endif

/* levport (E2ARENA v2, step 2, the same rule in the core for both engines): the THP count is short. ONE unprivileged madvise(MADV_COLLAPSE)
 * on the range, then a new count. The count can only grow. *rc = the madvise return (1 = not tried). Returns the new block count.
 * Used by one_huge_alloc in each set mode (strict, shrink, allow4k): a collapse never lowers got, so a mode that passed before still passes.
 * The parent path (STRATA_ONE_HUGE unset) does not call one_huge_alloc: it is unchanged. */
#if defined(__linux__)
ONE_HUGE_FN size_t one_huge_collapse(unsigned char* base, size_t rb, size_t got, int* rc) {
    one_huge_st* s = one_huge_state();
    long long kb;
    size_t g2;
#if defined(_DEFAULT_SOURCE) || defined(_GNU_SOURCE)
    *rc = s->madv_hook != NULL ? s->madv_hook(base, rb) : madvise(base, rb, MADV_COLLAPSE);
#else
    *rc = s->madv_hook != NULL ? s->madv_hook(base, rb) : -1;   /* madvise is not declared in a strict C build: no collapse (the count stays) */
#endif
    kb = s->count_hook != NULL ? s->count_hook((size_t)base, (size_t)base + rb) : one_huge_anon_huge_kb((size_t)base, (size_t)base + rb);
    g2 = kb > 0 ? (size_t)kb / 2048u : 0u;
    return g2 > got ? g2 : got;
}
#endif

ONE_HUGE_FN int one_huge_fail(one_huge_res* res, const char* owner, int mode, const char* why) {
    res->p = NULL; res->got = 0; res->kind = ONE_HUGE_FAULT;
    snprintf(res->why, sizeof res->why, "%s", why);
    one_huge_record(res, owner, mode);
    return 2;
}

/* Reserve the actual PC and collapse suffixes before copying the reason. At the
 * numeric limits these take 43 and 59 bytes, leaving 57 of the 159 for prose. */
ONE_HUGE_FN void one_huge_format_reason(char* out, size_t cap, const char* why, long long fr, int crc, size_t col) {
    char pc[48] = "", collapse[64] = "";
    size_t suffix;
    if (fr >= 0) snprintf(pc, sizeof pc, "; PC row free_2m_blocks=%lld", fr);
    if (crc != 1) snprintf(collapse, sizeof collapse, "; MADV_COLLAPSE rc=%d +%zu blocks", crc, col);
    suffix = strlen(pc) + strlen(collapse);
    snprintf(out, cap, "%.*s%s%s", cap > suffix ? (int)(cap - suffix - 1) : 0, why, pc, collapse);
}

ONE_HUGE_FN int one_huge_alloc(const one_huge_req* q, one_huge_res* res) {
    const size_t H = ONE_HUGE_BLOCK;
    const char* owner = (q && q->owner && q->owner[0]) ? q->owner : "unnamed";
    size_t nb, rb;
    memset(res, 0, sizeof *res);
    if (q == NULL || q->bytes == 0) return one_huge_fail(res, owner, q ? q->mode : 0, "the request has no bytes");
    nb = (q->bytes + H - 1) / H;
    rb = nb * H;
    res->blocks_need = nb;
#if defined(__linux__)
    {
        unsigned char* base = NULL;
        void* p;
        size_t got = 0, use = 0, trim_head, trim_tail;
        int crc = 1;       /* levport: the MADV_COLLAPSE return (1 = not tried) */
        size_t col = 0;    /* levport: 2 MB blocks that the collapse added */
        const char* why = "";
        char reason[sizeof res->why];
        int kind, i;
        one_huge_st* s = one_huge_state();
        if (!one_pin_reserve(owner, (long long)rb)) {
            char m[160];
            snprintf(m, sizeof m, "%.2f GB would pass the pinned cap of %.2f GB for all levers (ledger %.2f GB)", (double)rb / 1e9,
                     (double)s->cap / 1e9, one_pin_ledger_gb());
            return one_huge_fail(res, owner, q->mode, m);
        }
        p = mmap(NULL, rb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | (21 << MAP_HUGE_SHIFT), -1, 0);
        if (p != MAP_FAILED) {
            base = (unsigned char*)p;   /* an explicit hugetlbfs pool had room for all blocks */
            got = nb;
        } else {
            p = mmap(NULL, rb + H, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) {
                one_pin_release(owner, (long long)rb);
                return one_huge_fail(res, owner, q->mode, "mmap of the range failed");
            }
            base = (unsigned char*)(((size_t)p + H - 1) & ~(H - 1));
            trim_head = (size_t)(base - (unsigned char*)p);
            trim_tail = H - trim_head;
            if (trim_head > 0) munmap(p, trim_head);
            if (trim_tail > 0) munmap(base + rb, trim_tail);
#ifdef MADV_HUGEPAGE
            madvise(base, rb, MADV_HUGEPAGE);
#endif
            { size_t o; for (o = 0; o < rb; o += 4096) base[o] = 0; }
            { long long kb = s->count_hook != NULL ? s->count_hook((size_t)base, (size_t)base + rb) : one_huge_anon_huge_kb((size_t)base, (size_t)base + rb); got = kb > 0 ? (size_t)kb / 2048u : 0u; }
            if (got < nb) { const size_t g1 = got; got = one_huge_collapse(base, rb, got, &crc); col = got - g1; }   /* levport: one collapse on a real shortage */
        }
        res->blocks_got = got;
        kind = one_huge_decide(nb, got, q->mode, 1, &use, &why);
        one_huge_format_reason(reason, sizeof reason, why, got < nb ? one_huge_free_blocks_row() : -1, crc, col);
        if (kind == ONE_HUGE_FAULT) {
            munmap(base, rb);
            one_pin_release(owner, (long long)rb);
            return one_huge_fail(res, owner, q->mode, reason);
        }
        if (kind == ONE_HUGE_SHRUNK) {   /* the tail goes back, the ledger keeps the blocks that stay */
            munmap(base + use * H, rb - use * H);
            one_pin_release(owner, (long long)(rb - use * H));
            rb = use * H;
        }
        for (i = 0; i < 64; ++i) if (s->blk[i].base == NULL) break;
        if (i == 64) {
            munmap(base, rb);
            one_pin_release(owner, (long long)rb);
            return one_huge_fail(res, owner, q->mode, "the block table is full");
        }
        s->blk[i].base = base; s->blk[i].len = rb;
        strncpy(s->blk[i].owner, owner, 31); s->blk[i].owner[31] = 0;
        res->p = base; res->got = rb; res->kind = kind;
        snprintf(res->why, sizeof res->why, "%s", reason);
        one_huge_record(res, owner, q->mode);
        return 0;
    }
#else
    return one_huge_fail(res, owner, q->mode, "the huge-page allocator is written for Linux only");
#endif
}

ONE_HUGE_FN void one_huge_free(one_huge_res* res) {
#if defined(__linux__)
    one_huge_st* s = one_huge_state();
    int i;
    if (res == NULL || res->p == NULL) return;
    for (i = 0; i < 64; ++i) {
        if (s->blk[i].base == res->p) {
            munmap(s->blk[i].base, s->blk[i].len);
            one_pin_release(s->blk[i].owner, (long long)s->blk[i].len);
            memset(&s->blk[i], 0, sizeof s->blk[i]);
            break;
        }
    }
#endif
    if (res) memset(res, 0, sizeof *res);
}
#endif
