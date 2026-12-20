/* core/one_state.hpp - one/wp2: the run state, the strict rule, the fatal exit and the one fault rule (WP2, 29 Nov 2026). ASD-STE100.
 * Frozen names and signatures of plan 2.1 (the interface stub of WP0). The body is header-only: each function is "static inline" in C
 * and "inline" in C++ (one shared state in all files), the form of core/one_core.hpp. The "extern C" block of the stub is not used,
 * because a "static" state in each file would split the state.
 *
 * What it does:
 *   strata_one_state_str / _num   a lever (or an adapter) reports a state: group, key, value. The same group and key: the new value.
 *   strata_one_state_want         the resolved set says what a state must be. allowed_csv = the legal values, "2,3" or "1".
 *   strata_one_state_want_exact   the resolved set requires one complete value, including any commas.
 *   strata_one_state_unwant       a want ends by design (a free of the arena): the state may then hold another value (kind 0).
 *   strata_one_state_emit         one "[one-core] STATE {...}" line. No state and no want: no line (off = the parent path).
 *   strata_one_strict             STRATA_ONE_STRICT unset or 0: returns 0, no line. 1: each want that the state does not meet gives
 *                                 one "[one-fault]" line, and the return is 2. Another value: one "[one-fault]" line, return 2.
 *                                 (LEVPORT, 29 Nov) 1 also: each set row (a variable INK_*, DS4_* or STRATA_ONE_* with a value) that no
 *                                 reader asked for gives one "[one-fault]" line, and the return is 2. See "the reader rule" below.
 *   strata_one_read_note / _env_read / _read_scan_from   (LEVPORT) the registry of read keys: a reader that asks for a key notes it.
 *   strata_one_fault              the one fault rule: one "[one-fault] <sw>: <why>: stop (exit 2)" line, returns 2.
 *   strata_one_fatal_exit         flush stdout and stderr, one "[one-core]" EXIT record, _Exit(code). STRATA_ONE_FAST_EXIT=0: exit(code).
 *   strata_one_route_note / _nodata / _host  (WP5d, E4) the route group: a route call reports how many experts went by the link and by the CPU.
 *                                 No call: no group, and the STATE line is the old line byte for byte. With a call, the group "route" holds via=one,
 *                                 mode, calls, link, stage, cpu, host, nodata, and the line has a second, numeric object "route" (the scorer form).
 * The reader rule (strict only; STRATA_ONE_STRICT unset or 0: not run, no line = the parent path). A set row is READ when (1) its key is in the
 * registry (a reader called strata_one_read_note or strata_one_env_read; the alias reader notes both names of each row of its binary), or
 * (2) its name stands as a whole token in the reader scan source (default: this binary, /proc/self/exe on Linux; the test or the box check
 * can set another file with strata_one_read_scan_from). The engine reads most switches with its own getenv, so the registry alone cannot see
 * them; the scan sees each name that the compiled code can ask for. A name that only a message text holds counts as read (a known limit).
 * A row that is neither gives "[one-fault] <name>: the set row has no reader ...: stop (exit 2)". With no scan source, a row that is not in
 * the registry also gives one fault (strict cannot prove it). The fault form is the one of the want rows: strict returns 2, and the engine
 * calls strata_one_fatal_exit(2).
 * A want with no state is "unreported" and does not meet the want. A full table drops the report, and strict then returns 2.
 * Compiles as C and as C++. It needs core/one_core.hpp (strata_one_env, strata_one_json). */
#ifndef STRATA_ONE_STATE_HPP
#define STRATA_ONE_STATE_HPP

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "one_core.hpp"

#ifdef __cplusplus
#define STRATA_ONE_FN inline
#else
#define STRATA_ONE_FN static inline
#endif

#define STRATA_ONE_ST_MAX 256
#define STRATA_ONE_WANT_MAX 64
#define STRATA_ONE_ST_G 32
#define STRATA_ONE_ST_K 48
#define STRATA_ONE_ST_V 160
#define STRATA_ONE_ST_A 96

typedef struct strata_one_st_ent { char g[STRATA_ONE_ST_G]; char k[STRATA_ONE_ST_K]; char v[STRATA_ONE_ST_V]; } strata_one_st_ent;
typedef struct strata_one_st_want { char g[STRATA_ONE_ST_G]; char k[STRATA_ONE_ST_K]; char a[STRATA_ONE_ST_A]; int exact; } strata_one_st_want;
typedef struct strata_one_st_t {
    strata_one_st_ent e[STRATA_ONE_ST_MAX]; int n;
    strata_one_st_want w[STRATA_ONE_WANT_MAX]; int nw;
    int dropped;
} strata_one_st_t;

STRATA_ONE_FN strata_one_st_t* strata_one_st(void) {
    static strata_one_st_t g;   /* zero at start */
    return &g;
}

/* WP5d: the route counters (E4); the writers are the route sites of both engines (core/one_place.hpp). */
typedef struct strata_one_route_t {
    long long calls, link, stage, cpu, host, nodata, host_total;
    const char* tier_route;   /* policy of the last cold tier visit, a string literal */
    int mode;   /* 1 auto, 2 link, 3 stage, 4 cpu (core/one_place.hpp ONE_ROUTE_*); 0 = no call yet */
} strata_one_route_t;

STRATA_ONE_FN strata_one_route_t* strata_one_route(void) {
    static strata_one_route_t g;   /* zero at start */
    return &g;
}

/* Test and tool use: forget every state, every want and the route counters. */
STRATA_ONE_FN void strata_one_state_reset(void) { memset(strata_one_st(), 0, sizeof(strata_one_st_t)); memset(strata_one_route(), 0, sizeof(strata_one_route_t)); }

STRATA_ONE_FN void strata_one_st_copy(char* dst, size_t cap, const char* src) {
    size_t n = src != NULL ? strlen(src) : 0;
    if (n >= cap) n = cap - 1;   /* a long text is cut, never an overflow */
    if (n > 0) memcpy(dst, src, n);
    dst[n] = '\0';
}

STRATA_ONE_FN void strata_one_state_str(const char* group, const char* key, const char* val) {
    strata_one_st_t* s = strata_one_st();
    int i;
    if (group == NULL || key == NULL || val == NULL || *group == '\0' || *key == '\0') return;
    for (i = 0; i < s->n; ++i)
        if (strcmp(s->e[i].g, group) == 0 && strcmp(s->e[i].k, key) == 0) { strata_one_st_copy(s->e[i].v, STRATA_ONE_ST_V, val); return; }
    if (s->n >= STRATA_ONE_ST_MAX) { s->dropped = 1; return; }
    strata_one_st_copy(s->e[s->n].g, STRATA_ONE_ST_G, group);
    strata_one_st_copy(s->e[s->n].k, STRATA_ONE_ST_K, key);
    strata_one_st_copy(s->e[s->n].v, STRATA_ONE_ST_V, val);
    ++s->n;
}

STRATA_ONE_FN void strata_one_state_num(const char* group, const char* key, long long val) {
    char b[32];
    snprintf(b, sizeof b, "%lld", val);
    strata_one_state_str(group, key, b);
}

/* The group word: the lever group is written by the one core. The sync functions and the adapters call this first (U-B3a-2). */
STRATA_ONE_FN void strata_one_state_group_via(const char* group) { strata_one_state_str(group, "via", "one"); }

STRATA_ONE_FN const char* strata_one_state_get(const char* group, const char* key) {
    const strata_one_st_t* s = strata_one_st();
    int i;
    for (i = 0; i < s->n; ++i)
        if (strcmp(s->e[i].g, group) == 0 && strcmp(s->e[i].k, key) == 0) return s->e[i].v;
    return NULL;
}

STRATA_ONE_FN void strata_one_st_set_want(const char* group, const char* key, const char* value, int exact) {
    strata_one_st_t* s = strata_one_st();
    int i;
    if (group == NULL || key == NULL || value == NULL || *group == '\0' || *key == '\0') return;
    if (exact && (strlen(group) >= STRATA_ONE_ST_G || strlen(key) >= STRATA_ONE_ST_K || strlen(value) >= STRATA_ONE_ST_A)) {
        s->dropped = 1;
        return;
    }
    for (i = 0; i < s->nw; ++i)
        if (strcmp(s->w[i].g, group) == 0 && strcmp(s->w[i].k, key) == 0) break;
    if (i == s->nw) {
        if (i >= STRATA_ONE_WANT_MAX) { s->dropped = 1; return; }
        strata_one_st_copy(s->w[i].g, STRATA_ONE_ST_G, group);
        strata_one_st_copy(s->w[i].k, STRATA_ONE_ST_K, key);
        ++s->nw;
    }
    strata_one_st_copy(s->w[i].a, STRATA_ONE_ST_A, value);
    s->w[i].exact = exact;
}

STRATA_ONE_FN void strata_one_state_want(const char* group, const char* key, const char* allowed_csv) {
    strata_one_st_set_want(group, key, allowed_csv, 0);
}

STRATA_ONE_FN void strata_one_state_want_exact(const char* group, const char* key, const char* value) {
    strata_one_st_set_want(group, key, value, 1);
}

STRATA_ONE_FN void strata_one_state_unwant(const char* group, const char* key) {
    strata_one_st_t* s = strata_one_st();
    int i;
    for (i = 0; i < s->nw; ++i)
        if (strcmp(s->w[i].g, group) == 0 && strcmp(s->w[i].k, key) == 0) {
            memmove(&s->w[i], &s->w[i + 1], (size_t) (s->nw - i - 1) * sizeof(strata_one_st_want));
            --s->nw;
            return;
        }
}

/* 1: the text is one element of the comma list. */
STRATA_ONE_FN int strata_one_st_in(const char* csv, const char* v) {
    const char* a = csv;
    const size_t vn = strlen(v);
    for (;;) {
        const char* b = a;
        while (*b != '\0' && *b != ',') ++b;
        if ((size_t) (b - a) == vn && strncmp(a, v, vn) == 0) return 1;
        if (*b == '\0') return 0;
        a = b + 1;
    }
}

STRATA_ONE_FN int strata_one_st_matches(const strata_one_st_want* w, const char* v) {
    return v != NULL && (w->exact ? strcmp(w->a, v) == 0 : strata_one_st_in(w->a, v));
}

/* The number of wants that the state does not meet. */
STRATA_ONE_FN int strata_one_state_bad(void) {
    const strata_one_st_t* s = strata_one_st();
    int i, bad = 0;
    for (i = 0; i < s->nw; ++i) {
        const char* v = strata_one_state_get(s->w[i].g, s->w[i].k);
        if (!strata_one_st_matches(&s->w[i], v)) ++bad;
    }
    return bad;
}

/* ---- WP5d: the route group (E4). One counter set for the process; the writers are the route sites of both engines (core/one_place.hpp). ---- */
#if defined(__GNUC__) || defined(__clang__)
#define STRATA_ONE_RT_ADD(p, v) ((void) __atomic_fetch_add((p), (long long) (v), __ATOMIC_RELAXED))
#else
#define STRATA_ONE_RT_ADD(p, v) (*(p) += (long long) (v))
#endif

/* One routed visit or window: n_link experts crossed the link (n_stage of them were copied), n_cpu ran on the CPU. host = their sum. */
STRATA_ONE_FN void strata_one_route_note(int mode, long long n_link, long long n_stage, long long n_cpu) {
    strata_one_route_t* r = strata_one_route();
    r->mode = mode;
    STRATA_ONE_RT_ADD(&r->calls, 1);
    STRATA_ONE_RT_ADD(&r->link, n_link);
    STRATA_ONE_RT_ADD(&r->stage, n_stage);
    STRATA_ONE_RT_ADD(&r->cpu, n_cpu);
    STRATA_ONE_RT_ADD(&r->host, n_link + n_cpu);
}

/* A route call that gave no verdict (for example auto with no pair rates): the engine kept its parent route. */
STRATA_ONE_FN void strata_one_route_nodata(int mode) {
    strata_one_route_t* r = strata_one_route();
    r->mode = mode;
    STRATA_ONE_RT_ADD(&r->nodata, 1);
}

/* The host-tier expert count of the engine now (experts that live off the card). Set by the engine; the last value stays. */
STRATA_ONE_FN void strata_one_route_host(long long n) { strata_one_route()->host_total = n; }

STRATA_ONE_FN int strata_one_route_active(void) {
    const strata_one_route_t* r = strata_one_route();
    return r->calls > 0 || r->nodata > 0;
}

/* Copy the counters into the state table (group "route"). Called by the emit; a process with no route call writes nothing. */
STRATA_ONE_FN void strata_one_route_sync(void) {
    static const char* const names[] = { "off", "auto", "link", "stage", "cpu" };
    const strata_one_route_t* r = strata_one_route();
    if (!strata_one_route_active()) return;
    if (r->tier_route != NULL) {
        strata_one_state_group_via("tier");
        strata_one_state_str("tier", "route", r->tier_route);
    }
    strata_one_state_group_via("route");
    strata_one_state_str("route", "mode", (r->mode >= 0 && r->mode <= 4) ? names[r->mode] : "?");
    strata_one_state_num("route", "calls", r->calls);
    strata_one_state_num("route", "link", r->link);
    strata_one_state_num("route", "stage", r->stage);
    strata_one_state_num("route", "cpu", r->cpu);
    strata_one_state_num("route", "host", r->host);
    strata_one_state_num("route", "host_total", r->host_total);
    strata_one_state_num("route", "nodata", r->nodata);
}

/* ---- U-B3a-2 (B0-09, E4): the via=one word of every lever group, and the sync list ----
 * A lever module of the core counts its use (calls, bytes, mode) in its own counters. The first count of a module puts its sync function
 * on this list (strata_one_sync_add). The emit calls each function of the list, and the function copies the counters into the table
 * with strata_one_state_group_via: the group gets "via"="one". A module that was never called has no group (the old line stays). */
#define STRATA_ONE_SYNC_MAX 16
typedef void (*strata_one_sync_fn)(void);
typedef struct strata_one_sync_t { strata_one_sync_fn fn[STRATA_ONE_SYNC_MAX]; int n; } strata_one_sync_t;

STRATA_ONE_FN strata_one_sync_t* strata_one_sync_list(void) {
    static strata_one_sync_t g;   /* zero at start */
    return &g;
}

/* Put a sync function on the list one time (the same function twice: one entry). A full list drops the entry and sets "dropped". */
STRATA_ONE_FN void strata_one_sync_add(strata_one_sync_fn fn) {
    strata_one_sync_t* l = strata_one_sync_list();
    int i;
    static int lk;   /* a spin flag: two lane threads may add at the same time */
    if (fn == NULL) return;
#if defined(__GNUC__) || defined(__clang__)
    while (__atomic_exchange_n(&lk, 1, __ATOMIC_ACQUIRE)) { }
#endif
    for (i = 0; i < l->n; ++i) if (l->fn[i] == fn) goto done;
    if (l->n >= STRATA_ONE_SYNC_MAX) { strata_one_st()->dropped = 1; goto done; }
    l->fn[l->n++] = fn;
done:
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&lk, 0, __ATOMIC_RELEASE);
#endif
    return;
}

/* A counter add that is safe for the lane threads (the form of STRATA_ONE_RT_ADD). Returns the value before the add. */
#if defined(__GNUC__) || defined(__clang__)
#define STRATA_ONE_CT_ADD(p, v) ((long long) __atomic_fetch_add((p), (long long) (v), __ATOMIC_RELAXED))
#else
#define STRATA_ONE_CT_ADD(p, v) ((long long) ((*(p) += (long long) (v)) - (long long) (v)))
#endif

/* 1: the group holds via=one. */
STRATA_ONE_FN int strata_one_state_group_is_one(const char* group) {
    const char* v = strata_one_state_get(group, "via");
    return v != NULL && strcmp(v, "one") == 0;
}

STRATA_ONE_FN int strata_one_fault(FILE* log, const char* sw, const char* why) {
    if (log != NULL) fprintf(log, "[one-fault] %s: %s: stop (exit 2)\n", sw != NULL ? sw : "?", why != NULL ? why : "?");
    return 2;
}

STRATA_ONE_FN int strata_one_state_emit(FILE* log) {
    const strata_one_st_t* s = strata_one_st();
    int i, gi, first_g = 1;
    if (log == NULL) return 0;
    strata_one_route_sync();   /* WP5d: no route call = no entry, so the next test is the old test */
    { const strata_one_sync_t* sl = strata_one_sync_list(); int si; for (si = 0; si < sl->n; ++si) sl->fn[si](); }   /* U-B3a-2: place, stage, lend, sched, huge, trace, reserve */
    if (s->n == 0 && s->nw == 0) return 0;
    fprintf(log, "[one-core] STATE {\"v\":1,\"tp\":\"STATE\",\"n\":%d,\"bad\":%d,\"dropped\":%d,\"g\":{", s->n, strata_one_state_bad(), s->dropped);
    for (i = 0; i < s->n; ++i) {
        int seen = 0, first_k = 1;
        for (gi = 0; gi < i; ++gi) if (strcmp(s->e[gi].g, s->e[i].g) == 0) { seen = 1; break; }
        if (seen) continue;   /* a group prints one time, at its first key */
        if (!first_g) fputc(',', log);
        first_g = 0;
        fputc('"', log); strata_one_json(log, s->e[i].g); fputs("\":{", log);
        for (gi = i; gi < s->n; ++gi) {
            if (strcmp(s->e[gi].g, s->e[i].g) != 0) continue;
            if (!first_k) fputc(',', log);
            first_k = 0;
            fputc('"', log); strata_one_json(log, s->e[gi].k); fputs("\":\"", log);
            strata_one_json(log, s->e[gi].v); fputc('"', log);
        }
        fputc('}', log);
    }
    fputs("}", log);
    if (strata_one_route_active()) {   /* WP5d: the numeric object of the scorer (one_state_row reads route.cpu and route.link as numbers) */
        const strata_one_route_t* rt = strata_one_route();
        fprintf(log, ",\"route\":{\"cpu\":%lld,\"link\":%lld,\"stage\":%lld,\"host\":%lld,\"host_total\":%lld,\"calls\":%lld,\"nodata\":%lld}",
                rt->cpu, rt->link, rt->stage, rt->host, rt->host_total, rt->calls, rt->nodata);
    }
    fputs("}\n", log);
    return 0;
}

/* ---- LEVPORT: the registry of read keys and the reader rule of the strict mode ---- */
#define STRATA_ONE_RD_MAX 512
#define STRATA_ONE_RD_K 96
typedef struct strata_one_rd_t {
    char k[STRATA_ONE_RD_MAX][STRATA_ONE_RD_K]; int n; int dropped;
    char scan[512];   /* the scan source set by strata_one_read_scan_from; empty = the default */
} strata_one_rd_t;

STRATA_ONE_FN strata_one_rd_t* strata_one_rd(void) {
    static strata_one_rd_t g;   /* zero at start */
    return &g;
}

STRATA_ONE_FN int strata_one_read_known(const char* key) {
    const strata_one_rd_t* r = strata_one_rd();
    int i;
    for (i = 0; i < r->n; ++i) if (strcmp(r->k[i], key) == 0) return 1;
    return 0;
}

/* A reader asked for this key. The same key twice: one entry. */
STRATA_ONE_FN void strata_one_read_note(const char* key) {
    strata_one_rd_t* r = strata_one_rd();
    if (key == NULL || *key == '\0' || strata_one_read_known(key)) return;
    /* Never register a truncated prefix as a reader of a different key.
     * The set-row scan below rejects unrepresentable environment and build names. */
    if (strlen(key) >= STRATA_ONE_RD_K) return;
    if (r->n >= STRATA_ONE_RD_MAX) { r->dropped = 1; return; }
    strata_one_st_copy(r->k[r->n], STRATA_ONE_RD_K, key);
    ++r->n;
}

/* strata_one_env that also notes the key. The readers of the core and of the adapters use this one. */
STRATA_ONE_FN const char* strata_one_env_read(const char* key) {
    strata_one_read_note(key);
    return strata_one_env(key);
}

/* Test and box use: the file that the reader scan reads (a binary, or the engine sources joined). NULL or "": the default. */
STRATA_ONE_FN void strata_one_read_scan_from(const char* path) {
    strata_one_rd_t* r = strata_one_rd();
    strata_one_st_copy(r->scan, sizeof r->scan, path);
}

#define STRATA_ONE_ISNAME(c) (((c) >= 'A' && (c) <= 'Z') || ((c) >= '0' && (c) <= '9') || (c) == '_')

/* The scan. Each name nm[i] that stands as a whole token in the file gets found[i] = 1 (a token: no letter, digit or "_" on either side).
 * Returns 1: the file was read. 0: it cannot be read. The window is 1 MiB; the last OV bytes go to the next window, so no name is cut. */
STRATA_ONE_FN int strata_one_read_scan(const char* path, const char* const* nm, int n, char* found) {
    enum { CH = 1 << 20, OV = 128 };
    FILE* fp = fopen(path, "rb");
    unsigned char* b;
    size_t have = 0;
    int first = 1, i, left = n;
    if (fp == NULL) return 0;
    b = (unsigned char*) malloc((size_t) CH + OV + 1);
    if (b == NULL) { fclose(fp); return 0; }
    while (left > 0) {
        const size_t got = fread(b + have, 1, CH, fp);
        const int eof = got < (size_t) CH;
        have += got;
        for (i = 0; i < n; ++i) {
            const size_t ln = strlen(nm[i]);
            size_t p = 0;
            if (found[i] || ln == 0) continue;
            while (p + ln <= have) {
                const unsigned char* q = (const unsigned char*) memchr(b + p, (unsigned char) nm[i][0], have - ln - p + 1);
                if (q == NULL) break;
                p = (size_t) (q - b);
                if (memcmp(q, nm[i], ln) == 0
                    && (p == 0 ? first : !STRATA_ONE_ISNAME(b[p - 1]))                       /* the byte before: a carried window always has one */
                    && (p + ln < have ? !STRATA_ONE_ISNAME(b[p + ln]) : eof)) {              /* the byte after: at the window end only the file end counts */
                    found[i] = 1; --left; break;
                }
                ++p;
            }
        }
        if (eof) break;
        { const size_t keep = have < (size_t) OV ? have : (size_t) OV; memmove(b, b + have - keep, keep); have = keep; first = 0; }
    }
    free(b);
    fclose(fp);
    return 1;
}

#if defined(_WIN32)
#define STRATA_ONE_ENVIRON _environ
#else
#include <unistd.h>   /* environ: declared here for C++ (and C with _GNU_SOURCE); a second declaration conflicts (W4 cand build 29 Nov) */
#if !defined(__cplusplus) && !defined(_GNU_SOURCE)
extern char** environ;
#endif
#define STRATA_ONE_ENVIRON environ
#endif

#define STRATA_ONE_CAND_MAX 1024

/* The reader rule. Returns 2 when a set row has no reader (one fault line for each row), else 0. */
STRATA_ONE_FN int strata_one_read_check(FILE* log) {
    static const char* const pre[] = { "INK_", "DS4_", "STRATA_ONE_" };
    char** e = STRATA_ONE_ENVIRON;
    char (*cn)[STRATA_ONE_RD_K];
    const char** cp;
    char* found;
    int nc = 0, i, rc = 0;
    const char* scan;
    if (e == NULL) return 0;
    cn = (char (*)[STRATA_ONE_RD_K]) strata_one_mem(NULL, (size_t) STRATA_ONE_CAND_MAX * STRATA_ONE_RD_K);
    cp = (const char**) strata_one_mem(NULL, (size_t) STRATA_ONE_CAND_MAX * sizeof *cp);
    found = (char*) strata_one_mem(NULL, (size_t) STRATA_ONE_CAND_MAX);
    memset(found, 0, (size_t) STRATA_ONE_CAND_MAX);
    for (; *e != NULL; ++e) {
        const char* eq = strchr(*e, '=');
        size_t ln, p;
        int hit = 0;
        if (eq == NULL || eq[1] == '\0') continue;   /* an empty value is "unset" for every reader */
        ln = (size_t) (eq - *e);
        for (p = 0; p < sizeof pre / sizeof pre[0]; ++p) if (strncmp(*e, pre[p], strlen(pre[p])) == 0) hit = 1;
        if (!hit) continue;
        if (ln >= STRATA_ONE_RD_K) {
            rc = strata_one_fault(log, "STRATA_ONE_STRICT", "environment key too long for the reader registry");
            continue;
        }
        memcpy(cn[nc], *e, ln); cn[nc][ln] = '\0';
        if (strata_one_read_known(cn[nc])) continue;
        if (nc + 1 >= STRATA_ONE_CAND_MAX) { rc = strata_one_fault(log, "STRATA_ONE_STRICT", "more than 1023 set rows with no registry entry: the rule stops reading rows"); break; }
        cp[nc] = cn[nc];
        ++nc;
    }
    for (i = 0; !(rc == 2 && nc + 1 >= STRATA_ONE_CAND_MAX); ++i) {   /* AOT-PICK: a build set row is a set row too: it needs a reader */
        const char* bk = strata_one_build_key(i);
        size_t ln, p;
        int hit = 0, dup = 0, j;
        if (bk == NULL) break;
        ln = strlen(bk);
        for (p = 0; p < sizeof pre / sizeof pre[0]; ++p) if (strncmp(bk, pre[p], strlen(pre[p])) == 0) hit = 1;
        if (!hit) continue;
        if (ln >= STRATA_ONE_RD_K) {
            rc = strata_one_fault(log, "STRATA_ONE_STRICT", "build key too long for the reader registry");
            continue;
        }
        if (strata_one_read_known(bk)) continue;
        for (j = 0; j < nc; ++j) if (strcmp(cn[j], bk) == 0) dup = 1;
        if (dup) continue;
        if (nc + 1 >= STRATA_ONE_CAND_MAX) { rc = strata_one_fault(log, "STRATA_ONE_STRICT", "more than 1023 set rows with no registry entry: the rule stops reading rows"); break; }
        memcpy(cn[nc], bk, ln); cn[nc][ln] = '\0';
        cp[nc] = cn[nc];
        ++nc;
    }
    if (nc > 0) {
        scan = strata_one_rd()->scan[0] != '\0' ? strata_one_rd()->scan : NULL;
#if defined(__linux__)
        if (scan == NULL) scan = "/proc/self/exe";
#endif
        if (scan == NULL || !strata_one_read_scan(scan, cp, nc, found)) {
            for (i = 0; i < nc; ++i) {
                char w[700];
                snprintf(w, sizeof w, "the set row is not in the registry and the reader scan cannot read %s: strict cannot prove a reader", scan != NULL ? scan : "(no source)");
                rc = strata_one_fault(log, cp[i], w);
            }
        } else {
            /* AOT-PICK: the binary holds every build row name in its text (one_build.gen.h), so a self-scan proves nothing for them:
             * such a name needs a reader noted in the registry. A scan source set by strata_one_read_scan_from (the sources) still counts. */
            if (strata_one_rd()->scan[0] == '\0') for (i = 0; i < nc; ++i) if (strata_one_build_has(cp[i])) found[i] = 0;
            for (i = 0; i < nc; ++i)
                if (!found[i]) {
                    char w[700];
                    snprintf(w, sizeof w, "the set row has no reader (no reader noted it, and the name is not in %s)", scan);
                    rc = strata_one_fault(log, cp[i], w);
                }
        }
    }
    free((void*) cn); free((void*) cp); free(found);
    return rc;
}

STRATA_ONE_FN int strata_one_strict(FILE* log) {
    const strata_one_st_t* s = strata_one_st();
    const char* v = strata_one_env_read("STRATA_ONE_STRICT");
    int i, rc = 0;
    if (v == NULL || strcmp(v, "0") == 0) return 0;
    if (strcmp(v, "1") != 0) {
        char w[160];
        snprintf(w, sizeof w, "STRATA_ONE_STRICT=%s is not 0 or 1", v);
        return strata_one_fault(log, "STRATA_ONE_STRICT", w);
    }
    for (i = 0; i < s->nw; ++i) {
        const char* sv = strata_one_state_get(s->w[i].g, s->w[i].k);
        if (!strata_one_st_matches(&s->w[i], sv)) {
            char w[320];
            snprintf(w, sizeof w, "state %s.%s is %s%s%s, the resolved set needs %s", s->w[i].g, s->w[i].k,
                     sv != NULL ? "\"" : "", sv != NULL ? sv : "unreported", sv != NULL ? "\"" : "", s->w[i].a);
            rc = strata_one_fault(log, "STRATA_ONE_STRICT", w);
        }
    }
    for (i = 0; i < s->nw; ++i) {   /* U-B3a-2 (B0-09): a lever group that holds a want must say via=one (one fault for each group) */
        int j, seen = 0;
        for (j = 0; j < i; ++j) if (strcmp(s->w[j].g, s->w[i].g) == 0) { seen = 1; break; }
        if (!seen && !strata_one_state_group_is_one(s->w[i].g)) {
            char w[160];
            snprintf(w, sizeof w, "state group %s has no via=one: the lever group is not written by the one core", s->w[i].g);
            rc = strata_one_fault(log, "STRATA_ONE_STRICT", w);
        }
    }
    if (s->dropped) rc = strata_one_fault(log, "STRATA_ONE_STRICT", "the state table is full: a report was dropped");
    if (strata_one_rd()->dropped) rc = strata_one_fault(log, "STRATA_ONE_STRICT", "the registry of read keys is full: a key was dropped");
    if (strata_one_read_check(log) != 0) rc = 2;   /* LEVPORT: a set row with no reader */
    return rc;
}

/* The fast exit of CKEXIT (INK: cuda/ink_cuda.cuh:32-46; DS: ds4_main.cpp:729-736). Never fflush(stdin). */
STRATA_ONE_FN void strata_one_fatal_exit(int code) {
    const char* v = strata_one_env_read("STRATA_ONE_FAST_EXIT");
    const int fast = !(v != NULL && strcmp(v, "0") == 0);
    fflush(stdout);
    fflush(stderr);
    fprintf(stderr, "[one-core] {\"v\":1,\"tp\":\"EXIT\",\"rc\":%d,\"fast\":%d}\n", code, fast);
    fflush(stderr);
    if (fast) _Exit(code);
    exit(code);
}

#endif
