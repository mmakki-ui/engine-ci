/* core/one_core.hpp - one/core1: the profile resolver of the ONE ENGINE core (merge step 1, 28 Nov 2026).
 * The SAME bytes are in the Inkling2 tree and in the DeepSeek tree. Host code only. It compiles as C and as C++ (no C++ type), so
 * each engine and each test tool can use it. It holds no PC constant, no model constant and no switch name (STANDING-RULES 7):
 * the families, the conditions and the switch values are rows of a data file.
 *
 * Switches, each read one time by strata_one_apply():
 *   STRATA_ONE_PROFILE=<path>  the profile. Unset or empty: off. The adapter returns before it reads a file or sets a variable.
 *   STRATA_ONE_PC=<path>       the PC facts, "key value" lines (the form of the DeepSeek pack file ds4.txt); fact names "pc.<key>".
 *
 * The profile, form "one-profile-1": text lines, fields divided by "|". An empty line and a line that starts with "#" are skipped.
 *   FORM|one-profile-1                     the first row.
 *   FAMILY|<family>|<conditions>           the first row that holds gives the fact "family". None holds: family = unknown.
 *   SET|<SWITCH>|<value>|<conditions>|<note>   for each switch name the first row that holds wins. <value> is a text, or "@fact"
 *                                          (the value of a fact; the row does not hold when the fact is absent). The note is free.
 * Conditions: "*" (always), or "c1,c2,..." (all must hold). A condition is "fact OP value"; OP is = != < <= > >=.
 *   Two decimal numbers compare as numbers. = and != compare other values as text. An absent fact makes its condition false.
 * Facts: the adapter of the engine gives "engine", "m.<key>" (the manifest) and "r.<key>" (the request). The core adds
 *   "pc.<key>" and "family".
 * The order for each switch: the user's setting (the variable is in the environment) > the profile row > the compiled default
 *   of the lever. The core sets the variable for the process before the lever reads it; the code of the lever does not change.
 * A fault (a row that cannot be read, a switch of the early list): one line for each fault, nothing is set, return -1.
 * Records, on the log file: "[one-core] " and one JSON object. tp SET: name, value, src (profile / user), line. tp RESOLVE (last):
 *   engine, family, pc, profile, fnv (FNV-1a 64 of the profile bytes), rows, set, user, nomatch.
 */
#ifndef STRATA_ONE_CORE_HPP
#define STRATA_ONE_CORE_HPP

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STRATA_ONE_FORM "one-profile-1"

typedef struct strata_one_kv { char* k; char* v; } strata_one_kv;
typedef struct strata_one_facts { strata_one_kv* a; int n; int cap; } strata_one_facts;
typedef struct strata_one_row { int kind; int line; int done; char* f1; char* f2; char* f3; } strata_one_row;   /* kind 1 FAMILY, 2 SET */

typedef struct strata_one_ov_t { strata_one_kv* a; int n; int cap; } strata_one_ov_t;   /* one/core5: in-memory overlay (zero OS setenv) */
#ifdef __cplusplus
inline strata_one_ov_t* strata_one_ov(void) {
    static strata_one_ov_t g = { NULL, 0, 0 };
    return &g;
}
#else
static inline strata_one_ov_t* strata_one_ov(void) {
    static strata_one_ov_t g = { NULL, 0, 0 };
    return &g;
}
#endif
static inline int strata_one_ov_count(void) { return strata_one_ov()->n; }
static inline const char* strata_one_ov_get(const char* key) {
    const strata_one_ov_t* o = strata_one_ov();
    int i;
    if (key == NULL) return NULL;
    for (i = 0; i < o->n; ++i) {
        if (strcmp(o->a[i].k, key) == 0) return (o->a[i].v != NULL && o->a[i].v[0] != '\0') ? o->a[i].v : NULL;
    }
    return NULL;
}
/* HOT SWAP (unit HS-1): drop every entry (the overlay keeps its array for the next set). A swap clears it before strata_op_resolve: the resolver only sets, so a switch of the old
 * model that the new facts no longer give would stay in the overlay. It clears the entries of ALL writers (resolver, alias rows, drafter, lane): the caller runs those writers again. */
static inline void strata_one_ov_clear(void) {
    strata_one_ov_t* o = strata_one_ov();
    int i;
    for (i = 0; i < o->n; ++i) { free(o->a[i].k); free(o->a[i].v); }
    o->n = 0;
}
static inline void strata_one_ov_set(const char* name, const char* value) {
    strata_one_ov_t* o = strata_one_ov();
    int i;
    size_t nk, nv;
    char* dk;
    char* dv;
    if (name == NULL || *name == '\0' || value == NULL) return;
    nv = strlen(value);
    for (i = 0; i < o->n; ++i) {
        if (strcmp(o->a[i].k, name) == 0) {
            dv = (char*) malloc(nv + 1);
            if (dv == NULL) { fprintf(stderr, "[one-core] out of memory\n"); exit(2); }
            memcpy(dv, value, nv + 1);
            free(o->a[i].v);
            o->a[i].v = dv;
            return;
        }
    }
    if (o->n == o->cap) {
        int nc = o->cap > 0 ? 2 * o->cap : 32;
        strata_one_kv* na = (strata_one_kv*) realloc(o->a, (size_t) nc * sizeof(strata_one_kv));
        if (na == NULL) { fprintf(stderr, "[one-core] out of memory\n"); exit(2); }
        o->a = na;
        o->cap = nc;
    }
    nk = strlen(name);
    dk = (char*) malloc(nk + 1);
    dv = (char*) malloc(nv + 1);
    if (dk == NULL || dv == NULL) { fprintf(stderr, "[one-core] out of memory\n"); exit(2); }
    memcpy(dk, name, nk + 1);
    memcpy(dv, value, nv + 1);
    o->a[o->n].k = dk;
    o->a[o->n].v = dv;
    ++o->n;
}
/* AOT-PICK (FABLE-PLAN-2040 19.12 A1): the build layer. A build with STRATA_ONE_AOT includes one_build.gen.h (tool one_gen.py, unit AG);
 * its set rows (kOneBuildSet) are the lowest layer of strata_one_env: environment, then overlay, then the build value. Every reader of the
 * core, the alias rows and the strict check read this one function, so they all see the build value. No STRATA_ONE_AOT: no layer, the
 * parent answers. An empty build value = unset. C++ only: a C unit with STRATA_ONE_AOT is an error (no silent build without the layer).
 * A defined name is ON: -DSTRATA_ONE_AOT=0 (or an empty value) is an error, not a silent ON (review MINOR, sweep SW3). */
#if defined(STRATA_ONE_AOT) && !(STRATA_ONE_AOT + 0)
#error "STRATA_ONE_AOT is defined as 0 or empty: a defined name is ON. Leave it undefined to switch the build layer off"
#endif
#if defined(STRATA_ONE_AOT)
#if !defined(__cplusplus)
#error "STRATA_ONE_AOT needs C++ (one_build.gen.h)"
#endif
#include "one_build.gen.h"   /* generated: kOneBuildSet, kOneBuildPc, ONE_BUILD_INPUTS_SHA256, ONE_BUILD_PC_KEY */
#endif
static inline const char* strata_one_build_row(const char* key) {
#if defined(STRATA_ONE_AOT)
    const one_build_row* r;
    if (key == NULL) return NULL;
    for (r = kOneBuildSet; r->key != NULL; ++r)
        if (strcmp(r->key, key) == 0) return (r->value != NULL && *r->value != '\0') ? r->value : NULL;
#else
    (void) key;
#endif
    return NULL;
}
/* the i-th key of the build set rows with a value, or NULL at the end (the strict check uses it) */
static inline const char* strata_one_build_key(int i) {
#if defined(STRATA_ONE_AOT)
    const one_build_row* r;
    int n = 0;
    for (r = kOneBuildSet; r->key != NULL; ++r)
        if (r->value != NULL && *r->value != '\0') { if (n == i) return r->key; ++n; }
#else
    (void) i;
#endif
    return NULL;
}
/* 1 when the key is a name in the build set rows (any value): the generated header puts every such name into the binary text */
static inline int strata_one_build_has(const char* key) {
#if defined(STRATA_ONE_AOT)
    const one_build_row* r;
    if (key == NULL) return 0;
    for (r = kOneBuildSet; r->key != NULL; ++r)
        if (strcmp(r->key, key) == 0) return 1;
#else
    (void) key;
#endif
    return 0;
}
static inline const char* strata_one_env(const char* key) {
    const char* s = getenv(key);
    const char* o;
    if (s != NULL && *s != '\0') return s;
    o = strata_one_ov_get(key);   /* one/core5: overlay fallback for CORE3/CORE5 (zero OS setenv) */
    return o != NULL ? o : strata_one_build_row(key);
}

/* U-B3a-4 (B0-59): the OS environment only (a user override). The overlay and the build layer are not read:
 * a row that the profile resolve put into the overlay is not a user override. */
static inline const char* strata_one_env_os(const char* key) {
    const char* s = getenv(key);
    return (s != NULL && *s != '\0') ? s : NULL;
}

static inline int strata_one_on(void) { return strata_one_env("STRATA_ONE_PROFILE") != NULL; }

static inline void* strata_one_mem(void* old, size_t bytes) {
    void* p = realloc(old, bytes > 0 ? bytes : 1);
    if (p == NULL) {
        fprintf(stderr, "[one-core] out of memory\n");
        exit(2);
    }
    return p;
}

static inline char* strata_one_dup(const char* s, size_t n) {
    char* p = (char*) strata_one_mem(NULL, n + 1);
    memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static inline const char* strata_one_get(const strata_one_facts* f, const char* k) {
    int i;
    for (i = 0; i < f->n; ++i)
        if (strcmp(f->a[i].k, k) == 0) return f->a[i].v;
    return NULL;
}

static inline void strata_one_set(strata_one_facts* f, const char* k, const char* v) {
    int i;
    for (i = 0; i < f->n; ++i) {
        if (strcmp(f->a[i].k, k) == 0) {
            free(f->a[i].v);
            f->a[i].v = strata_one_dup(v, strlen(v));
            return;
        }
    }
    if (f->n == f->cap) {
        f->cap = f->cap > 0 ? 2 * f->cap : 64;
        f->a = (strata_one_kv*) strata_one_mem(f->a, (size_t) f->cap * sizeof(strata_one_kv));
    }
    f->a[f->n].k = strata_one_dup(k, strlen(k));
    f->a[f->n].v = strata_one_dup(v, strlen(v));
    ++f->n;
}

static inline void strata_one_set_num(strata_one_facts* f, const char* k, long long v) {
    char b[32];
    snprintf(b, sizeof(b), "%lld", v);
    strata_one_set(f, k, b);
}

static inline void strata_one_facts_free(strata_one_facts* f) {
    int i;
    for (i = 0; i < f->n; ++i) {
        free(f->a[i].k);
        free(f->a[i].v);
    }
    free(f->a);
    f->a = NULL;
    f->n = 0;
    f->cap = 0;
}

/* The whole file as one text with a 0 after it. NULL: the file cannot be read, or it holds a 0 byte. */
static inline char* strata_one_read(const char* path, size_t* n_out) {
    FILE* fp = fopen(path, "rb");
    char* buf;
    long sz;
    size_t got;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0 || (sz = ftell(fp)) < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    buf = (char*) strata_one_mem(NULL, (size_t) sz + 1);
    got = fread(buf, 1, (size_t) sz, fp);
    fclose(fp);
    if (got != (size_t) sz || memchr(buf, 0, got) != NULL) {
        free(buf);
        return NULL;
    }
    buf[got] = '\0';
    *n_out = got;
    return buf;
}

/* The next line of the text; *pos moves after it. The line loses its "\n" and its "\r". 0: the end of the text. */
static inline int strata_one_line(char* buf, size_t n, size_t* pos, char** line) {
    size_t a = *pos, b;
    if (a >= n) return 0;
    b = a;
    while (b < n && buf[b] != '\n') ++b;
    *pos = (b < n) ? b + 1 : b;
    buf[b] = '\0';
    if (b > a && buf[b - 1] == '\r') buf[b - 1] = '\0';
    *line = buf + a;
    return 1;
}

/* "key value" lines to facts "<prefix><key>". The count of the facts, or -1 when the file cannot be read. */
static inline int strata_one_load_kv(strata_one_facts* f, const char* path, const char* prefix) {
    size_t n = 0, pos = 0;
    const size_t pn = strlen(prefix);
    int count = 0;
    char* line;
    char* buf = strata_one_read(path, &n);
    if (buf == NULL) return -1;
    while (strata_one_line(buf, n, &pos, &line)) {
        char* sp;
        char* key;
        size_t kn;
        if (*line == '\0' || *line == '#') continue;
        sp = strchr(line, ' ');
        if (sp == NULL || sp == line) continue;
        kn = (size_t) (sp - line);
        key = (char*) strata_one_mem(NULL, pn + kn + 1);
        memcpy(key, prefix, pn);
        memcpy(key + pn, line, kn);
        key[pn + kn] = '\0';
        strata_one_set(f, key, sp + 1);
        free(key);
        ++count;
    }
    free(buf);
    return count;
}

/* 1: the text is a decimal number, [+-] digits [. digits]. No exponent, no space, no name. */
static inline int strata_one_num(const char* s, double* out) {
    const char* p = s;
    int digits = 0;
    if (p == NULL) return 0;
    if (*p == '+' || *p == '-') ++p;
    while (*p >= '0' && *p <= '9') { ++p; ++digits; }
    if (digits == 0) return 0;
    if (*p == '.') {
        int frac = 0;
        ++p;
        while (*p >= '0' && *p <= '9') { ++p; ++frac; }
        if (frac == 0) return 0;
    }
    if (*p != '\0') return 0;
    *out = strtod(s, NULL);
    return 1;
}

static inline int strata_one_key_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.';
}

/* A fact name: one key character or more. */
static inline int strata_one_key_ok(const char* s) {
    if (*s == '\0') return 0;
    for (; *s != '\0'; ++s)
        if (!strata_one_key_char(*s)) return 0;
    return 1;
}

/* A switch name: A-Z, then A-Z, 0-9 or "_". */
static inline int strata_one_name_ok(const char* s) {
    if (*s < 'A' || *s > 'Z') return 0;
    for (; *s != '\0'; ++s)
        if (!((*s >= 'A' && *s <= 'Z') || (*s >= '0' && *s <= '9') || *s == '_')) return 0;
    return 1;
}

/* One condition "fact OP value". 1: it holds. 0: it does not hold. -1: a syntax fault. */
static inline int strata_one_cond(const strata_one_facts* f, const char* c) {
    size_t kn = 0;
    int op;   /* 0 =, 1 !=, 2 <, 3 <=, 4 >, 5 >= */
    const char* val;
    const char* fv;
    char* key;
    double a = 0.0, b = 0.0;
    int na, nb;
    while (strata_one_key_char(c[kn])) ++kn;
    if (kn == 0) return -1;
    if (c[kn] == '!' && c[kn + 1] == '=') { op = 1; val = c + kn + 2; }
    else if (c[kn] == '<' && c[kn + 1] == '=') { op = 3; val = c + kn + 2; }
    else if (c[kn] == '>' && c[kn + 1] == '=') { op = 5; val = c + kn + 2; }
    else if (c[kn] == '=') { op = 0; val = c + kn + 1; }
    else if (c[kn] == '<') { op = 2; val = c + kn + 1; }
    else if (c[kn] == '>') { op = 4; val = c + kn + 1; }
    else return -1;
    if (*val == '\0') return -1;
    nb = strata_one_num(val, &b);
    if (op >= 2 && !nb) return -1;   /* an order needs a number */
    key = strata_one_dup(c, kn);
    fv = strata_one_get(f, key);
    free(key);
    if (fv == NULL) return 0;
    na = strata_one_num(fv, &a);
    if (na && nb) {
        switch (op) {
            case 0: return a == b;
            case 1: return a != b;
            case 2: return a < b;
            case 3: return a <= b;
            case 4: return a > b;
            default: return a >= b;
        }
    }
    if (op == 0) return strcmp(fv, val) == 0;
    if (op == 1) return strcmp(fv, val) != 0;
    return 0;
}

/* A condition list. 1 / 0 / -1 as strata_one_cond. Every condition is read, so a syntax fault shows with every set of facts. */
static inline int strata_one_conds(const strata_one_facts* f, const char* s) {
    int all = 1;
    const char* a = s;
    if (strcmp(s, "*") == 0) return 1;
    if (*s == '\0') return -1;
    for (;;) {
        const char* b = a;
        char* one;
        int r;
        while (*b != '\0' && *b != ',') ++b;
        one = strata_one_dup(a, (size_t) (b - a));
        r = strata_one_cond(f, one);
        free(one);
        if (r < 0) return -1;
        if (r == 0) all = 0;
        if (*b == '\0') break;
        a = b + 1;
    }
    return all;
}

/* 1: the name is an item of the list "A,B,C". */
static inline int strata_one_in_csv(const char* csv, const char* name) {
    const size_t nn = strlen(name);
    const char* a = csv;
    if (csv == NULL) return 0;
    for (;;) {
        const char* b = a;
        while (*b != '\0' && *b != ',') ++b;
        if ((size_t) (b - a) == nn && strncmp(a, name, nn) == 0) return 1;
        if (*b == '\0') return 0;
        a = b + 1;
    }
}

/* A text as the inside of a JSON string. */
static inline void strata_one_json(FILE* log, const char* s) {
    for (; *s != '\0'; ++s) {
        const unsigned char c = (unsigned char) *s;
        if (c == '"' || c == '\\') { fputc('\\', log); fputc((int) c, log); }
        else if (c < 0x20) fputc('?', log);
        else fputc((int) c, log);
    }
}

/* Divide a line at "|" into max_f fields or less, in place. The last field keeps the rest of the line. The count of fields. */
static inline int strata_one_split(char* line, char** out, int max_f) {
    int nf = 0;
    char* p = line;
    out[nf++] = p;
    while (nf < max_f) {
        char* bar = strchr(p, '|');
        if (bar == NULL) break;
        *bar = '\0';
        p = bar + 1;
        out[nf++] = p;
    }
    return nf;
}

static inline void strata_one_setenv(const char* name, const char* value) {   /* one/core5: in-memory overlay (zero OS env writes) */
    strata_one_ov_set(name, value);
}

/* one/fold2c4: publish the overlay to the OS environment, for an engine that reads its switches with getenv (the DeepSeek engine). ONE function for the engines;
 * an engine that reads with strata_one_env does not call it. Each entry is written, so a later call gives the same result (no change). */
static inline void strata_one_publish_os(void) {
    const strata_one_ov_t* o = strata_one_ov();
    int i;
    for (i = 0; i < o->n; ++i) {
        if (o->a[i].k == NULL || o->a[i].v == NULL) continue;
#if defined(_WIN32)
        _putenv_s(o->a[i].k, o->a[i].v);
#else
        setenv(o->a[i].k, o->a[i].v, 1);
#endif
    }
}

/* H7-4 (FIXC U6 G-1): publish the BUILD rows (kOneBuildSet) to the OS environment, for an engine that reads its switches with raw getenv (the DeepSeek
 * engine: 265 sites). Each row with a value is written only when the name is not set in the OS environment (overwrite 0): environment and published
 * overlay keep the order of strata_one_env (environment, overlay, build row). Call it ONCE at the END of the engine's hub apply, after every resolver
 * and every overlay publish: the resolver reads the OS environment as a user row (strata_op_env_raw), so an earlier call would change its result.
 * No STRATA_ONE_AOT: the function does nothing (the parent bytes). An engine that reads with strata_one_env does not call it (Inkling2). */
static inline void strata_one_publish_build_os(void) {
#if defined(STRATA_ONE_AOT)
    const one_build_row* r;
    for (r = kOneBuildSet; r->key != NULL; ++r) {
        if (r->value == NULL || *r->value == '\0') continue;
#if defined(_WIN32)
        if (getenv(r->key) == NULL) _putenv_s(r->key, r->value);
#else
        setenv(r->key, r->value, 0);
#endif
    }
#endif
}

/* Resolve the profile on the facts and set the switch defaults. early_csv: the switches that the engine reads before this call
 * (a profile row for one of them is a fault). 0: done, or off. -1: a fault; nothing is set. */
static inline int strata_one_apply(strata_one_facts* f, const char* early_csv, FILE* log) {
    const char* path = strata_one_env("STRATA_ONE_PROFILE");
    const char* pc_path = strata_one_env("STRATA_ONE_PC");
    const char* family = "unknown";
    const char* fact;
    char* buf;
    char* line;
    char* fld[5];
    strata_one_row* rows;
    size_t n = 0, pos = 0, i;
    unsigned long long fnv = 14695981039346656037ULL;
    int ln = 0, bad = 0, form = 0, n_rows = 0, n_set = 0, n_user = 0, n_nomatch = 0, r, j;

    if (path == NULL) return 0;
    if (pc_path != NULL && strata_one_load_kv(f, pc_path, "pc.") < 0) {
        fprintf(log, "[one-core] FAULT: the PC file %s cannot be read: nothing is set\n", pc_path);
        return -1;
    }
    buf = strata_one_read(path, &n);
    if (buf == NULL) {
        fprintf(log, "[one-core] FAULT: the profile %s cannot be read: nothing is set\n", path);
        return -1;
    }
    for (i = 0; i < n; ++i) {
        fnv ^= (unsigned char) buf[i];
        fnv *= 1099511628211ULL;
    }
    j = 1;
    for (i = 0; i < n; ++i)
        if (buf[i] == '\n') ++j;
    rows = (strata_one_row*) strata_one_mem(NULL, (size_t) j * sizeof(strata_one_row));

    /* Pass 1: read and check every row. No variable is set in this pass. */
    while (strata_one_line(buf, n, &pos, &line)) {
        int nf;
        const char* why = NULL;
        ++ln;
        if (*line == '\0' || *line == '#') continue;
        nf = strata_one_split(line, fld, 5);
        if (strcmp(fld[0], "FORM") == 0) {
            if (nf != 2 || strcmp(fld[1], STRATA_ONE_FORM) != 0) why = "the form is not " STRATA_ONE_FORM;
            else if (form != 0 || n_rows != 0) why = "the FORM row is not the first row";
            else form = 1;
        } else if (form == 0) {
            why = "the FORM row is not the first row";
        } else if (strcmp(fld[0], "FAMILY") == 0) {
            if (nf != 3) why = "a FAMILY row has 3 fields";
            else if (*fld[1] == '\0' || strchr(fld[1], ' ') != NULL) why = "the family name is empty or has a space";
            else if (strata_one_conds(f, fld[2]) < 0) why = "a condition cannot be read";
            else {
                rows[n_rows].kind = 1; rows[n_rows].line = ln; rows[n_rows].done = 0;
                rows[n_rows].f1 = fld[1]; rows[n_rows].f2 = fld[2]; rows[n_rows].f3 = NULL;
                ++n_rows;
            }
        } else if (strcmp(fld[0], "SET") == 0) {
            if (nf != 4 && nf != 5) why = "a SET row has 4 or 5 fields";
            else if (!strata_one_name_ok(fld[1])) why = "the switch name is not A-Z, 0-9 and _";
            else if (strata_one_in_csv(early_csv, fld[1])) why = "the engine reads this switch before the profile (the early list)";
            else if (*fld[2] == '\0') why = "the value is empty";
            else if (fld[2][0] == '@' && !strata_one_key_ok(fld[2] + 1)) why = "the fact name after @ cannot be read";
            else if (strata_one_conds(f, fld[3]) < 0) why = "a condition cannot be read";
            else {
                rows[n_rows].kind = 2; rows[n_rows].line = ln; rows[n_rows].done = 0;
                rows[n_rows].f1 = fld[1]; rows[n_rows].f2 = fld[2]; rows[n_rows].f3 = fld[3];
                ++n_rows;
            }
        } else {
            why = "the row kind is not FORM, FAMILY or SET";
        }
        if (why != NULL) {
            fprintf(log, "[one-core] FAULT %s:%d: %s\n", path, ln, why);
            ++bad;
        }
    }
    if (form == 0 && bad == 0) {
        fprintf(log, "[one-core] FAULT %s: no FORM row\n", path);
        ++bad;
    }
    if (bad > 0) {
        fprintf(log, "[one-core] the profile has %d fault(s): nothing is set\n", bad);
        free(rows);
        free(buf);
        return -1;
    }

    /* Pass 2: the family, from the facts of the adapter and of the PC. */
    for (j = 0; j < n_rows; ++j) {
        if (rows[j].kind == 1 && strata_one_conds(f, rows[j].f2) == 1) {
            family = rows[j].f1;
            break;
        }
    }
    strata_one_set(f, "family", family);

    /* Pass 3: for each switch the first row that holds. The user's setting wins over the row. */
    for (j = 0; j < n_rows; ++j) {
        const char* value;
        const char* user;
        int k, decided = 0;
        if (rows[j].kind != 2) continue;
        for (k = 0; k < j; ++k)
            if (rows[k].kind == 2 && rows[k].done && strcmp(rows[k].f1, rows[j].f1) == 0) decided = 1;
        if (decided) continue;
        if (strata_one_conds(f, rows[j].f3) != 1) continue;
        value = rows[j].f2;
        if (value[0] == '@') {
            value = strata_one_get(f, value + 1);
            if (value == NULL || *value == '\0') continue;
        }
        rows[j].done = 1;
        user = getenv(rows[j].f1);
        if (user != NULL) {
            ++n_user;
        } else {
            strata_one_setenv(rows[j].f1, value);
            ++n_set;
        }
        fprintf(log, "[one-core] {\"v\":1,\"tp\":\"SET\",\"name\":\"%s\",\"value\":\"", rows[j].f1);
        strata_one_json(log, user != NULL ? user : value);
        fprintf(log, "\",\"src\":\"%s\",\"line\":%d}\n", user != NULL ? "user" : "profile", rows[j].line);
    }
    for (j = 0; j < n_rows; ++j) {
        int k, first = 1, any = 0;
        if (rows[j].kind != 2) continue;
        for (k = 0; k < n_rows; ++k) {
            if (rows[k].kind != 2 || strcmp(rows[k].f1, rows[j].f1) != 0) continue;
            if (k < j) first = 0;
            if (rows[k].done) any = 1;
        }
        if (first && !any) ++n_nomatch;
    }
    r = 0;
    for (j = 0; j < n_rows; ++j)
        if (rows[j].kind == 2) ++r;
    fprintf(log, "[one-core] {\"v\":1,\"tp\":\"RESOLVE\",\"engine\":\"");
    fact = strata_one_get(f, "engine");
    strata_one_json(log, fact != NULL ? fact : "-");
    fprintf(log, "\",\"family\":\"");
    strata_one_json(log, family);
    fprintf(log, "\",\"pc\":\"");
    fact = strata_one_get(f, "pc.pc_key");
    strata_one_json(log, fact != NULL ? fact : "-");
    fprintf(log, "\",\"profile\":\"");
    strata_one_json(log, path);
    fprintf(log, "\",\"fnv\":\"%016llx\",\"rows\":%d,\"set\":%d,\"user\":%d,\"nomatch\":%d}\n", fnv, r, n_set, n_user, n_nomatch);
    fflush(log);
    free(rows);
    free(buf);
    return 0;
}

#endif /* STRATA_ONE_CORE_HPP */
