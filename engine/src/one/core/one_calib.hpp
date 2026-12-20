/* core/one_calib.hpp - one/core5: three-file fact & calibration loader (PC, Model, Pair). Host-only C11 + C++17.
 * Zero model names, zero PC numbers, zero switch literals (SR 7). Compiles cleanly with gcc -std=c11 -Wc++-compat.
 */
#ifndef STRATA_ONE_CALIB_HPP
#define STRATA_ONE_CALIB_HPP

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct strata_oc_kv {
    char* k;
    char* v;
} strata_oc_kv;

typedef struct strata_oc_facts {
    strata_oc_kv* a;
    int n;
    int cap;
} strata_oc_facts;

static inline void* strata_oc_mem(void* old_p, size_t bytes) {
    void* p = realloc(old_p, bytes > 0 ? bytes : 1);
    if (p == NULL) {
        fprintf(stderr, "[one-fault] out of memory\n");
        exit(2);
    }
    return p;
}

static inline char* strata_oc_dup(const char* s, size_t n) {
    char* p = (char*) strata_oc_mem(NULL, n + 1);
    if (n > 0) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static inline void strata_oc_facts_init(strata_oc_facts* f) {
    f->a = NULL;
    f->n = 0;
    f->cap = 0;
}

static inline void strata_oc_facts_free(strata_oc_facts* f) {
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

static inline const char* strata_oc_get(const strata_oc_facts* f, const char* k) {
    int i;
    for (i = 0; i < f->n; ++i) {
        if (strcmp(f->a[i].k, k) == 0) return f->a[i].v;
    }
    return NULL;
}

static inline void strata_oc_set(strata_oc_facts* f, const char* k, const char* v) {
    int i;
    for (i = 0; i < f->n; ++i) {
        if (strcmp(f->a[i].k, k) == 0) {
            free(f->a[i].v);
            f->a[i].v = strata_oc_dup(v, strlen(v));
            return;
        }
    }
    if (f->n == f->cap) {
        f->cap = f->cap > 0 ? 2 * f->cap : 64;
        f->a = (strata_oc_kv*) strata_oc_mem(f->a, (size_t) f->cap * sizeof(strata_oc_kv));
    }
    f->a[f->n].k = strata_oc_dup(k, strlen(k));
    f->a[f->n].v = strata_oc_dup(v, strlen(v));
    ++f->n;
}

static inline void strata_oc_set_if_absent(strata_oc_facts* f, const char* k, const char* v) {
    if (strata_oc_get(f, k) == NULL) strata_oc_set(f, k, v);
}

static inline void strata_oc_set_ll(strata_oc_facts* f, const char* k, long long v) {
    char b[32];
    snprintf(b, sizeof(b), "%lld", v);
    strata_oc_set(f, k, b);
}

static inline void strata_oc_set_dbl(strata_oc_facts* f, const char* k, double v) {
    char b[48];
    snprintf(b, sizeof(b), "%.6g", v);
    strata_oc_set(f, k, b);
}

static inline int strata_oc_parse_dbl(const char* s, double* out) {
    char* end = NULL;
    double v;
    if (s == NULL || *s == '\0') return 0;
    v = strtod(s, &end);
    if (end == s || *end != '\0' || !isfinite(v)) return 0;
    *out = v;
    return 1;
}

static inline int strata_oc_get_dbl(const strata_oc_facts* f, const char* k, double* out) {
    const char* s = strata_oc_get(f, k);
    return strata_oc_parse_dbl(s, out);
}

/* Return active drafter kind from fact "m.drafter.kind", or NULL when absent, empty, "none", or "off". */
static inline const char* strata_oc_active_drafter_kind(const strata_oc_facts* f) {
    const char* dk = f != NULL ? strata_oc_get(f, "m.drafter.kind") : NULL;
    if (dk == NULL || *dk == '\0' || strcmp(dk, "none") == 0 || strcmp(dk, "off") == 0) return NULL;
    return dk;
}

/* Read "<key>.<kind>" first when active drafter kind is set, else plain "<key>".
 * Sets used_key (when non-NULL) to the winning key name (or "<key>" if neither exists).
 * Returns 1 if valid double (*out set), -1 if present in f but invalid double, 0 if absent. */
static inline int strata_oc_get_dbl_for_drafter(const strata_oc_facts* f, const char* key, double* out,
                                                char* used_key, size_t used_cap) {
    const char* dk = strata_oc_active_drafter_kind(f);
    const char* raw = NULL;
    const char* chosen = key;
    char kbuf[128];
    if (f == NULL || key == NULL) {
        if (used_key != NULL && used_cap > 0) used_key[0] = '\0';
        return 0;
    }
    if (dk != NULL) {
        const size_t kl = strlen(key);
        const size_t dl = strlen(dk);
        if (kl + 1 + dl < sizeof(kbuf)) {
            memcpy(kbuf, key, kl);
            kbuf[kl] = '.';
            memcpy(kbuf + kl + 1, dk, dl + 1);
            raw = strata_oc_get(f, kbuf);
            if (raw != NULL) chosen = kbuf;
        }
    }
    if (raw == NULL) {
        raw = strata_oc_get(f, key);
        chosen = key;
    }
    if (used_key != NULL && used_cap > 0) {
        size_t cl = strlen(chosen);
        if (cl >= used_cap) cl = used_cap - 1;
        memcpy(used_key, chosen, cl);
        used_key[cl] = '\0';
    }
    if (raw == NULL) return 0;
    return strata_oc_parse_dbl(raw, out) ? 1 : -1;
}

static inline char* strata_oc_read_file(const char* path, size_t* n_out) {
    FILE* fp = fopen(path, "rb");
    char* buf;
    long sz;
    size_t got;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0 || (sz = ftell(fp)) < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    buf = (char*) strata_oc_mem(NULL, (size_t) sz + 1);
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

static inline int strata_oc_next_line(char* buf, size_t n, size_t* pos, char** line) {
    size_t a = *pos;
    size_t b;
    if (a >= n) return 0;
    b = a;
    while (b < n && buf[b] != '\n') ++b;
    *pos = (b < n) ? b + 1 : b;
    buf[b] = '\0';
    if (b > a && buf[b - 1] == '\r') buf[b - 1] = '\0';
    *line = buf + a;
    return 1;
}

static inline char* strata_oc_trim(char* s) {
    size_t n;
    while (*s != '\0' && (*s == ' ' || *s == '\t')) ++s;
    n = strlen(s);
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t')) {
        s[n - 1] = '\0';
        --n;
    }
    return s;
}

/* Load flat "key value" file into facts. Keys starting with keep_prefix (optional) are not re-prefixed.
 * Returns loaded count, or -1 if file unreadable. */
static inline int strata_oc_load_kv(strata_oc_facts* f, const char* path, const char* prefix, const char* keep_prefix) {
    size_t n = 0;
    size_t pos = 0;
    size_t pn = strlen(prefix);
    size_t kn = keep_prefix != NULL ? strlen(keep_prefix) : 0;
    int count = 0;
    char* line = NULL;
    char* buf = strata_oc_read_file(path, &n);
    if (buf == NULL) return -1;
    while (strata_oc_next_line(buf, n, &pos, &line)) {
        char* s = strata_oc_trim(line);
        char* sep;
        char* val;
        char* full_k;
        size_t kl;
        int already;
        if (*s == '\0' || *s == '#') continue;
        sep = s;
        while (*sep != '\0' && *sep != ' ' && *sep != '\t') ++sep;
        if (*sep == '\0') continue;
        *sep = '\0';
        val = strata_oc_trim(sep + 1);
        kl = strlen(s);
        already = (pn > 0 && strncmp(s, prefix, pn) == 0) || (kn > 0 && strncmp(s, keep_prefix, kn) == 0);
        if (already) {
            strata_oc_set(f, s, val);
        } else {
            full_k = (char*) strata_oc_mem(NULL, pn + kl + 1);
            memcpy(full_k, prefix, pn);
            memcpy(full_k + pn, s, kl + 1);
            strata_oc_set(f, full_k, val);
            free(full_k);
        }
        ++count;
    }
    free(buf);
    return count;
}

/* Align legacy pc.machine.* keys with canonical pc.mem.* / pc.gpu.* keys (REVC-1.md:123). */
static inline void strata_oc_normalize_pc(strata_oc_facts* f) {
    static const char* const kMap[][2] = {
        { "pc.machine.memory.total_gb",     "pc.mem.total_gb" },
        { "pc.machine.memory.available_gb", "pc.mem.avail_gb" },
        { "pc.machine.memory.thp",          "pc.mem.thp" },
        { "pc.machine.gpus.0.name",         "pc.gpu.name" },
        { "pc.machine.gpus.0.vram_mib",     "pc.gpu.vram_mib" },
        { "pc.machine.gpus.0.sm_cc",        "pc.gpu.sm_cc" },
        { "pc.machine.gpus.0.sm_count",     "pc.gpu.sm_count" },
        { "pc.machine.gpus.0.smem_per_sm_b","pc.gpu.smem_per_sm_b" },
        { "pc.mem.total_gb",                "pc.machine.memory.total_gb" },
        { "pc.mem.avail_gb",                "pc.machine.memory.available_gb" },
        { "pc.mem.thp",                     "pc.machine.memory.thp" },
    };
    size_t i;
    for (i = 0; i < sizeof(kMap) / sizeof(kMap[0]); ++i) {
        const char* src = strata_oc_get(f, kMap[i][0]);
        if (src != NULL) strata_oc_set_if_absent(f, kMap[i][1], src);
    }
}

/* Load the 3 data files (all optional; missing non-NULL path is a fault returning -1). */
static inline int strata_oc_load_three(strata_oc_facts* f,
                                       const char* pc_path,
                                       const char* model_path,
                                       const char* pair_path,
                                       FILE* log) {
    int rc = 0;
    if (pc_path != NULL && *pc_path != '\0') {
        if (strata_oc_load_kv(f, pc_path, "pc.", "owner.") < 0) {
            if (log != NULL) fprintf(log, "[one-fault] cannot read pc file: %s\n", pc_path);
            rc = -1;
        } else {
            strata_oc_normalize_pc(f);
        }
    }
    if (model_path != NULL && *model_path != '\0') {
        if (strata_oc_load_kv(f, model_path, "m.", "m.") < 0) {
            if (log != NULL) fprintf(log, "[one-fault] cannot read model file: %s\n", model_path);
            rc = -1;
        }
    }
    if (pair_path != NULL && *pair_path != '\0') {
        if (strata_oc_load_kv(f, pair_path, "pair.", "pair.") < 0) {
            if (log != NULL) fprintf(log, "[one-fault] cannot read pair file: %s\n", pair_path);
            rc = -1;
        }
    }
    return rc;
}

#ifdef __cplusplus
}
#endif

#endif /* STRATA_ONE_CALIB_HPP */
