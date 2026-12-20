/* core/one_reader.hpp - one/core3: the shared tensor reader interface and safetensors adapter (step D1, 28 Nov 2026).
 * The SAME bytes are in the Inkling2 tree and in the DeepSeek tree. Host code only. Compiles as C11 and as C++17.
 * Holds no engine type, no model name, no model constant, no PC constant and no switch name (STANDING-RULES 7).
 *
 * Interface (DRAFTERS-DESIGN.md section 2.4):
 *   strata_rd_tensor  name, ndim (0..4), shape[4], fmt (core/format_registry.hpp id), off (byte offset in file), bytes.
 *   strata_reader     container ("strata" / "gguf" / "safetensors"), meta(r, key), count(r), at(r, i), find(r, name),
 *                     read(r, tensor, skip, dst, bytes), close(r), self.
 * Adapter provided in step D1:
 *   strata_rd_open_safetensors(path, out, why, nwhy) -> 0 on success, -1 on failure (why holds the reason).
 *     Validates: 8-byte LE header length (2 .. 64 MiB), JSON object header, known dtype (F32, BF16, F16, I8, U8),
 *     ndim <= 4, non-negative shape, data_offsets [a, b] matching elems * dtype_bytes, contiguous non-overlapping
 *     ranges starting at 8 + header_len and ending at file_bytes.
 */
#ifndef STRATA_ONE_READER_HPP
#define STRATA_ONE_READER_HPP

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STRATA_RD_MAX_DIM 4
#define STRATA_RD_MAX_HDR (64ULL << 20)

/* Format ids matching core/format_registry.hpp (FmtId) plus raw byte dtypes for safetensors quantized parts. */
enum {
    STRATA_RD_FMT_UNKNOWN  = -1,
    STRATA_RD_FMT_S1_25    = 0,
    STRATA_RD_FMT_S1_5     = 1,
    STRATA_RD_FMT_S2_K     = 2,
    STRATA_RD_FMT_S3_K     = 3,
    STRATA_RD_FMT_S4_K     = 4,
    STRATA_RD_FMT_S5_K     = 5,
    STRATA_RD_FMT_S6_K     = 6,
    STRATA_RD_FMT_S8_K     = 8,
    STRATA_RD_FMT_SF4      = 15,
    STRATA_RD_FMT_MX8      = 16,
    STRATA_RD_FMT_GGUF_RAW = 20,
    STRATA_RD_FMT_Q8_ROW   = 100,
    STRATA_RD_FMT_F32      = 101,
    STRATA_RD_FMT_BF16     = 102,
    STRATA_RD_FMT_F16      = 103,
    STRATA_RD_FMT_I8       = 104,
    STRATA_RD_FMT_U8       = 105
};

typedef struct strata_rd_tensor {
    const char* name;
    int ndim;
    int64_t shape[STRATA_RD_MAX_DIM];
    int fmt;
    uint64_t off;
    uint64_t bytes;
} strata_rd_tensor;

typedef struct strata_reader {
    const char* container;
    const char* (*meta)(const struct strata_reader*, const char* key);
    int (*count)(const struct strata_reader*);
    const strata_rd_tensor* (*at)(const struct strata_reader*, int i);
    const strata_rd_tensor* (*find)(const struct strata_reader*, const char* name);
    int (*read)(const struct strata_reader*, const strata_rd_tensor*, uint64_t skip, void* dst, uint64_t bytes);
    void (*close)(struct strata_reader*);
    void* self;
} strata_reader;

static inline int strata_rd_dtype_fmt(const char* dt) {
    if (dt == NULL) return STRATA_RD_FMT_UNKNOWN;
    if (strcmp(dt, "F32") == 0) return STRATA_RD_FMT_F32;
    if (strcmp(dt, "BF16") == 0) return STRATA_RD_FMT_BF16;
    if (strcmp(dt, "F16") == 0) return STRATA_RD_FMT_F16;
    if (strcmp(dt, "I8") == 0) return STRATA_RD_FMT_I8;
    if (strcmp(dt, "U8") == 0) return STRATA_RD_FMT_U8;
    return STRATA_RD_FMT_UNKNOWN;
}

static inline int strata_rd_fmt_bytes(int fmt) {
    if (fmt == STRATA_RD_FMT_F32) return 4;
    if (fmt == STRATA_RD_FMT_BF16 || fmt == STRATA_RD_FMT_F16) return 2;
    if (fmt == STRATA_RD_FMT_I8 || fmt == STRATA_RD_FMT_U8) return 1;
    return 0;
}

static inline const char* strata_rd_container_of(const char* path) {
    size_t n;
    if (path == NULL) return "unknown";
    n = strlen(path);
    if (n >= 12 && strcmp(path + n - 12, ".safetensors") == 0) return "safetensors";
    if (n >= 5 && strcmp(path + n - 5, ".gguf") == 0) return "gguf";
    if (n >= 7 && strcmp(path + n - 7, ".strata") == 0) return "strata";
    return "unknown";
}

static inline void strata_rd_why(char* why, size_t nwhy, const char* msg) {
    if (why != NULL && nwhy > 0) snprintf(why, nwhy, "%s", msg != NULL ? msg : "");
}

static inline int strata_rd_seek64(FILE* fp, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(fp, (__int64) off, SEEK_SET) == 0 ? 0 : -1;
#else
    return fseeko(fp, (off_t) off, SEEK_SET) == 0 ? 0 : -1;
#endif
}

static inline int strata_rd_fsize64(FILE* fp, uint64_t* out) {
#if defined(_WIN32)
    __int64 sz;
    if (_fseeki64(fp, 0, SEEK_END) != 0) return -1;
    sz = _ftelli64(fp);
    if (sz < 0) return -1;
    *out = (uint64_t) sz;
    return 0;
#else
    off_t sz;
    if (fseeko(fp, 0, SEEK_END) != 0) return -1;
    sz = ftello(fp);
    if (sz < 0) return -1;
    *out = (uint64_t) sz;
    return 0;
#endif
}

/* ---- minimal JSON scanner for safetensors headers ---- */
typedef struct strata_rd_jp {
    const char* s;
    size_t n;
    size_t i;
} strata_rd_jp;

static inline void strata_rd_jws(strata_rd_jp* p) {
    while (p->i < p->n) {
        const char c = p->s[p->i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++p->i;
        else break;
    }
}

static inline int strata_rd_jchr(strata_rd_jp* p, char want) {
    strata_rd_jws(p);
    if (p->i < p->n && p->s[p->i] == want) { ++p->i; return 1; }
    return 0;
}

static inline char* strata_rd_jstr(strata_rd_jp* p) {
    size_t cap = 32, len = 0;
    char* out;
    strata_rd_jws(p);
    if (p->i >= p->n || p->s[p->i] != '"') return NULL;
    ++p->i;
    out = (char*) malloc(cap);
    if (out == NULL) return NULL;
    while (p->i < p->n) {
        char c = p->s[p->i++];
        if (c == '"') { out[len] = '\0'; return out; }
        if (c == '\\') {
            if (p->i >= p->n) { free(out); return NULL; }
            c = p->s[p->i++];
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            else if (c == 'b') c = '\b';
            else if (c == 'f') c = '\f';
            else if (c == 'u') {
                unsigned int u = 0;
                int k;
                if (p->i + 4 > p->n) { free(out); return NULL; }
                for (k = 0; k < 4; ++k) {
                    const char h = p->s[p->i++];
                    u <<= 4;
                    if (h >= '0' && h <= '9') u |= (unsigned int) (h - '0');
                    else if (h >= 'a' && h <= 'f') u |= (unsigned int) (h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') u |= (unsigned int) (h - 'A' + 10);
                    else { free(out); return NULL; }
                }
                c = (u < 128u) ? (char) u : '?';
            } else if (c != '"' && c != '\\' && c != '/') {
                free(out);
                return NULL;
            }
        }
        if (len + 2 > cap) {
            char* nb;
            cap *= 2;
            nb = (char*) realloc(out, cap);
            if (nb == NULL) { free(out); return NULL; }
            out = nb;
        }
        out[len++] = c;
    }
    free(out);
    return NULL;
}

static inline int strata_rd_ji64(strata_rd_jp* p, int64_t* out) {
    int neg = 0;
    uint64_t v = 0;
    int digits = 0;
    strata_rd_jws(p);
    if (p->i < p->n && p->s[p->i] == '-') { neg = 1; ++p->i; }
    while (p->i < p->n && p->s[p->i] >= '0' && p->s[p->i] <= '9') {
        const uint64_t d = (uint64_t) (p->s[p->i] - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return -1;
        v = v * 10ULL + d;
        ++p->i;
        ++digits;
    }
    if (digits == 0) return -1;
    if (neg) {
        if (v > 9223372036854775808ULL) return -1;
        *out = -(int64_t) v;
    } else {
        if (v > 9223372036854775807ULL) return -1;
        *out = (int64_t) v;
    }
    return 0;
}

static inline int strata_rd_jskip(strata_rd_jp* p, int depth) {
    char c;
    if (depth > 32) return -1;
    strata_rd_jws(p);
    if (p->i >= p->n) return -1;
    c = p->s[p->i];
    if (c == '"') {
        char* s = strata_rd_jstr(p);
        if (s == NULL) return -1;
        free(s);
        return 0;
    }
    if (c == '{') {
        ++p->i;
        if (strata_rd_jchr(p, '}')) return 0;
        for (;;) {
            char* k = strata_rd_jstr(p);
            if (k == NULL) return -1;
            free(k);
            if (!strata_rd_jchr(p, ':') || strata_rd_jskip(p, depth + 1) != 0) return -1;
            if (strata_rd_jchr(p, ',')) continue;
            if (strata_rd_jchr(p, '}')) return 0;
            return -1;
        }
    }
    if (c == '[') {
        ++p->i;
        if (strata_rd_jchr(p, ']')) return 0;
        for (;;) {
            if (strata_rd_jskip(p, depth + 1) != 0) return -1;
            if (strata_rd_jchr(p, ',')) continue;
            if (strata_rd_jchr(p, ']')) return 0;
            return -1;
        }
    }
    if (c == 't' && p->i + 4 <= p->n && memcmp(p->s + p->i, "true", 4) == 0) { p->i += 4; return 0; }
    if (c == 'f' && p->i + 5 <= p->n && memcmp(p->s + p->i, "false", 5) == 0) { p->i += 5; return 0; }
    if (c == 'n' && p->i + 4 <= p->n && memcmp(p->s + p->i, "null", 4) == 0) { p->i += 4; return 0; }
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (c == '-') ++p->i;
        if (p->i >= p->n || p->s[p->i] < '0' || p->s[p->i] > '9') return -1;
        while (p->i < p->n && p->s[p->i] >= '0' && p->s[p->i] <= '9') ++p->i;
        if (p->i < p->n && p->s[p->i] == '.') {
            ++p->i;
            if (p->i >= p->n || p->s[p->i] < '0' || p->s[p->i] > '9') return -1;
            while (p->i < p->n && p->s[p->i] >= '0' && p->s[p->i] <= '9') ++p->i;
        }
        if (p->i < p->n && (p->s[p->i] == 'e' || p->s[p->i] == 'E')) {
            ++p->i;
            if (p->i < p->n && (p->s[p->i] == '+' || p->s[p->i] == '-')) ++p->i;
            if (p->i >= p->n || p->s[p->i] < '0' || p->s[p->i] > '9') return -1;
            while (p->i < p->n && p->s[p->i] >= '0' && p->s[p->i] <= '9') ++p->i;
        }
        return 0;
    }
    return -1;
}

/* ---- safetensors reader state ---- */
typedef struct strata_rd_kv { char* k; char* v; } strata_rd_kv;

typedef struct strata_rd_st {
    char* path;
    uint64_t file_bytes;
    uint64_t data_base;
    strata_rd_kv* meta;
    int n_meta;
    int cap_meta;
    strata_rd_tensor* t;
    char** names;
    int n_t;
    int cap_t;
} strata_rd_st;

static inline void strata_rd_st_free(strata_rd_st* st) {
    int i;
    if (st == NULL) return;
    free(st->path);
    for (i = 0; i < st->n_meta; ++i) { free(st->meta[i].k); free(st->meta[i].v); }
    free(st->meta);
    for (i = 0; i < st->n_t; ++i) free(st->names[i]);
    free(st->names);
    free(st->t);
    free(st);
}

static inline const char* strata_rd_st_meta(const strata_reader* r, const char* key) {
    const strata_rd_st* st;
    int i;
    if (r == NULL || r->self == NULL || key == NULL) return NULL;
    st = (const strata_rd_st*) r->self;
    for (i = 0; i < st->n_meta; ++i)
        if (strcmp(st->meta[i].k, key) == 0) return st->meta[i].v;
    return NULL;
}

static inline int strata_rd_st_count(const strata_reader* r) {
    if (r == NULL || r->self == NULL) return 0;
    return ((const strata_rd_st*) r->self)->n_t;
}

static inline const strata_rd_tensor* strata_rd_st_at(const strata_reader* r, int i) {
    const strata_rd_st* st;
    if (r == NULL || r->self == NULL) return NULL;
    st = (const strata_rd_st*) r->self;
    return (i >= 0 && i < st->n_t) ? &st->t[i] : NULL;
}

static inline const strata_rd_tensor* strata_rd_st_find(const strata_reader* r, const char* name) {
    const strata_rd_st* st;
    int i;
    if (r == NULL || r->self == NULL || name == NULL) return NULL;
    st = (const strata_rd_st*) r->self;
    for (i = 0; i < st->n_t; ++i)
        if (strcmp(st->t[i].name, name) == 0) return &st->t[i];
    return NULL;
}

static inline int strata_rd_st_read(const strata_reader* r, const strata_rd_tensor* t, uint64_t skip, void* dst, uint64_t bytes) {
    const strata_rd_st* st;
    FILE* fp;
    int ok;
    if (r == NULL || r->self == NULL || t == NULL || dst == NULL) return -1;
    if (skip > t->bytes || bytes > t->bytes - skip) return -1;
    if (bytes == 0) return 0;
    st = (const strata_rd_st*) r->self;
    fp = fopen(st->path, "rb");
    if (fp == NULL) return -1;
    ok = (strata_rd_seek64(fp, t->off + skip) == 0 && fread(dst, 1, (size_t) bytes, fp) == (size_t) bytes);
    fclose(fp);
    return ok ? 0 : -1;
}

static inline void strata_rd_st_close(strata_reader* r) {
    if (r == NULL) return;
    strata_rd_st_free((strata_rd_st*) r->self);
    memset(r, 0, sizeof(*r));
}

static inline int strata_rd_st_add_meta(strata_rd_st* st, char* k, char* v) {
    if (st->n_meta == st->cap_meta) {
        const int ncap = st->cap_meta > 0 ? 2 * st->cap_meta : 16;
        strata_rd_kv* nb = (strata_rd_kv*) realloc(st->meta, (size_t) ncap * sizeof(strata_rd_kv));
        if (nb == NULL) { free(k); free(v); return -1; }
        st->meta = nb;
        st->cap_meta = ncap;
    }
    st->meta[st->n_meta].k = k;
    st->meta[st->n_meta].v = v;
    ++st->n_meta;
    return 0;
}

static inline int strata_rd_st_add_tensor(strata_rd_st* st, char* name, const strata_rd_tensor* t) {
    if (st->n_t == st->cap_t) {
        const int ncap = st->cap_t > 0 ? 2 * st->cap_t : 64;
        strata_rd_tensor* nt = (strata_rd_tensor*) realloc(st->t, (size_t) ncap * sizeof(strata_rd_tensor));
        char** nn;
        if (nt == NULL) { free(name); return -1; }
        st->t = nt;
        nn = (char**) realloc(st->names, (size_t) ncap * sizeof(char*));
        if (nn == NULL) { free(name); return -1; }
        st->names = nn;
        st->cap_t = ncap;
    }
    st->names[st->n_t] = name;
    st->t[st->n_t] = *t;
    st->t[st->n_t].name = name;
    ++st->n_t;
    return 0;
}

/* Open a safetensors file through the shared reader interface. 0: ok; -1: error (why filled). */
static inline int strata_rd_open_safetensors(const char* path, strata_reader* out, char* why, size_t nwhy) {
    FILE* fp;
    unsigned char h8[8];
    uint64_t hdr_len = 0, file_bytes = 0, at;
    char* js = NULL;
    strata_rd_st* st = NULL;
    strata_rd_jp jp;
    int* ord = NULL;
    int i, j;

    if (out != NULL) memset(out, 0, sizeof(*out));
    if (path == NULL || *path == '\0' || out == NULL) { strata_rd_why(why, nwhy, "empty safetensors path"); return -1; }
    fp = fopen(path, "rb");
    if (fp == NULL) {
        if (why != NULL && nwhy > 0) snprintf(why, nwhy, "cannot open %s", path);
        return -1;
    }
    if (fread(h8, 1, 8, fp) != 8) {
        fclose(fp);
        strata_rd_why(why, nwhy, "not a safetensors file (header length cut)");
        return -1;
    }
    for (i = 0; i < 8; ++i) hdr_len |= ((uint64_t) h8[i]) << (8 * i);
    if (hdr_len < 2 || hdr_len > STRATA_RD_MAX_HDR) {
        fclose(fp);
        strata_rd_why(why, nwhy, "not a safetensors file (header length out of range)");
        return -1;
    }
    js = (char*) malloc((size_t) hdr_len + 1);
    if (js == NULL) { fclose(fp); strata_rd_why(why, nwhy, "out of memory"); return -1; }
    if (fread(js, 1, (size_t) hdr_len, fp) != (size_t) hdr_len || strata_rd_fsize64(fp, &file_bytes) != 0) {
        free(js);
        fclose(fp);
        strata_rd_why(why, nwhy, "not a safetensors file (header truncated)");
        return -1;
    }
    fclose(fp);
    js[hdr_len] = '\0';

    st = (strata_rd_st*) calloc(1, sizeof(strata_rd_st));
    if (st == NULL) { free(js); strata_rd_why(why, nwhy, "out of memory"); return -1; }
    st->path = (char*) malloc(strlen(path) + 1);
    if (st->path == NULL) { free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "out of memory"); return -1; }
    memcpy(st->path, path, strlen(path) + 1);
    st->file_bytes = file_bytes;
    st->data_base = 8ULL + hdr_len;

    jp.s = js;
    jp.n = (size_t) hdr_len;
    jp.i = 0;
    if (!strata_rd_jchr(&jp, '{')) {
        free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "safetensors header is not a JSON object"); return -1;
    }
    if (!strata_rd_jchr(&jp, '}')) {
        for (;;) {
            char* key = strata_rd_jstr(&jp);
            if (key == NULL || !strata_rd_jchr(&jp, ':')) {
                free(key); free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "malformed JSON key in safetensors header"); return -1;
            }
            if (strcmp(key, "__metadata__") == 0) {
                free(key);
                if (!strata_rd_jchr(&jp, '{')) {
                    free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "__metadata__ is not a JSON object"); return -1;
                }
                if (!strata_rd_jchr(&jp, '}')) {
                    for (;;) {
                        char* mk = strata_rd_jstr(&jp);
                        char* mv;
                        if (mk == NULL || !strata_rd_jchr(&jp, ':')) {
                            free(mk); free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "malformed __metadata__ entry"); return -1;
                        }
                        strata_rd_jws(&jp);
                        if (jp.i < jp.n && jp.s[jp.i] == '"') {
                            mv = strata_rd_jstr(&jp);
                            if (mv == NULL || strata_rd_st_add_meta(st, mk, mv) != 0) {
                                free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "bad __metadata__ string"); return -1;
                            }
                        } else {
                            free(mk);
                            if (strata_rd_jskip(&jp, 0) != 0) {
                                free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "bad __metadata__ value"); return -1;
                            }
                        }
                        if (strata_rd_jchr(&jp, ',')) continue;
                        if (strata_rd_jchr(&jp, '}')) break;
                        free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "unterminated __metadata__ object"); return -1;
                    }
                }
            } else {
                strata_rd_tensor t;
                int has_dt = 0, has_sh = 0, has_off = 0, eb;
                int64_t off_a = 0, off_b = 0;
                uint64_t nel = 1ULL;
                memset(&t, 0, sizeof(t));
                t.fmt = STRATA_RD_FMT_UNKNOWN;
                if (!strata_rd_jchr(&jp, '{')) {
                    free(key); free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "tensor entry is not a JSON object"); return -1;
                }
                if (!strata_rd_jchr(&jp, '}')) {
                    for (;;) {
                        char* fk = strata_rd_jstr(&jp);
                        if (fk == NULL || !strata_rd_jchr(&jp, ':')) {
                            free(fk); free(key); free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "malformed tensor field"); return -1;
                        }
                        if (strcmp(fk, "dtype") == 0) {
                            char* dt = strata_rd_jstr(&jp);
                            free(fk);
                            if (dt == NULL) { free(key); free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "bad dtype"); return -1; }
                            t.fmt = strata_rd_dtype_fmt(dt);
                            free(dt);
                            has_dt = 1;
                        } else if (strcmp(fk, "shape") == 0) {
                            free(fk);
                            if (!strata_rd_jchr(&jp, '[')) { free(key); free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "shape is not an array"); return -1; }
                            t.ndim = 0;
                            if (!strata_rd_jchr(&jp, ']')) {
                                for (;;) {
                                    int64_t dim = 0;
                                    if (t.ndim >= STRATA_RD_MAX_DIM || strata_rd_ji64(&jp, &dim) != 0 || dim < 0) {
                                        free(key); free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "bad tensor shape"); return -1;
                                    }
                                    t.shape[t.ndim++] = dim;
                                    if (strata_rd_jchr(&jp, ',')) continue;
                                    if (strata_rd_jchr(&jp, ']')) break;
                                    free(key); free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "unterminated shape"); return -1;
                                }
                            }
                            has_sh = 1;
                        } else if (strcmp(fk, "data_offsets") == 0) {
                            free(fk);
                            if (!strata_rd_jchr(&jp, '[') || strata_rd_ji64(&jp, &off_a) != 0 || !strata_rd_jchr(&jp, ',') ||
                                strata_rd_ji64(&jp, &off_b) != 0 || !strata_rd_jchr(&jp, ']')) {
                                free(key); free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "bad data_offsets"); return -1;
                            }
                            has_off = 1;
                        } else {
                            free(fk);
                            if (strata_rd_jskip(&jp, 0) != 0) {
                                free(key); free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "bad extra tensor field"); return -1;
                            }
                        }
                        if (strata_rd_jchr(&jp, ',')) continue;
                        if (strata_rd_jchr(&jp, '}')) break;
                        free(key); free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "unterminated tensor object"); return -1;
                    }
                }
                eb = strata_rd_fmt_bytes(t.fmt);
                if (!has_dt || !has_sh || !has_off || eb == 0) {
                    if (why != NULL && nwhy > 0) snprintf(why, nwhy, "tensor %s has missing fields or unknown dtype", key);
                    free(key); free(js); strata_rd_st_free(st); return -1;
                }
                for (i = 0; i < t.ndim; ++i) {
                    const uint64_t d = (uint64_t) t.shape[i];
                    if (d > 0 && nel > UINT64_MAX / d) {
                        free(key); free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "tensor shape overflow"); return -1;
                    }
                    nel *= d;
                }
                if (off_a < 0 || off_b < off_a || nel > UINT64_MAX / (uint64_t) eb ||
                    (uint64_t) (off_b - off_a) != nel * (uint64_t) eb) {
                    if (why != NULL && nwhy > 0) snprintf(why, nwhy, "byte range of %s does not agree with its shape", key);
                    free(key); free(js); strata_rd_st_free(st); return -1;
                }
                t.off = st->data_base + (uint64_t) off_a;
                t.bytes = (uint64_t) (off_b - off_a);
                if (strata_rd_st_add_tensor(st, key, &t) != 0) {
                    free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "out of memory"); return -1;
                }
            }
            if (strata_rd_jchr(&jp, ',')) continue;
            if (strata_rd_jchr(&jp, '}')) break;
            free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "unterminated safetensors header"); return -1;
        }
    }
    strata_rd_jws(&jp);
    if (jp.i != jp.n) {
        free(js); strata_rd_st_free(st); strata_rd_why(why, nwhy, "trailing data in safetensors header"); return -1;
    }
    free(js);

    /* Validate contiguous, non-overlapping byte ranges ending at file_bytes (same check as ink_df2_st.h:113-122). */
    if (st->n_t > 0) {
        ord = (int*) malloc((size_t) st->n_t * sizeof(int));
        if (ord == NULL) { strata_rd_st_free(st); strata_rd_why(why, nwhy, "out of memory"); return -1; }
        for (i = 0; i < st->n_t; ++i) ord[i] = i;
        for (i = 1; i < st->n_t; ++i) {
            const int cur = ord[i];
            j = i - 1;
            while (j >= 0 && st->t[ord[j]].off > st->t[cur].off) { ord[j + 1] = ord[j]; --j; }
            ord[j + 1] = cur;
        }
    }
    at = st->data_base;
    for (i = 0; i < st->n_t; ++i) {
        const strata_rd_tensor* ti = &st->t[ord[i]];
        if (ti->off != at) {
            if (why != NULL && nwhy > 0) snprintf(why, nwhy, "hole or overlap before %s", ti->name);
            free(ord); strata_rd_st_free(st); return -1;
        }
        at += ti->bytes;
    }
    free(ord);
    if (at != st->file_bytes) {
        if (why != NULL && nwhy > 0) snprintf(why, nwhy, "data ends at %llu but file has %llu bytes",
                                              (unsigned long long) at, (unsigned long long) st->file_bytes);
        strata_rd_st_free(st); return -1;
    }

    out->container = "safetensors";
    out->meta = strata_rd_st_meta;
    out->count = strata_rd_st_count;
    out->at = strata_rd_st_at;
    out->find = strata_rd_st_find;
    out->read = strata_rd_st_read;
    out->close = strata_rd_st_close;
    out->self = st;
    return 0;
}

#endif /* STRATA_ONE_READER_HPP */
