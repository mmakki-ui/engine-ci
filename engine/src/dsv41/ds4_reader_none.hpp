/* dsv41/ds4_reader_none.hpp - the INERT reader handle of one_reader.hpp (D-LOOP; made by DS-REV-FIX, 14 Dec 2026; moved from one/core/ to the DeepSeek folder by U-CORE-HOOKS, 15 Dec 2026). ASD-STE100.
 * Why here: only DeepSeek loads its own model files before the core starts (ds4_one_seam.hpp). Inkling2 and Qwen4 open the model through the core reader, so a core file for this stub is in 1 of 3 lists (R2 of ONE.sh).
 * It goes away when DeepSeek reads its files through the core reader.
 * For a family whose model reads its own files before the core starts. Host code only. Compiles as C11 and as C++17.
 * A file of its own: each translation unit that includes one_reader.hpp keeps the same text (the old binaries of the other families).
 * Holds no engine type, no model name, no model constant, no PC constant and no switch name (STANDING-RULES 7).
 *
 *   strata_rd_open_none(path, out): names the container of `path`, holds 0 tensors and closes nothing. meta, at and find give NULL;
 *   read gives -1: a later core read through it is an error and no crash. 0: ok. -1: a NULL.
 */
#ifndef STRATA_DS4_READER_NONE_HPP
#define STRATA_DS4_READER_NONE_HPP

#include "../one/core/one_reader.hpp"

static inline int strata_rd_none_count(const strata_reader* r) { (void) r; return 0; }
static inline const char* strata_rd_none_meta(const strata_reader* r, const char* key) { (void) r; (void) key; return NULL; }
static inline const strata_rd_tensor* strata_rd_none_at(const strata_reader* r, int i) { (void) r; (void) i; return NULL; }
static inline const strata_rd_tensor* strata_rd_none_find(const strata_reader* r, const char* name) { (void) r; (void) name; return NULL; }
static inline int strata_rd_none_read(const strata_reader* r, const strata_rd_tensor* t, uint64_t skip, void* dst, uint64_t bytes) {
    (void) r; (void) t; (void) skip; (void) dst; (void) bytes;
    return -1;
}
static inline void strata_rd_none_close(strata_reader* r) { (void) r; }
static inline int strata_rd_open_none(const char* path, strata_reader* out) {
    if (path == NULL || out == NULL) return -1;
    memset(out, 0, sizeof(*out));
    out->container = strata_rd_container_of(path);
    out->meta = &strata_rd_none_meta;
    out->count = &strata_rd_none_count;
    out->at = &strata_rd_none_at;
    out->find = &strata_rd_none_find;
    out->read = &strata_rd_none_read;
    out->close = &strata_rd_none_close;
    return 0;
}

#endif /* STRATA_DS4_READER_NONE_HPP */
