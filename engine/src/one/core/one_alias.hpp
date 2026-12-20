/* core/one_alias.hpp - one/wp2: the alias table of the one engine (WP2, 29 Nov 2026). ASD-STE100.
 * Frozen name and signature of plan 2.1: strata_one_alias_apply(alias_path, binary_tag, log). Header-only, C and C++ (see one_state.hpp).
 * The table is a DATA file (data/one/one-alias.txt, owner WP0). Form "one-alias-1", fields divided by "|", "#" starts a comment line:
 *   FORM|one-alias-1                                     the first row
 *   ALIAS|<one name>|<old name>|<value map>|<binary tag> the one name and one old name of the same switch
 *   KIND|<id>|<containers>|<needs_file 0/1>|<supported 0/1>|<refuse text>   a drafter kind as data (e.g. the kind "mtp-q4")
 *   ONE|<one name>|<value form>|<binary tag>             a one name with NO old name (AL1, ruling 5 Dec (d)). 4 fields.
 *       The parser checks the name (A-Z, 0-9, _; the prefix STRATA_ONE_ and a non-empty suffix), the value form (not empty; a record, not compared) and the tag (by format: * or a-z, 0-9, _; the core holds no binary name).
 *       It notes the name as read (strata_one_read_note) and writes nothing. The reader of the switch checks the value (a bad value exits 2).
 *       A bad ONE row is a fault: exit 2. An old binary refuses the row with exit 2 ("unknown row type"): that is the safe side. FORM stays one-alias-1.
 * Binary tag: ink, ds4 or *. A row of another binary is skipped. A NULL binary_tag takes every row.
 * Value map: "*" the same text. Or pairs "a>b,c>d" (the one value a is the old value b). "x>-": the one value x has no old value
 *   (nothing is written, nothing is compared). The map "-" alone: a record row, any value, nothing is written or compared. A one value that is not in the map is a fault. A map that starts with "check:" is
 *   check only: the pair is compared when both names are set, and nothing is written. A map (after "check:") that starts with "list:"
 *   takes a comma-separated list of values in priority order: each non-empty item must map cleanly, at most one distinct old value is produced (or "-"), and conflicting outputs are a fault.
 * Rule of each row:
 *   the one name is set (environment or core overlay):
 *       the old name is set with another value than the mapped one -> fault (the name conflict), exit 2.
 *       the old name is unset -> the old name gets the mapped value (core overlay: strata_one_setenv).
 *   the one name is unset and the old name is set -> the one name gets the unmapped value (the pair is then equal for the readers).
 * All rows are read and all conflicts are found first. A fault: one "[one-fault]" line each, nothing is set, the return is 2.
 * A second call with the same environment changes nothing. Records: "[one-core] " + one ALIAS object for each write.
 * Registry (LEVPORT): each row of this binary notes both names in the registry of read keys (core/one_state.hpp): the strict reader rule counts them as read.
 * It needs core/one_core.hpp and core/one_state.hpp. */
#ifndef STRATA_ONE_ALIAS_HPP
#define STRATA_ONE_ALIAS_HPP

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__)
#include <unistd.h>
#endif
#include "one_core.hpp"
#include "one_state.hpp"

#define STRATA_ONE_ALIAS_FORM "one-alias-1"

/* The map of one value. 1: mapped (out is set). 0: "-" (no old value). -1: the value is not in the map.
 * forward 1: one value -> old value. forward 0: old value -> one value. The prefix "check:" is cut by the caller.
 * A pair "a>>b" is forward only: the one value a is the old value b, but the old value b does not give a back (forward 0 skips it).
 * forward 2: as 0, but the forward-only pairs count too (a read of what an old value would mean: the prefetch conflict check). */
STRATA_ONE_FN int strata_one_alias_map(const char* map, const char* val, int forward, char* out, size_t cap) {
    const char* a;
    const int fwd = forward == 1;
    if (strncmp(map, "list:", 5) == 0) {
        const char* submap = map + 5;
        if (fwd) {
            const char* p = val;
            int has_out = 0;
            if (*p == '\0') return -1;
            if (cap > 0) out[0] = '\0';
            for (;;) {
                const char* c = strchr(p, ',');
                const size_t n = c != NULL ? (size_t) (c - p) : strlen(p);
                char tok[96], tmp[160];
                int m;
                if (n == 0 || n >= sizeof tok) return -1;
                memcpy(tok, p, n);
                tok[n] = '\0';
                m = strata_one_alias_map(submap, tok, 1, tmp, sizeof tmp);
                if (m < 0) return -1;
                if (m == 1) {
                    if (has_out && strcmp(out, tmp) != 0) return -1;
                    if (!has_out) { strata_one_st_copy(out, cap, tmp); has_out = 1; }
                }
                if (c == NULL) return has_out ? 1 : 0;
                p = c + 1;
            }
        }
        map = submap;
    }
    a = map;
    if (strcmp(map, "*") == 0) { strata_one_st_copy(out, cap, val); return 1; }
    if (strcmp(map, "-") == 0) return 0;   /* a record row: the pair is named, the values are not compared */
    for (;;) {
        const char* b = a;
        const char* gt = NULL;
        while (*b != '\0' && *b != ',') { if (*b == '>' && gt == NULL) gt = b; ++b; }
        if (gt != NULL) {
            const int once = gt + 1 < b && gt[1] == '>';   /* a>>b: forward only */
            const char* l = a;
            const char* r = gt + 1 + once;
            const size_t ln = (size_t) (gt - a), rn = (size_t) (b - r);
            const char* from = fwd ? l : r;
            const size_t fn = fwd ? ln : rn;
            const char* to = fwd ? r : l;
            const size_t tn = fwd ? rn : ln;
            if (!(once && forward == 0) && fn == strlen(val) && strncmp(from, val, fn) == 0) {
                if (tn == 1 && to[0] == '-') return 0;
                if (tn >= cap) return -1;
                memcpy(out, to, tn);
                out[tn] = '\0';
                return 1;
            }
        }
        if (*b == '\0') return -1;
        a = b + 1;
    }
}

typedef struct strata_one_al_act { char name[96]; char val[160]; char from[96]; int rev; } strata_one_al_act;

/* The alias file of this run. 1: out holds the path. 0: none (the alias is off: the parent path).
 * STRATA_ONE_ALIAS=<path>, else the file one-alias.txt in the folder of the profile: STRATA_ONE_PROFILE. The core reads no old name (L1, ruling 5 Dec (f)):
 * an adapter with an old name for the profile gives it as STRATA_ONE_PROFILE before this call (the Inkling2 adapter: ink_one_wp2.h apply). */
STRATA_ONE_FN int strata_one_alias_path(char* out, size_t cap) {
    const char* a = strata_one_env_read("STRATA_ONE_ALIAS");
    const char* p;
    const char* slash;
    size_t dn;
    if (a != NULL) { strata_one_st_copy(out, cap, a); return 1; }
    p = strata_one_env_read("STRATA_ONE_PROFILE");
    if (p == NULL) return 0;
    slash = NULL;
    { const char* c; for (c = p; *c != '\0'; ++c) if (*c == '/' || *c == '\\') slash = c; }
    dn = slash != NULL ? (size_t) (slash - p) + 1 : 0;
    if (dn + 14 >= cap) return 0;
    if (dn > 0) memcpy(out, p, dn);
    memcpy(out + dn, "one-alias.txt", 14);
    return 1;
}

/* The ALIAS rows of the file for one binary, one call of fn each (the shared reader of the rows for the readers of the core: one_io_env.hpp).
 * A row of another binary tag is skipped. fn gets the check flag (the map had the prefix "check:", cut here). Returns the rows given, -1 if the file cannot be read. */
typedef void (*strata_one_alias_row_fn)(void* ctx, const char* one, const char* old, const char* map, int check);
STRATA_ONE_FN int strata_one_alias_each(const char* alias_path, const char* binary_tag, strata_one_alias_row_fn fn, void* ctx) {
    size_t n = 0, pos = 0;
    char* buf = strata_one_read(alias_path, &n);
    char* line;
    int cnt = 0;
    if (buf == NULL) return -1;
    while (strata_one_line(buf, n, &pos, &line)) {
        char* f[6];
        const char* map;
        int check = 0;
        if (*line == '\0' || *line == '#') continue;
        if (strata_one_split(line, f, 6) != 5 || strcmp(f[0], "ALIAS") != 0) continue;
        if (binary_tag != NULL && strcmp(f[4], "*") != 0 && strcmp(f[4], binary_tag) != 0) continue;
        map = f[3];
        if (strncmp(map, "check:", 6) == 0) { check = 1; map += 6; }
        fn(ctx, f[1], f[2], map, check);
        ++cnt;
    }
    free(buf);
    return cnt;
}

/* U-B3a-3 (B0-12): the read of one switch that has a one name (canonical) and an old name (legacy), for a reader that holds both names.
 * Layer by layer, the order of strata_one_env: 1 the OS environment (canonical, then legacy), 2 the core overlay (canonical, then legacy),
 * 3 the build set kOneBuildSet (canonical, then legacy). A higher layer wins over a lower layer: a user value is never lost to a build row.
 * An empty OS value is unset. It notes BOTH names as read (strata_one_read_note), so strict does not call a row of either name unread.
 * It writes nothing and compares nothing (the value map "*": the same text; the conflict check of the two names stays with strata_one_alias_apply).
 * NULL when no layer has a value. legacy may be NULL (no old name). */
STRATA_ONE_FN const char* strata_one_env_alias(const char* canonical, const char* legacy) {
    const char* nm[2];
    const char* v;
    int i;
    nm[0] = canonical;
    nm[1] = legacy;
    for (i = 0; i < 2; ++i) if (nm[i] != NULL && *nm[i] != '\0') strata_one_read_note(nm[i]);
    for (i = 0; i < 2; ++i) {
        if (nm[i] == NULL || *nm[i] == '\0') continue;
        v = getenv(nm[i]);
        if (v != NULL && *v != '\0') return v;
    }
    for (i = 0; i < 2; ++i) {
        if (nm[i] == NULL || *nm[i] == '\0') continue;
        v = strata_one_ov_get(nm[i]);
        if (v != NULL) return v;
    }
    for (i = 0; i < 2; ++i) {
        if (nm[i] == NULL || *nm[i] == '\0') continue;
        v = strata_one_build_row(nm[i]);
        if (v != NULL) return v;
    }
    return NULL;
}

/* The alias file of a binary that has no STRATA_ONE_ALIAS and no profile folder: the file one-alias.txt that stands next to the program
 * (Linux: /proc/self/exe), if it can be read. The product table: an old name that the core no longer reads keeps its meaning without any setting.
 * 1: out holds the path. 0: none. */
STRATA_ONE_FN int strata_one_alias_path_default(char* out, size_t cap) {
#if defined(__linux__)
    char exe[1024];
    char* slash = NULL;
    char* c;
    FILE* f;
    ssize_t k = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (k <= 0) return 0;
    exe[k] = '\0';
    for (c = exe; *c != '\0'; ++c) if (*c == '/') slash = c;
    if (slash == NULL || (size_t) (slash - exe) + 15 >= cap) return 0;
    memcpy(out, exe, (size_t) (slash - exe) + 1);
    memcpy(out + (slash - exe) + 1, "one-alias.txt", 14);
    f = fopen(out, "rb");
    if (f == NULL) return 0;
    fclose(f);
    return 1;
#else
    (void) out; (void) cap;
    return 0;
#endif
}
/* The path of the run: strata_one_alias_path, else the default file next to the program. */
STRATA_ONE_FN int strata_one_alias_path_run(char* out, size_t cap) {
    return strata_one_alias_path(out, cap) ? 1 : strata_one_alias_path_default(out, cap);
}

STRATA_ONE_FN int strata_one_alias_apply(const char* alias_path, const char* binary_tag, FILE* log) {
    size_t n = 0, pos = 0;
    char* buf;
    char* line;
    int ln = 0, rc = 0, form = 0, nact = 0, i, j, cap = 0, n_alias = 0, n_skip = 0, n_kind = 0, n_one = 0, n_one_skip = 0;
    strata_one_al_act* act = NULL;
    if (alias_path == NULL || *alias_path == '\0') return 0;
    buf = strata_one_read(alias_path, &n);
    if (buf == NULL) {
        char w[400];
        snprintf(w, sizeof w, "the alias file %s cannot be read: nothing is set", alias_path);
        return strata_one_fault(log, "STRATA_ONE_ALIAS", w);
    }
    while (strata_one_line(buf, n, &pos, &line)) {
        char* f[6];
        int nf;
        ++ln;
        if (*line == '\0' || *line == '#') continue;
        nf = strata_one_split(line, f, 6);
        if (strcmp(f[0], "FORM") == 0) {
            if (nf >= 2 && strcmp(f[1], STRATA_ONE_ALIAS_FORM) == 0) form = 1;
            else { char w[200]; snprintf(w, sizeof w, "line %d: the form is not %s", ln, STRATA_ONE_ALIAS_FORM); rc = strata_one_fault(log, "STRATA_ONE_ALIAS", w); }
            continue;
        }
        if (strcmp(f[0], "KIND") == 0) {
            ++n_kind;
            if (nf != 6) { char w[200]; snprintf(w, sizeof w, "line %d: a KIND row has 6 fields", ln); rc = strata_one_fault(log, "STRATA_ONE_ALIAS", w); }
            continue;
        }
        if (strcmp(f[0], "ONE") == 0) {   /* AL1: a one name with no old name; no write, no compare */
            char bad[300];
            int tag_ok = (nf == 4 && *f[3] != '\0');   /* tag by format: * or a-z 0-9 _ (no binary name in the core) */
            if (tag_ok && strcmp(f[3], "*") != 0) {
                const char* tp;
                for (tp = f[3]; *tp; ++tp) if (!((*tp >= 'a' && *tp <= 'z') || (*tp >= '0' && *tp <= '9') || *tp == '_')) tag_ok = 0;
            }
            if (nf != 4 || !strata_one_name_ok(f[1]) || strncmp(f[1], "STRATA_ONE_", 11) != 0 || f[1][11] == '\0' || *f[2] == '\0' || !tag_ok) {
                snprintf(bad, sizeof bad, "line %d: bad ONE row (4 fields: name STRATA_ONE_*, value form, tag * or a-z 0-9 _)", ln);
                rc = strata_one_fault(log, "STRATA_ONE_ALIAS", bad);
                continue;
            }
            ++n_one;
            if (binary_tag != NULL && strcmp(f[3], "*") != 0 && strcmp(f[3], binary_tag) != 0) { ++n_one_skip; continue; }
            strata_one_read_note(f[1]);
            continue;
        }
        if (strcmp(f[0], "ALIAS") == 0 && nf == 5) {
            const char* map = f[3];
            const char* tag = f[4];
            int check = 0;
            const char* one;
            const char* old;
            char tmp[160];
            char bad[300];
            if (strncmp(map, "check:", 6) == 0) { check = 1; map += 6; }
            if (!strata_one_name_ok(f[1]) || !strata_one_name_ok(f[2]) || *map == '\0' || *tag == '\0') {
                snprintf(bad, sizeof bad, "line %d: bad ALIAS row (names, map or tag)", ln);
                rc = strata_one_fault(log, "STRATA_ONE_ALIAS", bad);
                continue;
            }
            ++n_alias;
            if (binary_tag != NULL && strcmp(tag, "*") != 0 && strcmp(tag, binary_tag) != 0) { ++n_skip; continue; }   /* a skip is counted in the STATE */
            strata_one_read_note(f[1]);   /* LEVPORT: both names of a row of this binary have a reader: the core one, and this alias for the old one */
            strata_one_read_note(f[2]);
            one = strata_one_env(f[1]);
            old = strata_one_env(f[2]);
            if (one != NULL) {
                const int m = strata_one_alias_map(map, one, 1, tmp, sizeof tmp);
                if (m < 0) {
                    snprintf(bad, sizeof bad, "%s=%s is not a value of the map for %s", f[1], one, f[2]);
                    rc = strata_one_fault(log, f[1], bad);
                } else if (m == 1) {
                    if (old != NULL) {
                        if (strcmp(old, tmp) != 0) {
                            snprintf(bad, sizeof bad, "%s=%s conflicts with %s=%s (the old name means %s)", f[1], one, f[2], old, tmp);
                            rc = strata_one_fault(log, f[1], bad);
                        }
                    } else if (!check) {
                        if (nact == cap) { cap = cap ? 2 * cap : 16; act = (strata_one_al_act*) strata_one_mem(act, (size_t) cap * sizeof *act); }
                        strata_one_st_copy(act[nact].name, sizeof act[nact].name, f[2]);
                        strata_one_st_copy(act[nact].val, sizeof act[nact].val, tmp);
                        strata_one_st_copy(act[nact].from, sizeof act[nact].from, f[1]);
                        act[nact].rev = 0;
                        ++nact;
                    }
                }
            } else if (old != NULL && !check) {
                const int m = strata_one_alias_map(map, old, 0, tmp, sizeof tmp);
                if (m == 1) {   /* an old value that is not in the map is left to the reader of the old name (it reports it) */
                    if (nact == cap) { cap = cap ? 2 * cap : 16; act = (strata_one_al_act*) strata_one_mem(act, (size_t) cap * sizeof *act); }
                    strata_one_st_copy(act[nact].name, sizeof act[nact].name, f[1]);
                    strata_one_st_copy(act[nact].val, sizeof act[nact].val, tmp);
                    strata_one_st_copy(act[nact].from, sizeof act[nact].from, f[2]);
                    act[nact].rev = 1;
                    ++nact;
                }
            }
            continue;
        }
        { char w[200]; snprintf(w, sizeof w, "line %d: unknown row type or wrong field count", ln); rc = strata_one_fault(log, "STRATA_ONE_ALIAS", w); }
    }
    free(buf);
    if (!form) rc = strata_one_fault(log, "STRATA_ONE_ALIAS", "no FORM row");
    /* two rows that write one name with two values are a conflict too */
    for (i = 0; i < nact; ++i)
        for (j = 0; j < i; ++j)
            if (strcmp(act[i].name, act[j].name) == 0 && strcmp(act[i].val, act[j].val) != 0) {
                char w[700];
                snprintf(w, sizeof w, "%s would get %s from %s and %s from %s", act[i].name, act[j].val, act[j].from, act[i].val, act[i].from);
                rc = strata_one_fault(log, act[i].name, w);
            }
    if (rc == 0) {
        strata_one_state_num("alias", "rows", n_alias);
        strata_one_state_num("alias", "rows_skipped_other_binary", n_skip);
        strata_one_state_num("alias", "kind_rows_not_applied", n_kind);
        if (n_one > 0) {   /* only a table with ONE rows adds these two keys: an old table gives the old STATE */
            strata_one_state_num("alias", "one_rows", n_one);
            strata_one_state_num("alias", "one_rows_skipped_other_binary", n_one_skip);
        }
        strata_one_state_num("alias", "writes", nact);
        for (i = 0; i < nact; ++i) {
            int dup = 0;
            for (j = 0; j < i; ++j) if (strcmp(act[i].name, act[j].name) == 0) dup = 1;
            if (dup) continue;
            strata_one_setenv(act[i].name, act[i].val);
            strata_one_state_str("alias", act[i].name, act[i].from);
            if (log != NULL) {
                fprintf(log, "[one-core] {\"v\":1,\"tp\":\"ALIAS\",\"name\":\"");
                strata_one_json(log, act[i].name); fputs("\",\"value\":\"", log);
                strata_one_json(log, act[i].val); fputs("\",\"from\":\"", log);
                strata_one_json(log, act[i].from); fprintf(log, "\",\"dir\":\"%s\"}\n", act[i].rev ? "rev" : "fwd");
            }
        }
    }
    free(act);
    return rc;
}

/* A drafter kind as data. 1: found (the out fields are set). 0: no such KIND row. -1: the file cannot be read. */
STRATA_ONE_FN int strata_one_alias_kind(const char* alias_path, const char* id, char* containers, size_t ccap,
                                        int* needs_file, int* supported, char* why, size_t wcap) {
    size_t n = 0, pos = 0;
    char* buf = strata_one_read(alias_path, &n);
    char* line;
    int found = 0;
    if (buf == NULL) return -1;
    while (!found && strata_one_line(buf, n, &pos, &line)) {
        char* f[6];
        if (*line == '\0' || *line == '#') continue;
        if (strata_one_split(line, f, 6) == 6 && strcmp(f[0], "KIND") == 0 && strcmp(f[1], id) == 0) {
            strata_one_st_copy(containers, ccap, f[2]);
            *needs_file = atoi(f[3]);
            *supported = atoi(f[4]);
            strata_one_st_copy(why, wcap, f[5]);
            found = 1;
        }
    }
    free(buf);
    return found;
}

#endif
