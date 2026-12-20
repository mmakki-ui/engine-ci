/* core/one_facts.hpp - BODY of the frozen interface (WP3, 29 Nov 2026). ASD-STE100. Common C and C++ form.
 * Interface of WP0 (core/one_facts.hpp, plan 2.1): long long strata_one_fact_num(const strata_one_facts*, const char* key, long long dflt).
 * The refusal goes through strata_one_fault of WP2 (one_state.hpp): "[one-fault] STRATA_ONE_GUARD: <why>: stop (exit 2)".
 * Deviation: the functions are "static inline" like all functions of one_core.hpp (an extern declaration of the same name would
 * give a second definition in each file that includes it). The signature is the same.
 * Holds: (1) the one key list of the facts of both engines, with the key map for the DeepSeek names; (2) the number readers; (3) the size guard (X1 of the plan).
 * The guard compares each size of the manifest with the size that is compiled in the engine. It reads no file and sets no variable. */
#ifndef STRATA_ONE_FACTS_HPP
#define STRATA_ONE_FACTS_HPP
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "one_core.hpp"
#include "one_state.hpp"   /* WP2: strata_one_fault, the one fault rule (stack order: WP2 before WP3) */

/* ---- (1) the key list. A fact key of "m." is a fact of the model manifest. The DeepSeek adapter reads the pack file <pack>/ds4.txt
 * without the "m." (strata_one_load_kv adds the prefix). The six size keys of that reader are ds4_packinfo.cpp:75-76:
 * num_hidden_layers, n_routed_experts, num_experts_per_tok, hidden_size, moe_intermediate_size, vocab_size.
 * Four keys are the same in both models. Two have another name in the DeepSeek pack: they are on the key map below, and the
 * readers (strata_one_get_any, strata_one_fact_num, strata_one_fact_dbl) read the key and its mapped name. The file ds4.txt itself is
 * not on the desk (find: no file); the key names are read from the code that reads it.
 * A key of the families pc., pair., owner., r. is free (checked by prefix). */
static const char* const strata_one_key_list[] = {
    "m.num_hidden_layers", "m.n_routed_experts", "m.num_experts_per_tok", "m.hidden_size", "m.intermediate_size",
    "m.vocab", "m.vocab_unpadded",
    "m.loop.start", "m.loop.end", "m.loop.count", "m.loop.gate_rank",
    "m.fmt.sf4", "m.fmt.sk", "m.fmt.s6k", "m.fmt.mx8", "m.fmt.q8row", "m.fmt.bf16", "m.fmt.f32", "m.fmt.gguf_int",
    "m.attn.form", "m.attn.heads", "m.attn.kv_heads", "m.attn.head_dim", "m.attn.d_rel", "m.attn.rel_extent",
    "m.attn.swa_window", "m.attn.res_block",
    "m.rope.dim", "m.rope.freq_base", "m.rope.sections",
    "m.rope.scaling.type", "m.rope.scaling.factor", "m.rope.scaling.original_context_length",
    "m.rope.scaling.freq_scale", "m.rope.scaling.yarn_ext_factor", "m.rope.scaling.yarn_attn_factor",
    "m.rope.scaling.yarn_beta_fast", "m.rope.scaling.yarn_beta_slow",
    "m.rope.scaling_type", "m.rope.scaling_factor", "m.rope.scaling_orig_ctx",
    "m.rope.scaling_freq_scale", "m.rope.scaling_ext_factor", "m.rope.scaling_attn_factor",
    "m.rope.scaling_beta_fast", "m.rope.scaling_beta_slow",
    "m.rms_eps", "m.qk_l2_clip", "m.rel_l2_clip", "m.route_scale", "m.log_scale_alpha", "m.log_scale_floor",
    "m.mlp_gate_softcap", "m.mlp_up_softcap", "m.logit_softcap",
    "m.drafter.kind", "m.drafter.file", "m.drafter.layers", "m.drafter.block", "m.drafter.inter", "m.drafter.markov_rank",
    "m.drafter.df2.layers", "m.drafter.df2.ff", "m.drafter.df2.qdim", "m.drafter.df2.kvdim", "m.drafter.df2.dyn",
    "m.drafter.df2.rank", "m.drafter.df2.headdim", "m.drafter.df2.taps", "m.drafter.df2.block", "m.drafter.df2.topk",
    "m.drafter.df2.window", "m.drafter.df2.mask_tok",
    "m.drafter.kv_step_tokens",   /* U-B3a-4 (B0-59): the drafter KV growth step in positions */
    "m.reserve.m_solo", "m.reserve.m_forest_cap", "m.reserve.t1_stage_mib", "m.reserve.kv_move_visit_kb",   /* U-B3a-4: the model rows of the dynamic card reserve */
    "m.reserve.drafter_slot_mib", "m.reserve.drafter_kv_step_mib", "m.reserve.verify_tok_kib",
    "m.vocab_size", "m.moe_intermediate_size",   /* the DeepSeek pack names, see the key map */
    "m.container", "m.src"
};
/* The key map: the first name is the name of the one core, the second is the name of the DeepSeek pack file (ds4_packinfo.cpp:75-76). */
static const char* const strata_one_key_map[][2] = {
    {"m.vocab", "m.vocab_size"},
    {"m.intermediate_size", "m.moe_intermediate_size"}
};
#define STRATA_ONE_KEYMAP_COUNT ((int) (sizeof(strata_one_key_map) / sizeof(strata_one_key_map[0])))

/* The value of a key, or of its mapped name (both directions). NULL when neither is set. */
static inline const char* strata_one_get_any(const strata_one_facts* f, const char* key) {
    int i;
    const char* v = strata_one_get(f, key);
    if (v != NULL) return v;
    for (i = 0; i < STRATA_ONE_KEYMAP_COUNT; ++i) {
        if (strcmp(key, strata_one_key_map[i][0]) == 0) return strata_one_get(f, strata_one_key_map[i][1]);
        if (strcmp(key, strata_one_key_map[i][1]) == 0) return strata_one_get(f, strata_one_key_map[i][0]);
    }
    return NULL;
}

#define STRATA_ONE_KEY_COUNT ((int) (sizeof(strata_one_key_list) / sizeof(strata_one_key_list[0])))

/* 1: the key is on the list, or it starts with a free family (pc. pair. owner. r.). */
static inline int strata_one_key_known(const char* key) {
    int i;
    if (strncmp(key, "pc.", 3) == 0 || strncmp(key, "pair.", 5) == 0 || strncmp(key, "owner.", 6) == 0 || strncmp(key, "r.", 2) == 0)
        return 1;
    for (i = 0; i < STRATA_ONE_KEY_COUNT; ++i)
        if (strcmp(key, strata_one_key_list[i]) == 0) return 1;
    return 0;
}

/* ---- (2) number readers. A key that is absent or is not a number gives dflt. A decimal with a fraction is cut toward 0. */
static inline long long strata_one_fact_num(const strata_one_facts* f, const char* key, long long dflt) {
    double d = 0.0;
    const char* v = strata_one_get_any(f, key);
    if (v == NULL || !strata_one_num(v, &d)) return dflt;
    return (long long) d;
}

/* A number with an exponent is read too ("1e-06"): the text must be a C number and nothing else. */
static inline int strata_one_fact_dbl(const strata_one_facts* f, const char* key, double* out) {
    char* end = NULL;
    const char* v = strata_one_get_any(f, key);
    if (v == NULL || *v == '\0') return 0;
    *out = strtod(v, &end);
    return *end == '\0';
}

/* ---- (3) the size guard. One row for each compiled size that is a fact of the model. kind 0: integer. kind 1: float. */
typedef struct strata_one_size { const char* key; const char* name; int kind; double compiled; } strata_one_size;

/* The rows of the table that differ, in ONE line. Returns the count of differences (0: the manifest agrees; a size that the
 * manifest does not give is not checked and is not counted). When the count is more than 0 the line is written to log:
 *   [one-fault] STRATA_ONE_GUARD: the manifest differs from the compiled sizes: m.hidden_size is 4096, compiled kInkHidden is 2304 (1 size differs): stop (exit 2)
 * The line is written by strata_one_fault of WP2. The caller exits with 2. */
static inline int strata_one_guard(const strata_one_facts* f, const strata_one_size* t, int n, FILE* log) {
    int i, bad = 0;
    char line[2048];
    size_t used = 0;
    const char* head = "the manifest differs from the compiled sizes: ";
    strncpy(line, head, sizeof(line) - 1);
    line[sizeof(line) - 1] = '\0';
    used = strlen(line);
    for (i = 0; i < n; ++i) {
        double got = 0.0, tol;
        int have = strata_one_fact_dbl(f, t[i].key, &got);
        if (!have) continue;   /* absent: not checked */
        tol = (t[i].kind == 1) ? fabs(t[i].compiled) * 1e-6 : 0.0;
        if (fabs(got - t[i].compiled) > tol) {
            char piece[256];
            if (t[i].kind == 1)
                snprintf(piece, sizeof(piece), "%s%s is %.9g, compiled %s is %.9g", bad ? "; " : "", t[i].key, got, t[i].name, t[i].compiled);
            else
                snprintf(piece, sizeof(piece), "%s%s is %lld, compiled %s is %lld", bad ? "; " : "", t[i].key, (long long) got, t[i].name, (long long) t[i].compiled);
            if (used + strlen(piece) + 1 < sizeof(line)) {
                strcat(line, piece);
                used += strlen(piece);
            }
            ++bad;
        }
    }
    if (bad > 0 && log != NULL) {
        char why[2200];
        if (bad == 1) snprintf(why, sizeof(why), "%s (1 size differs)", line);
        else snprintf(why, sizeof(why), "%s (%d sizes differ)", line, bad);
        strata_one_fault(log, "STRATA_ONE_GUARD", why);
        fflush(log);
    }
    return bad;
}

#endif /* STRATA_ONE_FACTS_HPP */
