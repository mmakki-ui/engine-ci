// snap_two_tu_unit2.cpp - unit 2 of snap_two_tu_test (U-B3a-4c, RULING-B3A-GATE3.md 3a). ASD-STE100.
// This translation unit never resolves. It only READS: the 5 one_place readers and one_reserve_bytes with strata_one_params_facts(), as ink_e2.h does in the CUDA unit.
// It has its own copy of every "static inline" function. The resolved facts must be ONE object for the whole program (inline in C++, as strata_op_global).
#include <string.h>
#include "one_core.hpp"
#include "one_params.hpp"
#include "one_place.hpp"

// Reader by fact name: 0 = value in *out, -1 = fault line on stderr, -3 = the name is not one of the 5 readers.
extern "C++" int snap_unit2_reader(const char* fact, int* out) {
    const strata_oc_facts* f = strata_one_params_facts();
    if (strcmp(fact, "pair.kv.read_m_max") == 0) return one_place_read_m(f, out, stderr);
    if (strcmp(fact, "pair.kv.reserve_tokens") == 0) return one_place_reserve_tokens(f, out, stderr);
    if (strcmp(fact, "pair.kv.align_tokens") == 0) return one_place_align_tokens(f, out, stderr);
    if (strcmp(fact, "pair.kv.grow_quantum_tokens") == 0) return one_place_grow_quantum(f, out, stderr);
    if (strcmp(fact, "m.drafter.kv_step_tokens") == 0) return one_place_drafter_step(f, out, stderr);
    return -3;
}
extern "C++" int snap_unit2_reserve(int n, long long c, long long* bytes, const char** src) {
    return one_reserve_bytes(strata_one_params_facts(), n, c, c, 0, 0, 1, 2, bytes, src, stderr);
}
extern "C++" int snap_unit2_logit_rows(int s, int* rows) { return one_place_logit_rows(strata_one_params_facts(), s, rows, stderr); }
extern "C++" const void* snap_unit2_addr(void) { return (const void*) strata_op_facts_snap(); }
