// one_build.gen.h - TEST DATA of h7_ds_aot_publish_test.cpp (H7-4). The form of the generated file of tools/one/one_gen.py (kOneBuildSet, kOneBuildPc).
// The names are not real switches. ASD-STE100.
#pragma once
#ifndef STRATA_ONE_AOT
#define STRATA_ONE_AOT 1
#endif
#define ONE_BUILD_INPUTS_SHA256 "0000000000000000000000000000000000000000000000000000000000000000"
#define ONE_BUILD_PC_KEY "test-pc"
struct one_build_row { const char* key; const char* value; };
static const one_build_row kOneBuildSet[] = {
    {"DS4_H7TEST_ONE", "1"},
    {"DS4_H7TEST_ZERO", "0"},
    {"DS4_H7TEST_ENV", "baked"},
    {"DS4_H7TEST_EMPTY", ""},
    {"STRATA_ONE_H7TEST_ROW", "lookup"},
    {nullptr, nullptr}
};
static const one_build_row kOneBuildPc[] = {
    {nullptr, nullptr}
};
