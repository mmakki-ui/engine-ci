#!/bin/bash
# A build key cannot prove its own reader, including when it exceeds registry width.
set -eu
core=$(cd "$(dirname "$0")/../../../src/one/core" && pwd)
out=$(mktemp -d "${TMPDIR:-/tmp}/q4strict.XXXXXX")
trap 'rm -rf "$out"' EXIT
cat > "$out/one_build.gen.h" <<'CPP'
struct one_build_row { const char* key; const char* value; };
static one_build_row kOneBuildSet[] = {{"", "1"}, {nullptr, nullptr}};
CPP
g++ -std=c++17 -Wall -Wextra -Werror -DSTRATA_ONE_AOT=1 -I"$out" -I"$core" -x c++ -o "$out/check" - <<'CPP'
#include "one_state.hpp"
#include <string>
int main() {
    std::string key = "STRATA_ONE_";
    key.resize(STRATA_ONE_RD_K, 'X');
    kOneBuildSet[0].key = key.c_str();
    if (strata_one_strict(stderr) != 2) return 1;
    kOneBuildSet[0].value = "";
    if (strata_one_strict(stderr) != 0) return 1;
    kOneBuildSet[0].value = "1";
    key[0] = 'Z';
    if (strata_one_strict(stderr) != 0) return 1;
    key[0] = 'S';
    key.pop_back();
    kOneBuildSet[0].key = key.c_str();
    if (strata_one_strict(stderr) != 2) return 1;
    strata_one_read_note(key.c_str());
    if (strata_one_strict(stderr) != 0) return 1;
    puts("PASS Q4STRICT-AOT");
}
CPP
env -i STRATA_ONE_STRICT=1 "$out/check"
