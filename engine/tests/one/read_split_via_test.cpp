// read_split_via_test.cpp - host test of U-B3a-5 (E4, ASD-STE100): the STATE group pair_lane of opt/one_read_split.hpp holds "via":"one" with "rates" and "source".
// g++ -std=c++17 -Wall -Wextra -Werror -I <tree>/engine/src -I <tree>/engine/src/one/core -I <tree>/engine/src/one/opt read_split_via_test.cpp -o t && ./t <tmp dir>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "one_read_split.hpp"

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL line %d: %s: ", __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); ++fails; } } while (0)

int main(int argc, char** argv) {
    if (argc < 2) return 64;
    const std::string path = std::string(argv[1]) + "/rs_state.txt";
    OnePairRates r{};
    CHECK(one_route_pairs_parse("0.519491,3.38724e+08,0.00433337,0.196,1.8661e+07,0.112001,1.74593", &r) == 0, "the 7 rates do not parse");
    CHECK(std::freopen(path.c_str(), "w", stderr) != nullptr, "freopen");
    one_rs_state_line(&r, "profile");
    one_rs_state_line(nullptr, "none");
    std::fclose(stderr);
    std::string txt; { std::FILE* f = std::fopen(path.c_str(), "rb"); char b[512]; size_t n; while (f && (n = std::fread(b, 1, sizeof b, f)) > 0) txt.append(b, n); if (f) std::fclose(f); }
    std::printf("%s", txt.c_str());
    CHECK(txt.find("\"pair_lane\":{") != std::string::npos, "no group pair_lane");
    CHECK(txt.find("\"via\":\"one\"") != std::string::npos, "no via=one in the group pair_lane");
    CHECK(txt.find("\"rates\":\"0.519491,3.38724e+08,0.00433337,0.196,1.8661e+07,0.112001,1.74593\"") != std::string::npos, "rates changed");
    CHECK(txt.find("\"source\":\"profile\"") != std::string::npos, "source changed");
    CHECK(txt.find("\"n\":3,") != std::string::npos, "the entry count is not 3");
    if (fails) { std::printf("read_split_via_test: %d FAIL\n", fails); return 1; }
    std::printf("read_split_via_test: ALL PASS\n");
    return 0;
}
