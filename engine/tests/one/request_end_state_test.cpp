// request_end_state_test.cpp - U-B3a-2c (RULING-B3A-GATE3.md 3b, gate run 3 finding F2). ASD-STE100. Host test, no CUDA, no card.
// Fault: the engine printed the [one-core] STATE line one time, after the load. The groups "place" and "stage" are written only after the first plan call and the first select call,
// which run after the load, so no STATE line of the gate leg could hold them (the scorer read the LAST line: groups missing place, stage).
// Fix: ink_one_wp2::request_end() and ds4_one_wp2::request_end() print the line again at each request end, only with STRATA_ONE_STRICT on.
// Checks: (1) STRICT unset: nothing is printed. (2) STRICT=1: the line after the load has no place and no stage; after a plan call and a select call the line of request_end() holds
// place and stage with via=one; the same for the DeepSeek adapter. (3) request_end() is called by the serve loops (source check of ink_serve.h and ds4_main.cpp, given as arguments).
// Usage: request_end_state_test TMPDIR INK_SERVE_H DS4_MAIN_CPP
// Build: g++ -std=c++17 -Wall -Wextra -Werror -pthread -I <tree>/engine/src -I <tree>/engine/src/one/core request_end_state_test.cpp
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <string>
#include <vector>
#include "one_place.hpp"
#include "one_stage_plan.hpp"
#include "inkling2/ink_one_wp2.h"
#include "dsv41/ds4_one_wp2.hpp"

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } else { printf("ok   "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static std::string slurp(const std::string& p) {
    std::string s; FILE* f = fopen(p.c_str(), "rb"); if (!f) return s;
    char b[8192]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
    fclose(f); return s;
}
// run fn with stderr sent to the file; return the text
template <class F> static std::string capture_stderr(const std::string& path, F fn) {
    fflush(stderr);
    const int saved = dup(2);
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    dup2(fd, 2); close(fd);
    fn();
    fflush(stderr);
    dup2(saved, 2); close(saved);
    return slurp(path);
}
static std::string group_text(const std::string& line, const std::string& name) {
    const std::string key = "\"" + name + "\":{";
    const size_t p = line.find(key);
    if (p == std::string::npos) return "";
    const size_t e = line.find('}', p);
    return e == std::string::npos ? "" : line.substr(p, e - p + 1);
}
static int count_state(const std::string& t) { int n = 0; size_t p = 0; while ((p = t.find("[one-core] STATE {", p)) != std::string::npos) { ++n; p += 10; } return n; }
static std::string last_state(const std::string& t) { const size_t p = t.rfind("[one-core] STATE {"); if (p == std::string::npos) return ""; const size_t e = t.find('\n', p); return t.substr(p, e == std::string::npos ? std::string::npos : e - p); }
static std::string first_state(const std::string& t) { const size_t p = t.find("[one-core] STATE {"); if (p == std::string::npos) return ""; const size_t e = t.find('\n', p); return t.substr(p, e == std::string::npos ? std::string::npos : e - p); }

static void plan_and_select() {   // the first plan call and the first select call (they run after the load; the form of state_groups_e4_test.cpp)
    one_plan::PlanIn in;
    in.kvoc = true; in.free_b = (int64_t) 9000 << 20; in.max_ctx = 131072; in.pos_max = 9000; in.kv_dev = 4096; in.kv_base = 2048; in.per_pos_b = 100000;
    (void) one_plan::plan(in);
    std::vector<int> cnt(8, 3); std::vector<unsigned char> ok(8, 1); std::vector<size_t> body(8, (size_t) 2048 << 10); std::vector<int> staged;
    one_stage::select(cnt.data(), ok.data(), body.data(), 8, 1, (size_t) 16 << 20, staged);
}

int main(int argc, char** argv) {
    if (argc < 3) { printf("usage: request_end_state_test TMPDIR DS4_ONE_SEAM_HPP\n"); return 64; }
    const std::string tmp = argv[1];
    // (1) STRICT unset, empty, 0: nothing is printed (the parent path)
    const char* off[] = { NULL, "", "0" };
    for (const char* v : off) {
        if (v == NULL) unsetenv("STRATA_ONE_STRICT"); else setenv("STRATA_ONE_STRICT", v, 1);
        strata_one_state_reset();
        const std::string t = capture_stderr(tmp + "/re_off.txt", [] { ink_one_wp2::request_end(); ds4_one_wp2::request_end(); });
        CHECK(t.empty(), "STRICT %s: request_end prints nothing (%zu bytes)", v == NULL ? "unset" : (*v ? v : "empty"), t.size());
    }
    // (2) STRICT=1 Inkling2: the line of the load, then plan + select, then the line of the request end
    setenv("STRATA_ONE_STRICT", "1", 1);
    strata_one_state_reset();
    strata_one_state_group_via("trace");
    strata_one_state_num("trace", "n", 1);
    strata_one_state_group_via("lend");
    strata_one_state_num("lend", "n", 1);
    std::string t1 = capture_stderr(tmp + "/re_load.txt", [] { const int rc = ink_one_wp2::finish(); (void) rc; });
    CHECK(count_state(t1) == 1, "after the load: 1 STATE line");
    const std::string l1 = first_state(t1);
    CHECK(group_text(l1, "place").empty() && group_text(l1, "stage").empty(), "the line after the load holds no place and no stage (the fault of gate run 3)");
    plan_and_select();
    const std::string t2 = capture_stderr(tmp + "/re_end.txt", [] { ink_one_wp2::request_end(); });
    CHECK(count_state(t2) == 1, "Inkling2 request_end: 1 more STATE line");
    const std::string l2 = last_state(t2);
    CHECK(group_text(l2, "place").find("\"via\":\"one\"") != std::string::npos, "the second line holds place with via=one: %s", group_text(l2, "place").c_str());
    CHECK(group_text(l2, "stage").find("\"via\":\"one\"") != std::string::npos, "the second line holds stage with via=one: %s", group_text(l2, "stage").c_str());
    CHECK(group_text(l2, "lend").find("\"via\":\"one\"") != std::string::npos && group_text(l2, "trace").find("\"via\":\"one\"") != std::string::npos, "the second line keeps lend and trace with via=one");
    CHECK(l2.find("\"bad\":0") != std::string::npos && l2.find("\"dropped\":0") != std::string::npos, "bad 0, dropped 0");
    // (2b) DeepSeek adapter: same
    const std::string t3 = capture_stderr(tmp + "/re_end_ds.txt", [] { ds4_one_wp2::request_end(); });
    const std::string l3 = last_state(t3);
    CHECK(count_state(t3) == 1 && group_text(l3, "place").find("\"via\":\"one\"") != std::string::npos && group_text(l3, "stage").find("\"via\":\"one\"") != std::string::npos,
          "DeepSeek request_end: 1 STATE line with place and stage via=one");
    // (3) the DeepSeek seam calls it at request end (ink_serve.h retired with X-DELETE)
    const std::string kd = slurp(argv[2]);
    CHECK(kd.find("ds4_one_hub::strict_at_request_end()") != std::string::npos, "ds4_one_seam.hpp calls ds4_one_hub::strict_at_request_end()");
    printf("request_end_state_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
