// Linux, from engine/: g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread -I src/one/core -I src -I include
// tests/one/huge_reason_test.cpp -Wl,--wrap=mmap -o reason && ./reason <scratch directory>
#include <climits>
#include <cstdint>
#include <string>
#include "one_huge.hpp"

#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); exit(1); } } while (0)

// Force the THP path even on hosts with a preallocated huge-page pool.
extern "C" void* __real_mmap(void*, size_t, int, int, int, off_t);
extern "C" void* __wrap_mmap(void* p, size_t n, int prot, int flags, int fd, off_t offset) {
    if (flags & MAP_HUGETLB) return MAP_FAILED;
    return __real_mmap(p, n, prot, flags, fd, offset);
}

static int collapse_rc, counts, gained;
static void check_alloc(int mode, int rc, int added, int kind, size_t used, const std::string& why) {
    counts = 0;
    gained = added;
    collapse_rc = rc;
    one_huge_req q{2 * ONE_HUGE_BLOCK, mode, "reason"};
    one_huge_res r;
    FILE* log = tmpfile();
    const int saved = dup(STDERR_FILENO);
    CHECK(log && saved >= 0 && dup2(fileno(log), STDERR_FILENO) >= 0);
    const int result = one_huge_alloc(&q, &r);
    CHECK(fflush(stderr) == 0 && dup2(saved, STDERR_FILENO) >= 0);
    close(saved);
    rewind(log);
    char line[512];
    CHECK(fgets(line, sizeof line, log) && fgetc(log) == EOF);
    fclose(log);
    printf("%s", line);
    CHECK(result == (kind == ONE_HUGE_FAULT ? 2 : 0) && r.kind == kind && (r.p != nullptr) == (used != 0));
    CHECK(counts == 2 && r.blocks_got == (size_t)added && r.got == used * ONE_HUGE_BLOCK && one_pin_total() == (long long)r.got);
    CHECK(why == r.why);
    CHECK("[one-huge] STATE huge{owner=reason,need=2,got=" + std::to_string(added) + ",kind=" + one_huge_kind_name(kind)
          + ",mode=" + one_huge_mode_name(mode) + ",why=" + why + "}\n" == line);
    one_huge_free(&r);
    CHECK(one_pin_total() == 0);
}

int main(int argc, char** argv) {
    CHECK(argc == 2);
    one_huge_res r;
    static_assert(sizeof r.why == 160, "frozen reason field");
    const std::string prose = "short of 2 MB blocks, strict mode" + std::string(126, 'x');
    for (int rc : {INT_MIN, INT_MAX}) {
        const std::string suffix = "; PC row free_2m_blocks=" + std::to_string(LLONG_MAX) + "; MADV_COLLAPSE rc="
                                 + std::to_string(rc) + " +" + std::to_string(SIZE_MAX) + " blocks";
        one_huge_format_reason(r.why, sizeof r.why, prose.c_str(), LLONG_MAX, rc, SIZE_MAX);
        CHECK(r.why[159] == 0 && prose.substr(0, sizeof r.why - 1 - suffix.size()) + suffix == r.why);
        printf("max fields: %s\n", r.why);
    }
    const std::string path = std::string(argv[1]) + "/reason.pc";
    FILE* pc = fopen(path.c_str(), "w");
    CHECK(pc && fputs("mem.free_2m_blocks 77\n", pc) >= 0 && fclose(pc) == 0);
    CHECK(setenv("STRATA_ONE_PC", path.c_str(), 1) == 0);
    one_huge_cap_set_gb(1.0);
    one_huge_state()->count_hook = [](size_t, size_t) { return ++counts == 1 ? 0LL : gained * 2048LL; };
    one_huge_state()->madv_hook = [](void*, size_t) { return collapse_rc; };
    const std::string row = "; PC row free_2m_blocks=77";
    const std::string strict = "short of 2 MB blocks, strict mode";
    const std::string allow = "short of 2 MB blocks, pinned 4 KB pages (the link is slower)";
    check_alloc(ONE_HUGE_STRICT, -1, 0, ONE_HUGE_FAULT, 0, strict + row + "; MADV_COLLAPSE rc=-1 +0 blocks");
    check_alloc(ONE_HUGE_ALLOW4K, -1, 0, ONE_HUGE_PIN4K, 2, allow + row + "; MADV_COLLAPSE rc=-1 +0 blocks");
    check_alloc(ONE_HUGE_SHRINK, 0, 1, ONE_HUGE_SHRUNK, 1,
                "short of 2 MB blocks, the size is cut to the blocks obtained" + row + "; MADV_COLLAPSE rc=0 +1 blocks");
    check_alloc(ONE_HUGE_STRICT, 0, 2, ONE_HUGE_FULL, 2, "all blocks obtained; MADV_COLLAPSE rc=0 +2 blocks");
    check_alloc(ONE_HUGE_ALLOW4K, 1, 0, ONE_HUGE_PIN4K, 2, allow + row);
    CHECK(unsetenv("STRATA_ONE_PC") == 0);
    check_alloc(ONE_HUGE_STRICT, -1, 0, ONE_HUGE_FAULT, 0, strict + "; MADV_COLLAPSE rc=-1 +0 blocks");
    check_alloc(ONE_HUGE_ALLOW4K, 1, 0, ONE_HUGE_PIN4K, 2, allow);
    puts("PASS huge_reason_test");
}
