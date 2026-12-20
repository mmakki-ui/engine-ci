// hold_input.hpp - test code only (not in the engine). ASD-STE100. C++17, Linux (it reads /proc).
// Why: the intake of the core (core/one_serve_slots.hpp, class Intake) reads the standard input in its own thread and the serve loop polls the queue of lines.
// The first request line wakes the loop; the second line may not be in the queue yet. Then the first step runs with one session only, and the order of the
// slots in the steps depends on the load of the host. This is the real-time rule of the intake, not a fault of the core. A test that checks an order of slots
// must not depend on it. The test family calls hold_input() in the main thread, in a call that the core makes AFTER the intake thread has started and BEFORE the
// loop reads its first line. The call returns when each input line that the test wrote is in the queue of the intake.
// How it knows: the intake thread has ended (the input file ended: the thread is gone) or it waits in read(0) (a fifo that the test holds open: the thread
// has consumed all bytes and has put all complete lines in the queue before it calls read again). No sleep decides the order; the sleep of 1 ms is only the poll step
// of the wait, and a limit of 30 seconds ends a wait that does not end (the process then exits 3 with a text).
#ifndef STRATA_TEST_HOLD_INPUT_HPP
#define STRATA_TEST_HOLD_INPUT_HPP

#include <dirent.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace holdin {

// True when each thread of this process, except the caller, is gone or waits in read on the file descriptor 0.
inline bool others_idle() {
    DIR* d = opendir("/proc/self/task");
    if (d == nullptr) return false;
    bool idle = true;
    const std::string me = std::to_string((long) syscall(SYS_gettid));
    while (dirent* e = readdir(d)) {
        if (e->d_name[0] == '.' || me == e->d_name) continue;
        std::string p = std::string("/proc/self/task/") + e->d_name + "/syscall";
        std::FILE* f = std::fopen(p.c_str(), "r");
        if (f == nullptr) {   // the thread ended between readdir and fopen; U15 (N-3): if its folder is still there, the host hides the file: say it one time
            static bool said = false;
            if (!said && access((std::string("/proc/self/task/") + e->d_name).c_str(), F_OK) == 0) { said = true; std::fprintf(stderr, "[hold_input] cannot read %s: the wait may end too early\n", p.c_str()); }
            continue;
        }
        char buf[128];
        const bool got = std::fgets(buf, sizeof buf, f) != nullptr;
        std::fclose(f);
        if (!got) { idle = false; break; }
        if (std::strncmp(buf, "0 0x0 ", 6) != 0) { idle = false; break; }   // syscall 0 = read, argument 1 = fd 0 (x86_64); "running" or other calls = not idle
    }
    closedir(d);
    return idle;
}

inline void hold_input() {
    for (int i = 0; i < 30000; ++i) {
        if (others_idle()) return;
        usleep(1000);
    }
    std::fprintf(stderr, "[hold_input] the intake thread did not end and did not wait in read(0) within 30 s\n");
    std::exit(3);
}

}  // namespace holdin

#endif  // STRATA_TEST_HOLD_INPUT_HPP
