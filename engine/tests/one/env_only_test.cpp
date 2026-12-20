// env_only_test.cpp - the CUDA-free switch header compiles alone (the DeepSeek start includes only it) and a bad value exits 2.
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include "one_graph_host_env.hpp"
int main() {
    int fail = 0;
    unsetenv(one_graph_host::kEnv); if (one_graph_host::mode() != 0) ++fail;
    setenv(one_graph_host::kEnv, "1", 1); if (!one_graph_host::on()) ++fail;
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) { setenv(one_graph_host::kEnv, "x", 1); freopen("/dev/null", "w", stderr); (void)one_graph_host::mode(); _exit(0); }
    int st = 0; waitpid(pid, &st, 0);
    if (!(WIFEXITED(st) && WEXITSTATUS(st) == 2)) ++fail;
    std::printf(fail == 0 ? "PASS\n" : "FAILED\n");
    return fail;
}
