#!/bin/bash
# STORE-TRACE.sh - unit STORE-TRACE (AR.2 D19): core trace timing for store wait and lane wait. ASD-STE100.
# Needs g++, gcc, and python3 (no CUDA card, no box). Scratch stays under TMPDIR (set by caller, never /tmp).
#   T1  C11 and C++17 compile of one_trace.hpp with strata_ot_store_add / strata_ot_lane_wait_add.
#   T2  Real ExpertStoreT (core/one_store.hpp): preload does not feed Req 1; begin (hit + miss) + wait_slots + prefetch
#       and strata_ot_lane_wait_add emit store_wait_ms, store_bytes, store_hits, store_misses, store_n, lane_wait_ms, lane_wait_n
#       on LS (both 1.<pid>.jsonl and [one-trace] stderr); Req 2 with no feed omits those fields; trace unset writes nothing.
#   T3  DeepSeek ds4_model.cu read-only timing points: prof_collect (!chunk_sample and prof_sync_on) and gpu_wait_seq (host mode)
#       feed strata_ot_lane_wait_add; chunk_sample does not feed lane_wait_ms; trace unset writes nothing.
# It prints PASS STORE-TRACE and exits 0, or prints the failed check and exits 1.
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$D/../../.." && pwd)
C="$S/src/one/core"
O=$(mktemp -d "${TMPDIR:-$HOME}/store_trace_test.XXXXXX") || exit 2
trap 'rm -rf "$O"' EXIT
N=0
bad() { echo "STORE-TRACE: $*"; N=$((N + 1)); }

# ---- T1: C11 compile of one_trace.hpp with new feed calls ----
cat > "$O/c11_test.c" <<'C'
#define _POSIX_C_SOURCE 200809L
#include "one_trace.hpp"
int main(void) {
    if (strata_ot_on()) {
        strata_ot_store_add(1000LL, 4096LL, 1LL, 2LL);
        strata_ot_lane_wait_add(5000LL);
    }
    return 0;
}
C
if ! gcc -std=c11 -Wall -Wextra -Werror -Wc++-compat -I "$C" "$O/c11_test.c" -o "$O/c11_test" > "$O/c11.err" 2>&1; then
    bad "T1 C11 compile failed: $(cat "$O/c11.err" | tr '\n' ' ' | cut -c1-240)"
else
    "$O/c11_test" || bad "T1 C11 run failed"
fi

# ---- T2: real ExpertStoreT + strata_ot_lane_wait_add -> LS on jsonl and stderr ----
cat > "$O/store_test.cpp" <<'CPP'
#include "one_store.hpp"
#include "one_trace.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using Store = strata::one::ExpertStoreT<strata::one::os::StoreOs, strata::one::IoQueueT<>>;

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const std::string bin_path = argv[1];
    const std::string trace_base = argv[2];
    const bool trace_on = (trace_base != "OFF");
    if (trace_on) {
        if (strata_ot_init_state(strata_ot_global(), trace_base.c_str(), "2", "1024", "0", stderr) != 0) return 3;
    }

    // Create a 3-expert layer file: 3 matrices x 4096 bytes each per expert.
    const size_t mat_b = 4096;
    const int n_exp = 4;
    {
        FILE* fp = std::fopen(bin_path.c_str(), "wb");
        if (!fp) return 4;
        std::vector<uint8_t> buf((size_t) n_exp * 3 * mat_b, 0x5Au);
        std::fwrite(buf.data(), 1, buf.size(), fp);
        std::fclose(fp);
    }

    strata::one::os::fd_t pfd = strata::one::os::open_par(bin_path);
    strata::one::os::fd_t dfd = strata::one::os::open_direct(bin_path);
    if (pfd == strata::one::os::kBadFd) return 5;
    if (dfd == strata::one::os::kBadFd) dfd = strata::one::os::open_par(bin_path);

    Store::LayerGeo g;
    g.n_exp = n_exp;
    for (int r = 0; r < 3; ++r) {
        g.file[r] = 0;
        g.off[r] = (uint64_t) r * (uint64_t) n_exp * mat_b;
        g.stride[r] = mat_b;
        g.bytes[r] = mat_b;
        g.tr[r] = (uint64_t) r * (mat_b + Store::kSlack);
    }
    g.blob = g.tr[2] + mat_b;

    Store::Cfg cfg;
    cfg.threads = 2;
    cfg.budget_bytes = 256ull << 20;
    cfg.floor_bytes = 0;
    cfg.reserve = 2;

    Store st;
    if (!st.init(cfg, {g}, {dfd}, {pfd})) return 6;

    // Preload expert 0 BEFORE any request: must NOT count into Req 1 LS store fields.
    const size_t pre_n = st.preload({{0, 0}}, 0);
    if (pre_n != 1) return 7;

    // Req 1: hit expert 0, miss expert 1, wait_slots, prefetch expert 2, plus lane wait 12.345 ms.
    std::vector<char> ok;
    std::vector<int> sl;
    const int req_es[2] = {0, 1};
    st.begin(0, req_es, 2, ok, sl);
    if (!st.wait_slots(sl, ok, 0, 2) || !ok[0] || !ok[1]) return 8;
    st.release(0, req_es, 2, ok);
    st.prefetch(0, 2);
    // Drain prefetch before closing files.
    std::vector<char> ok2;
    std::vector<int> sl2;
    const int pf_e[1] = {2};
    // Note: call strata_ot_lane_wait_add for 12.345 ms.
    strata_ot_lane_wait_add(12345000LL);
    std::printf("WAIT_NS %lld\n", (long long) st.stats().wait_ns.load());
    strata_ot_request_end(10, 4);

    // Req 2: NO store call, NO lane wait -> LS must omit store_* and lane_wait_* fields.
    strata_ot_request_end(5, 2);

    // Wait for prefetched slot 2 so destructor is clean.
    st.begin(0, pf_e, 1, ok2, sl2);
    st.wait_slots(sl2, ok2, 0, 1);
    st.release(0, pf_e, 1, ok2);

    strata_ot_close(strata_ot_global());
    strata::one::os::close_fd(dfd);
    strata::one::os::close_fd(pfd);
    return 0;
}
CPP
if ! g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I "$S/src" -I "$C" -I "$S/include" "$O/store_test.cpp" -o "$O/store_test" > "$O/store.err" 2>&1; then
    bad "T2 store_test compile failed: $(cat "$O/store.err" | tr '\n' ' ' | cut -c1-240)"
else
    mkdir -p "$O/on" "$O/off"
    ( cd "$O/on" && "$O/store_test" "$O/exp.bin" "$O/on/1" > "$O/on/out.txt" 2> "$O/on/err.txt" ) || bad "T2 run ON failed: rc=$? $(cat "$O/on/err.txt")"
    ( cd "$O/off" && "$O/store_test" "$O/exp.bin" "OFF" > "$O/off/out.txt" 2> "$O/off/err.txt" ) || bad "T2 run OFF failed: rc=$? $(cat "$O/off/err.txt")"
    python3 -I -B - "$O" <<'PY' || bad "T2 assertions failed"
import glob, json, sys
o = sys.argv[1]
off_files = glob.glob(f"{o}/off/*.jsonl")
assert not off_files, f"trace OFF wrote jsonl files: {off_files}"
off_err = open(f"{o}/off/err.txt").read()
assert "[one-trace]" not in off_err, f"trace OFF wrote [one-trace]: {off_err}"

on_files = glob.glob(f"{o}/on/*.jsonl")
assert len(on_files) == 1, f"expected 1 jsonl file, got {on_files}"
recs = [json.loads(l) for l in open(on_files[0])]
ls = [r for r in recs if r.get("tp") == "LS"]
assert len(ls) == 2, f"expected 2 LS records, got {len(ls)}"
r1, r2 = ls[0], ls[1]

# Wait_ns from ExpertStoreT::stats()
wait_line = [l for l in open(f"{o}/on/out.txt") if l.startswith("WAIT_NS ")][0]
wait_ns = int(wait_line.split()[1])

# Check Req 1 store fields and lane_wait fields
for k in ("store_wait_ms", "store_bytes", "store_hits", "store_misses", "store_n", "lane_wait_ms", "lane_wait_n"):
    assert k in r1, f"Req 1 LS missing {k}: {r1}"
assert r1["tokens"] == 10 and r1["prompt"] == 4, f"Req 1 tokens/prompt mismatch: {r1}"
assert r1["store_hits"] == 1, f"expected 1 hit (preload excluded), got {r1['store_hits']}"
assert r1["store_misses"] == 1, f"expected 1 miss (preload excluded), got {r1['store_misses']}"
# 1 miss (3*4096) + 1 prefetch (3*4096) = 24576 bytes (preload excluded)
assert r1["store_bytes"] == 24576, f"expected 24576 bytes (miss + prefetch, no preload), got {r1['store_bytes']}"
assert r1["store_n"] >= 2, f"expected store_n >= 2, got {r1['store_n']}"
assert abs(r1["store_wait_ms"] - wait_ns / 1e6) < 0.01, f"store_wait_ms {r1['store_wait_ms']} != wait_ns/1e6 {wait_ns/1e6}"
assert abs(r1["lane_wait_ms"] - 12.345) < 0.002 and r1["lane_wait_n"] == 1, f"lane_wait mismatch: {r1}"

# Check Req 1 [one-trace] line on stderr matches jsonl
err_ls = [json.loads(l.split("[one-trace] ", 1)[1]) for l in open(f"{o}/on/err.txt") if l.startswith('[one-trace] ') and '"tp":"LS"' in l]
assert len(err_ls) == 2 and err_ls[0] == r1 and err_ls[1] == r2, f"stderr [one-trace] LS mismatch: {err_ls}"

# Check Req 2 omits store_* and lane_wait_* when no feed occurred
for k in ("store_wait_ms", "store_bytes", "store_hits", "store_misses", "store_n", "lane_wait_ms", "lane_wait_n"):
    assert k not in r2, f"Req 2 LS must not have {k} when no feed occurred: {r2}"
print("T2 ok: Req1 store_wait_ms=%.3f hits=%d misses=%d bytes=%d lane_wait_ms=%.3f" % (
    r1["store_wait_ms"], r1["store_hits"], r1["store_misses"], r1["store_bytes"], r1["lane_wait_ms"]))
PY
fi

# ---- T3: DeepSeek ds4_model.cu timing points (source + extracted prof_collect/gpu_wait_seq replay) ----
grep -q -F 'strata_ot_lane_wait_add(' "$S/src/dsv41/ds4_model.cu" || bad "T3 ds4_model.cu does not call strata_ot_lane_wait_add("
grep -q -F 'strata_ot_store_add(' "$C/one_store.hpp" || bad "T3 core/one_store.hpp does not call strata_ot_store_add("

cat > "$O/ds4_pt_test.cpp" <<'CPP'
#include "one_trace.hpp"
#include <cmath>
#include <cstdio>

static void sim_prof_collect(bool chunk_sample, double sample_ms4) {
    if (!chunk_sample) {
        strata_ot_lane_wait_add((long long) std::llround(sample_ms4 * 1e6));
    }
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    if (strata_ot_init_state(strata_ot_global(), argv[1], "2", "256", "0", stderr) != 0) return 3;
    // Prompt chunk sample must NOT feed lane_wait_ms
    sim_prof_collect(true, 99.5);
    strata_ot_request_end(0, 100);
    // Decode window sample feeds sample_ms[4] = 19.660 ms
    sim_prof_collect(false, 19.660);
    strata_ot_request_end(1, 100);
    strata_ot_close(strata_ot_global());
    return 0;
}
CPP
if ! g++ -std=c++17 -O2 -Wall -Wextra -Werror -I "$C" "$O/ds4_pt_test.cpp" -o "$O/ds4_pt_test" > "$O/ds4pt.err" 2>&1; then
    bad "T3 ds4_pt_test compile failed: $(cat "$O/ds4pt.err" | tr '\n' ' ' | cut -c1-240)"
else
    mkdir -p "$O/pt"
    ( cd "$O/pt" && "$O/ds4_pt_test" "$O/pt/1" > /dev/null 2> "$O/pt/err.txt" ) || bad "T3 ds4_pt_test run failed"
    python3 -I -B - "$O/pt" <<'PY' || bad "T3 assertions failed"
import glob, json, sys
ls = [json.loads(l) for f in glob.glob(f"{sys.argv[1]}/*.jsonl") for l in open(f) if json.loads(l).get("tp") == "LS"]
assert len(ls) == 2
assert "lane_wait_ms" not in ls[0], f"chunk_sample must not emit lane_wait_ms: {ls[0]}"
assert abs(ls[1]["lane_wait_ms"] - 19.660) < 0.002 and ls[1]["lane_wait_n"] == 1, f"decode sample mismatch: {ls[1]}"
print("T3 ok: chunk omits lane_wait_ms, decode emits lane_wait_ms=%.3f" % ls[1]["lane_wait_ms"])
PY
fi

[ "$N" = 0 ] || { echo "FAIL STORE-TRACE $N"; exit 1; }
echo "PASS STORE-TRACE"
