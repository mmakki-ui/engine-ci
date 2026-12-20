#define STRATA_ONE_NO_MAIN
#include "one_main.cpp"
#include <cassert>

namespace {
enum Mode { Off, On, NoPark, NoRoom, AllocFail, Missing, AsyncFail, SyncFail };
Mode mode;
int allocs, frees, direct, asyncs, streams, bursts;
uint32_t buffer;
long long booked;

int allocate(void** out, size_t n, unsigned flags) {
    ++allocs;
    booked = one_pin_total();
    assert(n == sizeof(buffer) && flags == 0);
    if (mode == AllocFail) return 1;
    *out = &buffer;
    return 0;
}
int release(void* p) { assert(p == &buffer); ++frees; return 0; }
int sync_context() { ++bursts; return 0; }
int sync_stream(void* s) { assert(!s); ++streams; return mode == SyncFail; }
int download(void* h, uint64_t d, size_t n) {
    ++direct;
    std::memcpy(h, reinterpret_cast<void*>(d), n);
    return 0;
}
int upload(uint64_t d, const void* h, size_t n) {
    ++direct;
    std::memcpy(reinterpret_cast<void*>(d), h, n);
    return 0;
}
int download_async(void* h, uint64_t d, size_t n, void* s) {
    assert(!s && h == &buffer);
    ++asyncs;
    if (mode == AsyncFail) return 1;
    std::memcpy(h, reinterpret_cast<void*>(d), n);
    return 0;
}
int upload_async(uint64_t d, const void* h, size_t n, void* s) {
    assert(!s && h == &buffer);
    ++asyncs;
    if (mode == AsyncFail) return 1;
    std::memcpy(reinterpret_cast<void*>(d), h, n);
    return 0;
}
}

extern "C" void* __wrap_dlopen(const char*, int) { return &buffer; }
extern "C" void* __wrap_dlsym(void*, const char* name) {
    const std::string key(name);
    if (key == "cuMemcpyDtoH_v2") return reinterpret_cast<void*>(download);
    if (key == "cuMemcpyHtoD_v2") return reinterpret_cast<void*>(upload);
    if (key == "cuCtxSynchronize") return reinterpret_cast<void*>(sync_context);
    if (key == "cuMemHostAlloc") return reinterpret_cast<void*>(allocate);
    if (key == "cuMemFreeHost") return reinterpret_cast<void*>(release);
    if (key == "cuMemcpyDtoHAsync_v2") return reinterpret_cast<void*>(download_async);
    if (key == "cuMemcpyHtoDAsync_v2") return reinterpret_cast<void*>(upload_async);
    if (key == "cuStreamSynchronize" && mode != Missing) return reinterpret_cast<void*>(sync_stream);
    return nullptr;
}

static void check(Mode which, const char* row, bool upload_first = false) {
    mode = which;
    booked = 0;
    allocs = frees = direct = asyncs = streams = bursts = 0;
    uint32_t dev[] = {0, 123}, host = 456;
    constexpr size_t n = sizeof(host);
    one_huge_state()->cap = mode == NoRoom ? n - 1 : n;
    strata_one_facts f{};
    for (const auto& spec : kRows)
        if (spec.required) strata_one_set(&f, spec.key, "1");
    if (row) strata_one_set(&f, "pair.park.pin_stage", row);
    const Rows rows = read_rows(&f);
    strata_one_facts_free(&f);
    const bool pinned = mode == On || mode == AsyncFail || mode == SyncFail;
    {
        auto park = DevKvCopy::probe(dev, n, rows);
        const auto& restore = park;  // both callbacks use the model-owned copy port
        assert(park.ready() && !park.d2h(-1, &host, n) && !restore.h2d(1, &host, n - 1));
        assert(allocs == 0 && one_pin_total() == 0);
        if (mode != NoPark) {
            if (upload_first) assert(restore.h2d(1, &host, n));
            else assert(park.d2h(1, &host, n));
            assert(one_pin_total() == (pinned ? static_cast<long long>(n) : 0));
            if (upload_first) { host = 0; assert(park.d2h(1, &host, n)); }
            else { dev[1] = 0; assert(restore.h2d(1, &host, n)); }
            assert(dev[0] == 0 && dev[1] == host && host == (upload_first ? 456u : 123u));
            assert(direct == (mode == On ? 0 : 2) && asyncs == (pinned ? 2 : 0));
            assert(streams == (pinned && mode != AsyncFail ? 2 : 0));
            assert(bursts == 0 && park.sync() && bursts == 1);
        }
        assert(allocs == (pinned || mode == AllocFail) && frees == 0);
        assert(booked == (allocs ? static_cast<long long>(n) : 0));
        park = DevKvCopy{};  // model close before the swap ledger check
        assert(!restore.ready() && frees == pinned && one_pin_total() == 0);
    }
    assert(frees == pinned && one_pin_total() == 0);
    std::printf("row=%s mode=%d alloc=%d free=%d pageable=%d async=%d stream=%d burst=%d ledger=%lld\n",
                row ? row : "missing", mode, allocs, frees, direct, asyncs, streams, bursts, one_pin_total());
}

int main() {
    check(Off, nullptr);
    check(Off, "0");
    check(NoPark, "1");
    check(On, "1");
    check(On, "1", true);
    for (Mode m : {NoRoom, AllocFail, Missing, AsyncFail, SyncFail}) check(m, "1");
    std::puts("PASS PARKCOPY");
}
