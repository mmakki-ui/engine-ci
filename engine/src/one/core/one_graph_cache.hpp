// core/one_graph_cache.hpp - the CUDA and HIP graph cache of the one engine (unit GRAPH of desk/qwen4/plan/rulings/ONE-MOVES-14dec.md, 14 Dec 2026). ASD-STE100.
// One body for each mechanism that a backend held as its own copy:
//   Key, Entry, Cache : the captured graphs of a runner (one for each key), the drop of all graphs, the prune of the graphs of the higher slots.
//   DropAll           : the same drop for a second owner of a cache (a session-memory executor).
//   Replay            : the capture and the replay of ONE graph (warm-up step, capture step, replay, eager path after a failure).
//   Slots             : the drop of a backend that keeps its graphs in fixed fields. The backend names each field one time (each_graph).
//   Refill            : a graph that is captured afresh in each call and refilled (unit U-GRAPH-DS, retire row DS-071): the kept executable graphs of one key, the refill by
//                       Api::exec_update, the new graph or the replace of the least recent idle one, the drop of all, the counts. The key is an int of the family.
// The driver calls come as a type Api (Exec, destroy_exec, ...). The CUDA Api and the HIP Api are at the end of the file. No model name, no model size, no switch.
#pragma once
#include <algorithm>
#include <cstddef>
#include <map>
#include <vector>

namespace one_graph_cache {

// The key of one captured step: a graph replays only for an equal key.
// is_tree = step form + 16 * slot. The forms: 0 = one token (solo), 2 = tree verify, 3 = forest verify (no slot), 10 = batched decode (no slot, M = the rows B).
struct Key {
    int M;
    int is_tree;
    int want_taps;
    int kv_fp8;   // the KV format of the kernels
    int passes;   // the pass count of the visit loop: a graph of one pass count never replays for another
    int gh;       // 0 = no host node; else 1 + the plan epoch of an armed host node graph (a plan event makes a new key)
    bool operator==(const Key& o) const {
        return M == o.M && is_tree == o.is_tree && want_taps == o.want_taps && kv_fp8 == o.kv_fp8 && passes == o.passes && gh == o.gh;
    }
};

template <class Exec>
struct Entry {
    Key key;
    Exec exec = nullptr;
};

// destroy one graph and clear the field
template <class Api>
inline void drop_exec(typename Api::Exec& e) {
    if (e) { Api::destroy_exec(e); e = nullptr; }
}

// The graph cache of a runner: the runner derives from it.
template <class Api>
struct Cache {
    using GraphKey = Key;
    using GraphEntry = Entry<typename Api::Exec>;
    std::vector<GraphEntry> graph_cache;
    std::vector<GraphKey> graph_failed;   // the keys whose capture failed: eager for that key only; the captured graphs stay

    // destroy every cached graph (graph_failed stays). Call it when no graph runs.
    void drop_all_graphs() {
        for (auto& e : graph_cache) if (e.exec) Api::destroy_exec(e.exec);
        graph_cache.clear();
    }
    // at a session close destroy the graphs that only a slot count above S_new uses: the forest graphs when S_new is 1, the batched graphs with B > S_new, the solo and tree graphs
    // of a slot >= S_new. Returns the count. Call it when no graph runs.
    int prune_graphs_above(int S_new) {
        int n = 0;
        for (size_t i = graph_cache.size(); i-- > 0;) {
            const GraphKey& k = graph_cache[i].key;
            const int lo = k.is_tree % 16, slot = k.is_tree / 16;
            const bool higher = (k.is_tree == 3 && S_new <= 1) || (k.is_tree == 10 && k.M > S_new) || ((lo == 0 || lo == 2) && slot >= S_new);
            if (!higher) continue;
            if (graph_cache[i].exec) Api::destroy_exec(graph_cache[i].exec);
            graph_cache.erase(graph_cache.begin() + static_cast<std::ptrdiff_t>(i));
            ++n;
        }
        return n;
    }
};

// The drop of all graphs of a cache, for a second owner of that cache: a member `DropAll<Api> name{runner};` and `name();` is the one body.
template <class Api>
struct DropAll {
    Cache<Api>& cache;
    void operator()() const { cache.drop_all_graphs(); }
};

// ONE captured graph. state: 0 = warm-up (one eager step, so a first-call init of the kernels is done before the capture), 1 = capture, 2 = replay, -1 = eager for good.
// gate false = the eager path, no state change. k0 = a pointer that the graph holds by value (a ring): another value stops the replay.
// note(graph, nodes) is the record of the caller: (1, the node count) = the graph is made; (0, 0) = the eager path.
// warm_first true (the default) = the warm-up step above runs first. warm_first false = no warm-up: the first call, and the first call after a drop, captures at once
// (the form of the Inkling2 DSpark drafter in the old binary 7ac71f77). The state after a failure is -1 for both forms: the caller reads it (a fault rule of the family).
template <class Api>
struct Replay {
    typename Api::Exec exec = nullptr;
    const void* cap_k0 = nullptr;
    int state = 0;
    int n_nodes = 0;

    template <class EmitFn, class NoteFn>
    void run(typename Api::Stream st, bool gate, const void* k0, EmitFn&& emit_body, NoteFn&& note, bool warm_first = true) {
        if (!gate) {
            note(0, 0);
            emit_body();
            return;
        }
        if (state == 0 && !warm_first) state = 1;
        if (state == 2 && exec != nullptr && cap_k0 == k0) {
            if (Api::launch(exec, st)) return;
            Api::clear_error();
            Api::destroy_exec(exec);
            exec = nullptr;
            state = -1;
        }
        if (state == 0) {
            emit_body();
            state = 1;
            return;
        }
        if (state == 1) {
            drop_exec<Api>(exec);
            typename Api::Graph gr = nullptr;
            if (Api::begin_capture(st)) {
                emit_body();
                if (Api::end_capture(st, &gr) && gr != nullptr) {
                    const size_t nn = Api::node_count(gr);
                    typename Api::Exec ex = nullptr;
                    if (Api::instantiate(&ex, gr) && ex != nullptr) {
                        Api::destroy_graph(gr);
                        exec = ex;
                        cap_k0 = k0;
                        n_nodes = static_cast<int>(nn);
                        state = 2;
                        note(1, n_nodes);
                        if (Api::launch(exec, st)) return;
                        Api::clear_error();
                        Api::destroy_exec(exec);
                        exec = nullptr;
                        state = -1;
                    } else {
                        Api::clear_error();
                        Api::destroy_graph(gr);
                        state = -1;
                    }
                } else {
                    Api::clear_error();
                    state = -1;
                }
            } else {
                Api::clear_error();
                state = -1;
            }
            note(0, 0);
        }
        emit_body();
    }

    // destroy the graph and start again at the warm-up step
    void drop() {
        drop_exec<Api>(exec);
        cap_k0 = nullptr;
        state = 0;
        n_nodes = 0;
    }
};

// A backend with its graphs in fixed fields (one field for each form) derives from this. Backend::each_graph(drop) calls drop(field) for each graph field,
// and it resets the key fields of that graph at the same place.
template <class Backend, class Api>
struct Slots {
    void invalidate_graph() {
        static_cast<Backend*>(this)->each_graph([](typename Api::Exec& e) { drop_exec<Api>(e); });
    }
};

// The counts of a Refill (the family prints them). kept = the graphs that the cache holds. The us_* sums are host time in microseconds of the made-and-launched calls.
struct RefillStats {
    long long launch = 0;       // graphs launched
    long long refill = 0;       // launches that refilled a kept graph (Api::exec_update)
    long long made = 0;         // graphs made (a new place, or a replace of an idle one)
    long long warm = 0;         // the first call of a key (run direct)
    long long busy = 0;         // calls with no idle graph and no room (run direct)
    long long fallback = 0;     // failures (the cache is off from the first one)
    long long other_topo = 0;   // refills that met another topology of the same node count
    long long vram = 0;         // free bytes that the makings took (Api::mem_free around each)
    int kept = 0;
    double us_cap = 0, us_pick = 0, us_launch = 0;
};

// A graph that is captured afresh in each call and refilled. Cache and Replay replay a captured graph unchanged. A graph that holds arguments which change in each call
// (a position, an offset) cannot be replayed: so each call captures its region again on the stream (nothing in the graph is older than its call), and a KEPT executable graph
// only takes the new capture (Api::exec_update: the same node count and kinds) once its last launch is done (its event). Else a new graph is made (a free place in the key and
// in all, or the least recent idle graph of the key is replaced), or the call runs direct. The key is an int that the family makes. per_key and max_all are data of the family.
// The caller runs the region itself when the answer is not Launched. One owner thread.
// run(key, stream, region, now): region() -> bool runs the work of the call (it runs once in the capture, or the caller runs it direct); now() -> ms is the clock of the family.
//   Launched : the region ran in the capture and the graph is launched on the stream. record_lost = the event after the launch failed (the cache is off from now).
//   Warm     : the first call of a key. The launchers make their one-time scratch outside any capture: the caller runs the region direct.
//   Busy     : no idle graph and no room: the caller runs the region direct.
//   Dead     : the cache is off for good after a failure: the caller runs the region direct.
//   Failed   : a driver call failed (what, text). The cache is off for good. The caller says it once, restores its state and runs the region direct.
//   Stuck    : the stream is still in capture after the end of the capture: the caller must stop the process (every later launch would be recorded, not run).
template <class Api>
struct Refill {
    using Exec = typename Api::Exec;
    using Event = typename Api::Event;
    using Graph = typename Api::Graph;
    using Stream = typename Api::Stream;
    using Err = typename Api::Err;
    struct Slot {
        Exec exec = nullptr;
        Event done = nullptr;           // recorded after each launch: the graph is refilled only once it is complete
        size_t nodes = 0;
        unsigned long long used = 0;    // tick at its last launch
    };
    struct Group {
        bool warm = false;
        std::vector<Slot> slot;
    };
    enum class Kind { Launched, Warm, Busy, Dead, Failed, Stuck };
    struct Out {
        Kind kind = Kind::Launched;
        const char* what = nullptr;     // Failed: the driver call that failed
        const char* text = nullptr;     // Failed: the error text of the driver
        bool record_lost = false;
    };
    int per_key, max_all;
    std::map<int, Group> group;
    RefillStats st;
    bool dead = false;                  // a failure: off for the rest of the process
    unsigned long long tick = 0;

    Refill(int per_key_, int max_all_) : per_key(per_key_), max_all(max_all_) {}
    bool empty() const { return group.empty(); }

    // destroy every graph and every event. Call it when no graph runs (the caller waits for its stream first).
    void drop_all() {
        for (auto& kv : group)
            for (Slot& e : kv.second.slot) {
                if (e.exec != nullptr) Api::destroy_exec(e.exec);
                if (e.done != nullptr) Api::event_free(e.done);
            }
        group.clear();
        st.kept = 0;
    }

    template <class Region, class Now>
    Out run(int key, Stream s, Region&& region, Now&& now) {
        Out out;
        if (dead) { out.kind = Kind::Dead; return out; }
        Group& K = group[key];
        if (!K.warm) {
            K.warm = true;
            ++st.warm;
            out.kind = Kind::Warm;
            return out;
        }
        const double t0 = now();
        if (!Api::begin_capture(s)) return fail("cudaStreamBeginCapture", Api::last_error());
        const bool ok = region();
        Graph gr = nullptr;
        const Err ce = Api::capture_end(s, &gr);
        if (Api::capturing(s)) { out.kind = Kind::Stuck; return out; }
        if (!ok || !Api::ok(ce) || gr == nullptr) {
            if (gr != nullptr) Api::destroy_graph(gr);
            return fail(!ok ? "a launch inside the capture" : "cudaStreamEndCapture", !Api::ok(ce) ? ce : Api::last_error());
        }
        size_t nn = 0;
        if (!Api::ok(Api::graph_nodes(gr, &nn))) {
            const Err ge = Api::last_error();
            Api::destroy_graph(gr);
            return fail("cudaGraphGetNodes", ge);
        }
        const double t1 = now();
        // a kept graph of the same node count, the most recent first, refilled only once its last launch is done (not ready is not an error)
        Slot* use = nullptr;
        std::vector<size_t> ord(K.slot.size());
        for (size_t i = 0; i < ord.size(); ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return K.slot[a].used > K.slot[b].used; });
        for (size_t i : ord) {
            Slot& e = K.slot[i];
            if (e.nodes != nn) continue;
            if (!Api::event_idle(e.done)) continue;
            if (Api::ok(Api::exec_update(e.exec, gr))) {
                use = &e;
                ++st.refill;
                break;
            }
            Api::clear_error();   // (another topology of the same size: the next one, or a new graph)
            ++st.other_topo;
        }
        if (use == nullptr) {   // a new graph: room in the key and in all, or the least recent idle graph of the key replaced
            int victim = -1;
            if (static_cast<int>(K.slot.size()) >= per_key || st.kept >= max_all) {
                for (size_t i = 0; i < K.slot.size(); ++i)
                    if (Api::event_idle(K.slot[i].done) && (victim < 0 || K.slot[i].used < K.slot[static_cast<size_t>(victim)].used)) victim = static_cast<int>(i);
                if (victim < 0) {   // (no idle graph to replace: this call direct)
                    Api::destroy_graph(gr);
                    ++st.busy;
                    out.kind = Kind::Busy;
                    return out;
                }
            }
            const size_t f0 = Api::mem_free();
            Slot e;
            Err ie = Api::exec_make(&e.exec, gr);
            if (Api::ok(ie)) ie = Api::event_make(&e.done);
            if (!Api::ok(ie)) {
                if (e.exec != nullptr) Api::destroy_exec(e.exec);
                Api::destroy_graph(gr);
                return fail("cudaGraphInstantiate", ie);
            }
            const size_t f1 = Api::mem_free();
            st.vram += static_cast<long long>(f0) - static_cast<long long>(f1);
            e.nodes = nn;
            if (victim >= 0) {
                Slot& old = K.slot[static_cast<size_t>(victim)];
                Api::destroy_exec(old.exec);
                Api::event_free(old.done);
                old = e;
                use = &old;
            } else {
                K.slot.push_back(e);
                ++st.kept;
                use = &K.slot.back();
            }
            ++st.made;
        }
        const double t2 = now();
        const Err le = Api::exec_launch(use->exec, s);
        if (!Api::ok(le)) {
            Api::destroy_graph(gr);
            return fail("cudaGraphLaunch", le);
        }
        if (!Api::ok(Api::event_record(use->done, s))) {   // (no event: no later refill could know that this launch is done: off from here)
            Api::clear_error();
            out.record_lost = true;
            dead = true;   // (the cache was on: this is the first failure)
        }
        use->used = ++tick;
        Api::destroy_graph(gr);
        ++st.launch;
        const double t3 = now();
        st.us_cap += (t1 - t0) * 1000.0;
        st.us_pick += (t2 - t1) * 1000.0;
        st.us_launch += (t3 - t2) * 1000.0;
        return out;
    }

private:
    Out fail(const char* what, Err e) {
        Api::clear_error();
        ++st.fallback;
        Out o;
        o.kind = Kind::Failed;
        o.what = what;
        o.text = Api::text(e);
        dead = true;   // (the cache was on: run returns Dead at its start, so each failure is the first)
        return o;
    }
};

}  // namespace one_graph_cache

// ---- the driver calls ------------------------------------------------------------------------------------------------------------------------------------
#if (defined(__HIPCC__) || defined(__HIP__)) && !defined(STRATA_HIP_GFX906)   // the HIP backend (it uses the fixed fields only)
#include <hip/hip_runtime.h>

namespace one_graph_cache {
struct HipApi {
    using Exec = hipGraphExec_t;
    static void destroy_exec(Exec e) { (void)hipGraphExecDestroy(e); }
};
}  // namespace one_graph_cache

#elif defined(__CUDACC__) || defined(STRATA_HIP_GFX906) || defined(CUDART_VERSION)   // the CUDA runner (STRATA_HIP_GFX906: the same names through the compat header; CUDART_VERSION: a host compiler that has read the CUDA runtime header, U-GRAPH-DS)
#include <cuda_runtime.h>

namespace one_graph_cache {
struct CudaApi {
    using Exec = cudaGraphExec_t;
    using Graph = cudaGraph_t;
    using Stream = cudaStream_t;
    static bool begin_capture(Stream st) { return cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess; }
    static bool end_capture(Stream st, Graph* g) { return cudaStreamEndCapture(st, g) == cudaSuccess; }
    static size_t node_count(Graph g) {
        size_t n = 0;
        (void)cudaGraphGetNodes(g, nullptr, &n);
        return n;
    }
    static bool instantiate(Exec* e, Graph g) { return cudaGraphInstantiate(e, g, nullptr, nullptr, 0) == cudaSuccess; }
    static void destroy_graph(Graph g) { cudaGraphDestroy(g); }
    static void destroy_exec(Exec e) { cudaGraphExecDestroy(e); }
    static bool launch(Exec e, Stream st) { return cudaGraphLaunch(e, st) == cudaSuccess; }
    static void clear_error() { (void)cudaGetLastError(); }
};
}  // namespace one_graph_cache
#endif

// The calls that Refill needs and CudaApi has not (unit U-GRAPH-DS). A separate struct, and only where the real CUDA runtime is read (nvcc, or a host compiler that has included its header): the gfx906 compat build of Inkling2 includes this file and meets no new CUDA name.
#if defined(__CUDACC__) || defined(CUDART_VERSION)
namespace one_graph_cache {
struct CudaRefillApi : CudaApi {
    using Event = cudaEvent_t;
    using Err = cudaError_t;
    static bool ok(Err e) { return e == cudaSuccess; }
    static const char* text(Err e) { return cudaGetErrorString(e); }
    static Err last_error() { return cudaGetLastError(); }
    static Err capture_end(Stream st, Graph* g) { return cudaStreamEndCapture(st, g); }
    // true when the stream is still in capture, or when the query fails (in both cases the caller stops the process)
    static bool capturing(Stream st) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        return cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone;
    }
    static Err graph_nodes(Graph g, size_t* n) { return cudaGraphGetNodes(g, nullptr, n); }
    static Err exec_make(Exec* e, Graph g) { return cudaGraphInstantiate(e, g, 0); }
    static Err exec_update(Exec e, Graph g) {
        cudaGraphExecUpdateResultInfo info{};
        return cudaGraphExecUpdate(e, g, &info);
    }
    static Err exec_launch(Exec e, Stream st) { return cudaGraphLaunch(e, st); }
    static Err event_make(Event* ev) { return cudaEventCreateWithFlags(ev, cudaEventDisableTiming); }
    static bool event_idle(Event ev) { return cudaEventQuery(ev) == cudaSuccess; }   // (not ready is not an error)
    static Err event_record(Event ev, Stream st) { return cudaEventRecord(ev, st); }
    static void event_free(Event ev) { (void)cudaEventDestroy(ev); }
    static size_t mem_free() {
        size_t f = 0, t = 0;
        (void)cudaMemGetInfo(&f, &t);
        return f;
    }
};
}  // namespace one_graph_cache
#endif
