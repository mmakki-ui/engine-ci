// ink_expert_fam.h - Shared C-ABI expert-port trampoline binding for strata_family::experts.
// Used by ink_one_port.h (Wrap::t_experts) and cuda/ink_runner.cuh (E2MoverBind) so no copy exists.
#pragma once

#include "ink_backend.h"

namespace ink2 {

template <InkBackend::ExpertPort* (*GetPort)(strata_family*), bool ClearBase = false>
struct ExpertPortBind {
    static void sync(strata_family* f) { GetPort(f)->sync(); }
    static int  d2d(strata_family* f, uint64_t a, uint64_t b, uint32_t bytes) {
        const auto& fn = GetPort(f)->d2d_swap;
        return (fn && fn(a, b, bytes)) ? 1 : 0;
    }
    static int  h2d(strata_family* f, int key, uint64_t off, uint32_t bytes) {
        InkBackend::ExpertPort* ep = GetPort(f);
        if constexpr (ClearBase) { if (f->expert_base != nullptr && ep->set_base) ep->set_base(f->expert_base); }
        return ep->h2d_reload(key, off, bytes) ? 1 : 0;
    }
    static void publish(strata_family* f, const int* ev, int nev, const int* mk, const uint64_t* mo, int nm) {
        InkBackend::ExpertPort* ep = GetPort(f);
        if constexpr (ClearBase) { if (f->expert_base != nullptr && ep->set_base) ep->set_base(f->expert_base); }
        ep->publish(ev, nev, mk, mo, nm);
    }
    static void restore_publish(strata_family* f, const int* k, const uint64_t* o, int n) {
        InkBackend::ExpertPort* ep = GetPort(f);
        if constexpr (ClearBase) { if (f->expert_base != nullptr && ep->set_base) ep->set_base(f->expert_base); }
        ep->restore_publish(k, o, n);
    }
    static const strata_fam_expert_row* table(strata_family* f, int* n, strata_fam_expert_copy* c) {
        InkBackend::ExpertPort* ep = GetPort(f);
        if (!ep->ok()) { if (n) *n = 0; return nullptr; }
        if (c != nullptr) {
            c->sync = &sync;
            c->d2d_swap = ep->d2d_swap ? &d2d : nullptr;
            c->h2d_reload = &h2d;
            c->publish = &publish;
            c->restore_publish = &restore_publish;
        }
        if (n != nullptr) *n = ep->n_rows;
        return ep->rows;
    }
};

}  // namespace ink2
