// Host test of the WAVE scheduler (one_sched.hpp part 6 and the Inkling2 adapter). g++ -std=c++17 -Wall -Wextra -Werror -I engine/src.
// L1 (5 Dec 2026): ported to the U8b form: the resolver and the row test take the table of a model (ink_one_sched::table(), ds4_one_sched::table()).
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "inkling2/ink_one_sched.h"
#include "dsv41/ds4_one_sched.hpp"   // the table of the second model (L1: the resolver takes the table of a model since U8b)
struct Rq { bool active = false; int prefill_pos = 0; int prompt_len = 0; double t_start = 0.0; std::vector<int> cached_prefix; };
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
int main() {
    // 1. the table
    CHECK(one_sched_wv_row_for(1) == nullptr);
    CHECK(one_sched_wv_row_for(2) != nullptr && one_sched_wv_row_for(2)->b_read == 5.0 && one_sched_wv_row_for(2)->t_join == 0.1 && one_sched_wv_row_for(2)->k == 2);
    CHECK(one_sched_wv_row_for(4) != nullptr && one_sched_wv_row_for(4)->b_read == 10.0 && one_sched_wv_row_for(4)->t_join == 0.1);
    // 2. decisions (core, pure)
    {
        one_sched_wv_slot s[2] = {{1, 0, 0.0, 0.0, 0}, {1, 1, 1.0, 0.0, 0}};   // writer 0, reader 1 arrived at 1.0
        unsigned char run[2]; int rd = -1;
        CHECK(one_sched_wv_decide(s, 2, 1.5, 0.1, 5.0, &rd, run) == ONE_SCHED_WV_WRITE && run[0] == 1 && run[1] == 0);   // reader waits (0.5 s < B)
        CHECK(one_sched_wv_decide(s, 2, 6.5, 0.1, 5.0, &rd, run) == ONE_SCHED_WV_READ && rd == 1 && run[0] == 0);       // 5.5 s > B: read
        CHECK(one_sched_wv_decide(s, 2, 6.0, 0.1, 5.0, &rd, run) == ONE_SCHED_WV_WRITE);                                 // exactly B: not more than B
    }
    {
        one_sched_wv_slot s[2] = {{1, 0, 0.0, 2.00, 0}, {1, 1, 1.9, 0.0, 0}};   // writer ready at 2.00, reader pending
        unsigned char run[2]; int rd = -1;
        CHECK(one_sched_wv_decide(s, 2, 2.05, 0.1, 5.0, &rd, run) == ONE_SCHED_WV_READ && rd == 1);   // joining writer (0.05 s < T): read first
        CHECK(one_sched_wv_decide(s, 2, 2.10, 0.1, 5.0, &rd, run) == ONE_SCHED_WV_WRITE && run[0] == 1);   // T over: the writer is active, the reader (0.2 s) waits
    }
    {
        one_sched_wv_slot s[3] = {{1, 0, 0.0, 0.0, 0}, {1, 0, 0.0, 0.0, 0}, {0, 0, 0.0, 0.0, 0}};   // no reader: all writers run (the forest step)
        unsigned char run[3]; int rd = -1;
        CHECK(one_sched_wv_decide(s, 3, 1.0, 0.1, 5.0, &rd, run) == ONE_SCHED_WV_WRITE && run[0] == 1 && run[1] == 1 && run[2] == 0);
    }
    {
        one_sched_wv_slot s[3] = {{1, 1, 3.0, 0.0, 0}, {1, 1, 2.0, 0.0, 0}, {1, 1, 4.0, 0.0, 0}};   // readers only: the oldest
        unsigned char run[3]; int rd = -1;
        CHECK(one_sched_wv_decide(s, 3, 5.0, 0.1, 5.0, &rd, run) == ONE_SCHED_WV_READ && rd == 1);
    }
    {   // one session = the parent order: one slot, a writer or a reader; the decision is the parent action (write; read)
        unsigned char run[1]; int rd = -1;
        one_sched_wv_slot w[1] = {{1, 0, 0.0, 0.0, 0}};
        CHECK(one_sched_wv_decide(w, 1, 9.0, 0.1, 5.0, &rd, run) == ONE_SCHED_WV_WRITE && run[0] == 1);
        one_sched_wv_slot r[1] = {{1, 1, 0.0, 0.0, 0}};
        CHECK(one_sched_wv_decide(r, 1, 9.0, 0.1, 5.0, &rd, run) == ONE_SCHED_WV_READ && rd == 0);
    }
    {   // FIX 1: a read that has started goes on, with an active writer and inside B (the parent read is atomic)
        one_sched_wv_slot s[3] = {{1, 0, 0.0, 0.0, 0}, {1, 1, 1.0, 0.0, 1}, {1, 1, 0.5, 0.0, 0}};   // writer; started reader (t 1.0); newer-arrival-order reader not started (t 0.5)
        unsigned char run[3]; int rd = -1;
        CHECK(one_sched_wv_decide(s, 3, 1.5, 0.1, 5.0, &rd, run) == ONE_SCHED_WV_READ && rd == 1 && run[0] == 0 && run[1] == 0 && run[2] == 0);
        one_sched_wv_slot t[3] = {{1, 0, 0.0, 0.0, 0}, {1, 1, 3.0, 0.0, 1}, {1, 1, 2.0, 0.0, 1}};   // two started readers: the oldest
        CHECK(one_sched_wv_decide(t, 3, 3.1, 0.1, 5.0, &rd, run) == ONE_SCHED_WV_READ && rd == 2);
        one_sched_wv_slot u[2] = {{1, 0, 0.0, 0.0, 1}, {1, 1, 1.0, 0.0, 0}};   // started flag on a writer is ignored
        CHECK(one_sched_wv_decide(u, 2, 1.5, 0.1, 5.0, &rd, run) == ONE_SCHED_WV_WRITE && run[0] == 1);
    }
    // 3. property: no reader waits longer than B plus one step plus the reads ahead of it. A toy engine, fixed seeds.
    for (int trial = 0; trial < 200; ++trial) {
        const double B = 0.5 + 0.5 * (trial % 5), T = 0.05 * (trial % 4), STEP = 0.04, MAXREAD = 1.3;
        unsigned s = 12345u + (unsigned) trial * 2654435761u;
        auto rnd = [&s]() { s = s * 1664525u + 1013904223u; return (s >> 8) & 0xffff; };
        const int P = 2 + trial % 3;
        std::vector<double> t_start(P, 0.0), t_ready(P, 0.0), rd_left(P), wr_left(P);
        std::vector<int> st(P, 1), left(P, 12);   // 1 reading, 2 writing, 0 idle
        double now = 0.0, worst = 0.0;
        for (int i = 0; i < P; ++i) { rd_left[i] = 0.1 + (rnd() % 120) / 100.0; wr_left[i] = 0.1 + (rnd() % 800) / 100.0; }
        for (int it = 0; it < 100000; ++it) {
            std::vector<one_sched_wv_slot> sl(P);
            bool any = false;
            for (int i = 0; i < P; ++i) { sl[i] = {st[i] != 0, st[i] == 1, t_start[i], t_ready[i], 0}; any = any || st[i] != 0; }
            if (!any) break;
            std::vector<unsigned char> run(P);
            int rs = -1;
            const int d = one_sched_wv_decide(sl.data(), P, now, T, B, &rs, run.data());
            if (d == ONE_SCHED_WV_READ) {
                const double w = now - t_start[rs]; if (w > worst) worst = w;
                now += rd_left[rs]; st[rs] = 2; t_ready[rs] = now;
            } else {
                int n = 0; for (int i = 0; i < P; ++i) n += run[i];
                CHECK(n > 0);
                now += STEP;
                for (int i = 0; i < P; ++i) if (run[i]) {
                    wr_left[i] -= STEP * (n == 1 ? 1.0 : 0.67);
                    if (wr_left[i] <= 0) {
                        if (--left[i] <= 0) st[i] = 0;
                        else { st[i] = 1; t_start[i] = now; rd_left[i] = 0.1 + (rnd() % 120) / 100.0; wr_left[i] = 0.1 + (rnd() % 800) / 100.0; }
                    }
                }
            }
        }
        CHECK(worst <= B + STEP + MAXREAD * P);
    }
    // 4. the resolver: the value wave
    {
        one_sched_legacy lg; std::memset(&lg, 0, sizeof(lg)); one_sched_res r;
        const one_sched_table& ti = ink_one_sched::table();
        const one_sched_table& td = ds4_one_sched::table();
        one_sched_resolve(&ti, "wave", &lg, 0, 0, &r); CHECK(!r.fault && r.policy == ONE_SCHED_WAVE && r.from_user);
        one_sched_leg_set(&ti, &lg, "INK_MSF", 1); one_sched_resolve(&ti, "wave", &lg, 0, 0, &r); CHECK(!r.fault && r.policy == ONE_SCHED_WAVE);   // the forest switches are the state of wave
        one_sched_legacy lgd; std::memset(&lgd, 0, sizeof(lgd));
        one_sched_resolve(&td, "wave", &lgd, 0, 0, &r); CHECK(r.fault);   // DeepSeek: no row yet
        one_sched_resolve(&ti, "forest", &lg, 0, 0, &r); CHECK(!r.fault && r.policy == ONE_SCHED_FOREST);   // the old value is unchanged
        CHECK(std::strcmp(one_sched_name(ONE_SCHED_WAVE), "wave") == 0 && one_sched_has(&ti, ONE_SCHED_WAVE) && !one_sched_has(&td, ONE_SCHED_WAVE));
        int n = 0; for (int i = 0; i < ti.nexps; ++i) if (ti.exps[i].policy == ONE_SCHED_WAVE) ++n;
        CHECK(n == 3);
    }
    // 5. the adapter: unset = off; wave = on; data override; the ready time
    {
        unsetenv("STRATA_ONE_SCHED");
        CHECK(ink_one_sched::apply(nullptr) && !ink_one_sched::on() && !ink_one_sched::wave_on());   // unset: the parent path
        setenv("STRATA_ONE_SCHED", "wave", 1);
        setenv("STRATA_ONE_WAVE_T_MS", "250", 1); setenv("STRATA_ONE_WAVE_B_MS", "7000", 1);
        CHECK(ink_one_sched::apply(nullptr) && ink_one_sched::on() && ink_one_sched::wave_on());
        const ink_one_sched::WaveParams* w = ink_one_sched::wave_params(2);
        CHECK(w != nullptr && w->t_join == 0.25 && w->b_read == 7.0 && w->k == 2);
        CHECK(ink_one_sched::wave_params(1) == nullptr);
        std::vector<Rq> q(2);
        q[0].active = true; q[0].prompt_len = 100; q[0].prefill_pos = 100; q[0].t_start = 1.0;   // a writer
        q[1].active = true; q[1].prompt_len = 100; q[1].prefill_pos = 10;  q[1].t_start = 9.5;   // a reader
        std::vector<unsigned char> run; int rs = -1;
        CHECK(ink_one_sched::wave_decide(q, 2, 10.0, &rs, run) == ONE_SCHED_WV_READ && rs == 1);   // the writer is first seen ready at 10.0: joining (T 0.25 s)
        CHECK(ink_one_sched::wave_decide(q, 2, 10.3, &rs, run) == ONE_SCHED_WV_READ && rs == 1);   // FIX 1: the read started at 10.0 goes on (T is over, the writer is active, B not passed)
        CHECK(ink_one_sched::wave_decide(q, 2, 17.0, &rs, run) == ONE_SCHED_WV_READ && rs == 1);   // the reader waited 7.5 s > B: read
    }
    {   // FIX 1 in the adapter: chunk 1 of a read runs (no writer active); the next call goes on with the same read although a writer is active and B has not passed
        std::vector<Rq> q(2);
        q[0].active = true; q[0].prompt_len = 100; q[0].prefill_pos = 100; q[0].t_start = 101.0;   // a writer
        q[1].active = true; q[1].prompt_len = 2000; q[1].prefill_pos = 0;  q[1].t_start = 101.2;  // a reader of 4 chunks
        std::vector<unsigned char> run; int rs = -1;
        CHECK(ink_one_sched::wave_decide(q, 2, 101.25, &rs, run) == ONE_SCHED_WV_READ && rs == 1);   // the writer is joining (0 s < T): read first; the read is marked started
        q[1].prefill_pos = 512;
        CHECK(ink_one_sched::wave_decide(q, 2, 101.6, &rs, run) == ONE_SCHED_WV_READ && rs == 1);    // T is over, the writer is active, B (7 s) not passed: the started read still goes on
        q[1].prefill_pos = 2000;   // the read is done: a writer
        CHECK(ink_one_sched::wave_decide(q, 2, 102.0, &rs, run) == ONE_SCHED_WV_WRITE && run[0] == 1 && run[1] == 1);
        q[1].t_start = 103.0; q[1].prefill_pos = 0;   // a new request in the slot: not started
        CHECK(ink_one_sched::wave_decide(q, 2, 103.1, &rs, run) == ONE_SCHED_WV_WRITE && run[0] == 1 && run[1] == 0);   // the new reader waits behind the active writer
    }
    // 6. one/p1-ink8b (16.20): the park of the other slots in a read step, per policy
    {
        one_sched_slot sl[4];
        std::memset(sl, 0, sizeof(sl));
        sl[0].active = 1; sl[0].reading = 0;   // a writer
        sl[1].active = 1; sl[1].reading = 1;   // the reader
        sl[2].active = 1; sl[2].reading = 1;   // a second reader
        sl[3].active = 0;                      // not active
        unsigned char kp[4];
        const int pol_parked[] = {ONE_SCHED_PARENT, ONE_SCHED_FOREST, ONE_SCHED_WAVE, ONE_SCHED_SER, ONE_SCHED_INTERLEAVE, ONE_SCHED_LCP};
        for (int policy : pol_parked) {   // today: one slot a read step
            CHECK(one_sched_read_step_keep(policy, sl, 4, 1, kp) == 1 && kp[0] == 0 && kp[1] == 1 && kp[2] == 0 && kp[3] == 0);
        }
        CHECK(one_sched_read_step_keep(ONE_SCHED_WAVEFRONT, sl, 4, 1, kp) == 2 && kp[0] == 1 && kp[1] == 1 && kp[2] == 0 && kp[3] == 0);   // wavefront: the writer stays, the second reader is parked
        sl[0].active = 0;   // no writer: the same as today
        CHECK(one_sched_read_step_keep(ONE_SCHED_WAVEFRONT, sl, 4, 1, kp) == 1 && kp[1] == 1);
        one_sched_slot one[1]; std::memset(one, 0, sizeof(one)); one[0].active = 1; one[0].reading = 1;   // one session: the read slot only
        CHECK(one_sched_read_step_keep(ONE_SCHED_WAVEFRONT, one, 1, 0, kp) == 1 && kp[0] == 1);
        {   // a reader and a writer both make progress in a mixed step; the second reader waits a bounded number of steps (the length of the first read)
            one_sched_slot t[3]; std::memset(t, 0, sizeof(t));
            int chunks_left[3] = {0, 4, 3}, w_tok = 0, steps = 0, a_done = 0, b_done = 0;
            t[0].active = 1; t[0].reading = 0; t[1].active = 1; t[1].reading = 1; t[2].active = 1; t[2].reading = 1; t[1].t_start = 1.0; t[2].t_start = 2.0;
            for (steps = 1; steps <= 20 && !b_done; ++steps) {
                const int rs = one_sched_oldest(t, 3, 1, nullptr);   // the read pick of the parent
                if (rs < 0) break;
                unsigned char k2[3];
                one_sched_read_step_keep(ONE_SCHED_WAVEFRONT, t, 3, rs, k2);
                CHECK(k2[0] == 1 && k2[rs] == 1);        // the writer and the reader are in the step
                ++w_tok;                                  // one decode row of the writer
                if (--chunks_left[rs] == 0) { t[rs].reading = 0; if (rs == 1) a_done = steps; else b_done = steps; }
            }
            CHECK(a_done == 4 && b_done == 7 && w_tok == 7);   // reader A after 4 steps, reader B after 4 + 3, the writer made a token in each of the 7 steps
        }
        // the wave flag that the serve loop reads: only the row wavefront sets it
        unsetenv("STRATA_ONE_SCHED"); unsetenv("STRATA_ONE_WAVE_T_MS"); unsetenv("STRATA_ONE_WAVE_B_MS");
        const char* vals[] = {"parent", "forest", "wave", "ser", "wavefront"};
        for (const char* v : vals) {
            unsetenv("INK_DPSSER"); unsetenv("INK_MSF"); unsetenv("INK_MSF2"); unsetenv("INK_MSFE2");   // apply() exports the old names of a policy
            setenv("STRATA_ONE_SCHED", v, 1);
            CHECK(ink_one_sched::apply(nullptr));
            CHECK((one_sched_wave_ref() != 0) == (std::strcmp(v, "wavefront") == 0));
        }
    }
    std::printf(fails ? "FAILED %d\n" : "wave_test OK\n", fails);
    return fails ? 1 : 0;
}
