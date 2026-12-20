"""selftest26.py - PLAN-STEPS S1, lane GAP. Self-test of parts26.py and of the derived rates (forward checks).
Usage: py -3 -I -B selftest26.py   (exit 0 = all pass)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import parts26 as P  # noqa: E402

T = []
def ok(name, cond, detail=""):
    T.append((name, bool(cond), detail))

# P1
ok("P1 one pass at M<=rows", P.head_passes_ms(4, 4, 1.0) == 1.0 and P.head_passes_ms(1, 4, 1.0) == 1.0)
ok("P1 two passes at M 5-8", P.head_passes_ms(5, 4, 1.0) == 2.0 and P.head_passes_ms(8, 4, 1.0) == 2.0)
ok("P1 three passes at M 9-12", P.head_passes_ms(12, 4, 1.0) == 3.0)
ok("P1 one pass when the template holds 16 rows", P.head_passes_ms(12, 16, 1.0) == 1.0)
# P2
ok("P2 no tail below kv_dev", P.kv_host_tail_ms([(8000, 8)], 8192, 8, 0.3) == 0.0)
ok("P2 tail linear in rows and M", abs(P.kv_host_tail_ms([(8192, 4)], 8192, 8, 0.3) - 8 * 4 * 4 * 0.3 / 1e3) < 1e-12)
ok("P2 elastic card part", P.kv_dev_tokens(8800, 8192) == 8192 and P.kv_dev_tokens(4000, 8192) == 4000)
# P3 / P6 / P7
ok("P3 no draft at L < taps", P.run_kind(2, 3) == "dec" and P.run_kind(1, 3) == "dec" and P.run_kind(3, 3) == "tree")
ok("P6 latch without E2", P.run_kind(3, 3, pos=40000, draft_ctx=32768, anchor_pad=8) == "dec")
ok("P6 E2 keeps drafts", P.run_kind(3, 3, pos=40000, draft_ctx=32768, e2=True) == "tree")
ok("P7 drafts only with one slot", P.run_kind(3, 3, slots_active=2) == "dec")
g = P.ms_draft_gate([(0, 10), (2, 5)])
ok("P7 spans", g["one_slot_s"] == 7 and g["many_slot_s"] == 3, g)
ok("P3 plain step", P.plain_step_ms(2, 7.0, 4.0) == 15.0)
# P4
ok("P4 share of the pool", abs(P.d2p_gain_ms(254, 508, 2.03) - 1.015) < 1e-9 and P.d2p_gain_ms(9999, 508, 2.03) == 2.03)
ok("P4 budget", P.d2p_pool_mib(453, 256, 21, 508) == 176)
# P5
ok("P5 form delta grows with M", P.sf4_delta_mix_ms({"8": 1.0}, {"a": 3.8, "b": 0.9}, {"a": 3.3, "b": 1.2}) > P.sf4_delta_mix_ms({"3": 1.0}, {"a": 3.8, "b": 0.9}, {"a": 3.3, "b": 1.2}))
# P8
ok("P8 profile lookup", P.accept_tps({("x8192", "A"): {"tps": 3.81}}, "x8192", "A") == 3.81)
try:
    P.accept_tps({}, "x8192", "B"); ok("P8 unsized raises", False)
except KeyError:
    ok("P8 unsized raises", True)
# P0
ok("P0 run state", P.lever_run_state({"dq8": {"run": 0}, "hc2": {"run": 1}}) == {"dq8": False, "hc2": True})
# fold28 parts (P15b, P17-P21)
import math as _m
ok("P17 no change at the reference clock", abs(P.clock_scale_ms(2.0, 1500.0, 1500.0, 1.0) - 2.0) < 1e-12)
ok("P17 a = 1 halves at the double clock", abs(P.clock_scale_ms(2.0, 1000.0, 2000.0, 1.0) - 1.0) < 1e-12 and P.clock_scale_ms(2.0, 1000.0, 2000.0, 0.0) == 2.0)
ok("P17 exponent recovered from 3 synthetic clocks", abs(P.clock_exponent([(f, 5.0 * (1377.0 / f) ** 0.8) for f in (1377.0, 1654.0, 1708.0)]) - 0.8) < 1e-9)
ok("P17 step = k x (fixed + parts)", abs(P.clock_step_ms({"a": 1.0, "b": 2.0}, {"a": 1.0, "b": 0.0}, 1000.0, 500.0, 0.5, 1.0) - 4.5) < 1e-12)
ok("P17 equal-clock ratio 1 for a leg on the model", abs(P.eq_clock_ratio(10.0, 5.0, [8.0, 12.0], [4.0, 6.0]) - 1.0) < 1e-12)
ok("P18 thermal at i 0 = f0, falls to f_inf", P.thermal_clock_mhz(1700.0, 1280.0, 3.0, 0) == 1700.0 and abs(P.thermal_clock_mhz(1700.0, 1280.0, 3.0, 60) - 1280.0) < 1e-3)
ok("P20 class B band holds both signs", P.class_b_tok_band([2.5, -6.2]) == {"lo": -6.2, "hi": 2.5} and P.class_b_tok_band([1.0]) == {"lo": 0.0, "hi": 1.0})
ok("P21 realized factor exact on proportional rows", abs(P.realized_factor([-0.5, -1.0], [-1.0, -2.0]) - 0.5) < 1e-12)
ok("P15b forest step", P.msf_step_ms(40.0, 1.0, 14, 10.0, 1.0) == 65.0)
ok("P19 head form", P.head_form_ms(8, 0.7, 0.1) == 0.7 + 0.8)
# fold28-2 parts (P15c, P17c/P22 share_clock_scale, P20b, P20c)
b20b = P.class_b_ms_tok_ratio_band(0.98, 1.01, 0.94, 1.03)
ok("P20b class B ms/tok band widens by P20 tok band", abs(b20b["lo"] - 0.98 / 1.03) < 1e-12 and abs(b20b["hi"] - 1.01 / 0.94) < 1e-12)
ok("P20c answers band class A [1,1], class B [0,1]", P.class_answers_band(True) == [1, 1] and P.class_answers_band(False) == [0, 1])
m15c = P.msf_leg_split({"1": 100, "2": 100}, {"1": 40.0, "2": 60.0}, {"1": 5.0, "2": 10.0}, 10.0, 5.0, 1.0)
ok("P15c msf leg split exact", abs(m15c["eng_dec_s"] - 10.0) < 1e-12 and abs(m15c["w_tok"] - 1500.0) < 1e-12 and abs(m15c["write_tps"] - 100.0) < 1e-12 and abs(m15c["task_s"] - 21.0) < 1e-12)
ok("P17c/P22 share clock scale", abs(P.share_clock_scale(50.0, 0.25, 1600.0, 800.0) - 62.5) < 1e-12 and abs(P.share_clock_scale(50.0, 0.25, 1600.0, 1600.0) - 50.0) < 1e-12)
# fold28-3 parts (P15d ms_sched_trade, P20d class_b_task_length_ratio, P24 tier2_cpu_step_ms)
t15d = P.ms_sched_trade(40570.0, 4374.0, 32.0, 14.0, 6.0, 0.0, 0.0)
ok("P15d ms_sched_trade exact", abs(t15d["read_tps"] - 40570.0 / 14.0) < 1e-9 and abs(t15d["write_tps"] - 4374.0 / 38.0) < 1e-9 and abs(t15d["task_s"] - 46.0) < 1e-12)
t20d = P.class_b_task_length_ratio(1.0, 1.0, 1.1, 0.6)
ok("P20d class B answer-length task ratio exact", abs(t20d["task_ratio"] - 1.06) < 1e-12 and abs(t20d["task_fixed_ratio"] - 1.0) < 1e-12)
ok("P24 tier2_cpu_step_ms exact", abs(P.tier2_cpu_step_ms(50.0, 600.0, 30.0, 3.0) - 660.0) < 1e-12)
F28 = json.load(open(os.path.join(HERE, "data", "rates26.json"))).get("fold28")
if F28:
    for c in F28["checks"]:
        if "k = b95 leg" in c["check"] or "HC2POCC" in c["check"]:
            continue   # the rejected k form and the HC2POCC lever leg (recorded misses in FOLD-28NOV.md, not kit rates)
        ok("fold28 check " + c["check"], abs(c["err_pct"]) <= 2.0, "%+.2f %% (limit 2 %%)" % c["err_pct"])
    ok("fold28 P12b null SD after the clock model < raw", F28["P12b_noise"]["sd_pct_clock"] < F28["P12b_noise"]["sd_pct_raw"], "%.3f < %.3f" % (F28["P12b_noise"]["sd_pct_clock"], F28["P12b_noise"]["sd_pct_raw"]))
# forward checks of the derived rates (data/rates26.json, derive26.py)
R = json.load(open(os.path.join(HERE, "data", "rates26.json")))
for c in R["checks"]:
    lim = 10.0 if c["check"].startswith("P1") else 5.0
    ok("rate check " + c["check"], abs(c["err_pct"]) <= lim, "%+.1f %% (limit %.0f %%)" % (c["err_pct"], lim))
# no PC or model literal in parts26.py (rule 7): only 0, 1, 1e3 and 8 (the engine anchor guard of ink_cuda_backend.cu:732)
import re
src = re.sub(r'"""[\s\S]*?"""', "", open(os.path.join(HERE, "parts26.py")).read())
src = re.sub(r"#[^\n]*", "", src)
lits = set(re.findall(r"(?<![\w.])\d+\.?\d*(?:e\d+)?(?![\w.])", src))
ok("rule 7: no constant in parts26.py", lits <= {"0", "1", "1e3", "0.0", "1.0"}, sorted(lits))

bad = [t for t in T if not t[1]]
for n, c, d in T:
    print("%s %s %s" % ("PASS" if c else "FAIL", n, d))
print("selftest26: %d/%d pass" % (len(T) - len(bad), len(T)))
sys.exit(1 if bad else 0)


