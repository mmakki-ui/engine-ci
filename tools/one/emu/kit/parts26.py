"""parts26.py - PLAN-STEPS S1 (template stage 4 <-> 6), lane GAP, 26 Nov.
Built mechanism parts that kit-merged32 does not have. Each part takes SIZES (from the op graph, the engine source
data or the run state) and RATES (from data/rates26.json; each rate names its trace file and rows). No PC value and no
model value is in this file (standing rule 7). All times in ms unless the name says otherwise.

Parts (the numbers are the 8 items of the lane brief):
  P1 head_passes_ms      HC2 head: ceil(M / rows_a_pass) passes x the one-pass time.
  P2 kv_host_tail_ms     KV state: verify rows that visit host KV rows (pos >= kv_dev) in each global visit.
  P3 run_kind / plain_step_ms   loop count: drafts need L >= the tap count; a plain step = fixed + L x pass.
  P4 d2p_gain_ms         D2P: pooled MiB x the conversion ms a MiB of the drafter-layer S5_K entries (not the head tiles).
  P5 sf4_form_ms         SF4 expert kernel form: intercept (weight bytes) + M x the per-token term of the form.
  P5 kernel_form_ms      general form (26 Nov, POSTMORTEM-B10 5 step 1): one call of any kernel from its launch shape: bytes / rate,
                         CTAs against the SM count, blocks an SM (registers, shared bytes), per-token term, launch intercept.
                         kform_sites_delta_ms = a lever row as (call site, old kernel, new kernel, calls a step).
  P6 draft_latch         long context: drafts stop at the first position past the drafter context without E2.
  P7 ms_draft_gate       multisession: drafts only while one slot is active.
  P0 lever_run_state     the levers that ran, from the leg lever lines (a premise part; not a time).
"""
import math


def head_passes_ms(M, rows_a_pass, pass_ms):
    """P1. The HC2 head kernel serves rows_a_pass tree rows in one pass (engine template). A tree of M rows runs
    ceil(M / rows_a_pass) passes. pass_ms: the measured time of one pass (M <= rows_a_pass steps of a trace)."""
    if M <= 0:
        return 0.0
    return math.ceil(M / rows_a_pass) * pass_ms


def head_mix_ms(m_mix, rows_a_pass, pass_ms):
    """P1 over a step mix {M: share}."""
    return sum(s * head_passes_ms(int(m), rows_a_pass, pass_ms) for m, s in m_mix.items())


def kv_host_tail_ms(steps, kv_dev, n_glob, host_row_us):
    """P2. steps: [(pos, M)] of the run (the step sequence). For each step, the host KV rows of a global visit are
    max(0, pos + M - kv_dev); each of the M query rows reads each host row once over the link (mapped host memory),
    so a visit adds M x rows x host_row_us. host_row_us: the us a host row a query row (kit calibration map_read,
    M = 1 global visits of older records). Returns the sum over the steps (ms)."""
    t = 0.0
    for pos, M in steps:
        rows = max(0, pos + M - kv_dev)
        t += n_glob * M * rows * host_row_us / 1e3
    return t


def kv_dev_tokens(max_ctx, elastic_start, vram_fit_ctx=None, dev_frac=None, dev_align=None, auto_offload=False):
    """P2 size: the card KV positions from the engine planner (kit kvplan cells). Elastic path (one slot, the context
    fits the elastic start): the card keeps min(ctx, elastic_start) and the rest spills to host. Auto host offload:
    the card part is vram_fit_ctx x dev_frac, aligned down."""
    if auto_offload:
        return int(vram_fit_ctx * dev_frac) // dev_align * dev_align
    return min(max_ctx, elastic_start)


def run_kind(L, taps_min, slots_active=1, pos=0, draft_ctx=None, e2=False, draft_flag=True, anchor_pad=0):
    """P3, P6, P7. The step kind that the engine runs: 'tree' (drafted) or 'dec' (plain).
    - P3: the drafter reads the taps of taps_min loop passes; L < taps_min gives no taps, so no draft.
    - P6: without E2 the drafter stops at the first position past its context (draft_ctx); with E2 it stays on.
    - P7: drafts run only when one slot is active (the one-slot fast path)."""
    if not draft_flag or L < taps_min:
        return "dec"
    if slots_active != 1:
        return "dec"
    if draft_ctx is not None and pos + anchor_pad >= draft_ctx and not e2:   # anchor_pad: engine data (ink_cuda_backend.cu:732)
        return "dec"
    return "tree"


def plain_step_ms(L, fixed_ms, pass_ms):
    """P3. A plain (M = 1) step: the parts outside the loop body (fixed_ms) + L loop passes."""
    return fixed_ms + L * pass_ms


def d2p_gain_ms(pool_mib, need_mib, conv_ms_full):
    """P4. D2P keeps the BF16 form of pooled drafter entries, so their S5_K -> BF16 conversion goes away. The target
    is ONLY the drafter-layer entries (need_mib, conv_ms_full); the head tiles are not in the pool. A partial pool
    removes the conversion of its share of the bytes."""
    share = max(0.0, min(1.0, pool_mib / need_mib)) if need_mib > 0 else 0.0
    return share * conv_ms_full


def d2p_pool_mib(free_mib, reserve_mib, grow_mib, need_mib):
    """P4 size: the pool budget of the planner line ([ink-d2p] free - reserve - grow), at most the need."""
    return max(0.0, min(need_mib, free_mib - reserve_mib - grow_mib))


def sf4_form_ms(M, form):
    """P5. form = {"a": ms, "b": ms a row}: a = the weight-byte part (one read of the expert bytes), b = the per-token
    part (x staging and the issue-bound FMA work of one tree row). The MMA v2 form stages x in each of the
    kInkInter / 8 blocks of an expert, so its b is larger (s8k/patches/patch_ink_SF4MMAv2.py:123-197)."""
    return form["a"] + form["b"] * M


def sf4_delta_mix_ms(m_mix, old, new):
    """P5 over a step mix: the change of the SF4 expert time when the form changes."""
    return sum(s * (sf4_form_ms(int(m), new) - sf4_form_ms(int(m), old)) for m, s in m_mix.items())


# ---------------- P5 general: the kernel-form part (POSTMORTEM-B10.md 3.0 and 5 step 1) ----------------
# sf4_form_ms above is the special case of one fixed grid. kernel_form_ms takes the launch shape and gives the time of ONE call
# from 5 terms. Every PC value comes from rates["kform"]["pc"] (data/pc26.json); every model value (matrix shapes, formats,
# active experts) from rates["kform"]["matrices" / "formats" / "moe"] (config + op table + NACT record); every rate from
# rates["kform"]["fit"], fitted by derive26.py --kform on the rate rows (one row a (kernel, grid, M, trace), each with its trace).
class NoRateRow(KeyError):
    """A kernel with no rate row has no size (POSTMORTEM-B10.md 5 step 1): it gets a trace leg first."""


def _kf(rates):
    return rates["kform"] if "kform" in rates else rates


def kform_variant(kernel, M, rates):
    """The template variant of the kernel at M (the MAX_M dispatch of the engine): the smallest bound >= M."""
    fam = _kf(rates)["families"].get(kernel)
    if fam is None:
        raise NoRateRow(kernel)
    for v in fam.get("m_variants") or [None]:
        if v is None or M <= v:
            return v
    return fam["m_variants"][-1]


def kform_bytes(kernel, grid, M, rates, matrix=None):
    """Bytes a call and working CTAs. dense: the matrix of the call (rows = grid x rows_cta, or the matrix name);
    moe: the active experts at M (NACT record) x the bytes an expert part, working CTAs = active x CTAs an expert; small: 0."""
    K = _kf(rates)
    fam = K["families"].get(kernel)
    if fam is None:
        raise NoRateRow(kernel)
    kind = fam["kind"]
    if kind == "dense":
        if matrix is None:
            rows = grid * fam["rows_cta"]
            hit = [n for n, x in K["matrices"].items() if x["fmt"] == fam["fmt"] and rows - fam["rows_cta"] < x["rows"] <= rows]  # grid = ceil(rows / rows_cta)
            if not hit:
                raise NoRateRow("%s grid %d: no matrix of %d rows in %s" % (kernel, grid, rows, fam["fmt"]))
            matrix = hit[0]
        x = K["matrices"][matrix]
        f = K["formats"][x["fmt"]]
        return x["rows"] * x["K"] * f["bpv"] + x["rows"] * f["row_bytes"], grid
    if kind == "moe":
        mo = K["moe"]
        act = mo["active"][fam["pool"]]
        ms = sorted(int(m) for m in act)
        if M <= ms[0]:
            a = act[str(ms[0])] * M / ms[0]
        elif M >= ms[-1]:
            a = act[str(ms[-1])]
        else:
            lo = max(m for m in ms if m <= M); hi = min(m for m in ms if m >= M)
            a = act[str(lo)] if lo == hi else act[str(lo)] + (act[str(hi)] - act[str(lo)]) * (M - lo) / (hi - lo)
        per_e = grid / mo["n_experts"]
        return a * mo["bytes_e"][fam["pool"] + "." + fam["part"]], max(1.0, a * per_e)
    return 0.0, grid


def kform_grid(grid, M):
    """A grid of a lever row is a number or an expression in M from the data (for example "576*M": the SF4 launch)."""
    if isinstance(grid, str):
        return eval(grid, {"__builtins__": {}, "ceil": math.ceil}, {"M": M})
    return grid


def kform_terms(kernel, grid, block, M, rates, matrix=None, bytes_=None, variant=None):
    """The 5 terms of one call (us). (1) t_bw = bytes / the fitted rate of the family; (2) the CTAs a SM of the busiest SM
    against the SM count, in groups of the resident blocks (waves and tail); (3) the resident blocks an SM from the registers
    a thread, the shared bytes a block, the threads and the block limit; (4) the per-token term: seq groups x the KB a CTA x
    (a + b x tokens); (5) the launch intercept t0. Body = (t_bw^p + t_iss^p)^(1/p): the overlap of loads and issue."""
    K = _kf(rates)
    P, fam = K["pc"], K["families"].get(kernel)
    var = kform_variant(kernel, M, rates) if variant is None else variant
    grid = kform_grid(grid, M)
    base = kernel if (fam is None or fam["kind"] != "small") else "%s|%s" % (kernel, matrix)
    key = base if var is None else "%s@%d" % (base, var)
    fit = K["fit"].get(key)
    if fam is None or fit is None:
        raise NoRateRow(key)
    B, work = kform_bytes(kernel, grid, M, rates, None if fam["kind"] == "small" else matrix)
    if bytes_ is not None:
        B = bytes_
    block = fam.get("block_meas", block)   # the traced launch block wins over the caller's value
    lim = [P["max_blocks_sm"], P["max_threads_sm"] // block]
    if fam.get("regs"):
        lim.append(P["regs_sm"] // (fam["regs"] * block))
    if fam.get("smem_bytes"):
        lim.append(P["smem_sm_bytes"] // fam["smem_bytes"])
    bpsm = max(1, min(lim))
    per_sm = math.ceil(work / P["sm_count"])
    k = min(per_sm, bpsm)
    seq = math.ceil(per_sm / k)
    cb_kb = (B / work / 1e3) if B > 0 else 1.0   # kB (1e3 B) a working CTA
    t_bw = B / (fit["R_GBps"] * 1e3) if B > 0 else 0.0
    t_iss = seq * cb_kb * (fit["a"] + fit["b"] * M)
    p = fit["p"]
    body = (t_bw ** p + t_iss ** p) ** (1.0 / p)
    return {"us": fit["t0"] + body, "t0": fit["t0"], "t_bw": t_bw, "t_iss": t_iss, "bpsm": bpsm, "per_sm": per_sm,
            "seq": seq, "waves": math.ceil(work / (P["sm_count"] * bpsm)), "bytes": B, "work_ctas": work, "variant": var, "key": key}


def kernel_form_ms(kernel, grid, block, M, rates, matrix=None, bytes_=None, variant=None):
    """P5 general: the time of one call (ms) at the reference state of the rate rows. A kernel with no rate row raises
    NoRateRow (no size: a trace leg first)."""
    return kform_terms(kernel, grid, block, M, rates, matrix, bytes_, variant)["us"] / 1e3


def kform_sites_delta_ms(sites, m_mix, rates, state=1.0):
    """A lever row (POSTMORTEM-B10.md 5 step 1): sites = [{"old": (kernel, grid, block) or None, "new": (...) or None,
    "calls": calls a step, "matrix_old"/"matrix_new": optional}]. Returns the change of the step time (ms) over the step
    mix {M: share}, times the state factor of the control (the clock state of its trace). Signed: + = slower."""
    t = 0.0
    for m, s in m_mix.items():
        M = int(m)
        for st_ in sites:
            o = kernel_form_ms(*st_["old"], M, rates, st_.get("matrix_old")) if st_.get("old") else 0.0
            n = kernel_form_ms(*st_["new"], M, rates, st_.get("matrix_new")) if st_.get("new") else 0.0
            t += s * st_["calls"] * (n - o)
    return state * t


def ms_draft_gate(req_spans):
    """P7. req_spans: [(start_s, end_s)] of the requests of one batch. Returns the time spans with one active slot
    (the only spans that can draft) and with 2 or more (plain batched steps)."""
    ev = sorted([(a, 1) for a, _ in req_spans] + [(b, -1) for _, b in req_spans])
    n, last, one, many = 0, None, 0.0, 0.0
    for t, d in ev:
        if last is not None and t > last:
            if n == 1:
                one += t - last
            elif n > 1:
                many += t - last
        n += d
        last = t
    return {"one_slot_s": one, "many_slot_s": many}


def lever_run_state(levers):
    """P0. levers: the leg lever block {name: {"lines", "run", "skip"}}. A lever acts only when run > 0."""
    return {k: (v.get("run", 0) or 0) > 0 for k, v in (levers or {}).items()}



def accept_tps(profile, prompt_set, draft_class):
    """P8. Tokens a step of a drafted run. The verify is exact, so the accepted path is a function of the text: the prompt set
    (bench prompt length and seed, or the replay split) and the drafter numeric class (class A levers keep it; class B levers
    such as HC2-D and D2P change the trees). profile: {(prompt_set, draft_class): {"tps": gen / steps, "src": record}}.
    The KV place does not set it (ink-b1-3 t8: the card/host split equals the first/second half split of b3-1 with no host KV;
    accept26.py). A missing key raises KeyError: the part is unsized for that text (a fill run, not a guess)."""
    return profile[(prompt_set, draft_class)]["tps"]


# ---------------- fold27 parts (lane EMUFOLD27, 27 Nov; rates in data/rates26.json["fold27"], made by fold27.py) ----------------
def step_split_ms(step_ms, group_ms, traced_step_ms):
    """P9. Write step split of a set: the trace group ms a step (kernel ms / traced steps) scaled to an untraced step.
    The trace slows each kernel launch; the scale assumes the same slow-down for each group [U]. Returns {group: ms}."""
    k = step_ms / traced_step_ms
    return {g: v * k for g, v in group_ms.items()}


def read_ms_rows(rows_computed, ms_a_row, n_req, fixed_ms_a_req):
    """P10. Read ms after the prefix images (PFX): only the rows past the restored image are computed.
    read = rows computed x ms a computed row + requests x the fixed part (restore, last-token pass)."""
    return rows_computed * ms_a_row + n_req * fixed_ms_a_req


def read_lever_task_pct(read_pct, read_share, write_pct=0.0):
    """P10. Task change (%) of a lever from its read change and write change: the read share of the task (read ms / task ms)."""
    return read_pct * read_share + write_pct * (1.0 - read_share)


def chunk_lever_read_ms(save_ms_a_chunk, chunks):
    """P10b. A per-chunk read lever (PFWS form): the saving a computed chunk x the computed chunks (from the PP lines)."""
    return -save_ms_a_chunk * chunks


def df2_step_ms(a_step_ms, d_draft_ms, d_verify_ms):
    """P11. DFlash2 drafter step on a set: the DSpark step of the set (side A) + the draft change + the verify change
    (the room term: experts moved off the card by the DF2 rings; the M mix change of the DF2 trees). The deltas transfer
    from the set where they were measured when the target kernels of the verify did not change [U per transfer]."""
    return a_step_ms + d_draft_ms + d_verify_ms


def ms_a_token(step_ms, tokens_a_step):
    """P11. ms a token = step / tokens a step."""
    return step_ms / tokens_a_step


def room_verify_ms(steps_by_off, verify_by_off):
    """P11b. Verify ms a step under a room plan: steps at each experts-off count x the verify ms at that count / all steps."""
    n = sum(steps_by_off.values())
    return sum(c * verify_by_off[k] for k, c in steps_by_off.items()) / n


def leg_noise_unit(leg_sd_pct, n_test, n_ctl, k):
    """P12. Noise unit (%) of a T/C difference of leg means: k x the leg SD x sqrt(1/nT + 1/nC)."""
    return k * leg_sd_pct * (1.0 / n_test + 1.0 / n_ctl) ** (1.0 / (1.0 + 1.0))


def class_c_tps_band(record_pcts):
    """P13. Tokens a step of a class C lever (the answers change): not kept. Band [min record, 0], central the mean of
    [min record, 0]. record_pcts: tokens a step changes (%) of earlier class C records."""
    lo = min(record_pcts + [0.0])
    return {"lo": lo, "hi": 0.0, "central": lo / (1.0 + 1.0)}


def hold_transfer(base_hold, dev_gain, k_ratios):
    """P14. Selector training: hold-split change = k x the dev-split gain; k from the earlier records (mean).
    A k <= 0 means the dev gain does not reach the hold text."""
    k = sum(k_ratios) / len(k_ratios)
    return base_hold + k * dev_gain


def forest_step_ms(verify_m_ms, slope_ms_a_row, m_from, m_to, attn_ms_a_session, sessions, off_ms, draft_ms):
    """P15. Forest verify (K sessions in one verify pass): verify at M_to by the measured slope past M_from + the attention
    of each extra session (its own KV) + the room term (experts off the card) + K drafts. Returns ms of one forest step."""
    return verify_m_ms + (m_to - m_from) * slope_ms_a_row + (sessions - 1) * attn_ms_a_session + off_ms + sessions * draft_ms


def roof_bound_ms(kernel_ms, roof_ms):
    """P16. Upper bound of a class A kernel change at a fixed byte count: the gap to the DRAM roof (kernel - roof), never < 0."""
    return max(kernel_ms - roof_ms, 0.0)


# ---------------- fold28 parts (lane EMUFOLD28, 28 Nov; rates in data/rates26.json["fold28"], made by fold28.py) ----------------
def clock_scale_ms(part_ms, f_ref, f, a):
    """P17. One step part at an SM clock f: part_ms (at f_ref) x (f_ref / f) ^ a. a = 1: the part follows the SM clock (issue-bound);
    a = 0: the part does not follow it (DRAM-bound). The exponent of each part comes from traces at different clocks (clock_exponent)."""
    return part_ms * (f_ref / f) ** a


def clock_exponent(points):
    """P17. Least-squares exponent a of ms = c x f ^ -a over [(f MHz, ms)] points of one part (2 or more clocks, the same code)."""
    xs = [math.log(f) for f, _ in points]
    ys = [math.log(m) for _, m in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return -sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** (1 + 1) for x in xs)


def clock_step_ms(parts_ms, exps, f_ref, f, fixed_ms, k):
    """P17. Step at an SM clock f: k x (fixed part + the sum of the parts scaled by their exponents). k = untraced leg step / traced step."""
    return k * (fixed_ms + sum(clock_scale_ms(v, f_ref, f, exps[p]) for p, v in parts_ms.items()))


def thermal_clock_mhz(f0, f_inf, tau, i):
    """P18. SM clock of leg i of a steady-form job (no pause between legs): from the first-leg clock f0 down to the thermal-hold
    clock f_inf with the leg constant tau."""
    return f_inf + (f0 - f_inf) * math.exp(-i / tau)


def eq_clock_ratio(step_b, model_b, steps_ref, models_ref):
    """P17/P12b. Lever effect at an equal clock: (step_B / model at the B clock) / mean(step_ref / model at each ref clock).
    Returns the ratio (1 = no effect). steps_ref: the bracketing legs of the same code path."""
    r = [s / m for s, m in zip(steps_ref, models_ref)]
    return (step_b / model_b) / (sum(r) / len(r))


def class_b_tok_band(record_pcts):
    """P20. Tokens a step of a class B lever (other float order, the target verify keeps greedy): two-sided band
    [min record, max record] with 0 inside; the records of 28 Nov have both signs."""
    return {"lo": min(record_pcts + [0.0]), "hi": max(record_pcts + [0.0])}


def realized_factor(measured, predicted):
    """P21. Realized share of an estimated write change: least squares through 0 of the measured changes on the predicted changes."""
    return sum(m * p for m, p in zip(measured, predicted)) / sum(p * p for p in predicted)


def msf_step_ms(ver_a, ver_b, M, draft_ms, commit_ms):
    """P15b. Forest (MSF) step from its RUN records: verify = a + b x M rows, + the drafts + the commit of the step."""
    return ver_a + ver_b * M + draft_ms + commit_ms


def head_form_ms(rows, a_ms, b_ms):
    """P19. One head GEMV call (V x K weights) in a kernel form: a (the weight read) + b x rows M (the per-row x term).
    The form of each kernel (hc2p v4 rows with the shared x stage; hc2dl without it) has its own (a, b)."""
    return a_ms + b_ms * rows


# ---------------- fold28-2 parts (28 Nov 14:5x: b103 drafter TC, b102 MSF2 split, b107 KVOC2 64K + 32K N2) ----------------
def class_b_ms_tok_ratio_band(step_lo_r, step_hi_r, tok_lo_r, tok_hi_r):
    """P20b. Propagates the P20 class B tokens-a-step ratio band [tok_lo_r, tok_hi_r] into ms a token = step / tok_step.
    Fixes the b103 DF2BFTC miss where ms_token copied the step band and omitted P20 tokens-a-step variation."""
    return {"lo": step_lo_r / tok_hi_r, "hi": step_hi_r / tok_lo_r}


def class_answers_band(is_class_a):
    """P20c. Expected answers_equal band: [1, 1] only for class A levers; [0, 1] for class B levers (including drafter-only
    class B levers on v13 where INK_DNTC_VERIFY is not M-exact: b93 df2sl, b103 df2tc/df2bftc/both)."""
    return [1, 1] if is_class_a else [0, 1]


def msf_leg_split(steps_by_k, step_ms_by_k, emit_by_k, eng_read_s, ovl_s, fixed_s):
    """P15c. Multisession forest leg split (Neon MSF2-V2.md section 2): splits GPU decode steps by active concurrency K
    (solo K = 1 vs forest K >= 2), adds read time eng_read_s, read-write overlap ovl_s inside write_busy_s, and fixed_s
    overhead to produce eng_dec_s, w_tok, gpu_dec_tps, write_busy_s, write_tps, and task_s."""
    eng_dec_s = sum(steps_by_k[k] * step_ms_by_k[k] for k in steps_by_k) / 1e3
    w_tok = sum(steps_by_k[k] * emit_by_k[k] for k in steps_by_k)
    gpu_dec_tps = w_tok / eng_dec_s if eng_dec_s > 0.0 else 0.0
    write_busy_s = eng_dec_s + ovl_s
    write_tps = w_tok / write_busy_s if write_busy_s > 0.0 else 0.0
    task_s = eng_read_s + eng_dec_s + fixed_s
    return {"eng_dec_s": eng_dec_s, "w_tok": w_tok, "gpu_dec_tps": gpu_dec_tps,
            "write_busy_s": write_busy_s, "write_tps": write_tps, "task_s": task_s}


def share_clock_scale(base_val, sm_share, f_ref, f):
    """P17c / P22. Two-part SM/memory clock scaling from reference clock f_ref to clock f with SM-bound share sm_share."""
    return base_val * ((1.0 - sm_share) + sm_share * (f_ref / f))


# ---------------- fold28-3 parts (28 Nov 18:5x: b110 ILV, b106 MSF2 v2, b114/set14 class B length, b109 tier-2 CPUK) ----------------
def ms_sched_trade(read_tok, write_tok, est_dec_s, eng_read_s, ovl_in_write_s, ser_read_wait_s, fixed_s):
    """P15d. Multisession read-first vs DPS-SER scheduler trade (MS-V15.md sec 2): read-first moves prefill overlap
    ovl_in_write_s into write_busy_s (lowering reported write_tps) while cutting ser_read_wait_s out of read_busy_s
    (raising reported read_tps ~3x). Task wall time depends only on eng_read_s + est_dec_s + fixed_s."""
    read_busy_s = eng_read_s + ser_read_wait_s
    write_busy_s = est_dec_s + ovl_in_write_s
    read_tps = read_tok / read_busy_s if read_busy_s > 0.0 else 0.0
    write_tps = write_tok / write_busy_s if write_busy_s > 0.0 else 0.0
    gpu_dec_tps = write_tok / est_dec_s if est_dec_s > 0.0 else 0.0
    task_s = eng_read_s + est_dec_s + fixed_s
    return {"read_busy_s": read_busy_s, "write_busy_s": write_busy_s, "read_tps": read_tps,
            "write_tps": write_tps, "gpu_dec_tps": gpu_dec_tps, "task_s": task_s}


def class_b_task_length_ratio(read_ratio, ms_tok_ratio, w_tok_ratio, write_share):
    """P20d. Class B answer-length effect on raw task time vs fixed-length task time (ink-b114n2-1, ink-adopt-set14-2/-3,
    ink-b106msf2-2): raw task scales the write share by ms_tok_ratio * w_tok_ratio while task_fixed holds w_tok constant."""
    read_share = 1.0 - write_share
    return {"task_ratio": read_share * read_ratio + write_share * ms_tok_ratio * w_tok_ratio,
            "task_fixed_ratio": read_share * read_ratio + write_share * ms_tok_ratio}


def tier2_cpu_step_ms(base_step_ms, host_stall_ms, cpu_pool_ms, cpu_speedup):
    """P24. Forced tier-2 host-RAM expert decode step (ink-b109cpukv2-1, demote:11 at 64K / demote:4 at 8K):
    card GPU base step + PCIe/host-KV stall + CPU expert pool time divided by CPUK speedup."""
    return base_step_ms + host_stall_ms + cpu_pool_ms / cpu_speedup
