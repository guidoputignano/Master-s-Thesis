"""Leave-out tests with the switch interval refitted.

The six leave-out tests of calibrate.leave_out hold the switch shear tau_x at the value of the full fit
(5.5 Pa), so they do not test the switch. Here each group is left out and the model is refitted on the
remaining training values in each of the four tau_x intervals, with the code path of the full fit
(calibrate.fit_point, as called by calibrate.stage_point): fresh Latin-hypercube starts in every interval,
never seeded from the full fit, the best 8 polished, each interval polished once more from the best point of
every other interval (cross-seeding), and the grid polish of the thresholds J* and D_c. The interval weights
use the rule of calibrate.stage_ensemble, w_i proportional to (width_i) exp(-delta chi2_i / (2 T)), with T
the Birge ratio of the refit.

Groups: the six of calibrate.LEAVE_OUT; every flat-COC value under flow of Robotti 2014 (the data that place
the switch in the full fit); and the flat-COC values at 4, 5 and 6 Pa only.

    python -m conditioning.leaveout_switch [--processes 2] [--starts 120]
        -> results/conditioning/leaveout_switch.json (written after every group, 'complete' false until the end)
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from . import calibrate as C
from . import model as M
from . import observations as O

# Flat-COC protocols under flow, from the shears of Robotti 2014 Figs. 6-8 (observations.ROB_FLOW; the protocol
# names are built there as f"rob14_coc_flat_{tau:g}")
FLAT_COC = tuple(f"rob14_coc_flat_{t:g}" for t in O.ROB_FLOW["coc_flat"]["tau"])
FLAT_COC_SWITCH_SHEARS = (4.0, 5.0, 6.0)
FLAT_COC_4_5_6 = tuple(f"rob14_coc_flat_{t:g}" for t in O.ROB_FLOW["coc_flat"]["tau"] if t in FLAT_COC_SWITCH_SHEARS)
NAME_FLAT = "flat COC, every shear under flow (Robotti Figs. 6-8)"
NAME_FLAT_456 = "flat COC at 4, 5 and 6 Pa"
GROUPS = dict(C.LEAVE_OUT)
GROUPS[NAME_FLAT] = FLAT_COC
GROUPS[NAME_FLAT_456] = FLAT_COC_4_5_6
GROUP_REASONS = {
    **{k: "calibrate.LEAVE_OUT, the six leave-out groups of the paper (Methods, 'Leave-out tests')" for k in C.LEAVE_OUT},
    NAME_FLAT: "the data that place the switch in the full fit: moving tau_x from 5-6 Pa to the next interval, 1.4-4 Pa, "
               "costs most on the flat COC at 5 and 4 Pa (the paper's bill of terms, Table 2; recomputed here in "
               "full_fit.per_protocol_cost). The COC gratings are kept. The static flat-COC reference "
               "rob14_static_flat is kept: see static_flat_reference",
    NAME_FLAT_456: "the flat-COC values at the shears that bound the intervals 4-5 and 5-6 Pa; separate protocols in "
                   "observations.py, one per shear",
}

N_STARTS = 120          # fresh Latin-hypercube starts per interval, as the full fit (calibrate.stage_point)
SEED0 = 41000           # LHS seed of group g: SEED0 + 100 g (+ 10 lo inside fit_point)
PASS_RMS_Z = 2.0        # calibrate.leave_out: a group passes when its rms z is at most 2
CONVERGED_TOL = 0.05    # calibrate.leave_out: converged when the retained chi2 is within 0.05 of the full fit's
SWITCH = "5-6"          # interval of the full fit (calibration.json point.interval)
# f_coc scan (check of whether the retained data constrain f_coc): its whole search range from model.PARAMS on a
# log grid of 20 points per decade (numerical setting; the min and max of the left-out rms z on the 10-per-decade
# subgrid are stored too, as the refinement check)
F_COC_PER_DECADE = 20
# a change of the retained chi2 below this over the whole f_coc range is round-off: f_coc does not enter
F_COC_FLAT_TOL = 1e-9


def label(iv):
    return f"{iv[0]:g}-{iv[1]:g}"


LABELS = [label(iv) for iv in M.TAU_X_INTERVALS]
WIDTH = {label(iv): iv[1] - iv[0] for iv in M.TAU_X_INTERVALS}
MID = {label(iv): 0.5 * (iv[0] + iv[1]) for iv in M.TAU_X_INTERVALS}


def interval_weights(chi2, T):
    """Posterior weights of the tau_x intervals: w_i proportional to width_i exp(-(chi2_i - chi2_min) / (2 T)),
    the rule of calibrate.stage_ensemble (uniform prior on [1.4, 8] Pa, likelihood flat inside an interval)."""
    c0 = min(chi2.values())
    w = {k: WIDTH[k] * np.exp(-(c - c0) / (2.0 * T)) for k, c in chi2.items()}
    tot = sum(w.values())
    return {k: float(v / tot) for k, v in w.items()}


def birge(c, n, k=C.N_K):
    """T = max(1, chi2_min / (n - k)), as calibrate.stage_point (k = 22 as in the full fit)."""
    return float(max(1.0, c / (n - k)))


def retained_shears(pb):
    return sorted(float(s) for s in np.unique(np.round(pb.shear[pb.shear > 0], 6)))


def equivalent_intervals(shears):
    """Classes of intervals with the same chi2 function: tau_x enters only through the sign of (tau - tau_x) at
    every protocol shear, so two intervals are the same problem when no retained shear lies between them."""
    sig = {lab: tuple(np.sign(np.asarray(shears) - MID[lab]).astype(int)) for lab in LABELS}
    classes = []
    for lab in LABELS:
        for cl in classes:
            if sig[cl[0]] == sig[lab]:
                cl.append(lab)
                break
        else:
            classes.append([lab])
    return classes


def full_fit_thetas(cal):
    return {lab: M.theta_vector(cal["point"]["multistart"][lab]["theta"]) for lab in LABELS}


def per_protocol_cost(pb, th_from, th_to, top=4):
    """Change of the per-protocol sum of z^2 from th_from to th_to (largest rises first)."""
    _, a = C.residual_table(pb, th_from)
    _, b = C.residual_table(pb, th_to)
    d = sorted(((b[p] - a[p], p) for p in a), reverse=True)
    return [dict(protocol=p, dchi2=float(v)) for v, p in d[:top]]


def f_coc_check(pr, pa, msk, th):
    """Retained chi2 and left-out rms z over the whole f_coc search range, the other parameters held."""
    lo, hi = M.PARAMS["f_coc"].lo, M.PARAMS["f_coc"].hi
    nd = int(round(np.log10(hi / lo)))
    grid = np.logspace(np.log10(lo), np.log10(hi), nd * F_COC_PER_DECADE + 1)
    c, r = [], []
    for f in grid:
        t = np.array(th, float)
        t[M.IDX["f_coc"]] = f
        c.append(pr.chi2(t))
        z = pa.z(t)[msk]
        r.append(float(np.sqrt(np.mean(z ** 2))))
    c, r = np.array(c), np.array(r)
    half = r[::2]
    flat = bool(np.max(np.abs(c - pr.chi2(th))) < F_COC_FLAT_TOL)
    return dict(f_coc_at_refit=float(th[M.IDX["f_coc"]]), grid=[float(lo), float(hi), len(grid)],
                max_abs_dchi2_retained=float(np.max(np.abs(c - pr.chi2(th)))),
                f_coc_constrained_by_retained_data=not flat,
                left_out_rms_z_min=float(r.min()), left_out_rms_z_max=float(r.max()),
                f_coc_at_min_rms_z=float(grid[int(np.argmin(r))]),
                left_out_rms_z_min_max_half_grid=[float(half.min()), float(half.max())],
                passes_for_some_f_coc=bool(r.min() <= PASS_RMS_Z), passes_for_every_f_coc=bool(r.max() <= PASS_RMS_Z))


def refit_group(g, name, protos, cal, n_starts=N_STARTS, processes=2, log=print):
    t0 = time.time()
    pspec = dict(exclude=list(protos))
    res, lab_raw = C.fit_point(pspec, n_starts=n_starts, seed=SEED0 + 100 * g, processes=processes, log=log)
    pr = C.get_problem(pspec)
    pa = C.Problem("train")
    prot = np.array([o.protocol for o in pa.obs])
    msk = np.isin(prot, protos)
    n = len(pr.y)
    assert n == int((~msk).sum()) and msk.sum() > 0
    shears = retained_shears(pr)
    classes = equivalent_intervals(shears)
    cls_of = {lab: cl for cl in classes for lab in cl}
    th_full = full_fit_thetas(cal)

    # each interval's best refit; an interval in the same class as another (same chi2 function) also gets the
    # other's best point with its own tau_x, if lower (checked: the transferred chi2 is recomputed)
    th = {lab: M.theta_vector(res[lab]["best"]["theta"]) for lab in LABELS}
    own = {lab: float(res[lab]["best"]["chi2"]) for lab in LABELS}
    chi2, src = dict(own), {lab: "own refit" for lab in LABELS}
    for lab in LABELS:
        for other in cls_of[lab]:
            if other == lab:
                continue
            t = th[other].copy()
            t[M.IDX["tau_x"]] = MID[lab]
            c = pr.chi2(t)
            if c < chi2[lab] - 1e-9:
                chi2[lab], src[lab] = float(c), f"best point of {other} with tau_x = {MID[lab]:g} (same chi2 function)"
                th[lab] = t
    best = min(LABELS, key=lambda k: chi2[k])
    T = birge(chi2[best], n)
    w = interval_weights(chi2, T)

    # convergence: each interval's refit against the full fit's best point of that interval on the same data
    # (calibrate.leave_out uses the 5-6 Pa point); the seeded refits are a check only, never used above
    target = {lab: float(pr.chi2(th_full[lab])) for lab in LABELS}
    jobs, sps = [], {}
    for lab in LABELS:
        sp = C.Space(M.FIT_NAMES, fixed=dict(tau_x=MID[lab]))
        sps[lab] = sp
        jobs.append((pspec, sp.spec(), sp.y(th_full[lab]), 3000))
    with Pool(processes) as pool:
        seeded = pool.map(C._fit_job, jobs)

    rows = {}
    for i, lab in enumerate(LABELS):
        z = pa.z(th[lab])[msk]
        rms = float(np.sqrt(np.mean(z ** 2)))
        f = res[lab]["fresh"]
        rows[lab] = dict(
            chi2=chi2[lab], dchi2=chi2[lab] - chi2[best], weight=w[lab], chi2_source=src[lab],
            own_refit=dict(chi2=own[lab], from_=res[lab]["best"]["from_"], fresh_best=f["chi2"],
                           fresh_polished=sorted(f["polished"].values()),
                           stage1_quantiles_5_25_50=list(map(float, np.percentile(f["stage1"], [5, 25, 50]))),
                           cross_seeded=res[lab]["cross_seeded"]["chi2"],
                           grid_polish_history=res[lab]["grid_polish"]["history"]),
            target_full_fit_point=target[lab], converged=bool(chi2[lab] <= target[lab] + CONVERGED_TOL),
            seeded_check=dict(label="refit seeded from the full fit's best point of this interval (convergence check "
                                    "only; not used in the interval choice or the weights)",
                              chi2=float(seeded[i][1])),
            left_out_rms_z=rms, left_out_passed=bool(rms <= PASS_RMS_Z), left_out_z=z.tolist(),
            static_flat_prediction=float(C.Problem(only=["rob14_static_flat"]).predict(th[lab])[0]),
            theta=C._tdict(th[lab]))
    cost = {lab: per_protocol_cost(pr, th[best], th[lab]) for lab in LABELS if lab != best}
    best_cls = cls_of[best]
    rb, rs = rows[best], rows[SWITCH]
    out = dict(
        protocols=list(protos), n_left_out=int(msk.sum()), n_retained=n, reason=GROUP_REASONS[name],
        retained_protocol_shears_Pa=shears, equivalent_intervals=[cl for cl in classes if len(cl) > 1],
        intervals=rows, best_interval=best, best_interval_class=best_cls, chi2_best=chi2[best], temperature=T,
        weights=w, weight_switch_interval=w[SWITCH], best_is_5_6=bool(SWITCH in best_cls),
        rms_z_best=rb["left_out_rms_z"], rms_z_5_6=rs["left_out_rms_z"],
        passed_best=rb["left_out_passed"], passed_5_6=rs["left_out_passed"],
        converged_5_6=rs["converged"], all_converged=bool(all(r["converged"] for r in rows.values())),
        per_protocol_cost_vs_best=cost,
        f_coc=dict(best=f_coc_check(pr, pa, msk, th[best]), switch_interval=f_coc_check(pr, pa, msk, th[SWITCH])),
        retained_coc_protocols_under_flow=[p.name for p in pr.protocols
                                           if M.SURFACES[p.surface].coc and p.segments[0][1] > 0],
        n_starts=n_starts, seed=SEED0 + 100 * g, seconds=time.time() - t0)
    log(f"[{name}] best {best} (class {best_cls}) chi2 {chi2[best]:.3f}, T {T:.3f}; weights "
        + ", ".join(f"{k} {v:.3f}" for k, v in w.items())
        + f"; rms z best {rb['left_out_rms_z']:.2f}, 5-6 {rs['left_out_rms_z']:.2f}; 5-6 converged {rs['converged']} "
          f"({chi2[SWITCH]:.3f} vs target {target[SWITCH]:.3f}); {out['seconds']:.0f} s")
    return out


def problem_block(n_starts, processes):
    return dict(
        question="Do the training data without each group still place the switch shear tau_x in 5-6 Pa?",
        groups={k: dict(protocols=list(v), reason=GROUP_REASONS[k]) for k, v in GROUPS.items()},
        intervals=dict(value=LABELS, reason="the four intervals between consecutive training shears of the full fit "
                                            "(model.TAU_X_INTERVALS); kept for every group so that the weights compare "
                                            "with the full fit. Intervals that a group's retained shears no longer "
                                            "separate have the same chi2 function (listed per group)"),
        fit=dict(code="calibrate.fit_point (the code path of calibrate.stage_point): per interval n_starts fresh "
                      "Latin-hypercube starts (calibrate.Space.lhs), 300 evaluations each, the best 8 polished for 3000; "
                      "cross-seeding from every other interval's best; calibrate.grid_polish (up to 3 rounds)",
                 n_starts=n_starts, n_starts_reason="120 as the full fit (calibrate.stage_point); the timing of one "
                                                    "group and interval allowed it",
                 seed=f"{SEED0} + 100 g (+ 10 lo inside fit_point)",
                 seed_reason="numerical setting: distinct from the seeds of the full fit (1000 + 10 lo), the leave-out "
                             "refits (31000 + g), the sensitivity refits (5100 + i) and the bill (9100 + 17 i), so that "
                             "no start repeats one of theirs; the fit is never seeded from the full fit",
                 processes=processes, processes_reason="worker processes only; every fit is an independent job and the "
                                                       "results are collected in job order (calibrate.multistart)"),
        weights=dict(rule="w_i proportional to (interval width) exp(-delta chi2_i / (2 T)), uniform prior on [1.4, 8] Pa",
                     source="calibrate.stage_ensemble (calibration.json ensemble.interval_weights); interval_weights "
                            "here reproduces those weights from calibration.json point.intervals (tests)",
                     temperature="T = max(1, chi2_min / (n - k)) of the refit, n the retained values, k = 22 as in the "
                                 "full fit (Birge ratio; calibrate.stage_point)"),
        pass_rule=f"left-out rms z <= {PASS_RMS_Z:g} (calibrate.leave_out)",
        convergence_rule=f"an interval's retained chi2 within {CONVERGED_TOL:g} of the full fit's best point of that "
                         "interval on the same data, or below (calibrate.leave_out applies it to 5-6 Pa)",
        static_flat_reference=dict(
            protocol="rob14_static_flat", kept=True,
            reason="static reference (Robotti Fig. 8a CTRL) read at t = 0.01 h: the initial state, 45 deg on flats for "
                   "every parameter set (model: flats start with N = 1), so its chi2 term is a constant that cannot "
                   "move a fit or the interval choice; intervals.*.static_flat_prediction records the check"),
        f_coc_check=dict(rule="retained chi2 and left-out rms z at each refit over the whole f_coc search range "
                              f"[{M.PARAMS['f_coc'].lo:g}, {M.PARAMS['f_coc'].hi:g}], {F_COC_PER_DECADE} points per "
                              f"decade, the other parameters held; f_coc is unconstrained when the retained chi2 moves "
                              f"by less than {F_COC_FLAT_TOL:g}",
                         reason="f_coc multiplies only the ordering of native cells (model.py), and gratings start "
                                "fully ordered, so without the flat COC no retained value may depend on it"),
        equivalence_check="intervals in one class get the lower of their own refit and the other's best point with "
                          "their own tau_x (chi2_source names which)")


def full_fit_block(cal):
    pb = C.Problem()
    th = full_fit_thetas(cal)
    chi2 = {lab: float(cal["point"]["intervals"][lab]["chi2"]) for lab in LABELS}
    T = float(cal["point"]["temperature"])
    return dict(chi2=float(cal["point"]["chi2"]), interval=cal["point"]["interval"], temperature=T,
                intervals=chi2, weights_recomputed=interval_weights(chi2, T),
                weights_calibration_json=cal["ensemble"]["interval_weights"]["weights"],
                retained_protocol_shears_Pa=retained_shears(pb),
                per_protocol_cost=dict(rule="per-protocol sum of z^2 at the best point of each other interval minus "
                                            "that at the 5-6 Pa point (calibration.json point.multistart thetas)",
                                       costs={lab: per_protocol_cost(pb, th[SWITCH], th[lab], top=5)
                                              for lab in LABELS if lab != SWITCH}),
                leave_out_tau_x_fixed={k: dict(rms_z=v["rms_z"], passed=v["passed"])
                                       for k, v in cal.get("leave_out", {}).items()})


def summary(groups):
    return [dict(group=k, best_interval=g["best_interval"], best_interval_class=g["best_interval_class"],
                 best_is_5_6=g["best_is_5_6"], weight_5_6=g["weight_switch_interval"],
                 dchi2={lab: g["intervals"][lab]["dchi2"] for lab in LABELS},
                 rms_z_best=g["rms_z_best"], rms_z_5_6=g["rms_z_5_6"], passed_best=g["passed_best"],
                 passed_5_6=g["passed_5_6"], converged_5_6=g["converged_5_6"], all_converged=g["all_converged"],
                 f_coc_constrained=g["f_coc"]["best"]["f_coc_constrained_by_retained_data"])
            for k, g in groups.items()]


def run(log=print, processes=2, n_starts=N_STARTS, groups=None, on_group=None):
    """Refit every group (or the named ones) in the four intervals; returns the result dict. on_group(out) is
    called after each group with the partial result."""
    cal = C._read("calibration.json")
    names = list(GROUPS) if groups is None else list(groups)
    out = dict(problem=problem_block(n_starts, processes), full_fit=full_fit_block(cal), groups={}, complete=False)
    t0 = time.time()
    for name in names:
        g = list(GROUPS).index(name)
        log(f"== group {g}: {name} ({', '.join(GROUPS[name])})")
        out["groups"][name] = refit_group(g, name, GROUPS[name], cal, n_starts=n_starts, processes=processes, log=log)
        out["groups"] = {k: out["groups"][k] for k in GROUPS if k in out["groups"]}       # stored in GROUPS order
        out["summary"] = summary(out["groups"])
        out["seconds"] = time.time() - t0
        if on_group:
            on_group(out)
    out["complete"] = groups is None or set(names) == set(GROUPS)
    return out


NAME = "leaveout_switch.json"


def stage(log=print, processes=2):
    """Every group: the part 'leaveout_switch' of run_all. Writes leaveout_switch.json after each group ('complete'
    false until the end) and at the end."""
    from . import design as D
    res = run(log=log, processes=processes, on_group=lambda o: D.write(NAME, o))
    D.write(NAME, res)
    return res


if __name__ == "__main__":
    from . import design as D
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--starts", type=int, default=N_STARTS)
    ap.add_argument("--groups", nargs="+", type=int, default=None, help="group indices (default: all)")
    a = ap.parse_args()
    sel = None if a.groups is None else [list(GROUPS)[i] for i in a.groups]

    def log(*x):
        print(*x, flush=True)

    def save(o):
        D.write(NAME, o)
    res = run(log=log, processes=a.processes, n_starts=a.starts, groups=sel, on_group=save)
    save(res)
    log(json.dumps(res["summary"], indent=1, default=float))
