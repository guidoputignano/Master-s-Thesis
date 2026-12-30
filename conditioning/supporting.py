"""Supporting numbers of the paper: values derived from the stored results or from short model runs.

    python -m conditioning.supporting [--threads N] [--processes N] [--groups GROUP ...]

Writes results/conditioning/supporting.json (through design.write). It reads calibration.json, bill.json,
design_map.json, experiment.json, switch_experiment.json, closed_loop.json and device.json, so it runs after
every other part of run_all. Every entry is a dict with its value(s) and a one-line 'what'.

Groups
------
bill_drivers            for each refit of the bill (removal, form change or addition), the rise of the summed z^2
                        of each experiment against the base refit, at the thetas stored in bill.json
switch_drivers          for each other tau_x interval, the rise of the summed z^2 of each experiment at its best fit
                        (calibration.json point.multistart) against the selected point fit
static_prefix           the path that waits in static culture for T_c - 8 h, holds the 8-Pa design level for 8 h and
                        then applies 8 Pa, evaluated at T_c of 8, 12 and 16 h on the 400 draws
leave_out_near_optimum  a further polish of each leave-out refit from its stored theta (free refit, then the
                        threshold grid polish of calibrate.grid_polish)
slow_ramp               the junction transient J = |tau - tau_h| on the ramp to 8 Pa over the whole 8-h window,
                        at the point fit and on the draws, against J*
half_order              time at which order across falls to half after the gradual drop, in the all-data fit and in
                        the leave-out refit of the gradual drop
recomputations          numbers that the text derives from stored results: residual summaries, the design map's
                        checks, the 8-Pa experiment, the closed loop, the device case, the repeats rule and a
                        cross-check of the model kernel against the bill's variant kernel
switch_silicone         chi2 of the silicone experiments when the switch moves from 5-6 to 1.4-4 Pa, in the full fit
                        and in the two flat-COC leave-out refits
interval_weights        weights of the four switch intervals under a prior uniform in shear or in log shear, with the
                        Birge ratio or T = 1, and the spread of q after the switch experiment under each
leave_out_chi2          a chi-square test of each leave-out group (sum of z^2 of the left-out values), with and
                        without the Birge ratio
switch_value            expected readiness of the 8-Pa design after the switch experiment at each constant level,
                        against the present design and perfect information
smooth_switch           the best smooth switch of the bill: its drive at the test levels, the angle at 8 h and q at
                        8 Pa under it
onset_timing            how sharp the onset of order is at 1.4 and 8 Pa, and when junctions and cells are lost in the
                        drop experiment on flat silicone
literature_constants    the Hill activation and the healing rate that candidate row e1 transfers from the
                        literature, recomputed from the published values

Experiments are named by the protocol names of observations.py; `experiments` gives the source of each.
"""
import argparse
import json
import time

import numpy as np

from . import bill as B
from . import calibrate as C
from . import design as D
from . import model as M
from . import observations as O

SELECTED_DESIGN_TAU = 8.0      # Pa, the target of the simulated experiment (design.experiment default, main case)
GRADUAL = "stef22_gradual"     # the gradual drop (Stefopoulos 2022 Fig. S5), observations.py
GRADUAL_GROUP = "gradual drop (Fig. S5)"   # its leave-out group, calibrate.LEAVE_OUT


def _read(name):
    return json.load(open(D.OUT / name))


def _e(value, what, **extra):
    d = dict(value=value, what=what)
    d.update(extra)
    return d


def experiments():
    """Protocol name -> its source (publication and figure), observations.py."""
    return {n: p.source for n, p in O.P.items()}


# ------------------------------------------------------------------------------------------------
# z^2 rise per experiment
# ------------------------------------------------------------------------------------------------
def _obs_key(pb):
    return [(o.protocol, o.quantity, o.time) for o in pb.obs]


def z2_rise(obs, z_base, z):
    """Per experiment (protocol), sum over its values of z^2 - z_base^2, sorted from the largest rise."""
    d = np.asarray(z) ** 2 - np.asarray(z_base) ** 2
    by = {}
    for o, dd in zip(obs, d):
        by[o.protocol] = by.get(o.protocol, 0.0) + float(dd)
    return dict(sorted(by.items(), key=lambda kv: -kv[1]))


def bill_drivers(b=None):
    """As the bill's driver column: base refit and each variant at their bill.json thetas, z of the 98 training values."""
    b = b or _read("bill.json")
    pb0 = C.get_problem(dict(flags={}))
    th0 = B.extend(np.array(b["base"]["theta"], float))
    z0 = pb0.residuals(th0)
    c0 = float(z0 @ z0)
    out = {"base_chi2": _e(c0, "chi2 of the bill's base refit at its stored theta (bill.json base)",
                           stored=b["base"]["chi2"])}
    for name, t in b["tests"].items():
        pb = C.get_problem(dict(flags=t["flags"]))
        if _obs_key(pb) != _obs_key(pb0):
            raise ValueError(f"bill variant {name!r} has other observations than the base")
        th = np.array([t["theta"][n] for n in B.NAMES], float)
        z = pb.residuals(th)
        by = z2_rise(pb0.obs, z0, z)
        out[name] = dict(
            dchi2=_e(float(z @ z) - c0, "rise of chi2 against the base refit, recomputed at the stored thetas",
                     stored=t["dchi2"], kind=t["kind"], dk=t["dk"]),
            by_experiment=_e(by, "rise of the summed z^2 of each experiment (protocol) against the base refit, "
                                 "largest first; the 'data that demand it' of the bill table"))
    return out


def switch_drivers(cal=None):
    """Each other tau_x interval at its best fit against the selected point fit (model, 98 training values)."""
    cal = cal or _read("calibration.json")
    pb = C.Problem()
    p = cal["point"]
    th0 = M.theta_vector(p["theta"])
    z0 = pb.z(th0)
    out = dict(selected=_e(p["interval"], "the tau_x interval of the point fit (Pa)"))
    for lab, ms in p["multistart"].items():
        if lab == p["interval"]:
            continue
        z = pb.z(M.theta_vector(ms["theta"]))
        out[lab] = dict(
            dchi2=_e(float(z @ z - z0 @ z0), "cost of the interval: chi2 of its best fit minus that of the selected fit",
                     stored=p["intervals"][lab]["dchi2"]),
            by_experiment=_e(z2_rise(pb.obs, z0, z), "rise of the summed z^2 of each experiment (protocol) at the "
                                                     "interval's best fit against the selected fit, largest first"))
    return out


# ------------------------------------------------------------------------------------------------
# Paths outside the family
# ------------------------------------------------------------------------------------------------
def _map_row(dm, tau, T_c, surface="silicone_flat"):
    for r in dm["rows"]:
        if r["surface"] == surface and abs(r["T_c"] - T_c) < 1e-9 and abs(r["target"] - tau) < 1e-9:
            return r
    raise KeyError((surface, T_c, tau))


def static_prefix(threads=2, dm=None, thetas=None):
    """Static culture for T_c - s, then the level L of the 8-Pa design at T_c = 8 h (design_map.json, a two-level path
    L for s h) for s h, then the target: the design shifted to the end of a longer window (three levels)."""
    dm = dm or _read("design_map.json")
    th = D.load_draws() if thetas is None else thetas
    tau = SELECTED_DESIGN_TAU
    ch = _map_row(dm, tau, D.T_C_EXPERIMENT)["chosen"]
    if ch["kind"] != "two-level":
        raise ValueError(f"the {tau:g}-Pa design at T_c {D.T_C_EXPERIMENT:g} h is not a two-level path: {ch['label']}")
    L, s = float(ch["params"]["L"]), float(ch["params"]["s"])
    out = dict(design=_e(ch["label"], "the design for 8 Pa at T_c 8 h (design_map.json) that the path repeats",
                         level_Pa=L, hold_h=s))
    for T_c in D.T_C_MAP:
        t = np.arange(D.n_steps(T_c, D.T_U)) * M.DT
        # 1e-9 h guards the comparison of record times against round-off (numerical setting, far below DT)
        sh = np.where(t < T_c - s - 1e-9, 0.0, np.where(t < T_c - 1e-9, L, tau))
        q = D.outcomes(sh[None], th, tau, T_c, threads=threads)["q"]
        J = float(D.objective(q)[0])
        row = _map_row(dm, tau, T_c)
        out[f"{T_c:g}"] = dict(
            J=_e(J, f"expected readiness of: static for {T_c - s:g} h, {L:g} Pa for {s:g} h, then {tau:g} Pa "
                    f"(T_c {T_c:g} h, {len(th)} draws)"),
            J_chosen_in_family=_e(row["chosen"]["J"], f"expected readiness of the path the map chooses at T_c "
                                                      f"{T_c:g} h ({row['chosen']['label']})"),
            gain_over_family=_e(J - row["chosen"]["J"], "three-level path minus the map's choice"))
    return out


def junction_transient(shear, t_J, m=M.M_SUB):
    """J = |tau - tau_h| at every sub-step, as the kernel computes it before each set-point update (no PP1).
    shear (n_steps,), t_J (n_sets,) -> (n_steps, m, n_sets)."""
    t_J = np.atleast_1d(np.asarray(t_J, float))
    h = M.DT / m
    dec = np.where(t_J > 0, np.exp(-h / np.where(t_J > 0, t_J, 1.0)), 0.0)
    tau_h = np.zeros_like(t_J)
    out = np.empty((len(shear), m, len(t_J)))
    for k, tau in enumerate(np.asarray(shear, float)):
        for i in range(m):
            out[k, i] = np.abs(tau - tau_h)
            tau_h = tau - (tau - tau_h) * dec
    return out


def slow_ramp(threads=2, thetas=None):
    """The ramp from static culture to 8 Pa over the whole 8-h window (design.Path ramp, d = T_c), then 24 h at 8 Pa."""
    tau, T_c = SELECTED_DESIGN_TAU, D.T_C_EXPERIMENT
    th_pt, _ = D.load_point()
    th = D.load_draws() if thetas is None else thetas
    sh = D.shear_paths([D.Path("ramp", d=T_c)], tau, T_c)[0]
    sets = np.vstack([th_pt[None], th])
    J = junction_transient(sh, sets[:, M.IDX["t_J"]])
    # check against the kernel: record k + 1 holds J of the last sub-step of step k
    rec = M.batch(sh[None], sets, "silicone_flat", None, np.arange(1, len(sh) + 1), ("J",), M.M_SUB, np.float64,
                  threads)["J"][0]
    dev = float(np.max(np.abs(rec.T - J[:, -1, :])))
    if dev > 1e-9:                                  # round-off bound (numerical setting): both compute the same recursion
        raise RuntimeError(f"junction transient differs from the kernel's record by {dev:g} Pa")
    Jmax = J.max(axis=(0, 1))
    kmax = int(np.argmax(J[:, :, 0].max(axis=1)))
    Jrec = float(rec[0].max())
    Js = sets[:, M.IDX["J_star"]]
    fires = (Jmax > Js) & (sets[:, M.IDX["k_f"]] > 0)
    return dict(
        path=_e(f"ramp 0 to {tau:g} Pa over {T_c:g} h, then {tau:g} Pa for {D.T_U:g} h", "the path"),
        max_J_point=_e(float(Jmax[0]), "largest junction transient (Pa) over every sub-step of the path, at the point fit",
                       at_h=float(kmax * M.DT)),
        max_J_point_recorded=_e(Jrec, "largest J (Pa) in the 5-min records of the model (J of the last sub-step of each "
                                      "step), at the point fit"),
        J_star_point=_e(float(Js[0]), "junction threshold J* (Pa) of the point fit"),
        fires_point=_e(bool(fires[0]), "whether the fast collapse fires anywhere on the path at the point fit"),
        n_draws_firing=_e(int(fires[1:].sum()), "draws in which the transient exceeds their J* somewhere on the path",
                          of=int(len(th))),
        max_J_over_J_star_draws_p5_p50_p95=_e(np.percentile(Jmax[1:] / Js[1:], [5, 50, 95]).tolist(),
                                               "ratio of the largest transient to J* over the draws (5, 50, 95 %)"),
        kernel_check_max_abs_Pa=_e(dev, "largest difference to the kernel's recorded J (last sub-step of each step)"))


def _half_times(theta, pr):
    t, sh = M.shear_array([pr])
    o = M.simulate_one(sh[:, 0], theta, pr.surface, fields=("C", "angle"))
    t_drop = float(sum(d for d, _, _ in pr.segments[:-1]))
    k0 = int(round(t_drop / M.DT))
    c0 = o["C"][k0 - 1]                            # as design.keys K4: C at the last record before the drop
    below = np.nonzero(o["C"][k0:] < 0.5 * c0)[0]
    t_c = float(t[k0 + below[0]]) if len(below) else None
    peak = float(np.max(o["angle"]))                # as Fig. 4b: angle halfway between its peak and 45 deg
    ka = np.nonzero((t >= t_drop) & (o["angle"] < 45.0 + 0.5 * (peak - 45.0)))[0]
    t_a = float(t[ka[0]]) if len(ka) else None
    return t_drop, t_c, t_a


def half_order(cal=None):
    cal = cal or _read("calibration.json")
    pr = O.P[GRADUAL]
    th_pt = M.theta_vector(cal["point"]["theta"])
    th_lo = M.theta_vector(cal["leave_out"][GRADUAL_GROUP]["theta"])
    t_drop, c_pt, a_pt = _half_times(th_pt, pr)
    _, c_lo, a_lo = _half_times(th_lo, pr)
    return dict(
        drop_h=_e(t_drop, "time of the drop to 1.4 Pa in the gradual drop (h from the start of flow)"),
        across_fraction=dict(
            all_data_fit_h=_e(c_pt, "time (h from the start of flow) at which the fraction ordered across falls below "
                                    "half its value at the drop, all-data fit"),
            leave_out_refit_h=_e(c_lo, "the same in the refit without the gradual drop"),
            difference_h=_e(c_pt - c_lo, "all-data fit minus refit")),
        mean_angle=dict(
            all_data_fit_h=_e(a_pt, "first time (h from the start of flow) after the drop at which the mean angle falls "
                                    "below halfway between its peak and 45 deg (Fig. 4b rule), all-data fit"),
            leave_out_refit_h=_e(a_lo, "the same in the refit without the gradual drop"),
            difference_h=_e(a_pt - a_lo, "all-data fit minus refit")),
        leave_out_J_star=_e(float(th_lo[M.IDX["J_star"]]), "J* (Pa) of the refit without the gradual drop"))


# ------------------------------------------------------------------------------------------------
# Leave-out refits polished further
# ------------------------------------------------------------------------------------------------
def leave_out_polish(groups=None, processes=2, cal=None, log=print):
    """From each stored leave-out theta: a free refit (3000 evaluations, the budget calibrate.leave_out gives its start
    from the all-data fit), then calibrate.grid_polish with its default of up to 3 rounds until chi2 improves by < 0.01,
    as for the point fit (calibrate.leave_out itself stops after 2 rounds). tau_x is held at the point fit, as in
    calibrate.leave_out."""
    cal = cal or _read("calibration.json")
    th_b = M.theta_vector(cal["point"]["theta"])
    pa = C.Problem("train")
    prot = np.array([o.protocol for o in pa.obs])
    out = {}
    for g in groups or list(C.LEAVE_OUT):
        t0 = time.time()
        lo = cal["leave_out"][g]
        protos = list(lo["protocols"])
        msk = np.isin(prot, protos)
        pspec = dict(exclude=protos)
        pr = C.get_problem(pspec)
        sp = C.Space(M.FIT_NAMES, fixed=dict(tau_x=th_b[M.IDX["tau_x"]]))
        th0 = M.theta_vector(lo["theta"])
        c0 = pr.chi2(th0)
        th1, c1, _ = C.fit_from(pr, sp, sp.y(th0), 3000)
        if not c1 < c0:
            th1, c1 = th0, c0
        th2, c2, hist = C.grid_polish(pspec, sp, th1, processes=processes, log=lambda *a: None)
        zl = pa.z(th2)[msk]
        rms = float(np.sqrt(np.mean(zl ** 2)))
        out[g] = dict(
            stored_retained_chi2=_e(c0, "chi2 on the retained values at the stored leave-out theta",
                                    stored=lo["retained_refit"]),
            polished_retained_chi2=_e(c2, "the same after the further polish"),
            lowered_by=_e(c0 - c2, "how much the further polish lowered the retained chi2"),
            target=_e(lo["target"], "chi2 of the all-data optimum on the same retained values (calibration.json)"),
            converged_after=_e(bool(c2 <= lo["target"] + 0.05), "retained chi2 within 0.05 of the target "
                                                                 "(calibrate.leave_out's convergence rule)"),
            left_out_rms_z_stored=_e(lo["rms_z"], "rms z of the left-out values at the stored refit"),
            left_out_rms_z_after=_e(rms, "rms z of the left-out values after the further polish"),
            passed_after=_e(bool(rms <= 2.0), "rms z at most 2 (the leave-out rule)"),
            J_star_after=_e(float(th2[M.IDX["J_star"]]), "J* (Pa) after the further polish"),
            polish_history=_e(hist, "retained chi2 before and after each grid-polish round",
                              seconds=round(time.time() - t0, 1)))
        log(f"leave-out polish {g}: {c0:.4f} -> {c2:.4f} (target {lo['target']:.4f}); rms z {lo['rms_z']:.3f} -> "
            f"{rms:.3f}; {time.time() - t0:.0f} s")
    return out


# ------------------------------------------------------------------------------------------------
# Numbers derived from stored results
# ------------------------------------------------------------------------------------------------
# Grouping of Fig. 3g of the paper: publication and figure (Stefopoulos), surface family (Robotti), Wu flat.
SOURCE_GROUPS = (("Stefopoulos Fig. 1", lambda p: p in ("stef22_1.4", "stef22_8")),
                 ("Stefopoulos Fig. 4", lambda p: p.startswith("stef22_") and "_to_" in p),
                 ("Stefopoulos Fig. S5", lambda p: p == GRADUAL),
                 ("Robotti flat", lambda p: p.startswith("rob14_") and "flat" in p),
                 ("Robotti gratings", lambda p: p.startswith("rob14_") and ("par" in p or "perp" in p)),
                 ("Wu flat", lambda p: p == "wu21_fig5_flat"))


def residual_summary(cal):
    rows = cal["residuals"]
    z = np.array([r["z"] for r in rows])
    groups = {}
    for lab, f in SOURCE_GROUPS:
        zz = np.array([r["z"] for r in rows if f(r["protocol"])])
        groups[lab] = dict(n=int(len(zz)), chi2=float(zz @ zz), rms_z=float(np.sqrt(np.mean(zz ** 2))))
    if sum(g["n"] for g in groups.values()) != len(rows):
        raise ValueError("the source groups do not partition the training values")
    rob = [lab for lab in groups if lab.startswith("Robotti")]
    big = sorted(({k: r[k] for k in ("protocol", "time", "quantity", "value", "prediction", "z")} for r in rows
                  if abs(r["z"]) > 2), key=lambda r: -abs(r["z"]))
    sil = [lab for lab in groups if not lab.startswith("Robotti")]
    return dict(
        by_source=_e(groups, "n, chi2 and rms z of the training values per source (grouping of Fig. 3g)"),
        silicone_rms_z_range=_e([min(groups[g]["rms_z"] for g in sil), max(groups[g]["rms_z"] for g in sil)],
                                "lowest and highest rms z of the four sources on silicone"),
        robotti_chi2=_e(sum(groups[g]["chi2"] for g in rob), "chi2 contributed by the Robotti values (flat COC and "
                                                             "gratings)", of_total=float(z @ z)),
        values_beyond_2_sigma=_e(big, "training values with |z| > 2 at the point fit, largest |z| first",
                                 n=len(big), n_beyond_3=sum(abs(r["z"]) > 3 for r in big)),
        ln_n=_e(float(np.log(len(rows))), "ln n, the BIC price of one parameter", n=len(rows)))


def leave_out_gradual_summary(cal):
    lo = cal["leave_out"][GRADUAL_GROUP]
    zl = np.abs(np.array(lo["z"]))
    pb = C.Problem()
    sig = sorted({round(o.sigma, 6) for o in pb.obs if o.protocol == GRADUAL and o.quantity == "angle"})
    t = np.array(O.TRACE_T)
    y = np.array(O.TRACE_Y)
    i = int(np.argmax(y))
    lo_i, hi_i = i, i
    while lo_i > 0 and y[lo_i - 1] >= 75.0:
        lo_i -= 1
    while hi_i < len(y) - 1 and y[hi_i + 1] >= 75.0:
        hi_i += 1
    return dict(
        n_values=_e(int(lo["n_values"]), "left-out values of the gradual drop"),
        rms_z=_e(lo["rms_z"], "their rms z in the refit without them"),
        max_abs_z=_e(float(zl.max()), "their largest |z|"),
        trace_sigma_deg=_e(sig, "sigma of each value of the live trace (deg)"),
        trace_at_or_above_75=_e([float(t[lo_i]), float(t[hi_i])], "first and last time (h) of the published trace's "
                                                                  "run at or above 75 deg around its peak "
                                                                  "(observations.TRACE_T, TRACE_Y)"))


def map_summary(dm):
    gains = {}
    for r in dm["rows"]:
        # the text quotes the gain from 6.5 Pa upwards, where the map holds 6 Pa for the whole window (design_map.json)
        if r["surface"] == "silicone_flat" and r["T_c"] == D.T_C_EXPERIMENT and r["target"] >= 6.5 - 1e-9:
            gains[f"{r['target']:g}"] = r["chosen"]["J"] - r["step"]["J"]
    g = dm["robustness"]["grid_refinement"]
    ch = [(r["target"], r["T_c"]) for r in g if r["base"]["label"] != r["fine"]["label"]]
    u = dm["robustness"]["use_window"]
    cu = [(r["target"], r["T_c"], r["T_u"]) for r in u if r["chosen"] != r["base_T_u_24"]]
    return dict(
        gain_over_step=_e(gains, "chosen minus step expected readiness on flat silicone at T_c 8 h, targets from 6.5 Pa"),
        grid_refinement=_e(dict(n=len(g), n_changed=len(ch), changed=ch,
                                max_abs_dJ_best=max(abs(r["dJ_best"]) for r in g),
                                max_abs_dJ_chosen=max(abs(r["dJ_chosen"]) for r in g)),
                           "halved grid: rows whose chosen path changed (target, T_c) and the largest change of the best "
                           "and of the chosen expected readiness"),
        use_window=_e(dict(n=len(u), n_changed=len(cu), changed=cu, windows=sorted({r["T_u"] for r in u})),
                      "use window 0 or 48 h - T_c: rows whose chosen path changed (target, T_c, T_u)"))


def experiment_summary(exp, sw):
    sub = exp["design"]["subsets"]["tau_x"]
    a = exp["arms"]
    removed = {k: 1.0 - a[k]["T_c+T_u"]["retention"]["p50"] / a[k]["T_c"]["retention"]["p50"]
               for k in ("chosen design", "step")}
    rep = []
    for r in sw["repeats_8pa"]:
        row = dict(quantity=r["quantity"], time=r["time"], median_difference=r["median_difference"], sd=r["sd"],
                   n_needed=r["n_needed"],
                   n_needed_recomputed=(None if r["n_needed"] is None else D.n_needed(r["sd"], r["median_difference"])))
        if "sd_lower_bound" in r:
            row.update(sd_lower_bound=r["sd_lower_bound"], n_needed_at_lower_bound=r["n_needed_at_lower_bound"],
                       n_needed_at_lower_bound_recomputed=D.n_needed(r["sd_lower_bound"], r["median_difference"]))
        rep.append(row)
    return dict(
        tau_x_lowest_quarter=_e(dict(J_own_choice=sub["low"]["J"], own_choice=sub["low"]["chosen"],
                                     J_of_other_choice=sub["low"]["J"] - sub["cost_high_choice_in_low"],
                                     other_choice=sub["high"]["chosen"]),
                                "lowest quarter of the draws in tau_x: expected readiness at 8 Pa of its own choice and "
                                "of the choice of the highest quarter"),
        tau_x_highest_quarter=_e(dict(J_own_choice=sub["high"]["J"],
                                      J_of_other_choice=sub["high"]["J"] - sub["cost_low_choice_in_high"]),
                                 "highest quarter: its own choice and the choice of the lowest quarter"),
        cells_removed_during_use=_e(removed, "1 - median retention after use / median retention at T_c, 8-Pa arms"),
        repeats_8pa=_e(rep, "repeats per arm that each 8-Pa contrast (chosen design minus step) needs, stored and "
                            "recomputed with design.n_needed"))


def _source_line_angle(cl, key="flow3"):
    """Mean angle per field (deg) of the image pipeline in the series used for the closed loop's dispersion
    (closed_loop.json problem.measurement.dispersion source_line, column orient_field)."""
    per = cl["problem"]["measurement"]["dispersion"]["per_experiment"]
    lab = [k for k in per if k.startswith(key)][0]
    col = per[lab]["source_line"].split(",")[13]
    return float(col.split("+/-")[0]), lab


def _final_lowering(path, target, T_c):
    """The last run of a closed-loop path below the target before T_c: its start (h) and its levels (Pa)."""
    run = []
    for t, v in reversed([kv for kv in path if kv[0] < T_c - 1e-9]):
        if v < target - 1e-9:
            run.append((t, v))
        else:
            break
    if not run:
        return None
    return run[-1][0], sorted({v for _, v in run})


def loop_summary(cl):
    out = {}
    for c in cl["cases"]:
        b = c["belief"]
        pl = c["plants"]
        tgt = c["target"]
        hi = [p for p in pl if p["tau_x"] >= tgt]
        lo = [p for p in pl if p["tau_x"] < tgt]
        side = sum((p["final_tau_x"]["mean"] >= tgt) == (p["tau_x"] >= tgt) for p in pl)
        beat = [p["q_replan"] - p["q_oracle"] for p in pl if p["q_replan"] > p["q_oracle"]]
        out[c["label"]] = dict(
            tau_x_sd_over_prior=_e(b["final_sd_over_prior"]["tau_x"], "SD of tau_x at the end of the window over the "
                                                                      "prior SD, mean over plants"),
            J_star_sd_over_prior=_e(b["final_sd_over_prior"]["J_star"], "the same for J*"),
            tau_x_sd_ratio_per_decision=_e([[d["t"], d["tau_x_sd_mean"] / b["prior_sd"]["tau_x"]]
                                            for d in b["per_decision"]], "(decision time h, SD ratio of tau_x)"),
            plants_at_or_above_target=_e(len(hi), "plants whose switch lies at or above the target", of=len(pl)),
            correct_side=_e(int(side), "plants whose final belief mean lies on the same side of the target as their "
                                       "switch"),
            gain_closed_minus_replan_at_or_above=_e(float(np.mean([p["q_closed"] - p["q_replan"] for p in hi]))
                                                    if hi else None, "mean gain of the closed loop over re-planning, "
                                                                     "plants at or above the target"),
            gain_closed_minus_replan_below=_e(float(np.mean([p["q_closed"] - p["q_replan"] for p in lo]))
                                              if lo else None, "the same, plants below the target"),
            replan_beats_oracle=_e(dict(n=len(beat), max=max(beat) if beat else 0.0),
                                   "plants for which re-planning reaches a higher q than the oracle, and the largest margin"))
        low = [x for x in (_final_lowering(p["closed_path"], tgt, c["T_c"]) for p in hi) if x is not None]
        if low:
            out[c["label"]]["final_lowering_at_or_above"] = _e(
                dict(n=len(low), start_h=[min(x[0] for x in low), max(x[0] for x in low)],
                     levels_Pa=sorted({v for x in low for v in x[1]})),
                "plants at or above the target whose closed-loop path ends T_c below the target: number, first and last "
                "start (h) of that last run, and its levels")
    ang, lab = _source_line_angle(cl)
    s = cl["problem"]["measurement"]["dispersion"]["s_field_deg"]
    off = ang - O.WU_FIG4E["flat"]
    out["angle_offset"] = dict(
        pipeline_deg=_e(ang, f"image pipeline, mean angle per field on flat silicone ({lab}; closed_loop.json)"),
        hand_traced_deg=_e(O.WU_FIG4E["flat"], "hand-traced mean angle, Wu 2021 Fig. 4e (observations.WU_FIG4E)"),
        offset_deg=_e(off, "pipeline minus hand tracing"),
        in_sd_one_field=_e(off / s, "offset in SDs of the image noise with one field (s_field)"),
        in_sd_five_fields=_e(off / (s / np.sqrt(5.0)), "offset in SDs with five fields (s_field / sqrt 5)"))
    return out


def device_summary(dev):
    out = {}
    for T_c, b in dev["by_T_c"].items():
        cv = b["curves"]
        st = cv["strategies"]
        i, j = st.index("operating flow at once"), st.index("chamber")
        tau = np.array(cv["tau"])
        qa = np.array([np.nan if x is None else x for x in cv["q_mean"][i]], float)
        qb = np.array([np.nan if x is None else x for x in cv["q_mean"][j]], float)
        d = qa - qb                                 # q is undefined at 0 Pa (no direction demanded): None there
        cal = (tau > 0) & np.isfinite(d)
        # 1e-12: below it the two strategies are equal up to round-off (both q = 1 below the damage limit)
        neg = tau[cal & (d < -1e-12)]
        pos = tau[cal & (d > 1e-12)]
        out[T_c] = dict(
            q_difference=_e(dict(zip([f"{x:g}" for x in tau[cal]], d[cal].tolist())),
                            "posterior-mean q, operating flow at once minus chamber, per shear (Pa) on the calibrated range"),
            min=_e(float(d[cal].min()), "its minimum", tau=float(tau[cal][np.argmin(d[cal])])),
            max=_e(float(d[cal].max()), "its maximum", tau=float(tau[cal][np.argmax(d[cal])])),
            chamber_ahead_Pa=_e(neg.tolist(), "shears at which the chamber is ahead"),
            operating_flow_ahead_Pa=_e(pos.tolist(), "shears at which the operating flow is ahead"))
        dd = b.get("delay_dominance", {}).get("q")
        if dd:
            mx = [m for m in dd["difference_to_s0_on_calibrated"]["max"] if m is not None]
            out[T_c]["delay_gain_max"] = _e(max(mx), "largest gain in posterior-mean q of a delayed start over the "
                                                     "immediate start, over delays and calibrated shears")
    return out


def repeats_rule():
    """The resolvable-difference rule (2 SE, n = ceil(8 SD^2 / d^2)) against a test of power 0.8 at a two-sided level of
    0.05 (n = 2 (z_0.975 + z_0.8)^2 SD^2 / d^2, the usual two-sample formula)."""
    from scipy.stats import norm
    z_a, z_b = norm.ppf(0.975), norm.ppf(0.8)
    k80 = 2.0 * (z_a + z_b) ** 2
    return dict(
        ratio_80_power_to_rule=_e(k80 / 8.0, "repeats needed for 80 % power at a two-sided 5 % level over those of the "
                                             "2-SE rule"),
        power_of_rule=_e(float(norm.cdf(2.0 - z_a) + norm.cdf(-2.0 - z_a)),
                         "power of a two-sided 5 % test when the true difference equals twice its SE (the rule's "
                         "threshold)"))


def kernel_crosscheck(thetas=None):
    """The model (model.simulate) against the bill's variant kernel at default flags (bill.vsimulate), on the point fit
    and the posterior draws: the 98 training predictions."""
    th_pt, _ = D.load_point()
    th = D.load_draws() if thetas is None else thetas
    pb, vb = C.Problem(), C.get_problem(dict(flags={}))
    worst = 0.0
    for t in np.vstack([th_pt[None], th]):
        a, b = pb.predict(t), vb.predict(B.extend(t))
        worst = max(worst, float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-300))))   # 1e-300: avoids 0/0
    return dict(max_relative_difference=_e(worst, "largest relative difference of a training prediction between the "
                                                  "model kernel and the bill's variant kernel at default flags",
                                           n_sets=int(len(th) + 1), sets="point fit and the posterior draws"))


def recomputations(cal=None, dm=None, exp=None, sw=None, cl=None, dev=None, thetas=None):
    cal = cal or _read("calibration.json")
    dm = dm or _read("design_map.json")
    exp = exp or _read("experiment.json")
    sw = sw or _read("switch_experiment.json")
    cl = cl or _read("closed_loop.json")
    dev = dev or _read("device.json")
    lo, hi = D.calibrated_range("silicone_flat")
    return dict(
        residuals=residual_summary(cal),
        leave_out_gradual=leave_out_gradual_summary(cal),
        calibrated_range_silicone=_e([lo, hi], "lowest and highest non-zero training shear on silicone (Pa)"),
        design_map=map_summary(dm),
        experiment=experiment_summary(exp, sw),
        repeats_rule=repeats_rule(),
        closed_loop=loop_summary(cl),
        device=device_summary(dev),
        kernel_crosscheck=kernel_crosscheck(thetas))


# ------------------------------------------------------------------------------------------------
# Numbers asked for by the audits of the final paper (workflow 6 fix round)
# ------------------------------------------------------------------------------------------------
FLAT_COC_GROUPS = ("flat COC, every shear under flow (Robotti Figs. 6-8)", "flat COC at 4, 5 and 6 Pa")
LOW_LABEL = "1.4-4"            # the switch interval with the second-largest posterior weight
SEL_LABEL = "5-6"              # the selected switch interval (calibration.json point.interval)
SWITCH_LEVELS_TEXT = (4.5, 5.5)  # the two levels of the proposed switch experiment (main text)


def _silicone(name):
    return O.P[name].surface.startswith("silicone")


def switch_silicone(cal=None, los=None):
    """chi2 of the silicone experiments when the switch moves between 5-6 and 1.4-4 Pa: in the full fit (the best
    point of each interval, calibration.json point.multistart) and in the two leave-out refits without the flat COC
    (leaveout_switch.json, the refit of each interval on the retained data). Sums of z^2 over the retained silicone
    protocols (Stefopoulos 2022, Wu 2021 flat); the breath figures are held out and not included."""
    cal = cal or _read("calibration.json")
    los = los or _read("leaveout_switch.json")

    def sums(pb, th_from, th_to):
        _, a = C.residual_table(pb, th_from)
        _, b = C.residual_table(pb, th_to)
        d = {p: float(b[p] - a[p]) for p in a if _silicone(p)}
        return dict(silicone_sum=_e(float(sum(d.values())), "sum over the silicone protocols of the change of "
                                    "z^2 summed over each protocol's values, 'to' minus 'from'"),
                    by_protocol=_e(dict(sorted(d.items(), key=lambda kv: -abs(kv[1]))), "the same per protocol"),
                    total=_e(float(sum(b.values()) - sum(a.values())), "change of chi2 over all retained values"))

    pb = C.Problem()
    th = {lab: M.theta_vector(cal["point"]["multistart"][lab]["theta"]) for lab in (SEL_LABEL, LOW_LABEL)}
    out = dict(full_fit=dict(direction=f"from {SEL_LABEL} to {LOW_LABEL} Pa", **sums(pb, th[SEL_LABEL], th[LOW_LABEL])))
    for g in FLAT_COC_GROUPS:
        gr = los["groups"][g]
        pbg = C.Problem(exclude=gr["protocols"])
        tl = M.theta_vector(gr["intervals"][LOW_LABEL]["theta"])
        ts = M.theta_vector(gr["intervals"][SEL_LABEL]["theta"])
        out[g] = dict(direction=f"from {LOW_LABEL} (the best interval of this refit) to {SEL_LABEL} Pa",
                      **sums(pbg, tl, ts))
    out["largest_abs_silicone_sum"] = _e(max(abs(v["silicone_sum"]["value"]) for k, v in out.items()
                                             if isinstance(v, dict) and "silicone_sum" in v),
                                         "largest |silicone sum| over the full fit and the two refits")
    return out


def _prior_mass(iv, prior):
    lo, hi = iv
    return (hi - lo) if prior == "uniform" else float(np.log(hi / lo))


def interval_weights(cal=None):
    """Posterior weights of the four switch intervals under two priors on tau_x over [1.4, 8] Pa and two
    temperatures. 'uniform' is the prior of the ensemble (calibration.json ensemble.interval_weights: width times
    exp(-delta chi2 / (2 T))); 'log_uniform' is uniform in ln tau_x, the usual prior of a positive scale. T is the
    Birge ratio of the full fit (calibration.json point.temperature) or 1 (no tempering). For each case the weighted
    sample of design._mixture_sample is reweighted to the prior (density 1 or 1 / tau_x inside each interval), and
    design.mixture_after gives, at the levels of the proposed experiment, the expected reduction of the SD of tau_x and
    the probability left on 1.4-4 Pa after an across result."""
    cal = cal or _read("calibration.json")
    dchi2 = {lab: float(v["dchi2"]) for lab, v in cal["point"]["intervals"].items()}
    T_b = float(cal["point"]["temperature"])
    stored = cal["ensemble"]["interval_weights"]["weights"]
    tx = D.load_draws()[:, M.IDX["tau_x"]]
    low_iv = M.TAU_X_INTERVALS[[D.interval_label(iv) for iv in M.TAU_X_INTERVALS].index(LOW_LABEL)]
    out = dict(delta_chi2=_e(dchi2, "cost of each interval against the selected one (calibration.json)"),
               birge_T=_e(T_b, "Birge ratio of the full fit"))
    cases = {}
    for prior in ("uniform", "log_uniform"):
        for tname, T in (("birge", T_b), ("T1", 1.0)):
            raw = {D.interval_label(iv): _prior_mass(iv, prior) * np.exp(-dchi2[D.interval_label(iv)] / (2 * T))
                   for iv in M.TAU_X_INTERVALS}
            tot = sum(raw.values())
            w = {k: float(v / tot) for k, v in raw.items()}
            fake = dict(ensemble=dict(interval_weights=dict(weights=w)), point=cal["point"])
            xs, ws = D._mixture_sample(tx, fake)
            if prior == "log_uniform":           # density 1 / tau inside each interval, each interval keeping its weight
                labs = np.repeat([D.interval_label(iv) for iv in M.TAU_X_INTERVALS], len(tx))   # blocks of len(tx)
                ws = ws / xs
                for lab in w:
                    k = labs == lab
                    ws[k] *= w[lab] / ws[k].sum()
            lev = {}
            for L in SWITCH_LEVELS_TEXT:
                a = D.mixture_after(xs, ws, L, low_iv)
                lev[f"{L:g}"] = dict(sd_reduction=a["sd_reduction"],
                                     P_low_after_across=a["branches"]["across"]["P_low_interval"]
                                     if a["branches"]["across"] else None,
                                     fraction_across=a["fraction_across"])
            cases[f"{prior}, T {tname}"] = dict(weights=w, temperature=T, levels=lev)
    out["cases"] = _e(cases, "weights of the intervals and, at 4.5 and 5.5 Pa, the expected reduction of the SD of "
                             "tau_x (all intervals weighted) and the probability left on 1.4-4 Pa after an across result")
    u = cases["uniform, T birge"]["weights"]
    out["reproduces_stored"] = _e(bool(all(abs(u[k] - stored[k]) <= 1e-9 for k in stored)),
                                  "the uniform prior at the Birge ratio reproduces calibration.json ensemble.interval_weights")
    return out


def leave_out_chi2(cal=None, los=None):
    """A chi-square test of each leave-out group beside the rms-z rule: chi2 = sum z^2 of the left-out values, n degrees
    of freedom (the values were not fitted), p = P(chi2_n > chi2), with the stated uncertainties and with them widened
    by the Birge ratio of the full fit (chi2 / T). The six groups of calibration.json leave_out (switch held) and the two
    flat-COC groups of leaveout_switch.json (at their best interval and at 5-6 Pa)."""
    from scipy.stats import chi2 as CHI2
    cal = cal or _read("calibration.json")
    los = los or _read("leaveout_switch.json")
    T = float(cal["point"]["temperature"])

    def row(z):
        z = np.asarray(z, float)
        c = float(np.sum(z ** 2))
        return dict(n=int(len(z)), chi2=c, rms_z=float(np.sqrt(np.mean(z ** 2))), p=float(CHI2.sf(c, len(z))),
                    p_birge=float(CHI2.sf(c / T, len(z))))

    held = {g: row(lo["z"]) for g, lo in cal["leave_out"].items()}
    flat = {}
    for g in FLAT_COC_GROUPS:
        gr = los["groups"][g]
        flat[g] = {lab: row(gr["intervals"][lab]["left_out_z"]) for lab in (gr["best_interval"], SEL_LABEL)}
    return dict(
        birge_T=_e(T, "Birge ratio of the full fit (calibration.json point.temperature)"),
        switch_held=_e(held, "the six leave-out groups of the main text (switch held): n, chi2, rms z, p and p with "
                             "chi2 / T"),
        flat_coc=_e(flat, "the two flat-COC groups (leaveout_switch.json) at their best interval and at 5-6 Pa"),
        fail_at_5pct=_e(sorted(g for g, r in held.items() if r["p"] < 0.05),
                        "groups of the main text with p < 0.05 under the stated uncertainties"),
        fail_at_5pct_birge=_e(sorted(g for g, r in held.items() if r["p_birge"] < 0.05),
                              "the same with the uncertainties widened by the Birge ratio"))


def switch_value(threads=2, tau=SELECTED_DESIGN_TAU, cal=None, sw=None):
    """Value of the switch experiment for the design at tau (8 Pa) and T_c = 8 h: the expected readiness after the
    design is redone for the observed branch, minus that of the present design. Sets and weights are the mixture of
    every interval of design_checks (the 400 draws carry the weight of 5-6 Pa, three point fits each other interval
    its weight). A set orders across at the level L when its tau_x < L (the step switch, as the switch experiment);
    after the experiment the best path of the family is chosen on the sets of the observed branch. Readiness is that
    of the map (min over the use window of R (1 - D) F)."""
    from . import design_checks as DC
    cal = cal or _read("calibration.json")
    sw = sw or _read("switch_experiment.json")
    T_c = D.T_C_EXPERIMENT
    draws = D.load_draws()
    nd = draws.shape[0]
    sets = DC.other_interval_sets(cal)
    iw = cal["ensemble"]["interval_weights"]["weights"]
    w = DC.mixture_weights("all_intervals", nd, sets, iw, cal["point"]["interval"])
    allsets = np.concatenate([draws] + [v[None] for s in sets.values() for v in s.values()])
    tx = allsets[:, M.IDX["tau_x"]]
    fam = D.family(tau, T_c)
    q = D.outcomes(D.shear_paths(fam, tau, T_c, D.T_U), allsets, tau, T_c, threads=threads)["q"]
    J = q @ w
    i0 = int(np.argmax(J))
    before = float(J[i0])
    rows = []
    for L in [r["L"] for r in sw["by_T"][f"{T_c:g}"]["rows"]]:
        ac = tx < L
        after, br = 0.0, {}
        for nm, msk in (("along", ~ac), ("across", ac)):
            p = float(w[msk].sum())
            if p <= 0:
                br[nm] = None
                continue
            Jb = q[:, msk] @ w[msk]
            ib = int(np.argmax(Jb))
            after += float(Jb[ib])
            br[nm] = dict(probability=p, best=fam[ib].label(tau, T_c), q_best=float(Jb[ib] / p),
                          q_present_design=float(Jb[i0] / p))
        rows.append(dict(L=float(L), q_after=after, value=after - before, branches=br))
    best = max(rows, key=lambda r: r["value"])
    # both levels of the text in one batch: three branches, tau_x < 4.5, 4.5 <= tau_x < 5.5 and tau_x >= 5.5 Pa
    lv = sorted(SWITCH_LEVELS_TEXT)
    cut = np.digitize(tx, lv)                                 # 0, 1, 2: the branch of each set
    both = sum(float(np.max(q[:, cut == c] @ w[cut == c])) for c in np.unique(cut))
    return dict(
        both_text_levels=_e(both - before, "gain when both levels are run (three branches), the design redone for the "
                                           "observed branch", q_after=both),
        target=_e(tau, "target shear (Pa)"), T_c=_e(T_c, "conditioning window (h)"),
        present=_e(before, "expected readiness of the present design under the mixture", label=fam[i0].label(tau, T_c)),
        perfect_information=_e(float(np.max(q, axis=0) @ w), "expected readiness if each set got its own best path"),
        rows=_e(rows, "per level L of the switch experiment: expected readiness after redesign and its gain (value)"),
        best_level=_e(best["L"], "level with the largest value", gain=best["value"]),
        at_text_levels=_e({f"{L:g}": next(r["value"] for r in rows if abs(r["L"] - L) < 1e-9)
                           for L in SWITCH_LEVELS_TEXT}, "value at 4.5 and 5.5 Pa"),
        sd_reduction_at_text_levels=_e({f"{L:g}": next(r["sd_reduction"] for r in sw["mixture_check"]["rows"]
                                                      if abs(r["L"] - L) < 1e-9) for L in SWITCH_LEVELS_TEXT},
                                       "expected reduction of the SD of tau_x, all intervals weighted "
                                       "(switch_experiment.json mixture_check)"))


def smooth_switch(b=None):
    """The best smooth switch of the bill (tanh((tau_x - tau) / w_x), bill.json tests, a point fit): its drive at the
    levels of the switch experiment and of the 8-Pa design, the mean angle after 8 h at a constant 4.5 and 5.5 Pa from
    static culture, and the readiness at 8 Pa (T_c = 8 h, T_u = 24 h, F = C) of the design path (6 Pa for the window)
    and of the step, against the same at the step-switch point fit."""
    b = b or _read("bill.json")
    t = b["tests"]["smooth switch: tanh of width w_x, tau_x continuous"]
    th = np.array([float(t["theta"][n]) for n in B.NAMES])
    p = dict(zip(B.NAMES, th))
    flags = dict(sw=0)
    s = M.SURFACES["silicone_flat"]
    drive = {f"{x:g}": float(np.tanh((p["tau_x"] - x) / p["w_x"])) for x in (4.5, 5.5, 6.0, 8.0)}
    T_c, T_u = D.T_C_EXPERIMENT, D.T_U
    n8 = int(round(T_c / M.DT))
    ang = {}
    for L in SWITCH_LEVELS_TEXT:
        o = B.vsimulate(np.full((n8 + 1, 1), L), th, [s], np.zeros((n8 + 1, 1), bool), flags)
        ang[f"{L:g}"] = float(o["angle"][n8, 0])
    fam = [D.Path("two-level", L=6.0, s=T_c), D.Path("step")]
    sh = D.shear_paths(fam, SELECTED_DESIGN_TAU, T_c, T_u)
    ns = sh.shape[1]
    sh = np.concatenate([sh, sh[:, -1:]], axis=1).T          # one more step, so that the record at T_c + T_u exists
    o = B.vsimulate(np.ascontiguousarray(sh), th, [s, s], np.zeros(sh.shape, bool), flags)
    k0 = int(round(T_c / M.DT))
    Q = o["R"][k0:ns + 1] * (1 - o["D"][k0:ns + 1]) * o["C"][k0:ns + 1]
    q_smooth = Q.min(axis=0)
    th_pt, _ = D.load_point()
    q_step = D.outcomes(D.shear_paths(fam, SELECTED_DESIGN_TAU, T_c, T_u), th_pt[None], SELECTED_DESIGN_TAU, T_c,
                        threads=1)["q"][:, 0]
    return dict(
        tau_x=_e(p["tau_x"], "centre of the smooth switch (Pa), bill.json"),
        w_x=_e(p["w_x"], "width of the smooth switch (Pa), bill.json"),
        dchi2=_e(t["dchi2"], "change of chi2 against the step (bill.json)"), dBIC=_e(t["dBIC"], "change of BIC"),
        drive=_e(drive, "tanh((tau_x - tau) / w_x) at tau (Pa): +1 full drive along the flow, -1 full drive across"),
        angle_8h=_e(ang, "mean angle (deg) after 8 h at a constant shear (Pa) from static culture, flat silicone"),
        q_8pa=_e(dict(design=float(q_smooth[0]), step=float(q_smooth[1])),
                 "readiness at 8 Pa of 6 Pa for 8 h and of the step, under the smooth switch (point fit)"),
        q_8pa_step_switch_point=_e(dict(design=float(q_step[0]), step=float(q_step[1])),
                                   "the same at the step-switch point fit (calibration.json point)"))


def onset_timing(threads=2, cal=None):
    """How sharp the onset of order is, and when junctions are lost on silicone. (1) From static culture at a constant
    1.4 Pa (order along, A) and 8 Pa (order across, C) on flat silicone: the first record at which the ordered fraction
    reaches 0.1, 0.5 and 0.9, at the point fit and over the 400 draws (median, 5 and 95 %). (2) The protocol of Wu 2021
    Fig. 5 on flat silicone (observations wu21_fig5_flat) at the point fit: connectivity 1 - D over time, the time by
    which 90 % of the final loss has occurred, and the loss after the drop to 1.4 Pa."""
    cal = cal or _read("calibration.json")
    th_pt = M.theta_vector(cal["point"]["theta"])
    sets = np.vstack([th_pt[None], D.load_draws()])
    T = 8.0
    n = int(round(T / M.DT))
    paths = np.array([np.full(n, 1.4), np.full(n, 8.0)])
    o = M.batch(paths, sets, "silicone_flat", None, np.arange(n + 1), ("A", "C"), M.M_SUB, np.float64, threads)
    t = np.arange(n + 1) * M.DT

    def first(x, lev):
        k = np.argmax(x >= lev, axis=-1).astype(float)
        k[~np.any(x >= lev, axis=-1)] = np.nan
        return k * M.DT

    onset = {}
    for j, (lab, fld) in enumerate((("1.4 Pa, along (A)", "A"), ("8 Pa, across (C)", "C"))):
        x = o[fld][j]                                       # (n_sets, n_rec)
        d = {}
        for lev in (0.1, 0.5, 0.9):
            tt = first(x, lev)
            d[f"{lev:g}"] = dict(point=float(tt[0]), draws_p5_p50_p95=np.nanpercentile(tt[1:], [5, 50, 95]).tolist())
        d["rise_0.1_to_0.9_point_h"] = d["0.9"]["point"] - d["0.1"]["point"]
        onset[lab] = d
    pr = O.P["wu21_fig5_flat"]
    tw, shw = M.shear_array([pr])
    ow = M.simulate_one(shw[:, 0], th_pt, pr.surface, fields=("ci", "R"))
    ci = ow["ci"]
    t_drop = float(sum(dd for dd, _, _ in pr.segments[:-1]))
    k_drop = int(round(t_drop / M.DT))
    loss = 1 - ci
    k90 = int(np.argmax(loss >= 0.9 * loss[-1]))
    return dict(
        onset=_e(onset, "time (h) from flow onset at which the ordered fraction first reaches 0.1, 0.5 and 0.9"),
        record_h=_e(M.DT, "record step (h)"),
        wu_flat=dict(
            protocol=_e(pr.note if getattr(pr, "note", None) else "Wu 2021 Fig. 5, flat silicone",
                        "protocol (observations.py)", segments=[list(sg) for sg in pr.segments]),
            drop_at_h=_e(t_drop, "time of the drop to 1.4 Pa (h)"),
            ci_at_drop=_e(float(ci[k_drop]), "connectivity at the drop, point fit"),
            ci_end=_e(float(ci[-1]), "connectivity at the end of the protocol, point fit"),
            loss_after_drop=_e(float(ci[k_drop] - ci[-1]), "connectivity lost after the drop"),
            h_to_90pct_of_loss=_e(float(tw[k90]), "time (h from the start) by which 90 % of the final loss of "
                                                  "connectivity has occurred"),
            R_at_drop=_e(float(ow["R"][k_drop]), "retention at the drop, point fit"),
            R_end=_e(float(ow["R"][-1]), "retention at the end, point fit"),
            R_lost_before_drop_share=_e(float((1 - ow["R"][k_drop]) / (1 - ow["R"][-1])),
                                        "share of the final loss of cells that has occurred by the drop, point fit")))


# ------------------------------------------------------------------------------------------------
# Transferred constants of the literature-form model (Table S3 row e1, Note S3)
# ------------------------------------------------------------------------------------------------
# Kadohama et al. 2006 (Endothelium 13, 43-50, doi 10.1080/10623320600660219), abstract: mean orientation of bovine
# aortic endothelial cells after 24 h, static and at five shears.
KADOHAMA_TAU = (0.0, 0.1, 0.4, 0.7, 1.4, 2.0)            # Pa
KADOHAMA_DEG = (41.0, 34.0, 33.0, 16.0, 11.0, 10.0)      # deg
# Noria et al. 1999 (Circ Res 85, 504-514, doi 10.1161/01.RES.85.6.504), abstract: adherens junctions continuous again
# 24-48 h after the onset of shear. Read as 95 % recovered at the middle of that range, 36 h (an assumption).
NORIA_RECOVERED, NORIA_H = 0.95, 36.0


def literature_constants():
    """The Hill activation and the healing rate that row e1 transfers from the literature. Completion at each shear is
    (static angle - angle) / (static angle - angle at 2 Pa). The two-point solve through 0.4 and 0.7 Pa gives the
    values of row e1, and a least-squares fit to every shear gives those of row g1 (candidates/row_g1.py ACT_O). The
    healing rate is first order, -ln(1 - recovered) / time."""
    from scipy.optimize import least_squares
    tau, deg = np.array(KADOHAMA_TAU), np.array(KADOHAMA_DEG)
    c = (deg[0] - deg) / (deg[0] - deg[-1])
    i4, i7 = 2, 3
    o4, o7 = c[i4] / (1 - c[i4]), c[i7] / (1 - c[i7])
    n2 = float(np.log(o7 / o4) / np.log(tau[i7] / tau[i4]))
    t2 = float(tau[i4] / o4 ** (1 / n2))
    m = tau > 0
    fit = least_squares(lambda p: tau[m] ** p[1] / (tau[m] ** p[1] + p[0] ** p[1]) - c[m], [0.5, 4.0])
    k_h = float(-np.log(1 - NORIA_RECOVERED) / NORIA_H)
    return dict(
        completion=_e({f"{t:g}": float(x) for t, x in zip(tau, c)}, "completion of orientation at each shear (Pa)"),
        two_point=_e(dict(tau50=t2, n=n2), "Hill form solved through the completions at 0.4 and 0.7 Pa"),
        least_squares=_e(dict(tau50=float(fit.x[0]), n=float(fit.x[1])),
                         "Hill form fitted by least squares to the completions at every shear above 0"),
        row_e1=_e(dict(tau50=0.51, n=4.5), "values row e1 holds (candidates/row_e.py)"),
        healing_rate=_e(k_h, "first-order healing rate (1/h) that reaches 95 % recovery at 36 h", one_over=1 / k_h))


# ------------------------------------------------------------------------------------------------
GROUPS = ("bill_drivers", "switch_drivers", "static_prefix", "leave_out_near_optimum", "slow_ramp", "half_order",
          "recomputations", "switch_silicone", "interval_weights", "leave_out_chi2", "switch_value",
          "smooth_switch", "onset_timing", "literature_constants")


def run(log=print, threads=2, processes=2, groups=GROUPS, leave_out_groups=None):
    """Every group (or the named ones); returns dict group -> entries."""
    t0 = time.time()
    res = dict(experiments=_e(experiments(), "protocol name -> source (observations.py)"))
    th = D.load_draws()
    for g in groups:
        t1 = time.time()
        if g == "bill_drivers":
            res[g] = bill_drivers()
        elif g == "switch_drivers":
            res[g] = switch_drivers()
        elif g == "static_prefix":
            res[g] = static_prefix(threads=threads, thetas=th)
        elif g == "leave_out_near_optimum":
            res[g] = leave_out_polish(leave_out_groups, processes=processes, log=log)
        elif g == "slow_ramp":
            res[g] = slow_ramp(threads=threads, thetas=th)
        elif g == "half_order":
            res[g] = half_order()
        elif g == "recomputations":
            res[g] = recomputations(thetas=th)
        elif g == "switch_silicone":
            res[g] = switch_silicone()
        elif g == "interval_weights":
            res[g] = interval_weights()
        elif g == "leave_out_chi2":
            res[g] = leave_out_chi2()
        elif g == "switch_value":
            res[g] = switch_value(threads=threads)
        elif g == "smooth_switch":
            res[g] = smooth_switch()
        elif g == "onset_timing":
            res[g] = onset_timing(threads=threads)
        elif g == "literature_constants":
            res[g] = literature_constants()
        else:
            raise ValueError(f"unknown group {g!r}; groups: {' '.join(GROUPS)}")
        log(f"supporting: {g} done in {time.time() - t1:.0f} s")
    res["seconds"] = round(time.time() - t0, 1)
    return res


NAME = "supporting.json"


def stage(log=print, threads=2, processes=2):
    """Every group: the part 'supporting' of run_all, which runs it after every other part. Writes supporting.json
    afresh (the command line below merges a run of some groups into the existing file instead)."""
    res = run(log=log, threads=threads, processes=processes)
    D.write(NAME, res)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--threads", type=int, default=2, help="numba threads (default 2)")
    ap.add_argument("--processes", type=int, default=2, help="worker processes of the leave-out polish (default 2)")
    ap.add_argument("--groups", nargs="+", default=list(GROUPS), help="groups to run (default all)")
    a = ap.parse_args(argv)
    res = run(log=lambda *x: print(*x, flush=True), threads=a.threads, processes=a.processes, groups=a.groups)
    old = _read("supporting.json") if (D.OUT / "supporting.json").exists() else {}
    old.update(res)
    D.write("supporting.json", old)
    print(f"wrote {D.OUT / 'supporting.json'}")


if __name__ == "__main__":
    main()
