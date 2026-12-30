"""Two checks of the design map (design_map.json) on flat silicone, asked for by the referee audit.

Everything not named here is the problem of design.py, unchanged: the path family and its grid, T_u = 24 h,
T_c = 8, 12 and 16 h, the targets 1.5 to 8 Pa in steps of 0.5 Pa, the 400 posterior draws, the model with
M_SUB sub-steps and the one-standard-error rule over the kinds step, ramp and two-level.

Check A, readiness variants
---------------------------
Only the readiness q_i of one draw changes. With Q_i(t) = R (1 - D) F as in design.py:
  V0  baseline: q_i = min of Q_i over the 5-min records in [T_c, T_c + T_u]; must reproduce design_map.json.
  V1  the time mean of Q_i over [T_c, T_c + T_u] (trapezoidal rule on the same records).
  V2  Q_i at T_c + T_u, the end of the use window.
  V3  F = A + C: cells ordered in either direction count; native (N) and disordered (X) cells do not.
  V4  F = 1: q_i = min of R (1 - D) over the window.
The model's dynamics are not touched (the damage rule still uses the fraction matched to the shear applied), so
every variant scores the same trajectories. V1 to V4 are never below V0 for the same path and draw.

Check B, the 1.4-4 Pa switch interval as a mixture
--------------------------------------------------
The draws hold tau_x inside the selected interval (5-6 Pa). The other intervals are represented by the point fit
restricted to each interval (design.interval_fit_sets: tau_x at the ends moved inside by dL / 2 and at the midpoint,
the same sets as experiment.json robustness.single_sets and switch_experiment.json interval_separation). Weights come
from calibration.json ensemble.interval_weights, as in switch_experiment.json mixture_check:
  two_intervals  the 400 draws share 1 - w (w = the weight of 1.4-4 Pa), the three 1.4-4 Pa sets share w;
  all_intervals  the draws share the weight of 5-6 Pa, the three sets of each other interval share its weight.
The choice uses design.one_se with these weights (weighted mean and weighted paired SE, M_eff = 1 / sum w^2).
Three point fits stand in for an interval, so the spread of the parameters within it is not represented: this is
a sensitivity check, not a posterior.

Run: python -m conditioning.design_checks [threads]  (writes results/conditioning/design_checks.json through
design.write; definitions in its 'problem' block).
"""
import json
import sys
import time

import numpy as np
from numba import njit, prange

from . import design as D
from . import model as M
from ._kernel import _traj

NAME = "design_checks.json"
VARIANTS = ("V0", "V1", "V2", "V3", "V4")
SURFACE = "silicone_flat"
LOW = "1.4-4"                    # the switch interval with the second-largest posterior weight
MIXTURES = ("two_intervals", "all_intervals")
TIE = 1e-12                      # values closer than this count as equal (the paper's convention for device outcomes)

VARIANT_TEXT = {
    "V0": dict(definition="q_i = min over the 5-min records in [T_c, T_c + T_u] of Q_i = R (1 - D) F, F = A if "
                          "tau* < tau_x,i else C (design.py, main text Eq. (q))",
               reason="baseline: the design map as published; reproduces design_map.json"),
    "V1": dict(definition="q_i = (1 / T_u) integral of Q_i over [T_c, T_c + T_u], trapezoidal rule on the 5-min "
                          "records of the baseline (the model's record grid)",
               reason="asks whether the worst moment or the average over the use window matters"),
    "V2": dict(definition="q_i = Q_i(T_c + T_u), the last record of the use window",
               reason="the timing of the assessment of Dardik, Liu and Ballermann (J Vasc Surg 1999;29:157-67): "
                      "grafts evaluated 24 h after implantation, the end of the use window T_u = 24 h"),
    "V3": dict(definition="as V0 with F = A + C: cells ordered along or across the flow both count; native (N) and "
                          "disordered (X) cells do not",
               reason="drops our assumption that the order must match the target (along below tau_x, across above)"),
    "V4": dict(definition="as V0 with F = 1: q_i = min over the window of R (1 - D)",
               reason="drops orientation altogether, leaving the published endpoints retention and connectivity "
                      "(Wu 2021 Fig. 5a,b; Robotti 2014 Figs. 6 and 7, connectivity and density; observations.py)"),
}


# ------------------------------------------------------------------------------------------------
# Compiled readiness of every variant (modelled on design._qmin_batch)
# ------------------------------------------------------------------------------------------------
_QFIELDS = D._QFIELDS            # A, C, D, R


@njit(cache=True, parallel=True)
def _variants_batch(paths, pp1, thetas, across, grat, coc, fo, m, dt, rec, fields, out):
    """out (n_paths, n_sets, 5): q of V0 ... V4 for every (path, set) pair over the records rec (see VARIANT_TEXT).
    V0 is computed exactly as in design._qmin_batch."""
    n_paths = paths.shape[0]
    n_sets = thetas.shape[0]
    nr = rec.shape[0]
    for q in prange(n_paths * n_sets):
        i = q // n_sets
        s = q - i * n_sets
        buf = np.empty((4, nr))
        _traj(paths[i], pp1[i], thetas[s], grat, coc, fo, m, dt, rec, fields, buf)
        v0 = 1e300
        v3 = 1e300
        v4 = 1e300
        area = 0.0
        last = 0.0
        for r in range(nr):
            F = buf[1, r] if across[s] else buf[0, r]
            Qv = buf[3, r] * (1.0 - buf[2, r]) * F
            if Qv < v0:
                v0 = Qv
            Q3 = buf[3, r] * (1.0 - buf[2, r]) * (buf[0, r] + buf[1, r])
            if Q3 < v3:
                v3 = Q3
            Q4 = buf[3, r] * (1.0 - buf[2, r])
            if Q4 < v4:
                v4 = Q4
            if r == 0 or r == nr - 1:
                area += 0.5 * Qv
            else:
                area += Qv
            last = Qv
        out[i, s, 0] = v0
        out[i, s, 1] = area / (nr - 1) if nr > 1 else last
        out[i, s, 2] = last
        out[i, s, 3] = v3
        out[i, s, 4] = v4


def variant_outcomes(shear, thetas, tau, T_c, surface=SURFACE, m=M.M_SUB, threads=2, pp1=None):
    """q of every variant for shear (n_paths, n_steps) under thetas (n_sets, 20): array (n_paths, n_sets, 5) in the
    order VARIANTS. The records and the across rule are those of design.outcomes."""
    import numba
    s = M.SURFACES[surface] if isinstance(surface, str) else surface
    shear = np.ascontiguousarray(np.atleast_2d(np.asarray(shear, float)))
    thetas = np.ascontiguousarray(np.atleast_2d(np.asarray(thetas, float)))
    ns = shear.shape[1]
    k0 = int(round(T_c / M.DT))
    rec = np.arange(k0, ns + 1, dtype=np.int64)
    pp = (np.zeros(shear.shape, np.bool_) if pp1 is None
          else np.ascontiguousarray(np.broadcast_to(np.asarray(pp1, np.bool_), shear.shape)))
    out = np.empty((shear.shape[0], thetas.shape[0], len(VARIANTS)))
    old = numba.get_num_threads()
    numba.set_num_threads(int(threads))
    try:
        _variants_batch(shear, pp, thetas, D.across(tau, thetas), int(s.grating), int(s.coc), float(s.order), int(m),
                        M.DT, rec, _QFIELDS, out)
    finally:
        numba.set_num_threads(old)
    return out


# ------------------------------------------------------------------------------------------------
# Parameter sets and mixture weights
# ------------------------------------------------------------------------------------------------
def other_interval_sets(cal):
    """Point-fit sets of every tau_x interval other than the selected one: dict label -> dict tau_x -> theta (20,)."""
    sel = cal["point"]["interval"]
    return {lab: D.interval_fit_sets(lab, cal) for lab in (D.interval_label(iv) for iv in M.TAU_X_INTERVALS)
            if lab != sel}


def mixture_weights(kind, n_draws, sets, iw, selected):
    """Weights over the columns [draws, then the sets of `sets` in order], normalised to sum 1.
    two_intervals: draws (1 - w_low) / n_draws each, the 1.4-4 Pa sets w_low / 3 each, other sets 0.
    all_intervals: draws w_selected / n_draws each, the sets of each other interval w_interval / 3 each."""
    if kind == "two_intervals":
        w = iw[LOW]
        parts = [np.full(n_draws, (1.0 - w) / n_draws)]
        parts += [np.full(len(s), w / len(s) if lab == LOW else 0.0) for lab, s in sets.items()]
    elif kind == "all_intervals":
        parts = [np.full(n_draws, iw[selected] / n_draws)]
        parts += [np.full(len(s), iw[lab] / len(s)) for lab, s in sets.items()]
    else:
        raise ValueError(kind)
    w = np.concatenate(parts)
    return w / w.sum()


# ------------------------------------------------------------------------------------------------
# Summaries
# ------------------------------------------------------------------------------------------------
def _wstats(x, w, meff):
    """Weighted mean and its Monte Carlo SE, sqrt(sum w (x - mean)^2 / M_eff) (as design.one_se)."""
    mu = float(x @ w)
    return mu, float(np.sqrt(((x - mu) ** 2) @ w / meff))


def _path(fam, i, qv, w, meff, tau, T_c):
    p = fam[i]
    J, se = _wstats(qv[i], w, meff)
    return dict(kind=p.kind, params=p.params(), label=p.label(tau, T_c), J=J, SE_of_mean=se)


_NAMES = {"step": "step", "ramp": "best_ramp", "two-level": "best_two_level"}


def choice(qv, kinds, fam, tau, T_c, weights=None, i_ref=None):
    """The one-standard-error choice for q (n_paths, n_sets) with optional weights, and its comparison with the
    path i_ref (the V0 choice on the draws). Returns (dict, chosen index)."""
    sel = D.one_se(qv, kinds, weights)
    w, meff = D._w(qv.shape[1], weights)
    i = sel["chosen"]
    out = dict(chosen=_path(fam, i, qv, w, meff, tau, T_c), kind_rule=sel["chosen_kind"], M_eff=meff)
    out["chosen"].update(D.path_flags(fam[i], tau, SURFACE, T_c))
    out["best_overall"] = _path(fam, sel["best"], qv, w, meff, tau, T_c)
    for k, v in sel["per_kind"].items():
        out[_NAMES[k]] = _path(fam, v["index"], qv, w, meff, tau, T_c)
        out[_NAMES[k]]["one_se"] = {a: v[a] for a in ("gap", "SE", "sd", "P_d_gt_0", "qualifies")}
    i_step = sel["per_kind"]["step"]["index"]
    g, gse = _wstats(qv[i] - qv[i_step], w, meff)
    out["gain_over_step"] = dict(mean=g, SE=gse)
    out["step_ties_best"] = bool(sel["per_kind"]["step"]["gap"] <= TIE)
    if i_ref is not None:
        l, lse = _wstats(qv[i] - qv[i_ref], w, meff)
        out["differs_from_V0"] = bool(i != i_ref)
        out["kind_differs_from_V0"] = bool(fam[i].kind != fam[i_ref].kind)
        out["V0_choice"] = dict(label=fam[i_ref].label(tau, T_c), J=float(qv[i_ref] @ w), loss=l, SE=lse,
                                loses_more_than_one_SE=bool(l > lse + TIE))
    return out, i


def _baseline_compare(r0, base):
    """Fields of the V0 choice against the design_map.json row (as written, 6 significant digits)."""
    j = D._jsonable
    pairs = {"chosen.kind": (r0["chosen"]["kind"], base["chosen"]["kind"]),
             "chosen.params": (j(r0["chosen"]["params"]), base["chosen"]["params"]),
             "chosen.J": (j(r0["chosen"]["J"]), base["chosen"]["J"]),
             "best_overall.label": (r0["best_overall"]["label"], base["best_overall"]["label"]),
             "best_overall.J": (j(r0["best_overall"]["J"]), base["best_overall"]["J"])}
    for k in ("step", "best_ramp", "best_two_level"):
        pairs[f"{k}.label"] = (r0[k]["label"], base[k]["label"])
        pairs[f"{k}.J"] = (j(r0[k]["J"]), base[k]["J"])
        for a in ("gap", "SE", "qualifies"):
            pairs[f"{k}.one_se.{a}"] = (j(r0[k]["one_se"][a]), base[k]["one_se"][a])
    return {k: dict(here=a, design_map=b) for k, (a, b) in pairs.items() if a != b}


def _set_q(qv0, i, cols, labels):
    """q of path i for the columns cols (one per point-fit set), by tau_x label."""
    return {lab: float(qv0[i, c]) for lab, c in zip(labels, cols)}


# ------------------------------------------------------------------------------------------------
# Problem statement
# ------------------------------------------------------------------------------------------------
def problem(cal, sets, targets):
    iw = cal["ensemble"]["interval_weights"]["weights"]
    sel = cal["point"]["interval"]
    return dict(
        scope="flat silicone; everything not named here is the problem of design_map.json 'problem' (design.py), "
              "unchanged: path family and grid (ds 0.5 h, dL 0.1 Pa), admissible shear {0} union [1.4, 8] Pa, "
              "one-standard-error rule over step, ramp, two-level, M_SUB sub-steps",
        variants=VARIANT_TEXT,
        dynamics="the model's dynamics are not changed by a variant (the damage rule uses the fraction matched to the "
                 "shear applied, model.py); each variant only scores the same trajectories differently. V1-V4 >= V0 "
                 "for every path and draw (mean, end value >= minimum; A + C >= F; 1 >= F)",
        T_u=dict(value=D.T_U, source=D.DARDIK),
        T_c=dict(values=list(D.T_C_MAP), source="as design_map.json: 8 h, the length of the Stefopoulos 2022 protocols "
                 "(Figs. 1 and 4); 12 h, the 8-Pa phase of Wu 2021; 16 h, the steady flow of Robotti 2014"),
        targets=dict(values=targets, source="as design_map.json: 1.5 Pa to the highest calibrated shear on silicone "
                     "(8 Pa) in steps of 0.5 Pa (design._targets over design.calibrated_range)"),
        records="5-min records of the model (model.DT) in [T_c, T_c + T_u], as design.outcomes",
        sub_steps=dict(value=M.M_SUB, source="model.M_SUB, numerical setting; convergence in calibration.json "
                       "'substeps'"),
        draws="calibration.json ensemble.draws: 400 posterior draws, tau_x uniform inside the selected interval "
              f"{sel} Pa",
        selection="design.one_se: the first kind of step, ramp, two-level whose gap to the best path is at most its "
                  "paired SE; " + D.ONE_SE_REF,
        reported=dict(
            J="expected readiness q-bar: the (weighted) mean of q_i over the sets",
            SE_of_mean="Monte Carlo SE of q-bar: sqrt(sum_i w_i (q_i - q-bar)^2 / M_eff), M_eff = 1 / sum w_i^2 "
                       "(= 400 for the draws)",
            one_se="gap, SE, sd, P_d_gt_0, qualifies of design.one_se for the best path of each kind",
            gain_over_step="paired difference chosen - step: weighted mean and SE as SE_of_mean",
            step_ties_best=f"the step's gap to the best path is at most {TIE:g} (values closer than {TIE:g} count as "
                           "equal, the paper's convention for device outcomes): every kind reaches the best q-bar and "
                           "the step is chosen as the simplest",
            differs_from_V0="the chosen path (kind and parameters) differs from the V0 choice on the draws at the same "
                            "T_c and target; kind_differs_from_V0: the kind differs",
            V0_choice="the V0 choice scored under the variant (or mixture): J, loss = paired mean of chosen - V0 "
                      "choice with its SE; loses_more_than_one_SE: loss > SE, the tolerance of the one-SE rule"),
        baseline_check="V0 on the draws against every flat-silicone row of design_map.json, field by field as written "
                       "(6 significant digits): chosen kind and parameters, J of the chosen path, the step, the best "
                       "ramp, the best two-level path and the best path, their labels, and gap, SE and qualifies of "
                       "the one-SE rule",
        kernel_check="V0 of this module's kernel against design.outcomes (design._qmin_batch) on the whole family and "
                     "all 400 draws at the targets listed, T_c = 8 h: largest absolute difference and exact equality",
        check_B=dict(
            sets={lab: dict(tau_x=[float(x) for x in s], chi2=cal["point"]["multistart"][lab]["best_chi2"],
                            delta_chi2=cal["point"]["intervals"][lab]["dchi2"], weight=iw[lab])
                  for lab, s in sets.items()},
            sets_source="design.interval_fit_sets(label): the point fit restricted to the interval (calibration.json "
                        "point.multistart[label].theta) with tau_x at design.interval_points: the ends moved inside by "
                        "dL / 2 = 0.05 Pa (so neither equals a training shear or a grid level) and the midpoint; the "
                        "same sets as experiment.json robustness.single_sets and switch_experiment.json "
                        "interval_separation",
            interval_weights=dict(values=iw, rule=cal["ensemble"]["interval_weights"]["rule"],
                                  source="calibration.json ensemble.interval_weights, as switch_experiment.json "
                                         "mixture_check"),
            mixtures=dict(two_intervals=f"the 400 draws share 1 - w, the three {LOW} Pa sets share w = "
                                        f"{iw[LOW]:.4f} equally (the weights of 4-5 and 6-8 Pa go to the draws)",
                          all_intervals=f"the 400 draws share the weight of {sel} Pa, the three sets of each other "
                                        "interval share its weight equally; normalised to sum 1"),
            selection="design.one_se with the weights: weighted mean, weighted paired SE with M_eff = 1 / sum w^2 "
                      "(Kish effective sample size, as design.one_se)",
            caveat="three point fits stand in for each interval, so the spread of the parameters within it, and of "
                   "tau_x between the three points, is not represented. The SE treats the sets as if they were "
                   "draws; it is not a posterior uncertainty. A sensitivity check, not a posterior",
            components="for the chosen path, the step and the V0 choice: q-bar over the draws alone and q of each "
                       "point-fit set (q_of_sets, by interval and tau_x)",
            single_set_check="q of the 1.4-4 Pa sets at 8 Pa and T_c = 8 h against experiment.json "
                             "robustness.single_sets (step, best per kind, the chosen design of experiment.json)"),
        threads="numba threads: a compute setting; every (path, set) pair is an independent job, so results do not "
                "depend on it",
        status="simulations of the model; no experiment has been run")


# ------------------------------------------------------------------------------------------------
# Run
# ------------------------------------------------------------------------------------------------
def _exp_single_set_check(q0, fam, kinds, cols, txs, base_choice_index):
    """q of the 1.4-4 Pa sets at (8 Pa, T_c 8 h) against experiment.json robustness.single_sets."""
    try:
        e = json.load(open(D.OUT / "experiment.json"))["robustness"]["single_sets"]
    except (OSError, KeyError):
        return dict(available=False)
    out = dict(available=True, sets={})
    j = D._jsonable
    for c, tx in zip(cols, txs):
        key = [k for k in e if k.startswith(f"{LOW} Pa interval fit") and k.endswith(f"tau_x {tx:g}")]
        if not key:
            out["sets"][f"{tx:g}"] = dict(found=False)
            continue
        ref = e[key[0]]
        q = q0[:, c]
        here = dict(best_q=float(q.max()),
                    per_kind={k: float(q[kinds == k].max()) for k in D.KINDS},
                    q_of_chosen_design=float(q[base_choice_index]))
        same = (j(here["best_q"]) == ref["best_q"]
                and all(j(here["per_kind"][k]) == ref["per_kind"][k]["q"] for k in D.KINDS)
                and j(here["q_of_chosen_design"]) == ref["q_of_chosen_design"])
        out["sets"][f"{tx:g}"] = dict(found=True, key=key[0], here=here, identical_as_written=bool(same))
    return out


def run(log=print, threads=2, write=None, T_cs=D.T_C_MAP, targets=None, kernel_check_targets=(5.5, 8.0)):
    """Both checks for every T_c in T_cs and every target. write: optional callable given the partial result after
    each T_c. Returns the result dict of design_checks.json."""
    cal = json.load(open(D.OUT / "calibration.json"))
    base_rows = {(r["T_c"], r["target"]): r for r in json.load(open(D.OUT / "design_map.json"))["rows"]
                 if r["surface"] == SURFACE}
    draws = D.load_draws()
    nd = draws.shape[0]
    sets = other_interval_sets(cal)
    iw = cal["ensemble"]["interval_weights"]["weights"]
    sel_iv = cal["point"]["interval"]
    col_lab, col_tx, mats = [], [], [draws]
    for lab, s in sets.items():
        for tx, v in s.items():
            col_lab.append(lab)
            col_tx.append(tx)
            mats.append(v[None])
    allsets = np.concatenate(mats)
    set_cols = {lab: [nd + k for k, l in enumerate(col_lab) if l == lab] for lab in sets}
    wmix = {k: mixture_weights(k, nd, sets, iw, sel_iv) for k in MIXTURES}
    targets = targets or D._targets(*D.calibrated_range(SURFACE))
    res = dict(problem=problem(cal, sets, targets),
               inputs=dict(surface=SURFACE, n_draws=nd, T_u=D.T_U, T_c=list(T_cs), targets=targets,
                           sets=[dict(interval=l, tau_x=float(t)) for l, t in zip(col_lab, col_tx)],
                           mixture_M_eff={k: float(1.0 / np.sum(w[w > 0] ** 2)) for k, w in wmix.items()},
                           mixture_weight_of_draws={k: float(w[:nd].sum()) for k, w in wmix.items()},
                           mixture_weight_of_each_interval={k: {lab: float(w[c].sum()) for lab, c in set_cols.items()}
                                                            for k, w in wmix.items()}),
               baseline_check=dict(rows=[]), kernel_check=[], check_A=dict(rows=[]), check_B=dict(rows=[]))
    t_all = time.time()
    for T_c in T_cs:
        if T_c + D.T_U > D.longest_course() + 1e-9:
            raise ValueError(f"T_c + T_u = {T_c + D.T_U} h exceeds the longest calibrated course")
        for tau in targets:
            t0 = time.time()
            fam = D.family(tau, T_c, SURFACE)
            kinds = np.array([p.kind for p in fam])
            i_step = int(np.nonzero(kinds == "step")[0][0])
            sh = D.shear_paths(fam, tau, T_c, D.T_U)
            q = variant_outcomes(sh, allsets, tau, T_c, threads=threads)
            secs = time.time() - t0
            qd = q[:, :nd, :]
            # Check A
            r0, i0 = choice(qd[:, :, 0], kinds, fam, tau, T_c)
            r0["chosen"]["q_p5_p50_p95"] = D._q3(qd[i0, :, 0])
            rowA = dict(T_c=T_c, target=tau, n_paths=len(fam), fraction_draws_across=float(np.mean(D.across(tau, draws))),
                        seconds=round(secs, 2), variants=dict(V0=r0))
            for v in range(1, len(VARIANTS)):
                rv, iv = choice(qd[:, :, v], kinds, fam, tau, T_c, i_ref=i0)
                rv["chosen"]["q_p5_p50_p95"] = D._q3(qd[iv, :, v])
                rowA["variants"][VARIANTS[v]] = rv
            res["check_A"]["rows"].append(rowA)
            # baseline check against design_map.json
            b = base_rows.get((T_c, tau))
            mism = None if b is None else _baseline_compare(r0, b)
            res["baseline_check"]["rows"].append(dict(T_c=T_c, target=tau, found=b is not None,
                                                      identical=bool(b is not None and not mism), mismatches=mism))
            # kernel check against design.outcomes
            if T_c == D.T_C_EXPERIMENT and tau in kernel_check_targets:
                qb = D.outcomes(sh, draws, tau, T_c, SURFACE, threads=threads)["q"]
                res["kernel_check"].append(dict(T_c=T_c, target=tau, n_values=int(qb.size),
                                                max_abs_difference=float(np.max(np.abs(qb - qd[:, :, 0]))),
                                                exactly_equal=bool(np.array_equal(qb, qd[:, :, 0]))))
            # Check B (V0 readiness, weighted)
            rowB = dict(T_c=T_c, target=tau, mixtures={})
            q0 = q[:, :, 0]
            for mk, w in wmix.items():
                keep = w > 0
                rm, im = choice(q0[:, keep], kinds, fam, tau, T_c, weights=w[keep], i_ref=i0)
                comp = {}
                for nm, ii in (("chosen", im), ("step", i_step), ("V0_choice", i0)):
                    comp[nm] = dict(label=fam[ii].label(tau, T_c), J_draws=float(np.mean(q0[ii, :nd])),
                                    q_of_sets={lab: _set_q(q0, ii, c, [f"{col_tx[k - nd]:g}" for k in c])
                                               for lab, c in set_cols.items() if np.all(keep[c])})
                rm["components"] = comp
                rowB["mixtures"][mk] = rm
            if T_c == D.T_C_EXPERIMENT and tau == 8.0:
                res["check_B"]["single_set_check"] = _exp_single_set_check(
                    q0, fam, kinds, set_cols[LOW], [col_tx[k - nd] for k in set_cols[LOW]], i0)
            res["check_B"]["rows"].append(rowB)
            ch = {k: rowA["variants"][k]["chosen"] for k in VARIANTS}
            log(f"T_c {T_c:4.0f} tau {tau:4.1f} ({secs:5.1f} s) baseline {'ok' if not mism else 'MISMATCH'}: "
                + "; ".join(f"{k} {ch[k]['label']} {ch[k]['J']:.4f}" for k in VARIANTS)
                + " | B: " + "; ".join(f"{mk} {rowB['mixtures'][mk]['chosen']['label']} "
                                       f"{rowB['mixtures'][mk]['chosen']['J']:.4f}" for mk in MIXTURES))
        res["summary"] = summary(res)
        if write is not None:
            write(res)
        log(f"T_c {T_c:g} h done ({time.time() - t_all:.0f} s so far)")
    res["summary"] = summary(res)
    return res


# ------------------------------------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------------------------------------
def _at(rows, T_c, tau):
    for r in rows:
        if r["T_c"] == T_c and r["target"] == tau:
            return r
    return None


def _brief(r):
    """chosen path, its J and SE, the step's J and SE, the gain over the step and the V0 choice under r."""
    d = dict(chosen=r["chosen"]["label"], kind=r["chosen"]["kind"], params=r["chosen"]["params"],
             J=r["chosen"]["J"], SE_of_mean=r["chosen"]["SE_of_mean"], step_J=r["step"]["J"],
             step_SE_of_mean=r["step"]["SE_of_mean"], gain_over_step=r["gain_over_step"]["mean"],
             gain_over_step_SE=r["gain_over_step"]["SE"], step_ties_best=r["step_ties_best"])
    if "V0_choice" in r:
        d.update(V0_choice=r["V0_choice"]["label"], V0_choice_J=r["V0_choice"]["J"],
                 V0_choice_loss=r["V0_choice"]["loss"], V0_choice_loss_SE=r["V0_choice"]["SE"])
    return d


def _changes(rows, get):
    """Per T_c: targets where the choice differs from V0, where the kind differs, where the V0 choice loses more
    than one SE, the largest loss of the V0 choice, and the 8-Pa row in brief."""
    out = {}
    for T_c in sorted({r["T_c"] for r in rows}):
        rr = [(r["target"], get(r)) for r in rows if r["T_c"] == T_c]
        worst = max(rr, key=lambda x: x[1]["V0_choice"]["loss"])
        at8 = [x for t, x in rr if t == 8.0]
        out[f"{T_c:g}"] = dict(
            targets_choice_differs=[t for t, x in rr if x["differs_from_V0"]],
            targets_kind_differs=[t for t, x in rr if x["kind_differs_from_V0"]],
            targets_V0_choice_loses_more_than_one_SE=[t for t, x in rr if x["V0_choice"]["loses_more_than_one_SE"]],
            largest_loss_of_V0_choice=dict(target=worst[0], loss=worst[1]["V0_choice"]["loss"],
                                           SE=worst[1]["V0_choice"]["SE"], chosen=worst[1]["chosen"]["label"],
                                           V0_choice=worst[1]["V0_choice"]["label"]),
            targets_step_ties_best=[t for t, x in rr if x["step_ties_best"]],
            at_8_Pa=_brief(at8[0]) if at8 else None)
    return out


def summary(res):
    A = res["check_A"]["rows"]
    B = res["check_B"]["rows"]
    s = dict(baseline_reproduced=bool(all(r["identical"] for r in res["baseline_check"]["rows"])),
             baseline_rows_compared=len(res["baseline_check"]["rows"]),
             kernel_exactly_equal=bool(all(k["exactly_equal"] for k in res["kernel_check"])) if res["kernel_check"]
             else None)
    s["V0_at_8_Pa"] = {f"{T_c:g}": _brief(r["variants"]["V0"]) for T_c in sorted({r["T_c"] for r in A})
                       for r in [_at(A, T_c, 8.0)] if r is not None}
    s["check_A"] = {v: _changes(A, lambda r, v=v: r["variants"][v]) for v in VARIANTS[1:]}
    s["check_B"] = {mk: _changes(B, lambda r, mk=mk: r["mixtures"][mk]) for mk in MIXTURES}
    return s


def stage(log=print, threads=2):
    """Run both checks and write design_checks.json (after each T_c and at the end)."""
    res = run(log=log, threads=threads, write=lambda d: D.write(NAME, d))
    D.write(NAME, res)
    return res


if __name__ == "__main__":
    th = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    t0 = time.time()
    print(f"== design checks, threads {th}", flush=True)
    res = run(log=lambda *a: print(*a, flush=True), threads=th, write=lambda d: D.write(NAME, d))
    D.write(NAME, res)
    print(f"== design checks done in {time.time() - t0:.0f} s; wrote {D.OUT / NAME}", flush=True)
