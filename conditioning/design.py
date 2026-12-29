"""Design of a conditioning path for a target wall shear stress: a control problem with no weights,
penalties, hold, minimum shear or tolerance.

Inputs (operational, stated where they are used)
------------------------------------------------
tau*      target shear (Pa), the shear of the intended use
surface   one of model.SURFACES
T_c       conditioning window (h): flow starts at t = 0 from static culture, use (implantation) starts at T_c.
          The experiment uses T_C_EXPERIMENT = 8 h, the length of the Stefopoulos 2022 protocols (Figs. 1, 4);
          the map reports 8, 12 and 16 h.
T_u       use window (h): T_U = 24 h, the time after implantation at which Dardik, Liu and Ballermann
          (J Vasc Surg 1999;29:157-67, doi 10.1016/s0741-5214(99)70357-5, PMID 9882800) evaluated the
          endothelial lining of shear-conditioned grafts ('Endothelial cell identity, density, and graft patency
          rate were evaluated 24 hours after implantation'). T_c + T_u may not exceed the longest calibrated time
          course (longest_course(), 48 h).
draws     posterior parameter draws (calibration.json 'ensemble'), equal weights unless weights are given.

Admissible shear
----------------
{0} union [tau_cal_min, tau_cal_max]: the lowest and highest non-zero shear of the training protocols on the
surface's material (calibrated_range; computed from observations.py). Static culture (0) is admissible.

Path family on [0, T_c); tau(t) = tau* on [T_c, T_c + T_u] for every path
-------------------------------------------------------------------------
step        0 free parameters   tau(t) = tau*
ramp        1                   tau(t) = tau* min(t / d, 1), d in {ds, 2 ds, ..., T_c}. A ramp lies below
                                tau_cal_min for its first d tau_cal_min / tau* hours (reported as a flag).
two-level   2                   tau(t) = L for t < s, tau* for s <= t < T_c; s in {ds, ..., T_c} and L in
                                {0} union [tau_cal_min, tau_cal_max] on the grid dL, L != tau*. L = 0 is a delayed
                                start; s = T_c holds L for the whole window.
Grid: ds = 0.5 h, dL = 0.1 Pa (numerical setting; refinement check in design_map.json 'robustness').
The shear of each 5-min step is tau at the start of the step (as observations.Protocol.shear on the record grid).

Outcome per draw i
------------------
F_i(t) = A_i(t) (ordered along the flow) if tau* < tau_x,i, else C_i(t) (ordered across): the matched fraction.
Q_i(t) = R_i(t) (1 - D_i(t)) F_i(t): the fraction of the original area that is covered, connected and ordered as
         the target demands (if the three act independently); no weights.
q_i    = min of Q_i over the 5-min records in [T_c, T_c + T_u] (the monolayer has to be usable at every time of use).

Objective and selection
-----------------------
J(path) = sum_i w_i q_i(path), w_i = 1 / n_draws (the posterior expectation).
One-standard-error rule (Breiman, Friedman, Olshen and Stone, Classification and Regression Trees, 1984;
Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, 2nd ed., 2009, Sect. 7.10), over the
kinds in order of their number of free parameters (step, ramp, two-level):
    best = argmax J over the family; for kind k, path_k = argmax J within k, d_i = q_i(best) - q_i(path_k),
    gap_k = sum_i w_i d_i, SE_k = sqrt(sum_i w_i (d_i - gap_k)^2 / M_eff), M_eff = 1 / sum_i w_i^2;
    choose path_k of the first kind with gap_k <= SE_k (the last kind always qualifies).
SE_k is the paired standard error of the posterior-mean gap over the draws (Monte Carlo error over the draws);
the posterior SD of d_i and P(d_i > 0) are reported with it.

Switch-placing experiment
-------------------------
Constant shear L from static culture for T h on flat silicone (switch_experiment): for each level, the fraction of
the draws that order across (tau_x < L), the outcome at T, the two branches (along, across) and what observing the
branch tells about tau_x (expected posterior SD and interval width). Definitions: switch_experiment.json 'problem'.

Main functions: calibrated_range, longest_course, Path, family, references, shear_paths, outcomes, one_se,
design, trajectories, keys, switch_experiment. `python -m conditioning.design [map experiment switch keys robustness]`
writes results/conditioning/design_map.json, experiment.json, switch_experiment.json and keys.json.
"""
import json
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path as _FsPath

import numpy as np
from numba import njit, prange

from . import model as M
from . import observations as O
from ._kernel import _traj

T_U = 24.0                 # h, Dardik, Liu and Ballermann 1999 (lining evaluated 24 h after implantation)
T_C_EXPERIMENT = 8.0       # h, length of the Stefopoulos 2022 protocols (Figs. 1 and 4)
T_C_MAP = (8.0, 12.0, 16.0)
DS = 0.5                   # h, switch-time grid (numerical setting; refinement check)
DL = 0.1                   # Pa, level grid (numerical setting; refinement check)
KINDS = ("step", "ramp", "two-level")
N_FREE = {"step": 0, "ramp": 1, "two-level": 2}
DARDIK = ("Dardik, Liu and Ballermann, J Vasc Surg 1999;29:157-67 (doi 10.1016/s0741-5214(99)70357-5, PMID 9882800): "
          "'Endothelial cell identity, density, and graft patency rate were evaluated 24 hours after implantation.'")
ONE_SE_REF = ("Breiman, Friedman, Olshen and Stone, Classification and Regression Trees, 1984; Hastie, Tibshirani and "
              "Friedman, The Elements of Statistical Learning, 2nd ed., 2009, Sect. 7.10")


# ------------------------------------------------------------------------------------------------
# Calibrated range and time course (from the training data)
# ------------------------------------------------------------------------------------------------
def _training_protocols(obs=None, protocols=None):
    tr = O.observations("train", obs)
    return O.protocols_for(tr, protocols), tr


def calibrated_range(surface="silicone_flat", exact=False, obs=None, protocols=None):
    """(tau_cal_min, tau_cal_max): lowest and highest non-zero shear of the training protocols on the surface's
    material (silicone or COC; exact=True: on this surface only). Segment ends span each linear segment."""
    s = M.SURFACES[surface] if isinstance(surface, str) else surface
    prots, _ = _training_protocols(obs, protocols)
    v = []
    for p in prots:
        ps = M.SURFACES[p.surface]
        if (ps == s) if exact else (ps.coc == s.coc):
            v += [x for d, a, b in p.segments for x in (a, b) if x > 0]
    if not v:
        return None
    return float(min(v)), float(max(v))


def longest_course(obs=None):
    """Longest calibrated time course: the latest time of a training observation (h)."""
    return float(max(o.time for o in O.observations("train", obs)))


def training_shears(surface="silicone_flat", exact=False):
    """Sorted distinct non-zero shears of the training protocols on the surface's material (or surface)."""
    s = M.SURFACES[surface]
    prots, _ = _training_protocols()
    v = {x for p in prots if ((M.SURFACES[p.surface] == s) if exact else (M.SURFACES[p.surface].coc == s.coc))
         for d, a, b in p.segments for x in (a, b) if x > 0}
    return sorted(v)


# ------------------------------------------------------------------------------------------------
# Path family
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Path:
    """One conditioning path on [0, T_c); the target follows on [T_c, T_c + T_u].
    kind 'step' (no parameters), 'ramp' (d, h) or 'two-level' (L Pa until s h, then the target)."""
    kind: str
    d: float = None
    L: float = None
    s: float = None

    def label(self, tau=None, T_c=None):
        tgt = "the target" if tau is None else f"{tau:g} Pa"
        if self.kind == "step":
            return f"step to {tgt}"
        if self.kind == "ramp":
            return f"ramp 0 to {tgt} over {self.d:g} h"
        if self.L == 0:
            head = f"static for {self.s:g} h"
        else:
            head = f"{self.L:g} Pa for {self.s:g} h"
        if T_c is not None and abs(self.s - T_c) < 1e-9:
            return f"{head} (whole window), then {tgt}"
        return f"{head}, then {tgt}"

    def shear_at(self, t, tau):
        """Shear (Pa) at times t (h); tau after the conditioning part (the caller cuts at T_c)."""
        t = np.asarray(t, float)
        if self.kind == "step":
            return np.full(t.shape, float(tau))
        if self.kind == "ramp":
            return float(tau) * np.minimum(t / self.d, 1.0)
        return np.where(t < self.s - 1e-9, float(self.L), float(tau))

    def params(self):
        return {k: v for k, v in asdict(self).items() if v is not None}


def _grid(lo, hi, step):
    n = int(np.floor((hi - lo) / step + 1e-9))
    return np.round(lo + step * np.arange(n + 1), 10)


def levels(surface="silicone_flat", dL=DL):
    """Admissible levels on the grid: 0 and tau_cal_min, tau_cal_min + dL, ..., tau_cal_max."""
    lo, hi = calibrated_range(surface)
    return np.concatenate([[0.0], _grid(lo, hi, dL)])


def family(tau, T_c, surface="silicone_flat", ds=DS, dL=DL):
    """The path family Phi(tau*, T_c): [step] + ramps + two-level paths (list of Path)."""
    lo, hi = calibrated_range(surface)
    if not (lo - 1e-9 <= tau <= hi + 1e-9):
        raise ValueError(f"target {tau} Pa outside the calibrated range [{lo}, {hi}] Pa of {surface}")
    sw = _grid(ds, T_c, ds)
    out = [Path("step")]
    out += [Path("ramp", d=float(d)) for d in sw]
    for s in sw:
        for L in levels(surface, dL):
            if abs(L - tau) > 1e-9:
                out.append(Path("two-level", L=float(L), s=float(s)))
    return out


def references(tau):
    """Literature protocols, as members of the two-level kind: 8 h at 1.4 Pa then the target (Stefopoulos 2022
    Fig. 4g: 'fully aligned' monolayers at 1.4 Pa switched to 8 Pa) and 1 h at 1.4 Pa then the target (Wu 2021
    Methods 2.5: 1 h at 1.4 Pa before 12 h at 8 Pa)."""
    return {"1.4 Pa for 8 h then the target (Stefopoulos 2022 Fig. 4g protocol)": Path("two-level", L=1.4, s=8.0),
            "1 h at 1.4 Pa then the target (Wu 2021 protocol)": Path("two-level", L=1.4, s=1.0)}


def n_steps(T_c, T_u):
    return int(round((T_c + T_u) / M.DT))


def shear_paths(paths, tau, T_c, T_u=T_U, t0=0.0, prefix=None):
    """Shear per 5-min step (n_paths, n_steps) on [0, T_c + T_u): the path on [0, T_c), the target after.
    Receding horizon (closed loop): with t0 > 0 the path is applied from t0 on (its own clock starts at t0; build the
    candidates with family(tau, T_c - t0, ...)) and `prefix`, the shear already applied on [0, t0) (one value per
    5-min step), fills the steps before t0."""
    t = np.arange(n_steps(T_c, T_u)) * M.DT
    k0 = int(round(t0 / M.DT))
    if k0 and (prefix is None or len(prefix) < k0):
        raise ValueError("t0 > 0 needs the applied shear on [0, t0) as prefix")
    out = np.empty((len(paths), len(t)))
    for i, p in enumerate(paths):
        sh = p.shear_at(t - t0, tau)
        sh[t >= T_c - 1e-9] = tau
        if k0:
            sh[:k0] = np.asarray(prefix, float)[:k0]
        out[i] = sh
    return out


def switch_interval(path=None):
    """The tau_x interval selected by the calibration (calibration.json point.interval), as (lo, hi) in Pa; the
    ensemble draws hold tau_x uniform inside it (calibrate.ensemble)."""
    lab = json.load(open(path or OUT / "calibration.json"))["point"]["interval"]
    return M.TAU_X_INTERVALS[[f"{a:g}-{b:g}" for a, b in M.TAU_X_INTERVALS].index(lab)]


def interval_label(interval):
    return "{:g}-{:g}".format(*interval)


def interval_points(interval, dL=DL):
    """tau_x values that stand for one switch interval (lo, hi) in single-set runs: the two ends moved inside by half
    the level grid (dL / 2), so that neither equals a training shear or a level of the grid, and the midpoint."""
    lo, hi = interval
    return tuple(float(np.round(x, 10)) for x in (lo + dL / 2, (lo + hi) / 2, hi - dL / 2))


def interval_fit_sets(label, cal=None):
    """Single parameter sets of one tau_x interval: the point fit restricted to that interval
    (calibration.json point.multistart[label].theta) with tau_x at interval_points(interval).
    Returns dict tau_x -> parameter vector (20,)."""
    cal = cal if cal is not None else json.load(open(OUT / "calibration.json"))
    iv = M.TAU_X_INTERVALS[[interval_label(x) for x in M.TAU_X_INTERVALS].index(label)]
    base = M.theta_vector(cal["point"]["multistart"][label]["theta"])
    out = {}
    for tx in interval_points(iv):
        v = base.copy()
        v[M.IDX["tau_x"]] = tx
        out[tx] = v
    return out


def path_flags(p, tau, surface="silicone_flat", T_c=None):
    """Flags of a path: hours below the calibrated range (ramps), a level inside the switch interval."""
    lo, hi = calibrated_range(surface)
    tx = switch_interval()
    f = {}
    if p.kind == "ramp":
        f["h_below_calibrated_range"] = float(p.d * min(lo / tau, 1.0))
    if p.kind == "two-level" and tx[0] < p.L < tx[1]:
        f["level_inside_switch_interval"] = True
    return f


# ------------------------------------------------------------------------------------------------
# Outcomes: q per (path, draw) and the components at the time of the minimum (compiled)
# ------------------------------------------------------------------------------------------------
_QFIELDS = np.array([M.FIELD_ID[f] for f in ("A", "C", "D", "R")], np.int64)


@njit(cache=True, parallel=True)
def _qmin_batch(paths, pp1, thetas, across, grat, coc, fo, m, dt, rec, fields, out):
    """out (n_paths, n_sets, 6): q = min over the records rec of Q = R (1 - D) F, the record index of the
    minimum (first if tied), R, 1 - D and F there, and Q at the first record."""
    n_paths = paths.shape[0]
    n_sets = thetas.shape[0]
    nr = rec.shape[0]
    for q in prange(n_paths * n_sets):
        i = q // n_sets
        s = q - i * n_sets
        buf = np.empty((4, nr))
        _traj(paths[i], pp1[i], thetas[s], grat, coc, fo, m, dt, rec, fields, buf)
        best = 1e300
        kb = 0
        q0 = 0.0
        for r in range(nr):
            F = buf[1, r] if across[s] else buf[0, r]
            Qv = buf[3, r] * (1.0 - buf[2, r]) * F
            if r == 0:
                q0 = Qv
            if Qv < best:
                best = Qv
                kb = r
        Fb = buf[1, kb] if across[s] else buf[0, kb]
        out[i, s, 0] = best
        out[i, s, 1] = rec[kb]
        out[i, s, 2] = buf[3, kb]
        out[i, s, 3] = 1.0 - buf[2, kb]
        out[i, s, 4] = Fb
        out[i, s, 5] = q0


def across(tau, thetas):
    """True where the target orders cells across the flow for the draw (tau* >= tau_x), so F = C."""
    th = np.atleast_2d(np.asarray(thetas, float))
    return tau >= th[:, M.IDX["tau_x"]]


def outcomes(shear, thetas, tau, T_c, surface="silicone_flat", m=M.M_SUB, threads=3, pp1=None):
    """q and its components for shear (n_paths, n_steps) under thetas (n_sets, 20).
    Returns dict of (n_paths, n_sets): q, t_min (h), R, one_minus_D, F at the minimum, Q_Tc (Q at T_c)."""
    import numba
    s = M.SURFACES[surface] if isinstance(surface, str) else surface
    shear = np.ascontiguousarray(np.atleast_2d(np.asarray(shear, float)))
    thetas = np.ascontiguousarray(np.atleast_2d(np.asarray(thetas, float)))
    ns = shear.shape[1]
    k0 = int(round(T_c / M.DT))
    rec = np.arange(k0, ns + 1, dtype=np.int64)
    pp = (np.zeros(shear.shape, np.bool_) if pp1 is None
          else np.ascontiguousarray(np.broadcast_to(np.asarray(pp1, np.bool_), shear.shape)))
    out = np.empty((shear.shape[0], thetas.shape[0], 6))
    old = numba.get_num_threads()
    numba.set_num_threads(int(threads))
    try:
        _qmin_batch(shear, pp, thetas, across(tau, thetas), int(s.grating), int(s.coc), float(s.order), int(m), M.DT,
                    rec, _QFIELDS, out)
    finally:
        numba.set_num_threads(old)
    return dict(q=out[..., 0], t_min=out[..., 1] * M.DT, R=out[..., 2], one_minus_D=out[..., 3], F=out[..., 4],
                Q_Tc=out[..., 5])


# ------------------------------------------------------------------------------------------------
# Objective and the one-standard-error rule
# ------------------------------------------------------------------------------------------------
def _w(n, weights):
    w = np.full(n, 1.0 / n) if weights is None else np.asarray(weights, float) / np.sum(weights)
    return w, 1.0 / np.sum(w ** 2)


def objective(q, weights=None):
    """J = sum_i w_i q_i over the draws (axis 1)."""
    w, _ = _w(q.shape[1], weights)
    return q @ w


def one_se(q, kinds, weights=None):
    """The one-standard-error rule over the kinds in KINDS order. q (n_paths, n_draws); kinds (n_paths,) labels.
    Returns dict: best (index), J (n_paths,), per kind: index, J, gap, SE, sd (posterior SD of the paired difference),
    P_d_gt_0, qualifies; chosen (index), chosen_kind."""
    kinds = np.asarray(kinds)
    w, meff = _w(q.shape[1], weights)
    J = q @ w
    best = int(np.argmax(J))
    res = dict(best=best, J=J, M_eff=float(meff), per_kind={}, chosen=None, chosen_kind=None)
    for k in KINDS:
        idx = np.nonzero(kinds == k)[0]
        if idx.size == 0:
            continue
        i = int(idx[np.argmax(J[idx])])
        d = q[best] - q[i]
        gap = float(d @ w)
        var = float(((d - gap) ** 2) @ w)
        se = float(np.sqrt(var / meff))
        ok = gap <= se
        res["per_kind"][k] = dict(index=i, J=float(J[i]), gap=gap, SE=se, sd=float(np.sqrt(var)),
                                  P_d_gt_0=float(w @ (d > 0)), qualifies=bool(ok))
        if ok and res["chosen"] is None:
            res["chosen"], res["chosen_kind"] = i, k
    return res


def _q3(x):
    return [float(v) for v in np.percentile(x, [5, 50, 95])]


def summarise(i, paths, oc, tau, T_c, surface, weights=None):
    """Summary of path i: label, parameters, J, q 5/50/95 %, Q at T_c, components at the time of the minimum."""
    p = paths[i]
    w, _ = _w(oc["q"].shape[1], weights)
    d = dict(kind=p.kind, params=p.params(), label=p.label(tau, T_c), J=float(oc["q"][i] @ w),
             q_p5_p50_p95=_q3(oc["q"][i]), Q_at_Tc_mean=float(oc["Q_Tc"][i] @ w),
             at_minimum=dict(t_h_p5_p50_p95=_q3(oc["t_min"][i]),
                             **{c: dict(mean=float(oc[c][i] @ w), p5_p50_p95=_q3(oc[c][i]))
                                for c in ("R", "one_minus_D", "F")}))
    d.update(path_flags(p, tau, surface, T_c))
    return d


def subset_choice(q, kinds, mask):
    r = one_se(q[:, mask], kinds)
    return r["chosen"], r


def design(tau, T_c, T_u=T_U, surface="silicone_flat", thetas=None, ds=DS, dL=DL, m=M.M_SUB, threads=3,
           weights=None, extra=None, subsets=True):
    """Solve the problem for one target: evaluate the family, apply the one-standard-error rule, summarise the
    chosen path, the step, the best ramp and the best two-level path. extra: dict name -> Path evaluated alongside
    (not selectable). subsets: repeat the choice within the draws in the lowest and highest quartile of J* and of
    tau_x, and report whether it changes. Returns (result dict, paths, outcomes)."""
    if T_c + T_u > longest_course() + 1e-9:
        raise ValueError(f"T_c + T_u = {T_c + T_u} h exceeds the longest calibrated course {longest_course()} h")
    if thetas is None:
        thetas = load_draws()
    thetas = np.atleast_2d(thetas)
    fam = family(tau, T_c, surface, ds, dL)
    ex = dict(extra or {})
    paths = fam + list(ex.values())
    t0 = time.time()
    oc = outcomes(shear_paths(paths, tau, T_c, T_u), thetas, tau, T_c, surface, m, threads)
    secs = time.time() - t0
    nf = len(fam)
    kinds = np.array([p.kind for p in fam])
    qf = oc["q"][:nf]
    sel = one_se(qf, kinds, weights)
    lo, hi = calibrated_range(surface)
    lo_x, hi_x = calibrated_range(surface, exact=True) or (None, None)
    res = dict(target=float(tau), T_c=float(T_c), T_u=float(T_u), surface=surface, n_draws=int(thetas.shape[0]),
               M_eff=sel["M_eff"], grid=dict(ds=ds, dL=dL), n_paths=nf,
               n_per_kind={k: int(np.sum(kinds == k)) for k in KINDS}, seconds=round(secs, 2),
               calibrated_range=[lo, hi], range_on_this_surface=[lo_x, hi_x],
               outside_range_on_this_surface=bool(lo_x is None or not (lo_x - 1e-9 <= tau <= hi_x + 1e-9)),
               target_inside_switch_interval=bool(switch_interval()[0] < tau < switch_interval()[1]),
               fraction_draws_across=float(np.mean(across(tau, thetas))))
    res["chosen"] = summarise(sel["chosen"], paths, oc, tau, T_c, surface, weights)
    res["chosen"]["kind_rule"] = sel["chosen_kind"]
    res["best_overall"] = summarise(sel["best"], paths, oc, tau, T_c, surface, weights)
    names = {"step": "step", "ramp": "best_ramp", "two-level": "best_two_level"}
    for k, v in sel["per_kind"].items():
        res[names[k]] = summarise(v["index"], paths, oc, tau, T_c, surface, weights)
        res[names[k]]["one_se"] = {a: v[a] for a in ("gap", "SE", "sd", "P_d_gt_0", "qualifies")}
    for nme in ex:
        j = nf + list(ex).index(nme)
        res.setdefault("extra", {})[nme] = summarise(j, paths, oc, tau, T_c, surface, weights)
        d = oc["q"][sel["chosen"]] - oc["q"][j]
        res["extra"][nme]["chosen_minus_this"] = dict(mean=float(np.mean(d)), SE=float(np.std(d) / np.sqrt(len(d))),
                                                       sd=float(np.std(d)), P_gt_0=float(np.mean(d > 0)))
    if subsets and weights is None:
        res["subsets"] = _subset_flags(qf, kinds, fam, thetas, tau, T_c)
    return res, paths, oc


def _subset_flags(qf, kinds, fam, thetas, tau, T_c):
    out = {}
    for name in ("J_star", "tau_x"):
        v = thetas[:, M.IDX[name]]
        q1, q3 = np.percentile(v, [25, 75])
        lo_m, hi_m = v <= q1, v >= q3
        i_lo, r_lo = subset_choice(qf, kinds, lo_m)
        i_hi, r_hi = subset_choice(qf, kinds, hi_m)
        jl, jh = r_lo["J"], r_hi["J"]
        out[name] = dict(
            quartiles=[float(q1), float(q3)], n=[int(lo_m.sum()), int(hi_m.sum())],
            low=dict(chosen=fam[i_lo].label(tau, T_c), params=fam[i_lo].params(), kind=fam[i_lo].kind, J=float(jl[i_lo])),
            high=dict(chosen=fam[i_hi].label(tau, T_c), params=fam[i_hi].params(), kind=fam[i_hi].kind, J=float(jh[i_hi])),
            differs=bool(i_lo != i_hi), kind_differs=bool(fam[i_lo].kind != fam[i_hi].kind),
            # cost of using the other subset's choice, in each subset's own J
            cost_low_choice_in_high=float(jh[i_hi] - jh[i_lo]), cost_high_choice_in_low=float(jl[i_lo] - jl[i_hi]))
    return out


# ------------------------------------------------------------------------------------------------
# Trajectories and K1-K4
# ------------------------------------------------------------------------------------------------
def trajectories(shear, thetas, tau, surface="silicone_flat", every=3, m=M.M_SUB, threads=3, pp1=None):
    """Angle, AR, CI, retention and matched fraction of each path (rows of shear) under every draw, on the records
    0, every, 2 every, ..., n_steps. Returns (t (h), dict field -> (n_paths, n_sets, n_rec))."""
    ns = np.atleast_2d(shear).shape[1]
    rec = np.arange(0, ns + 1, every)
    o = M.batch(shear, thetas, surface, pp1, rec, ("A", "C", "D", "R", "angle", "ar", "ci"), m, np.float64, threads)
    ac = across(tau, thetas)[None, :, None]
    o["F"] = np.where(ac, o["C"], o["A"])
    o["retention"] = o["R"]
    return rec * M.DT, o


def _gridt(T):
    return np.arange(0.0, T + 1e-9, M.DT)


def keys_paths():
    """The protocols of the four key claims, exactly as coded in the audit's keys() function
    (wf3 build-backward/backward.py), on the 5-min grid; each array also gives the record times (state at the start
    of each step), so the last record is the state at the end time.
    K1 (20 h, flat silicone): A = ramp 0 to 8 Pa over 8 h, then 8 Pa; B = 4 Pa for 5.5 h, linear to 8 Pa at 6 h, then
       8 Pa (the old 0.5-h knot path '4 Pa for 6 h, then 8 Pa').
    K2 (36 h): 1.4 Pa for 12 h, then 8 or 11 Pa.
    K3 (36 h): 1 Pa from the start (direct) or a ramp 0 to 1 Pa over 8 h, then 1 Pa.
    K4 (48 h): 8 Pa for 8 h then 1.4 Pa (abrupt); 8, 6, 4 Pa for 8, 2, 2 h then 1.4 Pa (gradual); abrupt with PP1 from 7 h."""
    K = {}
    t = _gridt(20.0)
    tk = np.arange(13) * 0.5
    pb = np.interp(t, np.append(tk, 6.0 + 1e-6), np.append(np.r_[np.full(12, 4.0), 8.0], 8.0))
    pb[t >= 6.0] = 8.0
    K["K1"] = dict(t=t, shear=np.stack([np.minimum(t / 8.0, 1.0) * 8.0, pb]), names=["path_A", "path_B"])
    t = _gridt(36.0)
    K["K2"] = dict(t=t, shear=np.stack([np.where(t < 12.0, 1.4, tau) for tau in (8.0, 11.0)]), names=["8 Pa", "11 Pa"])
    tk = np.arange(21) * 0.5
    ramp = np.interp(t, np.append(tk, 10.0 + 1e-6), np.append(np.minimum(tk / 8.0, 1.0), 1.0))
    ramp[t >= 10.0] = 1.0
    K["K3"] = dict(t=t, shear=np.stack([np.full(len(t), 1.0), ramp]), names=["direct", "slow ramp (8 h)"])
    t = _gridt(48.0)
    ab = np.where(t < 8.0, 8.0, 1.4)
    gr = np.select([t < 8.0, t < 10.0, t < 12.0], [8.0, 6.0, 4.0], 1.4)
    pp1 = np.zeros((3, len(t)), bool)
    pp1[2] = t >= 7.0
    K["K4"] = dict(t=t, shear=np.stack([ab, gr, ab]), pp1=pp1, names=["abrupt", "gradual", "abrupt + PP1"],
                   drop=[8.0, 12.0, 8.0])
    return K


def keys(thetas, m=M.M_SUB, threads=3):
    """K1-K4 for every set in thetas (n_sets, 20): per-set values (arrays) and the coded criteria, part by part.
    Returns dict claim -> dict(values=..., parts=dict(name -> bool array), holds=bool array)."""
    th = np.atleast_2d(np.asarray(thetas, float))
    KP = keys_paths()
    f = ("N", "A", "C", "X", "D", "R", "angle", "ci")

    def run(k):
        d = KP[k]
        return M.batch(d["shear"], th, "silicone_flat", d.get("pp1"), None, f, m, np.float64, threads)

    out = {}
    o = run("K1")
    A_A, A_B = o["A"][0, :, -1], o["A"][1, :, -1]
    dang = o["angle"][1, :, -1] - o["angle"][0, :, -1]
    v = {nm: {q: o[q][j, :, -1] for q in f} for j, nm in enumerate(KP["K1"]["names"])}
    parts = {"0.15 < A(path A, 20 h) < 0.6": (A_A > 0.15) & (A_A < 0.6), "angle B - angle A > 10 deg": dang > 10,
             "A(path B, 20 h) < 0.05": A_B < 0.05}
    out["K1"] = dict(values=dict(v, angle_B_minus_A=dang), parts=parts)
    o = run("K2")
    v = {}
    for j, nm in enumerate(KP["K2"]["names"]):
        v[nm] = {q: o[q][j, :, -1] for q in f}
        v[nm]["matched"] = o["C"][j, :, -1]
        v[nm]["min_ci"] = 1.0 - o["D"][j].max(axis=1)
    parts = {"matched (C) at 8 Pa < 0.3": v["8 Pa"]["matched"] < 0.3, "matched (C) at 11 Pa < 0.3": v["11 Pa"]["matched"] < 0.3,
             "CI at 8 Pa < 0.8": v["8 Pa"]["ci"] < 0.8, "CI at 11 Pa < CI at 8 Pa": v["11 Pa"]["ci"] < v["8 Pa"]["ci"]}
    out["K2"] = dict(values=v, parts=parts)
    o = run("K3")
    v = {}
    for j, nm in enumerate(KP["K3"]["names"]):
        v[nm] = {q: o[q][j, :, -1] for q in f}
        v[nm]["matched"] = o["A"][j, :, -1]
    diff = {q: np.abs(v["direct"][q] - v["slow ramp (8 h)"][q]) for q in ("matched", "ci", "R", "angle")}
    parts = {f"|direct - ramp| of {q} < 0.02": diff[q] < 0.02 for q in ("matched", "ci", "R")}
    out["K3"] = dict(values=dict(v, abs_difference_direct_vs_ramp=diff), parts=parts)
    o = run("K4")
    v = {}
    for j, (nm, t0) in enumerate(zip(KP["K4"]["names"], KP["K4"]["drop"])):
        k0 = int(round(t0 / M.DT))
        row = dict(C_at_drop=o["C"][j, :, k0 - 1], angle_at_drop=o["angle"][j, :, k0 - 1])
        for dh in (2, 6, 12):
            kk = k0 + int(round(dh / M.DT))
            row[f"C_+{dh}h"] = o["C"][j, :, kk]
            row[f"angle_+{dh}h"] = o["angle"][j, :, kk]
            row[f"ci_+{dh}h"] = o["ci"][j, :, kk]
        row["peak_damage_after_drop"] = o["D"][j, :, k0:].max(axis=1)
        c = o["C"][j, :, k0:]
        below = c < 0.5 * row["C_at_drop"][:, None]
        row["h_to_half_order"] = np.where(below.any(axis=1), np.argmax(below, axis=1) * M.DT, np.nan)
        v[nm] = row
    a, g, p = v["abrupt"], v["gradual"], v["abrupt + PP1"]
    parts = {"abrupt: C(+6 h) < 0.5 C(drop)": a["C_+6h"] < 0.5 * a["C_at_drop"],
             "abrupt: peak damage after the drop > 0.2": a["peak_damage_after_drop"] > 0.2,
             "gradual: C(+6 h) > 0.8 C(drop)": g["C_+6h"] > 0.8 * g["C_at_drop"],
             "gradual: peak damage after the drop < 0.1": g["peak_damage_after_drop"] < 0.1,
             "PP1: C(+6 h) > 0.8 C(drop)": p["C_+6h"] > 0.8 * p["C_at_drop"]}
    out["K4"] = dict(values=v, parts=parts)
    for k in out:
        out[k]["holds"] = np.logical_and.reduce(list(out[k]["parts"].values()))
    return out


# ------------------------------------------------------------------------------------------------
# Measurement resolution of an experiment with n repeats per arm
# ------------------------------------------------------------------------------------------------
def measurement_sd():
    """SD per repeat of each measurable quantity, from the calibration sources, with its level.
    angle and AR: experiment level (Stefopoulos 2022 bands, SD between n' = 3-4 experiments; RMS over the bands).
    retention and CI: the sources give no between-experiment dispersion; the values below are within one
    representative experiment of Wu 2021 Fig. 5 on flat silicone (SEM x sqrt(count)): retention over 10 fields
    (field level), CI over 60 cells (cell level). The printed SEMs (a repeat's within-experiment SE) are lower
    bounds of the experiment-level SD and are given as 'lower_bound_experiment_sd'."""
    sa, na = O.pooled_between_sd("angle")
    sr, nr = O.pooled_between_sd("ar")
    rw = O.WU[("wu21_fig5_flat", "retention")]
    (d, sem), c = rw["num"], rw["ctrl"]
    ciw = O.WU[("wu21_fig5_flat", "ci")]
    n_ci = 60
    return {
        "angle": dict(sd=sa, unit="deg", level="experiment", n_bands=na,
                      source="Stefopoulos 2022 Figs. 1d,g and 4h,l: RMS of the between-experiment SDs (observations.pooled_between_sd('angle'))"),
        "ar": dict(sd=sr, unit="1", level="experiment", n_bands=nr,
                   source="Stefopoulos 2022 Figs. 1c,f and 4g,k: RMS of the between-experiment SDs (observations.pooled_between_sd('ar'))"),
        "retention": dict(sd=float(sem * np.sqrt(10) / c), unit="1", level="field (10 fields of one representative experiment)",
                          lower_bound_experiment_sd=float(sem / c),
                          source=f"Wu 2021 Fig. 5a, flat: {d:g} +- {sem:g} cells/mm2 (SEM, n = 10 fields) over the static bar {c:g}; "
                                 "SD = SEM sqrt(10) / static"),
        "ci": dict(sd=float(ciw["sem"] * np.sqrt(n_ci)), unit="1", level="cell (60 cells of one representative experiment)",
                   lower_bound_experiment_sd=float(ciw["sem"]),
                   source=f"Wu 2021 Fig. 5b, flat: C.I. {ciw['value']:g} +- {ciw['sem']:g} (SEM, n = 60 cells, caption); SD = SEM sqrt(60)"),
    }


def resolvable(sd, n):
    """Difference between two arms resolved at 2 SE with n repeats per arm: 2 sqrt(2) SD / sqrt(n)."""
    return 2.0 * np.sqrt(2.0) * sd / np.sqrt(n)


# ------------------------------------------------------------------------------------------------
# Stages (results/conditioning/design_map.json, experiment.json, switch_experiment.json, keys.json)
# ------------------------------------------------------------------------------------------------
# Output directory: results/conditioning, or $CONDITIONING_OUT (run_all --out sets both)
OUT = _FsPath(os.environ.get("CONDITIONING_OUT") or _FsPath(__file__).resolve().parents[1] / "results" / "conditioning")


def load_draws(path=None):
    d = json.load(open(path or OUT / "calibration.json"))
    return np.array(d["ensemble"]["draws"], float)


def load_point(path=None):
    d = json.load(open(path or OUT / "calibration.json"))
    return M.theta_vector(d["point"]["theta"]), d


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(f"{float(x):.6g}")
    return x


def write(name, d, indent=1):
    """Write a result file atomically (floats to 6 significant digits; indent None writes compact JSON)."""
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (name + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(_jsonable(d), fh, indent=indent, separators=None if indent else (",", ":"))
    os.replace(tmp, OUT / name)


def problem_statement():
    return dict(
        admissible="{0} union [tau_cal_min, tau_cal_max]: lowest and highest non-zero training shear on the surface's "
                   "material (silicone or COC), from observations.py",
        family="step (0 free parameters); ramp tau* min(t/d, 1), d in {ds, ..., T_c} (1); two-level L until s then "
               "tau*, s in {ds, ..., T_c}, L in {0} union [tau_cal_min, tau_cal_max] on the dL grid, L != tau* (2); "
               "tau* on [T_c, T_c + T_u] for every path; shear of a 5-min step = tau at its start",
        outcome="F_i = A if tau* < tau_x,i else C; Q_i(t) = R (1 - D) F; q_i = min of Q_i over the 5-min records in "
                "[T_c, T_c + T_u]",
        objective="J = mean of q_i over the posterior draws (equal weights)",
        selection="one-standard-error rule over the kinds step, ramp, two-level (simplest first), paired SE over the "
                  "draws: SE = sqrt(mean_i (d_i - gap)^2 / M_eff), M_eff = 1 / sum w_i^2 = n_draws; " + ONE_SE_REF,
        T_u=dict(value=T_U, source=DARDIK),
        T_c=dict(experiment=T_C_EXPERIMENT, map=list(T_C_MAP),
                 source="input; 8 h is the length of the Stefopoulos 2022 protocols (Figs. 1 and 4)"),
        longest_calibrated_course_h=longest_course(),
        grid=dict(ds=DS, dL=DL, status="numerical setting; refinement check in design_map.json 'grid_refinement'"),
        calibrated_ranges={s: calibrated_range(s) for s in M.SURFACES if s != "silicone_bf"},
        ranges_on_each_surface={s: calibrated_range(s, exact=True) for s in M.SURFACES if s != "silicone_bf"},
        training_shears={s: training_shears(s, exact=True) for s in M.SURFACES if s != "silicone_bf"},
        draws="calibration.json ensemble.draws (400 posterior draws, tau_x uniform in the selected interval "
              "{:g}-{:g} Pa)".format(*switch_interval()))


def _targets(lo, hi, step=0.5, start=1.5):
    return [float(x) for x in _grid(start, hi, step) if x >= lo - 1e-9]


def stage_map(log=print, threads=3):
    th = load_draws()
    res = dict(problem=problem_statement(), rows=[])
    plan = [("silicone_flat", _targets(*calibrated_range("silicone_flat")))]
    plan += [(s, _targets(*calibrated_range(s))) for s in ("coc_flat", "coc_par", "coc_perp")]
    for surf, targets in plan:
        for T_c in T_C_MAP:
            for tau in targets:
                r, _, _ = design(tau, T_c, T_U, surf, th, threads=threads)
                res["rows"].append(r)
                c = r["chosen"]
                log(f"map {surf:13s} T_c {T_c:4.0f} tau {tau:4.1f}: {c['label']:45s} J {c['J']:.4f} step "
                    f"{r['step']['J']:.4f} ramp {r['best_ramp']['J']:.4f} 2lev {r['best_two_level']['J']:.4f} "
                    f"flags J*/tau_x {r['subsets']['J_star']['differs']}/{r['subsets']['tau_x']['differs']} ({r['seconds']} s)")
        write("design_map.json", res, indent=None)
    return res


def _row_key(r):
    return (r["surface"], r["T_c"], r["target"])


def stage_robustness(log=print, threads=3):
    """Grid refinement (ds 0.25 h, dL 0.05 Pa) and the use window T_u = 0 and 48 - T_c for flat silicone."""
    th = load_draws()
    res = json.load(open(OUT / "design_map.json"))
    base = {_row_key(r): r for r in res["rows"]}
    lo, hi = calibrated_range("silicone_flat")
    targets = _targets(lo, hi)
    out = dict(grid_refinement=[], use_window=[])
    for T_c in T_C_MAP:
        for tau in targets:
            b = base[("silicone_flat", T_c, tau)]
            r, _, _ = design(tau, T_c, T_U, "silicone_flat", th, ds=DS / 2, dL=DL / 2, threads=threads, subsets=False)
            row = dict(target=tau, T_c=T_c, base=dict(label=b["chosen"]["label"], J=b["chosen"]["J"]),
                       fine=dict(label=r["chosen"]["label"], params=r["chosen"]["params"], kind=r["chosen"]["kind"],
                                 J=r["chosen"]["J"]),
                       best_overall_base=b["best_overall"]["J"], best_overall_fine=r["best_overall"]["J"],
                       kind_same=b["chosen"]["kind"] == r["chosen"]["kind"],
                       dJ_chosen=r["chosen"]["J"] - b["chosen"]["J"],
                       dJ_best=r["best_overall"]["J"] - b["best_overall"]["J"],
                       SE_base_two_level=b["best_two_level"]["one_se"]["SE"], n_paths_fine=r["n_paths"])
            out["grid_refinement"].append(row)
            log(f"grid T_c {T_c:4.0f} tau {tau:4.1f}: base {b['chosen']['label']} {b['chosen']['J']:.4f} -> fine "
                f"{r['chosen']['label']} {r['chosen']['J']:.4f} (best {b['best_overall']['J']:.4f} -> {r['best_overall']['J']:.4f})")
            for T_u in (0.0, longest_course() - T_c):
                r2, _, _ = design(tau, T_c, T_u, "silicone_flat", th, threads=threads, subsets=False)
                out["use_window"].append(dict(target=tau, T_c=T_c, T_u=T_u, chosen=r2["chosen"]["label"],
                                              kind=r2["chosen"]["kind"], params=r2["chosen"]["params"], J=r2["chosen"]["J"],
                                              step_J=r2["step"]["J"], best_ramp=r2["best_ramp"]["label"],
                                              best_ramp_J=r2["best_ramp"]["J"], best_two_level=r2["best_two_level"]["label"],
                                              best_two_level_J=r2["best_two_level"]["J"],
                                              base_T_u_24=b["chosen"]["label"]))
                log(f"   T_u {T_u:4.0f}: {r2['chosen']['label']} J {r2['chosen']['J']:.4f}")
            res["robustness"] = out
            write("design_map.json", res, indent=None)
    return out


EXP_QUANTITIES = ("angle", "ar", "ci", "retention")


def _quant(x, axis=0):
    return {f"p{p}": np.percentile(x, p, axis=axis) for p in (5, 50, 95)}


def _arm_values(o, rec_t, k):
    """Per-draw values of each measurable quantity and F at the record index k of the trajectory arrays."""
    return {q: o[q][:, :, k] for q in EXP_QUANTITIES + ("F",)}


def experiment(thetas=None, tau=8.0, T_c=T_C_EXPERIMENT, T_u=T_U, surface="silicone_flat", threads=3, every=3,
               ns=(3, 4)):
    """The single experiment: the chosen design against the step, the best ramp and the two literature protocols.
    ns: repeats per arm (input), the n' = 3-4 independent experiments behind the published bands of
    Stefopoulos 2022 (measurement_sd). Returns a dict (experiment.json without the robustness block) and the
    per-draw q of the arms."""
    th = load_draws() if thetas is None else thetas
    refs = references(tau)
    r, paths, oc = design(tau, T_c, T_u, surface, th, extra=refs, threads=threads)
    arms = {"chosen design": paths[_index_of(paths, r["chosen"])], "step": Path("step"),
            "best ramp": paths[_index_of(paths, r["best_ramp"])]}
    if r["best_two_level"]["label"] != r["chosen"]["label"]:
        arms["best two-level"] = paths[_index_of(paths, r["best_two_level"])]
    arms.update(refs)
    names = list(arms)
    sh = shear_paths(list(arms.values()), tau, T_c, T_u)
    t, o = trajectories(sh, th, tau, surface, every, threads=threads)
    kc, ke = int(np.argmin(np.abs(t - T_c))), len(t) - 1
    sds = measurement_sd()
    traj = {nm: {q: {k: v.tolist() for k, v in _quant(o[q][j], axis=0).items()} for q in EXP_QUANTITIES + ("F",)}
            for j, nm in enumerate(names)}
    vals = {}
    for j, nm in enumerate(names):
        vals[nm] = dict(label=arms[nm].label(tau, T_c), kind=arms[nm].kind, params=arms[nm].params(),
                        shear_per_5min_step_on_0_Tc=_window_shear(sh[j], T_c))
        for lab, k in (("T_c", kc), ("T_c+T_u", ke)):
            vals[nm][lab] = {q: dict(mean=float(o[q][j, :, k].mean()), **{a: float(b) for a, b in _quant(o[q][j, :, k]).items()})
                             for q in EXP_QUANTITIES + ("F",)}
    # q of every arm (from the design run: family members and extras)
    qa = {}
    for nm, p in arms.items():
        i = _path_index(paths, p)
        qa[nm] = oc["q"][i]
        vals[nm]["J"] = float(qa[nm].mean())
        vals[nm]["q_p5_p50_p95"] = _q3(qa[nm])
    diffs = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            for lab, k in (("T_c", kc), ("T_c+T_u", ke)):
                for q in EXP_QUANTITIES:
                    d = o[q][a, :, k] - o[q][b, :, k]
                    med = float(np.median(d))
                    row = dict(arm_a=names[a], arm_b=names[b], time=lab, t_h=float(t[k]), quantity=q,
                               mean=float(d.mean()), **{x: float(y) for x, y in _quant(d).items()},
                               P_a_gt_b=float(np.mean(d > 0)))
                    for n in ns:
                        dl = float(resolvable(sds[q]["sd"], n))
                        row[f"resolvable_n{n}"] = dl
                        row[f"resolved_n{n}"] = bool(abs(med) >= dl)
                        row[f"P_resolved_same_sign_n{n}"] = float(np.mean(np.sign(d) * np.sign(med) * np.abs(d) >= dl))
                        if "lower_bound_experiment_sd" in sds[q]:
                            dlb = float(resolvable(sds[q]["lower_bound_experiment_sd"], n))
                            row[f"resolvable_lower_bound_n{n}"] = dlb
                            row[f"resolved_at_lower_bound_n{n}"] = bool(abs(med) >= dlb)
                    diffs.append(row)
    # J over the two-level grid (L x s) for a figure
    fam_idx = [i for i, p in enumerate(paths[:r["n_paths"]]) if p.kind == "two-level"]
    Ls = sorted({paths[i].L for i in fam_idx})
    Ss = sorted({paths[i].s for i in fam_idx})
    grid = np.full((len(Ss), len(Ls)), np.nan)
    J = oc["q"].mean(axis=1)
    for i in fam_idx:
        grid[Ss.index(paths[i].s), Ls.index(paths[i].L)] = J[i]
    ramps = [(paths[i].d, float(J[i])) for i, p in enumerate(paths[:r["n_paths"]]) if p.kind == "ramp"]
    res = dict(problem=problem_statement(), inputs=dict(target=tau, T_c=T_c, T_u=T_u, surface=surface,
                                                         n_draws=int(th.shape[0]), repeats_per_arm=list(ns)),
               design=r, arms=vals, measurement_sd=sds,
               resolvable={q: {f"n{n}": float(resolvable(sds[q]["sd"], n)) for n in ns} for q in EXP_QUANTITIES},
               differences=diffs, trajectories=dict(t_h=t.tolist(), arms=traj),
               landscape=dict(two_level=dict(L=Ls, s=Ss, J=grid), ramp=dict(d=[x for x, _ in ramps], J=[y for _, y in ramps]),
                              step=float(J[0])))
    return res, qa, arms


def _index_of(paths, summary):
    p = Path(summary["kind"], **{k: v for k, v in summary["params"].items() if k != "kind"})
    return _path_index(paths, p)


def _path_index(paths, p):
    for i, x in enumerate(paths):
        if x == p:
            return i
    raise KeyError(p)


def _window_shear(sh, T_c):
    """Shear of each 5-min step on [0, T_c) (the target follows)."""
    return [float(x) for x in sh[:int(round(T_c / M.DT))]]


def experiment_robustness(base, thetas=None, tau=8.0, T_c=T_C_EXPERIMENT, T_u=T_U, surface="silicone_flat", threads=3,
                          log=print):
    th = load_draws() if thetas is None else thetas
    ch = base["design"]["chosen"]["label"]
    out = {}
    # sub-steps
    out["substeps"] = {}
    for m in (1, 4, 8):
        r, _, _ = design(tau, T_c, T_u, surface, th, m=m, threads=threads, subsets=False, extra=references(tau))
        out["substeps"][str(m)] = dict(chosen=r["chosen"]["label"], J=r["chosen"]["J"], step_J=r["step"]["J"],
                                       best_ramp=r["best_ramp"]["label"], best_ramp_J=r["best_ramp"]["J"],
                                       refs={k: v["J"] for k, v in r["extra"].items()})
        log(f"exp m {m}: {r['chosen']['label']} {r['chosen']['J']:.4f} step {r['step']['J']:.4f}")
    # halves of the draws (Monte Carlo check)
    out["draw_halves"] = {}
    for lab, sl in (("first 200", slice(0, 200)), ("last 200", slice(200, 400)), ("even", slice(0, 400, 2)),
                    ("odd", slice(1, 400, 2))):
        r, _, _ = design(tau, T_c, T_u, surface, th[sl], threads=threads, subsets=False)
        out["draw_halves"][lab] = dict(chosen=r["chosen"]["label"], J=r["chosen"]["J"], step_J=r["step"]["J"],
                                       gap_step=r["step"]["one_se"]["gap"], SE_step=r["step"]["one_se"]["SE"])
        log(f"exp draws {lab}: {r['chosen']['label']} {r['chosen']['J']:.4f}")
    # use window
    out["use_window"] = {}
    for tu in (0.0, 12.0, longest_course() - T_c):
        r, _, _ = design(tau, T_c, tu, surface, th, threads=threads, subsets=False, extra=references(tau))
        out["use_window"][f"{tu:g}"] = dict(chosen=r["chosen"]["label"], kind=r["chosen"]["kind"], J=r["chosen"]["J"],
                                            step_J=r["step"]["J"], best_ramp=r["best_ramp"]["label"],
                                            best_ramp_J=r["best_ramp"]["J"],
                                            refs={k: v["J"] for k, v in r["extra"].items()},
                                            one_se={k: r[n]["one_se"] for k, n in (("step", "step"), ("ramp", "best_ramp"),
                                                                                    ("two-level", "best_two_level"))})
        log(f"exp T_u {tu:g}: {r['chosen']['label']} {r['chosen']['J']:.4f}")
    # conditioning window
    out["conditioning_window"] = {}
    for tc in (12.0, 16.0):
        r, _, _ = design(tau, tc, T_u, surface, th, threads=threads, subsets=False)
        out["conditioning_window"][f"{tc:g}"] = dict(chosen=r["chosen"]["label"], J=r["chosen"]["J"], step_J=r["step"]["J"])
    # grid refinement
    r, _, _ = design(tau, T_c, T_u, surface, th, ds=DS / 2, dL=DL / 2, threads=threads, subsets=False)
    out["grid_refinement"] = dict(ds=DS / 2, dL=DL / 2, chosen=r["chosen"]["label"], J=r["chosen"]["J"],
                                  best_overall=r["best_overall"]["label"], best_overall_J=r["best_overall"]["J"],
                                  base_chosen=ch, base_J=base["design"]["chosen"]["J"])
    log(f"exp grid: {r['chosen']['label']} {r['chosen']['J']:.4f}")
    # point fit, and the point fit of the tau_x interval 1.4-4 Pa (posterior weight 0.097; not in the ensemble)
    th0, cal = load_point()
    fam = family(tau, T_c, surface)
    refs = references(tau)
    allp = fam + list(refs.values())
    kinds = np.array([p.kind for p in fam])
    sh = shear_paths(allp, tau, T_c, T_u)
    pts = {"point fit (tau_x 5.5)": th0}
    for tx in (5.05, 5.95):
        v = th0.copy()
        v[M.IDX["tau_x"]] = tx
        pts[f"point fit with tau_x {tx:g}"] = v
    for tx, v in interval_fit_sets("1.4-4", cal).items():
        pts[f"1.4-4 Pa interval fit (chi2 {cal['point']['multistart']['1.4-4']['best_chi2']:.2f}), tau_x {tx:g}"] = v
    out["single_sets"] = {}
    for lab, v in pts.items():
        oc = outcomes(sh, v[None], tau, T_c, surface, threads=threads)
        q = oc["q"][:, 0]
        best = int(np.argmax(q[:len(fam)]))
        per = {k: (lambda idx: dict(label=fam[idx].label(tau, T_c), q=float(q[idx])))(
            int(np.nonzero(kinds == k)[0][np.argmax(q[:len(fam)][kinds == k])])) for k in KINDS}
        i_ch = _path_index(fam, Path(base["design"]["chosen"]["kind"],
                                     **{a: b for a, b in base["design"]["chosen"]["params"].items() if a != "kind"}))
        out["single_sets"][lab] = dict(best=fam[best].label(tau, T_c), best_q=float(q[best]), per_kind=per,
                                       q_of_chosen_design=float(q[i_ch]),
                                       refs={k: float(q[len(fam) + j]) for j, k in enumerate(refs)})
        log(f"exp {lab}: best {fam[best].label(tau, T_c)} {q[best]:.4f}; chosen design {q[i_ch]:.4f}")
    return out


def stage_experiment(log=print, threads=3):
    th = load_draws()
    res, qa, arms = experiment(th, threads=threads)
    log(f"experiment: chosen {res['design']['chosen']['label']} J {res['design']['chosen']['J']:.4f}")
    for nm, v in res["arms"].items():
        log(f"  {nm:70s} J {v['J']:.4f} q {np.round(v['q_p5_p50_p95'], 3)}")
    res["robustness"] = experiment_robustness(res, th, threads=threads, log=log)
    write("experiment.json", res)
    return res


# ------------------------------------------------------------------------------------------------
# The switch-placing experiment (results/conditioning/switch_experiment.json)
# ------------------------------------------------------------------------------------------------
# Repeats per arm: the n' = 3-4 independent experiments behind the Stefopoulos 2022 bands, as in experiment().
SWITCH_REPEATS = (3, 4)
SWITCH_QUANTITIES = ("angle", "ar", "ci", "retention")
ACROSS_ANGLE = 45.0        # deg, definition: along means below 45 deg, across above (model.PARAMS theta_A, theta_C)


def robotti_flow_h():
    """Flow duration of the Robotti 2014 protocols (16 h of steady flow, thesis Sect. 3.3.4), from observations.py."""
    v = {p.duration for p in O.P.values() if p.source.startswith(O.ROB14) and any(a > 0 for _, a, _ in p.segments)}
    if len(v) != 1:
        raise ValueError(f"Robotti 2014 protocols have several flow durations: {sorted(v)}")
    return float(v.pop())


def switch_levels(surface="silicone_flat", interval=None):
    """Constant levels of the switch-placing experiment: the lowest calibrated shear on the surface's material and the
    grid of a quarter of the switch interval's width anchored at its lower end (0.25 Pa from 1.5 to 8 Pa for 5-6 Pa),
    so that the interval's two ends, its quartiles and its midpoint are levels; up to the highest calibrated shear."""
    lo, hi = calibrated_range(surface)
    a, b = interval or switch_interval()
    step = (b - a) / 4.0
    k = np.arange(np.ceil((lo - a) / step - 1e-9), np.floor((hi - a) / step + 1e-9) + 1)
    return np.unique(np.round(np.r_[lo, a + step * k], 10))


def switch_outcomes(levels, durations, thetas, surface="silicone_flat", m=M.M_SUB, threads=3):
    """Constant shear L from static culture (flow starts at t = 0), for every level and parameter set: the state at each
    duration T. Returns dict T -> dict quantity -> (n_levels, n_sets), quantities angle, ar, ci, retention, A, C."""
    durations = sorted(float(T) for T in durations)
    n = int(round(max(durations) / M.DT))
    sh = np.repeat(np.asarray(levels, float)[:, None], n, axis=1)
    rec = np.array([int(round(T / M.DT)) for T in durations], np.int64)
    o = M.batch(sh, np.atleast_2d(thetas), surface, None, rec, ("A", "C", "angle", "ar", "ci", "R"), m, np.float64,
                threads)
    return {T: dict(angle=o["angle"][:, :, j], ar=o["ar"][:, :, j], ci=o["ci"][:, :, j], retention=o["R"][:, :, j],
                    A=o["A"][:, :, j], C=o["C"][:, :, j]) for j, T in enumerate(durations)}


def n_needed(sd, d):
    """Smallest number of repeats per arm with resolvable(sd, n) <= |d|: ceil(8 sd^2 / d^2), the inverse of
    resolvable (difference between two arms at 2 SE). None if d = 0 (no number of repeats resolves it)."""
    d = abs(float(d))
    if d == 0.0:
        return None
    n = max(1, int(np.ceil(8.0 * sd ** 2 / d ** 2)))
    while n > 1 and resolvable(sd, n - 1) <= d:          # guard against rounding of the ceiling
        n -= 1
    while resolvable(sd, n) > d:
        n += 1
    return n


def _stats(x):
    p = np.percentile(x, [5, 25, 50, 75, 95])
    return dict(p5=p[0], p25=p[1], p50=p[2], p75=p[3], p95=p[4], mean=float(np.mean(x)), sd=float(np.std(x)))


def tau_x_after(tx, across, L, interval):
    """What observing the branch at level L tells about tau_x. tx (n_draws,) switch shears of the draws; across
    (n_draws,) bool. Returns the SD of tau_x before, the expected SD after (each branch's SD weighted by its
    probability), the reduction 1 - after / before, and the expected width of the interval left."""
    lo, hi = interval
    sd0 = float(np.std(tx))
    p_ac = float(np.mean(across))
    exp_sd = 0.0
    for p, msk in ((1.0 - p_ac, ~across), (p_ac, across)):
        if p > 0:
            exp_sd += p * float(np.std(tx[msk]))
    c = min(max(L, lo), hi)
    width = (1.0 - p_ac) * (hi - c) + p_ac * (c - lo)
    return dict(tau_x_sd_before=sd0, tau_x_sd_after_expected=exp_sd,
                sd_reduction=(1.0 - exp_sd / sd0) if sd0 > 0 else 0.0,
                interval_width_before=hi - lo, interval_width_after_expected=width)


def _switch_row(L, o, i, tx, interval, sd_angle, ns):
    """Summary of one level L at one duration: o = switch_outcomes(...)[T]; i = index of L."""
    across = tx < L
    ang = o["angle"][i]
    row = dict(L=float(L), fraction_across=float(np.mean(across)), n_across=int(across.sum()),
               **{q: _stats(o[q][i]) for q in SWITCH_QUANTITIES})
    br = {}
    for nm, msk in (("along", ~across), ("across", across)):
        if msk.any():
            a = ang[msk]
            br[nm] = dict(probability=float(np.mean(msk)), n=int(msk.sum()), angle_median=float(np.median(a)),
                          angle_p5=float(np.percentile(a, 5)), angle_p95=float(np.percentile(a, 95)),
                          angle_min=float(a.min()), angle_max=float(a.max()),
                          matched_fraction_median=float(np.median((o["C"] if nm == "across" else o["A"])[i][msk])),
                          matched_fraction_min=float(np.min((o["C"] if nm == "across" else o["A"])[i][msk])),
                          tau_x_sd=float(np.std(tx[msk])))
        else:
            br[nm] = None
    row["branches"] = br
    # the branch is observable: the angle lies on the branch's side of 45 deg for every draw
    row["n_draws_angle_on_wrong_side_of_45"] = int(np.sum((ang > ACROSS_ANGLE) != across))
    row["smallest_margin_to_45_deg"] = float(np.min(np.abs(ang - ACROSS_ANGLE)))
    if br["along"] and br["across"]:
        d = br["across"]["angle_median"] - br["along"]["angle_median"]
        row["branch_difference_deg"] = d
        row["branch_gap_deg"] = br["across"]["angle_min"] - br["along"]["angle_max"]
        for n in ns:
            row[f"resolvable_n{n}"] = float(resolvable(sd_angle, n))
            row[f"resolved_n{n}"] = bool(abs(d) >= resolvable(sd_angle, n))
        row["n_needed"] = n_needed(sd_angle, d)
    else:
        row["branch_difference_deg"] = None
    row.update(tau_x_after(tx, across, L, interval))
    return row


def _mixture_sample(tx, cal, n_per_interval=None):
    """Weighted sample of tau_x over all four intervals: the draws inside the selected interval, and n points at the
    midpoints of n equal bins (uniform inside the interval) for each other interval, each interval carrying its
    posterior weight (calibration.json ensemble.interval_weights: uniform prior, likelihood flat inside an interval)."""
    w = cal["ensemble"]["interval_weights"]["weights"]
    sel = cal["point"]["interval"]
    n = n_per_interval or len(tx)
    xs, ws = [], []
    for iv in M.TAU_X_INTERVALS:
        lab = interval_label(iv)
        x = np.asarray(tx, float) if lab == sel else iv[0] + (iv[1] - iv[0]) * (np.arange(n) + 0.5) / n
        xs.append(x)
        ws.append(np.full(len(x), w[lab] / len(x)))
    return np.concatenate(xs), np.concatenate(ws)


def _wsd(x, w):
    w = w / w.sum()
    m = w @ x
    return float(np.sqrt(w @ (x - m) ** 2))


def mixture_after(xs, ws, L, low_interval):
    """The same as tau_x_after over the weighted sample of all intervals, with the probability of the interval
    low_interval (lo, hi) before and in each branch."""
    ac = xs < L
    p_ac = float(ws[ac].sum() / ws.sum())
    exp_sd = 0.0
    br = {}
    inlow = (xs > low_interval[0]) & (xs < low_interval[1])
    for nm, msk, p in (("along", ~ac, 1.0 - p_ac), ("across", ac, p_ac)):
        if p > 0:
            s = _wsd(xs[msk], ws[msk])
            exp_sd += p * s
            br[nm] = dict(probability=p, tau_x_sd=s,
                          P_low_interval=float(ws[msk & inlow].sum() / ws[msk].sum()))
        else:
            br[nm] = None
    sd0 = _wsd(xs, ws)
    return dict(fraction_across=p_ac, tau_x_sd_before=sd0, tau_x_sd_after_expected=exp_sd,
                sd_reduction=1.0 - exp_sd / sd0, P_low_interval_before=float(ws[inlow].sum() / ws.sum()), branches=br)


def switch_problem(levels, durations, interval, sds, ns):
    lo, hi = calibrated_range("silicone_flat")
    return dict(
        question="Where is the switch shear tau_x? The training data place it only in the interval {:g}-{:g} Pa "
                 "(calibration.json point.interval); no training shear lies inside it.".format(*interval),
        protocol="flat silicone, static culture until t = 0, then a constant shear L from t = 0 to T; the outcome is "
                 "read at T. One arm per level.",
        levels=dict(values=[float(x) for x in levels],
                    reason=f"{lo:g} Pa, the lowest calibrated shear on silicone, and the grid of a quarter of the "
                           f"switch interval's width ({(interval[1] - interval[0]) / 4:g} Pa) anchored at its lower end "
                           f"up to {hi:g} Pa, the highest calibrated shear on silicone: the interval's ends, quartiles and "
                           "midpoint are levels (switch_levels). Finer check inside the interval: 'refinement'."),
        durations_h=dict(main=float(durations[0]), check=float(durations[1]),
                         reason=dict(main="length of the Stefopoulos 2022 protocols (Figs. 1 and 4), the conditioning "
                                          "window T_c of experiment.json",
                                     check="flow duration of the Robotti 2014 protocols (16 h of steady flow, thesis "
                                           "Sect. 3.3.4; observations.py)")),
        draws="calibration.json ensemble.draws: 400 posterior draws, tau_x uniform inside {:g}-{:g} Pa. The 1.4-4 Pa "
              "interval (ensemble.interval_weights) is not in the draws: 'interval_separation' and "
              "'mixture_check'.".format(*interval),
        fraction_across="fraction of the draws with tau_x < L (n_across: their number): the step switch orders "
                        "native cells across the flow above tau_x (model.preference), along below",
        quantities="angle (mean acute angle to the flow, deg), ar (aspect ratio), ci (connectivity, 1 - D), retention "
                   "(R) of each draw at T; p5, p25, p50, p75, p95 percentiles, mean and SD (ddof 0) over the draws",
        branches="along: draws with tau_x >= L; across: draws with tau_x < L. angle_median, angle_p5/p95, min, max: "
                 "angle at T within the branch; matched_fraction_median, _min: A (along) or C (across) at T; tau_x_sd: SD of "
                 "tau_x within the branch. probability: fraction of the draws in the branch",
        branch_difference_deg="median angle of the across branch minus that of the along branch at T",
        branch_gap_deg="smallest angle of the across branch minus the largest of the along branch (no overlap if > 0)",
        observability="n_draws_angle_on_wrong_side_of_45: draws whose angle at T lies on the other branch's side of "
                      "45 deg (the definition of along and across); smallest_margin_to_45_deg: smallest |angle - 45|",
        resolution=dict(rule="resolvable(SD, n) = 2 sqrt(2) SD / sqrt(n): the difference between two arms resolved at "
                             "2 SE with n repeats per arm (design.resolvable); resolved_n = |branch difference| >= "
                             "resolvable(SD, n); n_needed = the smallest such n (ceil(8 SD^2 / d^2))",
                        angle_sd=sds["angle"], repeats=list(ns),
                        repeats_reason="the n' = 3-4 independent experiments behind the Stefopoulos 2022 bands, as in "
                                       "experiment.json inputs.repeats_per_arm"),
        tau_x_after=dict(tau_x_sd_before="SD of tau_x over the draws (ddof 0)",
                         tau_x_sd_after_expected="sum over the two branches of P(branch) times the SD of tau_x within "
                                                 "the branch: the expected posterior SD once the branch is observed",
                         sd_reduction="1 - tau_x_sd_after_expected / tau_x_sd_before",
                         interval_width_after_expected="P(along) (hi - c) + P(across) (c - lo), c = L clipped to the "
                                                       "interval (lo, hi): the expected width of the interval left"),
        best="the level that minimises tau_x_sd_after_expected at the main duration (the lowest such level if tied), "
             "with its row's values; inside_switch_interval: the level lies strictly inside the interval; "
             "best_L_at_check_duration: the same minimiser at the check duration",
        refinement="the same quantities inside the switch interval on the design's fine level grid (dL / 2 = "
                   f"{DL / 2:g} Pa, as design_map.json robustness), at the main duration; best_L and "
                   "best_sd_reduction on the fine grid, grid_best_L and grid_best_sd_reduction on the level grid, "
                   "reduction_lost_on_the_grid their difference",
        interval_separation="the point fit restricted to the 1.4-4 Pa interval (calibration.json "
                            "point.multistart['1.4-4'].theta) with tau_x at the ends moved inside by dL / 2 and at the "
                            "midpoint (interval_points; the same sets as experiment.json robustness.single_sets): angle "
                            "at the main duration for every level (angle_of_each_set; across_under_each_set: tau_x < L "
                            "for the set). draws_angle_p5_p50_p95 and draws_fraction_across: the 400 draws at the same "
                            "level. smallest_separation_deg = smallest |angle of a 1.4-4 set - angle of a draw| over the "
                            "three sets and the 400 draws; separation_from_draws_median_deg = smallest |angle of a set - "
                            "median angle of the draws|; separated_n = smallest_separation_deg >= resolvable(SD, n); "
                            "n_needed for smallest_separation_deg. separating_levels: the levels separated at the first "
                            "repeat count; separating_range: their lowest and highest; middle_of_the_range: its "
                            "midpoint, equally far from both intervals. weight, delta_chi2, chi2: the interval's "
                            "posterior weight, chi2 above the selected interval and best chi2 (calibration.json)",
        mixture_check="the same as tau_x_after over all four intervals: the draws inside the selected interval and a "
                      "uniform grid inside each other interval (the midpoints of 400 equal bins), each interval "
                      "carrying its posterior weight (calibration.json ensemble.interval_weights). "
                      "P_low_interval_before and branches[*].P_low_interval: probability of the 1.4-4 Pa interval "
                      "before and within each branch. best_L: the level that minimises the expected SD; "
                      "at_ensemble_best_L: the row at the level of 'best'. Assumes that a monolayer under a draw of the other "
                      "intervals orders as the step switch demands by T, as the 1.4-4 Pa sets do "
                      "('interval_separation')",
        repeats_8pa="experiment.json differences, chosen design against the step: n_needed = ceil(8 SD^2 / d^2) with "
                    "d (median_difference) the median difference over the draws and SD the per-repeat SD of "
                    "design.measurement_sd() (sd_level as stated there); n_needed_at_lower_bound with its lower bound "
                    "(sd_lower_bound, lower_bound_experiment_sd) where given. None: d = 0, no number of repeats "
                    "resolves it",
        status="simulations of the model; no experiment has been run")


def switch_experiment(thetas=None, threads=3, log=print):
    """The switch-placing experiment: constant shear L from static culture for T h on flat silicone, at every level of
    switch_levels() and the durations T_C_EXPERIMENT (main) and robotti_flow_h() (check). Returns the result dict of
    switch_experiment.json (definitions in its 'problem' block) and the per-draw outcomes at the main duration."""
    th = load_draws() if thetas is None else np.atleast_2d(thetas)
    _, cal = load_point()
    interval = switch_interval()
    levels = switch_levels(interval=interval)
    durations = (T_C_EXPERIMENT, robotti_flow_h())
    sds = measurement_sd()
    sd_a = sds["angle"]["sd"]
    ns = SWITCH_REPEATS
    tx = th[:, M.IDX["tau_x"]]
    oc = switch_outcomes(levels, durations, th, threads=threads)
    res = dict(problem=switch_problem(levels, durations, interval, sds, ns),
               inputs=dict(surface="silicone_flat", switch_interval=list(interval), n_draws=int(th.shape[0]),
                           durations_h=list(durations), repeats_per_arm=list(ns)),
               by_T={})
    for T in durations:
        res["by_T"][f"{T:g}"] = dict(T_h=T, rows=[_switch_row(L, oc[T], i, tx, interval, sd_a, ns)
                                                  for i, L in enumerate(levels)])
    rows = res["by_T"][f"{T_C_EXPERIMENT:g}"]["rows"]
    e = np.array([r["tau_x_sd_after_expected"] for r in rows])
    ib = int(np.argmin(e))
    b = rows[ib]
    res["best"] = dict(T_h=T_C_EXPERIMENT, L=b["L"], fraction_across=b["fraction_across"],
                       tau_x_sd_before=b["tau_x_sd_before"], tau_x_sd_after_expected=b["tau_x_sd_after_expected"],
                       sd_reduction=b["sd_reduction"], interval_width_after_expected=b["interval_width_after_expected"],
                       branches={k: (None if v is None else dict(probability=v["probability"],
                                                                 angle_median=v["angle_median"]))
                                 for k, v in b["branches"].items()},
                       branch_difference_deg=b["branch_difference_deg"], n_needed=b.get("n_needed"),
                       **{f"resolved_n{n}": b.get(f"resolved_n{n}") for n in ns},
                       inside_switch_interval=bool(interval[0] < b["L"] < interval[1]),
                       best_L_at_check_duration=res["by_T"][f"{durations[1]:g}"]["rows"][int(np.argmin(
                           [r["tau_x_sd_after_expected"] for r in res["by_T"][f"{durations[1]:g}"]["rows"]]))]["L"])
    log(f"switch: best L {b['L']:g} Pa at {T_C_EXPERIMENT:g} h, fraction across {b['fraction_across']:.3f}, tau_x SD "
        f"{b['tau_x_sd_before']:.4f} -> {b['tau_x_sd_after_expected']:.4f} (reduction {b['sd_reduction']:.3f}), branch "
        f"difference {b['branch_difference_deg']:.2f} deg")
    # refinement inside the interval on the fine level grid
    fine = _grid(interval[0], interval[1], DL / 2)
    of = switch_outcomes(fine, (T_C_EXPERIMENT,), th, threads=threads)[T_C_EXPERIMENT]
    frow = [_switch_row(L, of, i, tx, interval, sd_a, ns) for i, L in enumerate(fine)]
    ef = np.array([r["tau_x_sd_after_expected"] for r in frow])
    jb = int(np.argmin(ef))
    res["refinement"] = dict(dL=DL / 2, rows=[dict(L=r["L"], fraction_across=r["fraction_across"],
                                                   tau_x_sd_after_expected=r["tau_x_sd_after_expected"],
                                                   sd_reduction=r["sd_reduction"],
                                                   n_draws_angle_on_wrong_side_of_45=r["n_draws_angle_on_wrong_side_of_45"])
                                              for r in frow],
                             best_L=frow[jb]["L"], best_sd_reduction=frow[jb]["sd_reduction"],
                             grid_best_L=b["L"], grid_best_sd_reduction=b["sd_reduction"],
                             reduction_lost_on_the_grid=frow[jb]["sd_reduction"] - b["sd_reduction"])
    log(f"switch refinement: best L {frow[jb]['L']:g} Pa, reduction {frow[jb]['sd_reduction']:.4f}")
    # the 1.4-4 Pa interval: single sets against the draws
    sets = interval_fit_sets("1.4-4", cal)
    oa = switch_outcomes(levels, (T_C_EXPERIMENT,), np.array(list(sets.values())), threads=threads)[T_C_EXPERIMENT]
    od = oc[T_C_EXPERIMENT]
    seprows = []
    for i, L in enumerate(levels):
        sa = oa["angle"][i]
        da = od["angle"][i]
        smallest = float(np.min(np.abs(sa[:, None] - da[None, :])))
        r = dict(L=float(L), angle_of_each_set={f"{tx:g}": float(a) for tx, a in zip(sets, sa)},
                 across_under_each_set={f"{tx:g}": bool(tx < L) for tx in sets},
                 draws_angle_p5_p50_p95=[float(v) for v in np.percentile(da, [5, 50, 95])],
                 draws_fraction_across=float(np.mean(tx < L)),
                 smallest_separation_deg=smallest,
                 separation_from_draws_median_deg=float(np.min(np.abs(sa - np.median(da)))))
        for n in ns:
            r[f"separated_n{n}"] = bool(smallest >= resolvable(sd_a, n))
        r["n_needed"] = n_needed(sd_a, smallest) if smallest > 0 else None
        seprows.append(r)
    sep_L = [r["L"] for r in seprows if r[f"separated_n{ns[0]}"]]
    lo_iv = M.TAU_X_INTERVALS[0]
    res["interval_separation"] = dict(
        interval=interval_label(lo_iv), weight=cal["ensemble"]["interval_weights"]["weights"][interval_label(lo_iv)],
        delta_chi2=cal["point"]["intervals"][interval_label(lo_iv)]["dchi2"],
        chi2=cal["point"]["multistart"][interval_label(lo_iv)]["best_chi2"],
        tau_x_of_the_sets=[float(x) for x in sets], T_h=T_C_EXPERIMENT, rows=seprows,
        separating_levels=sep_L,
        separating_range=[min(sep_L), max(sep_L)] if sep_L else None,
        middle_of_the_range=(float(np.round((min(sep_L) + max(sep_L)) / 2, 10)) if sep_L else None),
        smallest_separation_in_the_range_deg=(float(min(r["smallest_separation_deg"] for r in seprows
                                                        if r["L"] in sep_L)) if sep_L else None))
    if sep_L:
        log(f"switch: the 1.4-4 Pa sets are separated from the draws at {', '.join(f'{x:g}' for x in sep_L)} Pa "
            f"(smallest separation {res['interval_separation']['smallest_separation_in_the_range_deg']:.1f} deg)")
    # all four intervals with their posterior weights
    xs, ws = _mixture_sample(tx, cal)
    mrows = [dict(L=float(L), **mixture_after(xs, ws, L, lo_iv)) for L in levels]
    em = np.array([r["tau_x_sd_after_expected"] for r in mrows])
    km = int(np.argmin(em))
    res["mixture_check"] = dict(weights=cal["ensemble"]["interval_weights"]["weights"], rows=mrows,
                                best_L=mrows[km]["L"], best_sd_reduction=mrows[km]["sd_reduction"],
                                at_ensemble_best_L=mrows[ib])
    log(f"switch mixture check: best L {mrows[km]['L']:g} Pa, SD {mrows[km]['tau_x_sd_before']:.3f} -> "
        f"{mrows[km]['tau_x_sd_after_expected']:.3f}; at {b['L']:g} Pa {mrows[ib]['tau_x_sd_after_expected']:.3f}")
    res["repeats_8pa"] = repeats_8pa(sds)
    return res, oc[T_C_EXPERIMENT], tx


def repeats_8pa(sds=None, exp=None):
    """Repeats per arm needed for each contrast of the 8-Pa experiment, chosen design against the step
    (experiment.json differences), at the per-repeat SD and, where given, at its lower bound."""
    sds = sds or measurement_sd()
    exp = exp or json.load(open(OUT / "experiment.json"))
    out = []
    for r in exp["differences"]:
        if not (r["arm_a"] == "chosen design" and r["arm_b"] == "step"):
            continue
        q = r["quantity"]
        s = sds[q]
        row = dict(quantity=q, time=r["time"], t_h=r["t_h"], median_difference=r["p50"], sd=s["sd"], sd_level=s["level"],
                   n_needed=n_needed(s["sd"], r["p50"]))
        if "lower_bound_experiment_sd" in s:
            row.update(sd_lower_bound=s["lower_bound_experiment_sd"], sd_lower_bound_level="experiment (lower bound: "
                       "the printed SEM of one experiment)",
                       n_needed_at_lower_bound=n_needed(s["lower_bound_experiment_sd"], r["p50"]))
        out.append(row)
    return out


def stage_switch(log=print, threads=3):
    res, _, _ = switch_experiment(threads=threads, log=log)
    for r in res["repeats_8pa"]:
        log(f"8-Pa repeats: {r['quantity']:9s} {r['time']:8s} d {r['median_difference']:+.4f} n {r['n_needed']} "
            f"(lower bound {r.get('n_needed_at_lower_bound')})")
    write("switch_experiment.json", res)
    return res


KEY_TEXT = dict(
    K1="20 h on flat silicone: a slow ramp to 8 Pa over 8 h (path A) leaves part of the monolayer along the flow, "
       "while path B (4 Pa for 5.5 h, to 8 Pa at 6 h) leaves it across; coded: 0.15 < A_A < 0.6, angle_B - angle_A > 10 "
       "deg, A_B < 0.05",
    K2="1.4 Pa for 12 h, then 24 h at 8 or 11 Pa: neither orders across, junctions damaged, more at 11 Pa; coded: "
       "C < 0.3 at both, CI(8) < 0.8, CI(11) < CI(8)",
    K3="1 Pa for 36 h: direct start and an 8-h ramp end the same; coded: |difference| < 0.02 in matched fraction, "
       "CI and retention",
    K4="drop from 8 to 1.4 Pa at 8 h: abrupt drops disorder and damage, gradual drops and PP1 do not; coded: abrupt "
       "C(+6 h) < 0.5 C(drop) and peak damage > 0.2, gradual C(+6 h) > 0.8 C(drop) and peak damage < 0.1, PP1 C(+6 h) > "
       "0.8 C(drop)")


def _keys_one(K, j):
    """Values and parts of one set (column j) as plain numbers."""
    out = {}
    for k, d in K.items():
        def pick(x):
            if isinstance(x, dict):
                return {a: pick(b) for a, b in x.items()}
            v = float(np.asarray(x)[j])
            return None if not np.isfinite(v) else v
        out[k] = dict(values=pick(d["values"]), parts={a: bool(b[j]) for a, b in d["parts"].items()},
                      holds=bool(d["holds"][j]))
    return out


def stage_keys(log=print, threads=3):
    th = load_draws()
    th0, cal = load_point()
    pts = {"point fit (tau_x 5.5)": th0}
    for tx in (5.05, 5.95):
        v = th0.copy()
        v[M.IDX["tau_x"]] = tx
        pts[f"point fit, tau_x {tx:g}"] = v
    P = np.array(list(pts.values()))
    Kp = keys(P, threads=threads)
    Kp32 = keys(P[:1], m=32, threads=threads)
    Kd = keys(th, threads=threads)
    res = dict(criteria=KEY_TEXT, source_of_criteria="coded criteria and paths of keys() in the audit's build-backward "
               "backward.py, reproduced in design.keys_paths and design.keys",
               flags=dict(K2="11 Pa lies above the calibrated range of silicone (8 Pa): extrapolated",
                          K3="1 Pa lies below the calibrated range (1.4 Pa): extrapolated (the model has no activation term, "
                             "so any shear below tau_x drives along-flow order)"),
               point={lab: _keys_one(Kp, j) for j, lab in enumerate(pts)},
               point_m32=_keys_one(Kp32, 0),
               draws=dict(n=int(th.shape[0]), fraction_parts={k: {a: float(np.mean(b)) for a, b in d["parts"].items()}
                                                               for k, d in Kd.items()},
                          fraction_holds={k: float(np.mean(d["holds"])) for k, d in Kd.items()}))
    # quantiles of the main values over the draws
    q = {}
    for k, d in Kd.items():
        def walk(x):
            if isinstance(x, dict):
                return {a: walk(b) for a, b in x.items()}
            x = np.asarray(x, float)
            f = x[np.isfinite(x)]
            return dict(p5_p50_p95=[float(v) for v in np.percentile(f, [5, 50, 95])] if f.size else None,
                        n_finite=int(f.size))
        q[k] = walk(d["values"])
    res["draws"]["quantiles"] = q
    # dependence of the parts on J* and tau_x (fraction holding in the lowest and highest quartile)
    dep = {}
    for nm in ("J_star", "t_J", "tau_x"):
        v = th[:, M.IDX[nm]]
        q1, q3 = np.percentile(v, [25, 75])
        dep[nm] = dict(quartiles=[float(q1), float(q3)],
                       **{f"{k}: {a}": [float(np.mean(b[v <= q1])), float(np.mean(b[v >= q3]))]
                          for k, d in Kd.items() for a, b in d["parts"].items()})
    res["draws"]["parts_by_quartile_low_high"] = dep
    write("keys.json", res)
    for lab, d in res["point"].items():
        log(f"keys {lab}: " + ", ".join(f"{k} {v['holds']}" for k, v in d.items()))
    log("draws: " + json.dumps(res["draws"]["fraction_parts"]))
    return res


STAGES = dict(map=stage_map, robustness=stage_robustness, experiment=stage_experiment, switch=stage_switch,
              keys=stage_keys)

if __name__ == "__main__":
    import sys
    for st in sys.argv[1:] or list(STAGES):
        t0 = time.time()
        print(f"== stage {st}", flush=True)
        STAGES[st](log=lambda *a: print(*a, flush=True))
        print(f"== stage {st} done in {time.time() - t0:.0f} s", flush=True)
