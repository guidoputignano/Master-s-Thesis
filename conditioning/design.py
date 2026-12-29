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

Main functions: calibrated_range, longest_course, Path, family, references, shear_paths, outcomes, one_se,
design, trajectories, keys. `python -m conditioning.design [map experiment keys robustness]` writes
results/conditioning/design_map.json, experiment.json and keys.json.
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
# Stages (results/conditioning/design_map.json, experiment.json, keys.json)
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
    alt = M.theta_vector(cal["point"]["multistart"]["1.4-4"]["theta"])
    for tx in (1.45, 2.7, 3.95):
        v = alt.copy()
        v[M.IDX["tau_x"]] = tx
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


STAGES = dict(map=stage_map, robustness=stage_robustness, experiment=stage_experiment, keys=stage_keys)

if __name__ == "__main__":
    import sys
    for st in sys.argv[1:] or list(STAGES):
        t0 = time.time()
        print(f"== stage {st}", flush=True)
        STAGES[st](log=lambda *a: print(*a, flush=True))
        print(f"== stage {st} done in {time.time() - t0:.0f} s", flush=True)
