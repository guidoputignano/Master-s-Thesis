"""Monolayer-state model for shear conditioning (the model selected in the wf3 audit).

State: fractions A (ordered along the flow), C (ordered across), X (disordered after a collapse) and
N = 1 - A - C - X (native, as grown in static culture); pi, the lagged across drive; tau_h, the
junction set point, which follows the shear; D, junction damage (connectivity = 1 - D); R, cells
retained relative to the start. J = |tau - tau_h| is the junction transient (not a state).

Equations
---------
s(tau) = +1 for 0 < tau < tau_x, -1 for tau > tau_x, 0 at tau = 0;  p+ = max(s, 0), p- = max(-s, 0)
d pi/dt    = (p- - pi) / t_p
d tau_h/dt = (tau - tau_h) / t_J,  J = |tau - tau_h|      (PP1 present: tau_h = tau, J = 0)
c          = k_f 1[J > J*] + k_s (eps + X)
dA/dt = k_a f_S p+ (1 + kappa A) N - p- c A + G+
dC/dt = k_a f_S min(p-, pi) (1 + kappa C) N - p+ c C + G-
dX/dt = c (p- A + p+ C) - G+ - G-
G+ (gratings along the flow), G- (across): while D > D_c, all of X moves at once to the groove direction
dD/dt = k_l (tau - L_S)+ (1 - M) (1 - D),   M = A if s >= 0, C if s < 0
dR/dt = -R [k_r c (p- A |cos 2 th_A^S| + p+ C |cos 2 th_C^S|) + k_t (tau - L_S)+]
L_S = L (flat COC and silicone), L + Delta_g (gratings);  f_S = f_coc (COC), 1 (silicone)
Observation (f_o = 1; on breath figures (45 - 31) / (45 - 21) = 0.583, Wu 2021 Fig. 4e, test only):
  th_A^S = 45 - f_o (45 - theta_A);  th_C^S = 90 - th_A^S (gratings), 45 + f_o (theta_C - 45) (flats)
  angle = A th_A^S + C th_C^S + 45 (N + X);  AR = AR_0 + gamma (A |cos 2 th_A^S| + C |cos 2 th_C^S|)
  CI = 1 - D;  retention = R
Initial state: flats N = 1; gratings along the flow A = 1, across C = 1; X = D = pi = tau_h = 0, R = 1.
Static culture is at 0 Pa, so flow onset is a shear change.

Numerics
--------
Records every DT = 5 min; M_SUB = 2 sub-steps per record. Within a sub-step each update is exact
with the other flows held fixed, in this order: tau_h (J from the start of the sub-step), pi, the
cooperative ordering of N (the logistic solution), the collapse (the fast part acts for the fraction
min(1, t_J ln(J/J*) / h) of the sub-step during which J stays above J*), contact guidance, damage,
retention. Record k is the state at time k DT, before the shear of step k acts (an observation reads
the state at its own time). Convergence in the sub-step count: calibration.json, key 'substeps'.

Parameters: PARAMS (symbol, unit, meaning, physical or search bounds with the reason for each,
prior scale, Latin-hypercube start range). tau_x is an interval parameter: the training data place
the step only between two consecutive protocol shears (TAU_X_INTERVALS).
"""
from dataclasses import dataclass

import numpy as np

from . import _kernel
from .observations import WU_FIG4E

DT = 1.0 / 12.0            # h, record grid (5 min)
M_SUB = 2                  # sub-steps per record (numerical setting; convergence in calibration.json 'substeps')
H_SUB = DT / M_SUB         # h, 2.5 min
R_MAX = 1.0 / H_SUB        # 24 /h: one e-fold per sub-step (upper search limit of the rates; for k_f see its entry)
T_LONGEST = 48.0           # h, longest training protocol (Stefopoulos 2022 Fig. S5)
J_TRAIN_MAX = 10.0         # Pa, largest shear change in the training protocols (flow onset at 10 Pa)
TAU_TRAIN_MAX = 10.0       # Pa, highest training shear (Robotti 2014 gratings)


@dataclass(frozen=True)
class Param:
    symbol: str
    unit: str
    meaning: str
    lo: float
    hi: float
    lo_reason: str
    hi_reason: str
    scale: str                 # 'log10' or 'value': fit coordinate and prior (uniform in this coordinate)
    scale_reason: str
    start: tuple               # Latin-hypercube start range (a, b), in the coordinate of `scale`'s kind
    start_kind: str            # 'log' (log-uniform) or 'lin'


_SEARCH = ("search limit (numerical setting): checked against the profile and the posterior (profiles.json; "
           "calibration.json ensemble.bound_checks lists every bound with posterior states within 10 % of its range)")
# The updates are exact within a sub-step at any rate, so 24 /h (one e-fold per 2.5-min sub-step) is a search limit,
# not a time resolution; it is checked like the others.
_RATE = ("search limit (numerical setting) at one e-fold per 2.5-min sub-step (24 /h): checked against the profile "
         "and the posterior (profiles.json; calibration.json ensemble.bound_checks)")
_RATE_LOG = "rate (scale parameter): uniform in log10; its posterior is narrow on that scale"
PARAMS = {
    "k_a": Param("k_a", "1/h", "ordering rate of native cells per unit drive, before recruitment",
                 1e-9, R_MAX, _SEARCH, _RATE, "log10", "rate on a ridge with kappa (onset time ln(kappa)/(k_a kappa)); log10",
                 (1e-5, 1.0), "log"),
    "kappa": Param("kappa", "1", "recruitment: speed-up of ordering per unit fraction already ordered",
                   1e-2, 1e6, "search limit: below 1e-2 recruitment changes the rate by under 1 % (A <= 1), "
                   "indistinguishable from kappa = 0 (the removal tested in the bill)",
                   "search limit: the data give only a lower bound; justified by the ridge check (calibration.json 'kappa_ridge')",
                   "log10", "fixed at the search limit in the ensemble (ridge check)", (1.0, 1e5), "log"),
    "t_p": Param("t_p", "h", "lag of the across drive", 0.0, T_LONGEST, "sign",
                 "longest training protocol: a longer lag never completes within any observation",
                 "value", "time with a natural zero; well identified", (0.05, 6.0), "lin"),
    "k_f": Param("k_f", "1/h", "fast collapse rate while J > J*", 1e-4, R_MAX, _SEARCH,
                 "search limit (numerical setting), not a time resolution: the collapse update is exact at any rate, and "
                 "for t_J below a sub-step the data fix only the exposure k_f t_J, a likelihood ridge (calibration.json "
                 "ensemble.bound_checks 'ridge_k_f_t_J'); the k_f profile is open towards the limit (profiles.json). "
                 "Checked by rerunning the ensemble with the limit widened 100-fold (calibration.json "
                 "ensemble.bound_checks.checks 'k_f hi' 'wide_bound_run')",
                 "log10", _RATE_LOG, (0.02, 20.0), "log"),
    "J_star": Param("J*", "Pa", "threshold of the junction transient for the fast collapse", 0.0, J_TRAIN_MAX, "sign",
                    "largest J in the training protocols (flow onset at 10 Pa): above it the fast route never fires, "
                    "the removal tested in the bill", "value", "threshold on a linear shear scale", (1.0, 8.0), "lin"),
    "t_J": Param("t_J", "h", "relaxation time of the junction set point tau_h", 0.0, T_LONGEST,
                 "sign (t_J = 0: the set point follows the shear at once). Reached by the posterior, and the data give "
                 "t_J no lower bound above 0: at small t_J the profile rises only where k_f is at its search limit "
                 "(profiles.json t_J 'status_low'; the k_f t_J ridge, calibration.json ensemble.bound_checks)",
                 "longest training protocol", "value", "time with a natural zero", (0.1, 6.0), "lin"),
    "k_s": Param("k_s", "1/h", "slow collapse rate per unit (eps + X)", 1e-4, R_MAX, _SEARCH, _RATE, "log10", _RATE_LOG,
                 (0.01, 5.0), "log"),
    "lg_eps": Param("lg eps", "log10(1)", "log10 of the seed fraction of the slow collapse", -16.0, 0.0,
                    "search limit (numerical setting): the profile is flat down to it (with J* on the gradual drop's J the "
                    "fast route seeds the slow collapse instead, calibration.json p7), so the posterior mass near it is "
                    "set by it; the effect of widening it: calibration.json ensemble.bound_checks 'lg_eps lo'",
                    "fraction: eps <= 1", "value", "the parameter is already log10 eps (eps spans decades)",
                    (-12.0, -1.0), "lin"),
    "theta_A": Param("theta_A", "deg", "mean acute angle to the flow of cells ordered along it", 0.0, 45.0,
                     "angle range", "definition: along means below 45 deg", "value", "angle", (10.0, 35.0), "lin"),
    "theta_C": Param("theta_C", "deg", "mean acute angle to the flow of cells ordered across it (flats)", 45.0, 90.0,
                     "definition: across means above 45 deg", "angle range", "value", "angle", (60.0, 90.0), "lin"),
    "AR_0": Param("AR_0", "1", "aspect ratio of unordered cells", 1.0, 5.0, "definition: AR >= 1", _SEARCH,
                  "value", "dimensionless, well identified", (1.6, 2.1), "lin"),
    "gamma": Param("gamma", "1", "rise of the aspect ratio per unit order |cos 2 theta|", 0.0, 10.0,
                   "sign: aspect ratio rises as order forms (Stefopoulos 2022 Fig. 1c,f)", _SEARCH, "value",
                   "dimensionless, well identified", (0.3, 4.0), "lin"),
    "k_l": Param("k_l", "1/(Pa h)", "junction damage rate per Pa above the limit", 1e-5, R_MAX,
                 _SEARCH, _RATE + " at 1 Pa excess", "log10", _RATE_LOG, (1.25e-3, 12.5), "log"),
    "L": Param("L", "Pa", "damage and stripping limit, flat COC and silicone", 0.0, TAU_TRAIN_MAX, "sign",
               "highest training shear: above it no protocol is damaged (the removal tested in the bill)",
               "value", "threshold on a linear shear scale", (1.4, 10.0), "lin"),
    "Delta_g": Param("Delta_g", "Pa", "rise of the limit on gratings", 0.0, TAU_TRAIN_MAX,
                     "search limit at 0 (the removal Delta_g = 0 is tested in the bill)",
                     "with L >= 0, a rise above the highest training shear leaves gratings undamaged in every protocol",
                     "value", "shear difference", (0.0, 10.0), "lin"),
    "k_r": Param("k_r", "1", "cells lost per unit of order collapsing (fraction times |cos 2 theta|)", 0.0, 1.0,
                 "sign", "a collapsing fraction cannot lose more cells than it holds (k_r |cos 2 theta| <= 1)",
                 "value", "natural zero inside the profile (the removal k_r = 0 is tested in bill.json)", (1e-3, 1.0), "log"),
    "k_t": Param("k_t", "1/(Pa h)", "stripping rate per Pa above the limit", 1e-5, R_MAX, _SEARCH,
                 _RATE + " at 1 Pa excess", "log10", _RATE_LOG, (1.25e-4, 0.25), "log"),
    "f_coc": Param("f_coc", "1", "ordering speed on COC relative to silicone", 1e-3, 1e3,
                   "search limit (numerical setting) on a likelihood plateau: well below the profile's closed edge the COC "
                   "data are fitted as if COC cells did not order (profiles.json f_coc extension values), so the posterior "
                   "mass there is set by this limit; the effect of widening it: calibration.json ensemble.bound_checks "
                   "'f_coc lo'", _SEARCH,
                   "log10", "ratio of rates (scale parameter)", (1.5e-3, 1.5), "log"),
    "D_c": Param("D_c", "1", "damage above which disordered cells on gratings take the groove direction", 0.0, 1.0,
                 "fraction", "fraction", "value", "fraction", (1e-3, 1.0), "log"),
    "tau_x": Param("tau_x", "Pa", "switch shear: along below, across above (step)", 1.4, 8.0,
                   "lowest shear with along-flow alignment in the training data", "highest calibrated shear on silicone",
                   "value", "interval parameter: uniform inside the selected interval", (5.0, 6.0), "lin"),
}
NAMES = list(PARAMS)
FIT_NAMES = [n for n in NAMES if n != "tau_x"]        # continuous parameters (tau_x is an interval)
IDX = {n: i for i, n in enumerate(NAMES)}
LO = np.array([PARAMS[n].lo for n in NAMES])
HI = np.array([PARAMS[n].hi for n in NAMES])
LOG = np.array([PARAMS[n].scale == "log10" for n in NAMES])
# Intervals between consecutive protocol shears that the step switch can occupy; the training data
# do not distinguish values inside one interval (fitted as one parameter, calibrate.fit_point).
TAU_X_INTERVALS = ((1.4, 4.0), (4.0, 5.0), (5.0, 6.0), (6.0, 8.0))
# rules counted as parameters (k): the (1 - M) damage rule and the PP1 rule; plus the tau_x interval
N_RULES = 2

FIELDS = ("N", "A", "C", "X", "D", "R", "angle", "ar", "ci", "J", "pi")
FIELD_ID = {f: i for i, f in enumerate(FIELDS)}
STATE_FIELDS = ("N", "A", "C", "X", "D", "R", "angle", "ar", "ci")


@dataclass(frozen=True)
class Surface:
    """How a substrate enters the model."""
    grating: int = 0           # +1 gratings along the flow, -1 across, 0 flat
    coc: bool = False          # COC: ordering slower by f_coc (long-confluent monolayers, Robotti 2014)
    order: float = 1.0         # observation order factor f_o (1; breath figures F_O_BF, Wu 2021 Fig. 4e)


# Order factor of breath figures (held-out test only): mean angle after 12 h at 1.4 Pa and flow reversal, 21 deg on
# flat and 31 deg on breath figures (Wu 2021 Fig. 4e, observations.WU_FIG4E): f_o = (45 - 31) / (45 - 21) = 0.5833
F_O_BF = (45.0 - WU_FIG4E["bf"]) / (45.0 - WU_FIG4E["flat"])

SURFACES = {
    "silicone_flat": Surface(),
    "silicone_bf": Surface(order=F_O_BF),
    "coc_flat": Surface(coc=True),
    "coc_par": Surface(grating=1, coc=True),
    "coc_perp": Surface(grating=-1, coc=True),
}


def theta_vector(theta):
    """Parameter vector in NAMES order from a dict (all names), a vector or an array (20, n)."""
    if isinstance(theta, dict):
        return np.array([float(theta[n]) for n in NAMES])
    return np.asarray(theta, float)


def as_dict(theta):
    return dict(zip(NAMES, map(float, np.asarray(theta, float))))


def _fields(fields):
    return np.array([FIELD_ID[f] for f in fields], np.int64)


def simulate(shear, theta, surfaces, pp1=None, m=M_SUB, fields=FIELDS, lengths=None):
    """Integrate many protocols at once.

    shear     (n_steps, n) wall shear stress (Pa), one value per 5-min step
    theta     parameter vector (20,) in NAMES order, dict, or array (20, n): one set per column
    surfaces  list of n Surface
    pp1       optional bool (n_steps, n): PP1 present during the step
    lengths   optional int (n,): integrate column j only for its first lengths[j] steps (later rows are 0)
    returns   dict field -> array (n_steps, n), field in FIELDS (N, A, C, X, D, R, angle, ar, ci, J, pi),
              plus 'retention' (= R). Row k is the state at time k DT."""
    shear = np.ascontiguousarray(np.asarray(shear, float))
    n_steps, n = shear.shape
    th = theta_vector(theta)
    P = np.ascontiguousarray(np.broadcast_to(th[:, None], (len(NAMES), n)) if th.ndim == 1 else th)
    pp = np.zeros(shear.shape, np.bool_) if pp1 is None else np.ascontiguousarray(np.asarray(pp1, np.bool_))
    grat = np.array([s.grating for s in surfaces], np.int64)
    coc = np.array([int(s.coc) for s in surfaces], np.int64)
    fo = np.array([s.order for s in surfaces], float)
    fl = _fields(fields)
    if lengths is None:
        rec = _kernel.cols(shear, pp, P, grat, coc, fo, int(m), DT, np.arange(n_steps, dtype=np.int64), fl)
    else:
        lens = np.minimum(np.asarray(lengths, np.int64), n_steps)
        rec = _kernel.cols_len(shear, pp, P, grat, coc, fo, int(m), DT, fl, lens)
    out = {f: rec[i] for i, f in enumerate(fields)}
    if "R" in out:
        out["retention"] = out["R"]
    return out


def simulate_one(shear, theta, surface="silicone_flat", pp1=None, m=M_SUB, fields=FIELDS):
    """One protocol: shear (n_steps,) Pa per 5-min step; surface name or Surface; returns dict of (n_steps,)."""
    s = SURFACES[surface] if isinstance(surface, str) else surface
    sh = np.asarray(shear, float)[:, None]
    p = None if pp1 is None else np.asarray(pp1, bool)[:, None]
    out = simulate(sh, theta_vector(theta), [s], p, m, fields)
    return {k: v[:, 0] for k, v in out.items()}


def batch(paths, thetas, surface="silicone_flat", pp1=None, records=None, fields=STATE_FIELDS, m=M_SUB,
          dtype=np.float32, threads=None):
    """Every (path, parameter set) pair on one surface, compiled and parallel.

    paths    (n_paths, n_steps) shear (Pa) per 5-min step
    thetas   (n_sets, 20) parameter sets in NAMES order (tau_x included)
    pp1      optional bool (n_paths, n_steps)
    records  record indices to return (0..n_steps; record k = state at time k DT); default all n_steps
    fields   subset of FIELDS; default N, A, C, X, D, R, angle, ar, ci
    returns  dict field -> array (n_paths, n_sets, n_rec) of `dtype`
    threads  numba threads for this call (default: numba's setting)"""
    import numba
    s = SURFACES[surface] if isinstance(surface, str) else surface
    paths = np.ascontiguousarray(np.atleast_2d(np.asarray(paths, float)))
    thetas = np.ascontiguousarray(np.atleast_2d(np.asarray(thetas, float)))
    n_paths, n_steps = paths.shape
    pp = (np.zeros(paths.shape, np.bool_) if pp1 is None
          else np.ascontiguousarray(np.broadcast_to(np.asarray(pp1, np.bool_), paths.shape)))
    rec = np.arange(n_steps, dtype=np.int64) if records is None else np.asarray(records, np.int64)
    if np.any(np.diff(rec) < 0) or rec.min() < 0 or rec.max() > n_steps:
        raise ValueError("records must be sorted indices in 0..n_steps")
    fl = _fields(fields)
    out = np.empty((n_paths, thetas.shape[0], len(fl), len(rec)), dtype)
    old = numba.get_num_threads()
    if threads:
        numba.set_num_threads(int(threads))
    try:
        _kernel.batch(paths, pp, thetas, int(s.grating), int(s.coc), float(s.order), int(m), DT, rec, fl, out)
    finally:
        numba.set_num_threads(old)
    return {f: out[:, :, i, :] for i, f in enumerate(fields)}


def shear_array(protocols, duration=None):
    """Sample protocols on the DT grid: returns times (h) and shear (n_steps, n)."""
    T = duration or max(p.duration for p in protocols)
    t = np.arange(0.0, T + 1e-9, DT)
    return t, np.stack([p.shear(t) for p in protocols], axis=1)


def pp1_array(protocols, t):
    return np.stack([(t >= p.pp1_from) if p.pp1_from is not None else np.zeros_like(t, bool) for p in protocols], axis=1)


def run_protocols(protocols, theta, duration=None, m=M_SUB):
    """Simulate observations.Protocol objects; returns simulate's dict plus 't' and 'shear'."""
    t, sh = shear_array(protocols, duration)
    out = simulate(sh, theta, [SURFACES[pr.surface] for pr in protocols], pp1_array(protocols, t), m)
    out["t"] = t
    out["shear"] = sh
    return out


def preference(tau, theta):
    """The step switch s(tau): +1 (along the flow) for 0 < tau < tau_x, -1 (across) above, 0 without flow.
    theta: one set (20,) or dict, or sets (n_sets, 20); returns a float or an array (n_sets,)."""
    th = theta_vector(theta)
    tx = th[..., IDX["tau_x"]]
    return np.where(tau <= 0, 0.0, np.where(tau < tx, 1.0, np.where(tau > tx, -1.0, 0.0)))


def onset_time(theta, surface="silicone_flat"):
    """Time for cooperative ordering from N = 1 at full drive: ln(kappa) / (k_a f_S kappa) (h)."""
    p = as_dict(theta_vector(theta))
    f = p["f_coc"] if SURFACES[surface].coc else 1.0
    return float(np.log(p["kappa"]) / (p["k_a"] * f * p["kappa"]))
