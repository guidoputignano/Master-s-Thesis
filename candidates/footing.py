"""The common footing of the candidate-model comparison (Supplementary Table S3).

Every row of results/conditioning/candidates.json is fitted to the same data in the same way:

  data       the 98 training values of conditioning/observations.py, sigma = sqrt(SE^2 + rho^2) (that
             module's one rule), and the 4 held-out values of Wu 2021 Fig. 5 (breath figures), never fitted;
             protocols, the 5-min shear record and the PP1 mask of conditioning.calibrate.Problem
  likelihood chi2 = sum(((prediction - value) / sigma)^2), no priors, no penalty terms
  reading    each value is the state at its own time; a value at t = 0 is the static initial state
  numerics   the 5-min record is split into m equal sub-steps (fine_arrays); each row states its m
  criteria   AIC = chi2 + 2 k, BIC = chi2 + k ln 98

Footing of the table ('table') against the current package ('current')
-----------------------------------------------------------------------
The table was computed on the observation set of the package at commit 8406586 with the clean sigmas of
the observation audit. Three values of that set have since been recomputed in conditioning/observations.py
and conditioning/model.py from the numbers they are derived from:

  Wu 2021 Fig. 5 retention, flat (training)          0.63  (two printed digits)  now 435/688 = 0.6323
  Wu 2021 Fig. 5 retention, breath figures (held out) 0.84  (two printed digits)  now 671/797 = 0.8419
  breath-figure order factor f_o                      0.58  (two printed digits)  now (45-31)/(45-21) = 0.5833

Their uncertainties follow the same rule in both sets: SE = value * SEM / numerator, rho = value * 1 / control
(conditioning.observations.WU). footing='table' (the default) uses the earlier values, so that every number of
the table is reproduced; footing='current' uses the package's values. Every other value, sigma, protocol, time
and surface is the package's own: tests/test_candidates.py checks that the two footings differ in these three
values only.
"""
from dataclasses import dataclass

import numpy as np

from conditioning import calibrate as C
from conditioning import model as M
from conditioning import observations as O

DT = M.DT                                   # h, 5-min record of the package
LN98 = float(np.log(98.0))
N_TRAIN = 98

# The three values of the table's footing that differ from the current package (see the module docstring).
# Source of the earlier values: conditioning/observations.py and conditioning/model.py at commit 8406586.
TABLE_RETENTION = {"wu21_fig5_flat": 0.63, "wu21_fig5_bf": 0.84}
TABLE_BF_ORDER = 0.58


# Sigmas of the table's footing as they were stored with it (candidates.json 'footing_sigma'). They equal the
# package's sqrt(SE^2 + rho^2) up to the last bit: 14 of the 98 training sigmas differ by one unit in the last
# place (relative 2e-16), from the order of the floating-point operations. That changes no reported number
# (check.py reproduces the table with the package's sigmas) but it changes the path of a least-squares search;
# fit_row.py therefore loads them (use_table_sigma) so that a refit follows the table's runs.
_TABLE_SIGMA = {}


def use_table_sigma(entries):
    """entries: [protocol, quantity, time, sigma] per value (candidates.json 'footing_sigma' 'values')."""
    _TABLE_SIGMA.clear()
    for p, q, t, sg in entries:
        _TABLE_SIGMA[(p, q, round(float(t), 9))] = float(sg)


def stats(chi2, k):
    return dict(chi2=float(chi2), k=int(k), AIC=float(chi2 + 2 * k), BIC=float(chi2 + k * LN98))


def _wu_sigma(name, value):
    """SE and rho of a Wu 2021 Fig. 5 retention value (rule of conditioning.observations.build)."""
    r = O.WU[(name, "retention")]
    (d, sd_), c = r["num"], r["ctrl"]
    return value * sd_ / d, value * r["ctrl_read"] / c


def apply_footing(pb, footing="table"):
    """Set the values of a conditioning.calibrate.Problem to the chosen footing (in place); returns pb."""
    if footing == "current":
        return pb
    if footing != "table":
        raise ValueError(footing)
    y, s, se, rho = pb.y.copy(), pb.s.copy(), pb.se.copy(), pb.rho.copy()
    for i, o in enumerate(pb.obs):
        if o.quantity == "retention" and o.protocol in TABLE_RETENTION:
            v = TABLE_RETENTION[o.protocol]
            a, b = _wu_sigma(o.protocol, v)
            y[i], se[i], rho[i], s[i] = v, a, b, float(np.hypot(a, b))
    for i, o in enumerate(pb.obs):
        key = (o.protocol, o.quantity, round(float(o.time), 9))
        if key in _TABLE_SIGMA:
            if abs(_TABLE_SIGMA[key] - s[i]) > 1e-12 * s[i]:     # guard: they differ by at most 1 ulp (2.2e-16)
                raise ValueError(f"stored sigma of {key} differs from the footing's: {_TABLE_SIGMA[key]} vs {s[i]}")
            s[i] = _TABLE_SIGMA[key]
    pb.y, pb.s, pb.se, pb.rho = y, s, se, rho
    bf = M.SURFACES["silicone_bf"]
    pb.surfaces = [M.Surface(grating=x.grating, coc=x.coc, order=TABLE_BF_ORDER) if x == bf else x
                   for x in pb.surfaces]
    pb.footing = footing
    return pb


def package_problem(role="train", m=M.M_SUB, footing="table", exclude=()):
    """conditioning.calibrate.Problem on the chosen footing (rows a and b, and the data of every row)."""
    return apply_footing(C.Problem(role, exclude=exclude, m=m), footing)


@dataclass(frozen=True)
class Surface:
    """Surface description used by the earlier models (rows c to g5), as in conditioning/model.py at 8406586:
    bias +1 / -1 gratings along / across the flow (0 flat), preorder the same sign (static order along the
    grooves), order the observation order factor f_o, protect 'grat' or 'flat', coc for COC substrates."""
    bias: float = 0.0
    preorder: float = 0.0
    order: float = 1.0
    protect: str = "flat"
    coc: bool = False


def old_surface(s):
    g = float(s.grating)
    return Surface(bias=g, preorder=g, order=float(s.order), protect="grat" if s.grating else "flat", coc=bool(s.coc))


class Data:
    """Values and protocols of one role on the chosen footing, in the form the earlier models use.

    q      quantity per value: 'angle', 'ar', 'ci' or 'retention'
    k, j   index of the value on the 5-min record (t = k DT) and its protocol column
    shear  (n_steps, n) wall shear stress on the 5-min record; pp1 the PP1 mask; surfaces (old form)"""

    def __init__(self, role="train", footing="table", exclude=()):
        pb = package_problem(role, m=1, footing=footing, exclude=exclude)
        self.pb, self.role, self.footing = pb, role, footing
        self.protocols = pb.protocols
        self.names = [p.name for p in pb.protocols]
        self.obs = pb.obs
        self.q = ["retention" if q == "R" else q for q in pb.q]
        self.k = np.asarray(pb.k, int)
        self.j = np.asarray(pb.j, int)
        self.y = np.asarray(pb.y, float)
        self.s = np.asarray(pb.s, float)
        self.shear = np.ascontiguousarray(pb.shear, float)
        self.pp1 = np.ascontiguousarray(pb.pp1, bool)
        self.surfaces = [old_surface(x) for x in pb.surfaces]
        self.bias = np.array([x.bias for x in self.surfaces], float)
        self.preorder = np.array([x.preorder for x in self.surfaces], float)
        self.order = np.array([x.order for x in self.surfaces], float)
        self.grat = np.array([x.protect == "grat" for x in self.surfaces])
        self.coc = np.array([x.coc for x in self.surfaces])


def fine_arrays(shear, pp1, m):
    """Sub-stepped record: one static sub-step (0 Pa, no PP1) first, then every 5-min row repeated m times,
    dt = DT / m. Exact for piecewise-constant shear on the 5-min grid (every training protocol). The record
    after fine row i is the state at protocol time i DT / m, so the value at grid index k is read at fine
    index k m (fine_index): the state at its own time, and the static initial state at t = 0."""
    shear = np.asarray(shear, float)
    n = shear.shape[1]
    pp1 = np.zeros(shear.shape, bool) if pp1 is None else np.asarray(pp1, bool)
    sh = np.vstack([np.zeros((1, n)), np.repeat(shear, m, axis=0)])
    pm = np.vstack([np.zeros((1, n), bool), np.repeat(pp1, m, axis=0)])
    return np.ascontiguousarray(sh), np.ascontiguousarray(pm), DT / m


def fine_index(k, m):
    return np.asarray(k, int) * m


class SubProblem(Data):
    """Data on the sub-stepped record (fine_arrays). Subclasses define sim(x) -> dict of (n_rec, n) arrays with
    the keys 'angle', 'ar', 'ci', 'retention'. Only the steps up to the last value are simulated; n_end[j] is the
    number of fine steps protocol j needs."""

    def __init__(self, role="train", m=1, footing="table", exclude=()):
        super().__init__(role, footing, exclude)
        self.m = int(m)
        sh, pp, self.dt = fine_arrays(self.shear, self.pp1, self.m)
        self.kk = fine_index(self.k, self.m)
        n_rec = int(self.kk.max()) + 1
        self.sh_f = np.ascontiguousarray(sh[:n_rec])
        self.pp1_f = np.ascontiguousarray(pp[:n_rec])
        ne = np.ones(sh.shape[1], np.int64)
        for k_, j_ in zip(self.kk, self.j):
            ne[j_] = max(ne[j_], k_ + 1)
        self.n_end = ne
        self.setup()

    def setup(self):
        pass

    def predict(self, x):
        out = self.sim(np.asarray(x, float))
        return np.array([out[q][k_, j_] for q, k_, j_ in zip(self.q, self.kk, self.j)])

    SIGNED_NONFINITE = False      # rows g1-g5 replaced -inf by -1e3 (nan_to_num), the others by +1e3

    def residuals(self, x):
        r = (self.predict(x) - self.y) / self.s
        if self.SIGNED_NONFINITE:
            return np.nan_to_num(r, nan=1e3, posinf=1e3, neginf=-1e3)
        return np.where(np.isfinite(r), r, 1e3)

    def chi2(self, x):
        r = self.residuals(x)
        return float(r @ r)
