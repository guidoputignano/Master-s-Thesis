"""Rows a and b: the selected model (conditioning/model.py) and the same model with a tanh switch
(conditioning/bill.py, flag sw = 0). Both are simulated by the conditioning package itself.

Parameter names. The optima of rows a and b were fitted in the selection step that chose the model, in that
step's names and units (the 'select' names below). SELECT_TO_PACKAGE maps them onto conditioning.model.NAMES:
k_l and k_t were rates per 8 Pa of excess shear there and are rates per Pa in the package (divided by 8);
every other parameter keeps its value.

  row a  19 continuous parameters + the switch interval (tau_x anywhere in 5-6 Pa; 5.5 Pa is used, the data do
         not distinguish values inside the interval) + 2 rules (damage only on cells not ordered as demanded; PP1
         holds J = 0): k = 22, m = 2 sub-steps per 5-min record
  row b  the same with s(tau) = tanh((tau_x - tau) / w_x), tau_x and w_x continuous: k = 23, m = 2

Fit of the table rows (fit_row.py rows a and b), ported from the selection step: least squares in log10 for the
rate-like parameters (LOG_NAMES, lower bound 0 replaced by LOG_LO in the search box only), with the P7 penalty
residuals 30 max(0, 0.01 - d) / 0.01 that keep J* and the hard thresholds at least 1 % from the training values
(penalties). chi2 reported is always the data chi2 (no penalty); at both optima the penalty is 0.
"""
import numpy as np
from scipy.optimize import least_squares

from conditioning import bill as B
from conditioning import model as M

from . import footing as F

SELECT_TO_PACKAGE = dict(k_a="k_a", kappa="kappa", t_p="t_p", tau_x="tau_x", w_x="w_x", k_f="k_f", J_s="J_star",
                         t_J="t_J", k_s="k_s", lg_eps="lg_eps", th_a="theta_A", th_c="theta_C", ar_n="AR_0",
                         g="gamma", k_l="k_l", lim_coc="L", d_grat="Delta_g", k_r="k_r", k_t="k_t", f_coc="f_coc",
                         D_c="D_c")
PER_8PA = ("k_l", "k_t")          # rates per 8 Pa of excess shear in the select names, per Pa in the package
TAU_REF = 8.0

# Search bounds of the fit that produced rows a and b (selection step: kernel table, widened where listed there):
# name: (start, lower, upper, meaning)
SELECT_PARAMS = {
    "k_a":     (0.05, 1e-8, 2.0, "ordering rate (1/h)"),
    "kappa":   (10.0, 0.0, 1e6, "recruitment"),
    "t_p":     (1.5, 0.0, 6.0, "lag of the across drive (h)"),
    "tau_x":   (3.0, 0.5, 9.0, "switch shear (Pa)"),
    "w_x":     (1.0, 0.02, 6.0, "tanh switch width (Pa)"),
    "k_f":     (1.0, 0.0, 20.0, "fast collapse rate (1/h)"),
    "J_s":     (3.4, 1.0, 8.0, "fast-collapse threshold J* (Pa)"),
    "t_J":     (1.0, 0.1, 6.0, "junction set-point time (h)"),
    "k_s":     (0.4, 0.0, 5.0, "slow collapse rate (1/h)"),
    "lg_eps":  (-4.0, -16.0, -0.5, "log10 seed of slow collapse"),
    "th_a":    (21.0, 10.0, 35.0, "along angle (deg)"),
    "th_c":    (80.0, 60.0, 90.0, "across angle (deg)"),
    "ar_n":    (1.85, 1.6, 2.1, "AR of unordered cells"),
    "g":       (1.5, 0.3, 4.0, "AR per unit order"),
    "k_l":     (2.0, 0.0, 100.0, "damage rate per 8 Pa excess (1/h)"),
    "lim_coc": (5.5, 2.0, 12.0, "damage limit flat (Pa)"),
    "d_grat":  (3.0, 0.0, 10.0, "grating rise of limit (Pa)"),
    "k_r":     (0.5, 0.0, 5.0, "cells lost per collapse"),
    "k_t":     (0.05, 0.0, 2.0, "stripping per 8 Pa excess (1/h)"),
    "f_coc":   (0.5, 0.0, 1.5, "COC ordering factor"),
    "D_c":     (0.5, 0.0, 1.0, "damage threshold of contact guidance"),
}
FREE_B = ["k_a", "kappa", "t_p", "tau_x", "w_x", "k_f", "J_s", "t_J", "k_s", "lg_eps", "th_a", "th_c", "ar_n", "g",
          "k_l", "lim_coc", "d_grat", "k_r", "k_t", "f_coc", "D_c"]
FREE_A = [n for n in FREE_B if n not in ("tau_x", "w_x")]
K_A, K_B = len(FREE_A) + 3, len(FREE_B) + 2          # + the switch interval (row a) + the two rules
TAU_X_INTERVALS = {"1.4-4": 2.7, "4-5": 4.5, "5-6": 5.5, "6-8": 7.0}   # interval: value used (its midpoint)
TAU_X_A = TAU_X_INTERVALS["5-6"]
M_A = M_B = 2

# Log-coordinate least squares (rates and ratios span decades); lower bounds of 0 replaced in the search box only
LOG_NAMES = ("k_a", "kappa", "k_f", "k_s", "k_l", "k_r", "k_t", "f_coc")
LOG_LO = dict(k_a=1e-9, kappa=1e-2, k_f=1e-4, k_s=1e-5, k_l=1e-4, k_r=1e-5, k_t=1e-5, f_coc=1e-4)
# Latin-hypercube start ranges of the row b fit (search starts only, never bounds)
START = dict(k_a=(1e-5, 1.0, "log"), kappa=(1.0, 1e5, "log"), lg_eps=(-12.0, -1.0, "lin"), k_f=(0.02, 20.0, "log"),
             k_s=(0.01, 5.0, "log"), k_l=(0.01, 100.0, "log"), k_t=(1e-3, 2.0, "log"), k_r=(1e-3, 5.0, "log"),
             t_p=(0.05, 6.0, "lin"), t_J=(0.1, 6.0, "lin"))
P7_MARGIN, P7_WEIGHT = 0.01, 30.0     # P7 rule of the selection step: 1 % margin, penalty weight 30


def to_package(d, tau_x=None):
    """Package parameter dict from a dict in select names (tau_x from d unless given)."""
    th = {}
    for k, v in d.items():
        if k == "w_x":
            continue
        th[SELECT_TO_PACKAGE[k]] = float(v) / TAU_REF if k in PER_8PA else float(v)
    if tau_x is not None:
        th["tau_x"] = float(tau_x)
    return th


class Row:
    """Problem of row a ('a', step switch) or row b ('b', tanh switch); x in FREE_A or FREE_B order."""

    def __init__(self, row, role="train", m=2, footing="table", exclude=(), tau_x=TAU_X_A, p7=False):
        self.row, self.m, self.p7 = row, int(m), p7
        self.free = list(FREE_A if row == "a" else FREE_B)
        self.tau_x = tau_x
        self.k = K_A if row == "a" else K_B
        if row == "a":
            self.pb = F.package_problem(role, m=m, footing=footing, exclude=exclude)
        else:
            self.pb = F.apply_footing(B.VariantProblem(flags=dict(sw=0), role=role, m=m, exclude=list(exclude)),
                                      footing)
        self.y, self.s = self.pb.y, self.pb.s
        self.lo = np.array([SELECT_PARAMS[n][1] for n in self.free])
        self.hi = np.array([SELECT_PARAMS[n][2] for n in self.free])
        self.x0 = np.clip(np.array([SELECT_PARAMS[n][0] for n in self.free]), self.lo, self.hi)
        if p7:
            sh = self.pb.shear
            self.shears = np.unique(np.round(sh[sh > 0], 6))

    def theta(self, x):
        d = dict(zip(self.free, map(float, x)))
        th = to_package(d, None if self.row == "b" else self.tau_x)
        if self.row == "a":
            return M.theta_vector(th)
        return B.extend(M.theta_vector(th), w_x=d["w_x"])

    def data_residuals(self, x):
        return self.pb.z(self.theta(x))

    def penalties(self, x):
        d = dict(zip(self.free, map(float, x)))
        pen = []

        def add(dist):
            pen.append(P7_WEIGHT * max(0.0, P7_MARGIN - dist) / P7_MARGIN)
        th = self.theta(x)
        Js = d["J_s"]
        Jk = np.array([r["J"] for r in self.pb.shear_changes(th[:len(M.NAMES)])])
        Jk = Jk[Jk > 0]
        add(float(np.min(np.abs(Jk - Js) / Js)))
        if "tau_x" in self.free:
            add(float(np.min(np.abs(self.shears - d["tau_x"]) / d["tau_x"])))
        l0 = d["lim_coc"]
        add(float(np.min(np.abs(self.shears - l0) / l0)))
        l1 = l0 + d["d_grat"]
        add(float(np.min(np.abs(self.shears - l1) / l1)))
        return np.array(pen)

    def residuals(self, x):
        r = self.data_residuals(x)
        r = np.where(np.isfinite(r), r, 1e3)
        return np.r_[r, self.penalties(x)] if self.p7 else r

    def chi2(self, x):
        r = self.data_residuals(x)
        return float(r @ r)

    def penalty(self, x):
        p = self.penalties(x)
        return float(p @ p)


class LogFit:
    """Least squares in log10 for LOG_NAMES (search box: the row's bounds, lower 0 replaced by LOG_LO)."""

    def __init__(self, pb):
        self.pb = pb
        self.il = np.array([n in LOG_NAMES for n in pb.free])
        lo = pb.lo.copy()
        for i, n in enumerate(pb.free):
            if self.il[i] and lo[i] <= 0:
                lo[i] = LOG_LO[n]
        self.xlo, self.xhi = lo, pb.hi.copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            self.ylo = np.where(self.il, np.log10(np.abs(lo) + 1e-300), lo)
            self.yhi = np.where(self.il, np.log10(np.abs(pb.hi) + 1e-300), pb.hi)

    def to_x(self, y):
        return np.where(self.il, 10.0 ** y, y)

    def to_y(self, x):
        x = np.clip(x, self.xlo, self.xhi)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.il, np.log10(np.abs(x) + 1e-300), x)

    def fit(self, x0, nfev):
        y0 = np.clip(self.to_y(np.asarray(x0, float)), self.ylo, self.yhi)
        try:
            r = least_squares(lambda y: self.pb.residuals(self.to_x(y)), y0, bounds=(self.ylo, self.yhi),
                              x_scale="jac", max_nfev=nfev, diff_step=1e-4)
            y = r.x
        except Exception:                         # pragma: no cover
            y = y0
        x = self.to_x(y)
        rr = self.pb.residuals(x)
        return x, float(rr @ rr)


def lhs_log(pb, n, seed, start_ranges=START):
    """Latin hypercube; rate-like parameters (lower bound 0, or upper/lower >= 20) log-uniform over
    [max(lo, hi/1000), hi]; start_ranges override the range for starts only."""
    rng = np.random.default_rng(seed)
    perm = np.array([rng.permutation(n) for _ in pb.x0]).T
    lo, hi = pb.lo.astype(float).copy(), pb.hi.astype(float).copy()
    islog = np.array([(l_ == 0.0 and h_ > 0) or (l_ > 0 and h_ / l_ >= 20.0) for l_, h_ in zip(lo, hi)])
    with np.errstate(divide="ignore", invalid="ignore"):
        llo = np.where(islog, np.log10(np.maximum(lo, hi / 1000.0)), lo)
        lhi = np.where(islog, np.log10(hi), hi)
    for nm, (a, b, kind) in (start_ranges or {}).items():
        if nm in pb.free:
            i = pb.free.index(nm)
            islog[i] = kind == "log"
            llo[i], lhi[i] = (np.log10(a), np.log10(b)) if kind == "log" else (a, b)
    pts = []
    for i in range(n):
        u = (perm[i] + rng.random(len(pb.x0))) / n
        y = llo + (0.02 + 0.96 * u) * (lhi - llo)
        pts.append(np.clip(np.where(islog, 10.0 ** y, y), pb.lo, pb.hi))
    return pts
