"""Least squares for the ladder: chi2 = sum ((prediction - value) / sigma)^2 over the angles, sigma from
conditioning.observations, no priors or penalties. A free step switch is fitted by refitting everything in each
interval between tested shears. Every fit starts from fresh Latin-hypercube points."""
import numpy as np
from scipy.optimize import least_squares

from . import models as L
from .data import AngleData

N_STARTS = 16
SCREEN, POLISH = 40, 4    # evaluations per screened start; screened starts continued to convergence
TIE = 1e-6          # chi2 difference below which two intervals are the same problem


class Problem:
    def __init__(self, data, sub=L.SUB):
        self.data = data
        self.grids = [L.Grid(p, data.t[data.j == i].max(), sub) for i, p in enumerate(data.protocols)]
        self.rows = [np.flatnonzero(data.j == i) for i in range(len(data.protocols))]
        self.idx = [g.index(data.t[r]) for g, r in zip(self.grids, self.rows)]

    def predict(self, model, x, tau_x):
        out = np.empty(self.data.n)
        for g, r, i in zip(self.grids, self.rows, self.idx):
            out[r] = L.trajectory(model, x, tau_x, g)[i]
        return out

    def z(self, model, x, tau_x, y=None):
        return (self.predict(model, x, tau_x) - (self.data.y if y is None else y)) / self.data.s


def _space(model):
    P = [L.PARAMS[n] for n in model.free]
    lg = np.array([p[2] for p in P])
    tr = lambda v: np.where(lg, np.log10(np.maximum(v, 1e-300)), v)
    lo, hi = tr(np.array([p[0] for p in P], float)), tr(np.array([p[1] for p in P], float))
    a, b = tr(np.array([p[3][0] for p in P], float)), tr(np.array([p[3][1] for p in P], float))
    return lg, lo, hi, a, b


def _x(v, lg):
    return np.where(lg, 10.0 ** np.where(lg, v, 0.0), v)


def solve(pb, model, tau_x, v0, y=None, scale=1.0, nfev=400):
    """One bounded least-squares run from fit coordinates v0. R1 parameters whose shear is absent keep their start."""
    lg, lo, hi, _, _ = _space(model)
    f = lambda v: pb.z(model, _x(v, lg), tau_x, y) / scale
    r = least_squares(f, np.clip(v0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), x_scale="jac", diff_step=1e-5,
                      xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=nfev)
    return _x(r.x, lg), float(np.sum((r.fun * scale) ** 2)), r.x


def fit_interval(pb, model, lab, n_starts=N_STARTS, seed=0):
    """One switch interval: every start for SCREEN evaluations, then the best POLISH runs to convergence."""
    lg, lo, hi, a, b = _space(model)
    tx = model.switches[lab]
    rng = np.random.default_rng([20270102, seed])
    u = np.array([(rng.permutation(n_starts) + rng.random(n_starts)) / n_starts for _ in model.free]).T
    runs = sorted((solve(pb, model, tx, a + ui * (b - a), nfev=SCREEN) for ui in u), key=lambda r: r[1])
    runs = sorted((solve(pb, model, tx, r[2]) for r in runs[:POLISH]), key=lambda r: r[1])
    x, c, v = runs[0]
    bound = [n for n, vi, l, h in zip(model.free, v, lo, hi) if min(vi - l, h - vi) < 1e-4 * (h - l)]
    return dict(chi2=c, x=dict(zip(model.free, map(float, x))), tau_x=float(tx), at_bound=bound,
                polished=[r[1] for r in runs], n_starts=n_starts)


def combine(intervals):
    return dict(best=min(intervals, key=lambda q: intervals[q]["chi2"]), intervals=intervals)


def fit(pb, model, n_starts=N_STARTS, seed=0):
    """Fit every switch interval. Returns {'best', 'intervals': {label: {chi2, x, tau_x, polished, at_bound}}}."""
    return combine({q: fit_interval(pb, model, q, n_starts, seed) for q in model.switches})


def vec(model, f):
    return np.array([f["x"][n] for n in model.free])


def criteria(chi2, k, n, n_eff=None):
    d = dict(chi2=chi2, k=k, n=n, AIC=chi2 + 2 * k, AICc=chi2 + 2 * k + 2 * k * (k + 1) / (n - k - 1),
             BIC=chi2 + k * np.log(n))
    if n_eff:
        d["BIC_neff"] = chi2 + k * np.log(n_eff)
    return d


def birge(chi2, n, k):
    return max(1.0, chi2 / (n - k))


def profile_weights(chi2, T=1.0):
    """Width-weighted profile weights of the switch intervals, w proportional to width exp(-chi2 / (2 T)).
    These are profile weights, not posterior probabilities: the other parameters are refitted, not integrated over,
    and the widths encode a uniform reference measure on 1.4-8 Pa."""
    c0 = min(chi2.values())
    w = {q: (float(q.split("-")[1]) - float(q.split("-")[0])) * np.exp(-(c - c0) / (2 * T)) for q, c in chi2.items()}
    s = sum(w.values())
    return {q: float(v / s) for q, v in w.items()}


def bootstrap(pb, model, f, T, n, seed):
    """Parametric bootstrap inside one interval: data redrawn around the fit with the fit's own error model
    (sigma sqrt(T)), refitted from the optimum. Returns (n, p) parameters."""
    lg = _space(model)[0]
    rng = np.random.default_rng([77, seed])
    x0 = vec(model, f)
    mu, v0 = pb.predict(model, x0, f["tau_x"]), np.where(lg, np.log10(np.maximum(x0, 1e-300)), x0)
    sd = pb.data.s * np.sqrt(T)
    return np.array([solve(pb, model, f["tau_x"], v0, mu + sd * rng.standard_normal(pb.data.n))[0] for _ in range(n)])


def default_problem():
    return Problem(AngleData())
