"""Calibration of the monolayer-state model: point fit, posterior ensemble and fit tests.

Likelihood: chi2 = sum ((prediction - value) / sigma)^2 over the 98 training values (sigma from
observations.py), no priors and no penalty terms. Fit coordinates: log10 for rates and ratios,
the value otherwise (model.PARAMS[...].scale). Point fit: Latin-hypercube starts (log-uniform for
rates), a polish of the best, and a grid polish over the thresholds J* and D_c (chi2 is piecewise flat
in them), for each interval of tau_x between consecutive protocol shears.

Ensemble: uniform priors on the bounds of model.PARAMS in the fit coordinate; likelihood
exp(-chi2 / (2 T)) with the Birge ratio T = max(1, chi2_min / (n - k)) (R. T. Birge, Phys. Rev. 40,
207 (1932)); kappa fixed at its search limit (ridge check); tau_x uniform inside the selected
interval. Sampler (`sample_am`): independent adaptive-Metropolis chains (Haario, Saksman and
Tamminen, Bernoulli 7, 223 (2001); scale adapted towards acceptance 0.234, Andrieu and Thoms,
Stat. Comput. 18, 343 (2008)), adapted during the burn-in only, then fixed proposals. The
ensemble sampler `sample` (stretch move, Goodman and Weare, Commun. Appl. Math. Comput. Sci. 5, 65
(2010), mixed with the differential-evolution move, ter Braak, Stat. Comput. 16, 239 (2006)) was the
first attempt; it is kept for reference (see ENSEMBLE_ATTEMPT). Convergence: rank-normalised split R-hat and bulk ESS
(Vehtari, Gelman, Simpson, Carpenter and Buerkner, Bayesian Analysis 16, 667 (2021)).
"""
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtri
from scipy.stats import rankdata

from . import model as M
from . import observations as O

N_K = len(M.FIT_NAMES) + 1 + M.N_RULES        # 19 continuous + tau_x interval + 2 rules = 22
# worker processes of the fits and the sampler (results do not depend on it: every job is independent and the
# results are collected in job order); run_all sets it from --processes
PROCESSES = 3


# ------------------------------------------------------------------------------------------------
# Problem: observations, protocols and the residuals
# ------------------------------------------------------------------------------------------------
class Problem:
    """Training (or test) values and the protocols that produced them.

    spec keys: role ('train'|'test'), exclude (protocol names left out), only (protocol names kept),
    build (dict of observations.build arguments: unreported durations, trace n_eff), cov (full
    covariance with the shared static controls), m (sub-steps)."""

    def __init__(self, role="train", exclude=(), only=None, build=None, cov=False, m=M.M_SUB):
        self.spec = dict(role=role, exclude=list(exclude), only=None if only is None else list(only),
                         build=build or {}, cov=bool(cov), m=int(m))
        P, OBS = O.build(**(build or {})) if build else (O.P, O.OBS)
        obs = [o for o in OBS if o.role == role] if only is None else [o for o in OBS if o.protocol in only]
        self.obs = [o for o in obs if o.protocol not in exclude]
        self.protocols = O.protocols_for(self.obs, P)
        self.index = {p.name: i for i, p in enumerate(self.protocols)}
        self.duration = max(p.duration for p in self.protocols)
        self.t, self.shear = M.shear_array(self.protocols, self.duration)
        self.pp1 = M.pp1_array(self.protocols, self.t)
        self.surfaces = [M.SURFACES[p.surface] for p in self.protocols]
        self.k = np.array([min(int(round(o.time / M.DT)), len(self.t) - 1) for o in self.obs])
        self.j = np.array([self.index[o.protocol] for o in self.obs])
        self.q = [o.quantity if o.quantity != "retention" else "R" for o in self.obs]
        self.y = np.array([o.value for o in self.obs])
        self.s = np.array([o.sigma for o in self.obs])
        self.se = np.array([o.se for o in self.obs])
        self.rho = np.array([o.rho for o in self.obs])
        self.m = int(m)
        self.W = None
        if cov:
            C = O.covariance(self.obs)
            self.W = np.linalg.inv(np.linalg.cholesky(C))       # whitening: W (pred - y)
        self._fields = tuple(sorted(set(self.q)))
        self.lengths = np.zeros(len(self.protocols), np.int64)      # steps needed per protocol (last observation)
        for k_, j_ in zip(self.k, self.j):
            self.lengths[j_] = max(self.lengths[j_], k_ + 1)

    def simulate(self, theta, fields=M.FIELDS, lengths=None):
        return M.simulate(self.shear, theta, self.surfaces, self.pp1, self.m, fields, lengths)

    def predict(self, theta):
        out = self.simulate(theta, self._fields, self.lengths)
        return np.array([out[q][k, j] for q, k, j in zip(self.q, self.k, self.j)])

    def z(self, theta):
        """Per-value residual (prediction - value) / sigma."""
        return (self.predict(theta) - self.y) / self.s

    def residuals(self, theta):
        d = self.predict(theta) - self.y
        return d / self.s if self.W is None else self.W @ d

    def chi2(self, theta):
        r = self.residuals(theta)
        return float(r @ r)

    def shear_changes(self, theta):
        """J = |tau_new - tau_h| at every shear change of these protocols (flow onset included), at the
        parameters' t_J, with PP1 holding J = 0. Returns a list of dict(protocol, t, tau, J)."""
        p = M.as_dict(M.theta_vector(theta))
        dec = np.exp(-M.DT / p["t_J"]) if p["t_J"] > 0 else 0.0
        rows = []
        for j, pr in enumerate(self.protocols):
            sh, pp = self.shear[:, j], self.pp1[:, j]
            th, prev = 0.0, 0.0
            for k in range(len(sh)):
                if abs(sh[k] - prev) > 1e-9 and not pp[k]:
                    rows.append(dict(protocol=pr.name, t=float(k * M.DT), tau=float(sh[k]), J=float(abs(sh[k] - th))))
                th = sh[k] if pp[k] else sh[k] - (sh[k] - th) * dec
                prev = sh[k]
        return rows


_PROBLEMS = {}


def get_problem(spec):
    """Problem from a spec dict (cached per process). A spec with 'flags' is a bill variant."""
    key = json.dumps(spec, sort_keys=True)
    if key not in _PROBLEMS:
        if "flags" in spec:
            from . import bill
            _PROBLEMS[key] = bill.VariantProblem(**spec)
        else:
            _PROBLEMS[key] = Problem(**spec)
    return _PROBLEMS[key]


# ------------------------------------------------------------------------------------------------
# Fit coordinates
# ------------------------------------------------------------------------------------------------
class Catalogue:
    """Names, bounds, fit scales and start ranges of a parameter vector."""

    def __init__(self, params):
        self.params = params
        self.names = list(params)
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.lo = np.array([params[n].lo for n in self.names])
        self.hi = np.array([params[n].hi for n in self.names])
        self.log = np.array([params[n].scale == "log10" for n in self.names])


CATALOGUES = {"model": Catalogue(M.PARAMS)}


class Space:
    """Free parameters in their fit coordinate (log10 or value) and fixed values for the others.
    `base` (dict or vector) supplies the fixed values; `fixed` overrides them."""

    def __init__(self, free=tuple(M.FIT_NAMES), base=None, fixed=None, bounds=None, cat="model"):
        self.cat = cat
        c = CATALOGUES[cat] if cat in CATALOGUES else _load_catalogue(cat)
        self.c = c
        self.free = list(free)
        if base is None:
            th = np.full(len(c.names), np.nan)
        elif isinstance(base, dict):
            th = np.array([float(base.get(n, np.nan)) for n in c.names])
        else:
            th = np.asarray(base, float).copy()
        for n, v in (fixed or {}).items():
            th[c.idx[n]] = float(v)
        self.base = th
        self.ifree = np.array([c.idx[n] for n in self.free], int)
        lo, hi = c.lo.copy(), c.hi.copy()
        for n, (a, b) in (bounds or {}).items():
            lo[c.idx[n]], hi[c.idx[n]] = a, b
        self.xlo, self.xhi = lo[self.ifree], hi[self.ifree]
        self.il = c.log[self.ifree]
        self.ylo = np.where(self.il, np.log10(np.maximum(self.xlo, 1e-300)), self.xlo)
        self.yhi = np.where(self.il, np.log10(np.maximum(self.xhi, 1e-300)), self.xhi)

    def spec(self):
        return dict(free=self.free, base=[None if np.isnan(v) else float(v) for v in self.base],
                    bounds={n: [float(a), float(b)] for n, a, b in zip(self.free, self.xlo, self.xhi)}, cat=self.cat)

    @classmethod
    def from_spec(cls, d):
        base = np.array([np.nan if v is None else v for v in d["base"]], float)
        return cls(d["free"], base, bounds=d.get("bounds"), cat=d.get("cat", "model"))

    def theta(self, y):
        th = self.base.copy()
        th[self.ifree] = np.where(self.il, 10.0 ** np.asarray(y, float), y)
        return th

    def y(self, theta):
        th = np.asarray(theta, float) if not isinstance(theta, dict) else np.array([theta[n] for n in self.c.names])
        x = np.clip(th[self.ifree], self.xlo, self.xhi)
        return np.where(self.il, np.log10(np.maximum(x, 1e-300)), x)

    def lhs(self, n, seed):
        """Latin-hypercube starts over the start ranges of the catalogue (log-uniform where 'log')."""
        rng = np.random.default_rng(seed)
        d = len(self.free)
        perm = np.array([rng.permutation(n) for _ in range(d)]).T
        a = np.array([self.c.params[nm].start[0] for nm in self.free], float)
        b = np.array([self.c.params[nm].start[1] for nm in self.free], float)
        lg = np.array([self.c.params[nm].start_kind == "log" for nm in self.free])
        with np.errstate(divide="ignore", invalid="ignore"):
            la, lb = np.where(lg, np.log10(a), a), np.where(lg, np.log10(b), b)
        out = []
        for i in range(n):
            u = (perm[i] + rng.random(d)) / n
            v = la + u * (lb - la)
            x = np.where(lg, 10.0 ** v, v)
            th = self.base.copy()
            th[self.ifree] = x
            out.append(self.y(th))
        return out


def _load_catalogue(cat):
    if cat == "bill":
        from . import bill
        CATALOGUES["bill"] = Catalogue(bill.PARAMS)
        return CATALOGUES["bill"]
    raise KeyError(cat)


def fit_from(pb, sp, y0, max_nfev):
    """Bounded least squares in the fit coordinates from y0. Returns (theta, chi2, y)."""
    y0 = np.clip(np.asarray(y0, float), sp.ylo, sp.yhi)
    if len(sp.free) == 0:
        th = sp.theta(y0)
        return th, pb.chi2(th), y0
    try:
        r = least_squares(lambda y: pb.residuals(sp.theta(y)), y0, bounds=(sp.ylo, sp.yhi), x_scale="jac",
                          max_nfev=max_nfev, diff_step=1e-4)
        y = r.x
    except Exception:                                       # pragma: no cover
        # a failed fit returns its start with chi2 = inf, so it is never kept as a best fit and shows plainly
        # where it is the only one (it used to return the start with the start's chi2, as if it were a fit)
        return sp.theta(y0), float("inf"), y0
    th = sp.theta(y)
    return th, pb.chi2(th), y


def _fit_job(args):
    pspec, sspec, y0, nfev = args
    pb = get_problem(pspec)
    sp = Space.from_spec(sspec)
    th, c, y = fit_from(pb, sp, y0, nfev)
    return th, c, y


def multistart(pspec, sp, starts, short=300, long=3000, n_polish=8, processes=None, extra=()):
    """Short fits of every start, the best n_polish polished; `extra` are additional starts that go
    straight to the polish (labelled seeds). Returns the best and the spread over starts."""
    t0 = time.time()
    jobs = [(pspec, sp.spec(), y, short) for y in starts]
    with Pool(processes or PROCESSES) as pool:
        r1 = pool.map(_fit_job, jobs) if jobs else []
        order = list(np.argsort([r[1] for r in r1])[:n_polish])
        r2 = pool.map(_fit_job, [(pspec, sp.spec(), r1[i][2], long) for i in order]
                      + [(pspec, sp.spec(), y, long) for y in extra])
    lab = [f"start {i}" for i in order] + [f"seed {i}" for i in range(len(extra))]
    best = int(np.argmin([r[1] for r in r2]))
    return dict(theta=r2[best][0], chi2=float(r2[best][1]), y=r2[best][2], from_=lab[best],
                stage1=sorted(float(r[1]) for r in r1), polished={l_: float(r[1]) for l_, r in zip(lab, r2)},
                polished_theta={l_: list(map(float, r[0])) for l_, r in zip(lab, r2)}, seconds=time.time() - t0)


# ------------------------------------------------------------------------------------------------
# Point fit over the tau_x intervals
# ------------------------------------------------------------------------------------------------
# chi2 is piecewise flat in the thresholds J* (which shear changes exceed it) and D_c (the record step
# at which D crosses it), so a gradient polish stops on a step. The grid polish refits all other
# parameters at each grid value of one threshold, then polishes all from the best grid point.
# Numerical setting of the optimiser, not a model input; the final free polish searches the whole range of
# model.PARAMS. Check of the grid range: the profiles (profiles.json, every other parameter refitted) leave
# delta chi2 < 4 only for J* in [2.66, 5.86] Pa and D_c in [0.275, 0.80], and exceed delta chi2 = 18 at 2.26 and
# 6.26 Pa and at D_c 0.225 and 0.90, all inside the grids below.
THRESHOLD_GRIDS = {"J_star": np.round(np.arange(2.0, 7.001, 0.1), 3), "D_c": np.round(np.arange(0.05, 0.951, 0.05), 3)}


def grid_polish(pspec, sp, theta, rounds=3, nfev=1500, processes=None, log=print):
    """Alternate grid refits over THRESHOLD_GRIDS and a free polish until chi2 improves by < 0.01."""
    pb = get_problem(pspec)
    th = np.asarray(theta, float)
    c = pb.chi2(th)
    hist = [float(c)]
    for _ in range(rounds):
        c_start = c
        for name, grid in THRESHOLD_GRIDS.items():
            if name not in sp.free:
                continue
            free = [n for n in sp.free if n != name]
            jobs = []
            for v in grid:
                base = th.copy()
                base[sp.c.idx[name]] = v
                spg = Space(free, base=base, bounds={n: [a, b] for n, a, b in zip(sp.free, sp.xlo, sp.xhi) if n != name},
                            cat=sp.cat)
                jobs.append((pspec, spg.spec(), spg.y(th), nfev))
            with Pool(processes or PROCESSES) as pool:
                res = pool.map(_fit_job, jobs)
            i = int(np.argmin([r[1] for r in res]))
            if res[i][1] < c - 1e-6:
                th, c = res[i][0], res[i][1]
        th2, c2, _ = fit_from(pb, sp, sp.y(th), 3000)
        if c2 < c:
            th, c = th2, c2
        hist.append(float(c))
        log(f"   grid polish: chi2 {c:.4f}")
        if c_start - c < 0.01:
            break
    return th, float(c), hist


def fit_point(pspec=None, n_starts=60, seed=1000, processes=None, seeds=(), log=print):
    """For each tau_x interval: n_starts fresh Latin-hypercube starts, the best 8 polished. Then each
    interval is polished once more from the best point of every other interval (cross-seeding), and
    from any `seeds` (thetas, labelled). Returns per-interval results and the best."""
    pspec = pspec or {}
    res = {}
    for lo, hi in M.TAU_X_INTERVALS:
        lab = f"{lo:g}-{hi:g}"
        sp = Space(M.FIT_NAMES, fixed=dict(tau_x=0.5 * (lo + hi)))
        r = multistart(pspec, sp, sp.lhs(n_starts, seed + int(10 * lo)), processes=processes)
        res[lab] = dict(fresh=r)
        log(f"tau_x {lab} Pa: fresh best chi2 {r['chi2']:.3f} (polished {sorted(np.round(list(r['polished'].values()), 2))}; "
            f"{r['seconds']:.0f} s)")
    for lab, d in res.items():
        lo, hi = map(float, lab.split("-"))
        sp = Space(M.FIT_NAMES, fixed=dict(tau_x=0.5 * (lo + hi)))
        ex = [sp.y(o["fresh"]["theta"]) for l2, o in res.items() if l2 != lab] + [sp.y(s) for s in seeds]
        r = multistart(pspec, sp, [], extra=ex, processes=processes)
        best = min((d["fresh"], r), key=lambda q: q["chi2"])
        d["cross_seeded"] = dict(chi2=r["chi2"], polished=r["polished"])
        thg, cg, hist = grid_polish(pspec, sp, best["theta"], processes=processes, log=log)
        d["grid_polish"] = dict(history=hist, thresholds={k: [float(v[0]), float(v[-1]), float(v[1] - v[0])]
                                                          for k, v in THRESHOLD_GRIDS.items()})
        d["best"] = dict(theta=list(map(float, thg)), chi2=float(cg),
                         from_=("fresh " if best is d["fresh"] else "cross-seed ") + best["from_"] + " + grid polish")
        log(f"tau_x {lab} Pa: cross-seeded {r['chi2']:.3f}; best before grid polish {best['chi2']:.3f}, after {cg:.3f}")
    lab = min(res, key=lambda l_: res[l_]["best"]["chi2"])
    return res, lab


# ------------------------------------------------------------------------------------------------
# Diagnostics at a point
# ------------------------------------------------------------------------------------------------
def scan(pb, theta, names=tuple(M.FIT_NAMES), rel=(-0.02, -0.01, 0.01, 0.02)):
    """chi2 change for relative changes of one parameter (no refit); lg_eps moves eps by the factor."""
    th0 = M.theta_vector(theta)
    c0 = pb.chi2(th0)
    out = {}
    for n in names:
        row = {}
        for e in rel:
            th = th0.copy()
            i = M.IDX[n]
            th[i] = th0[i] + np.log10(1 + e) if n == "lg_eps" else th0[i] * (1 + e)
            row[f"{e:+.0%}"] = pb.chi2(th) - c0
        out[n] = row
    return out


def p7_diagnostics(pb, theta):
    """Distances of the thresholds to the nearest protocol value, and the +-1 % / +-2 % scan."""
    p = M.as_dict(M.theta_vector(theta))
    ch = [r for r in pb.shear_changes(theta) if r["J"] > 0]
    Js = p["J_star"]
    near = sorted([dict(r, rel=(r["J"] - Js) / Js) for r in ch], key=lambda r: abs(r["rel"]))
    shears = np.unique(np.round(pb.shear[pb.shear > 0], 6))
    thr = {}
    for nm, val in (("L", p["L"]), ("L+Delta_g", p["L"] + p["Delta_g"])):
        i = int(np.argmin(np.abs(shears - val)))
        thr[nm] = dict(value=float(val), nearest_shear=float(shears[i]), rel=float(abs(shears[i] - val) / val))
    lo, hi = [iv for iv in M.TAU_X_INTERVALS if iv[0] < p["tau_x"] < iv[1]][0]
    thr["tau_x"] = dict(interval=[lo, hi], protocol_shears_inside=[float(s) for s in shears if lo < s < hi])
    sc = scan(pb, theta)
    mx1 = max(max(abs(r["-1%"]), abs(r["+1%"])) for r in sc.values())
    mx2 = max(max(abs(r["-2%"]), abs(r["+2%"])) for r in sc.values())
    return dict(J_star=dict(value=float(Js), nearest=near[:6], all_J=ch), thresholds=thr, scan=sc,
                max_abs_dchi2_1pct=float(mx1), max_abs_dchi2_2pct=float(mx2),
                argmax_1pct=max(sc, key=lambda n: max(abs(sc[n]["-1%"]), abs(sc[n]["+1%"]))),
                argmax_2pct=max(sc, key=lambda n: max(abs(sc[n]["-2%"]), abs(sc[n]["+2%"]))))


def residual_table(pb, theta):
    pred = pb.predict(theta)
    z = (pred - pb.y) / pb.s
    rows = [dict(protocol=o.protocol, time=o.time, quantity=o.quantity, value=o.value, sigma=float(o.sigma),
                 se=float(o.se), rho=float(o.rho), prediction=float(p_), z=float(zz), source=o.source, basis=o.basis)
            for o, p_, zz in zip(pb.obs, pred, z)]
    by = {}
    for r in rows:
        by[r["protocol"]] = by.get(r["protocol"], 0.0) + r["z"] ** 2
    return rows, by


def held_out(theta, draws=None, build=None):
    """Breath-figure test (Wu 2021 Fig. 5, never fitted): rms z and per-value z at the point; ensemble
    median and 5-95 % interval if draws are given."""
    pt = Problem("test", build=build)
    pred = pt.predict(theta)
    z = (pred - pt.y) / pt.s
    rows = [dict(protocol=o.protocol, time=o.time, quantity=o.quantity, value=o.value, sigma=float(o.sigma),
                 prediction=float(p_), z=float(zz)) for o, p_, zz in zip(pt.obs, pred, z)]
    out = dict(rows=rows, rms_z=float(np.sqrt(np.mean(z ** 2))))
    if draws is not None:
        ens = np.array([pt.predict(th) for th in draws])
        ze = (ens - pt.y) / pt.s
        for i, r in enumerate(rows):
            r["ensemble_p5_p50_p95"] = list(map(float, np.percentile(ens[:, i], [5, 50, 95])))
        rms = np.sqrt(np.mean(ze ** 2, axis=1))
        out["ensemble_rms_z_p5_p50_p95"] = list(map(float, np.percentile(rms, [5, 50, 95])))
    return out


def stats(c, n, k=N_K):
    """AIC and BIC of chi2 c with k parameters and n training values (n from the problem, not a constant)."""
    return dict(chi2=float(c), k=int(k), n=int(n), AIC=float(c + 2 * k), BIC=float(c + k * np.log(n)),
                ln_n=float(np.log(n)), reduced_chi2=float(c / (n - k)))


# ------------------------------------------------------------------------------------------------
# Convergence diagnostics (Vehtari et al. 2021)
# ------------------------------------------------------------------------------------------------
def _autocov(x):
    """Biased autocovariance of each row of x (chains, draws), by FFT."""
    n = x.shape[1]
    x = x - x.mean(axis=1, keepdims=True)
    f = np.fft.rfft(x, n=2 * n, axis=1)
    ac = np.fft.irfft(f * np.conj(f), axis=1)[:, :n]
    return ac / n


def ess(x):
    """Effective sample size of draws x (chains, draws): Geyer's initial monotone sequence on the
    multi-chain autocorrelation (Vehtari et al. 2021, Eqs. 10-12)."""
    x = np.asarray(x, float)
    m, n = x.shape
    if n < 4:
        return float("nan")
    acov = _autocov(x)
    mean_var = acov[:, 0].mean() * n / (n - 1.0)
    var_plus = mean_var * (n - 1.0) / n + (x.mean(axis=1).var(ddof=1) if m > 1 else 0.0)
    if var_plus <= 0:
        return float(m * n)
    rho = np.zeros(n)
    rho[0] = 1.0
    even, odd = 1.0, 1.0 - (mean_var - acov[:, 1].mean()) / var_plus
    rho[1] = odd
    t = 1
    while t < n - 3 and even + odd > 0.0:
        even = 1.0 - (mean_var - acov[:, t + 1].mean()) / var_plus
        odd = 1.0 - (mean_var - acov[:, t + 2].mean()) / var_plus
        if even + odd >= 0:
            rho[t + 1], rho[t + 2] = even, odd
        t += 2
    max_t = t - 2
    if even > 0:
        rho[max_t + 1] = even
    t = 1
    while t <= max_t - 2:
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = rho[t + 2] = (rho[t - 1] + rho[t]) / 2.0
        t += 2
    tau = -1.0 + 2.0 * rho[:max_t + 1].sum() + rho[max_t + 1:max_t + 2].sum()
    tau = max(tau, 1.0 / np.log10(m * n))
    return float(m * n / tau)


def _split(x):
    n = x.shape[1] // 2
    return np.concatenate([x[:, :n], x[:, -n:]], axis=0)


def _z(x):
    r = rankdata(x, method="average").reshape(x.shape)
    return ndtri((r - 0.375) / (x.size + 0.25))


def _rhat(x):
    m, n = x.shape
    w = x.var(axis=1, ddof=1).mean()
    b = n * x.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * w + b / n) / w)) if w > 0 else float("nan")


def rhat_rank(x):
    """Rank-normalised split R-hat: max of the bulk and the folded version (Vehtari et al. 2021)."""
    s = _split(np.asarray(x, float))
    bulk = _rhat(_z(s))
    fold = _rhat(_z(np.abs(s - np.median(s))))
    return max(bulk, fold)


def ess_bulk(x):
    return ess(_z(_split(np.asarray(x, float))))


def ess_tail(x):
    s = _split(np.asarray(x, float))
    q5, q95 = np.quantile(s, [0.05, 0.95])
    return min(ess((s <= q5).astype(float)), ess((s <= q95).astype(float)))


def diagnostics(chains, names):
    """chains (n_chains, n_draws, n_par) -> dict name -> (rank R-hat, bulk ESS, tail ESS)."""
    return {n: dict(rhat=rhat_rank(chains[:, :, i]), ess_bulk=ess_bulk(chains[:, :, i]),
                    ess_tail=ess_tail(chains[:, :, i])) for i, n in enumerate(names)}


# ------------------------------------------------------------------------------------------------
# Ensemble sampler (stretch and differential-evolution moves): first attempt, kept for reference
# ------------------------------------------------------------------------------------------------
def _logp(pb, sp, y, T):
    if np.any(y < sp.ylo) or np.any(y > sp.yhi):
        return -np.inf
    c = pb.chi2(sp.theta(y))
    return -0.5 * c / T if np.isfinite(c) else -np.inf


def _ensemble_block(args):
    """Advance one ensemble by n_steps sweeps, keeping every `thin`-th state. Each walker update is, with
    equal probability, a stretch move (a = 2; Goodman and Weare 2010) or a differential-evolution move
    (ter Braak, Stat. Comput. 16, 239 (2006); gamma = 2.38 / sqrt(2 d), and gamma = 1 with probability 0.1
    to jump between modes), both with partners from the other half of the ensemble (as in emcee). Both
    moves leave the target invariant, so their mixture does too."""
    pspec, sspec, T, Y, LP, rng, n_steps, thin = args
    pb = get_problem(pspec)
    sp = Space.from_spec(sspec)
    W, d = Y.shape
    a = 2.0
    g0 = 2.38 / np.sqrt(2.0 * d)
    keep, keep_lp = [], []
    n_acc = 0
    half = W // 2
    for step in range(n_steps):
        for s0, s1 in ((0, half), (half, W)):
            other = np.r_[np.arange(0, s0), np.arange(s1, W)]
            for k in range(s0, s1):
                if rng.random() < 0.5:
                    j = other[rng.integers(len(other))]
                    z = ((a - 1.0) * rng.random() + 1.0) ** 2 / a
                    yp = Y[j] + z * (Y[k] - Y[j])
                    log_q = (d - 1) * np.log(z)
                else:
                    j1, j2 = rng.choice(other, 2, replace=False)
                    gam = 1.0 if rng.random() < 0.1 else g0 * (1.0 + 0.1 * rng.normal())
                    yp = Y[k] + gam * (Y[j1] - Y[j2])
                    log_q = 0.0
                lp = _logp(pb, sp, yp, T)
                if np.log(rng.random()) < log_q + lp - LP[k]:
                    Y[k], LP[k] = yp, lp
                    n_acc += 1
        if (step + 1) % thin == 0:
            keep.append(Y.copy())
            keep_lp.append(LP.copy())
    return Y, LP, rng, np.array(keep), np.array(keep_lp), n_acc / (n_steps * W)


def laplace_cov(pb, sp, y, T):
    """T (J^T J)^-1 in the fit coordinates (Gauss-Newton), J the Jacobian of the residuals."""
    r0 = pb.residuals(sp.theta(y))
    Jm = np.zeros((len(r0), len(y)))
    for i in range(len(y)):
        h = 1e-4 * max(1.0, abs(y[i]))
        yp = y.copy()
        yp[i] = min(y[i] + h, sp.yhi[i]) if y[i] + h <= sp.yhi[i] else y[i] - h
        Jm[:, i] = (pb.residuals(sp.theta(yp)) - r0) / (yp[i] - y[i])
    return T * np.linalg.pinv(Jm.T @ Jm)


def sample(pspec, sp, y0, T, n_ens=3, walkers=48, block=1000, thin=10, max_steps=60000, min_steps=4000,
           rhat_max=1.01, ess_min=400, seed=7, init_scale=1.5, log=print, processes=3, init_profiles=None, dump=None,
           burn=5000, stuck_dlp=50.0):
    """Independent ensembles of the stretch-move sampler, run in blocks until every parameter has rank
    R-hat < rhat_max and bulk ESS >= ess_min over the second half of the run (each walker a chain), or
    max_steps. Starts: independent Gaussians around y0 (reflected into the bounds) whose SD is a quarter
    of the profile's delta chi2 < 4 range times sqrt(T) times init_scale (over-dispersed), or, without
    profiles, the Laplace covariance times init_scale^2. Burn-in: `burn` steps, after which every kept state
    is discarded; during it, after each block, a walker whose log-density is more than stuck_dlp below its
    ensemble's median (a walker stuck in a remote basin, chi2 more than 2 T stuck_dlp above the bulk) is
    replaced by a copy of a random walker of the bulk. Counting, max_steps and min_steps refer to the steps
    after burn-in. Returns the kept states and the diagnostics."""
    pb = get_problem(pspec)
    width = sp.yhi - sp.ylo
    if init_profiles:
        sd = np.zeros(len(sp.free))
        for i, n in enumerate(sp.free):
            if n not in init_profiles:
                sd[i] = width[i] / 50.0
                continue
            a, b = init_profiles[n]["range_dchi2_lt4"]
            if sp.il[i]:
                a, b = np.log10(a), np.log10(b)
            sd[i] = (b - a) / 4.0 * np.sqrt(T) if b > a else width[i] / 50.0
        cov = np.diag(sd ** 2)
    else:
        cov = laplace_cov(pb, sp, np.asarray(y0, float), T)
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    states = []
    for e in range(n_ens):
        rng = np.random.default_rng(seed + e)
        Y = np.empty((walkers, len(y0)))
        for w in range(walkers):
            while True:
                try:
                    v = rng.multivariate_normal(y0, init_scale ** 2 * cov, method="eigh")
                except Exception:                           # pragma: no cover
                    v = y0 + init_scale * sd * rng.normal(size=len(y0))
                v = np.where(v < sp.ylo, 2 * sp.ylo - v, v)
                v = np.where(v > sp.yhi, 2 * sp.yhi - v, v)
                v = np.clip(v, sp.ylo + 1e-9 * width, sp.yhi - 1e-9 * width)
                lp = _logp(pb, sp, v, T)
                if np.isfinite(lp):
                    break
            Y[w] = v
        LP = np.array([_logp(pb, sp, v, T) for v in Y])
        states.append([Y, LP, rng])
    kept = [[] for _ in range(n_ens)]
    kept_lp = [[] for _ in range(n_ens)]
    acc = []
    steps = 0
    hist = []
    replaced = []
    t0 = time.time()
    with Pool(min(processes, n_ens)) as pool:
        burned = 0
        while burned < burn:
            res = pool.map(_ensemble_block, [(pspec, sp.spec(), T, s[0], s[1], s[2], block, thin) for s in states])
            n_rep = 0
            for e, (Y, LP, rng, kp, klp, a) in enumerate(res):
                med = np.median(LP)
                bad = np.where(LP < med - stuck_dlp)[0]
                good = np.where(LP >= med - stuck_dlp)[0]
                for b_ in bad:
                    g_ = good[rng.integers(len(good))]
                    Y[b_], LP[b_] = Y[g_].copy(), LP[g_]
                n_rep += len(bad)
                states[e] = [Y, LP, rng]
            burned += block
            replaced.append(int(n_rep))
            log(f"   burn-in {burned} steps: {n_rep} stuck walkers replaced; lowest log-density "
                f"{min(s[1].min() for s in states):.1f}, median {np.median(np.concatenate([s[1] for s in states])):.1f}")
        while steps < max_steps:
            res = pool.map(_ensemble_block, [(pspec, sp.spec(), T, s[0], s[1], s[2], block, thin) for s in states])
            for e, (Y, LP, rng, kp, klp, a) in enumerate(res):
                states[e] = [Y, LP, rng]
                kept[e].append(kp)
                kept_lp[e].append(klp)
                acc.append(a)
            steps += block
            ch = np.concatenate([np.concatenate(k, axis=0).transpose(1, 0, 2) for k in kept], axis=0)
            if dump and (steps // block) % 10 == 0:
                np.savez_compressed(dump, chains=ch, lp=np.concatenate([np.concatenate(k, axis=0).T for k in kept_lp], axis=0),
                                    names=np.array(sp.free))
            n_keep = ch.shape[1]
            post = ch[:, n_keep // 2:, :]
            dg = diagnostics(post, sp.free)
            worst_r = max(v["rhat"] for v in dg.values())
            worst_e = min(v["ess_bulk"] for v in dg.values())
            hist.append(dict(steps=steps, max_rhat=worst_r, min_ess_bulk=worst_e,
                             argmax_rhat=max(dg, key=lambda n: dg[n]["rhat"]),
                             argmin_ess=min(dg, key=lambda n: dg[n]["ess_bulk"]),
                             mean_acceptance=float(np.mean(acc[-n_ens:])), seconds=time.time() - t0))
            log(f"   sampler {steps} steps: max R-hat {worst_r:.4f} ({hist[-1]['argmax_rhat']}), min bulk ESS "
                f"{worst_e:.0f} ({hist[-1]['argmin_ess']}), acceptance {hist[-1]['mean_acceptance']:.3f}, "
                f"{time.time() - t0:.0f} s")
            if steps >= min_steps and worst_r < rhat_max and worst_e >= ess_min:
                break
    ch = np.concatenate([np.concatenate(k, axis=0).transpose(1, 0, 2) for k in kept], axis=0)
    lp = np.concatenate([np.concatenate(k, axis=0).T for k in kept_lp], axis=0)
    n_keep = ch.shape[1]
    post, post_lp = ch[:, n_keep // 2:, :], lp[:, n_keep // 2:]
    dg = diagnostics(post, sp.free)
    converged = all(v["rhat"] < rhat_max and v["ess_bulk"] >= ess_min for v in dg.values())
    return dict(post=post, post_lp=post_lp, diagnostics=dg, converged=bool(converged), history=hist,
                steps=steps, walkers=walkers, ensembles=n_ens, thin=thin, laplace_sd=sd.tolist(),
                acceptance=float(np.mean(acc[-n_ens:])), init_scale=init_scale, burn=burn,
                replaced_during_burn_in=replaced, stuck_dlp=stuck_dlp)


# ------------------------------------------------------------------------------------------------
# Adaptive Metropolis: independent chains (the sampler used for the ensemble)
# ------------------------------------------------------------------------------------------------
def _am_chain(args):
    """Advance one chain by n_steps random-walk Metropolis steps with proposal N(0, lam 2.38^2/d C).
    adapt=True (burn-in): C is re-estimated every 1000 steps from the chain's states after the first
    quarter of the burn-in seen so far, and log lam follows a Robbins-Monro step towards acceptance
    0.234 (Haario, Saksman and Tamminen, Bernoulli 7, 223 (2001); Andrieu and Thoms, Stat. Comput. 18,
    343 (2008), Algorithm 4). adapt=False: C and lam fixed, an ordinary Metropolis chain."""
    pspec, sspec, T, y, lp, rng, n_steps, thin, C, lam, adapt, hist, n_adapt = args
    pb = get_problem(pspec)
    sp = Space.from_spec(sspec)
    d = len(y)
    sd = 2.38 / np.sqrt(d)
    keep, keep_lp = [], []
    n_acc = 0
    acc_sub = 0
    eye = 1e-10 * np.eye(d)
    Lc = np.linalg.cholesky(lam * sd ** 2 * C + eye)
    for t in range(n_steps):
        yp = y + Lc @ rng.normal(size=d)
        lpp = _logp(pb, sp, yp, T)
        if np.log(rng.random()) < lpp - lp:
            y, lp = yp, lpp
            n_acc += 1
            acc_sub += 1
        if adapt:
            hist.append(y.copy())
            if (t + 1) % 1000 == 0:
                n_adapt += 1
                lam *= np.exp((acc_sub / 1000.0 - 0.234) / np.sqrt(n_adapt))
                acc_sub = 0
                h = np.array(hist[len(hist) // 4:])
                if len(h) > 5 * d:
                    C = np.cov(h.T)
                Lc = np.linalg.cholesky(lam * sd ** 2 * C + eye)
        if (t + 1) % thin == 0:
            keep.append(y.copy())
            keep_lp.append(lp)
    return y, lp, rng, np.array(keep), np.array(keep_lp), n_acc / n_steps, C, lam, hist, n_adapt


def sample_am(pspec, sp, y0, T, n_chains=6, burn=200000, burn_segments=4, block=100000, thin=50,
              max_steps=4000000, rhat_max=1.01, ess_min=400, seed=11, init_scale=1.5, init_profiles=None,
              stuck_dlp=50.0, processes=None, dump=None, log=print):
    """Independent adaptive-Metropolis chains. Starts: over-dispersed, as in `sample` (independent
    Gaussians around y0 with SD = init_scale sqrt(T) x a quarter of the profile's delta chi2 < 4 width,
    reflected into the bounds). Burn-in: `burn` steps per chain with adaptation, in `burn_segments`
    segments; after a segment, a chain whose log-density is more than stuck_dlp below the median of the
    chains is restarted from the state of a random other chain. Then the proposals are frozen and the
    chains run in blocks of `block` steps until every parameter has rank-normalised split R-hat <
    rhat_max and bulk ESS >= ess_min over all post-burn-in states, or max_steps."""
    pb = get_problem(pspec)
    d = len(y0)
    width = sp.yhi - sp.ylo
    sd = np.zeros(d)
    for i, n in enumerate(sp.free):
        if init_profiles and n in init_profiles:
            a, b = init_profiles[n]["range_dchi2_lt4"]
            if sp.il[i]:
                a, b = np.log10(a), np.log10(b)
            sd[i] = (b - a) / 4.0 * np.sqrt(T) if b > a else width[i] / 50.0
        else:
            sd[i] = width[i] / 50.0
    C0 = np.diag(sd ** 2)
    chains = []
    for c in range(n_chains):
        rng = np.random.default_rng(seed + c)
        while True:
            v = y0 + init_scale * sd * rng.normal(size=d)
            v = np.where(v < sp.ylo, 2 * sp.ylo - v, v)
            v = np.where(v > sp.yhi, 2 * sp.yhi - v, v)
            v = np.clip(v, sp.ylo + 1e-9 * width, sp.yhi - 1e-9 * width)
            lp = _logp(pb, sp, v, T)
            if np.isfinite(lp):
                break
        chains.append(dict(y=v, lp=lp, rng=rng, C=C0.copy(), lam=1.0, hist=[], n_adapt=0, start=v.copy()))
    t0 = time.time()
    restarts = []
    with Pool(min(processes or PROCESSES, n_chains)) as pool:
        seg = burn // burn_segments
        for k in range(burn_segments):
            res = pool.map(_am_chain, [(pspec, sp.spec(), T, c["y"], c["lp"], c["rng"], seg, thin, c["C"], c["lam"], True,
                                        c["hist"], c["n_adapt"]) for c in chains], chunksize=1)
            for c, r in zip(chains, res):
                c.update(y=r[0], lp=r[1], rng=r[2], C=r[6], lam=r[7], hist=r[8], n_adapt=r[9], acc=r[5])
            lps = np.array([c["lp"] for c in chains])
            med = np.median(lps)
            n_rs = 0
            for i, c in enumerate(chains):
                if c["lp"] < med - stuck_dlp:
                    j = int(c["rng"].choice([q for q in range(n_chains) if lps[q] >= med - stuck_dlp]))
                    c.update(y=chains[j]["y"].copy(), lp=chains[j]["lp"], C=chains[j]["C"].copy(), lam=chains[j]["lam"],
                             hist=list(chains[j]["hist"]))
                    n_rs += 1
            restarts.append(n_rs)
            log(f"   AM burn-in {(k + 1) * seg} steps: acceptance {[round(c['acc'], 3) for c in chains]}, log-density "
                f"{np.round(lps, 1).tolist()}, restarted {n_rs}, {time.time() - t0:.0f} s")
        for c in chains:
            c["hist"] = []
        kept = [[] for _ in range(n_chains)]
        kept_lp = [[] for _ in range(n_chains)]
        steps = 0
        hist = []
        while steps < max_steps:
            res = pool.map(_am_chain, [(pspec, sp.spec(), T, c["y"], c["lp"], c["rng"], block, thin, c["C"], c["lam"], False,
                                        [], 0) for c in chains], chunksize=1)
            for i, (c, r) in enumerate(zip(chains, res)):
                c.update(y=r[0], lp=r[1], rng=r[2], acc=r[5])
                kept[i].append(r[3])
                kept_lp[i].append(r[4])
            steps += block
            ch = np.array([np.concatenate(k, axis=0) for k in kept])
            if dump:
                np.savez_compressed(dump, chains=ch, lp=np.array([np.concatenate(k) for k in kept_lp]), names=np.array(sp.free))
            dg = diagnostics(ch, sp.free)
            worst_r = max(v["rhat"] for v in dg.values())
            worst_e = min(v["ess_bulk"] for v in dg.values())
            hist.append(dict(steps=steps, max_rhat=worst_r, min_ess_bulk=worst_e,
                             argmax_rhat=max(dg, key=lambda n: dg[n]["rhat"]),
                             argmin_ess=min(dg, key=lambda n: dg[n]["ess_bulk"]),
                             acceptance=[float(c["acc"]) for c in chains], seconds=time.time() - t0))
            log(f"   AM {steps} steps per chain: max R-hat {worst_r:.4f} ({hist[-1]['argmax_rhat']}), min bulk ESS "
                f"{worst_e:.0f} ({hist[-1]['argmin_ess']}), acceptance {np.round(hist[-1]['acceptance'], 3).tolist()}, "
                f"{time.time() - t0:.0f} s")
            if worst_r < rhat_max and worst_e >= ess_min:
                break
    ch = np.array([np.concatenate(k, axis=0) for k in kept])
    lp = np.array([np.concatenate(k) for k in kept_lp])
    dg = diagnostics(ch, sp.free)
    converged = all(v["rhat"] < rhat_max and v["ess_bulk"] >= ess_min for v in dg.values())
    return dict(post=ch, post_lp=lp, diagnostics=dg, converged=bool(converged), history=hist, steps=steps,
                chains=n_chains, burn=burn, burn_restarts=restarts, thin=thin, stuck_dlp=stuck_dlp,
                lam=[float(c["lam"]) for c in chains], acceptance=[float(c["acc"]) for c in chains],
                init_sd=sd.tolist(), init_scale=init_scale)


# ------------------------------------------------------------------------------------------------
# Fit tests
# ------------------------------------------------------------------------------------------------
# Groups of protocols refitted without and then predicted (selection, step 4)
LEAVE_OUT = {
    "gradual drop (Fig. S5)": ("stef22_gradual",),
    "abrupt drop (Fig. 4k,l)": ("stef22_8_to_1.4",),
    "abrupt rise from aligned (Fig. 4g,h)": ("stef22_1.4_to_8",),
    "PP1 during the drop (Fig. 4l)": ("stef22_8_to_1.4_pp1",),
    "drop after 8 Pa, flat (Wu Fig. 5)": ("wu21_fig5_flat",),
    "perpendicular gratings at 10 Pa": ("rob14_coc_perp_10",),
}


def leave_out(theta_best, n_fresh=40, seed=31000, processes=None, log=print):
    """For each group: refit without it from n_fresh fresh Latin-hypercube starts (never seeded from the
    all-data fit), predict it; converged if the retained chi2 is within 0.05 of the all-data optimum's
    chi2 on the same data. A refit seeded from the all-data optimum is added as a labelled check."""
    th_b = M.theta_vector(theta_best)
    pa = Problem("train")
    za = pa.z(th_b)
    prot = np.array([o.protocol for o in pa.obs])
    out = {}
    for g, (name, protos) in enumerate(LEAVE_OUT.items()):
        t0 = time.time()
        msk = np.isin(prot, protos)
        target = float(np.sum(za[~msk] ** 2))
        pspec = dict(exclude=list(protos))
        sp = Space(M.FIT_NAMES, fixed=dict(tau_x=th_b[M.IDX["tau_x"]]))
        r = multistart(pspec, sp, sp.lhs(n_fresh, seed + g), n_polish=6, processes=processes)
        th, cl, _ = grid_polish(pspec, sp, r["theta"], rounds=2, processes=processes, log=lambda *a: None)
        pr = get_problem(pspec)
        zl = pa.z(th)[msk]
        thS, cS, _ = fit_from(pr, sp, sp.y(th_b), 3000)
        zS = pa.z(thS)[msk]
        out[name] = dict(protocols=list(protos), n_values=int(msk.sum()), n_fresh=n_fresh, target=target,
                         retained_refit=cl, converged=bool(cl <= target + 0.05), rms_z=float(np.sqrt(np.mean(zl ** 2))),
                         passed=bool(np.sqrt(np.mean(zl ** 2)) <= 2.0), z=zl.tolist(),
                         all_data_fit_rms_z=float(np.sqrt(np.mean(za[msk] ** 2))),
                         stage1=r["stage1"], polished=sorted(r["polished"].values()), before_grid_polish=r["chi2"],
                         theta=list(map(float, th)),
                         seeded_check=dict(label="refit seeded from the all-data optimum (convergence check only)",
                                           retained_refit=cS, converged=bool(cS <= target + 0.05),
                                           rms_z=float(np.sqrt(np.mean(zS ** 2)))),
                         seconds=time.time() - t0)
        d = out[name]
        log(f"leave-out {name}: retained {cl:.2f} vs target {target:.2f} ({'conv' if d['converged'] else 'NOT conv'}); "
            f"left-out rms z {d['rms_z']:.2f} ({'pass' if d['passed'] else 'FAIL'}); seeded check {cS:.2f}, rms "
            f"{d['seeded_check']['rms_z']:.2f}; {d['seconds']:.0f} s")
    return out


# Exact likelihood ridge of the model: when t_J is shorter than a sub-step the fast collapse acts at the shear change
# only, and the fraction it removes depends on the exposure k_f t_J ln(J / J*), i.e. on the product k_f t_J (checked:
# moving posterior states along k_f t_J = const by a factor 100 changes chi2 by <= 0.09). A local refit cannot find
# that ridge from the previous profile point, so the profiles of k_f and t_J are also started from the optimum moved
# along it (the partner scaled by (value / optimum)^exponent, clipped to its bounds).
PROFILE_RIDGES = {"k_f": ("t_J", -1.0), "t_J": ("k_f", -1.0)}


def _profile_param(args):
    """Whole 1-D refit profile of one parameter (one worker): steps outward on each side in the fit
    coordinate, each point refitted from the previous point, from the optimum and, for the parameters of
    PROFILE_RIDGES, from the optimum moved along the ridge (best kept), until delta chi2 > 4 at two points,
    the bound is reached, or max_points per side."""
    pspec, sspec, name, theta_opt, c_opt, step, max_points, nfev = args
    pb = get_problem(pspec)
    sp = Space.from_spec(sspec)
    i_free = sp.free.index(name)
    y_opt = sp.y(theta_opt)
    free = [n for n in sp.free if n != name]
    bnds = {n: sspec["bounds"][n] for n in free}
    rows = []
    for side in (-1, 1):
        prev = np.delete(y_opt, i_free)
        n_over = 0
        for k in range(1, max_points + 1):
            dv = step * (k if k <= 4 else 4 + 2 * (k - 4))
            val = y_opt[i_free] + side * dv
            lim = sp.ylo[i_free] if side < 0 else sp.yhi[i_free]
            at_bound = (val <= lim) if side < 0 else (val >= lim)
            if at_bound:
                val = lim
            base = sp.theta(y_opt)
            base[sp.c.idx[name]] = 10.0 ** val if sp.il[i_free] else val
            spf = Space(free, base=base, bounds=bnds)
            starts = [prev, np.delete(y_opt, i_free)]
            if name in PROFILE_RIDGES and PROFILE_RIDGES[name][0] in free:
                partner, expo = PROFILE_RIDGES[name]
                th_r = sp.theta(y_opt)
                ratio = base[sp.c.idx[name]] / th_r[sp.c.idx[name]]
                th_r[sp.c.idx[partner]] *= ratio ** expo
                th_r[sp.c.idx[name]] = base[sp.c.idx[name]]
                starts.append(spf.y(th_r))
            best = None
            for ys in starts:
                th, c, y = fit_from(pb, spf, ys, nfev)
                if best is None or c < best[1]:
                    best = (th, c, y)
            th, c, y = best
            rows.append(dict(y=float(val), value=float(10 ** val if sp.il[i_free] else val), chi2=float(c),
                             dchi2=float(c - c_opt), theta=list(map(float, th))))
            prev = y
            n_over = n_over + 1 if c - c_opt > 4 else n_over
            if at_bound or n_over >= 2:
                break
    rows.sort(key=lambda r: r["y"])
    return name, rows


# Extra profile values, refitted after the stepped profile: the stepped profile of t_J (half its Laplace SD per step)
# covers only about 2-4.4 h, and the k_f t_J ridge (PROFILE_RIDGES) makes both profiles flat towards the search
# limit of k_f. t_J is therefore profiled over its whole range [0, 48] h (dense near 0, where the ridge starts), and
# k_f up to its search limit (24 /h). Each value is refitted from the optimum, the two nearest stepped points and the
# optimum moved along the ridge; the best is kept.
PROFILE_EXTENSIONS = {
    "t_J": (0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 4.75, 5.0, 5.5, 6.0,
            7.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0, 40.0, 48.0),
    "k_f": (4.0, 8.0, 12.0, 16.0, 20.0, 24.0),
    # the plateau below the closed edge of the f_coc profile, down to its search limit (see the f_coc bound reason)
    "f_coc": (0.1, 0.08, 0.05, 0.02, 0.01, 0.003, 0.001),
}


def _profile_point(args):
    """One extension value of a profile: refit from the optimum, the two nearest stepped points and (for the
    parameters of PROFILE_RIDGES) the optimum moved along the ridge; the best is kept."""
    pspec, sspec, name, theta_opt, c_opt, value, near, nfev = args
    pb = get_problem(pspec)
    sp = Space.from_spec(sspec)
    i_free = sp.free.index(name)
    free = [n for n in sp.free if n != name]
    bnds = {n: sspec["bounds"][n] for n in free}
    th_opt = np.asarray(theta_opt, float)
    starts = [th_opt.copy()] + [np.asarray(t, float) for t in near]
    if name in PROFILE_RIDGES and PROFILE_RIDGES[name][0] in free:
        partner, expo = PROFILE_RIDGES[name]
        tr = th_opt.copy()
        tr[sp.c.idx[partner]] *= (value / th_opt[sp.c.idx[name]]) ** expo
        starts.append(tr)
    best = None
    for s0 in starts:
        base = s0.copy()
        base[sp.c.idx[name]] = value
        spf = Space(free, base=base, bounds=bnds)
        th, c, _ = fit_from(pb, spf, spf.y(base), nfev)
        if best is None or c < best[1]:
            best = (th, c)
    y = float(np.log10(value)) if sp.il[i_free] else float(value)
    return name, dict(y=y, value=float(value), chi2=float(best[1]), dchi2=float(best[1] - c_opt),
                      theta=list(map(float, best[0])), extension=True)


def _side_status(name, rows, kf_hi):
    """'open' (no point with delta chi2 > 4 on that side), 'closed', or limited by the k_f search limit when every
    point with delta chi2 > 4 has k_f at that limit (then the rise comes from the limit, not from the data)."""
    over = [r for r in rows if r["dchi2"] > 4]
    if not over:
        return "open"
    if name != "k_f" and all(abs(r["theta"][M.IDX["k_f"]] - kf_hi) < 1e-6 * kf_hi for r in over):
        return f"limited by the k_f search limit ({kf_hi:g} /h): every point with delta chi2 > 4 has k_f at it"
    return "closed"


def profiles(pspec, sp, theta_opt, steps, max_points=12, nfev=1500, processes=None, extensions=None):
    """1-D refit profiles of the parameters in `steps` (name -> step in the fit coordinate), then the extension
    values (`extensions`, default PROFILE_EXTENSIONS) of the parameters profiled. Status of each side:
    _side_status; closed_low / closed_high are True only for 'closed'."""
    extensions = PROFILE_EXTENSIONS if extensions is None else extensions
    c_opt = get_problem(pspec).chi2(theta_opt)
    jobs = [(pspec, sp.spec(), n, list(map(float, theta_opt)), c_opt, st, max_points, nfev) for n, st in steps.items()]
    with Pool(processes or PROCESSES) as pool:
        stepped = dict(pool.map(_profile_param, jobs, chunksize=1))
        ext_jobs = []
        for name, values in extensions.items():
            if name not in stepped:
                continue
            for v in values:
                near = sorted(stepped[name], key=lambda r: abs(r["value"] - v))[:2]
                ext_jobs.append((pspec, sp.spec(), name, list(map(float, theta_opt)), c_opt, float(v),
                                 [r["theta"] for r in near], nfev))
        ext = pool.map(_profile_point, ext_jobs, chunksize=1)
    for name, row in ext:
        rows = stepped[name]
        same = [r for r in rows if abs(r["value"] - row["value"]) <= 1e-9 * max(1.0, abs(row["value"]))]
        if same:                                   # a value already on the stepped grid: keep the lower chi2
            if row["chi2"] < same[0]["chi2"]:
                rows[rows.index(same[0])] = row
        else:
            rows.append(row)
    kf_hi = float(sp.xhi[sp.free.index("k_f")]) if "k_f" in sp.free else float(M.PARAMS["k_f"].hi)
    out = {}
    for name, rows in stepped.items():
        rows.sort(key=lambda r: r["y"])
        i = sp.free.index(name)
        y_opt = sp.y(theta_opt)[i]
        inside = [r["y"] for r in rows if r["dchi2"] < 4] + [y_opt]
        lo_rows = [r for r in rows if r["y"] < y_opt]
        hi_rows = [r for r in rows if r["y"] > y_opt]
        # crossing of delta chi2 = 4 by linear interpolation between the last point inside and the first outside
        cross = []
        for side_rows in (sorted(lo_rows, key=lambda r: -r["y"]), sorted(hi_rows, key=lambda r: r["y"])):
            prev_y, prev_d, yc = y_opt, 0.0, None
            for r in side_rows:
                if r["dchi2"] > 4:
                    yc = prev_y + (4 - prev_d) / (r["dchi2"] - prev_d) * (r["y"] - prev_y)
                    break
                prev_y, prev_d = r["y"], r["dchi2"]
            cross.append(yc)
        tr = (lambda v: None if v is None else float(10 ** v if sp.il[i] else v))
        st_lo, st_hi = _side_status(name, lo_rows, kf_hi), _side_status(name, hi_rows, kf_hi)
        out[name] = dict(opt=float(theta_opt[sp.c.idx[name]]), coordinate="log10" if sp.il[i] else "value", step=steps[name],
                         rows=rows, range_dchi2_lt4=[float(10 ** min(inside) if sp.il[i] else min(inside)),
                                                     float(10 ** max(inside) if sp.il[i] else max(inside))],
                         crossing_dchi2_4=[tr(cross[0]), tr(cross[1])],
                         closed_low=st_lo == "closed", closed_high=st_hi == "closed", status_low=st_lo, status_high=st_hi,
                         min_dchi2=float(min(r["dchi2"] for r in rows)),
                         extension_values=list(extensions.get(name, ())))
    return out


# ------------------------------------------------------------------------------------------------
# Pipeline: python -m conditioning.calibrate STAGE [STAGE ...]   (results/conditioning/*.json)
# ------------------------------------------------------------------------------------------------
# Output directory: results/conditioning, or $CONDITIONING_OUT (run_all --out sets both)
OUT = Path(os.environ.get("CONDITIONING_OUT") or Path(__file__).resolve().parents[1] / "results" / "conditioning")
SIGMA_RULE = ("sigma = sqrt(SE^2 + rho^2): SE the standard error of the published value from the dispersion and count "
              "the source gives (SEM as is; SD / sqrt(count); box median 1.2533 (IQR/1.349)/sqrt(n); ratios by "
              "first-order propagation); rho the reading resolution (one pixel of the figure, or half the last printed "
              "digit). The live trace (Stefopoulos 2022 Fig. S5a) gets the pooled between-experiment SD of the same "
              "paper with n' = 1, times sqrt(18/n_eff). No floors, caps or multipliers.")


def _read(name):
    p = OUT / name
    return json.load(open(p)) if p.exists() else {}


def _work():
    """Intermediate files (the post-burn-in chains of the ensemble, read by stage_bounds): OUT/_work, or
    $CONDITIONING_WORK. Not results; git-ignored."""
    w = Path(os.environ.get("CONDITIONING_WORK") or OUT / "_work")
    w.mkdir(parents=True, exist_ok=True)
    return w


def _write(name, d):
    """Write atomically (a reader in another process never sees a partial file)."""
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (name + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(d, fh, indent=1, default=float)
    os.replace(tmp, OUT / name)


def _tdict(th):
    return dict(zip(M.NAMES, map(float, M.theta_vector(th))))


def _theta(d):
    return M.theta_vector(d)


def param_table():
    return {n: dict(symbol=p.symbol, unit=p.unit, meaning=p.meaning, lo=p.lo, hi=p.hi, lo_reason=p.lo_reason,
                    hi_reason=p.hi_reason, prior=("uniform in log10" if p.scale == "log10" else "uniform in the value"),
                    prior_reason=p.scale_reason, start=list(p.start), start_kind=p.start_kind) for n, p in M.PARAMS.items()}


def model_block():
    """calibration.json 'model': names, the parameter table (bounds and the reason for each), intervals, k, numerics."""
    return dict(names=M.NAMES, parameters=param_table(), tau_x_intervals=[list(iv) for iv in M.TAU_X_INTERVALS],
                k_counts="19 continuous parameters + the tau_x interval + 2 rules ((1 - M) damage rule, PP1 rule)",
                record_h=M.DT, substeps=M.M_SUB,
                breath_figure_order_factor=dict(
                    value=M.SURFACES["silicone_bf"].order,
                    rule="(45 - 31) / (45 - 21): mean angles on breath figures and flat after 12 h at 1.4 Pa and flow "
                         "reversal, Wu 2021 Fig. 4e (observations.WU_FIG4E)"),
                table_written_by="stage_point, and again by stage_bounds (the bound reasons cite its checks)")


def stage_point(n_starts=120, log=print):
    cal = {}                    # a new calibration.json (the previous model's file is replaced)
    res, lab = fit_point(n_starts=n_starts, log=log)
    th = _theta(res[lab]["best"]["theta"])
    pb = Problem()
    c = pb.chi2(th)
    T = max(1.0, c / (len(pb.y) - N_K))
    spread = {}
    for l_, d in res.items():
        f = d["fresh"]
        st = np.array(f["stage1"])
        best = d["best"]["chi2"]
        spread[l_] = dict(best_chi2=best, from_=d["best"]["from_"], fresh_best=f["chi2"],
                          cross_seeded=d["cross_seeded"]["chi2"], n_starts=len(st),
                          stage1_quantiles_5_25_50=list(map(float, np.percentile(st, [5, 25, 50]))),
                          stage1_min=float(st.min()), polished=sorted(f["polished"].values()),
                          polished_within_0p1=int(sum(v <= best + 0.1 for v in f["polished"].values())),
                          polished_within_1=int(sum(v <= best + 1 for v in f["polished"].values())),
                          stage1_within_1=int(np.sum(st <= best + 1)), stage1_within_10=int(np.sum(st <= best + 10)),
                          grid_polish=d.get("grid_polish"),
                          theta=_tdict(d["best"]["theta"]))
    cal.update(dict(
        model=model_block(),
        observations=dict(sigma_rule=SIGMA_RULE, n_train=len(pb.y), assumed_durations=O.ASSUMED_DURATIONS,
                          trace_neff=O.TRACE_NEFF),
        point=dict(theta=_tdict(th), interval=lab, **stats(c, len(pb.y)), temperature=T,
                   temperature_rule="T = max(1, chi2_min / (n - k)) (Birge ratio; R. T. Birge, Phys. Rev. 40, 207 (1932))",
                   intervals={l_: dict(chi2=d["best"]["chi2"], dchi2=d["best"]["chi2"] - c) for l_, d in res.items()},
                   multistart=spread)))
    _write("calibration.json", cal)
    log(f"point: interval {lab} Pa, chi2 {c:.3f}, T {T:.4f}")
    return cal


def stage_tests(log=print):
    """Residuals, per-protocol chi2, sub-steps, P7, held-out and the trace's n_eff at the point."""
    cal = _read("calibration.json")
    th = _theta(cal["point"]["theta"])
    pb = Problem()
    rows, by = residual_table(pb, th)
    sub = {}
    base = pb.predict(th)
    for m in (1, 2, 4, 8, 32):
        p_m = Problem(m=m)
        pr = p_m.predict(th)
        sub[str(m)] = dict(chi2=p_m.chi2(th), max_abs_change_vs_m2_in_sigma=float(np.max(np.abs(pr - base) / pb.s)))
    msk = np.array([o.protocol == "stef22_gradual" and o.quantity == "angle" for o in pb.obs])
    neff, r1 = O.trace_neff((pb.predict(th) - pb.y)[msk])
    p7 = p7_diagnostics(pb, th)
    sp = Space([n for n in M.FIT_NAMES if n != "J_star"], base=th)
    p7["J_star_refit"] = {}
    for e in (-0.03, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.03):
        sp.base[M.IDX["J_star"]] = th[M.IDX["J_star"]] * (1 + e)
        _, cJ, _ = fit_from(pb, sp, sp.y(th), 2000)
        p7["J_star_refit"][f"{e:+.1%}"] = cJ - pb.chi2(th)
    near_J = abs(p7["J_star"]["nearest"][0]["rel"]) if p7["J_star"]["nearest"] else 1.0
    near_L = min(v["rel"] for k_, v in p7["thresholds"].items() if k_ in ("L", "L+Delta_g"))
    jump = max(abs(p7["J_star_refit"]["-1.0%"]), abs(p7["J_star_refit"]["+1.0%"]))
    p7["knife_edge"] = dict(
        rule="a threshold (J*, L, L + Delta_g) within 1 % of the nearest protocol value it is compared with, or a "
             "change of chi2 by more than 1 when J* moves by 1 % with all other parameters refitted",
        nearest_rel_J_star=near_J, nearest_rel_limits=near_L, J_star_refit_max_abs_1pct=jump,
        flagged=bool(near_J < 0.01 or near_L < 0.01 or jump > 1.0),
        sharp_parameters_1pct_no_refit={n: r for n, r in p7["scan"].items() if max(abs(r["-1%"]), abs(r["+1%"])) > 1})
    cal.update(dict(residuals=rows, chi2_by_protocol=by, substeps=sub, p7=p7,
                    held_out_point=held_out(th),
                    trace_neff_at_this_fit=dict(n_eff=neff, r1=r1, note="diagnostic only; sigma uses observations.TRACE_NEFF")))
    _write("calibration.json", cal)
    log(f"tests: sub-steps {[round(v['chi2'], 3) for v in sub.values()]}; held-out rms {cal['held_out_point']['rms_z']:.2f}; "
        f"P7 max 1% {cal['p7']['max_abs_dchi2_1pct']:.2f} 2% {cal['p7']['max_abs_dchi2_2pct']:.2f}; trace n_eff {neff:.2f}")


def stage_ridge(kappas=(1e4, 1e5, 1e6, 1e7, 1e8, 1e9), log=print):
    """kappa fixed at each value, the others refitted (continuation): chi2, held-out, onset time and the
    time of half-ordering on flat silicone at 1.4 Pa, against the 2-h observations."""
    cal = _read("calibration.json")
    th0 = _theta(cal["point"]["theta"])
    pb = Problem()
    free = [n for n in M.FIT_NAMES if n != "kappa"]
    rows = {}
    prev = th0.copy()
    for kap in kappas:
        starts = []
        for src in (th0, prev):
            s0 = src.copy()
            s0[M.IDX["k_a"]] = src[M.IDX["k_a"]] * src[M.IDX["kappa"]] / kap
            s0[M.IDX["kappa"]] = kap
            starts.append(s0)
        best = None
        for s0 in starts:
            sp = Space(free, base=s0)
            r = fit_from(pb, sp, sp.y(s0), 4000)
            if best is None or r[1] < best[1]:
                best = r
        th, c, _ = best
        prev = th
        p = M.as_dict(th)
        tt = np.arange(0, 8 + 1e-9, M.DT)
        o14 = M.simulate_one(np.full(len(tt), 1.4), th, m=32)
        o8 = M.simulate_one(np.full(len(tt), 8.0), th, m=32)
        # half-ordering time from the exact logistic at full drive on silicone (N = 1, u0 = 0)
        a, b = p["k_a"] * kap, 1.0 / kap
        K = 1.0 + b
        t_half = float(np.log((0.5 + b) * (K - b) / (b * (K - 0.5 - b))) / (a * K))
        k2 = int(round(2.0 / M.DT))
        rows[f"{kap:g}"] = dict(chi2=c, dchi2=c - cal["point"]["chi2"], k_a=p["k_a"], rate_k_a_kappa=p["k_a"] * kap,
                                onset_h=float(np.log(kap) / (p["k_a"] * kap)), t_half_1p4Pa_h=t_half,
                                transition_width_h=float(1.0 / (p["k_a"] * kap)),
                                A_at_2h_1p4Pa=float(o14["A"][k2]), angle_2h_1p4Pa=float(o14["angle"][k2]),
                                angle_2h_8Pa=float(o8["angle"][k2]), heldout_rms_z=held_out(th)["rms_z"],
                                theta=_tdict(th))
        log(f"kappa {kap:8.0e}: chi2 {c:.3f} onset {rows[f'{kap:g}']['onset_h']:.3f} h, t_half {t_half:.3f} h, width "
            f"{1 / (p['k_a'] * kap) * 60:.1f} min, A(2h,1.4Pa) {o14['A'][k2]:.3f}, held-out {rows[f'{kap:g}']['heldout_rms_z']:.2f}")
    cal["kappa_ridge"] = rows
    _write("calibration.json", cal)


def stage_profiles(names=None, max_points=16, log=print):
    cal = _read("calibration.json")
    th = _theta(cal["point"]["theta"])
    pb = Problem()
    sp = Space(M.FIT_NAMES, base=th)
    cov = laplace_cov(pb, sp, sp.y(th), 1.0)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    width = sp.yhi - sp.ylo
    # step: half the Laplace SD at T = 1 (kept within width/5000 .. width/10); the thresholds, whose chi2 is
    # piecewise flat (Laplace SD meaningless), get fixed steps: J* 0.1 Pa, D_c 0.025
    fixed_steps = dict(J_star=0.1, D_c=0.025)
    steps = {n: float(fixed_steps.get(n, 0.5 * np.clip(sd[i], width[i] / 5000, width[i] / 10)))
             for i, n in enumerate(sp.free) if n != "kappa" and (names is None or n in names)}
    t0 = time.time()
    prof = profiles({}, sp, th, steps, max_points=max_points)
    if names is not None:                   # a partial rerun replaces only the named profiles
        old = _read("profiles.json").get("profiles", {})
        prof = {**old, **prof}
    out = dict(base_chi2=pb.chi2(th), theta=_tdict(th), note="1-D refit profiles (all other parameters refitted, "
               "kappa free up to its search limit); coordinate = the fit coordinate of the parameter. Stepped outward "
               "from the optimum (each point refitted from the previous point, the optimum and, for k_f and t_J, the "
               "optimum moved along the k_f t_J ridge), then the values of PROFILE_EXTENSIONS (refitted from the optimum, "
               "the two nearest stepped points and the ridge start). Side status: 'closed' (a point with delta chi2 > 4 "
               "from the data), 'open' (none before the bound), or limited by the k_f search limit (every point with "
               "delta chi2 > 4 has k_f at it)", profiles=prof, seconds=time.time() - t0)
    _write("profiles.json", out)
    for n, d in prof.items():
        st = "".join(f" {side}: {d['status_' + side]}" for side in ("low", "high") if d["status_" + side] != "closed")
        log(f"profile {n:8s} opt {d['opt']:.4g} dchi2<4 in [{d['range_dchi2_lt4'][0]:.4g}, {d['range_dchi2_lt4'][1]:.4g}]"
            f" min dchi2 {d['min_dchi2']:+.3f}{st}")


def ensemble_summary(sp, flat, dg):
    """Quantiles of each free parameter (value) and the posterior mass within 1 % of the bound range of each
    bound, measured in the fit coordinate (log10 for log-scale parameters)."""
    summ = {}
    sub = flat[::max(1, len(flat) // 20000)]
    for i, n in enumerate(sp.free):
        yv = sub[:, i]
        v = 10.0 ** yv if sp.il[i] else yv
        q = np.percentile(v, [0.5, 2.5, 16, 50, 84, 97.5, 99.5])
        wb = sp.yhi[i] - sp.ylo[i]
        summ[n] = dict(q0p5_2p5_16_50_84_97p5_99p5=list(map(float, q)), lo=float(sp.xlo[i]), hi=float(sp.xhi[i]),
                       coordinate="log10" if sp.il[i] else "value",
                       frac_within_1pct_of_lo=float(np.mean(yv <= sp.ylo[i] + 0.01 * wb)),
                       frac_within_1pct_of_hi=float(np.mean(yv >= sp.yhi[i] - 0.01 * wb)), **dg[n])
    return summ


ENSEMBLE_ATTEMPT = ("first attempt: affine-invariant ensemble sampler (stretch and differential-evolution moves), 3 "
                    "ensembles x 48 walkers, each walker a chain for the diagnostics; stopped after 5000 burn-in + 46000 "
                    "steps with max R-hat 1.142 (t_J; all parameters 1.02-1.15) and min bulk ESS 685: with 144 coupled "
                    "walker-chains, R-hat < 1.01 needs a bulk ESS of order 50 per chain, out of reach; replaced by "
                    "independent adaptive-Metropolis chains")


def stage_ensemble(max_steps=4000000, thin=50, dump=None, log=print):
    cal = _read("calibration.json")
    prof = _read("profiles.json")["profiles"]
    th = _theta(cal["point"]["theta"])
    T = cal["point"]["temperature"]
    kap = M.PARAMS["kappa"].hi
    th_e = th.copy()
    th_e[M.IDX["kappa"]] = kap
    free = [n for n in M.FIT_NAMES if n != "kappa"]
    pb = Problem()
    sp = Space(free, base=th_e)
    th_e, c_e, y0 = fit_from(pb, sp, sp.y(th_e), 3000)
    r = sample_am({}, sp, y0, T, max_steps=max_steps, log=log, init_profiles=prof, dump=dump, thin=thin)
    post = r["post"]
    flat = post.reshape(-1, post.shape[2])
    rng = np.random.default_rng(2024)
    idx = rng.choice(len(flat), 400, replace=False)
    lo, hi = M.TAU_X_INTERVALS[[f"{a:g}-{b:g}" for a, b in M.TAU_X_INTERVALS].index(cal["point"]["interval"])]
    draws = np.array([sp.theta(y) for y in flat[idx]])
    draws[:, M.IDX["tau_x"]] = rng.uniform(lo, hi, len(draws))
    chi2_draws = [pb.chi2(d) for d in draws]
    summ = ensemble_summary(sp, flat, r["diagnostics"])
    w = {}
    for l_, d in cal["point"]["intervals"].items():
        a, b = map(float, l_.split("-"))
        w[l_] = (b - a) * np.exp(-d["dchi2"] / (2 * T))
    tot = sum(w.values())
    cal["ensemble"] = dict(
        names=M.NAMES, draws=draws.tolist(), chi2_draws=chi2_draws, temperature=T, kappa_fixed=kap,
        tau_x=f"uniform in ({lo:g}, {hi:g}) Pa, independent of the training data", free=free,
        mode_chi2_kappa_fixed=c_e, sampler=dict(
            kind="adaptive Metropolis, independent chains (adaptation during burn-in only, then fixed proposals)",
            chains=r["chains"], burn_in=r["burn"], burn_in_restarts=r["burn_restarts"],
            stuck_rule=f"after each burn-in segment, a chain with log-density more than {r['stuck_dlp']:g} below the "
                       "median of the chains restarts from another chain's state",
            steps_after_burn_in=r["steps"], thin=r["thin"], lam=r["lam"], acceptance=r["acceptance"],
            converged=r["converged"], history=r["history"],
            criterion="rank-normalised split R-hat < 1.01 and bulk ESS >= 400 for every parameter, all post-burn-in states",
            ensemble_sampler_attempt=ENSEMBLE_ATTEMPT),
        diagnostics=r["diagnostics"], summary=summ,
        interval_weights=dict(rule="w_i proportional to (interval width) exp(-delta chi2_i / (2 T)), uniform prior on [1.4, 8] Pa",
                              weights={k_: float(v / tot) for k_, v in w.items()}))
    cal["held_out"] = held_out(th, draws)
    _write("calibration.json", cal)
    np.savez_compressed(_work() / "ensemble_chains.npz", chains=post, lp=r["post_lp"], names=np.array(free))
    log(f"ensemble: converged {r['converged']} after {r['steps']} steps; held-out ensemble rms {cal['held_out']['ensemble_rms_z_p5_p50_p95']}")


# ------------------------------------------------------------------------------------------------
# Bound checks of the ensemble (calibration.json ensemble.bound_checks)
# ------------------------------------------------------------------------------------------------
BOUND_RULE = (
    "A bound is checked if any post-burn-in state lies within 10 % of the bound range from it (fit coordinate). Physical "
    "bounds (sign, fraction, definition, angle range) are reported as grounded. For a search limit: (1) mirror estimate: "
    "every state within 10 % of the range from the bound is mirrored to the other side (a volume-preserving map in the "
    "fit coordinate, so the uniform prior density is unchanged) and weighted by exp(-(chi2' - chi2)/(2T)); this estimates "
    "the posterior mass that widening the bound by 10 % of its range would add, and the change of the 5/50/95 % "
    "quantiles of Q = R (1 - D) F, angle, retention and connectivity at 2, 6, 12, 24, 48 h of constant-shear paths on "
    "every surface, and of the training and held-out predictions. If the mirrored states' median delta chi2 is below 1, "
    "the likelihood is flat across the bound: the mass beyond it grows in proportion to the widening, so the posterior "
    "mass near the bound is set by the search limit ('flat_across_bound'). (2) wide-bound run, for a parameter on a "
    "likelihood ridge with another (PROFILE_RIDGES), where moving one parameter alone leaves the ridge and the mirror "
    "estimate does not apply: the sampler rerun with the bound widened WIDE_FACTOR-fold, compared on the posterior, the "
    "held-out predictions and step and ramp paths at 24 h on flat silicone.")
BOUND_LEVELS = {"silicone_flat": (1.4, 3.0, 5.0, 8.0), "coc_flat": (1.4, 3.0, 5.0, 8.0, 10.0),
                "coc_par": (1.4, 5.0, 8.0, 10.0), "coc_perp": (1.4, 5.0, 8.0, 10.0)}
BOUND_TIMES_H = (2, 6, 12, 24, 48)
PHYSICAL_REASONS = ("sign", "fraction", "definition", "angle range", "a collapsing fraction")
WIDE_FACTOR = 100.0          # widening of a reached search limit in the wide-bound run (numerical setting)
N_BOUND_STATES = 4000        # posterior states used by the mirror estimate
N_WIDE_STATES = 3000         # states of each run compared in the wide-bound check (600 of them for held-out rms z)


def _wquant(x, w, qs=(0.05, 0.5, 0.95)):
    """Weighted quantiles along axis 0 of x (n, k)."""
    o = np.argsort(x, axis=0)
    xs = np.take_along_axis(x, o, axis=0)
    ws = w[o]
    cw = np.cumsum(ws, axis=0) / ws.sum(axis=0)
    return np.array([[np.interp(q, cw[:, j], xs[:, j]) for j in range(x.shape[1])] for q in qs])


def _downstream(TH, threads=1):
    """Q, angle, retention and connectivity at BOUND_TIMES_H of constant-shear paths on every surface."""
    rec = np.array([int(round(h / M.DT)) for h in BOUND_TIMES_H])
    n_steps = int(round(max(BOUND_TIMES_H) / M.DT)) + 1
    out = {}
    for surf, levels in BOUND_LEVELS.items():
        paths = np.array([np.full(n_steps, lv) for lv in levels])
        r = M.batch(paths, TH, surf, records=rec, fields=("A", "C", "D", "R", "angle"), dtype=np.float64, threads=threads)
        for i, lv in enumerate(levels):
            pref = M.preference(lv, TH)[:, None]
            F = np.where(pref > 0, r["A"][i], r["C"][i])
            out[f"{surf} {lv:g} Pa"] = dict(Q=r["R"][i] * (1 - r["D"][i]) * F, angle=r["angle"][i], R=r["R"][i],
                                           ci=1 - r["D"][i])
    return out


def _wide_paths():
    """Step and ramp paths of the wide-bound comparison (24 h on flat silicone): steps are invariant along the
    k_f t_J ridge, ramps and drops are not."""
    n_steps = int(round(24.0 / M.DT)) + 1
    t = np.arange(n_steps) * M.DT

    def segs(sg):
        y = np.zeros(n_steps)
        t0, lv = 0.0, 0.0
        for te, tau, kind in sg:
            m = (t >= t0) & (t < te)
            y[m] = tau if kind == "hold" else lv + (tau - lv) * (t[m] - t0) / (te - t0)
            t0, lv = te, tau
        y[t >= t0] = lv
        return y
    return {
        "step 0 -> 8 Pa": segs([(24, 8, "hold")]),
        "ramp 0 -> 8 Pa over 1 h": segs([(1, 8, "ramp"), (24, 8, "hold")]),
        "ramp 0 -> 8 Pa over 4 h": segs([(4, 8, "ramp"), (24, 8, "hold")]),
        "8 Pa 8 h, step to 1.4 Pa": segs([(8, 8, "hold"), (24, 1.4, "hold")]),
        "8 Pa 8 h, ramp to 1.4 Pa over 1 h": segs([(8, 8, "hold"), (9, 1.4, "ramp"), (24, 1.4, "hold")]),
        "8 Pa 8 h, ramp to 1.4 Pa over 2 h": segs([(8, 8, "hold"), (10, 1.4, "ramp"), (24, 1.4, "hold")]),
        "1.4 Pa 8 h, ramp to 8 Pa over 1 h": segs([(8, 1.4, "hold"), (9, 8, "ramp"), (24, 8, "hold")]),
        "4 Pa 6 h, step to 8 Pa": segs([(6, 4, "hold"), (24, 8, "hold")]),
    }


def ridge_check(sp, flat, n_states=40, factors=(2.0, 4.0, 10.0, 100.0), seed=1):
    """The k_f t_J ridge: posterior states with k_f > 8 /h moved to (a k_f, t_J / a); chi2 change, and the sub-step
    error chi2(m = 2) - chi2(m = 32) before and after a = 10."""
    pb, pb32 = Problem(), Problem(m=32)
    jf = sp.free.index("k_f")
    sel = np.nonzero(flat[:, jf] > np.log10(8.0))[0]
    if len(sel) == 0:
        return dict(n_states_with_k_f_above_8=0, note="no posterior state with k_f > 8 /h")
    rng = np.random.default_rng(seed)
    pick = rng.choice(sel, min(n_states, len(sel)), replace=False)
    d = {a: [] for a in factors}
    conv = []
    for i in pick:
        th0 = sp.theta(flat[i])
        c0 = pb.chi2(th0)
        for a in factors:
            th = th0.copy()
            th[M.IDX["k_f"]] *= a
            th[M.IDX["t_J"]] /= a
            d[a].append(pb.chi2(th) - c0)
        th = th0.copy()
        th[M.IDX["k_f"]] *= 10.0
        th[M.IDX["t_J"]] /= 10.0
        conv.append((c0 - pb32.chi2(th0), pb.chi2(th) - pb32.chi2(th)))
    conv = np.array(conv)
    allv = np.concatenate([np.array(v) for v in d.values()])
    return dict(rule="posterior states with k_f > 8 /h moved along k_f t_J = const: (a k_f, t_J / a)",
                n_states_with_k_f_above_8=int(len(sel)), of_states=int(len(flat)), n_moved=int(len(pick)),
                dchi2_p5_p50_p95={f"{a:g}": list(map(float, np.percentile(v, [5, 50, 95]))) for a, v in d.items()},
                max_abs_dchi2=float(np.max(np.abs(allv))),
                substep_error_m2_minus_m32_p5_p50_p95=dict(
                    before=list(map(float, np.percentile(conv[:, 0], [5, 50, 95]))),
                    after_factor_10=list(map(float, np.percentile(conv[:, 1], [5, 50, 95])))))


def _states(sp, flat, n, rng, tau_iv):
    Y = flat[rng.choice(len(flat), min(n, len(flat)), replace=False)]
    TH = np.array([sp.theta(y) for y in Y])        # theta() does not clip: values beyond the stored bound are kept
    TH[:, M.IDX["tau_x"]] = rng.uniform(tau_iv[0], tau_iv[1], len(TH))
    return Y, TH


def wide_bound_run(name, side, sp, flat, y0, T, prof, tau_iv, log=print):
    """Rerun of the sampler with one search limit widened WIDE_FACTOR-fold (same T, kappa, tau_x interval and
    settings as stage_ensemble); comparison with the stored chains."""
    i = sp.free.index(name)
    lo, hi = float(sp.xlo[i]), float(sp.xhi[i])
    new = [lo / WIDE_FACTOR, hi] if side == "lo" else [lo, hi * WIDE_FACTOR]
    spw = Space(sp.free, base=sp.base, bounds={name: new})
    t0 = time.time()
    r = sample_am({}, spw, spw.y(sp.theta(y0)), T, log=log, init_profiles=prof)
    log(f"   wide-bound run {name} {side} -> {new}: converged {r['converged']} after {r['steps']} steps ({time.time() - t0:.0f} s)")
    flat_w = r["post"].reshape(-1, r["post"].shape[2])
    rng = np.random.default_rng(8)
    _, TA = _states(sp, flat, N_WIDE_STATES, rng, tau_iv)
    _, TB = _states(spw, flat_w, N_WIDE_STATES, rng, tau_iv)
    n_c = min(len(TA), len(TB))
    TA, TB = TA[:n_c], TB[:n_c]
    TB[:, M.IDX["tau_x"]] = TA[:, M.IDX["tau_x"]]
    yb_lim = sp.yhi[i] if side == "hi" else sp.ylo[i]
    beyond = float(np.mean(flat_w[:, i] > yb_lim) if side == "hi" else np.mean(flat_w[:, i] < yb_lim))
    shown = [name] + ([PROFILE_RIDGES[name][0]] if name in PROFILE_RIDGES else [])

    def q(j, f):
        x = 10.0 ** f[:, j] if sp.il[j] else f[:, j]
        return list(map(float, np.percentile(x, [2.5, 50, 97.5])))
    out = dict(bound=new, factor=WIDE_FACTOR, converged=r["converged"], steps_after_burn_in=r["steps"],
               max_rhat=max(v["rhat"] for v in r["diagnostics"].values()),
               min_ess_bulk=min(v["ess_bulk"] for v in r["diagnostics"].values()),
               argmax_rhat=max(r["diagnostics"], key=lambda n: r["diagnostics"][n]["rhat"]),
               history=r["history"], mass_beyond_stored_bound=beyond,
               quantiles_2p5_50_97p5={n: dict(stored=q(sp.free.index(n), flat), wide=q(sp.free.index(n), flat_w))
                                      for n in shown},
               seconds=time.time() - t0)
    if name in PROFILE_RIDGES:
        partner = PROFILE_RIDGES[name][0]
        j = sp.free.index(partner)
        thr = 0.01 * (sp.xhi[j] - sp.xlo[j]) + sp.xlo[j]
        out[f"mass_{partner}_within_1pct_of_lo"] = [float(np.mean(flat[:, j] <= thr)), float(np.mean(flat_w[:, j] <= thr))]
    shift = {}
    for j, n in enumerate(sp.free):
        if n == name or (name in PROFILE_RIDGES and n == PROFILE_RIDGES[name][0]):
            continue
        qa, qb = np.percentile(flat[:, j], [2.5, 50, 97.5]), np.percentile(flat_w[:, j], [2.5, 50, 97.5])
        shift[n] = float(np.max(np.abs(qa - qb)) / np.std(flat[:, j]))
    out["other_parameters_max_quantile_shift_in_sd"] = shift
    pt = Problem("test")
    rz = [np.array([np.sqrt(np.mean(pt.z(t) ** 2)) for t in TT[:600]]) for TT in (TA, TB)]
    out["heldout_rms_z_p5_p50_p95"] = [list(map(float, np.percentile(x, [5, 50, 95]))) for x in rz]
    paths = _wide_paths()
    P = np.array(list(paths.values()))
    res = [M.batch(P, TT, "silicone_flat", records=np.array([P.shape[1] - 1]), fields=("A", "C", "D", "R", "angle"),
                   dtype=np.float64, threads=1) for TT in (TA, TB)]
    rows = {}
    for k, nm in enumerate(paths):
        vals = []
        for rr, TT in zip(res, (TA, TB)):
            along = P[k, -1] < TT[:, M.IDX["tau_x"]]
            F = np.where(along, rr["A"][k, :, 0], rr["C"][k, :, 0])
            Q = rr["R"][k, :, 0] * (1 - rr["D"][k, :, 0]) * F
            vals.append(dict(F=np.percentile(F, [5, 50, 95]), Q=np.percentile(Q, [5, 50, 95]),
                             angle=np.percentile(rr["angle"][k, :, 0], [5, 50, 95])))
        rows[nm] = {qn: dict(stored=list(map(float, vals[0][qn])), wide=list(map(float, vals[1][qn])),
                             max_abs_change=float(np.max(np.abs(vals[0][qn] - vals[1][qn])))) for qn in ("F", "Q", "angle")}
    out["paths_24h_flat_silicone"] = rows
    out["max_change_24h"] = {qn: max(v[qn]["max_abs_change"] for v in rows.values()) for qn in ("F", "Q", "angle")}
    out["states_compared"] = int(len(TA))
    return out


def stage_bounds(log=print):
    """Bound checks of the stored ensemble (BOUND_RULE); needs the chains written by stage_ensemble."""
    cal = _read("calibration.json")
    prof = _read("profiles.json")["profiles"]
    e = cal["ensemble"]
    T = e["temperature"]
    free = e["free"]
    z = np.load(_work() / "ensemble_chains.npz")
    if [str(n) for n in z["names"]] != free:
        raise RuntimeError("ensemble_chains.npz does not belong to the stored ensemble (free parameters differ)")
    flat = z["chains"].reshape(-1, z["chains"].shape[2])
    th0 = M.theta_vector(cal["point"]["theta"])
    th0[M.IDX["kappa"]] = e["kappa_fixed"]
    sp = Space(free, base=th0)
    th_mode = M.theta_vector(cal["point"]["theta"])
    th_mode[M.IDX["kappa"]] = e["kappa_fixed"]
    y0 = sp.y(th_mode)
    tau_iv = tuple(map(float, cal["point"]["interval"].split("-")))
    rng = np.random.default_rng(5)
    sub = flat[rng.choice(len(flat), min(N_BOUND_STATES, len(flat)), replace=False)]

    def thetas(Y):
        out = np.array([sp.theta(y) for y in Y])
        out[:, M.IDX["tau_x"]] = rng.uniform(tau_iv[0], tau_iv[1], len(out))
        return out
    pb, pt = Problem(), Problem("test")
    TH = thetas(sub)
    chi_sub = np.array([pb.chi2(t) for t in TH])
    base_ds = _downstream(TH)
    base_tr = np.array([pb.predict(t) for t in TH])
    base_te = np.array([pt.predict(t) for t in TH])
    checks = {}
    near_all = {}
    for n in free:
        d = e["summary"][n]
        p = M.PARAMS[n]
        i = free.index(n)
        q = d["q0p5_2p5_16_50_84_97p5_99p5"]
        width = sp.yhi[i] - sp.ylo[i]
        for side in ("lo", "hi"):
            frac = d[f"frac_within_1pct_of_{side}"]
            qq = q[1] if side == "lo" else q[5]
            b = sp.ylo[i] if side == "lo" else sp.yhi[i]
            frac10 = float(np.mean(np.abs(flat[:, i] - b) < 0.10 * width))
            near_all[f"{n} {side}"] = frac10
            if frac10 == 0.0:
                continue
            reason = p.lo_reason if side == "lo" else p.hi_reason
            bound = p.lo if side == "lo" else p.hi
            if reason.startswith(PHYSICAL_REASONS):
                checks[f"{n} {side}"] = dict(bound=bound, bound_reason=reason, posterior_mass_within_1pct=frac,
                                             posterior_mass_within_10pct=frac10, quantile_2p5_or_97p5=qq,
                                             check="physical bound: no values beyond it exist")
                log(f"   bound {n} {side}: mass within 10 % {frac10:.4f}, within 1 % {frac:.4f}; physical bound")
                continue
            near = np.where(np.abs(sub[:, i] - b) < 0.10 * width)[0]
            if len(near):
                near_states, THo, chi_o, share = sub[near], TH[near], chi_sub[near], 1.0
            else:                   # states near the bound exist, but none in the subsample: draw from all of them
                near_states = flat[np.abs(flat[:, i] - b) < 0.10 * width]
                near_states = near_states[rng.choice(len(near_states), min(len(near_states), 200), replace=False)]
                THo = thetas(near_states)
                chi_o = np.array([pb.chi2(t) for t in THo])
                share = frac10 * len(sub) / len(near_states)    # each stands for this many subsample states
            Ym = near_states.copy()
            Ym[:, i] = 2 * b - Ym[:, i]
            THm = np.array([sp.theta(y) for y in Ym])
            THm[:, M.IDX["tau_x"]] = THo[:, M.IDX["tau_x"]]
            dchi = np.array([pb.chi2(t) for t in THm]) - chi_o
            wm = np.exp(-dchi / (2 * T)) * share
            ds_m = _downstream(THm)
            w_all = np.r_[np.ones(len(sub)), wm]
            rows = {}
            for k_, v in base_ds.items():
                for qn in ("Q", "angle", "R", "ci"):
                    a_q = np.percentile(v[qn], [5, 50, 95], axis=0)
                    b_q = _wquant(np.r_[v[qn], ds_m[k_][qn]], w_all)
                    rows[f"{k_} {qn}"] = float(np.max(np.abs(a_q - b_q)))
            tr_m = np.array([pb.predict(t) for t in THm])
            te_m = np.array([pt.predict(t) for t in THm])
            tr_q = np.max(np.abs(np.percentile(base_tr, [5, 50, 95], axis=0) - _wquant(np.r_[base_tr, tr_m], w_all)) / pb.s)
            te_q = np.max(np.abs(np.percentile(base_te, [5, 50, 95], axis=0) - _wquant(np.r_[base_te, te_m], w_all)) / pt.s)
            mx = {qn: max(v for k_, v in rows.items() if k_.endswith(" " + qn)) for qn in ("Q", "angle", "R", "ci")}
            flat_b = bool(np.median(dchi) < 1.0)
            c = dict(bound=bound, bound_reason=reason, posterior_mass_within_1pct=frac,
                     posterior_mass_within_10pct=frac10, quantile_2p5_or_97p5=qq,
                     n_states_mirrored=int(len(near_states)), of_states=int(len(sub)),
                     dchi2_of_mirrored_states_p5_p50_p95=list(map(float, np.percentile(dchi, [5, 50, 95]))),
                     flat_across_bound=flat_b,
                     posterior_mass_added_by_a_wider_bound=float(wm.sum() / len(sub)),
                     max_change_of_5_50_95pct=dict(Q=mx["Q"], angle_deg=mx["angle"], retention=mx["R"], connectivity=mx["ci"]),
                     max_change_training_predictions_quantiles_in_sigma=float(tr_q),
                     max_change_heldout_predictions_quantiles_in_sigma=float(te_q), downstream_rows=rows)
            log(f"   bound {n} {side}: mass within 10 % {frac10:.4f}, within 1 % {frac:.4f}; mirror: {len(near_states)} "
                f"states, median dchi2 {np.median(dchi):+.2f}{' (flat across the bound)' if flat_b else ''}, added mass "
                f"{c['posterior_mass_added_by_a_wider_bound']:.4f}, max change Q {mx['Q']:.4f} angle {mx['angle']:.3f}")
            if n in PROFILE_RIDGES:
                w = wide_bound_run(n, side, sp, flat, y0, T, prof, tau_iv, log=log)
                partner = PROFILE_RIDGES.get(n, (None,))[0]
                w["note"] = ("The mirror estimate moves states across the bound at fixed values of the other parameters"
                             + (f"; along the {n} {partner} ridge (PROFILE_RIDGES) that leaves the ridge, and constant-shear "
                                "paths are invariant along it, so the wide-bound run is the check" if partner else "")
                             + f". Wide-bound run: converged {w['converged']} after {w['steps_after_burn_in']} steps per "
                             f"chain, max R-hat {w['max_rhat']:.4f}, min bulk ESS {w['min_ess_bulk']:.0f}; mass beyond the "
                             f"stored bound {w['mass_beyond_stored_bound']:.4f}.")
                c["wide_bound_run"] = w
                log(f"   wide-bound run {n} {side}: mass beyond {w['mass_beyond_stored_bound']:.4f}; held-out rms z "
                    f"{np.round(w['heldout_rms_z_p5_p50_p95'], 3).tolist()}; max 24-h change F {w['max_change_24h']['F']:.4f} "
                    f"Q {w['max_change_24h']['Q']:.4f} angle {w['max_change_24h']['angle']:.3f}")
            else:
                c["wide_bound_run"] = "not run: no likelihood ridge with another parameter, so the mirror estimate applies"
            checks[f"{n} {side}"] = c
    bc = dict(rule=BOUND_RULE.replace("WIDE_FACTOR", f"{WIDE_FACTOR:g}"), states_used=int(len(sub)),
              posterior_mass_within_10pct_of_each_bound=near_all,
              levels={k: list(v) for k, v in BOUND_LEVELS.items()}, checks=checks,
              ridge_k_f_t_J=ridge_check(sp, flat))
    cal = _read("calibration.json")             # re-read: keep anything another stage wrote meanwhile
    cal["ensemble"]["bound_checks"] = bc
    cal["model"] = model_block()                # the bound reasons in the parameter table cite these checks
    _write("calibration.json", cal)
    rc = bc["ridge_k_f_t_J"]
    log(f"bounds: {len(checks)} reached; ridge check: max |dchi2| {rc.get('max_abs_dchi2', float('nan')):.3f} over "
        f"{rc.get('n_moved', 0)} states")


def stage_leaveout(n_fresh=60, log=print):
    cal = _read("calibration.json")
    cal["leave_out"] = leave_out(_theta(cal["point"]["theta"]), n_fresh=n_fresh, log=log)
    _write("calibration.json", cal)


def stage_bill(n_fresh=8, log=print):
    from . import bill
    cal = _read("calibration.json")
    out = bill.run(_theta(cal["point"]["theta"]), n_fresh=n_fresh, log=log)
    out["switch_interval"] = cal["point"]["intervals"]
    _write("bill.json", out)


def sensitivity_cases():
    return {
        "Stefopoulos adaptation 16 h (8 h used)": dict(build=dict(stef_adapt_h=16.0)),
        "Wu drop 6 h (7 h used)": dict(build=dict(wu_drop_h=6.0)),
        "Wu drop 8 h (7 h used)": dict(build=dict(wu_drop_h=8.0)),
        "trace n_eff 6.84 (3.18 used)": dict(build=dict(trace_neff_value=O.TRACE_NEFF_ALT)),
        "full covariance with the shared static controls": dict(cov=True),
    }


def stage_sensitivity(n_fresh=60, log=print):
    cal = _read("calibration.json")
    th0 = _theta(cal["point"]["theta"])
    out = dict(base=dict(chi2=cal["point"]["chi2"], theta=cal["point"]["theta"]), cases={})
    pb0 = Problem()
    for i, (name, spec) in enumerate(sensitivity_cases().items()):
        pspec = dict(spec)
        pb = get_problem(pspec)
        sp = Space(M.FIT_NAMES, base=th0)
        r = multistart(pspec, sp, sp.lhs(n_fresh, 5100 + i), extra=[sp.y(th0)])
        th, r["chi2"], _ = grid_polish(pspec, sp, r["theta"], rounds=2, log=lambda *a: None)
        c0 = pb.chi2(th0)
        p, q = M.as_dict(th), M.as_dict(th0)
        out["cases"][name] = dict(spec=spec, chi2_at_base_theta=c0, chi2_refit=r["chi2"], best_from=r["from_"],
                                  theta=_tdict(th), shift={n: p[n] - q[n] for n in M.FIT_NAMES},
                                  rel_shift={n: (p[n] - q[n]) / q[n] if q[n] else None for n in M.FIT_NAMES},
                                  chi2_on_main_data=pb0.chi2(th), held_out=held_out(th, build=spec.get("build"))["rms_z"],
                                  p7_J_star=p7_diagnostics(pb, th)["J_star"]["nearest"][:2],
                                  polished=r["polished"])
        log(f"sensitivity {name}: chi2 at base {c0:.3f}, refit {r['chi2']:.3f} [{r['from_']}]")
    _write("sensitivity.json", out)


STAGES = dict(point=stage_point, tests=stage_tests, ridge=stage_ridge, profiles=stage_profiles,
              ensemble=stage_ensemble, bounds=stage_bounds, leaveout=stage_leaveout, bill=stage_bill,
              sensitivity=stage_sensitivity)


def load(path=None):
    d = json.load(open(path or OUT / "calibration.json"))
    return _theta(d["point"]["theta"]), np.array(d["ensemble"]["draws"]), d


if __name__ == "__main__":
    import sys
    for st in sys.argv[1:] or list(STAGES):
        t0 = time.time()
        print(f"== stage {st}", flush=True)
        STAGES[st](log=lambda *a: print(*a, flush=True))
        print(f"== stage {st} done in {time.time() - t0:.0f} s", flush=True)
