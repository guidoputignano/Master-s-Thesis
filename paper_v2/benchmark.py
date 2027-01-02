"""The current 22-parameter model (conditioning/, unchanged) as a benchmark on flat silicone.

frozen   the stored point fit and the stored 400 draws of results/conditioning/calibration.json, never refitted here.
         It was fitted to 98 values of four quantities, COC included, so its chi2 on the 41 angles is a description, not
         an AIC or BIC on the common footing, and its stored leave-outs are not comparable either.
refit    sensitivity only, labelled as such: the parameters of that model that act on the angle of flat silicone,
         refitted from fresh starts to the same 41 angles in the same switch intervals. This one is comparable."""
import json

import numpy as np
from scipy.optimize import least_squares

from conditioning import model as M

from . import models as L
from .data import AngleData, ROOT, silicone

CAL = ROOT / "results" / "conditioning" / "calibration.json"
# parameters that act on the mean angle of flat silicone (the rest act on damage, loss, elongation, COC or gratings)
ANGLE_FREE = ("k_a", "kappa", "t_p", "k_f", "J_star", "t_J", "k_s", "lg_eps", "theta_A", "theta_C")
K_REFIT = len(ANGLE_FREE) + 1                     # + the switch interval; PP1 rule uncounted, as for the ladder
LABEL = "B-refit"


def stored():
    return json.loads(CAL.read_text())


class AngleSim:
    """conditioning.model on the protocols of an AngleData."""

    def __init__(self, data, m=M.M_SUB):
        self.data, self.m = data, m
        self.t, self.shear = M.shear_array(data.protocols)
        self.pp1 = M.pp1_array(data.protocols, self.t)
        self.surf = [M.SURFACES[p.surface] for p in data.protocols]
        self.k = np.rint(data.t / M.DT).astype(int)
        self.lengths = np.array([self.k[data.j == i].max() + 1 for i in range(len(data.protocols))], np.int64)

    def predict(self, theta):
        return M.simulate(self.shear, theta, self.surf, self.pp1, self.m, ("angle",), self.lengths)["angle"][self.k, self.data.j]

    def z(self, theta):
        return (self.predict(theta) - self.data.y) / self.data.s


def frozen_score():
    """Stored point fit on every flat-silicone value, by quantity."""
    cal = stored()
    th = M.theta_vector(cal["point"]["theta"])
    obs = silicone()
    from conditioning.calibrate import Problem
    pb = Problem(only=sorted({o.protocol for o in obs}))
    z, q = pb.z(th), np.array([o.quantity for o in pb.obs])
    ang = AngleData()
    za = AngleSim(ang).z(th)
    return dict(tau_x_interval=cal["point"]["interval"], k_total=cal["point"]["k"], n_fitted=cal["point"]["n"],
                chi2_by_quantity={k: float(np.sum(z[q == k] ** 2)) for k in ("angle", "ar", "ci", "retention")},
                n_by_quantity={k: int(np.sum(q == k)) for k in ("angle", "ar", "ci", "retention")},
                chi2_silicone_63=float(z @ z), rms_z_angle=float(np.sqrt(np.mean(za ** 2))),
                chi2_angle_by_protocol={n: float(np.sum(za[ang.prot == n] ** 2)) for n in ang.names},
                comparable=False,
                why="fitted to 98 values of four quantities including COC; no AIC or BIC on the 41 angles")


def refit_interval(data, tau_x, n_starts=48, seed=0, nfev=150, polish=8):
    """Fresh Latin-hypercube starts; the best `polish` of them continued. J* makes chi2 piecewise smooth, so the
    spread of the polished starts is stored with the result."""
    sim = AngleSim(data)
    base = M.theta_vector({**stored()["point"]["theta"], "tau_x": tau_x})
    ix = np.array([M.IDX[n] for n in ANGLE_FREE])
    lg = M.LOG[ix]
    lo = np.where(lg, np.log10(np.maximum(M.LO[ix], 1e-300)), M.LO[ix])
    hi = np.where(lg, np.log10(np.maximum(M.HI[ix], 1e-300)), M.HI[ix])

    def theta(v):
        th = base.copy()
        th[ix] = np.where(lg, 10.0 ** np.where(lg, v, 0.0), v)
        return th
    st = [M.PARAMS[n].start for n in ANGLE_FREE]
    kind = np.array([M.PARAMS[n].start_kind == "log" for n in ANGLE_FREE])
    a, b = (np.array([np.log10(s[i]) if k else s[i] for s, k in zip(st, kind)]) for i in (0, 1))
    rng = np.random.default_rng([41, seed])
    u = np.array([(rng.permutation(n_starts) + rng.random(n_starts)) / n_starts for _ in ANGLE_FREE]).T
    f = lambda v: sim.z(theta(v))

    def run(v, n):
        r = least_squares(f, np.clip(v, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), x_scale="jac", diff_step=1e-4, max_nfev=n)
        return 2 * r.cost, r.x
    starts = [np.where(kind & ~lg, 10.0 ** np.where(kind & ~lg, s, 0), np.where(~kind & lg, np.log10(np.maximum(s, 1e-300)), s))
              for s in a + u * (b - a)]
    first = sorted((run(s, nfev) for s in starts), key=lambda r: r[0])
    last = sorted((run(v, 1500) for _, v in first[:polish]), key=lambda r: r[0])
    return dict(chi2=float(last[0][0]), theta=M.as_dict(theta(last[0][1])), tau_x=tau_x,
                polished=[float(r[0]) for r in last],
                polished_theta=[M.as_dict(theta(r[1])) for r in last], n_starts=n_starts)


def predictions(cases):
    """Simulated outcomes of the stored draws (and of the point fit) for {name: (segments, time)} on flat silicone."""
    cal = stored()
    draws = np.array(cal["ensemble"]["draws"])
    pt = M.theta_vector(cal["point"]["theta"])
    out = {}
    for name, (seg, t) in cases.items():
        sh = np.concatenate([np.full(int(round(d / M.DT)), float(a)) for d, a in seg])[None]
        k = [int(round(t / M.DT))]
        r = M.batch(sh, np.vstack([pt, draws]), "silicone_flat", records=k, fields=("angle", "ci", "R"), dtype=np.float64)
        out[name] = {q: dict(point=float(v[0, 0, 0]), median=float(np.median(v[0, 1:, 0])),
                             lo95=float(np.quantile(v[0, 1:, 0], 0.025)), hi95=float(np.quantile(v[0, 1:, 0], 0.975)))
                     for q, v in (("angle", r["angle"]), ("ci", r["ci"]), ("retention", r["R"]))}
    return out
