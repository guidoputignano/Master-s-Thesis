"""The ladder of orientation models. Every model predicts the published observable, the mean acute angle, directly.

Observation link. The sources publish mean acute angles. <cos 2 theta> cannot be recovered from them, so no model here
uses it. The signed order of a model is u = (45 - angle) / 45, a linear rescaling of the published number (+1 along the
flow, 0 at 45 deg, -1 across); it is NOT the nematic order parameter <cos 2 theta>. In the domain models a monolayer
is a mixture of subpopulations and its mean acute angle is the fraction-weighted mean of their mean acute angles. That
is exact for any mixture; the assumption is that each subpopulation keeps one mean angle.

Shared by every model
  - static start at 45 deg, the value for random orientation (Stefopoulos 2022, Fig. 4 caption: 'randomly oriented
    (i.e., at 45 deg)'); not fitted
  - orientation is frozen while PP1 is present (Stefopoulos 2022: with Src inhibited 'the system transition upon WSS
    switch was totally repressed', Fig. 4k,l); a rule, the same for every ladder model, so it is not counted in k
  - rates do not depend on the shear (assumption: silicone has sustained data at two shears only)

R1   relaxation      d angle/dt = k (target(tau) - angle), one free target per tested shear (1.4, 4, 6, 8 Pa). First-
                     order relaxation is a phenomenological choice; no endothelial source gives it as a rate law.
S2p  + switch        the target is theta_A when Delta eps > 0 and theta_C when Delta eps < 0, with the Debye form of
     (published)     Stefopoulos 2022 Eq. 2 and its published constants: zero crossing at 2.09 1/s. Shear is mapped to
                     frequency in proportion (assumption; both published pairs, 1.4 Pa = 1.1 1/s and 8 Pa = 6.3 1/s,
                     give 0.786-0.788 1/s per Pa), so the switch is at 2.66 Pa.
S2   + switch (free) the same with the switch shear fitted.
X3   + irreversible  fractions N (native), A (along), C (across), X (disordered): N orders at rate k into the state that
     disorder        the shear selects; order opposed by the shear is lost to X at rate c; nothing leaves X
                     (Stefopoulos 2022: 'a non-evolving, disruptive transition'). A free switch. Mean angle of N and X: 45.
Additions to X3 (each tested, see compare.py): see ADDITIONS.
"""
from dataclasses import dataclass, field, replace

import numpy as np
from numba import njit

# Stefopoulos 2022, Eq. 2 and the text below it (published constants; the paper chose them to show the transition)
EPS_0, EPS_INF, EPS_PERP, TAU_D = 0.5, 0.01, 0.2, 0.6          # -, -, -, s
PAIRS = ((1.4, 1.1), (8.0, 6.3))                               # (Pa, 1/s) published correspondences
OMEGA_PER_PA = sum(t * w for t, w in PAIRS) / sum(t * t for t, _ in PAIRS)     # proportional map, least squares


def delta_eps(omega):
    """Dielectric anisotropy of Stefopoulos 2022 Eq. 2."""
    return EPS_INF + (EPS_0 - EPS_INF) / (1.0 + (np.asarray(omega, float) * TAU_D) ** 2) - EPS_PERP


OMEGA_ZERO = float(np.sqrt((EPS_0 - EPS_INF) / (EPS_PERP - EPS_INF) - 1.0) / TAU_D)
TAU_X_PUBLISHED = OMEGA_ZERO / OMEGA_PER_PA

THETA_RANDOM = 45.0
TESTED = (1.4, 4.0, 6.0, 8.0)                                   # shears of the flat-silicone protocols
# A step switch enters only through its side of each tested shear, so silicone distinguishes these intervals only.
# (The 98-value fit splits 4-6 Pa at 5 Pa; that shear exists on COC alone.)
INTERVALS = ((1.4, 4.0), (4.0, 6.0), (6.0, 8.0))
STEP_GATE = (2.6, 6.6)   # Pa: largest step of the gradual drop, and the abrupt steps (conditioning.observations)
LAG_POLARITY = 1.86      # h, lag that model L of this project took from the polarity time course, Stefopoulos Fig. 1i

# name: (lower, upper, log10 fit coordinate?, start range, meaning). Bounds of angles are definitions; the others are
# search limits, and fits that end on one are flagged.
PARAMS = {
    "k": (1e-3, 24.0, True, (0.05, 3.0), "ordering or relaxation rate (1/h)"),
    "y_1.4": (0.0, 90.0, False, (10, 80), "target angle at 1.4 Pa (deg)"),
    "y_4": (0.0, 90.0, False, (10, 80), "target angle at 4 Pa (deg)"),
    "y_6": (0.0, 90.0, False, (10, 80), "target angle at 6 Pa (deg)"),
    "y_8": (0.0, 90.0, False, (10, 80), "target angle at 8 Pa (deg)"),
    "theta_A": (0.0, 45.0, False, (10, 40), "mean angle of cells ordered along the flow (deg)"),
    "theta_C": (45.0, 90.0, False, (55, 88), "mean angle of cells ordered across the flow (deg)"),
    "c": (1e-3, 24.0, True, (0.05, 3.0), "rate of loss of opposed order to X (1/h)"),
    "t_p": (0.0, 24.0, False, (0.1, 5.0), "lag of the across drive (h)"),
    "r": (1e-5, 24.0, True, (1e-3, 1.0), "re-ordering rate of X (1/h); 0 in X3"),
    "c_g": (1e-5, 1e3, True, (1e-2, 10.0), "autocatalytic part of the loss, rate c + c_g X (1/h)"),
    "c_slow": (1e-5, 24.0, True, (1e-3, 1.0), "loss rate after shear steps below the gate (1/h)"),
    "q": (0.02, 50.0, True, (0.2, 5.0), "across / along ratio of the ordering rate"),
    "kappa": (1e-3, 1e6, True, (0.1, 1e3), "cooperative ordering, rate k (1 + kappa ordered fraction)"),
}
KNAMES = ("k", "c", "theta_A", "theta_C", "t_p", "r", "c_g", "c_slow", "q", "kappa")
KDEFAULT = dict(t_p=0.0, r=0.0, c_g=0.0, c_slow=-1.0, q=1.0, kappa=0.0)        # c_slow < 0: no gate


@dataclass(frozen=True)
class Model:
    id: str
    label: str
    kind: str                       # 'relax' (R1), 'switch' (S2) or 'domain' (X3...)
    free: tuple
    switch: str                     # 'none', 'published' or 'free'
    fixed: dict = field(default_factory=dict)
    extra_k: int = 0                # parameters chosen outside least squares other than the switch

    @property
    def k(self):
        return len(self.free) + self.extra_k + (self.switch == "free")

    @property
    def switches(self):
        """Switch values to fit: the midpoint of each interval, the published value, or none."""
        if self.switch == "free":
            return {f"{a:g}-{b:g}": 0.5 * (a + b) for a, b in INTERVALS}
        return {"published": TAU_X_PUBLISHED} if self.switch == "published" else {"none": float("nan")}


R1 = Model("R1", "relaxation, free target at each tested shear", "relax", ("k", "y_1.4", "y_4", "y_6", "y_8"), "none")
S2P = Model("S2p", "relaxation + switch at its published value", "switch", ("k", "theta_A", "theta_C"), "published")
S2 = Model("S2", "relaxation + free switch", "switch", ("k", "theta_A", "theta_C"), "free")
X3 = Model("X3", "switch + irreversible disordered state", "domain", ("k", "c", "theta_A", "theta_C"), "free")
# id: (parameters added, held values, extra k, what it is)
ADDITIONS = {
    "lag": (("t_p",), {}, 0, "first-order lag of the across drive, fitted"),
    "lagP": ((), {"t_p": LAG_POLARITY}, 0, "the same lag held at 1.86 h (polarity time course)"),
    "rev": (("r",), {}, 0, "disordered cells may re-order: tests irreversibility"),
    "auto": (("c_g",), {}, 0, "autocatalytic loss of order (form: Watzky and Finke 1997)"),
    "gate": (("c_slow",), {}, 1, "slower loss after small shear steps; gate between 2.6 and 6.6 Pa"),
    "ratio": (("q",), {}, 0, "different ordering rates along and across"),
    "coop": (("kappa",), {}, 0, "cooperative ordering"),
}


def extend(base, *names):
    free, fixed, extra, lab = base.free, dict(base.fixed), base.extra_k, base.label
    for n in names:
        add, hold, ek, what = ADDITIONS[n]
        free, extra, lab = free + add, extra + ek, lab + " + " + n
        fixed.update(hold)
    return replace(base, id="+".join((base.id,) + names), label=lab, free=free, fixed=fixed, extra_k=extra)


def by_id(mid):
    head, *adds = mid.split("+")
    base = {"R1": R1, "S2p": S2P, "S2": S2, "X3": X3}[head]
    return extend(base, *adds) if adds else base


DT = 1.0 / 12.0
SUB = 5                                # 1-min sub-steps; the updates of X3 and X3+lag are exact at any step


@njit(cache=True)
def _relax(tau, frozen, dt, k, targets, out):
    """targets[i]: target angle during step i. out[i]: the angle at the start of step i; out[-1] at the end."""
    y, f = 45.0, np.exp(-k * dt)
    out[0] = y
    for i in range(tau.shape[0]):
        if tau[i] > 0.0 and not frozen[i]:
            y = targets[i] + (y - targets[i]) * f
        out[i + 1] = y


@njit(cache=True)
def _domain(tau, step, frozen, dt, p, tau_x, gate, out):
    """p in KNAMES order. step[i]: size of the last shear change (Pa). out[i] = (A, C, X) at the start of step i."""
    k, c, _, _, t_p, r, c_g, c_slow, q, kappa = p
    A = C = X = pi = 0.0
    # factors that do not change from step to step
    d = np.exp(-dt / t_p) if t_p > 0.0 else 0.0
    f_r = 1.0 - np.exp(-r * dt) if r > 0.0 else 0.0
    f_fast = 1.0 - np.exp(-c * dt)
    f_slow = 1.0 - np.exp(-c_slow * dt) if c_slow >= 0.0 else f_fast
    for i in range(tau.shape[0]):
        out[i, 0], out[i, 1], out[i, 2] = A, C, X
        if tau[i] <= 0.0 or frozen[i]:
            continue
        along = tau[i] < tau_x
        target = 0.0 if along else 1.0
        # exact lag of the across drive and its integral over the step
        if t_p > 0.0:
            drive = target * dt + (pi - target) * t_p * (1.0 - d)
            pi = target + (pi - target) * d
        else:
            pi, drive = target, target * dt
        N = max(1.0 - A - C - X, 0.0)
        own = A if along else C
        e = (k * dt if along else k * q * drive) * (1.0 + kappa * own)
        new = N * (1.0 - np.exp(-e)) if N > 0.0 else 0.0
        fast = c_slow < 0.0 or step[i] > gate
        opp = C if along else A
        if c_g > 0.0:
            lost = opp * (1.0 - np.exp(-((c if fast else c_slow) + c_g * X) * dt))
        else:
            lost = opp * (f_fast if fast else f_slow)
        back = X * f_r
        if along:
            A, C = A + new + back, C - lost
        else:
            A, C = A - lost, C + new + back
        X += lost - back
    out[-1, 0], out[-1, 1], out[-1, 2] = A, C, X


class Grid:
    """One protocol on the 1-min grid."""

    def __init__(self, protocol, t_end=None, sub=SUB):
        self.dt = DT / sub
        T = protocol.duration if t_end is None else float(t_end)
        n = int(round(T / self.dt))
        t = (np.arange(n) + 0.5) * self.dt
        self.t = np.arange(n + 1) * self.dt
        self.tau = protocol.shear(t)
        self.frozen = t >= protocol.pp1_from if protocol.pp1_from is not None else np.zeros(n, bool)
        self.step = np.zeros(n)
        prev, last = 0.0, 0.0
        for i, x in enumerate(self.tau):
            if x != prev:
                last, prev = abs(x - prev), x
            self.step[i] = last

    def index(self, times):
        return np.rint(np.asarray(times, float) / self.dt).astype(np.int64)


def targets(model, x, tau_x, tau):
    """Target angle of R1 and S2 at each shear; R1 is undefined (nan) at a shear it has no target for."""
    d = dict(zip(model.free, x))
    if model.kind == "switch":
        return np.where(tau < tau_x, d["theta_A"], d["theta_C"])
    y = np.full(len(tau), np.nan)
    for s in TESTED:
        y[np.isclose(tau, s)] = d[f"y_{s:g}"]
    return y


def trajectory(model, x, tau_x, grid, states=False):
    """Mean acute angle on grid.t (and the fractions of a domain model with states=True)."""
    if model.kind != "domain":
        out = np.empty(len(grid.t))
        _relax(grid.tau, grid.frozen, grid.dt, float(x[0]), targets(model, x, tau_x, grid.tau), out)
        return out
    d = {**KDEFAULT, **model.fixed, **dict(zip(model.free, x))}
    p = np.array([d[n] for n in KNAMES], float)
    st = np.empty((len(grid.t), 3))
    _domain(grid.tau, grid.step, grid.frozen, grid.dt, p, float(tau_x), 0.5 * sum(STEP_GATE), st)
    A, C, X = st.T
    ang = 45.0 + A * (d["theta_A"] - 45.0) + C * (d["theta_C"] - 45.0)
    return (ang, dict(A=A, C=C, X=X, N=1.0 - A - C - X)) if states else ang
