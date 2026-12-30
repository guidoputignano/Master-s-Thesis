"""Rows g4 and g5: the memoryless relaxation model of this project's earlier modelling, as reported
(g4: 10 fitted parameters) and in its 'maximal memoryless' variant (g5: 17 fitted parameters, the seven
parameters of MAXIMAL_FREE freed as well).

What it is. The parameter table, the held values and the integrator below are copied from that model's script;
the observation model is the one used for the table. The model, from that script's docstring
(states per protocol: s, D, R):

s   net orientation order, -1..1 (+1: monolayer fully ordered along the flow, -1: across, 0: random)
D   junction damage, 0..1 (connectivity index = 1 - D)
R   cells retained relative to the start

    act(tau)  = tau^2 / (tau^2 + 0.5^2)                        (fixed, as in the full model)
    g(tau)    = act(tau) tanh((tau_x - tau) / w)                (+ along below tau_x, - across above;
                                                                 w = 0.3 Pa fixed: not identified,
                                                                 trades off with tau_x)
    s*        = clip((1 - D) g(tau) + b_topo bias, -1, 1)       (target: damage removes the shear
                                                                 response, grooves keep guiding)
    ds/dt     = k (s* - s)                                      (first-order relaxation)
                k = k_o on silicone; on COC k = 0 for moves that add order and k_o for moves that
                lose it (long-confluent COC monolayers gain no order in 16 h, the free rate factor
                runs to 0); k = 0 while PP1 is present (Src inhibition freezes remodelling)
    dD        = (1 - D) [delta f dL + k_lim max(tau - lim_s, 0)/8 m dt]
                dL = order lost in dt as s relaxes toward the undamaged target clip(g + b_topo bias)
                     (decrease of |s|, or all of |s| when s changes sign): the order the shear forces
                     to turn; disorder caused by damage itself does not count (otherwise damage ->
                     disorder -> damage runs away); zero on gratings (grooves anchor the cells)
                m  = (1 - s sign(g)) / 2: the part not ordered as the shear demands
                lim_s = lim (flat COC and silicone), lim + d_grat (gratings)
    dR/dt     = -R k_rt max(tau - lim_s, 0)/8                   (stripping above the same limit)

Observables: angle = 45 - f (45 - theta_a) s for s >= 0, 45 + f 45 |s| for s < 0 (theta_c = 90 fixed:
the fit runs to its bound; on gratings the across angle mirrors the along one, 90 - theta_a);
aspect ratio = 1.85 + a_ar f |s| (1.85: the static value of every Stefopoulos 2022 panel at t = 0,
not fitted); connectivity = 1 - D; retention = R.
f = surface order factor (1, except breath figures, 0.58, which appear only in held-out data).
Initial state: s0 = clip(b_topo bias) (the static equilibrium: grooves pre-order the monolayer;
replaces a_grat of the full model), D = 0, R = 1.

Fitted: tau_x, k_o, b_topo, a_ar, delta, k_lim, lim, d_grat, k_rt, theta_a.
Fixed (see FIXED; each tested free in variants()): w = 0.3, c_coc = 0, k_heal = 0, n_d = 1,
theta_c = 90, pi_grat = 0, k_rd = 0, tau_r = lim_s.

No hidden states: the target and the rate depend only on the present shear, damage, surface and
drug. There is no frustrated compartment, no destabilisation variable, no priming lag, no Hill
switch and no spreading of disorder, hence no bistability and no memory beyond s, D and R.

TAU_ACT 0.5 Pa (the activation constant of conditioning/model.py at commit 8406586, which this model imported)
and AR_N 1.85 are held in both rows. m = 8 sub-steps per 5-min record for both.
"""
import numpy as np
from numba import njit

from . import footing as F

TAU_ACT = 0.5                                    # Pa, activation (conditioning/model.py at 8406586)
AR_N = 1.85                                      # static aspect ratio (Stefopoulos 2022, t = 0)
TAU_REF = 8.0
M_C = 8

# name: (start, lower, upper, description). Bounds: physically meaningful ranges, wide enough that
# none is set by the data of a single experiment (see report).
ALL_PARAMS = {
    "tau_x":  (3.0, 1.5, 8.0, "switch shear: along below, across above (Pa)"),
    "w":      (2.0, 0.02, 8.0, "width of the switch (Pa)"),
    "k_o":    (0.3, 0.02, 3.0, "orientation relaxation rate on silicone (1/h)"),
    "b_topo": (0.5, 0.0, 1.5, "orientation bias of gratings (also their static pre-order)"),
    "c_coc":  (0.2, 0.0, 1.5, "relaxation rate on COC relative to silicone"),
    "a_ar":   (2.2, 0.5, 4.0, "aspect-ratio gain per unit of order"),
    "delta":  (2.0, 0.0, 50.0, "junction damage per unit of order lost"),
    "k_heal": (0.05, 0.0, 1.0, "healing of junction damage (1/h)"),
    "k_lim":  (1.0, 0.0, 10.0, "damage rate per 8 Pa above the limit, mismatched part (1/h)"),
    "lim":    (5.0, 2.0, 12.0, "shear limit for damage and stripping, flat (Pa)"),
    "d_grat": (2.0, 0.0, 8.0, "rise of the limit on gratings (Pa)"),
    "k_rt":   (0.1, 0.0, 2.0, "cell stripping rate per 8 Pa above the limit (1/h)"),
    "k_rd":   (0.0, 0.0, 2.0, "cell loss rate from damaged junctions at 8 Pa (1/h)"),
    "n_d":    (1.0, 0.25, 8.0, "exponent of the loss of the shear response with damage, (1 - D)^n_d"),
    "theta_a": (18.0, 0.0, 30.0, "mean angle of a fully along-ordered monolayer (deg; mapping 'theta')"),
    "theta_c": (82.0, 70.0, 90.0, "mean angle of a fully across-ordered monolayer (deg; mapping 'theta')"),
    "pi_grat": (0.0, 0.0, 1.0, "damage from shear or orientation changes on gratings relative to flat"),
    "tau_r":  (5.0, 1.0, 12.0, "stripping shear (Pa); a negative value ties it to the surface's limit"),
}
ALL_NAMES = list(ALL_PARAMS)

# The null model as reported: 10 fitted parameters. The fixed values are those the fit runs to when
# they are free (w, c_coc, k_heal, theta_c, k_rd: no gain in chi2, see variants()), the structural
# choices pi_grat = 0 (no damage from orientation changes on gratings) and tau_r = lim_s (one limit
# for damage and stripping), and n_d = 1 (linear loss of the shear response with damage; free, it runs
# to its bound with delta to 48, an all-or-none switch, see variants()).
FIXED = {"w": 0.3, "c_coc": 0.0, "k_heal": 0.0, "n_d": 1.0, "theta_c": 90.0, "pi_grat": 0.0,
         "k_rd": 0.0, "tau_r": -1.0}
VARIANT = dict(damage="order",      # "order": damage from order lost; "shear": from shear changes
                                    # acting on order opposed to the new demand
               coc="ordering",      # "ordering": c_coc slows only moves that add order; "both": all
               mapping="theta")     # "theta": fully ordered = theta_a / theta_c; "linear": 0 / 90 deg


def free_names(fixed=None):
    fixed = FIXED if fixed is None else fixed
    return [n for n in ALL_NAMES if n not in fixed]


def full_vector(x, fixed=None):
    fixed = FIXED if fixed is None else fixed
    names = free_names(fixed)
    d = dict(zip(names, x))
    d.update(fixed)
    return np.array([d[n] for n in ALL_NAMES], float)


def _kernel(shear, P, bias, f, grat, coc, pp1, dt, tau_act, tau_ref, mode, coc_mode):
    n_steps, n = shear.shape
    rec = np.zeros((3, n_steps, n))
    tau_x = P[0]; w = P[1]; k_o = P[2]; b_topo = P[3]; c_coc = P[4]
    delta = P[6]; k_heal = P[7]; k_lim = P[8]; lim = P[9]; d_grat = P[10]; k_rt = P[11]; k_rd = P[12]
    n_d = P[13]; pi_grat = P[16]; tau_r = P[17]
    for j in range(n):
        s = bias[j] * b_topo
        if s > 1.0:
            s = 1.0
        elif s < -1.0:
            s = -1.0
        D = 0.0
        R = 1.0
        prev = 0.0
        lim_j = lim + (d_grat if grat[j] else 0.0)
        kf = k_o * (c_coc if coc[j] else 1.0)
        kd = k_o if (coc_mode == 1 and coc[j]) else kf
        pg = pi_grat if grat[j] else 1.0
        for k in range(n_steps):
            tau = shear[k, j]
            act = tau * tau / (tau * tau + tau_act * tau_act)
            g = act * np.tanh((tau_x - tau) / w)
            tgt = (1.0 - D) ** n_d * g + bias[j] * b_topo
            if tgt > 1.0:
                tgt = 1.0
            elif tgt < -1.0:
                tgt = -1.0
            # ordering moves (|s| grows in its present direction) at kf; losing order at kd
            # (kd = kf except on COC with coc_mode 1: ordering slowed, losing order not)
            if s * (tgt - s) > 0.0 or s == 0.0:
                keff = kf
            else:
                keff = kd
            if pp1[k, j]:
                keff = 0.0
            s_new = tgt + (s - tgt) * np.exp(-keff * dt)
            if mode == 0:            # order lost because the shear demands another orientation:
                # measured on the step toward the undamaged target, so that the disordering caused
                # by damage itself does not count (no damage -> disorder -> damage feedback)
                tgt0 = g + bias[j] * b_topo
                if tgt0 > 1.0:
                    tgt0 = 1.0
                elif tgt0 < -1.0:
                    tgt0 = -1.0
                s_sh = tgt0 + (s - tgt0) * np.exp(-keff * dt)
                if s * s_sh >= 0.0:
                    L = abs(s) - abs(s_sh)
                    if L < 0.0:
                        L = 0.0
                else:
                    L = abs(s)
            else:                    # shear change acting on order opposed to the new demand
                sg = -1.0 if g < 0.0 else 1.0
                opp = -s * sg
                if opp < 0.0:
                    opp = 0.0
                L = abs(tau - prev) / tau_ref * opp
                if pp1[k, j]:
                    L = 0.0
            ov = tau - lim_j
            if ov < 0.0:
                ov = 0.0
            ov = ov / tau_ref
            sg = -1.0 if g < 0.0 else 1.0
            m = 0.5 * (1.0 - s_new * sg)
            src = pg * delta * f[j] * L + k_lim * ov * m * dt
            D = 1.0 - (1.0 - D) * np.exp(-src)
            D = D * np.exp(-k_heal * dt)
            if tau_r < 0.0:
                ovr = ov
            else:
                ovr = tau - tau_r
                ovr = (ovr if ovr > 0.0 else 0.0) / tau_ref
            R = R * np.exp(-(k_rt * ovr + k_rd * D * tau / tau_ref) * dt)
            s = s_new
            prev = tau
            rec[0, k, j] = s
            rec[1, k, j] = D
            rec[2, k, j] = R
    return rec


kernel = njit(cache=True)(_kernel)

MAXIMAL_FREE = ("w", "c_coc", "k_heal", "n_d", "theta_c", "pi_grat", "k_rd")
FIXED_BY_ROW = {"g4": dict(FIXED), "g5": {k: v for k, v in FIXED.items() if k not in MAXIMAL_FREE}}


class Fine(F.SubProblem):
    """The memoryless model (kind 'g4' or 'g5') on the sub-stepped record, each value read at its own time."""
    SIGNED_NONFINITE = True

    def __init__(self, kind="g4", role="train", m=M_C, footing="table", exclude=()):
        self.fixed = FIXED_BY_ROW[kind]
        self.variant = dict(VARIANT)
        super().__init__(role, m, footing, exclude)

    def setup(self):
        self.free = free_names(self.fixed)
        self.lo = np.array([ALL_PARAMS[n][1] for n in self.free])
        self.hi = np.array([ALL_PARAMS[n][2] for n in self.free])
        self.x0 = np.array([ALL_PARAMS[n][0] for n in self.free])

    def sim(self, x):
        th = full_vector(x, self.fixed)
        mode = 0 if self.variant["damage"] == "order" else 1
        coc_mode = 1 if self.variant.get("coc", "both") == "ordering" else 0
        rec = kernel(self.sh_f, th, self.bias, self.order, self.grat, self.coc, self.pp1_f, self.dt, TAU_ACT,
                     TAU_REF, mode, coc_mode)
        s, D, R = rec
        p = dict(zip(ALL_NAMES, th))
        f, grat = self.order, self.grat
        out = dict(s=s, D=D, R=R)
        th_a = p["theta_a"]
        th_c = np.where(grat, 90.0 - th_a, p["theta_c"])[None, :]
        out["angle"] = np.where(s >= 0, 45.0 - f[None, :] * (45.0 - th_a) * s,
                                45.0 - f[None, :] * (th_c - 45.0) * s)
        out["ar"] = AR_N + p["a_ar"] * f[None, :] * np.abs(s)
        out["ci"] = 1.0 - D
        out["retention"] = R
        return out
