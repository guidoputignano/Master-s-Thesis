"""Row g2: the two-well order-parameter model of this project's earlier modelling (Q15: one signed order
parameter in a tilted Landau double well), with 15 parameters fitted.

What it is. The parameter list, the held constants, the integrator and the observation model below are copied
from that model's script; the only change in the integrator is that the 5-min step is an argument dt. The
model (all rates per hour; tau = wall shear stress in Pa), from that script's docstring:

State: q  signed orientation order: q > 0 ordered along the flow, q < 0 across, q = 0 disordered
       J  junction destabilisation (0-1)
       F  frustration (0-1): disorder left by order that was forced away
       D  junction damage (0-1); connectivity = 1 - D
       R  cells retained (1 at the start)

  act(tau) = tau^2 / (tau^2 + 0.5^2)                       shear activation
  s(tau)   = tanh((tau_x - tau) / w), w = 1 Pa (held)       preferred direction: +1 along, -1 across

  dq/dt = k (1-D) { c act [ (1-J) q - q^3 + eta s + b h_g ] - aF F q } + k D (q_s - q)

    the bracket is -dV/dq of the tilted double well V = -(1-J) q^2/2 + q^4/4 - (eta s + b h_g) q;
    c = 1 on silicone, 0 on COC; b = +1 / -1 on gratings along / across the flow (0 flat);
    q_s = b * (root of q - q^3 + h_g = 0), also the static initial state on gratings (0 on flat); aF = 2.
  J:  a shear step dtau sets J <- 1 - (1-J) exp(-|dtau|/tau_j), tau_j = 6 Pa (held); J relaxes with t_j;
      PP1 holds J = 0.
  F:  d[-ln(1-F)] = (g0 + gF F) opp dt + (order lost while the opposed well does not exist),
      opp = max(0, -q act s); g0 = 10^lg_g0.
  D:  d[-ln(1-D)]/dt = delta J |dq|_opposed / dt + k_lim max(tau - L, 0)/8 * m, m = (1 - sign(s) q)/2,
      L = L_coc (COC) or 8 Pa (silicone, held) plus d_grat on gratings. No healing.
  R:  d[-ln R]/dt = k_R (damage produced per hour) + k_rt max(tau - L_material, 0)/8.

Observables: mean angle = 45 - f Da q (q >= 0), 45 - f Dc q (q < 0; Da on gratings); aspect ratio
= 1.85 + 2 |angle - 45| / 45; connectivity = 1 - D; retention = R; f the order factor of the surface.

k = 15 (FREE15). The kernel keeps its own 2 internal sub-steps per step, so with m = 8 sub-steps per 5-min
record it integrates 16 steps per record.
"""
import numpy as np
from numba import njit

from . import footing as F

TAU_REF = 8.0
M_C = 8
NSUB = 2               # the kernel's own internal sub-steps per step (kept as in the original)

# ---------------------------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------------------------
ALL = ["tau_x", "k", "eta", "tau_j", "lg_g0", "gF", "Da", "Dc", "c_ar", "h_g", "delta", "k_lim",
       "L_coc", "d_grat", "k_R", "k_rt",
       # fixed constants (can be freed in ablations)
       "w", "t_j", "aF", "f_coc", "L_si", "ar_n", "tau_act", "use_J"]
IDX = {n: i for i, n in enumerate(ALL)}
# Fixed constants, all set before fitting: w (switch width, 1 Pa) and tau_act (0.5 Pa) as in the
# full model; tau_j = 6 Pa, the full model's starting value; ar_n = 1.85 and c_ar = 2.0 from the full
# model's starting values for native (AR 1.85) and along-ordered domains (AR 3.05 at 18 deg:
# (3.05 - 1.85) / ((45 - 18) / 45) = 2.0); aF = 2 makes a fully frustrated monolayer (F = 1) disordered
# whatever the shear; f_coc = 0 and L_si = 8 Pa (no silicone data above 8 Pa).
FIXED = dict(w=1.0, aF=2.0, f_coc=0.0, L_si=8.0, ar_n=1.85, tau_act=0.5, use_J=1.0, tau_j=6.0, c_ar=2.0)
# name: (start, lower, upper, meaning); bounds are wide physical ranges, not tuned
BOUNDS = dict(
    tau_x=(3.5, 1.5, 7.0, "switch shear (Pa); wider than the full model's 2-6 Pa"),
    k=(1.0, 0.05, 8.0, "ordering rate (1/h)"),
    eta=(0.05, 0.0, 0.38, "tilt of the double well by the flow; 0.385 would remove bistability"),
    tau_j=(3.0, 0.5, 40.0, "shear step that destabilises junctions by 1-1/e (Pa)"),
    lg_g0=(-5.0, -10.0, -0.5, "log10 of the nucleation rate of frustration under opposed shear (1/h)"),
    gF=(0.25, 0.0, 3.0, "spreading of frustration (1/h)"),
    Da=(23.0, 10.0, 45.0, "degrees of mean angle per unit q, along"),
    Dc=(36.0, 15.0, 45.0, "degrees per unit q, across"),
    c_ar=(2.3, 0.5, 4.0, "aspect ratio per unit of |angle-45|/45"),
    h_g=(0.06, 0.0, 1.0, "field of the grooves"),
    delta=(2.0, 0.0, 15.0, "damage per unit of order lost through destabilised junctions"),
    k_lim=(0.6, 0.0, 6.0, "damage rate per 8 Pa above the limit on mismatched monolayers (1/h)"),
    L_coc=(4.7, 2.5, 9.0, "limit shear on COC (Pa)"),
    d_grat=(3.0, 0.0, 8.0, "rise of the limit on gratings (Pa)"),
    k_R=(0.15, 0.0, 3.0, "cells lost per unit of damage produced"),
    k_rt=(0.027, 0.0, 1.0, "cell stripping rate per 8 Pa above the limit (1/h)"),
    t_j=(1.0, 0.2, 4.0, "relaxation time of junction destabilisation (h)"),
)
FREE15 = ["tau_x", "k", "eta", "t_j", "lg_g0", "gF", "Da", "Dc", "h_g", "delta", "k_lim", "L_coc", "d_grat",
          "k_R", "k_rt"]
MAIN = dict(free=FREE15, fixed={}, label="Q15")


# ---------------------------------------------------------------------------------------------
# integrator (5-min step dt as an argument)
# ---------------------------------------------------------------------------------------------
@njit(cache=True)
def static_root(hg):
    q = 1.0 + 0.5 * hg
    for _ in range(40):
        q = q - (q - q ** 3 + hg) / (1.0 - 3.0 * q * q)
    return q


@njit(cache=True)
def kernel_dt(shear, pp1, coc, gsign, P, nsub, dt):
    n_steps, n = shear.shape
    out = np.zeros((5, n_steps, n))          # q, J, F, D, R
    tau_x = P[0]; k = P[1]; eta = P[2]; tau_j = P[3]; gamma0 = 10.0 ** P[4]; gF = P[5]
    h_g = P[9]; delta = P[10]; k_lim = P[11]; L_coc = P[12]; d_grat = P[13]; k_R = P[14]; k_rt = P[15]
    w = P[16]; t_j = P[17]; aF = P[18]; f_coc = P[19]; L_si = P[20]; tau_act = P[22]; use_J = P[23]
    hs = dt / nsub
    for j in range(n):
        fc = f_coc if coc[j] else 1.0
        b = gsign[j]
        grat = b != 0.0
        qs = b * static_root(h_g) if grat else 0.0
        q = qs
        J = 0.0; F = 0.0; D = 0.0; R = 1.0; prev = 0.0
        Lmat = L_coc if coc[j] else L_si
        L = Lmat + (d_grat if grat else 0.0)
        for s in range(n_steps):
            tau = shear[s, j]
            if use_J > 0.5:
                J = 1.0 - (1.0 - J) * np.exp(-abs(tau - prev) / tau_j)
                J = J * np.exp(-dt / t_j)
                if pp1[s, j]:
                    J = 0.0
            prev = tau
            act = tau * tau / (tau * tau + tau_act * tau_act)
            sw = np.tanh((tau_x - tau) / w)
            fld = eta * sw + b * h_g
            lin = 1.0 - J
            ka = k * act * fc * (1.0 - D)
            kf = k * aF * F * (1.0 - D)
            kd = k * D
            q0 = q
            for _ in range(nsub):
                f1 = ka * (lin * q - q * q * q + fld) - kf * q + kd * (qs - q)
                qm = q + 0.5 * hs * f1
                f2 = ka * (lin * qm - qm * qm * qm + fld) - kf * qm + kd * (qs - qm)
                q = q + hs * f2
            q = min(max(q, -1.6), 1.6)
            opposed = (q0 * sw < 0.0) and (act > 0.0)
            loss = 0.0
            forced = False
            if opposed:
                if q0 * q <= 0.0:
                    loss = abs(q0)
                elif abs(q) < abs(q0):
                    loss = abs(q0) - abs(q)
                lin_eff = lin - (aF * F / (act * fc) if act * fc > 1e-9 else 1e9)
                forced = lin_eff <= 3.0 * (0.5 * abs(fld)) ** (2.0 / 3.0)
            opp = max(0.0, -q0 * act * sw)
            dlog = (gamma0 + gF * F) * opp * dt + (loss if forced else 0.0)
            F = 1.0 - (1.0 - F) * np.exp(-dlog)
            src_col = delta * (J if use_J > 0.5 else 1.0) * loss / dt
            m = min(max(0.5 * (1.0 - (1.0 if sw >= 0 else -1.0) * q), 0.0), 1.0)
            src_lim = k_lim * max(tau - L, 0.0) / TAU_REF * m
            D = 1.0 - (1.0 - D) * np.exp(-(src_col + src_lim) * dt)
            R = R * np.exp(-(k_R * (src_col + src_lim) + k_rt * max(tau - Lmat, 0.0) / TAU_REF) * dt)
            out[0, s, j] = q; out[1, s, j] = J; out[2, s, j] = F; out[3, s, j] = D; out[4, s, j] = R
    return out


def observables(rec, P, forder, grat):
    q, J, F, D, R = rec
    Da, Dc, c_ar, ar_n = P[IDX["Da"]], P[IDX["Dc"]], P[IDX["c_ar"]], P[IDX["ar_n"]]
    f = np.asarray(forder, float)[None, :]
    Dneg = np.where(np.asarray(grat)[None, :], Da, Dc)
    angle = 45.0 - f * np.where(q >= 0, Da * q, Dneg * q)
    ar = ar_n + c_ar * np.abs(angle - 45.0) / 45.0
    return dict(q=q, J=J, F=F, D=D, R=R, angle=angle, ar=ar, ci=1.0 - D, retention=R)


class Fine(F.SubProblem):
    """The two-well model on the sub-stepped record, each value read at its own time."""
    SIGNED_NONFINITE = True

    def setup(self):
        self.spec = MAIN
        self.free = list(MAIN["free"])
        self.lo = np.array([BOUNDS[n][1] for n in self.free])
        self.hi = np.array([BOUNDS[n][2] for n in self.free])
        self.x0 = np.array([BOUNDS[n][0] for n in self.free])
        fx = dict(FIXED, **self.spec.get("fixed", {}))
        self.base = np.array([fx.get(n, BOUNDS[n][0] if n in BOUNDS else 0.0) for n in ALL])

    def full(self, x):
        P = self.base.copy()
        for n, v in zip(self.free, x):
            P[IDX[n]] = v
        return P

    def sim(self, x):
        P = self.full(x)
        rec = kernel_dt(self.sh_f, self.pp1_f, self.coc, self.bias, P, NSUB, self.dt)
        return observables(rec, P, self.order, self.bias != 0)
