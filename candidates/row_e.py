"""Rows e1 and e2: model L of this project's earlier modelling step (e1, as delivered, with its 10 hand-set
constants) and the same model with those constants fitted (e2, 'B0').

What it is. Four domain types N (native), A (ordered along the flow), C (ordered across), X (disordered),
N + A + C + X = 1; junction destabilisation J; junction damage D (connectivity = 1 - D); retention R; lagged
across drive pi_C. The superset of parameters, the flags, the kernel and the Variant class below are copied from
the kernel module of the backward-elimination step (itself adapted from model L's script); each variant fits
some parameters and holds the rest at the values of its spec (SPEC_L, SPEC_B0). The kernel records the state at
the END of each step; Fine runs it on footing.fine_arrays (one static sub-step first, then m sub-steps per
5-min record) and reads each value at its own time.

  e1 (L)   17 fitted, 17 held (10 hand-set constants, the Debye switch of Stefopoulos 2022 Eq. 2 with the
           constants DEB_* and OMEGA_PER_PA, and 6 values that switch a term off or follow a rule): k = 17
  e2 (B0)  31 fitted + 2 rules (activation off: a = 1 for tau > 0; damage only on cells not ordered as demanded),
           tanh switch: k = 33
m = 16 sub-steps per 5-min record for both.
"""
import numpy as np
from numba import njit

from . import footing as F

DT = F.DT
TAU_REF = 8.0        # Pa: unit of the excess-shear rates (a unit, not a parameter)

# Stefopoulos 2022 dual-frequency analogy (settings of the analogy, not measurements): used by model L's switch
# (flag sw = 1) only.
DEB_E0, DEB_EINF, DEB_EPERP, DEB_TAU = 0.5, 0.01, 0.2, 0.6
OMEGA_PER_PA = (1.1 * 1.4 + 6.3 * 8.0) / (1.4 ** 2 + 8.0 ** 2)      # model L's own linear map (not published)

# name: (start, lower, upper, meaning)
SUPER = {
    "k_a":     (0.05, 0.001, 2.0, "ordering rate (1/h)"),
    "kappa":   (10.0, 0.0, 3000.0, "recruitment of native domains by ordered ones (coupling)"),
    "t_p":     (1.5, 0.0, 6.0, "lag of the across-flow drive (h)"),
    "tau_x":   (3.0, 0.5, 9.0, "switch shear: along below, across above (Pa)"),
    "w_x":     (1.0, 0.02, 6.0, "width of the tanh switch (Pa)"),
    "k_f":     (1.0, 0.0, 20.0, "fast collapse rate while junctions are destabilised (1/h)"),
    "J_s":     (3.4, 1.0, 8.0, "junction-destabilisation threshold of the fast collapse (Pa)"),
    "w_J":     (0.1, 0.005, 1.5, "width of the logistic fast-collapse threshold (Pa)"),
    "t_J":     (1.0, 0.1, 6.0, "relaxation time of the junction set point (h)"),
    "k_s":     (0.4, 0.0, 5.0, "slow collapse rate (1/h)"),
    "lg_eps":  (-4.0, -9.0, -0.5, "log10 nucleation seed of the slow collapse"),
    "th_a":    (21.0, 10.0, 35.0, "mean angle in along domains (deg)"),
    "th_c":    (80.0, 60.0, 90.0, "mean angle in across domains (deg)"),
    "ar_n":    (1.85, 1.6, 2.1, "aspect ratio of native and disordered domains"),
    "g":       (1.5, 0.3, 4.0, "elongation per unit of domain order |cos 2 theta|"),
    "delta":   (3.0, 0.0, 20.0, "damage per unit of order collapsing through the fast route"),
    "k_h":     (0.1, 0.0, 2.0, "healing rate of junction damage (1/h)"),
    "k_l":     (2.0, 0.0, 100.0, "damage rate per 8 Pa of excess shear (1/h)"),
    "lim_coc": (5.5, 2.0, 12.0, "damage limit on flat COC (Pa)"),
    "lim_si":  (8.0, 2.0, 20.0, "damage limit on silicone (Pa)"),
    "d_grat":  (3.0, 0.0, 10.0, "rise of the damage limit on gratings (Pa)"),
    "w_l":     (0.4, 0.01, 3.0, "spread (logistic scale) of the damage limit (Pa)"),
    "k_r":     (0.5, 0.0, 5.0, "cells lost per unit of order collapsing through the fast route"),
    "k_t":     (0.05, 0.0, 2.0, "stripping rate per 8 Pa above tau_t (1/h)"),
    "tau_t":   (4.0, 0.0, 10.0, "stripping threshold (Pa)"),
    "k_d":     (0.02, 0.0, 2.0, "cell loss from damaged junctions at 8 Pa (1/h)"),
    "f_coc":   (0.5, 0.0, 1.5, "ordering speed on COC relative to silicone"),
    "a_grat":  (0.95, 0.0, 1.0, "fraction ordered along the grooves before flow"),
    "pi_grat": (0.5, 0.0, 1.5, "collapse damage and collapse cell loss on gratings relative to flat"),
    "k_cg":    (3.0, 0.0, 500.0, "re-ordering of isolated cells along the grooves (1/h)"),
    "z_nb":    (3.0, 0.5, 12.0, "exponent of D in the isolated-cell weight D^z"),
    "tau_a":   (0.5, 0.01, 1.39, "activation threshold (Pa)"),
    "tau50":   (0.51, 0.05, 1.39, "half-activation shear of the Hill activation (Pa)"),
    "n_act":   (4.5, 1.0, 8.0, "steepness of the Hill activation"),
}
SNAMES = list(SUPER)
S0 = np.array([SUPER[n][0] for n in SNAMES])
SLO = np.array([SUPER[n][1] for n in SNAMES])
SHI = np.array([SUPER[n][2] for n in SNAMES])
IDX = {n: i for i, n in enumerate(SNAMES)}

# act: 0 Hill(tau50, n_act) | 2 none (a = 1 for tau > 0) | 3 hard threshold at tau_a
# sw:  0 tanh((tau_x - tau)/w_x) | 1 Debye analogy with our linear map (reference only) | 2 step sign(tau_x - tau)
# jf:  1 logistic g(J) of width w_J averaged over the step | 2 hard threshold, exact time above J_s in the step
# si:  0 own silicone limit lim_si | 1 silicone limit = flat-COC limit | 2 no excess-shear damage on silicone
# lsm: 0 hard excess (tau - lim)+ | 1 expected excess for limits spread logistically (softplus, scale w_l)
# tt:  0 stripping threshold tau_t | 1 stripping threshold = the surface's damage limit
# mm:  1 excess damage only on domains not ordered as the shear demands (1 - M) | 0 on all domains
# route: 1 collapse damage and collapse loss from the fast route only | 0 from all collapse
# slow:  1 slow collapse k_s (eps + X) (nucleation + growth) | 0 first order k_s
FLAG_KEYS = ("act", "sw", "jf", "si", "lsm", "tt", "mm", "route", "slow")

_glx, _glw = np.polynomial.legendre.leggauss(6)
GL_X = 0.5 * (_glx + 1.0)
GL_W = 0.5 * _glw



@njit(cache=True)
def _logi(z):
    if z > 50.0:
        return 1.0
    if z < -50.0:
        return np.exp(z)
    return 1.0 / (1.0 + np.exp(-z))


@njit(cache=True)
def kern(shear, P, bias, fs, grat, coc, pp1, flags, dt, tau_ref):
    n_steps, n = shear.shape
    rec = np.zeros((8, n_steps, n))
    act_f, sw_f, j_f, si_f, l_sm, tt_f, mm_f, route_f, slow_f = (flags[0], flags[1], flags[2], flags[3], flags[4],
                                                                 flags[5], flags[6], flags[7], flags[8])
    for j in range(n):
        (k_a, kappa, t_p, tau_x, w_x, k_f, J_s, w_J, t_J, k_s, lg_eps, th_a0, th_c0, ar_n, g, delta, k_h, k_l,
         lim_coc, lim_si, d_grat, w_l, k_r, k_t, tau_t, k_d, f_coc, a_grat, pi_grat, k_cg, z_nb, tau_a, tau50,
         n_act) = P[:, j]
        eps = 10.0 ** lg_eps
        has_lim = True
        if coc[j]:
            lim = lim_coc
        elif si_f == 0:
            lim = lim_si
        elif si_f == 1:
            lim = lim_coc
        else:
            lim = 0.0
            has_lim = False
        prot = 1.0
        if grat[j]:
            lim += d_grat
            prot = pi_grat
        thr_t = lim if tt_f == 1 else tau_t
        has_t = has_lim if tt_f == 1 else True
        kfac = f_coc if coc[j] else 1.0
        f = fs[j]
        th_a = 45.0 - f * (45.0 - th_a0)
        th_c = 90.0 - th_a if grat[j] else 45.0 + f * (th_c0 - 45.0)
        s_a = abs(np.cos(2.0 * np.deg2rad(th_a)))
        s_c = abs(np.cos(2.0 * np.deg2rad(th_c)))
        pre = 0.0
        if grat[j]:
            pre = a_grat if bias[j] > 0 else -a_grat
        A = pre if pre > 0 else 0.0
        C = -pre if pre < 0 else 0.0
        X = 0.0
        N = 1.0 - A - C
        J = 0.0
        tau_h = 0.0
        D = 0.0
        R = 1.0
        pi_c = 0.0
        decJ = np.exp(-dt / t_J)
        for k in range(n_steps):
            tau = shear[k, j]
            J = abs(tau - tau_h)
            tau_h = tau - (tau - tau_h) * decJ
            if pp1[k, j]:
                J = 0.0
                tau_h = tau
            # activation
            if tau <= 0.0:
                act = 0.0
            elif act_f == 0:
                act = tau ** n_act / (tau ** n_act + tau50 ** n_act)
            elif act_f == 3:
                act = 1.0 if tau > tau_a else 0.0
            else:
                act = 1.0
            # switch
            if sw_f == 0:
                sw = np.tanh((tau_x - tau) / w_x)
            elif sw_f == 2:
                sw = 1.0 if tau < tau_x else (-1.0 if tau > tau_x else 0.0)
            else:
                om = OMEGA_PER_PA * tau
                de = DEB_EINF + (DEB_E0 - DEB_EINF) / (1.0 + (om * DEB_TAU) ** 2) - DEB_EPERP
                om8 = OMEGA_PER_PA * 8.0
                de8 = DEB_EINF + (DEB_E0 - DEB_EINF) / (1.0 + (om8 * DEB_TAU) ** 2) - DEB_EPERP
                sw = de / abs(de8)
            iso = D ** z_nb if D > 0.0 else 0.0
            pref = act * sw
            pp = pref if pref > 0 else 0.0
            pm = -pref if pref < 0 else 0.0
            if t_p > 1e-6:
                pi_c = pi_c + (pm - pi_c) * (1.0 - np.exp(-dt / t_p))
            else:
                pi_c = pm
            r_na = k_a * pp * (1.0 + kappa * A) * kfac
            r_nc = k_a * min(pm, pi_c) * (1.0 + kappa * C) * kfac
            # fast collapse: rate k_f while J exceeds J_s; J relaxes within the step as J exp(-s/t_J)
            fast = 0.0
            if k_f > 0.0:
                if j_f == 2:
                    if J > J_s:
                        fr = t_J * np.log(J / J_s) / dt
                        fast = k_f * (fr if fr < 1.0 else 1.0)
                else:
                    for q in range(6):
                        fast += GL_W[q] * _logi((J * np.exp(-GL_X[q] * dt / t_J) - J_s) / w_J)
                    fast *= k_f
            if slow_f == 1:
                spread = k_s * (eps + X)
            else:
                spread = k_s
            r_ax = pm * (fast + spread)
            r_cx = pp * (fast + spread)
            if route_f == 1:
                w_f = fast / (fast + spread) if fast + spread > 0 else 0.0
            else:
                w_f = 1.0
            out_n = r_na + r_nc
            fn = 1.0 - np.exp(-out_n * dt)
            n_a = N * fn * r_na / out_n if out_n > 0 else 0.0
            n_c = N * fn * r_nc / out_n if out_n > 0 else 0.0
            a_x = A * (1.0 - np.exp(-r_ax * dt))
            c_x = C * (1.0 - np.exp(-r_cx * dt))
            x_a = 0.0
            x_c = 0.0
            if grat[j] and k_cg > 0.0:
                fx = 1.0 - np.exp(-k_cg * iso * dt)
                if bias[j] > 0:
                    x_a = X * fx
                else:
                    x_c = X * fx
            A = A - a_x + n_a + x_a
            C = C - c_x + n_c + x_c
            X = X + a_x + c_x - x_a - x_c
            N = 1.0 - A - C - X
            if N < 0.0:
                N = 0.0
            collapse = w_f * (a_x * s_a + c_x * s_c) / dt
            matched = A if pref >= 0 else C
            src = prot * delta * collapse
            if has_lim and k_l > 0.0:
                ovl = tau - lim
                if l_sm == 1:
                    zl = ovl / w_l
                    ovl = w_l * (zl + np.log1p(np.exp(-zl))) if zl > 0 else w_l * np.log1p(np.exp(zl))
                if ovl > 0:
                    src += k_l * ovl / tau_ref * ((1.0 - matched) if mm_f == 1 else 1.0)
            D = 1.0 - (1.0 - D) * np.exp(-src * dt)
            D = D * np.exp(-k_h * dt)
            loss = prot * k_r * collapse + k_d * D * tau / tau_ref
            if has_t:
                ovt = tau - thr_t
                if ovt > 0:
                    loss += k_t * ovt / tau_ref
            R = R * np.exp(-loss * dt)
            rec[0, k, j] = N
            rec[1, k, j] = A
            rec[2, k, j] = C
            rec[3, k, j] = X
            rec[4, k, j] = J
            rec[5, k, j] = D
            rec[6, k, j] = R
            rec[7, k, j] = fast
    return rec


class Variant:
    """Which superset parameters are fitted, the values of the fixed ones, and the flags.
    extra_k counts parameters fitted outside least squares (the step switch's interval)."""

    def __init__(self, name, free, fixed, flags, extra_k=0):
        self.name, self.free = name, list(free)
        self.fixed = {k: float(v) for k, v in dict(fixed).items()}
        self.flags = {k: int(v) for k, v in dict(flags).items()}
        self.extra_k = int(extra_k)
        self.ifree = np.array([IDX[k] for k in self.free], int)
        self.base = S0.copy()
        for k, v in self.fixed.items():
            self.base[IDX[k]] = v
        self.lo, self.hi = SLO[self.ifree], SHI[self.ifree]
        self.x0 = np.clip(self.base[self.ifree], self.lo, self.hi)

    def full(self, x):
        th = self.base.copy()
        th[self.ifree] = x
        return th

    @property
    def k(self):
        return len(self.free) + self.extra_k

    def spec(self):
        return dict(name=self.name, free=self.free, fixed=self.fixed, flags=self.flags, extra_k=self.extra_k)

    def with_(self, name=None, drop=(), add=(), fix=None, flags=None, extra_k=None):
        free = [p for p in self.free if p not in drop] + [p for p in add if p not in self.free]
        fx = dict(self.fixed)
        for p in add:
            fx.pop(p, None)
        fx.update(fix or {})
        fl = dict(self.flags)
        fl.update(flags or {})
        return Variant(name or self.name, free, fx, fl, self.extra_k if extra_k is None else extra_k)




# Variants of the table (specs of the backward-elimination step's reference fits)
SPEC_L = dict(name="L", free=["k_a", "kappa", "k_f", "k_s", "lg_eps", "th_a", "th_c", "g", "delta", "k_l", "lim_coc",
                              "d_grat", "w_l", "k_r", "k_t", "k_d", "k_cg"],
              fixed={"t_p": 1.86, "t_J": 1.0, "J_s": 3.45, "w_J": 0.03, "tau50": 0.51, "n_act": 4.5,
                     "k_h": 1.0 / 12.0, "z_nb": 6.0, "lim_si": 14.0, "tau_t": 4.0, "f_coc": 0.0, "a_grat": 1.0,
                     "pi_grat": 0.0, "ar_n": 1.85, "tau_x": 3.0, "w_x": 1.0, "tau_a": 0.5},
              flags=dict(act=0, sw=1, jf=1, si=0, lsm=1, tt=0, mm=1, route=1, slow=1), extra_k=0)
# tau_x, w_x and tau_a are not used by the Debye switch (sw = 1) and the Hill activation (act = 0) of L
SPEC_B0 = dict(name="B0", free=["k_a", "kappa", "t_p", "tau_x", "w_x", "k_f", "J_s", "w_J", "t_J", "k_s", "lg_eps",
                                "th_a", "th_c", "ar_n", "g", "delta", "k_h", "k_l", "lim_coc", "lim_si", "d_grat",
                                "w_l", "k_r", "k_t", "tau_t", "k_d", "f_coc", "a_grat", "pi_grat", "k_cg", "z_nb"],
               fixed={"tau_a": 0.5, "tau50": 0.51, "n_act": 4.5},
               flags=dict(act=2, sw=0, jf=1, si=0, lsm=1, tt=0, mm=1, route=1, slow=1), extra_k=2)
# tau_a, tau50 and n_act are not used with the activation off (act = 2)
SPECS = {"e1": SPEC_L, "e2": SPEC_B0}
M_C = 16


def variant(spec):
    return Variant(spec["name"], spec["free"], spec["fixed"], spec["flags"], spec.get("extra_k", 0))


class Fine(F.SubProblem):
    """Model L (kind 'e1') or B0 ('e2') on the sub-stepped record, each value read at its own time."""

    def __init__(self, kind="e1", role="train", m=M_C, footing="table", exclude=(), v=None):
        self.v = variant(SPECS[kind]) if v is None else v
        super().__init__(role, m, footing, exclude)

    def setup(self):
        self.free, self.lo, self.hi, self.x0 = self.v.free, self.v.lo, self.v.hi, self.v.x0
        self.fl = np.array([self.v.flags[k] for k in FLAG_KEYS], np.int64)

    def sim(self, x):
        th = self.v.full(x)
        n = self.sh_f.shape[1]
        P = np.ascontiguousarray(np.broadcast_to(th[:, None], (len(SNAMES), n)))
        rec = kern(self.sh_f, P, self.bias, self.order, self.grat, self.coc, self.pp1_f, self.fl, self.dt, TAU_REF)
        out = dict(zip(("N", "A", "C", "X", "J", "D", "R", "fast"), rec))
        p = dict(zip(SNAMES, th))
        fs, grat = self.order, self.grat
        th_a = 45.0 - fs * (45.0 - p["th_a"])
        th_c = np.where(grat, 90.0 - th_a, 45.0 + fs * (p["th_c"] - 45.0))
        s_a = np.abs(np.cos(2 * np.deg2rad(th_a)))
        s_c = np.abs(np.cos(2 * np.deg2rad(th_c)))
        out["angle"] = out["A"] * th_a + out["C"] * th_c + (out["N"] + out["X"]) * 45.0
        out["ar"] = p["ar_n"] + p["g"] * (out["A"] * s_a + out["C"] * s_c)
        out["ci"] = 1.0 - out["D"]
        out["retention"] = out["R"]
        return out
