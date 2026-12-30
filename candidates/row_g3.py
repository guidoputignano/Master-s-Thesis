"""Row g3: the plain first-order compartment model of this project's earlier modelling (S18: 18 fitted
parameters, four domain types with first-order transfers only).

What it is. The parameter superset, the held values, the integrator and the Variant class below are copied
from that model's script ('stripped model'). The model, from that script's docstring
(fractions N native, A along, C across, X disordered; N + A + C + X = 1):

preference   p = (1-D) a(tau) tanh((tau_x - tau)/w) + b beta_s,   a = tau^2/(tau^2 + tau_a^2)
ordering     N->A at k_o phi_s p+ ;  N->C at k_o phi_s min(p-, pi),  dpi/dt = (p- - pi)/t_p
collapse     A->X at p- [k_f (J - dc)+ + k_s (eps + X)] ;  C->X at p+ [same]
             dJ/dt = |dtau/dt| - J/t_J   (J in Pa: the shear change of about the last hour; PP1: J = 0)
damage       dD/dt = (1-D)[pi_s delta Cf + k_l (tau - tau_l,s)+/tau_ref (1 - M)] - k_h D (1 - X)
retention    dR/dt = -R [k_d D tau/tau_ref + k_t (tau - tau_t)+/tau_ref]
observables  angle = A th_A + C th_C + 45 (N + X);  AR = ar_n + g (A |cos 2th_A| + C |cos 2th_C|);
             connectivity = 1 - D;  retention = R
Cf: order lost per hour through the fast (destabilised) route; M: the fraction ordered as p demands.
X does not re-order.

k = 18 (S_FREE); held: S_FIXED and TAU_A; the across ordering rate is tied to the along rate (S_TIES).
The kernel records the state at the END of each step; m = 16 sub-steps per 5-min record.
"""
import numpy as np
from numba import njit

from . import footing as F

TAU_A = 0.5                # Pa, activation: no ordering without flow (held)
TAU_REF = 8.0              # Pa, scale of k_l, k_t, k_d (a unit)
M_C = 16

# ---------------------------------------------------------------------------------------------
# Parameter superset. S frees 18 of them; the others are held (S_FIXED).
# (start, lower, upper, meaning; bound reason)
# ---------------------------------------------------------------------------------------------
SUPER = {
    "tau_x":   (3.0, 2.0, 6.0, "switch shear (Pa); bounds as the full model, lower from Baeyens 2015"),
    "w_x":     (1.0, 0.3, 1.5, "width of the switch (Pa); fixed 1 in S (freeing it: no gain)"),
    "k_a":     (0.3, 0.03, 2.0, "ordering rate k_o (1/h); bounds as the full model's k_ord"),
    "k_c":     (0.3, 0.03, 3.0, "across-flow ordering rate; tied to k_a in S (untying: -2 chi2)"),
    "t_p":     (1.5, 0.0, 4.0, "lag of across-flow ordering (h); 0 = none; <= 4 h as the full model "
                               "(the live trace, Stef. Fig. S5, already orders across at 2-4 h)"),
    "kappa":   (0.0, 0.0, 6.0, "recruitment by ordered neighbours (full-model term); 0 in S"),
    "k_f":     (1.0, 0.0, 10.0, "fast collapse per Pa of recent shear change above dc (1/(h Pa))"),
    "dc":      (3.5, 0.5, 8.0, "recent shear change that destabilises junctions (Pa); spans all steps in the data"),
    "t_J":     (1.0, 0.2, 4.0, "memory of shear changes (h); fixed 1 h in S (freeing it: no gain)"),
    "k_s":     (0.5, 0.0, 2.0, "spreading of disorder into opposed order (1/h); as the full model's k_sp"),
    "lg_eps":  (-3.0, -6.0, -0.5, "log10 seed of the spreading; full model [-5,-0.5], widened"),
    "th_a":    (18.0, 12.0, 24.0, "mean angle in along domains (deg); as the full model"),
    "th_c":    (84.0, 78.0, 88.0, "mean angle in across domains (deg); as the full model"),
    "ar_n":    (1.85, 1.75, 1.95, "aspect ratio of native/disordered domains; fixed 1.85 in S (measured at t=0)"),
    "g":       (1.5, 0.5, 3.0, "elongation per unit of domain order |cos 2 theta| (ordered AR 2.35-4.85)"),
    "delta":   (2.0, 0.0, 15.0, "damage per unit of order collapsing through the fast route; full [0,12], widened"),
    "k_h":     (0.1, 0.0, 1.0, "healing of damage (1/h); full [0,0.6], widened"),
    "k_l":     (1.0, 0.0, 6.0, "damage rate per 8 Pa above the limit, on mismatched domains (1/h); full [0,4], widened"),
    "lim_si":  (8.0, 4.0, 14.0, "limit on silicone (Pa); fixed 8 in S: not identified (freeing it: no gain), "
                                "the full model's best fit sits at this value"),
    "lim_coc": (5.0, 2.5, 9.0, "limit on flat COC (Pa); as the full model"),
    "d_grat":  (3.0, 0.0, 8.0, "rise of the limit on gratings (Pa); as the full model"),
    "k_r":     (0.3, 0.0, 3.0, "cells lost per unit of order collapsing (full-model term); 0 in S"),
    "k_t":     (0.05, 0.0, 1.0, "cells stripped per h per 8 Pa above tau_t; as the full model"),
    "tau_t":   (4.0, 1.5, 10.0, "stripping threshold (Pa); fixed 4 in S: no cells lost at 4 Pa on either COC "
                                "surface (Rob. Fig. 7); freeing it returns 4.0"),
    "f_coc":   (0.0, 0.0, 1.5, "ordering speed on COC; 0 in S (full model: 0.03, its lower bound)"),
    "b_topo":  (0.0, 0.0, 1.5, "orientation bias of gratings; as the full model"),
    "a_grat":  (1.0, 0.6, 1.0, "static fraction ordered by gratings; 1 in S (full model: 1.0, its bound)"),
    "pi_grat": (0.0, 0.0, 1.0, "collapse damage on gratings relative to flat; 0 in S (full model: 0.03, its bound)"),
    "k_rd":    (0.0, 0.0, 2.0, "cell loss from damaged junctions k_d at 8 Pa (1/h); as the full model's k_rd"),
}
SNAMES = list(SUPER)
S0 = np.array([SUPER[n][0] for n in SNAMES])
SLO = np.array([SUPER[n][1] for n in SNAMES])
SHI = np.array([SUPER[n][2] for n in SNAMES])

# flags: rev 0 none / 1 full model's (broken junctions align along the flow) / 2 S (broken junctions
# lose the collective cue, grooves keep theirs); d_exp: power of D in the reversion; heal_X:
# frustrated domains block healing; odmg: damage slows ordering (full-model term)
FLAGS0 = dict(rev=2, d_exp=1, heal_X=1, odmg=0)

S_FREE = ["tau_x", "k_a", "t_p", "k_f", "dc", "k_s", "lg_eps", "th_a", "th_c", "g", "delta", "k_h",
          "k_l", "lim_coc", "d_grat", "b_topo", "k_t", "k_rd"]
S_FIXED = dict(w_x=1.0, t_J=1.0, ar_n=1.85, lim_si=8.0, tau_t=4.0, kappa=0.0, k_r=0.0, f_coc=0.0,
               a_grat=1.0, pi_grat=0.0)
S_TIES = dict(k_c="k_a")


# ---------------------------------------------------------------------------------------------
# Integrator (exponential, conservative steps of length dt; one column per protocol)
# ---------------------------------------------------------------------------------------------
def _kern(shear, P, bias, fs, grat, coc, pp1, flags, dt, tau_a, tau_ref):
    n_steps, n = shear.shape
    rec = np.zeros((8, n_steps, n))
    rev, d_exp, heal_X, odmg = flags[0], flags[1], flags[2], flags[3]
    for j in range(n):
        (tau_x, w_x, k_a, k_c, t_p, kappa, k_f, dc, t_J, k_s, lg_eps, th_a0, th_c0, ar_n, g, delta, k_h,
         k_l, lim_si, lim_coc, d_grat, k_r, k_t, tau_t, f_coc, b_topo, a_grat, pi_grat, k_rd) = P[:, j]
        eps = 10.0 ** lg_eps
        lim = lim_coc if coc[j] else lim_si
        prot = 1.0
        if grat[j]:
            lim += d_grat
            prot = pi_grat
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
        D = 0.0
        R = 1.0
        prime = 0.0
        prev = 0.0
        decJ = np.exp(-dt / t_J)
        for k in range(n_steps):
            tau = shear[k, j]
            J = J * decJ + abs(tau - prev)
            if pp1[k, j]:
                J = 0.0
            prev = tau
            act = tau * tau / (tau * tau + tau_a * tau_a)
            coll = act * np.tanh((tau_x - tau) / w_x)
            if rev == 1:
                dn = D ** d_exp
                pref = (1.0 - dn) * coll + dn * act + bias[j] * b_topo
            elif rev == 2:
                dn = D ** d_exp
                pref = (1.0 - dn) * coll + bias[j] * b_topo
            else:
                pref = coll + bias[j] * b_topo
            pp = pref if pref > 0 else 0.0
            pm = -pref if pref < 0 else 0.0
            if t_p > 1e-6:
                prime = prime + (pm - prime) * (1.0 - np.exp(-dt / t_p))
            else:
                prime = pm
            om = (1.0 - D) if odmg else 1.0
            r_na = k_a * pp * (1.0 + kappa * A) * kfac * om
            r_nc = k_c * min(pm, prime) * (1.0 + kappa * C) * kfac * om
            ov = J - dc
            fast = k_f * ov if ov > 0 else 0.0
            spread = k_s * (eps + X)
            r_ax = pm * (fast + spread)
            r_cx = pp * (fast + spread)
            w_f = fast / (fast + spread) if fast + spread > 0 else 0.0
            out_n = r_na + r_nc
            fn = 1.0 - np.exp(-out_n * dt)
            n_a = N * fn * r_na / out_n if out_n > 0 else 0.0
            n_c = N * fn * r_nc / out_n if out_n > 0 else 0.0
            a_x = A * (1.0 - np.exp(-r_ax * dt))
            c_x = C * (1.0 - np.exp(-r_cx * dt))
            A = A - a_x + n_a
            C = C - c_x + n_c
            X = X + a_x + c_x
            N = 1.0 - A - C - X
            if N < 0.0:
                N = 0.0
            collapse = w_f * (a_x * s_a + c_x * s_c) / dt
            matched = A if pref >= 0 else C
            ovl = tau - lim
            src = prot * delta * collapse + (k_l * ovl / tau_ref * (1.0 - matched) if ovl > 0 else 0.0)
            D = 1.0 - (1.0 - D) * np.exp(-src * dt)
            hx = (1.0 - X) if heal_X else 1.0
            D = D * np.exp(-k_h * hx * dt)
            ovt = tau - tau_t
            loss = prot * k_r * collapse + (k_t * ovt / tau_ref if ovt > 0 else 0.0) + k_rd * D * tau / tau_ref
            R = R * np.exp(-loss * dt)
            rec[0, k, j] = N; rec[1, k, j] = A; rec[2, k, j] = C; rec[3, k, j] = X
            rec[4, k, j] = J; rec[5, k, j] = D; rec[6, k, j] = R; rec[7, k, j] = pref
    return rec


kern = njit(cache=True)(_kern)


class Variant:
    def __init__(self, name, free, fixed, flags=None, ties=None):
        self.name, self.free = name, list(free)
        self.fixed, self.ties = dict(fixed), dict(ties or {})
        self.flags = dict(FLAGS0, **(flags or {}))
        self.ifree = np.array([SNAMES.index(k) for k in self.free])
        self.base = S0.copy()
        for k, v in self.fixed.items():
            self.base[SNAMES.index(k)] = v
        self.lo, self.hi = SLO[self.ifree], SHI[self.ifree]
        self.x0 = np.clip(S0[self.ifree], self.lo, self.hi)

    def full(self, x):
        th = self.base.copy()
        th[self.ifree] = x
        for tgt, src in self.ties.items():
            th[SNAMES.index(tgt)] = th[SNAMES.index(src)]
        return th

    @property
    def k(self):
        return len(self.free)

    def spec(self):
        return dict(name=self.name, free=self.free, fixed=self.fixed, flags=self.flags, ties=self.ties)


def S_variant(name="S", drop=(), fix=None, flags=None, ties=None, add=()):
    free = [p for p in S_FREE if p not in drop] + list(add)
    fixed = dict(S_FIXED)
    fixed.update(fix or {})
    for p in free:
        fixed.pop(p, None)
    return Variant(name, free, fixed, flags=flags, ties=S_TIES if ties is None else ties)


class Fine(F.SubProblem):
    """S18 on the sub-stepped record, each value read at its own time."""
    SIGNED_NONFINITE = True

    def setup(self):
        self.v = S_variant()
        self.free = list(self.v.free)
        self.lo, self.hi, self.x0 = self.v.lo.copy(), self.v.hi.copy(), self.v.x0.copy()

    def sim(self, x):
        th = self.v.full(x)
        n = self.sh_f.shape[1]
        P = np.ascontiguousarray(np.broadcast_to(th[:, None], (len(SNAMES), n)))
        fl = np.array([self.v.flags[k] for k in ("rev", "d_exp", "heal_X", "odmg")], np.int64)
        rec = kern(self.sh_f, P, self.bias, self.order, self.grat, self.coc, self.pp1_f, fl, self.dt, TAU_A,
                   TAU_REF)
        out = dict(zip(("N", "A", "C", "X", "J", "D", "R", "pref"), rec))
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
