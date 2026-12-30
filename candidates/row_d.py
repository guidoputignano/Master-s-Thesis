"""Row d: the 'merged' candidate, a monolayer model without a separate disordered state (25 parameters).

What it is. A candidate of this project's earlier model-selection step: unordered cells (native or disordered
alike) form one compartment U = 1 - A - C. The parameter superset, the kernel and the Variant class below are
copied from that step's script; the variant fitted for the table is SPEC (all 25 parameters free, the switch
shear tau_x bounded to 5.05-5.95 Pa). The problem on sub-steps (Fine) reads each value at its own time.

STATE (fractions of the monolayer, then scalars)
  A  ordered along the flow;  C  ordered across the flow;  U = 1 - A - C  unordered
  J  junction destabilisation after a change of shear, J = |tau - tau_h|, tau_h relaxing to tau with t_J;
     the Src inhibitor PP1 holds J = 0
  pi lag of the across-flow drive (first order, t_p)
  D  junction damage (connectivity index = 1 - D);  R cells retained

RULES (flags of SPEC: lag 0, gate 3, slow 2, dmg 1, lsm 1, si 0, cg 1, mir 1, rhoc 0, xst 0)
  drive        p = +1 for 0 < tau < tau_x (along), -1 for tau > tau_x (across), 0 without flow
  ordering     U -> A at k_a p+ (1 + kappa A) g(D);  U -> C at k_a min(p-, pi) (1 + kappa C) g(D),
               gate g(D) = (1 - D/D_c)+
  fast collapse  opposed order -> U at k_f (J - J*)+;  J* is not free in SPEC (OFF value 0), so k_f J
  damage       dD/dt = (1 - D) [pi_s delta (order lost per h) + k_l (tau - lim)+/8 Pa (1 - M)] - k_h D,
               smooth excess w_l ln(1 + e^((tau - lim)/w_l)), lim = lim_coc on COC (+ d_grat on gratings)
  guidance     on gratings U -> groove direction at k_cg D
  retention    dR/dt = -R [pi_s k_r (order lost per h) + k_d D tau/8 Pa + k_t (tau - tau_t)+/8 Pa]
  observables  angle = A th_a + C th_c + 45 U (th_c = 90 - th_a on gratings);
               AR = ar_n + g (A |cos 2 th_a| + C |cos 2 th_c|);  CI = 1 - D;  R
m = 16 sub-steps per 5-min record (chi2 changes by -0.001 when m is doubled).
"""
import numpy as np
from numba import njit

from . import footing as F

DT = F.DT
TAU_REF = 8.0        # Pa: unit of the excess-shear rates (a unit, not a parameter)

SPEC = dict(name="M", free=["tau_x", "k_a", "kappa", "t_p", "D_c", "t_J", "k_f", "delta", "k_h", "k_l", "lim_coc",
                            "d_grat", "w_l", "pi_grat", "a_grat", "k_cg", "f_coc", "k_r", "k_d", "k_t", "tau_t",
                            "th_a", "th_c", "g", "ar_n"],
            flags=dict(lag=0, gate=3, slow=2, dmg=1, lsm=1, si=0, cg=1, mir=1, rhoc=0, xst=0), fixed={},
            bounds={"tau_x": (5.05, 5.95)})     # tau_x bounded to the 5-6 Pa interval between training shears
M_C = 16

# ---------------------------------------------------------------------------------------------
# Parameter superset: (start, lower, upper, meaning). Every parameter is either fitted or switched off by
# a flag / a value that removes its term (OFF).
# ---------------------------------------------------------------------------------------------
SUPER = {
    "tau_x":   (2.7, 1.0, 7.0, "switch shear between along and across drive (Pa)"),
    "k_a":     (0.05, 0.001, 3.0, "ordering rate (1/h)"),
    "kappa":   (20.0, 0.0, 300.0, "recruitment by ordered area (cooperative ordering)"),
    "rho_c":   (1.0, 0.1, 10.0, "across/along ordering rate ratio"),
    "t_p":     (1.5, 0.05, 8.0, "lag of the across drive (h)"),
    "J_g":     (3.0, 0.3, 20.0, "junction transient that stops ordering (Pa) (lag form 2)"),
    "m_g":     (1.0, 0.1, 12.0, "exponent of the connectivity gate (1 - D)^m (gate form 2)"),
    "D_c":     (0.5, 0.02, 1.0, "damage that stops ordering, gate (1 - D/D_c)+ (gate form 3)"),
    "t_J":     (1.0, 0.1, 8.0, "relaxation time of the junction transient (h)"),
    "k_f":     (1.0, 0.0, 30.0, "fast collapse per Pa of transient above J* (1/h/Pa)"),
    "J_s":     (3.0, 0.3, 8.0, "threshold of the junction transient J* (Pa)"),
    "k_s":     (0.3, 0.0, 5.0, "slow collapse rate (1/h)"),
    "lg_eps":  (-4.0, -12.0, -0.3, "log10 seed of the slow collapse"),
    "delta":   (3.0, 0.0, 40.0, "damage per unit of order lost (collapse)"),
    "k_h":     (0.05, 0.0, 1.0, "healing rate of damage (1/h)"),
    "k_l":     (2.0, 0.0, 100.0, "damage rate per 8 Pa of excess shear on mismatched area (1/h)"),
    "lim_coc": (5.0, 2.0, 9.0, "excess-shear limit on COC (Pa)"),
    "d_grat":  (3.0, 0.0, 8.0, "rise of the limit on gratings (Pa)"),
    "w_l":     (0.3, 0.02, 3.0, "spread of the limit (Pa) (smooth excess)"),
    "lim_si":  (12.0, 4.0, 25.0, "excess-shear limit on silicone (Pa)"),
    "pi_grat": (0.2, 0.0, 1.0, "collapse damage and collapse cell loss on gratings relative to flat"),
    "a_grat":  (0.9, 0.0, 1.0, "static fraction ordered along the grooves"),
    "k_cg":    (1.0, 0.0, 50.0, "contact guidance of unordered cells on gratings (1/h)"),
    "m_cg":    (3.0, 0.3, 12.0, "exponent of damage in contact guidance (D^m)"),
    "f_coc":   (0.5, 0.0, 1.5, "ordering speed on COC relative to silicone"),
    "k_r":     (0.5, 0.0, 5.0, "cells lost per unit of order lost through collapse"),
    "k_d":     (0.05, 0.0, 3.0, "cell loss from damaged junctions at 8 Pa (1/h)"),
    "k_t":     (0.05, 0.0, 2.0, "cell stripping per 8 Pa above tau_t (1/h)"),
    "tau_t":   (4.0, 0.0, 10.0, "stripping threshold (Pa)"),
    "th_a":    (21.0, 10.0, 30.0, "mean angle of along-ordered area (deg)"),
    "th_c":    (81.0, 70.0, 89.5, "mean angle of across-ordered area (deg)"),
    "g":       (1.5, 0.2, 4.0, "elongation per unit of order |cos 2 theta|"),
    "ar_n":    (1.85, 1.6, 2.1, "aspect ratio of unordered area"),
    "k_x":     (0.0, 0.0, 3.0, "ALT model: re-ordering rate of disordered area X (1/h)"),
}
SNAMES = list(SUPER)
S0 = np.array([SUPER[n][0] for n in SNAMES])
SLO = np.array([SUPER[n][1] for n in SNAMES])
SHI = np.array([SUPER[n][2] for n in SNAMES])
IX = {n: i for i, n in enumerate(SNAMES)}

# flags
#  lag   0 first-order lag pi (t_p) | 1 none | 2 ordering stopped while J > J_g: factor (1 - J/J_g)+
#  gate  0 none | 1 (1 - D) | 2 (1 - D)^m_g | 3 (1 - D/D_c)+
#  slow  0 k_s (eps + U) | 1 k_s (first order) | 2 none
#  dmg   0 damage from fast-route collapse only | 1 from all collapse
#  lsm   0 hard excess (tau - lim)+ | 1 smooth excess w_l ln(1 + e^((tau - lim)/w_l)) | 2 no excess-shear damage
#  si    0 no excess-shear damage on silicone | 1 silicone limit lim_si fitted
#  cg    0 none | 1 k_cg D | 2 k_cg D^m_cg
#  mir   0 same th_a, th_c on all surfaces | 1 on gratings th_c = 90 - th_a (mirror)
#  rhoc  0 across rate = along rate | 1 ratio rho_c fitted
#  xst   0 merged (no X) | 1 ALT: separate disordered state X fed by collapse, re-ordering at k_x (1 - D)
FLAG_KEYS = ("lag", "gate", "slow", "dmg", "lsm", "si", "cg", "mir", "rhoc", "xst")


@njit(cache=True)
def _excess(z, w, smooth):
    if smooth == 0:
        return z if z > 0.0 else 0.0
    zl = z / w
    if zl > 30.0:
        return z
    if zl < -30.0:
        return w * np.exp(zl)
    return w * np.log1p(np.exp(zl))


@njit(cache=True)
def _avg_excess_decay(J0, Js, tJ, dt):
    """Average over a step of (J0 exp(-s/tJ) - Js)+ for s in [0, dt] (exact)."""
    if J0 <= Js:
        return 0.0
    if Js <= 0.0:
        return J0 * tJ * (1.0 - np.exp(-dt / tJ)) / dt - Js
    s_star = tJ * np.log(J0 / Js)
    if s_star >= dt:
        return J0 * tJ * (1.0 - np.exp(-dt / tJ)) / dt - Js
    return (tJ * (J0 - Js) - Js * s_star) / dt


@njit(cache=True)
def kern(shear, P, n_end, bias, fs, grat, coc, pp1, flags, dt, tau_ref):
    n_steps, n = shear.shape
    rec = np.zeros((9, n_steps, n))
    lag_f, gate_f, slow_f, dmg_f, lsm_f, si_f, cg_f, mir_f, rho_f, xst_f = (
        flags[0], flags[1], flags[2], flags[3], flags[4], flags[5], flags[6], flags[7], flags[8], flags[9])
    for j in range(n):
        (tau_x, k_a, kappa, rho_c, t_p, J_g, m_g, D_c, t_J, k_f, J_s, k_s, lg_eps, delta, k_h, k_l, lim_coc,
         d_grat, w_l, lim_si, pi_grat, a_grat, k_cg, m_cg, f_coc, k_r, k_d, k_t, tau_t, th_a0, th_c0, g, ar_n,
         k_x) = P[:, j]
        eps = 10.0 ** lg_eps
        rho = rho_c if rho_f == 1 else 1.0
        has_lim = True
        if coc[j]:
            lim = lim_coc
        else:
            lim = lim_si
            if si_f == 0:
                has_lim = False
        if lsm_f == 2:
            has_lim = False
        prot = 1.0
        if grat[j]:
            lim += d_grat
            prot = pi_grat
        kfac = f_coc if coc[j] else 1.0
        f = fs[j]
        th_a = 45.0 - f * (45.0 - th_a0)
        if grat[j] and mir_f == 1:
            th_c = 90.0 - th_a
        else:
            th_c = 45.0 + f * (th_c0 - 45.0)
        s_a = abs(np.cos(2.0 * np.deg2rad(th_a)))
        s_c = abs(np.cos(2.0 * np.deg2rad(th_c)))
        A = 0.0
        C = 0.0
        if grat[j]:
            if bias[j] > 0:
                A = a_grat
            else:
                C = a_grat
        X = 0.0
        D = 0.0
        R = 1.0
        tau_h = 0.0
        pi_c = 0.0
        decJ = np.exp(-dt / t_J)
        decP = 1.0 - np.exp(-dt / t_p)
        for k in range(n_end[j]):
            tau = shear[k, j]
            J = abs(tau - tau_h)
            if pp1[k, j]:
                J = 0.0
                tau_h = tau
            else:
                tau_h = tau - (tau - tau_h) * decJ
            if tau <= 0.0:
                pp = 0.0
                pm = 0.0
            elif tau < tau_x:
                pp = 1.0
                pm = 0.0
            else:
                pp = 0.0
                pm = 1.0
            if lag_f == 0:
                pi_c = pi_c + (pm - pi_c) * decP
                pmd = min(pm, pi_c)
            else:
                pmd = pm
            G = 1.0
            if gate_f == 1:
                G = 1.0 - D
            elif gate_f == 2:
                G = (1.0 - D) ** m_g
            elif gate_f == 3:
                G = 1.0 - D / D_c
                if G < 0.0:
                    G = 0.0
            if lag_f == 2:
                gj = 1.0 - J / J_g
                if gj < 0.0:
                    gj = 0.0
                G = G * gj
            U = 1.0 - A - C - X
            if U < 0.0:
                U = 0.0
            r_na = k_a * pp * (1.0 + kappa * A) * G * kfac
            r_nc = k_a * rho * pmd * (1.0 + kappa * C) * G * kfac
            # collapse of opposed order
            fast = k_f * _avg_excess_decay(J, J_s, t_J, dt)
            if slow_f == 0:
                spread = k_s * (eps + (X if xst_f == 1 else U))
            elif slow_f == 1:
                spread = k_s
            else:
                spread = 0.0
            r_ax = pm * (fast + spread)
            r_cx = pp * (fast + spread)
            w_f = fast / (fast + spread) if fast + spread > 0 else 0.0
            out_n = r_na + r_nc
            fn = 1.0 - np.exp(-out_n * dt)
            n_a = U * fn * r_na / out_n if out_n > 0 else 0.0
            n_c = U * fn * r_nc / out_n if out_n > 0 else 0.0
            a_x = A * (1.0 - np.exp(-r_ax * dt))
            c_x = C * (1.0 - np.exp(-r_cx * dt))
            # contact guidance of unordered cells on gratings (cells without junctions)
            g_a = 0.0
            g_c = 0.0
            if grat[j] and cg_f > 0:
                if cg_f == 1:
                    rg = k_cg * D
                else:
                    rg = k_cg * D ** m_cg
                fg = 1.0 - np.exp(-rg * dt)
                gu = (U - n_a - n_c) * fg
                gx = X * fg
                if bias[j] > 0:
                    g_a = gu + gx
                else:
                    g_c = gu + gx
            else:
                gx = 0.0
            if xst_f == 1:
                # ALT: collapsed area enters X; X re-orders with the drive at k_x (1 - D)
                rx = k_x * (1.0 - D)
                ox = rx * (pp + pmd)
                fx = 1.0 - np.exp(-ox * dt)
                x_a = (X - gx) * fx * pp / (pp + pmd) if ox > 0 else 0.0
                x_c = (X - gx) * fx * pmd / (pp + pmd) if ox > 0 else 0.0
                A = A - a_x + n_a + g_a + x_a
                C = C - c_x + n_c + g_c + x_c
                X = X + a_x + c_x - x_a - x_c - gx
                if X < 0.0:
                    X = 0.0
            else:
                A = A - a_x + n_a + g_a
                C = C - c_x + n_c + g_c
            if A < 0.0:
                A = 0.0
            if C < 0.0:
                C = 0.0
            lost = (a_x * s_a + c_x * s_c) / dt
            if dmg_f == 0:
                lost_d = w_f * lost
            else:
                lost_d = lost
            matched = A if pp > 0 else (C if pm > 0 else 0.0)
            ovl = 0.0
            if has_lim:
                ovl = _excess(tau - lim, w_l, 1 if lsm_f == 1 else 0)
            src = prot * delta * lost_d + k_l * ovl / tau_ref * (1.0 - matched)
            D = 1.0 - (1.0 - D) * np.exp(-src * dt)
            D = D * np.exp(-k_h * dt)
            ovt = tau - tau_t
            loss = prot * k_r * lost_d + k_d * D * tau / tau_ref + (k_t * ovt / tau_ref if ovt > 0 else 0.0)
            R = R * np.exp(-loss * dt)
            rec[0, k, j] = max(1.0 - A - C - X, 0.0)
            rec[1, k, j] = A
            rec[2, k, j] = C
            rec[3, k, j] = X
            rec[4, k, j] = J
            rec[5, k, j] = D
            rec[6, k, j] = R
            rec[7, k, j] = pp - pm
            rec[8, k, j] = fast
    return rec


# value that switches a parameter's term off when the parameter is not fitted
OFF = dict(kappa=0.0, k_f=0.0, J_s=0.0, k_s=0.0, delta=0.0, k_h=0.0, k_l=0.0, d_grat=0.0, pi_grat=1.0,
           a_grat=0.0, k_cg=0.0, f_coc=1.0, k_r=0.0, k_d=0.0, k_t=0.0, tau_t=0.0, k_x=0.0, lg_eps=-12.0,
           t_p=0.05, rho_c=1.0, w_l=0.3, lim_si=25.0, m_g=1.0, D_c=1.0, J_g=20.0, m_cg=1.0, t_J=1.0)


class Variant:
    def __init__(self, name, free, flags, fixed=None, bounds=None):
        self.name = name
        self.bounds = dict(bounds or {})
        self.free = list(free)
        self.flags = dict(flags)
        self.fixed = dict(fixed or {})
        self.ifree = np.array([IX[k] for k in self.free], int)
        self.base = S0.copy()
        for k, v in OFF.items():
            self.base[IX[k]] = v
        for k, v in self.fixed.items():
            self.base[IX[k]] = v
        self.lo, self.hi = SLO[self.ifree].copy(), SHI[self.ifree].copy()
        for k, (a, b) in self.bounds.items():
            if k in self.free:
                self.lo[self.free.index(k)], self.hi[self.free.index(k)] = a, b
        x0 = S0[self.ifree].copy()
        for k, (a, b) in self.bounds.items():
            if k in self.free:
                x0[self.free.index(k)] = 0.5 * (a + b)
        self.x0 = np.clip(x0, self.lo, self.hi)

    def full(self, x):
        th = self.base.copy()
        th[self.ifree] = x
        return th

    @property
    def k(self):
        return len(self.free)

    def spec(self):
        return dict(name=self.name, free=self.free, flags=self.flags, fixed=self.fixed, bounds=self.bounds)



def variant(spec=SPEC):
    return Variant(spec["name"], spec["free"], spec["flags"], spec.get("fixed"),
                   {k: tuple(b) for k, b in spec.get("bounds", {}).items()})


class Fine(F.SubProblem):
    """The merged model on the sub-stepped record (footing.fine_arrays), each value read at its own time."""

    def __init__(self, v=None, role="train", m=M_C, footing="table", exclude=()):
        self.v = variant() if v is None else v
        super().__init__(role, m, footing, exclude)

    def setup(self):
        self.free, self.lo, self.hi, self.x0 = self.v.free, self.v.lo, self.v.hi, self.v.x0
        self.fl = np.array([self.v.flags[k] for k in FLAG_KEYS], np.int64)

    def sim(self, x):
        th = self.v.full(x)
        n = self.sh_f.shape[1]
        P = np.ascontiguousarray(np.broadcast_to(th[:, None], (len(SNAMES), n)))
        rec = kern(self.sh_f, P, self.n_end, self.bias, self.order, self.grat, self.coc, self.pp1_f, self.fl,
                   self.dt, TAU_REF)
        out = dict(zip(("U", "A", "C", "X", "J", "D", "R", "p", "fast"), rec))
        p = dict(zip(SNAMES, th))
        fs, grat = self.order, self.grat
        th_a = 45.0 - fs * (45.0 - p["th_a"])
        if self.v.flags["mir"] == 1:
            th_c = np.where(grat, 90.0 - th_a, 45.0 + fs * (p["th_c"] - 45.0))
        else:
            th_c = 45.0 + fs * (p["th_c"] - 45.0)
        s_a = np.abs(np.cos(2 * np.deg2rad(th_a)))
        s_c = np.abs(np.cos(2 * np.deg2rad(th_c)))
        out["angle"] = out["A"] * th_a + out["C"] * th_c + (out["U"] + out["X"]) * 45.0
        out["ar"] = p["ar_n"] + p["g"] * (out["A"] * s_a + out["C"] * s_c)
        out["ci"] = 1.0 - out["D"]
        out["retention"] = out["R"]
        return out
