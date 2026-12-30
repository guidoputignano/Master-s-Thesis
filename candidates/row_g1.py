"""Row g1: the Landau-de Gennes model of this project's earlier literature-rooted modelling step (12 patches
with 2D order tensors), with 21 parameters fitted.

What it is. A 2D Landau-de Gennes nematic core in the form of Stefopoulos et al. 2022 (Adv Sci 9:2102148,
doi 10.1002/advs.202102148, SI eqs. S1-S3, eq. 2), plus junction destabilisation, frustration, damage and cell
loss. The parameter table (PAR), the integrator and the observation model below are copied from that step's
script; the only change in the integrator is that the 5-min step is an argument dt (so that it can be
refined). In short (rates per hour):

  The monolayer is M = 12 patches with order q_i = S_i (cos 2 th_i, sin 2 th_i), relaxing as
  dQ_i/dt = -Gamma [(2 A_eff + 4 C |Q_i|^2) Q_i - H_i];  H_i = (1 - D) E2 act_o(tau) Delta_eps(tau) e_x
  + b h_g e_x + eps (cos 2 t_i, sin 2 t_i), Delta_eps the Debye form of Stefopoulos eq. 2 (eps_0 0.5,
  eps_inf 0.01, tau_D 0.6 s, kap_w 0.787 per s per Pa held); A_eff,i = (1 - D)[A act_s(tau)(1 - 2 hJ)
  - A lam F_i], hJ = J^n/(J^n + J*^n), n = 4; activations act_o, act_s: Hill fits to Kadohama 2006.
  Junction destabilisation J (relaxing with t_j = 1 h, held by PP1 at 0); frustration F_i; damage D with
  healing k_h; loss routes k_rx, k_rd, k_rt; silicone limit L_si 8 Pa held.
  Observables: mean acute angle of a von Mises distribution with order f S_i about th_i, averaged over
  patches; aspect ratio mean of ar_0 + beta f S_i; CI = 1 - D; R.

k = 21 (FREE); the other entries of PAR are held at their start values or at FIXED. The kernel keeps its own
2 internal sub-steps per step, so with m = 4 sub-steps per 5-min record it integrates 8 steps per record.
"""
import numpy as np
from numba import njit
from scipy.optimize import brentq
from scipy.special import ive

from . import footing as F

NDOM = 12
TAU_REF = 8.0
S0_STEF = 0.866        # zero-field 2D order of A = -1, C = 2.67: 2 sqrt(-A/(2C))
M_C = 4
NSUB = 2               # the kernel's own internal sub-steps per step (kept as in the original)

# ---------------------------------------------------------------------------------------------
# parameters: name -> (start, lower, upper, meaning)
# ---------------------------------------------------------------------------------------------
PAR = {
    # fitted in the main model
    "Gam":    (1.0, 0.05, 4.0, "LdG relaxation rate Gamma (1/h); linear ordering rate from isotropy = 2 Gamma |A|"),
    "lg_eps": (-2.5, -6.0, -0.5, "log10 of the local anchoring field eps"),
    "tau_J":  (8.0, 0.5, 40.0, "shear change that destabilises junctions by 1-1/e (Pa)"),
    "J_star": (0.5, 0.05, 3.0, "destabilisation that removes the nematic tendency (A_eff = 0)"),
    "delta":  (2.0, 0.0, 15.0, "junction damage per unit of opposed order lost, times J"),
    "k_lim":  (1.0, 0.0, 6.0, "damage rate per 8 Pa above the limit, on mismatched order (1/h)"),
    "L_coc":  (5.0, 2.5, 9.0, "damage limit on COC (Pa)"),
    "d_grat": (3.0, 0.0, 8.0, "rise of the limit on gratings (Pa)"),
    "k_h":    (0.1, 0.0, 1.0, "healing of damage (1/h)"),
    "k_rx":   (0.3, 0.0, 20.0, "cells lost per unit of opposed order lost, times J"),
    "k_rd":   (0.05, 0.0, 2.0, "cell loss from damaged junctions at 8 Pa (1/h)"),
    "k_rt":   (0.05, 0.0, 1.0, "cells stripped per h per 8 Pa above the material limit"),
    "h_g":    (0.3, 0.0, 2.0, "field of the grating grooves (units of the Stefopoulos field)"),
    "f_coc":  (0.1, 0.0, 1.5, "ordering speed on COC relative to silicone"),
    "ar_0":   (1.7, 1.0, 2.2, "aspect ratio of a patch with S = 0"),
    "beta":   (1.8, 0.5, 4.0, "aspect ratio per unit of patch order S"),
    # fixed in the main model (values below); freed only in variants / checks
    "A_L":    (-1.0, -3.0, -0.05, "Landau coefficient under flow (Stefopoulos A = -1)"),
    "C_L":    (2.67, 2.0, 20.0, "quartic coefficient (Stefopoulos C = 2.67)"),
    "E2":     (1.0, 0.1, 5.0, "field amplitude squared (Stefopoulos E = 1)"),
    "eps_perp": (0.2, 0.1, 0.35, "perpendicular permittivity of the Debye form (Stefopoulos 0.2)"),
    "kap_w":  (0.787, 0.3, 2.0, "s^-1 per Pa (Stefopoulos Table SI, linear map)"),
    "t_p":    (1.86, 0.0, 4.0, "lag of the perceived shear (h; Stefopoulos Fig. 1i polarity time course, 1.86 h)"),
    "t_j":    (1.0, 0.2, 4.0, "relaxation time of J (h; barrier recovery 1-2 h)"),
    "lam":    (2.0, 0.0, 8.0, "suppression of the nematic tendency by frustration"),
    "k_F":    (0.0, 0.0, 0.5, "decay of frustration (1/h)"),
    "L_si":   (8.0, 4.0, 14.0, "damage limit on silicone (Pa; no silicone data above 8 Pa)"),
    "use_F":  (1.0, 0.0, 1.0, "1 = frustration on, 0 = off"),
    "sig_s":  (0.0, 0.0, 1.5, "log-normal spread of the local set point (kappa_w) across patches"),
    "xi_rot": (1.0, 0.0, 1.0, "1 = order lost by rotation also frustrates; 0 = only melting does"),
    "act_mode": (0.0, 0.0, 1.0, "0 = Kadohama shape activation for A, orientation for h; 1 = orientation for both"),
    "coc_mode": (0.0, 0.0, 1.0, "COC: 0 = all relaxation slower (as the full model); 1 = weaker flow cue"),
    "S_g0":   (0.6, 0.0, 0.95, "initial patch order along the grooves (3-day culture on gratings)"),
    "n_J":    (4.0, 1.0, 8.0, "steepness of the junction switch (0 = linear 1 - J/J*; Hill exponent otherwise)"),
}
ALL = list(PAR)
IDX = {n: i for i, n in enumerate(ALL)}
MAIN_FREE = ["Gam", "lg_eps", "tau_J", "J_star", "lam", "delta", "k_lim", "L_coc", "d_grat", "k_h", "k_rx",
             "k_rd", "k_rt", "h_g", "f_coc", "S_g0", "ar_0", "beta"]
CORE_FREE = ["E2", "C_L", "eps_perp"]

# fixed constants of the published Debye form and of the activation fits
EPS0, EPSINF, EPSPERP, TAU_D = 0.5, 0.01, 0.2, 0.6
ACT_O = (0.5077, 4.3177)        # Kadohama 2006, orientation completion at 24 h (fit, this work)
ACT_S = (0.7802, 3.4520)        # Kadohama 2006, shape index at 24 h (fit, this work)

FREE = ["Gam", "lg_eps", "tau_J", "J_star", "lam", "delta", "k_lim", "L_coc", "d_grat", "k_h", "k_rx", "k_rd",
        "k_rt", "h_g", "f_coc", "S_g0", "ar_0", "beta", "E2", "C_L", "eps_perp"]
FIXED = {"t_p": 0.0, "n_J": 4.0, "coc_mode": 0.0, "use_F": 1.0, "xi_rot": 1.0, "sig_s": 0.0}


# ---------------------------------------------------------------------------------------------
# integrator (5-min step dt as an argument)
# ---------------------------------------------------------------------------------------------
@njit(cache=True)
def _act(tau, t50, n):
    if tau <= 0.0:
        return 0.0
    x = (tau / t50) ** n
    return x / (1.0 + x)


@njit(cache=True)
def _relax(q1, q2, aeff, C, H1, H2, g, hs):
    """One exponential-midpoint step of dQ/dt = -g[(2 aeff + 4 C |Q|^2) Q - H]."""
    al = 2.0 * aeff + 4.0 * C * (q1 * q1 + q2 * q2)
    x = -g * al * hs
    if abs(x) < 1e-8:
        m1 = q1 + g * (H1 - al * q1) * 0.5 * hs
        m2 = q2 + g * (H2 - al * q2) * 0.5 * hs
    else:
        e = np.exp(0.5 * x)
        m1 = H1 / al + (q1 - H1 / al) * e
        m2 = H2 / al + (q2 - H2 / al) * e
    al = 2.0 * aeff + 4.0 * C * (m1 * m1 + m2 * m2)
    x = -g * al * hs
    if abs(x) < 1e-8:
        return q1 + g * (H1 - al * q1) * hs, q2 + g * (H2 - al * q2) * hs
    if x > 30.0:
        x = 30.0
    e = np.exp(x)
    return H1 / al + (q1 - H1 / al) * e, H2 / al + (q2 - H2 / al) * e


@njit(cache=True)
def _static_q(H1, H2, C):
    """Static equilibrium at A_eff = 0: 4 C |Q|^2 Q = H."""
    hn = np.sqrt(H1 * H1 + H2 * H2)
    if hn <= 0.0:
        return 0.0, 0.0
    r = (hn / (4.0 * C)) ** (1.0 / 3.0)
    return r * H1 / hn, r * H2 / hn


@njit(cache=True)
def kernel_dt(shear, pp1, coc, gsign, P, nend, nsub, dt):
    """shear (n_steps, n); returns rec (n_steps, n, 3*NDOM + 4): q1[i], q2[i] (q = S(cos 2t, sin 2t)),
    F[i], J, D, R, prime."""
    n_steps, n = shear.shape
    M = NDOM
    out = np.zeros((n_steps, n, 3 * M + 4))
    Gam = P[0]; eps = 10.0 ** P[1]; tau_J = P[2]; J_star = P[3]; delta = P[4]; k_lim = P[5]
    L_coc = P[6]; d_grat = P[7]; k_h = P[8]; k_rx = P[9]; k_rd = P[10]; k_rt = P[11]; h_g = P[12]
    f_coc = P[13]
    A_L = P[16]; C_L = P[17]; E2 = P[18]; eps_perp = P[19]; kap_w = P[20]; t_p = P[21]; t_j = P[22]
    lam = P[23]; k_F = P[24]; L_si = P[25]; use_F = P[26]; sig_s = P[27]; xi_rot = P[28]
    act_mode = P[29]; coc_mode = P[30]; S_g0 = P[31]; n_J = P[32]
    hs = dt / nsub
    th0 = np.empty(M)
    zq = np.empty(M)
    for i in range(M):
        th0[i] = (i + 0.5) * np.pi / M
    # set-point quantiles (normal scores in a fixed permutation, not tied to the anchoring directions)
    perm = np.array([5, 0, 9, 3, 11, 7, 1, 10, 4, 8, 2, 6])
    zs = np.array([-1.732, -1.150, -0.812, -0.549, -0.319, -0.105, 0.105, 0.319, 0.549, 0.812, 1.150, 1.732])
    for i in range(M):
        zq[i] = zs[perm[i]]
    ca = np.cos(2.0 * th0)
    sa = np.sin(2.0 * th0)
    S0sq = -2.0 * A_L / C_L          # zero-field S^2 of the flow-induced nematic (0.75 for A=-1, C=2.67)
    q1 = np.empty(M); q2 = np.empty(M); F = np.empty(M)
    for j in range(n):
        b = gsign[j]
        grat = b != 0.0
        # COC (long-confluent monolayers): coc_mode 0 -> all relaxation slower (Gamma f_coc);
        # 1 -> the flow cue is weaker (field f_coc h_flow)
        g = Gam * (f_coc if (coc[j] and coc_mode < 0.5) else 1.0)
        ffac = f_coc if (coc[j] and coc_mode > 0.5) else 1.0
        Lmat = L_coc if coc[j] else L_si
        L = Lmat + (d_grat if grat else 0.0)
        for i in range(M):
            # static state: local anchoring only (no flow, no activation: A_eff = 0); on gratings the
            # 3-day culture has ordered the patches along the grooves to S_g0
            Q1, Q2 = _static_q(eps * ca[i], eps * sa[i], C_L)
            q1[i] = 2.0 * Q1 + (b * S_g0 if grat else 0.0)
            q2[i] = 2.0 * Q2
            F[i] = 0.0
        J = 0.0; D = 0.0; R = 1.0; prev = 0.0; taup = 0.0
        for s in range(nend[j]):
            tau = shear[s, j]
            J = 1.0 - (1.0 - J) * np.exp(-abs(tau - prev) / tau_J)
            J = J * np.exp(-dt / t_j)
            if pp1[s, j]:
                J = 0.0
            prev = tau
            ao = _act(tau, 0.5077, 4.3177)
            asv = _act(tau, 0.7802, 3.4520) if act_mode < 0.5 else ao
            # perceived shear: first-order lag t_p (polarity time course); it sets the Debye frequency
            if t_p > 0:
                taup = taup + (tau - taup) * (1.0 - np.exp(-dt / t_p))
            else:
                taup = tau
            # junction switch: 1 for intact junctions, 0 at J = J*, -1 for fully destabilised ones
            # (Hill form with exponent n_J; the linear form 1 - J/J* is the n_J -> 0 reference)
            if n_J > 0.5:
                xj = (J / J_star) ** n_J
                hJ = xj / (1.0 + xj)
                jfac = 1.0 - 2.0 * hJ
                wJ = min(1.0, 2.0 * hJ)
            else:
                jfac = 1.0 - J / J_star
                wJ = min(1.0, J / J_star)
            lost_tot = 0.0
            mis = 0.0
            for i in range(M):
                w = kap_w * taup * np.exp(sig_s * zq[i])
                de = 0.01 + 0.49 / (1.0 + (w * 0.6) ** 2) - eps_perp
                hf = de * ao * E2 * (1.0 - D) * ffac
                H1 = hf + b * h_g + eps * ca[i]
                H2 = eps * sa[i]
                fi = F[i] if use_F > 0.5 else 0.0
                # Landau coefficient (A_L < 0): junctions carry the collective behaviour
                aeff = (1.0 - D) * (A_L * asv * jfac - A_L * lam * fi)
                # orientation the flow demands (sign of the unscaled flow field, also where the cue is weak)
                sdem = 1.0 if de * ao > 0 else (-1.0 if de * ao < 0 else 0.0)
                Sb = np.sqrt(q1[i] * q1[i] + q2[i] * q2[i])
                q1b = q1[i]
                # integrate in Q = q/2 (Stefopoulos normalisation): dQ/dt = -g[(2a + 4C|Q|^2)Q - H]
                Q1 = 0.5 * q1[i]; Q2 = 0.5 * q2[i]
                # adaptive substeps: keep g * stiffness * h below 0.4 (stiffness bounded by the cubic at
                # the larger of |Q| and the field-driven amplitude)
                qa2 = max(Q1 * Q1 + Q2 * Q2, (np.sqrt(H1 * H1 + H2 * H2) / (4.0 * C_L)) ** (2.0 / 3.0))
                stiff = g * (abs(2.0 * aeff) + 12.0 * C_L * qa2)
                ns = nsub
                need = int(stiff * dt / 0.4) + 1
                if need > ns:
                    ns = min(need, 200)
                hh = dt / ns
                for _ in range(ns):
                    Q1, Q2 = _relax(Q1, Q2, aeff, C_L, H1, H2, g, hh)
                q1[i] = 2.0 * Q1; q2[i] = 2.0 * Q2
                Sa = np.sqrt(q1[i] * q1[i] + q2[i] * q2[i])
                if sdem != 0.0:
                    pb = max(0.0, -sdem * q1b / Sb) if Sb > 1e-9 else 0.0
                    pa = max(0.0, -sdem * q1[i] / Sa) if Sa > 1e-9 else 0.0
                    lost = max(0.0, Sb * pb - Sa * pa)
                    if use_F > 0.5:
                        # frustration = fraction of cells whose collective order was destroyed against the
                        # flow: order rotated away (S dp) or melted while junctions are destabilised (p dS)
                        rot = Sb * max(0.0, pb - pa)
                        melt = wJ * pb * max(0.0, Sb - Sa)
                        F[i] = min(1.0, F[i] + xi_rot * rot + melt)
                    lost_tot += lost
                    c2 = q1[i] / Sa if Sa > 1e-9 else 0.0
                    fm = F[i] if use_F > 0.5 else 0.0
                    mis += fm + (1.0 - fm) * 0.5 * (1.0 - sdem * c2)
                else:
                    mis += 0.5
                if k_F > 0:
                    F[i] = F[i] * np.exp(-k_F * dt)
            lost_tot /= M
            mis /= M
            src_col = delta * J * lost_tot / dt
            src_lim = k_lim * max(tau - L, 0.0) / TAU_REF * mis
            D = 1.0 - (1.0 - D) * np.exp(-(src_col + src_lim) * dt)
            D = D * np.exp(-k_h * dt)
            loss = k_rx * J * lost_tot / dt + k_rd * D * tau / TAU_REF + k_rt * max(tau - Lmat, 0.0) / TAU_REF
            R = R * np.exp(-loss * dt)
            for i in range(M):
                out[s, j, i] = q1[i]
                out[s, j, M + i] = q2[i]
                out[s, j, 2 * M + i] = F[i]
            out[s, j, 3 * M] = J
            out[s, j, 3 * M + 1] = D
            out[s, j, 3 * M + 2] = R
            out[s, j, 3 * M + 3] = taup
    return out


# ---------------------------------------------------------------------------------------------
# observation model: von Mises spread of cell axes inside each patch
# ---------------------------------------------------------------------------------------------
def _vm_table(n=4001, kmax=41):
    S = np.linspace(0.0, 0.9995, n)
    ks = np.arange(3, kmax + 1, 2)
    tab = np.zeros((len(ks), n))
    for m, Sv in enumerate(S):
        if Sv < 1e-9:
            continue
        kap = brentq(lambda k: ive(1, k) / ive(0, k) - Sv, 1e-9, 5000.0)
        tab[:, m] = ive(ks, kap) / ive(0, kap)
    return S, ks, tab


_VM = None


def mean_acute_angle(Sobs, theta):
    """Mean acute angle (deg) to the flow of cells whose axes follow a von Mises distribution (in 2 phi)
    with order Sobs about director theta (rad). Arrays broadcast."""
    global _VM
    if _VM is None:
        _VM = _vm_table()
    Sg, ks, tab = _VM
    S = np.clip(Sobs, 0.0, 0.9995)
    val = S * np.cos(2 * theta)
    for m, k in enumerate(ks):
        val = val + np.interp(S, Sg, tab[m]) * np.cos(2 * k * theta) / k ** 2
    return 45.0 - (360.0 / np.pi ** 2) * val


class Fine(F.SubProblem):
    """The LdG model on the sub-stepped record, each value read at its own time."""
    SIGNED_NONFINITE = True

    def setup(self):
        self.free = list(FREE)
        self.lo = np.array([PAR[n][1] for n in FREE])
        self.hi = np.array([PAR[n][2] for n in FREE])
        self.x0 = np.array([PAR[n][0] for n in FREE])
        self.base = np.array([PAR[n][0] for n in ALL])
        for k, v in FIXED.items():
            self.base[IDX[k]] = v

    def full(self, x):
        P = self.base.copy()
        for n, v in zip(self.free, x):
            P[IDX[n]] = v
        return P

    def predict(self, x):
        P = self.full(x)
        rec = kernel_dt(self.sh_f, self.pp1_f, self.coc, self.bias, P, self.n_end, NSUB, self.dt)
        sub = rec[self.kk, self.j]
        f = self.order[self.j]
        M = NDOM
        q1 = sub[:, :M]
        q2 = sub[:, M:2 * M]
        S = np.sqrt(q1 ** 2 + q2 ** 2)
        th = 0.5 * np.arctan2(q2, q1)
        out = dict(angle=mean_acute_angle(f[:, None] * S, th).mean(axis=1),
                   ar=(P[IDX["ar_0"]] + P[IDX["beta"]] * f[:, None] * S).mean(axis=1),
                   ci=1.0 - sub[:, 3 * M + 1], retention=sub[:, 3 * M + 2])
        return np.array([out[q][i] for i, q in enumerate(self.q)])
