"""Row f: an EARLIER MODEL OF THIS PROJECT, the 35-parameter monolayer-state model of the conditioning package
at commit 8406586 (conditioning/model.py and conditioning/_kernel.py of that commit), fitted without its priors.

What is here. Only what this row needs: that commit's parameter table (PARAMS: start, lower and upper bound,
meaning), its three hand-set constants, its compiled integrator and its observation functions, copied verbatim
except that each protocol is integrated only up to n_end[j] steps (records beyond are never read). The
module docstring of that commit's model.py describes the mechanisms; in short:

  State: N native, A ordered along, C ordered across, X frustrated disordered (N + A + C + X = 1); junction
  destabilisation J (raised by shear changes, relaxing in t_j; PP1 blocks it); lag pi of the across drive;
  junction damage D; retention R.
  Rules: tanh switch at tau_x (width w_x) with activation tau^2 / (tau^2 + TAU_ACT^2); ordering of N with
  recruitment kappa and junction speed-up beta_j; re-ordering of X at k_x; Hill collapse of opposed order in J
  (k_col, j50, q_hill) plus spontaneous spreading k_sp (seed + X); damage per collapse delta_x and by excess shear
  on mismatched domains (limits lim, lim_coc, + d_grat on gratings), healing k_heal (1 - X); reversion of
  single cells to along-flow alignment as damage^N_SINGLE; grating protection pi_grat and bias b_topo; three
  loss routes k_rx, k_rd, k_rt (above tau_r); static relaxation of order at K_RELAX_STATIC.
  Observables: angle and aspect ratio mixed over the four domain types (ar_n, ar_a, ar_c, ar_x), CI = 1 - D, R.

k = 35 (every parameter of PARAMS fitted within that commit's own bounds); the three constants TAU_ACT,
N_SINGLE and K_RELAX_STATIC stay as they were. m = 32 sub-steps per 5-min record (chi2 changes by +0.002
when m is doubled).
"""
import numpy as np
from numba import njit

from . import footing as F

DT = F.DT
TAU_ACT = 0.5              # Pa, activation of the shear response (fixed in that commit)
N_SINGLE = 4.0             # single-cell reversion ~ damage**4: only broken junctions revert (fixed in that commit)
TAU_REF = 8.0              # Pa, reference shear for detachment (a unit)
K_RELAX_STATIC = 0.02      # 1/h, loss of order without shear (fixed in that commit, no data)
M_C = 32

# name: (initial value, lower, upper, description)
PARAMS = {
    "tau_x":      (3.0, 2.0, 6.0, "switch shear between along- and across-flow preference (Pa)"),
    "w_x":        (0.8, 0.3, 1.5, "width of the switch (Pa)"),
    "k_ord":      (0.35, 0.03, 2.0, "ordering rate of native domains (1/h)"),
    "rho_c":      (1.5, 0.5, 6.0, "across-flow ordering relative to along-flow"),
    "kappa":      (1.0, 0.0, 6.0, "recruitment by ordered neighbours"),
    "beta_j":     (1.0, 0.0, 6.0, "speed-up of ordering by junction destabilisation"),
    "k_x":        (0.01, 0.0, 0.3, "re-ordering rate of frustrated domains (1/h)"),
    "k_col":      (1.5, 0.05, 12.0, "collapse rate of opposed ordered domains at full destabilisation (1/h)"),
    "j50":        (0.4, 0.1, 0.97, "destabilisation at half the maximal collapse rate"),
    "q_hill":     (8.0, 2.0, 16.0, "steepness of collapse in the destabilisation"),
    "t_p":        (1.0, 0.05, 4.0, "lag of across-flow ordering (h)"),
    "k_sp":       (0.1, 0.0, 2.0, "spontaneous spreading of disorder in opposed domains (1/h)"),
    "lg_seed":    (-2.0, -5.0, -0.5, "log10 of the seed from which disorder spreads"),
    "tau_j":      (6.0, 0.5, 20.0, "shear change that destabilises junctions by 1 - 1/e (Pa)"),
    "t_j":        (1.0, 0.2, 4.0, "relaxation time of destabilisation (h)"),
    "theta_a":    (18.0, 12.0, 24.0, "mean angle within along-ordered domains (deg)"),
    "theta_c":    (84.0, 78.0, 88.0, "mean angle within across-ordered domains (deg)"),
    "ar_n":       (1.85, 1.75, 1.95, "aspect ratio of native domains"),
    "ar_a":       (3.05, 2.6, 3.4, "aspect ratio of along-ordered domains"),
    "ar_c":       (3.5, 3.0, 3.9, "aspect ratio of across-ordered domains"),
    "ar_x":       (2.05, 1.8, 2.4, "aspect ratio of frustrated domains"),
    "delta_x":    (2.0, 0.0, 12.0, "junction damage per unit of order collapsing through destabilised junctions"),
    "k_heal":     (0.05, 0.0, 0.6, "healing of junction damage (1/h)"),
    "k_lim":      (0.3, 0.0, 4.0, "damage rate per 8 Pa above the limit, on mismatched domains (1/h)"),
    "lim":        (8.0, 4.0, 14.0, "shear above which mismatched domains lose junctions, silicone (Pa)"),
    "lim_coc":    (5.0, 2.5, 9.0, "the same limit on COC (Pa)"),
    "d_grat":     (3.0, 0.0, 8.0, "rise of the limit on gratings (Pa)"),
    "pi_grat":    (0.5, 0.03, 1.0, "damage on gratings relative to flat"),
    "b_topo":     (0.6, 0.0, 1.5, "orientation bias of gratings"),
    "a_grat":     (0.85, 0.6, 1.0, "static fraction ordered by gratings"),
    "f_coc":      (0.3, 0.03, 1.5, "ordering speed on COC relative to silicone"),
    "k_rx":       (0.3, 0.0, 3.0, "cells lost per unit of order collapsing through destabilised junctions"),
    "k_rd":       (0.1, 0.0, 2.0, "cell loss rate from damaged junctions at 8 Pa (1/h)"),
    "k_rt":       (0.03, 0.0, 1.0, "cell loss rate per 8 Pa above tau_r (1/h)"),
    "tau_r":      (5.0, 1.5, 10.0, "shear above which cells are stripped from connected monolayers (Pa)"),
}
NAMES = list(PARAMS)
X0 = np.array([PARAMS[n][0] for n in NAMES])
LO = np.array([PARAMS[n][1] for n in NAMES])
HI = np.array([PARAMS[n][2] for n in NAMES])


def as_dict(theta):
    return dict(zip(NAMES, np.asarray(theta, float)))


KERNEL_ORDER = ("tau_x", "w_x", "k_ord", "rho_c", "kappa", "beta_j", "k_x", "k_col", "j50", "q_hill",
                "t_p", "k_sp", "lg_seed", "tau_j", "t_j", "theta_a", "theta_c", "delta_x",
                "k_heal", "k_lim", "lim", "lim_coc", "d_grat", "pi_grat", "b_topo", "a_grat", "f_coc",
                "k_rx", "k_rd", "k_rt", "tau_r")


def _domain_angles(p, f, grat):
    """Mean angle within along- and across-ordered domains; on gratings the spread about the
    grooves is the same whichever way they run, so across-domains mirror along-domains."""
    th_a = 45.0 - f * (45.0 - p["theta_a"])
    th_c = np.where(grat, 90.0 - th_a, 45.0 + f * (p["theta_c"] - 45.0))
    return th_a, th_c


def _observables(rec, p, f, grat):
    out = dict(zip(("N", "A", "C", "X", "J", "D", "R"), rec))
    th_a, th_c = _domain_angles(p, f, grat)
    ar_a = p["ar_n"] + f * (p["ar_a"] - p["ar_n"])
    ar_c = p["ar_n"] + f * (p["ar_c"] - p["ar_n"])
    ar_x = p["ar_n"] + f * (p["ar_x"] - p["ar_n"])
    out["angle"] = out["A"] * th_a + out["C"] * th_c + (out["N"] + out["X"]) * 45.0
    out["ar"] = out["A"] * ar_a + out["C"] * ar_c + out["N"] * p["ar_n"] + out["X"] * ar_x
    out["ci"] = 1.0 - out["D"]
    out["retention"] = out["R"]
    return out



def _kernel(shear, P, idx, bias, f, prot_grat, coc, preorder, pp1, dt, tau_act, n_single,
            tau_ref, k_relax, n_end):
    n_steps, n = shear.shape
    rec = np.zeros((7, n_steps, n))
    (i_tau_x, i_w_x, i_k_ord, i_rho_c, i_kappa, i_beta_j, i_k_x, i_k_col, i_j50, i_q, i_t_p,
     i_k_sp, i_seed, i_tau_j, i_t_j, i_th_a, i_th_c, i_delta_x, i_k_heal, i_k_lim, i_lim, i_lim_coc,
     i_d_grat, i_pi_grat, i_b_topo, i_a_grat, i_f_coc, i_k_rx, i_k_rd, i_k_rt, i_tau_r) = idx
    for j in range(n):
        tau_x = P[i_tau_x, j]; w_x = P[i_w_x, j]; k_ord = P[i_k_ord, j]; rho_c = P[i_rho_c, j]
        kappa = P[i_kappa, j]; beta_j = P[i_beta_j, j]; k_x = P[i_k_x, j]; k_col = P[i_k_col, j]
        qh = P[i_q, j]; q50 = P[i_j50, j] ** qh; t_p = P[i_t_p, j]
        k_sp = P[i_k_sp, j]; seed = 10.0 ** P[i_seed, j]; tau_j = P[i_tau_j, j]; t_j = P[i_t_j, j]
        delta_x = P[i_delta_x, j]; k_heal = P[i_k_heal, j]; k_lim = P[i_k_lim, j]
        lim = (P[i_lim_coc, j] if coc[j] else P[i_lim, j]) + (P[i_d_grat, j] if prot_grat[j] else 0.0)
        b_topo = P[i_b_topo, j]; k_rx = P[i_k_rx, j]; k_rd = P[i_k_rd, j]; k_rt = P[i_k_rt, j]
        tau_r = P[i_tau_r, j]
        prot = P[i_pi_grat, j] if prot_grat[j] else 1.0
        kfac = P[i_f_coc, j] if coc[j] else 1.0
        pre = preorder[j] * P[i_a_grat, j]
        A = pre if pre > 0 else 0.0
        C = -pre if pre < 0 else 0.0
        X = 0.0
        Nn = 1.0 - A - C
        J = 0.0
        D = 0.0
        R = 1.0
        fj = f[j]
        th_a = 45.0 - fj * (45.0 - P[i_th_a, j])
        th_c = 90.0 - th_a if prot_grat[j] else 45.0 + fj * (P[i_th_c, j] - 45.0)
        s_a = abs(np.cos(2.0 * np.deg2rad(th_a)))
        s_c = abs(np.cos(2.0 * np.deg2rad(th_c)))
        prime = 0.0
        prev = 0.0
        for k in range(n_end[j]):
            tau = shear[k, j]
            dtau = abs(tau - prev)
            J = 1.0 - (1.0 - J) * np.exp(-dtau / tau_j)
            J = J * np.exp(-dt / t_j)
            if pp1[k, j]:
                J = 0.0
            prev = tau
            act = tau * tau / (tau * tau + tau_act * tau_act)
            single = D ** n_single
            pref = (1.0 - single) * act * np.tanh((tau_x - tau) / w_x) + single * act + bias[j] * b_topo
            pp = pref if pref > 0 else 0.0
            pm = -pref if pref < 0 else 0.0
            hj = J ** qh / (J ** qh + q50)
            prime = prime + (pm - prime) * (1.0 - np.exp(-dt / t_p))
            boost = (1.0 + beta_j * J) * (1.0 - D) * kfac
            r_na = k_ord * pp * (1.0 + kappa * A) * boost
            r_nc = k_ord * rho_c * min(pm, prime) * (1.0 + kappa * C) * boost
            r_xa = k_x * pp * (1.0 + kappa * A) * kfac
            r_xc = k_x * pm * (1.0 + kappa * C) * kfac
            spread = k_sp * (seed + X)
            col = k_col * hj
            r_ax = pm * (col + spread)
            r_cx = pp * (col + spread)
            w_hj = col / (col + spread) if col + spread > 0 else 0.0
            r_rel = k_relax * (1.0 - act)
            out_n = r_na + r_nc
            fn = 1.0 - np.exp(-out_n * dt)
            to_a_n = Nn * fn * r_na / out_n if out_n > 0 else 0.0
            to_c_n = Nn * fn * r_nc / out_n if out_n > 0 else 0.0
            out_a = r_ax + r_rel
            fa = 1.0 - np.exp(-out_a * dt)
            a_to_x = A * fa * (r_ax / out_a) if out_a > 0 else 0.0
            a_to_n = A * fa - a_to_x
            out_c = r_cx + r_rel
            fc = 1.0 - np.exp(-out_c * dt)
            c_to_x = C * fc * (r_cx / out_c) if out_c > 0 else 0.0
            c_to_n = C * fc - c_to_x
            out_x = r_xa + r_xc
            fx = 1.0 - np.exp(-out_x * dt)
            x_to_a = X * fx * r_xa / out_x if out_x > 0 else 0.0
            x_to_c = X * fx * r_xc / out_x if out_x > 0 else 0.0
            A = A - a_to_x - a_to_n + to_a_n + x_to_a
            C = C - c_to_x - c_to_n + to_c_n + x_to_c
            X = X + a_to_x + c_to_x - x_to_a - x_to_c
            Nn = 1.0 - A - C - X
            if Nn < 0.0:
                Nn = 0.0
            elif Nn > 1.0:
                Nn = 1.0
            collapse = w_hj * (a_to_x * s_a + c_to_x * s_c) / dt
            mism = Nn + X + (C if pref >= 0 else A)
            ov = tau - lim
            src = prot * delta_x * collapse + k_lim * (ov if ov > 0 else 0.0) / tau_ref * mism
            D = 1.0 - (1.0 - D) * np.exp(-src * dt)
            D = D * np.exp(-k_heal * (1.0 - X) * dt)
            tr = tau - tau_r
            loss = prot * k_rx * collapse + k_rd * D * tau / tau_ref + k_rt * (tr if tr > 0 else 0.0) / tau_ref
            R = R * np.exp(-loss * dt)
            rec[0, k, j] = Nn; rec[1, k, j] = A; rec[2, k, j] = C; rec[3, k, j] = X
            rec[4, k, j] = J; rec[5, k, j] = D; rec[6, k, j] = R
    return rec


kernel = njit(cache=True, fastmath=False)(_kernel)

IDX = tuple(NAMES.index(k) for k in KERNEL_ORDER)


class Fine(F.SubProblem):
    """The model of commit 8406586 on the sub-stepped record, each value read at its own time; x = theta (35)."""

    def __init__(self, role="train", m=M_C, footing="table", exclude=()):
        super().__init__(role, m, footing, exclude)

    def setup(self):
        self.free, self.lo, self.hi, self.x0 = NAMES, LO.copy(), HI.copy(), X0.copy()

    def sim(self, theta):
        n = self.sh_f.shape[1]
        Pm = np.ascontiguousarray(np.broadcast_to(np.asarray(theta, float)[:, None], (len(NAMES), n)))
        rec = kernel(self.sh_f, Pm, IDX, self.bias, self.order, self.grat, self.coc, self.preorder, self.pp1_f,
                     self.dt, TAU_ACT, N_SINGLE, TAU_REF, K_RELAX_STATIC, self.n_end)
        p = {k: np.broadcast_to(np.asarray(v, float), (n,)) for k, v in as_dict(theta).items()}
        return _observables(rec, p, self.order, self.grat)
