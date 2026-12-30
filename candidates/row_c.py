"""Row c: the forward-selection candidate (24 parameters), refitted on sub-steps of 1/16 of the 5-min record.

What it is. A model of this project's earlier model-selection step, built bottom-up: starting from a base model
(ordering of native domains along or across the flow), terms were added from a menu of literature forms (MECH
below) one at a time while BIC fell. The selected terms are TERMS; the switch shear lies in INTERVAL (counted as
one parameter). The code below is the part of that step's script that defines the model (parameter superset,
menu, kernel, Model), copied with only these changes: the data come from footing.py, and the problem on
sub-steps (Fine) is the verification step's FineFit with the observation read at its own time.

Kernel conventions. The kernel records the state at the END of each step; Fine runs it on the 5-min record
repeated m times (dt = DT / m) and prepends the initial state, so the value at grid index k is read at record
k m (the state at its own time). The junction transient J adds every change of shear and relaxes with t_J; the
J* gap rule ('jclear@above') places J* inside the gap above the gradual drop's 12-h transient, 2 % from both
ends (gap_bounds), so J* is set by u_J and t_J.

k = 23 continuous parameters + the switch interval = 24; m = 16 (chi2 changes by +0.021 when m is doubled).
"""
import numpy as np
from numba import njit

from . import footing as F

DT = F.DT
TAU_UNIT = 8.0       # Pa: unit of the 'rate proportional to shear' form (a unit, not a parameter)

# The selected structure (builder's final model of the forward selection)
TERMS = ['excess', 'coc', 'fast', 'xstate', 'strip', 'd_grat', 'coop', 'guide', 'lag', 'loss_dmg', 'slow_auto',
         'g_c', 'th_ag', 'jclear@above']
INTERVAL = (1.4, 4.0)
M_C = 16

# switch-shear intervals between the training shear levels (silicone 1.4 Pa is along, 8 Pa across)
INTERVALS = [(1.4, 4.0), (4.0, 5.0), (5.0, 6.0), (6.0, 8.0)]

# ---------------------------------------------------------------------------------------------
# Parameter superset: name -> (start, lower, upper, neutral value when its term is absent, meaning)
# 'neutral' is the value at which the term vanishes; it is never a fitted or hand-set value.
# ---------------------------------------------------------------------------------------------
SUPER = {
    "tau_x":  (3.0, 1.4, 8.0, 3.0, "switch shear (Pa): interval choice, see INTERVALS"),
    "k_o":    (0.5, 0.0001, 5.0, None, "ordering rate of native domains (1/h)"),
    "th_a":   (20.0, 0.0, 45.0, None, "mean angle within along-ordered domains (deg)"),
    "th_c":   (82.0, 45.0, 90.0, None, "mean angle within across-ordered domains (deg)"),
    "ar_n":   (1.85, 1.5, 2.5, None, "aspect ratio of native (and disordered) domains"),
    "g":      (1.5, 0.0, 5.0, None, "aspect-ratio increment of ordered domains"),
    "a_g":    (0.9, 0.0, 1.0, None, "fraction ordered along the grooves on gratings at t = 0"),
    # menu
    "t_p":    (1.5, 0.02, 10.0, 0.0, "lag of the across-flow drive (h)"),
    "kappa":  (2.0, 0.0, 1000.0, 0.0, "cooperative ordering: rate x (1 + kappa x ordered fraction)"),
    "rho":    (1.0, 0.1, 10.0, 1.0, "across/along ordering rate ratio"),
    "t_J":    (1.0, 0.05, 10.0, 1.0, "relaxation time of the junction transient (h)"),
    "k_f":    (2.0, 0.0, 50.0, 0.0, "fast collapse rate per Pa of transient above J* (1/h/Pa)"),
    "J_s":    (3.5, 0.5, 8.0, 99.0, "threshold of the junction transient for fast collapse (Pa)"),
    "k_s":    (0.1, 0.0, 3.0, 0.0, "slow collapse of opposed order (1/h)"),
    "lg_eps": (-3.0, -9.0, 0.0, 0.0, "log10 seed of the autocatalytic slow collapse"),
    "k_x":    (0.05, 0.0, 2.0, 0.0, "re-ordering of disordered domains with the drive (1/h)"),
    "delta":  (2.0, 0.0, 30.0, 0.0, "junction damage per unit of order lost by fast collapse"),
    "k_h":    (0.1, 0.0, 2.0, 0.0, "healing of junction damage (1/h)"),
    "k_l":    (1.0, 0.0, 50.0, 0.0, "damage rate per Pa above the limit, unmatched domains (1/h/Pa)"),
    "lim":    (5.0, 1.0, 14.0, 99.0, "shear limit for junction damage (Pa)"),
    "lim_si": (8.0, 1.0, 20.0, None, "limit on silicone when it differs from COC (Pa)"),
    "d_grat": (3.0, 0.0, 10.0, 0.0, "rise of the limit on gratings (Pa)"),
    "w_l":    (0.5, 0.01, 5.0, None, "spread of limits over cells (logistic scale, Pa)"),
    "k_r":    (0.3, 0.0, 5.0, 0.0, "cells lost per unit of order lost by fast collapse"),
    "k_d":    (0.05, 0.0, 3.0, 0.0, "cell loss rate from damaged junctions (1/h at D = 1)"),
    "k_t":    (0.03, 0.0, 2.0, 0.0, "stripping rate per Pa above tau_t (1/h/Pa)"),
    "tau_t":  (4.0, 0.5, 12.0, 99.0, "stripping threshold (Pa)"),
    "f_coc":  (0.3, 0.0, 3.0, 1.0, "ordering speed on long-confluent COC monolayers relative to silicone"),
    "b":      (0.3, 0.0, 3.0, 0.0, "groove bias of the drive on gratings"),
    "th_ag":  (15.0, 0.0, 45.0, None, "angle within along-ordered domains on gratings (deg)"),
    "k_cg":   (1.0, 0.0, 50.0, 0.0, "groove guidance of cells with broken junctions (1/h at D = 1)"),
    "g_c":    (1.5, 0.0, 5.0, None, "aspect-ratio increment of across-ordered domains"),
    "ar_x":   (2.0, 1.5, 3.5, None, "aspect ratio of disordered domains"),
    "pi_g":   (0.5, 0.0, 1.0, 1.0, "collapse damage and cell loss on gratings relative to flat"),
    "tau_xc": (5.5, 1.4, 10.0, None, "switch shear on COC when it differs from silicone (Pa): interval choice"),
    "u_J":    (0.5, 0.0, 1.0, None, "position of J* inside its allowed gap between protocol peaks (P7)"),
}
PN = list(SUPER)
IDX = {n: i for i, n in enumerate(PN)}
NP = len(PN)
P0 = np.array([SUPER[n][0] for n in PN])
PLO = np.array([SUPER[n][1] for n in PN])
PHI = np.array([SUPER[n][2] for n in PN])
TIES = {"lim_si": "lim", "w_l": None, "th_ag": "th_a", "g_c": "g", "ar_x": "ar_n", "tau_xc": "tau_x"}
COC_INTERVALS = [(1.4, 4.0), (4.0, 5.0), (5.0, 6.0), (6.0, 8.0), (8.0, 10.0)]

# flags (int array): 0 xstate, 1 rate_tau, 2 slow_auto, 3 spread, 4 fade, 5 lagA
FLAGS = ("xstate", "rate_tau", "slow_auto", "spread", "fade", "dmg_any", "graded", "dmg_all", "lag_both")

BASE = ["k_o", "th_a", "th_c", "ar_n", "g", "a_g"]

# Menu: name -> (parameters added, flags set, required terms, plain label, observation that calls for it)
MECH = {
    "lag":       (["t_p"], {}, [], "delayed onset of across-flow ordering (first-order lag of the drive)",
                  "Stefopoulos Fig. 1f,g: no change 2 h into 8 Pa, then fast"),
    "coop":      (["kappa"], {}, [], "cooperative ordering (rate x (1 + kappa x ordered fraction))",
                  "sigmoid onset at 8 Pa (Fig. 1f,g)"),
    "rho":       (["rho"], {}, [], "separate across-flow ordering rate", "8 Pa orders faster than 1.4 Pa"),
    "rate_tau":  ([], {"rate_tau": 1}, [], "ordering rate proportional to shear (replaces a constant rate)",
                  "faster ordering at 8 than 1.4 Pa; flat COC 5 Pa more aligned than 1.4 Pa"),
    "fast":      (["t_J", "k_f", "J_s"], {}, [],
                  "junction transient after a change of shear (PP1 blocks it); opposed order collapses fast "
                  "while it exceeds J*", "abrupt switches collapse order within 2 h, PP1 and the gradual drop do not"),
    "fast_lin":  (["t_J", "k_f"], {}, [],
                  "junction transient after a change of shear (PP1 blocks it); opposed order collapses at a rate "
                  "proportional to it (no threshold)", "abrupt switches collapse order within 2 h, PP1 does not"),
    "graded":    (["tau_x"], {"graded": 1}, [], "graded preference: drive proportional to the distance of the shear "
                  "from the switch shear (switch shear then a continuous fitted value)",
                  "8 Pa orders faster than 1.4 Pa; gratings at 4 Pa lose order more slowly than at 6-8 Pa"),
    "jclear":    (["u_J"], {}, ["F"], "J* kept at least 1 % away from every peak transient of the training protocols "
                  "(no knife-edge, P7); the gap is chosen like the switch interval", "(rule P7)"),
    "coc_switch": ([], {}, [], "own switch shear on long-confluent COC monolayers (interval choice)",
                   "flat COC aligned along the flow at 4 and 5 Pa (Robotti Fig. 8a: 36.5 and 21.5 deg)"),
    "slow":      (["k_s"], {}, [], "slow first-order collapse of opposed order",
                  "gradual drop: order lost 15-35 h later (Fig. S5); gratings at 4-8 Pa lose order"),
    "slow_auto": (["k_s", "lg_eps"], {"slow_auto": 1}, [], "slow collapse of opposed order, autocatalytic (k_s (eps + X))",
                  "gradual drop: order held, then lost (Fig. S5)"),
    "xstate":    ([], {"xstate": 1}, [], "collapsed order goes to a separate disordered state (not native)",
                  "orientation random 6 h after abrupt switches (Fig. 4h,l), not re-ordered"),
    "k_x":       (["k_x"], {}, ["xstate"], "disordered domains re-order with the drive", "(form)"),
    "dmg_coll":  (["delta"], {}, ["F"], "junction damage per unit of order lost by fast collapse",
                  "Wu Fig. 5: connectivity 0.59 after the drop"),
    "heal":      (["k_h"], {}, ["D"], "first-order healing of junction damage", "(form)"),
    "excess":    (["k_l", "lim"], {}, [], "junction damage above a shear limit on domains not ordered as the "
                  "shear demands (linear excess)", "flat COC connectivity 1.0 at 4, 0.84 at 5, 0.43 at 6, 0.26 at 8 Pa"),
    "lim_si":    (["lim_si"], {}, ["excess"], "separate damage limit on silicone", "(material)"),
    "d_grat":    (["d_grat"], {}, ["excess"], "gratings raise the damage limit",
                  "parallel gratings connected at 6 Pa (Robotti Fig. 6)"),
    "spread":    (["w_l"], {"spread": 1}, ["excess"], "damage limits spread over cells (logistic)",
                  "graded flat-COC connectivity curve"),
    "loss_coll": (["k_r"], {}, ["F"], "cells lost per unit of order lost by fast collapse",
                  "Wu Fig. 5: retention 0.63 after the drop"),
    "loss_dmg":  (["k_d"], {}, ["D"], "cell loss from damaged junctions (rate x D)",
                  "flat COC 6-8 Pa: retention falls with connectivity"),
    "strip":     (["k_t", "tau_t"], {}, [], "cell stripping above a shear threshold (linear excess)",
                  "perpendicular gratings 10 Pa: connected yet retention 0.67"),
    "coc":       (["f_coc"], {}, [], "different ordering speed on long-confluent COC monolayers",
                  "flat COC 38 deg after 16 h at 1.4 Pa vs 22 deg after 8 h on silicone"),
    "bias":      (["b"], {}, [], "groove bias of the drive on gratings", "(contact guidance)"),
    "th_ag":     (["th_ag"], {}, [], "own angle within ordered domains on gratings",
                  "parallel gratings 12 deg at 1.4 Pa"),
    "guide":     (["k_cg"], {}, ["D"], "cells with broken junctions follow the grooves (rate x D)",
                  "parallel gratings 10 Pa: connectivity 0.07 yet 16.5 deg"),
    "g_c":       (["g_c"], {}, [], "own elongation of across-ordered domains", "8 Pa AR 3.47 vs 1.4 Pa 3.07"),
    "ar_x":      (["ar_x"], {}, ["xstate"], "own aspect ratio of disordered domains", "(form)"),
    "prot":      (["pi_g"], {}, ["D"], "gratings reduce collapse damage and cell loss",
                  "parallel gratings 4-6 Pa lose order yet stay connected"),
    "fade":      ([], {"fade": 1}, ["D"], "flow drive acts through junctions (drive x (1 - D))",
                  "isolated cells do not align (Stefopoulos Video S4)"),
    "dmg_any":   ([], {"dmg_any": 1}, ["dmg_coll"], "damage per unit of order lost by any collapse (fast or slow)",
                  "(form)"),
}
MECH["dmg_all"] = ([], {"dmg_all": 1}, ["excess"], "damage on all cells (no protection of cells ordered as demanded)", "(form)")
MECH["lag_both"] = ([], {"lag_both": 1}, ["lag"], "lag on both drives (along and across)", "(form)")
REPLACES = {"fast_lin": "fast", "fast": "fast_lin", "slow_auto": "slow"}   # a candidate replaces this term if present




def bname(m):
    return m.split("@")[0]


def jclear_gap(mechs):
    for m in mechs:
        if m.startswith("jclear@"):
            return m.split("@")[1]
    return None


_PEAK_PROTOS = None


def training_peaks(t_J):
    """Peak junction transient at every change of shear of the 20 training protocols (independent of all
    parameters but t_J): {(protocol, time): peak}.  Same recursion as the kernel."""
    global _PEAK_PROTOS
    if _PEAK_PROTOS is None:
        pb = F.Data("train")
        sh = pb.shear
        pp1 = pb.pp1
        lst = []
        for j, p in enumerate(pb.protocols):
            prev = np.r_[0.0, sh[:-1, j]]
            ks = np.nonzero(np.abs(sh[:, j] - prev) > 1e-9)[0]
            ev = []
            for k in ks:
                blocked = bool(pp1[:k + 1, j].any())         # PP1 present at or before this change: J = 0
                ev.append((int(k), float(abs(sh[k, j] - prev[k])), blocked))
            lst.append((p.name, ev))
        _PEAK_PROTOS = lst
    out = {}
    for nm, ev in _PEAK_PROTOS:
        J, kprev = 0.0, 0
        for k, d, blocked in ev:
            J = 0.0 if blocked else J * np.exp(-(k - kprev) * DT / t_J) + d
            kprev = k
            if not blocked:
                out[(nm, round(k * DT, 4))] = J
    return out


def gap_bounds(t_J, gap):
    """Allowed window of J* for a gap: 'below' = between the gradual drop's 10-h and 12-h steps, 'above' = between
    the gradual drop's 12-h step and the next larger peak of any training protocol; 2 % kept from both ends."""
    pk = training_peaks(t_J)
    g10, g12 = pk[("stef22_gradual", 10.0)], pk[("stef22_gradual", 12.0)]
    if gap == "below":
        lo, hi = g10, g12
    else:
        lo = g12
        hi = min([v for v in pk.values() if v > g12 * 1.02] or [g12 * 2])
    return 1.02 * lo, 0.98 * hi                                 # 2 %: a 1 % change of J* still stays 1 % clear


def coc_interval_of(mechs):
    for m in mechs:
        if m.startswith("coc_switch@"):
            a, b = m.split("@")[1].split("-")
            return (float(a), float(b))
    return None


def build(mechs, interval):
    """(free parameter names, flags dict, theta template) for a set of terms and a switch interval."""
    free = list(BASE)
    flags = {f: 0 for f in FLAGS}
    for m in mechs:
        ps, fl, req, *_ = MECH[bname(m)]
        for p in ps:
            if p not in free:
                free.append(p)
        flags.update(fl)
    th = P0.copy()
    for n in PN:
        neu = SUPER[n][3]
        if n not in free and neu is not None:
            th[IDX[n]] = neu
    th[IDX["tau_x"]] = 0.5 * (interval[0] + interval[1])    # any value inside gives the same training fit
    if "fast_lin" in mechs:
        th[IDX["J_s"]] = 0.0                                   # the form without a threshold
    if any(bname(m) == "jclear" for m in mechs) and "J_s" in free:
        free.remove("J_s")                                     # J* = position u_J inside the chosen gap
    return free, flags, th


def full_theta(free, th_tmpl, x, coc_iv=None):
    th = th_tmpl.copy()
    for n, v in zip(free, x):
        th[IDX[n]] = v
    for tgt, src in TIES.items():
        if tgt not in free and src is not None:
            th[IDX[tgt]] = th[IDX[src]]
    if coc_iv is not None:
        th[IDX["tau_xc"]] = 0.5 * (coc_iv[0] + coc_iv[1])
    return th


def n_params(mechs):
    free, _, _ = build(mechs, INTERVALS[0])
    return len(free) + (0 if "tau_x" in free else 1) + (1 if coc_interval_of(mechs) else 0)


# ---------------------------------------------------------------------------------------------
@njit(cache=True)
def _kern(shear, P, bias, preo, grat, coc, pp1, flags, dt, tau_unit):
    n_steps, n = shear.shape
    rec = np.zeros((7, n_steps, n))
    xstate, rate_tau, slow_auto, spread, fade, dmg_any, graded = (flags[0], flags[1], flags[2], flags[3], flags[4],
                                                                  flags[5], flags[6])
    dmg_all = flags[7]
    lag_both = flags[8]
    for j in range(n):
        (tau_x, k_o, th_a, th_c, ar_n, g, a_g, t_p, kappa, rho, t_J, k_f, J_s, k_s, lg_eps, k_x, delta, k_h,
         k_l, lim, lim_si, d_grat, w_l, k_r, k_d, k_t, tau_t, f_coc, b, th_ag, k_cg, g_c, ar_x, pi_g, tau_xc,
         u_J) = P[:, j]
        tx = tau_xc if coc[j] else tau_x
        eps = 10.0 ** lg_eps
        A = 0.0
        C = 0.0
        if preo[j] > 0:
            A = a_g
        elif preo[j] < 0:
            C = a_g
        N = 1.0 - A - C
        X = 0.0
        J = 0.0
        piC = 0.0
        piA = 0.0
        D = 0.0
        R = 1.0
        prev = 0.0
        L_s = lim if coc[j] else lim_si
        prot = 1.0
        if grat[j]:
            L_s += d_grat
            prot = pi_g
        kfac = f_coc if coc[j] else 1.0
        decJ = np.exp(-dt / t_J)
        for k in range(n_steps):
            tau = shear[k, j]
            # junction transient: each change of shear adds its size; first-order relaxation (t_J)
            if pp1[k, j]:
                J = 0.0
            else:
                J = J + abs(tau - prev)
            prev = tau
            # fast collapse rate, averaged exactly over the step while J relaxes: k_f <(J e^(-s/t_J) - J*)+>
            fast = 0.0
            if k_f > 0.0 and J > J_s:
                if J_s > 0.0:
                    s_end = t_J * np.log(J / J_s)
                else:
                    s_end = dt
                if s_end > dt:
                    s_end = dt
                fast = k_f * (J * t_J * (1.0 - np.exp(-s_end / t_J)) - J_s * s_end) / dt
            J = J * decJ
            # preference
            if tau <= 0.0:
                s = 0.0
            elif tau < tx:
                s = 1.0
            else:
                s = -1.0
            if graded == 1:
                mag = abs(tau - tx) / tau_unit if tau > 0.0 else 0.0
            elif rate_tau == 1:
                mag = tau / tau_unit
            else:
                mag = 1.0 if tau > 0.0 else 0.0
            coll_w = (1.0 - D) if fade == 1 else 1.0
            pref = coll_w * s * mag + (b * bias[j] if tau > 0.0 else 0.0)
            pp = pref if pref > 0.0 else 0.0
            pm = -pref if pref < 0.0 else 0.0
            # lag of the across drive
            tgt = 1.0 if pm > 0.0 else 0.0
            tgtA = 1.0 if pp > 0.0 else 0.0
            if t_p > 1e-9:
                piC = piC + (tgt - piC) * (1.0 - np.exp(-dt / t_p))
                piA = piA + (tgtA - piA) * (1.0 - np.exp(-dt / t_p))
            else:
                piC = tgt
                piA = tgtA
            r_na = k_o * kfac * pp * (piA if lag_both == 1 else 1.0) * (1.0 + kappa * A)
            r_nc = k_o * kfac * rho * pm * piC * (1.0 + kappa * C)
            # groove guidance of cells with broken junctions (gratings: towards the groove direction)
            r_ga = 0.0
            r_gc = 0.0
            if grat[j] and k_cg > 0.0:
                if bias[j] > 0:
                    r_ga = k_cg * D
                else:
                    r_gc = k_cg * D
            r_na += r_ga
            r_nc += r_gc
            # collapse of opposed order
            if slow_auto == 1:
                slow = k_s * (eps + X)
            else:
                slow = k_s
            oppA = 1.0 if pref < 0.0 else 0.0
            oppC = 1.0 if pref > 0.0 else 0.0
            r_a = oppA * (fast + slow)
            r_c = oppC * (fast + slow)
            w_f = fast / (fast + slow) if fast + slow > 0.0 else 0.0
            out_n = r_na + r_nc
            fn = 1.0 - np.exp(-out_n * dt)
            n_a = N * fn * r_na / out_n if out_n > 0.0 else 0.0
            n_c = N * fn * r_nc / out_n if out_n > 0.0 else 0.0
            a_x = A * (1.0 - np.exp(-r_a * dt))
            c_x = C * (1.0 - np.exp(-r_c * dt))
            x_a = 0.0
            x_c = 0.0
            if xstate == 1:
                r_xa = k_x * pp + r_ga
                r_xc = k_x * pm + r_gc
                out_x = r_xa + r_xc
                fx = 1.0 - np.exp(-out_x * dt)
                x_a = X * fx * r_xa / out_x if out_x > 0.0 else 0.0
                x_c = X * fx * r_xc / out_x if out_x > 0.0 else 0.0
                A = A - a_x + n_a + x_a
                C = C - c_x + n_c + x_c
                X = X + a_x + c_x - x_a - x_c
                N = N - n_a - n_c
            else:
                A = A - a_x + n_a
                C = C - c_x + n_c
                N = N + a_x + c_x - n_a - n_c
            if N < 0.0:
                N = 0.0
            lost = a_x + c_x
            coll_fast = (lost if dmg_any == 1 else w_f * lost) / dt
            coll_fast_loss = w_f * lost / dt
            # damage
            matched = 1.0
            if pref > 0.0:
                matched = A
            elif pref < 0.0:
                matched = C
            if dmg_all == 1:
                matched = 0.0 if tau > 0.0 else 1.0
            ov = tau - L_s
            if spread == 1:
                z = ov / w_l
                if z > 30.0:
                    exc = ov
                else:
                    exc = w_l * np.log1p(np.exp(z))
            else:
                exc = ov if ov > 0.0 else 0.0
            src = prot * delta * coll_fast + k_l * exc * (1.0 - matched)
            D = 1.0 - (1.0 - D) * np.exp(-src * dt)
            D = D * np.exp(-k_h * dt)
            # cells retained
            ovt = tau - tau_t
            loss = prot * k_r * coll_fast_loss + k_d * D + (k_t * ovt if ovt > 0.0 else 0.0)
            R = R * np.exp(-loss * dt)
            rec[0, k, j] = N
            rec[1, k, j] = A
            rec[2, k, j] = C
            rec[3, k, j] = X
            rec[4, k, j] = D
            rec[5, k, j] = R
            rec[6, k, j] = J
    return rec


class Model:
    """A model of the family: a set of terms and a switch interval."""

    def __init__(self, mechs, interval, fixed=None):
        self.mechs = list(mechs)
        self.interval = tuple(interval)
        self.fixed = dict(fixed or {})
        self.free, self.flags, self.tmpl = build(self.mechs, self.interval)
        for n, v in self.fixed.items():
            if n in self.free:
                self.free.remove(n)
            self.tmpl[IDX[n]] = v
        self.lo = np.array([SUPER[n][1] for n in self.free])
        self.hi = np.array([SUPER[n][2] for n in self.free])
        self.x0 = np.array([SUPER[n][0] for n in self.free])
        self.coc_iv = coc_interval_of(self.mechs)
        self.k = len(self.free) + (0 if "tau_x" in self.free else 1) + (1 if self.coc_iv else 0)

    def theta(self, x):
        th = full_theta(self.free, self.tmpl, x, self.coc_iv)
        for n, v in self.fixed.items():
            th[IDX[n]] = v
        gap = jclear_gap(self.mechs)
        if gap is not None:
            lo, hi = gap_bounds(th[IDX["t_J"]], gap)
            th[IDX["J_s"]] = lo + th[IDX["u_J"]] * (hi - lo)
        return th

    def theta_at(self, x, tau_x):
        th = self.theta(x)
        th[IDX["tau_x"]] = tau_x
        return th

    def spec(self):
        return dict(mechs=self.mechs, interval=list(self.interval), fixed=self.fixed)



# rates, times and gains span decades: their starts are spread evenly in log10 over [hi / 10^4, hi]
LOG_SAMPLED = {"k_o", "kappa", "t_J", "k_f", "k_s", "k_x", "delta", "k_h", "k_l", "k_r", "k_d", "k_t", "k_cg", "t_p"}


LOG_LHS = [True]       # the refit of this row used log-spread starts (the selection itself ran with linear ones)


def lhs(model, n, rng):
    """Latin hypercube over the middle 80 % of each range (in log10 for LOG_SAMPLED, see above)."""
    perm = np.array([rng.permutation(n) for _ in model.free]).T
    out = []
    for i in range(n):
        u = 0.1 + 0.8 * (perm[i] + rng.random(len(model.free))) / n
        x = model.lo + u * (model.hi - model.lo)
        for j, nm in enumerate(model.free):
            if LOG_LHS[0] and nm in LOG_SAMPLED:
                a, b = np.log10(max(model.lo[j], model.hi[j] * 1e-4)), np.log10(model.hi[j])
                x[j] = 10 ** (a + u[j] * (b - a))
        out.append(x)
    return out


class Fine(F.Data):
    """The model on the 5-min record repeated m times (dt = DT / m), value at grid index k read at record k m
    (the state at its own time; record 0 is the initial state)."""

    def __init__(self, model=None, role="train", m=M_C, footing="table", exclude=()):
        super().__init__(role, footing, exclude)
        self.model = Model(TERMS, INTERVAL) if model is None else model
        self.m = self.mref = int(m)
        self.sh_f = np.ascontiguousarray(np.repeat(self.shear, self.mref, axis=0))
        self.pp1_f = np.ascontiguousarray(np.repeat(self.pp1, self.mref, axis=0))
        self.kf = self.k * self.mref - 1          # state at time k*DT; -1 -> initial state
        self.free = list(self.model.free)
        self.lo, self.hi, self.x0 = self.model.lo, self.model.hi, self.model.x0

    def _sim(self, th):
        shear = self.sh_f
        n_steps, n = shear.shape
        P = np.ascontiguousarray(np.broadcast_to(np.asarray(th, float)[:, None], (NP, n)))
        bias, preo, grat, coc, f = self.bias, self.preorder, self.grat, self.coc, self.order
        fl = np.array([self.model.flags[k] for k in FLAGS], np.int64)
        rec = _kern(shear, P, bias, preo, grat, coc, self.pp1_f, fl, DT / self.mref, TAU_UNIT)
        # initial state row (time 0) prepended so index -1 maps to it
        init = np.zeros((7, 1, n))
        A0 = np.where(preo > 0, th[IDX["a_g"]], 0.0)
        C0 = np.where(preo < 0, th[IDX["a_g"]], 0.0)
        init[0, 0] = 1 - A0 - C0
        init[1, 0] = A0
        init[2, 0] = C0
        init[5, 0] = 1.0
        rec = np.concatenate([init, rec], axis=1)
        out = dict(zip(("N", "A", "C", "X", "D", "R", "J"), rec))
        p = dict(zip(PN, th))
        tha = np.where(grat, p["th_ag"], p["th_a"])
        th_a = 45.0 - f * (45.0 - tha)
        th_c = 45.0 + f * (p["th_c"] - 45.0)
        out["angle"] = out["A"] * th_a + out["C"] * th_c + (out["N"] + out["X"]) * 45.0
        out["ar"] = (p["ar_n"] + f * (p["g"] * out["A"] + p["g_c"] * out["C"]) + out["X"] * (p["ar_x"] - p["ar_n"]))
        out["ci"] = 1.0 - out["D"]
        out["retention"] = out["R"]
        return out

    def predict(self, x, th=None):
        th = self.model.theta(np.asarray(x, float)) if th is None else th
        out = self._sim(th)
        return np.array([out[q][kf + 1, j] for q, kf, j in zip(self.q, self.kf, self.j)])

    def residuals(self, x):
        return (self.predict(x) - self.y) / self.s

    def chi2(self, x):
        r = self.residuals(x)
        return float(r @ r)
