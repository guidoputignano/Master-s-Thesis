"""The bill of the selected model: refits after removing one rule, changing one form, or adding one term.

The variants are not part of the model (model.py); they exist only to price each rule. The variant
kernel `_vtraj` integrates the model of model.py exactly (same scheme, same order of updates) when
every flag is at its default and the extra parameters are neutral; tests/test_conditioning.py checks
this. Flags:

  sw    2 step switch (model) | 0 tanh switch of width w_x, tau_x continuous
  si    1 silicone limit = flat limit (model) | 0 own silicone limit lim_si
  mm    1 damage only on cells not ordered as the drive demands, (1 - M) (model) | 0 on all cells
  slow  1 slow collapse k_s (eps + X) (model) | 0 first order k_s
  cg    1 contact guidance above D_c (model) | 2 linear weight D with a finite rate k_cg
  cginf 1 transfer of X at once (model) | 0 at the finite rate k_cg (k_cg = 0: no contact guidance)
  pp1   1 PP1 holds J = 0 (model) | 0 PP1 has no effect
  tt    1 stripping above the surface's damage limit (model) | 0 above an own threshold tau_t
  mir   1 across angle on gratings 90 - theta_A^S (model) | 0 the flat across angle
Extra parameters (neutral value in brackets): w_x (tanh width), k_h (healing, 0), k_d (loss from
damaged junctions per Pa of shear, 0), lim_si (own silicone limit), k_cg (finite contact-guidance
rate), a_grat (fraction ordered along the grooves before flow, 1), tau_t (own stripping threshold).
"""
import time

import numpy as np
from numba import njit

from . import calibrate as C
from . import model as M

EXTRA = {
    "w_x": M.Param("w_x", "Pa", "width of a tanh switch", 0.02, 6.0, "search limit", "search limit", "value", "-",
                   (0.05, 2.0), "lin"),
    "k_h": M.Param("k_h", "1/h", "healing of junction damage", 1e-6, M.R_MAX, "search limit", "search limit (24 /h)", "log10",
                   "rate", (1e-4, 1.0), "log"),
    "k_d": M.Param("k_d", "1/(Pa h)", "cell loss from damaged junctions per Pa of shear", 1e-7, M.R_MAX, "search limit",
                   "search limit (24 /h)", "log10", "rate", (1e-5, 0.1), "log"),
    "lim_si": M.Param("lim_si", "Pa", "own damage limit on silicone", 0.0, 20.0, "sign", "search limit", "value", "-",
                      (2.0, 12.0), "lin"),
    "k_cg": M.Param("k_cg", "1/h", "finite contact-guidance rate", 1e-3, M.R_MAX, "search limit", "search limit (24 /h)",
                    "log10", "rate", (0.1, 20.0), "log"),
    "a_grat": M.Param("a_grat", "1", "fraction ordered along the grooves before flow", 0.0, 1.0, "fraction", "fraction",
                      "value", "-", (0.6, 1.0), "lin"),
    "tau_t": M.Param("tau_t", "Pa", "own stripping threshold", 0.0, 12.0, "sign", "search limit", "value", "-",
                     (2.0, 10.0), "lin"),
}
PARAMS = dict(M.PARAMS)
PARAMS.update(EXTRA)
NAMES = list(PARAMS)
NEUTRAL = dict(w_x=0.15, k_h=0.0, k_d=0.0, lim_si=5.0, k_cg=0.0, a_grat=1.0, tau_t=5.0)
FLAG_KEYS = ("sw", "si", "mm", "slow", "cg", "cginf", "pp1", "tt", "mir")
DEFAULT_FLAGS = dict(sw=2, si=1, mm=1, slow=1, cg=1, cginf=1, pp1=1, tt=1, mir=1)


@njit(cache=True)
def _vtraj(shear, pp1, P, grat, coc, fo, m, dt, flags, out):
    """One protocol of a variant; out (6, n_steps): N, A, C, X, D, R at the start of each step."""
    n_steps = shear.shape[0]
    sw_f, si_f, mm_f, slow_f, cg_f, cginf_f, pp1_f, tt_f, mir_f = (flags[0], flags[1], flags[2], flags[3], flags[4],
                                                                   flags[5], flags[6], flags[7], flags[8])
    k_a, kappa, t_p, k_f, J_s, t_J, k_s = P[0], P[1], P[2], P[3], P[4], P[5], P[6]
    eps = 10.0 ** P[7]
    k_l, L, dg, k_r, k_t, f_coc, D_c, tau_x = P[12], P[13], P[14], P[15], P[16], P[17], P[18], P[19]
    w_x, k_h, k_d, lim_si, k_cg, a_grat, tau_t = P[20], P[21], P[22], P[23], P[24], P[25], P[26]
    lim = L if (coc != 0 or si_f == 1) else lim_si
    if grat != 0:
        lim += dg
    thr_t = lim if tt_f == 1 else tau_t
    kfac = f_coc if coc != 0 else 1.0
    th_a = 45.0 - fo * (45.0 - P[8])
    th_c = 90.0 - th_a if (grat != 0 and mir_f == 1) else 45.0 + fo * (P[9] - 45.0)
    s_a = abs(np.cos(2.0 * np.deg2rad(th_a)))
    s_c = abs(np.cos(2.0 * np.deg2rad(th_c)))
    h = dt / m
    decJ = np.exp(-h / t_J) if t_J > 0.0 else 0.0
    decP = 1.0 - np.exp(-h / t_p) if t_p > 0.0 else 1.0
    A = a_grat if grat > 0 else 0.0
    C = a_grat if grat < 0 else 0.0
    X = 0.0
    N = 1.0 - A - C
    tau_h = 0.0
    D = 0.0
    R = 1.0
    pi_c = 0.0
    for k in range(n_steps):
        out[0, k] = N
        out[1, k] = A
        out[2, k] = C
        out[3, k] = X
        out[4, k] = D
        out[5, k] = R
        tau = shear[k]
        act = 1.0 if tau > 0.0 else 0.0
        if sw_f == 0:
            sw = np.tanh((tau_x - tau) / w_x)
        else:
            sw = 1.0 if tau < tau_x else (-1.0 if tau > tau_x else 0.0)
        pref = act * sw
        pp = pref if pref > 0 else 0.0
        pm = -pref if pref < 0 else 0.0
        ovl = tau - lim
        ovt = tau - thr_t
        for sub in range(m):
            J = abs(tau - tau_h)
            tau_h = tau - (tau - tau_h) * decJ
            if pp1_f == 1 and pp1[k]:
                J = 0.0
                tau_h = tau
            pi_c = pi_c + (pm - pi_c) * decP
            if cg_f == 1:
                iso = 1.0 if D > D_c else 0.0
            else:
                iso = D
            n_a = 0.0
            n_c = 0.0
            if N > 0.0 and (pp > 0.0 or pm > 0.0):
                if pp > 0.0:
                    u0 = A
                    rate = k_a * pp * kfac
                else:
                    u0 = C
                    rate = k_a * min(pm, pi_c) * kfac
                if rate > 0.0:
                    if kappa > 0.0:
                        b_ = 1.0 / kappa
                        ex = rate * kappa * (N + u0 + b_) * h
                        if ex > 50.0:
                            du = N
                        else:
                            bu = b_ + u0
                            du = N * bu * np.expm1(ex) / (N + bu * np.exp(ex))
                    else:
                        du = N * (1.0 - np.exp(-rate * h))
                    du = min(max(du, 0.0), N)
                    if pp > 0.0:
                        n_a = du
                    else:
                        n_c = du
            c = k_s * (eps + X) if slow_f == 1 else k_s
            if k_f > 0.0 and J > J_s:
                if J_s > 0.0:                   # as model._kernel: J* = 0 is inside the bounds
                    fr = t_J * np.log(J / J_s) / h
                else:
                    fr = 1.0 if t_J > 0.0 else 0.0
                c += k_f * (fr if fr < 1.0 else 1.0)
            a_x = A * (1.0 - np.exp(-pm * c * h))
            c_x = C * (1.0 - np.exp(-pp * c * h))
            x_a = 0.0
            x_c = 0.0
            if grat != 0:
                if cginf_f == 1:
                    fx = 1.0 if iso >= 1.0 else 0.0
                elif k_cg > 0.0:
                    fx = 1.0 - np.exp(-k_cg * iso * h)
                else:
                    fx = 0.0
                if grat > 0:
                    x_a = X * fx
                else:
                    x_c = X * fx
            A = A - a_x + n_a + x_a
            C = C - c_x + n_c + x_c
            X = X + a_x + c_x - x_a - x_c
            N = 1.0 - A - C - X
            if N < 0.0:
                N = 0.0
            matched = A if pref >= 0 else C
            if ovl > 0.0 and k_l > 0.0:
                D = 1.0 - (1.0 - D) * np.exp(-k_l * ovl * ((1.0 - matched) if mm_f == 1 else 1.0) * h)
            if k_h > 0.0:
                D = D * np.exp(-k_h * h)
            loss = k_r * (a_x * s_a + c_x * s_c) / h + k_d * D * tau
            if ovt > 0.0:
                loss += k_t * ovt
            R = R * np.exp(-loss * h)


@njit(cache=True)
def _vcols(shear, pp1, P, grat, coc, fo, m, dt, flags):
    n_steps, n = shear.shape
    out = np.zeros((6, n_steps, n))
    buf = np.zeros((6, n_steps))
    for j in range(n):
        _vtraj(np.ascontiguousarray(shear[:, j]), np.ascontiguousarray(pp1[:, j]), np.ascontiguousarray(P[:, j]),
               grat[j], coc[j], fo[j], m, dt, flags, buf)
        out[:, :, j] = buf
    return out


def vsimulate(shear, theta, surfaces, pp1, flags, m=M.M_SUB):
    """Variant simulation; theta (27,) in bill.NAMES order. Returns dict N, A, C, X, D, R, angle, ar, ci."""
    shear = np.ascontiguousarray(np.asarray(shear, float))
    n_steps, n = shear.shape
    th = np.asarray(theta, float)
    P = np.ascontiguousarray(np.broadcast_to(th[:, None], (len(NAMES), n)))
    pp = np.ascontiguousarray(np.asarray(pp1, np.bool_))
    grat = np.array([s.grating for s in surfaces], np.int64)
    coc = np.array([int(s.coc) for s in surfaces], np.int64)
    fo = np.array([s.order for s in surfaces], float)
    fl = np.array([dict(DEFAULT_FLAGS, **flags)[k] for k in FLAG_KEYS], np.int64)
    rec = _vcols(shear, pp, P, grat, coc, fo, int(m), M.DT, fl)
    out = dict(zip(("N", "A", "C", "X", "D", "R"), rec))
    p = dict(zip(NAMES, th))
    th_a = 45.0 - fo * (45.0 - p["theta_A"])
    gr = grat != 0
    th_c = np.where(gr & (fl[8] == 1), 90.0 - th_a, 45.0 + fo * (p["theta_C"] - 45.0))
    s_a, s_c = np.abs(np.cos(2 * np.deg2rad(th_a))), np.abs(np.cos(2 * np.deg2rad(th_c)))
    out["angle"] = out["A"] * th_a + out["C"] * th_c + (out["N"] + out["X"]) * 45.0
    out["ar"] = p["AR_0"] + p["gamma"] * (out["A"] * s_a + out["C"] * s_c)
    out["ci"] = 1.0 - out["D"]
    return out


class VariantProblem(C.Problem):
    """calibrate.Problem whose predictions come from a variant (flags) with the 27-vector of bill.NAMES."""

    def __init__(self, flags=None, **kw):
        super().__init__(**kw)
        self.flags = dict(DEFAULT_FLAGS, **(flags or {}))
        self.spec["flags"] = self.flags

    def simulate(self, theta, fields=None, lengths=None):
        return vsimulate(self.shear, theta, self.surfaces, self.pp1, self.flags, self.m)


def extend(theta, **extra):
    """27-vector from a model parameter vector and extra values (neutral by default)."""
    th = M.theta_vector(theta)
    e = dict(NEUTRAL, **extra)
    return np.r_[th, [e[n] for n in EXTRA]]


# ------------------------------------------------------------------------------------------------
# The table
# ------------------------------------------------------------------------------------------------
def tests(theta):
    """(kind, name, flags, free (model names dropped / extra names added), fixed values, delta k)."""
    p = M.as_dict(theta)
    return [
        ("removal", "recruitment kappa (-> 0)", {}, dict(drop=["kappa"]), dict(kappa=0.0), 1),
        ("removal", "lag of the across drive t_p (-> 0)", {}, dict(drop=["t_p"]), dict(t_p=0.0), 1),
        ("removal", "fast collapse route (k_f, J*, t_J) and the PP1 rule", dict(pp1=0),
         dict(drop=["k_f", "J_star", "t_J"]), dict(k_f=0.0), 4),
        ("removal", "PP1 rule (PP1 does not hold J = 0)", dict(pp1=0), {}, {}, 1),
        ("removal", "slow collapse route (k_s, eps)", {}, dict(drop=["k_s", "lg_eps"]), dict(k_s=0.0), 2),
        ("removal", "growth of the slow collapse (eps + X -> first order)", dict(slow=0), dict(drop=["lg_eps"]), {}, 1),
        ("removal", "excess-shear damage (k_l, L, Delta_g, D_c) and the (1 - M) rule; stripping gets its own threshold",
         dict(mm=0, tt=0, cginf=0), dict(drop=["k_l", "L", "Delta_g", "D_c"], add=["tau_t"]),
         dict(k_l=0.0, tau_t=p["L"]), 4),
        ("removal", "rule (1 - M): damage only on cells not ordered as demanded", dict(mm=0), {}, {}, 1),
        ("removal", "grating rise of the damage limit Delta_g (-> 0)", {}, dict(drop=["Delta_g"]), dict(Delta_g=0.0), 1),
        ("removal", "cell loss per collapse k_r (-> 0)", {}, dict(drop=["k_r"]), dict(k_r=0.0), 1),
        ("removal", "stripping k_t (-> 0)", {}, dict(drop=["k_t"]), dict(k_t=0.0), 1),
        ("removal", "contact guidance of damaged cells on gratings (D_c)", dict(cginf=0), dict(drop=["D_c"]),
         dict(k_cg=0.0), 1),
        ("removal", "COC ordering factor f_coc (-> 1)", {}, dict(drop=["f_coc"]), dict(f_coc=1.0), 1),
        ("form", "across angle on gratings = flat across angle (no mirror rule)", dict(mir=0), {}, {}, 0),
        ("form", "contact guidance: linear weight D with a finite rate (k_cg replaces D_c)", dict(cg=2, cginf=0),
         dict(drop=["D_c"], add=["k_cg"]), dict(k_cg=5.0), 0),
        ("form", "one stripping threshold for all surfaces instead of the surface's damage limit", dict(tt=0),
         dict(add=["tau_t"]), dict(tau_t=p["L"]), -1),
        ("addition", "smooth switch: tanh of width w_x, tau_x continuous", dict(sw=0), dict(add=["w_x", "tau_x"]),
         dict(w_x=0.15, tau_x=5.86), -1),
        ("addition", "finite contact-guidance rate k_cg above D_c", dict(cginf=0), dict(add=["k_cg"]), dict(k_cg=20.0), -1),
        ("addition", "junction healing k_h", {}, dict(add=["k_h"]), dict(k_h=1e-3), -1),
        ("addition", "own silicone damage limit", dict(si=0), dict(add=["lim_si"]), dict(lim_si=p["L"]), -1),
        ("addition", "grating pre-order fraction a_grat < 1", {}, dict(add=["a_grat"]), dict(a_grat=0.98), -1),
        ("addition", "cell loss from damaged junctions k_d", {}, dict(add=["k_d"]), dict(k_d=1e-5), -1),
    ]


def run(theta, n_fresh=8, seed=9100, processes=None, log=print):
    """Refit every variant: one start from the selected optimum mapped to the variant (added terms at
    their neutral or stated start, removed terms at their removal value), plus n_fresh Latin-hypercube
    starts; best 3 short fits polished, then the threshold grid polish (calibrate.grid_polish). Delta chi2
    and delta BIC against the base refitted the same way."""
    th = M.theta_vector(theta)
    base_free = list(M.FIT_NAMES)
    pspec0 = dict(flags={})
    sp0 = C.Space(base_free, base=extend(th), cat="bill")
    pb0 = C.get_problem(pspec0)
    th0, c0, _ = C.fit_from(pb0, sp0, sp0.y(extend(th)), 3000)
    th0, c0, _ = C.grid_polish(pspec0, sp0, th0, rounds=2, processes=processes, log=lambda *a: None)
    k0 = C.N_K
    ln_n = float(np.log(len(pb0.y)))
    out = dict(base=dict(chi2=c0, k=k0, n=len(pb0.y), theta=list(map(float, th0[:len(M.NAMES)]))), tests={})
    log(f"bill base: chi2 {c0:.3f}, k {k0}")
    for i, (kind, name, flags, fr, fixed, dk) in enumerate(tests(th0[:len(M.NAMES)])):
        t0 = time.time()
        free = [n for n in base_free if n not in fr.get("drop", [])] + list(fr.get("add", []))
        start = th0.copy()
        for n, v in fixed.items():
            start[NAMES.index(n)] = v
        sp = C.Space(free, base=start, cat="bill")
        pspec = dict(flags=flags)
        r = C.multistart(pspec, sp, sp.lhs(n_fresh, seed + 17 * i), n_polish=3, extra=[sp.y(start)], processes=processes)
        r["before_grid_polish"] = r["chi2"]
        r["theta"], r["chi2"], _ = C.grid_polish(pspec, sp, r["theta"], rounds=2, processes=processes, log=lambda *a: None)
        c = r["chi2"]
        out["tests"][name] = dict(kind=kind, flags=flags, free=free, fixed=fixed, dk=dk, k=k0 - dk, chi2=c,
                                  dchi2=c - c0, dBIC=c - c0 - dk * ln_n, best_from=r["from_"],
                                  before_grid_polish=r["before_grid_polish"],
                                  polished=r["polished"], theta=dict(zip(NAMES, map(float, r["theta"]))),
                                  seconds=time.time() - t0)
        log(f"{kind:8s} {name[:80]:80s} dk {dk:+d} chi2 {c:8.2f} d {c - c0:+8.2f} dBIC {c - c0 - dk * ln_n:+8.2f} "
            f"[{r['from_']}] {time.time() - t0:.0f}s")
    return out
