"""Conditioning a device in its own flow: the HVAD inflow cannula, using only what the source reports.

Source
------
Ghodrati, Maurer, Schloeglhofer, Khienwad, Zimpfer, Beitzke, Zonta, Moscato, Schima and Aigner, The influence of
left ventricular assist device inflow cannula position on thrombosis risk, Artif Organs 2020;44(9):939-46
(doi 10.1111/aor.13705, PMID 32302423, PMC7496759; open access). What it reports on the wall shear stress (WSS) at
the inflow cannula (IC) surface:
- Sect. 2.5: three categories, 'low nonphysiological range (WSS < 0.3 Pa)', 'physiological range (0.3 < WSS < 9 Pa)'
  and 'high nonphysiological range (WSS > 9 Pa)' (BAND_EDGES).
- Fig. 4A: the IC area in each category, printed on the bars in cm2 (BAND_AREA_CM2): patient 1 2.1, 8.3, 1.1;
  patient 2 4.0, 7.1, 0.9. The printed values have one decimal (each area is known to +-0.05 cm2).
- Table 1: the operating points (OPERATING_POINT), for the record only; nothing below uses them.
- Transient CFD over 9 cardiac cycles. The text does not say whether the categories use time-averaged WSS.
It does not report a WSS value inside any category, the distribution within a category, a WSS value at the tip
(Sect. 3 says only that 'high nonphysiological WSS was observed at the tip of the IC'), or the WSS at any pump flow
other than the operating point. So this module uses the band edges and the per-patient areas only: it chooses no
level inside a band, does not average the two patients and does not scale shear with pump flow (the only flow
commands are 'off', static culture at 0 Pa everywhere, and the operating flow).

Stated assumptions (not from data)
----------------------------------
SURFACE_STAND_IN  no conditioning data exist for the cannula surface (the source calls it 'the sintered HVAD IC');
                  the kinetics of flat silicone (model.SURFACES['silicone_flat']) stand in for it.
STEADY            each point of the surface sees a constant shear, its operating WSS; the source's flow is
                  pulsatile and the model is calibrated on steady shear.
IN_DEVICE         in-device conditioning reproduces at every point the WSS of the patient at the operating flow
                  (a loop that reproduces the patient's flow field, or conditioning in situ), and implantation
                  at T_c does not interrupt the local shear.

Problem
-------
Calibrated set     {0} union [tau_cal_min, tau_cal_max] of the stand-in surface (design.calibrated_range; [1.4, 8]
                   Pa on silicone, computed from the training protocols).
Bands' calibrated  B1 [0, 0.3): {0}; B2 (0.3, 9): [1.4, 8]; B3 (9, inf): none (calibrated_parts). Every band has
parts              an uncalibrated part of positive length.
Strategies         one flow command for the whole device, on [0, T_c); every point at its local shear tau from T_c
                   to T_c + T_u:
                   (i)   operating flow at once: tau from t = 0 (delay s = 0);
                   (ii)  delayed start: static for s h, then the operating flow; s in {0, DS, ..., T_c} (design.DS
                         grid; s = T_c is no conditioning at all);
                   (iii) chamber: CHAMBER_SHEAR = 1.4 Pa uniformly for T_c in a parallel-plate chamber, then
                         implantation, each point jumping to its local shear (the group's standard protocol:
                         Wu 2021 Methods 2.5, Stefopoulos 2022 Fig. 4g).
T_c, T_u           T_c in design.T_C_MAP (8, 12, 16 h; input), T_u = design.T_U (24 h, Dardik 1999).
Outcome per local  for each tau on the grid {0} union {tau_cal_min, multiples of DTAU in the range, tau_cal_max}
shear              (DTAU = 0.25 Pa, numerical setting; checked against DTAU_FINE = 0.05 Pa): the posterior draws'
                   q = min over the use window of R (1 - D) F (design.outcomes; F = A if tau < tau_x of the draw,
                   else C), R, CI = 1 - D and F at the minimum, at T_c and at T_c + T_u; posterior means (and
                   q 5/50/95 %).
                   At tau = 0 the local shear demands no direction, so F is not defined: q(0) is given as the
                   interval [0, min over use of R (1 - D)] (every F in [0, 1]); the values with F = A (design's
                   convention for tau below tau_x) and F = 1 are listed for information only. A paired difference at
                   0 Pa is [-1, 1] for q and F, except between strategies with the same shear history there (every
                   delay: no flow at all), whose states, and so q and F under any definition, are equal (0).
Bounds (per        shares a_b = area_b / total area of the patient, at the printed areas and over the +-0.05 cm2
patient)           rounding box. For a quantity m (single strategy) or a paired difference (two strategies):
                   strict       the rule: any distribution within each band; points in a band's calibrated
                                part contribute the model's value, points in the rest contribute [0, 1] (single) or
                                [-1, 1] (difference). Since every band has an uncalibrated part, this bound is
                                [0, 1] or [-1, 1] whatever the model says (computed, not assumed).
                   calibrated-part reading (an assumption the source does not support, the most favourable one):
                                each band's area lies in its calibrated part (B1 at 0 Pa, B2 anywhere in
                                [1.4, 8] Pa); B3, which has none, contributes [0, 1] or [-1, 1].
                   required share: the smallest share c of the area that must lie in [tau_cal_min, tau_cal_max]
                                (the rest unknown, [-1, 1]) for the sign of an area-mean difference to be fixed
                                under every distribution: c* = 1 / (1 + min over the calibrated range of |diff|)
                                when the difference has one sign there; the source allows at most c = a_B2.
Delay choice       the area-weighted objective needs the within-band distribution, which the source does not give,
                   so no delay is chosen. Reported instead: for each T_c and quantity, the delays not dominated
                   pointwise on the calibrated range (posterior means; values closer than TIE, the round-off level,
                   count as equal), whether one delay dominates all others, the delays that dominate the operating
                   flow at once, the best delay at each shear and each delay's largest shortfall against that best.

`python -m conditioning.device` writes results/conditioning/device.json (stages in run(); 1 numba thread unless
given).
"""
import time
import warnings
from itertools import product

import numpy as np

from . import design as Dsg
from . import model as M

GHODRATI = ("Ghodrati, Maurer, Schloeglhofer, Khienwad, Zimpfer, Beitzke, Zonta, Moscato, Schima and Aigner, "
            "Artif Organs 2020;44(9):939-46 (doi 10.1111/aor.13705, PMID 32302423, PMC7496759)")
BAND_EDGES = (0.3, 9.0)          # Pa, Ghodrati 2020 Sect. 2.5 and Fig. 4A legend
BAND_NAMES = ("B1 (WSS < 0.3 Pa)", "B2 (0.3 < WSS < 9 Pa)", "B3 (WSS > 9 Pa)")
BAND_AREA_CM2 = {"patient 1": (2.1, 8.3, 1.1),     # Ghodrati 2020 Fig. 4A, values printed on the bars
                 "patient 2": (4.0, 7.1, 0.9)}
AREA_HALF_UNIT = 0.05            # cm2: half the last printed digit of the Fig. 4A areas (rounding interval)
OPERATING_POINT = {"patient 1": dict(pump_speed_rpm=2600, pump_flow_L_min=4.2, LV_end_systolic_volume_cm3=264),
                   "patient 2": dict(pump_speed_rpm=2800, pump_flow_L_min=5.1, LV_end_systolic_volume_cm3=114)}
SURFACE = "silicone_flat"        # stand-in for the cannula surface (SURFACE_STAND_IN)
CHAMBER_SHEAR = 1.4              # Pa, the group's chamber protocol (Wu 2021 Methods 2.5; Stefopoulos 2022 Fig. 4g)
DTAU = 0.25                      # Pa, local-shear grid (numerical setting)
DTAU_FINE = 0.05                 # Pa, refinement check of the grid
T_C = Dsg.T_C_MAP
# Comparisons treat values closer than TIE as equal (numerical setting): q, R, CI and F are products of states updated
# about 10^3 times in double precision (unit round-off 1.1e-16), and equal paths give values that differ by up to a few
# 1e-15. Check: robustness.tie reports every verdict again with 1e-9.
TIE = 1e-12
METRICS = ("q", "R_end", "CI_end", "F_Tc")   # quantities of the bounds and statements
METRIC_TEXT = dict(q="q (min over use of R (1 - D) F)", R_end="retention R at T_c + T_u",
                   CI_end="connectivity CI = 1 - D at T_c + T_u", F_Tc="matched fraction F at T_c (start of use)")
ASSUMPTIONS = dict(
    SURFACE_STAND_IN="No conditioning data exist for the cannula surface (the HVAD inflow cannula is partly sintered); "
                     "the kinetics of flat silicone stand in for it. Every number in this file is for that stand-in.",
    STEADY="Each point of the cannula surface sees a constant shear, its operating WSS. The source's CFD is pulsatile "
           "(9 cardiac cycles) and does not say whether the categories use time-averaged WSS; the model is calibrated "
           "on steady shear.",
    IN_DEVICE="In-device conditioning (strategies i and ii) reproduces at every point the patient's WSS at the operating "
              "flow (a loop that reproduces the patient's flow field, or conditioning in situ), and implantation at "
              "T_c does not interrupt the local shear.",
    NO_FLOW_SCALING="No partial pump flow: the source gives the WSS only at the operating point, so shear is not scaled "
                    "with flow; the flow command is off (0 Pa everywhere) or the operating flow.")


# ------------------------------------------------------------------------------------------------
# Source quantities
# ------------------------------------------------------------------------------------------------
def shares(patient):
    """Area shares of the three bands at the printed Fig. 4A areas (3,)."""
    a = np.asarray(BAND_AREA_CM2[patient], float)
    return a / a.sum()


def share_vertices(patient):
    """Shares at the 8 corners of the rounding box (each printed area +- AREA_HALF_UNIT): (8, 3)."""
    a = np.asarray(BAND_AREA_CM2[patient], float)
    out = []
    for sg in product((-1.0, 1.0), repeat=3):
        v = a + AREA_HALF_UNIT * np.asarray(sg)
        out.append(v / v.sum())
    return np.array(out)


def share_ranges(patient):
    v = share_vertices(patient)
    return [[float(v[:, b].min()), float(v[:, b].max())] for b in range(3)]


def calibrated_parts(surface=SURFACE):
    """Per band: the calibrated part (None, a point (x, x) or an interval (a, b)) and whether the rest of the band
    (outside the calibrated set {0} union [lo, hi]) has positive length."""
    lo, hi = Dsg.calibrated_range(surface)
    bands = ((0.0, BAND_EDGES[0]), (BAND_EDGES[0], BAND_EDGES[1]), (BAND_EDGES[1], np.inf))
    out = []
    for a, b in bands:
        part = None
        if a <= 0.0 < b:
            part = (0.0, 0.0)
        x0, x1 = max(a, lo), min(b, hi)
        if x0 <= x1:
            part = (x0, x1) if part is None else ("0 and", x0, x1)
        cal_len = 0.0 if part is None else max(0.0, min(b, hi) - max(a, lo))
        width = b - a
        out.append(dict(band=(a, b if np.isfinite(b) else "inf"), calibrated_part=part,
                        uncalibrated_part_positive_length=bool(width - cal_len > 1e-12)))
    return out


# ------------------------------------------------------------------------------------------------
# Strategies and local-shear grid
# ------------------------------------------------------------------------------------------------
def delays(T_c, ds=Dsg.DS):
    """Delay grid {0, ds, ..., T_c} (h)."""
    return Dsg._grid(0.0, T_c, ds)


def strategies(T_c, ds=Dsg.DS):
    """(names, design.Path list): delayed start s for every s on the grid (s = 0 is the operating flow at once), then
    the chamber at CHAMBER_SHEAR for T_c. The target of every path is the local shear."""
    names, paths = [], []
    for s in delays(T_c, ds):
        names.append("operating flow at once" if s == 0 else f"delay {s:g} h")
        paths.append(Dsg.Path("step") if s == 0 else Dsg.Path("two-level", L=0.0, s=float(s)))
    names.append("chamber")
    paths.append(Dsg.Path("two-level", L=CHAMBER_SHEAR, s=float(T_c)))
    return names, paths


def local_shears(surface=SURFACE, dtau=DTAU):
    """{0} union {lo, multiples of dtau inside (lo, hi), hi}."""
    lo, hi = Dsg.calibrated_range(surface)
    k = np.arange(np.ceil(lo / dtau - 1e-9), np.floor(hi / dtau + 1e-9) + 1)
    mid = [float(np.round(x * dtau, 10)) for x in k if lo + 1e-9 < x * dtau < hi - 1e-9]
    return [0.0, float(lo)] + mid + [float(hi)]


# ------------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------------
def evaluate(T_c, T_u=Dsg.T_U, thetas=None, taus=None, m=M.M_SUB, threads=1, ds=Dsg.DS):
    """Every strategy at every local shear, for every draw. Returns dict with 'taus', 'names', and arrays
    (n_tau, n_strategies, n_draws): q, t_min, R_min, CI_min, F_min (components at the minimum of Q), R_Tc, CI_Tc,
    F_Tc, R_end, CI_end, F_end; at tau = 0 q is NaN and 'tau0' holds q's interval and the two readings."""
    if T_c + T_u > Dsg.longest_course() + 1e-9:
        raise ValueError(f"T_c + T_u = {T_c + T_u} h exceeds the longest calibrated course")
    thetas = Dsg.load_draws() if thetas is None else np.atleast_2d(thetas)
    taus = local_shears() if taus is None else list(taus)
    names, paths = strategies(T_c, ds)
    k0, ke = int(round(T_c / M.DT)), Dsg.n_steps(T_c, T_u)
    keys = ("q", "t_min", "R_min", "CI_min", "F_min", "R_Tc", "CI_Tc", "F_Tc", "R_end", "CI_end", "F_end")
    out = {k: np.full((len(taus), len(paths), len(thetas)), np.nan) for k in keys}
    tau0 = None
    for j, tau in enumerate(taus):
        sh = Dsg.shear_paths(paths, tau, T_c, T_u)
        oc = Dsg.outcomes(sh, thetas, tau, T_c, SURFACE, m, threads)
        b = M.batch(sh, thetas, SURFACE, None, [k0, ke], ("A", "C", "D", "R"), m, np.float64, threads)
        ac = Dsg.across(tau, thetas)[None, :]
        for i, tag in ((0, "Tc"), (1, "end")):
            out[f"R_{tag}"][j] = b["R"][..., i]
            out[f"CI_{tag}"][j] = 1.0 - b["D"][..., i]
            out[f"F_{tag}"][j] = np.where(ac, b["C"][..., i], b["A"][..., i])
        out["t_min"][j], out["R_min"][j], out["CI_min"][j] = oc["t_min"], oc["R"], oc["one_minus_D"]
        if tau > 0:
            out["q"][j], out["F_min"][j] = oc["q"], oc["F"]
        else:
            # F undefined at zero shear: q(0) in [0, min over use of R (1 - D)]
            u, inv = np.unique(sh, axis=0, return_inverse=True)
            bb = M.batch(u, thetas, SURFACE, None, np.arange(k0, ke + 1), ("A", "C", "N", "X", "D", "R"), m,
                         np.float64, threads)
            rd = (bb["R"] * (1.0 - bb["D"])).min(axis=2)[inv.ravel()]
            qa = (bb["R"] * (1.0 - bb["D"]) * bb["A"]).min(axis=2)[inv.ravel()]
            tau0 = dict(q_hi=rd, q_if_F_eq_A=qa, q_if_F_eq_1=rd, same_history=inv.ravel()[:, None] == inv.ravel()[None, :],
                        A_Tc=bb["A"][:, :, 0][inv.ravel()], C_Tc=bb["C"][:, :, 0][inv.ravel()],
                        N_plus_X_Tc=(bb["N"] + bb["X"])[:, :, 0][inv.ravel()])
            out["F_Tc"][j] = np.nan
            out["F_end"][j] = np.nan
            out["R_min"][j] = np.nan
            out["CI_min"][j] = np.nan
            out["t_min"][j] = np.nan
    return dict(taus=np.array(taus), names=names, delays=delays(T_c, ds), paths=paths, T_c=T_c, T_u=T_u, tau0=tau0,
                **out)


def _mean(x):
    return np.nanmean(x, axis=-1) if np.isfinite(x).any() else np.full(x.shape[:-1], np.nan)


def curves(ev):
    """Posterior means over the draws per strategy (n_strategies, n_tau) and q quantiles."""
    taus = ev["taus"]
    res = dict(tau=taus, strategies=ev["names"],
               inside_switch_interval=[bool(Dsg.switch_interval()[0] < t < Dsg.switch_interval()[1]) for t in taus])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN rows at 0 Pa (F and q not defined there)
        for k in ("q", "R_min", "CI_min", "F_min", "R_Tc", "CI_Tc", "F_Tc", "R_end", "CI_end", "F_end"):
            res[f"{k}_mean"] = np.nanmean(ev[k], axis=2).T if k != "q" else np.mean(ev[k], axis=2).T
        res["q_p5_p50_p95"] = np.percentile(ev["q"], [5, 50, 95], axis=2).transpose(2, 1, 0)   # (n_strat, n_tau, 3)
        res["t_min_p50"] = np.nanmedian(ev["t_min"], axis=2).T
    t0 = ev["tau0"]
    if t0 is not None:
        res["tau0"] = dict(
            note="At 0 Pa the local shear demands no direction, so the matched fraction F is not defined; q(0) lies in "
                 "[0, min over use of R (1 - D)] (any F in [0, 1]). The values with F = A (design's convention below "
                 "tau_x) and F = 1 are listed for information; neither enters a bound. Two strategies with the same "
                 "shear history at 0 Pa (every delay: no flow at all) have the same state, so their difference in q and "
                 "F is 0 under any definition of F.",
            q_interval_mean=[[0.0, float(v)] for v in t0["q_hi"].mean(axis=1)],
            q_if_F_eq_A_mean=t0["q_if_F_eq_A"].mean(axis=1), q_if_F_eq_1_mean=t0["q_if_F_eq_1"].mean(axis=1),
            A_Tc_mean=t0["A_Tc"].mean(axis=1), C_Tc_mean=t0["C_Tc"].mean(axis=1),
            N_plus_X_Tc_mean=t0["N_plus_X_Tc"].mean(axis=1))
    return res


# ------------------------------------------------------------------------------------------------
# Bounds and statements
# ------------------------------------------------------------------------------------------------
def _values_at_zero(ev, metric, a, b=None):
    """(lo, hi) per draw of a metric (b None) or of the difference a - b at tau = 0 (index 0 of the grid)."""
    j = int(np.nonzero(ev["taus"] == 0.0)[0][0])
    n = ev["q"].shape[2]
    if b is not None and metric in ("q", "F_Tc") and ev["tau0"]["same_history"][a, b]:
        # the same shear history gives the same state, hence the same F and q under any definition of F at 0 Pa
        return np.zeros(n), np.zeros(n)
    if metric == "q":
        hi_a = ev["tau0"]["q_hi"][a]
        if b is None:
            return np.zeros_like(hi_a), hi_a
        return -ev["tau0"]["q_hi"][b], hi_a
    if metric == "F_Tc":           # undefined at 0 Pa: any value in [0, 1]
        if b is None:
            return np.zeros(ev["q"].shape[2]), np.ones(ev["q"].shape[2])
        return -np.ones(ev["q"].shape[2]), np.ones(ev["q"].shape[2])
    v = ev[metric][j, a] if b is None else ev[metric][j, a] - ev[metric][j, b]
    return v, v


def band_values(ev, metric, a, b=None):
    """Posterior-mean values on each band's calibrated part: list of (lo, hi) or None per band, and the posterior-mean
    curve on the calibrated interval of B2 (taus, values)."""
    parts = calibrated_parts()
    taus = ev["taus"]
    x = ev[metric][:, a] if b is None else ev[metric][:, a] - ev[metric][:, b]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN row at 0 Pa (F and q not defined there)
        mean = np.nanmean(x, axis=1) if metric != "q" else np.mean(x, axis=1)
    out = []
    for p in parts:
        cp = p["calibrated_part"]
        if cp is None:
            out.append(None)
            continue
        vals = []
        if cp == (0.0, 0.0) or (isinstance(cp[0], str)):
            lo0, hi0 = _values_at_zero(ev, metric, a, b)
            vals += [float(np.mean(lo0)), float(np.mean(hi0))]
        if cp != (0.0, 0.0):
            x0, x1 = cp[-2], cp[-1]
            sel = (taus >= x0 - 1e-9) & (taus <= x1 + 1e-9) & (taus > 0)
            vals += [float(np.min(mean[sel])), float(np.max(mean[sel]))]
        out.append((min(vals), max(vals)))
    return out


def area_bounds(bv, patient, single):
    """Strict and calibrated-part bounds on the area mean (single) or the area-mean difference, at the printed shares
    and widened over the rounding box. bv: band_values output."""
    parts = calibrated_parts()
    u = (0.0, 1.0) if single else (-1.0, 1.0)

    def per_band(strict):
        lo, hi = [], []
        for v, p in zip(bv, parts):
            if v is None:
                lo.append(u[0]), hi.append(u[1])
            elif strict and p["uncalibrated_part_positive_length"]:
                lo.append(min(v[0], u[0])), hi.append(max(v[1], u[1]))
            else:
                lo.append(v[0]), hi.append(v[1])
        return np.array(lo), np.array(hi)

    res = {}
    for nm, strict in (("strict", True), ("calibrated_part_reading", False)):
        lo, hi = per_band(strict)
        a = shares(patient)
        V = share_vertices(patient)
        res[nm] = [float(a @ lo), float(a @ hi)]
        res[nm + "_over_rounding"] = [float((V @ lo).min()), float((V @ hi).max())]
    return res


def _sign_text(mn, mx, tie=None):
    tie = TIE if tie is None else tie
    if mn > tie:
        return "> 0 at every calibrated shear"
    if mx < -tie:
        return "< 0 at every calibrated shear"
    if mn >= -tie and mx <= tie:
        return "= 0 at every calibrated shear"
    if mn >= -tie:
        return ">= 0 at every calibrated shear (= 0 at some)"
    if mx <= tie:
        return "<= 0 at every calibrated shear (= 0 at some)"
    return "changes sign on the calibrated range"


def difference_summary(ev, a, b, metric, arrays=False, tie=None):
    """Paired difference (strategy a minus b) of a metric: on the calibrated interval (taus > 0), its posterior mean,
    paired SE, extremes, sign, per-draw dominance; at 0 Pa; bounds per patient; the required calibrated share."""
    tie = TIE if tie is None else tie
    taus = ev["taus"]
    sel = taus > 0
    d = ev[metric][sel, a] - ev[metric][sel, b]           # (n_tau_c, n_draws)
    n = d.shape[1]
    mean = d.mean(axis=1)
    se = d.std(axis=1) / np.sqrt(n)
    i_mn, i_mx = int(np.argmin(mean)), int(np.argmax(mean))
    tc = taus[sel]
    res = dict(a=ev["names"][a], b=ev["names"][b], metric=metric,
               min=float(mean[i_mn]), tau_at_min=float(tc[i_mn]), se_at_min=float(se[i_mn]),
               max=float(mean[i_mx]), tau_at_max=float(tc[i_mx]), se_at_max=float(se[i_mx]),
               sign=_sign_text(mean.min(), mean.max(), tie),
               fraction_draws_nonneg_everywhere=float(np.mean(np.all(d >= -tie, axis=0))),
               fraction_draws_nonpos_everywhere=float(np.mean(np.all(d <= tie, axis=0))))
    if arrays:
        res.update(tau_calibrated=tc, mean_on_calibrated=mean, se_on_calibrated=se,
                   P_gt_0_on_calibrated=np.mean(d > 0, axis=1))
    lo0, hi0 = _values_at_zero(ev, metric, a, b)
    res["at_0_Pa"] = [float(np.mean(lo0)), float(np.mean(hi0))]
    bv = band_values(ev, metric, a, b)
    res["bounds"] = {p: area_bounds(bv, p, single=False) for p in BAND_AREA_CM2}
    mn, mx = float(mean.min()), float(mean.max())
    if mn > tie:
        cstar, direction = 1.0 / (1.0 + mn), "a > b"
    elif mx < -tie:
        cstar, direction = 1.0 / (1.0 - mx), "a < b"
    else:
        cstar, direction = None, None
    res["required_calibrated_share"] = dict(           # the source allows at most the B2 share (problem.source)
        direction=direction, c_star=cstar,
        below_B2_share={p: (None if cstar is None else bool(cstar < share_ranges(p)[1][0])) for p in BAND_AREA_CM2})
    return res


def single_summary(ev, a, metric):
    bv = band_values(ev, metric, a)
    return dict(band_values=bv, bounds={p: area_bounds(bv, p, single=True) for p in BAND_AREA_CM2})


def delay_dominance(ev, metric, tie=None):
    """Pointwise comparison of the delays on the calibrated interval (posterior means; values within TIE are equal)."""
    tie = TIE if tie is None else tie
    taus = ev["taus"]
    sel = taus > 0
    s = np.asarray(ev["delays"], float)                 # the delays (strategies 0..nd-1; the last is the chamber)
    nd = len(s)
    x = ev[metric][sel][:, :nd]
    mean = np.nanmean(x, axis=2) if metric != "q" else np.mean(x, axis=2)     # (n_tau_c, nd)
    ge = np.all(mean[:, :, None] >= mean[:, None, :] - tie, axis=0)          # ge[i, k]: i >= k everywhere
    gt = np.any(mean[:, :, None] > mean[:, None, :] + tie, axis=0)
    dom = ge & gt                                                            # i dominates k
    nondominated = [float(s[k]) for k in range(nd) if not dom[:, k].any()]
    dominates_all = [float(s[i]) for i in range(nd) if all(ge[i, k] for k in range(nd))]
    best = mean.max(axis=1)
    arg = mean.argmax(axis=1)
    shortfall = (best[:, None] - mean).max(axis=0)
    i0 = 0                                                                    # s = 0: operating flow at once
    better_than_0 = [float(s[i]) for i in range(1, nd) if dom[i, i0]]
    d_best0 = x[np.arange(x.shape[0]), arg] - x[:, i0]                         # paired draws at each tau
    diff0 = mean - mean[:, [i0]]                                               # posterior-mean difference to s = 0
    margins = dict(min=diff0.min(axis=0), max=diff0.max(axis=0),
                   smallest_positive=np.array([float(v[v > tie].min()) if np.any(v > tie) else np.nan for v in diff0.T]),
                   n_tau_tied=np.sum(np.abs(diff0) <= tie, axis=0))
    return dict(metric=metric, delays=s, nondominated=nondominated, dominates_all_others=dominates_all,
                difference_to_s0_on_calibrated=margins,
                delays_dominating_operating_flow_at_once=better_than_0,
                best_delay_per_tau=s[arg], best_value_per_tau=best,
                best_minus_s0_mean=d_best0.mean(axis=1) if metric == "q" else np.nanmean(d_best0, axis=1),
                best_minus_s0_se=np.nanstd(d_best0, axis=1) / np.sqrt(x.shape[2]),
                max_shortfall_per_delay=shortfall,
                smallest_max_shortfall=dict(delay=float(s[int(np.argmin(shortfall))]), value=float(shortfall.min())))


def analyse(ev, tie=None):
    """Curves, single-strategy bounds, paired differences, delay dominance and the statements for one T_c."""
    names = ev["names"]
    nd = len(names) - 1
    i_ch, i0 = nd, 0
    out = dict(T_c=ev["T_c"], T_u=ev["T_u"], curves=curves(ev))
    out["single_bounds"] = {nm: {mt: single_summary(ev, k, mt) for mt in METRICS} for k, nm in enumerate(names)}
    out["differences"] = {}
    out["differences"]["operating flow at once - chamber"] = {
        mt: difference_summary(ev, i0, i_ch, mt, arrays=True, tie=tie) for mt in METRICS}
    for k in range(1, nd):
        out["differences"][f"{names[k]} - operating flow at once"] = {mt: difference_summary(ev, k, i0, mt, tie=tie)
                                                                     for mt in METRICS}
        out["differences"][f"{names[k]} - chamber"] = {mt: difference_summary(ev, k, i_ch, mt, tie=tie)
                                                       for mt in METRICS}
    out["delay_dominance"] = {mt: delay_dominance(ev, mt, tie) for mt in METRICS}
    return out


def _survives(dsum):
    """Which readings fix the sign of the area-mean difference (per patient)."""
    r = {}
    for p, bd in dsum["bounds"].items():
        r[p] = {nm: ("a > b" if bd[nm + "_over_rounding"][0] > 0 else "a < b" if bd[nm + "_over_rounding"][1] < 0
                     else "a >= b" if bd[nm + "_over_rounding"][0] >= 0 else "a <= b" if bd[nm + "_over_rounding"][1] <= 0
                     else "not fixed") for nm in ("strict", "calibrated_part_reading")}
    return r


def statements(an):
    """Plain statements with their verdicts for one T_c: on the calibrated range (posterior means and per draw) and
    for the area means of each patient under the strict rule and the calibrated-part reading."""
    out = []
    for pair, dd in an["differences"].items():
        for mt, ds in dd.items():
            out.append(dict(pair=pair, metric=mt, calibrated_range=ds["sign"], min=ds["min"], tau_at_min=ds["tau_at_min"],
                            max=ds["max"], tau_at_max=ds["tau_at_max"],
                            fraction_draws_nonneg_everywhere=ds["fraction_draws_nonneg_everywhere"],
                            fraction_draws_nonpos_everywhere=ds["fraction_draws_nonpos_everywhere"],
                            area_mean=_survives(ds), c_star=ds["required_calibrated_share"]["c_star"]))
    return out


def survivors(stmts):
    """The statements whose sign is fixed: on the calibrated range (posterior means), and for the area mean of each
    patient under the strict rule and under the calibrated-part reading (over the rounding box)."""
    out = dict(fixed_on_calibrated_range=[], strict={p: [] for p in BAND_AREA_CM2},
               calibrated_part_reading={p: [] for p in BAND_AREA_CM2})
    for st in stmts:
        tag = f"{st['pair']} | {st['metric']}"
        if st["calibrated_range"] != "changes sign on the calibrated range":
            out["fixed_on_calibrated_range"].append(f"{tag}: {st['calibrated_range']}")
        for p, v in st["area_mean"].items():
            for nm in ("strict", "calibrated_part_reading"):
                if v[nm] != "not fixed":
                    out[nm][p].append(f"{tag}: {v[nm]}")
    return out


# ------------------------------------------------------------------------------------------------
# Robustness
# ------------------------------------------------------------------------------------------------
def _verdicts(ev, tie=None):
    """Compact verdicts used to compare runs: per pair and metric the calibrated-range sign and extremes; per metric the
    non-dominated delays and the delays dominating s = 0."""
    an = analyse(ev, tie)
    v = {pair: {mt: dict(sign=ds["sign"], min=ds["min"], max=ds["max"]) for mt, ds in dd.items()}
         for pair, dd in an["differences"].items()}
    dom = {mt: dict(nondominated=d["nondominated"], dominates_all_others=d["dominates_all_others"],
                    delays_dominating_operating_flow_at_once=d["delays_dominating_operating_flow_at_once"])
           for mt, d in an["delay_dominance"].items()}
    return v, dom, an


def compare_verdicts(base, other):
    """Changes in the calibrated-range signs, the largest change of a difference's extremes, and the dominance sets."""
    vb, db = base
    vo, do = other
    changed = [f"{p} | {m}: {vb[p][m]['sign']} -> {vo[p][m]['sign']}" for p in vb for m in vb[p]
               if p in vo and vb[p][m]["sign"] != vo[p][m]["sign"]]
    dext = max(max(abs(vb[p][m]["min"] - vo[p][m]["min"]), abs(vb[p][m]["max"] - vo[p][m]["max"]))
               for p in vb for m in vb[p] if p in vo)
    dch = {m: dict(base=db[m], other=do[m]) for m in db if db[m] != do[m]}
    return dict(n_sign_changes=len(changed), sign_changes=changed, max_change_of_extremes=float(dext),
                dominance_changes=dch)


def robustness(base_evs, thetas, threads=1, log=print):
    out = {}
    base_v = {T: _verdicts(ev)[:2] for T, ev in base_evs.items()}
    # tie tolerance
    out["tie"] = {str(T): dict(tie=1e-9, base_tie=TIE, **compare_verdicts(base_v[T], _verdicts(ev, 1e-9)[:2]))
                  for T, ev in base_evs.items()}
    log("tie 1e-9: sign changes " + str([v["n_sign_changes"] for v in out["tie"].values()])
        + ", dominance changes " + str([len(v["dominance_changes"]) for v in out["tie"].values()]))
    # local-shear grid
    out["tau_grid"] = {}
    for T in T_C:
        t0 = time.time()
        ev = evaluate(T, thetas=thetas, taus=local_shears(dtau=DTAU_FINE), threads=threads)
        v = _verdicts(ev)[:2]
        out["tau_grid"][str(T)] = dict(dtau=DTAU_FINE, n_tau=len(ev["taus"]), **compare_verdicts(base_v[T], v))
        log(f"grid T_c {T}: {out['tau_grid'][str(T)]['n_sign_changes']} sign changes, "
            f"max change {out['tau_grid'][str(T)]['max_change_of_extremes']:.2e} ({time.time() - t0:.0f} s)")
    # sub-steps
    out["substeps"] = {}
    for T in T_C:
        ev = evaluate(T, thetas=thetas, m=8, threads=threads)
        v = _verdicts(ev)[:2]
        dq = float(np.nanmax(np.abs(ev["q"].mean(axis=2) - base_evs[T]["q"].mean(axis=2))))
        out["substeps"][str(T)] = dict(m=8, base_m=M.M_SUB, max_abs_change_mean_q=dq, **compare_verdicts(base_v[T], v))
        log(f"substeps T_c {T}: max |dq| {dq:.2e}, {out['substeps'][str(T)]['n_sign_changes']} sign changes")
    # halves of the draws
    out["draw_halves"] = {}
    for T in T_C:
        ev = base_evs[T]
        res = {}
        for h, sl in (("first 200", slice(0, 200)), ("last 200", slice(200, 400))):
            e2 = {k: (v[..., sl] if isinstance(v, np.ndarray) and v.ndim == 3 else v) for k, v in ev.items()}
            e2["tau0"] = {k: (v if k == "same_history" else v[:, sl]) for k, v in ev["tau0"].items()}
            res[h] = compare_verdicts(base_v[T], _verdicts(e2)[:2])
        out["draw_halves"][str(T)] = res
        log(f"halves T_c {T}: sign changes {[r['n_sign_changes'] for r in res.values()]}")
    # use window
    out["use_window"] = {}
    for T in T_C:
        res = {}
        for Tu in (0.0, Dsg.longest_course() - T):
            ev = evaluate(T, T_u=Tu, thetas=thetas, threads=threads)
            res[f"T_u {Tu:g}"] = compare_verdicts(base_v[T], _verdicts(ev)[:2])
        out["use_window"][str(T)] = res
        log(f"use window T_c {T}: sign changes {[r['n_sign_changes'] for r in res.values()]}")
    # single parameter sets: the point fit (tau_x 5.5, 5.05, 5.95) and the 1.4-4 Pa interval fit (tau_x 1.45, 2.7, 3.95)
    th0, cal = Dsg.load_point()
    sets = {}
    for tx in (5.5, 5.05, 5.95):
        v = th0.copy()
        v[M.IDX["tau_x"]] = tx
        sets[f"point fit, tau_x {tx:g}"] = v
    alt = M.theta_vector(cal["point"]["multistart"]["1.4-4"]["theta"])
    for tx in (1.45, 2.7, 3.95):
        v = alt.copy()
        v[M.IDX["tau_x"]] = tx
        sets[f"1.4-4 Pa interval fit (chi2 {cal['point']['multistart']['1.4-4']['best_chi2']:.2f}), tau_x {tx:g}"] = v
    out["single_sets"] = {}
    for lab, v in sets.items():
        res = {}
        # at tau = tau_x the switch s(tau) is 0 (no drive); with one set on the grid that point is dropped (it has
        # probability zero under the posterior draws)
        taus = [t for t in local_shears() if abs(t - v[M.IDX["tau_x"]]) > 1e-9]
        for T in T_C:
            ev = evaluate(T, thetas=v[None], taus=taus, threads=threads)
            vv, dd, an = _verdicts(ev)
            res[str(T)] = dict(
                operating_flow_minus_chamber={m: vv["operating flow at once - chamber"][m] for m in METRICS},
                delay_dominance=dd,
                best_delay_per_tau_q=an["delay_dominance"]["q"]["best_delay_per_tau"],
                **compare_verdicts(base_v[T], (vv, dd)))
        out["single_sets"][lab] = res
        log(f"set {lab}: sign changes {[r['n_sign_changes'] for r in res.values()]}")
    return out


# ------------------------------------------------------------------------------------------------
# Stage
# ------------------------------------------------------------------------------------------------
def problem():
    lo, hi = Dsg.calibrated_range(SURFACE)
    return dict(
        source=dict(citation=GHODRATI, band_edges_Pa=BAND_EDGES, band_names=BAND_NAMES,
                    band_definition="Sect. 2.5: 'low nonphysiological range (WSS < 0.3 Pa) ..., physiological range "
                                    "(0.3 < WSS < 9 Pa), and high nonphysiological range (WSS > 9 Pa)'",
                    band_area_cm2=BAND_AREA_CM2, area_source="Fig. 4A, values printed on the bars (one decimal)",
                    total_area_cm2={p: float(np.sum(a)) for p, a in BAND_AREA_CM2.items()},
                    shares={p: shares(p) for p in BAND_AREA_CM2},
                    share_ranges_over_rounding={p: share_ranges(p) for p in BAND_AREA_CM2},
                    area_rounding_cm2=AREA_HALF_UNIT, operating_point_table_1=OPERATING_POINT,
                    not_reported=["WSS values or their distribution inside a category",
                                  "a WSS value at the tip (Sect. 3: 'high nonphysiological WSS was observed at the tip "
                                  "of the IC')",
                                  "WSS at any pump flow other than the operating point",
                                  "whether the categories use time-averaged WSS (transient CFD over 9 cardiac cycles)"]),
        assumptions=ASSUMPTIONS,
        surface=SURFACE, calibrated_range=[lo, hi], calibrated_set="{0} union [%g, %g] Pa" % (lo, hi),
        calibrated_parts=[dict(name=BAND_NAMES[i], **p) for i, p in enumerate(calibrated_parts())],
        strategies=dict(
            operating_flow_at_once="operating flow from t = 0: every point at its local shear (delay s = 0)",
            delayed_start="static culture (0 Pa everywhere) for s h, then the operating flow; s in {0, %g, ..., T_c} "
                          "(design.DS); s = T_c is no conditioning" % Dsg.DS,
            chamber="%g Pa uniformly for T_c in a chamber, then implantation, each point at its local shear (the "
                    "group's standard protocol: Wu 2021 Methods 2.5, Stefopoulos 2022 Fig. 4g)" % CHAMBER_SHEAR),
        T_c=list(T_C), T_u=dict(value=Dsg.T_U, source=Dsg.DARDIK),
        local_shear_grid=dict(rule="{0} union {lo, multiples of DTAU inside the range, hi}", DTAU=DTAU,
                              check=f"refined to {DTAU_FINE} Pa (robustness.tau_grid)"),
        outcome="per draw: q = min over the 5-min records in [T_c, T_c + T_u] of R (1 - D) F, F = A if tau < tau_x of "
                "the draw else C (design.outcomes); R, CI = 1 - D and F at the minimum, at T_c and at T_c + T_u. "
                "Posterior means over the 400 draws of calibration.json ensemble.draws (equal weights).",
        F_at_zero_shear="not defined (no direction demanded): q(0) in [0, min over use of R (1 - D)]; F(0) in [0, 1]",
        bounds=dict(
            strict="the rule: any distribution within each band; calibrated part -> the model's posterior-mean value, "
                   "rest of the band -> [0, 1] (single) or [-1, 1] (difference)",
            calibrated_part_reading="assumption (not supported by the source): each band's area lies in its calibrated "
                                    "part (B1 at 0 Pa, B2 anywhere in the calibrated interval); B3 -> [0, 1] or [-1, 1]",
            required_calibrated_share="c* = 1 / (1 + min over the calibrated interval of |difference|), if the difference "
                                      "has one sign there: the smallest share of area in the calibrated interval that "
                                      "fixes the sign with the rest unknown; the source allows at most the B2 share",
            shares="at the printed areas, and the extreme over the rounding box (each area +- 0.05 cm2)"),
        metrics=METRIC_TEXT,
        delay_choice="not made: an area-weighted objective needs the within-band distribution, which the source does "
                     "not give. Reported: delays not dominated pointwise on the calibrated interval (posterior means; "
                     "values closer than TIE count as equal), any delay dominating all others, the delays dominating "
                     "the operating flow at once, the best delay per shear, the largest shortfall of each delay "
                     "against the best.",
        numerics=dict(substeps=M.M_SUB, record_h=M.DT, threads="1 numba thread (run(threads=1))",
                      tie=dict(value=TIE, reason="values closer than this are equal: double-precision round-off of states "
                                                 "updated ~10^3 times; check with 1e-9 in robustness.tie")))


def run(log=print, threads=1, robust=True):
    t_all = time.time()
    thetas = Dsg.load_draws()
    res = dict(problem=problem(), by_T_c={}, survivors={})
    evs = {}
    for T in T_C:
        t0 = time.time()
        evs[T] = evaluate(T, thetas=thetas, threads=threads)
        an = analyse(evs[T])
        res["by_T_c"][str(T)] = an
        res["survivors"][str(T)] = survivors(statements(an))
        d = an["differences"]["operating flow at once - chamber"]
        log(f"T_c {T}: evaluated in {time.time() - t0:.0f} s; operating flow - chamber: "
            + "; ".join(f"{m} [{d[m]['min']:+.3f}, {d[m]['max']:+.3f}] {d[m]['sign']}" for m in METRICS))
        dq = an["delay_dominance"]["q"]
        log(f"  q: nondominated delays {dq['nondominated']}; dominating all {dq['dominates_all_others']}; "
            f"dominating s = 0 {dq['delays_dominating_operating_flow_at_once']}")
    if robust:
        res["robustness"] = robustness(evs, thetas, threads=threads, log=log)
    res["seconds"] = round(time.time() - t_all, 1)
    Dsg.write("device.json", res, indent=None)
    log(f"device.json written ({res['seconds']} s)")
    return res, evs


if __name__ == "__main__":
    import sys
    run(log=lambda *a: print(*a, flush=True), threads=int(sys.argv[1]) if len(sys.argv) > 1 else 1,
        robust="--no-robustness" not in sys.argv)
