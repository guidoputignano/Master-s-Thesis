"""Published observations used to calibrate and test the monolayer-state model.

Every value comes from a published figure or text of the group's parallel-plate chamber
(20 x 0.3 x 60 mm). The readings of each source are kept below as tables, with the figure or the
sentence they come from; the value and its uncertainty are computed from them in code.

One rule for the uncertainty of every value
-------------------------------------------
    sigma = sqrt(SE**2 + rho**2)

SE   standard error of the published value, from the dispersion and the count that the source
     gives for that value:
       - a drawn or printed SEM is used as it is;
       - an SD is divided by the square root of the count it refers to (n' independent
         experiments when the SD is between experiments, n cells when it is over cells);
       - a box-plot median: SE = 1.2533 * (IQR / 1.349) / sqrt(n);
       - a density ratio (flow over the static control): first-order propagation of the SE of
         both means; the control's SE enters only where the source shows it.
     One value has no dispersion defined by its source, the live trace of Stefopoulos 2022
     Fig. S5a. It gets the between-experiment SD that the same paper reports for the same
     quantity (RMS of the orientation bands of Figs. 1 and 4) with n' = 1. Its 18 points come
     from one experiment and are correlated, so together they carry the information of n_eff
     independent points (AR(1) effective sample size, TRACE_NEFF): SE = SD * sqrt(18 / n_eff).
rho  reading resolution: one pixel of the source image in data units for values read from a
     figure; half of the last printed digit for values printed in the text.

There are no floors, caps or ad-hoc multipliers (the factor sqrt(18 / n_eff) above is the
effective-sample-size correction, computed from the trace).

Roles
-----
train    used to fit the parameters
test     held out, predicted after the fit (Wu 2021 Fig. 5, breath figures)

Time is in hours from the start of flow; the monolayer is static before it.

Protocol durations that the sources do not report are module constants marked 'not reported in
the source; assumption', each with the range used for the sensitivity runs (ASSUMED_DURATIONS).
`build(stef_adapt_h=..., wu_drop_h=...)` returns the protocols and observations for other values.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Protocol:
    name: str
    segments: tuple            # ((duration_h, tau_start_pa, tau_end_pa), ...), linear within a segment
    surface: str
    source: str
    pp1_from: float = None     # Src inhibitor PP1 present from this time (h)
    note: str = ""

    @property
    def duration(self):
        return float(sum(d for d, _, _ in self.segments))

    def shear(self, t):
        """Wall shear stress (Pa) at times t (h); abrupt changes happen between segments."""
        t = np.atleast_1d(np.asarray(t, float))
        out = np.zeros_like(t)
        t0 = 0.0
        for d, a, b in self.segments:
            m = (t >= t0) & (t < t0 + d)
            out[m] = a + (b - a) * (t[m] - t0) / d
            t0 += d
        out[t >= t0] = self.segments[-1][2]
        return out


@dataclass(frozen=True)
class Observation:
    protocol: str
    time: float
    quantity: str              # angle (deg, mean acute angle to the flow), ar, ci, retention
    value: float
    se: float                  # standard error of the published value
    rho: float                 # reading resolution
    role: str
    source: str                # publication and figure or text passage
    basis: str                 # how value, SE and rho follow from the source

    @property
    def sigma(self):
        return float(np.hypot(self.se, self.rho))


STEF22 = "Stefopoulos et al., Adv Sci 2022;9:2102148 (doi 10.1002/advs.202102148)"
ROB14 = ("Robotti et al., Biomaterials 2014 (doi 10.1016/j.biomaterials.2014.06.046); figures of the "
         "thesis reprint, ch. 3 (doi 10.3929/ethz-b-000171210)")
WU21 = "Wu et al., Biomaterials 2021;273:120816 (doi 10.1016/j.biomaterials.2021.120816)"

# ------------------------------------------------------------------------------------------------
# Protocol durations not reported in the sources
# ------------------------------------------------------------------------------------------------
# Stefopoulos 2022 Fig. 4: 'Perturbation of fully aligned endothelia (Figure 4e,i)'; the time at the
# first shear before the switch is not given. Not reported in the source; assumption: 8 h. Range for
# the sensitivity test 8-16 h: Fig. 1c,d,f,g reach their plateau by 6-8 h, and the same paper's
# Fig. 5g,h use '8-16 h of 1.4 Pa' for adapted states.
STEF_ADAPT_H = 8.0
# Wu 2021 (Methods 2.5 and Fig. 5 caption): 1 h at 1.4 Pa, 12 h at 8 Pa, then 1.4 Pa 'for additional
# 6-8 h'. The duration of the shown (representative) experiment within 6-8 h is not reported in the
# source; assumption: 7 h. Range for the sensitivity test 6-8 h (the stated range).
WU_DROP_H = 7.0
ASSUMED_DURATIONS = {
    "stef_adapt_h": dict(value=STEF_ADAPT_H, range_h=(8.0, 16.0), status="not reported in the source; assumption",
                         applies_to=("stef22_1.4_to_8", "stef22_8_to_1.4", "stef22_8_to_1.4_pp1"),
                         grounds="Stefopoulos 2022: Fig. 1 plateau by 6-8 h; Fig. 5g,h '8-16 h of 1.4 Pa'"),
    "wu_drop_h": dict(value=WU_DROP_H, range_h=(6.0, 8.0), status="not reported in the source; assumption",
                      applies_to=("wu21_fig5_flat", "wu21_fig5_bf"),
                      grounds="Wu 2021 Methods 2.5 and Fig. 5 caption: 'for additional 6-8 h'"),
}
# Durations that the sources do report (checked): Stefopoulos Fig. 1, 8 h; gradual switch Fig. S5 (8 h
# 8 Pa, 2 h 6 Pa, 2 h 4 Pa, 36 h 1.4 Pa, Fig. S5 caption); PP1 added 1 h before the switch (Methods);
# Robotti 16 h of steady flow (thesis Sect. 3.3.4); Wu 1 h at 1.4 Pa then 12 h at 8 Pa (Methods 2.5).

# ------------------------------------------------------------------------------------------------
# Source readings
# ------------------------------------------------------------------------------------------------
# Stefopoulos et al. 2022, Figs. 1c,d,f,g and 4g,h,k,l: mean of n' independent experiments (n' in
# each panel) with a shaded band = mean +- SD (captions). The band is the SD between experiments: it
# is far narrower than the spread over cells (Fig. S12, interquartile range about 30 deg in static),
# and where it is widest (6.6 deg, Fig. 1d at 6 h; 0.54 in aspect ratio, Fig. 1c at 6 h) it exceeds
# what an SEM over 144 cells could reach (45/12 = 3.75 deg). Read from the article PDF's embedded
# figure images (Fig. 1: 1500 x 2078 px; Fig. 4: 1830 x 2550 px): half of the vertical extent of the
# band at the marker column. resolved = False: the band is hidden by the marker and the marker
# half-height is used (an upper bound of the SD at the reading limit). px = one pixel in data units.
# Marker values: Fig. 1 and Fig. 4 markers as digitised for the repository (calibrated on the 45 and
# 90 deg ticks); a second, independent reading of the same markers differs by 0.37 deg RMS (max 0.65)
# and 0.025 RMS in aspect ratio.
# rows: (time after the start of the panel's protocol or after the switch (h), value, SD, resolved)
STEF_FIG1 = {
    ("stef22_1.4", "angle"): dict(npr=3, px=0.412, fig="Fig. 1d", rows=[
        (0, 44.0, 2.883, True), (2, 33.8, 2.059, False), (4, 25.1, 3.707, True), (6, 27.6, 6.590, True),
        (8, 22.0, 2.265, True)]),
    ("stef22_1.4", "ar"): dict(npr=3, px=0.0137, fig="Fig. 1c", rows=[
        (0, 1.85, 0.069, False), (2, 2.28, 0.117, True), (4, 2.98, 0.336, True), (6, 2.85, 0.542, True),
        (8, 3.07, 0.295, True)]),
    ("stef22_8", "angle"): dict(npr=3, px=0.412, fig="Fig. 1g", rows=[
        (0, 44.5, 3.089, True), (2, 40.9, 6.384, True), (4, 71.6, 4.943, True), (6, 77.7, 3.913, True),
        (8, 80.3, 2.059, False)]),
    ("stef22_8", "ar"): dict(npr=3, px=0.0137, fig="Fig. 1f", rows=[
        (0, 1.85, 0.069, False), (2, 1.81, 0.117, True), (4, 2.66, 0.391, True), (6, 3.33, 0.515, True),
        (8, 3.47, 0.213, True)]),
}
# Fig. 4: times are hours after the switch (the switch is at STEF_ADAPT_H in the model's clock).
STEF_FIG4 = {
    ("stef22_1.4_to_8", "angle"): dict(npr=3, px=0.420, fig="Fig. 4h", rows=[
        (0, 26.3, 3.785, True), (2, 35.6, 8.620, True), (4, 46.1, 9.041, True), (6, 46.6, 5.677, True)]),
    ("stef22_1.4_to_8", "ar"): dict(npr=3, px=0.0142, fig="Fig. 4g", rows=[
        (0, 2.87, 0.227, True), (2, 2.27, 0.241, True), (4, 2.11, 0.213, True), (6, 2.21, 0.341, True)]),
    ("stef22_8_to_1.4", "angle"): dict(npr=4, px=0.424, fig="Fig. 4l", rows=[
        (0, 80.4, 2.759, False), (2, 59.8, 2.547, False), (4, 60.9, 8.491, True), (6, 53.5, 5.943, True)]),
    ("stef22_8_to_1.4", "ar"): dict(npr=4, px=0.0142, fig="Fig. 4k", rows=[
        (0, 3.33, 0.092, True), (2, 2.35, 0.255, True), (4, 2.24, 0.213, True), (6, 2.02, 0.106, True)]),
    # PP1, blue band; at +6 h the lower edge touches the 'PP1' label, so the upper half is used
    ("stef22_8_to_1.4_pp1", "angle"): dict(npr=4, px=0.424, fig="Fig. 4l (PP1)", rows=[
        (0, 80.4, 2.759, False), (2, 83.1, 5.094, True), (4, 84.2, 4.458, True), (6, 80.5, 6.580, True)]),
}
# Stefopoulos 2022 Fig. S5a (SI p. 7): one live trace of orientation, the gradual switch (8 h 8 Pa,
# 2 h 6 Pa, 2 h 4 Pa, 36 h 1.4 Pa). Dark green line read column by column (SI page rendered at
# 400 dpi); one pixel = 0.203 deg. The caption defines neither the shaded band (half-width 0.8-2.2 deg)
# nor n or n'. This experiment starts at 50 deg.
TRACE_T = [0.5, 2, 4, 6, 8, 10, 12, 15, 18, 21, 24, 27, 30, 33, 36, 40, 44, 47.5]
TRACE_Y = [50.3, 58.3, 67.7, 72.6, 75.3, 75.7, 78.1, 80.7, 82.4, 82.0, 81.1, 79.6, 75.6, 67.5, 58.7, 49.7,
           43.9, 42.3]
TRACE_PX = 0.203
# n_eff of the trace: AR(1) effective number of independent points, n (1 - r1) / (1 + r1), from the
# lag-1 autocorrelation r1 of the trace residuals of a reference fit (Bretherton et al. 1999, J Climate
# 12:1990). wf3 obs audit: the repository's 35-parameter model gives r1 = 0.70 -> 3.18; model L gives
# r1 = 0.45 -> 6.84. The smaller is used (one experiment may not count for more than either fit's
# residuals support); the sensitivity to 6.84 is part of calibration.sensitivity, and trace_neff()
# recomputes it for any fit. At the stored optima of these two models in Supplementary Table S3 (rows f and e1,
# refitted without priors) r1 is 0.63 and 0.40 and n_eff 4.04 and 7.62 (python -m candidates.check --trace-neff,
# results/conditioning/candidates_trace_neff.json). 3.18 stays the smaller value.
TRACE_NEFF = 3.18
TRACE_NEFF_ALT = 6.84
# Stefopoulos 2022 Fig. S5c (SI p. 7, embedded image 1386 x 561 px): aspect-ratio box plot of the
# gradual switch at 48 h, box = 25-75 %, line = median (Methods), n = 60 cells; lines read at Q1 1.38,
# median 1.83, Q3 2.26; one pixel = 0.0195. (The repository's earlier 1.9 was 3.5 px above the median.)
S5C = dict(median=1.83, q1=1.38, q3=2.26, n=60, px=0.0195)

# Robotti et al. 2014 (thesis reprint, ch. 3), Figs. 6-8 and 10, 16 h of steady flow (Sect. 3.3.4):
# bars = mean, error bars = SEM (captions; Sect. 3.3.9 'average values +- the standard error of the
# mean'); the number of independent experiments is not given. One pixel: Fig. 6 C.I. 0.0029; Fig. 7
# 1.67 cells/mm2; Fig. 8 0.219 deg; Fig. 10a C.I. 0.0033, 10b 2.72 cells/mm2, 10d 0.244 deg.
# surface: shears, C.I. and SEM (Fig. 6), density and SEM (Fig. 7, cells/mm2), angle and SEM (Fig. 8)
ROB_FLOW = {
    "coc_flat": dict(tau=[1.4, 4, 5, 6, 8], ci=[0.98, 1.00, 0.84, 0.43, 0.26], ci_se=[0.06, 0.04, 0.03, 0.05, 0.05],
                     dens=[700, 825, 765, 590, 410], dens_se=[48, 30, 40, 36, 22],
                     ang=[38, 36.5, 21.5, 43.5, 39.5], ang_se=[3.5, 2.5, 4.5, 2.5, 4.0]),
    "coc_par": dict(tau=[1.4, 4, 6, 8, 10], ci=[0.97, 0.955, 1.00, 0.76, 0.07], ci_se=[0.07, 0.06, 0.11, 0.04, 0.04],
                    dens=[712, 706, 590, 645, 505], dens_se=[42, 8, 28, 22, 32],
                    ang=[12, 51, 56, 47, 16.5], ang_se=[2.5, 7, 9, 4, 3]),
}
# static controls of the density panels (mean, SEM, one pixel, figure); read in the wf3 observation
# audit (the SEMs were not in the repository). Fig. 10b CTRL was read there at 728 +- 34; the
# repository's 735 is kept as the value (two readings 2.6 px apart).
ROB_CTRL = {"coc_flat": (725.0, 41.0, 1.67, "Fig. 7a CTRL"),
            "coc_par": (732.0, 35.0, 1.67, "Fig. 7b CTRL"),
            "coc_perp": (735.0, 34.0, 2.72, "Fig. 10b CTRL")}
ROB_PX = dict(ci=0.0029, angle=0.219, ci10=0.0033, angle10=0.244)
# gratings perpendicular to the flow, 10 Pa (Fig. 10a,b,d; SEMs read in the wf3 observation audit)
ROB_PERP = dict(ci=(1.00, 0.052), density=(490.0, 25.8), angle=(67.5, 2.8))
# static references, Fig. 8a,b CTRL bars (SEM read in the wf3 observation audit): initial states
ROB_STATIC = {"rob14_static_flat": ("coc_flat", 43.5, 0.98, "Fig. 8a CTRL"),
              "rob14_static_par": ("coc_par", 21.5, 2.5, "Fig. 8b CTRL")}

# Wu et al. 2021, Fig. 5 and Sect. 3.4 (text checked against the article): 'Results of a representative
# experiment are shown. Experiment repetitions N = 3'. Density: bars, mean +- s.e.m., n = 10 fields
# (Fig. 5a caption; Sect. 2.18 'bar plots ... +- standard error of the mean'). C.I.: bars, mean +-
# s.e.m. (Sect. 2.18), n = 60 cells (Fig. 5b caption). A.R. and orientation: box plots, mean +- SD
# (Sect. 2.18), n = 108 cells (Fig. 5d,e captions). Text (Sect. 3.4): flat 435 +- 25 cells/mm2,
# C.I. 0.59 +- 0.05; breath figures 671 +- 27 cells/mm2, C.I. 1.0 +- 0.1; A.R. 1.93 +- 0.71 and
# 1.84 +- 0.63; orientation 45 +- 25 and 47 +- 26 deg (flat and breath figures). The static bars of
# Fig. 5a are not in the text: digitised at 687-689 (flat) and 797-798 (breath figures); their SEM is
# not available here, so the retention SE has the numerator term only (a lower bound).
WU_N_CELLS = 108
WU = {
    ("wu21_fig5_flat", "retention"): dict(num=(435.0, 25.0), ctrl=688.0, ctrl_read=1.0),
    ("wu21_fig5_bf", "retention"): dict(num=(671.0, 27.0), ctrl=797.0, ctrl_read=1.0),
    ("wu21_fig5_flat", "ci"): dict(value=0.59, sem=0.05, digit=0.01),
    ("wu21_fig5_bf", "ci"): dict(value=1.0, sem=0.1, digit=0.1),
    ("wu21_fig5_flat", "angle"): dict(value=45.0, sd=25.0, digit=1.0),
    ("wu21_fig5_bf", "angle"): dict(value=47.0, sd=26.0, digit=1.0),
    ("wu21_fig5_flat", "ar"): dict(value=1.93, sd=0.71, digit=0.01),
    ("wu21_fig5_bf", "ar"): dict(value=1.84, sd=0.63, digit=0.01),
}
# Order factor of breath figures (model.SURFACES['silicone_bf']): Wu 2021 Fig. 4e and Sect. 3.3,
# after 12 h at 1.4 Pa and flow reversal, orientation 21 +- 18 deg on flat and 31 +- 23 deg on breath
# figures: f_o = (45 - 31) / (45 - 21) = 0.583.
WU_FIG4E = dict(flat=21.0, bf=31.0)


# ------------------------------------------------------------------------------------------------
def pooled_between_sd(quantity="angle"):
    """RMS of the between-experiment SDs of one quantity read in Stefopoulos Figs. 1 and 4 (bands
    hidden by the marker enter at the marker half-height, as for the points themselves)."""
    v = [r[2] for tab in (STEF_FIG1, STEF_FIG4) for (p, q), b in tab.items() if q == quantity for r in b["rows"]]
    return float(np.sqrt(np.mean(np.square(v)))), len(v)


def trace_neff(residuals):
    """AR(1) effective number of independent points of a residual series: n (1 - r1) / (1 + r1)."""
    r = np.asarray(residuals, float)
    r = r - r.mean()
    r1 = float(np.sum(r[1:] * r[:-1]) / np.sum(r * r))
    return len(r) * (1 - r1) / (1 + r1), r1


def build(stef_adapt_h=STEF_ADAPT_H, wu_drop_h=WU_DROP_H, trace_neff_value=TRACE_NEFF):
    """Protocols (dict name -> Protocol) and observations (list) for given values of the unreported
    durations and of the trace's n_eff."""
    P, OBS = {}, []

    def prot(name, segments, surface, source, **kw):
        P[name] = Protocol(name, tuple(segments), surface, source, **kw)

    def obs(protocol, t, q, value, se, rho, role, source, basis):
        OBS.append(Observation(protocol, float(t), q, float(value), float(se), float(rho), role, source, basis))

    # Stefopoulos 2022: silicone coated with gelatin, 3-day monolayers
    prot("stef22_1.4", [(8, 1.4, 1.4)], "silicone_flat", STEF22 + ", Fig. 1c,d")
    prot("stef22_8", [(8, 8, 8)], "silicone_flat", STEF22 + ", Fig. 1f,g")
    a = float(stef_adapt_h)
    prot("stef22_1.4_to_8", [(a, 1.4, 1.4), (6, 8, 8)], "silicone_flat", STEF22 + ", Fig. 4g,h",
         note=f"{a:g} h at 1.4 Pa (not reported in the source; assumption), then an abrupt rise to 8 Pa")
    prot("stef22_8_to_1.4", [(a, 8, 8), (6, 1.4, 1.4)], "silicone_flat", STEF22 + ", Fig. 4k,l",
         note=f"{a:g} h at 8 Pa (not reported in the source; assumption), then an abrupt drop to 1.4 Pa")
    prot("stef22_8_to_1.4_pp1", [(a, 8, 8), (6, 1.4, 1.4)], "silicone_flat", STEF22 + ", Fig. 4k,l (PP1)",
         pp1_from=a - 1.0, note="Src inhibitor PP1 'added to the culture medium 1 h prior to WSS switch' (Methods)")
    for tab, t0 in ((STEF_FIG1, 0.0), (STEF_FIG4, a)):
        for (p, q), b in tab.items():
            for t, v, sd, res in b["rows"]:
                se = sd / np.sqrt(b["npr"])
                obs(p, t0 + t, q, v, se, b["px"], "train", STEF22 + ", " + b["fig"],
                    f"band SD {sd:g} between n'={b['npr']} experiments"
                    + ("" if res else " (band hidden by the marker; marker half-height used)")
                    + f", SE = SD/sqrt({b['npr']}); rho = 1 px = {b['px']:g}")
    prot("stef22_gradual", [(8, 8, 8), (2, 6, 6), (2, 4, 4), (36, 1.4, 1.4)], "silicone_flat",
         STEF22 + ", Fig. S5", note="live imaging; durations from the Fig. S5 caption")
    sdp, nb = pooled_between_sd("angle")
    se_tr = sdp * np.sqrt(len(TRACE_T) / trace_neff_value)
    for t, v in zip(TRACE_T, TRACE_Y):
        obs("stef22_gradual", t, "angle", v, se_tr, TRACE_PX, "train", STEF22 + ", Fig. S5a",
            f"one experiment, dispersion not defined by the source: pooled between-experiment SD of "
            f"orientation in Figs. 1 and 4 ({sdp:.2f} deg, RMS of {nb} bands), n'=1, times sqrt({len(TRACE_T)}/n_eff) "
            f"with n_eff = {trace_neff_value:g}; rho = 1 px")
    sdhat = (S5C["q3"] - S5C["q1"]) / 1.349
    obs("stef22_gradual", 48, "ar", S5C["median"], 1.2533 * sdhat / np.sqrt(S5C["n"]), S5C["px"], "train",
        STEF22 + ", Fig. S5c", f"box median of n={S5C['n']} cells: SE = 1.2533 IQR/1.349/sqrt(n), IQR "
        f"{S5C['q3'] - S5C['q1']:.2f}; rho = 1 px")

    # Robotti 2014: cyclic olefin copolymer (COC), 3-day monolayers, 16 h of steady flow
    for surf, r in ROB_FLOW.items():
        c, sc, cpx, cfig = ROB_CTRL[surf]
        for i, tau in enumerate(r["tau"]):
            name = f"rob14_{surf}_{tau:g}"
            prot(name, [(16, tau, tau)], surf, ROB14 + ", Figs. 6-8")
            obs(name, 16, "ci", r["ci"][i], r["ci_se"][i], ROB_PX["ci"], "train", ROB14 + ", Fig. 6",
                f"bar, drawn SEM {r['ci_se'][i]:g} (fields of view); rho = 1 px")
            d, sd_ = r["dens"][i], r["dens_se"][i]
            ratio = d / c
            obs(name, 16, "retention", ratio, ratio * np.hypot(sd_ / d, sc / c), ratio * np.hypot(cpx / d, cpx / c),
                "train", ROB14 + ", Fig. 7 and " + cfig,
                f"density {d:g} +- {sd_:g} over {cfig} {c:g} +- {sc:g} (SEMs), propagated; rho = 1 px on both bars")
            obs(name, 16, "angle", r["ang"][i], r["ang_se"][i], ROB_PX["angle"], "train", ROB14 + ", Fig. 8",
                f"bar, drawn SEM {r['ang_se'][i]:g} (cells); rho = 1 px")
    prot("rob14_coc_perp_10", [(16, 10, 10)], "coc_perp", ROB14 + ", Fig. 10", note="gratings perpendicular to the flow")
    obs("rob14_coc_perp_10", 16, "ci", ROB_PERP["ci"][0], ROB_PERP["ci"][1], ROB_PX["ci10"], "train",
        ROB14 + ", Fig. 10a", "bar, drawn SEM; rho = 1 px")
    c, sc, cpx, cfig = ROB_CTRL["coc_perp"]
    d, sd_ = ROB_PERP["density"]
    ratio = d / c
    obs("rob14_coc_perp_10", 16, "retention", ratio, ratio * np.hypot(sd_ / d, sc / c), ratio * np.hypot(cpx / d, cpx / c),
        "train", ROB14 + ", Fig. 10b", f"density {d:g} +- {sd_:g} over {cfig} {c:g} +- {sc:g} (SEMs), propagated; rho = 1 px")
    obs("rob14_coc_perp_10", 16, "angle", ROB_PERP["angle"][0], ROB_PERP["angle"][1], ROB_PX["angle10"], "train",
        ROB14 + ", Fig. 10d", "bar, drawn SEM; rho = 1 px")
    for name, (surf, v, se, fig) in ROB_STATIC.items():
        prot(name, [(0.01, 0, 0)], surf, ROB14 + ", " + fig, note="static reference: the initial state")
        obs(name, 0.01, "angle", v, se, ROB_PX["angle"], "train", ROB14 + ", " + fig, "bar, drawn SEM; rho = 1 px")

    # Wu 2021: RTV silicone, flat and breath-figure (isotropic pits) regions
    w = float(wu_drop_h)
    wu5 = [(1, 1.4, 1.4), (12, 8, 8), (w, 1.4, 1.4)]
    t_obs = 13.0 + w
    for name, surf, role in (("wu21_fig5_flat", "silicone_flat", "train"), ("wu21_fig5_bf", "silicone_bf", "test")):
        prot(name, wu5, surf, WU21 + ", Fig. 5",
             note=f"1 h at 1.4 Pa, 12 h at 8 Pa, then 1.4 Pa for 6-8 h ({w:g} h used: not reported in the source; assumption)")
        r = WU[(name, "retention")]
        (d, sd_), c = r["num"], r["ctrl"]
        ratio = d / c
        obs(name, t_obs, "retention", ratio, ratio * sd_ / d, ratio * r["ctrl_read"] / c, role, WU21 + ", Fig. 5a and Sect. 3.4",
            f"{d:g} +- {sd_:g} (SEM, 10 fields, text) over the static bar {c:g} (digitised; its SEM not available): "
            f"numerator SE only; rho = control reading +-{r['ctrl_read']:g}")
        r = WU[(name, "ci")]
        obs(name, t_obs, "ci", r["value"], r["sem"], r["digit"] / 2, role, WU21 + ", Fig. 5b and Sect. 3.4",
            "text, mean +- SEM (bar plot, Sect. 2.18; n = 60 cells, Fig. 5b caption); rho = half the last digit")
        for q in ("angle", "ar"):
            r = WU[(name, q)]
            obs(name, t_obs, q, r["value"], r["sd"] / np.sqrt(WU_N_CELLS), r["digit"] / 2, role,
                WU21 + (", Fig. 5e" if q == "angle" else ", Fig. 5d") + " and Sect. 3.4",
                f"text, SD {r['sd']:g} over {WU_N_CELLS} cells (box plot, mean +- SD), SE = SD/sqrt(n); "
                f"rho = half the last digit")
    return P, OBS


P, OBS = build()


def observations(role=None, obs=None):
    obs = OBS if obs is None else obs
    return [o for o in obs if role is None or o.role == role]


def protocols_for(obs, protocols=None):
    protocols = P if protocols is None else protocols
    names = sorted({o.protocol for o in obs})
    return [protocols[n] for n in names]


def covariance(obs):
    """Covariance of the observations: diag(sigma^2) plus, for Robotti retention values that share a
    static control (same surface, same figure: Fig. 7a flat, Fig. 7b parallel gratings), the shared term
    r_i r_j (s_c / c)^2 off the diagonal. The diagonal sigma already contains the control term. The
    trace's correlation is handled by n_eff in the diagonal, not here."""
    n = len(obs)
    C = np.diag([o.sigma ** 2 for o in obs])
    grp = []
    for o in obs:
        g = None
        if o.quantity == "retention" and o.protocol.startswith("rob14_coc_") and "perp" not in o.protocol:
            g = "coc_flat" if "coc_flat" in o.protocol else "coc_par"
        grp.append(g)
    for i in range(n):
        for j in range(n):
            if i != j and grp[i] is not None and grp[i] == grp[j]:
                c, sc = ROB_CTRL[grp[i]][:2]
                C[i, j] = obs[i].value * obs[j].value * (sc / c) ** 2
    return C
