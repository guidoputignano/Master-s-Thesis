"""Shrinking-horizon model predictive control of conditioning, with imaging feedback.

The controller solves the same problem as `design.py` (same admissible shear, same path family, same
outcome q, same objective and the same one-standard-error rule), but it re-solves it every
Delta_dec hours over the part of the conditioning window that is still free, under a belief that the
measurements have updated. Nothing in it is weighted, penalised or thresholded by hand.

Inputs (operational, stated here)
---------------------------------
Delta_dec  1 h between decisions. Lower bound: the chamber's live imaging runs at "a time resolution of
           20 or 30 min" (Stefopoulos et al. 2022, Adv Sci 9:2102148, Experimental Section, time-lapse
           microscopy), so a decision every hour rests on 2-3 imaged frames and never asks for images
           faster than the microscope takes them. It is also a multiple of the record grid (5 min) and of
           the switch grid of the path family (0.5 h), so no decision falls between two switch times.
           Delta_dec = 0.5 h (the fastest the imaging allows) is run as a check (closed_loop.json
           'decision_interval_check').
k          fields imaged per time point. It only enters through the measurement sigmas; k = 1 and k = 5
           are both reported.
offset b   pipeline-to-calibration offset of the mean angle, assumed 0 (OFFSET_DEG). The model is
           calibrated on published, hand-traced angles, while the controller would read angles from the
           image pipeline, and the two differ systematically: on the same monolayers (Wu 2021 Fig. 4,
           flat substrate, 1.4 Pa) the pipeline gives 39 deg per cell and 38.4 deg per field where the
           publication gives 21 deg. b = 0 is therefore an assumption, not a measurement; it is flagged
           as a limitation (MEASUREMENT['offset']) and would have to be calibrated (for instance on the
           t = 0 images, or by recalibrating the model on pipeline angles) before the loop is run.

Measurement at each decision (two quantities the chamber can read live)
-----------------------------------------------------------------------
    angle:   theta_obs ~ N(theta_i(t_j) + b, sigma_theta^2),      sigma_theta = s_field / sqrt(k)
    density: R_obs     ~ N(R_i(t_j), sigma_R,i(t_j)^2),           sigma_R,i = CV_field R_i(t_j) / sqrt(k)
s_field and CV_field are the field-to-field dispersions of the pipeline on flat silicone under flow,
measured in the pipeline validation (paper_mthesis/IMAGING_VALIDATION.md section 13 and the files it
cites); see FIELD_STATS for the exact source lines. Because sigma_R depends on the parameter set, the
log-likelihood of the density keeps its -ln(sigma_R,i) term.

Belief
------
Equal weights over the controller's draws before the first measurement, multiplied by the likelihood
above at every decision (Bayes; the weights are the exact posterior over the discrete set of draws).
M_eff is Kish's effective sample size 1 / sum w_i^2, as in design.one_se.

Plan
----
At decision time t_j the applied shear on [0, t_j) is fixed. The candidates are the family
`design.family(tau*, T_c - t_j)` applied from t_j on (design.shear_paths with t0 = t_j and the applied
shear as prefix), the target following on [T_c, T_c + T_u] as in the open-loop problem. The
belief-weighted one-standard-error rule picks one candidate; it replaces the current plan only if the
paired gain over the current plan exceeds its standard error:
    d_i = q_i(candidate) - q_i(current plan), gain = sum_i w_i d_i,
    SE = sqrt(sum_i w_i (d_i - gain)^2 / M_eff), adopt if gain > SE.
That is the same rule the open-loop problem uses to choose between kinds, applied to "change the plan"
against "keep it". The loop never revises shear it has already applied, and it never probes: inputs are
chosen to maximise the belief-weighted q, not to learn.

Evaluation
----------
The 400 posterior draws are split into two halves of 200: the controller's belief uses one half, the
simulated monolayers ("plants") are drawn from the other, so the controller never holds the plant.
Per plant: q of the open-loop design, q of the closed loop, and q of the oracle (the best path of the
family for that plant, which knows it exactly and bounds what any feedback can win). A fourth arm
re-plans on the same shrinking horizon with the belief frozen at the prior (no images). It separates
what re-solving alone is worth - the open-loop choice is the simplest kind within one SE of the best,
and a shorter remaining window can prefer another kind even with nothing learnt - from what the images
are worth (closed loop minus re-planning). Because its belief never moves, that arm is one path, the
same for every plant.

`python -m conditioning.closed_loop` writes results/conditioning/closed_loop.json.
"""
import json
import os
import time
from pathlib import Path as _FsPath

import numpy as np

from . import design as D
from . import model as M

DELTA_DEC = 1.0              # h between decisions (input; see the module docstring)
IMAGING_INTERVAL_H = (1 / 3, 0.5)
IMAGING_SOURCE = ("Stefopoulos, Lendenmann, Schutzius, Giampietro, Roy, Chala, Giavazzi, Cerbino, Poulikakos and "
                  "Ferrari, Adv Sci 2022;9:2102148, Experimental Section (time-lapse microscopy): 'Time-lapse "
                  "experiments were set to routinely collect images, in different spatial positions of the sample, "
                  "in the DAPI (nuclei) and TRITC (Golgi apparatus or fluorescent QDs) channel with a time "
                  "resolution of 20 or 30 min.'")
OFFSET_DEG = 0.0             # assumed pipeline-to-calibration offset of the mean angle
N_PLANTS = 32                # Monte Carlo setting: every arm is reported with its SE over the plants, and
                             # closed_loop.json 'plant_sample_check' repeats the 5.5-Pa case with a second sample
N_CTRL_DRAWS = 200           # half of the 400 posterior draws (even rows); the plants come from the other half

# Field-to-field dispersion of the image pipeline on flat silicone under flow, from the pipeline validation.
# Source file: paper_mthesis/xi_reanalysis/results/xi_summary.csv (written by xi_reanalysis/xi_summary.py from
# the per-field table xi_fields_labelled.csv), rows '<exp>,flow,flat,20x'; quoted in
# paper_mthesis/IMAGING_VALIDATION.md section 13 ('Untreated reference monolayers (Xi Wu, Wu et al. 2021)') and
# in paper_mthesis/xi_reanalysis/README.md section 5. Both experiments are untreated HUVEC monolayers of the
# group's chamber on flat substrate under flow, imaged at 20x and processed by the thesis pipeline (v2.1).
#   column 'orient_field'   = mean +/- SD over fields of the per-field mean misalignment angle
#   column 'density_nuclei' = mean +/- SEM over fields of the per-field nuclear density (cells/mm2)
FIELD_STATS = {
    "flow3 (1.4 Pa, folder label 18 h)": dict(
        n_fields=5, angle_mean_deg=38.4, angle_sd_deg=7.8, density_mean=640.0, density_sem=65.0,
        line="flow3,flow,flat,20x,5,1107,560 +/- 49,640 +/- 65,455 +/- 57,39 +/- 25,21 +/- 18,1.99 +/- 0.71,"
             "2.14 +/- 0.64,38.4 +/- 7.8,..."),
    "flow5 (8 Pa then 1.4 Pa)": dict(
        n_fields=8, angle_mean_deg=48.1, angle_sd_deg=4.8, density_mean=396.0, density_sem=26.0,
        line="flow5,flow,flat,20x,8,1093,335 +/- 19,396 +/- 26,435 +/- 25,49 +/- 26,45 +/- 25,1.82 +/- 0.60,"
             "1.93 +/- 0.71,48.1 +/- 4.8,..."),
}
PIPELINE_OFFSET_NOTE = (
    "The pipeline and the published hand-traced angles differ systematically on the same monolayers: on flat "
    "substrate under 1.4 Pa (Wu 2021 Fig. 4) the pipeline gives 39 deg per cell and 38.4 deg per field where the "
    "publication gives 21 deg (xi_summary.csv row 'flow3,flow,flat,20x', columns orient_cell_sd '39 +/- 25', "
    "orient_field '38.4 +/- 7.8' and wu_orient_sd '21 +/- 18'; IMAGING_VALIDATION.md section 13: 'That is weaker "
    "than the hand-traced 21 and 31 deg of Wu's Fig. 4'). The model is calibrated on the published angles, so a "
    "controller reading pipeline angles needs an offset b. Here b = 0 is assumed; with the difference above the "
    "angle term of the likelihood would be wrong by 38.4 - 21 = 17.4 deg, which is 2.9 sigma_theta at k = 1 and "
    "6.4 sigma_theta at k = 5.")
DENSITY_NOTE = ("R is the density relative to the same chamber at t = 0. sigma_R uses the field-to-field CV of one "
                "time point only: the t = 0 density is treated as known. If it is measured with the same k fields, "
                "the sigma of the ratio is larger by sqrt(2).")


def pooled_sd(values, counts):
    """Within-group pooled SD: sqrt(sum (n_g - 1) s_g^2 / sum (n_g - 1))."""
    v, n = np.asarray(values, float), np.asarray(counts, float)
    return float(np.sqrt(np.sum((n - 1) * v ** 2) / np.sum(n - 1)))


def field_dispersion(stats=None):
    """s_field (deg) and CV_field of the pipeline on flat silicone under flow, per experiment and pooled.
    CV of an experiment = SD / mean = SEM sqrt(n) / mean, from the printed table values."""
    st = stats or FIELD_STATS
    per = {}
    for name, d in st.items():
        per[name] = dict(n_fields=d["n_fields"], s_field_deg=d["angle_sd_deg"],
                         cv_field=float(d["density_sem"] * np.sqrt(d["n_fields"]) / d["density_mean"]),
                         source_line=d["line"])
    n = [d["n_fields"] for d in st.values()]
    return dict(per_experiment=per,
                s_field_deg=pooled_sd([d["s_field_deg"] for d in per.values()], n),
                cv_field=pooled_sd([d["cv_field"] for d in per.values()], n),
                rule="pooled within-experiment SD over the two experiments (df-weighted)",
                source="paper_mthesis/xi_reanalysis/results/xi_summary.csv, rows '<exp>,flow,flat,20x' "
                       "(columns orient_field and density_nuclei); pipeline validation of "
                       "paper_mthesis/IMAGING_VALIDATION.md section 13")


def sigmas(k, s_field=None, cv_field=None):
    """(sigma_theta (deg), cv_field / sqrt(k)) for k fields imaged per time point."""
    f = field_dispersion()
    s = f["s_field_deg"] if s_field is None else float(s_field)
    c = f["cv_field"] if cv_field is None else float(cv_field)
    return s / np.sqrt(k), c / np.sqrt(k)


# ------------------------------------------------------------------------------------------------
# Belief
# ------------------------------------------------------------------------------------------------
def log_likelihood(angle_pred, R_pred, angle_obs, R_obs, sigma_theta, cv_k, offset=OFFSET_DEG):
    """Log-likelihood of one measurement for every parameter set (arrays over sets).
    Angle: N(theta_obs; theta_i + b, sigma_theta^2) (constant in i, dropped up to the normalisation).
    Density: N(R_obs; R_i, (cv_k R_i)^2), whose scale depends on i, so its -ln sigma term is kept."""
    sig_R = np.maximum(cv_k * np.asarray(R_pred, float), 1e-12)
    ll = -0.5 * ((angle_obs - (np.asarray(angle_pred, float) + offset)) / sigma_theta) ** 2
    ll += -0.5 * ((R_obs - np.asarray(R_pred, float)) / sig_R) ** 2 - np.log(sig_R)
    return ll


def adopt_rule(d, w, m_eff=None):
    """Whether to replace the current plan with a candidate, from the paired per-draw gains d_i.
    gain = sum_i w_i d_i, SE = sqrt(sum_i w_i (d_i - gain)^2 / M_eff), adopt if gain > SE; M_eff is Kish's
    effective sample size. Same arithmetic as the one-standard-error rule of design.one_se, so a gain that
    every draw agrees on (zero paired spread) is adopted however small it is."""
    d = np.asarray(d, float)
    w = np.asarray(w, float)
    meff = 1.0 / np.sum(w ** 2) if m_eff is None else float(m_eff)
    gain = float(w @ d)
    se = float(np.sqrt(max(w @ (d - gain) ** 2, 0.0) / meff))
    return gain, se, bool(gain > se)


def weights_from_logw(logw):
    w = np.exp(np.asarray(logw, float) - np.max(logw))
    return w / w.sum()


def belief_summary(w, thetas, names=("tau_x", "J_star", "t_J")):
    """Weighted mean and SD of the named parameters, and Kish's effective sample size."""
    out = dict(ess=float(1.0 / np.sum(w ** 2)))
    for n in names:
        v = thetas[:, M.IDX[n]]
        m = float(w @ v)
        out[n] = dict(mean=m, sd=float(np.sqrt(max(w @ (v - m) ** 2, 0.0))))
    return out


# ------------------------------------------------------------------------------------------------
# One closed-loop run against one plant
# ------------------------------------------------------------------------------------------------
def decision_times(T_c, delta=DELTA_DEC):
    """0, delta, ..., the last multiple of delta strictly inside [0, T_c)."""
    n = int(np.floor((T_c - 1e-9) / delta))
    return np.round(delta * np.arange(n + 1), 10)


def plan_changes(shear, T_c):
    """Compact description of an applied path: [[t (h), shear (Pa)], ...] at every change on [0, T_c]."""
    out = [[0.0, float(shear[0])]]
    for i in range(1, int(round(T_c / M.DT)) + 1):
        if abs(shear[i] - shear[i - 1]) > 1e-12:
            out.append([round(i * M.DT, 6), float(shear[i])])
    return out


def state_at(shear, thetas, surface, k0, fields=("angle", "R")):
    """Model state at record k0 (time k0 DT) of one shear path, for every parameter set: dict of (n_sets,)."""
    o = M.batch(np.asarray(shear, float)[None, :k0], np.atleast_2d(thetas), surface, None, np.array([k0]),
                fields, M.M_SUB, np.float64, 1)
    return {f: o[f][0, :, 0] for f in fields}


def run_plant(plant, ctrl, tau, T_c, T_u, surface, open_loop_shear, k_fields, seed, delta=DELTA_DEC,
              s_field=None, cv_field=None, threads=1, offset=OFFSET_DEG, measure=True):
    """One closed-loop run: shrinking-horizon MPC against `plant`, with the controller's belief on `ctrl`.
    Returns the applied shear, the per-decision history and q of the applied path for the plant.
    measure=False freezes the belief at the prior (no images): the re-planning arm, which is the same for
    every plant and separates the value of re-solving from the value of feedback."""
    sigma_theta, cv_k = sigmas(k_fields, s_field, cv_field)
    rng = np.random.default_rng(seed)
    kinds_cache = {}
    plan = np.asarray(open_loop_shear, float).copy()
    logw = np.zeros(len(ctrl))
    hist = []
    for t0 in decision_times(T_c, delta):
        k0 = int(round(t0 / M.DT))
        obs = None
        if k0 > 0 and measure:
            pl = state_at(plan, plant[None], surface, k0)
            a_true, r_true = float(pl["angle"][0]), float(pl["R"][0])
            a_obs = a_true + offset + rng.normal() * sigma_theta
            r_obs = r_true + rng.normal() * cv_k * r_true
            pr = state_at(plan, ctrl, surface, k0)
            logw = logw + log_likelihood(pr["angle"], pr["R"], a_obs, r_obs, sigma_theta, cv_k, offset)
            obs = dict(angle_true=a_true, angle_obs=a_obs, R_true=r_true, R_obs=r_obs)
        w = weights_from_logw(logw)
        row = dict(t=float(t0), shear_now=float(plan[k0]), **belief_summary(w, ctrl))
        if obs:
            row["obs"] = obs
        fam = D.family(tau, T_c - t0, surface)
        if (surface, tau, T_c - t0) not in kinds_cache:
            kinds_cache[(surface, tau, T_c - t0)] = np.array([p.kind for p in fam])
        kinds = kinds_cache[(surface, tau, T_c - t0)]
        cand = D.shear_paths(fam, tau, T_c, T_u, t0=t0, prefix=plan)
        q = D.outcomes(np.vstack([cand, plan[None]]), ctrl, tau, T_c, surface, threads=threads)["q"]
        sel = D.one_se(q[:len(fam)], kinds, weights=w)
        i = sel["chosen"]
        gain, se, adopt = adopt_rule(q[i] - q[-1], w, sel["M_eff"])
        row.update(n_candidates=len(fam), candidate=fam[i].label(tau, T_c - t0), candidate_kind=sel["chosen_kind"],
                   J_candidate=float(w @ q[i]), J_current=float(w @ q[-1]), gain=gain, SE=se, adopted=adopt)
        if adopt:
            plan = np.ascontiguousarray(np.vstack([cand, plan[None]])[i].copy())
        row["shear_applied_next"] = float(plan[k0])
        hist.append(row)
    qc = float(D.outcomes(plan[None], plant[None], tau, T_c, surface, threads=threads)["q"][0, 0])
    return dict(shear=plan, history=hist, q=qc, changes=plan_changes(plan, T_c),
                n_adopted=int(sum(h["adopted"] for h in hist)))


def shear_from_changes(changes, tau, T_c, T_u):
    """Rebuild the shear per 5-min step from the compact [[t, shear], ...] description of a path.
    Each change time is snapped to the nearest record (tolerance half a step), because the times stored in
    the result file are rounded to six significant digits."""
    t = np.arange(D.n_steps(T_c, T_u)) * M.DT
    sh = np.zeros(len(t))
    for tc, v in changes:
        sh[t >= tc - M.DT / 2] = v
    sh[t >= T_c - M.DT / 2] = tau
    return sh


def resolution(case, th=None, surface=None, threads=2, ns=(3, 4)):
    """Can an experiment see the difference between the closed-loop and the open-loop arm? For every plant,
    the measurable quantities (mean angle, aspect ratio, CI, retention) of the plant under its own
    closed-loop path and under the open-loop path, at T_c and at the end of the use window; the median
    difference over plants against design.resolvable(SD, n) with the SDs of design.measurement_sd()."""
    th = D.load_draws() if th is None else th
    _, pool = split_draws(th)
    surface = surface or case["surface"]
    tau, T_c, T_u = case["target"], case["T_c"], case["T_u"]
    ol = shear_from_changes(case["open_loop"]["changes"], tau, T_c, T_u)
    k_tc, k_end = int(round(T_c / M.DT)), D.n_steps(T_c, T_u)
    qs = ("angle", "ar", "ci", "retention")
    diff = {f"{q}@{lab}": [] for q in qs for lab in ("T_c", "T_c+T_u")}
    for row in case["plants"]:
        p = pool[row["draw"]][None]
        sh = np.vstack([ol, shear_from_changes(row["closed_path"], tau, T_c, T_u)])
        o = M.batch(sh, p, surface, None, np.array([k_tc, k_end]), ("angle", "ar", "ci", "R"), M.M_SUB,
                    np.float64, threads)
        o["retention"] = o["R"]
        for q in qs:
            for j, lab in enumerate(("T_c", "T_c+T_u")):
                diff[f"{q}@{lab}"].append(float(o[q][1, 0, j] - o[q][0, 0, j]))
    sds = D.measurement_sd()
    out = {}
    for key, v in diff.items():
        q = key.split("@")[0]
        med = float(np.median(v))
        row = dict(median=med, mean=float(np.mean(v)), p5_p50_p95=[float(x) for x in np.percentile(v, [5, 50, 95])],
                   SD_per_repeat=sds[q]["sd"], SD_level=sds[q]["level"])
        for n in ns:
            dl = float(D.resolvable(sds[q]["sd"], n))
            row[f"resolvable_n{n}"] = dl
            row[f"resolved_n{n}"] = bool(abs(med) >= dl)
            if "lower_bound_experiment_sd" in sds[q]:
                dlb = float(D.resolvable(sds[q]["lower_bound_experiment_sd"], n))
                row[f"resolvable_lower_bound_n{n}"] = dlb
                row[f"resolved_at_lower_bound_n{n}"] = bool(abs(med) >= dlb)
        out[key] = row
    lo, _ = D.calibrated_range(surface)
    k0 = int(round(T_c / M.DT))

    def shape(sh):
        s = sh[:k0]
        return (float(np.sum((s > 1e-9) & (s < lo - 1e-9)) * M.DT), 1 + int(np.sum(np.abs(np.diff(s)) > 1e-9)),
                int(len(set(np.round(s, 6)))))
    sh_cl = [shape(shear_from_changes(r["closed_path"], tau, T_c, T_u)) for r in case["plants"]]
    return dict(closed_minus_open=out,
                note="design.resolvable(SD, n) = 2 sqrt(2) SD / sqrt(n), the difference two arms of n repeats "
                     "resolve at 2 SE; the SDs and their levels are those of design.measurement_sd()",
                applied_paths=dict(
                    h_below_calibrated_range=dict(open_loop=shape(ol)[0],
                                                  closed_mean=float(np.mean([x[0] for x in sh_cl])),
                                                  closed_max=float(np.max([x[0] for x in sh_cl]))),
                    steps_in_shear=dict(open_loop=shape(ol)[1], closed_mean=float(np.mean([x[1] for x in sh_cl])),
                                        closed_max=int(np.max([x[1] for x in sh_cl]))),
                    distinct_levels=dict(open_loop=shape(ol)[2], closed_mean=float(np.mean([x[2] for x in sh_cl])),
                                         closed_max=int(np.max([x[2] for x in sh_cl]))),
                    note="hours the applied path spends strictly between 0 and tau_cal_min (uncalibrated; ramps do "
                         "this, and the shrinking horizon can repeat it), and how many changes of shear the applied "
                         "path makes on [0, T_c)"))


def oracle(plant, tau, T_c, T_u, surface, threads=1):
    """Best path of the family for a plant that is known exactly: an upper bound on what feedback can win."""
    fam = D.family(tau, T_c, surface)
    sh = D.shear_paths(fam, tau, T_c, T_u)
    q = D.outcomes(sh, plant[None], tau, T_c, surface, threads=threads)["q"][:, 0]
    i = int(np.argmax(q))
    return dict(q=float(q[i]), label=fam[i].label(tau, T_c), kind=fam[i].kind, params=fam[i].params())


# ------------------------------------------------------------------------------------------------
# A case: one target, one conditioning window, one k
# ------------------------------------------------------------------------------------------------
def split_draws(th, n_ctrl=N_CTRL_DRAWS):
    """Controller half (even rows) and plant half (odd rows) of the posterior draws."""
    c, p = th[0::2], th[1::2]
    return c[:n_ctrl], p[:n_ctrl]


def plant_index(n_plants, n_pool, seed=0):
    return np.sort(np.random.default_rng(seed).choice(n_pool, n_plants, replace=False))


def _se(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def run_case(tau, T_c, k_fields, th=None, T_u=D.T_U, surface="silicone_flat", n_plants=N_PLANTS, delta=DELTA_DEC,
             s_field=None, cv_field=None, threads=2, seed=0, log=print, label=None, keep_history=8):
    """Open loop, re-planning without images, closed loop and oracle over `n_plants` plants held out of the
    controller's belief. `threads` numba threads (the work inside one decision is parallel over paths)."""
    th = D.load_draws() if th is None else th
    ctrl, pool = split_draws(th)
    idx = plant_index(n_plants, len(pool), seed)
    plants = pool[idx]
    t_start = time.time()
    ol_res, ol_paths, _ = D.design(tau, T_c, T_u, surface, ctrl, threads=threads, subsets=False)
    ol_path = ol_paths[D._index_of(ol_paths, ol_res["chosen"])]
    ol_shear = D.shear_paths([ol_path], tau, T_c, T_u)[0]
    q_ol = D.outcomes(ol_shear[None], plants, tau, T_c, surface, threads=threads)["q"][0]
    # re-planning without images: the belief stays at the prior, so this run does not depend on the plant
    rp = run_plant(plants[0], ctrl, tau, T_c, T_u, surface, ol_shear, k_fields, seed, delta, s_field, cv_field,
                   threads=threads, measure=False)
    q_rp = D.outcomes(rp["shear"][None], plants, tau, T_c, surface, threads=threads)["q"][0]
    runs = []
    for i in range(n_plants):
        r = run_plant(plants[i], ctrl, tau, T_c, T_u, surface, ol_shear, k_fields, seed * 1000 + int(idx[i]),
                      delta, s_field, cv_field, threads=threads)
        r.pop("shear")
        r["oracle"] = oracle(plants[i], tau, T_c, T_u, surface, threads=threads)
        runs.append(r)
    q_cl = np.array([r["q"] for r in runs])
    q_or = np.array([r["oracle"]["q"] for r in runs])
    d = q_cl - q_ol
    g = q_or - q_ol
    dr = q_cl - q_rp          # the part of the gain that the images bring (re-planning is in both arms)
    rows = []
    for i, r in enumerate(runs):
        h = r["history"][-1]
        rows.append(dict(draw=int(idx[i]), tau_x=float(plants[i][M.IDX["tau_x"]]), J_star=float(plants[i][M.IDX["J_star"]]),
                         q_open=float(q_ol[i]), q_replan=float(q_rp[i]), q_closed=r["q"], q_oracle=r["oracle"]["q"],
                         oracle_path=r["oracle"]["label"], closed_path=r["changes"], n_adopted=r["n_adopted"],
                         final_ess=h["ess"], final_tau_x=h["tau_x"], final_J_star=h["J_star"]))
        if i < keep_history:      # the decision history of the first plants only (the rest is in 'per_decision')
            rows[-1]["history"] = [{a: b for a, b in x.items()
                                    if a in ("t", "ess", "adopted", "candidate", "gain", "SE")}
                                   for x in r["history"]]
    per_dec = []
    for j in range(len(runs[0]["history"])):
        hs = [r["history"][j] for r in runs]
        per_dec.append(dict(t=hs[0]["t"], ess_mean=float(np.mean([h["ess"] for h in hs])),
                            tau_x_sd_mean=float(np.mean([h["tau_x"]["sd"] for h in hs])),
                            J_star_sd_mean=float(np.mean([h["J_star"]["sd"] for h in hs])),
                            fraction_adopted=float(np.mean([h["adopted"] for h in hs])),
                            gain_mean=float(np.mean([h["gain"] for h in hs])),
                            SE_mean=float(np.mean([h["SE"] for h in hs]))))
    prior = {n: float(ctrl[:, M.IDX[n]].std()) for n in ("tau_x", "J_star", "t_J")}
    res = dict(
        label=label or f"{tau:g} Pa, T_c {T_c:g} h, k {k_fields}", target=float(tau), T_c=float(T_c), T_u=float(T_u),
        surface=surface, k_fields=int(k_fields), delta_dec=float(delta), n_plants=int(n_plants),
        n_controller_draws=int(len(ctrl)), plant_draw_rows=idx.tolist(), seed=int(seed),
        sigma_theta_deg=float(sigmas(k_fields, s_field, cv_field)[0]),
        cv_over_sqrt_k=float(sigmas(k_fields, s_field, cv_field)[1]),
        open_loop=dict(label=ol_res["chosen"]["label"], kind=ol_res["chosen"]["kind"],
                       params=ol_res["chosen"]["params"], J_on_controller_draws=ol_res["chosen"]["J"],
                       step_J=ol_res["step"]["J"], best_overall=ol_res["best_overall"]["label"],
                       changes=plan_changes(ol_shear, T_c)),
        replan_only=dict(changes=plan_changes(rp["shear"], T_c), n_adopted=rp["n_adopted"],
                         note="shrinking-horizon MPC with the belief frozen at the prior (no images); the same path "
                              "for every plant"),
        mean_q=dict(open=float(q_ol.mean()), replan=float(q_rp.mean()), closed=float(q_cl.mean()),
                    oracle=float(q_or.mean())),
        SE_q=dict(open=_se(q_ol), replan=_se(q_rp), closed=_se(q_cl), oracle=_se(q_or)),
        closed_minus_open=dict(mean=float(d.mean()), SE=_se(d), fraction_better=float(np.mean(d > 0)),
                               fraction_worse=float(np.mean(d < 0)), fraction_equal=float(np.mean(d == 0)),
                               min=float(d.min()), max=float(d.max())),
        closed_minus_replan=dict(mean=float(dr.mean()), SE=_se(dr), fraction_better=float(np.mean(dr > 0)),
                                 fraction_worse=float(np.mean(dr < 0)), fraction_equal=float(np.mean(dr == 0)),
                                 min=float(dr.min()), max=float(dr.max())),
        replan_minus_open=dict(mean=float((q_rp - q_ol).mean()), SE=_se(q_rp - q_ol),
                               fraction_better=float(np.mean(q_rp > q_ol))),
        oracle_minus_open=dict(mean=float(g.mean()), SE=_se(g), fraction_better=float(np.mean(g > 0))),
        fraction_of_oracle_gap_closed=(float(d.mean() / g.mean()) if g.mean() > 0 else None),
        plans_changed=dict(fraction_of_plants=float(np.mean([r["n_adopted"] > 0 for r in runs])),
                           adoptions_mean=float(np.mean([r["n_adopted"] for r in runs]))),
        belief=dict(prior_sd=prior,
                    final_sd_mean={n: float(np.mean([r["history"][-1][n]["sd"] for r in runs]))
                                   for n in ("tau_x", "J_star", "t_J")},
                    final_sd_over_prior={n: float(np.mean([r["history"][-1][n]["sd"] for r in runs]) / prior[n])
                                         for n in ("tau_x", "J_star", "t_J")},
                    final_ess_mean=float(np.mean([r["history"][-1]["ess"] for r in runs])),
                    tau_x_error_mean=float(np.mean([abs(r["history"][-1]["tau_x"]["mean"] - p[M.IDX["tau_x"]])
                                                    for r, p in zip(runs, plants)])),
                    per_decision=per_dec),
        plants=rows, seconds=round(time.time() - t_start, 1))
    log(f"case {res['label']}: open {res['mean_q']['open']:.4f} replan {res['mean_q']['replan']:.4f} closed "
        f"{res['mean_q']['closed']:.4f} oracle {res['mean_q']['oracle']:.4f} | closed-open {d.mean():+.4f} +- "
        f"{_se(d):.4f} (better in {np.mean(d > 0):.0%}) | closed-replan {dr.mean():+.4f} +- {_se(dr):.4f} "
        f"(better in {np.mean(dr > 0):.0%}) | plans changed in {res['plans_changed']['fraction_of_plants']:.0%} "
        f"({res['seconds']:.0f} s)")
    return res


# ------------------------------------------------------------------------------------------------
# The two cases of the map, and the output file
# ------------------------------------------------------------------------------------------------
# Output directory: results/conditioning, or $CONDITIONING_OUT (run_all --out sets both)
OUT = _FsPath(os.environ.get("CONDITIONING_OUT") or _FsPath(__file__).resolve().parents[1] / "results" / "conditioning")


def most_sensitive_row(path=None, surface="silicone_flat", T_c=None):
    """The map row whose open-loop choice differs most between the low and high quartiles of J* or tau_x.
    Score = cost of the low-quartile choice in the high quartile + cost of the high-quartile choice in the low
    quartile (design_map.json rows[*].subsets), the largest of the two parameters. Returns the ranking."""
    d = json.load(open(path or OUT / "design_map.json"))
    rank = []
    for r in d["rows"]:
        if r["surface"] != surface or (T_c is not None and r["T_c"] != T_c):
            continue
        for n, s in r["subsets"].items():
            rank.append(dict(parameter=n, target=r["target"], T_c=r["T_c"], differs=s["differs"],
                             score=float(s["cost_low_choice_in_high"] + s["cost_high_choice_in_low"]),
                             low=s["low"]["chosen"], high=s["high"]["chosen"], chosen=r["chosen"]["label"],
                             J=r["chosen"]["J"]))
    rank.sort(key=lambda x: -x["score"])
    return rank


def stages(log=print, threads=2, n_plants=N_PLANTS, th=None, out_name="closed_loop.json"):
    """Every closed-loop result: the two cases at k = 1 and k = 5, the decision-interval check and the
    dispersion check. Written to results/conditioning/closed_loop.json after each stage."""
    th = D.load_draws() if th is None else th
    rank = most_sensitive_row()
    top = rank[0]
    top8 = [r for r in rank if r["T_c"] == D.T_C_EXPERIMENT][0]
    f = field_dispersion()
    res = dict(
        problem=dict(
            controller="shrinking-horizon MPC: at each decision the family of design.py restricted to the remaining "
                       "window, the same q and objective, the belief-weighted one-standard-error rule, and a new plan "
                       "only if its paired gain over the current plan exceeds its SE",
            delta_dec=dict(value=DELTA_DEC, unit="h", status="operational input",
                           imaging_interval_h=list(IMAGING_INTERVAL_H), source=IMAGING_SOURCE,
                           reason="at least the live-imaging interval (20-30 min), a multiple of the 5-min record grid "
                                  "and of the 0.5-h switch grid; 0.5 h checked in 'decision_interval_check'"),
            measurement=dict(angle="N(theta_obs; theta_i(t_j) + b, (s_field / sqrt(k))^2)",
                             density="N(R_obs; R_i(t_j), (CV_field R_i(t_j))^2 / k)",
                             dispersion=f, offset=dict(value=OFFSET_DEG, status="assumption",
                                                       note=PIPELINE_OFFSET_NOTE),
                             density_note=DENSITY_NOTE,
                             k_fields=dict(status="input", reported=[1, 5])),
            belief="equal weights over the controller's draws, multiplied by the likelihood at every decision "
                   "(exact posterior over the discrete draws); M_eff = Kish's 1 / sum w^2",
            split=f"400 posterior draws split into {N_CTRL_DRAWS} for the controller (even rows) and "
                  f"{N_CTRL_DRAWS} for the plants (odd rows); {n_plants} plants drawn from the plant half",
            oracle="the best path of the family for the plant, which the oracle knows exactly: an upper bound on the "
                   "value of feedback",
            arms="open loop (the design of design.py on the controller's draws), re-planning without images (the same "
                 "shrinking horizon with the belief frozen at the prior; one path for every plant), closed loop, "
                 "oracle",
            objective_and_rule=D.problem_statement()),
        case_choice=dict(rule="the map row whose open-loop choice differs most between the low and high quartiles of "
                              "J* or tau_x: score = cost_low_choice_in_high + cost_high_choice_in_low "
                              "(design_map.json rows[*].subsets)",
                         ranking=rank[:8], argmax=top, chosen=top8,
                         note="the overall argmax is the same target at T_c = 12 h (score %.4f); the row used is the "
                              "same target at the experiment's T_c = 8 h (score %.4f), so the two cases share a "
                              "conditioning window. The T_c = 12 h row is run as 'conditioning_window_check'."
                              % (top["score"], top8["score"])),
        cases=[], decision_interval_check=None, dispersion_check=None, conditioning_window_check=None,
        plant_sample_check=None)

    def dump():
        for c in res["cases"] + [res[k] for k in ("decision_interval_check", "dispersion_check",
                                                  "conditioning_window_check", "plant_sample_check") if res.get(k)]:
            if "resolution" not in c:
                c["resolution"] = resolution(c, th, threads=threads)
        D.write(out_name, res)

    for tau, T_c, lab in ((8.0, D.T_C_EXPERIMENT, "experiment: 8 Pa"), (top8["target"], top8["T_c"],
                                                                        f"map: {top8['target']:g} Pa")):
        for k in (1, 5):
            res["cases"].append(run_case(tau, T_c, k, th, n_plants=n_plants, threads=threads, log=log,
                                         label=f"{lab}, T_c {T_c:g} h, k = {k}"))
            dump()
    # Delta_dec = 0.5 h, the fastest the imaging allows (k = 5, the map case)
    res["decision_interval_check"] = run_case(top8["target"], top8["T_c"], 5, th, n_plants=n_plants, delta=0.5,
                                              threads=threads, log=log,
                                              label=f"map: {top8['target']:g} Pa, k = 5, Delta_dec 0.5 h")
    dump()
    # the noisier of the two validation experiments (k = 1, the map case)
    noisy = FIELD_STATS["flow3 (1.4 Pa, folder label 18 h)"]
    res["dispersion_check"] = run_case(
        top8["target"], top8["T_c"], 1, th, n_plants=n_plants, threads=threads, log=log,
        s_field=noisy["angle_sd_deg"], cv_field=noisy["density_sem"] * np.sqrt(noisy["n_fields"]) / noisy["density_mean"],
        label=f"map: {top8['target']:g} Pa, k = 1, dispersion of flow3 only (7.8 deg, CV 0.227)")
    dump()
    # the overall argmax row (same target, T_c = 12 h), k = 5
    res["conditioning_window_check"] = run_case(top["target"], top["T_c"], 5, th, n_plants=n_plants,
                                                threads=threads, log=log,
                                                label=f"map argmax: {top['target']:g} Pa, T_c {top['T_c']:g} h, k = 5")
    dump()
    # another sample of plants and another noise realisation (seed 1) of the map case at k = 5
    res["plant_sample_check"] = run_case(top8["target"], top8["T_c"], 5, th, n_plants=n_plants, threads=threads,
                                         seed=1, log=log,
                                         label=f"map: {top8['target']:g} Pa, k = 5, second plant sample (seed 1)")
    dump()
    return res


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_PLANTS
    p = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t0 = time.time()
    stages(log=lambda *a: print(*a, flush=True), threads=p, n_plants=n)
    print(f"== closed loop done in {time.time() - t0:.0f} s", flush=True)
