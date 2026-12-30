# Results of the conditioning package

Every file here is written by one command, from the published values in `conditioning/observations.py`:

```
python -m conditioning.run_all                      # all parts, in order (about 3 h on four cores, plus about
                                                    # 70 min for leaveout_switch, design_checks and supporting)
python -m conditioning.run_all --parts calibration  # or any parts / groups; see --list
python -m conditioning.run_all --parts checks supporting   # the two checks and the supporting numbers only
```

The parts, what each needs and the options are listed in `conditioning/run_all.py`. Files hold small JSON
aggregates only: no images, masks or per-cell data. The design, closed-loop and device results are
simulations of the model. Intermediate files (the ensemble's chains, read by the bound checks) go to `_work/`,
which is not part of the results (git-ignored). The run times of the last three parts are those of their
logged runs with 2 processes or threads: leaveout_switch 3199 s, design_checks 645 s, supporting 274 s.

| File | Parts | Content |
|---|---|---|
| `calibration.json` | point, tests, ridge, ensemble, bounds, leaveout | `model` (parameter table with bounds and the reason for each, breath-figure order factor), `observations` (sigma rule, assumed durations), `point` (fit for each tau_x interval, chi2, k, AIC, BIC, Birge temperature, spread over the Latin-hypercube starts), `residuals`, `chi2_by_protocol`, `substeps` (m = 1, 2, 4, 8, 32), `p7` (thresholds against protocol values, 1-2 % scans, knife-edge flag), `held_out_point` and `held_out` (breath figures, never fitted), `trace_neff_at_this_fit`, `kappa_ridge`, `ensemble` (400 draws, sampler history and diagnostics, interval weights, `bound_checks`: mirror estimate, wide-bound sampler run, k_f t_J ridge check), `leave_out` |
| `profiles.json` | profiles | 1-D refit profiles of every continuous parameter except kappa (kappa: `calibration.json` `kappa_ridge`), with the t_J and k_f extensions and the status of each side (closed, open, or limited by the k_f search limit) |
| `bill.json` | bill | refits after removing each rule, changing a form, or adding a term (`conditioning/bill.py`) |
| `sensitivity.json` | sensitivity | refits with the adaptation time 16 h, the Wu drop 6 h and 8 h, trace n_eff 6.84, and the full covariance |
| `design_map.json` (compact) | map, robustness | `problem` (admissible shear, family, outcome, objective, one-standard-error rule, T_u = 24 h from Dardik et al. 1999, calibrated ranges), `rows` (flat silicone 1.5-8 Pa and COC flat, parallel and perpendicular gratings 1.5-10 Pa, for T_c = 8, 12, 16 h: chosen path, best overall, step, best ramp, best two-level, the choice in the lowest and highest quartile of J* and tau_x), `robustness` (grid 0.25 h / 0.05 Pa; T_u = 0 and 48 - T_c) |
| `experiment.json` | experiment | the 8-Pa experiment on flat silicone (T_c = 8 h, T_u = 24 h): design, arms, trajectories (5/50/95 % every 15 min), differences between arms against what n = 3 or 4 repeats resolve, the landscape over the family, robustness (sub-steps, halves of the draws, T_u, T_c, grid, single parameter sets) |
| `switch_experiment.json` | switch | the switch-placing experiment on flat silicone: a constant shear L (1.4 Pa, and 1.5-8 Pa in 0.25-Pa steps) from static culture for 8 h (16 h as a check). Per level: the fraction of the draws that order across, the outcome (angle, AR, CI, retention), the two branches (along, across) against what n = 3 or 4 repeats resolve, and what observing the branch tells about tau_x (expected posterior SD, interval width); the best level; a finer grid inside the switch interval; the levels that separate the 1.4-4 Pa interval from the draws; a check over all four tau_x intervals with their weights; the repeats each contrast of the 8-Pa experiment needs. Definitions: `problem` |
| `keys.json` | keys | the key claims K1-K4 with their coded criteria: values and parts at the point fit and over the 400 draws |
| `closed_loop.json` | loop | shrinking-horizon control with imaging feedback against held-out plants: the 8-Pa experiment and the map row whose choice depends most on tau_x, at k = 1 and 5 fields; open loop, re-planning without images, closed loop and oracle; decision-interval, dispersion, conditioning-window and plant-sample checks |
| `device.json` (compact) | device | HVAD inflow cannula (Ghodrati et al. 2020 shear bands and areas): outcome curves over the local shear for the operating flow at once, delayed starts and a 1.4 Pa chamber, area-mean bounds per patient, surviving statements, delay dominance, robustness |
| `leaveout_switch.json` | leaveout_switch | leave-out tests with the switch interval refitted (`conditioning/leaveout_switch.py`). Eight groups are left out in turn: the six leave-out groups of `calibration.json`, every flat-COC value under flow (Robotti 2014 Figs. 6-8), and the flat COC at 4, 5 and 6 Pa. Each time the model is refitted in each of the four tau_x intervals from fresh Latin-hypercube starts, with the code path of the point fit (`calibrate.fit_point`). `problem` (groups and the reason for each, fit settings and seeds, weight rule, pass and convergence rules, the static flat-COC reference, the f_coc check), `full_fit` (interval chi2 and weights recomputed against `calibration.json`, the per-protocol cost of moving tau_x to another interval), `groups` (per group and interval: chi2, delta chi2, weight, left-out rms z, pass, convergence, the f_coc scan), `summary`. `complete` is true once every group has run |
| `design_checks.json` | design_checks | two checks of the flat-silicone design map, T_c = 8, 12 and 16 h, targets 1.5-8 Pa (`conditioning/design_checks.py`). A: the readiness variants V1 (time mean over the use window), V2 (end of the use window), V3 (F = A + C) and V4 (F = 1) against the baseline V0, which reproduces `design_map.json`. B: the 1.4-4 Pa switch interval as a mixture with the 400 draws (`two_intervals`, `all_intervals`; weights from `calibration.json` `ensemble.interval_weights`). `problem` (definitions and the reason for each), `inputs`, `baseline_check`, `kernel_check`, `check_A` and `check_B` rows (chosen path, step, gain over the step, loss of the baseline choice and its SE), `summary` |
| `supporting.json` | supporting | supporting numbers the paper quotes, each with its value(s) and a one-line `what` (`conditioning/supporting.py`): `bill_drivers` (rise of z^2 per experiment for each refit of `bill.json`), `switch_drivers` (the same for the best fit of each other tau_x interval), `static_prefix` (static culture, then 6 Pa for 8 h, then 8 Pa, at T_c = 8, 12 and 16 h), `leave_out_near_optimum` (each leave-out refit polished further), `slow_ramp` (junction transient on the 8-h ramp to 8 Pa against J*), `half_order` (time at which order across falls to half after the gradual drop), `recomputations` (values derived from the other files: residual summaries, the gradual-drop leave-out, the calibrated range, map, experiment, repeats rule, closed loop, device, and a cross-check of the model kernel against the bill's variant kernel), `switch_silicone`, `interval_weights`, `leave_out_chi2`, `switch_value`, `smooth_switch`, `onset_timing` and `literature_constants` (the checks of the final round, described in the module docstring), `experiments` (the source of each protocol). It reads the other files, so it runs last. `python -m conditioning.supporting --groups ...` reruns some groups and merges them into the file |

Floats in the design, closed-loop, device, check and supporting files (all written through `design.write`) are
stored to 6 significant digits. Earlier model versions and their files are in the git history.

`candidates.json` is not written by `run_all` (it is listed in `run_all.CHECKED_ELSEWHERE`). It is the comparison
of twelve candidate model structures (Supplementary Table S3): `footing` (the data, reading, numerics and criteria
shared by every row), `rows` (rows a to g5: structure, k, chi2, AIC, BIC, held-out z and rms z, leave-out results,
hand-set constants, numerics with chi2 by sub-step count, starts, the 1 % knife-edge and hard thresholds, flags,
and the stored optimum `x`), `refit_seeds` (the earlier optima from which the refits start) and `footing_sigma`
(the sigmas stored with the table). The table was computed on an earlier observation footing, which differs from
the package's present values in three values (see `candidates/README.md`). Its code is in `candidates/` at the
top of the repository, outside the package, which never imports it:

```
python -m candidates.check            # every row at its stored optimum: chi2 and held-out rms z against the table
python -m candidates.check --knife    # also the 1 % knife-edge and hard-threshold columns
python -m candidates.fit_row <row>    # refit one row (slow; writes _work/candidates/<row>.json)
python -m candidates.check --trace-neff   # writes candidates_trace_neff.json
```

`candidates_trace_neff.json` (also in `run_all.CHECKED_ELSEWHERE`) holds the lag-one autocorrelation r1 and the
effective number of points n_eff of the live-trace residuals (Stefopoulos 2022 Fig. S5a) at the stored optima of
rows f and e1, beside the values the package uses (`observations.TRACE_NEFF`, `TRACE_NEFF_ALT`).

The leave-out columns of the table come from earlier runs and are not recomputed by this code.
