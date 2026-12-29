# Results of the conditioning package

Every file here is written by one command, from the published values in `conditioning/observations.py`:

```
python -m conditioning.run_all                      # all parts, in order (about 3 h on four cores)
python -m conditioning.run_all --parts calibration  # or any parts / groups; see --list
```

The parts, what each needs and the options are listed in `conditioning/run_all.py`. Files hold small JSON
aggregates only: no images, masks or per-cell data. The design, closed-loop and device results are
simulations of the model. Intermediate files (the ensemble's chains, read by the bound checks) go to `_work/`,
which is not part of the results (git-ignored).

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

Floats in the design, closed-loop and device files are stored to 6 significant digits. Earlier model versions
and their files are in the git history.
