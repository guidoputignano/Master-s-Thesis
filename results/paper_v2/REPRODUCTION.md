# Independent reproduction of the flat-silicone comparison

**Verdict.** At detached commit `90dd77d`, all **217/217** numerical entries in the four result tables of `RESULTS.md` matched at printed precision. **One numerical claim in the prose is false.** R1's target at 1.4 Pa is 20.525364°, although the text says all four targets reach 90°. The fitted scores stand. The selected extension also needs to be distinguished from the best fit tried.

## Scope and method

I used `/workspace/endothelium-paper/phase2/pyenv/bin/python` and eight workers. Before opening the paper-v2 results, README, report template or stored comparisons, I regenerated both data tables, ran `paper_v2.compare.run` including all fold refits and nested selection, repeated all nine sensitivity cases, ran `predict.run` and `retention.results`, and saved my values in `/workspace/endothelium-paper/phase4/repro_scratch/own_numbers.md`. I used the pipeline's eight-significant-digit JSON handoff to the simulations. The only pre-existing numerical fit used as an input was `results/conditioning/calibration.json`, as required for the frozen reference and the inactive part of the benchmark refit. I did not recalibrate the frozen model or re-digitize publications.

I also implemented the relaxation solution and domain updates separately, using exact segment updates without cooperativity and one-minute updates with it. I rescored every interval from the freshly fitted parameters against the observations, checked the simulated points and X fractions, and used the original conditioning simulator directly for B-refit. I recomputed k, information criteria, profile weights and pooled scores from the fits and fold residual sums. Rounding the fit parameters before rescoring can shift the last digits, especially for B-refit. The full pipeline comparison below uses the original fit precision before serialization.

After saving my numbers, I parsed the four Markdown result tables and compared their output cells to the fresh run. I counted separate interval endpoints, both parts of each pass fraction, and repeated results where printed. I excluded row names, protocol labels, explanatory text and unavailable cells. I then regenerated the report, README, CSV tables and model plots from scratch outputs. All 18 stored files were byte-identical to their regenerated counterparts. Prose generated from literals requires a separate check.

| Check | Reported | Independent | Outcome and source |
| --- | --- | --- | --- |
| Numerical table entries | 70 comparison, 31 switch, 82 static, 34 Wu | 70, 31, 82, 34 | All match · RESULTS.md vs fresh JSON |
| Finite numeric JSON entries | 1,704 + 783 + 418 + 25 | 2,930 identical | All match · comparison, sensitivity, predictions, retention respectively |
| R1 targets at 1.4, 4, 6, 8 Pa | 90°, 90°, 90°, 90° in prose | 20.525364°, 90°, 90°, 90° | Mismatch · comparison.json → models.R1.best.x |
| Best-fitting ladder model | X3-ext, k = 8, BIC ≈ 62 | Selected, BIC 61.7042. Adding auto gives 60.5725 | Scope error · comparison.json → selection_path, last step |

The JSON count includes repeated fields and settings. It excludes booleans and two copies of R1's unused `tau_x: NaN`. Those tokens reproduce but strict JSON readers can reject them. The 217 and 2,930 counts overlap and should not be added.

## Observations and provenance

All 63 flat-silicone records are training records. I matched every row by protocol, time, quantity, value, uncertainty, source, figure or text location and uncertainty basis to `conditioning/observations.py`. Each has a DOI and code location. The cited file at `9f33a51` is unchanged. Both CSV files match byte for byte.

| Check | Reported | Independent | Source |
| --- | --- | --- | --- |
| Flat / total training | 63 / 98 | 63 / 98 | silicone_dataset.csv, excluded_values.csv |
| Mean acute angle / aspect ratio / connectivity / retention | 41 / 20 / 1 / 1 | 41 / 20 / 1 / 1 | observations.py → OBS, filtered by protocol surface |
| Excluded COC training / breath-figure test | 35 / 4 | 16 + 16 + 3 / 4 | excluded_values.csv |
| S02 · angle at 2 h | 33.8 | 33.8° | conditioning/observations.py:135 |
| S14 · angle at 6 h | 77.7 | 77.7° | conditioning/observations.py:141 |
| S36 · ar at 14 h | 2.02 | 2.02 | conditioning/observations.py:156 |
| S41 · angle at 0.5 h | 50.3 | 50.3° | conditioning/observations.py:166 |
| S57 · angle at 44 h | 43.9 | 43.9° | conditioning/observations.py:167 |
| S59 · ar at 48 h | 1.83 | 1.83 (median) | conditioning/observations.py:182 |
| S60 · retention at 20 h | 0.632267 | 435/688 = 0.632267 | conditioning/observations.py:221 |
| S61 · ci at 20 h | 0.59 | 0.59 | conditioning/observations.py:223 |
| S62 · angle at 20 h | 45 | 45° | conditioning/observations.py:225 |
| S63 · ar at 20 h | 1.93 | 1.93 | conditioning/observations.py:227 |

Only the 41 published mean acute angles enter the orientation residuals. The 18 live points share one experiment, with σ = 12.3222° from a pooled SD of 5.17853° scaled by √(18/3.18) and combined with 0.203° reading error. The analysis assumes the two silicone preparations behave alike. Removing Wu preserves the selected terms. Neither COC nor patterned silicone contributes an observation to the fresh fits. For each B-refit interval I also moved all inactive nuisance parameters inherited from the earlier calibration to their lower bounds and obtained identical flat-silicone angles in every protocol. The frozen reference includes COC by design.

## Comparison

The two numerical columns give **k, χ², AIC, BIC, RMS z over seven folds, RMS z over six, passes** in that order. Source files are `comparison_table.csv` and `comparison.json` (models, nested_leave_out, benchmark_frozen). A dash indicates a quantity with no common fit or comparable score. X3-ext means X3+gate+lagP+coop. All rows match.

| Model | Reported in RESULTS.md | Fresh run |
| --- | --- | --- |
| R1 † | 5, 288.4, 298.4, 307.0, 3.26, 3.59, 0/7 | 5, 288.443, 298.443, 307.011, 3.2575, 3.5928, 0/7 |
| S2p | 3, 288.4, 294.4, 299.6, 3.26, 3.59, 0/7 | 3, 288.443, 294.443, 299.584, 3.2575, 3.5928, 0/7 |
| S2 | 4, 288.4, 296.4, 303.3, 3.32, 3.59, 0/7 | 4, 288.443, 296.443, 303.297, 3.3206, 3.5928, 0/7 |
| X3 | 5, 106.8, 116.8, 125.4, 2.05, 2.23, 4/7 | 5, 106.826, 116.826, 125.394, 2.0519, 2.2287, 4/7 |
| X3+gate † | 7, 64.9, 78.9, 90.9, 1.68, 2.16, 5/7 | 7, 64.913, 78.913, 90.908, 1.6800, 2.1584, 5/7 |
| X3+gate+lagP † | 7, 48.4, 62.4, 74.4, 1.45, 1.83, 6/7 | 7, 48.377, 62.377, 74.372, 1.4457, 1.8323, 6/7 |
| X3-ext † | 8, 32.0, 48.0, 61.7, 1.37, 1.71, 5/7 | 8, 31.996, 47.996, 61.704, 1.3730, 1.7096, 5/7 |
| B-refit | 11, 18.0, 40.0, 58.8, 3.40, 4.26, 5/7 | 11, 17.957, 39.957, 58.807, 3.3984, 4.2640, 5/7 |
| nested | —, —, —, —, 2.36, 2.74, 4/7 | —, —, —, —, 2.3570, 2.7421, 4/7 |
| frozen | 22, 25.9, —, —, —, —, — | 22, 25.862, —, —, —, —, — |

I used χ² = Σ[(simulation − observed mean)/σ]², AIC = χ² + 2k and BIC = χ² + k ln(41). The parameter count includes a free switch and, where used, one gate besides its slow rate. The fixed lag and PP1 rule cost zero by convention. Pooled RMS z is √(Σχ² / Σn), with a pass at ≤ 2 per fold. Six folds omit the gradual trace and cover 23 points. The frozen row uses its 22-parameter, 98-value calibration and only its angle χ² here.

† When the gradual trace is withheld, R1 lacks the 4 and 6 Pa targets and the gated models lack the slow rate. The code minimizes held-out error on a finite grid for each tied interval, then averages scores by width. These are optimistic grid scores. They use the test outcomes and may miss the continuous minima. X3-ext was chosen using all observations. Nested selection supplies the more relevant seven-fold result for that procedure. B-refit also has a different tie tolerance (0.05 χ²), and its abrupt-drop score varies markedly across near optima.

### Checks on prose, diagnostics and sensitivity

| Quantity | Reported | Fresh run | Source |
| --- | --- | --- | --- |
| Relaxation BIC range, X3 improvement over S2 | 300–307, 178 | 299.584–307.011, 177.903 | comparison.json → models |
| Fold training ΔBIC, X3 minus S2 | favours X3 in all seven | −188.902 to −98.231 | selection_in_folds |
| Nested vs X3, sustained 1.4 Pa | 4.25 vs 2.33 | 4.25095 vs 2.32844 | nested_leave_out and X3.leave_out |
| X3-ext minus B-refit BIC | 2.9 | 2.89749 | models |
| B-refit abrupt drop within 1 χ², min / median / max | 2.0 / 2.5 / 9.3 | 2.03569 / 2.49071 / 9.28489 | B-refit.leave_out → near_optima |
| Gap at entry / 6 h / growth ± SE, degrees | 18.2 / 31.1 / 12.9 ± 4.9 | 44.5 − 26.3 / 77.7 − 46.6 / 12.9 ± 4.94924 | diagnostics.contraction, observations.py |
| Aspect ratio before / after / static | 3.33 / 2.02 / 1.85 | 3.33 / 2.02 / 1.85 | diagnostics.elongation |
| Gradual vs abrupt, 2 h after drop | ≈80° vs 60° | 79.833° interpolated vs 59.8° | diagnostics.history |
| ΔBIC for rev from X3 | +3.7 | +3.72119 | selection_path |
| Sequential ΔBIC for gate / lagP / coop | −34.5 / −16.5 / −12.7 | −34.4859 / −16.5367 / −12.6676 | selection_path |
| Fixed / free lag, h | 1.86 / 2.2 | 1.86 / 2.21073 | models.py, comparison.json → free_lag_h |
| S2p switch | 2.66 Pa | 2.0942695 / 0.78744694 = 2.65957 Pa | models.py, comparison.json → settings |
| Trace effective n 6.84 / omitted | add auto / lose gate | X3-ext+auto / X3+lagP+coop | sensitivity.json |

The main ranking and selected terms persisted with 16 h adaptation, 6 or 8 h after the Wu drop, the alternative Wu error, PP1 removed, and Stefopoulos alone. The fixed lag is an inherited input (`candidates/row_g1.py` and `paper_v2/models.py`). Its original digitization is outside this calculation.

## Silicone-only switch profiles

Each triplet follows **1.4–4, 4–6, 6–8 Pa**. The reported triplets come from `switch_profile.csv`, and the recomputed triplets come from the new fits. Weights are proportional to interval width × exp(−Δχ² / (2T)). The text correctly calls these **profile weights** and explicitly rules out a posterior interpretation. Widths alone give 0.39394 / 0.30303 / 0.30303. The Markdown table uses T = 1 for the weights even when it also displays a larger Birge T = max(1, χ²/(41 − k)). All rows match.

| Model | Quantity | Reported | Recomputed |
| --- | --- | --- | --- |
| S2 | Δχ² | 0.000 / 16.309 / 33.597 | 0 / 16.30911 / 33.597485 |
| S2 | T = 1 | 0.9998 / 0.0002 / 0.0000 | 0.99977892 / 0.00022104582 / 3.8936727e-08 |
| S2 | Birge T = 7.7958 | 0.7356 / 0.1988 / 0.0656 | 0.73560574 / 0.19880107 / 0.065593184 |
| X3 | Δχ² | 0.000 / 7.564 / 17.220 | 0 / 7.563863 / 17.220014 |
| X3 | T = 1 | 0.9826 / 0.0172 / 0.0001 | 0.98264429 / 0.017217932 / 0.00013777627 |
| X3 | Birge T = 2.9674 | 0.7953 / 0.1710 / 0.0336 | 0.79534456 / 0.17104356 / 0.033611887 |
| X3+gate | Δχ² | 0.000 / 1.009 / 2.437 | 0 / 1.0090578 / 2.436527 |
| X3+gate | T = 1 | 0.5910 / 0.2745 / 0.1345 | 0.59103449 / 0.27450822 / 0.13445729 |
| X3+gate | Birge T = 1.9092 | 0.5008 / 0.2957 / 0.2035 | 0.50075655 / 0.29574463 / 0.20349882 |
| X3+gate+lagP | Δχ² | 0.000 / 0.832 / 2.014 | 0 / 0.83225835 / 2.013536 |
| X3+gate+lagP | T = 1 | 0.5591 / 0.2837 / 0.1572 | 0.55914144 / 0.28369764 / 0.15716091 |
| X3+gate+lagP | Birge T = 1.4228 | 0.5120 / 0.2940 / 0.1941 | 0.51195983 / 0.29395282 / 0.19408735 |
| X3-ext | Δχ² | 0.000 / 0.678 / 1.223 | 0 / 0.67757064 / 1.2233473 |
| X3-ext | T = 1 | 0.5088 / 0.2789 / 0.2123 | 0.5087908 / 0.27890949 / 0.21229971 |
| X3-ext | Birge T = 1 | 0.5088 / 0.2789 / 0.2123 | 0.5087908 / 0.27890949 / 0.21229971 |
| B-refit | Δχ² | 0.100 / 0.000 / 0.096 | 0.09986186 / 0 / 0.095504912 |
| B-refit | T = 1 | 0.3877 / 0.3135 / 0.2989 | 0.38766864 / 0.31347437 / 0.29885699 |
| B-refit | Birge T = 1 | 0.3877 / 0.3135 / 0.2989 | 0.38766864 / 0.31347437 / 0.29885699 |

The largest X3-ext Δχ² is 1.22335, rounding to 1.2. All five free-switch ladder profiles become exactly flat without the trace. S2p has a fixed threshold and R1 has none. The frozen 5–6 Pa restriction comes from the earlier mixed-surface fit.

## Simulations at 4.5 Pa from static

Each cell gives the 8 h and 16 h mean angles in degrees with 95% limits, then the branch profile weight when free. Above means the switch is above 4.5 Pa (along), below means across. I kept the branches separate. R1 has no 4.5 Pa target. S2p has only the below branch and the frozen model only the above branch. All rows match `predictions.json` and `RESULTS.md`.

| Model | Switch | Reported 8 h / 16 h / weight | Fresh 8 h / 16 h / weight |
| --- | --- | --- | --- |
| S2p | below | 79 [76–82] / 87 [81–89] / fixed | 79.333 [75.895–82.180] / 87.471 [81.495–88.581] / fixed |
| S2 | above | 27 [23–31] / 22 [17–29] / 0.00 | 26.578 [22.743–31.439] / 22.252 [17.486–29.000] / 0.000165823 |
| S2 | below | 79 [75–82] / 87 [82–89] / 1.00 | 79.333 [75.457–82.037] / 87.471 [81.759–88.566] / 0.999834 |
| X3 | above | 23 [19–26] / 21 [15–25] / 0.01 | 22.829 [19.441–26.131] / 20.612 [15.375–25.450] / 0.0130512 |
| X3 | below | 81 [79–83] / 85 [80–89] / 0.99 | 80.922 [78.537–83.038] / 84.949 [79.827–88.785] / 0.986949 |
| X3+gate | above | 23 [20–25] / 20 [16–24] / 0.34 | 22.510 [19.859–25.465] / 19.601 [15.586–23.956] / 0.340338 |
| X3+gate | below | 81 [79–83] / 86 [82–89] / 0.66 | 81.148 [79.082–83.034] / 85.877 [81.641–88.832] / 0.659662 |
| X3+gate+lagP | above | 24 [21–26] / 23 [19–25] / 0.37 | 23.547 [21.248–25.868] / 22.588 [19.305–25.305] / 0.369934 |
| X3+gate+lagP | below | 82 [80–83] / 85 [82–89] / 0.63 | 81.563 [80.027–83.053] / 85.086 [82.022–89.258] / 0.630066 |
| X3-ext | above | 24 [22–26] / 24 [22–26] / 0.42 | 23.847 [21.851–25.981] / 23.847 [21.851–25.981] / 0.421482 |
| X3-ext | below | 81 [79–82] / 81 [79–82] / 0.58 | 80.619 [79.248–82.084] / 80.619 [79.256–82.188] / 0.578518 |
| Frozen | above | 22 [20–24] / 22 [20–24] | 22.23 [20.44–23.88] / 22.23 [20.44–23.88] |

The 8 h ranges round to 22–27° and 79–82° including the frozen median. The stated ≈57° gap is 80.61860 − 23.846515 = 56.772085° for X3-ext. The between-experiment SD rounds to 5.2°. Width alone gives 3.5/6.6 and 3.1/6.6, or 0.53 and 0.47. The 4–6 Pa interval contributes 75% of its weight to above and 25% to below.

The ladder limits use 400 parametric bootstrap refits per model and interval, with σ scaled by √T. Within a branch the reported limits come from **one** compatible interval with the lowest χ² (4–6 above and 1.4–4 below for free switches). The weight sums across all compatible intervals. The limits omit uncertainty over that choice, model selection, model error and future experiment scatter. The frozen reference instead reports medians and quantiles of 400 existing calibration draws. Its simulated connectivity and retention at both times are each 1.00 [1.00–1.00] in `predictions.json`. These are separate from the silicone-only bounds.

## Simulations on the Wu prefix at 13 h

One hour at 1.4 Pa followed by 12 h at 8 Pa, immediately before the drop. Numbers below are angles in degrees with 95% limits, then disordered fraction X where defined. The ladder does not supply connectivity or retention. The separate retention calculation and conditional connectivity bounds follow. All published cells match `predictions.json` or `retention.json`.

| Model or endpoint | Reported | Independent |
| --- | --- | --- |
| R1 | 84 [79–86] / no X | 84.34 [79.49–86.31] / no X |
| S2p | 84 [80–86] / no X | 84.34 [79.96–86.32] / no X |
| S2 | 84 [80–86] / no X | 84.34 [79.99–86.33] / no X |
| X3 | 75 [67–78] / 0.24 | 74.52 [66.54–78.45] / 0.235219 |
| X3+gate | 76 [69–78] / 0.22 | 75.65 [69.45–78.48] / 0.221369 |
| X3+gate+lagP | 72 [66–77] / 0.32 | 71.71 [66.42–76.89] / 0.317854 |
| X3-ext | 79 [72–81] / 0.05 | 78.64 [72.07–80.89] / 0.054925 |
| Frozen angle | 81 [79–82] | 80.5799 [78.9223–82.1547] |
| Frozen connectivity | 0.57 [0.50–0.64] | 0.5740 [0.5022–0.6367] |
| Frozen retention | 0.69 [0.63–0.76] | 0.6932 [0.6314–0.7608] |
| Frozen X | Not read out | Additional simulation, median 0.000482 [0.000244–0.000791] |
| Separate 13 h retention | 0.63 [0.56–0.70] | 0.632267 [0.561025–0.703510] |
| 13 h connectivity, no recovery assumed | 0.59–1 | 0.59–1 |

I obtained the extra frozen X result directly from `conditioning.model.batch` and the same 400 draws. It is absent from the stored predictions and excluded from match counts. B-refit is a scoring sensitivity with no reported simulation row. A supplementary run at its best interval gives 80.0043° and X = 0.016325 at 13 h. Its flat-silicone angle refit cannot estimate connectivity or retention.

### Retention and connectivity

Wu's terminal density ratio is 435/688 = 0.63226744 at the assumed 20 h. The model puts all loss in the preceding 12 h at 8 Pa, assuming a threshold above 1.4 and below 8 Pa, no subsequent loss and no recovery. Hence the simulated pre-drop retention equals the terminal observation by construction. The propagated σ is hypot(25/688, 435/688²) = 0.03634883. The reported normal interval uses ±1.96σ. The control SEM is unavailable and the numerator error comes from fields in one experiment. The interval understates uncertainty if the control varies independently and does not quantify between-experiment variability.

| Quantity | Reported in retention.json | Independent |
| --- | --- | --- |
| Loss L = e(1 − exp(−12k)) | 0.36773256 | 253/688 = 0.367732558 |
| Minimum rate at e = 1 | 0.038203567 per h | −ln(435/688)/12 = 0.038203567 per h |
| 8 Pa retention range, 8 h | 0.63226744–0.73666021 | R to R^(2/3) = 0.63226744–0.73666021 |
| 8 Pa retention range, 16 h | 0.54266826–0.63226744 | R^(4/3) to R = 0.54266826–0.63226744 |
| 4.5 Pa bounds, 8 / 16 h | 0.63–1 / 0.54–1 in prose | 0.63226744–1 / 0.54266826–1 |
| Terminal connectivity ± σ | 0.59 ± 0.050249378 | 0.59 ± hypot(0.05, 0.005) = 0.59 ± 0.050249378 |

For every L < e ≤ 1, k = −ln(1 − L/e)/12 gives the same loss. For example, e = 0.5 gives k = 0.11081518 per h, and e = 1 gives 0.03820357 per h. The lower endpoint e = L is a limit as k tends to infinity. **The single observation identifies only the product.** There is no unique two-parameter fit. The 4.5 Pa bounds require monotone loss with shear at fixed duration. The 13 h connectivity bounds use the terminal point estimate and no recovery during the assumed final 7 h. Neither pair is a statistical interval.

## Scientific and source checks

- **Meaning of the angle.** The ladder fits degrees directly. The signed rescaling (45 − angle)/45 and the mixture mean in `paper_v2/models.py` do not estimate ⟨cos 2θ⟩. The older benchmark also predicts the angle as a mixture mean, but `conditioning/_kernel.py` lines 78–79 use the magnitude of the cosine of twice each fitted subgroup mean as an order proxy for aspect ratio and loss. This is a closure assumption. A mean angle cannot determine the nematic moment. That proxy does not feed back into the flat-silicone angle trajectory.
- **Model selection.** The extra autocatalytic term gives χ² = 27.1504 and BIC = 60.5725, improving on 31.9956 and 61.7042. Its gain of 1.13166 falls short of 6, so X3-ext is the rule-selected model. The step gate is fixed between observed jump sizes but counted as a parameter. Discrete switches, bound hits, the correlated live trace and the search over seven additions limit a literal evidence interpretation of BIC. The bootstrap uses independent errors after rescaling the trace. The two abrupt-drop arms also share a possible duplicate 80.4° starting datum. Removing PP1 leaves one copy.
- **What the data identify.** The contrasts disfavor a common single-rate relaxation. They do not prove irreversible cellular disorder. Native and disordered cells have the same assumed 45° mean. Even adding re-ordering to X3-ext lowers χ² to 31.0079, though its BIC rises. X is latent. No ladder connectivity equation or cell-level angle distribution is specified. A broad or bimodal distribution alone cannot falsify a switch in the mean response. Likewise, the 13 h angle intervals overlap for X3 and X3-ext, but not for every pair (X3+gate+lagP ends at 76.89°, below the frozen lower limit 78.92°).
- **Scope of the benchmark.** The PP1 freeze applies to the ladder. In `conditioning/_kernel.py`, PP1 resets the shear-change signal but ordering and slow collapse can continue. The frozen benchmark's 13 h connectivity equals its simulated 20 h result. A value near 1 at 13 h would challenge that timing, but would only localize loss to the subsequent interval, not to the instant of the drop.
- **Traceability.** Every tabulated outcome has a numerical source. `RESULTS.md`, `predictions.json`, the README and Figure 4 explicitly identify simulations. The claim that every number is read from a named JSON file is too broad. `paper_v2/report.py` hard-codes counts, protocol settings, the 8 h ranges and the approximate 57° gap. Those check against the CSVs, `conditioning/observations.py`, `paper_v2/models.py`, `predict.py` and the simulated results. The 13 h table lacks an adjacent file label but maps to `predictions.json`. The erroneous all-90° statement has no supporting fit. The 45–55° remark is qualitative shorthand for late values such as 46.6° and 53.5°, not an estimated plateau. Proposed experiment times, bibliographic metadata, the stated Crossref check date and the claim of advance rule choice are text in the report generator. The numerical files cannot verify those historical claims.

## Tests

Before adding this file, the complete suite had **207 passed** and the focused run had **26 passed** (included in 207). I ran `pytest.main` with `-q -p no:cacheprovider --disable-warnings` with temporary files and caches in scratch. `tests/test_paper_v2.py::test_results_md_is_current` also checks that the generated README names every regular file in this directory. With this report in place, the focused rerun had **25 passed, 1 failed**. The only failure was the inventory assertion at line 269 because the README does not list `REPRODUCTION.md`. The generated results and figure checks passed. I left the README, generator and tests unchanged.
