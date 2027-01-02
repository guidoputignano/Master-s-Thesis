# results/paper_v2: orientation on flat silicone

Everything here except `REPRODUCTION.md` is written by one command from the repository root (about 4 min on eight threads):

```
python -m paper_v2.run_all                       # all parts
python -m paper_v2.run_all --parts figures       # or some: data compare sensitivity predict retention figures report
python -m pytest tests/test_paper_v2.py          # tests
```

Start with `RESULTS.md`. Predictions are simulations, not measurements.

| File | Part | Content |
|---|---|---|
| `RESULTS.md` | report | the ladder, the comparison, the switch profile, the two predictions |
| `REPRODUCTION.md` | none | independent check of commit 90dd77d, written by Codex and not by `run_all`; its wording remarks on `RESULTS.md` refer to that commit |
| `silicone_dataset.csv` | data | the 63 flat-silicone values: source, figure or sentence, protocol, time, value, uncertainty and its basis, use here, code line at commit 9f33a51 |
| `excluded_values.csv` | data | the other 39 of the 102 published values and why each is out |
| `comparison.json` | compare | every fit (parameters, chi2, AIC, AICc, BIC, chi2 by protocol), forward selection on all data and inside each fold, leave-one-protocol-out scores, switch profiles, the frozen benchmark, two model-free contrasts and the elongation check |
| `comparison_table.csv` | report | one line per model from `comparison.json` |
| `switch_profile.csv` | report | chi2 and profile weights per switch interval |
| `sensitivity.json` | sensitivity | refits and selection under nine data variants |
| `predictions.json` | predict | SIMULATIONS at 4.5 Pa (8 and 16 h) and at 13 h on the Wu prefix, per model, branch and switch interval |
| `retention.json` | retention | the Décavé-type form on the one retention value, and bounds for connectivity |
| `figures/fig1_fits` | figures | published angles and fitted curves, by protocol |
| `figures/fig2_comparison` | figures | BIC and left-out scores |
| `figures/fig3_switch_profile` | figures | chi2 against the switch shear |
| `figures/fig4_predictions` | figures | SIMULATED angles at 4.5 Pa and at 13 h |

Code: `paper_v2/` (`data.py`, `models.py`, `fit.py`, `compare.py`, `benchmark.py`, `predict.py`, `retention.py`, `figures.py`,
`report.py`). `conditioning/`, `candidates/` and their results are unchanged. `report` and `figures` need `comparison.json`,
`sensitivity.json`, `predictions.json` and `retention.json`; `predict` and `sensitivity` need `comparison.json`.
