# Candidate model structures (Supplementary Table S3, Supplementary Note S3)

This directory reproduces the comparison of twelve candidate model structures in Supplementary Table S3. It
is separate from the conditioning package: `conditioning` never imports it. Rows a and b use the package itself
(the selected model). Every other row carries its own model code, copied from the script that produced the row,
and each module's header says what the model is and where it comes from. No frozen copy of the package is
vendored. Row f, the earlier 35-parameter model of this package, keeps only the code that row needs.

The table, with every row's stored optimum, is `results/conditioning/candidates.json`.

```
python -m candidates.check            # forward check of all twelve rows (3 s once numba has compiled)
python -m candidates.check --knife    # also the 1 % knife-edge scan and the hard thresholds of the table
python -m candidates.check --all-m    # also every chi2_by_m entry (convergence in the sub-steps)
python -m candidates.check --trace-neff   # r1 and n_eff of the live trace at rows f and e1 (Supplementary Note S1),
                                          # written to results/conditioning/candidates_trace_neff.json
python -m pytest tests/test_candidates.py      # about 30 s with a cold numba cache, 10 s after
python -m candidates.fit_row <row>    # a full refit of one row (slow, see Run times; a: --n-fresh 0 skips its slow check)
```

## The footing (`footing.py`)

Every row is fitted to the same data in the same way:

- **Data.** The 98 training values of `conditioning/observations.py` with sigma = sqrt(SE^2 + rho^2), and the 4
  held-out values (Wu 2021 Fig. 5, breath figures), which are never fitted. Protocols, the 5-min shear record and
  the PP1 mask come from `conditioning.calibrate.Problem`.
- **Likelihood.** chi2 = sum(((prediction - value) / sigma)^2), with no priors and no penalty terms in the reported
  chi2. AIC = chi2 + 2k, BIC = chi2 + k ln 98.
- **Reading.** Each value is the state at its own time. A value at t = 0 is the static initial state.
- **Numerics.** The 5-min record is split into m equal sub-steps (`footing.fine_arrays`). The column m below is
  the row's setting: doubling it changes chi2 by less than 0.5 (table `numerics`).

The table was computed on the observation set of the package at commit 8406586. Since then three values have
been recomputed from the numbers they are derived from. `footing='table'` (the default) uses the earlier values,
so every number of the table is reproduced:

| value | table | package now |
|---|---|---|
| Wu 2021 Fig. 5 retention, flat (training) | 0.63 | 435/688 = 0.6323 |
| Wu 2021 Fig. 5 retention, breath figures (held out) | 0.84 | 671/797 = 0.8419 |
| breath-figure order factor f_o | 0.58 | (45-31)/(45-21) = 0.5833 |

Their sigmas follow the package's rule in both cases. Every other value, sigma, time, protocol and surface is the
package's own; `tests/test_candidates.py` checks this. `python -m candidates.check --footing current` evaluates
the stored optima on the package's present values. At the stored optima, which are not refitted, chi2 changes by
-0.83 (g2) to +0.07 (a and b), and the held-out rms z by -0.05 (d) to +0.03 (e1, e2, f).

## The rows

k counts the fitted continuous parameters, plus a switch interval fitted outside least squares, plus structural
rules where the table counts them. m is the number of sub-steps per 5-min record. Every refit command writes
`results/conditioning/_work/candidates/<row>.json`, which is git-ignored. The full settings of each procedure are
in the header and `SETTINGS` of `fit_row.py`.

| row | structure | model code | k | m | fit (fit_row.py procedure and settings) | command |
|---|---|---|---|---|---|---|
| a, selected | The model of `conditioning/model.py`. Native cells order cooperatively along or across the flow: a step switch at tau_x in 5-6 Pa, with a lagged across drive. Opposed order collapses fast while the junction transient exceeds J* (PP1 holds it at 0), and slowly, by autocatalysis, into a separate disordered state. Excess shear damages cells not ordered as the shear demands; cells are lost by collapse and by stripping. | `row_ab.py` (imports `conditioning.model`) | 22 = 19 + switch interval + 2 rules | 2 | 'select': least squares in log10 for rates, with the P7 penalty residuals. For each switch interval, a 6000-evaluation polish from the 2 stored seeds; the best interval is kept. Then a fresh-start check: 60 Latin-hypercube starts (seed 777123) at m = 1, 300 evaluations each, the best 8 continued for 3000 | `python -m candidates.fit_row a` |
| b, tanh switch | Row a with the step switch replaced by tanh((tau_x - tau)/w_x); tau_x and w_x are fitted. | `row_ab.py` (imports `conditioning.bill`, flag sw = 0) | 23 = 21 + 2 rules | 2 | 'select': 60 Latin-hypercube starts (seed 424242) and 5 stored seeds, 300 evaluations each; the best 12 continued for 4000, then the best polished for 6000 | `python -m candidates.fit_row b` |
| c, forward | 14 terms, each added by BIC from a menu of literature forms, with the switch in 1.4-4 Pa. Cooperative ordering with a lagged across drive; fast and autocatalytic slow collapse into a disordered state; excess-shear damage with a grating rise; contact guidance, stripping and loss from damaged junctions. | `row_c.py` | 24 = 23 + switch interval | 16 | 'forward': polish of the stored seed at m = 16 (3000 evaluations). The default start plus 40 Latin-hypercube starts (seed 161616) are screened at m = 4 (300 evaluations); the best 6 are polished at m = 16 | `python -m candidates.fit_row c` |
| d, merged | No separate disordered state: native and disordered cells form one unordered fraction, whose ordering is gated by connectivity. Otherwise like L: damage per order lost, healing, smooth excess-shear damage, contact guidance, three loss routes. | `row_d.py` | 25 | 16 | 'common' (below), m_s 4, m_p 8 | `python -m candidates.fit_row d` |
| e1, model L | Four domain types (native, along, across, disordered). The Debye switch of Stefopoulos 2022 with a Hill activation; cooperative ordering with an across lag; logistic fast collapse in J and Finke-Watzky slow collapse; contact guidance, healing, three loss routes. 10 constants are hand-set. | `row_e.py` (`SPEC_L`) | 17 | 16 | 'common', m_s 4, m_p 8 | `python -m candidates.fit_row e1` |
| e2, L fitted (B0) | Model L with its hand-set constants fitted and a tanh switch. The activation is off. | `row_e.py` (`SPEC_B0`) | 33 = 31 + 2 rules | 16 | 'common', m_s 4, m_p 8 | `python -m candidates.fit_row e2` |
| f, earlier model | The 35-parameter model of this package at commit 8406586, without its priors. Four domain types, a tanh switch, recruitment and a junction speed-up of ordering, re-ordering of disorder, Hill collapse in J, spreading of disorder, damage with healing, damage^4 reversion of single cells, grating protection, three loss routes. It keeps its 3 hand-set constants. | `row_f.py` | 35 | 32 | 'common', m_s 4, m_p 16 | `python -m candidates.fit_row f` |
| g1, Landau-de Gennes | Twelve patches with 2D Landau-de Gennes order tensors, relaxing in the field of Stefopoulos' Debye analogy. A junction switch removes the nematic tendency; frustration memory, damage with repair, three loss routes; a von Mises observation model. | `row_g1.py` | 21 | 4 (x 2 internal) | 'common', m_s 1, m_p 4 | `python -m candidates.fit_row g1` |
| g2, two-well | One signed order parameter in a tilted Landau double well. The junction transient lowers the barrier; frustration grows by nucleation and spreading; damage and stripping. | `row_g2.py` | 15 | 8 (x 2 internal) | 'common', m_s 2, m_p 8, run twice: the standard run, then 160 starts (seed 777), a 1000-evaluation screen and 10 polished. The best is kept | `python -m candidates.fit_row g2` |
| g3, compartments | Four domain types with first-order transfers only (no recruitment, no loss per collapse). A tanh switch, a lag, collapse by J, slow spreading of disorder, damage with healing, excess-shear damage, stripping. | `row_g3.py` | 18 | 16 | 'common', m_s 4, m_p 16 | `python -m candidates.fit_row g3` |
| g4, memoryless | One net order relaxes first-order to a target set by the present shear, damage and surface. No hidden state. | `row_g45.py` | 10 | 8 | 'common', m_s 2, m_p 8 | `python -m candidates.fit_row g4` |
| g5, memoryless, maximal | Row g4 with w, c_coc, k_heal, n_d, theta_c, pi_grat and k_rd also fitted. | `row_g45.py` | 17 | 8 | 'common', m_s 2, m_p 8 | `python -m candidates.fit_row g5` |

'common' is the procedure of the comparison step. Stage 1 takes the model's default start plus 40 Latin-hypercube
points (middle 80 % of every range, seed 4040). Each gets least squares for 300 evaluations on the screening step
m_s. Stage 2 polishes the best 6, and separately the stored seed, on m_p: up to 4 least-squares runs of 1500
evaluations, until chi2 improves by less than 0.05. Where m_p < m, the best is polished again on m. All least
squares use x_scale 'jac' and diff_step 1e-3. The seeds are the earlier optima listed in candidates.json
`refit_seeds`.

The refits use the sigmas stored with the table (candidates.json `footing_sigma`). They equal the package's
sigmas to the last bit, apart from one unit in the last place for 14 of the 98 values. With the package's
sigmas the reported numbers are unchanged, but least-squares paths drift apart, and refits of g3 and g5 ended
0.016 and 0.012 above the table. With the stored sigmas, the refits of c, g3, g4 and g5 reproduced the table's
optimum and polished values exactly. Row a's seeded polish (`--n-fresh 0`) reached chi2 123.482806 in the 5-6 Pa
interval, the table's value to a relative 2e-14. The other three intervals agree with the selection step's
log to 0.001 (145.008, 142.655, 146.614). Rows a and b were first fitted with the selection step's own kernel,
which equals the package's to rounding.

## Run times

Refitting all twelve rows takes well over an hour in one process. The logs give these run times:

| row | logged run time | source |
|---|---|---|
| a | seeded polish: not logged in the original; 123 s and 168 s in two runs here. Fresh-start check: 216 s in the original | selection step S8 log; S9 output |
| b | 1202 s (multistart; final polish not included) | selection step S3 output |
| c | about 380 s up to the end of the fresh starts (425 s here) | verification step V8 log |
| d | 274 s | comparison step output |
| e1 | 280 s | comparison step output |
| e2 | 861 s | comparison step output |
| f | 252 s | comparison step output |
| g1 | 428 s | comparison step output |
| g2 | 48 s + 246 s (second run) | comparison step output |
| g3 | 132 s (138 s here) | comparison step output |
| g4 | 17 s (20 s here) | comparison step output |
| g5 | 58 s (65 s here) | comparison step output |

The logged times add up to about 73 min (4394 s), not counting row a's seeded polish. 'Here' means this
directory's `fit_row.py` on the same machine. Row a's fresh-start check is slower here than in the original: it
runs through the package's simulator, and 10 of its 60 short fits took 131 s.

## What the check covers, and what it does not

`check.py` (and `tests/test_candidates.py`) re-evaluates every row at its stored optimum: the chi2 of the 98
training values, the held-out z and rms z, k, and optionally every `chi2_by_m` entry, the 1 % knife-edge scan
(`knife_1pct`) and the hard thresholds (`thresholds`). Each is compared with the table within a relative 1e-6.
All twelve rows reproduce to about 1e-16.

The following columns come from earlier runs, and this code does not recompute them:

- `leave_out` and `leave_out_detail`: the leave-out refits of rows a to g5. Several of them were run at other
  numerics or other sigmas, as the table's `flags` say.
- `starts`: the spread of the polished starts. `fit_row.py` repeats the procedure and reports its own spread.
- `basis` and `sources`, which name the original output files of those runs. The files are not part of this
  repository.

`python -m candidates.check --compare PATH` tells whether another copy of the table (for example the paper's
`figures_src/data/alt_models_table.json`) has the same content as candidates.json without the keys it adds
(`about`, `refit_seeds`, `footing_sigma`, and `x`, `x_source` in rows a to c).
