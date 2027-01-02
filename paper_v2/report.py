"""RESULTS.md, README.md and the two CSV tables of results/paper_v2/.

Fitted, scored and simulated numbers are formatted from the JSON files, and counts of values from the two dataset CSVs.
Protocol settings, decision thresholds, proposed experiments, quotations and bibliography are text here or constants of
the code. tests/test_paper_v2.py checks the statements that the prose makes."""
import csv
import json

from . import benchmark as B
from . import models as L
from .data import OUT
from conditioning.observations import TRACE_NEFF, TRACE_NEFF_ALT

NAMES = {"R1": "relaxation; one free target per tested shear", "S2p": "relaxation + switch at the published constants",
         "S2": "relaxation + free switch", "X3": "switch + one irreversible disordered state",
         "X3+gate": "X3 + slower loss after small shear steps", "X3+gate+lagP": "+ lag of the across drive, held at 1.86 h",
         "X3+gate+lagP+coop": "+ cooperative ordering ('X3-ext')", B.LABEL: "current model, its angle part refitted (sensitivity)"}


def _read(n):
    return json.loads((OUT / n).read_text())


def _rng(v, d=0):
    return f"{v['fit']:.{d}f} ({v['lo95']:.{d}f} to {v['hi95']:.{d}f})"


def _rows(n):
    with open(OUT / n, newline="") as f:
        return list(csv.DictReader(f))


def facts(c, p):
    """What the prose states about the results beyond single stored numbers; the tests check each of them."""
    M, sel, bench = c["models"], c["selected"], p["benchmark_frozen"]["outcomes"]
    sil, exc = _rows("silicone_dataset.csv"), _rows("excluded_values.csv")
    ang = [q for q in sil if q["quantity"] == "angle"]
    last = lambda name: float(max((q for q in ang if q["protocol"] == name), key=lambda q: float(q["time_h"]))["value"])
    sus = {m: v["sustained_4.5"].get("branches", {}) for m, v in p["models"].items()}
    at8 = {b: [v[b]["8 h"]["fit"] for v in sus.values() if b in v] for b in ("along", "across")}
    at8["along"].append(bench["sustained 4.5 Pa, 8 h"]["angle"]["median"])
    pre = {m: p["models"][m]["pre_drop_13h"] for m in M if m != B.LABEL}
    pre["frozen"] = {"fit": bench["pre-drop 13 h"]["angle"]["median"], **bench["pre-drop 13 h"]["angle"]}
    last_step = c["selection_path"][-1]["tried"]
    return {
        "n": {"silicone": len(sil), **{q: sum(o["quantity"] == q for o in sil) for q in ("angle", "ar", "ci", "retention")},
              "train": len(sil) + sum(o["role_in_98_value_set"] == "train" for o in exc),
              "coc": sum(o["role_in_98_value_set"] == "train" for o in exc),
              "held_out": sum(o["role_in_98_value_set"] == "test" for o in exc),
              "trace": sum(o["protocol"] == "stef22_gradual" for o in ang)},
        "trace_sigma": float(next(o["sigma"] for o in ang if o["protocol"] == "stef22_gradual")),
        "after_rise": last("stef22_1.4_to_8"), "after_drop": last("stef22_8_to_1.4"),
        "range_8h": {b: (min(v), max(v)) for b, v in at8.items()},
        "gap_8h": sus[sel]["across"]["8 h"]["fit"] - sus[sel]["along"]["8 h"]["fit"],
        "range_13h": (min(v["fit"] for v in pre.values()), max(v["fit"] for v in pre.values())),
        "apart_13h": [(a, b) for a in pre for b in pre if pre[a]["hi95"] < pre[b]["lo95"]],
        "next": min(last_step, key=lambda q: q["BIC"]),
        "next_rev": next(q for q in last_step if q["model"].endswith("+rev")),
        "fold_dBIC": sorted(v["dBIC_X3_minus_S2"] for v in c["selection_in_folds"].values())}


def _csv(name, head, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)


def tables(c):
    rows = []
    for m, v in c["models"].items():
        p = v["leave_out"]["pooled"]
        rows.append((m, NAMES[m], v["k"], v["n"], *(f"{v[q]:.2f}" for q in ("chi2", "AIC", "AICc", "BIC", "BIC_neff")),
                     f"{p['seven']['rms_z']:.3f}", f"{p['six_without_gradual']['rms_z']:.3f}", f"{p['seven']['passed']}/7",
                     "yes" if p["all_forecasts"] else "no: the gradual fold is a best case, not a forecast"))
    p = c["nested_leave_out"]["pooled"]
    rows.append(("nested", "terms added to X3 chosen again inside each fold", "", "", "", "", "", "", "", f"{p['seven']['rms_z']:.3f}",
                 f"{p['six_without_gradual']['rms_z']:.3f}", f"{p['seven']['passed']}/7", "yes"))
    z = c["benchmark_frozen"]
    rows.append(("frozen", "current 22-parameter model, stored point fit", z["k_total"], z["n_fitted"], f"{z['chi2_by_quantity']['angle']:.2f}",
                 *[""] * 7, "not comparable: " + z["why"]))
    _csv("comparison_table.csv", ("model", "description", "k", "n_fitted", "chi2_41_angles", "AIC", "AICc", "BIC", "BIC_n_eff_26.2",
                                  "left_out_rms_z_7_folds", "left_out_rms_z_6_folds_without_gradual", "folds_passed", "comparable"), rows)
    _csv("switch_profile.csv", ("model", "interval_Pa", "chi2", "delta_chi2", "profile_weight_T1", "profile_weight_birge", "width_only", "birge_T"),
         [(m, q, f"{x:.3f}", f"{s['dchi2'][q]:.3f}", f"{s['weights_T1'][q]:.4f}", f"{s['weights_birge'][q]:.4f}", f"{s['width_only'][q]:.4f}",
           f"{s['birge_T']:.3f}") for m, v in c["models"].items() if (s := v.get("switch_profile")) for q, x in s["chi2"].items()])


def results(c, s, p, r):
    M, sel = c["models"], c["selected"]
    o, out = M[sel], []
    w = out.append
    zf, d, bench = c["benchmark_frozen"], c["diagnostics"], p["benchmark_frozen"]["outcomes"]
    nest, b = c["nested_leave_out"], M[B.LABEL]
    F = facts(c, p)
    N, nx, demand, folds = F["n"], F["next"], c["settings"]["BIC_demand"], len(c["settings"]["folds"])
    lo8, hi8 = F["range_8h"]["along"], F["range_8h"]["across"]
    w("# Flat silicone: model comparison, switch and predictions\n")
    w("Generated by `python -m paper_v2.run_all`. Fitted, scored and simulated numbers are read from the JSON file named in their section "
      "(the summary repeats them), "
      "and counts of values from the two dataset CSV files. Protocol settings, decision thresholds, proposed experiments, quotations and "
      "bibliography are text or constants of the code, not results. Predictions are **simulations**, not measurements. Codex reproduced "
      "the numbers independently at commit 90dd77d (`REPRODUCTION.md`); the wording was corrected after that report.\n")
    w("## In short\n")
    w(f"- **Plain relaxation fails, with or without a switch** (BIC {M['S2p']['BIC']:.0f} to {M['R1']['BIC']:.0f}). Adding one disordered "
      f"state that cells do not leave lowers BIC by {M['S2']['BIC'] - M['X3']['BIC']:.0f}, and by more than {demand:.0f} in each of the "
      f"{folds} leave-out folds. This favours the term among the models tested; it does not prove that disorder is irreversible.\n"
      f"- **Further terms improve the fit, but not reliably the forecasts.** The model selected by the rule (X3-ext; a term must lower BIC "
      f"by at least {demand:.0f}) has {o['k']} parameters and BIC {o['BIC']:.1f}. It is not the lowest BIC tried: one more term, "
      f"autocatalytic loss of order, gives {nx['BIC']:.1f}, a gain of {-nx['dBIC']:.1f} that is short of {demand:.0f}. When the terms are chosen "
      f"again inside each fold, the left-out rms z is {nest['pooled']['seven']['rms_z']:.2f}, "
      f"against {M['X3']['leave_out']['pooled']['seven']['rms_z']:.2f} for X3. Most of that gap is one fold (sustained 1.4 Pa: "
      f"{nest['folds']['sustained 1.4 Pa']['rms_z']:.2f} against {M['X3']['leave_out']['folds']['sustained 1.4 Pa']['rms_z']:.2f}). X3 is the "
      f"simplest model whose added term is favoured in every fold. It still misses {folds - M['X3']['leave_out']['pooled']['seven']['passed']} "
      f"of {folds} protocols.\n"
      f"- **The ladder does not beat the current model's own orientation part in sample.** Refitted to the same angles, that part has BIC "
      f"{b['BIC']:.1f} with {b['k']} parameters. The gap to X3-ext, {o['BIC'] - b['BIC']:.1f}, is small.\n"
      f"- **Silicone does not locate the switch.** In X3-ext all three intervals lie within a chi2 difference of "
      f"{max(o['switch_profile']['dchi2'].values()):.1f}. Without the one live trace the profile is exactly flat.\n"
      f"- **At 4.5 Pa** the models predict either {lo8[0]:.0f} to {lo8[1]:.0f} deg or {hi8[0]:.0f} to {hi8[1]:.0f} deg at 8 h, depending on the "
      f"side of 4.5 Pa on which the switch lies.\n"
      f"- **At 13 h on the Wu prefix** the models give {F['range_13h'][0]:.0f} to {F['range_13h'][1]:.0f} deg, against a between-experiment SD of "
      f"{p['between_experiment_sd_deg']:.1f} deg, so the angle separates them poorly. Connectivity at 13 h tests when the current model loses "
      f"junctions; no ladder model predicts it.\n")
    w("## Data\n")
    w(f"`silicone_dataset.csv` holds the {N['silicone']} flat-silicone values among the {N['train']} training values: {N['angle']} mean acute "
      f"angles, {N['ar']} aspect ratios, {N['ci']} connectivity index and {N['retention']} retention value. **No held-out value is flat "
      f"silicone.** All {N['held_out']} are Wu's breath figures, a patterned silicone. `excluded_values.csv` lists those {N['held_out']} and the "
      f"{N['coc']} COC values, which are not used in any fit of the ladder.\n")
    w(f"The orientation models are fitted to the {N['angle']} angles. Two points limit what these can show. The gradual drop is one live trace "
      f"whose source defines no error, so its {N['trace']} points carry sigma of about {F['trace_sigma']:.0f} deg and count as {TRACE_NEFF:g} "
      f"independent points (rule of `conditioning/observations.py`). Stefopoulos and Wu are pooled on the assumption that their silicones "
      f"behave alike; leaving Wu out changes no conclusion (`sensitivity.json`).\n")
    w("## Observation link (assumption)\n")
    w("The sources publish mean acute angles, from which <cos 2θ> cannot be recovered. The models therefore fit the published mean angle "
      "directly. Signed order here means u = (45 − angle)/45, a rescaling of the published number, not the nematic order parameter. In X3 "
      "and its extensions the mean angle is the fraction-weighted mean over subpopulations. That is exact for a mixture; the assumption is "
      "that each subpopulation keeps one mean angle.\n")
    w("## The ladder\n")
    w("| Model | Form | Fitted parameters | Source |\n|---|---|---|---|")
    w("| R1 | d(angle)/dt = k (target − angle) | k, targets at 1.4, 4, 6, 8 Pa | phenomenological; this project's literature review found no endothelial source for it |")
    w(f"| S2p | R1, target set by the sign of Δε (Stefopoulos 2022, Eq. 2) | k, θ_A, θ_C | published constants put the switch at "
      f"{c['settings']['tau_x_published_Pa']:.2f} Pa **if** frequency is proportional to shear (assumption) |")
    w("| S2 | the same, switch shear free | k, θ_A, θ_C, switch | as S2p |")
    w("| X3 | native cells order at rate k; opposed order is lost at rate c into a disordered state that nothing leaves | k, c, θ_A, θ_C, "
      "switch | Stefopoulos 2022 describes 'a non-evolving, disruptive transition' after a switch; no published rate law |")
    w(f"| X3-ext | X3 + gate + lag + cooperative ordering | + slow rate, gate, κ; lag held at {L.LAG_POLARITY:g} h | see below |\n")
    w("Every model starts at 45 deg, the published value for random cells, and freezes orientation under PP1, because Stefopoulos 2022 "
      "reports that the transition was then 'totally repressed'. The freeze is a rule of the ladder only: in the current model PP1 resets "
      "the shear-change signal, and ordering and slow loss can go on. Rates are assumed not to depend on shear.\n")
    w("### What favours each term\n")
    w(f"Rule: a term must lower BIC by at least {demand:.0f}. It was set before the additions were fitted; that is a statement about the work, "
      "which the result files cannot show. Source: `comparison.json`, `selection_path`, `selection_in_folds`, `diagnostics`.\n")
    e, h, el = d["contraction"], d["history"], d["elongation"]
    w(f"- **A disordered state without return: favoured in every fold** (ΔBIC {F['fold_dBIC'][0]:.0f} to {F['fold_dBIC'][-1]:.0f} against S2). "
      f"At the last reading after an abrupt switch the mean angle is {F['after_rise']:.1f} deg (rise) and {F['after_drop']:.1f} deg (drop), far "
      f"from the opposite direction. Two contrasts of the raw numbers agree with the term. Under the same "
      f"8 Pa, the gap between cells from static and cells from 1.4 Pa grows from {e['at_entry']:.1f} to {e['after_6_h']:.1f} deg in 6 h (growth "
      f"{e['growth']:.1f} ± {e['se']:.1f}), where relaxation to one target at one rate must shrink it. Aspect ratio falls from {el['before_drop']:.2f} to "
      f"{el['after_6_h']:.2f}, close to the static {el['static']:.2f}, which a mere mixture of cells along and across the flow would not do.")
    w(f"  **This does not prove irreversible disorder.** The disordered fraction is inferred, not observed: disordered and not yet ordered "
      f"cells have the same assumed mean of 45 deg. The fits only give no reason to add a return: letting disordered cells re-order changes "
      f"BIC by {next(t['dBIC'] for t in c['selection_path'][0]['tried'] if t['model'] == 'X3+rev'):+.1f} from X3 and by "
      f"{F['next_rev']['dBIC']:+.1f} from X3-ext. Slow return, or return after more than the hours observed, is not excluded.")
    f0 = c["selection_path"]
    w(f"- **Gate (ΔBIC {min(t['dBIC'] for t in f0[0]['tried']):.1f}): rests on the live trace alone.** At 1.4 Pa the cells keep about "
      f"{h['gradual']:.0f} deg 2 h after the gradual drop but {h['abrupt']:.0f} deg 2 h after the abrupt one. This is one experiment, and "
      f"X3-ext still misses the shape of the trace (a long plateau, then a fall; `figures/fig1_fits`).")
    w(f"- **Lag (ΔBIC {min(t['dBIC'] for t in f0[1]['tried']):.1f}) and cooperative ordering (ΔBIC {min(t['dBIC'] for t in f0[2]['tried']):.1f}): "
      "rest mainly on the early points of the sustained 8-Pa experiment.** Neither is selected when that experiment is left out. The lag "
      f"value {L.LAG_POLARITY:g} h comes from this project's earlier reading of the polarity time course (Stefopoulos Fig. 1i); it is not printed in the "
      f"paper. Fitted freely, the lag is {c['free_lag_h']:.1f} h.")
    w(f"- **Where the rule stops.** From X3-ext the best further term is autocatalytic loss of order: k = {nx['k']}, χ² {nx['chi2']:.1f}, "
      f"BIC {nx['BIC']:.2f} against {o['BIC']:.2f}. The gain of {-nx['dBIC']:.2f} is below {demand:.0f}, so it was not added. X3-ext is "
      f"therefore the model selected by this rule, not the lowest BIC among those fitted, and the data do not separate the two.\n")
    w("## Comparison\n")
    w(f"Same {N['angle']} angles, same error model, same {folds} folds, everything refitted in each fold. Full table: `comparison_table.csv`; "
      "folds: `comparison.json`.\n")
    w("| Model | k | χ² | AIC | BIC | Left-out rms z, all folds | without gradual* | Folds passed (≤ 2) |\n|---|---|---|---|---|---|---|---|")
    for m, v in M.items():
        q = v["leave_out"]["pooled"]
        mark = "" if q["all_forecasts"] else "†"
        nm = {sel: "X3-ext = " + sel, B.LABEL: "Current model, angle part refitted"}.get(m, m)
        w(f"| {nm} | {v['k']} | {v['chi2']:.1f} | {v['AIC']:.1f} | {v['BIC']:.1f} | {q['seven']['rms_z']:.2f}{mark} | "
          f"{q['six_without_gradual']['rms_z']:.2f} | {q['seven']['passed']}/{folds}{mark} |")
    q = nest["pooled"]
    w(f"| X3 + terms chosen inside each fold | – | – | – | – | {q['seven']['rms_z']:.2f} | {q['six_without_gradual']['rms_z']:.2f} | {q['seven']['passed']}/{folds} |")
    w(f"| Current model, frozen | {zf['k_total']} | {zf['chi2_by_quantity']['angle']:.1f} | n/a | n/a | n/a | n/a | n/a |\n")
    w("\\* Without the gradual drop, the one fold where some models make no forecast.  \n† Not a forecast in the gradual fold: a parameter "
      "(the 4 and 6 Pa targets of R1, the slow rate of the gate) has no other data. It was set to the grid value that best fits the left-out "
      "points themselves, so these scores flatter the model.\n")
    near = b["leave_out"]["folds"]["abrupt drop"]["near_optima"]["rms_z"]
    w(f"**Scores that are not comparable.** The frozen model was fitted to {N['train']} values of four quantities, COC included, so it has no AIC or "
      "BIC on these angles, and its stored leave-outs used COC too. The X3-ext row used all the data to choose its terms; the row below it "
      f"does not. The refitted current model is ill-determined when the abrupt drop is left out: fits within 1 unit of the best χ² give a "
      f"left-out rms z anywhere from {near[0]:.1f} to {near[2]:.1f} (median {near[1]:.1f}), so its pooled score depends on which one is used.\n")
    x, xs = M["R1"]["best"]["x"], M["S2"]["best"]["x"]
    w(f"R1, S2p and S2 share χ² {M['S2']['chi2']:.1f} because their best fits are the same curves. R1's free target at 1.4 Pa is "
      f"{x['y_1.4']:.1f} deg, and its targets at 4, 6 and 8 Pa all stop at the upper bound of {x['y_8']:.0f} deg. R1 thus keeps only two levels, "
      f"with the change between 1.4 and 4 Pa. S2p (switch at {M['S2p']['best']['tau_x']:.2f} Pa) and S2 (best interval "
      f"{M['S2']['best_interval'].replace('-', ' to ')} Pa) have their switch there, and the same two levels ({xs['theta_A']:.1f} and "
      f"{xs['theta_C']:.0f} deg) and rate ({xs['k']:.2f} per h). BIC then differs only by the number of parameters. All three fail, so the "
      f"intervals of S2 below are of little value.\n")
    sg = s["trace n_eff 6.84 (3.18 used)"]["selected"]
    w(f"**Sensitivity** (`sensitivity.json`): the order of the models is the same for the unreported durations (adaptation 16 h; Wu drop 6 or "
      f"8 h), a between-experiment error for Wu, no PP1 arm, or Stefopoulos alone. Counting the trace as {TRACE_NEFF_ALT:g} points adds one more term "
      f"({sg.split('+')[-1]}); leaving it out removes the gate.\n")
    w("## Where the switch ends up on silicone alone\n")
    w("Silicone separates three intervals only, set by its tested shears. Source: `comparison.json`, tabulated in `switch_profile.csv`.\n")
    w("| Model | Δχ² 1.4–4 | 4–6 | 6–8 Pa | Profile weights | Birge factor T |\n|---|---|---|---|---|---|")
    for m in ("S2", "X3", sel, B.LABEL):
        v = M[m]["switch_profile"]
        nm = {sel: "X3-ext", B.LABEL: "Current model, refitted"}.get(m, m)
        w(f"| {nm} | " + " | ".join(f"{x:.2f}" for x in v["dchi2"].values()) + " | " + " / ".join(f"{x:.2f}" for x in v["weights_T1"].values())
          + f" | {v['birge_T']:.1f} |")
    w("| Interval widths alone | – | – | – | " + " / ".join(f"{x:.2f}" for x in o["switch_profile"]["width_only"].values()) + " | – |\n")
    w("These are **profile weights, not posterior probabilities**: other parameters are refitted rather than integrated over, and the widths "
      "stand in for a uniform prior.\n")
    w("**The switch is not located.** S2 and X3 prefer 1.4–4 Pa, but both fit badly (T well above 1), and the whole preference comes from "
      "the live trace, where a low switch delays the loss of order. Once the gate explains that delay, the preference nearly disappears. "
      "With the trace left out, all intervals have the same χ² in every ladder model with a free switch. Nothing on silicone favours the 5–6 Pa interval of the "
      "earlier fit that included COC. All of this assumes a step switch.\n")
    w("## Prediction 1 (simulation): 4.5 Pa from static\n")
    w("Mean acute angle in deg, with 95 % bootstrap intervals inside a branch. The branches exclude each other and are not averaged. Each "
      "interval comes from the one best switch interval on that side, while the weight sums over all of them; neither the choice of interval "
      "nor the choice of model is in the limits. Source: `predictions.json`.\n")
    w("| Model | Switch above 4.5 Pa: 8 h | 16 h | Switch below 4.5 Pa: 8 h | 16 h | Profile weight, above / below |\n|---|---|---|---|---|---|")
    w("| R1 | not defined | not defined | not defined | not defined | – |")
    for m in M:
        if m in ("R1", B.LABEL):
            continue
        br = p["models"][m]["sustained_4.5"]["branches"]
        cell = lambda k: [_rng(br[k][t]) if k in br else "–" for t in ("8 h", "16 h")]
        wt = " / ".join(f"{br[k]['profile_weight_T1']:.2f}" if k in br else "–" for k in ("along", "across"))
        w(f"| {'X3-ext' if m == sel else m} | " + " | ".join(cell("along") + cell("across")) + f" | {wt if m != 'S2p' else 'switch fixed'} |")
    t8, t16 = (bench[f"sustained 4.5 Pa, {t} h"]["angle"] for t in (8, 16))
    w(f"| Current model, frozen | {t8['median']:.0f} ({t8['lo95']:.0f} to {t8['hi95']:.0f}) | {t16['median']:.0f} ({t16['lo95']:.0f} to "
      f"{t16['hi95']:.0f}) | – | – | switch held in 5–6 Pa by COC |\n")
    w(f"By interval width alone the weights would be {p['models'][sel]['sustained_4.5']['branches']['along']['width_only']:.2f} / "
      f"{p['models'][sel]['sustained_4.5']['branches']['across']['width_only']:.2f}, so the silicone data add little.\n")
    sd = p["between_experiment_sd_deg"]
    w(f"**Proposed test.** Flat silicone, static culture, then 4.5 Pa for 8 h and 16 h, with 1.4 and 8 Pa as references. The branches differ "
      f"by about {F['gap_8h']:.0f} deg at 8 h in X3-ext, against a between-experiment SD of {sd:.1f} deg in the published data. A mean far from "
      f"both branches would count against a step switch with these two levels. Record the full angle distribution as well, but a broad or "
      f"two-peaked one would not by itself refute a step switch: the models describe mean angles and specify no distribution between cells, "
      f"and a mixture of ordered and disordered cells is broad under either branch.\n")
    bb = r["at_4p5pa_from_static"]
    w(f"Retention at 4.5 Pa is **not predicted**. If loss does not fall as shear rises, it lies between {bb['8 h']['bounds'][0]:.2f} and 1 at "
      f"8 h, and between {bb['16 h']['bounds'][0]:.2f} and 1 at 16 h (`retention.json`). No ladder model predicts connectivity.\n")
    w("## Prediction 2 (simulation): 13 h on the Wu prefix, just before the drop\n")
    w("One hour at 1.4 Pa, then 12 h at 8 Pa. Source: `predictions.json`; the separate retention value and the bounds: `retention.json`.\n")
    w("| Model | Mean acute angle (deg) | Disordered fraction | Connectivity | Retention |\n|---|---|---|---|---|")
    for m in M:
        if m == B.LABEL:
            continue
        v = p["models"][m]["pre_drop_13h"]
        x = f"{v['fractions']['X']:.2f}" if "fractions" in v else "none in model"
        w(f"| {'X3-ext' if m == sel else m} | {_rng(v)} | {x} | not defined | separate, below |")
    v = bench["pre-drop 13 h"]
    g = lambda q, k: f"{v[q]['median']:.{k}f} ({v[q]['lo95']:.{k}f} to {v[q]['hi95']:.{k}f})"
    w(f"| Current model, frozen | {g('angle', 0)} | not read out | {g('ci', 2)} | {g('retention', 2)} |\n")
    pr = r["pre_drop_13h"]
    w(f"**Retention, Décavé-type form: {pr['retention']:.2f} ({pr['lo95']:.2f} to {pr['hi95']:.2f}).** With a threshold between 1.4 and 8 Pa "
      "(assumption), all loss happens before the drop, so retention at 13 h equals the published value at the end. One value fixes only the "
      "product e[1 − exp(−12k)], not the detachable fraction e or the rate k, so no AIC or BIC is given. Only the abstract of Décavé 2002 "
      "could be re-read here; the equation with e comes from this project's Phase 1 reading. The cells were *Dictyostelium*: the form is "
      "used, not the constants.\n")
    w("**That interval is too narrow.** It carries only the spread between fields of one representative experiment. The error of the static "
      "control was not available, and variation between experiments is not included.\n")
    w(f"**Connectivity: bounds only.** The one flat-silicone value is {r['measured']['connectivity']['value']:.2f}, after the drop. If junctions "
      "do not recover in the last 7 h, the value before the drop lies between that and 1. These are bounds from a point value, not a "
      f"statistical interval. The current model has the same connectivity at 13 h and at 20 h ({v['ci']['median']:.2f}), so it puts the whole "
      "loss before the drop. The published data cannot confirm or refute that.\n")
    low = [a for a, x in F["apart_13h"] if x == "frozen"]
    top = max(p["models"][a]["pre_drop_13h"]["hi95"] for a in low)
    w("**Proposed test.** Fix matched slides at 13 h, after the drop at 20 h, and at 20 h with 8 Pa continued. Measure connectivity, cell "
      "density against static controls, and the angle distribution.\n")
    w("- *Connectivity near 1 at 13 h* would contradict the timing in the current model. It would place the loss somewhere between 13 and "
      "20 h, not at the moment of the drop, and would not show that the drop caused it. The arm kept at 8 Pa is what separates the drop from "
      "time under flow.\n"
      "- *Retention near 1 at 13 h* would reject the Décavé-type form with its threshold below 8 Pa.\n"
      f"- *The mean angle* separates the models poorly. The interval of X3-ext overlaps all others. Those of {', '.join(low[:-1])} and {low[-1]} "
      f"end at {top:.1f} deg or lower, just below the current model ({v['angle']['lo95']:.1f} deg upward) and below R1, S2p and S2. These are limits "
      f"for the mean given the model; the gaps are small against the between-experiment SD of {sd:.1f} deg.\n"
      "- *The disordered fraction* differs more between X3 and X3-ext, but it is a latent quantity. The mean angle does not reveal it; "
      "measuring it needs single-cell data and a stated rule for calling a cell disordered.\n")
    w("## Limits\n")
    w("- Four shears, two of them seen only as 2-h stages of one trace. No model here is supported between the tested shears.\n"
      f"- The additions came from a menu of {len(f0[0]['tried'])}, mostly terms already in this project's earlier models of the same data. The in-sample "
      "BIC of X3-ext is therefore optimistic, and repeating the selection in each fold removes only part of that.\n"
      "- The t = 0 value of the abrupt drop and of its PP1 arm (80.4 deg) is listed identically in both, so it is probably one "
      "reading that enters twice. The run without the PP1 arm removes it.\n"
      "- BIC is a ranking device here, not a measure of evidence: the switch takes discrete values, some parameters sit at a bound, and the "
      "points of the live trace are correlated.\n"
      "- Intervals describe the mean angle given the model. They leave out model error and the scatter of a new experiment.\n"
      "- Nothing here shows a benefit of conditioning.\n")
    w("## Sources\n")
    w("DOIs checked on Crossref on 2 January 2027.\n\n"
      "- Stefopoulos et al. 2022, Adv Sci 9:2102148, doi 10.1002/advs.202102148 (constants and quotations checked in the open full text)\n"
      "- Wu et al. 2021, Biomaterials 273:120816, doi 10.1016/j.biomaterials.2021.120816\n"
      "- Décavé et al. 2002, Biophys J 82:2383, doi 10.1016/S0006-3495(02)75583-5 (abstract only)\n"
      "- Robotti et al. 2014, Biomaterials 35:8479, doi 10.1016/j.biomaterials.2014.06.046 (excluded COC values)\n"
      "- Watzky and Finke 1997, J Am Chem Soc 119:10382, doi 10.1021/ja9705102 (form of one tested addition)\n"
      "- Kass and Raftery 1995, J Am Stat Assoc 90:773, doi 10.1080/01621459.1995.10476572 (BIC threshold)\n")
    return "\n".join(out)


README = """# results/paper_v2: orientation on flat silicone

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
"""


def main():
    c, s, p, r = (_read(n + ".json") for n in ("comparison", "sensitivity", "predictions", "retention"))
    tables(c)
    (OUT / "RESULTS.md").write_text(results(c, s, p, r))
    (OUT / "README.md").write_text(README)
