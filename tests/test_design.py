"""Tests of conditioning.design: calibrated range, path family, the compiled q, the one-standard-error rule and
the paths of the key claims."""
import json
from pathlib import Path

import numpy as np
import pytest

from conditioning import design as D
from conditioning import model as M

CAL = Path(__file__).resolve().parents[1] / "results" / "conditioning" / "calibration.json"


def draws(n=12):
    if not CAL.exists():
        pytest.skip("results/conditioning/calibration.json not written yet")
    return np.array(json.load(open(CAL))["ensemble"]["draws"], float)[:n]


def test_calibrated_range_and_course_come_from_the_training_data():
    assert D.calibrated_range("silicone_flat") == (1.4, 8.0)
    assert D.calibrated_range("coc_flat") == (1.4, 10.0)
    assert D.calibrated_range("coc_flat", exact=True) == (1.4, 8.0)
    assert D.calibrated_range("coc_perp", exact=True) == (10.0, 10.0)
    assert D.longest_course() == 48.0


def test_family_composition_and_admissible_levels():
    fam = D.family(8.0, 8.0)
    n_s = 16
    n_levels = 1 + len(np.arange(1.4, 8.0 + 1e-9, 0.1))          # 0 and 1.4 ... 8.0
    assert len(fam) == 1 + n_s + n_s * (n_levels - 1)          # the level equal to the target is excluded
    lv = {p.L for p in fam if p.kind == "two-level"}
    assert 0.0 in lv and min(x for x in lv if x > 0) == pytest.approx(1.4) and max(lv) == pytest.approx(7.9)
    assert not any(0 < x < 1.4 - 1e-9 for x in lv)
    with pytest.raises(ValueError):
        D.family(9.0, 8.0)


def test_shear_of_the_paths():
    p = [D.Path("step"), D.Path("ramp", d=2.0), D.Path("two-level", L=1.4, s=1.0)]
    sh = D.shear_paths(p, 8.0, 8.0, 24.0)
    k = int(round(1.0 / M.DT))
    assert sh.shape == (3, int(round(32 / M.DT)))
    assert np.all(sh[0] == 8.0)
    assert sh[1, 0] == 0.0 and sh[1, k] == pytest.approx(4.0) and np.all(sh[1, 2 * k:] == 8.0)
    assert np.all(sh[2, :k] == 1.4) and np.all(sh[2, k:] == 8.0)


def test_compiled_q_equals_the_minimum_of_Q_from_the_batch_records():
    th = draws(10)
    fam = D.family(8.0, 8.0)
    paths = [fam[0], fam[3], fam[100], fam[-1]]
    sh = D.shear_paths(paths, 8.0, 8.0, 4.0)
    oc = D.outcomes(sh, th, 8.0, 8.0, threads=1)
    k0 = int(round(8.0 / M.DT))
    o = M.batch(sh, th, "silicone_flat", None, np.arange(k0, sh.shape[1] + 1), ("A", "C", "D", "R"), 2, np.float64, 1)
    F = np.where(D.across(8.0, th)[None, :, None], o["C"], o["A"])
    Q = o["R"] * (1 - o["D"]) * F
    assert np.allclose(oc["q"], Q.min(axis=2), atol=1e-12)
    assert np.allclose(oc["Q_Tc"], Q[:, :, 0], atol=1e-12)


def test_one_standard_error_rule_prefers_the_simplest_kind_within_one_se():
    rng = np.random.default_rng(0)
    base = rng.normal(0.5, 0.1, 400)
    z = rng.normal(size=400)
    z = (z - z.mean()) / z.std()                               # mean 0, SD 1 exactly
    kinds = np.array(["step", "ramp", "two-level"])
    # best (two-level) above the step by 0.001 on average, paired SD 0.05: SE = 0.05 / 20 = 0.0025 > gap
    q = np.stack([base, base - 0.01, base + 0.001 + 0.05 * z])
    r = D.one_se(q, kinds)
    g = r["per_kind"]["step"]
    assert g["gap"] == pytest.approx(0.001) and g["SE"] == pytest.approx(0.0025)
    assert r["best"] == 2 and r["chosen_kind"] == "step"
    # paired SD 0.01: SE 0.0005 < gap 0.001, and the ramp is 0.011 below: the two-level path is chosen
    q2 = np.stack([base, base - 0.01, base + 0.001 + 0.01 * z])
    r2 = D.one_se(q2, kinds)
    assert r2["chosen_kind"] == "two-level" and r2["chosen"] == 2
    # weights: equal weights give the same result as None
    r3 = D.one_se(q, kinds, weights=np.ones(400))
    assert r3["chosen"] == r["chosen"] and r3["M_eff"] == pytest.approx(400)


def test_key_claim_paths_are_the_coded_ones():
    K = D.keys_paths()
    t, b = K["K1"]["t"], K["K1"]["shear"][1]
    assert np.all(b[t < 5.5 - 1e-9] == 4.0) and np.all(b[t >= 6.0 - 1e-9] == 8.0)
    assert b[int(round(5.75 / M.DT))] == pytest.approx(6.0)
    assert np.all(K["K4"]["pp1"][2] == (K["K4"]["t"] >= 7.0))
    assert K["K2"]["shear"][1, -1] == 11.0 and K["K3"]["shear"][1, int(round(4.0 / M.DT))] == pytest.approx(0.5)


def test_receding_horizon_paths_keep_the_applied_prefix():
    k = int(round(2.0 / M.DT))
    prefix = np.full(k, 6.0)
    sh = D.shear_paths([D.Path("two-level", L=0.0, s=1.0)], 8.0, 8.0, 0.0, t0=2.0, prefix=prefix)[0]
    assert np.all(sh[:k] == 6.0) and np.all(sh[k:k + k // 2] == 0.0) and np.all(sh[k + k // 2:] == 8.0)
    with pytest.raises(ValueError):
        D.shear_paths([D.Path("step")], 8.0, 8.0, 0.0, t0=2.0)


# ------------------------------------------------------------------------------------------------
# The switch-placing experiment (switch_experiment.json) and the repeats of the 8-Pa contrasts
# ------------------------------------------------------------------------------------------------
SWITCH = CAL.parent / "switch_experiment.json"
EXPERIMENT = CAL.parent / "experiment.json"


def switch_result():
    if not SWITCH.exists():
        pytest.skip("results/conditioning/switch_experiment.json not written yet")
    return json.load(open(SWITCH))


def test_switch_levels_and_durations_come_from_the_interval_and_the_sources():
    lv = D.switch_levels(interval=(5.0, 6.0))
    assert lv[0] == pytest.approx(1.4) and lv[1] == pytest.approx(1.5) and lv[-1] == pytest.approx(8.0)
    assert np.allclose(np.diff(lv[1:]), 0.25)
    for x in (5.0, 5.25, 5.5, 5.75, 6.0):                      # ends, quartiles and midpoint of the interval
        assert np.any(np.isclose(lv, x))
    assert D.robotti_flow_h() == 16.0
    # the single sets of an interval: ends moved inside by dL / 2, and the midpoint (experiment.json single_sets)
    assert D.interval_points((1.4, 4.0)) == (1.45, 2.7, 3.95)
    assert D.interval_points((5.0, 6.0)) == (5.05, 5.5, 5.95)


def test_switch_fraction_across_is_monotone_zero_below_and_one_above_the_interval():
    r = switch_result()
    lo, hi = r["inputs"]["switch_interval"]
    assert (lo, hi) == (5.0, 6.0)
    for d in r["by_T"].values():
        L = np.array([x["L"] for x in d["rows"]])
        f = np.array([x["fraction_across"] for x in d["rows"]])
        assert np.all(np.diff(L) > 0) and np.all(np.diff(f) >= 0)
        assert np.all(f[L <= lo] == 0.0) and np.all(f[L >= hi] == 1.0)
        assert np.all((f > 0) & (f < 1) == ((L > lo) & (L < hi)))
        assert all(x["n_draws_angle_on_wrong_side_of_45"] == 0 for x in d["rows"])
    # the branch read from the angle (45 deg) is the branch of the step switch (tau_x < L), from the function itself
    th = draws(40)
    lv = D.switch_levels()
    o = D.switch_outcomes(lv, (8.0,), th, threads=1)[8.0]
    assert np.all((o["angle"] > D.ACROSS_ANGLE) == (th[:, M.IDX["tau_x"]][None, :] < lv[:, None]))


def test_best_switch_level_lies_inside_the_interval():
    r = switch_result()
    lo, hi = r["inputs"]["switch_interval"]
    b = r["best"]
    assert lo < b["L"] < hi and b["inside_switch_interval"]
    rows = r["by_T"]["8"]["rows"]
    assert b["tau_x_sd_after_expected"] == min(x["tau_x_sd_after_expected"] for x in rows)
    assert 0.0 < b["sd_reduction"] < 1.0
    assert lo < r["refinement"]["best_L"] < hi
    # a uniform interval split at its midpoint halves the SD and the width
    tx = 5.0 + (np.arange(1000) + 0.5) / 1000
    a = D.tau_x_after(tx, tx < 5.5, 5.5, (5.0, 6.0))
    assert a["sd_reduction"] == pytest.approx(0.5, abs=1e-3)
    assert a["interval_width_after_expected"] == pytest.approx(0.5)
    assert D.tau_x_after(tx, tx < 4.5, 4.5, (5.0, 6.0))["sd_reduction"] == 0.0


def test_n_needed_reproduces_resolvable():
    for sd in (0.05, 0.387, 5.18):
        for d in (0.01, 0.0609, 0.234, 1.0, 58.4, -0.234):
            n = D.n_needed(sd, d)
            assert D.resolvable(sd, n) <= abs(d)
            assert n == 1 or D.resolvable(sd, n - 1) > abs(d)
    assert D.n_needed(1.0, 0.0) is None
    if not EXPERIMENT.exists():
        pytest.skip("results/conditioning/experiment.json not written yet")
    exp = json.load(open(EXPERIMENT))
    sds = exp["measurement_sd"]
    for row in exp["differences"]:
        n = D.n_needed(sds[row["quantity"]]["sd"], row["p50"])
        for k in exp["inputs"]["repeats_per_arm"]:
            assert row[f"resolved_n{k}"] == (n is not None and n <= k)
    r = switch_result()
    for row in r["repeats_8pa"]:
        assert row["n_needed"] == D.n_needed(row["sd"], row["median_difference"])
