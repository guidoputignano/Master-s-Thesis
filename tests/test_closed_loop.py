"""Tests of conditioning.closed_loop: the stated inputs, the measurement sigmas, the Bayes update, the
shrinking horizon (the applied shear is never revised, the family is restricted to the remaining window),
the adoption rule and one end-to-end run against a plant."""
import json
from pathlib import Path

import numpy as np
import pytest

from conditioning import closed_loop as CL
from conditioning import design as D
from conditioning import model as M

CAL = Path(__file__).resolve().parents[1] / "results" / "conditioning" / "calibration.json"


def draws(n=12):
    if not CAL.exists():
        pytest.skip("results/conditioning/calibration.json not written yet")
    return np.array(json.load(open(CAL))["ensemble"]["draws"], float)[:n]


def test_decision_interval_is_at_least_the_imaging_interval_and_fits_both_grids():
    assert CL.DELTA_DEC >= max(CL.IMAGING_INTERVAL_H)          # 20-30 min live imaging (Stefopoulos 2022)
    assert abs(CL.DELTA_DEC / M.DT - round(CL.DELTA_DEC / M.DT)) < 1e-9        # multiple of the 5-min record
    assert abs(CL.DELTA_DEC / D.DS - round(CL.DELTA_DEC / D.DS)) < 1e-9        # multiple of the 0.5-h switch grid
    assert list(CL.decision_times(4.0)) == [0.0, 1.0, 2.0, 3.0]
    assert list(CL.decision_times(2.0, 0.5)) == [0.0, 0.5, 1.0, 1.5]


def test_measurement_sigmas_come_from_the_pipeline_validation_and_scale_as_one_over_sqrt_k():
    f = CL.field_dispersion()
    per = f["per_experiment"]
    # the two validation experiments, from xi_summary.csv (orient_field SD; density mean +- SEM over fields)
    assert {d["s_field_deg"] for d in per.values()} == {4.8, 7.8}
    cv = sorted(round(d["cv_field"], 4) for d in per.values())
    assert cv == [round(26.0 * np.sqrt(8) / 396.0, 4), round(65.0 * np.sqrt(5) / 640.0, 4)] == [0.1857, 0.2271]
    # pooled within-experiment SD, df-weighted
    assert f["s_field_deg"] == pytest.approx(np.sqrt((4 * 7.8 ** 2 + 7 * 4.8 ** 2) / 11))
    assert 4.8 < f["s_field_deg"] < 7.8 and 0.1857 < f["cv_field"] < 0.2271
    s1, c1 = CL.sigmas(1)
    s5, c5 = CL.sigmas(5)
    assert s1 == pytest.approx(f["s_field_deg"]) and c1 == pytest.approx(f["cv_field"])
    assert s5 == pytest.approx(s1 / np.sqrt(5)) and c5 == pytest.approx(c1 / np.sqrt(5))
    assert CL.OFFSET_DEG == 0.0                                 # assumed, flagged in PIPELINE_OFFSET_NOTE


def test_the_belief_is_a_bayes_update_with_the_stated_likelihood():
    rng = np.random.default_rng(0)
    ap = np.array([20.0, 45.0, 80.0])
    rp = np.array([0.9, 0.6, 0.5])
    sig, cv = CL.sigmas(5)
    ll = CL.log_likelihood(ap, rp, 80.0, 0.5, sig, cv)
    by_hand = (-0.5 * ((80.0 - ap) / sig) ** 2 - 0.5 * ((0.5 - rp) / (cv * rp)) ** 2 - np.log(cv * rp))
    assert np.allclose(ll, by_hand)
    assert int(np.argmax(ll)) == 2                               # the set that predicts the measurement
    # two measurements multiply (log-likelihoods add), and the weights are the normalised product
    l2 = CL.log_likelihood(ap, rp, 20.0, 0.9, sig, cv)
    w = CL.weights_from_logw(ll + l2)
    p = np.exp(ll + l2 - (ll + l2).max())
    assert np.allclose(w, p / p.sum()) and w.sum() == pytest.approx(1.0)
    # equal weights before any measurement; Kish's M_eff is then the number of sets
    w0 = CL.weights_from_logw(np.zeros(3))
    assert np.allclose(w0, 1 / 3) and CL.belief_summary(w0, np.ones((3, len(M.NAMES))))["ess"] == pytest.approx(3.0)


def test_candidates_keep_the_applied_shear_and_use_only_the_remaining_window():
    tau, T_c, T_u, t0 = 8.0, 8.0, 4.0, 3.0
    applied = D.shear_paths([D.Path("two-level", L=1.4, s=8.0)], tau, T_c, T_u)[0]
    fam = D.family(tau, T_c - t0)
    cand = D.shear_paths(fam, tau, T_c, T_u, t0=t0, prefix=applied)
    k0 = int(round(t0 / M.DT))
    assert np.all(cand[:, :k0] == applied[:k0])                  # the past is never revised
    assert np.all(cand[:, int(round(T_c / M.DT)):] == tau)       # the target follows from T_c
    assert max(p.s for p in fam if p.kind == "two-level") == pytest.approx(T_c - t0)
    assert max(p.d for p in fam if p.kind == "ramp") == pytest.approx(T_c - t0)


def test_the_plan_changes_only_when_the_paired_gain_beats_its_standard_error():
    n = 200
    w = np.full(n, 1.0 / n)
    rng = np.random.default_rng(1)
    # a loss is never adopted; a gain that every draw agrees on is adopted however small (the rule has no
    # tolerance, exactly as the open-loop one-standard-error rule has none)
    assert CL.adopt_rule(np.full(n, -1e-3), w)[2] is False
    gain, se, adopt = CL.adopt_rule(np.full(n, 1e-6), w)
    assert se == pytest.approx(0.0, abs=1e-12) and gain == pytest.approx(1e-6) and adopt is True
    # a gain whose paired spread over draws is larger than its mean does not qualify
    gain, se, adopt = CL.adopt_rule(1e-4 + np.linspace(-0.2, 0.2, n), w)
    assert gain == pytest.approx(1e-4) and se > gain and adopt is False
    # Kish's M_eff: unequal weights lower it and so raise the SE
    wu = rng.dirichlet(np.full(n, 0.3))
    d = rng.normal(0.01, 0.1, n)
    assert CL.adopt_rule(d, wu)[1] > CL.adopt_rule(d, w)[1]


def test_run_plant_follows_its_plan_and_its_q_is_the_q_of_the_applied_path():
    th = draws(12)
    ctrl, plant = th[:10], th[11]
    tau, T_c, T_u = 5.5, 3.0, 4.0
    r, paths, _ = D.design(tau, T_c, T_u, "silicone_flat", ctrl, threads=1, subsets=False)
    ol = D.shear_paths([paths[D._index_of(paths, r["chosen"])]], tau, T_c, T_u)[0]
    out = CL.run_plant(plant, ctrl, tau, T_c, T_u, "silicone_flat", ol, 5, seed=3, threads=1)
    assert [h["t"] for h in out["history"]] == [0.0, 1.0, 2.0]
    # at t = 0 the belief is the prior, so the controller's candidate is the open-loop design itself
    assert out["history"][0]["candidate"] == r["chosen"]["label"] and not out["history"][0]["adopted"]
    assert out["history"][0]["ess"] == pytest.approx(len(ctrl))
    # q of the run equals design.outcomes on the applied path for the plant
    q = D.outcomes(out["shear"][None], plant[None], tau, T_c, "silicone_flat", threads=1)["q"][0, 0]
    assert out["q"] == pytest.approx(q)
    # the oracle is the best member of the family for the plant, so no run can beat it
    assert out["q"] <= CL.oracle(plant, tau, T_c, T_u, "silicone_flat", threads=1)["q"] + 1e-12


def test_without_images_the_belief_never_moves_and_the_run_is_the_same_for_every_plant():
    th = draws(12)
    ctrl = th[:10]
    tau, T_c, T_u = 5.5, 3.0, 4.0
    r, paths, _ = D.design(tau, T_c, T_u, "silicone_flat", ctrl, threads=1, subsets=False)
    ol = D.shear_paths([paths[D._index_of(paths, r["chosen"])]], tau, T_c, T_u)[0]
    a = CL.run_plant(th[10], ctrl, tau, T_c, T_u, "silicone_flat", ol, 5, seed=1, threads=1, measure=False)
    b = CL.run_plant(th[11], ctrl, tau, T_c, T_u, "silicone_flat", ol, 5, seed=2, threads=1, measure=False)
    assert np.array_equal(a["shear"], b["shear"])
    assert all(h["ess"] == pytest.approx(len(ctrl)) for h in a["history"])


def test_a_path_survives_the_round_trip_through_the_compact_description():
    """plan_changes -> the file's six-significant-digit rounding -> shear_from_changes is exact."""
    tau, T_c, T_u = 5.5, 8.0, 24.0
    for p in (D.Path("step"), D.Path("ramp", d=1.5), D.Path("two-level", L=1.4, s=3.5)):
        sh = D.shear_paths([p], tau, T_c, T_u)[0]
        ch = json.loads(json.dumps(D._jsonable(CL.plan_changes(sh, T_c))))     # as written to the file
        assert np.allclose(CL.shear_from_changes(ch, tau, T_c, T_u), sh, atol=1e-5)
    # a composed path (the kind the shrinking horizon builds) too
    mix = np.where(np.arange(len(sh)) * M.DT < 2, 6.0, np.where(np.arange(len(sh)) * M.DT < 5, 0.0, 4.5))
    mix[np.arange(len(sh)) * M.DT >= T_c] = tau
    ch = json.loads(json.dumps(D._jsonable(CL.plan_changes(mix, T_c))))
    assert np.array_equal(CL.shear_from_changes(ch, tau, T_c, T_u), mix)


def test_the_draw_split_holds_the_plants_out_of_the_controller_belief():
    th = draws(12)
    c, p = CL.split_draws(th, n_ctrl=6)
    assert len(c) == len(p) == 6
    assert not any(np.array_equal(x, y) for x in c for y in p)
