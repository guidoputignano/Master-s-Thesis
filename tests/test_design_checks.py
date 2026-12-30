"""Tests of conditioning.design_checks: the variant kernel against the baseline kernel and the model's records, the
order of the variants, the mixture weights, the weighted choice and the stored checks (fast: a few paths, short use
window)."""
import json
from pathlib import Path

import numpy as np
import pytest

from conditioning import design as D
from conditioning import design_checks as DC
from conditioning import model as M

RES = Path(__file__).resolve().parents[1] / "results" / "conditioning"
CAL = RES / "calibration.json"


def _cal():
    if not CAL.exists():
        pytest.skip("results/conditioning/calibration.json not written yet")
    return json.load(open(CAL))


def _sets(n=None):
    """Posterior draws (the first n, or all) followed by the three point-fit sets of the 1.4-4 Pa interval."""
    cal = _cal()
    th = np.array(cal["ensemble"]["draws"], float)
    th = th if n is None else th[:n]
    return np.concatenate([th, np.array(list(D.interval_fit_sets("1.4-4", cal).values()))])


def _paths(tau, T_c):
    fam = D.family(tau, T_c)
    ramps = [p for p in fam if p.kind == "ramp"]
    return [fam[0], ramps[0], ramps[-1], D.Path("two-level", L=0.0, s=T_c / 2), D.Path("two-level", L=1.4, s=1.0),
            D.Path("two-level", L=6.0 if tau != 6.0 else 6.5, s=T_c)]


@pytest.mark.parametrize("tau", [5.5, 8.0])
def test_V0_equals_the_baseline_kernel_exactly(tau):
    th = _sets()
    T_c, T_u = 8.0, 4.0
    sh = D.shear_paths(_paths(tau, T_c), tau, T_c, T_u)
    q = DC.variant_outcomes(sh, th, tau, T_c, threads=1)
    qb = D.outcomes(sh, th, tau, T_c, threads=1)["q"]
    assert q.shape == qb.shape + (len(DC.VARIANTS),)
    assert np.array_equal(q[:, :, 0], qb)


def test_variants_equal_their_definitions_on_the_records():
    tau, T_c, T_u = 5.5, 8.0, 4.0
    th = _sets(12)
    sh = D.shear_paths(_paths(tau, T_c), tau, T_c, T_u)
    q = DC.variant_outcomes(sh, th, tau, T_c, threads=1)
    k0 = int(round(T_c / M.DT))
    o = M.batch(sh, th, "silicone_flat", None, np.arange(k0, sh.shape[1] + 1), ("A", "C", "D", "R"), M.M_SUB,
                np.float64, 1)
    ac = D.across(tau, th)[None, :, None]
    assert ac.any() and not ac.all()                       # both branches present at 5.5 Pa
    F = np.where(ac, o["C"], o["A"])
    RD = o["R"] * (1.0 - o["D"])
    Q = RD * F
    nr = Q.shape[2]
    expect = [Q.min(axis=2),
              (Q.sum(axis=2) - 0.5 * (Q[..., 0] + Q[..., -1])) / (nr - 1),      # trapezoidal time mean
              Q[..., -1],
              (RD * (o["A"] + o["C"])).min(axis=2),
              RD.min(axis=2)]
    for v, e in enumerate(expect):
        assert np.allclose(q[:, :, v], e, atol=1e-12, rtol=0), DC.VARIANTS[v]


@pytest.mark.parametrize("tau", [6.0, 8.0])
def test_no_variant_is_below_V0_and_V4_is_not_below_V3(tau):
    T_c, T_u = 8.0, 8.0
    th = _sets(40)
    sh = D.shear_paths(_paths(tau, T_c), tau, T_c, T_u)
    q = DC.variant_outcomes(sh, th, tau, T_c, threads=1)
    for v in range(1, len(DC.VARIANTS)):
        assert np.all(q[:, :, v] >= q[:, :, 0] - 1e-12), DC.VARIANTS[v]
    assert np.all(q[:, :, 4] >= q[:, :, 3] - 1e-12)          # A + C <= 1
    assert np.all((q >= -1e-12) & (q <= 1 + 1e-12))


def test_mixture_weights():
    cal = _cal()
    iw = cal["ensemble"]["interval_weights"]["weights"]
    sel = cal["point"]["interval"]
    sets = DC.other_interval_sets(cal)
    assert list(sets) == ["1.4-4", "4-5", "6-8"] and all(len(s) == 3 for s in sets.values())
    assert list(sets["1.4-4"]) == [1.45, 2.7, 3.95]
    nd = 400
    w2 = DC.mixture_weights("two_intervals", nd, sets, iw, sel)
    assert w2.sum() == pytest.approx(1.0)
    assert w2[:nd].sum() == pytest.approx(1.0 - iw["1.4-4"])
    assert np.allclose(w2[nd:nd + 3], iw["1.4-4"] / 3) and np.all(w2[nd + 3:] == 0)
    wa = DC.mixture_weights("all_intervals", nd, sets, iw, sel)
    tot = sum(iw.values())
    assert wa.sum() == pytest.approx(1.0)
    assert wa[:nd].sum() == pytest.approx(iw[sel] / tot)
    for k, lab in enumerate(sets):
        assert wa[nd + 3 * k:nd + 3 * k + 3].sum() == pytest.approx(iw[lab] / tot)


def test_choice_follows_the_one_se_rule_with_and_without_weights():
    rng = np.random.default_rng(1)
    fam = [D.Path("step"), D.Path("ramp", d=1.0), D.Path("two-level", L=6.0, s=8.0)]
    kinds = np.array([p.kind for p in fam])
    base = rng.uniform(0.2, 0.6, 50)
    q = np.stack([base, base - 0.02, base + 0.1 + 0.01 * rng.normal(size=50)])
    r, i = DC.choice(q, kinds, fam, 8.0, 8.0, i_ref=0)
    ref = D.one_se(q, kinds)
    assert i == ref["chosen"] == 2
    assert r["chosen"]["J"] == pytest.approx(q[2].mean())
    assert r["step"]["one_se"]["SE"] == pytest.approx(ref["per_kind"]["step"]["SE"])
    assert r["gain_over_step"]["mean"] == pytest.approx(np.mean(q[2] - q[0]))
    assert r["gain_over_step"]["SE"] == pytest.approx(np.std(q[2] - q[0]) / np.sqrt(50))
    assert r["differs_from_V0"] and r["V0_choice"]["loses_more_than_one_SE"]
    w = rng.uniform(0.5, 2.0, 50)
    rw, iw_ = DC.choice(q, kinds, fam, 8.0, 8.0, weights=w)
    assert rw["chosen"]["J"] == pytest.approx(q[iw_] @ (w / w.sum()))
    assert rw["M_eff"] == pytest.approx(1.0 / np.sum((w / w.sum()) ** 2))


def test_stored_checks_reproduce_the_map_and_keep_the_order_of_the_variants():
    p = RES / DC.NAME
    if not p.exists():
        pytest.skip("design_checks.json not written yet")
    d = json.load(open(p))
    s = d["summary"]
    assert s["baseline_reproduced"] and s["kernel_exactly_equal"]
    assert all(r["found"] and r["identical"] for r in d["baseline_check"]["rows"])
    assert set(d["problem"]["variants"]) == set(DC.VARIANTS)
    for r in d["check_A"]["rows"]:
        b0 = r["variants"]["V0"]["best_overall"]["J"]
        for v in DC.VARIANTS[1:]:
            assert r["variants"][v]["best_overall"]["J"] >= b0 - 1e-5, (r["T_c"], r["target"], v)
