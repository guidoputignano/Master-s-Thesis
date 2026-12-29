"""Tests of the conditioning package: observations, model, calibration and the bill's variant kernel."""
import json
from pathlib import Path

import numpy as np
import pytest

from conditioning import bill as B
from conditioning import calibrate as C
from conditioning import model as M
from conditioning import observations as O

CAL = Path(__file__).resolve().parents[1] / "results" / "conditioning" / "calibration.json"


def stored():
    if not CAL.exists():
        pytest.skip("results/conditioning/calibration.json not written yet")
    d = json.load(open(CAL))
    return M.theta_vector(d["point"]["theta"]), d


def theta():
    return stored()[0]


def run(segments, surface="silicone_flat", th=None, pp1_from=None):
    pr = O.Protocol("t", tuple(segments), surface, "test", pp1_from=pp1_from)
    return M.run_protocols([pr], theta() if th is None else th)


def test_stored_fit_reproduces_its_chi2():
    th, d = stored()
    assert C.Problem().chi2(th) == pytest.approx(d["point"]["chi2"], abs=0.05)


def test_fractions_are_conserved_and_bounded():
    out = run([(8, 1.4, 1.4), (6, 8, 8), (10, 0.5, 6), (6, 10, 10)])
    tot = out["N"] + out["A"] + out["C"] + out["X"]
    assert np.allclose(tot, 1.0, atol=1e-9)
    for k in ("N", "A", "C", "X", "D", "R"):
        assert out[k].min() >= -1e-12 and out[k].max() <= 1 + 1e-12


@pytest.mark.parametrize("surface", sorted(M.SURFACES))
def test_nothing_changes_without_flow(surface):
    out = run([(24, 0.0, 0.0)], surface=surface)
    for k in ("N", "A", "C", "X", "D", "R", "angle", "ar"):
        assert np.allclose(out[k][:, 0], out[k][0, 0], atol=1e-12)
    assert out["R"][-1, 0] == 1.0 and out["D"][-1, 0] == 0.0


def test_pp1_holds_the_shear_change_at_zero():
    free = run([(8, 8, 8), (6, 1.4, 1.4)])
    pp1 = run([(8, 8, 8), (6, 1.4, 1.4)], pp1_from=7.0)
    k = int(round(7.0 / M.DT))                  # PP1 acts from step k; row k is the state before step k
    assert np.all(pp1["J"][k + 1:, 0] == 0.0)
    assert free["J"][int(round(8.0 / M.DT)) + 1, 0] > 0.0


def test_substep_convergence():
    """chi2 at m = 2 sub-steps is within 1 of m = 32 (less than a one-sigma change for one parameter), no
    prediction moves by more than half its sigma, and the change shrinks as m grows (m = 8 closer than m = 2)."""
    th = theta()
    pb = C.Problem()
    a = pb.predict(th)
    b = C.Problem(m=32).predict(th)
    c8 = C.Problem(m=8).predict(th)
    assert abs(pb.chi2(th) - C.Problem(m=32).chi2(th)) < 1.0
    assert np.max(np.abs(a - b) / pb.s) < 0.5
    assert np.max(np.abs(c8 - b) / pb.s) < np.max(np.abs(a - b) / pb.s)


def test_observations_have_a_positive_sigma_and_a_source():
    for o in O.OBS:
        assert o.sigma > 0 and np.isfinite(o.sigma)
        assert o.sigma == pytest.approx(np.hypot(o.se, o.rho))
        assert o.source.strip() and o.basis.strip()
        assert o.role in ("train", "test")
    assert sum(o.role == "train" for o in O.OBS) == 98


def test_assumed_durations_are_labelled():
    for d in O.ASSUMED_DURATIONS.values():
        assert "not reported in the source; assumption" in d["status"]
        lo, hi = d["range_h"]
        assert lo <= d["value"] <= hi


def test_batch_matches_simulate_one():
    th = theta()
    th2 = th.copy()
    th2[M.IDX["k_a"]] *= 3.0
    paths = np.stack([np.r_[np.full(96, 1.4), np.full(150, 8.0)], np.r_[np.full(48, 4.0), np.full(198, 6.0)]])
    out = M.batch(paths, np.stack([th, th2]), "coc_par", fields=("A", "angle", "R", "ci"), dtype=np.float64)
    for i in range(2):
        for s, t_ in enumerate((th, th2)):
            o = M.simulate_one(paths[i], t_, "coc_par")
            for f in ("A", "angle", "R"):
                assert np.allclose(out[f][i, s], o[f])


def test_bill_variant_kernel_equals_the_model_at_default_flags():
    th = theta()
    pb, vb = C.Problem(), C.get_problem(dict(flags={}))
    assert np.allclose(pb.predict(th), vb.predict(B.extend(th)), atol=1e-12)


def test_space_round_trip():
    th = theta()
    sp = C.Space(M.FIT_NAMES, base=th)
    assert np.allclose(sp.theta(sp.y(th)), th, rtol=1e-12)


def test_rank_rhat_and_ess_on_independent_chains():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 2000))
    assert C.rhat_rank(x) < 1.01
    assert 0.7 * x.size < C.ess_bulk(x) < 1.3 * x.size
    x[0] += 1.0
    assert C.rhat_rank(x) > 1.01


# The selection's optimum (wf3 selection, out_s8.json 'final' 'x'; k_l and k_t there per 8 Pa, here per Pa; tau_x in
# the selected interval 5-6 Pa). The selection's reference kernel gives chi2 123.482806 at m = 2 with the audit's
# rounded Wu retention values (0.63, 0.84); with the native values of observations.py the same point gives 123.550588.
S8 = dict(k_a=6.811691539142973e-06, kappa=999954.208191456, t_p=2.2605389081596097, k_f=0.4904059871924245,
          J_star=4.096418022423668, t_J=3.2001356054963885, k_s=0.38213092869538834, lg_eps=-4.057163429570577,
          theta_A=22.06284428924671, theta_C=80.70751833807196, AR_0=1.8345960259786729, gamma=1.5740624806005472,
          k_l=0.3607300247516007 / 8.0, L=4.76997570436951, Delta_g=2.8168205814337823, k_r=0.13396650446976838,
          k_t=0.07762469148833716 / 8.0, f_coc=0.12223942684424423, D_c=0.3497470680248849, tau_x=5.5)


def test_equations_reproduce_the_selection_reference_kernel():
    pb = C.Problem()
    th = M.theta_vector(S8)
    assert pb.chi2(th) == pytest.approx(123.550588, abs=2e-6)
    y = pb.y.copy()
    i = [k for k, o in enumerate(pb.obs) if o.protocol == "wu21_fig5_flat" and o.quantity == "retention"][0]
    y[i] = 0.63                                         # the audit's rounded value (its sigma 0.0362185)
    s = pb.s.copy()
    s[i] = 0.036218508
    assert float(np.sum(((pb.predict(th) - y) / s) ** 2)) == pytest.approx(123.482806, abs=2e-5)


def test_threshold_and_set_point_time_at_their_lower_bounds():
    """J* = 0 and t_J = 0 are inside the bounds: the kernel must stay finite and conserve the fractions."""
    th = M.theta_vector(S8)
    for ch in (dict(J_star=0.0), dict(t_J=0.0), dict(J_star=0.0, t_J=0.0)):
        t = th.copy()
        for k, v in ch.items():
            t[M.IDX[k]] = v
        out = run([(8, 8, 8), (6, 1.4, 1.4)], th=t)
        tot = out["N"] + out["A"] + out["C"] + out["X"]
        assert np.all(np.isfinite(tot)) and np.allclose(tot, 1.0, atol=1e-9)
    # J* = 0 with t_J > 0: the fast route acts at the drop, so more collapses than at the fitted J*
    t = th.copy()
    t[M.IDX["J_star"]] = 0.0
    a, b = run([(8, 8, 8), (6, 1.4, 1.4)], th=t), run([(8, 8, 8), (6, 1.4, 1.4)], th=th)
    assert a["X"][-1, 0] >= b["X"][-1, 0]


def test_breath_figure_order_factor_from_the_readings():
    assert M.SURFACES["silicone_bf"].order == pytest.approx((45.0 - O.WU_FIG4E["bf"]) / (45.0 - O.WU_FIG4E["flat"]))
