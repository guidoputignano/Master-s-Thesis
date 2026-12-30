"""Tests of the leave-out refits with the switch interval refitted (conditioning/leaveout_switch.py): the groups
name existing training protocols, the weight rule reproduces the full fit's weights, the checks the module relies
on hold, and the stored result is consistent with its own rules. Fast: no fit is run."""
import json
from pathlib import Path

import numpy as np
import pytest

from conditioning import calibrate as C
from conditioning import leaveout_switch as L
from conditioning import model as M
from conditioning import observations as O

RESULTS = Path(__file__).resolve().parents[1] / "results" / "conditioning"


def calibration():
    p = RESULTS / "calibration.json"
    if not p.exists():
        pytest.skip("results/conditioning/calibration.json not written yet")
    return json.load(open(p))


def test_groups_name_existing_training_protocols():
    train = {o.protocol for o in O.OBS if o.role == "train"}
    assert list(L.GROUPS)[:len(C.LEAVE_OUT)] == list(C.LEAVE_OUT)
    for name, protos in L.GROUPS.items():
        assert protos and set(protos) <= train, name
        assert name in L.GROUP_REASONS
    # every flat-COC protocol under flow is in the flat-COC group, and only those
    flat_flow = {n for n, p in O.P.items() if p.surface == "coc_flat" and p.segments[0][1] > 0 and n in train}
    assert set(L.FLAT_COC) == flat_flow and len(L.FLAT_COC) == len(O.ROB_FLOW["coc_flat"]["tau"])
    # the 4-5-6 group: separate protocols at exactly those shears, a subset of the flat-COC group
    assert set(L.FLAT_COC_4_5_6) <= set(L.FLAT_COC)
    assert sorted(O.P[n].segments[0][1] for n in L.FLAT_COC_4_5_6) == [4.0, 5.0, 6.0]
    # the COC gratings stay in
    assert not any(O.P[n].surface in ("coc_par", "coc_perp") for n in L.FLAT_COC)


def test_interval_weights_reproduce_the_full_fit():
    cal = calibration()
    chi2 = {k: v["chi2"] for k, v in cal["point"]["intervals"].items()}
    w = L.interval_weights(chi2, cal["point"]["temperature"])
    ref = cal["ensemble"]["interval_weights"]["weights"]
    assert set(w) == set(ref) == set(L.LABELS)
    for k in w:
        assert w[k] == pytest.approx(ref[k], rel=1e-12, abs=1e-15)
    n = cal["point"]["n"]
    assert L.birge(cal["point"]["chi2"], n) == pytest.approx(cal["point"]["temperature"], rel=1e-12)


def test_static_flat_reference_does_not_depend_on_the_parameters():
    pb = C.Problem(only=["rob14_static_flat"])
    rng = np.random.default_rng(0)
    for _ in range(3):
        th = M.LO + rng.random(len(M.NAMES)) * (np.minimum(M.HI, 50.0) - M.LO)
        assert pb.predict(th)[0] == pytest.approx(45.0, abs=1e-12)


def test_f_coc_enters_only_through_the_flat_coc():
    cal = calibration()
    th = M.theta_vector(cal["point"]["theta"])
    without, full = C.Problem(exclude=list(L.FLAT_COC)), C.Problem()
    c_wo, c_full = [], []
    for f in (1e-3, 0.1, 10.0, 1e3):
        t = th.copy()
        t[M.IDX["f_coc"]] = f
        c_wo.append(without.chi2(t))
        c_full.append(full.chi2(t))
    assert np.ptp(c_wo) < L.F_COC_FLAT_TOL
    assert np.ptp(c_full) > 1.0


def test_equivalent_intervals():
    assert L.equivalent_intervals(L.retained_shears(C.Problem())) == [[lab] for lab in L.LABELS]
    for protos in (L.FLAT_COC, L.FLAT_COC_4_5_6):
        cl = L.equivalent_intervals(L.retained_shears(C.Problem(exclude=list(protos))))
        assert [c for c in cl if len(c) > 1] == [["4-5", "5-6"]]


def test_stored_result_is_consistent():
    p = RESULTS / "leaveout_switch.json"
    if not p.exists():
        pytest.skip("results/conditioning/leaveout_switch.json not written yet")
    d = json.load(open(p))
    for key in ("problem", "full_fit", "groups", "summary", "complete"):
        assert key in d
    assert set(d["problem"]["groups"]) == set(L.GROUPS)
    if d["complete"]:
        assert list(d["groups"]) == list(L.GROUPS)
    n_all = len(C.Problem().y)
    # results are stored to 6 significant digits (design.write): a chi2 below 1000 is off by up to 5e-4, a difference
    # of two by up to 1e-3, which moves a weight by up to 1e-3 / (2 T) relative (T >= 1)
    tol, dc = 1e-5, 1e-3
    for name, g in d["groups"].items():
        assert g["protocols"] == list(L.GROUPS[name])
        assert g["n_left_out"] + g["n_retained"] == n_all
        iv = g["intervals"]
        assert set(iv) == set(L.LABELS)
        chi2 = {k: v["chi2"] for k, v in iv.items()}
        best = min(chi2, key=chi2.get)
        assert chi2[g["best_interval"]] == pytest.approx(chi2[best], rel=tol)
        assert g["temperature"] == pytest.approx(L.birge(g["chi2_best"], g["n_retained"]), rel=tol)
        w = L.interval_weights(chi2, g["temperature"])
        assert sum(g["weights"].values()) == pytest.approx(1.0, abs=1e-5)
        for k in L.LABELS:
            assert g["weights"][k] == pytest.approx(w[k], rel=dc, abs=1e-6)
            assert iv[k]["weight"] == pytest.approx(g["weights"][k], rel=tol)
            assert iv[k]["dchi2"] == pytest.approx(chi2[k] - chi2[best], abs=dc + tol)
            assert iv[k]["left_out_passed"] == (iv[k]["left_out_rms_z"] <= L.PASS_RMS_Z)
            margin = iv[k]["target_full_fit_point"] + L.CONVERGED_TOL - iv[k]["chi2"]
            if abs(margin) > dc:
                assert iv[k]["converged"] == (margin >= 0)
            assert len(iv[k]["left_out_z"]) == g["n_left_out"]
            assert iv[k]["static_flat_prediction"] == pytest.approx(45.0)
        assert g["best_is_5_6"] == ("5-6" in g["best_interval_class"])
        assert g["rms_z_5_6"] == iv["5-6"]["left_out_rms_z"] and g["passed_5_6"] == iv["5-6"]["left_out_passed"]
        assert g["converged_5_6"] == iv["5-6"]["converged"]
