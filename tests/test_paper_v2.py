"""Tests of paper_v2: the dataset and its provenance, the models against closed forms, the fits and scores against the
stored results, and the statements that results/paper_v2/RESULTS.md makes."""
import csv
import json

import numpy as np
import pytest

from conditioning import observations as O
from conditioning.observations import Protocol
from paper_v2 import benchmark as B
from paper_v2 import compare as C
from paper_v2 import data as D
from paper_v2 import fit as F
from paper_v2 import models as L
from paper_v2 import predict as P
from paper_v2 import report, retention


def read(n):
    return json.loads((D.OUT / n).read_text())


@pytest.fixture(scope="module")
def comp():
    return read("comparison.json")


@pytest.fixture(scope="module")
def pb():
    return F.default_problem()


def prot(*seg, pp1=None):
    return Protocol("t", tuple((d, a, a) for d, a in seg), "silicone_flat", "test", pp1_from=pp1)


# ---------------------------------------------------------------- data
def test_dataset_counts_and_roles():
    s = D.silicone()
    assert len(s) == 63 and {o.role for o in s} == {"train"}
    assert [len(D.silicone(quantity=q)) for q in ("angle", "ar", "ci", "retention")] == [41, 20, 1, 1]
    ex = D.excluded()
    assert len(ex) == 39 and sum(o.role == "test" for o in ex) == 4
    assert {O.P[o.protocol].surface for o in ex if o.role == "test"} == {"silicone_bf"}


def test_stored_table_is_current_and_quotes_lines_that_hold_the_reading():
    rows = list(csv.DictReader(open(D.OUT / "silicone_dataset.csv")))
    assert rows == [{k: str(v) for k, v in r.items()} for r in D.table()]
    lines = (D.ROOT / D.SRC).read_text().splitlines()
    for o, r in zip(D.silicone(), rows):
        line = lines[int(r["code_location"].split(":")[1].split(" ")[0]) - 1]
        reading = {"retention": "435.0"}.get(o.quantity, f"{o.value:g}")
        assert reading in line, (r["id"], line)
        assert r["source"] and r["where"] and float(r["sigma"]) > 0 and "doi 10." in r["source"]


def test_source_lines_unchanged_since_quoted_commit():
    import subprocess
    r = subprocess.run(["git", "-C", str(D.ROOT), "show", f"{D.SRC_COMMIT}:{D.SRC}"], capture_output=True, text=True)
    if r.returncode:
        pytest.skip("commit not in this clone")
    assert r.stdout == (D.ROOT / D.SRC).read_text()


# ---------------------------------------------------------------- models
def test_published_switch():
    assert L.OMEGA_ZERO == pytest.approx(2.1, abs=0.05)              # zero crossing printed in the paper
    assert L.delta_eps(1.1) == pytest.approx(0.16, abs=0.01)         # printed anisotropies
    assert L.delta_eps(6.3) == pytest.approx(-0.15, abs=0.01)
    for tau, om in L.PAIRS:
        assert L.OMEGA_PER_PA == pytest.approx(om / tau, rel=5e-3)   # the pairs are printed to two digits
    assert L.TAU_X_PUBLISHED == pytest.approx(2.66, abs=0.01)


def test_parameter_counts():
    assert [L.by_id(m).k for m in ("R1", "S2p", "S2", "X3", "X3+gate", "X3+gate+lagP", "X3+gate+lag")] == [5, 3, 4, 5, 7, 7, 8]


def test_relaxation_closed_form():
    g = L.Grid(prot((5, 1.4), (4, 8)))
    y = L.trajectory(L.S2, [0.3, 20, 80], 5.0, g)
    y5 = 20 + 25 * np.exp(-1.5)
    assert y[g.index(5.0)] == pytest.approx(y5, abs=1e-9)
    assert y[-1] == pytest.approx(80 + (y5 - 80) * np.exp(-1.2), abs=1e-9)


def test_irreversible_closed_form_and_lag():
    g = L.Grid(prot((3, 1.4), (6, 8)))
    k, c, tp = 0.4, 0.3, 1.86
    _, s = L.trajectory(L.X3, [k, c, 20, 80], 5.0, g, states=True)
    a = 1 - np.exp(-k * 3)
    assert s["A"][-1] == pytest.approx(a * np.exp(-c * 6), abs=1e-9)
    assert s["X"][-1] == pytest.approx(a * (1 - np.exp(-c * 6)), abs=1e-9)
    assert s["C"][-1] == pytest.approx((1 - a) * (1 - np.exp(-k * 6)), abs=1e-9)
    _, s = L.trajectory(L.by_id("X3+lagP"), [k, c, 20, 80], 5.0, g, states=True)
    assert s["C"][-1] == pytest.approx((1 - a) * (1 - np.exp(-k * (6 - tp * (1 - np.exp(-6 / tp))))), abs=1e-9)


@pytest.mark.parametrize("mid,x", [("X3+gate+lagP+coop", [0.01, 0.4, 24, 81, 0.03, 270]), ("X3+rev", [0.3, 0.3, 20, 80, 0.2]),
                                   ("X3+auto", [0.3, 0.1, 20, 80, 2.0]), ("X3+ratio", [0.3, 0.3, 20, 80, 0.5])])
def test_fractions_are_a_partition(mid, x):
    _, s = L.trajectory(L.by_id(mid), x, 5.0, L.Grid(prot((6, 1.4), (6, 8), (6, 1.4))), states=True)
    m = np.array([s[q] for q in "NACX"])
    assert m.min() > -1e-9 and np.allclose(m.sum(0), 1)


def test_additions_reduce_to_x3():
    g, x = L.Grid(prot((6, 1.4), (6, 8), (2, 6), (6, 1.4))), [0.3, 0.35, 20, 80]
    y = L.trajectory(L.X3, x, 5.0, g)
    for mid, v in (("X3+lag", 0.0), ("X3+rev", 1e-12), ("X3+auto", 1e-12), ("X3+gate", 0.35), ("X3+ratio", 1.0), ("X3+coop", 1e-12)):
        assert np.allclose(L.trajectory(L.by_id(mid), x + [v], 5.0, g), y, atol=1e-6), mid


def test_pp1_freezes_and_gate_uses_step_size():
    g = L.Grid(prot((8, 8), (6, 1.4), pp1=7.0))
    for m, x in ((L.S2, [0.3, 20, 80]), (L.X3, [0.3, 0.3, 20, 80])):
        y = L.trajectory(m, x, 5.0, g)
        assert np.ptp(y[g.index(7.0):]) == 0
    m, x = L.by_id("X3+gate"), [0.5, 1.0, 20, 80, 1e-5]
    fast = L.trajectory(m, x, 5.0, L.Grid(prot((8, 8), (6, 1.4))))
    slow = L.trajectory(m, x, 5.0, L.Grid(prot((8, 8), (2, 6), (2, 4), (6, 1.4))))
    assert fast[-1] < 46 < 70 < slow[-1]


def test_step_switch_cannot_resolve_inside_an_interval(pb):
    x = [0.3, 0.3, 20, 80]
    for a, b in L.INTERVALS:
        u, v = (pb.predict(L.X3, x, a + f * (b - a)) for f in (0.1, 0.9))
        assert np.array_equal(u, v)


def test_time_step_convergence(comp):
    """X3 is exact at any step. Cooperative ordering is not; the limit is the 0.5 of candidates/README.md."""
    fine = F.Problem(D.AngleData(), sub=20)
    for m, tol in (("X3", 1e-4), (comp["selected"], 0.5)):
        b = comp["models"][m]["best"]
        c = float(np.sum(fine.z(L.by_id(m), F.vec(L.by_id(m), b), b["tau_x"]) ** 2))
        assert c == pytest.approx(b["chi2"], abs=tol)


# ---------------------------------------------------------------- fits and comparison
def test_refits_reproduce_stored_optima(pb, comp):
    for m in ("R1", "S2p", "S2", "X3", comp["selected"]):
        f = F.fit(pb, L.by_id(m), n_starts=8, seed=5)                # other starts than the stored run
        for q, v in comp["models"][m]["intervals"].items():
            assert f["intervals"][q]["chi2"] == pytest.approx(v["chi2"], abs=0.01), (m, q)


def test_criteria_and_shared_data(comp):
    for m, v in comp["models"].items():
        assert v["n"] == 41
        assert v["AIC"] == pytest.approx(v["chi2"] + 2 * v["k"], abs=1e-4)
        assert v["BIC"] == pytest.approx(v["chi2"] + v["k"] * np.log(41), abs=1e-4)
        assert sum(v["chi2_by_protocol"].values()) == pytest.approx(v["chi2"], abs=1e-3)
        assert list(v["leave_out"]["folds"]) == list(C.FOLDS)
    assert sorted(C.FOLDS.values()) == D.AngleData().names


def test_a_fold_is_refitted_with_its_switch_and_scored_on_the_left_out_protocol(comp):
    p = C.FOLDS["Wu drop"]
    kept, left = D.AngleData(exclude=[p]), D.AngleData(exclude=[n for n in D.AngleData().names if n != p])
    assert p not in kept.names and left.names == [p] and kept.n + left.n == 41
    f = F.fit(F.Problem(kept), L.X3, 8, 3)
    assert set(f["intervals"]) == set(C.LABS)
    s = C.score_fold(L.X3, f, F.Problem(kept), F.Problem(left))
    assert s["rms_z"] == pytest.approx(comp["models"]["X3"]["leave_out"]["folds"]["Wu drop"]["rms_z"], abs=0.01)


def test_idle_parameters_are_flagged_not_scored_as_forecasts(comp):
    g = "gradual drop"
    assert comp["models"]["R1"]["leave_out"]["folds"][g]["unidentified"] == ["y_4", "y_6"]
    assert comp["models"][comp["selected"]]["leave_out"]["folds"][g]["unidentified"] == ["c_slow"]
    assert comp["models"]["X3"]["leave_out"]["folds"][g]["kind"] == "forecast"
    assert len(comp["models"]["X3"]["leave_out"]["folds"][g]["tied_intervals"]) == 3


def test_profile_weights():
    w = F.profile_weights({"1.4-4": 5.0, "4-6": 5.0, "6-8": 5.0})
    assert w["1.4-4"] == pytest.approx(2.6 / 6.6) and sum(w.values()) == pytest.approx(1)
    w = F.profile_weights({"1.4-4": 0.0, "4-6": 2.0, "6-8": 200.0})
    assert w["4-6"] / w["1.4-4"] == pytest.approx(2 / 2.6 * np.exp(-1)) and w["6-8"] < 1e-20


# ---------------------------------------------------------------- benchmark
def test_benchmark_is_frozen_and_reproduced(comp):
    z = B.frozen_score()
    cal = B.stored()
    assert z["chi2_by_quantity"]["angle"] == pytest.approx(comp["benchmark_frozen"]["chi2_by_quantity"]["angle"], rel=1e-6)
    per = cal["chi2_by_protocol"]
    assert z["chi2_silicone_63"] == pytest.approx(sum(per[n] for n in D.AngleData().names), rel=1e-5)
    assert z["comparable"] is False and "AIC" not in z


# ---------------------------------------------------------------- predictions, retention
def test_branches_are_kept_apart(comp):
    p = read("predictions.json")
    assert p["status"].startswith("SIMULATIONS")
    assert p["models"]["R1"]["sustained_4.5"]["defined"] is False
    for m in ("S2", "X3", comp["selected"]):
        br = p["models"][m]["sustained_4.5"]["branches"]
        assert set(br) == {"along", "across"}
        for t in ("8 h", "16 h"):
            assert br["along"][t]["hi95"] < 45 < br["across"][t]["lo95"]
            assert all(v[t]["lo95"] <= v[t]["fit"] <= v[t]["hi95"] for v in br.values())
        for w in ("profile_weight_T1", "profile_weight_birge", "width_only"):
            assert br["along"][w] + br["across"][w] == pytest.approx(1)
    assert set(p["models"]["S2p"]["sustained_4.5"]["branches"]) == {"across"}


def test_point_predictions_reproduce(comp):
    p = read("predictions.json")["models"]
    for m in ("X3", comp["selected"]):
        mod, f = L.by_id(m), comp["models"][m]["best"]
        x = F.vec(mod, f)
        assert P.outcome(mod, x, f["tau_x"], P.PREDROP, [13.0])[0] == pytest.approx(p[m]["pre_drop_13h"]["fit"], abs=1e-4)
        assert P.outcome(mod, x, 2.7, P.SUSTAINED, [8.0])[0] == pytest.approx(p[m]["sustained_4.5"]["branches"]["across"]["8 h"]["fit"], abs=1e-4)


def test_retention_ridge_and_pre_drop():
    r = retention.results()
    loss = r["decave"]["product"]
    e, k = retention.ridge(loss)
    assert np.allclose(e * (1 - np.exp(-12 * k)), loss)
    assert r["pre_drop_13h"]["retention"] == pytest.approx(435 / 688)
    for t in (8.0, 16.0):
        lo, hi = retention.at_8pa(loss, t)
        v = 1 - e * (1 - np.exp(-k * t))
        assert lo - 1e-9 <= v.min() and v.max() <= hi + 1e-9
    assert json.loads(json.dumps(r["measured"]["connectivity"]["value"])) == 0.59


# ---------------------------------------------------------------- statements of RESULTS.md
def test_statements_of_results_md(comp):
    M, sel, s = comp["models"], comp["selected"], read("sensitivity.json")
    assert sel == "X3+gate+lagP+coop" and comp["steps"] == ["X3+gate", "X3+gate+lagP", sel]
    nested = comp["selection_in_folds"]
    assert all(v["dBIC_X3_minus_S2"] < -C.BIC_DEMAND for v in nested.values())             # demanded in every fold
    assert "gate" not in nested["gradual drop"]["selected"]                                 # the gate rests on the trace
    assert nested["sustained 8 Pa"]["selected"] == "X3+gate"                                # lag, cooperativity on 8 Pa
    x3 = M["X3"]["leave_out"]["pooled"]
    n = comp["nested_leave_out"]["pooled"]
    assert n["seven"]["rms_z"] > x3["seven"]["rms_z"] and n["six_without_gradual"]["rms_z"] > x3["six_without_gradual"]["rms_z"]
    assert x3["seven"]["passed"] == 4
    p = read("predictions.json")
    for br, lo, hi in (("along", 22, 27), ("across", 79, 82)):                                # '22 to 27 or 79 to 82 deg at 8 h'
        v = [m["sustained_4.5"]["branches"][br]["8 h"]["fit"] for m in p["models"].values() if br in m["sustained_4.5"].get("branches", {})]
        assert lo <= round(min(v)) and round(max(v)) <= hi
    assert round(p["benchmark_frozen"]["outcomes"]["sustained 4.5 Pa, 8 h"]["angle"]["median"]) == 22
    assert 0 < M[sel]["BIC"] - M[B.LABEL]["BIC"] < C.BIC_DEMAND
    assert max(M[sel]["switch_profile"]["dchi2"].values()) < 3.84                           # the switch is not located
    assert max(v for m in s["without the live trace"]["models"].values() for v in m.get("dchi2", {"": 0}).values()) < 1e-4
    order = lambda row: [m for m in sorted(row["models"], key=lambda m: row["models"][m]["BIC"]) if m not in ("R1", "S2p", "S2")]
    for name, row in s.items():
        if name not in ("without the live trace", "trace n_eff 6.84 (3.18 used)"):
            assert row["selected"] == sel and order(row) == order(s["main"]), name
    assert "gate" not in s["without the live trace"]["selected"]
    assert len({round(M[m]["chi2"], 2) for m in ("R1", "S2p", "S2")}) == 1


def test_statements_corrected_after_the_reproduction(comp):
    """The statements that results/paper_v2/REPRODUCTION.md found wrong or too strong, each held to the stored fits."""
    M, sel, p = comp["models"], comp["selected"], read("predictions.json")
    fx, txt = report.facts(comp, p), (D.OUT / "RESULTS.md").read_text()
    # R1, S2p and S2 are the same curves: two levels, with the change between 1.4 and 4 Pa
    r1, s2p, s2 = (M[m]["best"] for m in ("R1", "S2p", "S2"))
    assert r1["x"]["y_1.4"] == pytest.approx(20.525364, abs=1e-4) and "y_1.4" not in r1["at_bound"]
    assert all(r1["x"][y] == L.PARAMS["theta_C"][1] == 90 and y in r1["at_bound"] for y in ("y_4", "y_6", "y_8"))
    for b in (s2p, s2):
        assert [b["x"][q] for q in ("k", "theta_A", "theta_C")] == pytest.approx([r1["x"][q] for q in ("k", "y_1.4", "y_8")], rel=1e-5)
        assert 1.4 < b["tau_x"] < 4
    assert "all run to 90" not in txt and "20.5 deg" in txt
    # X3-ext is what the rule selected, not the lowest BIC tried
    nx = fx["next"]
    assert nx["model"] == sel + "+auto" and nx["BIC"] < M[sel]["BIC"] and -C.BIC_DEMAND < nx["dBIC"] < 0
    assert nx["BIC"] - M[sel]["BIC"] == pytest.approx(nx["dBIC"], abs=1e-4)
    assert nx["BIC"] > M[B.LABEL]["BIC"]                                                    # 'does not beat' still holds
    assert "best-fitting" not in txt and "not the lowest BIC" in txt and f"{nx['BIC']:.2f}" in txt
    assert fx["next_rev"]["chi2"] < M[sel]["chi2"] and fx["next_rev"]["dBIC"] > 0             # re-ordering: fits closer, not worth its k
    # the current model loses junctions before the drop only
    out = p["benchmark_frozen"]["outcomes"]
    assert out["pre-drop 13 h"]["ci"] == out["after the drop, 20 h"]["ci"]
    # angles at 13 h: X3-ext overlaps every other model, three ladder models end just below the current one
    assert not any(sel in q for q in fx["apart_13h"])
    assert [a for a, b in fx["apart_13h"] if b == "frozen"] == ["X3", "X3+gate", "X3+gate+lagP"]
    assert {b for a, b in fx["apart_13h"]} == {"R1", "S2p", "S2", "frozen"}
    for bad in ("demanded", "would contradict a step switch", "at the drop and contradict", "Every number is read"):
        assert bad not in txt, bad
    assert "does not prove irreversible disorder" in txt and "interval is too narrow" in txt


def test_results_md_is_current(comp):
    txt = report.results(comp, read("sensitivity.json"), read("predictions.json"), read("retention.json"))
    assert (D.OUT / "RESULTS.md").read_text() == txt
    for f in ("fig1_fits", "fig2_comparison", "fig3_switch_profile", "fig4_predictions"):
        assert (D.OUT / "figures" / f"{f}.pdf").exists() and (D.OUT / "figures" / f"{f}.png").exists()
    readme = (D.OUT / "README.md").read_text()
    for f in D.OUT.iterdir():
        assert f.name == "README.md" or f.name in readme or f.is_dir(), f.name
