"""Forward check of Supplementary Table S3 (candidates/): every row's stored optimum reproduces the table's chi2 of
the 98 training values and held-out rms z within a relative 1e-6, and the footing differs from the package's
current observations in the three documented values only."""
import json
from pathlib import Path

import numpy as np
import pytest

from candidates import check
from candidates import footing as F
from candidates import rows as R

TABLE = Path(__file__).resolve().parents[1] / "results" / "conditioning" / "candidates.json"


@pytest.fixture(scope="module")
def table():
    if not TABLE.exists():
        pytest.skip("results/conditioning/candidates.json not present")
    return json.load(open(TABLE))


def test_table_rows_and_criteria(table):
    ids = [r["id"] for r in table["rows"]]
    assert tuple(ids) == R.IDS
    for r in table["rows"]:
        assert "x" in r, r["id"]
        assert r["k"] == R.K[r["id"]]
        assert r["numerics"]["m"] == R.M_C[r["id"]]
        assert r["BIC"] == pytest.approx(r["chi2"] + r["k"] * F.LN98, rel=1e-12)
        assert r["AIC"] == pytest.approx(r["chi2"] + 2 * r["k"], rel=1e-12)


@pytest.mark.parametrize("rid", R.IDS)
def test_forward_check(table, rid):
    res = check.run([rid], table=table)[0]
    assert res["n_train"] == 98 and res["n_test"] == 4
    assert res["k"] == res["k_table"]
    assert res["rel_chi2"] < check.RTOL, (res["chi2"], res["chi2_table"])
    assert res["rel_rms"] < check.RTOL, (res["rms"], res["rms_table"])
    assert res["rel_z_max"] < check.RTOL


def test_knife_edge_and_thresholds(table):
    for res in check.run(table=table, knife_scan=True):
        assert res["ok"], res["id"]
        assert res["knife"]["rel"] < check.RTOL, (res["id"], res["knife"])
        if "thresholds" in res:
            assert res["thresholds"]["same_as_table"], res["id"]


def test_footing_differs_in_three_values_only():
    a, b = F.Data("train", "table"), F.Data("train", "current")
    d = np.nonzero((a.y != b.y) | (a.s != b.s))[0]
    assert [(a.obs[i].protocol, a.q[i]) for i in d] == [("wu21_fig5_flat", "retention")]
    assert a.y[d[0]] == 0.63
    for arr in ("k", "j", "shear", "pp1", "bias", "preorder", "order", "grat", "coc"):
        assert np.array_equal(getattr(a, arr), getattr(b, arr)), arr
    ta, tb = F.Data("test", "table"), F.Data("test", "current")
    d = np.nonzero((ta.y != tb.y) | (ta.s != tb.s))[0]
    assert [(ta.obs[i].protocol, ta.q[i]) for i in d] == [("wu21_fig5_bf", "retention")]
    assert ta.y[d[0]] == 0.84
    assert ta.order.tolist() == [F.TABLE_BF_ORDER] and tb.order[0] != F.TABLE_BF_ORDER


def test_compare_detects_a_change(table, tmp_path):
    stripped = check.strip_added(table)
    p = tmp_path / "t.json"
    p.write_text(json.dumps(stripped))
    assert check.compare(p, table) == []
    stripped["rows"][3]["chi2"] += 1e-9
    p.write_text(json.dumps(stripped))
    assert [d[0] for d in check.compare(p, table)] == ["/rows[3]/chi2"]


def test_trace_neff_of_rows_f_and_e1_is_stored(table):
    """The live-trace r1 and n_eff at rows f and e1 (Supplementary Note S1) are reproduced from the stored optima."""
    stored = json.load(open(check.TRACE_NEFF))
    fresh = check.trace_neff(table=table)
    for rid in ("f", "e1"):
        for key in ("r1", "n_eff"):
            assert abs(fresh["rows"][rid][key] - stored["rows"][rid][key]) < 1e-6, (rid, key)
    assert stored["used"] == fresh["used"] and stored["alternative"] == fresh["alternative"]
