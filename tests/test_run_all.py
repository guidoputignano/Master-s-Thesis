"""Tests of the pipeline wiring (conditioning/run_all.py): every part calls a function that exists, parts run
in dependency order, a part with a missing input stops, --out redirects every module, and the results folder
holds only what the pipeline writes."""
from pathlib import Path

import numpy as np
import pytest

from conditioning import calibrate as C
from conditioning import closed_loop as CL
from conditioning import design as D
from conditioning import device as DV
from conditioning import run_all as R

RESULTS = Path(__file__).resolve().parents[1] / "results" / "conditioning"


def test_every_part_calls_a_function_that_exists():
    for p in R.CALIBRATION:
        assert callable(C.STAGES[p])
    for p in R.DESIGN:
        assert callable(D.STAGES[p])
    assert callable(CL.stages) and callable(DV.run)
    assert set(R.OUTPUTS) == set(R.PARTS)


def test_parts_run_in_dependency_order():
    order = {p: i for i, p in enumerate(R.PARTS)}
    assert R.PARTS[0] == "point"
    assert order["profiles"] < order["ensemble"] < order["bounds"]
    for p in ("map", "experiment", "switch", "keys", "loop", "device"):
        assert order["ensemble"] < order[p]
    assert order["map"] < order["robustness"] and order["map"] < order["loop"]
    assert order["experiment"] < order["switch"]
    # a selection is run in pipeline order, whatever order it is given in
    assert R.expand(["device", "map", "point"]) == ["point", "map", "device"]
    assert R.expand(["design"]) == list(R.DESIGN)
    with pytest.raises(SystemExit):
        R.expand(["scenarios"])


def test_list_runs_nothing(capsys):
    assert R.main(["--list", "--parts", "calibration"]) == list(R.CALIBRATION)
    assert "calibration.json" in capsys.readouterr().out


def test_a_part_with_a_missing_input_stops(tmp_path):
    assert R.missing_input("point", tmp_path) is None
    for p in R.PARTS[1:]:
        assert R.missing_input(p, tmp_path) is not None
    (tmp_path / "calibration.json").write_text('{"point": {}}')
    assert R.missing_input("bill", tmp_path) is None
    assert "profiles" in R.missing_input("ensemble", tmp_path)
    assert "ensemble" in R.missing_input("map", tmp_path)


def test_out_redirects_every_module(tmp_path, monkeypatch):
    for mod in (C, D, CL):
        monkeypatch.setattr(mod, "OUT", mod.OUT)
    monkeypatch.setattr(C, "PROCESSES", C.PROCESSES)
    monkeypatch.setenv("CONDITIONING_OUT", "")
    out = R.configure(tmp_path / "res", 2)
    assert out.is_dir()
    assert C.OUT == D.OUT == CL.OUT == out
    assert C.PROCESSES == 2
    D.write("x.json", {"a": np.float64(1.0)})
    C._write("y.json", {"b": 2})
    assert sorted(p.name for p in out.iterdir()) == ["x.json", "y.json"]       # no temporary file left behind


def test_results_folder_holds_only_what_the_pipeline_writes():
    assert R.stale_files(RESULTS) == []
    for name in R.RESULT_FILES:
        assert (RESULTS / name).exists(), name


def test_profile_side_status_names_the_k_f_search_limit():
    kf_hi = 24.0

    def row(d, kf):
        th = np.zeros(len(C.M.NAMES))
        th[C.M.IDX["k_f"]] = kf
        return dict(dchi2=d, theta=list(th))
    assert C._side_status("t_J", [row(1.0, 1.0)], kf_hi) == "open"
    assert C._side_status("t_J", [row(5.0, 1.0), row(9.0, 24.0)], kf_hi) == "closed"
    assert C._side_status("t_J", [row(5.0, 24.0), row(9.0, 24.0)], kf_hi).startswith("limited by the k_f search limit")
    assert C._side_status("k_f", [row(5.0, 24.0)], kf_hi) == "closed"


def test_every_search_limit_near_the_posterior_is_checked():
    """The stored bound checks cover every bound with posterior states within 10 % of its range: physical bounds are
    named as such, search limits carry the mirror estimate and (on a likelihood ridge) the wide-bound run."""
    import json
    bc = json.load(open(RESULTS / "calibration.json"))["ensemble"]["bound_checks"]
    near = bc["posterior_mass_within_10pct_of_each_bound"]
    for key, frac in near.items():
        if frac == 0.0:
            continue
        c = bc["checks"][key]
        n = key.split()[0]
        if c["bound_reason"].startswith(C.PHYSICAL_REASONS):
            assert c["check"].startswith("physical bound")
            continue
        assert c["n_states_mirrored"] > 0 and "flat_across_bound" in c, key
        if n in C.PROFILE_RIDGES:
            assert isinstance(c["wide_bound_run"], dict) and c["wide_bound_run"]["converged"], key
