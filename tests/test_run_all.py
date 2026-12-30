"""Tests of the pipeline wiring (conditioning/run_all.py): every part calls a function that exists, parts run
in dependency order, a part with a missing input stops, --out redirects every module, and the results folder
holds only what the pipeline writes (and the files checked by candidates/, which the package never imports)."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from conditioning import calibrate as C
from conditioning import closed_loop as CL
from conditioning import design as D
from conditioning import design_checks as DC
from conditioning import device as DV
from conditioning import leaveout_switch as LS
from conditioning import run_all as R
from conditioning import supporting as S

RESULTS = Path(__file__).resolve().parents[1] / "results" / "conditioning"


def test_every_part_calls_a_function_that_exists():
    for p in R.CALIBRATION:
        assert callable(C.STAGES[p])
    for p in R.DESIGN:
        assert callable(D.STAGES[p])
    assert callable(CL.stages) and callable(DV.run)
    assert callable(LS.stage) and callable(DC.stage) and callable(S.stage)
    assert set(R.OUTPUTS) == set(R.PARTS)
    assert set(R.THREADS) <= set(R.PARTS) and set(R.PROCESSES) <= set(R.PARTS)
    # each new part writes the file its module names
    assert R.OUTPUTS["leaveout_switch"] == LS.NAME and R.OUTPUTS["design_checks"] == DC.NAME
    assert R.OUTPUTS["supporting"] == S.NAME


def test_parts_run_in_dependency_order():
    order = {p: i for i, p in enumerate(R.PARTS)}
    assert R.PARTS[0] == "point"
    assert order["profiles"] < order["ensemble"] < order["bounds"]
    for p in ("map", "experiment", "switch", "keys", "loop", "device"):
        assert order["ensemble"] < order[p]
    assert order["map"] < order["robustness"] and order["map"] < order["loop"]
    assert order["experiment"] < order["switch"]
    assert order["ensemble"] < order["leaveout_switch"] and order["leaveout"] < order["leaveout_switch"]
    assert order["map"] < order["design_checks"] and order["experiment"] < order["design_checks"]
    # supporting reads every other results file it quotes, so it runs last
    assert R.PARTS[-1] == "supporting"
    # a selection is run in pipeline order, whatever order it is given in
    assert R.expand(["device", "map", "point"]) == ["point", "map", "device"]
    assert R.expand(["supporting", "design_checks", "leaveout_switch"]) == list(R.CHECKS) + ["supporting"]
    assert R.expand(["design"]) == list(R.DESIGN)
    assert R.expand(["checks"]) == list(R.CHECKS)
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
    for p in ("leaveout_switch", "design_checks", "supporting"):
        assert "ensemble" in R.missing_input(p, tmp_path)
    (tmp_path / "calibration.json").write_text('{"point": {}, "ensemble": {}}')
    assert "leaveout" in R.missing_input("leaveout_switch", tmp_path)
    assert "design_map.json" in R.missing_input("design_checks", tmp_path)
    (tmp_path / "calibration.json").write_text('{"point": {}, "ensemble": {}, "leave_out": {}}')
    assert R.missing_input("leaveout_switch", tmp_path) is None
    assert "'tests'" in R.missing_input("supporting", tmp_path)
    (tmp_path / "calibration.json").write_text('{"point": {}, "ensemble": {}, "leave_out": {}, "residuals": []}')
    (tmp_path / "design_map.json").write_text('{"rows": []}')
    assert "experiment.json" in R.missing_input("design_checks", tmp_path)
    assert "robustness" in R.missing_input("supporting", tmp_path)
    (tmp_path / "design_map.json").write_text('{"rows": [], "robustness": {}}')
    (tmp_path / "experiment.json").write_text('{"differences": {}, "robustness": {}}')
    assert R.missing_input("design_checks", tmp_path) is None
    # supporting needs every file it quotes, in turn
    for name, part in (("bill.json", "bill"), ("switch_experiment.json", "switch"), ("closed_loop.json", "loop"),
                       ("device.json", "device")):
        assert f"part '{part}'" in R.missing_input("supporting", tmp_path)
        (tmp_path / name).write_text("{}")
    assert R.missing_input("supporting", tmp_path) is None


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


def test_the_new_parts_run_their_stage_and_write_their_file(tmp_path, monkeypatch):
    """leaveout_switch, design_checks and supporting run through their module's stage() with run_all's default
    threads and processes and write OUTPUTS[part] into --out (the computations are stubbed, so this is fast)."""
    for mod in (C, D, CL):
        monkeypatch.setattr(mod, "OUT", mod.OUT)
    monkeypatch.setattr(C, "PROCESSES", C.PROCESSES)
    monkeypatch.setenv("CONDITIONING_OUT", "")
    out = R.configure(tmp_path / "res", None)
    calls = {}

    def stub(name):
        def run(log=print, **kw):
            calls[name] = {k: v for k, v in kw.items() if k in ("threads", "processes")}
            for f in ("on_group", "write"):            # partial writes go to the same file
                if kw.get(f):
                    kw[f]({"partial": True})
            return {"part": name}
        return run
    monkeypatch.setattr(LS, "run", stub("leaveout_switch"))
    monkeypatch.setattr(DC, "run", stub("design_checks"))
    monkeypatch.setattr(S, "run", stub("supporting"))
    new = R.CHECKS + ("supporting",)
    for p in new:
        R.run_part(p, log=lambda *a: None)
        assert json.load(open(out / R.OUTPUTS[p])) == {"part": p}
    assert calls == {"leaveout_switch": {"processes": R.PROCESSES["leaveout_switch"]},
                     "design_checks": {"threads": R.THREADS["design_checks"]},
                     "supporting": {"threads": R.THREADS["supporting"], "processes": R.PROCESSES["supporting"]}}
    assert sorted(f.name for f in out.iterdir()) == sorted(R.OUTPUTS[p] for p in new)    # nothing else written


def test_results_folder_holds_only_what_the_pipeline_writes():
    assert R.stale_files(RESULTS) == []
    for name in R.RESULT_FILES:
        assert (RESULTS / name).exists(), name
    # the files run_all does not write are named with the command that checks them, and exist
    assert not set(R.CHECKED_ELSEWHERE) & set(R.RESULT_FILES)
    for name, cmd in R.CHECKED_ELSEWHERE.items():
        assert (RESULTS / name).exists(), name
        assert cmd.startswith("python -m candidates."), cmd


def test_the_package_never_imports_candidates():
    """candidates/ (Supplementary Table S3) stays outside the package: no conditioning module imports it."""
    pkg = Path(R.__file__).resolve().parent
    pat = re.compile(r"^\s*(from|import)\s+(\.\.)?candidates\b", re.M)
    for f in sorted(pkg.glob("*.py")):
        assert not pat.search(f.read_text()), f.name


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
