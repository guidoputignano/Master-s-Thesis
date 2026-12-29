"""Reproduce every conditioning result (all of them simulations of the model) from the published data.

    python -m conditioning.run_all [--parts PART ...] [--out DIR] [--processes N] [--threads N] [--list]

Parts, in the order they run (default: all). Each part reads only what the parts before it wrote.

  part         what                                                         writes (in --out)
  -----------  -----------------------------------------------------------  -------------------------------
  point        point fit over the tau_x intervals (starts a new file)       calibration.json
  tests        residuals, chi2 by protocol, sub-steps, P7, held-out         calibration.json
  ridge        kappa ridge                                                  calibration.json
  profiles     1-D refit profiles (with the t_J and k_f extensions)        profiles.json
  ensemble     posterior ensemble, 400 draws                                calibration.json, _work/
  bounds       bound checks of the ensemble (mirror estimate, wide-bound    calibration.json
               sampler run, k_f t_J ridge check)
  leaveout     leave-out refits                                             calibration.json
  bill         removals, form changes and additions                         bill.json
  sensitivity  assumed durations, trace n_eff, full covariance              sensitivity.json
  map          design map (flat silicone; COC flat and gratings)            design_map.json
  robustness   grid refinement and use window of the map                    design_map.json
  experiment   the 8-Pa experiment                                          experiment.json
  switch       the switch-placing experiment (constant shear from static    switch_experiment.json
               culture), and the repeats the 8-Pa contrasts need
  keys         key claims K1-K4                                             keys.json
  loop         shrinking-horizon control against held-out plants           closed_loop.json
  device       HVAD inflow cannula (Ghodrati 2020 bands)                    device.json

Groups: `calibration` (point ... sensitivity), `design` (map robustness experiment switch keys), `all`.
What each part needs: tests, ridge, profiles, leaveout, bill and sensitivity the point; ensemble the
profiles; bounds the ensemble's chains (--out/_work, git-ignored); map, experiment, switch, keys, loop and
device the ensemble draws; robustness and loop design_map.json; switch experiment.json. A part whose input
is missing stops with a message. Parts can run in separate processes once their inputs exist, for example
`--parts leaveout bill sensitivity` alongside `--parts map robustness loop`.

--processes  worker processes of the calibration fits and samplers (default 3)
--threads    numba threads of the design, closed-loop and device evaluations (default 3, 2 and 1)
Neither changes a result: every fit, chain and (path, draw) pair is an independent job, collected in order.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "conditioning"
CALIBRATION = ("point", "tests", "ridge", "profiles", "ensemble", "bounds", "leaveout", "bill", "sensitivity")
DESIGN = ("map", "robustness", "experiment", "switch", "keys")
PARTS = CALIBRATION + DESIGN + ("loop", "device")
GROUPS = {"calibration": CALIBRATION, "design": DESIGN, "all": PARTS}
OUTPUTS = {"point": "calibration.json", "tests": "calibration.json", "ridge": "calibration.json",
           "profiles": "profiles.json", "ensemble": "calibration.json", "bounds": "calibration.json",
           "leaveout": "calibration.json", "bill": "bill.json", "sensitivity": "sensitivity.json",
           "map": "design_map.json", "robustness": "design_map.json", "experiment": "experiment.json",
           "switch": "switch_experiment.json", "keys": "keys.json", "loop": "closed_loop.json",
           "device": "device.json"}
# every file the pipeline writes; anything else in the results folder (other than README.md) is not produced by it
RESULT_FILES = tuple(sorted(set(OUTPUTS.values())))
THREADS = {"map": 3, "robustness": 3, "experiment": 3, "switch": 3, "keys": 3, "loop": 2, "device": 1}


def _has(out, name, *keys):
    p = Path(out) / name
    if not p.exists():
        return False
    if not keys:
        return True
    d = json.load(open(p))
    return all(k in d for k in keys)


def missing_input(part, out):
    """The input a part needs and does not find in `out` (None if it has everything)."""
    if part == "point":
        return None
    if not _has(out, "calibration.json", "point"):
        return "calibration.json with the point fit (part 'point')"
    if part == "ensemble" and not _has(out, "profiles.json"):
        return "profiles.json (part 'profiles')"
    if part == "bounds":
        w = Path(os.environ.get("CONDITIONING_WORK") or Path(out) / "_work") / "ensemble_chains.npz"
        if not w.exists() or not _has(out, "calibration.json", "ensemble"):
            return f"the ensemble and its chains {w} (part 'ensemble')"
    if part in ("map", "robustness", "experiment", "switch", "keys", "loop", "device") and \
            not _has(out, "calibration.json", "ensemble"):
        return "calibration.json with the ensemble draws (part 'ensemble')"
    if part in ("robustness", "loop") and not _has(out, "design_map.json"):
        return "design_map.json (part 'map')"
    if part == "switch" and not _has(out, "experiment.json", "differences"):
        return "experiment.json (part 'experiment')"
    return None


def stale_files(out):
    """Files in the results folder that the pipeline does not write (README.md and _work/ excepted)."""
    out = Path(out)
    return sorted(p.name for p in out.iterdir()
                  if p.name not in RESULT_FILES + ("README.md", "_work") and not p.name.endswith(".tmp"))


def expand(parts):
    sel = set()
    for p in parts:
        if p in GROUPS:
            sel.update(GROUPS[p])
        elif p in PARTS:
            sel.add(p)
        else:
            raise SystemExit(f"unknown part {p!r}; parts: {' '.join(PARTS)}; groups: {' '.join(GROUPS)}")
    return [p for p in PARTS if p in sel]


def configure(out, processes):
    """Point every module at `out` (also for worker processes) and set the calibration's worker count."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CONDITIONING_OUT"] = str(out)
    from . import calibrate as C
    from . import closed_loop as CL
    from . import design as D
    C.OUT = D.OUT = CL.OUT = out
    C.PROCESSES = int(processes)
    return out


def run_part(part, threads=None, log=print):
    from . import calibrate as C
    from . import closed_loop as CL
    from . import design as D
    from . import device as DV
    th = threads or THREADS.get(part)
    if part in CALIBRATION:
        C.STAGES[part](log=log)
    elif part in DESIGN:
        D.STAGES[part](log=log, threads=th)
    elif part == "loop":
        CL.stages(log=log, threads=th)
    elif part == "device":
        DV.run(log=log, threads=th)
    else:                                                   # pragma: no cover (expand() rejects it)
        raise ValueError(part)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", default=["all"], help="parts or groups to run (see --list)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="results folder (default results/conditioning)")
    ap.add_argument("--processes", type=int, default=3, help="worker processes of the calibration (default 3)")
    ap.add_argument("--threads", type=int, default=None, help="numba threads of the other parts")
    ap.add_argument("--list", action="store_true", help="list the parts in order and exit")
    a = ap.parse_args(argv)
    parts = expand(a.parts)
    if a.list:
        for p in parts:
            print(f"{p:12s} -> {OUTPUTS[p]}")
        return parts
    out = configure(a.out, a.processes)

    def log(*x):
        print(*x, flush=True)
    log(f"run_all: parts {' '.join(parts)}; out {out}; processes {a.processes}; threads {a.threads or 'default'}")
    t_all = time.time()
    for p in parts:
        need = missing_input(p, out)
        if need:
            log(f"== part {p}: cannot run, missing {need}")
            sys.exit(2)
        t0 = time.time()
        log(f"== part {p}")
        run_part(p, a.threads, log=log)
        log(f"== part {p} done in {time.time() - t0:.0f} s")
    st = stale_files(out)
    if st:
        log(f"files in {out} that the pipeline does not write: {' '.join(st)}")
    log(f"run_all done in {time.time() - t_all:.0f} s")
    return parts


if __name__ == "__main__":
    main()
