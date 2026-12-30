"""Forward check of Supplementary Table S3: re-evaluate every row at its stored optimum.

    python -m candidates.check                      # all rows, table footing, compare with candidates.json
    python -m candidates.check --rows a,c,g2        # some rows
    python -m candidates.check --all-m              # also every 'chi2_by_m' entry of the table
    python -m candidates.check --footing current    # the package's current values (reported, not compared)
    python -m candidates.check --knife              # also the 1 % knife-edge scan and the hard thresholds
    python -m candidates.check --compare PATH       # is the table at PATH the same as candidates.json?
    python -m candidates.check --trace-neff         # r1 and n_eff of the live trace at rows f and e1, written to
                                                    # candidates_trace_neff.json

For each row with a stored optimum 'x' (all twelve), the chi2 of the 98 training values and the rms z of the 4
held-out values are recomputed with the row's model code and its m sub-steps per 5-min record, and compared
with the table within a relative tolerance RTOL. Runs in well under a minute after numba has compiled the
kernels (compiled kernels are cached in candidates/__pycache__).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import rows as R

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "conditioning" / "candidates.json"
TRACE_NEFF = ROOT / "results" / "conditioning" / "candidates_trace_neff.json"
GRADUAL = "stef22_gradual"   # the gradual drop of Stefopoulos 2022 Fig. S5a, the live trace (conditioning/observations.py)
RTOL = 1e-6          # task tolerance (relative); the stored values are reproduced to ~1e-16
ADDED_ROW_KEYS = ("x", "x_source")          # keys candidates.json adds to rows a, b, c
ADDED_TOP_KEYS = ("about", "refit_seeds", "footing_sigma")   # keys candidates.json adds at the top level


# Hard shear thresholds of each row (step switch or (tau - L)+ excess) whose distance to the nearest training
# shear the table lists ('thresholds'); rows a and b carry a note instead (P7 enforced in their fit).
HARD = {
    "c": [("lim (limit)", "lim"), ("lim + d_grat (grating limit)", "lim + d_grat"), ("tau_t (stripping)", "tau_t")],
    "d": [("tau_x (step switch)", "tau_x"), ("tau_t (stripping)", "tau_t")],
    "e1": [],
    "e2": [("tau_t (stripping)", "tau_t")],
    "f": [("lim (silicone limit)", "lim"), ("lim_coc (COC limit)", "lim_coc"),
          ("lim_coc + d_grat (grating limit)", "lim_coc + d_grat"), ("tau_r (stripping)", "tau_r")],
    "g1": [("L_coc (COC limit)", "L_coc"), ("L_coc + d_grat (grating limit)", "L_coc + d_grat")],
    "g2": [("L_coc (COC limit)", "L_coc"), ("L_coc + d_grat (grating limit)", "L_coc + d_grat")],
    "g3": [("lim_coc (COC limit)", "lim_coc"), ("lim_coc + d_grat (grating limit)", "lim_coc + d_grat")],
    "g4": [("lim (limit)", "lim"), ("lim + d_grat (grating limit)", "lim + d_grat")],
    "g5": [("lim (limit)", "lim"), ("lim + d_grat (grating limit)", "lim + d_grat")],
}
LEVELS = (1.4, 4.0, 5.0, 6.0, 8.0, 10.0)    # Pa, the non-zero shears of the training protocols
KNIFE_STEP = 0.01                           # the 1 % move of the P7 rule (selection step); log10 parameters
                                            # ('lg*') are moved by log10(1 +- 0.01)


def knife(rid, x, m, footing="table"):
    """Largest |chi2 change| when one parameter is moved by -1 % or +1 %, everything else held."""
    pb = R.problem(rid, "train", m, footing)
    xv = R.vector(pb, x)
    c0 = pb.chi2(xv)
    worst, arg = 0.0, None
    for i, n in enumerate(pb.free):
        for e in (-KNIFE_STEP, KNIFE_STEP):
            xx = xv.copy()
            xx[i] = xv[i] + np.log10(1 + e) if n.startswith("lg") else xv[i] * (1 + e)
            d = abs(pb.chi2(xx) - c0)
            if d > worst:
                worst, arg = d, n
    return worst, arg


def thresholds(rid, x):
    out = []
    for lab, ex in HARD.get(rid, []):
        v = float(sum(x[t.strip()] for t in ex.split("+")))
        n = min(LEVELS, key=lambda a: abs(a - v))
        d = abs(v - n) / n
        out.append(dict(threshold=lab, value=v, nearest=n, rel_distance=d, below_1pct=d < KNIFE_STEP))
    return out


def load(path=TABLE):
    return json.load(open(path))


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def check_row(r, footing="table", all_m=False, knife_scan=False):
    rid = r["id"]
    t0 = time.time()
    m = int(r["numerics"]["m"])
    ev = R.evaluate(rid, r["x"], footing=footing, m=m)
    out = dict(id=rid, m=m, k=ev["k"], k_table=int(r["k"]), chi2=ev["chi2"], chi2_table=float(r["chi2"]),
               rms=ev["heldout_rms_z"], rms_table=float(r["heldout_rms_z"]), heldout_z=ev["heldout_z"],
               n_train=ev["n_train"], n_test=ev["n_test"])
    out["rel_chi2"] = rel(out["chi2"], out["chi2_table"])
    out["rel_rms"] = rel(out["rms"], out["rms_table"])
    out["rel_z_max"] = float(max(rel(a, b) for a, b in zip(ev["heldout_z"], r["heldout_z"])))
    if all_m:
        out["by_m"] = {}
        for mm, v in r["numerics"]["chi2_by_m"].items():
            pb = R.problem(rid, "train", int(mm), footing)
            c = pb.chi2(R.vector(pb, r["x"]))
            out["by_m"][mm] = dict(chi2=c, table=float(v), rel=rel(c, float(v)))
    extra_ok = True
    if knife_scan:
        mx, arg = knife(rid, r["x"], m, footing)
        tk = r["knife_1pct"]
        out["knife"] = dict(max_abs_dchi2=mx, argmax=arg, table=tk["max_abs_dchi2"], table_argmax=tk.get("argmax"),
                            rel=rel(mx, tk["max_abs_dchi2"]))
        extra_ok = out["knife"]["rel"] < RTOL and (tk.get("argmax") in (None, arg))
        if "hard" in r["thresholds"]:
            th = thresholds(rid, r["x"])
            tt = r["thresholds"]["hard"]
            same = len(th) == len(tt) and all(a["threshold"] == b["threshold"] and a["nearest"] == b["nearest"]
                                               and a["below_1pct"] == b["below_1pct"]
                                               and rel(a["value"], b["value"]) < RTOL for a, b in zip(th, tt))
            out["thresholds"] = dict(values=th, same_as_table=same)
            extra_ok = extra_ok and same
    out["ok"] = (out["k"] == out["k_table"] and out["n_train"] == 98 and out["n_test"] == 4 and out["rel_chi2"] < RTOL
                 and out["rel_rms"] < RTOL and all(d["rel"] < RTOL for d in out.get("by_m", {}).values())
                 and extra_ok)
    out["seconds"] = time.time() - t0
    return out


def run(ids=R.IDS, footing="table", all_m=False, table=None, knife_scan=False):
    table = load() if table is None else table
    rows = {r["id"]: r for r in table["rows"]}
    res = []
    for rid in ids:
        r = rows[rid]
        if "x" not in r:
            res.append(dict(id=rid, ok=False, reason="no stored optimum"))
            continue
        res.append(check_row(r, footing, all_m, knife_scan))
    return res


def strip_added(d):
    d = json.loads(json.dumps(d))
    for k in ADDED_TOP_KEYS:
        d.pop(k, None)
    for r in d.get("rows", []):
        for k in ADDED_ROW_KEYS:
            if k == "x" and r.get("id") not in ("a", "b", "c"):
                continue
            r.pop(k, None)
    return d


def differences(a, b, path=""):
    """List of (path, value in a, value in b) where two JSON values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += differences(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [(path, f"list of {len(a)}", f"list of {len(b)}")]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += differences(x, y, f"{path}[{i}]")
        return out
    return [] if a == b else [(path, a, b)]


def compare(path, table=None):
    """Differences between the table at path and candidates.json without the keys it adds."""
    table = load() if table is None else table
    return differences(json.load(open(path)), strip_added(table))


def trace_neff(ids=("f", "e1"), table=None):
    """Lag-one autocorrelation r1 of the residuals of the live trace (the 18 angles of the gradual drop) and the AR(1)
    effective number of points n (1 - r1) / (1 + r1) (conditioning.observations.trace_neff) at the stored optima of
    rows f and e1. The package uses n_eff = 3.18 (observations.TRACE_NEFF) and 6.84 (TRACE_NEFF_ALT), from earlier
    fits of these two models. Supplementary Note S1 compares them with these values."""
    from conditioning import observations as O
    table = load() if table is None else table
    rows = {r["id"]: r for r in table["rows"]}
    out = {}
    for rid in ids:
        r = rows[rid]
        pb = R.problem(rid, "train", int(r["numerics"]["m"]))
        res = np.asarray(pb.residuals(R.vector(pb, r["x"])), float)[:len(pb.obs)]
        idx = [i for i, o in enumerate(pb.obs) if o.protocol == GRADUAL and o.quantity == "angle"]
        n_eff, r1 = O.trace_neff(res[idx])
        out[rid] = dict(name=r["name"], n_points=len(idx), r1=float(r1), n_eff=float(n_eff))
    return dict(what="r1 and n_eff of the live-trace residuals at the optima of candidates.json rows f and e1",
                rows=out, used=O.TRACE_NEFF, alternative=O.TRACE_NEFF_ALT)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", default=",".join(R.IDS))
    ap.add_argument("--footing", default="table", choices=("table", "current"))
    ap.add_argument("--all-m", action="store_true")
    ap.add_argument("--knife", action="store_true")
    ap.add_argument("--compare", default=None)
    ap.add_argument("--trace-neff", action="store_true")
    a = ap.parse_args(argv)
    if a.trace_neff:
        d = trace_neff()
        TRACE_NEFF.write_text(json.dumps(d, indent=1) + "\n")
        for rid, v in d["rows"].items():
            print(f"{rid}: r1 {v['r1']:.3f}, n_eff {v['n_eff']:.2f} over {v['n_points']} points")
        print(f"wrote {TRACE_NEFF}")
        return 0
    if a.compare:
        d = compare(a.compare)
        print(f"{a.compare}: {'same content as candidates.json (without its added keys)' if not d else 'DIFFERS'}")
        for p, x, y in d[:50]:
            print(f"   {p}: {x!r} != {y!r}")
        return 0 if not d else 1
    res = run(a.rows.split(","), a.footing, a.all_m, knife_scan=a.knife)
    cmp_ = a.footing == "table"
    print(f"{'row':4s} {'m':>3s} {'k':>3s} {'chi2':>12s} {'table':>12s} {'rel':>9s}   {'rms z':>9s} {'table':>9s} "
          f"{'rel':>9s}  {'s':>5s}")
    bad = 0
    for r in res:
        if "chi2" not in r:
            print(f"{r['id']:4s} not re-evaluated: {r['reason']}")
            bad += 1
            continue
        print(f"{r['id']:4s} {r['m']:3d} {r['k']:3d} {r['chi2']:12.6f} {r['chi2_table']:12.6f} {r['rel_chi2']:9.1e}   "
              f"{r['rms']:9.6f} {r['rms_table']:9.6f} {r['rel_rms']:9.1e}  {r['seconds']:5.1f}"
              + ("" if not cmp_ else ("  ok" if r["ok"] else "  DIFFERS")))
        for mm, d in r.get("by_m", {}).items():
            print(f"       m = {mm:>3s}: chi2 {d['chi2']:.6f}, table {d['table']:.6f}, rel {d['rel']:.1e}")
        if "knife" in r:
            k_ = r["knife"]
            print(f"       1 % knife edge: max |dchi2| {k_['max_abs_dchi2']:.4f} ({k_['argmax']}), table "
                  f"{k_['table']:.4f}, rel {k_['rel']:.1e}")
        if r.get("thresholds", {}).get("values"):
            print("       hard thresholds: " + ", ".join(f"{t['threshold']} {t['value']:.4f} Pa "
                                                      f"({100 * t['rel_distance']:.3f} % from {t['nearest']:g})"
                                                      for t in r["thresholds"]["values"])
                  + ("" if r["thresholds"]["same_as_table"] else "  DIFFERS"))
        bad += int(cmp_ and not r["ok"])
    if cmp_:
        print(f"{len(res) - bad} of {len(res)} rows reproduce the table within a relative {RTOL:g}")
    else:
        print("footing 'current' (the package's present values): not compared with the table")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
