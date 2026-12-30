"""Refit one row of Supplementary Table S3 on the common footing (footing.py). Slow: see README.md for the run
time of each row (minutes to tens of minutes in one process; all rows together more than an hour).

    python -m candidates.fit_row <row>                 # the row's own procedure and settings (below)
    python -m candidates.fit_row g4 --n-fresh 2 --screen-nfev 20 --polish-nfev 20     # a quick smoke run

Output: results/conditioning/_work/candidates/<row>.json (git-ignored): the optimum, chi2, AIC, BIC, chi2 at
m_c/2, m_c, 2 m_c, the held-out z, the spread of the polished starts and the run time. Compare its chi2 with the
row of results/conditioning/candidates.json; the table's value is the best of the runs it lists under 'starts'.
The sigmas are those stored with the table (candidates.json 'footing_sigma'; footing.use_table_sigma): they equal
the package's to the last bit, but a last-bit difference changes the path of a least-squares search, and with the
stored ones a refit follows the table's run (checked for rows c, g3, g4, g5: same optimum to the last digit).

Procedures (each ported from the script that produced the row; settings in SETTINGS):

'common' (rows d, e1, e2, f, g1-g5; the comparison step's fit_row)
  stage 1  the model's default start plus n_fresh Latin-hypercube points (middle 80 % of every range, fixed seed),
           least squares (x_scale 'jac', diff_step 1e-3) for screen_nfev evaluations on the screening step m_s;
  stage 2  the best n_polish stage-1 results, and separately every seed (candidates.json 'refit_seeds'), polished
           on m_p (least squares up to 1500 evaluations, restarted until chi2 improves by less than 0.05, at
           most 4 runs); where m_p < m_c the best is polished again on m_c.
  Row g2 runs twice (the second run with 160 starts, a 1000-evaluation screen and 10 polished) and keeps the best.
'forward' (row c; verification step V8)
  polish of the seed on m = 16 (3000 evaluations); the default start plus 40 Latin-hypercube starts (log-spread
  for rates, row_c.LOG_SAMPLED; seed 161616) screened on m = 4 (300 evaluations), the best 6 polished on m = 16.
'select' (rows a and b; selection steps S3, S8, S9), least squares in log10 for rates (row_ab.LogFit) with the
  P7 penalty residuals, m = 2:
  b  60 Latin-hypercube starts (row_ab.lhs_log, seed 424242) and the 5 seeds, 300 evaluations each, the best 12
     continued for 4000, the best of them polished for 6000;
  a  for each switch interval (1.4-4, 4-5, 5-6, 6-8 Pa; tau_x at its midpoint) a 6000-evaluation polish from the
     seeds (the second seed belongs to 5-6 Pa only); the best interval is the row. Then the fresh-start check:
     60 Latin-hypercube starts (seed 777123) on m = 1, 300 evaluations, the best 8 continued for 3000
     (--n-fresh 0 skips it; it is the slow part of row a, see README.md).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import footing as F
from . import rows as R

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "conditioning" / "_work" / "candidates"
TABLE = ROOT / "results" / "conditioning" / "candidates.json"

COMMON = dict(n_fresh=40, screen_nfev=300, n_polish=6, lhs_seed=4040, polish_nfev=1500)
SETTINGS = {
    "a": dict(procedure="select", polish_nfev=6000, n_fresh=60, lhs_seed=777123, screen_nfev=300, n_polish=8,
              long_nfev=3000),
    "b": dict(procedure="select", n_fresh=60, lhs_seed=424242, screen_nfev=300, n_polish=12, long_nfev=4000,
              polish_nfev=6000),
    "c": dict(procedure="forward", n_fresh=40, lhs_seed=161616, screen_nfev=300, n_polish=6, polish_nfev=3000),
    "g2": dict(procedure="common", runs=[dict(COMMON), dict(COMMON, n_fresh=160, screen_nfev=1000, n_polish=10,
                                                            lhs_seed=777)]),
}
for _r in ("d", "e1", "e2", "f", "g1", "g3", "g4", "g5"):
    SETTINGS[_r] = dict(procedure="common", runs=[dict(COMMON)])


def load_table_sigma():
    t = json.load(open(TABLE))
    F.use_table_sigma(t["footing_sigma"]["values"])


def seeds(row):
    t = json.load(open(TABLE))
    return [(s["label"], s["x"]) for s in t.get("refit_seeds", {}).get(row, [])]


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ 'common'
def lhs(lo, hi, n, seed):
    rng = np.random.default_rng(seed)
    perm = np.array([rng.permutation(n) for _ in lo]).T
    return [lo + (0.1 + 0.8 * (perm[i] + rng.random(len(lo))) / n) * (hi - lo) for i in range(n)]


def ls(pb, x0, lo, hi, nfev):
    x0 = np.clip(np.asarray(x0, float), lo, hi)
    try:
        r = least_squares(pb.residuals, x0, bounds=(lo, hi), x_scale="jac", max_nfev=nfev, diff_step=1e-3)
        x = r.x
    except Exception as e:                       # pragma: no cover
        log("   least_squares failed:", repr(e))
        x = x0
    return x, pb.chi2(x)


def polish(pb, x0, lo, hi, nfev=1500, runs=4):
    x = np.clip(np.asarray(x0, float), lo, hi)
    c = pb.chi2(x)
    hist = [c]
    for _ in range(runs):
        xn, cn = ls(pb, x, lo, hi, nfev)
        hist.append(cn)
        if cn < c:
            improved = c - cn
            x, c = xn, cn
            if improved < 0.05:
                break
        else:
            break
    return x, c, hist


def run_common(row, n_fresh, screen_nfev, n_polish, lhs_seed, polish_nfev, t00):
    m_s, m_p, m_c = R.M_S[row], R.M_P[row], R.M_C[row]
    ps, pp, pc = R.problem(row, "train", m_s), R.problem(row, "train", m_p), R.problem(row, "train", m_c)
    lo, hi = np.asarray(pc.lo, float), np.asarray(pc.hi, float)
    starts = [np.clip(np.asarray(pc.x0, float), lo, hi)] + lhs(lo, hi, n_fresh, lhs_seed)
    r1 = []
    for i, x in enumerate(starts):
        r1.append(ls(ps, x, lo, hi, screen_nfev))
        if (i + 1) % 10 == 0 or i == 0:
            log(f"   stage 1 {i + 1}/{len(starts)}: best {min(r[1] for r in r1):.2f} ({time.time() - t00:.0f} s)")
    order = np.argsort([r[1] for r in r1])[:n_polish]
    pol = [(f"fresh start {int(i)}",) + polish(pp, r1[i][0], lo, hi, polish_nfev) for i in order]
    for lab, xs in seeds(row):
        pol.append(("seed: " + lab,) + polish(pp, R.vector(pc, xs), lo, hi, polish_nfev))
    lab, x, c, _ = min(pol, key=lambda r: r[2])
    if m_p != m_c:
        x, c, _ = polish(pc, x, lo, hi, polish_nfev)
    fresh = sorted(pc.chi2(r[1]) for r in pol if r[0].startswith("fresh"))
    return dict(x=x, chi2=c, origin=lab, n_starts=len(starts), fresh_polished=fresh,
                settings=dict(n_fresh=n_fresh, screen_nfev=screen_nfev, n_polish=n_polish, lhs_seed=lhs_seed,
                              polish_nfev=polish_nfev, m_screen=m_s, m_polish=m_p, m_c=m_c))


# ------------------------------------------------------------------------------------------------ 'forward'
def run_forward(row, n_fresh, screen_nfev, n_polish, lhs_seed, polish_nfev, t00):
    from . import row_c
    f16, f4 = R.problem("c", "train", 16), R.problem("c", "train", R.M_S["c"])
    lo, hi = f16.lo, f16.hi
    cands = [("seed: " + lab, *ls(f16, R.vector(f16, xs), lo, hi, polish_nfev)) for lab, xs in seeds("c")]
    rng = np.random.default_rng(lhs_seed)
    st = [f16.x0.copy()] + row_c.lhs(f16.model, n_fresh, rng)
    r1 = [ls(f4, s, lo, hi, screen_nfev) for s in st]
    log(f"   screened {len(st)} starts on m = 4 ({time.time() - t00:.0f} s)")
    order = np.argsort([c for _, c in r1])[:n_polish]
    fresh = [(f"fresh start {int(i)}", *ls(f16, r1[i][0], lo, hi, polish_nfev)) for i in order]
    lab, x, c = min(cands + fresh, key=lambda r: r[2])
    return dict(x=x, chi2=c, origin=lab, n_starts=len(st), fresh_polished=sorted(r[2] for r in fresh),
                settings=dict(n_fresh=n_fresh, screen_nfev=screen_nfev, n_polish=n_polish, lhs_seed=lhs_seed,
                              polish_nfev=polish_nfev, m_screen=R.M_S["c"], m_polish=16, m_c=16))


# ------------------------------------------------------------------------------------------------ 'select'
def multistart_log(pb, starts, short, long, n_polish, t00, tag=""):
    from .row_ab import LogFit
    lf = LogFit(pb)
    r1 = []
    for i, x in enumerate(starts):
        r1.append(lf.fit(x, short))
        if (i + 1) % 10 == 0:
            log(f"   {tag} {i + 1}/{len(starts)} short fits, best objective {min(r[1] for r in r1):.2f} "
                f"({time.time() - t00:.0f} s)")
    order = np.argsort([r[1] for r in r1])[:n_polish]
    r2 = [(int(i), *lf.fit(r1[i][0], long)) for i in order]
    return min(r2, key=lambda r: r[2]), r2


def run_select(row, n_fresh, screen_nfev, n_polish, lhs_seed, polish_nfev, long_nfev, t00):
    from . import row_ab as AB
    sd = seeds(row)
    if row == "b":
        pb = AB.Row("b", m=2, p7=True)
        st = AB.lhs_log(pb, n_fresh, lhs_seed, AB.START)
        st += [R.vector(pb, xs) for _, xs in sd]
        (i, x, obj), r2 = multistart_log(pb, st, screen_nfev, long_nfev, n_polish, t00, "b")
        x, obj = AB.LogFit(pb).fit(x, polish_nfev)
        fresh = sorted(pb.chi2(xx) for j, xx, _ in r2 if j < n_fresh)
        return dict(x=x, chi2=pb.chi2(x), penalty=pb.penalty(x), objective=obj, n_starts=len(st),
                    origin=f"fresh start {i}" if i < n_fresh else f"seed: {sd[i - n_fresh][0]}", fresh_polished=fresh,
                    settings=dict(n_fresh=n_fresh, n_seeds=len(sd), screen_nfev=screen_nfev, n_polish=n_polish,
                                  long_nfev=long_nfev, polish_nfev=polish_nfev, lhs_seed=lhs_seed, m=2))
    # row a: one seeded polish per switch interval
    per = {}
    best = None
    for lab, mid in AB.TAU_X_INTERVALS.items():
        pb = AB.Row("a", m=2, tau_x=mid, p7=True)
        lf = AB.LogFit(pb)
        cand = [sd[0][1]] + ([sd[1][1]] if lab == "5-6" and len(sd) > 1 else [])
        fits = [lf.fit(R.vector(pb, xs), polish_nfev) for xs in cand]
        x, obj = min(fits, key=lambda t: t[1])
        per[lab] = dict(objective=obj, chi2=pb.chi2(x), from_seeds=[f[1] for f in fits])
        log(f"   interval {lab} Pa: objective {obj:.3f} ({time.time() - t00:.0f} s)")
        if best is None or obj < best[0]:
            best = (obj, lab, x, pb)
    obj, lab, x, pb = best
    out = dict(x=x, chi2=pb.chi2(x), penalty=pb.penalty(x), objective=obj, interval=lab, intervals=per,
               origin="seeded polish", n_starts=0,
               settings=dict(polish_nfev=polish_nfev, n_fresh=n_fresh, lhs_seed=lhs_seed, screen_nfev=screen_nfev,
                             long_nfev=long_nfev, n_polish=n_polish, m=2))
    if n_fresh > 0:            # fresh-start check (no seed) on m = 1, the selected interval (--n-fresh 0 skips it)
        p1 = AB.Row("a", m=1, tau_x=AB.TAU_X_INTERVALS[lab], p7=True)
        st = AB.lhs_log(p1, n_fresh, lhs_seed, AB.START)
        (i, xf, of), r2 = multistart_log(p1, st, screen_nfev, long_nfev, n_polish, t00, "a fresh")
        out["n_starts"] = len(st)
        out["fresh_check"] = dict(m=1, seed_value_m1=p1.chi2(x), best_fresh_m1=p1.chi2(xf),
                                  polished_m1=sorted(p1.chi2(xx) for _, xx, _ in r2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Refit one row of Supplementary Table S3")
    ap.add_argument("row", choices=R.IDS)
    for k in ("n_fresh", "screen_nfev", "n_polish", "lhs_seed", "polish_nfev", "long_nfev"):
        ap.add_argument("--" + k.replace("_", "-"), type=int, default=None)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--package-sigma", action="store_true",
                    help="use the package's sigmas instead of the table's stored ones (same to the last bit)")
    a = ap.parse_args(argv)
    row = a.row
    s = SETTINGS[row]
    over = {k: getattr(a, k) for k in ("n_fresh", "screen_nfev", "n_polish", "lhs_seed", "polish_nfev", "long_nfev")
            if getattr(a, k) is not None}
    if not a.package_sigma:
        load_table_sigma()
    t00 = time.time()
    log(f"[{row}] procedure {s['procedure']}, k {R.K[row]}, m_c {R.M_C[row]}"
        f"{', package sigmas' if a.package_sigma else ''}")
    if s["procedure"] == "common":
        runs = [dict(r, **over) for r in s["runs"]]
        res = [run_common(row, t00=t00, **r) for r in runs]
        out = min(res, key=lambda r: r["chi2"])
        out["runs"] = [dict(chi2=r["chi2"], origin=r["origin"], n_starts=r["n_starts"], settings=r["settings"],
                            fresh_polished=r["fresh_polished"]) for r in res]
    else:
        kw = {k: v for k, v in dict(s, **over).items() if k != "procedure"}
        out = (run_forward if s["procedure"] == "forward" else run_select)(row, t00=t00, **kw)
    if out.get("interval", "5-6") != "5-6":
        log(f"   note: the best switch interval is {out['interval']} Pa; the statistics below hold tau_x at 5.5 Pa")
    pc = R.problem(row, "train", R.M_C[row])
    x = np.asarray(out["x"], float)
    xd = dict(zip(pc.free, map(float, x)))
    out["x"] = xd
    out.update(F.stats(pc.chi2(x), R.K[row]))
    m_c = R.M_C[row]
    out["chi2_by_m"] = {str(m): R.problem(row, "train", m).chi2(x) for m in sorted({max(1, m_c // 2), m_c, 2 * m_c})}
    out["heldout"] = {k: v for k, v in R.evaluate(row, xd).items() if k.startswith("heldout")}
    out["at_bounds"] = [n for n, v, lo, hi in zip(pc.free, x, pc.lo, pc.hi)
                        if v <= lo + 1e-6 * (hi - lo) or v >= hi - 1e-6 * (hi - lo)]
    out["row"] = row
    out["sigmas"] = "package" if a.package_sigma else "table (candidates.json footing_sigma)"
    out["seconds"] = time.time() - t00
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(d / f"{row}.json", "w"), indent=1, default=float)
    log(f"[{row}] chi2 {out['chi2']:.4f} k {out['k']} BIC {out['BIC']:.2f} ({out['origin']}); held-out rms "
        f"{out['heldout']['heldout_rms_z']:.3f}; {out['seconds']:.0f} s -> {d / (row + '.json')}")
    return out


if __name__ == "__main__":
    main()
