"""The fair comparison: same 41 angles, same error model, same leave-out groups, everything refitted in every fold.

Selection rule, fixed before the additions were fitted: a term is added to X3 only if it lowers BIC by at least 6
('strong' evidence, Kass and Raftery 1995, doi 10.1080/01621459.1995.10476572). The best addition is taken, then the
rest are tried again. The same procedure is repeated inside every leave-out fold.

Leave-out groups: every flat-silicone protocol once (7). Five are the silicone groups of conditioning.calibrate.LEAVE_OUT;
the two sustained experiments are added so that each protocol is left out once. The sixth old group, perpendicular
gratings, is COC and does not apply.

Folds that remove information. Where a fold leaves a parameter without any effect on the retained data (for example
the 4 and 6 Pa targets of R1 when the gradual drop is out), the model makes no prediction there. The score is then the
best that any value of that parameter could reach, marked 'best_case', and it is not a forecast. Where a fold leaves
several switch intervals with the same chi2, the left-out chi2 is averaged over them by width (scores are averaged,
never the predicted angles) and the range is stored."""
import itertools

import numpy as np

from conditioning.calibrate import LEAVE_OUT

from . import benchmark as B
from . import fit as F
from . import models as L
from .data import AngleData, silicone

BIC_DEMAND = 6.0
PASS_RMS_Z = 2.0                       # conditioning.calibrate.leave_out's rule
CORE = ("R1", "S2p", "S2", "X3")
FOLDS = {
    "sustained 1.4 Pa": "stef22_1.4", "sustained 8 Pa": "stef22_8", "abrupt rise": "stef22_1.4_to_8",
    "abrupt drop": "stef22_8_to_1.4", "abrupt drop + PP1": "stef22_8_to_1.4_pp1", "gradual drop": "stef22_gradual",
    "Wu drop": "wu21_fig5_flat"}
LABS = [f"{a:g}-{b:g}" for a, b in L.INTERVALS]
OLD_GROUPS = {p for g in LEAVE_OUT.values() for p in g}
N_EFF = 23 + 3.18                      # 23 angles outside the trace + the trace's effective number of points


def _job(a):
    """(kind, data spec, model id, interval, n_starts, seed) -> one fitted interval. Top level, for multiprocessing."""
    kind, spec, mid, lab, n, seed = a
    data = AngleData(**spec)
    if kind == "ladder":
        return F.fit_interval(F.Problem(data), L.by_id(mid), lab, n, seed)
    lo, hi = map(float, lab.split("-"))
    return B.refit_interval(data, 0.5 * (lo + hi), n, seed)


def fit_many(pmap, jobs):
    """jobs: (kind, data spec, model id, n_starts, seed). Every switch interval of every job in one parallel map."""
    labs = [list(L.by_id(j[2]).switches) if j[0] == "ladder" else LABS for j in jobs]
    flat = [(k, sp, m, q, n, s + (i if k == "bench" else 0)) for (k, sp, m, n, s), lb in zip(jobs, labs) for i, q in enumerate(lb)]
    it = iter(pmap(_job, flat))
    return [F.combine({q: next(it) for q in lb}) for lb in labs]


def select(pmap, specs, n_starts=F.N_STARTS):
    """Forward selection for several data sets at once. specs: {name: (data spec, n values)}."""
    state = {s: dict(current="X3", path=[], done=False) for s in specs}
    bic = {}

    def need(jobs):
        jobs = [j for j in jobs if j not in bic]
        for (s, m), f in zip(jobs, fit_many(pmap, [("ladder", specs[s][0], m, n_starts, 0) for s, m in jobs])):
            c, mod = f["intervals"][f["best"]]["chi2"], L.by_id(m)
            bic[(s, m)] = (F.criteria(c, mod.k, specs[s][1])["BIC"], c, mod.k, f)
    need([(s, m) for s in specs for m in ("S2", "X3")])
    while not all(v["done"] for v in state.values()):
        cand = {}
        for s, v in state.items():
            if v["done"]:
                continue
            used = set(v["current"].split("+")[1:])
            used |= {"lag", "lagP"} if used & {"lag", "lagP"} else set()
            cand[s] = [v["current"] + "+" + a for a in L.ADDITIONS if a not in used]
        need([(s, m) for s, ms in cand.items() for m in ms])
        for s, ms in cand.items():
            v, b0 = state[s], bic[(s, state[s]["current"])][0]
            rows = [dict(model=m, k=bic[(s, m)][2], chi2=bic[(s, m)][1], BIC=bic[(s, m)][0], dBIC=bic[(s, m)][0] - b0) for m in ms]
            rows.sort(key=lambda r: r["BIC"])
            ok = bool(rows) and rows[0]["dBIC"] <= -BIC_DEMAND
            v["path"].append(dict(start=v["current"], tried=rows, accepted=rows[0]["model"] if ok else None))
            if ok:
                v["current"] = rows[0]["model"]
            else:
                v["done"] = True
    return state, bic


def _idle(pb, model, x, tau_x):
    """Parameters with no effect on any retained value."""
    base, out = pb.predict(model, x, tau_x), []
    for i, n in enumerate(model.free):
        lo, hi = L.PARAMS[n][:2]
        moved = 0.0
        for v in (lo + 0.1 * (hi - lo), lo + 0.9 * (hi - lo), 1.5 * x[i] if 1.5 * x[i] < hi else 0.5 * x[i]):
            x2 = np.array(x, float)
            x2[i] = v
            moved = max(moved, np.max(np.abs(pb.predict(model, x2, tau_x) - base)))
        if moved < 1e-9:
            out.append(n)
    return out


def score_fold(model, f, retained, left):
    """Left-out chi2 of one fitted fold (see the module docstring for idle parameters and tied intervals)."""
    c0 = f["intervals"][f["best"]]["chi2"]
    tied = [q for q, v in f["intervals"].items() if v["chi2"] <= c0 + F.TIE * max(1.0, c0)]
    res, idle = [], []
    for q in tied:
        v = f["intervals"][q]
        x = F.vec(model, v)
        idle = _idle(retained, model, x, v["tau_x"])
        if idle:
            grids = []
            for n in idle:
                lo, hi, lg = L.PARAMS[n][:3]
                grids.append(np.logspace(np.log10(lo), np.log10(hi), 61) if lg else np.linspace(lo, hi, 31))
            cs = []
            for g in itertools.product(*grids):
                x2 = x.copy()
                for n, val in zip(idle, g):
                    x2[model.free.index(n)] = val
                cs.append(float(np.sum(left.z(model, x2, v["tau_x"]) ** 2)))
            res.append(min(cs))
        else:
            res.append(float(np.sum(left.z(model, x, v["tau_x"]) ** 2)))
    w = np.array([float(q.split("-")[1]) - float(q.split("-")[0]) if "-" in q else 1.0 for q in tied])
    chi2 = float(w @ res / w.sum())
    n = left.data.n
    return dict(chi2=chi2, n=n, rms_z=float(np.sqrt(chi2 / n)), range_rms_z=[float(np.sqrt(min(res) / n)), float(np.sqrt(max(res) / n))],
                best_interval=f["best"], tied_intervals=tied, unidentified=idle,
                kind="best_case" if idle else "forecast", passed=bool(np.sqrt(chi2 / n) <= PASS_RMS_Z))


def _bench_score(r, left):
    """The refitted current model on a fold. Its chi2 surface is stepped (J*), and refits scatter by a few 0.01, so
    intervals within 0.05 of the best count as tied. 'near_optima' is the range over every polished fit within 1 of the
    best chi2: it shows whether the forecast depends on which near-equal optimum was found."""
    iv, sim = r["intervals"], B.AngleSim(left)
    c0, n = iv[r["best"]]["chi2"], left.n
    score = lambda th: float(np.sum(sim.z(M_vec(th)) ** 2))
    tied = [q for q, v in iv.items() if v["chi2"] <= c0 + 0.05]
    cs = [score(iv[q]["theta"]) for q in tied]
    c = float(np.average(cs, weights=[float(q.split("-")[1]) - float(q.split("-")[0]) for q in tied]))
    near = [np.sqrt(score(th) / n) for v in iv.values() for x, th in zip(v["polished"], v["polished_theta"]) if x <= c0 + 1.0]
    return dict(chi2=c, n=n, rms_z=float(np.sqrt(c / n)), range_rms_z=[float(np.sqrt(min(cs) / n)), float(np.sqrt(max(cs) / n))],
                near_optima=dict(n=len(near), rms_z=[float(min(near)), float(np.median(near)), float(max(near))]),
                best_interval=r["best"], tied_intervals=tied, unidentified=[], kind="forecast",
                passed=bool(np.sqrt(c / n) <= PASS_RMS_Z))


def leave_out(pmap, ids, nested, n_starts=F.N_STARTS, n_bench=48):
    """nested: {fold: (model id, fit)} of the selection repeated inside each fold; its scores are the row 'nested'."""
    full = AngleData()
    folds = {g: dict(exclude=[p]) for g, p in FOLDS.items()}
    jobs = [("ladder", folds[g], m, n_starts, 0) for g in folds for m in ids]
    jobs = [("bench", folds[g], B.LABEL, n_bench, 100 + 10 * i) for i, g in enumerate(folds)] + jobs
    res = iter(fit_many(pmap, jobs))
    left = {g: AngleData(exclude=[n for n in full.names if n != p]) for g, p in FOLDS.items()}
    out = {m: {} for m in (*ids, "nested", B.LABEL)}
    for g in folds:
        out[B.LABEL][g] = _bench_score(next(res), left[g])
    for g in folds:
        kept, out_ = F.Problem(AngleData(**folds[g])), F.Problem(left[g])
        for m in ids:
            out[m][g] = score_fold(L.by_id(m), next(res), kept, out_)
        mid, f = nested[g]
        out["nested"][g] = dict(model=mid, **score_fold(L.by_id(mid), f, kept, out_))
    return {m: dict(folds=v, pooled=pool_scores(v)) for m, v in out.items()}


def M_vec(theta):
    from conditioning.model import theta_vector
    return theta_vector(theta)


def pool_scores(folds):
    """Pooled left-out scores: all seven folds, and the six without the gradual drop (defined for every model)."""
    six = {g: v for g, v in folds.items() if g != "gradual drop"}
    f = lambda d: dict(chi2=float(sum(v["chi2"] for v in d.values())), n=int(sum(v["n"] for v in d.values())),
                       rms_z=float(np.sqrt(sum(v["chi2"] for v in d.values()) / sum(v["n"] for v in d.values()))),
                       equal_protocol_mean_z2=float(np.mean([v["chi2"] / v["n"] for v in d.values()])),
                       passed=int(sum(v["passed"] for v in d.values())), of=len(d))
    return dict(seven=f(folds), six_without_gradual=f(six),
                all_forecasts=bool(all(v["kind"] == "forecast" for v in folds.values())))


def profile(chi2, n, k):
    T = F.birge(min(chi2.values()), n, k)
    c0 = min(chi2.values())
    wid = {q: (float(q.split("-")[1]) - float(q.split("-")[0])) / 6.6 for q in chi2}
    return dict(chi2=chi2, dchi2={q: c - c0 for q, c in chi2.items()}, birge_T=T, weights_T1=F.profile_weights(chi2),
                weights_birge=F.profile_weights(chi2, T), width_only=wid,
                within_3p84=[q for q, c in chi2.items() if c - c0 <= 3.841], within_3p84_T=[q for q, c in chi2.items() if c - c0 <= 3.841 * T])


def sensitivity_specs():
    """Data variants: the unreported durations over their ranges, the trace, PP1, and the between-experiment error."""
    from conditioning.observations import TRACE_NEFF_ALT, pooled_between_sd
    sd = pooled_between_sd("angle")[0]
    return {
        "main": {}, "adaptation 16 h (8 h used)": dict(build=dict(stef_adapt_h=16.0)),
        "Wu drop 6 h (7 h used)": dict(build=dict(wu_drop_h=6.0)), "Wu drop 8 h (7 h used)": dict(build=dict(wu_drop_h=8.0)),
        "trace n_eff 6.84 (3.18 used)": dict(build=dict(trace_neff_value=TRACE_NEFF_ALT)),
        "Wu sigma = one experiment's SD": dict(sigma={"wu21_fig5_flat": sd}),
        "without the PP1 arm": dict(exclude=["stef22_8_to_1.4_pp1"]), "without the live trace": dict(exclude=["stef22_gradual"]),
        "Stefopoulos only": dict(exclude=["wu21_fig5_flat"])}


def diagnostics():
    """Two contrasts of the published numbers that need no fitted model."""
    o = {(x.protocol, x.time): x for x in silicone(quantity="angle")}
    a = [o[("stef22_8", 0.0)], o[("stef22_1.4_to_8", 8.0)]]
    b = [o[("stef22_8", 6.0)], o[("stef22_1.4_to_8", 14.0)]]
    g0, g1 = a[0].value - a[1].value, b[0].value - b[1].value
    se = float(np.sqrt(sum(x.sigma ** 2 for x in a + b)))
    from conditioning.observations import TRACE_T, TRACE_Y, pooled_between_sd
    sd = pooled_between_sd("angle")[0]
    d2 = o[("stef22_8_to_1.4", 10.0)]
    tr = float(np.interp(14.0, TRACE_T, TRACE_Y))
    ar = {(x.protocol, x.time): x.value for x in silicone(quantity="ar")}
    return dict(
        elongation=dict(what="aspect ratio 6 h after the abrupt drop, when the mean angle is 53.5 deg. A half-and-half mixture "
                             "of along- and across-ordered cells would stay elongated; the published cells did not. "
                             "Aspect ratio is not used in any fit",
                        before_drop=ar[("stef22_8_to_1.4", 8.0)], after_6_h=ar[("stef22_8_to_1.4", 14.0)],
                        static=ar[("stef22_8", 0.0)], ordered_along_8_h=ar[("stef22_1.4", 8.0)]),
        contraction=dict(what="gap between two groups held at the same 8 Pa, static start minus 1.4 Pa start (deg); any "
                              "relaxation of the mean angle to one target at one rate must shrink it",
                         at_entry=g0, after_6_h=g1, growth=g1 - g0, se=se, z=(g1 - g0) / se),
        history=dict(what="angle 2 h after reaching 1.4 Pa from about 80 deg: after the gradual drop (trace, interpolated "
                          "at 14 h) minus after the abrupt drop", gradual=tr, abrupt=d2.value, difference=tr - d2.value,
                     se=float(np.hypot(sd, d2.sigma)), z=float((tr - d2.value) / np.hypot(sd, d2.sigma)),
                     note="one live experiment; its error is the pooled between-experiment SD with n' = 1"))


def _free_lag(bic):
    """Fitted lag (h) of X3+gate+lag, the free version of the lag that X3+gate+lagP holds at 1.86 h."""
    f = bic.get(("full", "X3+gate+lag"))
    return None if f is None else f[3]["intervals"][f[3]["best"]]["x"]["t_p"]


def run(pmap, log=print):
    full = AngleData()
    specs = {"full": ({}, full.n)}
    specs.update({g: (dict(exclude=[p]), int(np.sum(full.prot != p))) for g, p in FOLDS.items()})
    state, bic = select(pmap, specs)
    chosen = state["full"]["current"]
    steps = [s["accepted"] for s in state["full"]["path"] if s["accepted"]]
    log("selected:", chosen)
    ids = list(CORE) + [m for m in steps]
    *fl, bench = fit_many(pmap, [("ladder", {}, m, F.N_STARTS, 0) for m in ids] + [("bench", {}, B.LABEL, 96, 50)])
    fits, bench = dict(zip(ids, fl)), bench["intervals"]
    lo = leave_out(pmap, ids, {g: (state[g]["current"], bic[(g, state[g]["current"])][3]) for g in FOLDS})
    pb = F.Problem(full)
    models, n = {}, full.n
    for m in ids:
        mod, f = L.by_id(m), fits[m]
        b = f["intervals"][f["best"]]
        z = pb.z(mod, F.vec(mod, b), b["tau_x"])
        models[m] = dict(label=mod.label, **F.criteria(b["chi2"], mod.k, n, N_EFF), birge_T=F.birge(b["chi2"], n, mod.k),
                         free=list(mod.free), fixed=mod.fixed, switch=mod.switch, best_interval=f["best"], best=b,
                         intervals=f["intervals"], chi2_by_protocol={p: float(np.sum(z[full.prot == p] ** 2)) for p in full.names},
                         leave_out=lo[m])
        if mod.switch == "free":
            models[m]["switch_profile"] = profile({q: v["chi2"] for q, v in f["intervals"].items()}, n, mod.k)
    q = min(bench, key=lambda i: bench[i]["chi2"])
    zb = B.AngleSim(full).z(M_vec(bench[q]["theta"]))
    slim = {i: {k: w for k, w in v.items() if k != "polished_theta"} for i, v in bench.items()}
    models[B.LABEL] = dict(label="current model, its angle part refitted to the same angles", **F.criteria(bench[q]["chi2"], B.K_REFIT, n, N_EFF),
                           birge_T=F.birge(bench[q]["chi2"], n, B.K_REFIT), free=list(B.ANGLE_FREE), fixed={}, switch="free",
                           best_interval=q, best=slim[q], intervals=slim,
                           chi2_by_protocol={p: float(np.sum(zb[full.prot == p] ** 2)) for p in full.names}, leave_out=lo[B.LABEL],
                           switch_profile=profile({i: v["chi2"] for i, v in bench.items()}, n, B.K_REFIT))
    nested = {s: dict(selected=v["current"], dBIC_X3_minus_S2=bic[(s, "X3")][0] - bic[(s, "S2")][0], path=v["path"]) for s, v in state.items() if s != "full"}
    return dict(
        settings=dict(n=n, n_eff=N_EFF, BIC_demand=BIC_DEMAND, n_starts=F.N_STARTS, folds=FOLDS,
                      folds_in_earlier_leave_out=[g for g, p in FOLDS.items() if p in OLD_GROUPS], pass_rms_z=PASS_RMS_Z,
                      tau_x_published_Pa=L.TAU_X_PUBLISHED, omega_zero_per_s=L.OMEGA_ZERO, omega_per_s_per_Pa=L.OMEGA_PER_PA),
        free_lag_h=_free_lag(bic), selected=chosen, steps=steps, selection_path=state["full"]["path"], selection_in_folds=nested, nested_leave_out=lo["nested"], models=models,
        benchmark_frozen=B.frozen_score(), diagnostics=diagnostics())


def sensitivity(pmap, ids):
    specs = sensitivity_specs()
    res, out = iter(fit_many(pmap, [("ladder", sp, m, F.N_STARTS, 0) for sp in specs.values() for m in ids])), {}
    for name, sp in specs.items():
        n = AngleData(**sp).n
        row = {}
        for m in ids:
            f, mod = next(res), L.by_id(m)
            c = {q: v["chi2"] for q, v in f["intervals"].items()}
            row[m] = dict(**F.criteria(min(c.values()), mod.k, n))
            if mod.switch == "free":
                p = profile(c, n, mod.k)
                row[m].update(best_interval=f["best"], dchi2=p["dchi2"], weights_T1=p["weights_T1"], weights_birge=p["weights_birge"])
        out[name] = row
    st, _ = select(pmap, {s: (sp, AngleData(**sp).n) for s, sp in specs.items()})
    for s in out:
        out[s] = dict(models=out[s], selected=st[s]["current"])
    return out
