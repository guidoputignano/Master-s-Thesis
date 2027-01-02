"""Simulated predictions at two untested states of flat silicone. SIMULATIONS, NOT MEASUREMENTS.

  4.5 Pa sustained from static culture, read at 8 and 16 h
  13 h on the Wu prefix (1 h at 1.4 Pa, then 12 h at 8 Pa), just before the drop

At 4.5 Pa the answer depends on which side of 4.5 Pa the switch lies. The two branches (along, across) are reported
separately and never averaged. Within the 4-6 Pa interval the fit is the same for either side. Intervals: 95 %
parametric bootstrap inside a branch, with the residual scatter of the fit (Birge factor T). They describe the
uncertainty of the mean angle given the model, not the error of the model and not the scatter of a new experiment."""
import numpy as np

from conditioning.observations import Protocol, pooled_between_sd

from . import benchmark as B
from . import fit as F
from . import models as L
from .data import AngleData

LEVEL, TIMES = 4.5, (8.0, 16.0)
SUSTAINED = Protocol("sim_4.5", ((16.0, LEVEL, LEVEL),), "silicone_flat", "simulation")
PREDROP = Protocol("sim_wu_prefix", ((1.0, 1.4, 1.4), (12.0, 8.0, 8.0)), "silicone_flat", "simulation")
N_BOOT = 400


def outcome(model, x, tau_x, protocol, times):
    g = L.Grid(protocol)
    if model.kind == "relax" and np.isnan(L.targets(model, x, tau_x, g.tau)).any():
        return None
    return L.trajectory(model, x, tau_x, g)[g.index(times)]


def branches(model):
    """{branch: [(interval label, share of the interval's width on that side)]} of the 4.5-Pa prediction."""
    if model.switch == "published":
        return {"across" if L.TAU_X_PUBLISHED < LEVEL else "along": [("published", 1.0)]}
    out = {"along": [], "across": []}
    for a, b in L.INTERVALS:
        below = np.clip((LEVEL - a) / (b - a), 0, 1)       # part of the interval with the switch below 4.5 Pa
        if below > 0:
            out["across"].append((f"{a:g}-{b:g}", float(below)))
        if below < 1:
            out["along"].append((f"{a:g}-{b:g}", float(1 - below)))
    return out


def _side(lab, branch):
    """A switch value inside interval lab on the side of 4.5 Pa that gives the branch."""
    a, b = map(float, lab.split("-"))
    return 0.5 * (a + min(b, LEVEL)) if branch == "across" else 0.5 * (max(a, LEVEL) + b)


def _boot(a):
    mid, f, T, n, seed = a
    return F.bootstrap(F.default_problem(), L.by_id(mid), f, T, n, seed)


def _ci(v, p):
    return dict(fit=float(p), lo95=float(np.quantile(v, 0.025)), hi95=float(np.quantile(v, 0.975)))


def run(pmap, comparison, n_boot=N_BOOT):
    ids = [m for m in comparison["models"] if m != B.LABEL]
    jobs = [(m, comparison["models"][m]["intervals"][q], comparison["models"][m]["birge_T"], n_boot, 10 * i + j)
            for i, m in enumerate(ids) for j, q in enumerate(comparison["models"][m]["intervals"])]
    draws = dict(zip(((m, q) for m in ids for q in comparison["models"][m]["intervals"]), pmap(_boot, jobs)))
    out = {}
    for m in ids:
        mod, cm = L.by_id(m), comparison["models"][m]
        prof = cm.get("switch_profile")
        r = dict(label=mod.label, birge_T=cm["birge_T"])
        if mod.kind == "relax":
            r["sustained_4.5"] = dict(defined=False, why="this model has a target only at tested shears, and 4.5 Pa is not one")
        else:
            r["sustained_4.5"] = dict(defined=True, branches={})
            for br, parts in branches(mod).items():
                fits = {}
                for q, _ in parts:
                    tx = L.TAU_X_PUBLISHED if q == "published" else _side(q, br)
                    x = F.vec(mod, cm["intervals"][q])
                    pt = outcome(mod, x, tx, SUSTAINED, TIMES)
                    bt = np.array([outcome(mod, v, tx, SUSTAINED, TIMES) for v in draws[(m, q)]])
                    fits[q] = {f"{t:g} h": _ci(bt[:, i], pt[i]) for i, t in enumerate(TIMES)}
                best = min(fits, key=lambda q: cm["intervals"][q]["chi2"])
                r["sustained_4.5"]["branches"][br] = dict(
                    headline_interval=best, **fits[best], by_interval=fits,
                    profile_weight_T1=1.0 if prof is None else float(sum(prof["weights_T1"][q] * s for q, s in parts)),
                    profile_weight_birge=1.0 if prof is None else float(sum(prof["weights_birge"][q] * s for q, s in parts)),
                    width_only=1.0 if prof is None else float(sum(prof["width_only"][q] * s for q, s in parts)))
        pre = {}
        for q, f in cm["intervals"].items():
            pt = outcome(mod, F.vec(mod, f), f["tau_x"], PREDROP, [13.0])[0]
            pre[q] = _ci(np.array([outcome(mod, v, f["tau_x"], PREDROP, [13.0])[0] for v in draws[(m, q)]]), pt)
            if mod.kind == "domain":
                g = L.Grid(PREDROP)
                _, st = L.trajectory(mod, F.vec(mod, f), f["tau_x"], g, states=True)
                pre[q]["fractions"] = {s: float(v[-1]) for s, v in st.items()}
        r["pre_drop_13h"] = dict(headline_interval=cm["best_interval"], **pre[cm["best_interval"]], by_interval=pre)
        out[m] = r
    bench = B.predictions({"sustained 4.5 Pa, 8 h": ([(8, 4.5)], 8), "sustained 4.5 Pa, 16 h": ([(16, 4.5)], 16),
                           "pre-drop 13 h": ([(1, 1.4), (12, 8.0)], 13), "after the drop, 20 h": ([(1, 1.4), (12, 8.0), (7, 1.4)], 20)})
    return dict(status="SIMULATIONS, not measurements", n_boot=n_boot, interval="95 % parametric bootstrap within a branch",
                between_experiment_sd_deg=pooled_between_sd("angle")[0], models=out,
                benchmark_frozen=dict(note="stored 400 draws, switch uniform in 5-6 Pa (set by COC), so only the along branch "
                                           "exists at 4.5 Pa; fitted to COC and silicone together", outcomes=bench))
