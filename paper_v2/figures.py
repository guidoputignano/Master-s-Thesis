"""Figures of results/paper_v2/figures/, drawn from the JSON files (PDF and PNG). Simulated curves are labelled."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                # noqa: E402
import numpy as np                             # noqa: E402

from conditioning import model as M            # noqa: E402

from . import benchmark as B                   # noqa: E402
from . import fit as F                         # noqa: E402
from . import models as L                      # noqa: E402
from .data import OUT, AngleData               # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COL = {"S2": "#257de0", "X3": "#f47230", "ext": "#00b894", "bench": INK2}
NAME = {"S2": "S2: relaxation + switch", "X3": "X3: + irreversible disorder", "ext": "X3-ext: + gate, lag, cooperativity",
        "bench": "current 22-parameter model"}
MARK = {"S2": "s", "X3": "o", "ext": "D", "bench": "^"}
TITLES = {"stef22_1.4": "static, 1.4 Pa", "stef22_8": "static, 8 Pa", "stef22_1.4_to_8": "1.4 to 8 Pa at 8 h",
          "stef22_8_to_1.4": "8 to 1.4 Pa at 8 h", "stef22_8_to_1.4_pp1": "same drop with PP1",
          "stef22_gradual": "8, 6, 4, 1.4 Pa (live trace)", "wu21_fig5_flat": "Wu: 1.4, 8, 1.4 Pa"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
                     "axes.titlesize": 8, "axes.titlelocation": "left", "legend.frameon": False, "pdf.fonttype": 42,
                     "svg.hashsalt": "paper_v2"})


def _read(n):
    return json.loads((OUT / n).read_text())


def _save(fig, name):
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / "figures" / f"{name}.png", dpi=200, metadata={"Software": None})
    plt.close(fig)


def fits(c):
    """Published angles with the fitted curves."""
    d, sel = AngleData(), c["selected"]
    fig, axs = plt.subplots(2, 4, figsize=(7.4, 4.3), sharey=True, layout="constrained")
    th = M.theta_vector(B.stored()["point"]["theta"])
    for ax, name in zip(axs.flat, TITLES):
        i = d.names.index(name)
        p, r = d.protocols[i], d.j == i
        g = L.Grid(p)
        ax.axhline(45, color=AXIS, lw=0.8)
        sh = p.shear(np.arange(0, p.duration, M.DT))
        pp = None if p.pp1_from is None else np.arange(0, p.duration, M.DT) >= p.pp1_from - 1e-9
        sim = M.simulate_one(np.r_[sh, sh[-1]], th, "silicone_flat", None if pp is None else np.r_[pp, pp[-1]])["angle"]
        ax.plot(np.arange(len(sim)) * M.DT, sim, color=COL["bench"], lw=1.2, ls=(0, (4, 2)), label=NAME["bench"] + " (frozen)")
        for key, mid in (("S2", "S2"), ("X3", "X3"), ("ext", sel)):
            b = c["models"][mid]["best"]
            mod = L.by_id(mid)
            ax.plot(g.t, L.trajectory(mod, F.vec(mod, b), b["tau_x"], g), color=COL[key], lw=1.8, label=NAME[key])
        ax.errorbar(d.t[r], d.y[r], d.s[r], fmt="o", ms=3.6, color=INK, mec="white", mew=0.6, elinewidth=0.8, zorder=5,
                    label=r"published mean angle $\pm\sigma$")
        ax.set_title(TITLES[name])
        ax.set_ylim(0, 92)
        ax.set_yticks([0, 45, 90])
        ax.set_xticks({8.0: [0, 4, 8], 14.0: [0, 4, 8, 14], 20.0: [0, 6, 13, 20], 48.0: [0, 12, 24, 48]}[p.duration])
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    for ax in axs[:, 0]:
        ax.set_ylabel("mean acute angle (deg)")
    for ax in (*axs[1, :3], axs[0, 3]):
        ax.set_xlabel("time (h)")
    h, lab = axs[0, 0].get_legend_handles_labels()
    axs[1, 3].axis("off")
    axs[1, 3].legend(h, lab, loc="center left", bbox_to_anchor=(-0.1, 0.5), fontsize=7, labelcolor=INK2)
    _save(fig, "fig1_fits")


def comparison(c):
    """BIC, and the left-out rms z of each fold."""
    sel = c["selected"]
    rows = [("S2", "S2", c["models"]["S2"]), ("X3", "X3", c["models"]["X3"]), ("ext", "X3-ext", c["models"][sel]),
            ("bench", "current model,\nangle part refitted", c["models"][B.LABEL])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.1), layout="constrained", width_ratios=(1, 1.7))
    for i, (k, lab, m) in enumerate(rows):
        a.barh(i, m["BIC"], height=0.5, color=COL[k])
        a.text(m["BIC"] + 5, i, f"{m['BIC']:.0f}", va="center")
    a.set_yticks(range(4), [f"{r[1]}\n(k = {r[2]['k']})" for r in rows])
    a.invert_yaxis()
    a.set_xlim(0, 345)
    a.set_xlabel("BIC, 41 angles (lower is better)")
    a.set_title("In sample")
    folds = list(c["settings"]["folds"])
    off = dict(S2=-0.27, X3=-0.09, ext=0.09, bench=0.27)
    for k, lab, m in rows:
        for j, g in enumerate(folds):
            f = c["nested_leave_out"]["folds"][g] if k == "ext" else m["leave_out"]["folds"][g]
            x = j + off[k]
            if k == "bench":
                lo, _, hi = f["near_optima"]["rms_z"]
                b.plot([x, x], [lo, hi], color=COL[k], lw=1.5, solid_capstyle="round")
            b.plot(x, f["rms_z"], MARK[k], ms=6, color=COL[k], mec="white", mew=0.8,
                   label=({"ext": "ladder, terms chosen in the fold", "bench": "current model, refitted (bar: near-equal optima)"}
                          .get(k, lab)) if j == 0 else None)
    b.axhline(2, color=INK2, lw=1.2, ls=(0, (6, 4)))
    b.text(6.45, 2.12, "pass: 2", ha="right", color=INK2, fontsize=7)
    b.set_xticks(range(7), [g.replace(" ", "\n", 1) for g in folds], fontsize=7)
    b.set_ylim(0, 13)
    b.set_yticks([0, 2, 4, 6, 8, 10])
    b.set_ylabel("left-out rms z")
    b.grid(axis="y", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    b.set_title("Each protocol left out, everything refitted")
    b.legend(fontsize=7, labelcolor=INK2, loc="upper right")
    _save(fig, "fig2_comparison")


def switch(c):
    """Profile over the switch shear."""
    fig, ax = plt.subplots(figsize=(5.4, 3.2), layout="constrained")
    items = (("S2", "S2", "S2"), ("X3", "X3", "X3"), ("ext", c["selected"], "X3-ext"), ("bench", B.LABEL, "current model, refitted"))
    for k, mid, lab in items:
        d = c["models"][mid]["switch_profile"]["dchi2"]
        xs, ys = [], []
        for q, v in d.items():
            lo, hi = map(float, q.split("-"))
            xs += [lo, hi]
            ys += [v, v]
        ax.plot(xs, ys, color=COL[k], lw=2, label=lab, ls=(0, (4, 2)) if k == "bench" else "-")
    ax.axhline(3.84, color=INK2, lw=1.2, ls=(0, (6, 4)))
    ax.text(7.95, 4.2, r"$\Delta\chi^2$ = 3.84", ha="right", color=INK2, fontsize=7)
    ax.text(7.95, 18.6, "S2: 33.6 (off scale)", ha="right", color=INK2, fontsize=7)
    tx = c["settings"]["tau_x_published_Pa"]
    ax.axvline(tx, color=AXIS, lw=1)
    ax.text(tx - 0.06, 7.5, f"published\nconstants:\n{tx:.2f} Pa", color=INK2, fontsize=7, ha="right")
    ax.set_ylim(-0.5, 20)
    ax.set_xlim(1.4, 8)
    ax.set_xticks([1.4, 4, 6, 8])
    ax.set_xlabel("switch shear (Pa); ticks are the tested shears")
    ax.set_ylabel(r"$\Delta\chi^2$, all else refitted")
    fig.legend(*ax.get_legend_handles_labels(), fontsize=7, labelcolor=INK2, loc="outside upper left", ncols=4)
    _save(fig, "fig3_switch_profile")


def predictions(c, p):
    """Simulated predictions at 4.5 Pa and at 13 h on the Wu prefix."""
    keys = [("S2", "S2"), ("X3", "X3"), ("ext", c["selected"])]
    bench = p["benchmark_frozen"]["outcomes"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.9), layout="constrained", width_ratios=(1.5, 1), sharey=True)
    labs = ["S2", "X3", "X3-ext", "current model\n(frozen)"]

    def dot(ax, y, v, k, mid="fit", open_=False):
        ax.plot([v["lo95"], v["hi95"]], [y, y], color=COL[k], lw=2, solid_capstyle="round")
        ax.plot(v[mid], y, MARK[k], ms=7, color="white" if open_ else COL[k], mec=COL[k], mew=1.4)
    for i, (k, mid) in enumerate(keys):
        for br in ("along", "across"):
            v = p["models"][mid]["sustained_4.5"]["branches"][br]
            dot(a, i - 0.13, v["8 h"], k)
            dot(a, i + 0.13, v["16 h"], k, open_=True)
        dot(b, i, p["models"][mid]["pre_drop_13h"], k)
    dot(a, 2.87, bench["sustained 4.5 Pa, 8 h"]["angle"], "bench", "median")
    dot(a, 3.13, bench["sustained 4.5 Pa, 16 h"]["angle"], "bench", "median", True)
    dot(b, 3, bench["pre-drop 13 h"]["angle"], "bench", "median")
    a.set_yticks(range(4), labs)
    a.set_ylim(3.6, -0.9)
    a.set_title("SIMULATED: 4.5 Pa from static")
    b.set_title("SIMULATED: 13 h, before Wu's drop")
    a.text(24, -0.55, "switch above 4.5 Pa", ha="center", color=INK2, fontsize=7)
    a.text(80, -0.55, "switch below 4.5 Pa", ha="center", color=INK2, fontsize=7)
    a.plot([], [], "o", color=INK2, label="8 h")
    a.plot([], [], "o", color="white", mec=INK2, mew=1.4, label="16 h")
    a.legend(fontsize=7, loc="center", bbox_to_anchor=(0.56, 0.5), labelcolor=INK2)
    for ax in (a, b):
        ax.axvline(45, color=AXIS, lw=0.8)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("mean acute angle (deg)")
    a.set_xlim(10, 92)
    b.set_xlim(40, 92)
    _save(fig, "fig4_predictions")


def main():
    c, p = _read("comparison.json"), _read("predictions.json")
    fits(c)
    comparison(c)
    switch(c)
    predictions(c, p)
