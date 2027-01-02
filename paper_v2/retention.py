"""Retention and connectivity: separate endpoints, one flat-silicone value each, both at the end of Wu's protocol.

Retention follows a Decave-type form, R(t) = 1 - e(tau) [1 - exp(-k(tau) t)] at constant shear above a threshold and no
loss below it. Source: Decave et al. 2002, Biophys J 82:2383 (doi 10.1016/S0006-3495(02)75583-5). Its abstract gives a
threshold stress per cell and an apparent first-order rate that depends strongly on the stress; the explicit equation
with the detachable fraction e is taken from this project's Phase 1 reading of the paper (Eqs. 2-3) and was not
re-read here. The cells were Dictyostelium, so only the form is used, never the constants.

Assumptions: the threshold lies between 1.4 and 8 Pa (not measured on silicone), and the susceptible fraction lost at
8 Pa stays lost. One terminal value then fixes the product e [1 - exp(-12 k)], not e and k."""
import numpy as np

from conditioning import observations as O

T8 = 12.0            # h at 8 Pa in the Wu protocol (Methods 2.5)


def value(q):
    return next(o for o in O.OBS if o.protocol == "wu21_fig5_flat" and o.quantity == q)


def ridge(loss, n=200):
    """(e, k) pairs that reproduce a fractional loss after 12 h at 8 Pa: e from the loss itself to 1."""
    e = np.linspace(loss, 1.0, n + 1)[1:]
    return e, -np.log(1.0 - loss / e) / T8


def at_8pa(loss, t):
    """Range of R(t) at 8 Pa over the whole ridge: fast and partial (e = loss) to slow and complete (e = 1)."""
    lo, hi = 1.0 - loss, (1.0 - loss) ** (t / T8)
    return (min(lo, hi), max(lo, hi))


def results():
    r, c = value("retention"), value("ci")
    loss = 1.0 - r.value
    e, k = ridge(loss)
    z = 1.959963984540054
    ends = {t: at_8pa(loss, t) for t in (8.0, 16.0)}
    return dict(
        measured=dict(retention=dict(value=r.value, sigma=r.sigma, time_h=r.time, source=r.source),
                      connectivity=dict(value=c.value, sigma=c.sigma, time_h=c.time, source=c.source)),
        decave=dict(n_values=1, n_parameters=2, identified="e (1 - exp(-12 k)) only", product=loss, e_range=[loss, 1.0],
                    k_min_per_h=float(k[-1]), k_max_per_h="unbounded (e = loss)",
                    comparison="no AIC or BIC: two parameters, one value"),
        pre_drop_13h=dict(
            retention=r.value, lo95=r.value - z * r.sigma, hi95=r.value + z * r.sigma,
            statement="with the threshold above 1.4 Pa the form puts the whole loss before the drop, so retention at 13 h "
                      "equals the terminal value for every e and k; a measured value near 1 would reject the form here",
            connectivity_bounds=[c.value, 1.0],
            connectivity_statement="no ladder model predicts connectivity; if junctions do not recover in the last 7 h, "
                                   "the value before the drop lies between the terminal value and 1 (point bounds)"),
        at_8pa_from_static={f"{t:g} h": list(map(float, v)) for t, v in ends.items()},
        at_4p5pa_from_static={f"{t:g} h": dict(
            bounds=[float(v[0]), 1.0], statement="not predicted: silicone has no retention value between 1.4 and 8 Pa. "
            "Bounds only, if loss does not fall as shear rises: no loss, to the loss at 8 Pa") for t, v in ends.items()})
