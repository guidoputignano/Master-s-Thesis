"""The flat-silicone dataset, taken from conditioning/observations.py with the provenance of every value.

Of the 98 training values, 63 are on flat silicone: 41 mean acute angles, 20 aspect ratios, one connectivity index
and one retention value. None of the 4 held-out values is flat silicone (Wu 2021 Fig. 5, breath figures, a patterned
silicone), and the other 35 training values are Robotti 2014 on COC. Neither group is used in any fit here.

Use in this analysis
  angle      fitted by every orientation model (the primary endpoint)
  ar         reported, not fitted: elongation is a second descriptor and would need its own link and parameters
  ci         connectivity, a separate measured endpoint; one value, no model is fitted to it
  retention  a separate endpoint; one value, used only in paper_v2/retention.py
"""
import csv
import re
from pathlib import Path

import numpy as np

from conditioning import observations as O

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "paper_v2"
SRC = "conditioning/observations.py"
SRC_COMMIT = "9f33a51"                    # commit whose line numbers the table quotes
SURFACE = "silicone_flat"
USE = {"angle": "fitted (orientation, primary endpoint)", "ar": "reported, not fitted",
       "ci": "separate endpoint, not fitted", "retention": "separate endpoint (paper_v2/retention.py)"}
UNIT = {"angle": "deg (mean acute angle to the flow)", "ar": "1", "ci": "1", "retention": "fraction of static control"}
# protocols with a duration that the source does not report (conditioning.observations.ASSUMED_DURATIONS)
ASSUMED = {p: k for k, v in O.ASSUMED_DURATIONS.items() for p in v["applies_to"]}


def silicone(obs=None, protocols=None, quantity=None):
    """Flat-silicone observations, whatever their role; the role is checked by the tests to be 'train'."""
    obs = O.OBS if obs is None else obs
    P = O.P if protocols is None else protocols
    return [o for o in obs if P[o.protocol].surface == SURFACE and (quantity is None or o.quantity == quantity)]


def excluded():
    return [o for o in O.OBS if O.P[o.protocol].surface != SURFACE]


def _lines():
    return (ROOT / SRC).read_text().splitlines()


def code_line(o, lines=None):
    """1-based line of observations.py that holds the reading behind observation o."""
    lines = _lines() if lines is None else lines
    num = lambda v: re.compile(r"(?<![\d.])" + re.escape(f"{v:g}") + r"(?:\.?0*)(?![\d.])")

    def find(pattern, start=0):
        for i in range(start, len(lines)):
            if re.search(pattern, lines[i]):
                return i
        raise LookupError(pattern)

    if o.protocol == "stef22_gradual":
        if o.quantity == "ar":
            return find(r"^S5C = ") + 1
        i0 = find(r"^TRACE_Y = ")
        return next(i for i in range(i0, i0 + 3) if num(o.value).search(lines[i])) + 1
    if o.protocol.startswith("wu21"):
        return find(r'^    \("%s", "%s"\)' % (o.protocol, o.quantity), find(r"^WU = ")) + 1
    i = find(r'^    \("%s", "%s"\): dict' % (o.protocol, o.quantity))
    while True:                            # the rows follow the key, up to the closing ']),'
        if re.search(r"\(\d+, %s(?:\.?0*)," % re.escape(f"{o.value:g}"), lines[i]):
            return i + 1
        if lines[i].rstrip().endswith("]),"):
            raise LookupError((o.protocol, o.quantity, o.value))
        i += 1


def describe(p):
    return ", then ".join(f"{d:g} h at {a:g} Pa" if a == b else f"{d:g} h from {a:g} to {b:g} Pa" for d, a, b in p.segments)


COLUMNS = ("id", "source", "where", "protocol", "protocol_description", "assumed_duration", "pp1_from_h", "time_h",
           "shear_at_time_Pa", "quantity", "unit", "value", "se", "rho_reading", "sigma", "basis_of_value_and_uncertainty",
           "role_in_98_value_set", "use_here", "code_location")


def table():
    """One dict per flat-silicone value."""
    lines, rows = _lines(), []
    for i, o in enumerate(silicone(), 1):
        p = O.P[o.protocol]
        src, where = o.source.split("), ", 1)
        before = p.shear(max(o.time - 1e-6, 0.0))[0] if o.time > 0 else 0.0
        key = ASSUMED.get(o.protocol)
        rows.append(dict(
            id=f"S{i:02d}", source=src + ")", where=where, protocol=o.protocol,
            protocol_description="static culture, then " + describe(p),
            assumed_duration="" if key is None else f"{key} = {O.ASSUMED_DURATIONS[key]['value']:g} h: not reported in the "
                                                    f"source; range {O.ASSUMED_DURATIONS[key]['range_h']} h",
            pp1_from_h="" if p.pp1_from is None else f"{p.pp1_from:g}", time_h=f"{o.time:g}",
            shear_at_time_Pa=f"{before:g}", quantity=o.quantity, unit=UNIT[o.quantity], value=f"{o.value:.6g}",
            se=f"{o.se:.6g}", rho_reading=f"{o.rho:.6g}", sigma=f"{o.sigma:.6g}",
            basis_of_value_and_uncertainty=o.basis, role_in_98_value_set=o.role, use_here=USE[o.quantity],
            code_location=f"{SRC}:{code_line(o, lines)} @ {SRC_COMMIT}"))
    return rows


def write_tables(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "silicone_dataset.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(table())
    with open(out / "excluded_values.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("source_and_figure", "protocol", "surface", "quantity", "value", "role_in_98_value_set", "reason"))
        for o in excluded():
            s = O.P[o.protocol].surface
            why = ("patterned silicone (breath figures), not flat; already used to compare twelve models, so not a fresh "
                   "held-out test" if s == "silicone_bf" else "COC, not silicone: external contrast only")
            w.writerow((o.source, o.protocol, s, o.quantity, f"{o.value:.6g}", o.role, why))


class AngleData:
    """The mean acute angles on flat silicone in array form.

    build     arguments of observations.build (unreported durations, trace n_eff)
    exclude   protocols left out
    sigma     optional {protocol: sigma in deg} replacing the sigma of every angle of that protocol"""

    def __init__(self, build=None, exclude=(), sigma=None):
        P, OBS = O.build(**build) if build else (O.P, O.OBS)
        self.obs = [o for o in silicone(OBS, P, "angle") if o.protocol not in exclude]
        self.names = sorted({o.protocol for o in self.obs})
        self.protocols = [P[n] for n in self.names]
        self.y = np.array([o.value for o in self.obs])
        self.s = np.array([(sigma or {}).get(o.protocol, o.sigma) for o in self.obs])
        self.t = np.array([o.time for o in self.obs])
        self.j = np.array([self.names.index(o.protocol) for o in self.obs], np.int64)
        self.prot = np.array([o.protocol for o in self.obs])

    @property
    def n(self):
        return len(self.y)

    def shears(self):
        """Shears (Pa, above 0) present in these protocols up to their last observation."""
        out = set()
        for i, p in enumerate(self.protocols):
            t0, last = 0.0, self.t[self.j == i].max()
            for d, a, _ in p.segments:
                if t0 < last:
                    out.add(float(a))
                t0 += d
        return sorted(out)


if __name__ == "__main__":
    write_tables()
