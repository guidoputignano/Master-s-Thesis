"""Registry of the twelve rows of Supplementary Table S3: for each row, the code that defines the model, the
problem on the common footing (footing.py), its parameter count and the numerics of the table.

problem(row, role, m, footing) returns an object with
  free, lo, hi, x0     names, bounds and default start of the fitted parameters
  chi2(x)              chi2 of the 98 training values (role 'train') or the 4 held-out values ('test')
  residuals(x)         (prediction - value) / sigma (rows a and b: plus the P7 penalty residuals if p7=True)
"""
import numpy as np

from . import footing as F

IDS = ("a", "b", "c", "d", "e1", "e2", "f", "g1", "g2", "g3", "g4", "g5")

# numerics of the table: sub-steps per 5-min record of the reported value (m_c), of the screening stage (m_s)
# and of the polish (m_p) in fit_row.py; each m_c was chosen so that doubling it changes chi2 by less than 0.5
# (table.json 'numerics', 'delta_doubling').
M_C = dict(a=2, b=2, c=16, d=16, e1=16, e2=16, f=32, g1=4, g2=8, g3=16, g4=8, g5=8)
M_S = dict(c=4, d=4, e1=4, e2=4, f=4, g1=1, g2=2, g3=4, g4=2, g5=2)
M_P = dict(c=16, d=8, e1=8, e2=8, f=16, g1=4, g2=8, g3=16, g4=8, g5=8)

# parameter count: fitted continuous parameters + parameters fitted outside least squares (switch interval) + rules
K = dict(a=22, b=23, c=24, d=25, e1=17, e2=33, f=35, g1=21, g2=15, g3=18, g4=10, g5=17)

MODULE = dict(a="row_ab", b="row_ab", c="row_c", d="row_d", e1="row_e", e2="row_e", f="row_f", g1="row_g1",
              g2="row_g2", g3="row_g3", g4="row_g45", g5="row_g45")


def problem(row, role="train", m=None, footing="table", p7=False):
    m = M_C[row] if m is None else int(m)
    if row in ("a", "b"):
        from . import row_ab
        return row_ab.Row(row, role=role, m=m, footing=footing, p7=p7)
    if row == "c":
        from . import row_c
        return row_c.Fine(role=role, m=m, footing=footing)
    if row == "d":
        from . import row_d
        return row_d.Fine(role=role, m=m, footing=footing)
    if row in ("e1", "e2"):
        from . import row_e
        return row_e.Fine(row, role=role, m=m, footing=footing)
    if row == "f":
        from . import row_f
        return row_f.Fine(role=role, m=m, footing=footing)
    if row == "g1":
        from . import row_g1
        return row_g1.Fine(role=role, m=m, footing=footing)
    if row == "g2":
        from . import row_g2
        return row_g2.Fine(role=role, m=m, footing=footing)
    if row == "g3":
        from . import row_g3
        return row_g3.Fine(role=role, m=m, footing=footing)
    if row in ("g4", "g5"):
        from . import row_g45
        return row_g45.Fine(row, role=role, m=m, footing=footing)
    raise KeyError(row)


def vector(pb, x):
    """Parameter vector of problem pb from a dict name -> value (the stored optimum)."""
    missing = [n for n in pb.free if n not in x]
    if missing or len(x) != len(pb.free):
        raise ValueError(f"stored optimum does not match the free parameters: missing {missing}, "
                         f"extra {[n for n in x if n not in pb.free]}")
    return np.array([x[n] for n in pb.free], float)


def evaluate(row, x, footing="table", m=None):
    """chi2 of the 98 training values and the held-out z and rms z at the optimum x (dict) of a row."""
    tr = problem(row, "train", m, footing)
    te = problem(row, "test", m, footing)
    xv = vector(tr, x)
    z = np.asarray(te.data_residuals(xv) if row in ("a", "b") else te.residuals(xv), float)
    out = F.stats(tr.chi2(xv), K[row])
    out.update(heldout_z=[float(v) for v in z], heldout_rms_z=float(np.sqrt(np.mean(z ** 2))),
               n_train=int(len(tr.y)), n_test=int(len(te.y)))
    return out
