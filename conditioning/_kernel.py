"""Compiled time loop of the monolayer-state model (numba).

One trajectory is integrated by `_traj`; `cols` runs one parameter set per column (calibration:
each protocol with its own surface), `batch` runs every (path, parameter set) pair on one surface in
parallel. The scheme is that of model.py: records every DT (5 min), m sub-steps per record, each
update exact within its sub-step, and the record k is the state at time k*DT, before the shear of
step k acts.

Parameter order (model.NAMES):
 0 k_a  1 kappa  2 t_p  3 k_f  4 J_star  5 t_J  6 k_s  7 lg_eps  8 theta_A  9 theta_C  10 AR_0
 11 gamma  12 k_l  13 L  14 Delta_g  15 k_r  16 k_t  17 f_coc  18 D_c  19 tau_x
Output fields (model.FIELDS):
 0 N  1 A  2 C  3 X  4 D  5 R  6 angle  7 AR  8 CI  9 J  10 pi
"""
import numpy as np
from numba import njit, prange

N_FIELDS = 11


@njit(cache=True, inline="always")
def _store(out, r, fields, N, A, C, X, D, R, J, pi_c, th_a, th_c, s_a, s_c, ar0, gam):
    for i in range(fields.shape[0]):
        f = fields[i]
        if f == 0:
            v = N
        elif f == 1:
            v = A
        elif f == 2:
            v = C
        elif f == 3:
            v = X
        elif f == 4:
            v = D
        elif f == 5:
            v = R
        elif f == 6:
            v = A * th_a + C * th_c + 45.0 * (N + X)
        elif f == 7:
            v = ar0 + gam * (A * s_a + C * s_c)
        elif f == 8:
            v = 1.0 - D
        elif f == 9:
            v = J
        else:
            v = pi_c
        out[i, r] = v


@njit(cache=True)
def _traj(shear, pp1, P, grat, coc, fo, m, dt, rec_steps, fields, out):
    """Integrate one protocol. shear (n_steps,) Pa per 5-min step; pp1 (n_steps,) bool; P (20,);
    grat +1 gratings along the flow, -1 across, 0 flat; coc 1 for COC; fo order factor of the
    observation; rec_steps sorted record indices in 0..n_steps; out (n_fields, n_rec)."""
    n_steps = shear.shape[0]
    k_a = P[0]
    kappa = P[1]
    t_p = P[2]
    k_f = P[3]
    J_s = P[4]
    t_J = P[5]
    k_s = P[6]
    eps = 10.0 ** P[7]
    ar0 = P[10]
    gam = P[11]
    k_l = P[12]
    lim = P[13] + (P[14] if grat != 0 else 0.0)
    k_r = P[15]
    k_t = P[16]
    kfac = P[17] if coc != 0 else 1.0
    D_c = P[18]
    tau_x = P[19]
    th_a = 45.0 - fo * (45.0 - P[8])
    if grat != 0:
        th_c = 90.0 - th_a
    else:
        th_c = 45.0 + fo * (P[9] - 45.0)
    s_a = abs(np.cos(2.0 * np.deg2rad(th_a)))
    s_c = abs(np.cos(2.0 * np.deg2rad(th_c)))
    h = dt / m
    decJ = np.exp(-h / t_J) if t_J > 0.0 else 0.0
    decP = 1.0 - np.exp(-h / t_p) if t_p > 0.0 else 1.0
    A = 1.0 if grat > 0 else 0.0
    C = 1.0 if grat < 0 else 0.0
    X = 0.0
    N = 1.0 - A - C
    tau_h = 0.0
    J = 0.0
    D = 0.0
    R = 1.0
    pi_c = 0.0
    n_rec = rec_steps.shape[0]
    r = 0
    for k in range(n_steps):
        while r < n_rec and rec_steps[r] == k:
            _store(out, r, fields, N, A, C, X, D, R, J, pi_c, th_a, th_c, s_a, s_c, ar0, gam)
            r += 1
        tau = shear[k]
        if tau > 0.0:
            if tau < tau_x:
                pp, pm = 1.0, 0.0
            elif tau > tau_x:
                pp, pm = 0.0, 1.0
            else:
                pp, pm = 0.0, 0.0
        else:
            pp, pm = 0.0, 0.0
        ovl = tau - lim
        for sub in range(m):
            # 1. junction set point; J from the start of the sub-step
            J = abs(tau - tau_h)
            tau_h = tau - (tau - tau_h) * decJ
            if pp1[k]:
                J = 0.0
                tau_h = tau
            # 2. lag of the across drive
            pi_c = pi_c + (pm - pi_c) * decP
            # 3. cooperative ordering of native cells, exact logistic step (other flows frozen)
            n_a = 0.0
            n_c = 0.0
            if N > 0.0 and (pp > 0.0 or pm > 0.0):
                if pp > 0.0:
                    u0 = A
                    rate = k_a * pp * kfac
                else:
                    u0 = C
                    rate = k_a * min(pm, pi_c) * kfac
                if rate > 0.0:
                    if kappa > 0.0:
                        b_ = 1.0 / kappa
                        ex = rate * kappa * (N + u0 + b_) * h
                        if ex > 50.0:
                            du = N
                        else:
                            bu = b_ + u0
                            du = N * bu * np.expm1(ex) / (N + bu * np.exp(ex))
                    else:
                        du = N * (1.0 - np.exp(-rate * h))
                    if du < 0.0:
                        du = 0.0
                    if du > N:
                        du = N
                    if pp > 0.0:
                        n_a = du
                    else:
                        n_c = du
            # 4. collapse of cells ordered against the drive: fast while J > J*, slow k_s (eps + X)
            c = k_s * (eps + X)
            if k_f > 0.0 and J > J_s:
                # fraction of the sub-step during which J0 exp(-t / t_J) stays above J*; at J* = 0 (its lower
                # bound) J stays above it for the whole sub-step if t_J > 0 and for no time if t_J = 0
                if J_s > 0.0:
                    fr = t_J * np.log(J / J_s) / h
                else:
                    fr = 1.0 if t_J > 0.0 else 0.0
                c += k_f * (fr if fr < 1.0 else 1.0)
            a_x = A * (1.0 - np.exp(-pm * c * h)) if pm > 0.0 else 0.0
            c_x = C * (1.0 - np.exp(-pp * c * h)) if pp > 0.0 else 0.0
            # 5. contact guidance on gratings: above D_c all disordered cells take the groove direction
            x_a = 0.0
            x_c = 0.0
            if grat != 0 and D > D_c:
                if grat > 0:
                    x_a = X
                else:
                    x_c = X
            A = A - a_x + n_a + x_a
            C = C - c_x + n_c + x_c
            X = X + a_x + c_x - x_a - x_c
            N = 1.0 - A - C - X
            if N < 0.0:
                N = 0.0
            # 6. damage above the surface's limit, on cells not ordered as the drive demands
            if ovl > 0.0 and k_l > 0.0:
                matched = A if pp >= pm else C
                D = 1.0 - (1.0 - D) * np.exp(-k_l * ovl * (1.0 - matched) * h)
            # 7. retention: loss per collapse and stripping above the limit
            loss = k_r * (a_x * s_a + c_x * s_c) / h
            if ovl > 0.0:
                loss += k_t * ovl
            if loss > 0.0:
                R = R * np.exp(-loss * h)
    while r < n_rec and rec_steps[r] == n_steps:
        _store(out, r, fields, N, A, C, X, D, R, J, pi_c, th_a, th_c, s_a, s_c, ar0, gam)
        r += 1


@njit(cache=True)
def cols(shear, pp1, P, grat, coc, fo, m, dt, rec_steps, fields):
    """One parameter set per column: shear (n_steps, n), pp1 (n_steps, n), P (20, n), grat/coc/fo (n,).
    Returns (n_fields, n_rec, n)."""
    n = shear.shape[1]
    out = np.zeros((fields.shape[0], rec_steps.shape[0], n))
    buf = np.zeros((fields.shape[0], rec_steps.shape[0]))
    for j in range(n):
        _traj(np.ascontiguousarray(shear[:, j]), np.ascontiguousarray(pp1[:, j]), np.ascontiguousarray(P[:, j]),
              grat[j], coc[j], fo[j], m, dt, rec_steps, fields, buf)
        out[:, :, j] = buf
    return out


@njit(cache=True)
def cols_len(shear, pp1, P, grat, coc, fo, m, dt, fields, lens):
    """As cols with every step recorded, but column j is integrated only for its first lens[j] steps
    (the rest of the output stays 0): the likelihood needs each protocol only up to its last observation."""
    n_steps, n = shear.shape
    out = np.zeros((fields.shape[0], n_steps, n))
    rec = np.arange(n_steps)
    buf = np.zeros((fields.shape[0], n_steps))
    for j in range(n):
        L = lens[j]
        _traj(np.ascontiguousarray(shear[:L, j]), np.ascontiguousarray(pp1[:L, j]), np.ascontiguousarray(P[:, j]),
              grat[j], coc[j], fo[j], m, dt, rec[:L], fields, buf)
        out[:, :L, j] = buf[:, :L]
    return out


@njit(cache=True, parallel=True)
def batch(paths, pp1, thetas, grat, coc, fo, m, dt, rec_steps, fields, out):
    """Every (path, parameter set) pair on one surface: paths (n_paths, n_steps), pp1 (n_paths, n_steps),
    thetas (n_sets, 20); out (n_paths, n_sets, n_fields, n_rec), any float dtype."""
    n_paths = paths.shape[0]
    n_sets = thetas.shape[0]
    nf = fields.shape[0]
    nr = rec_steps.shape[0]
    for q in prange(n_paths * n_sets):
        i = q // n_sets
        s = q - i * n_sets
        buf = np.empty((nf, nr))
        _traj(paths[i], pp1[i], thetas[s], grat, coc, fo, m, dt, rec_steps, fields, buf)
        out[i, s] = buf
