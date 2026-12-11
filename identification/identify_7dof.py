"""3-Stage Physically Consistent Dynamics Identification Solver for Generic 7-DOF Arms.

Pure NumPy implementation (zero SciPy / external solver dependencies):
  Stage 1: Static Gravity & JTS Sensor Calibration (s, o) from static workspace grid
  Stage 2: Axis-wise Stribeck + Coulomb + Viscous Friction via 1D-grid exact NNLS
  Stage 3: Dynamic Inertial Parameter Identification comparing:
           (a) Unconstrained Ridge/OLS baseline (demonstrates non-physical M(q) pitfall)
           (b) 4x4 Pseudo-Inertia Cholesky parameterization J_i = L_i L_i^T > 0
               optimized via analytical-gradient L-BFGS, guaranteeing M(q) > 0 globally.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from dynamics_model import (
    Generic7DofArm,
    cholesky_theta_to_params,
    params_to_cholesky_theta,
)


@dataclass
class FrictionParams:
    fc: np.ndarray
    fs: np.ndarray
    vs: np.ndarray
    fv: np.ndarray


def stack_regressors(arm: Generic7DofArm, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray) -> np.ndarray:
    """Build stacked regressor matrix [N*7, 70] for trajectory samples."""
    n = len(q)
    Y = np.empty((n * 7, 70), dtype=np.float64)
    for k in range(n):
        Y[7 * k : 7 * (k + 1), :] = arm.regressor(q[k], qd[k], qdd[k])
    return Y


def fit_jts_and_static_gravity(
    arm: Generic7DofArm,
    q_static: np.ndarray,
    tau_jts_raw: np.ndarray,
    pi_prior: np.ndarray,
    prior_reg: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calibrate per-joint JTS (scale s, offset o) against CAD prior.

    Model: tau_jts_raw_j = s_j * tau_grav_j(q) + o_j
    Returns (s[7], o[7], tau_static_calibrated[N, 7]).
    """
    n = len(q_static)
    tau_cad = np.array([arm.rnea(q_static[k], np.zeros(7), np.zeros(7), pi_prior) for k in range(n)])
    s = np.ones(7, dtype=np.float64)
    o = np.zeros(7, dtype=np.float64)
    for j in range(7):
        if np.std(tau_cad[:, j]) < 0.25:
            s[j] = 1.0
            o[j] = float(np.mean(tau_jts_raw[:, j] - tau_cad[:, j]))
        else:
            A = np.column_stack([tau_cad[:, j], np.ones(n)])
            AtA = A.T @ A + np.diag([prior_reg, 0.0])
            Atb = A.T @ tau_jts_raw[:, j] + np.array([prior_reg * 1.0, 0.0])
            sol = np.linalg.solve(AtA, Atb)
            s[j] = float(sol[0])
            o[j] = float(sol[1])
    tau_cal = (tau_jts_raw - o[None, :]) / s[None, :]
    return s, o, tau_cal


def _solve_nnls_3(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact non-negative least squares for 3 linear parameters via active-set enumeration."""
    best_x = np.zeros(3, dtype=np.float64)
    best_err = float(b @ b)
    AtA = A.T @ A
    Atb = A.T @ b
    for mask in range(1, 8):
        idx = [i for i in range(3) if (mask >> i) & 1]
        sub_A = AtA[np.ix_(idx, idx)] + 1e-9 * np.eye(len(idx))
        sub_x = np.linalg.solve(sub_A, Atb[idx])
        if np.all(sub_x >= 0.0):
            x = np.zeros(3, dtype=np.float64)
            x[idx] = sub_x
            r = A @ x - b
            err = float(r @ r)
            if err < best_err:
                best_err = err
                best_x = x
    return best_x, best_err


def fit_stribeck_friction(
    arm: Generic7DofArm,
    q_sweep: np.ndarray,
    qd_sweep: np.ndarray,
    qdd_sweep: np.ndarray,
    tau_meas: np.ndarray,
    pi_grav: np.ndarray,
) -> FrictionParams:
    """Fit per-joint Stribeck + Coulomb + viscous friction on constant-velocity segments.

    For each candidate Stribeck velocity vs on a log-spaced grid, [fc, fs - fc, fv]
    enters linearly and is solved globally via exact 3-variable NNLS.
    """
    n = len(q_sweep)
    tau_rb = np.array([arm.rnea(q_sweep[k], qd_sweep[k], qdd_sweep[k], pi_grav) for k in range(n)])
    tau_res = tau_meas - tau_rb

    fc = np.zeros(7)
    fs = np.zeros(7)
    vs = np.full(7, 0.08)
    fv = np.zeros(7)
    vs_grid = np.geomspace(0.02, 0.35, 24)

    for j in range(7):
        mask = (np.abs(qd_sweep[:, j]) > 0.015) & (np.abs(qdd_sweep[:, j]) < 0.25)
        if np.sum(mask) < 20:
            continue
        vj = qd_sweep[mask, j]
        tj = tau_res[mask, j]
        sgn = np.tanh(vj / 0.01)

        best_loss = float("inf")
        best_params = (0.0, 0.0, 0.08, 0.0)
        for vs_cand in vs_grid:
            phi_str = sgn * np.exp(-np.power(np.abs(vj) / vs_cand, 1.5))
            A = np.column_stack([sgn, phi_str, vj])
            x, err = _solve_nnls_3(A, tj)
            if err < best_loss:
                best_loss = err
                best_params = (float(x[0]), float(x[0] + x[1]), float(vs_cand), float(x[2]))
        fc[j], fs[j], vs[j], fv[j] = best_params

    return FrictionParams(fc=fc, fs=fs, vs=vs, fv=fv)


def fit_unconstrained_ols(
    Y_fit: np.ndarray,
    tau_fit_flat: np.ndarray,
    pi_prior: np.ndarray,
    reg: float = 1e-5,
) -> np.ndarray:
    """Classical weakly-regularized OLS baseline (prone to non-physical inertias under noise)."""
    A = Y_fit.T @ Y_fit + reg * np.eye(70)
    b = Y_fit.T @ tau_fit_flat + reg * pi_prior
    return np.linalg.solve(A, b)


def _cholesky_theta_val_and_pullback(theta10: np.ndarray, g_pi10: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Exact analytical gradient dL/dtheta10 given upstream gradient dL/dpi10."""
    L = np.zeros((4, 4), dtype=np.float64)
    exp_d = np.exp(np.clip(theta10[:4], -10.0, 4.0))
    for k in range(4):
        L[k, k] = exp_d[k] + eps
    L[1, 0] = theta10[4]
    L[2, 0] = theta10[5]
    L[2, 1] = theta10[6]
    L[3, 0] = theta10[7]
    L[3, 1] = theta10[8]
    L[3, 2] = theta10[9]

    # Upstream gradient w.r.t. symmetric I_org (3x3)
    # pi[4..9] = [Ixx, Ixy, Ixz, Iyy, Iyz, Izz]
    G_I = np.array(
        [
            [g_pi10[4], 0.5 * g_pi10[5], 0.5 * g_pi10[6]],
            [0.5 * g_pi10[5], g_pi10[7], 0.5 * g_pi10[8]],
            [0.5 * g_pi10[6], 0.5 * g_pi10[8], g_pi10[9]],
        ],
        dtype=np.float64,
    )
    # I_org = tr(Sigma)*E3 - Sigma => G_Sigma = tr(G_I)*E3 - G_I
    G_Sigma = np.trace(G_I) * np.eye(3) - G_I

    G_J = np.zeros((4, 4), dtype=np.float64)
    G_J[:3, :3] = G_Sigma
    G_J[:3, 3] = 0.5 * g_pi10[1:4]
    G_J[3, :3] = 0.5 * g_pi10[1:4]
    G_J[3, 3] = g_pi10[0]

    # J = L @ L.T => G_L = 2 * G_J @ L
    G_L = 2.0 * (G_J @ L)

    g_theta = np.zeros(10, dtype=np.float64)
    for k in range(4):
        g_theta[k] = G_L[k, k] * exp_d[k]
    g_theta[4] = G_L[1, 0]
    g_theta[5] = G_L[2, 0]
    g_theta[6] = G_L[2, 1]
    g_theta[7] = G_L[3, 0]
    g_theta[8] = G_L[3, 1]
    g_theta[9] = G_L[3, 2]
    return g_theta


def _lbfgs_minimize(
    val_and_grad,
    x0: np.ndarray,
    maxiter: int = 250,
    m: int = 12,
    gtol: float = 1e-8,
) -> np.ndarray:
    """Clean pure-NumPy two-loop L-BFGS with Armijo backtracking line search."""
    x = x0.copy()
    f, g = val_and_grad(x)
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []

    for _ in range(maxiter):
        gnorm = float(np.linalg.norm(g))
        if gnorm < gtol:
            break

        # Two-loop recursion
        q = g.copy()
        alphas = []
        for s, y in reversed(list(zip(s_hist, y_hist))):
            rho = 1.0 / float(y @ s)
            a = rho * float(s @ q)
            alphas.append(a)
            q -= a * y
        if s_hist:
            s_last, y_last = s_hist[-1], y_hist[-1]
            gamma = float(s_last @ y_last) / max(float(y_last @ y_last), 1e-18)
            r = gamma * q
        else:
            r = q / max(gnorm, 1.0)
        for (s, y), a in zip(zip(s_hist, y_hist), reversed(alphas)):
            rho = 1.0 / float(y @ s)
            b = rho * float(y @ r)
            r += s * (a - b)
        d = -r

        slope = float(g @ d)
        if slope >= 0.0:
            d = -g
            slope = float(g @ d)
            s_hist.clear()
            y_hist.clear()

        # Armijo backtracking line search
        step = 1.0
        accepted = False
        for _ in range(25):
            x_new = x + step * d
            f_new, g_new = val_and_grad(x_new)
            if np.isfinite(f_new) and f_new <= f + 1e-4 * step * slope:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

        s = x_new - x
        y = g_new - g
        sy = float(s @ y)
        if sy > 1e-14:
            if len(s_hist) >= m:
                s_hist.pop(0)
                y_hist.pop(0)
            s_hist.append(s)
            y_hist.append(y)
        x, f, g = x_new, f_new, g_new

    return x


def fit_physical_spd_inertia(
    Y_static: np.ndarray,
    tau_static_flat: np.ndarray,
    Y_dyn: np.ndarray,
    tau_dyn_rb_flat: np.ndarray,
    pi_prior: np.ndarray,
    w_static: float = 4.0,
    w_prior: float = 0.05,
    maxiter: int = 250,
) -> np.ndarray:
    """Joint static + dynamic identification parameterized via 4x4 Cholesky pseudo-inertia.

    Guarantees strict physical consistency and M(q) > 0 everywhere.
    """
    n_dyn = max(1, len(tau_dyn_rb_flat))
    n_stat = max(1, len(tau_static_flat))

    H = (Y_dyn.T @ Y_dyn) / n_dyn + (w_static / n_stat) * (Y_static.T @ Y_static) + w_prior * np.eye(70)
    g_vec = (
        (Y_dyn.T @ tau_dyn_rb_flat) / n_dyn
        + (w_static / n_stat) * (Y_static.T @ tau_static_flat)
        + w_prior * pi_prior
    )
    c0 = (
        float(tau_dyn_rb_flat @ tau_dyn_rb_flat) / n_dyn
        + (w_static / n_stat) * float(tau_static_flat @ tau_static_flat)
        + w_prior * float(pi_prior @ pi_prior)
    )

    theta0 = np.concatenate([params_to_cholesky_theta(pi_prior[10 * i : 10 * (i + 1)]) for i in range(7)])

    def unpack(theta: np.ndarray) -> np.ndarray:
        pi = np.empty(70, dtype=np.float64)
        for i in range(7):
            pi[10 * i : 10 * (i + 1)] = cholesky_theta_to_params(theta[10 * i : 10 * (i + 1)])
        return pi

    def val_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        pi = unpack(theta)
        Hp = H @ pi
        val = float(pi @ Hp - 2.0 * (g_vec @ pi) + c0)
        g_pi = 2.0 * (Hp - g_vec)
        g_theta = np.empty(70, dtype=np.float64)
        for i in range(7):
            g_theta[10 * i : 10 * (i + 1)] = _cholesky_theta_val_and_pullback(
                theta[10 * i : 10 * (i + 1)], g_pi[10 * i : 10 * (i + 1)]
            )
        return val, g_theta

    theta_opt = _lbfgs_minimize(val_and_grad, theta0, maxiter=maxiter)
    return unpack(theta_opt)


def min_mass_matrix_eigenvalue(arm: Generic7DofArm, pi_all: np.ndarray, q_samples: np.ndarray) -> float:
    """Compute the global minimum eigenvalue of M(q) across a set of test configurations."""
    lam_min = float("inf")
    for q in q_samples:
        M = arm.mass_matrix(q, pi_all)
        eigs = np.linalg.eigvalsh(0.5 * (M + M.T))
        lam_min = min(lam_min, float(eigs[0]))
    return lam_min
