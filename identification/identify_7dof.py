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
    asymmetric_stribeck_friction,
    cholesky_theta_to_params,
    gravity_vector_from_tilt,
    parallel_axis_shift_origin_prior,
    params_to_cholesky_theta,
    params_to_pseudo_inertia,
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


# =============================================================================
# Dual-Chain (A-chain JTS / B-chain Motor) Physically Consistent Identification
# =============================================================================


@dataclass
class Stage3ACalibrationResult:
    """Result of Stage 3A unbiased sensor-space static calibration."""

    m_hat: np.ndarray  # (7,) identified link masses [kg]
    com_hat: np.ndarray  # (7, 3) identified link CoMs [m]
    pi_stage3a: np.ndarray  # (70,) Parallel-Axis-shifted inertial prior for Stage 3B
    s_hat: np.ndarray  # (7,) JTS scale factors
    o_hat: np.ndarray  # (7,) JTS zero offsets [N*m]
    tilt_rx_rad: float  # base-frame gravity roll tilt [rad]
    tilt_ry_rad: float  # base-frame gravity pitch tilt [rad]
    gravity_hat: np.ndarray  # (3,) tilted gravity vector in base frame [m/s^2]
    hysteresis_hat: np.ndarray  # (7,) approach-direction static hysteresis [N*m]
    tau_static_cal: np.ndarray  # (N, 7) calibrated static JTS torques [N*m]
    rms_sensor_space_nm: np.ndarray  # (7,) per-joint sensor-space RMS residual [N*m]


@dataclass
class AsymmetricStribeckParams:
    """Direction-asymmetric B-chain Stribeck friction + reflected rotor inertia."""

    fc_pos: np.ndarray
    fs_pos: np.ndarray
    vs_pos: np.ndarray
    fv_pos: np.ndarray
    fc_neg: np.ndarray
    fs_neg: np.ndarray
    vs_neg: np.ndarray
    fv_neg: np.ndarray
    armature: np.ndarray  # (7,) reflected rotor inertia [kg*m^2]
    motor_tare: np.ndarray  # (7,) per-run motor torque bias [N*m]


def fit_stage3a_unbiased_sensor_space(
    arm: Generic7DofArm,
    q_static: np.ndarray,
    tau_jts_raw: np.ndarray,
    pi_cad: np.ndarray,
    approach_sign: np.ndarray | None = None,
    s_ref: np.ndarray | None = None,
    estimate_tilt: bool = True,
    mass_rel_bound: float = 0.04,
    com_bound_m: float = 0.06,
    s_bound_rel: float = 0.12,
    tilt_bound_rad: float = 0.08,
    w_mass_prior: float = 20.0,
    w_com_prior: float = 5.0,
    w_s_prior: float = 2.0,
    w_tilt_prior: float = 1.0,
    maxiter: int = 250,
) -> Stage3ACalibrationResult:
    """Stage 3A: Unbiased sensor-space static calibration (A-chain JTS).

    Jointly identifies:
      - Tightly CAD-anchored link masses m_i (within +/- mass_rel_bound)
      - Bounded link CoM offsets c_i (within +/- com_bound_m)
      - JTS per-joint scale/offset (s_j, o_j) using UNBIASED sensor-space residuals:
            r_j = (s_j * tau_g_j(q) + o_j - tau_raw_j) / |s_ref_j|
        which avoids the 1/s scale-inflation trap of physical-space residuals.
      - Optional 2-DOF base-mounting gravity tilt (rx, ry) via exact linear gravity
        basis decomposition Y_g(q; g) = gx*Y_gx + gy*Y_gy + gz*Y_gz.
      - Optional approach-direction static hysteresis separation.

    Returns a Stage3ACalibrationResult whose `pi_stage3a` already shifts CAD origin
    inertias via the Parallel Axis Theorem for Stage 3B.
    """
    q_arr = np.asarray(q_static, dtype=np.float64)
    tau_raw = np.asarray(tau_jts_raw, dtype=np.float64)
    n_poses = len(q_arr)
    g0 = float(np.linalg.norm(arm.gravity))

    s_ref_arr = np.ones(7, dtype=np.float64) if s_ref is None else np.asarray(s_ref, dtype=np.float64).copy()
    s_ref_abs = np.maximum(np.abs(s_ref_arr), 1e-3)

    m_cad = np.array([float(pi_cad[10 * i]) for i in range(7)], dtype=np.float64)
    c_cad = np.array([pi_cad[10 * i + 1 : 10 * i + 4] / max(float(pi_cad[10 * i]), 1e-6) for i in range(7)], dtype=np.float64)

    # Precompute exact gravity basis regressors for the 28 (m, h) columns
    mh_cols = [10 * i + k for i in range(7) for k in range(4)]
    Y_gx = np.empty((n_poses, 7, 28), dtype=np.float64)
    Y_gy = np.empty((n_poses, 7, 28), dtype=np.float64)
    Y_gz = np.empty((n_poses, 7, 28), dtype=np.float64)
    for k in range(n_poses):
        ygx, ygy, ygz = arm.gravity_basis_regressors(q_arr[k])
        Y_gx[k] = ygx[:, mh_cols]
        Y_gy[k] = ygy[:, mh_cols]
        Y_gz[k] = ygz[:, mh_cols]

    # Detect joints with negligible nominal gravity excitation (e.g., vertical J1)
    # and anchor their JTS scale to s_ref to prevent tilt/scale collinearity.
    tau_g_cad = np.array([arm.rnea(q_arr[k], np.zeros(7), np.zeros(7), pi_cad) for k in range(n_poses)])
    s_free_mask = np.std(tau_g_cad, axis=0) >= 0.35

    has_hyst = approach_sign is not None
    app_arr = np.asarray(approach_sign, dtype=np.float64) if has_hyst else np.zeros((n_poses, 7), dtype=np.float64)
    if app_arr.ndim == 1:
        app_arr = np.repeat(app_arr[:, None], 7, axis=1)

    # Decision vector layout:
    # [0:7]   u_m   (7)
    # [7:28]  u_c   (21)
    # [28:35] u_s   (7)
    # [35:42] o     (7)
    # [42:44] u_tilt (2)
    # [44:51] hyst  (7)
    x0 = np.zeros(51, dtype=np.float64)
    # Initialize offset o to mean(tau_raw - s_ref * tau_g_cad)
    x0[35:42] = np.mean(tau_raw - s_ref_arr[None, :] * tau_g_cad, axis=0)

    def unpack(x: np.ndarray) -> tuple:
        th_m = np.tanh(x[0:7])
        th_c = np.tanh(x[7:28]).reshape(7, 3)
        th_s = np.tanh(x[28:35])
        m = m_cad * (1.0 + mass_rel_bound * th_m)
        c = c_cad + com_bound_m * th_c
        s = np.where(s_free_mask, s_ref_arr * (1.0 + s_bound_rel * th_s), s_ref_arr)
        o = x[35:42]
        if estimate_tilt:
            th_t = np.tanh(x[42:44])
            rx = float(tilt_bound_rad * th_t[0])
            ry = float(tilt_bound_rad * th_t[1])
        else:
            th_t = np.zeros(2, dtype=np.float64)
            rx, ry = 0.0, 0.0
        hyst = x[44:51] if has_hyst else np.zeros(7, dtype=np.float64)
        return m, c, s, o, rx, ry, hyst, th_m, th_c, th_s, th_t

    def val_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        m, c, s, o, rx, ry, hyst, th_m, th_c, th_s, th_t = unpack(x)

        # Gravity vector g(rx, ry) = R_y(ry) R_x(rx) [0, 0, -g0]^T
        # Closed-form: gx = -g0 * cos(rx) * sin(ry), gy = g0 * sin(rx), gz = -g0 * cos(rx) * cos(ry)
        crx, srx = np.cos(rx), np.sin(rx)
        cry, sry = np.cos(ry), np.sin(ry)
        gx = -g0 * crx * sry
        gy = g0 * srx
        gz = -g0 * crx * cry
        dg_drx = np.array([g0 * srx * sry, g0 * crx, g0 * srx * cry], dtype=np.float64)
        dg_dry = np.array([-g0 * crx * cry, 0.0, g0 * crx * sry], dtype=np.float64)

        pi_mh = np.empty(28, dtype=np.float64)
        for i in range(7):
            pi_mh[4 * i] = m[i]
            pi_mh[4 * i + 1 : 4 * i + 4] = m[i] * c[i]

        # tau_g(q) = (gx*Y_gx + gy*Y_gy + gz*Y_gz) @ pi_mh
        Y_g = gx * Y_gx + gy * Y_gy + gz * Y_gz  # (N, 7, 28)
        tau_g = np.einsum("njp,p->nj", Y_g, pi_mh)  # (N, 7)

        pred = s[None, :] * tau_g + o[None, :] + hyst[None, :] * app_arr
        resid = (pred - tau_raw) / s_ref_abs[None, :]
        n_tot = float(n_poses * 7)
        loss_data = float(np.sum(resid * resid)) / n_tot

        # Regularization priors (anchored to CAD & nominal calibration)
        rel_dm = (m - m_cad) / np.maximum(m_cad, 1e-3)
        dc = c - c_cad
        rel_ds = np.where(s_free_mask, (s - s_ref_arr) / s_ref_abs, 0.0)
        loss_reg = (
            w_mass_prior * float(np.sum(rel_dm * rel_dm))
            + w_com_prior * float(np.sum(dc * dc))
            + w_s_prior * float(np.sum(rel_ds * rel_ds))
            + (w_tilt_prior * (rx * rx + ry * ry) if estimate_tilt else 0.0)
        )
        loss = loss_data + loss_reg

        # Backpropagate gradient
        d_pred = (2.0 / n_tot) * resid / s_ref_abs[None, :]  # (N, 7)
        d_tau_g = d_pred * s[None, :]  # (N, 7)

        grad = np.zeros(51, dtype=np.float64)
        # o gradient
        grad[35:42] = np.sum(d_pred, axis=0)
        # hyst gradient
        if has_hyst:
            grad[44:51] = np.sum(d_pred * app_arr, axis=0)
        # s gradient
        d_s = np.sum(d_pred * tau_g, axis=0) + 2.0 * w_s_prior * rel_ds / s_ref_abs
        grad[28:35] = np.where(s_free_mask, d_s * (s_ref_arr * s_bound_rel * (1.0 - th_s * th_s)), 0.0)

        # pi_mh gradient -> m and c
        d_pi_mh = np.einsum("nj,njp->p", d_tau_g, Y_g)
        d_m = np.empty(7, dtype=np.float64)
        d_c = np.empty((7, 3), dtype=np.float64)
        for i in range(7):
            d_hi = d_pi_mh[4 * i + 1 : 4 * i + 4]
            d_m[i] = d_pi_mh[4 * i] + float(d_hi @ c[i]) + 2.0 * w_mass_prior * rel_dm[i] / max(m_cad[i], 1e-3)
            d_c[i] = d_hi * m[i] + 2.0 * w_com_prior * dc[i]
        grad[0:7] = d_m * (m_cad * mass_rel_bound * (1.0 - th_m * th_m))
        grad[7:28] = (d_c * (com_bound_m * (1.0 - th_c * th_c))).reshape(-1)

        # tilt gradient
        if estimate_tilt:
            tgx = np.einsum("njp,p->nj", Y_gx, pi_mh)
            tgy = np.einsum("njp,p->nj", Y_gy, pi_mh)
            tgz = np.einsum("njp,p->nj", Y_gz, pi_mh)
            d_gx = float(np.sum(d_tau_g * tgx))
            d_gy = float(np.sum(d_tau_g * tgy))
            d_gz = float(np.sum(d_tau_g * tgz))
            d_rx = d_gx * dg_drx[0] + d_gy * dg_drx[1] + d_gz * dg_drx[2] + 2.0 * w_tilt_prior * rx
            d_ry = d_gx * dg_dry[0] + d_gy * dg_dry[1] + d_gz * dg_dry[2] + 2.0 * w_tilt_prior * ry
            grad[42] = d_rx * tilt_bound_rad * (1.0 - th_t[0] * th_t[0])
            grad[43] = d_ry * tilt_bound_rad * (1.0 - th_t[1] * th_t[1])

        return loss, grad

    x_opt = _lbfgs_minimize(val_and_grad, x0, maxiter=maxiter, gtol=1e-9)
    m_hat, com_hat, s_hat, o_hat, rx_hat, ry_hat, hyst_hat, *_ = unpack(x_opt)
    g_hat = gravity_vector_from_tilt(rx_hat, ry_hat, g0=g0)
    pi_stage3a = parallel_axis_shift_origin_prior(pi_cad, m_hat, com_hat)

    # Calibrated static torques in physical frame & sensor-space RMS
    tau_g_hat = np.empty((n_poses, 7), dtype=np.float64)
    pi_mh_hat = np.empty(28, dtype=np.float64)
    for i in range(7):
        pi_mh_hat[4 * i] = m_hat[i]
        pi_mh_hat[4 * i + 1 : 4 * i + 4] = m_hat[i] * com_hat[i]
    Y_g_hat = g_hat[0] * Y_gx + g_hat[1] * Y_gy + g_hat[2] * Y_gz
    tau_g_hat = np.einsum("njp,p->nj", Y_g_hat, pi_mh_hat)
    pred_raw = s_hat[None, :] * tau_g_hat + o_hat[None, :] + hyst_hat[None, :] * app_arr
    rms_sensor = np.sqrt(np.mean(((pred_raw - tau_raw) / s_ref_abs[None, :]) ** 2, axis=0))
    tau_static_cal = (tau_raw - o_hat[None, :] - hyst_hat[None, :] * app_arr) / s_hat[None, :]

    return Stage3ACalibrationResult(
        m_hat=m_hat,
        com_hat=com_hat,
        pi_stage3a=pi_stage3a,
        s_hat=s_hat,
        o_hat=o_hat,
        tilt_rx_rad=rx_hat,
        tilt_ry_rad=ry_hat,
        gravity_hat=g_hat,
        hysteresis_hat=hyst_hat,
        tau_static_cal=tau_static_cal,
        rms_sensor_space_nm=rms_sensor,
    )


def fit_stage3b_loewner_sdp_or_spd(
    Y_static: np.ndarray,
    tau_static_cal_flat: np.ndarray,
    Y_dyn: np.ndarray,
    tau_dyn_rb_flat: np.ndarray,
    pi_stage3a: np.ndarray,
    loewner_lo: float = 0.45,
    loewner_hi: float = 2.20,
    w_static: float = 4.0,
    w_prior: float = 0.05,
    use_sdp: bool = True,
    maxiter: int = 250,
) -> tuple[np.ndarray, str]:
    """Stage 3B: Centroidal Pseudo-Inertia Loewner-Bounded SDP (with pure-NumPy SPD fallback).

    Preserves Stage 3A's identified (m_i, c_i) and optimizes each link's 3x3 centroidal
    second-moment matrix Sigma_{C,i} subject to the Loewner box constraint:
        loewner_lo * Sigma_{C,prior,i} <= Sigma_{C,i} <= loewner_hi * Sigma_{C,prior,i}.
    By Schur complement, m_i > 0 and Sigma_{C,i} > 0 guarantee that the 4x4 pseudo-inertia
    J_i is strictly positive definite (M(q) > 0 everywhere) while preventing boundary
    collapse to 1e-5.

    If `cvxpy` is installed and `use_sdp=True`, solves the exact convex SDP; otherwise
    falls back to the pure-NumPy Cholesky-SPD L-BFGS solver initialized at `pi_stage3a`.
    """
    if use_sdp:
        try:
            import cvxpy as cp  # type: ignore

            n_dyn = max(1, len(tau_dyn_rb_flat))
            # Extract fixed (m_i, c_i) and centroidal Sigma_{C,prior,i} from pi_stage3a
            m_fix = np.empty(7, dtype=np.float64)
            c_fix = np.empty((7, 3), dtype=np.float64)
            sig_c_prior = []
            for i in range(7):
                p = pi_stage3a[10 * i : 10 * (i + 1)]
                mi = float(p[0])
                ci = p[1:4] / max(mi, 1e-6)
                m_fix[i] = mi
                c_fix[i] = ci
                J_org = params_to_pseudo_inertia(p)
                # Schur complement gives centroidal second-moment matrix Sigma_C = Sigma_O - m c c^T
                sig_c = J_org[:3, :3] - mi * np.outer(ci, ci)
                eigvals, eigvecs = np.linalg.eigh(0.5 * (sig_c + sig_c.T))
                sig_c = (eigvecs * np.maximum(eigvals, 1e-6)) @ eigvecs.T
                sig_c_prior.append(sig_c)

            # Build convex variables: 7 symmetric 3x3 Sigma_C matrices
            sig_vars = [cp.Variable((3, 3), symmetric=True) for _ in range(7)]
            constraints = []
            pi_expr_list = []
            reg_terms = []

            for i in range(7):
                mi = m_fix[i]
                ci = c_fix[i]
                sc_p = sig_c_prior[i]
                sc_v = sig_vars[i]
                constraints.append(sc_v >> loewner_lo * sc_p)
                constraints.append(sc_v << loewner_hi * sc_p)

                # Origin inertia I_O = (tr(Sigma_C)*I - Sigma_C) + m*(||c||^2 I - c c^T)
                tr_sc = cp.trace(sc_v)
                shift = mi * (float(ci @ ci) * np.eye(3) - np.outer(ci, ci))
                I_org = tr_sc * np.eye(3) - sc_v + shift
                hi = mi * ci
                pi_expr_list.extend(
                    [
                        mi,
                        hi[0],
                        hi[1],
                        hi[2],
                        I_org[0, 0],
                        I_org[0, 1],
                        I_org[0, 2],
                        I_org[1, 1],
                        I_org[1, 2],
                        I_org[2, 2],
                    ]
                )
                scale_i = max(float(np.trace(sc_p)), 1e-4)
                reg_terms.append(cp.sum_squares(sc_v - sc_p) / (scale_i * scale_i))

            pi_vec = cp.hstack(pi_expr_list)
            # Compress normal equations via thin QR or Cholesky for fast SDP solve
            H_dyn = (Y_dyn.T @ Y_dyn) / n_dyn
            g_dyn = (Y_dyn.T @ tau_dyn_rb_flat) / n_dyn
            eig_h, vec_h = np.linalg.eigh(0.5 * (H_dyn + H_dyn.T))
            eig_h = np.maximum(eig_h, 0.0)
            H_sqrt = (vec_h * np.sqrt(eig_h)).T
            data_term = cp.sum_squares(H_sqrt @ pi_vec) - 2.0 * (g_dyn @ pi_vec)
            obj = cp.Minimize(data_term + w_prior * cp.sum(reg_terms))
            prob = cp.Problem(obj, constraints)
            prob.solve(solver=cp.CLARABEL, verbose=False)
            if prob.status in ("optimal", "optimal_inaccurate") and pi_vec.value is not None:
                return np.asarray(pi_vec.value, dtype=np.float64), "cvxpy_loewner_sdp"
        except Exception:
            pass

    # Pure-NumPy fallback: Cholesky-SPD L-BFGS anchored to Stage 3A Parallel-Axis prior
    pi_spd = fit_physical_spd_inertia(
        Y_static,
        tau_static_cal_flat,
        Y_dyn,
        tau_dyn_rb_flat,
        pi_stage3a,
        w_static=w_static,
        w_prior=w_prior,
        maxiter=maxiter,
    )
    return pi_spd, "numpy_cholesky_spd"


def _fit_one_side_stribeck_1d(
    qd_j: np.ndarray,
    tau_j: np.ndarray,
    v_eps: float = 0.01,
    delta: float = 1.5,
) -> tuple[float, float, float, float]:
    """Fit positive-or-negative side (fc, fs, vs, fv) via 1D-grid exact 3-var NNLS."""
    vs_grid = np.geomspace(0.02, 0.35, 25)
    best_err = float("inf")
    best_params = (0.2, 0.3, 0.08, 0.2)
    sgn = np.tanh(qd_j / v_eps)
    abs_v = np.abs(qd_j)

    for vs_val in vs_grid:
        exp_term = np.exp(-np.power(abs_v / vs_val, delta))
        phi = np.column_stack([sgn, sgn * exp_term, qd_j])
        w, err = _solve_nnls_3(phi, tau_j)
        if err < best_err:
            best_err = err
            best_params = (float(w[0]), float(w[0] + w[1]), float(vs_val), float(w[2]))
    return best_params


def fit_bchain_asymmetric_stribeck_and_armature(
    qd_sweep: np.ndarray,
    tau_trans_sweep: np.ndarray,
    qd_dyn: np.ndarray,
    qdd_dyn: np.ndarray,
    tau_trans_dyn: np.ndarray,
    vel_min: float = 0.012,
    v_eps: float = 0.01,
    delta: float = 1.5,
) -> AsymmetricStribeckParams:
    """B-chain decoupled identification on transmission torque tau_trans = tau_motor - tau_JTS_cal.

    Step 1: Fits direction-asymmetric Stribeck friction (fc+/-, fs+/-, vs+/-, fv+/-)
            on constant-velocity sweep segments where rotor inertia armature * qdd == 0.
    Step 2: Locks the fitted Stribeck friction and solves for non-negative reflected
            rotor inertia (armature >= 0) and per-run motor torque tare on dynamic Fourier data:
                tau_trans_dyn - tau_fric(qd_dyn) ~= armature * qdd_dyn + motor_tare.
    """
    fc_pos, fs_pos, vs_pos, fv_pos = [np.zeros(7, dtype=np.float64) for _ in range(4)]
    fc_neg, fs_neg, vs_neg, fv_neg = [np.zeros(7, dtype=np.float64) for _ in range(4)]

    for j in range(7):
        pos_mask = qd_sweep[:, j] > vel_min
        neg_mask = qd_sweep[:, j] < -vel_min
        both_mask = np.abs(qd_sweep[:, j]) > vel_min

        if np.sum(pos_mask) >= 12:
            fc_pos[j], fs_pos[j], vs_pos[j], fv_pos[j] = _fit_one_side_stribeck_1d(
                qd_sweep[pos_mask, j], tau_trans_sweep[pos_mask, j], v_eps=v_eps, delta=delta
            )
        elif np.sum(both_mask) >= 12:
            fc_pos[j], fs_pos[j], vs_pos[j], fv_pos[j] = _fit_one_side_stribeck_1d(
                qd_sweep[both_mask, j], tau_trans_sweep[both_mask, j], v_eps=v_eps, delta=delta
            )

        if np.sum(neg_mask) >= 12:
            fc_neg[j], fs_neg[j], vs_neg[j], fv_neg[j] = _fit_one_side_stribeck_1d(
                qd_sweep[neg_mask, j], tau_trans_sweep[neg_mask, j], v_eps=v_eps, delta=delta
            )
        else:
            fc_neg[j], fs_neg[j], vs_neg[j], fv_neg[j] = fc_pos[j], fs_pos[j], vs_pos[j], fv_pos[j]

    # Step 2: Subtract locked asymmetric friction and solve for armature >= 0 + motor_tare
    tau_fric_dyn = asymmetric_stribeck_friction(
        qd_dyn, fc_pos, fs_pos, vs_pos, fv_pos, fc_neg, fs_neg, vs_neg, fv_neg, v_eps=v_eps, delta=delta
    )
    tau_resid = tau_trans_dyn - tau_fric_dyn
    armature = np.zeros(7, dtype=np.float64)
    motor_tare = np.zeros(7, dtype=np.float64)

    for j in range(7):
        A = np.column_stack([qdd_dyn[:, j], np.ones(len(qdd_dyn), dtype=np.float64)])
        y = tau_resid[:, j]
        # Unconstrained 2x2 least squares, then clamp armature >= 0 and refit tare if clamped
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        if sol[0] >= 0.0:
            armature[j] = float(sol[0])
            motor_tare[j] = float(sol[1])
        else:
            armature[j] = 0.0
            motor_tare[j] = float(np.mean(y))

    return AsymmetricStribeckParams(
        fc_pos=fc_pos,
        fs_pos=fs_pos,
        vs_pos=vs_pos,
        fv_pos=fv_pos,
        fc_neg=fc_neg,
        fs_neg=fs_neg,
        vs_neg=vs_neg,
        fv_neg=fv_neg,
        armature=armature,
        motor_tare=motor_tare,
    )
