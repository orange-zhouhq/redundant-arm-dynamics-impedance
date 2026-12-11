#!/usr/bin/env python3
"""End-to-End Synthetic Benchmark for 3-Stage 7-DOF Dynamics Identification.

Loads the generated 200 Hz trajectories (static grid, Stribeck sweeps, 5-harmonic Fourier),
simulates a perturbed ground-truth 7-DOF arm with:
  - perturbed link masses/CoMs/inertias (~15-25% off CAD prior)
  - JTS per-joint scale/offset miscalibration
  - nonlinear Stribeck + Coulomb + viscous friction
  - zero-mean Gaussian torque sensor noise

Runs the full 3-stage identification pipeline and compares:
  (1) Unconstrained OLS baseline vs
  (2) Physical-Consistency Cholesky-SPD identification (M(q) > 0 guaranteed)
on both the held-out validation Fourier segment and random workspace M(q) eigenvalue checks.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dynamics_model import Generic7DofArm, cholesky_theta_to_params, params_to_cholesky_theta, stribeck_friction
from identify_7dof import (
    fit_jts_and_static_gravity,
    fit_physical_spd_inertia,
    fit_stribeck_friction,
    fit_unconstrained_ols,
    min_mass_matrix_eigenvalue,
    stack_regressors,
)


def central_diff(q: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    qd = np.gradient(q, dt, axis=0)
    qdd = np.gradient(qd, dt, axis=0)
    return qd, qdd


def run_benchmark(traj_dir: Path) -> dict:
    rng = np.random.default_rng(42)
    arm = Generic7DofArm.default_srs()
    pi_cad = arm.default_cad_params()

    # Construct physically consistent ground-truth inertial parameters (~15% perturbed from CAD)
    theta_cad = np.concatenate([params_to_cholesky_theta(pi_cad[10 * i : 10 * (i + 1)]) for i in range(7)])
    theta_true = theta_cad + rng.normal(0.0, 0.08, size=theta_cad.shape)
    pi_true = np.concatenate([cholesky_theta_to_params(theta_true[10 * i : 10 * (i + 1)]) for i in range(7)])

    # Ground-truth JTS calibration & Stribeck friction
    s_true = np.array([1.0, 0.94, 1.05, 0.96, 1.04, 0.93, 1.06])
    o_true = np.array([0.45, -1.85, 0.60, -0.95, 0.35, -0.40, 0.22])
    fc_true = np.array([1.40, 1.65, 1.05, 1.15, 0.70, 0.55, 0.40])
    fs_true = fc_true + np.array([0.75, 0.85, 0.55, 0.60, 0.35, 0.28, 0.22])
    vs_true = np.array([0.07, 0.08, 0.07, 0.08, 0.09, 0.09, 0.10])
    fv_true = np.array([1.80, 2.10, 1.30, 1.40, 0.85, 0.65, 0.50])
    noise_std = 0.18  # N*m sensor noise

    # 1) Static poses
    static_poses = np.asarray(
        json.loads((traj_dir / "static_grid_poses.json").read_text(encoding="utf-8"))["poses"],
        dtype=np.float64,
    )
    tau_static_true = np.array([arm.rnea(q, np.zeros(7), np.zeros(7), pi_true) for q in static_poses])
    tau_static_jts = tau_static_true * s_true[None, :] + o_true[None, :] + rng.normal(0.0, noise_std * 0.4, tau_static_true.shape)

    # 2) Stribeck sweeps (subsample to 25 Hz for fast benchmark)
    arr_str = np.loadtxt(traj_dir / "stribeck_200Hz.csv", delimiter=",", skiprows=1)
    q_str_full = arr_str[:, 1:8]
    qd_str_full, qdd_str_full = central_diff(q_str_full, 1.0 / 200.0)
    q_str, qd_str, qdd_str = q_str_full[::8], qd_str_full[::8], qdd_str_full[::8]
    tau_str_rb = np.array([arm.rnea(q_str[k], qd_str[k], qdd_str[k], pi_true) for k in range(len(q_str))])
    tau_str_fric = stribeck_friction(qd_str, fc_true, fs_true, vs_true, fv_true)
    tau_str_jts = (tau_str_rb + tau_str_fric) * s_true[None, :] + o_true[None, :] + rng.normal(0.0, noise_std, tau_str_rb.shape)

    # 3) Dynamic Fourier (fit + independent validation, subsample to 40 Hz)
    arr_f = np.loadtxt(traj_dir / "fourier_ident_200Hz.csv", delimiter=",", skiprows=1)
    meta_f = json.loads((traj_dir / "fourier_ident_meta.json").read_text(encoding="utf-8"))
    t_f = arr_f[:, 0]
    q_f = arr_f[:, 1:8]
    qd_f, qdd_f = central_diff(q_f, 1.0 / 200.0)

    fit_mask = (t_f >= meta_f["fit_start_s"]) & (t_f <= meta_f["fit_end_s"])
    val_mask = (t_f >= meta_f["validation_start_s"]) & (t_f <= meta_f["validation_end_s"])

    q_fit, qd_fit, qdd_fit = q_f[fit_mask][::5], qd_f[fit_mask][::5], qdd_f[fit_mask][::5]
    q_val, qd_val, qdd_val = q_f[val_mask][::5], qd_f[val_mask][::5], qdd_f[val_mask][::5]

    tau_fit_rb = np.array([arm.rnea(q_fit[k], qd_fit[k], qdd_fit[k], pi_true) for k in range(len(q_fit))])
    tau_fit_fric = stribeck_friction(qd_fit, fc_true, fs_true, vs_true, fv_true)
    tau_fit_jts = (tau_fit_rb + tau_fit_fric) * s_true[None, :] + o_true[None, :] + rng.normal(0.0, noise_std, tau_fit_rb.shape)

    tau_val_rb = np.array([arm.rnea(q_val[k], qd_val[k], qdd_val[k], pi_true) for k in range(len(q_val))])
    tau_val_fric = stribeck_friction(qd_val, fc_true, fs_true, vs_true, fv_true)
    tau_val_meas_true = tau_val_rb + tau_val_fric

    # ---- Run 3-Stage Identification ----
    # Stage 1: JTS (s, o) calibration
    s_hat, o_hat, tau_static_cal = fit_jts_and_static_gravity(arm, static_poses, tau_static_jts, pi_cad)
    # Apply calibrated sensor model to sweep & dynamic measurements
    tau_str_cal = (tau_str_jts - o_hat[None, :]) / s_hat[None, :]
    tau_fit_cal = (tau_fit_jts - o_hat[None, :]) / s_hat[None, :]

    # Stage 1b: Initial static+CAD prior refine for friction separation
    Y_static = stack_regressors(arm, static_poses, np.zeros_like(static_poses), np.zeros_like(static_poses))
    Y_fit = stack_regressors(arm, q_fit, qd_fit, qdd_fit)
    Y_val = stack_regressors(arm, q_val, qd_val, qdd_val)

    # First pass friction using CAD-anchored static gravity
    pi_stat_init = fit_physical_spd_inertia(
        Y_static, tau_static_cal.reshape(-1), Y_static, tau_static_cal.reshape(-1), pi_cad, w_static=1.0, w_prior=0.2, maxiter=80
    )
    fric_hat = fit_stribeck_friction(arm, q_str, qd_str, qdd_str, tau_str_cal, pi_stat_init)

    # Subtract identified Stribeck friction from dynamic Fourier data
    tau_fit_fric_hat = stribeck_friction(qd_fit, fric_hat.fc, fric_hat.fs, fric_hat.vs, fric_hat.fv)
    tau_fit_rb_est = tau_fit_cal - tau_fit_fric_hat

    # Stage 3a: Unconstrained OLS (weak regularization -> exposes non-physical M(q) pitfall)
    pi_ols = fit_unconstrained_ols(Y_fit, tau_fit_rb_est.reshape(-1), pi_cad, reg=1e-5)

    # Stage 3b: Cholesky-SPD Physical-Consistency joint fit
    pi_spd = fit_physical_spd_inertia(
        Y_static,
        tau_static_cal.reshape(-1),
        Y_fit,
        tau_fit_rb_est.reshape(-1),
        pi_cad,
        w_static=4.0,
        w_prior=0.02,
        maxiter=250,
    )

    # Refine friction once more with final physical inertia model
    fric_hat = fit_stribeck_friction(arm, q_str, qd_str, qdd_str, tau_str_cal, pi_spd)

    # ---- Independent Validation Evaluation ----
    tau_val_fric_hat = stribeck_friction(qd_val, fric_hat.fc, fric_hat.fs, fric_hat.vs, fric_hat.fv)
    tau_val_cad = (Y_val @ pi_cad).reshape(-1, 7)
    tau_val_ols = (Y_val @ pi_ols).reshape(-1, 7) + tau_val_fric_hat
    tau_val_spd = (Y_val @ pi_spd).reshape(-1, 7) + tau_val_fric_hat

    # Evaluate in calibrated-sensor frame vs true physical frame (note overall mass scale is absorbed by JTS s)
    tau_val_in_cal_frame = (tau_val_meas_true * s_true[None, :] + o_true[None, :] - o_hat[None, :]) / s_hat[None, :]
    rms_cad = np.sqrt(np.mean((tau_val_cad - tau_val_in_cal_frame) ** 2, axis=0))
    rms_ols = np.sqrt(np.mean((tau_val_ols - tau_val_in_cal_frame) ** 2, axis=0))
    rms_spd = np.sqrt(np.mean((tau_val_spd - tau_val_in_cal_frame) ** 2, axis=0))

    # Static gravity validation RMS
    tau_stat_spd = (Y_static @ pi_spd).reshape(-1, 7)
    rms_static_spd = np.sqrt(np.mean((tau_stat_spd - tau_static_cal) ** 2, axis=0))

    # Check M(q) positive definiteness across 100 random workspace poses
    q_rand = rng.uniform(-1.5, 1.5, size=(100, 7))
    lam_min_true = min_mass_matrix_eigenvalue(arm, pi_true, q_rand)
    lam_min_ols = min_mass_matrix_eigenvalue(arm, pi_ols, q_rand)
    lam_min_spd = min_mass_matrix_eigenvalue(arm, pi_spd, q_rand)

    summary = {
        "static_rms_spd_nm": [round(float(x), 4) for x in rms_static_spd],
        "val_rms_cad_only_nm": [round(float(x), 4) for x in rms_cad],
        "val_rms_unconstrained_ols_nm": [round(float(x), 4) for x in rms_ols],
        "val_rms_physical_spd_nm": [round(float(x), 4) for x in rms_spd],
        "val_rms_mean_cad_nm": round(float(np.mean(rms_cad)), 4),
        "val_rms_mean_ols_nm": round(float(np.mean(rms_ols)), 4),
        "val_rms_mean_spd_nm": round(float(np.mean(rms_spd)), 4),
        "min_eig_M_true": round(lam_min_true, 6),
        "min_eig_M_unconstrained_ols": round(lam_min_ols, 6),
        "min_eig_M_physical_spd": round(lam_min_spd, 6),
        "ols_M_is_spd": bool(lam_min_ols > 0.0),
        "physical_spd_M_is_spd": bool(lam_min_spd > 0.0),
        "friction_fc_mae_nm": round(float(np.mean(np.abs(fric_hat.fc - fc_true * (s_true / s_hat)))), 4),
        "friction_fv_mae_nms": round(float(np.mean(np.abs(fric_hat.fv - fv_true * (s_true / s_hat)))), 4),
    }
    return summary


def main() -> None:
    traj_dir = Path(__file__).resolve().parent.parent / "trajectories" / "generated_200Hz"
    summary = run_benchmark(traj_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
