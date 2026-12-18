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
from dynamics_model import (
    Generic7DofArm,
    asymmetric_stribeck_friction,
    cholesky_theta_to_params,
    gravity_vector_from_tilt,
    parallel_axis_shift_origin_prior,
    params_to_cholesky_theta,
    stribeck_friction,
)
from identify_7dof import (
    fit_bchain_asymmetric_stribeck_and_armature,
    fit_jts_and_static_gravity,
    fit_physical_spd_inertia,
    fit_stage3a_unbiased_sensor_space,
    fit_stage3b_loewner_sdp_or_spd,
    fit_stribeck_friction,
    fit_unconstrained_ols,
    min_mass_matrix_eigenvalue,
    stack_regressors,
)
from signal_preprocessing import central_diff_4th_order, zero_phase_lowpass_butter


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


def run_dual_chain_benchmark(traj_dir: Path, use_sdp: bool = True) -> dict:
    """End-to-end Dual-Chain (A-chain JTS + B-chain Motor) synthetic benchmark.

    Demonstrates:
      - Stage 3A: Unbiased sensor-space static calibration with CAD mass anchoring,
        bounded CoM refinement, JTS (s, o), and 2-DOF base-mounting gravity tilt (rx, ry).
      - Stage 3B: Parallel-Axis-Theorem prior shift + Centroidal Pseudo-Inertia
        Loewner-bounded SDP (or pure-NumPy Cholesky-SPD fallback) on A-chain JTS torques.
      - B-chain: Decoupled asymmetric Stribeck friction + reflected rotor inertia (armature)
        + motor tare on transmission torque tau_trans = tau_motor - tau_jts_cal.
    """
    rng = np.random.default_rng(2026)
    arm_nom = Generic7DofArm.default_srs()
    pi_cad = arm_nom.default_cad_params()

    # Ground-truth perturbed arm: small mass error (~2%), CoM shift (~15 mm), inertia scale, + base tilt
    rx_true, ry_true = 0.018, -0.014  # ~1 deg base mounting tilt
    g_true = gravity_vector_from_tilt(rx_true, ry_true, g0=9.80665)
    arm_true = Generic7DofArm(
        link_offsets=arm_nom.link_offsets.copy(),
        joint_axes=arm_nom.joint_axes.copy(),
        ee_offset=arm_nom.ee_offset.copy(),
        gravity=g_true,
    )
    m_cad = np.array([pi_cad[10 * i] for i in range(7)], dtype=np.float64)
    c_cad = np.array([pi_cad[10 * i + 1 : 10 * i + 4] / m_cad[i] for i in range(7)], dtype=np.float64)
    m_true = m_cad * (1.0 + rng.uniform(-0.025, 0.025, size=7))
    c_true = c_cad + rng.uniform(-0.015, 0.015, size=(7, 3))
    pi_true = parallel_axis_shift_origin_prior(pi_cad, m_true, c_true)

    # JTS calibration & B-chain asymmetric Stribeck + reflected rotor inertia
    s_true = np.array([1.0, 0.96, 1.04, 0.97, 1.03, 0.95, 1.04])
    o_true = np.array([0.35, -1.40, 0.55, -0.80, 0.25, -0.30, 0.18])
    fc_pos = np.array([1.50, 1.80, 1.15, 1.25, 0.75, 0.55, 0.40])
    fs_pos = fc_pos + np.array([0.70, 0.85, 0.50, 0.55, 0.30, 0.25, 0.18])
    vs_pos = np.array([0.07, 0.08, 0.07, 0.08, 0.09, 0.09, 0.10])
    fv_pos = np.array([1.60, 1.95, 1.25, 1.35, 0.80, 0.60, 0.45])
    # ~18% direction asymmetry on negative rotations
    fc_neg = fc_pos * 1.18
    fs_neg = fs_pos * 1.15
    vs_neg = vs_pos
    fv_neg = fv_pos * 0.90
    armature_true = np.array([0.12, 0.14, 0.09, 0.09, 0.05, 0.04, 0.03])
    motor_tare_true = np.array([0.20, -0.35, 0.15, -0.22, 0.10, -0.08, 0.06])
    noise_jts = 0.10
    noise_mot = 0.15

    # 1) Static poses (A-chain JTS)
    static_poses = np.asarray(
        json.loads((traj_dir / "static_grid_poses.json").read_text(encoding="utf-8"))["poses"],
        dtype=np.float64,
    )
    tau_stat_true = np.array([arm_true.rnea(q, np.zeros(7), np.zeros(7), pi_true) for q in static_poses])
    tau_stat_jts = tau_stat_true * s_true[None, :] + o_true[None, :] + rng.normal(0.0, noise_jts * 0.4, tau_stat_true.shape)

    # 2) Stribeck sweeps (A-chain JTS + B-chain motor)
    arr_str = np.loadtxt(traj_dir / "stribeck_200Hz.csv", delimiter=",", skiprows=1)
    q_str_full = zero_phase_lowpass_butter(arr_str[:, 1:8], fs=200.0, cutoff_hz=8.0)
    qd_str_full, qdd_str_full = central_diff_4th_order(q_str_full, 1.0 / 200.0)
    q_str, qd_str, qdd_str = q_str_full[::8], qd_str_full[::8], qdd_str_full[::8]
    tau_str_rb = np.array([arm_true.rnea(q_str[k], qd_str[k], qdd_str[k], pi_true) for k in range(len(q_str))])
    tau_str_fric = asymmetric_stribeck_friction(
        qd_str, fc_pos, fs_pos, vs_pos, fv_pos, fc_neg, fs_neg, vs_neg, fv_neg
    )
    tau_str_jts = tau_str_rb * s_true[None, :] + o_true[None, :] + rng.normal(0.0, noise_jts, tau_str_rb.shape)
    tau_str_mot = (
        tau_str_rb + tau_str_fric + armature_true[None, :] * qdd_str + motor_tare_true[None, :]
        + rng.normal(0.0, noise_mot, tau_str_rb.shape)
    )

    # 3) Dynamic Fourier (fit + held-out validation)
    arr_f = np.loadtxt(traj_dir / "fourier_ident_200Hz.csv", delimiter=",", skiprows=1)
    meta_f = json.loads((traj_dir / "fourier_ident_meta.json").read_text(encoding="utf-8"))
    t_f = arr_f[:, 0]
    q_f = zero_phase_lowpass_butter(arr_f[:, 1:8], fs=200.0, cutoff_hz=8.0)
    qd_f, qdd_f = central_diff_4th_order(q_f, 1.0 / 200.0)
    fit_mask = (t_f >= meta_f["fit_start_s"]) & (t_f <= meta_f["fit_end_s"])
    val_mask = (t_f >= meta_f["validation_start_s"]) & (t_f <= meta_f["validation_end_s"])
    q_fit, qd_fit, qdd_fit = q_f[fit_mask][::5], qd_f[fit_mask][::5], qdd_f[fit_mask][::5]
    q_val, qd_val, qdd_val = q_f[val_mask][::5], qd_f[val_mask][::5], qdd_f[val_mask][::5]

    tau_fit_rb = np.array([arm_true.rnea(q_fit[k], qd_fit[k], qdd_fit[k], pi_true) for k in range(len(q_fit))])
    tau_fit_fric = asymmetric_stribeck_friction(
        qd_fit, fc_pos, fs_pos, vs_pos, fv_pos, fc_neg, fs_neg, vs_neg, fv_neg
    )
    tau_fit_jts = tau_fit_rb * s_true[None, :] + o_true[None, :] + rng.normal(0.0, noise_jts, tau_fit_rb.shape)
    tau_fit_mot = (
        tau_fit_rb + tau_fit_fric + armature_true[None, :] * qdd_fit + motor_tare_true[None, :]
        + rng.normal(0.0, noise_mot, tau_fit_rb.shape)
    )

    tau_val_rb = np.array([arm_true.rnea(q_val[k], qd_val[k], qdd_val[k], pi_true) for k in range(len(q_val))])
    tau_val_fric = asymmetric_stribeck_friction(
        qd_val, fc_pos, fs_pos, vs_pos, fv_pos, fc_neg, fs_neg, vs_neg, fv_neg
    )
    tau_val_mot_true = tau_val_rb + tau_val_fric + armature_true[None, :] * qdd_val + motor_tare_true[None, :]

    # ---- Run Dual-Chain B1 Identification ----
    # Stage 3A: Unbiased sensor-space static calibration + base tilt
    st3a = fit_stage3a_unbiased_sensor_space(arm_nom, static_poses, tau_stat_jts, pi_cad, estimate_tilt=True)
    arm_hat = Generic7DofArm(
        link_offsets=arm_nom.link_offsets.copy(),
        joint_axes=arm_nom.joint_axes.copy(),
        ee_offset=arm_nom.ee_offset.copy(),
        gravity=st3a.gravity_hat,
    )
    tau_str_jts_cal = (tau_str_jts - st3a.o_hat[None, :]) / st3a.s_hat[None, :]
    tau_fit_jts_cal = (tau_fit_jts - st3a.o_hat[None, :]) / st3a.s_hat[None, :]

    # Stage 3B: Loewner-bounded SDP (or pure-NumPy Cholesky-SPD fallback) on A-chain rigid body
    Y_stat = stack_regressors(arm_hat, static_poses, np.zeros_like(static_poses), np.zeros_like(static_poses))
    Y_fit = stack_regressors(arm_hat, q_fit, qd_fit, qdd_fit)
    Y_val = stack_regressors(arm_hat, q_val, qd_val, qdd_val)
    pi_3b, backend = fit_stage3b_loewner_sdp_or_spd(
        Y_stat, st3a.tau_static_cal.reshape(-1), Y_fit, tau_fit_jts_cal.reshape(-1), st3a.pi_stage3a, use_sdp=use_sdp
    )

    # B-chain: Decoupled asymmetric Stribeck + reflected rotor inertia on tau_motor - tau_jts_cal
    tau_trans_str = tau_str_mot - tau_str_jts_cal
    tau_trans_fit = tau_fit_mot - tau_fit_jts_cal
    bchain = fit_bchain_asymmetric_stribeck_and_armature(
        qd_str, tau_trans_str, qd_fit, qdd_fit, tau_trans_fit
    )

    # Held-out validation
    tau_val_rb_hat = (Y_val @ pi_3b).reshape(-1, 7)
    tau_val_fric_hat = asymmetric_stribeck_friction(
        qd_val,
        bchain.fc_pos,
        bchain.fs_pos,
        bchain.vs_pos,
        bchain.fv_pos,
        bchain.fc_neg,
        bchain.fs_neg,
        bchain.vs_neg,
        bchain.fv_neg,
    )
    tau_val_mot_hat = tau_val_rb_hat + tau_val_fric_hat + bchain.armature[None, :] * qdd_val + bchain.motor_tare[None, :]

    q_rand = rng.uniform(-1.5, 1.5, size=(100, 7))
    lam_min = min_mass_matrix_eigenvalue(arm_hat, pi_3b, q_rand)

    return {
        "stage3b_backend": backend,
        "tilt_err_deg": [
            round(float(np.rad2deg(abs(st3a.tilt_rx_rad - rx_true))), 4),
            round(float(np.rad2deg(abs(st3a.tilt_ry_rad - ry_true))), 4),
        ],
        "stage3a_sensor_rms_mean_nm": round(float(np.mean(st3a.rms_sensor_space_nm)), 4),
        "val_achain_rb_rms_mean_nm": round(float(np.mean(np.sqrt(np.mean((tau_val_rb_hat - tau_val_rb) ** 2, axis=0)))), 4),
        "val_bchain_motor_rms_mean_nm": round(
            float(np.mean(np.sqrt(np.mean((tau_val_mot_hat - tau_val_mot_true) ** 2, axis=0)))), 4
        ),
        "armature_mae_kgm2": round(float(np.mean(np.abs(bchain.armature - armature_true))), 5),
        "min_eig_M_stage3b": round(lam_min, 6),
        "M_is_spd": bool(lam_min > 0.0),
    }


def main() -> None:
    traj_dir = Path(__file__).resolve().parent.parent / "trajectories" / "generated_200Hz"
    summary = {
        "legacy_3stage_benchmark": run_benchmark(traj_dir),
        "dual_chain_b1_benchmark": run_dual_chain_benchmark(traj_dir),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
