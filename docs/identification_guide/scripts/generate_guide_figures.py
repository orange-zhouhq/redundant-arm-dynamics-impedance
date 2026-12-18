#!/usr/bin/env python3
"""Generate publication-quality 300 DPI figures for the 7-DOF Dynamics Identification Guide.

All data is generated deterministically from the generic open-source 7-DOF benchmark
in this repository (zero proprietary robot data).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_guide")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT / "identification"))
sys.path.insert(0, str(REPO_ROOT / "trajectories"))

from dynamics_model import (
    Generic7DofArm,
    asymmetric_stribeck_friction,
    cholesky_theta_to_params,
    gravity_vector_from_tilt,
    parallel_axis_shift_origin_prior,
    params_to_cholesky_theta,
    stribeck_friction,
)
from generate_7dof_excitation import optimize_base_parameter_fourier
from identify_7dof import (
    fit_bchain_asymmetric_stribeck_and_armature,
    fit_jts_and_static_gravity,
    fit_physical_spd_inertia,
    fit_stage3a_unbiased_sensor_space,
    fit_stage3b_loewner_sdp_or_spd,
    fit_stribeck_friction,
    fit_unconstrained_ols,
    stack_regressors,
)
from signal_preprocessing import central_diff_4th_order, zero_phase_lowpass_butter

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.30,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def make_fig1_excitation() -> dict:
    arm = Generic7DofArm.default_srs()
    cfg = json.loads((REPO_ROOT / "trajectories" / "config_generic_7dof.json").read_text(encoding="utf-8"))
    margin = float(cfg["safety_margin_rad"])
    safe_lo = np.asarray(cfg["soft_limits_lo_rad"], dtype=np.float64) + margin
    safe_hi = np.asarray(cfg["soft_limits_hi_rad"], dtype=np.float64) - margin
    vmax = np.full(7, 1.5, dtype=np.float64)
    amax = np.full(7, 3.2, dtype=np.float64)

    traj, meta = optimize_base_parameter_fourier(
        arm, safe_lo, safe_hi, vmax, amax, period_s=16.0, harmonics=5, n_eval=50, n_candidates=24, seed=20261214
    )
    t, q, qd, qdd = traj.sample(640, 1.0)
    half = traj.scale_speed(0.5)
    t_h, q_h, qd_h, qdd_h = half.sample(640, 1.0)

    fig, axes = plt.subplots(3, 1, figsize=(8.2, 6.6), sharex=False)
    colors = plt.cm.tab10(np.linspace(0, 0.7, 7))

    for j in range(7):
        axes[0].plot(t, q[:, j], color=colors[j], lw=1.2, label=f"J{j+1}")
    axes[0].set_title(
        f"(a) Base-Parameter Optimized 5-Harmonic Fourier Positions (rank={meta['base_rank']}, cond={meta['cond_optimized']:.1f})"
    )
    axes[0].set_ylabel("Position q [rad]")
    axes[0].set_xlabel("Time [s]")
    axes[0].legend(ncol=7, loc="upper right", frameon=True)

    for j in (1, 3, 5):
        axes[1].plot(t, qd[:, j], color=colors[j], lw=1.2, label=f"J{j+1} vel")
        axes[1].plot(t, qdd[:, j], color=colors[j], lw=1.0, ls="--", alpha=0.85, label=f"J{j+1} acc")
    axes[1].axhline(0.0, color="k", lw=0.6, alpha=0.5)
    axes[1].scatter([0.0, t[-1]], [0.0, 0.0], color="crimson", s=35, zorder=5, label="Boundary qd=qdd=0")
    axes[1].set_title("(b) Analytical Velocity & Acceleration with Exact Zero-Boundary Projection")
    axes[1].set_ylabel("qd [rad/s], qdd [rad/s$^2$]")
    axes[1].set_xlabel("Time [s]")
    axes[1].legend(ncol=4, loc="upper right", frameon=True)

    # Cross-speed comparison on J2
    axes[2].plot(t / traj.period, qd[:, 1], color="#1f77b4", lw=1.5, label=f"100% speed: qd_2 (peak {np.max(np.abs(qd[:, 1])):.2f} rad/s)")
    axes[2].plot(t_h / half.period, qd_h[:, 1], color="#ff7f0e", lw=1.5, ls="--", label=f"50% speed: qd_2 (peak {np.max(np.abs(qd_h[:, 1])):.2f} rad/s)")
    axes[2].plot(t / traj.period, qdd[:, 1], color="#2ca02c", lw=1.2, alpha=0.85, label=f"100% speed: qdd_2 (peak {np.max(np.abs(qdd[:, 1])):.2f} rad/s$^2$)")
    axes[2].plot(t_h / half.period, qdd_h[:, 1], color="#d62728", lw=1.2, ls=":", label=f"50% speed: qdd_2 (peak {np.max(np.abs(qdd_h[:, 1])):.2f} rad/s$^2$)")
    axes[2].set_title("(c) Cross-Speed Scaling (100% vs 50%): Velocity Scales 0.5x, Acceleration Scales 0.25x")
    axes[2].set_ylabel("J2 Kinematics")
    axes[2].set_xlabel("Normalized Phase t / T")
    axes[2].legend(ncol=2, loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_excitation_trajectories.png")
    plt.close(fig)
    return meta


def make_fig2_fig3_fig4_benchmarks() -> dict:
    traj_dir = REPO_ROOT / "trajectories" / "generated_200Hz"
    rng = np.random.default_rng(2026)
    arm_nom = Generic7DofArm.default_srs()
    pi_cad = arm_nom.default_cad_params()

    # Ground-truth perturbed arm with 2-DOF base tilt
    rx_true, ry_true = 0.018, -0.014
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

    s_true = np.array([1.0, 0.96, 1.04, 0.97, 1.03, 0.95, 1.04])
    o_true = np.array([0.35, -1.40, 0.55, -0.80, 0.25, -0.30, 0.18])
    fc_pos = np.array([1.50, 1.80, 1.15, 1.25, 0.75, 0.55, 0.40])
    fs_pos = fc_pos + np.array([0.70, 0.85, 0.50, 0.55, 0.30, 0.25, 0.18])
    vs_pos = np.array([0.07, 0.08, 0.07, 0.08, 0.09, 0.09, 0.10])
    fv_pos = np.array([1.60, 1.95, 1.25, 1.35, 0.80, 0.60, 0.45])
    fc_neg = fc_pos * 1.18
    fs_neg = fs_pos * 1.15
    vs_neg = vs_pos
    fv_neg = fv_pos * 0.90
    armature_true = np.array([0.12, 0.14, 0.09, 0.09, 0.05, 0.04, 0.03])
    motor_tare_true = np.array([0.20, -0.35, 0.15, -0.22, 0.10, -0.08, 0.06])
    noise_jts, noise_mot = 0.10, 0.15

    # Static grid
    static_poses = np.asarray(
        json.loads((traj_dir / "static_grid_poses.json").read_text(encoding="utf-8"))["poses"],
        dtype=np.float64,
    )
    tau_stat_true = np.array([arm_true.rnea(q, np.zeros(7), np.zeros(7), pi_true) for q in static_poses])
    tau_stat_cad = np.array([arm_nom.rnea(q, np.zeros(7), np.zeros(7), pi_cad) for q in static_poses])
    tau_stat_jts = tau_stat_true * s_true[None, :] + o_true[None, :] + rng.normal(0.0, noise_jts * 0.4, tau_stat_true.shape)

    # Compare Stage 3A without tilt vs with 2-DOF base tilt
    st3a_notilt = fit_stage3a_unbiased_sensor_space(arm_nom, static_poses, tau_stat_jts, pi_cad, estimate_tilt=False)
    st3a = fit_stage3a_unbiased_sensor_space(arm_nom, static_poses, tau_stat_jts, pi_cad, estimate_tilt=True)
    rms_cad_stat = np.sqrt(np.mean((tau_stat_cad - tau_stat_jts) ** 2, axis=0))

    # --- Figure 2: Stage 3A Static Gravity & Tilt Calibration ---
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    idx = np.arange(7)
    w = 0.26
    axes[0].bar(idx - w, rms_cad_stat, w, label="CAD Prior (Uncalibrated)", color="#bdbdbd")
    axes[0].bar(idx, st3a_notilt.rms_sensor_space_nm, w, label="Stage 3A (No Tilt)", color="#ff9f43")
    axes[0].bar(idx + w, st3a.rms_sensor_space_nm, w, label="Stage 3A (+ 2-DOF Base Tilt)", color="#2e86de")
    axes[0].set_xticks(idx)
    axes[0].set_xticklabels([f"J{j+1}" for j in range(7)])
    axes[0].set_ylabel("Static Sensor-Space RMS [N·m]")
    axes[0].set_title("(a) Static Gravity Calibration Residual per Joint")
    axes[0].legend(loc="upper right", frameon=True)

    # Panel (b): True vs identified tilt & offset
    labels = ["Tilt rx\n[deg]", "Tilt ry\n[deg]", "Mean |s-1|\n[%]", "Mean |o|\n[N·m]"]
    true_vals = [np.rad2deg(rx_true), np.rad2deg(ry_true), np.mean(np.abs(s_true - 1.0)) * 100.0, np.mean(np.abs(o_true))]
    est_vals = [np.rad2deg(st3a.tilt_rx_rad), np.rad2deg(st3a.tilt_ry_rad), np.mean(np.abs(st3a.s_hat - 1.0)) * 100.0, np.mean(np.abs(st3a.o_hat))]
    x2 = np.arange(len(labels))
    axes[1].bar(x2 - 0.18, true_vals, 0.34, label="Ground Truth", color="#576574")
    axes[1].bar(x2 + 0.18, est_vals, 0.34, label="Stage 3A Identified", color="#10ac84")
    axes[1].axhline(0.0, color="k", lw=0.6)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(labels)
    axes[1].set_title("(b) Base Tilt & JTS Calibration Recovery")
    axes[1].legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_stage3a_static_and_tilt.png")
    plt.close(fig)

    # Stribeck & Fourier logs
    arr_str = np.loadtxt(traj_dir / "stribeck_200Hz.csv", delimiter=",", skiprows=1)
    q_str_full = zero_phase_lowpass_butter(arr_str[:, 1:8], fs=200.0, cutoff_hz=8.0)
    qd_str_full, qdd_str_full = central_diff_4th_order(q_str_full, 1.0 / 200.0)
    q_str, qd_str, qdd_str = q_str_full[::8], qd_str_full[::8], qdd_str_full[::8]
    tau_str_rb = np.array([arm_true.rnea(q_str[k], qd_str[k], qdd_str[k], pi_true) for k in range(len(q_str))])
    tau_str_fric = asymmetric_stribeck_friction(qd_str, fc_pos, fs_pos, vs_pos, fv_pos, fc_neg, fs_neg, vs_neg, fv_neg)
    tau_str_jts = tau_str_rb * s_true[None, :] + o_true[None, :] + rng.normal(0.0, noise_jts, tau_str_rb.shape)
    tau_str_mot = tau_str_rb + tau_str_fric + armature_true[None, :] * qdd_str + motor_tare_true[None, :] + rng.normal(0.0, noise_mot, tau_str_rb.shape)

    arr_f = np.loadtxt(traj_dir / "fourier_ident_200Hz.csv", delimiter=",", skiprows=1)
    meta_f = json.loads((traj_dir / "fourier_ident_meta.json").read_text(encoding="utf-8"))
    t_f = arr_f[:, 0]
    q_f = zero_phase_lowpass_butter(arr_f[:, 1:8], fs=200.0, cutoff_hz=8.0)
    qd_f, qdd_f = central_diff_4th_order(q_f, 1.0 / 200.0)
    fit_mask = (t_f >= meta_f["fit_start_s"]) & (t_f <= meta_f["fit_end_s"])
    val_mask = (t_f >= meta_f["validation_start_s"]) & (t_f <= meta_f["validation_end_s"])
    q_fit, qd_fit, qdd_fit = q_f[fit_mask][::5], qd_f[fit_mask][::5], qdd_f[fit_mask][::5]
    t_val = t_f[val_mask][::5] - t_f[val_mask][0]
    q_val, qd_val, qdd_val = q_f[val_mask][::5], qd_f[val_mask][::5], qdd_f[val_mask][::5]

    tau_fit_rb = np.array([arm_true.rnea(q_fit[k], qd_fit[k], qdd_fit[k], pi_true) for k in range(len(q_fit))])
    tau_fit_fric = asymmetric_stribeck_friction(qd_fit, fc_pos, fs_pos, vs_pos, fv_pos, fc_neg, fs_neg, vs_neg, fv_neg)
    tau_fit_jts = tau_fit_rb * s_true[None, :] + o_true[None, :] + rng.normal(0.0, noise_jts, tau_fit_rb.shape)
    tau_fit_mot = tau_fit_rb + tau_fit_fric + armature_true[None, :] * qdd_fit + motor_tare_true[None, :] + rng.normal(0.0, noise_mot, tau_fit_rb.shape)

    tau_val_rb = np.array([arm_true.rnea(q_val[k], qd_val[k], qdd_val[k], pi_true) for k in range(len(q_val))])
    tau_val_fric = asymmetric_stribeck_friction(qd_val, fc_pos, fs_pos, vs_pos, fv_pos, fc_neg, fs_neg, vs_neg, fv_neg)
    tau_val_mot_true = tau_val_rb + tau_val_fric + armature_true[None, :] * qdd_val + motor_tare_true[None, :]

    arm_hat = Generic7DofArm(arm_nom.link_offsets.copy(), arm_nom.joint_axes.copy(), arm_nom.ee_offset.copy(), st3a.gravity_hat)
    tau_str_jts_cal = (tau_str_jts - st3a.o_hat[None, :]) / st3a.s_hat[None, :]
    tau_fit_jts_cal = (tau_fit_jts - st3a.o_hat[None, :]) / st3a.s_hat[None, :]

    Y_stat = stack_regressors(arm_hat, static_poses, np.zeros_like(static_poses), np.zeros_like(static_poses))
    Y_fit = stack_regressors(arm_hat, q_fit, qd_fit, qdd_fit)
    Y_val = stack_regressors(arm_hat, q_val, qd_val, qdd_val)

    # Compare OLS vs Stage 3B Physical SPD
    pi_ols = fit_unconstrained_ols(Y_fit, tau_fit_jts_cal.reshape(-1), st3a.pi_stage3a, reg=1e-5)
    pi_3b, backend = fit_stage3b_loewner_sdp_or_spd(
        Y_stat, st3a.tau_static_cal.reshape(-1), Y_fit, tau_fit_jts_cal.reshape(-1), st3a.pi_stage3a, use_sdp=True
    )

    # --- Figure 3: M(q) Eigenvalue Distribution & Validation RMS ---
    q_rand = rng.uniform(-1.6, 1.6, size=(200, 7))
    eigs_true = [float(np.linalg.eigvalsh(arm_true.mass_matrix(q, pi_true))[0]) for q in q_rand]
    eigs_ols = [float(np.linalg.eigvalsh(arm_hat.mass_matrix(q, pi_ols))[0]) for q in q_rand]
    eigs_3b = [float(np.linalg.eigvalsh(arm_hat.mass_matrix(q, pi_3b))[0]) for q in q_rand]

    tau_val_cad = (Y_val @ pi_cad).reshape(-1, 7)
    tau_val_ols = (Y_val @ pi_ols).reshape(-1, 7)
    tau_val_3b = (Y_val @ pi_3b).reshape(-1, 7)
    rms_val_cad = np.sqrt(np.mean((tau_val_cad - tau_val_rb) ** 2, axis=0))
    rms_val_ols = np.sqrt(np.mean((tau_val_ols - tau_val_rb) ** 2, axis=0))
    rms_val_3b = np.sqrt(np.mean((tau_val_3b - tau_val_rb) ** 2, axis=0))

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    axes[0].hist(eigs_ols, bins=22, alpha=0.70, color="#ee5253", label=f"Unconstrained OLS (min={min(eigs_ols):.4f})")
    axes[0].hist(eigs_3b, bins=18, alpha=0.78, color="#10ac84", label=f"Stage 3B Physical SPD (min=+{min(eigs_3b):.4f})")
    axes[0].axvline(0.0, color="k", lw=1.2, ls="--", label="SPD boundary $\\lambda_{min}=0$")
    axes[0].set_xlabel("Minimum Eigenvalue $\\lambda_{min}(M(q))$ [kg·m$^2$]")
    axes[0].set_ylabel("Pose Count (200 Random Poses)")
    axes[0].set_title("(a) Global Mass Matrix Positive Definiteness")
    axes[0].legend(loc="upper left", frameon=True)

    axes[1].bar(idx - w, rms_val_cad, w, label="CAD Prior Only", color="#bdbdbd")
    axes[1].bar(idx, rms_val_ols, w, label="Unconstrained OLS", color="#ee5253")
    axes[1].bar(idx + w, rms_val_3b, w, label="Stage 3B Physical SPD", color="#10ac84")
    axes[1].set_xticks(idx)
    axes[1].set_xticklabels([f"J{j+1}" for j in range(7)])
    axes[1].set_ylabel("Held-Out A-Chain RMS [N·m]")
    axes[1].set_title("(b) Held-Out Fourier Validation Error per Joint")
    axes[1].legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_stage3b_eigenvalues_and_sdp.png")
    plt.close(fig)

    # --- Figure 4: B-Chain Asymmetric Stribeck & Motor Torque Validation ---
    tau_trans_str = tau_str_mot - tau_str_jts_cal
    tau_trans_fit = tau_fit_mot - tau_fit_jts_cal
    bchain = fit_bchain_asymmetric_stribeck_and_armature(qd_str, tau_trans_str, qd_fit, qdd_fit, tau_trans_fit)

    tau_val_fric_hat = asymmetric_stribeck_friction(
        qd_val,
        bchain.fc_pos, bchain.fs_pos, bchain.vs_pos, bchain.fv_pos,
        bchain.fc_neg, bchain.fs_neg, bchain.vs_neg, bchain.fv_neg,
    )
    tau_val_mot_hat = tau_val_3b + tau_val_fric_hat + bchain.armature[None, :] * qdd_val + bchain.motor_tare[None, :]

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    # Panel (a): J2 asymmetric Stribeck curve
    j_plot = 1
    mask_j = np.abs(qd_str[:, j_plot]) > 0.015
    v_grid = np.linspace(-0.48, 0.48, 300)
    v_mat = np.zeros((len(v_grid), 7))
    v_mat[:, j_plot] = v_grid
    f_true_curve = asymmetric_stribeck_friction(v_mat, fc_pos, fs_pos, vs_pos, fv_pos, fc_neg, fs_neg, vs_neg, fv_neg)[:, j_plot] + motor_tare_true[j_plot]
    f_hat_curve = asymmetric_stribeck_friction(
        v_mat, bchain.fc_pos, bchain.fs_pos, bchain.vs_pos, bchain.fv_pos,
        bchain.fc_neg, bchain.fs_neg, bchain.vs_neg, bchain.fv_neg
    )[:, j_plot] + bchain.motor_tare[j_plot]

    axes[0].scatter(qd_str[mask_j, j_plot], tau_trans_str[mask_j, j_plot], s=10, alpha=0.35, color="#576574", label="Measured $\\tau_{mot} - \\tau_{JTS,cal}$")
    axes[0].plot(v_grid, f_true_curve, "k--", lw=1.4, label="True Asymmetric Stribeck")
    axes[0].plot(v_grid, f_hat_curve, color="#2e86de", lw=1.8, label="Identified B-Chain Stribeck")
    axes[0].set_xlabel("Joint Velocity $\\dot{q}_2$ [rad/s]")
    axes[0].set_ylabel("Transmission Torque [N·m]")
    axes[0].set_title("(a) B-Chain Asymmetric Stribeck Identification (J2)")
    axes[0].legend(loc="upper left", frameon=True)

    # Panel (b): Held-out Fourier motor torque tracking on J2 & J4
    axes[1].plot(t_val, tau_val_mot_true[:, 1], "k-", lw=1.3, label="J2 Ground Truth")
    axes[1].plot(t_val, tau_val_mot_hat[:, 1], color="#2e86de", lw=1.2, ls="--", label="J2 Predicted")
    axes[1].plot(t_val, tau_val_mot_hat[:, 1] - tau_val_mot_true[:, 1], color="#ee5253", lw=1.0, alpha=0.85, label="J2 Residual")
    axes[1].set_xlabel("Validation Time [s]")
    axes[1].set_ylabel("Motor Torque [N·m]")
    axes[1].set_title("(b) Held-Out Fourier Validation Tracking (J2)")
    axes[1].legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_bchain_stribeck_and_validation.png")
    plt.close(fig)

    return {
        "backend": backend,
        "min_eig_ols": float(min(eigs_ols)),
        "min_eig_3b": float(min(eigs_3b)),
        "rms_val_3b_mean": float(np.mean(rms_val_3b)),
        "rms_val_mot_mean": float(np.mean(np.sqrt(np.mean((tau_val_mot_hat - tau_val_mot_true) ** 2, axis=0)))),
    }


def main() -> None:
    m1 = make_fig1_excitation()
    m2 = make_fig2_fig3_fig4_benchmarks()
    print(json.dumps({"fig1": m1, "figs2_4": m2}, indent=2))


if __name__ == "__main__":
    main()
