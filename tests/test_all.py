#!/usr/bin/env python3
"""Automated verification suite for all Python modules in the repository."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "identification"))
sys.path.insert(0, str(ROOT / "trajectories"))
sys.path.insert(0, str(ROOT / "cartesian_impedance" / "python"))

from dynamics_model import (
    Generic7DofArm,
    cholesky_theta_to_params,
    params_to_cholesky_theta,
)
from identify_7dof import _cholesky_theta_val_and_pullback
from demo_synthetic_identification import run_benchmark, run_dual_chain_benchmark
from generate_7dof_excitation import optimize_base_parameter_fourier
from signal_preprocessing import (
    central_diff_4th_order,
    extract_stationary_tare,
    synchronous_period_average,
    zero_phase_lowpass_butter,
)
from cartesian_impedance import (
    CartesianImpedanceController,
    DualArmCooperativeAdmittance,
    ImpedanceConfig,
    dynamic_nullspace_projector,
)


def test_rnea_regressor_and_crba_exactness() -> None:
    rng = np.random.default_rng(7)
    arm = Generic7DofArm.default_srs()
    pi = arm.default_cad_params()
    for _ in range(10):
        q = rng.uniform(-1.5, 1.5, size=7)
        qd = rng.uniform(-1.2, 1.2, size=7)
        qdd = rng.uniform(-3.0, 3.0, size=7)
        tau_rnea = arm.rnea(q, qd, qdd, pi)
        Y = arm.regressor(q, qd, qdd)
        tau_reg = Y @ pi
        assert np.max(np.abs(tau_rnea - tau_reg)) < 1e-11, "Regressor must match RNEA exactly"

        # Verify CRBA M(q) columns against RNEA(q, 0, e_j) - RNEA(q, 0, 0)
        M = arm.mass_matrix(q, pi)
        g = arm.rnea(q, np.zeros(7), np.zeros(7), pi)
        for j in range(7):
            ej = np.zeros(7)
            ej[j] = 1.0
            col_rnea = arm.rnea(q, np.zeros(7), ej, pi) - g
            assert np.max(np.abs(M[:, j] - col_rnea)) < 1e-11, "CRBA must match RNEA"
        assert np.linalg.eigvalsh(M)[0] > 0.0, "CAD M(q) must be strictly positive definite"


def test_cholesky_analytical_gradient() -> None:
    rng = np.random.default_rng(11)
    theta = rng.normal(0.0, 0.3, size=10)
    w = rng.normal(0.0, 1.0, size=10)
    g_ana = _cholesky_theta_val_and_pullback(theta, w)
    g_num = np.zeros(10)
    eps = 1e-7
    for k in range(10):
        tp = theta.copy(); tp[k] += eps
        tm = theta.copy(); tm[k] -= eps
        g_num[k] = float(w @ (cholesky_theta_to_params(tp) - cholesky_theta_to_params(tm))) / (2.0 * eps)
    assert np.max(np.abs(g_ana - g_num)) < 1e-7, f"Gradient mismatch: {np.max(np.abs(g_ana - g_num))}"

    # Round-trip check
    pi = cholesky_theta_to_params(theta)
    theta_rt = params_to_cholesky_theta(pi)
    assert np.max(np.abs(cholesky_theta_to_params(theta_rt) - pi)) < 1e-9


def test_trajectories_audit() -> None:
    audit = json.loads((ROOT / "trajectories" / "generated_200Hz" / "trajectory_audit.json").read_text())
    for key in ("static_grid", "stribeck_sweeps", "fourier_dynamic"):
        assert audit[key]["soft_limit_violations"] == 0, f"{key} has soft-limit violations"
    f_acc = audit["fourier_dynamic"]["max_acc_rad_s2"]
    assert min(f_acc) >= 2.5 and max(f_acc) <= 3.5, f"Fourier peak acc out of [2.5, 3.5]: {f_acc}"


def test_synthetic_identification_pipeline() -> None:
    res = run_benchmark(ROOT / "trajectories" / "generated_200Hz")
    assert res["physical_spd_M_is_spd"] is True
    assert res["ols_M_is_spd"] is False, "Synthetic benchmark should demonstrate OLS non-SPD pitfall"
    assert res["val_rms_mean_spd_nm"] < 0.10, f"SPD validation RMS too high: {res['val_rms_mean_spd_nm']}"


def test_python_impedance_and_cooperative_admittance() -> None:
    arm = Generic7DofArm.default_srs()
    pi = arm.default_cad_params()
    q = np.array([0.2, 0.5, -0.3, 0.9, 0.2, 0.4, -0.1])
    p, R, J = arm.forward_kinematics_and_jacobian(q)
    M = arm.mass_matrix(q, pi)
    M_inv = np.linalg.inv(M)

    N_T = dynamic_nullspace_projector(J, M_inv, lam=1e-9)
    tau_null = N_T @ np.array([2.0, -1.5, 3.0, -1.0, 1.5, -0.5, 0.8])
    assert np.linalg.norm(J @ M_inv @ tau_null) < 1e-6

    imp = CartesianImpedanceController(ImpedanceConfig.stiff_ee_free_elbow())
    imp.cfg.payload_mass_kg = 2.5
    imp.cfg.payload_com_in_ee = np.array([0.15, 0.0, 0.0])
    w_pay = imp.payload_feedforward_wrench(R)
    out = imp.step(p, R, p, R, np.zeros(6), J, M_inv, q, np.zeros(7), J.T @ w_pay, 0.001)
    assert not out["collision_active"] and abs(out["alpha_coll"] - 1.0) < 1e-9

    coop = DualArmCooperativeAdmittance()
    for _ in range(3000):
        dp, _ = coop.step(np.array([50.0, 0.0, 0.0]), 0.001)
    assert abs(dp[0] - (50.0 - 6.0) / 550.0) < 1e-3


def test_signal_preprocessing_and_4th_order_diff() -> None:
    fs = 200.0
    dt = 1.0 / fs
    t = np.arange(0, 800) * dt
    w = 2.0 * np.pi * 0.5  # 0.5 Hz clean sine
    q_clean = np.sin(w * t)[:, None]
    qd_true = (w * np.cos(w * t))[:, None]
    qdd_true = (-(w * w) * np.sin(w * t))[:, None]

    # 4th-order central diff on clean sine must be ultra-accurate in interior
    qd_hat, qdd_hat = central_diff_4th_order(q_clean, dt)
    assert np.max(np.abs(qd_hat[5:-5] - qd_true[5:-5])) < 1e-5
    assert np.max(np.abs(qdd_hat[5:-5] - qdd_true[5:-5])) < 1e-4

    # Zero-phase Butterworth removes high-frequency noise with near-zero phase shift
    rng = np.random.default_rng(7)
    q_noisy = q_clean + rng.normal(0.0, 0.02, size=q_clean.shape)
    q_filt = zero_phase_lowpass_butter(q_noisy, fs=fs, cutoff_hz=6.0, order=4)
    assert np.std(q_filt[20:-20] - q_clean[20:-20]) < 0.008

    # Multi-period synchronous averaging reduces noise variance
    period_n = 400
    sig = np.tile(np.sin(2.0 * np.pi * np.arange(period_n) / period_n)[:, None], (4, 1))
    sig_noisy = sig + rng.normal(0.0, 0.1, size=sig.shape)
    avg, n_used = synchronous_period_average(sig_noisy, period_n, drop_first=True)
    assert n_used == 3
    assert np.std(avg - sig[:period_n]) < 0.075

    # Stationary tare extraction
    qd_zero = np.zeros((50, 7))
    tau_m = np.tile(np.array([1.0, -2.0, 0.5, 0.0, 0.2, -0.1, 0.3]), (50, 1))
    tare, cnt = extract_stationary_tare(qd_zero, tau_m + 0.4, tau_m)
    assert cnt == 50 and np.max(np.abs(tare - 0.4)) < 1e-9


def test_dual_chain_stage3a_stage3b_and_bchain() -> None:
    res = run_dual_chain_benchmark(ROOT / "trajectories" / "generated_200Hz", use_sdp=True)
    assert res["M_is_spd"] is True, f"Stage 3B M(q) not SPD: {res['min_eig_M_stage3b']}"
    assert max(res["tilt_err_deg"]) < 0.25, f"Base tilt error too large: {res['tilt_err_deg']}"
    assert res["val_achain_rb_rms_mean_nm"] < 0.15, f"A-chain val RMS too high: {res['val_achain_rb_rms_mean_nm']}"
    assert res["val_bchain_motor_rms_mean_nm"] < 0.30, f"B-chain val RMS too high: {res['val_bchain_motor_rms_mean_nm']}"
    assert res["armature_mae_kgm2"] < 0.025, f"Armature MAE too high: {res['armature_mae_kgm2']}"


def test_base_parameter_fourier_optimizer() -> None:
    arm = Generic7DofArm.default_srs()
    cfg = json.loads((ROOT / "trajectories" / "config_generic_7dof.json").read_text())
    margin = float(cfg["safety_margin_rad"])
    safe_lo = np.asarray(cfg["soft_limits_lo_rad"], dtype=np.float64) + margin
    safe_hi = np.asarray(cfg["soft_limits_hi_rad"], dtype=np.float64) - margin
    vmax = np.full(7, 1.2, dtype=np.float64)
    amax = np.full(7, 3.0, dtype=np.float64)

    traj, meta = optimize_base_parameter_fourier(
        arm, safe_lo, safe_hi, vmax, amax, period_s=12.0, harmonics=5, n_eval=40, n_candidates=12, seed=123
    )
    _, q, qd, qdd = traj.sample(240, 1.0)
    # Exact zero-velocity and zero-acceleration boundary conditions at t=0
    assert np.max(np.abs(qd[0])) < 1e-10, f"Boundary qd(0) != 0: {qd[0]}"
    assert np.max(np.abs(qdd[0])) < 1e-10, f"Boundary qdd(0) != 0: {qdd[0]}"
    # Strictly inside safe limits
    assert np.all(q >= safe_lo - 1e-6) and np.all(q <= safe_hi + 1e-6)
    assert np.all(np.abs(qd) <= vmax + 1e-6) and np.all(np.abs(qdd) <= amax + 1e-6)
    assert meta["cond_optimized"] <= meta["cond_baseline"] + 1e-6

    # Multi-speed scaling halves peak velocity and quarters peak acceleration
    half = traj.scale_speed(0.5)
    _, q_h, qd_h, qdd_h = half.sample(240, 1.0)
    assert np.max(np.abs(q_h - q)) < 1e-10
    assert np.max(np.abs(qd_h - 0.5 * qd)) < 1e-10
    assert np.max(np.abs(qdd_h - 0.25 * qdd)) < 1e-10


def main() -> None:
    test_rnea_regressor_and_crba_exactness()
    test_cholesky_analytical_gradient()
    test_trajectories_audit()
    test_synthetic_identification_pipeline()
    test_python_impedance_and_cooperative_admittance()
    test_signal_preprocessing_and_4th_order_diff()
    test_dual_chain_stage3a_stage3b_and_bchain()
    test_base_parameter_fourier_optimizer()
    print("ALL PYTHON REPOSITORY TESTS PASSED (8/8)")


if __name__ == "__main__":
    main()
