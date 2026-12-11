#!/usr/bin/env python3
"""Automated verification suite for all Python modules in the repository."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "identification"))
sys.path.insert(0, str(ROOT / "cartesian_impedance" / "python"))

from dynamics_model import (
    Generic7DofArm,
    cholesky_theta_to_params,
    params_to_cholesky_theta,
)
from identify_7dof import _cholesky_theta_val_and_pullback
from demo_synthetic_identification import run_benchmark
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


def main() -> None:
    test_rnea_regressor_and_crba_exactness()
    test_cholesky_analytical_gradient()
    test_trajectories_audit()
    test_synthetic_identification_pipeline()
    test_python_impedance_and_cooperative_admittance()
    print("ALL PYTHON REPOSITORY TESTS PASSED (5/5)")


if __name__ == "__main__":
    main()
