"""Pure-NumPy Reference Implementation of 7-DOF Redundant Cartesian Impedance
and Dual-Arm Shared Virtual-Object Cooperative Admittance.

Mirrors the real-time C++17 implementation in `cartesian_impedance/cpp/` for rapid
prototyping, simulation, and educational walkthroughs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


def orientation_error_so3(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """Compute rotation-vector error e_r = Log(R_des @ R_cur^T) in base frame."""
    R_err = R_des @ R_cur.T
    cos_th = float(np.clip(0.5 * (np.trace(R_err) - 1.0), -1.0, 1.0))
    theta = float(np.arccos(cos_th))
    if theta < 1e-10:
        return np.zeros(3, dtype=np.float64)
    w_hat = (R_err - R_err.T) / (2.0 * np.sin(theta))
    axis = np.array([w_hat[2, 1], w_hat[0, 2], w_hat[1, 0]], dtype=np.float64)
    return axis * theta


def dynamic_nullspace_projector(J: np.ndarray, M_inv: np.ndarray, lam: float = 1e-4) -> np.ndarray:
    """Dynamically consistent null-space torque projector N_dyn^T = I - J^T (J M^-1 J^T + lam I)^-1 J M^-1."""
    A = J @ M_inv @ J.T + max(lam, 1e-9) * np.eye(6)
    J_bar_T = np.linalg.solve(A, J @ M_inv)
    return np.eye(7) - J.T @ J_bar_T


@dataclass
class ImpedanceConfig:
    K_x: np.ndarray = field(default_factory=lambda: np.array([600.0, 600.0, 600.0, 45.0, 45.0, 45.0]))
    D_x: np.ndarray = field(default_factory=lambda: np.array([48.0, 48.0, 48.0, 5.0, 5.0, 5.0]))
    K_null: np.ndarray = field(default_factory=lambda: np.full(7, 4.0))
    D_null: np.ndarray = field(default_factory=lambda: np.full(7, 1.2))
    q_ref: np.ndarray = field(default_factory=lambda: np.zeros(7))
    lambda_dyn: float = 1e-4
    enable_collision_softening: bool = True
    soft_trigger_nm: float = 6.0
    soft_recover_nm: float = 3.5
    alpha_min: float = 0.20
    tau_down_s: float = 0.020
    tau_up_s: float = 0.300
    tau_max: np.ndarray = field(default_factory=lambda: np.array([60.0, 60.0, 45.0, 45.0, 25.0, 25.0, 15.0]))
    payload_mass_kg: float = 0.0
    payload_com_in_ee: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gravity_mps2: float = 9.80665

    @classmethod
    def stiff_ee_free_elbow(cls) -> "ImpedanceConfig":
        return cls(
            K_x=np.array([2000.0, 2000.0, 2000.0, 120.0, 120.0, 120.0]),
            D_x=np.array([120.0, 120.0, 120.0, 12.0, 12.0, 12.0]),
            K_null=np.full(7, 0.8),
            D_null=np.full(7, 1.4),
            soft_trigger_nm=12.0,
            soft_recover_nm=7.0,
            alpha_min=0.25,
        )

    @classmethod
    def whole_arm_soft(cls) -> "ImpedanceConfig":
        return cls(
            K_x=np.array([380.0, 380.0, 380.0, 30.0, 30.0, 30.0]),
            D_x=np.array([40.0, 40.0, 40.0, 4.5, 4.5, 4.5]),
            K_null=np.full(7, 2.0),
            D_null=np.full(7, 1.2),
            soft_trigger_nm=5.0,
            soft_recover_nm=2.8,
            alpha_min=0.15,
        )


class CartesianImpedanceController:
    def __init__(self, cfg: ImpedanceConfig | None = None):
        self.cfg = cfg if cfg is not None else ImpedanceConfig()
        self.alpha_coll = 1.0
        self.coll_latched = False

    def reset(self) -> None:
        self.alpha_coll = 1.0
        self.coll_latched = False

    def payload_feedforward_wrench(self, R_cur: np.ndarray) -> np.ndarray:
        w = np.zeros(6, dtype=np.float64)
        if self.cfg.payload_mass_kg <= 0.0:
            return w
        f_hold = np.array([0.0, 0.0, self.cfg.payload_mass_kg * self.cfg.gravity_mps2], dtype=np.float64)
        r_world = R_cur @ self.cfg.payload_com_in_ee
        w[:3] = f_hold
        w[3:] = np.cross(r_world, f_hold)
        return w

    def step(
        self,
        p_cur: np.ndarray,
        R_cur: np.ndarray,
        p_des: np.ndarray,
        R_des: np.ndarray,
        x_dot_des: np.ndarray,
        J: np.ndarray,
        M_inv: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
        tau_ext_total: np.ndarray,
        dt_s: float,
    ) -> dict:
        w_payload = self.payload_feedforward_wrench(R_cur)
        tau_payload = J.T @ w_payload

        tau_ext_net = tau_ext_total - tau_payload
        peak_ext = float(np.max(np.abs(tau_ext_net)))
        if self.cfg.enable_collision_softening:
            if (not self.coll_latched) and peak_ext >= self.cfg.soft_trigger_nm:
                self.coll_latched = True
            elif self.coll_latched and peak_ext <= self.cfg.soft_recover_nm:
                self.coll_latched = False
            target = self.cfg.alpha_min if self.coll_latched else 1.0
            tc = max(self.cfg.tau_down_s if self.coll_latched else self.cfg.tau_up_s, 1e-4)
            a = 1.0 - float(np.exp(-max(dt_s, 0.0) / tc))
            self.alpha_coll = float(np.clip(self.alpha_coll + a * (target - self.alpha_coll), self.cfg.alpha_min, 1.0))
        else:
            self.alpha_coll = 1.0
            self.coll_latched = False

        e_x = np.concatenate([p_des - p_cur, orientation_error_so3(R_cur, R_des)])
        f_ee = self.alpha_coll * self.cfg.K_x * e_x + self.cfg.D_x * (self.alpha_coll * x_dot_des - J @ qd)
        tau_ee = J.T @ f_ee

        N_dyn_T = dynamic_nullspace_projector(J, M_inv, self.cfg.lambda_dyn)
        tau_null = N_dyn_T @ (self.cfg.K_null * (self.cfg.q_ref - q) - self.cfg.D_null * qd)

        tau_total = np.clip(tau_ee + tau_null + tau_payload, -self.cfg.tau_max, self.cfg.tau_max)
        return {
            "tau_total": tau_total,
            "tau_ee": tau_ee,
            "tau_null": tau_null,
            "tau_payload": tau_payload,
            "pose_error": e_x,
            "alpha_coll": self.alpha_coll,
            "collision_active": self.coll_latched,
        }


class DualArmCooperativeAdmittance:
    def __init__(
        self,
        M_virt: np.ndarray | None = None,
        D_virt: np.ndarray | None = None,
        K_virt: np.ndarray | None = None,
        force_deadband_n: float = 6.0,
        max_offset_m: float = 0.12,
        max_vel_mps: float = 0.35,
        force_lpf_hz: float = 12.0,
    ):
        self.M_virt = np.full(3, 8.0) if M_virt is None else np.asarray(M_virt, dtype=np.float64)
        self.D_virt = np.full(3, 140.0) if D_virt is None else np.asarray(D_virt, dtype=np.float64)
        self.K_virt = np.full(3, 550.0) if K_virt is None else np.asarray(K_virt, dtype=np.float64)
        self.force_deadband_n = float(force_deadband_n)
        self.max_offset_m = float(max_offset_m)
        self.max_vel_mps = float(max_vel_mps)
        self.force_lpf_hz = float(force_lpf_hz)
        self.dp = np.zeros(3, dtype=np.float64)
        self.dv = np.zeros(3, dtype=np.float64)
        self.f_filtered = np.zeros(3, dtype=np.float64)

    @staticmethod
    def estimate_arm_wrench_6d(J: np.ndarray, tau_excess: np.ndarray, damping: float = 1e-4) -> np.ndarray:
        A = J @ J.T + max(damping, 1e-9) * np.eye(6)
        return np.linalg.solve(A, J @ tau_excess)

    def step(self, f_ext_world: np.ndarray, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
        dt = float(np.clip(dt_s, 0.0, 0.05))
        if dt <= 0.0:
            return self.dp.copy(), self.dv.copy()
        alpha = 1.0 - float(np.exp(-2.0 * np.pi * max(self.force_lpf_hz, 0.5) * dt))
        self.f_filtered += alpha * (f_ext_world - self.f_filtered)
        f_eff = np.sign(self.f_filtered) * np.maximum(0.0, np.abs(self.f_filtered) - self.force_deadband_n)
        acc = (f_eff - self.D_virt * self.dv - self.K_virt * self.dp) / np.maximum(self.M_virt, 0.5)
        self.dv = np.clip(self.dv + acc * dt, -self.max_vel_mps, self.max_vel_mps)
        dp_next = self.dp + self.dv * dt
        hit_hi = dp_next > self.max_offset_m
        hit_lo = dp_next < -self.max_offset_m
        self.dp = np.clip(dp_next, -self.max_offset_m, self.max_offset_m)
        self.dv[hit_hi & (self.dv > 0.0)] = 0.0
        self.dv[hit_lo & (self.dv < 0.0)] = 0.0
        return self.dp.copy(), self.dv.copy()
