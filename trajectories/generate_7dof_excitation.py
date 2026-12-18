#!/usr/bin/env python3
"""Generic 7-DOF Redundant Manipulator 3-Stage Identification Excitation Generator.

Generates three orthogonal, C2-smooth, 200 Hz trajectories (t, q1..q7):
  1. Static workspace gravity grid (32 poses, quintic transitions <= 0.50 rad/s, 1.5 s hold)
  2. Axis-wise multi-speed Stribeck friction sweeps (0.04 / 0.14 / 0.42 rad/s, zero jumps)
  3. 5-harmonic dynamic Fourier excitation (36 s main + 18 s independent validation,
     all 7 joints calibrated to 2.5-3.5 rad/s^2 peak acceleration)

An optional `pose_validator(q) -> bool` hook can be passed to enforce custom 3D
self-collision / workspace clearance constraints for any specific robot model.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Callable

import numpy as np


PoseValidator = Callable[[np.ndarray], bool]


def quintic_interp(q0: np.ndarray, q1: np.ndarray, duration_s: float, rate_hz: float) -> np.ndarray:
    """Zero-velocity, zero-acceleration quintic polynomial transition [N, 7]."""
    n = max(2, int(round(duration_s * rate_hz)))
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)[:, None]
    s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    return q0[None, :] + (q1 - q0)[None, :] * s


def save_csv(path: Path, q_traj: np.ndarray, rate_hz: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(len(q_traj), dtype=np.float64) / rate_hz
    data = np.column_stack([t, q_traj])
    np.savetxt(
        path,
        data,
        delimiter=",",
        header="t,q1,q2,q3,q4,q5,q6,q7",
        comments="",
        fmt=["%.6f"] + ["%.8f"] * 7,
    )


def _segment_valid(q0: np.ndarray, q1: np.ndarray, validator: PoseValidator, n_check: int = 8) -> bool:
    for s in np.linspace(0.0, 1.0, n_check):
        if not validator((1.0 - s) * q0 + s * q1):
            return False
    return True


def generate_static_grid(
    cfg: dict,
    safe_lo: np.ndarray,
    safe_hi: np.ndarray,
    validator: PoseValidator,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[np.ndarray]]:
    rate_hz = float(cfg["rate_hz"])
    scfg = cfg["static_grid"]
    q_home = np.asarray(cfg["q_home_rad"], dtype=np.float64)

    anchors = [
        q_home,
        np.array([-0.40, 1.25, -0.25, 1.15, 0.85, -0.60, -0.95]),
        np.array([-0.60, 1.05, -0.75, 1.30, 0.90, -0.30, 0.70]),
        np.array([0.55, 0.90, 0.60, 1.20, -0.50, 0.65, 0.45]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),  # outstretched high-gravity pose
        np.array([0.0, 0.75, 0.0, 1.25, 0.0, 0.80, 0.0]),
        np.array([0.0, -0.65, 0.0, 1.10, 0.0, -0.80, 0.0]),
        np.array([-0.85, 0.60, -0.85, 1.35, 0.60, 0.90, -0.85]),
        np.array([0.85, 0.60, 0.85, 1.35, -0.60, -0.90, 0.85]),
        np.array([-0.35, -0.80, 0.45, -0.90, -0.70, 0.75, 0.65]),
        np.array([0.35, 1.05, -0.45, 0.45, 0.80, -0.90, -0.65]),
        np.array([1.10, 0.35, -1.05, 1.05, -1.00, 1.00, 0.90]),
    ]

    poses: list[np.ndarray] = [q_home.copy()]
    for p in anchors[1:]:
        p = np.clip(p, safe_lo, safe_hi)
        if validator(p) and _segment_valid(poses[-1], p, validator):
            poses.append(p)

    target_n = int(scfg["num_poses"])
    attempts = 0
    while len(poses) < target_n and attempts < 4000:
        attempts += 1
        q = rng.uniform(safe_lo * 0.80, safe_hi * 0.80)
        q[1] = float(rng.uniform(max(safe_lo[1], -0.95), min(safe_hi[1], 1.35)))
        if validator(q) and _segment_valid(poses[-1], q, validator):
            poses.append(q)
    poses.append(q_home.copy())

    hold_n = int(round(float(scfg["hold_s"]) * rate_hz))
    vmax = float(scfg["max_transition_vel_rad_s"])
    min_dur = float(scfg["min_transition_s"])
    chunks = []
    for i, p in enumerate(poses):
        if i > 0:
            dist = float(np.max(np.abs(p - poses[i - 1])))
            # Quintic peak velocity = 1.875 * dist / dur
            dur = max(min_dur, 1.875 * dist / max(vmax, 1e-6))
            chunks.append(quintic_interp(poses[i - 1], p, dur, rate_hz)[1:])
        chunks.append(np.repeat(p[None, :], hold_n, axis=0))
    return np.vstack(chunks), poses


def generate_stribeck_sweeps(
    cfg: dict,
    safe_lo: np.ndarray,
    safe_hi: np.ndarray,
    validator: PoseValidator,
) -> np.ndarray:
    rate_hz = float(cfg["rate_hz"])
    scfg = cfg["stribeck"]
    q_home = np.asarray(cfg["q_home_rad"], dtype=np.float64)
    q_base = np.asarray(scfg["base_pose_rad"], dtype=np.float64)
    speeds = [float(s) for s in scfg["speeds_rad_s"]]
    spans = [float(s) for s in scfg["spans_rad"]]
    t_ramp = float(scfg["ramp_s"])

    chunks = [quintic_interp(q_home, q_base, 1.5, rate_hz)]
    cur_q = q_base.copy()

    for j in range(7):
        span = spans[j]
        lo_j = max(float(safe_lo[j]) + 0.05, float(q_base[j]) - span)
        hi_j = min(float(safe_hi[j]) - 0.05, float(q_base[j]) + span)
        q_lo_p = q_base.copy()
        q_hi_p = q_base.copy()
        q_lo_p[j] = lo_j
        q_hi_p[j] = hi_j

        if not (_segment_valid(cur_q, q_lo_p, validator) and _segment_valid(q_lo_p, q_hi_p, validator)):
            q_lo_p[j] = max(float(safe_lo[j]) + 0.05, float(q_base[j]) - 0.22)
            q_hi_p[j] = min(float(safe_hi[j]) - 0.05, float(q_base[j]) + 0.22)

        chunks.append(quintic_interp(cur_q, q_lo_p, 2.0, rate_hz)[1:])
        cur_q = q_lo_p.copy()

        for spd in speeds:
            for q_tgt in (q_hi_p, q_lo_p):
                dist = abs(float(q_tgt[j] - cur_q[j]))
                t_const = max(0.3, dist / spd - t_ramp)
                t_tot = t_const + 2.0 * t_ramp
                n = max(10, int(round(t_tot * rate_hz)))
                tt = np.linspace(0.0, t_tot, n, dtype=np.float64)
                v = np.zeros(n, dtype=np.float64)
                m1 = tt < t_ramp
                m2 = (tt >= t_ramp) & (tt <= t_tot - t_ramp)
                m3 = tt > t_tot - t_ramp
                v[m1] = 0.5 * (1.0 - np.cos(np.pi * tt[m1] / t_ramp))
                v[m2] = 1.0
                v[m3] = 0.5 * (1.0 - np.cos(np.pi * (t_tot - tt[m3]) / t_ramp))
                s = np.cumsum(v)
                s = (s - s[0]) / max(float(s[-1] - s[0]), 1e-9)
                seg = cur_q[None, :] + (q_tgt - cur_q)[None, :] * s[:, None]
                chunks.append(seg[1:])
                cur_q = q_tgt.copy()

        chunks.append(quintic_interp(cur_q, q_base, 2.0, rate_hz)[1:])
        cur_q = q_base.copy()

    chunks.append(quintic_interp(cur_q, q_home, 1.5, rate_hz)[1:])
    return np.vstack(chunks)


def _build_fourier_segment(
    dur_s: float,
    period_s: float,
    harmonics: int,
    window_s: float,
    rate_hz: float,
    q_center: np.ndarray,
    safe_lo: np.ndarray,
    safe_hi: np.ndarray,
    max_amp: np.ndarray,
    max_vel: float,
    acc_range: tuple[float, float],
    validator: PoseValidator,
    seed: int,
) -> np.ndarray:
    rr = np.random.default_rng(seed)
    n = int(round(dur_s * rate_hz))
    tt = np.linspace(0.0, dur_s, n, dtype=np.float64)
    wf = 2.0 * np.pi / period_s

    win = np.ones(n, dtype=np.float64)
    m1 = tt < window_s
    m2 = tt > (dur_s - window_s)
    win[m1] = 0.5 * (1.0 - np.cos(np.pi * tt[m1] / window_s))
    win[m2] = 0.5 * (1.0 - np.cos(np.pi * (dur_s - tt[m2]) / window_s))

    for _ in range(150):
        q_seg = np.tile(q_center, (n, 1))
        all_ok = True
        for j in range(7):
            axis_ok = False
            for _ in range(40):
                sig = np.zeros(n, dtype=np.float64)
                for h in range(1, harmonics + 1):
                    a_h = rr.uniform(-1.0, 1.0) / (h ** 0.35)
                    b_h = rr.uniform(-1.0, 1.0) / (h ** 0.35)
                    sig += a_h * np.sin(h * wf * tt) + b_h * np.cos(h * wf * tt)
                sig -= sig[0]
                sig *= win
                raw_acc = float(np.max(np.abs(np.diff(sig, n=2) * (rate_hz ** 2))))
                raw_vel = float(np.max(np.abs(np.diff(sig) * rate_hz)))
                raw_pos = float(np.max(np.abs(sig)))
                if raw_acc < 1e-6 or raw_pos < 1e-6:
                    continue
                target_a = float(rr.uniform(acc_range[0], acc_range[1]))
                scale = target_a / raw_acc
                q_j = q_center[j] + sig * scale
                if (
                    raw_pos * scale <= max_amp[j]
                    and raw_vel * scale <= max_vel
                    and float(np.min(q_j)) >= float(safe_lo[j])
                    and float(np.max(q_j)) <= float(safe_hi[j])
                ):
                    q_seg[:, j] = q_j
                    axis_ok = True
                    break
            if not axis_ok:
                all_ok = False
                break
        if not all_ok:
            continue

        if all(validator(q_seg[idx]) for idx in range(0, n, 20)):
            return q_seg
    raise RuntimeError("Failed to find valid Fourier excitation segment within constraints.")


def generate_fourier_excitation(
    cfg: dict,
    safe_lo: np.ndarray,
    safe_hi: np.ndarray,
    validator: PoseValidator,
) -> tuple[np.ndarray, dict]:
    rate_hz = float(cfg["rate_hz"])
    fcfg = cfg["fourier"]
    q_home = np.asarray(cfg["q_home_rad"], dtype=np.float64)
    q_center = np.asarray(fcfg["center_pose_rad"], dtype=np.float64)
    max_amp = np.asarray(fcfg["max_amp_rad"], dtype=np.float64)

    f_main = _build_fourier_segment(
        dur_s=float(fcfg["main_duration_s"]),
        period_s=float(fcfg["main_period_s"]),
        harmonics=int(fcfg["harmonics"]),
        window_s=float(fcfg["window_s"]),
        rate_hz=rate_hz,
        q_center=q_center,
        safe_lo=safe_lo,
        safe_hi=safe_hi,
        max_amp=max_amp,
        max_vel=float(fcfg["max_vel_rad_s"]),
        acc_range=tuple(fcfg["main_target_acc_rad_s2"]),
        validator=validator,
        seed=20261,
    )
    f_val = _build_fourier_segment(
        dur_s=float(fcfg["val_duration_s"]),
        period_s=float(fcfg["val_period_s"]),
        harmonics=int(fcfg["harmonics"]),
        window_s=float(fcfg["window_s"]),
        rate_hz=rate_hz,
        q_center=q_center,
        safe_lo=safe_lo,
        safe_hi=safe_hi,
        max_amp=max_amp,
        max_vel=float(fcfg["max_vel_rad_s"]),
        acc_range=tuple(fcfg["val_target_acc_rad_s2"]),
        validator=validator,
        seed=20269,
    )

    pause_n = int(round(float(fcfg["pause_s"]) * rate_hz))
    pause = np.repeat(q_center[None, :], pause_n, axis=0)
    intro = quintic_interp(q_home, q_center, 2.0, rate_hz)
    outro = quintic_interp(q_center, q_home, 2.0, rate_hz)[1:]
    q_all = np.vstack([intro, pause, f_main[1:], pause, f_val[1:], pause, outro])

    t_fit_start = (len(intro) + len(pause)) / rate_hz
    t_fit_end = (len(intro) + len(pause) + len(f_main) - 1) / rate_hz
    t_val_start = (len(intro) + len(pause) + len(f_main) - 1 + len(pause)) / rate_hz
    t_val_end = (len(intro) + len(pause) + len(f_main) - 1 + len(pause) + len(f_val) - 1) / rate_hz

    meta = {
        "kind": "5_harmonic_fourier_with_pauses_and_validation",
        "rate_hz": rate_hz,
        "fit_start_s": round(t_fit_start, 3),
        "fit_end_s": round(t_fit_end, 3),
        "validation_start_s": round(t_val_start, 3),
        "validation_end_s": round(t_val_end, 3),
        "total_duration_s": round(len(q_all) / rate_hz, 3),
        "target_acc_rad_s2": [2.5, 3.5],
    }
    return q_all, meta


# =============================================================================
# Base-Parameter Condition-Number Optimized Fourier Excitation (Zero-Vel/Acc)
# =============================================================================


@dataclass
class FourierTrajectory:
    """Analytical K-harmonic finite Fourier excitation trajectory for 7-DOF arms.

    Parameterization:
        q_j(t)   = q0_j + sum_{k=1..K} [ A_{j,k} sin(k w t) + B_{j,k} cos(k w t) ]
        qd_j(t)  =        sum_{k=1..K} [ (k w) A_{j,k} cos(k w t) - (k w) B_{j,k} sin(k w t) ]
        qdd_j(t) =       -sum_{k=1..K} [ (k w)^2 A_{j,k} sin(k w t) + (k w)^2 B_{j,k} cos(k w t) ]
    so qd(0) = qd(T) = 0 iff sum_k k A_{j,k} = 0, and qdd(0) = qdd(T) = 0 iff sum_k k^2 B_{j,k} = 0.
    """

    q0: np.ndarray  # (7,)
    A: np.ndarray  # (7, K)
    B: np.ndarray  # (7, K)
    omega: float  # fundamental angular frequency 2*pi / T [rad/s]

    @property
    def n_joints(self) -> int:
        return int(self.q0.shape[0])

    @property
    def K(self) -> int:
        return int(self.A.shape[1])

    @property
    def period(self) -> float:
        return float(2.0 * np.pi / self.omega)

    def project_boundary(self) -> "FourierTrajectory":
        """Orthogonally project (A, B) to enforce exact qd(0)=qd(T)=0 and qdd(0)=qdd(T)=0."""
        k = np.arange(1, self.K + 1, dtype=np.float64)
        cA = k[None, :]
        cB = (k * k)[None, :]
        A = self.A - np.sum(self.A * cA, axis=1, keepdims=True) / float(np.sum(cA * cA)) * cA
        B = self.B - np.sum(self.B * cB, axis=1, keepdims=True) / float(np.sum(cB * cB)) * cB
        # Also shift q0 so q(0) stays near q0 (optional: keep q0 fixed, q(0) = q0 + sum(B))
        return FourierTrajectory(self.q0.copy(), A, B, self.omega)

    def sample(self, n_samples: int, n_periods: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Analytically evaluate (t, q, qd, qdd) over n_periods."""
        dur = n_periods * self.period
        t = np.linspace(0.0, dur, n_samples, endpoint=False, dtype=np.float64)
        k = np.arange(1, self.K + 1, dtype=np.float64)
        kw = k * self.omega  # (K,)
        arg = t[:, None] * kw[None, :]  # (N, K)
        S = np.sin(arg)
        C = np.cos(arg)

        q = self.q0[None, :] + S @ self.A.T + C @ self.B.T
        qd = C @ (self.A * kw[None, :]).T - S @ (self.B * kw[None, :]).T
        qdd = -S @ (self.A * (kw * kw)[None, :]).T - C @ (self.B * (kw * kw)[None, :]).T
        return t, q, qd, qdd

    def scale_speed(self, speed_factor: float) -> "FourierTrajectory":
        """Return a time-scaled trajectory with identical path q(tau) at `speed_factor` velocity.

        Used to generate 100% / 50% / 25% cross-speed validation trajectories that cleanly
        separate velocity-dependent friction from acceleration-dependent inertia.
        """
        if speed_factor <= 0.0:
            raise ValueError("speed_factor must be positive.")
        return FourierTrajectory(self.q0.copy(), self.A.copy(), self.B.copy(), self.omega * speed_factor)


def fit_fourier_limits(
    traj: FourierTrajectory,
    lo: np.ndarray,
    hi: np.ndarray,
    vmax: np.ndarray,
    amax: np.ndarray,
    n_check: int = 240,
    safety: float = 0.97,
) -> FourierTrajectory:
    """Scale each joint's (A, B) to utilize its position/velocity/acceleration budget without violation."""
    out = FourierTrajectory(traj.q0.copy(), traj.A.copy(), traj.B.copy(), traj.omega)
    for _ in range(6):
        _, q, qd, qdd = out.sample(n_check, 1.0)
        scales = np.ones(out.n_joints, dtype=np.float64)
        for j in range(out.n_joints):
            q0 = float(out.q0[j])
            dev = q[:, j] - q0
            kval = 1e9
            if float(np.max(dev)) > 1e-12:
                kval = min(kval, (float(hi[j]) - q0) / float(np.max(dev)))
            if float(np.min(dev)) < -1e-12:
                kval = min(kval, (q0 - float(lo[j])) / float(np.max(-dev)))
            max_v = float(np.max(np.abs(qd[:, j])))
            if max_v > 1e-12:
                kval = min(kval, float(vmax[j]) / max_v)
            max_a = float(np.max(np.abs(qdd[:, j])))
            if max_a > 1e-12:
                kval = min(kval, float(amax[j]) / max_a)
            target = min(6.0, safety * kval)
            if abs(target - 1.0) > 0.02:
                scales[j] = max(target, 1e-4)
        if np.all(np.abs(scales - 1.0) <= 0.02):
            break
        out.A *= scales[:, None]
        out.B *= scales[:, None]

    # Final strict shrink if numerical rounding exceeded any limit
    for _ in range(4):
        _, q, qd, qdd = out.sample(n_check, 1.0)
        bad = False
        for j in range(out.n_joints):
            if (
                float(np.max(q[:, j])) > float(hi[j]) + 1e-9
                or float(np.min(q[:, j])) < float(lo[j]) - 1e-9
                or float(np.max(np.abs(qd[:, j]))) > float(vmax[j]) + 1e-9
                or float(np.max(np.abs(qdd[:, j]))) > float(amax[j]) + 1e-9
            ):
                bad = True
                out.A[j] *= 0.96
                out.B[j] *= 0.96
        if not bad:
            break
    return out


def _pivoted_qr_base_indices(X: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Pure-NumPy column-pivoted Modified Gram-Schmidt to extract linearly independent base columns."""
    R_work = np.asarray(X, dtype=np.float64).copy()
    n_cols = R_work.shape[1]
    piv = np.arange(n_cols, dtype=int)
    norms_sq = np.sum(R_work * R_work, axis=0)
    max_norm = float(np.sqrt(np.max(norms_sq))) if n_cols > 0 else 0.0
    if max_norm <= 1e-30:
        return np.array([], dtype=int)

    selected: list[int] = []
    for k in range(min(R_work.shape[0], n_cols)):
        rel_idx = int(np.argmax(norms_sq[k:])) + k
        if np.sqrt(max(norms_sq[rel_idx], 0.0)) <= tol * max_norm:
            break
        if rel_idx != k:
            R_work[:, [k, rel_idx]] = R_work[:, [rel_idx, k]]
            piv[[k, rel_idx]] = piv[[rel_idx, k]]
            norms_sq[[k, rel_idx]] = norms_sq[[rel_idx, k]]
        v = R_work[:, k]
        vn = float(np.linalg.norm(v))
        if vn <= tol * max_norm:
            break
        u = v / vn
        selected.append(int(piv[k]))
        if k + 1 < n_cols:
            proj = u @ R_work[:, k + 1 :]
            R_work[:, k + 1 :] -= np.outer(u, proj)
            norms_sq[k + 1 :] = np.sum(R_work[:, k + 1 :] ** 2, axis=0)
    return np.sort(np.asarray(selected, dtype=int))


def optimize_base_parameter_fourier(
    arm: object,
    safe_lo: np.ndarray,
    safe_hi: np.ndarray,
    vmax: np.ndarray,
    amax: np.ndarray,
    validator: PoseValidator | None = None,
    period_s: float = 16.0,
    harmonics: int = 5,
    n_eval: int = 60,
    n_candidates: int = 40,
    seed: int = 20261214,
) -> tuple[FourierTrajectory, dict]:
    """Optimize a boundary-projected Fourier trajectory to minimize base-parameter condition number.

    Targets the A-chain inertial base parameters: [7-link 42 inertia columns | 7 joint bias columns],
    enforces exact qd(0)=qd(T)=0, qdd(0)=qdd(T)=0 via boundary projection, and fits per-axis limits.
    """
    rng = np.random.default_rng(seed)
    q0 = 0.5 * (safe_lo + safe_hi)
    omega = 2.0 * np.pi / period_s
    # Free inertia columns (Ixx, Ixy, Ixz, Iyy, Iyz, Izz) per link + 7 joint bias columns
    free_cols = np.asarray([10 * i + c for i in range(7) for c in range(4, 10)], dtype=int)

    def make_X(q: np.ndarray, qd: np.ndarray, qdd: np.ndarray) -> np.ndarray:
        Y = arm.regressor(q, qd, qdd)  # type: ignore[attr-defined]
        X = np.zeros((7, len(free_cols) + 7), dtype=np.float64)
        X[:, : len(free_cols)] = Y[:, free_cols]
        X[:, len(free_cols) :] = np.eye(7)
        return X

    # Extract base-parameter column indices from random feasible states
    X_rand = np.vstack(
        [
            make_X(
                rng.uniform(safe_lo, safe_hi),
                rng.uniform(-vmax, vmax),
                rng.uniform(-amax, amax),
            )
            for _ in range(120)
        ]
    )
    base_idx = _pivoted_qr_base_indices(X_rand, tol=1e-7)

    def eval_cond(traj: FourierTrajectory, n_pts: int = n_eval) -> float:
        _, q, qd, qdd = traj.sample(n_pts, 1.0)
        X = np.vstack([make_X(q[k], qd[k], qdd[k]) for k in range(n_pts)])
        s = np.linalg.svd(X[:, base_idx], compute_uv=False)
        return float(s[0] / max(s[-1], 1e-30))

    def is_valid(traj: FourierTrajectory) -> bool:
        _, q, qd, qdd = traj.sample(max(n_eval, 120), 1.0)
        if np.any(q < safe_lo - 1e-8) or np.any(q > safe_hi + 1e-8):
            return False
        if np.any(np.abs(qd) > vmax + 1e-8) or np.any(np.abs(qdd) > amax + 1e-8):
            return False
        if validator is not None:
            if not all(validator(q[k]) for k in range(0, len(q), 6)):
                return False
        return True

    k_decay = np.arange(1, harmonics + 1, dtype=np.float64) ** 0.8
    best_traj: FourierTrajectory | None = None
    best_cond = float("inf")
    baseline_cond = float("inf")

    for idx in range(n_candidates):
        A_raw = rng.normal(0.0, 1.0, size=(7, harmonics)) / k_decay[None, :]
        B_raw = rng.normal(0.0, 1.0, size=(7, harmonics)) / k_decay[None, :]
        cand = fit_fourier_limits(
            FourierTrajectory(q0.copy(), A_raw, B_raw, omega).project_boundary(),
            safe_lo,
            safe_hi,
            vmax,
            amax,
        )
        if not is_valid(cand):
            continue
        c = eval_cond(cand)
        if baseline_cond == float("inf"):
            baseline_cond = c
        if c < best_cond:
            best_traj = cand
            best_cond = c

    if best_traj is None:
        raise RuntimeError("Failed to find a feasible base-parameter Fourier trajectory.")

    # Local coordinate refinement around best candidate
    for _ in range(2):
        improved = False
        for j in range(7):
            for factor in (0.90, 0.96, 1.05):
                A_try = best_traj.A.copy()
                B_try = best_traj.B.copy()
                A_try[j] *= factor
                B_try[j] *= factor
                cand = fit_fourier_limits(
                    FourierTrajectory(q0.copy(), A_try, B_try, omega).project_boundary(),
                    safe_lo,
                    safe_hi,
                    vmax,
                    amax,
                )
                if not is_valid(cand):
                    continue
                c = eval_cond(cand)
                if c < best_cond:
                    best_traj = cand
                    best_cond = c
                    improved = True
        if not improved:
            break

    meta = {
        "kind": "base_parameter_optimized_fourier",
        "harmonics": harmonics,
        "period_s": period_s,
        "base_rank": int(len(base_idx)),
        "cond_baseline": round(float(baseline_cond), 3),
        "cond_optimized": round(float(best_cond), 3),
        "boundary": "projected: sum(k*A_k)=0, sum(k^2*B_k)=0 (qd(0)=qd(T)=0, qdd(0)=qdd(T)=0)",
        "q0": [round(float(x), 6) for x in best_traj.q0],
    }
    return best_traj, meta


def audit_trajectory(q_all: np.ndarray, rate_hz: float, soft_lo: np.ndarray, soft_hi: np.ndarray) -> dict:
    qd = np.diff(q_all, axis=0) * rate_hz
    qdd = np.diff(qd, axis=0) * rate_hz
    violations = int(np.sum((q_all < soft_lo) | (q_all > soft_hi)))
    min_margin = float(np.min(np.minimum(q_all - soft_lo, soft_hi - q_all)))
    return {
        "duration_s": round(len(q_all) / rate_hz, 2),
        "samples": int(len(q_all)),
        "soft_limit_violations": violations,
        "min_limit_margin_rad": round(min_margin, 4),
        "max_vel_rad_s": [round(float(v), 3) for v in np.max(np.abs(qd), axis=0)],
        "max_acc_rad_s2": [round(float(a), 3) for a in np.max(np.abs(qdd), axis=0)],
    }


def generate_all(
    config_path: Path,
    out_dir: Path,
    validator: PoseValidator | None = None,
    optimize_base: bool = False,
) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    rate_hz = float(cfg["rate_hz"])
    soft_lo = np.asarray(cfg["soft_limits_lo_rad"], dtype=np.float64)
    soft_hi = np.asarray(cfg["soft_limits_hi_rad"], dtype=np.float64)
    margin = float(cfg["safety_margin_rad"])
    safe_lo = soft_lo + margin
    safe_hi = soft_hi - margin

    def default_validator(q: np.ndarray) -> bool:
        if np.any(q < safe_lo) or np.any(q > safe_hi):
            return False
        return True if validator is None else bool(validator(q))

    rng = np.random.default_rng(20261210)
    out_dir.mkdir(parents=True, exist_ok=True)

    q_static, static_poses = generate_static_grid(cfg, safe_lo, safe_hi, default_validator, rng)
    p_static = out_dir / "static_grid_200Hz.csv"
    save_csv(p_static, q_static, rate_hz)
    (out_dir / "static_grid_poses.json").write_text(
        json.dumps({"poses": [[round(float(v), 5) for v in p] for p in static_poses]}, indent=2),
        encoding="utf-8",
    )

    q_stribeck = generate_stribeck_sweeps(cfg, safe_lo, safe_hi, default_validator)
    p_stribeck = out_dir / "stribeck_200Hz.csv"
    save_csv(p_stribeck, q_stribeck, rate_hz)

    q_fourier, fourier_meta = generate_fourier_excitation(cfg, safe_lo, safe_hi, default_validator)
    p_fourier = out_dir / "fourier_ident_200Hz.csv"
    save_csv(p_fourier, q_fourier, rate_hz)
    (out_dir / "fourier_ident_meta.json").write_text(
        json.dumps(fourier_meta, indent=2),
        encoding="utf-8",
    )

    report: dict = {
        "static_grid": {"csv": p_static.name, **audit_trajectory(q_static, rate_hz, soft_lo, soft_hi)},
        "stribeck_sweeps": {"csv": p_stribeck.name, **audit_trajectory(q_stribeck, rate_hz, soft_lo, soft_hi)},
        "fourier_dynamic": {"csv": p_fourier.name, **audit_trajectory(q_fourier, rate_hz, soft_lo, soft_hi)},
    }

    if optimize_base:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "identification"))
        from dynamics_model import Generic7DofArm

        arm = Generic7DofArm.default_srs()
        vmax = np.full(7, float(cfg["fourier"]["max_vel_rad_s"]), dtype=np.float64)
        amax = np.full(7, float(cfg["fourier"]["main_target_acc_rad_s2"][1]), dtype=np.float64)
        best_traj, base_meta = optimize_base_parameter_fourier(
            arm, safe_lo, safe_hi, vmax, amax, validator=default_validator, period_s=16.0, harmonics=5
        )
        n_pts = int(round(3.0 * best_traj.period * rate_hz))
        _, q_opt, _, _ = best_traj.sample(n_pts, 3.0)
        p_opt = out_dir / "fourier_base_opt_200Hz.csv"
        save_csv(p_opt, q_opt, rate_hz)

        # Export 50% speed variant for cross-speed inertia vs. friction validation
        half_traj = best_traj.scale_speed(0.5)
        _, q_half, _, _ = half_traj.sample(int(round(2.0 * half_traj.period * rate_hz)), 2.0)
        p_half = out_dir / "fourier_base_opt_50pct_200Hz.csv"
        save_csv(p_half, q_half, rate_hz)

        (out_dir / "fourier_base_opt_meta.json").write_text(
            json.dumps(base_meta, indent=2),
            encoding="utf-8",
        )
        report["fourier_base_opt"] = {
            "csv": p_opt.name,
            "cond_optimized": base_meta["cond_optimized"],
            "base_rank": base_meta["base_rank"],
            **audit_trajectory(q_opt, rate_hz, soft_lo, soft_hi),
        }
        report["fourier_base_opt_50pct"] = {
            "csv": p_half.name,
            **audit_trajectory(q_half, rate_hz, soft_lo, soft_hi),
        }

    (out_dir / "trajectory_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate generic 7-DOF 3-stage identification trajectories.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config_generic_7dof.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "generated_200Hz",
    )
    parser.add_argument(
        "--optimize-base",
        action="store_true",
        help="Also optimize a boundary-projected base-parameter Fourier trajectory and 50%% cross-speed variant.",
    )
    args = parser.parse_args()
    rep = generate_all(args.config, args.out_dir, optimize_base=args.optimize_base)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
