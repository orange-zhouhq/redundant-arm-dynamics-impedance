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
import json
from pathlib import Path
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


def generate_all(config_path: Path, out_dir: Path, validator: PoseValidator | None = None) -> dict:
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

    report = {
        "static_grid": {"csv": p_static.name, **audit_trajectory(q_static, rate_hz, soft_lo, soft_hi)},
        "stribeck_sweeps": {"csv": p_stribeck.name, **audit_trajectory(q_stribeck, rate_hz, soft_lo, soft_hi)},
        "fourier_dynamic": {"csv": p_fourier.name, **audit_trajectory(q_fourier, rate_hz, soft_lo, soft_hi)},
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
    args = parser.parse_args()
    rep = generate_all(args.config, args.out_dir)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
