"""Zero-Dependency Signal Preprocessing for Robot Dynamics Identification.

Pure-NumPy signal processing utilities tailored for 200 Hz - 1 kHz joint-space
identification logs:
  - Zero-phase low-pass Butterworth filtering (forward-backward biquad cascade
    with odd-reflection padding; no SciPy dependency required)
  - 4th-order central finite differences on filtered joint positions q(t) to
    compute low-noise qd(t) and qdd(t)
  - Multi-period synchronous averaging for periodic Fourier excitation data
  - Stationary-window per-run torque sensor tare extraction
"""
from __future__ import annotations

import numpy as np


def _butterworth_lowpass_biquads(fs: float, cutoff_hz: float, order: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Design an even-order digital Butterworth low-pass filter as cascaded biquad (b, a) sections."""
    if order < 2 or order % 2 != 0:
        raise ValueError("Butterworth filter order must be a positive even integer (e.g., 2 or 4).")
    nyq = 0.5 * fs
    if not (0.0 < cutoff_hz < nyq):
        raise ValueError(f"cutoff_hz ({cutoff_hz}) must lie in (0, Nyquist={nyq}).")

    # Pre-warped analog cutoff frequency via bilinear transform
    k = np.tan(np.pi * cutoff_hz / fs)
    k2 = k * k
    sections: list[tuple[np.ndarray, np.ndarray]] = []
    half = order // 2
    for m in range(half):
        # Analog pole angle for Butterworth polynomial
        theta = np.pi * (2 * m + 1) / (2 * order)
        sin_t = float(np.sin(theta))
        a0 = 1.0 + 2.0 * sin_t * k + k2
        b = np.array([k2 / a0, 2.0 * k2 / a0, k2 / a0], dtype=np.float64)
        a = np.array([1.0, 2.0 * (k2 - 1.0) / a0, (1.0 - 2.0 * sin_t * k + k2) / a0], dtype=np.float64)
        sections.append((b, a))
    return sections


def _lfilter_biquad(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Direct Form II Transposed IIR biquad filter along axis 0 of a 1D or 2D array."""
    x_arr = np.asarray(x, dtype=np.float64)
    squeeze = x_arr.ndim == 1
    if squeeze:
        x_arr = x_arr[:, None]
    n, d = x_arr.shape
    y = np.empty_like(x_arr)
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    a1, a2 = float(a[1]), float(a[2])
    # Steady-state initial conditions matching x[0] to suppress startup transient
    z1 = x_arr[0] * (b1 + b2 - (a1 + a2))
    z2 = x_arr[0] * (b2 - a2)
    for i in range(n):
        xi = x_arr[i]
        yi = b0 * xi + z1
        z1 = b1 * xi - a1 * yi + z2
        z2 = b2 * xi - a2 * yi
        y[i] = yi
    return y[:, 0] if squeeze else y


def zero_phase_lowpass_butter(
    x: np.ndarray,
    fs: float,
    cutoff_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase forward-backward Butterworth low-pass filter along axis 0.

    Uses odd-reflection edge padding (matching scipy.signal.filtfilt) to minimize
    boundary transients.
    """
    arr = np.asarray(x, dtype=np.float64)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[:, None]
    n = arr.shape[0]
    if n < 8:
        return arr[:, 0] if squeeze else arr.copy()

    sections = _butterworth_lowpass_biquads(fs, cutoff_hz, order=order)
    padlen = min(n - 1, 3 * (2 * len(sections) + 1))
    if padlen > 0:
        left = 2.0 * arr[0:1] - arr[padlen:0:-1]
        right = 2.0 * arr[-1:] - arr[-2 : -padlen - 2 : -1]
        padded = np.vstack([left, arr, right])
    else:
        padded = arr.copy()

    # Forward pass
    y = padded
    for b, a in sections:
        y = _lfilter_biquad(b, a, y)
    # Backward pass
    y = y[::-1].copy()
    for b, a in sections:
        y = _lfilter_biquad(b, a, y)
    y = y[::-1]

    out = y[padlen : padlen + n] if padlen > 0 else y
    return out[:, 0] if squeeze else out


def central_diff_4th_order(q: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute velocity qd and acceleration qdd from q(t) via 4th-order central differences.

    Computing both qd and qdd directly from zero-phase low-pass filtered joint positions
    avoids the phase lag and noise amplification of differentiating raw encoder velocity.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    n = q_arr.shape[0]
    if n < 5:
        qd = np.gradient(q_arr, dt, axis=0)
        qdd = np.gradient(qd, dt, axis=0)
        return qd, qdd

    qd = np.empty_like(q_arr)
    qdd = np.empty_like(q_arr)

    # Interior: O(dt^4) central stencils
    qd[2:-2] = (-q_arr[4:] + 8.0 * q_arr[3:-1] - 8.0 * q_arr[1:-3] + q_arr[:-4]) / (12.0 * dt)
    qdd[2:-2] = (
        -q_arr[4:] + 16.0 * q_arr[3:-1] - 30.0 * q_arr[2:-2] + 16.0 * q_arr[1:-3] - q_arr[:-4]
    ) / (12.0 * dt * dt)

    # Boundary rows (2nd-order one-sided / central fallback)
    qd[0] = (-3.0 * q_arr[0] + 4.0 * q_arr[1] - q_arr[2]) / (2.0 * dt)
    qd[1] = (q_arr[2] - q_arr[0]) / (2.0 * dt)
    qd[-2] = (q_arr[-1] - q_arr[-3]) / (2.0 * dt)
    qd[-1] = (3.0 * q_arr[-1] - 4.0 * q_arr[-2] + q_arr[-3]) / (2.0 * dt)

    qdd[0] = (2.0 * q_arr[0] - 5.0 * q_arr[1] + 4.0 * q_arr[2] - q_arr[3]) / (dt * dt)
    qdd[1] = (q_arr[2] - 2.0 * q_arr[1] + q_arr[0]) / (dt * dt)
    qdd[-2] = (q_arr[-1] - 2.0 * q_arr[-2] + q_arr[-3]) / (dt * dt)
    qdd[-1] = (2.0 * q_arr[-1] - 5.0 * q_arr[-2] + 4.0 * q_arr[-3] - q_arr[-4]) / (dt * dt)
    return qd, qdd


def synchronous_period_average(
    signal: np.ndarray,
    period_samples: int,
    drop_first: bool = True,
) -> tuple[np.ndarray, int]:
    """Fold and average complete periods of a periodic excitation signal.

    For N averaged periods of a periodic Fourier trajectory, uncorrelated white noise
    variance is reduced by 1/N (SNR improves by sqrt(N)) with zero harmonic distortion.

    Returns:
        (averaged_period, n_periods_used)
    """
    arr = np.asarray(signal, dtype=np.float64)
    n_total = arr.shape[0]
    n_full = n_total // period_samples
    if n_full < 1:
        raise ValueError(f"Signal length {n_total} is shorter than one period ({period_samples}).")
    start_period = 1 if (drop_first and n_full >= 2) else 0
    used = n_full - start_period
    blocks = np.stack(
        [arr[p * period_samples : (p + 1) * period_samples] for p in range(start_period, n_full)],
        axis=0,
    )
    return np.mean(blocks, axis=0), used


def extract_stationary_tare(
    qd: np.ndarray,
    tau_meas: np.ndarray,
    tau_model: np.ndarray,
    vel_thresh: float = 0.015,
    min_samples: int = 20,
) -> tuple[np.ndarray, int]:
    """Estimate per-run sensor zero-drift (tare) from stationary windows.

    Computes the median residual (tau_meas - tau_model) over samples where all joints
    satisfy |qd_j| < vel_thresh. Useful for removing thermal / boot-time JTS or motor
    offset drift before dynamic identification or online torque control.
    """
    qd_arr = np.asarray(qd, dtype=np.float64)
    mask = np.all(np.abs(qd_arr) < vel_thresh, axis=1)
    count = int(np.sum(mask))
    if count < min_samples:
        return np.zeros(tau_meas.shape[1], dtype=np.float64), count
    tare = np.median(tau_meas[mask] - tau_model[mask], axis=0)
    return tare, count


def preprocess_dynamic_log(
    t: np.ndarray,
    q: np.ndarray,
    tau_jts: np.ndarray,
    tau_motor: np.ndarray | None = None,
    cutoff_hz: float = 6.0,
    filter_order: int = 4,
    trim_edge_samples: int = 10,
) -> dict[str, np.ndarray | float]:
    """Uniformly resample, zero-phase low-pass filter, and 4th-order differentiate a dynamic log.

    Applies the exact same zero-phase filter to q and torques so that the inverse dynamics
    equation Y(q, qd, qdd) pi = tau remains strictly phase-aligned across all harmonics.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    tj_arr = np.asarray(tau_jts, dtype=np.float64)

    dt = float(np.median(np.diff(t_arr)))
    fs = 1.0 / dt
    t_uni = np.arange(t_arr[0], t_arr[-1] + 0.5 * dt, dt, dtype=np.float64)

    def interp_2d(y: np.ndarray) -> np.ndarray:
        out = np.empty((len(t_uni), y.shape[1]), dtype=np.float64)
        for j in range(y.shape[1]):
            out[:, j] = np.interp(t_uni, t_arr, y[:, j])
        return out

    q_uni = interp_2d(q_arr)
    tj_uni = interp_2d(tj_arr)
    tm_uni = interp_2d(np.asarray(tau_motor, dtype=np.float64)) if tau_motor is not None else None

    q_filt = zero_phase_lowpass_butter(q_uni, fs, cutoff_hz, order=filter_order)
    tj_filt = zero_phase_lowpass_butter(tj_uni, fs, cutoff_hz, order=filter_order)
    tm_filt = (
        zero_phase_lowpass_butter(tm_uni, fs, cutoff_hz, order=filter_order) if tm_uni is not None else None
    )

    qd, qdd = central_diff_4th_order(q_filt, dt)

    sl = slice(trim_edge_samples, len(t_uni) - trim_edge_samples) if len(t_uni) > 2 * trim_edge_samples + 4 else slice(None)
    result: dict[str, np.ndarray | float] = {
        "dt": dt,
        "fs": fs,
        "t": t_uni[sl],
        "q": q_filt[sl],
        "qd": qd[sl],
        "qdd": qdd[sl],
        "tau_jts": tj_filt[sl],
    }
    if tm_filt is not None:
        result["tau_motor"] = tm_filt[sl]
    return result
