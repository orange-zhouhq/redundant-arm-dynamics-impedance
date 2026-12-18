"""Generic 7-DOF Serial Manipulator Dynamics Engine (RNEA, CRBA, Regressor, Pseudo-Inertia).

Pure NumPy Featherstone spatial-algebra implementation using the [angular(3); linear(3)]
6D motion-vector convention. Provides:
  - Forward kinematics & 6D body Jacobian (for verification & impedance demos)
  - Recursive Newton-Euler Algorithm (RNEA)
  - Composite Rigid Body Algorithm (CRBA) mass matrix M(q)
  - Exact closed-form linear inertial regressor Y(q, qd, qdd) in R^{7 x 70}
  - Physical-consistency 4x4 pseudo-inertia Cholesky parameterization J = L L^T > 0
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation matrix R such that v_parent = R @ v_child (Rodrigues formula)."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = skew(a)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def plucker_transform(R_child_parent: np.ndarray, p_parent_to_child: np.ndarray) -> np.ndarray:
    """Spatial motion transform X_{child, parent} mapping motion vectors from parent to child."""
    X = np.zeros((6, 6), dtype=np.float64)
    X[:3, :3] = R_child_parent
    X[3:, 3:] = R_child_parent
    X[3:, :3] = -R_child_parent @ skew(p_parent_to_child)
    return X


def crm(v: np.ndarray) -> np.ndarray:
    """Spatial motion cross-product operator v x."""
    w_hat = skew(v[:3])
    v_hat = skew(v[3:])
    out = np.zeros((6, 6), dtype=np.float64)
    out[:3, :3] = w_hat
    out[3:, :3] = v_hat
    out[3:, 3:] = w_hat
    return out


def crf(v: np.ndarray) -> np.ndarray:
    """Spatial force cross-product operator v x* = -(v x)^T."""
    return -crm(v).T


def params_to_spatial_inertia(pi: np.ndarray) -> np.ndarray:
    """Map 10-D inertial vector [m, hx, hy, hz, Ixx, Ixy, Ixz, Iyy, Iyz, Izz] to 6x6 spatial inertia."""
    m = float(pi[0])
    h = pi[1:4]
    Ixx, Ixy, Ixz, Iyy, Iyz, Izz = [float(x) for x in pi[4:10]]
    I_org = np.array(
        [
            [Ixx, Ixy, Ixz],
            [Ixy, Iyy, Iyz],
            [Ixz, Iyz, Izz],
        ],
        dtype=np.float64,
    )
    h_hat = skew(h)
    I_sp = np.zeros((6, 6), dtype=np.float64)
    I_sp[:3, :3] = I_org
    I_sp[:3, 3:] = h_hat
    I_sp[3:, :3] = -h_hat
    I_sp[3:, 3:] = m * np.eye(3)
    return I_sp


def params_to_pseudo_inertia(pi: np.ndarray) -> np.ndarray:
    """Map 10-D inertial vector to 4x4 pseudo-inertia matrix J = [[Sigma, h], [h^T, m]]."""
    m = float(pi[0])
    h = pi[1:4]
    Ixx, Ixy, Ixz, Iyy, Iyz, Izz = [float(x) for x in pi[4:10]]
    I_org = np.array(
        [
            [Ixx, Ixy, Ixz],
            [Ixy, Iyy, Iyz],
            [Ixz, Iyz, Izz],
        ],
        dtype=np.float64,
    )
    sigma = 0.5 * np.trace(I_org) * np.eye(3) - I_org
    J = np.zeros((4, 4), dtype=np.float64)
    J[:3, :3] = sigma
    J[:3, 3] = h
    J[3, :3] = h
    J[3, 3] = m
    return J


def pseudo_inertia_to_params(J: np.ndarray) -> np.ndarray:
    """Inverse mapping from 4x4 symmetric pseudo-inertia J to 10-D inertial vector pi."""
    sigma = J[:3, :3]
    h = J[:3, 3]
    m = float(J[3, 3])
    I_org = np.trace(sigma) * np.eye(3) - sigma
    return np.array(
        [
            m,
            h[0],
            h[1],
            h[2],
            I_org[0, 0],
            I_org[0, 1],
            I_org[0, 2],
            I_org[1, 1],
            I_org[1, 2],
            I_org[2, 2],
        ],
        dtype=np.float64,
    )


def cholesky_theta_to_params(theta10: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Map unconstrained 10-D vector theta -> lower-triangular L (diag > 0) -> J = L L^T -> pi.

    Guarantees strict physical consistency: m > 0, positive-definite inertia tensor satisfying
    the triangle inequality, and globally positive-definite mass matrix M(q) > 0.
    """
    L = np.zeros((4, 4), dtype=np.float64)
    # 4 log-diagonal entries + 6 strictly lower-triangular entries
    L[0, 0] = np.exp(np.clip(theta10[0], -10.0, 4.0)) + eps
    L[1, 1] = np.exp(np.clip(theta10[1], -10.0, 4.0)) + eps
    L[2, 2] = np.exp(np.clip(theta10[2], -10.0, 4.0)) + eps
    L[3, 3] = np.exp(np.clip(theta10[3], -10.0, 4.0)) + eps
    L[1, 0] = theta10[4]
    L[2, 0] = theta10[5]
    L[2, 1] = theta10[6]
    L[3, 0] = theta10[7]
    L[3, 1] = theta10[8]
    L[3, 2] = theta10[9]
    J = L @ L.T
    return pseudo_inertia_to_params(J)


def params_to_cholesky_theta(pi: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Invert a physically consistent 10-D inertial vector pi to unconstrained Cholesky theta10."""
    J = params_to_pseudo_inertia(pi)
    # Project onto SPD cone with small margin if needed
    eigvals, eigvecs = np.linalg.eigh(0.5 * (J + J.T))
    eigvals = np.maximum(eigvals, 2.0 * eps)
    J_spd = (eigvecs * eigvals) @ eigvecs.T
    L = np.linalg.cholesky(J_spd)
    return np.array(
        [
            np.log(max(L[0, 0] - eps, 1e-9)),
            np.log(max(L[1, 1] - eps, 1e-9)),
            np.log(max(L[2, 2] - eps, 1e-9)),
            np.log(max(L[3, 3] - eps, 1e-9)),
            L[1, 0],
            L[2, 0],
            L[2, 1],
            L[3, 0],
            L[3, 1],
            L[3, 2],
        ],
        dtype=np.float64,
    )


def _body_wrench_regressor(v: np.ndarray, a: np.ndarray) -> np.ndarray:
    """6x10 matrix K(v, a) such that I_sp @ a + v x* (I_sp @ v) = K(v, a) @ pi."""
    w = v[:3]
    vp = v[3:]
    aw = a[:3]
    ap = a[3:]

    def sym_dot(vec: np.ndarray) -> np.ndarray:
        # Maps 6 symmetric inertia entries [Ixx, Ixy, Ixz, Iyy, Iyz, Izz] -> I @ vec
        x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
        return np.array(
            [
                [x, y, z, 0.0, 0.0, 0.0],
                [0.0, x, 0.0, y, z, 0.0],
                [0.0, 0.0, x, 0.0, y, z],
            ],
            dtype=np.float64,
        )

    K = np.zeros((6, 10), dtype=np.float64)
    # m column (idx 0): linear force = m * (ap + w x vp)
    K[3:, 0] = ap + np.cross(w, vp)
    # h = m*c columns (idx 1..3):
    # angular: -(ap + w x vp) x h = [-(ap + w x vp)]_x h
    # linear:  aw x h + w x (w x h) = ([aw]_x + [w]_x [w]_x) h
    K[:3, 1:4] = -skew(ap + np.cross(w, vp))
    K[3:, 1:4] = skew(aw) + skew(w) @ skew(w)
    # Inertia columns (idx 4..9): angular = I @ aw + w x (I @ w)
    K[:3, 4:10] = sym_dot(aw) + skew(w) @ sym_dot(w)
    return K


@dataclass
class Generic7DofArm:
    """Generic anthropomorphic 7-DOF (S-R-S) redundant manipulator model."""

    link_offsets: np.ndarray  # (7, 3) parent-to-child joint translations in parent frame
    joint_axes: np.ndarray  # (7, 3) unit joint rotation axes in child frame
    ee_offset: np.ndarray  # (3,) tool/end-effector offset in link-7 frame
    gravity: np.ndarray  # (3,) gravity vector in base frame (default [0, 0, -9.80665])

    @classmethod
    def default_srs(cls) -> "Generic7DofArm":
        """Standard generic 7-DOF spherical-shoulder, revolute-elbow, spherical-wrist arm."""
        offsets = np.array(
            [
                [0.0, 0.0, 0.16],  # base -> J1
                [0.0, 0.0, 0.16],  # J1 -> J2
                [0.0, 0.0, 0.20],  # J2 -> J3
                [0.0, 0.0, 0.18],  # J3 -> J4 (elbow)
                [0.0, 0.0, 0.18],  # J4 -> J5
                [0.0, 0.0, 0.16],  # J5 -> J6
                [0.0, 0.0, 0.10],  # J6 -> J7 (wrist flange)
            ],
            dtype=np.float64,
        )
        axes = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return cls(
            link_offsets=offsets,
            joint_axes=axes,
            ee_offset=np.array([0.0, 0.0, 0.12], dtype=np.float64),
            gravity=np.array([0.0, 0.0, -9.80665], dtype=np.float64),
        )

    @staticmethod
    def default_cad_params() -> np.ndarray:
        """Plausible physically consistent 70-D inertial parameter vector (7 x 10)."""
        specs = [
            # (mass_kg, com_xyz_m, diag_I_com_kgm2)
            (3.2, [0.0, 0.01, 0.06], [0.018, 0.017, 0.010]),
            (2.8, [0.0, -0.02, 0.09], [0.024, 0.022, 0.009]),
            (2.4, [0.01, 0.0, 0.09], [0.019, 0.018, 0.008]),
            (2.1, [0.0, 0.015, 0.08], [0.016, 0.015, 0.007]),
            (1.6, [0.0, -0.01, 0.08], [0.011, 0.010, 0.005]),
            (1.2, [0.005, 0.01, 0.05], [0.006, 0.006, 0.004]),
            (0.7, [0.0, 0.0, 0.04], [0.003, 0.003, 0.002]),
        ]
        pi_all = np.zeros(70, dtype=np.float64)
        for i, (m, c, I_diag) in enumerate(specs):
            c_arr = np.asarray(c, dtype=np.float64)
            I_com = np.diag(I_diag)
            # Parallel-axis theorem to link origin
            I_org = I_com + m * (float(c_arr @ c_arr) * np.eye(3) - np.outer(c_arr, c_arr))
            h = m * c_arr
            pi_all[10 * i : 10 * (i + 1)] = [
                m,
                h[0],
                h[1],
                h[2],
                I_org[0, 0],
                I_org[0, 1],
                I_org[0, 2],
                I_org[1, 1],
                I_org[1, 2],
                I_org[2, 2],
            ]
        return pi_all

    def _joint_transforms(self, q: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        X_up = []
        S_list = []
        for i in range(7):
            R_parent_child = rot_axis(self.joint_axes[i], float(q[i]))
            X_up.append(plucker_transform(R_parent_child.T, self.link_offsets[i]))
            s = np.zeros(6, dtype=np.float64)
            s[:3] = self.joint_axes[i]
            S_list.append(s)
        return X_up, S_list

    def forward_kinematics_and_jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (p_ee[3], R_ee[3,3], J_world[6,7]) with J stacked [linear; angular]."""
        R = np.eye(3, dtype=np.float64)
        p = np.zeros(3, dtype=np.float64)
        origins = []
        axes_w = []
        for i in range(7):
            p = p + R @ self.link_offsets[i]
            R = R @ rot_axis(self.joint_axes[i], float(q[i]))
            origins.append(p.copy())
            axes_w.append(R @ self.joint_axes[i])
        p_ee = p + R @ self.ee_offset
        J = np.zeros((6, 7), dtype=np.float64)
        for i in range(7):
            J[:3, i] = np.cross(axes_w[i], p_ee - origins[i])
            J[3:, i] = axes_w[i]
        return p_ee, R, J

    def rnea(self, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray, pi_all: np.ndarray) -> np.ndarray:
        """Inverse dynamics torque tau = RNEA(q, qd, qdd; pi)."""
        X_up, S = self._joint_transforms(q)
        v = [np.zeros(6, dtype=np.float64) for _ in range(7)]
        a = [np.zeros(6, dtype=np.float64) for _ in range(7)]
        f = [np.zeros(6, dtype=np.float64) for _ in range(7)]
        a0 = np.concatenate([np.zeros(3), -self.gravity])

        for i in range(7):
            vj = S[i] * float(qd[i])
            if i == 0:
                v[i] = vj
                a[i] = X_up[i] @ a0 + S[i] * float(qdd[i])
            else:
                v[i] = X_up[i] @ v[i - 1] + vj
                a[i] = X_up[i] @ a[i - 1] + S[i] * float(qdd[i]) + crm(v[i]) @ vj
            I_sp = params_to_spatial_inertia(pi_all[10 * i : 10 * (i + 1)])
            f[i] = I_sp @ a[i] + crf(v[i]) @ (I_sp @ v[i])

        tau = np.zeros(7, dtype=np.float64)
        for i in range(6, -1, -1):
            tau[i] = float(S[i] @ f[i])
            if i > 0:
                f[i - 1] = f[i - 1] + X_up[i].T @ f[i]
        return tau

    def regressor(self, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray) -> np.ndarray:
        """Exact 7x70 linear inertial regressor Y(q, qd, qdd) such that tau = Y @ pi."""
        X_up, S = self._joint_transforms(q)
        v = [np.zeros(6, dtype=np.float64) for _ in range(7)]
        a = [np.zeros(6, dtype=np.float64) for _ in range(7)]
        a0 = np.concatenate([np.zeros(3), -self.gravity])

        for i in range(7):
            vj = S[i] * float(qd[i])
            if i == 0:
                v[i] = vj
                a[i] = X_up[i] @ a0 + S[i] * float(qdd[i])
            else:
                v[i] = X_up[i] @ v[i - 1] + vj
                a[i] = X_up[i] @ a[i - 1] + S[i] * float(qdd[i]) + crm(v[i]) @ vj

        Y = np.zeros((7, 70), dtype=np.float64)
        for k in range(7):
            # Force contribution of link k's 10 parameters propagated back to joints 0..k
            F_block = _body_wrench_regressor(v[k], a[k])  # (6, 10)
            for i in range(k, -1, -1):
                Y[i, 10 * k : 10 * (k + 1)] = S[i] @ F_block
                if i > 0:
                    F_block = X_up[i].T @ F_block
        return Y

    def gravity_basis_regressors(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (Y_gx, Y_gy, Y_gz) each (7, 70) such that Y_g(q; g) = gx*Y_gx + gy*Y_gy + gz*Y_gz.

        Enables exact, fast 2-DOF base-mounting gravity tilt calibration without recomputing
        kinematics inside the optimizer loop.
        """
        X_up, S = self._joint_transforms(q)
        zeros3 = np.zeros(3, dtype=np.float64)
        basis = []
        for axis_idx in range(3):
            g_unit = np.zeros(3, dtype=np.float64)
            g_unit[axis_idx] = 1.0
            a0 = np.concatenate([zeros3, -g_unit])
            a = [np.zeros(6, dtype=np.float64) for _ in range(7)]
            for i in range(7):
                a[i] = X_up[i] @ (a0 if i == 0 else a[i - 1])
            Y = np.zeros((7, 70), dtype=np.float64)
            v_zero = np.zeros(6, dtype=np.float64)
            for k in range(7):
                F_block = _body_wrench_regressor(v_zero, a[k])
                for i in range(k, -1, -1):
                    Y[i, 10 * k : 10 * (k + 1)] = S[i] @ F_block
                    if i > 0:
                        F_block = X_up[i].T @ F_block
            basis.append(Y)
        return basis[0], basis[1], basis[2]

    def mass_matrix(self, q: np.ndarray, pi_all: np.ndarray, armature: np.ndarray | None = None) -> np.ndarray:
        """Composite Rigid Body Algorithm (CRBA) 7x7 mass matrix M(q)."""
        X_up, S = self._joint_transforms(q)
        Ic = [params_to_spatial_inertia(pi_all[10 * i : 10 * (i + 1)]) for i in range(7)]
        M = np.zeros((7, 7), dtype=np.float64)
        for i in range(6, -1, -1):
            if i > 0:
                Ic[i - 1] = Ic[i - 1] + X_up[i].T @ Ic[i] @ X_up[i]
            fh = Ic[i] @ S[i]
            M[i, i] = float(S[i] @ fh)
            j = i
            while j > 0:
                fh = X_up[j].T @ fh
                j -= 1
                val = float(S[j] @ fh)
                M[i, j] = val
                M[j, i] = val
        if armature is not None:
            M = M + np.diag(armature)
        return M


def gravity_vector_from_tilt(rx: float, ry: float, g0: float = 9.80665) -> np.ndarray:
    """Base-frame gravity vector under small 2-DOF base-mounting tilt (rx, ry) in radians.

    g(rx, ry) = R_y(ry) @ R_x(rx) @ [0, 0, -g0]^T.
    """
    Rx = rot_axis(np.array([1.0, 0.0, 0.0]), rx)
    Ry = rot_axis(np.array([0.0, 1.0, 0.0]), ry)
    return Ry @ Rx @ np.array([0.0, 0.0, -g0], dtype=np.float64)


def parallel_axis_shift_origin_prior(
    pi_cad: np.ndarray,
    m_new: np.ndarray,
    com_new: np.ndarray,
) -> np.ndarray:
    """Shift CAD origin inertia prior to updated (m_new, com_new) via Parallel Axis Theorem.

    When Stage 3A updates a link's CoM from c_cad to c_new, keeping the old origin inertia
    I_{O,cad} as the Stage 3B prior implicitly locks the CoM back toward c_cad (because
    I_O = I_C + m*(||c||^2 I - c c^T)). Instead, we preserve the centroidal inertia I_{C,cad}
    (scaled by m_new / m_cad) and recompute:
        I_{O,prior} = (m_new / m_cad) * I_{C,cad} + m_new * (||c_new||^2 I - c_new c_new^T).
    """
    pi_out = np.zeros_like(pi_cad, dtype=np.float64)
    n_links = len(pi_cad) // 10
    for i in range(n_links):
        p = pi_cad[10 * i : 10 * (i + 1)]
        m_cad = max(float(p[0]), 1e-6)
        c_cad = p[1:4] / m_cad
        I_org_cad = np.array(
            [
                [p[4], p[5], p[6]],
                [p[5], p[7], p[8]],
                [p[6], p[8], p[9]],
            ],
            dtype=np.float64,
        )
        # Extract CAD centroidal inertia I_C = I_O - m*(||c||^2 I - c c^T)
        I_com_cad = I_org_cad - m_cad * (float(c_cad @ c_cad) * np.eye(3) - np.outer(c_cad, c_cad))
        # Ensure centroidal inertia is symmetric PSD
        eigvals, eigvecs = np.linalg.eigh(0.5 * (I_com_cad + I_com_cad.T))
        I_com_cad = (eigvecs * np.maximum(eigvals, 1e-6)) @ eigvecs.T

        mi = float(m_new[i])
        ci = np.asarray(com_new[i], dtype=np.float64)
        I_com_scaled = (mi / m_cad) * I_com_cad
        I_org_new = I_com_scaled + mi * (float(ci @ ci) * np.eye(3) - np.outer(ci, ci))
        hi = mi * ci
        pi_out[10 * i : 10 * (i + 1)] = [
            mi,
            hi[0],
            hi[1],
            hi[2],
            I_org_new[0, 0],
            I_org_new[0, 1],
            I_org_new[0, 2],
            I_org_new[1, 1],
            I_org_new[1, 2],
            I_org_new[2, 2],
        ]
    return pi_out


def stribeck_friction(
    qd: np.ndarray,
    fc: np.ndarray,
    fs: np.ndarray,
    vs: np.ndarray,
    fv: np.ndarray,
    v_eps: float = 0.01,
    delta: float = 1.5,
) -> np.ndarray:
    """Smooth Stribeck + Coulomb + viscous joint friction torque."""
    sign_smooth = np.tanh(qd / v_eps)
    stribeck_term = fc + (fs - fc) * np.exp(-np.power(np.abs(qd) / np.maximum(vs, 1e-4), delta))
    return sign_smooth * stribeck_term + fv * qd


def asymmetric_stribeck_friction(
    qd: np.ndarray,
    fc_pos: np.ndarray,
    fs_pos: np.ndarray,
    vs_pos: np.ndarray,
    fv_pos: np.ndarray,
    fc_neg: np.ndarray,
    fs_neg: np.ndarray,
    vs_neg: np.ndarray,
    fv_neg: np.ndarray,
    v_eps: float = 0.01,
    delta: float = 1.5,
) -> np.ndarray:
    """Direction-asymmetric Stribeck + Coulomb + viscous joint friction torque.

    Harmonic drives and cable routing frequently exhibit 10-30% friction asymmetry
    between positive and negative joint rotations. Uses smooth blending around qd = 0.
    """
    tau_pos = stribeck_friction(qd, fc_pos, fs_pos, vs_pos, fv_pos, v_eps=v_eps, delta=delta)
    tau_neg = stribeck_friction(qd, fc_neg, fs_neg, vs_neg, fv_neg, v_eps=v_eps, delta=delta)
    w_pos = 0.5 * (1.0 + np.tanh(qd / v_eps))
    return w_pos * tau_pos + (1.0 - w_pos) * tau_neg
