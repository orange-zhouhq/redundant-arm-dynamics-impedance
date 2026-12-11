#pragma once

#include <Eigen/Dense>

namespace redundant_impedance {

using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec7 = Eigen::Matrix<double, 7, 1>;
using Mat3 = Eigen::Matrix3d;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat7 = Eigen::Matrix<double, 7, 7>;
using Mat67 = Eigen::Matrix<double, 6, 7>;

/// Configuration for 7-DOF redundant manipulator Cartesian impedance control.
/// All quantities are expressed in the base/world frame unless stated otherwise.
struct ImpedanceConfig {
  /// 6D Cartesian stiffness diagonal [kx, ky, kz (N/m), krx, kry, krz (N*m/rad)].
  Vec6 K_x = (Vec6() << 600.0, 600.0, 600.0, 45.0, 45.0, 45.0).finished();
  /// 6D Cartesian damping diagonal [dx, dy, dz (N*s/m), drx, dry, drz (N*m*s/rad)].
  Vec6 D_x = (Vec6() << 48.0, 48.0, 48.0, 5.0, 5.0, 5.0).finished();

  /// 7-DOF null-space posture stiffness (N*m/rad) and damping (N*m*s/rad).
  Vec7 K_null = Vec7::Constant(4.0);
  Vec7 D_null = Vec7::Constant(1.2);
  /// Preferred null-space joint posture q_ref (rad).
  Vec7 q_ref = Vec7::Zero();

  /// Damping regularization lambda for (J M^{-1} J^T + lambda I)^{-1}.
  double lambda_dyn = 1e-4;

  /// Online collision softening based on net joint external torque ||tau_ext_net||_inf.
  bool enable_collision_softening = true;
  double soft_trigger_nm = 6.0;
  double soft_recover_nm = 3.5;
  double alpha_min = 0.20;
  double tau_down_s = 0.020;  // fast softening time constant
  double tau_up_s = 0.300;    // slow smooth recovery time constant

  /// Per-joint output impedance torque clamp (N*m).
  Vec7 tau_max = (Vec7() << 60.0, 60.0, 45.0, 45.0, 25.0, 25.0, 15.0).finished();

  /// Known payload mass (kg) and CoM offset expressed in end-effector frame (m).
  /// Payload gravity + wrist lever-arm torque feedforward persists under collision softening.
  double payload_mass_kg = 0.0;
  Vec3 payload_com_in_ee = Vec3::Zero();
  double gravity_mps2 = 9.80665;

  /// Stiff end-effector + ultra-compliant elbow null-space (for heavy dual-arm carrying).
  static ImpedanceConfig stiffEeFreeElbow();
  /// Whole-arm soft compliance (for safe human-robot interaction, clapping, surface wiping).
  static ImpedanceConfig wholeArmSoft();
};

struct ImpedanceOutput {
  Vec7 tau_total = Vec7::Zero();    // tau_ee + tau_null + tau_payload (clamped)
  Vec7 tau_ee = Vec7::Zero();       // Cartesian task-space impedance torque
  Vec7 tau_null = Vec7::Zero();     // Dynamically consistent null-space torque
  Vec7 tau_payload = Vec7::Zero();  // Payload gravity + wrist moment feedforward
  Vec6 pose_error = Vec6::Zero();   // [p_des - p_cur; Log(R_des R_cur^T)]
  double alpha_coll = 1.0;          // Active collision softening factor in [alpha_min, 1]
  bool collision_active = false;
};

/// Real-time (zero-heap-allocation) 7-DOF Redundant Manipulator Cartesian Impedance Controller.
///
/// Control law (to be summed with bare-arm gravity compensation tau_g(q)):
///   F_ee        = alpha_coll * K_x * e_x + D_x * (alpha_coll * x_dot_des - J * qd)
///   tau_ee      = J^T * F_ee
///   tau_null    = N_dyn^T * (K_null * (q_ref - q) - D_null * qd)
///   tau_payload = J^T * [F_hold; (R_cur * r_com) x F_hold]
///   tau_total   = clamp(tau_ee + tau_null + tau_payload, -tau_max, +tau_max)
class CartesianImpedance {
 public:
  explicit CartesianImpedance(const ImpedanceConfig & cfg = ImpedanceConfig{});

  void reset();
  void setConfig(const ImpedanceConfig & cfg) { cfg_ = cfg; }
  const ImpedanceConfig & config() const { return cfg_; }
  void setPayload(double mass_kg, const Vec3 & com_in_ee);

  /// Compute 6D payload holding wrench [F_hold; (R_cur * com_in_ee) x F_hold] in base frame.
  Vec6 payloadFeedforwardWrench(const Mat3 & R_cur) const;

  /// Compute SO(3) orientation error vector e_r = Log(R_des * R_cur^T) in base frame.
  static Vec3 orientationError(const Mat3 & R_cur, const Mat3 & R_des);

  /// Dynamically consistent null-space torque projector N_dyn^T = I - J^T (J M^{-1} J^T + lam I)^{-1} J M^{-1}.
  static Mat7 dynamicNullspaceProjector(const Mat67 & J, const Mat7 & M_inv, double lambda = 1e-4);

  /// Execute one control tick (1 kHz safe, zero dynamic allocation).
  /// `tau_ext_total` is the measured external joint torque (e.g. from calibrated JTS minus bare-arm tau_g);
  /// known payload torque J^T * w_payload is automatically subtracted before collision evaluation.
  ImpedanceOutput step(
    const Vec3 & p_cur,
    const Mat3 & R_cur,
    const Vec3 & p_des,
    const Mat3 & R_des,
    const Vec6 & x_dot_des,
    const Mat67 & J,
    const Mat7 & M_inv,
    const Vec7 & q,
    const Vec7 & qd,
    const Vec7 & tau_ext_total,
    double dt_s);

 private:
  ImpedanceConfig cfg_;
  double alpha_coll_ = 1.0;
  bool coll_latched_ = false;
};

}  // namespace redundant_impedance
