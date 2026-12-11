#pragma once

#include <Eigen/Dense>

namespace redundant_impedance {

using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec7 = Eigen::Matrix<double, 7, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat67 = Eigen::Matrix<double, 6, 7>;

struct CooperativeAdmittanceConfig {
  /// Virtual shared object mass (kg), damping (N*s/m), and centering stiffness (N/m).
  Vec3 M_virt = Vec3::Constant(8.0);
  Vec3 D_virt = Vec3::Constant(140.0);
  Vec3 K_virt = Vec3::Constant(550.0);
  /// Per-axis force deadband (N) to suppress small residual noise.
  double force_deadband_n = 6.0;
  /// Safety clamp on shared translational yield (m) and velocity (m/s).
  Vec3 max_offset_m = Vec3::Constant(0.12);
  Vec3 max_vel_mps = Vec3::Constant(0.35);
  /// Force low-pass filter cutoff frequency (Hz).
  double force_lpf_hz = 12.0;
};

struct CooperativeAdmittanceState {
  Vec3 dp = Vec3::Zero();  // Shared 3D translational offset applied identically to both arms
  Vec3 dv = Vec3::Zero();  // Shared 3D translational velocity feedforward for both arms
  Vec3 f_filtered = Vec3::Zero();
};

/// Shared 3D virtual-object admittance outer loop for dual-arm cooperative manipulation.
///
/// Both arms receive the identical (dp, dv) offset so that external human pushes displace
/// the held object compliantly in +-X/+-Y/+-Z while locking the relative inter-hand grasp span.
class DualArmCooperativeAdmittance {
 public:
  explicit DualArmCooperativeAdmittance(
    const CooperativeAdmittanceConfig & cfg = CooperativeAdmittanceConfig{});

  void reset();
  const CooperativeAdmittanceState & state() const { return st_; }

  /// Decoupled 6D Jacobian least-squares external wrench estimate from 7-DOF joint torque:
  /// solves (J J^T + damping * I_6) w = J * tau so wrist lever-arm moments do not bleed into F_xyz.
  static Vec6 estimateArmWrench6D(const Mat67 & J, const Vec7 & tau_excess, double damping = 1e-4);

  /// Convenience wrapper returning only the decoupled 3D translational external force.
  static Vec3 estimateArmForce3D(const Mat67 & J, const Vec7 & tau_excess, double damping = 1e-4);

  /// Integrate one 1 kHz admittance tick given total external force on the shared object.
  CooperativeAdmittanceState step(const Vec3 & f_ext_world, double dt_s);

 private:
  CooperativeAdmittanceConfig cfg_;
  CooperativeAdmittanceState st_;
};

}  // namespace redundant_impedance
