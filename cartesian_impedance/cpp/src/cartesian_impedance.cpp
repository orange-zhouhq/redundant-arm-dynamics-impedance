#include "redundant_impedance/cartesian_impedance.hpp"

#include <algorithm>
#include <cmath>

namespace redundant_impedance {

ImpedanceConfig ImpedanceConfig::stiffEeFreeElbow() {
  ImpedanceConfig c;
  c.K_x << 2000.0, 2000.0, 2000.0, 120.0, 120.0, 120.0;
  c.D_x << 120.0, 120.0, 120.0, 12.0, 12.0, 12.0;
  c.K_null = Vec7::Constant(0.8);
  c.D_null = Vec7::Constant(1.4);
  c.soft_trigger_nm = 12.0;
  c.soft_recover_nm = 7.0;
  c.alpha_min = 0.25;
  return c;
}

ImpedanceConfig ImpedanceConfig::wholeArmSoft() {
  ImpedanceConfig c;
  c.K_x << 380.0, 380.0, 380.0, 30.0, 30.0, 30.0;
  c.D_x << 40.0, 40.0, 40.0, 4.5, 4.5, 4.5;
  c.K_null = Vec7::Constant(2.0);
  c.D_null = Vec7::Constant(1.2);
  c.soft_trigger_nm = 5.0;
  c.soft_recover_nm = 2.8;
  c.alpha_min = 0.15;
  return c;
}

CartesianImpedance::CartesianImpedance(const ImpedanceConfig & cfg) : cfg_(cfg) {}

void CartesianImpedance::reset() {
  alpha_coll_ = 1.0;
  coll_latched_ = false;
}

void CartesianImpedance::setPayload(double mass_kg, const Vec3 & com_in_ee) {
  cfg_.payload_mass_kg = std::max(0.0, mass_kg);
  cfg_.payload_com_in_ee = com_in_ee;
}

Vec6 CartesianImpedance::payloadFeedforwardWrench(const Mat3 & R_cur) const {
  Vec6 w = Vec6::Zero();
  if (cfg_.payload_mass_kg <= 0.0) {
    return w;
  }
  const Vec3 f_hold(0.0, 0.0, cfg_.payload_mass_kg * cfg_.gravity_mps2);
  const Vec3 r_world = R_cur * cfg_.payload_com_in_ee;
  w.head<3>() = f_hold;
  w.tail<3>() = r_world.cross(f_hold);
  return w;
}

Vec3 CartesianImpedance::orientationError(const Mat3 & R_cur, const Mat3 & R_des) {
  const Mat3 R_err = R_des * R_cur.transpose();
  const Eigen::AngleAxisd aa(R_err);
  double angle = aa.angle();
  if (!std::isfinite(angle) || std::abs(angle) < 1e-12) {
    return Vec3::Zero();
  }
  return aa.axis() * angle;
}

Mat7 CartesianImpedance::dynamicNullspaceProjector(
  const Mat67 & J, const Mat7 & M_inv, double lambda)
{
  // Lambda_inv = J * M^{-1} * J^T + lambda * I_6
  const Eigen::Matrix<double, 7, 6> M_inv_JT = M_inv * J.transpose();
  Mat6 A = J * M_inv_JT;
  A.diagonal().array() += std::max(lambda, 1e-9);
  const Eigen::LDLT<Mat6> ldlt(A);
  // J_bar^T = Lambda * J * M^{-1}  =>  (6x7) solved cleanly via LDLT
  const Mat67 J_Minv = J * M_inv;
  const Mat67 J_bar_T = ldlt.solve(J_Minv);
  // N_dyn^T = I_7 - J^T * J_bar^T
  return Mat7::Identity() - J.transpose() * J_bar_T;
}

ImpedanceOutput CartesianImpedance::step(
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
  double dt_s)
{
  ImpedanceOutput out;

  // 1) Payload feedforward torque (always 100%, never softened)
  const Vec6 w_payload = payloadFeedforwardWrench(R_cur);
  out.tau_payload = J.transpose() * w_payload;

  // 2) Collision softening on net external torque (subtract expected payload torque)
  const Vec7 tau_ext_net = tau_ext_total - out.tau_payload;
  const double peak_ext = tau_ext_net.cwiseAbs().maxCoeff();
  if (cfg_.enable_collision_softening) {
    if (!coll_latched_ && peak_ext >= cfg_.soft_trigger_nm) {
      coll_latched_ = true;
    } else if (coll_latched_ && peak_ext <= cfg_.soft_recover_nm) {
      coll_latched_ = false;
    }
    const double target = coll_latched_ ? cfg_.alpha_min : 1.0;
    const double tc = coll_latched_ ? std::max(cfg_.tau_down_s, 1e-4) : std::max(cfg_.tau_up_s, 1e-4);
    const double a = 1.0 - std::exp(-std::max(dt_s, 0.0) / tc);
    alpha_coll_ += a * (target - alpha_coll_);
    alpha_coll_ = std::clamp(alpha_coll_, cfg_.alpha_min, 1.0);
  } else {
    alpha_coll_ = 1.0;
    coll_latched_ = false;
  }
  out.alpha_coll = alpha_coll_;
  out.collision_active = coll_latched_;

  // 3) 6D Cartesian impedance with velocity feedforward damping
  out.pose_error.head<3>() = p_des - p_cur;
  out.pose_error.tail<3>() = orientationError(R_cur, R_des);
  const Vec6 x_dot_cur = J * qd;
  const Vec6 f_ee =
    alpha_coll_ * cfg_.K_x.cwiseProduct(out.pose_error) +
    cfg_.D_x.cwiseProduct(alpha_coll_ * x_dot_des - x_dot_cur);
  out.tau_ee = J.transpose() * f_ee;

  // 4) Dynamically consistent null-space posture & damping torque
  const Mat7 N_dyn_T = dynamicNullspaceProjector(J, M_inv, cfg_.lambda_dyn);
  const Vec7 tau_null_raw =
    cfg_.K_null.cwiseProduct(cfg_.q_ref - q) - cfg_.D_null.cwiseProduct(qd);
  out.tau_null = N_dyn_T * tau_null_raw;

  // 5) Sum and clamp
  const Vec7 tau_raw = out.tau_ee + out.tau_null + out.tau_payload;
  out.tau_total = tau_raw.cwiseMax(-cfg_.tau_max).cwiseMin(cfg_.tau_max);
  return out;
}

}  // namespace redundant_impedance
