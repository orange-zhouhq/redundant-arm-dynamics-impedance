#include "redundant_impedance/dual_arm_cooperative_admittance.hpp"

#include <algorithm>
#include <cmath>

namespace redundant_impedance {

DualArmCooperativeAdmittance::DualArmCooperativeAdmittance(const CooperativeAdmittanceConfig & cfg)
: cfg_(cfg) {}

void DualArmCooperativeAdmittance::reset() {
  st_ = CooperativeAdmittanceState{};
}

Vec6 DualArmCooperativeAdmittance::estimateArmWrench6D(
  const Mat67 & J, const Vec7 & tau_excess, double damping)
{
  Mat6 JJT = J * J.transpose();
  JJT.diagonal().array() += std::max(damping, 1e-9);
  const Vec6 rhs = J * tau_excess;
  return JJT.ldlt().solve(rhs);
}

Vec3 DualArmCooperativeAdmittance::estimateArmForce3D(
  const Mat67 & J, const Vec7 & tau_excess, double damping)
{
  return estimateArmWrench6D(J, tau_excess, damping).head<3>();
}

CooperativeAdmittanceState DualArmCooperativeAdmittance::step(const Vec3 & f_ext_world, double dt_s) {
  const double dt = std::clamp(dt_s, 0.0, 0.05);
  if (dt <= 0.0) {
    return st_;
  }

  // 1) First-order low-pass filter on external force
  const double alpha = 1.0 - std::exp(-2.0 * M_PI * std::max(cfg_.force_lpf_hz, 0.5) * dt);
  st_.f_filtered += alpha * (f_ext_world - st_.f_filtered);

  // 2) Smooth per-axis deadband
  Vec3 f_eff = Vec3::Zero();
  for (int i = 0; i < 3; ++i) {
    const double fi = st_.f_filtered[i];
    if (fi > cfg_.force_deadband_n) {
      f_eff[i] = fi - cfg_.force_deadband_n;
    } else if (fi < -cfg_.force_deadband_n) {
      f_eff[i] = fi + cfg_.force_deadband_n;
    }
  }

  // 3) Semi-implicit Euler integration of M_v * a + D_v * v + K_v * x = f_eff
  for (int i = 0; i < 3; ++i) {
    const double m = std::max(cfg_.M_virt[i], 0.5);
    const double acc = (f_eff[i] - cfg_.D_virt[i] * st_.dv[i] - cfg_.K_virt[i] * st_.dp[i]) / m;
    st_.dv[i] = std::clamp(st_.dv[i] + acc * dt, -cfg_.max_vel_mps[i], cfg_.max_vel_mps[i]);
    const double dp_next = st_.dp[i] + st_.dv[i] * dt;
    if (dp_next > cfg_.max_offset_m[i]) {
      st_.dp[i] = cfg_.max_offset_m[i];
      if (st_.dv[i] > 0.0) {
        st_.dv[i] = 0.0;
      }
    } else if (dp_next < -cfg_.max_offset_m[i]) {
      st_.dp[i] = -cfg_.max_offset_m[i];
      if (st_.dv[i] < 0.0) {
        st_.dv[i] = 0.0;
      }
    } else {
      st_.dp[i] = dp_next;
    }
  }

  return st_;
}

}  // namespace redundant_impedance
