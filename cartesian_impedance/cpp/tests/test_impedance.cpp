#include "redundant_impedance/cartesian_impedance.hpp"
#include "redundant_impedance/dual_arm_cooperative_admittance.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace redundant_impedance;

namespace {

void expect(bool cond, const std::string & msg) {
  if (!cond) {
    throw std::runtime_error("TEST FAILED: " + msg);
  }
}

void testDynamicNullspaceOrthogonality() {
  // Non-singular 6x7 Jacobian and SPD 7x7 mass matrix
  Mat67 J;
  J << 0.4, -0.3,  0.2,  0.5, -0.1,  0.15,  0.05,
       0.2,  0.6, -0.4,  0.1,  0.3, -0.20,  0.10,
      -0.3,  0.2,  0.5, -0.4,  0.2,  0.10, -0.05,
       0.0,  0.8, -0.1,  0.6,  0.2,  0.90,  0.10,
       0.9,  0.1,  0.7, -0.2,  0.8, -0.10,  0.30,
       0.1, -0.5,  0.3,  0.4, -0.4,  0.20,  0.95;

  Mat7 A = Mat7::Identity();
  A(0, 1) = A(1, 0) = 0.25;
  A(2, 3) = A(3, 2) = -0.18;
  A(4, 5) = A(5, 4) = 0.12;
  Mat7 M = A * A.transpose() + 0.5 * Mat7::Identity();
  Mat7 M_inv = M.inverse();

  // With tiny regularization, J * M^{-1} * tau_null must be ~0 (zero task-space acceleration)
  const Mat7 N_dyn_T = CartesianImpedance::dynamicNullspaceProjector(J, M_inv, 1e-9);
  Vec7 tau0;
  tau0 << 3.0, -2.5, 4.0, -1.8, 2.2, -0.9, 1.5;
  const Vec7 tau_null = N_dyn_T * tau0;
  const Vec6 xdd_leak = J * M_inv * tau_null;
  expect(xdd_leak.norm() < 1e-6, "Dynamic null-space projection leaked task-space acceleration");
  expect(tau_null.norm() > 0.1, "Null-space component should be non-trivial for 7-DOF arm");
}

void testVelocityFeedforwardAndPayloadMoment() {
  auto cfg = ImpedanceConfig::stiffEeFreeElbow();
  CartesianImpedance imp(cfg);
  imp.setPayload(3.0, Vec3(0.18, 0.0, 0.0));  // 3 kg payload with 18 cm wrist lever arm

  const Mat3 R_cur = Mat3::Identity();
  const Vec6 w = imp.payloadFeedforwardWrench(R_cur);
  const double expected_fz = 3.0 * cfg.gravity_mps2;
  expect(std::abs(w[2] - expected_fz) < 1e-9, "Payload vertical force mismatch");
  // r x F = [0.18, 0, 0] x [0, 0, Fz] = [0, -0.18 * Fz, 0]
  expect(std::abs(w[4] + 0.18 * expected_fz) < 1e-9, "Payload wrist lever-arm pitch moment mismatch");

  // Tracking at zero pose error with matching desired & actual velocity should produce zero tau_ee
  Mat67 J = Mat67::Zero();
  J.leftCols<6>() = Mat6::Identity();
  Vec7 q = Vec7::Zero();
  Vec7 qd;
  qd << 0.2, -0.1, 0.15, 0.0, 0.0, 0.0, 0.0;
  Vec6 x_dot_des = J * qd;
  const Vec7 tau_ext_payload_only = J.transpose() * w;  // Pure payload load must NOT trigger softening

  auto out = imp.step(
    Vec3::Zero(), R_cur, Vec3::Zero(), R_cur, x_dot_des,
    J, Mat7::Identity(), q, qd, tau_ext_payload_only, 0.001);
  expect(out.tau_ee.norm() < 1e-9, "Velocity feedforward should eliminate steady tracking drag");
  expect(!out.collision_active && std::abs(out.alpha_coll - 1.0) < 1e-9,
         "Known payload load must not false-trigger collision softening");
}

void testCollisionSofteningAndRecovery() {
  auto cfg = ImpedanceConfig::wholeArmSoft();
  CartesianImpedance imp(cfg);

  Mat67 J = Mat67::Zero();
  J.leftCols<6>() = Mat6::Identity();
  Vec7 tau_hit = Vec7::Zero();
  tau_hit[1] = 12.0;  // Exceeds soft_trigger_nm (5.0 N*m)

  ImpedanceOutput out;
  for (int i = 0; i < 120; ++i) {
    out = imp.step(
      Vec3::Zero(), Mat3::Identity(), Vec3(0.05, 0.0, 0.0), Mat3::Identity(), Vec6::Zero(),
      J, Mat7::Identity(), Vec7::Zero(), Vec7::Zero(), tau_hit, 0.001);
  }
  expect(out.collision_active, "Collision softening should latch on strong external impact");
  expect(out.alpha_coll < 0.25, "alpha_coll should decay quickly near alpha_min");

  // Release external torque and verify smooth recovery
  for (int i = 0; i < 1500; ++i) {
    out = imp.step(
      Vec3::Zero(), Mat3::Identity(), Vec3(0.05, 0.0, 0.0), Mat3::Identity(), Vec6::Zero(),
      J, Mat7::Identity(), Vec7::Zero(), Vec7::Zero(), Vec7::Zero(), 0.001);
  }
  expect(!out.collision_active, "Collision flag should release after torque drops below recover threshold");
  expect(out.alpha_coll > 0.98, "alpha_coll should smoothly recover toward 1.0");
}

void testDualArmCooperativeAdmittanceAndDecoupling() {
  // 1) Verify 6D Jacobian decouples wrist moment from translational force
  Mat67 J;
  J << 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1,
       0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
       0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.2,
       0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
       0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
       0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0;
  Vec6 w_true;
  w_true << 20.0, -15.0, 30.0, 0.0, -5.4, 0.0;  // Includes large wrist pitch moment
  const Vec7 tau = J.transpose() * w_true;
  const Vec6 w_est = DualArmCooperativeAdmittance::estimateArmWrench6D(J, tau, 1e-6);
  expect((w_est - w_true).norm() < 1e-3, "6D Jacobian wrench decoupling failed");

  // 2) Verify steady 50 N push yields expected shared offset (50 - 6 deadband) / 550 = 0.08 m
  DualArmCooperativeAdmittance coop;
  CooperativeAdmittanceState st;
  for (int i = 0; i < 3000; ++i) {
    st = coop.step(Vec3(50.0, 0.0, 0.0), 0.001);
  }
  expect(std::abs(st.dp[0] - (50.0 - 6.0) / 550.0) < 1e-3, "Steady cooperative yield mismatch");
  expect(std::abs(st.dp[1]) < 1e-9 && std::abs(st.dp[2]) < 1e-9, "Unpushed axes should remain zero");

  // Release push -> returns smoothly to origin
  for (int i = 0; i < 3000; ++i) {
    st = coop.step(Vec3::Zero(), 0.001);
  }
  expect(st.dp.norm() < 1e-3, "Cooperative offset should spring back to zero after push release");
}

}  // namespace

int main() {
  testDynamicNullspaceOrthogonality();
  testVelocityFeedforwardAndPayloadMoment();
  testCollisionSofteningAndRecovery();
  testDualArmCooperativeAdmittanceAndDecoupling();
  std::cout << "ALL C++17 IMPEDANCE & COOPERATIVE ADMITTANCE TESTS PASSED (4/4)\n";
  return 0;
}
