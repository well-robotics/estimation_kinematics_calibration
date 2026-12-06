#include "legged_estimation_adapters/FrameBridge.hpp"

#include <cmath>
#include <stdexcept>

#include "legged/online/still_initializer.hpp"

namespace legged_estimation_adapters {

FrameBridge::FrameBridge(const Eigen::Matrix3d& R_PB, const Eigen::Vector3d& p_PB) : R_PB_(R_PB), p_PB_(p_PB) {}

FrameBridge::FrameBridge(const legged::LeggedModel& model, const legged::online::ContactKinematics& kinematics) {
  if (!kinematics.imu_on_root()) {
    throw std::runtime_error("FrameBridge requires IMU frame to be rigidly fixed to the URDF root body");
  }
  const pinocchio::SE3 root_T_B = kinematics.root_to_imu();
  const auto& pin_model = model.getPinModel();
  const pinocchio::SE3 root_T_P = pin_model.frames[model.getBaseFrameIndex()].placement;
  const pinocchio::SE3 P_T_B = root_T_P.actInv(root_T_B);
  R_PB_ = P_T_B.rotation();
  p_PB_ = P_T_B.translation();
}

void FrameBridge::resetGroundOffset() { p_ground_.setZero(); }

void FrameBridge::lockGroundOffset(const Eigen::Matrix3d& R0_WB,
                                   const legged::online::ContactKinematics::ContactPointsMat& y0_B) {
  if (y0_B.rows() == 0) {
    p_ground_.setZero();
    return;
  }
  double sum_z = 0.0;
  for (Eigen::Index i = 0; i < y0_B.rows(); ++i) {
    const Eigen::Vector3d foot_w = R0_WB * y0_B.row(i).transpose();
    sum_z += foot_w.z();
  }
  p_ground_ = Eigen::Vector3d(0.0, 0.0, -sum_z / static_cast<double>(y0_B.rows()));
}

FrameBridge::RootState FrameBridge::imuToRoot(const Eigen::Vector3d& p_WB, const Eigen::Vector3d& v_WB,
                                              const Eigen::Matrix3d& R_WB,
                                              const Eigen::Vector3d& w_B_unbiased) const {
  RootState out;
  out.R_WP = R_WB * R_PB_.transpose();
  out.p_WP = p_WB + p_ground_ - out.R_WP * p_PB_;
  out.w_P = R_PB_ * w_B_unbiased;
  // v_WB = v_WP + R_WP (w_P x p_PB)  =>  v_P = R_WP^T v_WB - w_P x p_PB = R_PB R_WB^T v_WB - w_P x p_PB
  out.v_P = R_PB_ * (R_WB.transpose() * v_WB) - out.w_P.cross(p_PB_);
  out.v_WP = out.R_WP * out.v_P;
  return out;
}

FrameBridge::RootState FrameBridge::writeEstimateToModel(legged::LeggedModel& model,
                                                         const legged::online::Estimate& est,
                                                         const SensorInput& in) const {
  const Eigen::Vector3d w_B_unbiased = in.imu_angular_velocity - est.b_w;
  const RootState root = imuToRoot(est.p, est.v, est.R_WB, w_B_unbiased);

  Eigen::Quaterniond q_WP(root.R_WP);
  q_WP.normalize();

  auto& q = model.getGeneralizedPosition();
  auto& v = model.getGeneralizedVelocity();
  const auto nj = static_cast<Eigen::Index>(model.getNumJoints());

  q.head<3>() = root.p_WP;
  q.segment<4>(3) = q_WP.coeffs();  // Eigen coeffs() is (x, y, z, w) == Pinocchio free-flyer order
  q.tail(nj) = in.joint_positions;

  v.head<3>() = root.v_P;
  v.segment<3>(3) = root.w_P;
  v.tail(nj) = in.joint_velocities;

  model.getTorque() = in.joint_efforts;
  model.update();
  return root;
}

FrameBridge::RootState FrameBridge::writeStandbyToModel(legged::LeggedModel& model, const SensorInput& in) const {
  // Determine safe orientation R_WB from IMU quaternion if valid, otherwise instantaneous gravity tilt.
  Eigen::Matrix3d R_WB = Eigen::Matrix3d::Identity();
  if (in.imu_quaternion.coeffs().allFinite() && in.imu_quaternion.norm() > 0.5) {
    R_WB = in.imu_quaternion.normalized().toRotationMatrix();
  } else if (in.imu_linear_acceleration.allFinite() && in.imu_linear_acceleration.norm() > 1.0) {
    R_WB = legged::online::rotation_from_up_and_yaw(in.imu_linear_acceleration, 0.0);
  }

  const Eigen::Matrix3d R_WP = R_WB * R_PB_.transpose();
  Eigen::Quaterniond q_WP(R_WP);
  q_WP.normalize();

  auto& q = model.getGeneralizedPosition();
  auto& v = model.getGeneralizedVelocity();
  const auto nj = static_cast<Eigen::Index>(model.getNumJoints());

  q.head<3>().setZero();
  q.segment<4>(3) = q_WP.coeffs();
  q.tail(nj) = in.joint_positions;
  v.head<3>().setZero();
  v.segment<3>(3) = R_PB_ * in.imu_angular_velocity;
  v.tail(nj) = in.joint_velocities;
  model.getTorque() = in.joint_efforts;
  model.update();

  // Compute kinematic standing height from contacts so z = 0 is the ground plane.
  const auto& ee_frames = model.getEndEffectorFrameIndices();
  if (!ee_frames.empty()) {
    const auto& data = model.getPinData();
    const double base_z = data.oMf[model.getBaseFrameIndex()].translation().z();
    double sum_dz = 0.0;
    for (const auto fid : ee_frames) {
      sum_dz += data.oMf[fid].translation().z() - base_z;
    }
    q(2) = -sum_dz / static_cast<double>(ee_frames.size());
    model.update();
  }

  RootState root;
  root.p_WP = q.head<3>();
  root.R_WP = R_WP;
  root.v_WP.setZero();
  root.v_P.setZero();
  root.w_P = v.segment<3>(3);
  return root;
}

}  // namespace legged_estimation_adapters
