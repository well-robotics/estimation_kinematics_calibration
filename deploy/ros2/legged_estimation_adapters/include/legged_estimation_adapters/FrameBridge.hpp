#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <legged_model/LeggedModel.h>
#include <pinocchio/spatial/se3.hpp>

#include "legged/online/contact_kinematics.hpp"
#include "legged/online/online_estimator.hpp"
#include "legged_estimation_adapters/StateEstimatorBase.hpp"

namespace legged_estimation_adapters {

// Exact rigid-body bridge between the estimator's IMU frame B and legged::LeggedModel's root frame P.
//
// Given fixed transform T_PB = (R_PB, p_PB) from root P to IMU frame B (including imu.mounting_rpy_rad):
//   R_WP = R_WB * R_PB^T
//   p_WP = p_WB + p_ground - R_WP * p_PB
//   w_P  = R_PB * (w_meas - b_w)
//   v_P  = R_PB * R_WB^T * v_WB - w_P x p_PB
//
// Never mutates LeggedModel's internal pinocchio::Model.
class FrameBridge {
 public:
  struct RootState {
    Eigen::Vector3d p_WP = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_WP = Eigen::Matrix3d::Identity();
    Eigen::Vector3d v_WP = Eigen::Vector3d::Zero();   // World-frame linear velocity of P
    Eigen::Vector3d v_P = Eigen::Vector3d::Zero();    // Local-frame linear velocity of P
    Eigen::Vector3d w_P = Eigen::Vector3d::Zero();    // Local-frame angular velocity of P
  };

  // Constructs a FrameBridge from explicit T_PB = (R_PB, p_PB).
  FrameBridge(const Eigen::Matrix3d& R_PB, const Eigen::Vector3d& p_PB);

  // Constructs a FrameBridge directly from a LeggedModel and ContactKinematics.
  FrameBridge(const legged::LeggedModel& model, const legged::online::ContactKinematics& kinematics);

  // Resets the ground-height offset (called on estimator reset).
  void resetGroundOffset();

  // Computes p_ground = (0, 0, -mean_i((R0 * y0_i).z)) once at the end of the still window,
  // so the robot stands on z = 0 in RViz / StandbyController without altering filter numerics.
  void lockGroundOffset(const Eigen::Matrix3d& R0_WB,
                        const legged::online::ContactKinematics::ContactPointsMat& y0_B);

  // Pure mathematical transform from IMU frame B state to root frame P state (unit-testable).
  RootState imuToRoot(const Eigen::Vector3d& p_WB, const Eigen::Vector3d& v_WB, const Eigen::Matrix3d& R_WB,
                      const Eigen::Vector3d& w_B_unbiased) const;

  // Writes a ready estimate into LeggedModel's (q, v, tau) and calls model.update().
  RootState writeEstimateToModel(legged::LeggedModel& model, const legged::online::Estimate& est,
                                 const SensorInput& in) const;

  // Writes a safe standing fallback pose into LeggedModel during the startup still window
  // (before OnlineEstimator is ready), so StandbyController can hold stance safely from tick 0.
  RootState writeStandbyToModel(legged::LeggedModel& model, const SensorInput& in) const;

  const Eigen::Matrix3d& R_PB() const { return R_PB_; }
  const Eigen::Vector3d& p_PB() const { return p_PB_; }
  const Eigen::Vector3d& groundOffset() const { return p_ground_; }

 private:
  Eigen::Matrix3d R_PB_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_PB_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d p_ground_ = Eigen::Vector3d::Zero();
};

}  // namespace legged_estimation_adapters
