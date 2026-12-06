#pragma once

#include <legged_model/LeggedModel.h>
#include <memory>
#include <string>
#include <vector>

#include "legged/online/config.hpp"
#include "legged/online/online_estimator.hpp"
#include "legged_estimation_adapters/FrameBridge.hpp"
#include "legged_estimation_adapters/StateEstimatorBase.hpp"

namespace legged_estimation_adapters {

// Adapter wrapping legged::online::OnlineEstimator (hartley_inmhe, bloesch_mhe, hartley_inekf, bloesch_ekf)
// + FrameBridge onto a shared legged::LeggedModel.
//
// Maps joint vectors by name from LeggedModel::getJointNames() (Pinocchio order) to robot.yaml's
// sensor order with zero allocations in the update loop, never mutates LeggedModel's pinocchio::Model,
// and writes a safe kinematic standby pose during the startup still window.
class LeggedEstimatorAdapter final : public StateEstimatorBase {
 public:
  LeggedEstimatorAdapter(legged::LeggedModel::SharedPtr model, const legged::online::RobotConfig& robot_cfg,
                         const legged::online::EstimationConfig& est_cfg,
                         const legged::online::EstimatorOptions& options);

  void reset() override;
  bool update(double period_s, const SensorInput& in) override;
  void updatePositionMeasurement(double period_s, const Eigen::Vector3d& position_world) override;
  bool isReady() const override { return estimator_.is_ready(); }
  const DebugState& debugState() const override { return debug_; }

  const legged::online::OnlineEstimator& onlineEstimator() const { return estimator_; }
  const FrameBridge& frameBridge() const { return bridge_; }

 private:
  legged::LeggedModel::SharedPtr model_;
  legged::online::OnlineEstimator estimator_;
  FrameBridge bridge_;
  bool ground_locked_ = false;
  bool use_nominal_clock_ = true;

  // Joint mapping: q_sensor_[i] = in.joint_positions[pin_idx_for_sensor_[i]]
  std::vector<Eigen::Index> pin_idx_for_sensor_;
  Eigen::VectorXd q_sensor_;
  Eigen::VectorXd qd_sensor_;
  Eigen::VectorXd tau_sensor_;
  double elapsed_s_ = 0.0;

  DebugState debug_;
};

}  // namespace legged_estimation_adapters
