#include "legged_estimation_adapters/LeggedEstimatorAdapter.hpp"

#include <stdexcept>
#include <unordered_map>

namespace legged_estimation_adapters {

LeggedEstimatorAdapter::LeggedEstimatorAdapter(legged::LeggedModel::SharedPtr model,
                                               const legged::online::RobotConfig& robot_cfg,
                                               const legged::online::EstimationConfig& est_cfg,
                                               const legged::online::EstimatorOptions& options)
    : model_(std::move(model)),
      estimator_(robot_cfg, est_cfg, options),
      bridge_(*model_, estimator_.kinematics()) {
  if (!model_) {
    throw std::runtime_error("LeggedEstimatorAdapter requires a non-null LeggedModel");
  }
  const std::vector<std::string> model_joints = model_->getJointNames();
  if (static_cast<int>(model_joints.size()) != robot_cfg.num_joints()) {
    throw std::runtime_error("LeggedModel joint count (" + std::to_string(model_joints.size()) +
                             ") does not match robot.yaml (" + std::to_string(robot_cfg.num_joints()) + ")");
  }
  std::unordered_map<std::string, Eigen::Index> pin_index;
  for (std::size_t i = 0; i < model_joints.size(); ++i) {
    pin_index[model_joints[i]] = static_cast<Eigen::Index>(i);
  }
  pin_idx_for_sensor_.resize(static_cast<std::size_t>(robot_cfg.num_joints()));
  for (int i = 0; i < robot_cfg.num_joints(); ++i) {
    const std::string& name = robot_cfg.joint_names[static_cast<std::size_t>(i)];
    const auto it = pin_index.find(name);
    if (it == pin_index.end()) {
      throw std::runtime_error("Joint '" + name + "' from robot.yaml not found in LeggedModel");
    }
    pin_idx_for_sensor_[static_cast<std::size_t>(i)] = it->second;
  }

  const int n = robot_cfg.num_joints();
  q_sensor_.setZero(n);
  qd_sensor_.setZero(n);
  tau_sensor_.setZero(n);

  const int m = robot_cfg.num_contacts();
  debug_.contact_names.reserve(static_cast<std::size_t>(m));
  for (const auto& c : robot_cfg.contacts) {
    debug_.contact_names.push_back(c.name);
  }
  debug_.contact_wrenches.assign(static_cast<std::size_t>(m), Eigen::Matrix<double, 6, 1>::Zero());
  debug_.contact_probabilities.assign(static_cast<std::size_t>(m), 0.0);
  debug_.contact_flags.assign(static_cast<std::size_t>(m), false);
}

void LeggedEstimatorAdapter::reset() {
  estimator_.reset();
  bridge_.resetGroundOffset();
  ground_locked_ = false;
  elapsed_s_ = 0.0;
  debug_.ready = false;
  debug_.start_refused = false;
  debug_.status_message = "buffering";
}

bool LeggedEstimatorAdapter::update(double period_s, const SensorInput& in) {
  if (!(std::isfinite(period_s) && period_s > 0.0)) return false;

  const std::size_t n = pin_idx_for_sensor_.size();
  if (static_cast<std::size_t>(in.joint_positions.size()) != n ||
      static_cast<std::size_t>(in.joint_velocities.size()) != n ||
      static_cast<std::size_t>(in.joint_efforts.size()) != n) {
    return false;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const Eigen::Index pi = pin_idx_for_sensor_[i];
    q_sensor_[static_cast<Eigen::Index>(i)] = in.joint_positions[pi];
    qd_sensor_[static_cast<Eigen::Index>(i)] = in.joint_velocities[pi];
    tau_sensor_[static_cast<Eigen::Index>(i)] = in.joint_efforts[pi];
  }

  legged::online::StepStatus st;
  if (in.has_cycle) {
    legged::online::Reading r{in.timestamp_s, q_sensor_, qd_sensor_, tau_sensor_,
                              in.imu_linear_acceleration, in.imu_angular_velocity, in.cycle};
    st = estimator_.step(r);
  } else {
    st = estimator_.step_nominal(q_sensor_, qd_sensor_, tau_sensor_,
                                 in.imu_linear_acceleration, in.imu_angular_velocity, elapsed_s_);
    elapsed_s_ += estimator_.robot_config().dt_s;
  }

  if (st == legged::online::StepStatus::kBadInput || st == legged::online::StepStatus::kEstimatorFailed) {
    debug_.ready = false;
    debug_.start_refused = false;
    debug_.status_message = estimator_.last_error();
    return false;
  }

  if (st == legged::online::StepStatus::kBuffering || st == legged::online::StepStatus::kStartRefused) {
    const FrameBridge::RootState root = bridge_.writeStandbyToModel(*model_, in);
    debug_.ready = false;
    debug_.start_refused = (st == legged::online::StepStatus::kStartRefused);
    debug_.status_message = debug_.start_refused ? estimator_.last_error() : "buffering";
    debug_.base_position = root.p_WP;
    debug_.base_velocity_world = root.v_WP;
    debug_.base_velocity_local = root.v_P;
    debug_.base_orientation = Eigen::Quaterniond(root.R_WP).normalized();
    debug_.gyro_bias.setZero();
    debug_.accel_bias.setZero();
    debug_.solver_iterations = 0;
    debug_.step_seconds = 0.0;
    return true;
  }

  // Ready: lock z-ground offset once on the very first active estimate.
  if (!ground_locked_) {
    bridge_.lockGroundOffset(estimator_.initial_rotation(), estimator_.initial_contact_points());
    ground_locked_ = true;
  }

  const legged::online::Estimate& est = estimator_.latest();
  const FrameBridge::RootState root = bridge_.writeEstimateToModel(*model_, est, in);

  debug_.ready = true;
  debug_.start_refused = false;
  debug_.status_message = "ok";
  debug_.base_position = root.p_WP;
  debug_.base_velocity_world = root.v_WP;
  debug_.base_velocity_local = root.v_P;
  debug_.base_orientation = Eigen::Quaterniond(root.R_WP).normalized();
  debug_.gyro_bias = est.b_w;
  debug_.accel_bias = est.b_a;
  debug_.solver_iterations = est.solver_iterations;
  debug_.step_seconds = est.step_seconds;

  for (int i = 0; i < est.num_contacts; ++i) {
    const auto idx = static_cast<std::size_t>(i);
    debug_.contact_wrenches[idx].setZero();
    // Express contact force in world frame to match legged_control2 / GmObserverRos2 convention.
    debug_.contact_wrenches[idx].head<3>() = est.R_WB * est.force_b[idx];
    debug_.contact_probabilities[idx] = est.probability[idx];
    debug_.contact_flags[idx] = est.contact[idx];
  }
  return true;
}

void LeggedEstimatorAdapter::updatePositionMeasurement(double /*period_s*/,
                                                       const Eigen::Vector3d& /*position_world*/) {
  // Proprioceptive Hartley/Bloesch estimators operate purely on IMU + kinematics + torque frontend;
  // external odometry fusion is a no-op here (reserved for Phase 5).
}

}  // namespace legged_estimation_adapters
