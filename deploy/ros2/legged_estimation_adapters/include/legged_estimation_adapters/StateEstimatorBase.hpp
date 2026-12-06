#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <string>
#include <vector>

namespace legged_estimation_adapters {

// Unified sensor packet fed to every estimator adapter.
// Joint vectors are in legged::LeggedModel::getJointNames() (Pinocchio tree) order.
struct SensorInput {
  Eigen::VectorXd joint_positions;   // rad, size n_joints
  Eigen::VectorXd joint_velocities;  // rad/s, size n_joints
  Eigen::VectorXd joint_efforts;     // N m, size n_joints
  Eigen::Quaterniond imu_quaternion = Eigen::Quaterniond::Identity();        // B -> W (optional for MHE/InEKF)
  Eigen::Vector3d imu_angular_velocity = Eigen::Vector3d::Zero();            // B frame, rad/s
  Eigen::Vector3d imu_linear_acceleration = Eigen::Vector3d::Zero();         // B frame, specific force m/s^2
  double timestamp_s = 0.0;
  bool has_cycle = false;
  std::int64_t cycle = 0;
};

// Diagnostic & publishing snapshot populated on every update().
struct DebugState {
  bool ready = false;
  bool start_refused = false;
  std::string status_message;
  Eigen::Vector3d base_position = Eigen::Vector3d::Zero();        // Root P in world W, m
  Eigen::Vector3d base_velocity_world = Eigen::Vector3d::Zero();  // Root P velocity in W, m/s
  Eigen::Vector3d base_velocity_local = Eigen::Vector3d::Zero();  // Root P velocity in local P, m/s
  Eigen::Quaterniond base_orientation = Eigen::Quaterniond::Identity();  // R_WP
  Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();            // B frame, rad/s
  Eigen::Vector3d accel_bias = Eigen::Vector3d::Zero();           // B frame, m/s^2
  std::vector<std::string> contact_names;
  std::vector<Eigen::Matrix<double, 6, 1>> contact_wrenches;      // World-frame [f_x,f_y,f_z,t_x,t_y,t_z]
  std::vector<double> contact_probabilities;
  std::vector<bool> contact_flags;
  int solver_iterations = 0;
  double step_seconds = 0.0;
};

// Pure C++ interface implemented by LkfAdapter and LeggedEstimatorAdapter.
// Every implementation writes the estimated root pose/twist and joint states into the
// shared legged::LeggedModel and calls model->update() without mutating its Pinocchio model.
class StateEstimatorBase {
 public:
  virtual ~StateEstimatorBase() = default;

  // Resets the estimator state (e.g., on controller activation or reset service).
  virtual void reset() = 0;

  // Steps the estimator by one tick and updates the shared LeggedModel (q, v, tau, FK).
  // Returns false on non-positive period or fatal step failure.
  virtual bool update(double period_s, const SensorInput& in) = 0;

  // Optional external world-frame position correction (e.g., LiDAR/VINS odometry).
  virtual void updatePositionMeasurement(double /*period_s*/, const Eigen::Vector3d& /*position_world*/) {}

  // True once initialization (e.g., startup still window) has completed and active estimation is running.
  virtual bool isReady() const = 0;

  // Latest diagnostic state for ROS 2 realtime publishers.
  virtual const DebugState& debugState() const = 0;
};

}  // namespace legged_estimation_adapters
