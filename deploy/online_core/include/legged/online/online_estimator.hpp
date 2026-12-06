#pragma once

#include <Eigen/Dense>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "legged/config.hpp"
#include "legged/models/bloesch.hpp"
#include "legged/models/hartley.hpp"
#include "legged/online/bloesch_ekf.hpp"
#include "legged/online/config.hpp"
#include "legged/online/contact_kinematics.hpp"
#include "legged/online/hartley_inekf.hpp"
#include "legged/online/still_initializer.hpp"
#include "legged/online/torque_frontend.hpp"

namespace legged::online {

inline constexpr double kMaxGapSeconds = 0.1;

enum class StepStatus {
  kBuffering,        // Still collecting startup still window
  kStartRefused,     // Still window failed steadiness or stance check; buffer cleared and restarted
  kReady,            // Estimate updated normally
  kBadInput,         // Non-finite input, wrong dimensions, non-monotonic time, or gap > kMaxGapSeconds
  kEstimatorFailed,  // Internal solver / filter failure
};

struct Reading {
  double t = 0.0;
  Eigen::Ref<const Eigen::VectorXd> q;
  Eigen::Ref<const Eigen::VectorXd> qd;
  Eigen::Ref<const Eigen::VectorXd> tau;
  Vec3 acc = Vec3::Zero();
  Vec3 gyro = Vec3::Zero();
  std::optional<std::int64_t> cycle;
};

struct Estimate {
  std::int64_t k = -1;
  double t = 0.0;
  Vec3 p = Vec3::Zero();              // IMU frame B position in world W, m
  Vec3 v = Vec3::Zero();              // IMU frame B velocity in world W, m/s
  Mat3 R_WB = Mat3::Identity();       // IMU frame B attitude in world W
  Vec3 b_w = Vec3::Zero();            // Gyroscope bias in B, rad/s
  Vec3 b_a = Vec3::Zero();            // Accelerometer bias in B, m/s^2
  std::array<Vec3, kMaxContacts> feet{};          // World-frame contact positions (NaN if inactive in Hartley)
  std::array<bool, kMaxContacts> foot_valid{};    // True if feet[i] is valid
  std::array<bool, kMaxContacts> contact{};       // Frontend contact flags C_k
  std::array<double, kMaxContacts> normal_n{};    // Frontend normal forces, N
  std::array<double, kMaxContacts> probability{}; // Frontend contact probabilities
  std::array<Vec3, kMaxContacts> force_b{};       // Frontend 3D forces on robot in B, N
  int num_contacts = 0;
  int solver_iterations = 0;
  double step_seconds = 0.0;
};

// Pure C++17 online state estimator mirroring src/legged_estimation/online.py.
// Supports hartley_inmhe, bloesch_mhe, hartley_inekf, and bloesch_ekf.
// Zero heap allocations in steady-state step() (after startup still window completes).
class OnlineEstimator {
 public:
  OnlineEstimator(const RobotConfig& robot, const EstimationConfig& estimation, const EstimatorOptions& options);

  // Resets the estimator back to the startup still window (zero heap allocations).
  void reset();

  // Feeds one sensor reading on the robot's clock. Handles dropped-cycle repeats automatically.
  // Performs ZERO heap allocations in steady state (status == kReady) and during buffering!
  StepStatus step(const Reading& reading);

  // Feeds one reading directly as the next nominal cycle (no timestamp/gap math; useful when caller
  // already runs strictly on the fixed dt grid).
  StepStatus step_nominal(const Eigen::Ref<const Eigen::VectorXd>& q,
                          const Eigen::Ref<const Eigen::VectorXd>& qd,
                          const Eigen::Ref<const Eigen::VectorXd>& tau,
                          const Vec3& acc, const Vec3& gyro, double t);

  bool is_ready() const { return started_; }
  const Estimate& latest() const { return latest_; }
  const std::string& last_error() const { return last_error_; }

  const RobotConfig& robot_config() const { return robot_; }
  const EstimationConfig& estimation_config() const { return estimation_; }
  const EstimatorOptions& options() const { return options_; }
  const ContactKinematics& kinematics() const { return kinematics_; }
  const TorqueContactFrontend& frontend() const { return frontend_; }

  double accel_scale() const { return accel_scale_; }
  double still_load_n() const { return still_load_n_; }
  const Vec3& initial_up_b() const { return up_b_; }
  const Vec3& initial_gyro_mean() const { return gyro_mean_; }
  const ContactKinematics::ContactPointsMat& initial_contact_points() const { return y0_; }
  const Mat3& initial_rotation() const { return R0_; }
  int still_steps_required() const { return still_steps_; }
  int still_steps_collected() const { return still_count_; }

 private:
  StepStatus process_single_sample(const Eigen::Ref<const Eigen::VectorXd>& q,
                                   const Eigen::Ref<const Eigen::VectorXd>& qd,
                                   const Eigen::Ref<const Eigen::VectorXd>& tau,
                                   const Vec3& acc, const Vec3& gyro);
  bool initialize_from_buffer();
  bool run_estimator_step(const Eigen::Ref<const Eigen::VectorXd>& q,
                          const Eigen::Ref<const Eigen::VectorXd>& qd,
                          const Eigen::Ref<const Eigen::VectorXd>& tau,
                          const Vec3& acc, const Vec3& gyro);

  RobotConfig robot_;
  EstimationConfig estimation_;
  EstimatorOptions options_;
  double dt_ = 0.0;
  int m_ = 0;
  int n_ = 0;
  int hold_offset_ = 0;
  int still_steps_ = 0;

  ContactKinematics kinematics_;
  TorqueContactFrontend frontend_;

  // Underlying estimator backend (exactly one constructed according to options_.kind)
  std::unique_ptr<hartley::Kernel> hartley_mhe_;
  std::unique_ptr<bloesch::Kernel> bloesch_mhe_;
  std::unique_ptr<HartleyInEkf> hartley_inekf_;
  std::unique_ptr<BloeschEkf> bloesch_ekf_;

  // Preallocated still-window buffer (size = still_steps_, each entry pre-sized to n_joints)
  std::vector<SensorSample> still_buffer_;
  int still_count_ = 0;

  // Clock / repeat tracking
  bool has_t0_ = false;
  bool use_cycle_ = false;
  double t0_ = 0.0;
  std::int64_t c0_ = 0;
  std::int64_t k_ = -1;
  SensorSample last_reading_;

  // Initialized state
  bool initialized_ = false;
  bool started_ = false;
  double accel_scale_ = 1.0;
  double still_load_n_ = 0.0;
  Vec3 up_b_ = Vec3::Zero();
  Vec3 gyro_mean_ = Vec3::Zero();
  Mat3 R0_ = Mat3::Identity();
  ContactKinematics::ContactPointsMat y0_;
  FrontendSpec resolved_frontend_;

  // Previous sample cache for causal interval construction
  Vec3 prev_acc_ = Vec3::Zero();
  Vec3 prev_gyro_ = Vec3::Zero();
  Eigen::VectorXd prev_q_;
  std::array<bool, kMaxContacts> prev_contact_{};
  std::array<double, kMaxContacts> prev_prob_{};
  unsigned hartley_in_state_ = 0u;

  // Preallocated per-step buffers
  std::array<double, kMaxContacts> slip_scale_buf_{};
  Estimate latest_;
  std::string last_error_;
};

}  // namespace legged::online
