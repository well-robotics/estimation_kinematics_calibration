#pragma once

#include <Eigen/Core>
#include <legged_model/LeggedModel.h>
#include <memory>
#include <vector>

#include "legged_estimation_adapters/StateEstimatorBase.hpp"

namespace legged_estimation_adapters {

// Configuration for the baseline GmObserver + LinearKalmanFilter estimator (matching
// legged_control2 v3.6 / legged-control-estimator defaults).
struct LkfConfig {
  double gmo_cutoff_frequency_hz = 10.0;
  double imu_acceleration_noise_density = 1e-2;
  double imu_acceleration_bias_noise_density = 5e-3;
  double contact_process_noise_position = 0.002;
  double contact_sensor_noise_position = 0.002;
  double contact_height_sensor_noise = 0.002;
  double contact_radius = 0.0;
  double contact_force_threshold = 150.0;
  double contact_force_scale = 15.0;
  double contact_zmp_length_x = 0.08;
  double contact_zmp_length_y = 0.025;
  double position_noise_density = 1e-2;
};

// Clean open-source baseline adapter implementing legged_control2 v3.6's
// Generalized Momentum Observer (damped LDLT + NaN guard) + Linear Kalman Filter
// directly on a shared legged::LeggedModel.
class LkfAdapter final : public StateEstimatorBase {
 public:
  LkfAdapter(legged::LeggedModel::SharedPtr model, const LkfConfig& config = LkfConfig{});

  void reset() override;
  bool update(double period_s, const SensorInput& in) override;
  void updatePositionMeasurement(double period_s, const Eigen::Vector3d& position_world) override;
  bool isReady() const override { return ready_; }
  const DebugState& debugState() const override { return debug_; }

  const LkfConfig& config() const { return config_; }
  const Eigen::VectorXd& xHat() const { return x_hat_; }
  const Eigen::MatrixXd& covariance() const { return P_; }

 private:
  static constexpr double kHighSuspectNumber = 1e-3;
  static constexpr double kGateProbability = 1e-2;
  static constexpr double kZmpMinNormalForce = 1e-6;
  static constexpr double kResetPeriod = 0.002;

  void updateMomentumObserver(double period_s);
  void reconstructContactWrenches();
  Eigen::MatrixXd imuProcessNoiseCovariance(double dt) const;
  Eigen::Matrix3d baseRotation() const;
  Eigen::MatrixXd kalmanGain(const Eigen::MatrixXd& c, const Eigen::MatrixXd& r) const;
  void updateImuProcess(double dt);
  void updateContactProbabilities();
  void updateContactsMeasurement(double dt);
  void publishDebug(double step_s);

  legged::LeggedModel::SharedPtr model_;
  LkfConfig config_;

  // Dimensions
  std::size_t num_contacts_ = 0;
  std::size_t dim_contacts_ = 0;
  std::size_t num_state_ = 0;
  std::size_t dim_contact_observe_ = 0;

  // GMO state
  Eigen::VectorXd gmo_low_pass_last_;
  Eigen::VectorXd gmo_tau_ext_;
  Eigen::VectorXd gmo_f_ext_;
  std::vector<Eigen::VectorXd> contact_wrenches_;

  // LKF state
  Eigen::Vector3d acceleration_local_ = Eigen::Vector3d::Zero();
  Eigen::VectorXd feet_heights_;
  Eigen::VectorXd contact_probabilities_;
  std::vector<Eigen::Vector2d> zmps_;
  Eigen::MatrixXd A_, B_, P_, C_contact_, C_position_;
  Eigen::VectorXd x_hat_;

  bool ready_ = false;
  DebugState debug_;
};

}  // namespace legged_estimation_adapters
