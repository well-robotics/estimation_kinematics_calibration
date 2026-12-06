#include "legged_estimation_adapters/LkfAdapter.hpp"

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace legged_estimation_adapters {

namespace {

constexpr double kPi = 3.14159265358979323846;

double sigmoid(double x, double a, double b) {
  const double arg = -(x - a) / b;
  if (arg > 709.0) return 0.0;
  if (arg < -709.0) return 1.0;
  return 1.0 / (1.0 + std::exp(arg));
}

double now_seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

LkfAdapter::LkfAdapter(legged::LeggedModel::SharedPtr model, const LkfConfig& config)
    : model_(std::move(model)), config_(config) {
  if (!model_) {
    throw std::runtime_error("LkfAdapter requires a non-null LeggedModel");
  }
  num_contacts_ = model_->getNumThreeDofContacts() + model_->getNumSixDofContacts();
  if (num_contacts_ == 0) {
    throw std::runtime_error("LkfAdapter requires at least one contact configured on LeggedModel");
  }
  dim_contacts_ = 3 * num_contacts_;
  num_state_ = 6 + dim_contacts_ + 3;
  dim_contact_observe_ = dim_contacts_ + num_contacts_;

  const auto n = static_cast<Eigen::Index>(num_state_);
  const auto nc = static_cast<Eigen::Index>(num_contacts_);

  A_ = Eigen::MatrixXd::Identity(n, n);
  B_ = Eigen::MatrixXd::Zero(n, 3);
  C_contact_ = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(dim_contact_observe_), n);
  for (Eigen::Index i = 0; i < nc; ++i) {
    C_contact_.block<3, 3>(3 * i, 0).setIdentity();
    C_contact_.block<3, 3>(3 * i, 6 + 3 * i) = -Eigen::Matrix3d::Identity();
    C_contact_(3 * nc + i, 6 + 3 * i + 2) = 1.0;
  }
  C_position_ = Eigen::MatrixXd::Zero(3, n);
  C_position_.leftCols<3>().setIdentity();

  contact_wrenches_.assign(num_contacts_, Eigen::VectorXd::Zero(6));
  feet_heights_ = Eigen::VectorXd::Zero(nc);
  contact_probabilities_ = Eigen::VectorXd::Zero(nc);
  zmps_.assign(num_contacts_, Eigen::Vector2d::Zero());

  debug_.contact_names = model_->getContactNames();
  debug_.contact_wrenches.assign(num_contacts_, Eigen::Matrix<double, 6, 1>::Zero());
  debug_.contact_probabilities.assign(num_contacts_, 0.0);
  debug_.contact_flags.assign(num_contacts_, false);
}

Eigen::MatrixXd LkfAdapter::imuProcessNoiseCovariance(double dt) const {
  Eigen::MatrixXd q = Eigen::MatrixXd::Zero(6, 6);
  const double dt2 = dt * dt;
  const double dt3 = dt2 * dt;
  q.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * (dt3 / 3.0);
  q.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * (dt2 * 0.5);
  q.block<3, 3>(3, 0) = Eigen::Matrix3d::Identity() * (dt2 * 0.5);
  q.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * dt;
  q *= config_.imu_acceleration_noise_density * config_.imu_acceleration_noise_density;
  return q;
}

Eigen::Matrix3d LkfAdapter::baseRotation() const {
  const auto& q = model_->getGeneralizedPosition();
  return Eigen::Quaterniond(q.segment<4>(3)).toRotationMatrix();
}

void LkfAdapter::reset() {
  model_->update();
  const auto n = static_cast<Eigen::Index>(num_state_);
  const auto nc = static_cast<Eigen::Index>(num_contacts_);
  const auto& data = model_->getPinData();
  const auto& ee_frames = model_->getEndEffectorFrameIndices();
  const double base_z = data.oMf[model_->getBaseFrameIndex()].translation().z();

  x_hat_ = Eigen::VectorXd::Zero(n);
  double height = 0.0;
  for (std::size_t i = 0; i < num_contacts_; ++i) {
    height += data.oMf[ee_frames[i]].translation().z() - base_z;
  }
  x_hat_(2) = -height / static_cast<double>(num_contacts_);

  const double dt = kResetPeriod;
  P_ = Eigen::MatrixXd::Zero(n, n);
  P_.block<6, 6>(0, 0) = imuProcessNoiseCovariance(dt);
  P_.block(6, 6, 3 * nc, 3 * nc) =
      Eigen::MatrixXd::Identity(3 * nc, 3 * nc) *
      (config_.contact_process_noise_position * config_.contact_process_noise_position * dt);
  P_.block<3, 3>(n - 3, n - 3) =
      Eigen::Matrix3d::Identity() *
      (config_.imu_acceleration_bias_noise_density * config_.imu_acceleration_bias_noise_density * dt);

  gmo_low_pass_last_.resize(0);
  contact_probabilities_.setZero();
  ready_ = true;
  debug_.ready = true;
  debug_.start_refused = false;
  debug_.status_message = "ok";
}

void LkfAdapter::updateMomentumObserver(double period_s) {
  const auto& v = model_->getGeneralizedVelocity();
  const auto& tau = model_->getTorque();
  const Eigen::MatrixXd M = model_->getMassMatrix();
  const Eigen::VectorXd p = M * v;
  const Eigen::MatrixXd C = model_->getCoriolisMatrix();
  const Eigen::VectorXd g = model_->getGeneralizedGravity();
  const Eigen::MatrixXd S = model_->getSelectionMatrix();

  const double gamma = 1.0 / (1.0 + config_.gmo_cutoff_frequency_hz * period_s * 2.0 * kPi);
  const double beta = (1.0 - gamma) / gamma / period_s;

  Eigen::VectorXd low_pass_new = beta * p + S.transpose() * tau + C.transpose() * v - g;
  if (gmo_low_pass_last_.size() != low_pass_new.size()) {
    gmo_low_pass_last_ = low_pass_new;
    gmo_tau_ext_ = beta * p - low_pass_new;
    return;
  }
  low_pass_new = gamma * gmo_low_pass_last_ + (1.0 - gamma) * low_pass_new;
  gmo_low_pass_last_ = low_pass_new;
  gmo_tau_ext_ = beta * p - low_pass_new;
}

void LkfAdapter::reconstructContactWrenches() {
  const std::size_t n3 = model_->getNumThreeDofContacts();
  const std::size_t n6 = model_->getNumSixDofContacts();
  const auto rows = static_cast<Eigen::Index>(3 * n3 + 6 * n6 + 6);
  Eigen::MatrixXd J = Eigen::MatrixXd::Zero(rows, model_->getPinModel().nv);
  J.topRows(rows - 6) = model_->getContactJacobian();
  J.bottomRows(6) = model_->getBaseJacobian();

  // v3.6 damped normal equations solved by LDLT with NaN guard
  Eigen::MatrixXd JJT = J * J.transpose();
  JJT.diagonal().array() += 1e-8 * JJT.diagonal().maxCoeff();
  gmo_f_ext_ = JJT.ldlt().solve(J * gmo_tau_ext_);
  if (!gmo_f_ext_.allFinite()) {
    gmo_f_ext_.setZero();
  }

  contact_wrenches_.clear();
  contact_wrenches_.reserve(num_contacts_);
  Eigen::Index row = 0;
  for (std::size_t i = 0; i < n3; ++i, row += 3) {
    contact_wrenches_.emplace_back(gmo_f_ext_.segment<3>(row));
  }
  for (std::size_t i = 0; i < n6; ++i, row += 6) {
    contact_wrenches_.emplace_back(gmo_f_ext_.segment<6>(row));
  }
}

void LkfAdapter::updateImuProcess(double dt) {
  const auto n = static_cast<Eigen::Index>(num_state_);
  const auto nc = static_cast<Eigen::Index>(num_contacts_);
  const Eigen::Matrix3d rot = baseRotation();
  const Eigen::Index bias = n - 3;

  A_.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * dt;
  A_.block<3, 3>(0, bias) = -rot * (dt * dt * 0.5);
  A_.block<3, 3>(3, bias) = -rot * dt;
  B_.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * (dt * dt * 0.5);
  B_.block<3, 3>(3, 0) = Eigen::Matrix3d::Identity() * dt;

  Eigen::MatrixXd q =
      Eigen::MatrixXd::Identity(n, n) *
      (config_.contact_process_noise_position * config_.contact_process_noise_position * dt);
  q.block<6, 6>(0, 0) = imuProcessNoiseCovariance(dt);
  q.block<3, 3>(bias, bias) =
      Eigen::Matrix3d::Identity() *
      (config_.imu_acceleration_bias_noise_density * config_.imu_acceleration_bias_noise_density * dt);
  for (Eigen::Index i = 0; i < nc; ++i) {
    q.block<3, 3>(6 + 3 * i, 6 + 3 * i) /= (contact_probabilities_(i) + kHighSuspectNumber);
  }

  const Eigen::Vector3d g(0.0, 0.0, -9.81);
  const Eigen::Vector3d accel = rot * acceleration_local_ + g;
  x_hat_ = A_ * x_hat_ + B_ * accel;
  P_ = A_ * P_ * A_.transpose() + q;
}

void LkfAdapter::updateContactProbabilities() {
  const auto nc = static_cast<Eigen::Index>(num_contacts_);
  Eigen::VectorXd force_prob(nc);
  Eigen::VectorXd zmp_prob = Eigen::VectorXd::Ones(nc);
  for (Eigen::Index i = 0; i < nc; ++i) {
    force_prob(i) = sigmoid(contact_wrenches_[static_cast<std::size_t>(i)](2), config_.contact_force_threshold,
                            config_.contact_force_scale);
  }
  const auto& data = model_->getPinData();
  const auto& ee_frames = model_->getEndEffectorFrameIndices();
  for (std::size_t k = model_->getNumThreeDofContacts(); k < num_contacts_; ++k) {
    const auto i = static_cast<Eigen::Index>(k);
    const Eigen::Matrix3d rot = data.oMf[ee_frames[k]].rotation();
    const Eigen::Vector3d force = rot.transpose() * contact_wrenches_[k].head<3>();
    const Eigen::Vector3d torque = rot.transpose() * contact_wrenches_[k].tail<3>();
    if (std::abs(force.z()) > kZmpMinNormalForce) {
      zmps_[k] = Eigen::Vector2d(-torque.y() / force.z(), torque.x() / force.z());
    } else {
      zmps_[k] = Eigen::Vector2d(2.0 * config_.contact_zmp_length_x, 2.0 * config_.contact_zmp_length_y);
    }
    if (!(std::abs(zmps_[k].x()) <= config_.contact_zmp_length_x &&
          std::abs(zmps_[k].y()) <= config_.contact_zmp_length_y)) {
      zmp_prob(i) = 0.0;
    }
  }
  contact_probabilities_ = force_prob.cwiseProduct(zmp_prob);
  for (Eigen::Index i = 0; i < nc; ++i) {
    if (!std::isfinite(contact_probabilities_(i))) {
      contact_probabilities_(i) = 0.0;
    }
  }
}

Eigen::MatrixXd LkfAdapter::kalmanGain(const Eigen::MatrixXd& c, const Eigen::MatrixXd& r) const {
  const Eigen::MatrixXd cT = c.transpose();
  const Eigen::MatrixXd s = c * P_ * cT + r;
  return P_ * cT * s.inverse();
}

void LkfAdapter::updateContactsMeasurement(double dt) {
  updateContactProbabilities();
  const auto n = static_cast<Eigen::Index>(num_state_);
  const auto nc = static_cast<Eigen::Index>(num_contacts_);
  const auto m = static_cast<Eigen::Index>(dim_contact_observe_);

  Eigen::MatrixXd r = Eigen::MatrixXd::Identity(m, m);
  r.topLeftCorner(3 * nc, 3 * nc) *= config_.contact_sensor_noise_position * config_.contact_sensor_noise_position * dt;
  r.bottomRightCorner(nc, nc) *= config_.contact_height_sensor_noise * config_.contact_height_sensor_noise * dt;
  for (Eigen::Index i = 0; i < nc; ++i) {
    r.block<3, 3>(3 * i, 3 * i) /= (contact_probabilities_(i) + kHighSuspectNumber);
    r(3 * nc + i, 3 * nc + i) /= (contact_probabilities_(i) + kHighSuspectNumber);
  }

  const auto& data = model_->getPinData();
  const auto& ee_frames = model_->getEndEffectorFrameIndices();
  const Eigen::Vector3d base_pos = data.oMf[model_->getBaseFrameIndex()].translation();
  Eigen::VectorXd ps(3 * nc);
  for (Eigen::Index i = 0; i < nc; ++i) {
    ps.segment<3>(3 * i) = base_pos - data.oMf[ee_frames[static_cast<std::size_t>(i)]].translation();
  }
  Eigen::VectorXd y(m);
  y << ps, feet_heights_;
  const Eigen::VectorXd ey = y - C_contact_ * x_hat_;

  Eigen::MatrixXd K = kalmanGain(C_contact_, r);
  for (Eigen::Index i = 0; i < nc; ++i) {
    if (contact_probabilities_(i) < kGateProbability) {
      K.block(0, 3 * i, n, 3).setZero();
      K.block(0, 3 * nc + i, n, 1).setZero();
    }
  }
  x_hat_ += K * ey;
  P_ = (Eigen::MatrixXd::Identity(n, n) - K * C_contact_) * P_;
}

bool LkfAdapter::update(double period_s, const SensorInput& in) {
  if (!(std::isfinite(period_s) && period_s > 0.0)) return false;
  if (!ready_) reset();

  const double t0 = now_seconds();
  auto& q = model_->getGeneralizedPosition();
  auto& v = model_->getGeneralizedVelocity();
  const auto nj = static_cast<Eigen::Index>(model_->getNumJoints());

  q.segment<4>(3) = in.imu_quaternion.coeffs();
  v.segment<3>(3) = in.imu_angular_velocity;
  q.tail(nj) = in.joint_positions;
  v.tail(nj) = in.joint_velocities;
  model_->getTorque() = in.joint_efforts;
  model_->update();

  updateMomentumObserver(period_s);
  reconstructContactWrenches();

  acceleration_local_ = in.imu_linear_acceleration;
  updateImuProcess(period_s);
  updateContactsMeasurement(period_s);

  q.head<3>() = x_hat_.head<3>();
  v.head<3>() = baseRotation().transpose() * x_hat_.segment<3>(3);
  model_->update();

  publishDebug(now_seconds() - t0);
  return true;
}

void LkfAdapter::updatePositionMeasurement(double period_s, const Eigen::Vector3d& position_world) {
  if (!ready_ || !(std::isfinite(period_s) && period_s > 0.0)) return;
  const auto n = static_cast<Eigen::Index>(num_state_);
  const Eigen::Matrix3d r =
      Eigen::Matrix3d::Identity() * (config_.position_noise_density * config_.position_noise_density * period_s);
  const Eigen::Vector3d ey = position_world - C_position_ * x_hat_;
  const Eigen::MatrixXd K = kalmanGain(C_position_, r);
  x_hat_ += K * ey;
  P_ = (Eigen::MatrixXd::Identity(n, n) - K * C_position_) * P_;

  model_->getGeneralizedPosition().head<3>() = x_hat_.head<3>();
  model_->getGeneralizedVelocity().head<3>() = baseRotation().transpose() * x_hat_.segment<3>(3);
  model_->update();
}

void LkfAdapter::publishDebug(double step_s) {
  const Eigen::Matrix3d R = baseRotation();
  debug_.ready = ready_;
  debug_.start_refused = false;
  debug_.status_message = "ok";
  debug_.base_position = x_hat_.head<3>();
  debug_.base_velocity_world = x_hat_.segment<3>(3);
  debug_.base_velocity_local = R.transpose() * debug_.base_velocity_world;
  debug_.base_orientation = Eigen::Quaterniond(R).normalized();
  debug_.gyro_bias.setZero();
  debug_.accel_bias = x_hat_.tail<3>();
  debug_.solver_iterations = 0;
  debug_.step_seconds = step_s;

  for (std::size_t i = 0; i < num_contacts_; ++i) {
    debug_.contact_wrenches[i].setZero();
    const auto& w = contact_wrenches_[i];
    if (w.size() >= 3) debug_.contact_wrenches[i].head<3>() = w.head<3>();
    if (w.size() >= 6) debug_.contact_wrenches[i].tail<3>() = w.tail<3>();
    debug_.contact_probabilities[i] = contact_probabilities_(static_cast<Eigen::Index>(i));
    debug_.contact_flags[i] = debug_.contact_probabilities[i] >= kGateProbability;
  }
}

}  // namespace legged_estimation_adapters
