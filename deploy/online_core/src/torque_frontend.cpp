#include "legged/online/torque_frontend.hpp"

#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/rnea.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace legged::online {

namespace {

constexpr double kMinSpecificForce = 1e-6;
constexpr double kForceDamping = 1e-8;

}  // namespace

void rebase_at_frame(pinocchio::Model& model, pinocchio::FrameIndex frame_id) {
  const pinocchio::SE3 T = model.frames[frame_id].placement;
  if (T.isIdentity(0.0)) {
    return;
  }
  const pinocchio::SE3 inv = T.inverse();
  model.inertias[1] = T.actInv(model.inertias[1]);
  for (int j = 2; j < model.njoints; ++j) {
    if (model.parents[static_cast<std::size_t>(j)] == 1) {
      model.jointPlacements[static_cast<std::size_t>(j)] = inv * model.jointPlacements[static_cast<std::size_t>(j)];
    }
  }
  for (std::size_t i = 0; i < model.frames.size(); ++i) {
    pinocchio::Frame& f = model.frames[i];
    if (f.parentJoint == 1 && f.type != pinocchio::JOINT) {
      f.placement = inv * f.placement;
    }
  }
  model.frames[frame_id].placement = pinocchio::SE3::Identity();
}

TorqueContactFrontend::TorqueContactFrontend(const RobotConfig& robot, const FrontendSpec& frontend, double dt,
                                             double accel_scale)
    : model_(build_urdf_model(robot, true)),
      data_(model_),
      m_(robot.num_contacts()),
      n_(robot.num_joints()),
      dt_(dt),
      accel_scale_(accel_scale),
      frontend_(frontend) {
  if (!(std::isfinite(dt_) && dt_ > 0.0)) {
    throw std::runtime_error("TorqueContactFrontend requires positive dt");
  }
  model_.gravity.linear().setZero();
  const pinocchio::FrameIndex imu_id = model_.getFrameId(robot.imu_frame);
  if (model_.frames[imu_id].parentJoint != 1) {
    throw std::runtime_error("IMU frame '" + robot.imu_frame + "' must be fixed to the URDF root body");
  }
  rebase_at_frame(model_, imu_id);

  // Verify exact joint set match (skip universe 0 and free-flyer 1).
  std::vector<std::string> names_pin;
  names_pin.reserve(static_cast<std::size_t>(model_.njoints - 2));
  for (int j = 2; j < model_.njoints; ++j) {
    names_pin.push_back(model_.names[static_cast<std::size_t>(j)]);
  }
  std::vector<std::string> sorted_pin = names_pin;
  std::vector<std::string> sorted_cfg = robot.joint_names;
  std::sort(sorted_pin.begin(), sorted_pin.end());
  std::sort(sorted_cfg.begin(), sorted_cfg.end());
  if (sorted_pin != sorted_cfg) {
    throw std::runtime_error("Free-flyer URDF joints do not match robot.yaml joint_names");
  }

  q_index_.resize(static_cast<std::size_t>(n_));
  v_index_.resize(static_cast<std::size_t>(n_));
  for (int i = 0; i < n_; ++i) {
    const std::string& name = robot.joint_names[static_cast<std::size_t>(i)];
    const pinocchio::JointIndex jid = model_.getJointId(name);
    const auto& jt = model_.joints[jid];
    if (jt.nq() != 1 || jt.nv() != 1) {
      throw std::runtime_error("Joint '" + name + "' must have nq == nv == 1");
    }
    q_index_[static_cast<std::size_t>(i)] = jt.idx_q();
    v_index_[static_cast<std::size_t>(i)] = jt.idx_v();
  }

  // Apply armature to joint entries (base 6 DoFs stay 0).
  if (!frontend.armature_kgm2.empty()) {
    if (static_cast<int>(frontend.armature_kgm2.size()) != n_) {
      throw std::runtime_error("frontend.armature_kgm2 must specify every joint and nothing else");
    }
    for (int i = 0; i < n_; ++i) {
      const std::string& name = robot.joint_names[static_cast<std::size_t>(i)];
      const auto it = frontend.armature_kgm2.find(name);
      if (it == frontend.armature_kgm2.end()) {
        throw std::runtime_error("Missing armature for joint '" + name + "'");
      }
      if (!(std::isfinite(it->second) && it->second >= 0.0)) {
        throw std::runtime_error("Invalid armature for joint '" + name + "'");
      }
      model_.armature[v_index_[static_cast<std::size_t>(i)]] = it->second;
    }
  }

  // Recreate data_ after rebasing & armature setup.
  data_ = pinocchio::Data(model_);

  // Preallocate all vectors & matrices.
  q0_ = pinocchio::neutral(model_);
  q_pin_ = q0_;
  nu_pin_.setZero(model_.nv);
  pi_pin_.setZero(model_.nv);
  b_pin_.setZero(model_.nv);
  pi_j_.setZero(n_);
  b_j_.setZero(n_);
  z_j_.setZero(n_);
  ybar_.setZero(n_);
  last_q_.setZero(n_);

  G_.resize(3 * m_, 3 * m_);
  J_tau_.resize(3 * m_);
  f_vec_.resize(3 * m_);
  out_.tau_ext.setZero(n_);
  out_.num_contacts = m_;

  reset(frontend, accel_scale);
}

void TorqueContactFrontend::reset(const FrontendSpec& frontend, double accel_scale) {
  if (!(std::isfinite(frontend.gain_per_s) && frontend.gain_per_s > 0.0)) {
    throw std::runtime_error("TorqueContactFrontend requires positive gain_per_s");
  }
  if (!frontend.load_shares.has_value()) {
    if (!(std::isfinite(frontend.enter_n) && std::isfinite(frontend.leave_n) &&
          frontend.enter_n >= frontend.leave_n)) {
      throw std::runtime_error("TorqueContactFrontend requires finite enter_n >= leave_n");
    }
    if (!(std::isfinite(frontend.probability_scale_n) && frontend.probability_scale_n > 0.0)) {
      throw std::runtime_error("TorqueContactFrontend requires positive probability_scale_n");
    }
  }
  frontend_ = frontend;
  accel_scale_ = accel_scale;
  enter_count_ = enter_samples(frontend_, dt_, "frontend");
  has_step_ = false;
  has_ybar_ = false;
  has_low_passed_ = false;
  since_ = 0;
  low_passed_.setZero();
  direction_ = Vec3(0.0, 0.0, 1.0);
  state_.fill(false);
  run_.fill(0);
  out_.tau_ext.setZero();
  out_.force.fill(Vec3::Zero());
  out_.normal_n.fill(0.0);
  out_.probability.fill(0.0);
  out_.contact.fill(false);
  out_.fresh = true;
}

double TorqueContactFrontend::contact_probability_scalar(double normal_n, const FrontendSpec& spec) {
  const double arg = -(normal_n - spec.probability_center_n) / spec.probability_scale_n;
  // Matches numpy: exp(+large) -> inf -> 1/(1+inf) = 0; exp(-large) -> 0 -> 1.
  if (arg > 709.0) return 0.0;
  if (arg < -709.0) return 1.0;
  return 1.0 / (1.0 + std::exp(arg));
}

const FrontendOutput& TorqueContactFrontend::step_with_jacobian(const Eigen::Ref<const Eigen::VectorXd>& q_sensor,
                                                                const Eigen::Ref<const Eigen::VectorXd>& qd_sensor,
                                                                const Eigen::Ref<const Eigen::VectorXd>& tau_sensor,
                                                                const Vec3& acc_raw, const Vec3& gyro_raw,
                                                                const Eigen::MatrixXd& J_all) {
  bool fresh = !has_step_;
  if (!fresh) {
    for (int i = 0; i < n_; ++i) {
      if (q_sensor[i] != last_q_[i]) {
        fresh = true;
        break;
      }
    }
  }
  last_q_ = q_sensor;

  if (has_step_ && !fresh) {
    ++since_;
    out_.fresh = false;
    return out_;
  }
  has_step_ = true;
  out_.fresh = true;

  // Populate q_pin_ and nu_pin_ = [0_3, gyro, qd_pin].
  q_pin_ = q0_;
  nu_pin_.head<3>().setZero();
  nu_pin_.segment<3>(3) = gyro_raw;
  for (int i = 0; i < n_; ++i) {
    q_pin_[q_index_[static_cast<std::size_t>(i)]] = q_sensor[i];
    nu_pin_[v_index_[static_cast<std::size_t>(i)]] = qd_sensor[i];
  }

  pinocchio::crba(model_, data_, q_pin_);
  data_.M.triangularView<Eigen::StrictlyLower>() = data_.M.transpose().triangularView<Eigen::StrictlyLower>();
  pinocchio::computeCoriolisMatrix(model_, data_, q_pin_, nu_pin_);

  const Vec3 f_s = acc_raw * accel_scale_;
  pi_pin_.noalias() = data_.M * nu_pin_;
  b_pin_.noalias() = data_.M.leftCols<3>() * f_s;
  b_pin_.noalias() -= data_.C.transpose() * nu_pin_;

  for (int i = 0; i < n_; ++i) {
    const int vi = v_index_[static_cast<std::size_t>(i)];
    pi_j_[i] = pi_pin_[vi];
    b_j_[i] = b_pin_[vi];
  }

  const double K = frontend_.gain_per_s;
  const double h = static_cast<double>(since_ + 1) * dt_;
  const double gamma = 1.0 / (1.0 + K * h);

  z_j_.noalias() = K * pi_j_ + tau_sensor - b_j_;
  if (!has_ybar_) {
    ybar_ = z_j_;
    has_ybar_ = true;
  } else {
    ybar_ = gamma * ybar_ + (1.0 - gamma) * z_j_;
  }
  since_ = 0;
  out_.tau_ext.noalias() = K * pi_j_ - ybar_;

  // Contact forces: (J J^T + lambda I) f = J tau_ext
  G_.noalias() = J_all * J_all.transpose();
  const double max_diag = G_.diagonal().maxCoeff();
  const double lambda = kForceDamping * max_diag;
  G_.diagonal().array() += lambda;
  J_tau_.noalias() = J_all * out_.tau_ext;
  ldlt_.compute(G_);
  f_vec_.noalias() = ldlt_.solve(J_tau_);

  for (int i = 0; i < m_; ++i) {
    out_.force[static_cast<std::size_t>(i)] = f_vec_.segment<3>(3 * i);
  }

  // Normal projection
  if (frontend_.normal == FrontendNormalMode::kBodyZ) {
    for (int i = 0; i < m_; ++i) {
      out_.normal_n[static_cast<std::size_t>(i)] = out_.force[static_cast<std::size_t>(i)][2];
    }
  } else {
    Vec3 up = f_s;
    if (frontend_.normal == FrontendNormalMode::kSpecificForceLowPassed) {
      if (!has_low_passed_) {
        low_passed_ = up;
        has_low_passed_ = true;
      } else {
        low_passed_ = gamma * low_passed_ + (1.0 - gamma) * up;
      }
      up = low_passed_;
    }
    const double norm = up.norm();
    if (norm > kMinSpecificForce) {
      direction_ = up / norm;
    }
    for (int i = 0; i < m_; ++i) {
      out_.normal_n[static_cast<std::size_t>(i)] = out_.force[static_cast<std::size_t>(i)].dot(direction_);
    }
  }

  // Hysteresis & contact probability (when forces are resolved in N)
  if (!frontend_.load_shares.has_value()) {
    for (int i = 0; i < m_; ++i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      const double n_i = out_.normal_n[idx];
      const bool prev = state_[idx];
      const int next_run = (!prev && n_i >= frontend_.enter_n) ? (run_[idx] + 1) : 0;
      const bool next_state = prev ? (n_i >= frontend_.leave_n) : (next_run >= enter_count_);
      state_[idx] = next_state;
      run_[idx] = next_state ? 0 : next_run;
      out_.contact[idx] = next_state;
      out_.probability[idx] = contact_probability_scalar(n_i, frontend_);
    }
  }
  return out_;
}

const FrontendOutput& TorqueContactFrontend::step(const Eigen::Ref<const Eigen::VectorXd>& q_sensor,
                                                  const Eigen::Ref<const Eigen::VectorXd>& qd_sensor,
                                                  const Eigen::Ref<const Eigen::VectorXd>& tau_sensor,
                                                  const Vec3& acc_raw, const Vec3& gyro_raw,
                                                  ContactKinematics& kinematics) {
  kinematics.compute(q_sensor);
  return step_with_jacobian(q_sensor, qd_sensor, tau_sensor, acc_raw, gyro_raw, kinematics.jacobians());
}

}  // namespace legged::online
