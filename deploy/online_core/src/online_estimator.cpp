#include "legged/online/online_estimator.hpp"

#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace legged::online {

namespace {

inline double now_seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

OnlineEstimator::OnlineEstimator(const RobotConfig& robot, const EstimationConfig& estimation,
                                 const EstimatorOptions& options)
    : robot_(robot),
      estimation_(estimation),
      options_(options),
      dt_(robot.dt_s),
      m_(robot.num_contacts()),
      n_(robot.num_joints()),
      hold_offset_(hold_offset(robot.imu, robot.dt_s)),
      still_steps_(whole_steps(robot.startup_still_s, robot.dt_s, robot.name + " startup still_s")),
      kinematics_(robot),
      frontend_(robot, robot.frontend.load_shares.has_value() ? frontend_at_load(robot.frontend, 1.0) : robot.frontend,
                robot.dt_s, 1.0) {
  if (still_steps_ < 1) {
    throw std::runtime_error("startup_still_s must span at least 1 sample");
  }
  // Validate frontend timing upfront
  (void)enter_samples(robot.frontend, dt_, robot.name);

  const Policy policy = options_.has_custom_policy ? options_.policy : default_policy_for(options_.kind);
  if (const char* err = policy_error(policy)) {
    throw std::runtime_error(std::string("Invalid policy: ") + err);
  }
  options_.policy = policy;

  switch (options_.kind) {
    case EstimatorKind::kHartleyInMhe: {
      hartley::Settings s{};
      s.horizon = options_.horizon;
      s.contacts = m_;
      s.recentre_radius_m = options_.recentre_radius_m;
      s.noise = estimation_.to_hartley_noise();
      s.policy = policy;
      hartley_mhe_ = std::make_unique<hartley::Kernel>(s);
      break;
    }
    case EstimatorKind::kBloeschMhe: {
      bloesch::Settings s{};
      s.horizon = options_.horizon;
      s.contacts = m_;
      s.noise = estimation_.to_bloesch_noise();
      s.policy = policy;
      bloesch_mhe_ = std::make_unique<bloesch::Kernel>(s);
      break;
    }
    case EstimatorKind::kHartleyInEkf: {
      HartleyInEkfSettings s{};
      s.contacts = m_;
      s.recentre_radius_m = options_.recentre_radius_m;
      s.noise = estimation_.to_hartley_noise();
      hartley_inekf_ = std::make_unique<HartleyInEkf>(s);
      break;
    }
    case EstimatorKind::kBloeschEkf: {
      BloeschEkfSettings s{};
      s.contacts = m_;
      s.noise = estimation_.to_bloesch_noise();
      bloesch_ekf_ = std::make_unique<BloeschEkf>(s);
      break;
    }
  }

  // Preallocate still_buffer_ and scratch vectors so steady-state & buffering never allocate.
  still_buffer_.resize(static_cast<std::size_t>(still_steps_));
  for (auto& sample : still_buffer_) {
    sample.q.setZero(n_);
    sample.qd.setZero(n_);
    sample.tau.setZero(n_);
  }
  last_reading_.q.setZero(n_);
  last_reading_.qd.setZero(n_);
  last_reading_.tau.setZero(n_);
  prev_q_.setZero(n_);
  y0_.resize(m_, 3);
  y0_.setZero();
  latest_.num_contacts = m_;

  reset();
}

void OnlineEstimator::reset() {
  still_count_ = 0;
  has_t0_ = false;
  use_cycle_ = false;
  t0_ = 0.0;
  c0_ = 0;
  k_ = -1;
  initialized_ = false;
  started_ = false;
  accel_scale_ = 1.0;
  still_load_n_ = 0.0;
  up_b_.setZero();
  gyro_mean_.setZero();
  R0_.setIdentity();
  y0_.setZero();
  prev_acc_.setZero();
  prev_gyro_.setZero();
  prev_q_.setZero();
  prev_contact_.fill(false);
  prev_prob_.fill(0.0);
  hartley_in_state_ = 0u;
  latest_ = Estimate{};
  latest_.num_contacts = m_;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (int i = 0; i < kMaxContacts; ++i) {
    latest_.feet[static_cast<std::size_t>(i)] = Vec3::Constant(nan);
    latest_.foot_valid[static_cast<std::size_t>(i)] = false;
  }
  last_error_.clear();
}

StepStatus OnlineEstimator::step(const Reading& reading) {
  if (reading.q.size() != n_ || reading.qd.size() != n_ || reading.tau.size() != n_) {
    last_error_ = "Reading joint vector size does not match robot.yaml joint_names";
    return StepStatus::kBadInput;
  }
  if (!std::isfinite(reading.t) || !reading.q.allFinite() || !reading.qd.allFinite() || !reading.tau.allFinite() ||
      !reading.acc.allFinite() || !reading.gyro.allFinite()) {
    last_error_ = "Reading contains non-finite values";
    return StepStatus::kBadInput;
  }

  std::int64_t k_target = 0;
  if (!has_t0_) {
    has_t0_ = true;
    t0_ = reading.t;
    use_cycle_ = reading.cycle.has_value();
    c0_ = reading.cycle.value_or(0);
    k_target = 0;
  } else {
    if (reading.cycle.has_value() != use_cycle_) {
      last_error_ = "Every reading must carry a cycle counter or none may";
      return StepStatus::kBadInput;
    }
    if (use_cycle_) {
      k_target = *reading.cycle - c0_;
    } else {
      k_target = static_cast<std::int64_t>(std::llround((reading.t - t0_) / dt_));
    }
    if (k_target <= k_) {
      last_error_ = "Reading sample index is not strictly after the previous sample";
      return StepStatus::kBadInput;
    }
    if (static_cast<double>(k_target - k_) * dt_ > kMaxGapSeconds + 0.5 * dt_) {
      last_error_ = "Gap between readings exceeds MAX_GAP_S (0.1 s): reset the estimator";
      return StepStatus::kBadInput;
    }
  }

  const std::int64_t repeats = k_target - k_ - 1;
  StepStatus final_status = StepStatus::kBuffering;
  bool any_refused = false;
  for (std::int64_t r = 0; r < repeats; ++r) {
    const StepStatus st =
        process_single_sample(last_reading_.q, last_reading_.qd, last_reading_.tau, last_reading_.acc,
                              last_reading_.gyro);
    if (st == StepStatus::kStartRefused) {
      any_refused = true;
    } else if (st == StepStatus::kEstimatorFailed) {
      return st;
    }
    final_status = st;
  }

  // Save current reading as last_reading_ (no heap alloc: pre-sized vectors).
  last_reading_.q = reading.q;
  last_reading_.qd = reading.qd;
  last_reading_.tau = reading.tau;
  last_reading_.acc = reading.acc;
  last_reading_.gyro = reading.gyro;

  const StepStatus st = process_single_sample(reading.q, reading.qd, reading.tau, reading.acc, reading.gyro);
  if (st == StepStatus::kStartRefused) {
    any_refused = true;
  } else if (st == StepStatus::kEstimatorFailed) {
    return st;
  }
  final_status = st;
  return any_refused ? StepStatus::kStartRefused : final_status;
}

StepStatus OnlineEstimator::step_nominal(const Eigen::Ref<const Eigen::VectorXd>& q,
                                         const Eigen::Ref<const Eigen::VectorXd>& qd,
                                         const Eigen::Ref<const Eigen::VectorXd>& tau, const Vec3& acc,
                                         const Vec3& gyro, double t) {
  Reading r{t, q, qd, tau, acc, gyro, has_t0_ ? std::optional<std::int64_t>(c0_ + k_ + 1) : std::optional<std::int64_t>(0)};
  return step(r);
}

StepStatus OnlineEstimator::process_single_sample(const Eigen::Ref<const Eigen::VectorXd>& q,
                                                  const Eigen::Ref<const Eigen::VectorXd>& qd,
                                                  const Eigen::Ref<const Eigen::VectorXd>& tau, const Vec3& acc,
                                                  const Vec3& gyro) {
  ++k_;
  if (!initialized_) {
    auto& slot = still_buffer_[static_cast<std::size_t>(still_count_)];
    slot.q = q;
    slot.qd = qd;
    slot.tau = tau;
    slot.acc = acc;
    slot.gyro = gyro;
    ++still_count_;
    if (still_count_ == still_steps_) {
      still_count_ = 0;  // Consumed (either succeeds or restarts a fresh window)
      if (!initialize_from_buffer()) {
        return StepStatus::kStartRefused;
      }
    }
    return StepStatus::kBuffering;
  }
  if (!run_estimator_step(q, qd, tau, acc, gyro)) {
    return StepStatus::kEstimatorFailed;
  }
  return StepStatus::kReady;
}

bool OnlineEstimator::initialize_from_buffer() {
  const StillInitResult res = initialize_from_still_window(robot_, still_buffer_, kinematics_, frontend_);
  if (!res.ok) {
    last_error_ = robot_.name + ": no start: " + res.refusal_reason;
    return false;
  }
  initialized_ = true;
  accel_scale_ = res.accel_scale;
  still_load_n_ = res.still_load_n;
  up_b_ = res.up_b;
  gyro_mean_ = res.gyro_mean;
  resolved_frontend_ = res.resolved_frontend;
  prev_acc_ = res.last_acc;
  prev_gyro_ = res.last_gyro;
  prev_q_ = res.last_q;
  prev_contact_ = res.last_contact;
  prev_prob_ = res.last_probability;
  return true;
}

bool OnlineEstimator::run_estimator_step(const Eigen::Ref<const Eigen::VectorXd>& q,
                                         const Eigen::Ref<const Eigen::VectorXd>& qd,
                                         const Eigen::Ref<const Eigen::VectorXd>& tau, const Vec3& acc,
                                         const Vec3& gyro) {
  const double t_start = now_seconds();

  // Compute kinematics ONCE (shared by TorqueContactFrontend and estimator measurement).
  kinematics_.compute(q);
  kinematics_.compute_covariance(estimation_.kinematics);

  const FrontendOutput& fe = frontend_.step_with_jacobian(q, qd, tau, acc, gyro, kinematics_.jacobians());

  bool fresh = false;
  for (int i = 0; i < n_; ++i) {
    if (q[i] != prev_q_[i]) {
      fresh = true;
      break;
    }
  }

  // On the very first post-still sample, start the estimator from the still-window prior.
  const bool has_interval = started_;
  if (!started_) {
    y0_ = kinematics_.points();
    bloesch::State x0_b{};
    Mat15 P_base;
    build_still_prior(up_b_, gyro_mean_, y0_, estimation_.prior, x0_b, P_base);
    R0_ = x0_b.R;

    bool ok = false;
    switch (options_.kind) {
      case EstimatorKind::kHartleyInMhe: {
        hartley::State x0_h{};
        Mat15 P0_h;
        build_hartley_prior(x0_b, P_base, x0_h, P0_h);
        ok = hartley_mhe_->start(x0_h, P0_h);
        break;
      }
      case EstimatorKind::kHartleyInEkf: {
        hartley::State x0_h{};
        Mat15 P0_h;
        build_hartley_prior(x0_b, P_base, x0_h, P0_h);
        ok = hartley_inekf_->start(x0_h, P0_h);
        break;
      }
      case EstimatorKind::kBloeschMhe: {
        MatD P0_b;
        build_bloesch_prior(x0_b, P_base, estimation_.prior, y0_, P0_b);
        ok = bloesch_mhe_->start(x0_b, P0_b);
        break;
      }
      case EstimatorKind::kBloeschEkf: {
        MatD P0_b;
        build_bloesch_prior(x0_b, P_base, estimation_.prior, y0_, P0_b);
        ok = bloesch_ekf_->start(x0_b, P0_b);
        break;
      }
    }
    if (!ok) {
      last_error_ = "Estimator failed to start from initial prior";
      return false;
    }
    hartley_in_state_ = 0u;
    started_ = true;
  }

  // Interval inputs (when has_interval == true)
  Vec3 held_a = Vec3::Zero();
  Vec3 held_w = Vec3::Zero();
  unsigned stance_mask = 0u;
  if (has_interval) {
    held_a = (hold_offset_ == 1 ? acc : prev_acc_) * accel_scale_;
    held_w = (hold_offset_ == 1 ? gyro : prev_gyro_);
    for (int i = 0; i < m_; ++i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      if (prev_contact_[idx] && fe.contact[idx]) {
        stance_mask |= (1u << i);
      }
      const double p_min = std::min(prev_prob_[idx], fe.probability[idx]);
      slip_scale_buf_[idx] = 1.0 / (p_min + resolved_frontend_.probability_floor);
    }
  }

  // Bitmasks for sample measurements
  unsigned contact_mask = 0u;
  unsigned bloesch_use_mask = 0u;
  for (int i = 0; i < m_; ++i) {
    const std::size_t idx = static_cast<std::size_t>(i);
    if (fe.contact[idx]) {
      contact_mask |= (1u << i);
    }
    if (!(!fresh && fe.contact[idx])) {
      bloesch_use_mask |= (1u << i);
    }
  }

  const double nan = std::numeric_limits<double>::quiet_NaN();
  bool step_ok = false;
  int iters = 0;

  if (family_of(options_.kind) == ModelFamily::kHartley) {
    // Contact events (models/sensors.py contact_step):
    // correct = prev & c & fresh, remove = prev & ~c, add = ~prev & c & fresh, in_state = c & (prev | fresh)
    const unsigned prev = hartley_in_state_;
    const unsigned fresh_mask = fresh ? ((1u << m_) - 1u) : 0u;
    const unsigned correct_mask = prev & contact_mask & fresh_mask;
    const unsigned remove_mask = prev & ~contact_mask;
    const unsigned add_mask = ~prev & contact_mask & fresh_mask;
    const unsigned next_in_state = contact_mask & (prev | fresh_mask);

    hartley::StepInput in{};
    in.has_interval = has_interval;
    in.a = has_interval ? held_a.data() : nullptr;
    in.w = has_interval ? held_w.data() : nullptr;
    in.dt = has_interval ? dt_ : 0.0;
    in.y = kinematics_.points_data();
    in.R_y = kinematics_.covariance_data();
    in.correct = correct_mask;
    in.remove = remove_mask;
    in.add = add_mask;
    in.slip_scale = has_interval ? slip_scale_buf_.data() : nullptr;

    if (options_.kind == EstimatorKind::kHartleyInMhe) {
      step_ok = (hartley_mhe_->step(in) == hartley::StepResult::kSolved);
      if (step_ok) {
        iters = hartley_mhe_->outcome().steps;
        const hartley::State& x = hartley_mhe_->newest();
        const Vec3& org = hartley_mhe_->origin();
        latest_.p = x.p + org;
        latest_.v = x.v;
        latest_.R_WB = x.R;
        latest_.b_w = x.bw;
        latest_.b_a = x.ba;
        for (int i = 0; i < m_; ++i) {
          latest_.feet[static_cast<std::size_t>(i)] = Vec3::Constant(nan);
          latest_.foot_valid[static_cast<std::size_t>(i)] = false;
        }
        for (int j = 0; j < x.m; ++j) {
          const int leg = x.legs[j];
          latest_.feet[static_cast<std::size_t>(leg)] = x.c[j] + org;
          latest_.foot_valid[static_cast<std::size_t>(leg)] = true;
        }
      }
    } else {
      step_ok = hartley_inekf_->step(in);
      if (step_ok) {
        const hartley::State& x = hartley_inekf_->state();
        const Vec3& org = hartley_inekf_->origin();
        latest_.p = x.p + org;
        latest_.v = x.v;
        latest_.R_WB = x.R;
        latest_.b_w = x.bw;
        latest_.b_a = x.ba;
        for (int i = 0; i < m_; ++i) {
          latest_.feet[static_cast<std::size_t>(i)] = Vec3::Constant(nan);
          latest_.foot_valid[static_cast<std::size_t>(i)] = false;
        }
        for (int j = 0; j < x.m; ++j) {
          const int leg = x.legs[j];
          latest_.feet[static_cast<std::size_t>(leg)] = x.c[j] + org;
          latest_.foot_valid[static_cast<std::size_t>(leg)] = true;
        }
      }
    }
    if (step_ok) {
      hartley_in_state_ = next_in_state;
    }
  } else {
    bloesch::StepInput in{};
    in.has_interval = has_interval;
    in.a = has_interval ? held_a.data() : nullptr;
    in.w = has_interval ? held_w.data() : nullptr;
    in.dt = has_interval ? dt_ : 0.0;
    in.y = kinematics_.points_data();
    in.R_y = kinematics_.covariance_data();
    in.stance = stance_mask;
    in.use = bloesch_use_mask;
    in.slip_scale = has_interval ? slip_scale_buf_.data() : nullptr;

    if (options_.kind == EstimatorKind::kBloeschMhe) {
      step_ok = (bloesch_mhe_->step(in) == bloesch::StepResult::kSolved);
      if (step_ok) {
        iters = bloesch_mhe_->outcome().steps;
        const bloesch::State& x = bloesch_mhe_->newest();
        latest_.p = x.p;
        latest_.v = x.v;
        latest_.R_WB = x.R;
        latest_.b_w = x.bw;
        latest_.b_a = x.ba;
        for (int i = 0; i < m_; ++i) {
          latest_.feet[static_cast<std::size_t>(i)] = x.c[i];
          latest_.foot_valid[static_cast<std::size_t>(i)] = true;
        }
      }
    } else {
      step_ok = bloesch_ekf_->step(in);
      if (step_ok) {
        const bloesch::State& x = bloesch_ekf_->state();
        latest_.p = x.p;
        latest_.v = x.v;
        latest_.R_WB = x.R;
        latest_.b_w = x.bw;
        latest_.b_a = x.ba;
        for (int i = 0; i < m_; ++i) {
          latest_.feet[static_cast<std::size_t>(i)] = x.c[i];
          latest_.foot_valid[static_cast<std::size_t>(i)] = true;
        }
      }
    }
  }

  if (!step_ok) {
    last_error_ = "Estimator step failed";
    return false;
  }

  // Cache previous sample for next interval
  prev_acc_ = acc;
  prev_gyro_ = gyro;
  prev_q_ = q;
  prev_contact_ = fe.contact;
  prev_prob_ = fe.probability;

  latest_.k = k_;
  latest_.t = t0_ + static_cast<double>(k_) * dt_;
  latest_.contact = fe.contact;
  latest_.normal_n = fe.normal_n;
  latest_.probability = fe.probability;
  latest_.force_b = fe.force;
  latest_.num_contacts = m_;
  latest_.solver_iterations = iters;
  latest_.step_seconds = now_seconds() - t_start;
  return true;
}

}  // namespace legged::online
