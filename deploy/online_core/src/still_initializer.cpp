#include "legged/online/still_initializer.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

#include "legged/lie/so3.hpp"

namespace legged::online {

Mat3 rotation_from_up_and_yaw(const Vec3& up_b, double yaw_rad) {
  const Vec3 u = up_b / up_b.norm();
  const double roll = std::atan2(u[1], u[2]);
  const double pitch = std::atan2(-u[0], std::hypot(u[1], u[2]));
  const double cr = std::cos(roll), sr = std::sin(roll);
  const double cp = std::cos(pitch), sp = std::sin(pitch);
  const double cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);
  Mat3 Rx, Ry, Rz;
  Rx << 1.0, 0.0, 0.0, 0.0, cr, -sr, 0.0, sr, cr;
  Ry << cp, 0.0, sp, 0.0, 1.0, 0.0, -sp, 0.0, cp;
  Rz << cy, -sy, 0.0, sy, cy, 0.0, 0.0, 0.0, 1.0;
  return Rz * Ry * Rx;
}

std::string check_still_refusal(const std::vector<SensorSample>& buffer) {
  if (buffer.empty()) {
    return "empty still window";
  }
  Vec3 acc_mean = Vec3::Zero();
  Vec3 gyro_mean = Vec3::Zero();
  for (const auto& s : buffer) {
    acc_mean += s.acc;
    gyro_mean += s.gyro;
  }
  const double inv_n = 1.0 / static_cast<double>(buffer.size());
  acc_mean *= inv_n;
  gyro_mean *= inv_n;

  double sum_sq_a = 0.0;
  double sum_sq_w = 0.0;
  for (const auto& s : buffer) {
    sum_sq_a += (s.acc - acc_mean).squaredNorm();
    sum_sq_w += (s.gyro - gyro_mean).squaredNorm();
  }
  const double spread_a = std::sqrt(sum_sq_a * inv_n);
  const double spread_w = std::sqrt(sum_sq_w * inv_n);
  if (!(spread_w <= kStillGyroRmsMax && spread_a <= kStillAccRmsMax)) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3) << "the IMU moves over the still window: rate rms " << spread_w
       << " rad/s (at most " << kStillGyroRmsMax << "), specific force rms " << spread_a << " m/s^2 (at most "
       << kStillAccRmsMax << ")";
    return os.str();
  }
  const double norm = acc_mean.norm();
  if (!(norm >= 0.5 * kGravityNorm)) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3) << "the specific force over the still window is " << norm
       << " m/s^2, not gravity's";
    return os.str();
  }
  return {};
}

std::string check_stance_refusal(const std::array<bool, kMaxContacts>& contact_end,
                                 const std::vector<ContactSpec>& contacts) {
  std::vector<std::string> out;
  for (std::size_t i = 0; i < contacts.size(); ++i) {
    if (!contact_end[i]) {
      out.push_back(contacts[i].name);
    }
  }
  if (out.empty()) return {};
  std::ostringstream os;
  os << "contacts [";
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (i > 0) os << ", ";
    os << out[i];
  }
  os << "] are not in stance at the still window's end";
  return os.str();
}

StillInitResult initialize_from_still_window(const RobotConfig& robot, const std::vector<SensorSample>& buffer,
                                             ContactKinematics& kinematics, TorqueContactFrontend& frontend) {
  StillInitResult res;
  res.refusal_reason = check_still_refusal(buffer);
  if (!res.refusal_reason.empty()) {
    return res;
  }

  Vec3 acc_mean = Vec3::Zero();
  Vec3 gyro_mean = Vec3::Zero();
  for (const auto& s : buffer) {
    acc_mean += s.acc;
    gyro_mean += s.gyro;
  }
  const double inv_n = 1.0 / static_cast<double>(buffer.size());
  acc_mean *= inv_n;
  gyro_mean *= inv_n;

  const double scale =
      (robot.imu.accel_scale == AccelScaleRule::kStillWindow) ? (kGravityNorm / acc_mean.norm()) : 1.0;

  FrontendSpec fe_spec = robot.frontend;
  const int m = robot.num_contacts();
  if (fe_spec.load_shares.has_value()) {
    // Probe pass at load = 1.0 N (normal forces do not depend on hysteresis thresholds).
    const FrontendSpec probe_spec = frontend_at_load(fe_spec, 1.0);
    frontend.reset(probe_spec, scale);
    std::vector<double> mean_normals;
    mean_normals.reserve(buffer.size());
    for (const auto& s : buffer) {
      const FrontendOutput& out = frontend.step(s.q, s.qd, s.tau, s.acc, s.gyro, kinematics);
      double sum_n = 0.0;
      for (int i = 0; i < m; ++i) sum_n += out.normal_n[static_cast<std::size_t>(i)];
      mean_normals.push_back(sum_n / static_cast<double>(m));
    }
    std::sort(mean_normals.begin(), mean_normals.end());
    const std::size_t mid = mean_normals.size() / 2;
    const double load_n = (mean_normals.size() % 2 == 1)
                              ? mean_normals[mid]
                              : 0.5 * (mean_normals[mid - 1] + mean_normals[mid]);
    if (!(std::isfinite(load_n) && load_n > 0.0)) {
      res.refusal_reason = "still-window load per contact is not positive";
      return res;
    }
    res.still_load_n = load_n;
    fe_spec = frontend_at_load(fe_spec, load_n);
  }

  frontend.reset(fe_spec, scale);
  const FrontendOutput* last_out = nullptr;
  for (const auto& s : buffer) {
    last_out = &frontend.step(s.q, s.qd, s.tau, s.acc, s.gyro, kinematics);
  }
  res.refusal_reason = check_stance_refusal(last_out->contact, robot.contacts);
  if (!res.refusal_reason.empty()) {
    return res;
  }

  res.ok = true;
  res.accel_scale = scale;
  res.up_b = acc_mean * scale;
  res.gyro_mean = gyro_mean;
  res.resolved_frontend = fe_spec;
  res.last_acc = buffer.back().acc;
  res.last_gyro = buffer.back().gyro;
  res.last_q = buffer.back().q;
  res.last_contact = last_out->contact;
  res.last_probability = last_out->probability;
  return res;
}

void build_still_prior(const Vec3& up_b, const Vec3& gyro_mean, const ContactKinematics::ContactPointsMat& y0,
                       const PriorSpec& prior, bloesch::State& x0, Mat15& P_base, double yaw_rad, const Vec3& p0) {
  const Mat3 R0 = rotation_from_up_and_yaw(up_b, yaw_rad);
  x0.p = p0;
  x0.v.setZero();
  x0.R = R0;
  for (Eigen::Index i = 0; i < y0.rows(); ++i) {
    x0.c[i] = p0 + R0 * y0.row(i).transpose();
  }
  x0.ba.setZero();
  x0.bw = gyro_mean;

  P_base.setZero();
  const double s2_p = prior.std_position_m * prior.std_position_m;
  const double s2_v = prior.std_velocity_mps * prior.std_velocity_mps;
  const double s2_th = prior.std_attitude_rad * prior.std_attitude_rad;
  const double s2_ba = prior.std_bias_acc_mps2 * prior.std_bias_acc_mps2;
  const double s2_bw = prior.std_bias_gyro_radps * prior.std_bias_gyro_radps;
  P_base.diagonal().segment<3>(0).setConstant(s2_p);
  P_base.diagonal().segment<3>(3).setConstant(s2_v);
  P_base.diagonal().segment<3>(6).setConstant(s2_th);
  P_base.diagonal().segment<3>(9).setConstant(s2_ba);
  P_base.diagonal().segment<3>(12).setConstant(s2_bw);
}

void build_bloesch_prior(const bloesch::State& /*x0*/, const Mat15& P_base, const PriorSpec& prior,
                         const ContactKinematics::ContactPointsMat& y0, MatD& P0) {
  const int m = static_cast<int>(y0.rows());
  const int d = 15 + 3 * m;
  double max_y2 = 0.0;
  for (int i = 0; i < m; ++i) {
    max_y2 = std::max(max_y2, y0.row(i).squaredNorm());
  }
  const double max_s2_th = P_base.diagonal().segment<3>(6).maxCoeff();
  const double foot_var = std::max(prior.foot_variance_m2, prior.foot_floor_factor * max_y2 * max_s2_th);

  P0.setZero(d, d);
  // Base (p, v, th): 0..8
  P0.block<9, 9>(0, 0) = P_base.block<9, 9>(0, 0);
  // Cross base-biases
  P0.block<9, 6>(0, 9 + 3 * m) = P_base.block<9, 6>(0, 9);
  P0.block<6, 9>(9 + 3 * m, 0) = P_base.block<6, 9>(9, 0);
  // Biases (b_a, b_w): 9+3m .. 14+3m
  P0.block<6, 6>(9 + 3 * m, 9 + 3 * m) = P_base.block<6, 6>(9, 9);
  // Feet: 9 .. 9+3m-1
  P0.diagonal().segment(9, 3 * m).setConstant(foot_var);
}

void build_hartley_prior(const bloesch::State& x0_bloesch, const Mat15& P_base, hartley::State& x0_hartley,
                         Mat15& P0_hartley) {
  x0_hartley = hartley::State{};
  x0_hartley.R = x0_bloesch.R;
  x0_hartley.v = x0_bloesch.v;
  x0_hartley.p = x0_bloesch.p;
  x0_hartley.bw = x0_bloesch.bw;
  x0_hartley.ba = x0_bloesch.ba;
  x0_hartley.m = 0;

  // M_15 maps Bloesch error (p, v, th, b_a, b_w) -> Hartley left increment (R, v, p, b_w, b_a).
  Mat15 M = Mat15::Zero();
  const Mat3& R = x0_hartley.R;
  M.block<3, 3>(0, 6) = R;
  M.block<3, 3>(3, 3).setIdentity();
  M.block<3, 3>(3, 6) = so3::skew(x0_hartley.v) * R;
  M.block<3, 3>(6, 0).setIdentity();
  M.block<3, 3>(6, 6) = so3::skew(x0_hartley.p) * R;
  M.block<3, 3>(9, 12).setIdentity();
  M.block<3, 3>(12, 9).setIdentity();

  P0_hartley = M * P_base * M.transpose();
}

}  // namespace legged::online
