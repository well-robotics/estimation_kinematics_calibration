#pragma once

#include <Eigen/Dense>
#include <array>
#include <string>
#include <vector>

#include "legged/config.hpp"
#include "legged/models/bloesch.hpp"
#include "legged/models/hartley.hpp"
#include "legged/online/config.hpp"
#include "legged/online/contact_kinematics.hpp"
#include "legged/online/torque_frontend.hpp"

namespace legged::online {

inline constexpr double kStillGyroRmsMax = 0.05;  // rad/s
inline constexpr double kStillAccRmsMax = 0.5;    // m/s^2

struct SensorSample {
  Eigen::VectorXd q;   // (n_joints,)
  Eigen::VectorXd qd;  // (n_joints,)
  Eigen::VectorXd tau; // (n_joints,)
  Vec3 acc = Vec3::Zero();
  Vec3 gyro = Vec3::Zero();
};

struct StillInitResult {
  bool ok = false;
  std::string refusal_reason;
  double accel_scale = 1.0;
  double still_load_n = 0.0;
  Vec3 up_b = Vec3::Zero();
  Vec3 gyro_mean = Vec3::Zero();
  FrontendSpec resolved_frontend;
  Vec3 last_acc = Vec3::Zero();
  Vec3 last_gyro = Vec3::Zero();
  Eigen::VectorXd last_q;
  std::array<bool, kMaxContacts> last_contact{};
  std::array<double, kMaxContacts> last_probability{};
};

// R_WB = R_z(psi) R_y(pitch) R_x(roll) whose body-frame up direction R_WB^T e_z == up_b / |up_b|.
Mat3 rotation_from_up_and_yaw(const Vec3& up_b, double yaw_rad = 0.0);

// Checks IMU steadiness & gravity magnitude over a still window. Returns empty string if valid.
std::string check_still_refusal(const std::vector<SensorSample>& buffer);

// Checks that all contacts are in stance at the end of the still window. Returns empty string if valid.
std::string check_stance_refusal(const std::array<bool, kMaxContacts>& contact_end,
                                 const std::vector<ContactSpec>& contacts);

// Runs the complete still-window initialization (refusal checks, accel_scale, load_shares two-pass
// calibration, frontend warm-up, stance_refusal). Leaves `frontend` warmed up at the end of the buffer.
StillInitResult initialize_from_still_window(const RobotConfig& robot, const std::vector<SensorSample>& buffer,
                                             ContactKinematics& kinematics, TorqueContactFrontend& frontend);

// Constructs the base prior (x0, P_base) in Bloesch order (p, v, theta, b_a, b_w).
void build_still_prior(const Vec3& up_b, const Vec3& gyro_mean, const ContactKinematics::ContactPointsMat& y0,
                       const PriorSpec& prior, bloesch::State& x0, Mat15& P_base, double yaw_rad = 0.0,
                       const Vec3& p0 = Vec3::Zero());

// Builds Bloesch model prior (x0, P0) of dimension 15 + 3m.
void build_bloesch_prior(const bloesch::State& x0, const Mat15& P_base, const PriorSpec& prior,
                         const ContactKinematics::ContactPointsMat& y0, MatD& P0);

// Builds Hartley model prior (x0 with 0 contacts, P0 = M_15 P_base M_15^T in order (R, v, p, b_w, b_a)).
void build_hartley_prior(const bloesch::State& x0_bloesch, const Mat15& P_base, hartley::State& x0_hartley,
                         Mat15& P0_hartley);

}  // namespace legged::online
