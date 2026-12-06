#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <array>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>
#include <vector>

#include "legged/config.hpp"
#include "legged/online/config.hpp"
#include "legged/online/contact_kinematics.hpp"

namespace legged::online {

// Output of one step of TorqueContactFrontend (fixed-capacity, zero allocations).
struct FrontendOutput {
  Eigen::VectorXd tau_ext;                                   // (n_joints,)
  std::array<Vec3, kMaxContacts> force{};                    // B frame, N
  std::array<double, kMaxContacts> normal_n{};               // N
  std::array<double, kMaxContacts> probability{};            // sigmoid p_{i,k}
  std::array<bool, kMaxContacts> contact{};                  // hysteresis C_k
  int num_contacts = 0;
  bool fresh = true;
};

// Re-bases a free-flyer Pinocchio model's root joint at a frame rigidly fixed to joint 1,
// matching src/legged_estimation/robot/dynamics.py rebase_at_frame().
void rebase_at_frame(pinocchio::Model& model, pinocchio::FrameIndex frame_id);

// Online causal torque-based contact detector:
// free-flyer Pinocchio dynamics (gravity=0, rebased at IMU, armature) + backward-Euler GMO +
// damped normal equations contact forces + normal projection + hysteresis + sigmoid probability.
// Zero heap allocations in step() and step_with_jacobian().
class TorqueContactFrontend {
 public:
  TorqueContactFrontend(const RobotConfig& robot, const FrontendSpec& frontend, double dt, double accel_scale);

  // Resets observer, hysteresis, and stale tracking (zero heap allocations).
  // Allows updating thresholds (e.g., after load_shares calibration) and accel_scale cleanly.
  void reset(const FrontendSpec& frontend, double accel_scale);

  // Advances by one sample using a precomputed stacked Jacobian J_all (3m, n_joints) from ContactKinematics.
  // Performs zero heap allocations.
  const FrontendOutput& step_with_jacobian(const Eigen::Ref<const Eigen::VectorXd>& q_sensor,
                                           const Eigen::Ref<const Eigen::VectorXd>& qd_sensor,
                                           const Eigen::Ref<const Eigen::VectorXd>& tau_sensor,
                                           const Vec3& acc_raw, const Vec3& gyro_raw,
                                           const Eigen::MatrixXd& J_all);

  // Convenience overload that computes kinematics internally (zero heap allocations).
  const FrontendOutput& step(const Eigen::Ref<const Eigen::VectorXd>& q_sensor,
                             const Eigen::Ref<const Eigen::VectorXd>& qd_sensor,
                             const Eigen::Ref<const Eigen::VectorXd>& tau_sensor,
                             const Vec3& acc_raw, const Vec3& gyro_raw,
                             ContactKinematics& kinematics);

  const FrontendOutput& last_output() const { return out_; }
  const FrontendSpec& spec() const { return frontend_; }
  double accel_scale() const { return accel_scale_; }

  static double contact_probability_scalar(double normal_n, const FrontendSpec& spec);

 private:
  using KinMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxKinematics, kMaxKinematics>;
  using KinVec = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxKinematics, 1>;

  pinocchio::Model model_;
  pinocchio::Data data_;
  int m_ = 0;
  int n_ = 0;
  double dt_ = 0.0;
  double accel_scale_ = 1.0;
  FrontendSpec frontend_;
  int enter_count_ = 1;

  std::vector<int> q_index_;  // sensor joint i -> model q index
  std::vector<int> v_index_;  // sensor joint i -> model v index

  // Preallocated dynamics & observer buffers
  Eigen::VectorXd q0_;
  Eigen::VectorXd q_pin_;
  Eigen::VectorXd nu_pin_;
  Eigen::VectorXd pi_pin_;
  Eigen::VectorXd b_pin_;
  Eigen::VectorXd pi_j_;
  Eigen::VectorXd b_j_;
  Eigen::VectorXd z_j_;
  Eigen::VectorXd ybar_;
  Eigen::VectorXd last_q_;

  // Preallocated force-solve buffers (compile-time max size kMaxKinematics -> 0 heap allocs)
  KinMat G_;
  KinVec J_tau_;
  KinVec f_vec_;
  Eigen::LDLT<KinMat> ldlt_;

  // Stateful observer & hysteresis fields
  bool has_step_ = false;
  bool has_ybar_ = false;
  bool has_low_passed_ = false;
  int since_ = 0;
  Vec3 low_passed_ = Vec3::Zero();
  Vec3 direction_ = Vec3(0.0, 0.0, 1.0);
  std::array<bool, kMaxContacts> state_{};
  std::array<int, kMaxContacts> run_{};
  FrontendOutput out_;
};

}  // namespace legged::online
