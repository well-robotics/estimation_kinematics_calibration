#pragma once

#include <Eigen/Dense>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>
#include <vector>

#include "legged/config.hpp"
#include "legged/online/config.hpp"

namespace legged::online {

// Fixed-base Pinocchio kinematics for contact points and their Jacobians in the IMU frame B,
// matching src/legged_estimation/robot/kinematics.py. Zero heap allocations in compute().
class ContactKinematics {
 public:
  using ContactPointsMat = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor, kMaxContacts, 3>;
  using KinematicCovMat =
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor, kMaxKinematics, kMaxKinematics>;

  explicit ContactKinematics(const RobotConfig& robot);

  // Evaluates contact points y (m, 3) and stacked Jacobians J (3m, n_joints) in sensor joint order.
  // Performs zero heap allocations.
  void compute(const Eigen::Ref<const Eigen::VectorXd>& q_sensor);

  // Computes stacked kinematic covariance R_y = sigma2_q * J * J^T + blockdiag(sigma2_kin)
  // using the J from the most recent compute() call. Zero heap allocations.
  void compute_covariance(const KinematicNoise& noise);

  int num_contacts() const { return m_; }
  int num_joints() const { return n_; }

  // Contact points in IMU frame B, row-major (m, 3).
  const ContactPointsMat& points() const { return y_; }
  const double* points_data() const { return y_.data(); }

  // Stacked contact Jacobians dy_i/dq in sensor joint order, shape (3m, n_joints).
  const Eigen::MatrixXd& jacobians() const { return J_all_; }

  // Stacked kinematic measurement covariance R_y, row-major (3m, 3m).
  const KinematicCovMat& covariance() const { return R_y_; }
  const double* covariance_data() const { return R_y_.data(); }

  // Returns the fixed-base placement of the IMU frame in the URDF root frame (with mounting_rpy_rad applied).
  // Valid when the IMU frame is rigidly attached to the URDF root link (parentJoint == 0).
  pinocchio::SE3 root_to_imu() const;
  bool imu_on_root() const;

 private:
  pinocchio::Model model_;
  pinocchio::Data data_;
  int m_ = 0;
  int n_ = 0;
  pinocchio::FrameIndex imu_id_ = 0;
  std::vector<pinocchio::FrameIndex> contact_ids_;
  std::vector<int> pin_of_sensor_;   // q_pin[i] = q_sensor[pin_of_sensor_[i]]
  std::vector<int> sensor_column_;   // sensor col of pinocchio v-index
  std::vector<std::vector<uint8_t>> off_path_;

  // Preallocated scratch buffers for zero-allocation compute()
  Eigen::VectorXd q_pin_;
  Eigen::Matrix<double, 6, Eigen::Dynamic> J_I_;
  Eigen::Matrix<double, 6, Eigen::Dynamic> J_C_;
  Eigen::Matrix<double, 3, Eigen::Dynamic> tmp_3n_;
  Eigen::Matrix<double, 3, Eigen::Dynamic> J_pin_;
  Eigen::MatrixXd J_all_;  // (3m, n)
  ContactPointsMat y_;
  KinematicCovMat R_y_;
};

// Helper: builds a Pinocchio model from URDF (optionally with free-flyer root) and applies imu.mounting_rpy_rad.
pinocchio::Model build_urdf_model(const RobotConfig& robot, bool free_flyer);

}  // namespace legged::online
