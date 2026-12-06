#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Dense>

#include "legged/config.hpp"
#include "legged/models/hartley.hpp"
#include "legged/models/process_noise.hpp"

namespace legged::online {

struct HartleyInEkfSettings {
  int contacts = 0;
  double recentre_radius_m = 30.0;
  hartley::Noise noise{};
};

// Pure C++17 Contact-Aided Right-Invariant EKF (Hartley et al., RSS 2018 / IJRR 2020),
// matching src/legged_estimation/estimators/hartley_inekf.py in relative coordinates.
// All matrices use compile-time max sizes (kMaxDim / kMaxKinematics) -> ZERO heap allocations in step().
class HartleyInEkf {
 public:
  explicit HartleyInEkf(const HartleyInEkfSettings& settings);

  // Sets the initial prior (x0 must have 0 contacts; P0 is 15x15 in (R, v, p, b_w, b_a)).
  bool start(const hartley::State& x0, const Mat15& P0);

  // Steps the filter: predict (if has_interval), correct, remove, add, symmetrize, recentre.
  bool step(const hartley::StepInput& in);

  // Newest state in the working frame (add origin() to p and c[i] for world frame).
  const hartley::State& state() const { return x_; }
  const Vec3& origin() const { return origin_; }

  // Copies world-frame covariance P (dim x dim) into out.
  void covariance_world(MatD& P_out) const;

  // Copies working-frame covariance P (dim x dim) into out.
  void covariance_working(MatD& P_out) const;

 private:
  using KinMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxKinematics, kMaxKinematics>;
  using KinVec = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxKinematics, 1>;
  using MatKD = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxKinematics, kMaxDim>;
  using MatDK = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxDim, kMaxKinematics>;

  bool predict(const Vec3& a, const Vec3& w, double dt, const double* slip_scale);
  bool correct(const double* y, const double* R_y, unsigned correct_mask, unsigned add_mask);
  void remove_contacts(unsigned remove_mask);
  void add_contacts(const double* y, const double* R_y, unsigned add_mask);
  void recentre();

  static void to_relative(MatD& P, int m);
  static void from_relative(const MatD& Pr, int m, MatD& P_out);

  HartleyInEkfSettings settings_;
  Vec3 gravity_;
  hartley::State x_;
  MatD Pr_;  // covariance in relative coordinates zeta_c = xi_c - xi_p
  Vec3 origin_ = Vec3::Zero();
  bool started_ = false;

  // Scratch matrices (all stack/inline max capacity -> zero heap allocations)
  MatD Phi_, QL_, T1_, Qk_, tmpD_, IKH_, F_aug_, P_new_;
  MatKD Hm_, HP_;
  MatDK K_, tmpDK_;
  KinMat N_, S_;
  KinVec z_;
  VecD dz_, dx_;
  Eigen::Matrix<double, Eigen::Dynamic, 3, 0, kMaxDim, 3> G_aug_;
};

}  // namespace legged::online
