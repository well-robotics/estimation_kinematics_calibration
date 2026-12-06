#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <array>

#include "legged/config.hpp"
#include "legged/models/bloesch.hpp"

namespace legged::online {

struct BloeschEkfSettings {
  int contacts = 0;
  bloesch::Noise noise{};
};

// Pure C++17 Observability-Constrained Contact-Aided EKF (Bloesch et al., RSS 2012),
// matching src/legged_estimation/estimators/bloesch_ekf.py.
// All matrices use compile-time max sizes (kMaxDim / kMaxKinematics) -> ZERO heap allocations in step().
class BloeschEkf {
 public:
  explicit BloeschEkf(const BloeschEkfSettings& settings);

  bool start(const bloesch::State& x0, const MatD& P0);
  bool step(const bloesch::StepInput& in);

  const bloesch::State& state() const { return x_; }
  const MatD& covariance() const { return P_; }

 private:
  using KinMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxKinematics, kMaxKinematics>;
  using KinVec = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxKinematics, 1>;
  using MatKD = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxKinematics, kMaxDim>;
  using MatDK = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxDim, kMaxKinematics>;

  bool predict(const Vec3& a, const Vec3& w, double dt, unsigned stance_mask, const double* slip_scale);
  bool update(const double* y, const double* R_y, unsigned use_mask);

  BloeschEkfSettings settings_;
  int m_ = 0;
  int d_ = 15;
  Vec3 gravity_;
  bloesch::State x_;
  bloesch::State prior_;
  std::array<Vec3, kMaxContacts> feet_star_{};
  unsigned stance_prev_ = 0u;
  MatD P_;
  bool started_ = false;

  // Scratch matrices (compile-time max size -> zero heap allocations)
  MatD F_, QB_, T_, QW_, tmpD_, IKH_;
  MatKD H_, HP_;
  MatDK K_, tmpDK_;
  KinMat R_sub_, S_;
  KinVec nu_;
  VecD dx_;
};

}  // namespace legged::online
