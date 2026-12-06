/// Whitening a covariance (problems/whitening.py): W = L^-1 with S = L L^T, lower triangular, S never inverted. The
/// kinematic measurements' is joint: R_y of the contacts a sample uses, read out of the 3M x 3M matrix of all of them
/// (models/sensors.py kinematic_covariance; docs/contact_aided_mhe.md, The stacked residual).
#pragma once

#include <cmath>
#include <cstdint>

#include "legged/config.hpp"

namespace legged {

using KinematicMatrix = Eigen::Matrix<double, kMaxKinematics, kMaxKinematics>;

/// Returns whether what a step reads of its measurements is finite: the points of the contacts it measures and their
/// blocks of the covariance. LLT would pass a NaN.
/// Args:
///     - y: all M contacts' points, shape (M, 3), row-major
///     - R_y: the covariance of all M contacts, shape (3M, 3M), row-major
///     - contacts: M
///     - read: the contacts it measures, by bit
inline bool readings_finite(const double *y, const double *R_y, int contacts, unsigned read) {
  const int side = 3 * contacts;
  for (int a = 0; a < contacts; ++a) {
    if (!(read >> a & 1u)) continue;
    for (int r = 0; r < 3; ++r) {
      if (!std::isfinite(y[3 * a + r])) return false;
      for (int b = 0; b < contacts; ++b) {
        if (!(read >> b & 1u)) continue;
        for (int c = 0; c < 3; ++c)
          if (!std::isfinite(R_y[3 * b + c + static_cast<size_t>(3 * a + r) * side])) return false;
      }
    }
  }
  return true;
}

/// Whitens the stacked measurements of some contacts.
/// Args:
///     - R_y: the covariance of all M contacts, shape (3M, 3M), row-major
///     - contacts: M
///     - legs: the contacts used, ascending
///     - k: how many
///     - W: its leading (3k, 3k) block, lower triangular
///     - coupled: an off-diagonal block is not zero
/// Returns:
///     - false: not positive definite
inline bool joint_whitener(const double *R_y, int contacts, const std::int8_t *legs, int k, KinematicMatrix &W,
                           bool &coupled) {
  coupled = false;
  if (!k) return true;
  const int n = 3 * k, side = 3 * contacts;
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxKinematics, kMaxKinematics> S(n, n);
  for (int bc = 0; bc < k; ++bc)
    for (int br = 0; br < k; ++br)
      for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r)
          S(3 * br + r, 3 * bc + c) = R_y[3 * legs[bc] + c + static_cast<size_t>(3 * legs[br] + r) * side];
  Eigen::LLT<decltype(S)> llt(S);
  if (llt.info() != Eigen::Success) return false;
  W.topLeftCorner(n, n).setIdentity();
  llt.matrixL().solveInPlace(W.topLeftCorner(n, n));
  for (int bc = 0; bc < k; ++bc)
    for (int br = bc + 1; br < k; ++br)
      if (!W.block<3, 3>(3 * br, 3 * bc).isZero(0.0)) coupled = true;
  return true;
}

}  // namespace legged
