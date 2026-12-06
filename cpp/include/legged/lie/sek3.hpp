/// The blocks of SE_{2+m}(3) a window's Jacobians read (lie/sek3.py; docs/contact_aided_ekf.md, Section 5.1):
///
///     Log X = (phi, J_l^-1(phi) t_i)
///     J_l(xi) = [[J_l(phi), 0], [C(phi, rho_i), J_l(phi)]]
///     J_l(xi)^-1: diagonal J_l^-1(phi), first block column K(phi, rho_i) = -J_l^-1(phi) C(phi, rho_i) J_l^-1(phi)
///     J_r(xi)^-1 = J_l(-xi)^-1: diagonal J_l^-1(phi)^T, first block column K(phi, rho_i)^T
///     C = 1/2 P_r + c_1 (P P_r + P_r P + P P_r P) + c_2 (P^2 P_r + P_r P^2 - 3 P P_r P) + c_3 (P P_r P^2 + P^2 P_r P)
///         P = [phi]x, P_r = [rho]x
///
/// With a = phi x rho, s = phi^T rho and [x]x [y]x = y x^T - (x^T y) I, so that P P_r P = -s P, the products reduce to
///
///     C = 1/2 P_r + c_1 (rho phi^T + phi rho^T - 2 s I - s P) + c_2 ([phi x a]x + s P) - 2 c_3 s (phi phi^T - th^2 I)
///
/// c_1, c_2, c_3 by their series below two radians, where they cancel catastrophically, and by closed forms above:
/// lie/sek3.py's eighteen terms, or five below th^2 = 1e-2, where the sixth is below rounding.
#pragma once

#include <cmath>

#include "legged/lie/so3.hpp"

namespace legged::sek3 {

inline constexpr double kCSeriesAngle = 2.0;  // lie/sek3.py C_SERIES_ANGLE
inline constexpr int kCSeriesTerms = 18;      // lie/sek3.py C_SERIES_TERMS
inline constexpr double kCShortSeries = 1e-2;  // th^2 below which five terms do

/// Evaluates:
///
///     c_1 = (th - sin th) / th^3
///     c_2 = (th^2 + 2 cos th - 2) / (2 th^4)
///     c_3 = (2 th - 3 sin th + th cos th) / (2 th^5)
///
/// Args:
///     - th2: the squared angle
///     - c1, c2, c3: the coefficients
inline void c_coefficients(double th2, double &c1, double &c2, double &c3) {
  if (th2 < kCShortSeries) {
    const double t = th2, t2 = t * t, t3 = t2 * t, t4 = t3 * t;
    c1 = 1.0 / 6.0 - t / 120.0 + t2 / 5040.0 - t3 / 362880.0 + t4 / 39916800.0;
    c2 = 1.0 / 24.0 - t / 720.0 + t2 / 40320.0 - t3 / 3628800.0 + t4 / 479001600.0;
    c3 = 1.0 / 120.0 - 2.0 * t / 5040.0 + 3.0 * t2 / 362880.0 - 4.0 * t3 / 39916800.0 + 5.0 * t4 / 6227020800.0;
    return;
  }
  if (th2 < kCSeriesAngle * kCSeriesAngle) {
    c1 = c2 = c3 = 0.0;
    double f3 = 1.0 / 6.0, f4 = 1.0 / 24.0, f5 = 1.0 / 120.0, p = 1.0;
    for (int j = 0; j < kCSeriesTerms; ++j) {
      c1 += p * f3;
      c2 += p * f4;
      c3 += p * (j + 1) * f5;
      f3 /= (2 * j + 4) * (2 * j + 5);
      f4 /= (2 * j + 5) * (2 * j + 6);
      f5 /= (2 * j + 6) * (2 * j + 7);
      p *= -th2;
    }
    return;
  }
  const double th = std::sqrt(th2), s = std::sin(th), c = std::cos(th), t2 = th2 * th2;
  c1 = (th - s) / (th2 * th);
  c2 = (th2 + 2.0 * c - 2.0) / (2.0 * t2);
  c3 = (2.0 * th - 3.0 * s + th * c) / (2.0 * t2 * th);
}

/// The blocks of J_l^-1(xi) that depend only on phi, for the columns of one residual.
struct JacobianAt {
  Mat3 Ji;                // J_l^-1(phi)
  Mat3 P;                 // [phi]x
  Vec3 phi;
  double th2, c1, c2, c3;

  /// Args:
  ///     - rotation: phi, angle below pi
  void set(const Vec3 &rotation) {
    phi = rotation;
    th2 = phi.squaredNorm();
    P = so3::skew(phi);
    Ji = Mat3::Identity() - 0.5 * P + so3::jr_inv_coefficient(th2) * (P * P);
    c_coefficients(th2, c1, c2, c3);
  }

  /// Returns C(phi, rho).
  Mat3 c_block(const Vec3 &rho) const {
    const double s = phi.dot(rho);
    const Vec3 a = phi.cross(rho), b = phi.cross(a);
    const Mat3 rp = rho * phi.transpose();
    Mat3 C = 0.5 * so3::skew(rho) + c1 * (rp + rp.transpose()) + ((c2 - c1) * s) * P + c2 * so3::skew(b);
    C.noalias() -= (2.0 * c3 * s) * (phi * phi.transpose());
    C.diagonal().array() += (2.0 * c3 * s * th2) - 2.0 * c1 * s;
    return C;
  }

  /// Returns K(phi, rho), the first block column of J_l^-1(xi).
  Mat3 k_block(const Vec3 &rho) const {
    const Mat3 CJ = c_block(rho) * Ji;
    Mat3 K;
    K.noalias() = -(Ji * CJ);
    return K;
  }
};

/// Returns C(phi, rho).
/// Args:
///     - phi: the rotation, rad
///     - rho: the translation part
inline Mat3 c_block(const Vec3 &phi, const Vec3 &rho) {
  JacobianAt at;
  at.set(phi);
  return at.c_block(rho);
}

}  // namespace legged::sek3
