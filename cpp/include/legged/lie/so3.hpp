/// Rotation-vector maps of SO(3) and the integrated rotation matrices (lie/so3.py; docs/contact_aided_ekf.md,
/// Sections 1 and 9), with its switches:
///
///     Exp(phi) = I + (sin th / th) [phi]x + ((1 - cos th) / th^2) [phi]x^2      th = |phi|
///     J_l(phi) = J_r(-phi) = J_r(phi)^T
///     J_r(phi)^-1 = I + 1/2 [phi]x + (1 / th^2 - (1 + cos th) / (2 th sin th)) [phi]x^2
///     Gamma_n(w, dt) = sum_m dt^(m+n) / (m+n)! [w]x^m
///         = dt^n (I / n! + a_n K + b_n K^2)      K = [w dt]x
///
/// Taylor below th = 1e-4 for Exp, Log and the Jacobians, and below th = 0.1 for Gamma_n, its powers of K summed by
/// K^(2l+1) = (-th^2)^l K and K^(2l+2) = (-th^2)^l K^2: five of each, K^1 to K^10, one above lie/so3.py's K^9, and the
/// next term is below rounding. Log returns false within 1e-6 of pi, where the Python raises.
#pragma once

#include <cmath>

#include "legged/config.hpp"

namespace legged::so3 {

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kSmallAngle = 1e-4;       // lie/so3.py SMALL_ANGLE
inline constexpr double kGammaSeriesAngle = 0.1;  // lie/so3.py GAMMA_SERIES_ANGLE
inline constexpr double kLogPiMargin = 1e-6;      // lie/so3.py LOG_PI_MARGIN

/// Returns [w]x, so that skew(a) b = a x b.
inline Mat3 skew(const Vec3 &w) {
  Mat3 S;
  S << 0.0, -w[2], w[1], w[2], 0.0, -w[0], -w[1], w[0], 0.0;
  return S;
}

/// Returns (1 - cos th) / th^2 in the half-angle form; 1 - cos th itself loses digits at small angles.
inline double one_minus_cos_over_th2(double th) {
  const double s = std::sin(0.5 * th) / (0.5 * th);
  return 0.5 * s * s;
}

/// Returns Exp(phi).
/// Args:
///     - phi: rotation vector, rad
/// Returns:
///     - rotation matrix
inline Mat3 exp(const Vec3 &phi) {
  const double th2 = phi.squaredNorm();
  double a, b;
  if (th2 < kSmallAngle * kSmallAngle) {
    a = 1.0 - th2 / 6.0;
    b = 0.5 - th2 / 24.0;
  } else {
    const double th = std::sqrt(th2);
    a = std::sin(th) / th;
    b = one_minus_cos_over_th2(th);
  }
  const Mat3 K = skew(phi);
  return Mat3::Identity() + a * K + b * (K * K);
}

/// Evaluates Log(R), the principal rotation vector: the angle from atan2 of the skew part and the trace.
/// Args:
///     - R: rotation matrix
///     - phi: the rotation vector, rad
/// Returns:
///     - false within kLogPiMargin of pi, or on input that is not finite; phi is then not set
inline bool log(const Mat3 &R, Vec3 &phi) {
  if (!R.allFinite()) return false;
  const Vec3 v(0.5 * (R(2, 1) - R(1, 2)), 0.5 * (R(0, 2) - R(2, 0)), 0.5 * (R(1, 0) - R(0, 1)));
  const double s = v.norm(), c = 0.5 * (R.trace() - 1.0), th = std::atan2(s, c);
  if (!(th <= kPi - kLogPiMargin)) return false;
  Vec3 out;
  if (s < kSmallAngle && c > 0.0) {
    out = (1.0 + s * s / 6.0) * v;  // th / sin th = 1 + th^2 / 6 + ..., th^2 ~ s^2 to this order
  } else {
    if (!(s > 0.0)) return false;
    out = (th / s) * v;
  }
  if (!out.allFinite()) return false;
  phi = out;
  return true;
}

/// Returns J_r(phi) = I - ((1 - cos th) / th^2) [phi]x + ((th - sin th) / th^3) [phi]x^2.
inline Mat3 jr(const Vec3 &phi) {
  const double th2 = phi.squaredNorm();
  double a, b;
  if (th2 < kSmallAngle * kSmallAngle) {
    a = 0.5 - th2 / 24.0;
    b = 1.0 / 6.0 - th2 / 120.0;
  } else {
    const double th = std::sqrt(th2);
    a = one_minus_cos_over_th2(th);
    b = (th - std::sin(th)) / (th2 * th);
  }
  const Mat3 K = skew(phi);
  return Mat3::Identity() - a * K + b * (K * K);
}

/// Returns the coefficient of [phi]x^2 in J_r(phi)^-1, 1 / th^2 - (1 + cos th) / (2 th sin th).
inline double jr_inv_coefficient(double th2) {
  if (th2 < kSmallAngle * kSmallAngle) return 1.0 / 12.0 + th2 / 720.0;
  const double th = std::sqrt(th2);
  return 1.0 / th2 - (1.0 + std::cos(th)) / (2.0 * th * std::sin(th));
}

/// Returns J_l(phi)^-1 = J_r(-phi)^-1 = I - 1/2 [phi]x + c [phi]x^2, angle below pi.
inline Mat3 jl_inv(const Vec3 &phi) {
  const Mat3 K = skew(phi);
  return Mat3::Identity() - 0.5 * K + jr_inv_coefficient(phi.squaredNorm()) * (K * K);
}

/// The integrated rotation matrices of one interval.
struct Gammas {
  Mat3 G0, G1, G2, G3;

  /// Sets Gamma_0, ..., Gamma_3.
  /// Args:
  ///     - w: angular rate, rad/s
  ///     - dt: interval, s
  void set(const Vec3 &w, double dt) {
    const Vec3 phi = w * dt;
    const double t = phi.squaredNorm();
    double a[4], b[4];
    if (t < kGammaSeriesAngle * kGammaSeriesAngle) {
      // a_n = sum_l (-t)^l / (2 l + 1 + n)!, b_n = sum_l (-t)^l / (2 l + 2 + n)!
      const double t2 = t * t, t3 = t2 * t, t4 = t3 * t;
      a[0] = 1.0 - t / 6.0 + t2 / 120.0 - t3 / 5040.0 + t4 / 362880.0;
      b[0] = 0.5 - t / 24.0 + t2 / 720.0 - t3 / 40320.0 + t4 / 3628800.0;
      a[1] = b[0];
      b[1] = 1.0 / 6.0 - t / 120.0 + t2 / 5040.0 - t3 / 362880.0 + t4 / 39916800.0;
      a[2] = b[1];
      b[2] = 1.0 / 24.0 - t / 720.0 + t2 / 40320.0 - t3 / 3628800.0 + t4 / 479001600.0;
      a[3] = b[2];
      b[3] = 1.0 / 120.0 - t / 5040.0 + t2 / 362880.0 - t3 / 39916800.0 + t4 / 6227020800.0;
    } else {
      const double th = std::sqrt(t), s = std::sin(th), c = std::cos(th);
      a[0] = s / th;
      b[0] = (1.0 - c) / t;
      a[1] = b[0];
      b[1] = (th - s) / (t * th);
      a[2] = b[1];
      b[2] = (0.5 * t + c - 1.0) / (t * t);
      a[3] = b[2];
      b[3] = (t * th / 6.0 - th + s) / (t * t * th);
    }
    const Mat3 K = skew(phi), K2 = K * K, I = Mat3::Identity();
    G0 = I + a[0] * K + b[0] * K2;
    G1 = dt * (I + a[1] * K + b[1] * K2);
    G2 = dt * dt * (0.5 * I + a[2] * K + b[2] * K2);
    G3 = dt * dt * dt * (I / 6.0 + a[3] * K + b[3] * K2);
  }
};

}  // namespace legged::so3
