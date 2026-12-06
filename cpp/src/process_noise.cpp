/// The transition's frozen weight and bias block: cpp/include/legged/models/process_noise.hpp.
#include "legged/models/process_noise.hpp"

#include <unsupported/Eigen/MatrixFunctions>

#include <algorithm>
#include <cmath>
#include <limits>

namespace legged::hartley {

namespace {

using Vector15 = Eigen::Array<double, 15, 1>;

/// Returns the scale of each coordinate (module comment).
/// Args:
///     - dt: the interval, s
///     - noise: the densities
Vector15 balance(double dt, const Noise &noise) {
  const double sa = std::max({noise.s2a[0], noise.s2a[1], noise.s2a[2]});
  const double d[5] = {std::sqrt(noise.s2w * dt), std::sqrt(sa * dt), std::sqrt(sa * dt * dt * dt / 3.0),
                       std::sqrt(noise.s2bw * dt), std::sqrt(noise.s2ba * dt)};
  Vector15 out;
  for (int b = 0; b < 5; ++b) out.segment<3>(3 * b).setConstant(d[b]);
  return out;
}

/// Returns A^L of the base and the biases.
/// Args:
///     - w_hat, a_hat: bias-corrected readings, B
Mat15 base_a(const Vec3 &w_hat, const Vec3 &a_hat) {
  Mat15 A = Mat15::Zero();
  const Mat3 W = so3::skew(w_hat), I = Mat3::Identity();
  A.block<3, 3>(0, 0) = -W;
  A.block<3, 3>(0, 9) = -I;
  A.block<3, 3>(3, 0) = -so3::skew(a_hat);
  A.block<3, 3>(3, 3) = -W;
  A.block<3, 3>(3, 12) = -I;
  A.block<3, 3>(6, 3) = I;
  A.block<3, 3>(6, 6) = -W;
  return A;
}

/// Returns Q_c of the base and the biases.
Mat15 density(const Noise &noise) {
  Mat15 Q = Mat15::Zero();
  for (int i = 0; i < 3; ++i) {
    Q(i, i) = noise.s2w;
    Q(3 + i, 3 + i) = noise.s2a[i];
    Q(9 + i, 9 + i) = noise.s2bw;
    Q(12 + i, 12 + i) = noise.s2ba;
  }
  return Q;
}

}  // namespace

void process_noise_exponential(const Vec3 &w_hat, const Vec3 &a_hat, double dt, const Noise &noise, Mat15 &Q) {
  const Vector15 d = balance(dt, noise);
  const Vector15 inverse = d.inverse();
  const Mat15 A = (inverse.matrix().asDiagonal() * base_a(w_hat, a_hat) * d.matrix().asDiagonal()).eval();
  const Mat15 Qs = (inverse.matrix().asDiagonal() * density(noise) * inverse.matrix().asDiagonal()).eval();
  Eigen::Matrix<double, 30, 30> M = Eigen::Matrix<double, 30, 30>::Zero();
  M.block<15, 15>(0, 0) = -A * dt;
  M.block<15, 15>(0, 15) = Qs * dt;
  M.block<15, 15>(15, 15) = A.transpose() * dt;
  if (!M.allFinite()) {
    Q.setConstant(std::numeric_limits<double>::quiet_NaN());
    return;
  }
  const Eigen::Matrix<double, 30, 30> E = M.exp();
  const Mat15 Phi = E.block<15, 15>(15, 15).transpose();
  const Mat15 scaled = Phi * E.block<15, 15>(0, 15);
  Q = d.matrix().asDiagonal() * (0.5 * (scaled + scaled.transpose())) * d.matrix().asDiagonal();
}

int process_noise(const Vec3 &w_hat, const Vec3 &a_hat, double dt, const Noise &noise, Mat15 &Q) {
  const double rate = w_hat.norm() * dt;
  if (!(rate < kSeriesRate)) {
    process_noise_exponential(w_hat, a_hat, dt, noise, Q);
    return 0;
  }
  const Vector15 inverse = balance(dt, noise).inverse();
  Mat15 X = density(noise), Y;
  Q = X * dt;
  const Mat3 W = so3::skew(w_hat), Ax = so3::skew(a_hat);
  double f = dt;
  int quiet = 0, n = 1;
  for (; n <= kSeriesTerms; ++n) {
    // Y = A^L X, on rows R, v, p; the bias rows of A^L are zero
    Y.middleRows<3>(0).noalias() = -W * X.middleRows<3>(0);
    Y.middleRows<3>(0) -= X.middleRows<3>(9);
    Y.middleRows<3>(3).noalias() = -Ax * X.middleRows<3>(0);
    Y.middleRows<3>(3).noalias() -= W * X.middleRows<3>(3);
    Y.middleRows<3>(3) -= X.middleRows<3>(12);
    Y.middleRows<3>(6).noalias() = -W * X.middleRows<3>(6);
    Y.middleRows<3>(6) += X.middleRows<3>(3);
    Y.bottomRows<6>().setZero();
    X = Y + Y.transpose();
    f *= dt / (n + 1);
    Q.noalias() += f * X;
    double largest = 0.0;
    for (int c = 0; c < 15; ++c)
      for (int r = 0; r <= c; ++r) largest = std::max(largest, std::abs(X(r, c)) * inverse[r] * inverse[c]);
    quiet = f * largest < kSeriesStop ? quiet + 1 : 0;
    if (quiet == 2) break;
  }
  if (quiet < 2) {
    process_noise_exponential(w_hat, a_hat, dt, noise, Q);
    return 0;
  }
  return n;
}

void BiasBlock::set(const Vec3 &w_hat, const Vec3 &a_hat, double dt, const so3::Gammas &gammas) {
  const Mat3 G0T = gammas.G0.transpose();
  const double rate = w_hat.norm() * dt;
  if (!(rate < kSeriesRate)) {
    const Mat15 Adt = base_a(w_hat, a_hat) * dt;
    if (!Adt.allFinite()) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      Rw.setConstant(nan);
      vw.setConstant(nan);
      va.setConstant(nan);
      pw.setConstant(nan);
      pa.setConstant(nan);
      return;
    }
    const Mat15 E = Adt.exp();
    Rw = E.block<3, 3>(0, 9);
    vw = E.block<3, 3>(3, 9);
    va = E.block<3, 3>(3, 12);
    pw = E.block<3, 3>(6, 9);
    pa = E.block<3, 3>(6, 12);
    return;
  }
  const int K = rate < kBiasCuts[0] ? kBiasTerms[0]
                : rate < kBiasCuts[1] ? kBiasTerms[1]
                : rate < kBiasCuts[2] ? kBiasTerms[2]
                : rate < kBiasCuts[3] ? kBiasTerms[3]
                                      : kBiasTerms[4];
  const Mat3 W = so3::skew(w_hat);
  Vec3 Wa[kBiasLongest + 1];
  Mat3 Wj[kBiasLongest + 1];
  Wa[0] = a_hat;
  Wj[0].setIdentity();
  for (int n = 1; n <= K; ++n) {
    Wa[n] = w_hat.cross(Wa[n - 1]);
    Wj[n].noalias() = Wj[n - 1] * W;
  }
  double inverse_factorial[kBiasLongest + 2];
  inverse_factorial[0] = 1.0;
  for (int n = 1; n < kBiasLongest + 2; ++n) inverse_factorial[n] = inverse_factorial[n - 1] / n;
  Mat3 P1 = Mat3::Zero(), P2 = Mat3::Zero();
  double power = dt * dt;
  for (int n = 0; n <= K; ++n) {
    Mat3 S = Mat3::Zero();
    for (int i = 0; i <= n; ++i)
      S.noalias() += (inverse_factorial[i] * inverse_factorial[n - i + 1]) * (so3::skew(Wa[i]) * Wj[n - i]);
    P1 += (power / (n + 2)) * S;
    P2 += (power * dt / ((n + 2) * (n + 3))) * S;
    power *= dt;
  }
  Rw.noalias() = -(G0T * gammas.G1);
  va = Rw;
  vw.noalias() = G0T * P1;
  pw.noalias() = G0T * P2;
  pa.noalias() = -(G0T * gammas.G2);
}

}  // namespace legged::hartley
