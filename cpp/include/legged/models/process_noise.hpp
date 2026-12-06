/// The transition's frozen weight and bias block of Hartley's model (models/hartley/process.py;
/// docs/contact_aided_ekf.md, Sections 5.5 and 5.6):
///
///     Q^L = int_0^dt e^(A^L s) Q_c e^(A^L s)^T ds = sum_(n >= 0) dt^(n+1) / (n+1)! L^n[Q_c]
///         L[X] = A^L X + X A^L^T
///     B = the bias block of e^(A^L dt) on the base rows
///       = [[-G0^T G1, 0], [G0^T Psi_1, -G0^T G1], [G0^T Psi_2, -G0^T G2]]
///     Psi_1 = sum_(i,j) dt^(i+j+2) / ((i+j+2) i! (j+1)!) [W^i a]x W^j
///     Psi_2 = sum_(i,j) dt^(i+j+3) / ((i+j+2) (i+j+3) i! (j+1)!) [W^i a]x W^j      W = [w]x
///
/// The series of Q^L runs until two terms are below 1e-17 in coordinates scaled by each block's leading standard
/// deviation (sigma_w sqrt(dt), sigma_a sqrt(dt), sigma_a sqrt(dt^3/3), sigma_bw sqrt(dt), sigma_ba sqrt(dt)), so that
/// every block stops at its own rounding, whose magnitudes span 1e-20 to 1e-5; from |w| dt = 1 up, and if it has not
/// settled in kSeriesTerms, Van Loan's exponential, in the same coordinates (models/hartley/process.py
/// base_transition). Psi's series stops at i + j <= kBiasTerms below |w| dt = kBiasCuts, then 1, and above 1 takes the
/// exponential. The next term over the block at the top of each cut measures at most 8e-15, 2.4e-14, 3.8e-14, 6e-16,
/// 1e-18, recorded in tests/inference/gn/test_blocks.py: the first three above rounding and below the plan's 1e-12.
#pragma once

#include "legged/lie/so3.hpp"

namespace legged::hartley {

inline constexpr double kSeriesRate = 1.0;     // |w| dt above which neither series is used
inline constexpr double kSeriesStop = 1e-17;   // of a term, scaled, against a Q^L whose scaled entries are about 1
inline constexpr int kSeriesTerms = 40;        // the most terms of Q^L's series
inline constexpr double kBiasCuts[] = {0.005, 0.02, 0.05, 0.1};  // |w| dt
inline constexpr int kBiasTerms[] = {4, 5, 6, 8, 18};            // the last up to kSeriesRate; CAEKF's prototype's
inline constexpr int kBiasLongest = kBiasTerms[4];

/// The noise densities of one robot (models/sensors.py ImuNoise, SlipNoise), in Hartley's use.
struct Noise {
  double s2a[3];  // accelerometer, body frame, m^2/s^3
  double s2w;     // gyro, rad^2/s
  double s2bw;    // gyro bias random walk, rad^2/s^3
  double s2ba;    // accelerometer bias random walk, m^2/s^5
  double s2c;     // stance slip, isotropic, m^2/s
};

/// Returns Q^L of the base and the biases, order (R, v, p, b_w, b_a).
/// Args:
///     - w_hat, a_hat: bias-corrected readings, B, rad/s and m/s^2
///     - dt: interval, s
///     - noise: the densities
///     - Q: symmetric
/// Returns:
///     - the series' terms, 0 where the exponential was used
int process_noise(const Vec3 &w_hat, const Vec3 &a_hat, double dt, const Noise &noise, Mat15 &Q);

/// Returns Q^L by Van Loan's exponential (the fallback of process_noise).
/// Args:
///     - w_hat, a_hat, dt, noise: as in process_noise
///     - Q: symmetric
void process_noise_exponential(const Vec3 &w_hat, const Vec3 &a_hat, double dt, const Noise &noise, Mat15 &Q);

/// The bias block B at one bias.
struct BiasBlock {
  Mat3 Rw, vw, va, pw, pa;  // B[R, b_w], B[v, b_w], B[v, b_a], B[p, b_w], B[p, b_a]

  /// Args:
  ///     - w_hat, a_hat: bias-corrected readings, B, rad/s and m/s^2
  ///     - dt: interval, s
  ///     - gammas: Gamma_n(w_hat, dt)
  void set(const Vec3 &w_hat, const Vec3 &a_hat, double dt, const so3::Gammas &gammas);
};

}  // namespace legged::hartley
