#include "legged/online/bloesch_ekf.hpp"

#include <cmath>

#include "legged/core/whiten.hpp"
#include "legged/lie/so3.hpp"

namespace legged::online {

BloeschEkf::BloeschEkf(const BloeschEkfSettings& settings)
    : settings_(settings),
      m_(settings.contacts),
      d_(kBase + 3 * settings.contacts + kBiases),
      gravity_(0.0, 0.0, -kGravityNorm) {}

bool BloeschEkf::start(const bloesch::State& x0, const MatD& P0) {
  if (P0.rows() != d_ || P0.cols() != d_ || !P0.allFinite()) return false;
  if (!x0.p.allFinite() || !x0.v.allFinite() || !x0.R.allFinite() || !x0.ba.allFinite() || !x0.bw.allFinite()) {
    return false;
  }
  for (int i = 0; i < m_; ++i) {
    if (!x0.c[i].allFinite()) return false;
    feet_star_[static_cast<std::size_t>(i)] = x0.c[i];
  }
  x_ = x0;
  prior_ = x0;
  P_ = P0;
  stance_prev_ = 0u;
  started_ = true;
  return true;
}

bool BloeschEkf::predict(const Vec3& a, const Vec3& w, double dt, unsigned stance_mask, const double* slip_scale) {
  if (!(std::isfinite(dt) && dt > 0.0) || !a.allFinite() || !w.allFinite()) return false;
  const double dt2 = dt * dt;
  const double dt3 = dt2 * dt;
  const double dt4 = dt3 * dt;
  const double dt5 = dt4 * dt;

  // Body-frame process noise Q_B evaluated at posterior x_
  const Vec3 w_hat = w - x_.bw;
  so3::Gammas g_q;
  g_q.set(w_hat, dt);

  const int ba_off = kBase + 3 * m_;
  const int bw_off = ba_off + 3;
  const double s_ba = settings_.noise.s2ba;
  const double s_bw = settings_.noise.s2bw;

  QB_.setZero(d_, d_);
  for (int ax = 0; ax < 3; ++ax) {
    const double sa = settings_.noise.s2a[ax];
    QB_(ax, ax) = (dt3 / 3.0) * sa + (dt5 / 20.0) * s_ba;
    const double pv = (dt2 / 2.0) * sa + (dt4 / 8.0) * s_ba;
    QB_(ax, 3 + ax) = pv;
    QB_(3 + ax, ax) = pv;
    QB_(3 + ax, 3 + ax) = dt * sa + (dt3 / 3.0) * s_ba;
    const double pba = -(dt3 / 6.0) * s_ba;
    QB_(ax, ba_off + ax) = pba;
    QB_(ba_off + ax, ax) = pba;
    const double vba = -(dt2 / 2.0) * s_ba;
    QB_(3 + ax, ba_off + ax) = vba;
    QB_(ba_off + ax, 3 + ax) = vba;
    QB_(ba_off + ax, ba_off + ax) = dt * s_ba;
    QB_(bw_off + ax, bw_off + ax) = dt * s_bw;
  }
  QB_.block<3, 3>(6, 6) = (dt * settings_.noise.s2w) * Mat3::Identity() + s_bw * (g_q.G3 + g_q.G3.transpose());
  const Mat3 Q_th_bw = -s_bw * g_q.G2.transpose();
  QB_.block<3, 3>(6, bw_off) = Q_th_bw;
  QB_.block<3, 3>(bw_off, 6) = Q_th_bw.transpose();

  for (int i = 0; i < m_; ++i) {
    const bool in_stance = ((stance_mask >> i) & 1u) != 0u;
    const double* dens = in_stance ? settings_.noise.stance : settings_.noise.swing;
    const double s = (in_stance && slip_scale) ? slip_scale[i] : 1.0;
    for (int ax = 0; ax < 3; ++ax) {
      const double var = dt * s * dens[ax];
      if (!(var > 0.0 && std::isfinite(var))) return false;
      QB_(kBase + 3 * i + ax, kBase + 3 * i + ax) = var;
    }
  }

  // Q_world = T Q_B T^T at posterior x_.R
  T_.setIdentity(d_, d_);
  T_.block<3, 3>(0, 0) = x_.R;
  T_.block<3, 3>(3, 3) = x_.R;
  for (int i = 0; i < m_; ++i) {
    T_.block<3, 3>(kBase + 3 * i, kBase + 3 * i) = x_.R;
  }
  tmpD_.noalias() = T_ * QB_;
  QW_.noalias() = tmpD_ * T_.transpose();

  // Propagate mean
  bloesch::State x_next = x_;
  const Vec3 acc_w = x_.R * (a - x_.ba) + gravity_;
  x_next.p = x_.p + dt * x_.v + 0.5 * dt2 * acc_w;
  x_next.v = x_.v + dt * acc_w;
  x_next.R.noalias() = x_.R * so3::exp(w_hat * dt);

  // Touchdown: lock foot linearization point at prior_.c[i]
  const unsigned touchdown = stance_mask & ~stance_prev_;
  for (int i = 0; i < m_; ++i) {
    if ((touchdown >> i) & 1u) {
      feet_star_[static_cast<std::size_t>(i)] = prior_.c[i];
    }
  }
  stance_prev_ = stance_mask;

  // F_constrained(prior_, x_next, dt)
  const Mat3& Rk = prior_.R;
  const Vec3 a_pos = Rk.transpose() * ((x_next.p - prior_.p - dt * prior_.v) / (0.5 * dt2) - gravity_);
  const Vec3 a_vel = Rk.transpose() * ((x_next.v - prior_.v) / dt - gravity_);
  Vec3 phi_star;
  if (!so3::log(Rk.transpose() * x_next.R, phi_star)) return false;
  const Vec3 w_star = phi_star / dt;
  so3::Gammas g_f;
  g_f.set(w_star, dt);

  F_.setIdentity(d_, d_);
  F_.block<3, 3>(0, 3) = dt * Mat3::Identity();
  F_.block<3, 3>(0, 6) = -0.5 * dt2 * Rk * so3::skew(a_pos);
  F_.block<3, 3>(0, ba_off) = -0.5 * dt2 * Rk;
  F_.block<3, 3>(3, 6) = -dt * Rk * so3::skew(a_vel);
  F_.block<3, 3>(3, ba_off) = -dt * Rk;
  F_.block<3, 3>(6, 6) = g_f.G0.transpose();
  F_.block<3, 3>(6, bw_off) = -g_f.G1.transpose();

  x_ = x_next;
  prior_ = x_next;
  tmpD_.noalias() = F_ * P_;
  P_.noalias() = tmpD_ * F_.transpose() + QW_;
  return P_.allFinite();
}

bool BloeschEkf::update(const double* y, const double* R_y, unsigned use_mask) {
  // Update moving contacts' linearization points to current prior
  for (int i = 0; i < m_; ++i) {
    if (!((stance_prev_ >> i) & 1u)) {
      feet_star_[static_cast<std::size_t>(i)] = prior_.c[i];
    }
  }

  int legs[kMaxContacts];
  int k = 0;
  for (int i = 0; i < m_; ++i) {
    if ((use_mask >> i) & 1u) {
      legs[k++] = i;
    }
  }
  if (k == 0) return true;

  const int n_meas = 3 * k;
  const int side = 3 * m_;
  const Mat3 R_BW_star = prior_.R.transpose();
  const Mat3 R_BW = x_.R.transpose();

  H_.setZero(n_meas, d_);
  nu_.resize(n_meas);
  for (int r = 0; r < k; ++r) {
    const int leg = legs[r];
    const Vec3 h_star = R_BW_star * (feet_star_[static_cast<std::size_t>(leg)] - prior_.p);
    H_.block<3, 3>(3 * r, 0) = -R_BW_star;
    H_.block<3, 3>(3 * r, 6) = so3::skew(h_star);
    H_.block<3, 3>(3 * r, kBase + 3 * leg) = R_BW_star;

    const Vec3 yi = Eigen::Map<const Vec3>(y + 3 * leg);
    const Vec3 h_curr = R_BW * (x_.c[leg] - x_.p);
    nu_.segment<3>(3 * r) = yi - h_curr;
  }

  R_sub_.resize(n_meas, n_meas);
  for (int r = 0; r < k; ++r) {
    for (int s = 0; s < k; ++s) {
      for (int rr = 0; rr < 3; ++rr) {
        for (int cc = 0; cc < 3; ++cc) {
          R_sub_(3 * r + rr, 3 * s + cc) = R_y[3 * legs[s] + cc + static_cast<std::size_t>(3 * legs[r] + rr) * side];
        }
      }
    }
  }

  HP_.noalias() = H_ * P_;
  S_.noalias() = HP_ * H_.transpose() + R_sub_;
  if (!S_.allFinite()) return false;
  Eigen::LLT<KinMat> llt(S_);
  if (llt.info() != Eigen::Success) return false;

  K_.noalias() = llt.solve(HP_).transpose();
  dx_.noalias() = K_ * nu_;

  // Boxplus
  x_.p += dx_.segment<3>(0);
  x_.v += dx_.segment<3>(3);
  x_.R = (x_.R * so3::exp(dx_.segment<3>(6))).eval();
  for (int i = 0; i < m_; ++i) {
    x_.c[i] += dx_.segment<3>(kBase + 3 * i);
  }
  const int ba_off = kBase + 3 * m_;
  x_.ba += dx_.segment<3>(ba_off);
  x_.bw += dx_.segment<3>(ba_off + 3);

  // Joseph form
  IKH_.setIdentity(d_, d_);
  IKH_.noalias() -= K_ * H_;
  tmpD_.noalias() = IKH_ * P_;
  P_.noalias() = tmpD_ * IKH_.transpose();
  tmpDK_.noalias() = K_ * R_sub_;
  P_.noalias() += tmpDK_ * K_.transpose();
  P_ = (0.5 * (P_ + P_.transpose())).eval();
  return P_.allFinite();
}

bool BloeschEkf::step(const bloesch::StepInput& in) {
  if (!started_) return false;
  const unsigned robot_mask = (1u << m_) - 1u;
  if ((in.use & ~robot_mask) || (in.has_interval && (in.stance & ~robot_mask))) return false;
  if (!readings_finite(in.y, in.R_y, m_, in.use)) return false;

  if (in.has_interval) {
    const Vec3 a = Eigen::Map<const Vec3>(in.a);
    const Vec3 w = Eigen::Map<const Vec3>(in.w);
    if (!predict(a, w, in.dt, in.stance, in.slip_scale)) return false;
  }
  return update(in.y, in.R_y, in.use);
}

}  // namespace legged::online
