#include "legged/online/hartley_inekf.hpp"

#include <cmath>

#include "legged/core/whiten.hpp"
#include "legged/lie/so3.hpp"

namespace legged::online {

HartleyInEkf::HartleyInEkf(const HartleyInEkfSettings& settings)
    : settings_(settings), gravity_(0.0, 0.0, -kGravityNorm) {}

void HartleyInEkf::to_relative(MatD& P, int m) {
  for (int j = 0; j < m; ++j) {
    P.middleRows<3>(kBase + 3 * j) -= P.middleRows<3>(6);
  }
  for (int j = 0; j < m; ++j) {
    P.middleCols<3>(kBase + 3 * j) -= P.middleCols<3>(6);
  }
}

void HartleyInEkf::from_relative(const MatD& Pr, int m, MatD& P_out) {
  P_out = Pr;
  for (int j = 0; j < m; ++j) {
    P_out.middleRows<3>(kBase + 3 * j) += P_out.middleRows<3>(6);
  }
  for (int j = 0; j < m; ++j) {
    P_out.middleCols<3>(kBase + 3 * j) += P_out.middleCols<3>(6);
  }
  P_out = (0.5 * (P_out + P_out.transpose())).eval();
}

bool HartleyInEkf::start(const hartley::State& x0, const Mat15& P0) {
  if (x0.m != 0) return false;
  if (!x0.R.allFinite() || !x0.v.allFinite() || !x0.p.allFinite() || !x0.bw.allFinite() || !x0.ba.allFinite() ||
      !P0.allFinite()) {
    return false;
  }
  x_ = x0;
  origin_.setZero();
  Pr_ = P0;
  started_ = true;
  recentre();
  return true;
}

void HartleyInEkf::recentre() {
  if (x_.p.squaredNorm() <= settings_.recentre_radius_m * settings_.recentre_radius_m) {
    return;
  }
  const Vec3 t = -x_.p;
  const int d = x_.dim();
  T1_.setIdentity(d, d);
  T1_.block<3, 3>(6, 0) = so3::skew(t);  // Ad_G in relative coordinates: contact rows stay unchanged
  x_.p += t;
  for (int j = 0; j < x_.m; ++j) {
    x_.c[j] += t;
  }
  origin_ -= t;
  tmpD_.noalias() = T1_ * Pr_;
  Pr_.noalias() = tmpD_ * T1_.transpose();
  Pr_ = (0.5 * (Pr_ + Pr_.transpose())).eval();
}

bool HartleyInEkf::predict(const Vec3& a, const Vec3& w, double dt, const double* slip_scale) {
  if (!(std::isfinite(dt) && dt > 0.0) || !a.allFinite() || !w.allFinite()) {
    return false;
  }
  const Vec3 w_hat = w - x_.bw;
  const Vec3 a_hat = a - x_.ba;
  so3::Gammas g;
  g.set(w_hat, dt);

  hartley::State x_next = x_;
  x_next.R.noalias() = x_.R * g.G0;
  x_next.v = x_.v + x_.R * (g.G1 * a_hat) + gravity_ * dt;
  x_next.p = x_.p + dt * x_.v + x_.R * (g.G2 * a_hat) + 0.5 * dt * dt * gravity_;

  const int m = x_.m;
  const int d = x_.dim();
  const int ib = x_.biases();

  // Exact world-frame transition Phi = [[Phi_g, Ad(x_next) * B], [0, I_6]]
  Phi_.setIdentity(d, d);
  const Mat3 G_skew = so3::skew(gravity_);
  Phi_.block<3, 3>(3, 0) = G_skew * dt;
  Phi_.block<3, 3>(6, 0) = (0.5 * dt * dt) * G_skew;
  Phi_.block<3, 3>(6, 3) = dt * Mat3::Identity();

  hartley::BiasBlock B;
  B.set(w_hat, a_hat, dt, g);
  const Mat3 RRw = x_next.R * B.Rw;
  Phi_.block<3, 3>(0, ib) = RRw;
  Phi_.block<3, 3>(3, ib) = so3::skew(x_next.v) * RRw + x_next.R * B.vw;
  Phi_.block<3, 3>(3, ib + 3) = x_next.R * B.va;
  Phi_.block<3, 3>(6, ib) = so3::skew(x_next.p) * RRw + x_next.R * B.pw;
  Phi_.block<3, 3>(6, ib + 3) = x_next.R * B.pa;
  for (int j = 0; j < m; ++j) {
    Phi_.block<3, 3>(kBase + 3 * j, ib) = so3::skew(x_next.c[j]) * RRw;
  }

  // relative_transition(Phi, m)
  for (int j = 0; j < m; ++j) {
    Phi_.middleRows<3>(kBase + 3 * j) -= Phi_.middleRows<3>(6);
  }
  Phi_.middleCols<3>(6).setZero();
  Phi_.block<3, 3>(6, 6).setIdentity();

  // Body-frame process noise Q^L
  Mat15 Q15;
  hartley::process_noise(w_hat, a_hat, dt, settings_.noise, Q15);
  if (!Q15.allFinite()) return false;

  QL_.setZero(d, d);
  QL_.block<9, 9>(0, 0) = Q15.block<9, 9>(0, 0);
  QL_.block<9, 6>(0, ib) = Q15.block<9, 6>(0, 9);
  QL_.block<6, 9>(ib, 0) = Q15.block<6, 9>(9, 0);
  QL_.block<6, 6>(ib, ib) = Q15.block<6, 6>(9, 9);
  for (int j = 0; j < m; ++j) {
    const double s = slip_scale ? slip_scale[x_.legs[j]] : 1.0;
    const double var = s * settings_.noise.s2c * dt;
    if (!(var > 0.0 && std::isfinite(var))) return false;
    QL_.block<3, 3>(kBase + 3 * j, kBase + 3 * j) = var * Mat3::Identity();
  }

  // T1 = blockdiag(Ad(x_next), I_6)
  T1_.setIdentity(d, d);
  T1_.block<3, 3>(0, 0) = x_next.R;
  T1_.block<3, 3>(3, 0) = so3::skew(x_next.v) * x_next.R;
  T1_.block<3, 3>(3, 3) = x_next.R;
  T1_.block<3, 3>(6, 0) = so3::skew(x_next.p) * x_next.R;
  T1_.block<3, 3>(6, 6) = x_next.R;
  for (int j = 0; j < m; ++j) {
    const int r = kBase + 3 * j;
    T1_.block<3, 3>(r, 0) = so3::skew(x_next.c[j]) * x_next.R;
    T1_.block<3, 3>(r, r) = x_next.R;
  }

  tmpD_.noalias() = T1_ * QL_;
  Qk_.noalias() = tmpD_ * T1_.transpose();
  to_relative(Qk_, m);

  tmpD_.noalias() = Phi_ * Pr_;
  Pr_.noalias() = tmpD_ * Phi_.transpose() + Qk_;
  x_ = x_next;
  return Pr_.allFinite();
}

bool HartleyInEkf::correct(const double* y, const double* R_y, unsigned correct_mask, unsigned add_mask) {
  const int M = settings_.contacts;
  const int side = 3 * M;

  // Verify added contacts are uncorrelated with every other contact used in this step (disjoint chains).
  if (add_mask != 0u) {
    const unsigned used_mask = correct_mask | add_mask;
    for (int a = 0; a < M; ++a) {
      if (!((add_mask >> a) & 1u)) continue;
      for (int b = 0; b < M; ++b) {
        if (b == a || !((used_mask >> b) & 1u)) continue;
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c) {
            if (R_y[3 * b + c + static_cast<std::size_t>(3 * a + r) * side] != 0.0) {
              return false;
            }
          }
        }
      }
    }
  }

  int legs[kMaxContacts];
  int k = 0;
  for (int i = 0; i < M; ++i) {
    if ((correct_mask >> i) & 1u) {
      legs[k++] = i;
    }
  }
  if (k == 0) return true;

  const int d = x_.dim();
  const int n_meas = 3 * k;
  const Mat3& R = x_.R;

  Hm_.setZero(n_meas, d);
  z_.resize(n_meas);
  for (int r = 0; r < k; ++r) {
    const int leg = legs[r];
    const int col = x_.column_of(leg);
    if (col < 0) return false;
    Hm_.block<3, 3>(3 * r, kBase + 3 * col).setIdentity();
    const Vec3 yi = Eigen::Map<const Vec3>(y + 3 * leg);
    z_.segment<3>(3 * r) = R * yi - (x_.c[col] - x_.p);
  }

  N_.setZero(n_meas, n_meas);
  for (int r = 0; r < k; ++r) {
    for (int s = 0; s < k; ++s) {
      Mat3 blk;
      for (int rr = 0; rr < 3; ++rr) {
        for (int cc = 0; cc < 3; ++cc) {
          blk(rr, cc) = R_y[3 * legs[s] + cc + static_cast<std::size_t>(3 * legs[r] + rr) * side];
        }
      }
      if (r == s || !blk.isZero(0.0)) {
        N_.block<3, 3>(3 * r, 3 * s) = R * blk * R.transpose();
      }
    }
  }

  HP_.noalias() = Hm_ * Pr_;
  S_.noalias() = HP_ * Hm_.transpose() + N_;
  if (!S_.allFinite()) return false;
  Eigen::LLT<KinMat> llt(S_);
  if (llt.info() != Eigen::Success) return false;

  // K = P H^T S^-1 = (S^-1 (H P))^T
  K_.noalias() = llt.solve(HP_).transpose();
  dz_.noalias() = K_ * z_;

  // Apply correction in relative coordinates on the left: x = Exp(dx) x
  dx_ = dz_;
  for (int j = 0; j < x_.m; ++j) {
    dx_.segment<3>(kBase + 3 * j) += dz_.segment<3>(6);
  }
  const Vec3 phi = dx_.head<3>();
  const Mat3 E = so3::exp(phi);
  const Mat3 Jl = so3::jr(-phi);
  x_.R = (E * x_.R).eval();
  x_.v = E * x_.v + Jl * dx_.segment<3>(3);
  x_.p = E * x_.p + Jl * dx_.segment<3>(6);
  for (int j = 0; j < x_.m; ++j) {
    x_.c[j] = E * x_.c[j] + Jl * dx_.segment<3>(kBase + 3 * j);
  }
  const int ib = x_.biases();
  x_.bw += dx_.segment<3>(ib);
  x_.ba += dx_.segment<3>(ib + 3);

  // Joseph form covariance update
  IKH_.setIdentity(d, d);
  IKH_.noalias() -= K_ * Hm_;
  tmpD_.noalias() = IKH_ * Pr_;
  Pr_.noalias() = tmpD_ * IKH_.transpose();
  tmpDK_.noalias() = K_ * N_;
  Pr_.noalias() += tmpDK_ * K_.transpose();
  Pr_ = (0.5 * (Pr_ + Pr_.transpose())).eval();
  return Pr_.allFinite();
}

void HartleyInEkf::remove_contacts(unsigned remove_mask) {
  if (remove_mask == 0u) return;
  int keep_idx[kMaxDim];
  int nk = 0;
  for (int r = 0; r < kBase; ++r) keep_idx[nk++] = r;
  int new_m = 0;
  hartley::State x_new = x_;
  for (int j = 0; j < x_.m; ++j) {
    if (!((remove_mask >> x_.legs[j]) & 1u)) {
      for (int r = 0; r < 3; ++r) keep_idx[nk++] = kBase + 3 * j + r;
      x_new.c[new_m] = x_.c[j];
      x_new.legs[new_m] = x_.legs[j];
      ++new_m;
    }
  }
  const int ib = x_.biases();
  for (int r = 0; r < kBiases; ++r) keep_idx[nk++] = ib + r;

  P_new_.resize(nk, nk);
  for (int c = 0; c < nk; ++c) {
    for (int r = 0; r < nk; ++r) {
      P_new_(r, c) = Pr_(keep_idx[r], keep_idx[c]);
    }
  }
  Pr_ = P_new_;
  x_new.m = new_m;
  x_ = x_new;
}

void HartleyInEkf::add_contacts(const double* y, const double* R_y, unsigned add_mask) {
  if (add_mask == 0u) return;
  const int M = settings_.contacts;
  const int side = 3 * M;
  for (int leg = 0; leg < M; ++leg) {
    if (!((add_mask >> leg) & 1u)) continue;
    const int old_m = x_.m;
    const int d_old = x_.dim();
    const int d_new = d_old + 3;
    const int n_grp = kBase + 3 * old_m;

    // F_aug in relative coordinates: F[new_foot, P_] == 0
    F_aug_.setZero(d_new, d_old);
    F_aug_.topLeftCorner(n_grp, n_grp).setIdentity();
    F_aug_.block<6, 6>(n_grp + 3, n_grp).setIdentity();

    G_aug_.setZero(d_new, 3);
    G_aug_.middleRows<3>(n_grp) = x_.R;

    Mat3 R_i;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        R_i(r, c) = R_y[3 * leg + c + static_cast<std::size_t>(3 * leg + r) * side];
      }
    }

    tmpD_.noalias() = F_aug_ * Pr_;
    P_new_.noalias() = tmpD_ * F_aug_.transpose();
    P_new_.noalias() += (G_aug_ * R_i) * G_aug_.transpose();
    Pr_ = P_new_;

    const Vec3 yi = Eigen::Map<const Vec3>(y + 3 * leg);
    x_.c[old_m] = x_.p + x_.R * yi;
    x_.legs[old_m] = static_cast<std::int8_t>(leg);
    x_.m = old_m + 1;
  }
}

bool HartleyInEkf::step(const hartley::StepInput& in) {
  if (!started_) return false;
  const int M = settings_.contacts;
  const unsigned robot_mask = (1u << M) - 1u;
  if ((in.correct | in.remove | in.add) & ~robot_mask) return false;
  if (!readings_finite(in.y, in.R_y, M, in.correct | in.add)) return false;

  if (in.has_interval) {
    const Vec3 a = Eigen::Map<const Vec3>(in.a);
    const Vec3 w = Eigen::Map<const Vec3>(in.w);
    if (!predict(a, w, in.dt, in.slip_scale)) return false;
  }
  if (!correct(in.y, in.R_y, in.correct, in.add)) return false;
  remove_contacts(in.remove);
  add_contacts(in.y, in.R_y, in.add);
  Pr_ = (0.5 * (Pr_ + Pr_.transpose())).eval();
  recentre();
  return true;
}

void HartleyInEkf::covariance_working(MatD& P_out) const { from_relative(Pr_, x_.m, P_out); }

void HartleyInEkf::covariance_world(MatD& P_out) const {
  from_relative(Pr_, x_.m, P_out);
  if (origin_.isZero(0.0)) return;
  const int d = x_.dim();
  MatD T = MatD::Identity(d, d);
  const Mat3 S = so3::skew(origin_);
  T.block<3, 3>(6, 0) = S;
  for (int j = 0; j < x_.m; ++j) {
    T.block<3, 3>(kBase + 3 * j, 0) = S;
  }
  P_out = (T * P_out * T.transpose()).eval();
  P_out = (0.5 * (P_out + P_out.transpose())).eval();
}

}  // namespace legged::online
