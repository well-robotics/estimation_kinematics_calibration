/// The MHE of Bloesch's model: cpp/include/legged/models/bloesch.hpp.
#include "legged/models/bloesch.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

namespace legged::bloesch {

namespace {

inline double now_seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline bool state_finite(const State &x, int m) {
  bool ok = x.p.allFinite() && x.v.allFinite() && x.R.allFinite() && x.ba.allFinite() && x.bw.allFinite();
  for (int i = 0; i < m; ++i) ok = ok && x.c[i].allFinite();
  return ok;
}

inline void add3(double *M, int row, int column, const Mat3 &B) {
  double *at = M + static_cast<size_t>(column) * kMaxRows + row;
  for (int q = 0; q < 3; ++q, at += kMaxRows)
    for (int p = 0; p < 3; ++p) at[p] += B(p, q);
}

/// Writes the invariants of a state, (R^T up, R^T v, h_i, b_a, b_w).
/// Args:
///     - x: the state
///     - m: its number of contacts
///     - up: the world's up, unit
///     - out: filled, shape (12 + 3m,)
inline void invariants(const State &x, int m, const Vec3 &up, double *out) {
  const Mat3 Rt = x.R.transpose();
  const auto put = [out](int at, const Vec3 &value) { Eigen::Map<Vec3>{out + at} = value; };
  put(0, Rt * up);
  put(3, Rt * x.v);
  for (int i = 0; i < m; ++i) put(6 + 3 * i, Rt * (x.c[i] - x.p));
  put(6 + 3 * m, x.ba);
  put(9 + 3 * m, x.bw);
}

/// Returns d psi / d dth: the heading's derivative, which the anchor's heading only offsets.
///
///     d psi = (h_x d h_y - h_y d h_x) / (h_x^2 + h_y^2)
///     d(h_x, h_y) = top two rows of -R [e_1]x dth         columns 0, -R e_3, R e_2
///
/// Args:
///     - R: the attitude
inline Eigen::RowVector3d heading_row(const Mat3 &R) {
  const double hx = R(0, 0), hy = R(1, 0), denom = hx * hx + hy * hy;
  if (!(denom > 1e-24)) return Eigen::RowVector3d::Constant(std::numeric_limits<double>::quiet_NaN());
  const Eigen::RowVector3d D0(0.0, -R(0, 2), R(0, 1)), D1(0.0, -R(1, 2), R(1, 1));
  return (hx * D1 - hy * D0) / denom;
}

}  // namespace

bool make_transition(Transition &t, const State &x, unsigned stance, const Noise &noise, int m,
                     const double *slip_scale) {
  const double dt = t.dt, dt2 = dt * dt, dt3 = dt2 * dt, dt4 = dt3 * dt, dt5 = dt4 * dt;
  const double s_ba = noise.s2ba;
  // the (p, v, b_a) blocks of Q_B are diagonal: one 3 x 3 per axis
  for (int i = 0; i < 3; ++i) {
    const double s = noise.s2a[i];
    Mat3 Q;
    Q(0, 0) = dt3 / 3.0 * s + dt5 / 20.0 * s_ba;
    Q(1, 0) = Q(0, 1) = dt2 / 2.0 * s + dt4 / 8.0 * s_ba;
    Q(1, 1) = dt * s + dt3 / 3.0 * s_ba;
    Q(2, 0) = Q(0, 2) = -dt3 / 6.0 * s_ba;
    Q(2, 1) = Q(1, 2) = -dt2 / 2.0 * s_ba;
    Q(2, 2) = dt * s_ba;
    if (!Q.allFinite()) return false;
    Eigen::LLT<Mat3> llt(Q);
    if (llt.info() != Eigen::Success) return false;
    t.Waxis[i].setIdentity();
    llt.matrixL().solveInPlace(t.Waxis[i]);
    if (!t.Waxis[i].allFinite()) return false;
  }
  so3::Gammas g;
  g.set(t.w - x.bw, dt);
  Mat6 Q;
  Q.block<3, 3>(0, 0) = (dt * noise.s2w) * Mat3::Identity() + noise.s2bw * (g.G3 + g.G3.transpose());
  Q.block<3, 3>(3, 0) = -noise.s2bw * g.G2;
  Q.block<3, 3>(0, 3) = Q.block<3, 3>(3, 0).transpose();
  Q.block<3, 3>(3, 3) = (dt * noise.s2bw) * Mat3::Identity();
  if (!Q.allFinite()) return false;
  Eigen::LLT<Mat6> llt(Q);
  if (llt.info() != Eigen::Success) return false;
  t.Wrot.setIdentity();
  llt.matrixL().solveInPlace(t.Wrot);
  if (!t.Wrot.allFinite()) return false;
  for (int i = 0; i < m; ++i) {
    // a stance interval scales the stance density by the front end's s_i, a swing one keeps the swing density
    const bool in_stance = stance >> i & 1u;
    const double *density = in_stance ? noise.stance : noise.swing;
    const double s = in_stance && slip_scale ? slip_scale[i] : 1.0;
    for (int r = 0; r < 3; ++r) {
      const double var = dt * s * density[r];
      if (!(var > 0.0 && std::isfinite(var))) return false;
      t.wc[i][r] = 1.0 / std::sqrt(var);
      if (!std::isfinite(t.wc[i][r])) return false;
    }
  }
  return true;
}

Eigen::Matrix<double, kMaxDim + 1, kMaxDim> invariant_jacobian(const State &x, int m) {
  Eigen::Matrix<double, kMaxDim + 1, kMaxDim> Xi = Eigen::Matrix<double, kMaxDim + 1, kMaxDim>::Zero();
  const Mat3 Rt = x.R.transpose();
  const Vec3 up(0.0, 0.0, 1.0);
  Xi.block<3, 3>(0, 6) = so3::skew(Rt * up);
  Xi.block<3, 3>(3, 6) = so3::skew(Rt * x.v);
  Xi.block<3, 3>(3, 3) = Rt;
  for (int i = 0; i < m; ++i) {
    const int r = 6 + 3 * i, c = kBase + 3 * i;
    Xi.block<3, 3>(r, 6) = so3::skew(Rt * (x.c[i] - x.p));
    Xi.block<3, 3>(r, c) = Rt;
    Xi.block<3, 3>(r, 0) = -Rt;
  }
  const int rb = 6 + 3 * m, cb = kBase + 3 * m;
  Xi.block<6, 6>(rb, cb).setIdentity();
  Xi.block<3, 3>(rb + 6, 0).setIdentity();
  Xi.block<1, 3>(rb + 9, 6) = heading_row(x.R);
  return Xi;
}

Kernel::Kernel(const Settings &settings)
    : settings_(settings),
      m_(settings.contacts),
      capacity_(settings.horizon + 3),
      slots_(new Slot[capacity_]),
      backup_nodes_(new State[capacity_]),
      retract_nodes_(new State[capacity_]),
      saved_step_(new double[static_cast<size_t>(capacity_) * kMaxDim]),
      increments_(new double[static_cast<size_t>(capacity_) * kMaxDim]),
      qr_(capacity_),
      marginal_matrix_(aligned_doubles(static_cast<size_t>(kMaxRows) * kMaxColumns)),
      gravity_(0.0, 0.0, -kGravityNorm),
      up_(0.0, 0.0, 1.0) {
  for (auto &saved : saved_) saved.reset(new State[capacity_]);
}

void Kernel::set_nodes(int n) {
  first_ = 0;
  n_ = n;
  for (int j = 0; j < n_; ++j) kinematic(j).k = 0;  // a window loaded anew holds no factors of the last
}

void Kernel::save(int slot) {
  State *to = saved_[slot].get();
  for (int j = 0; j < n_; ++j) to[j] = node(j);
}

void Kernel::restore(int slot) {
  const State *from = saved_[slot].get();
  for (int j = 0; j < n_; ++j) node(j) = from[j];
}

void Kernel::save_step() {
  for (int j = 0; j < n_; ++j)
    std::memcpy(&saved_step_[static_cast<size_t>(j) * kMaxDim], qr_.step(j), sizeof(double) * qr_.dim(j));
}

void Kernel::set_anchor_invariants() { invariants(arrival_.anchor, m_, up_, arrival_.phi.data()); }

/// Rewrites a square-root information on the increment at the anchor in the arrival's coordinates: T Xi^+.
/// Args:
///     - T: its square root on the increment, shape (d, d)
///     - anchor: where Xi is taken
///     - m: its number of contacts
///     - arrival: its W filled, shape (d, d + 1)
/// Returns:
///     - false if Xi is singular or not finite (e.g. pitch +-90 deg)
static bool in_arrival_coordinates(const MatD &T, const State &anchor, int m, Arrival &arrival) {
  const int d = kBase + 3 * m + kBiases;
  using Tall = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxDim + 1, kMaxDim>;
  const Tall Xi = invariant_jacobian(anchor, m).topLeftCorner(d + 1, d);
  if (!Xi.allFinite()) return false;
  Eigen::HouseholderQR<Tall> qr(Xi);
  const auto diag = qr.matrixQR().diagonal().cwiseAbs();
  const double largest = diag.maxCoeff(), smallest = diag.minCoeff();
  if (!(smallest > kPivotTolerance * largest && std::isfinite(largest))) return false;
  using Wide = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxDim, kMaxDim + 1>;
  // Xi^+ = R^-1 Q^T on the first d rows of Q^T
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxDim + 1, kMaxDim + 1> Qt =
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxDim + 1, kMaxDim + 1>::Identity(d + 1, d + 1);
  Qt.applyOnTheLeft(qr.householderQ().transpose());
  Wide plus = Qt.topRows(d);
  qr.matrixQR().topLeftCorner(d, d).triangularView<Eigen::Upper>().solveInPlace(plus);
  Wide W = T * plus;
  if (!W.allFinite()) return false;
  arrival.W.topLeftCorner(d, d + 1) = W;
  return true;
}

bool Kernel::start(const State &x0, const MatD &P0) {
  const int d = kBase + 3 * m_ + kBiases;
  if (!state_finite(x0, m_) || !P0.allFinite()) return false;
  Eigen::LLT<MatD> llt(P0);
  if (llt.info() != Eigen::Success) return false;
  MatD W = MatD::Identity(d, d);
  llt.matrixL().solveInPlace(W);
  Arrival next_arrival;
  next_arrival.anchor = x0;
  next_arrival.c.head(d).setZero();
  if (!in_arrival_coordinates(W, x0, m_, next_arrival)) return false;
  first_ = 0;
  n_ = 1;
  node(0) = x0;
  kinematic(0).k = 0;
  arrival_ = next_arrival;
  set_anchor_invariants();
  taken_ = false;
  outcome_ = Outcome{};
  return true;
}

bool Kernel::make_kinematic(Kinematic &f, const double *y, const double *R_y, unsigned use) const {
  f.k = 0;
  for (int leg = 0; leg < m_; ++leg)
    if (use >> leg & 1u) {
      f.legs[f.k] = static_cast<std::int8_t>(leg);
      f.y[f.k] = Eigen::Map<const Vec3>(y + 3 * leg);
      ++f.k;
    }
  return joint_whitener(R_y, m_, f.legs, f.k, f.W, f.coupled);
}

bool Kernel::arrival_residual(const State &x, Eigen::Matrix<double, kMaxDim + 1, 1> &xi) const {
  double phi[kMaxDim];
  invariants(x, m_, up_, phi);
  const int q = 12 + 3 * m_;
  for (int r = 0; r < q; ++r) xi[r] = phi[r] - arrival_.phi[r];
  xi.segment<3>(q) = x.p - arrival_.anchor.p;
  const double ax = arrival_.anchor.R(0, 0), ay = arrival_.anchor.R(1, 0), hx = x.R(0, 0), hy = x.R(1, 0);
  xi[q + 3] = std::atan2(ax * hy - ay * hx, ax * hx + ay * hy);
  return std::isfinite(xi[q + 3]);
}

bool Kernel::fill_arrival(const State &x, double *M, int row, int residual) const {
  const int d = kBase + 3 * m_ + kBiases, q = d + 1;
  Eigen::Matrix<double, kMaxDim + 1, 1> xi;
  if (!arrival_residual(x, xi)) return false;
  const auto W = arrival_.W.topLeftCorner(d, q);
  const Mat3 Rt = x.R.transpose();
  using Rows = Eigen::Matrix<double, Eigen::Dynamic, 3, 0, kMaxDim, 3>;
  const auto column = [&](int c) {
    return Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 3>, 0, Eigen::OuterStride<kMaxRows>>(
        M + static_cast<size_t>(c) * kMaxRows + row, d, 3);
  };
  const int rb = 6 + 3 * m_, cb = kBase + 3 * m_;
  const Eigen::RowVector3d hr = heading_row(x.R);
  if (!hr.allFinite()) return false;
  Rows dth(d, 3), dp(d, 3);
  dth.noalias() = W.middleCols<3>(0) * so3::skew(Rt * up_);
  dth.noalias() += W.middleCols<3>(3) * so3::skew(Rt * x.v);
  dth.noalias() += W.col(rb + 9) * hr;
  dp = W.middleCols<3>(rb + 6);
  column(3).noalias() = W.middleCols<3>(3) * Rt;
  for (int i = 0; i < m_; ++i) {
    const int r = 6 + 3 * i;
    const Rows WR = W.middleCols<3>(r) * Rt;
    dth.noalias() += W.middleCols<3>(r) * so3::skew(Rt * (x.c[i] - x.p));
    dp -= WR;
    column(kBase + 3 * i) = WR;
  }
  column(0) = dp;
  column(6) = dth;
  column(cb) = W.middleCols<3>(rb);
  column(cb + 3) = W.middleCols<3>(rb + 3);
  Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 1>> residual_out(
      M + static_cast<size_t>(residual) * kMaxRows + row, d);
  residual_out.noalias() = W * xi.head(q) + arrival_.c.head(d);
  return true;
}

void Kernel::fill_kinematic(const Kinematic &f, const State &x, double *M, int row, int residual) const {
  const Mat3 Rt = x.R.transpose();
  Eigen::Matrix<double, kMaxKinematics, 1> e;
  Mat3 Jth[kMaxContacts];
  for (int i = 0; i < f.k; ++i) {
    const Vec3 h = Rt * (x.c[f.legs[i]] - x.p);
    e.segment<3>(3 * i) = f.y[i] - h;
    Jth[i] = -so3::skew(h);
  }
  double *e_out = M + static_cast<size_t>(residual) * kMaxRows + row;
  Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 1>> out(e_out, 3 * f.k);
  for (int ri = 0; ri < f.k; ++ri)
    for (int i = f.coupled ? 0 : ri; i <= ri; ++i) {
      const Mat3 B = f.W.block<3, 3>(3 * ri, 3 * i);
      const int r = row + 3 * ri;
      const Mat3 BR = B * Rt;
      add3(M, r, 0, BR);
      add3(M, r, 6, B * Jth[i]);
      add3(M, r, kBase + 3 * f.legs[i], -BR);
    }
  const int n = 3 * f.k;
  out.noalias() = f.W.topLeftCorner(n, n).template triangularView<Eigen::Lower>() * e.head(n);
}

bool Kernel::fill_transition(const State &a, const State &b, const Transition &t, double *M, int row, int next_column,
                             int residual) const {
  const double dt = t.dt, half = 0.5 * dt * dt;
  const Vec3 a_hat = t.a - a.ba, w_hat = t.w - a.bw;
  const Mat3 Rt = a.R.transpose();
  const Vec3 up = Rt * (b.p - a.p - dt * a.v - half * gravity_);
  const Vec3 uv = Rt * (b.v - a.v - dt * gravity_);
  const Vec3 ep = up - half * a_hat, ev = uv - dt * a_hat, eba = b.ba - a.ba, ebw = b.bw - a.bw;
  const Vec3 rotation = w_hat * dt;
  const Mat3 E = so3::exp(rotation);
  Vec3 eth;
  if (!so3::log(E.transpose() * (Rt * b.R), eth)) return false;
  const Mat3 Up = so3::skew(up), Uv = so3::skew(uv);
  const int cb = kBase + 3 * m_;
  double *residual_out = M + static_cast<size_t>(residual) * kMaxRows + row;
  const auto at = [&](int r, int c) -> double & { return M[row + r + static_cast<size_t>(c) * kMaxRows]; };
  // (p_i, v_i, b_a,i)
  for (int i = 0; i < 3; ++i) {
    const Mat3 &W = t.Waxis[i];
    for (int k = 0; k < 3; ++k) {
      const int r = 3 * i + k;
      const double w0 = W(k, 0), w1 = W(k, 1), w2 = W(k, 2);
      for (int c = 0; c < 3; ++c) {
        const double Rc = Rt(i, c);
        at(r, c) = -w0 * Rc;
        at(r, 3 + c) = -(w0 * dt + w1) * Rc;
        at(r, 6 + c) = w0 * Up(i, c) + w1 * Uv(i, c);
        at(r, next_column + c) = w0 * Rc;
        at(r, next_column + 3 + c) = w1 * Rc;
      }
      at(r, cb + i) = w0 * half + w1 * dt - w2;
      at(r, next_column + cb + i) = w2;
      residual_out[r] = w0 * ep[i] + w1 * ev[i] + w2 * eba[i];
    }
  }
  // (th, b_w)
  const Mat3 Jl = so3::jl_inv(eth);
  const Mat3 JlE = Jl * E.transpose();
  const Mat3 JlB = dt * (Jl * so3::jr(rotation));
  const Mat3 Jr = Jl.transpose();
  const Mat3 W11 = t.Wrot.block<3, 3>(0, 0), W21 = t.Wrot.block<3, 3>(3, 0), W22 = t.Wrot.block<3, 3>(3, 3);
  const Mat3 W11E = W11 * JlE, W21E = W21 * JlE;
  add3(M, row + 9, 6, -W11E);
  add3(M, row + 9, cb + 3, W11 * JlB);
  add3(M, row + 9, next_column + 6, W11 * Jr);
  add3(M, row + 12, 6, -W21E);
  add3(M, row + 12, cb + 3, W21 * JlB - W22);
  add3(M, row + 12, next_column + 6, W21 * Jr);
  add3(M, row + 12, next_column + cb + 3, W22);
  Eigen::Map<Vec3>(residual_out + 9) = W11 * eth;
  Eigen::Map<Vec3>(residual_out + 12) = W21 * eth + W22 * ebw;
  // the contacts
  for (int i = 0; i < m_; ++i) {
    const Vec3 uc = Rt * (b.c[i] - a.c[i]);
    const Mat3 Uc = so3::skew(uc);
    const int r = row + 15 + 3 * i, column = kBase + 3 * i;
    for (int p = 0; p < 3; ++p) {
      const double w = t.wc[i][p];
      for (int c = 0; c < 3; ++c) {
        M[r + p + static_cast<size_t>(6 + c) * kMaxRows] = w * Uc(p, c);
        M[r + p + static_cast<size_t>(column + c) * kMaxRows] = -w * Rt(p, c);
        M[r + p + static_cast<size_t>(next_column + column + c) * kMaxRows] = w * Rt(p, c);
      }
      residual_out[15 + 3 * i + p] = w * uc[p];
    }
  }
  return true;
}

int Kernel::node_rows(int j, double *M) const {
  const State &x = node(j);
  const Kinematic &f = kinematic(j);
  const int d = kBase + 3 * m_ + kBiases;
  const bool last = j + 1 == n_;
  const int residual = d + (last ? 0 : d);
  int row = 0;
  if (j == 0) {
    if (!fill_arrival(x, M, row, residual)) return 0;
    row += d;
  }
  if (f.k) {
    fill_kinematic(f, x, M, row, residual);
    row += 3 * f.k;
  }
  if (!last) {
    if (!fill_transition(x, node(j + 1), slots_[(first_ + j) % capacity_].t, M, row, d, residual)) return 0;
    row += d;
  }
  return row;
}

bool Kernel::factorize() {
  const int d = kBase + 3 * m_ + kBiases;
  qr_.begin(n_);
  for (int j = 0; j < n_; ++j) {
    const State &x = node(j);
    const Kinematic &f = kinematic(j);
    const bool last = j + 1 == n_;
    const int dn = last ? 0 : d, residual = d + dn;
    const int rows = (j == 0 ? d : 0) + 3 * f.k + dn;
    double *M = qr_.open(j, d, dn, rows);
    int row = qr_.first_row();
    if (j == 0) {
      if (!fill_arrival(x, M, row, residual)) return false;
      row += d;
    }
    if (f.k) {
      fill_kinematic(f, x, M, row, residual);
      row += 3 * f.k;
    }
    if (!last && !fill_transition(x, node(j + 1), slots_[(first_ + j) % capacity_].t, M, row, d, residual))
      return false;
    if (!qr_.close()) return false;
  }
  return qr_.back_substitute();
}

static inline void move_by(State &x, const double *d, int m, double alpha) {
  x.p += alpha * Eigen::Map<const Vec3>(d);
  x.v += alpha * Eigen::Map<const Vec3>(d + 3);
  x.R = (x.R * so3::exp(alpha * Eigen::Map<const Vec3>(d + 6))).eval();
  for (int i = 0; i < m; ++i) x.c[i] += alpha * Eigen::Map<const Vec3>(d + kBase + 3 * i);
  x.ba += alpha * Eigen::Map<const Vec3>(d + kBase + 3 * m);
  x.bw += alpha * Eigen::Map<const Vec3>(d + kBase + 3 * m + 3);
}

bool Kernel::retract() {
  for (int j = 0; j < n_; ++j) {
    const double *d = qr_.step(j);
    if (!std::isfinite(Eigen::Map<const Vec3>(d + 6).squaredNorm())) return false;
    retract_nodes_[j] = node(j);
    move_by(retract_nodes_[j], d, m_, 1.0);
    if (!state_finite(retract_nodes_[j], m_)) return false;
  }
  for (int j = 0; j < n_; ++j) node(j) = retract_nodes_[j];
  return true;
}

void Kernel::retract_by(double alpha) {
  for (int j = 0; j < n_; ++j) move_by(node(j), &saved_step_[static_cast<size_t>(j) * kMaxDim], m_, alpha);
}

double Kernel::cost() const {
  const int d = kBase + 3 * m_ + kBiases;
  double total = 0.0;
  Eigen::Matrix<double, kMaxDim + 1, 1> xi;
  if (!arrival_residual(node(0), xi)) return std::numeric_limits<double>::quiet_NaN();
  total += (arrival_.W.topLeftCorner(d, d + 1) * xi.head(d + 1) + arrival_.c.head(d)).squaredNorm();
  for (int j = 0; j < n_; ++j) {
    const State &x = node(j);
    const Kinematic &f = kinematic(j);
    if (f.k) {
      Eigen::Matrix<double, kMaxKinematics, 1> e;
      const Mat3 Rt = x.R.transpose();
      for (int i = 0; i < f.k; ++i) e.segment<3>(3 * i) = f.y[i] - Rt * (x.c[f.legs[i]] - x.p);
      const int n = 3 * f.k;
      total += (f.W.topLeftCorner(n, n).template triangularView<Eigen::Lower>() * e.head(n)).squaredNorm();
    }
    if (j + 1 == n_) break;
    const State &b = node(j + 1);
    const Transition &t = slots_[(first_ + j) % capacity_].t;
    const double dt = t.dt, half = 0.5 * dt * dt;
    const Mat3 Rt = x.R.transpose();
    const Vec3 ep = Rt * (b.p - x.p - dt * x.v - half * gravity_) - half * (t.a - x.ba);
    const Vec3 ev = Rt * (b.v - x.v - dt * gravity_) - dt * (t.a - x.ba);
    const Vec3 eba = b.ba - x.ba, ebw = b.bw - x.bw;
    Vec3 eth;
    if (!so3::log(so3::exp((t.w - x.bw) * dt).transpose() * (Rt * b.R), eth))
      return std::numeric_limits<double>::quiet_NaN();
    for (int i = 0; i < 3; ++i) total += (t.Waxis[i] * Vec3(ep[i], ev[i], eba[i])).squaredNorm();
    total += (t.Wrot.block<3, 3>(0, 0) * eth).squaredNorm();
    total += (t.Wrot.block<3, 3>(3, 0) * eth + t.Wrot.block<3, 3>(3, 3) * ebw).squaredNorm();
    for (int i = 0; i < m_; ++i) total += (t.wc[i].asDiagonal() * (Rt * (b.c[i] - x.c[i]))).squaredNorm();
  }
  return 0.5 * total;
}

bool Kernel::marginalize() {
  const int d = kBase + 3 * m_ + kBiases;
  const State &x = node(0), &next = node(1);
  const Kinematic &f = kinematic(0);
  const int residual = 2 * d, columns = residual + 1;
  const int rows = d + 3 * f.k + d, total = std::max(rows, 2 * d);
  double *M = marginal_matrix_.get();
  for (int c = 0; c < columns; ++c) std::memset(M + static_cast<size_t>(c) * kMaxRows, 0, sizeof(double) * total);
  if (!fill_arrival(x, M, 0, residual)) return false;
  int row = d;
  if (f.k) {
    fill_kinematic(f, x, M, row, residual);
    row += 3 * f.k;
  }
  if (!fill_transition(x, next, transition(0), M, row, d, residual)) return false;
  marginal_.factorize(M, total, columns);
  if (!pivots_hold(M, d, kMaxRows)) return false;
  MatD T = MatD::Zero(d, d);
  Arrival next_arrival;
  for (int c = 0; c < d; ++c) {
    for (int r = 0; r <= c; ++r) T(r, c) = M[d + r + static_cast<size_t>(d + c) * kMaxRows];
    next_arrival.c[c] = M[d + c + static_cast<size_t>(residual) * kMaxRows];
  }
  next_arrival.anchor = next;
  if (!in_arrival_coordinates(T, next, m_, next_arrival)) return false;
  arrival_ = next_arrival;
  set_anchor_invariants();
  first_ = (first_ + 1) % capacity_;
  --n_;
  return true;
}

Outcome Kernel::solve(const Policy &policy) {
  const double t0 = now_seconds();
  outcome_ = iterate(*this, policy);
  // only p3 stops by its rule with a step above the floor; no rigid map carries this model's factorization across it
  if (outcome_.status == Status::kConverged && outcome_.steps && !(outcome_.last() < policy.floor))
    outcome_.factorized = false;
  solve_seconds_ = now_seconds() - t0;
  return outcome_;
}

double Kernel::epsilon(const Policy &policy) {
  save(3);
  const Outcome kept = outcome_;
  const double seconds = solve_seconds_;
  const Outcome reached = iterate(*this, policy);
  double out = std::numeric_limits<double>::infinity();
  if (reached.success && factorize()) {
    const State *from = saved_[3].get();
    bool ok = true;
    for (int j = 0; j < n_ && ok; ++j) {
      const State &star = node(j), &x = from[j];
      double *d = &increments_[static_cast<size_t>(j) * kMaxDim];
      Vec3 th;
      if (!so3::log(star.R.transpose() * x.R, th)) {
        ok = false;
        break;
      }
      Eigen::Map<Vec3>{d} = x.p - star.p;
      Eigen::Map<Vec3>{d + 3} = x.v - star.v;
      Eigen::Map<Vec3>{d + 6} = th;
      for (int i = 0; i < m_; ++i) Eigen::Map<Vec3>{d + kBase + 3 * i} = x.c[i] - star.c[i];
      Eigen::Map<Vec3>{d + kBase + 3 * m_} = x.ba - star.ba;
      Eigen::Map<Vec3>{d + kBase + 3 * m_ + 3} = x.bw - star.bw;
    }
    if (ok) out = qr_.metric(increments_.get());
  }
  restore(3);
  outcome_ = kept;
  outcome_.factorized = false;  // the last factorization is the copy's: a covariance read now has a sweep of its own
  solve_seconds_ = seconds;
  return out;
}

void Kernel::apply(const double *d) {
  for (int j = 0; j < n_; ++j) move_by(node(j), d + static_cast<size_t>(j) * kMaxDim, m_, 1.0);
}

Kernel::Snapshot Kernel::snapshot(bool save_kin0) {
  Snapshot s;
  s.first = first_;
  s.n = n_;
  s.taken = taken_;
  backup_arrival_ = arrival_;
  for (int j = 0; j < n_; ++j) backup_nodes_[j] = node(j);
  if (save_kin0 && n_ > 0) {
    s.has_kin0 = true;
    s.kin0 = kinematic(0);
  }
  return s;
}

void Kernel::rollback(const Snapshot &s) {
  first_ = s.first;
  n_ = s.n;
  taken_ = s.taken;
  arrival_ = backup_arrival_;
  for (int j = 0; j < n_; ++j) node(j) = backup_nodes_[j];
  if (s.has_kin0 && n_ > 0) kinematic(0) = s.kin0;
}

StepResult Kernel::step(const StepInput &in) {
  const double t0 = now_seconds();
  const Snapshot snap = snapshot(!in.has_interval);
  const StepResult prepared = prepare_in_place(in);
  if (prepared != StepResult::kSolved) {
    rollback(snap);
    step_seconds_ = now_seconds() - t0;
    return prepared;
  }
  solve(settings_.policy);
  if (outcome_.status == Status::kUndetermined) {
    rollback(snap);
    outcome_.factorized = false;
    step_seconds_ = now_seconds() - t0;
    return StepResult::kUndetermined;
  }
  step_seconds_ = now_seconds() - t0;
  return StepResult::kSolved;
}

StepResult Kernel::prepare(const StepInput &in) {
  const Snapshot snap = snapshot(!in.has_interval);
  const StepResult r = prepare_in_place(in);
  if (r != StepResult::kSolved) rollback(snap);
  return r;
}

StepResult Kernel::prepare_in_place(const StepInput &in) {
  // what a sample reads, before the window changes: its interval and the contacts it uses
  const unsigned robot = (1u << m_) - 1u;
  if ((in.use & ~robot) || (in.has_interval && (in.stance & ~robot))) return StepResult::kBadInput;
  if (in.has_interval) {
    if (n_ >= capacity_) return StepResult::kBadInput;
    if (!std::isfinite(in.dt) || in.dt <= 0.0) return StepResult::kBadInput;
    if (!Eigen::Map<const Vec3>(in.a).allFinite() || !Eigen::Map<const Vec3>(in.w).allFinite())
      return StepResult::kBadInput;
    if (in.slip_scale)
      for (int i = 0; i < m_; ++i)
        if (!(in.slip_scale[i] > 0.0 && std::isfinite(in.slip_scale[i]))) return StepResult::kBadInput;
  } else if (taken_) {
    return StepResult::kBadInput;  // only the first sample comes with no interval
  }
  if (!readings_finite(in.y, in.R_y, m_, in.use)) return StepResult::kBadInput;
  if (in.has_interval) {
    const double dt = in.dt;
    Slot &last = slots_[(first_ + n_ - 1) % capacity_];
    const State &x = last.x;
    Transition &t = last.t;
    t.a = Eigen::Map<const Vec3>(in.a);
    t.w = Eigen::Map<const Vec3>(in.w);
    t.dt = dt;
    if (!make_transition(t, x, in.stance, settings_.noise, m_, in.slip_scale)) return StepResult::kBadNoise;
    Slot &s = slots_[(first_ + n_) % capacity_];
    if (!make_kinematic(s.f, in.y, in.R_y, in.use)) return StepResult::kBadNoise;
    const Vec3 acc = x.R * (t.a - x.ba) + gravity_;
    s.x.p = x.p + dt * x.v + 0.5 * dt * dt * acc;
    s.x.v = x.v + dt * acc;
    s.x.R.noalias() = x.R * so3::exp((t.w - x.bw) * dt);
    for (int i = 0; i < m_; ++i) s.x.c[i] = x.c[i];
    s.x.ba = x.ba;
    s.x.bw = x.bw;
    ++n_;
  } else {
    Kinematic f;
    if (!make_kinematic(f, in.y, in.R_y, in.use)) return StepResult::kBadNoise;  // refused, the window as it was
    kinematic(n_ - 1) = f;
  }
  taken_ = true;
  while (n_ - 1 > settings_.horizon)
    if (!marginalize()) return StepResult::kUndetermined;
  return StepResult::kSolved;
}

bool Kernel::covariance(MatD &P) {
  if (!outcome_.factorized && !factorize()) return false;
  qr_.newest_covariance(P);
  return true;
}

}  // namespace legged::bloesch
