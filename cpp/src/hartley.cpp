/// The invariant MHE of Hartley's model: cpp/include/legged/models/hartley.hpp.
#include "legged/models/hartley.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace legged::hartley {

namespace {

inline double now_seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline bool state_finite(const State &x) {
  bool ok = x.R.allFinite() && x.v.allFinite() && x.p.allFinite() && x.bw.allFinite() && x.ba.allFinite();
  for (int i = 0; i < x.m; ++i) ok = ok && x.c[i].allFinite();
  return ok;
}

inline void put3(double *M, int row, int column, const Mat3 &B) {
  double *at = M + static_cast<size_t>(column) * kMaxRows + row;
  for (int q = 0; q < 3; ++q, at += kMaxRows)
    for (int p = 0; p < 3; ++p) at[p] += B(p, q);
}

inline int base_column(int i, int biases) { return i < kBase ? i : biases + i - kBase; }

/// Returns X_1^-1 X_2 of the columns the arrival reads.
/// Args:
///     - Rt: R_1^T
///     - to, from: the column in X_2 and X_1
inline Vec3 relative(const Mat3 &Rt, const Vec3 &to, const Vec3 &from) { return Rt * (to - from); }

/// A transition at the current iterate.
struct Evaluated {
  so3::Gammas g;
  sek3::JacobianAt at;
  Mat3 G0T;
  Vec3 u1, u2, rv, rp, rc[kMaxContacts], dbw, dba;
};

inline bool evaluate(const State &a, const State &b, const Transition &t, const Vec3 &gravity, Evaluated &o) {
  const Vec3 w_hat = t.w - a.bw, a_hat = t.a - a.ba;
  o.g.set(w_hat, t.dt);
  o.G0T = o.g.G0.transpose();
  o.u1.noalias() = o.g.G1 * a_hat;
  o.u2.noalias() = o.g.G2 * a_hat;
  const Mat3 FR = a.R * o.g.G0;
  const Vec3 Fv = a.v + a.R * o.u1 + gravity * t.dt;
  const Vec3 Fp = a.p + t.dt * a.v + a.R * o.u2 + 0.5 * t.dt * t.dt * gravity;
  const Mat3 FRt = FR.transpose();
  Vec3 phi;
  if (!so3::log(FRt * b.R, phi)) return false;
  o.at.set(phi);
  o.rv.noalias() = o.at.Ji * (FRt * (b.v - Fv));
  o.rp.noalias() = o.at.Ji * (FRt * (b.p - Fp));
  for (int i = 0; i < t.m; ++i) o.rc[i].noalias() = o.at.Ji * (FRt * (b.c[i] - a.c[t.columns[i]]));
  o.dbw = b.bw - a.bw;
  o.dba = b.ba - a.ba;
  return true;
}

/// The unwhitened base rows on the two states, order (R, v, p, b_w, b_a).
struct BaseRows {
  Mat15 Aa, Ab;
  Vec15 r;
  Mat3 JG;
  BiasBlock B;
};

inline void base_rows(const Transition &t, const State &a, const Evaluated &o, BaseRows &J, Mat3 &Kv, Mat3 &Kp) {
  J.B.set(t.w - a.bw, t.a - a.ba, t.dt, o.g);
  const Mat3 &Jb = o.at.Ji;
  Kv = o.at.k_block(o.rv);
  Kp = o.at.k_block(o.rp);
  J.JG.noalias() = Jb * o.G0T;
  J.Aa.setZero();
  J.Ab.setZero();
  J.Aa.block<3, 3>(0, 0) = -J.JG;
  J.Aa.block<3, 3>(0, 9).noalias() = -(Jb * J.B.Rw);
  J.Aa.block<3, 3>(3, 0).noalias() = J.JG * so3::skew(o.u1);
  J.Aa.block<3, 3>(3, 0).noalias() -= Kv * o.G0T;
  J.Aa.block<3, 3>(3, 3) = -J.JG;
  J.Aa.block<3, 3>(3, 9).noalias() = -(Kv * J.B.Rw);
  J.Aa.block<3, 3>(3, 9).noalias() -= Jb * J.B.vw;
  J.Aa.block<3, 3>(3, 12).noalias() = -(Jb * J.B.va);
  J.Aa.block<3, 3>(6, 0).noalias() = J.JG * so3::skew(o.u2);
  J.Aa.block<3, 3>(6, 0).noalias() -= Kp * o.G0T;
  J.Aa.block<3, 3>(6, 3) = -t.dt * J.JG;
  J.Aa.block<3, 3>(6, 6) = -J.JG;
  J.Aa.block<3, 3>(6, 9).noalias() = -(Kp * J.B.Rw);
  J.Aa.block<3, 3>(6, 9).noalias() -= Jb * J.B.pw;
  J.Aa.block<3, 3>(6, 12).noalias() = -(Jb * J.B.pa);
  J.Aa.block<6, 6>(9, 9) = -Eigen::Matrix<double, 6, 6>::Identity();
  const Mat3 JbT = Jb.transpose();
  J.Ab.block<3, 3>(0, 0) = JbT;
  J.Ab.block<3, 3>(3, 0) = Kv.transpose();
  J.Ab.block<3, 3>(3, 3) = JbT;
  J.Ab.block<3, 3>(6, 0) = Kp.transpose();
  J.Ab.block<3, 3>(6, 6) = JbT;
  J.Ab.block<6, 6>(9, 9).setIdentity();
  J.r << o.at.phi, o.rv, o.rp, o.dbw, o.dba;
}

}  // namespace

Kernel::Kernel(const Settings &settings)
    : settings_(settings),
      capacity_(settings.horizon + 3),
      slots_(new Slot[capacity_]),
      backup_nodes_(new State[capacity_]),
      retract_nodes_(new State[capacity_]),
      increments_(new double[static_cast<size_t>(capacity_) * kMaxDim]),
      qr_(capacity_),
      marginal_matrix_(aligned_doubles(static_cast<size_t>(kMaxRows) * kMaxColumns)),
      gravity_(0.0, 0.0, -kGravityNorm) {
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

bool Kernel::start(const State &x0, const Mat15 &P0) {
  if (!x0.R.allFinite() || !x0.v.allFinite() || !x0.p.allFinite() || !x0.bw.allFinite() || !x0.ba.allFinite() ||
      !P0.allFinite())
    return false;
  // W~_0 = W_0 Ad_{X_a} does not read a translation, so it is taken in the world, where P0 is, and not through T P0
  // T^T, whose lever arm at a far start would square into the whitener
  Eigen::LLT<Mat15> llt(P0);
  if (llt.info() != Eigen::Success) return false;
  Mat15 W = Mat15::Identity();
  llt.matrixL().solveInPlace(W);
  first_ = 0;
  n_ = 1;
  node(0) = x0;
  kinematic(0) = Kinematic{};
  arrival_.anchor = x0;
  arrival_.q = 15;
  arrival_.m = 0;
  arrival_.c.setZero();
  MatD W0 = W;
  arrival_from_left(W0);
  origin_.setZero();
  if (x0.p.squaredNorm() > settings_.recentre_radius_m * settings_.recentre_radius_m) {
    origin_ = x0.p;
    node(0).p.setZero();
    arrival_.anchor.p.setZero();
  }
  taken_ = false;
  outcome_ = Outcome{};
  return true;
}

void Kernel::arrival_from_left(const MatD &W0) {
  // W~_0 = W_0 Ad_{X_a} on the arrival's coordinates: only the attitude column and the diagonal blocks move
  const State &a = arrival_.anchor;
  const int q = arrival_.q;
  arrival_.W.topLeftCorner(q, q) = W0;
  const auto rows = [&](int column) { return W0.block(0, column, q, 3); };
  auto out = arrival_.W.topLeftCorner(q, q);
  MatD phi = rows(0) * a.R;
  phi.noalias() += rows(3) * (so3::skew(a.v) * a.R);
  phi.noalias() += rows(6) * (so3::skew(a.p) * a.R);
  out.middleCols(3, 3).noalias() = rows(3) * a.R;
  out.middleCols(6, 3).noalias() = rows(6) * a.R;
  for (int i = 0; i < arrival_.m; ++i) {
    const int column = kBase + 3 * i;
    phi.noalias() += rows(column) * (so3::skew(a.c[arrival_.columns[i]]) * a.R);
    out.middleCols(column, 3).noalias() = rows(column) * a.R;
  }
  out.middleCols(0, 3) = phi;
}

void Kernel::arrival_to_left(MatD &W0) const {
  // W_0 = W~_0 Ad_{X_a^-1}: Ad_{X^-1} has R^T on the diagonal and -R^T [t]x below
  const State &a = arrival_.anchor;
  const int q = arrival_.q;
  const auto W = arrival_.W.topLeftCorner(q, q);
  W0 = W;
  const Mat3 Rt = a.R.transpose();
  auto rows = [&](int column) { return W.block(0, column, q, 3); };
  MatD phi = rows(0) * Rt;
  phi.noalias() -= rows(3) * (Rt * so3::skew(a.v));
  phi.noalias() -= rows(6) * (Rt * so3::skew(a.p));
  W0.middleCols(3, 3).noalias() = rows(3) * Rt;
  W0.middleCols(6, 3).noalias() = rows(6) * Rt;
  for (int i = 0; i < arrival_.m; ++i) {
    const int column = kBase + 3 * i;
    phi.noalias() -= rows(column) * (Rt * so3::skew(a.c[arrival_.columns[i]]));
    W0.middleCols(column, 3).noalias() = rows(column) * Rt;
  }
  W0.middleCols(0, 3) = phi;
}

bool Kernel::make_transition(Transition &t, const State &x, unsigned remove, const double *a, const double *w,
                             const double *slip_scale, double dt) const {
  t.a = Eigen::Map<const Vec3>(a);
  t.w = Eigen::Map<const Vec3>(w);
  t.dt = dt;
  t.m = 0;
  for (int i = 0; i < x.m; ++i)
    if (!(remove >> x.legs[i] & 1u)) {
      const double s = slip_scale ? slip_scale[x.legs[i]] : 1.0;
      const double var = s * settings_.noise.s2c * dt;
      if (!(var > 0.0 && std::isfinite(var))) return false;
      t.wf[t.m] = 1.0 / std::sqrt(var);
      if (!std::isfinite(t.wf[t.m])) return false;
      t.columns[t.m++] = i;
    }
  Mat15 Q;
  process_noise(t.w - x.bw, t.a - x.ba, dt, settings_.noise, Q);
  if (!Q.allFinite()) return false;
  Eigen::LLT<Mat15> llt(Q);
  if (llt.info() != Eigen::Success) return false;
  t.W.setIdentity();
  llt.matrixL().solveInPlace(t.W);
  return t.W.allFinite();
}

bool Kernel::make_kinematic(Kinematic &f, const double *y, const double *R_y, unsigned measured,
                            unsigned placed) const {
  f.k = 0;
  for (int leg = 0; leg < settings_.contacts; ++leg)
    if (measured >> leg & 1u) {
      f.legs[f.k] = static_cast<std::int8_t>(leg);
      f.placed[f.k] = static_cast<std::int8_t>(placed >> leg & 1u);
      f.y[f.k] = Eigen::Map<const Vec3>(y + 3 * leg);
      ++f.k;
    }
  return joint_whitener(R_y, settings_.contacts, f.legs, f.k, f.W, f.coupled);
}

bool Kernel::place_first(const StepInput &in) {
  const unsigned add = in.add;
  Kinematic f;
  if (!make_kinematic(f, in.y, in.R_y, add, add)) return false;  // refused, the window as it was
  kinematic(0) = f;
  State &x = node(0);
  x.m = 0;
  for (int leg = 0; leg < settings_.contacts; ++leg)
    if (add >> leg & 1u) {
      x.c[x.m] = x.p + x.R * Eigen::Map<const Vec3>(in.y + 3 * leg);
      x.legs[x.m++] = static_cast<std::int8_t>(leg);
    }
  arrival_.anchor = x;
  arrival_.m = 0;  // the arrival's coordinates skip the contacts placed with no prior
  return true;
}

bool Kernel::append(const StepInput &in) {
  const double dt = in.dt;
  const State &x = node(n_ - 1);
  Transition &t = slots_[(first_ + n_ - 1) % capacity_].t;
  if (!make_transition(t, x, in.remove, in.a, in.w, in.slip_scale, dt)) return false;
  Slot &s = slots_[(first_ + n_) % capacity_];
  State &n = s.x;
  const Vec3 w_hat = t.w - x.bw, a_hat = t.a - x.ba;
  so3::Gammas g;
  g.set(w_hat, dt);
  n.R.noalias() = x.R * g.G0;
  n.v = x.v + x.R * (g.G1 * a_hat) + gravity_ * dt;
  n.p = x.p + dt * x.v + x.R * (g.G2 * a_hat) + 0.5 * dt * dt * gravity_;
  n.bw = x.bw;
  n.ba = x.ba;
  n.m = 0;
  for (int i = 0; i < t.m; ++i) {
    n.c[n.m] = x.c[t.columns[i]];
    n.legs[n.m++] = x.legs[t.columns[i]];
  }
  for (int leg = 0; leg < settings_.contacts; ++leg)
    if (in.add >> leg & 1u) {
      n.c[n.m] = n.p + n.R * Eigen::Map<const Vec3>(in.y + 3 * leg);
      n.legs[n.m++] = static_cast<std::int8_t>(leg);
    }
  if (!make_kinematic(s.f, in.y, in.R_y, in.correct | in.add, in.add)) return false;
  ++n_;
  return true;
}

bool Kernel::fill_arrival(const State &x, double *M, int row, int residual) const {
  const State &a = arrival_.anchor;
  const int q = arrival_.q;
  const Mat3 Rat = a.R.transpose(), RY = Rat * x.R;
  Vec3 phi;
  if (!so3::log(RY, phi)) return false;
  const Mat3 Ji = so3::jl_inv(phi);
  const Vec3 tv = relative(Rat, x.v, a.v), tp = relative(Rat, x.p, a.p);
  Eigen::Matrix<double, kMaxDim, 1> xi;
  xi.segment<3>(0) = phi;
  xi.segment<3>(3).noalias() = Ji * tv;
  xi.segment<3>(6).noalias() = Ji * tp;
  const auto W = arrival_.W.topLeftCorner(q, q);
  using Rows = Eigen::Matrix<double, Eigen::Dynamic, 3, 0, kMaxDim, 3>;
  Rows J0(q, 3);
  J0.noalias() = W.middleCols<3>(0) * RY;
  J0.noalias() += W.middleCols<3>(3) * (so3::skew(tv) * RY);
  J0.noalias() += W.middleCols<3>(6) * (so3::skew(tp) * RY);
  const auto column = [&](int c) {
    return Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 3>, 0, Eigen::OuterStride<kMaxRows>>(
        M + static_cast<size_t>(c) * kMaxRows + row, q, 3);
  };
  column(3).noalias() = W.middleCols<3>(3) * RY;
  column(6).noalias() = W.middleCols<3>(6) * RY;
  for (int i = 0; i < arrival_.m; ++i) {
    const int at = kBase + 3 * i, in_node = arrival_.columns[i];
    const Vec3 tc = relative(Rat, x.c[in_node], a.c[in_node]);
    xi.segment<3>(at).noalias() = Ji * tc;
    J0.noalias() += W.middleCols<3>(at) * (so3::skew(tc) * RY);
    column(kBase + 3 * in_node).noalias() = W.middleCols<3>(at) * RY;
  }
  const int ib = kBase + 3 * arrival_.m;
  xi.segment<3>(ib) = x.bw - a.bw;
  xi.segment<3>(ib + 3) = x.ba - a.ba;
  column(0) = J0;
  const int biases = x.biases();
  column(biases) = W.middleCols<3>(ib);
  column(biases + 3) = W.middleCols<3>(ib + 3);
  Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 1>> residual_out(
      M + static_cast<size_t>(residual) * kMaxRows + row, q);
  residual_out.noalias() = W * xi.head(q) + arrival_.c.head(q);
  return true;
}

void Kernel::fill_kinematic(const Kinematic &f, const State &x, double *M, int row, int residual) const {
  double *e_out = M + static_cast<size_t>(residual) * kMaxRows + row;
  const Eigen::Index n = 3 * f.k;
  Eigen::Matrix<double, kMaxKinematics, 1> e;
  // J_i on the attitude, position and contact columns: the position and contact blocks are I and -I
  Mat3 Jphi[kMaxContacts];
  int column[kMaxContacts];
  for (int i = 0; i < f.k; ++i) {
    const int c = x.column_of(f.legs[i]);
    column[i] = kBase + 3 * c;
    const Vec3 h = x.R.transpose() * (x.c[c] - x.p);
    e.segment<3>(3 * i) = f.y[i] - h;
    Jphi[i] = -so3::skew(h);
  }
  Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 1>> out(e_out, n);
  const auto W = f.W.topLeftCorner(n, n);
  if (!f.coupled) {
    for (int i = 0; i < f.k; ++i) {
      const Mat3 B = f.W.block<3, 3>(3 * i, 3 * i);
      const int r = row + 3 * i;
      put3(M, r, 0, B * Jphi[i]);
      put3(M, r, 6, B);
      put3(M, r, column[i], -B);
      out.segment<3>(3 * i).noalias() = B * e.segment<3>(3 * i);
    }
    return;
  }
  for (int ri = 0; ri < f.k; ++ri)
    for (int i = 0; i <= ri; ++i) {
      const Mat3 B = f.W.block<3, 3>(3 * ri, 3 * i);
      const int r = row + 3 * ri;
      put3(M, r, 0, B * Jphi[i]);
      put3(M, r, 6, B);
      put3(M, r, column[i], -B);
    }
  out.noalias() = W.template triangularView<Eigen::Lower>() * e.head(n);
}

bool Kernel::fill_transition(const State &a, const State &b, const Transition &t, double *M, int row, int next_column,
                             const int *map_b, int residual) const {
  Evaluated o;
  if (!evaluate(a, b, t, gravity_, o)) return false;
  BaseRows J;
  Mat3 Kv, Kp;
  base_rows(t, a, o, J, Kv, Kp);
  const Mat15 Ma = t.W.triangularView<Eigen::Lower>() * J.Aa;
  const Mat15 Mb = t.W.triangularView<Eigen::Lower>() * J.Ab;
  const Vec15 e = t.W.triangularView<Eigen::Lower>() * J.r;
  const int ia = a.biases(), ib = b.biases();
  for (int c = 0; c < 15; ++c) {
    double *to_a = M + static_cast<size_t>(base_column(c, ia)) * kMaxRows + row;
    double *to_b = M + static_cast<size_t>(next_column + map_b[base_column(c, ib)]) * kMaxRows + row;
    for (int p = 0; p < 15; ++p) {
      to_a[p] = Ma(p, c);
      to_b[p] = Mb(p, c);
    }
  }
  double *residual_out = M + static_cast<size_t>(residual) * kMaxRows + row;
  for (int p = 0; p < 15; ++p) residual_out[p] = e[p];
  const Mat3 JbT = o.at.Ji.transpose();
  for (int i = 0; i < t.m; ++i) {
    const int r = row + 15 + 3 * i;
    const Mat3 Kc = o.at.k_block(o.rc[i]);
    const double wf = t.wf[i];
    put3(M, r, 0, -wf * (Kc * o.G0T));
    put3(M, r, kBase + 3 * t.columns[i], -wf * J.JG);
    put3(M, r, ia, -wf * (Kc * J.B.Rw));
    put3(M, r, next_column + map_b[0], wf * Kc.transpose());
    put3(M, r, next_column + map_b[kBase + 3 * i], wf * JbT);
    const Vec3 ec = wf * o.rc[i];
    for (int p = 0; p < 3; ++p) residual_out[15 + 3 * i + p] = ec[p];
  }
  return true;
}

int Kernel::node_rows(int j, double *M) const {
  int identity[kMaxDim];
  for (int c = 0; c < kMaxDim; ++c) identity[c] = c;
  const State &x = node(j);
  const Kinematic &f = slots_[(first_ + j) % capacity_].f;
  const bool last = j + 1 == n_;
  const Transition &t = slots_[(first_ + j) % capacity_].t;
  const int d = x.dim(), dn = last ? 0 : node(j + 1).dim(), residual = d + dn;
  int row = 0;
  if (j == 0) {
    if (!fill_arrival(x, M, row, residual)) return 0;
    row += arrival_.q;
  }
  if (f.k) {
    fill_kinematic(f, x, M, row, residual);
    row += 3 * f.k;
  }
  if (!last) {
    if (!fill_transition(x, node(j + 1), t, M, row, d, identity, residual)) return 0;
    row += 15 + 3 * t.m;
  }
  return row;
}

bool Kernel::factorize() {
  int identity[kMaxDim];
  for (int c = 0; c < kMaxDim; ++c) identity[c] = c;
  qr_.begin(n_);
  for (int j = 0; j < n_; ++j) {
    const State &x = node(j);
    const Kinematic &f = kinematic(j);
    const int d = x.dim();
    const bool last = j + 1 == n_;
    const Transition &t = slots_[(first_ + j) % capacity_].t;
    const int dn = last ? 0 : node(j + 1).dim();
    const int rows = (j == 0 ? arrival_.q : 0) + 3 * f.k + (last ? 0 : 15 + 3 * t.m);
    double *M = qr_.open(j, d, dn, rows);
    int row = qr_.first_row();
    const int residual = d + dn;
    if (j == 0) {
      if (!fill_arrival(x, M, row, residual)) return false;
      row += arrival_.q;
    }
    if (f.k) {
      fill_kinematic(f, x, M, row, residual);
      row += 3 * f.k;
    }
    if (!last && !fill_transition(x, node(j + 1), t, M, row, d, identity, residual)) return false;
    if (!qr_.close()) return false;
  }
  if (!qr_.back_substitute()) return false;
  factorized_ = node(n_ - 1);
  return true;
}

namespace {

/// Moves a state: X Exp(d), theta + dtheta.
/// Args:
///     - x: the state
///     - d: the body-frame increment, shape (d,)
inline void move(State &x, const double *d) {
  const Eigen::Map<const Vec3> phi(d);
  const Mat3 Jl = so3::jr(-phi);
  const Mat3 R = x.R;
  x.v.noalias() += R * (Jl * Eigen::Map<const Vec3>(d + 3));
  x.p.noalias() += R * (Jl * Eigen::Map<const Vec3>(d + 6));
  for (int i = 0; i < x.m; ++i) x.c[i].noalias() += R * (Jl * Eigen::Map<const Vec3>(d + kBase + 3 * i));
  x.R.noalias() = R * so3::exp(phi);
  const int ib = x.biases();
  x.bw += Eigen::Map<const Vec3>(d + ib);
  x.ba += Eigen::Map<const Vec3>(d + ib + 3);
}

}  // namespace

bool Kernel::retract() {
  for (int j = 0; j < n_; ++j) {
    const double *d = qr_.step(j);
    if (!std::isfinite(Eigen::Map<const Vec3>(d).squaredNorm())) return false;
    retract_nodes_[j] = node(j);
    move(retract_nodes_[j], d);
    if (!state_finite(retract_nodes_[j])) return false;
  }
  for (int j = 0; j < n_; ++j) node(j) = retract_nodes_[j];
  return true;
}

bool Kernel::marginalize() {
  const State &x = node(0), &next = node(1);
  const Transition &t = transition(0);
  const Kinematic &f = kinematic(0);
  const int d = x.dim(), qn = 15 + 3 * t.m;
  int map_b[kMaxDim];
  for (int r = 0; r < kBase + 3 * t.m; ++r) map_b[r] = r;
  const int ib = next.biases();
  for (int r = 0; r < kBiases; ++r) map_b[ib + r] = kBase + 3 * t.m + r;
  const int residual = d + qn, columns = residual + 1;
  const int rows = arrival_.q + 3 * f.k + 15 + 3 * t.m, total = std::max(rows, d + qn);
  double *M = marginal_matrix_.get();
  for (int c = 0; c < columns; ++c) std::memset(M + static_cast<size_t>(c) * kMaxRows, 0, sizeof(double) * total);
  if (!fill_arrival(x, M, 0, residual)) return false;
  int row = arrival_.q;
  if (f.k) {
    fill_kinematic(f, x, M, row, residual);
    row += 3 * f.k;
  }
  // map_b of the columns the transition does not touch is never read: they are the contacts added at next
  if (!fill_transition(x, next, t, M, row, d, map_b, residual)) return false;
  marginal_.factorize(M, total, columns);
  if (!pivots_hold(M, d, kMaxRows)) return false;
  arrival_.anchor = next;
  arrival_.q = qn;
  arrival_.m = t.m;
  for (int i = 0; i < t.m; ++i) arrival_.columns[i] = i;
  arrival_.W.topLeftCorner(qn, qn).setZero();
  for (int c = 0; c < qn; ++c) {
    for (int r = 0; r <= c; ++r) arrival_.W(r, c) = M[d + r + static_cast<size_t>(d + c) * kMaxRows];
    arrival_.c[c] = M[d + c + static_cast<size_t>(residual) * kMaxRows];
  }
  first_ = (first_ + 1) % capacity_;
  --n_;
  return true;
}

void Kernel::translate(const Vec3 &t) {
  for (int j = 0; j < n_; ++j) {
    State &x = node(j);
    x.p += t;
    for (int i = 0; i < x.m; ++i) x.c[i] += t;
  }
  State &a = arrival_.anchor;
  a.p += t;
  for (int i = 0; i < a.m; ++i) a.c[i] += t;
}

Outcome Kernel::solve(const Policy &policy) {
  const double t0 = now_seconds();
  outcome_ = iterate(*this, policy);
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
    // Log(X*^-1 X) of the copy, in the body frame at the fixed point
    const State *from = saved_[3].get();
    bool ok = true;
    for (int j = 0; j < n_ && ok; ++j) {
      const State &star = node(j), &x = from[j];
      double *d = &increments_[static_cast<size_t>(j) * kMaxDim];
      const Mat3 Rt = star.R.transpose();
      Vec3 phi;
      if (!so3::log(Rt * x.R, phi)) {
        ok = false;
        break;
      }
      const Mat3 Ji = so3::jl_inv(phi);
      Eigen::Map<Vec3>{d} = phi;
      Eigen::Map<Vec3>{d + 3} = Ji * relative(Rt, x.v, star.v);
      Eigen::Map<Vec3>{d + 6} = Ji * relative(Rt, x.p, star.p);
      for (int i = 0; i < x.m; ++i) Eigen::Map<Vec3>{d + kBase + 3 * i} = Ji * relative(Rt, x.c[i], star.c[i]);
      Eigen::Map<Vec3>{d + x.biases()} = x.bw - star.bw;
      Eigen::Map<Vec3>{d + x.biases() + 3} = x.ba - star.ba;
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
  for (int j = 0; j < n_; ++j) move(node(j), d + static_cast<size_t>(j) * kMaxDim);
}

Kernel::Snapshot Kernel::snapshot(bool save_kin0) {
  Snapshot s;
  s.first = first_;
  s.n = n_;
  s.taken = taken_;
  s.origin = origin_;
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
  origin_ = s.origin;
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
  // what a sample reads, before the window changes: its interval and the contacts it measures
  const int M = settings_.contacts;
  if (in.has_interval) {
    if (n_ >= capacity_) return StepResult::kBadInput;
    if (!std::isfinite(in.dt) || in.dt <= 0.0) return StepResult::kBadInput;
    if (!Eigen::Map<const Vec3>(in.a).allFinite() || !Eigen::Map<const Vec3>(in.w).allFinite())
      return StepResult::kBadInput;
    if (in.slip_scale)
      for (int i = 0; i < M; ++i)
        if (!(in.slip_scale[i] > 0.0 && std::isfinite(in.slip_scale[i]))) return StepResult::kBadInput;
  } else if (taken_) {
    return StepResult::kBadInput;  // only the first sample comes with no interval
  }
  // the events the state can have (problems/hartley/window.py _check_events)
  const unsigned robot = (1u << M) - 1u;
  if ((in.correct | in.remove | in.add) & ~robot) return StepResult::kBadEvents;
  const State &last = node(n_ - 1);
  unsigned in_state = 0;
  for (int i = 0; i < last.m; ++i) in_state |= 1u << last.legs[i];
  if (in.has_interval) {
    const unsigned kept = in_state & ~in.remove;
    if ((in.remove & ~in_state) || (in.correct & ~kept) || (in.add & kept)) return StepResult::kBadEvents;
  } else if (in.correct || in.remove) {
    return StepResult::kBadEvents;
  }
  if (!readings_finite(in.y, in.R_y, M, in.correct | in.add)) return StepResult::kBadInput;
  if (in.has_interval) {
    if (!append(in)) return StepResult::kBadNoise;
  } else if (!place_first(in)) {
    return StepResult::kBadNoise;
  }
  taken_ = true;
  while (n_ - 1 > settings_.horizon)
    if (!marginalize()) return StepResult::kUndetermined;
  const Vec3 p = node(n_ - 1).p;
  if (p.squaredNorm() > settings_.recentre_radius_m * settings_.recentre_radius_m) {
    translate(-p);
    origin_ += p;
  }
  return StepResult::kSolved;
}

bool Kernel::covariance(MatD &P) {
  if (!outcome_.factorized && !factorize()) return false;
  MatD body;
  qr_.newest_covariance(body);
  const State &F = factorized_;
  const int d = F.dim();
  MatD Ad = MatD::Identity(d, d);
  Ad.block<3, 3>(0, 0) = F.R;
  const auto put = [&](int row, const Vec3 &t) {
    Ad.block<3, 3>(row, 0).noalias() = so3::skew(t) * F.R;
    Ad.block<3, 3>(row, row) = F.R;
  };
  put(3, F.v);
  put(6, F.p);
  for (int i = 0; i < F.m; ++i) put(kBase + 3 * i, F.c[i]);
  const MatD AP = Ad * body;
  P.resize(d, d);
  P.noalias() = AP * Ad.transpose();
  P = (0.5 * (P + P.transpose())).eval();
  return true;
}

}  // namespace legged::hartley
