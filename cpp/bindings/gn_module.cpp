/// The Python binding of the custom Gauss-Newton kernel: how the module was built, the two kernels and, in the debug
/// submodule, what the tests read: the Lie blocks, the process noise and a scripted policy (a window's rows are the
/// kernels' node_rows). Errors of use raise ValueError here; what a window does is reported in the return value, and
/// estimators/gn_session.py raises from it.
#include <Eigen/Core>
#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <string>
#include <vector>

#include "legged/core/chain_qr.hpp"
#include "legged/core/policy.hpp"
#include "legged/lie/sek3.hpp"
#include "legged/models/bloesch.hpp"
#include "legged/models/hartley.hpp"
#include "legged/models/process_noise.hpp"

namespace nb = nanobind;
using namespace legged;

namespace {

using Array = nb::ndarray<const double, nb::numpy, nb::c_contig, nb::device::cpu>;
using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Vector = Eigen::VectorXd;

const double *checked(const Array &a, std::initializer_list<size_t> shape, const char *name) {
  bool same = a.ndim() == shape.size();
  size_t i = 0;
  for (size_t s : shape) {
    if (same && a.shape(i) != s) same = false;
    ++i;
  }
  if (!same) {
    std::string expected;
    for (size_t s : shape) expected += std::to_string(s) + " ";
    throw nb::value_error((std::string(name) + " must have shape ( " + expected + ")").c_str());
  }
  return a.data();
}

/// Returns what was handed in as an array, or raises saying which.
Array array_of(const nb::object &o, const char *name) {
  try {
    return nb::cast<Array>(o);
  } catch (const std::exception &) {
    throw nb::value_error((std::string(name) + " must be an array of doubles").c_str());
  }
}

Vec3 vec3(const Array &a, const char *name) { return Eigen::Map<const Vec3>(checked(a, {3}, name)); }

Mat3 mat3(const Array &a, const char *name) {
  return Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(checked(a, {3, 3}, name));
}

/// Returns one field of a policy, or raises saying which.
template <class T>
T field(const nb::dict &d, const char *name) {
  if (!d.contains(name)) throw nb::value_error((std::string("a stopping policy needs ") + name).c_str());
  try {
    return nb::cast<T>(d[name]);
  } catch (const std::exception &) {
    throw nb::value_error((std::string("a stopping policy's ") + name + " has the wrong type").c_str());
  }
}

Policy policy_of(const nb::dict &d) {
  Policy p;
  const std::string kind = field<std::string>(d, "kind");
  if (kind == "converged") {
    p.kind = PolicyKind::kConverged;
    p.tol = field<double>(d, "tol");
    p.floor = field<double>(d, "floor");
    p.settled = field<double>(d, "settled");
    p.first_step_on_failure = field<bool>(d, "first_step_on_failure");
    p.max_steps = field<int>(d, "max_steps");
  } else if (kind == "p3") {
    p.kind = PolicyKind::kP3;
    p.tau = field<double>(d, "tau");
    p.min_steps = field<int>(d, "min_steps");
    p.max_steps = field<int>(d, "max_steps");
    p.floor = field<double>(d, "floor");
    p.settled = field<double>(d, "settled");
  } else if (kind == "bloesch") {
    p.kind = PolicyKind::kBloesch;
    p.tol = field<double>(d, "tol");
    p.floor = field<double>(d, "floor");
    p.max_steps = field<int>(d, "max_steps");
    p.backtrack_floor = field<double>(d, "backtrack_floor");
    p.shrink = field<double>(d, "shrink");
    p.armijo = field<double>(d, "armijo");
    p.max_halvings = field<int>(d, "max_halvings");
  } else if (kind == "fixed") {
    p.kind = PolicyKind::kFixed;
    p.k = field<int>(d, "k");
  } else {
    throw nb::value_error(("no stopping policy of kind " + kind).c_str());
  }
  if (const char *error = policy_error(p)) throw nb::value_error(error);
  return p;
}

/// Returns a policy for Hartley's window, which has no cost.
/// Args:
///     - d: the policy's fields
Policy hartley_policy_of(const nb::dict &d) {
  const Policy p = policy_of(d);
  if (p.kind == PolicyKind::kBloesch) throw nb::value_error("Hartley's window has no cost: it cannot backtrack");
  return p;
}

/// Refuses a node the window does not hold.
/// Args:
///     - j: the node
///     - nodes: how many the window holds
void refuse_a_node(int j, int nodes) {
  if (j < 0 || j >= nodes)
    throw nb::value_error(("no node " + std::to_string(j) + ": the window holds " + std::to_string(nodes)).c_str());
}

/// Refuses a window the kernel's slots cannot hold.
/// Args:
///     - n: its nodes
///     - capacity: how many the kernel holds
void refuse_a_window(int n, int capacity) {
  if (n < 1 || n > capacity)
    throw nb::value_error(("a window of " + std::to_string(n) + " nodes: this kernel holds 1 to " +
                           std::to_string(capacity)).c_str());
}

/// Refuses a slide of a window of one node: it has none to marginalize.
/// Args:
///     - nodes: how many the window holds
void refuse_a_slide(int nodes) {
  if (nodes < 2) throw nb::value_error("a window of one node has none to marginalize");
}

/// Refuses contacts the robot does not have, and one named twice.
/// Args:
///     - legs: the contacts
///     - contacts: how many the robot has
void refuse_legs(const std::vector<int> &legs, int contacts) {
  unsigned seen = 0u;
  for (int leg : legs) {
    if (leg < 0 || leg >= contacts)
      throw nb::value_error(("no contact " + std::to_string(leg) + ": the robot has " +
                             std::to_string(contacts)).c_str());
    if (seen >> leg & 1u) throw nb::value_error(("contact " + std::to_string(leg) + " is named twice").c_str());
    seen |= 1u << leg;
  }
}

/// Returns the increments of every node, kMaxDim apart.
/// Args:
///     - increments: one for each of the window's nodes, of its coordinates
///     - kernel: the kernel
template <class Kernel>
std::vector<double> flat_increments(const std::vector<Vector> &increments, const Kernel &kernel) {
  const int nodes = kernel.nodes();
  if (increments.size() != static_cast<size_t>(nodes))
    throw nb::value_error(("the window holds " + std::to_string(nodes) + " nodes, the increments " +
                           std::to_string(increments.size())).c_str());
  std::vector<double> flat(static_cast<size_t>(nodes) * kMaxDim, 0.0);
  for (int j = 0; j < nodes; ++j) {
    if (increments[j].size() != kernel.factors_dim(j))
      throw nb::value_error(("node " + std::to_string(j) + " has " + std::to_string(kernel.factors_dim(j)) +
                             " coordinates, its increment " + std::to_string(increments[j].size())).c_str());
    for (int r = 0; r < increments[j].size(); ++r) flat[static_cast<size_t>(j) * kMaxDim + r] = increments[j][r];
  }
  return flat;
}

/// Refuses a window's size the slots cannot hold.
/// Args:
///     - horizon: N
///     - contacts: the robot's
void check_sizes(int horizon, int contacts) {
  if (horizon < 0 || horizon > kMaxHorizon)
    throw nb::value_error(("the horizon must lie in 0 to " + std::to_string(kMaxHorizon)).c_str());
  if (contacts < 1 || contacts > kMaxContacts)
    throw nb::value_error(("the kernel holds 1 to " + std::to_string(kMaxContacts) + " contacts").c_str());
}

std::vector<double> norms_of(const Outcome &o) {
  return std::vector<double>(o.norms.begin(), o.norms.begin() + o.steps);
}

nb::tuple outcome_tuple(const Outcome &o, double seconds) {
  return nb::make_tuple(std::string(status_name(o.status)), o.success, o.steps, norms_of(o), seconds);
}

// Hartley's packed state: R row-major, v, p, contacts, b_w, b_a (models/hartley/state.py pack).
hartley::State hartley_state(const Array &z, const std::vector<int> &legs) {
  const int m = static_cast<int>(legs.size());
  if (m > kMaxContacts) throw nb::value_error("more contacts than the kernel was built for");
  const double *d = checked(z, {static_cast<size_t>(21 + 3 * m)}, "a packed state");
  hartley::State x;
  x.R = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(d);
  x.v = Eigen::Map<const Vec3>(d + 9);
  x.p = Eigen::Map<const Vec3>(d + 12);
  x.m = m;
  for (int i = 0; i < m; ++i) {
    x.c[i] = Eigen::Map<const Vec3>(d + 15 + 3 * i);
    x.legs[i] = static_cast<std::int8_t>(legs[i]);
  }
  x.bw = Eigen::Map<const Vec3>(d + 15 + 3 * m);
  x.ba = Eigen::Map<const Vec3>(d + 18 + 3 * m);
  return x;
}

Vector hartley_pack(const hartley::State &x) {
  Vector z(21 + 3 * x.m);
  Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(z.data()) = x.R;
  z.segment<3>(9) = x.v;
  z.segment<3>(12) = x.p;
  for (int i = 0; i < x.m; ++i) z.segment<3>(15 + 3 * i) = x.c[i];
  z.segment<3>(15 + 3 * x.m) = x.bw;
  z.segment<3>(18 + 3 * x.m) = x.ba;
  return z;
}

std::vector<int> legs_of(const hartley::State &x) {
  std::vector<int> out;
  for (int i = 0; i < x.m; ++i) out.push_back(x.legs[i]);
  return out;
}

void check_positive(double v, const char *name) {
  if (!(v > 0.0 && std::isfinite(v)))
    throw nb::value_error((std::string(name) + " must be positive and finite").c_str());
}

void check_positive3(const std::array<double, 3> &v, const char *name) {
  for (double x : v) check_positive(x, name);
}

hartley::Noise hartley_noise(const std::array<double, 3> &s2a, double s2w, double s2bw, double s2ba, double s2c) {
  hartley::Noise n{};
  for (int i = 0; i < 3; ++i) n.s2a[i] = s2a[i];
  n.s2w = s2w;
  n.s2bw = s2bw;
  n.s2ba = s2ba;
  n.s2c = s2c;
  return n;
}

const char *result_name(hartley::StepResult r) {
  switch (r) {
    case hartley::StepResult::kSolved: return "solved";
    case hartley::StepResult::kBadInput: return "bad_input";
    case hartley::StepResult::kBadEvents: return "bad_events";
    case hartley::StepResult::kBadNoise: return "bad_noise";
    case hartley::StepResult::kUndetermined: return "undetermined";
  }
  return "";
}

/// Returns a kernel's rows of node j, the columns of the node and the next and the residual.
template <class Kernel>
Matrix rows_of(const Kernel &kernel, int j) {
  std::vector<double> M(static_cast<size_t>(kMaxRows) * kMaxColumns, 0.0);
  const int rows = kernel.node_rows(j, M.data());
  const int columns = kernel.factors_dim(j) + (j + 1 < kernel.nodes() ? kernel.factors_dim(j + 1) : 0) + 1;
  Matrix out(rows, columns);
  for (int c = 0; c < columns; ++c)
    for (int r = 0; r < rows; ++r) out(r, c) = M[r + static_cast<size_t>(c) * kMaxRows];
  return out;
}

/// Refuses a factor on a contact its state does not hold: it has no column there.
/// Args:
///     - x: the state
///     - leg: the contact
///     - j: the node, to say which
void refuse_a_contact_not_held(const hartley::State &x, int leg, int j) {
  if (x.column_of(leg) < 0)
    throw nb::value_error(("contact " + std::to_string(leg) + " is not in node " + std::to_string(j)).c_str());
}

/// Hartley's kernel as Python sees it.
class HartleyKernel {
 public:
  HartleyKernel(int horizon, int contacts, double recentre_radius_m, const std::array<double, 3> &s2a, double s2w,
                double s2bw, double s2ba, double s2c, const nb::dict &policy)
      : contacts_(contacts) {
    check_sizes(horizon, contacts);
    if (!(recentre_radius_m > 0.0)) throw nb::value_error("recentre_radius_m must be positive");
    check_positive3(s2a, "sigma2_a");
    check_positive(s2w, "sigma2_w");
    check_positive(s2bw, "sigma2_bw");
    check_positive(s2ba, "sigma2_ba");
    check_positive(s2c, "sigma2_c");
    hartley::Settings s;
    s.horizon = horizon;
    s.contacts = contacts;
    s.recentre_radius_m = recentre_radius_m;
    s.noise = hartley_noise(s2a, s2w, s2bw, s2ba, s2c);
    s.policy = hartley_policy_of(policy);
    kernel_ = std::make_unique<hartley::Kernel>(s);
  }

  bool start(const Array &x0, const Array &P0) {
    const Mat15 P = Eigen::Map<const Eigen::Matrix<double, 15, 15, Eigen::RowMajor>>(checked(P0, {15, 15}, "P0"));
    if (!kernel_->start(hartley_state(x0, {}), P)) return false;  // a window loaded by hand stays one
    loaded_ = false;
    return true;
  }

  nb::tuple step(const nb::object &a, const nb::object &w, double dt, const Array &y, const Array &R_y,
                 unsigned correct, unsigned remove, unsigned add, const nb::object &slip_scale) {
    require_a_started_window();
    hartley::StepInput in;
    const size_t M = contacts_;
    in.y = checked(y, {M, 3}, "y");
    in.R_y = checked(R_y, {3 * M, 3 * M}, "R_y");
    in.correct = correct;
    in.remove = remove;
    in.add = add;
    Array s_;
    if (!slip_scale.is_none()) {
      s_ = array_of(slip_scale, "slip_scale");
      in.slip_scale = checked(s_, {M}, "slip_scale");
    }
    Array a_, w_;
    if (!a.is_none()) {
      a_ = array_of(a, "a");
      w_ = array_of(w, "w");
      in.has_interval = true;
      in.a = checked(a_, {3}, "a");
      in.w = checked(w_, {3}, "w");
      in.dt = dt;
    }
    hartley::StepResult r;
    {
      nb::gil_scoped_release release;
      r = kernel_->step(in);
    }
    const Outcome &o = kernel_->outcome();
    return nb::make_tuple(std::string(result_name(r)), std::string(status_name(o.status)), o.success, o.steps,
                          kernel_->solve_seconds(), kernel_->step_seconds());
  }

  nb::object working() {
    require_nodes();
    MatD P;
    if (!kernel_->covariance(P)) return nb::none();
    const Matrix out = P;
    return nb::make_tuple(hartley_pack(kernel_->newest()), legs_of(kernel_->newest()), out, Vector(kernel_->origin()));
  }

  // the debug interface: a window set by hand, solved, and read back
  void set_window(int n, const Vector &origin) {
    refuse_a_window(n, kernel_->capacity());
    if (origin.size() != 3) throw nb::value_error("origin must have shape ( 3 )");
    kernel_->set_nodes(n);
    kernel_->set_origin(origin);
    loaded_ = true;
  }

  void set_node(int j, const Array &z, const std::vector<int> &legs) {
    require_node(j);
    refuse_legs(legs, contacts_);
    const hartley::State x = hartley_state(z, legs);
    const hartley::Kinematic &f = kernel_->kinematic(j);
    for (int i = 0; i < f.k; ++i) refuse_a_contact_not_held(x, f.legs[i], j);  // a factor set on it needs their columns
    kernel_->node(j) = x;
  }

  void set_transition(int j, const Array &a, const Array &w, double dt, const std::vector<int> &legs, const Array &W) {
    require_node(j);
    refuse_legs(legs, contacts_);
    const hartley::State &x = kernel_->node(j);
    for (int leg : legs) refuse_a_contact_not_held(x, leg, j);
    if (j + 1 < kernel_->nodes() && kernel_->node(j + 1).m < static_cast<int>(legs.size()))
      throw nb::value_error("the next node holds fewer contacts than the transition keeps");
    const size_t size = 15 + 3 * legs.size();
    const Eigen::Map<const Matrix> full(checked(W, {size, size}, "W"), size, size);
    hartley::Transition t{};
    t.a = vec3(a, "a");
    t.w = vec3(w, "w");
    t.dt = dt;
    t.m = static_cast<int>(legs.size());
    for (int i = 0; i < t.m; ++i) t.columns[i] = x.column_of(legs[i]);
    int index[15];
    for (int i = 0; i < 9; ++i) index[i] = i;
    for (int i = 0; i < 6; ++i) index[9 + i] = kBase + 3 * t.m + i;
    for (int r = 0; r < 15; ++r)
      for (int c = 0; c < 15; ++c) t.W(r, c) = full(index[r], index[c]);
    for (int i = 0; i < t.m; ++i) t.wf[i] = full(kBase + 3 * i, kBase + 3 * i);
    kernel_->transition(j) = t;
  }

  void set_kinematic(int j, const nb::object &y, const std::vector<int> &legs, const nb::object &W,
                     const std::vector<int> &placed) {
    require_node(j);
    refuse_legs(legs, contacts_);
    refuse_legs(placed, contacts_);
    for (int leg : legs) refuse_a_contact_not_held(kernel_->node(j), leg, j);
    hartley::Kinematic f{};
    if (y.is_none()) {
      kernel_->kinematic(j) = f;
      return;
    }
    const Array ya = array_of(y, "y"), Wa = array_of(W, "W");
    const double *yd = checked(ya, {static_cast<size_t>(contacts_), 3}, "y");
    f.k = static_cast<int>(legs.size());
    const size_t n = 3 * legs.size();
    if (f.k) {
      const Eigen::Map<const Matrix> Wm(checked(Wa, {n, n}, "W"), n, n);
      f.W.topLeftCorner(n, n) = Wm;
    }
    for (int i = 0; i < f.k; ++i) {
      f.legs[i] = static_cast<std::int8_t>(legs[i]);
      f.y[i] = Eigen::Map<const Vec3>(yd + 3 * legs[i]);
      f.placed[i] = 0;
      for (int leg : placed)
        if (leg == legs[i]) f.placed[i] = 1;
      for (int q = 0; q < i; ++q)
        if (!f.W.block<3, 3>(3 * i, 3 * q).isZero(0.0)) f.coupled = true;
    }
    kernel_->kinematic(j) = f;
  }

  void set_arrival(const Array &anchor, const std::vector<int> &legs, const Array &W0, const std::vector<int> &S0,
                   const Array &c0) {
    require_nodes();
    refuse_legs(legs, contacts_);
    const hartley::State x = hartley_state(anchor, legs);
    const size_t q = S0.size();
    const int held = (static_cast<int>(q) - 15) / 3;
    if (q < 15 || (q - 15) % 3 || held > x.m)
      throw nb::value_error("an arrival holds the base, some of its anchor's contacts and the biases");
    int cols[kMaxContacts] = {};
    unsigned seen = 0u;
    for (int i = 0; i < held; ++i) {
      const int diff = S0[kBase + 3 * i] - kBase;
      if (diff < 0 || diff % 3 != 0) throw nb::value_error("an arrival's contact its anchor does not hold");
      const int column = diff / 3;
      if (column >= x.m || (seen >> column & 1u))
        throw nb::value_error("an arrival's contact its anchor does not hold");
      seen |= 1u << column;
      cols[i] = column;
    }
    const Eigen::Map<const Matrix> W(checked(W0, {q, q}, "W0"), q, q);
    const Eigen::Map<const Vector> cv(checked(c0, {q}, "c0"), q);
    hartley::Arrival &a = kernel_->arrival();
    a.anchor = x;
    a.q = static_cast<int>(q);
    a.m = held;
    for (int i = 0; i < held; ++i) a.columns[i] = cols[i];
    a.c.head(q) = cv;
    kernel_->arrival_from_left(MatD(W));
  }

  int nodes() const { return kernel_->nodes(); }

  nb::tuple node(int j) {
    require_node(j);
    return nb::make_tuple(hartley_pack(kernel_->node(j)), legs_of(kernel_->node(j)));
  }

  nb::tuple arrival() {
    require_nodes();
    hartley::Arrival &a = kernel_->arrival();
    MatD W0;
    kernel_->arrival_to_left(W0);
    std::vector<int> S0;
    for (int i = 0; i < kBase; ++i) S0.push_back(i);
    for (int i = 0; i < a.m; ++i)
      for (int r = 0; r < 3; ++r) S0.push_back(kBase + 3 * a.columns[i] + r);
    for (int i = 0; i < kBiases; ++i) S0.push_back(a.anchor.biases() + i);
    return nb::make_tuple(hartley_pack(a.anchor), legs_of(a.anchor), Matrix(W0), S0, Vector(a.c.head(a.q)));
  }

  nb::tuple solve(const nb::dict &policy) {
    require_nodes();
    const Policy p = hartley_policy_of(policy);
    Outcome o;
    {
      nb::gil_scoped_release release;
      o = kernel_->solve(p);
    }
    return outcome_tuple(o, kernel_->solve_seconds());
  }

  /// Whether the last factorization serves the covariance (core/policy.hpp).
  bool factorized() const { return kernel_->outcome().factorized; }

  bool marginalize() {
    require_nodes();
    refuse_a_slide(kernel_->nodes());
    return kernel_->marginalize();
  }

  bool factorize() {
    require_nodes();
    return kernel_->factorize();
  }

  /// The smallest pivot over the largest, the worst node's, of the last factorization (docs/solvers.md, The
  /// custom kernel).
  double pivot_ratio() const { return kernel_->factors().pivot_ratio(); }

  nb::tuple transition(int j) {
    require_node(j);
    const hartley::Transition &t = kernel_->transition(j);
    std::vector<int> columns(t.columns, t.columns + t.m);
    std::vector<double> wf(t.wf, t.wf + t.m);
    return nb::make_tuple(Vector(t.a), Vector(t.w), t.dt, t.m, Matrix(t.W), wf, columns);
  }

  nb::tuple kinematic(int j) {
    require_node(j);
    const hartley::Kinematic &f = kernel_->kinematic(j);
    std::vector<int> legs, placed;
    Matrix y = Matrix::Zero(contacts_, 3);
    for (int i = 0; i < f.k; ++i) {
      legs.push_back(f.legs[i]);
      y.row(f.legs[i]) = f.y[i].transpose();
      if (f.placed[i]) placed.push_back(f.legs[i]);
    }
    const int n = 3 * f.k;
    return nb::make_tuple(legs, Matrix(f.W.topLeftCorner(n, n)), y, placed);
  }

  Matrix node_rows(int j) const {
    require_node(j);
    return rows_of(*kernel_, j);
  }

  /// Adds a sample without solving (the second nullspace test).
  /// Args:
  ///     - a, w, dt: its interval; a None for the first sample
  ///     - y, R_y: all the robot's contacts' points and covariance
  ///     - correct, remove, add: the contact events, by bit
  /// Returns:
  ///     - what happened, as step says it
  std::string prepare(const nb::object &a, const nb::object &w, double dt, const Array &y, const Array &R_y,
                      unsigned correct, unsigned remove, unsigned add, const nb::object &slip_scale) {
    require_a_started_window();
    hartley::StepInput in;
    const size_t M = contacts_;
    in.y = checked(y, {M, 3}, "y");
    in.R_y = checked(R_y, {3 * M, 3 * M}, "R_y");
    in.correct = correct;
    in.remove = remove;
    in.add = add;
    Array s_;
    if (!slip_scale.is_none()) {
      s_ = array_of(slip_scale, "slip_scale");
      in.slip_scale = checked(s_, {M}, "slip_scale");
    }
    Array a_, w_;
    if (!a.is_none()) {
      a_ = array_of(a, "a");
      w_ = array_of(w, "w");
      in.has_interval = true;
      in.a = checked(a_, {3}, "a");
      in.w = checked(w_, {3}, "w");
      in.dt = dt;
    }
    return result_name(kernel_->prepare(in));
  }

  void apply(const std::vector<Vector> &increments) {
    require_nodes();
    kernel_->apply(flat_increments(increments, *kernel_).data());
  }

  double epsilon(const nb::dict &policy) {
    require_nodes();
    const Policy p = hartley_policy_of(policy);
    nb::gil_scoped_release release;
    return kernel_->epsilon(p);
  }

  /// Runs steps in C++: the long walks of tests/inference/gn/test_numerics.py. Input arrays hold one row per step;
  /// epsilon, and the pivots of the last factorization before it, every so many.
  /// Args:
  ///     - a, w: shape (n, 3)
  ///     - dt: shape (n,)
  ///     - y: shape (n, M, 3)
  ///     - R_y: one for the whole run, shape (3M, 3M)
  ///     - flags: correct, remove, add by bit, shape (n, 3)
  ///     - every: how often to read epsilon, 0 for never
  ///     - fixed_point: the policy to the fixed point of epsilon
  /// Returns:
  ///     - per step: epsilon, the last step, the steps, 0 or 1 or 2 for solved, marked or failed, the pivots' ratio
  nb::tuple run(const Array &a, const Array &w, const Array &dt, const Array &y, const Array &R_y, const Array &flags,
                int every, const nb::dict &fixed_point) {
    require_a_started_window();
    if (dt.ndim() != 1) throw nb::value_error("dt must have one dimension");
    const size_t n = dt.shape(0), M = contacts_;
    const double *ad = checked(a, {n, 3}, "a"), *wd = checked(w, {n, 3}, "w"), *dd = checked(dt, {n}, "dt");
    const double *yd = checked(y, {n, M, 3}, "y"), *Rd = checked(R_y, {3 * M, 3 * M}, "R_y");
    const double *fd = checked(flags, {n, 3}, "flags");
    for (size_t i = 0; i < 3 * n; ++i)
      if (!(fd[i] >= 0.0 && fd[i] < 4294967296.0)) throw nb::value_error("flags must hold bits");
    const Policy policy = hartley_policy_of(fixed_point);
    std::vector<double> epsilons(n, std::nan("")), norms(n, 0.0), ratios(n, std::nan(""));
    std::vector<int> steps(n, 0), failures(n, 0);
    {
      nb::gil_scoped_release release;
      for (size_t k = 0; k < n; ++k) {
        hartley::StepInput in;
        in.has_interval = true;
        in.a = ad + 3 * k;
        in.w = wd + 3 * k;
        in.dt = dd[k];
        in.y = yd + 3 * M * k;
        in.R_y = Rd;
        in.correct = static_cast<unsigned>(fd[3 * k]);
        in.remove = static_cast<unsigned>(fd[3 * k + 1]);
        in.add = static_cast<unsigned>(fd[3 * k + 2]);
        const hartley::StepResult r = kernel_->step(in);
        if (r != hartley::StepResult::kSolved) {
          failures[k] = 2;
          continue;
        }
        const Outcome &o = kernel_->outcome();
        steps[k] = o.steps;
        norms[k] = o.steps ? o.last() : 0.0;
        failures[k] = o.success ? 0 : 1;
        if (every > 0 && k % every == 0) {
          ratios[k] = kernel_->factors().pivot_ratio();
          epsilons[k] = kernel_->epsilon(policy);
        }
      }
    }
    return nb::make_tuple(epsilons, norms, steps, failures, ratios);
  }

 private:
  void require_nodes() const {
    if (!kernel_->nodes()) throw nb::value_error("no prior: start the kernel first");
  }

  void require_node(int j) const {
    require_nodes();
    refuse_a_node(j, kernel_->nodes());
  }

  /// A window set by hand holds no noise values: it solves and does not take a step.
  void require_a_started_window() const {
    require_nodes();
    if (loaded_) throw nb::value_error("this kernel holds one window, loaded by hand: it takes no step");
  }

  int contacts_;
  bool loaded_ = false;
  std::unique_ptr<hartley::Kernel> kernel_;
};

// Bloesch's packed state: p, v, R row-major, contacts, b_a, b_w (models/bloesch/state.py pack).
bloesch::State bloesch_state(const Array &z, int m) {
  const double *d = checked(z, {static_cast<size_t>(21 + 3 * m)}, "a packed state");
  bloesch::State x;
  x.p = Eigen::Map<const Vec3>(d);
  x.v = Eigen::Map<const Vec3>(d + 3);
  x.R = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(d + 6);
  for (int i = 0; i < m; ++i) x.c[i] = Eigen::Map<const Vec3>(d + 15 + 3 * i);
  x.ba = Eigen::Map<const Vec3>(d + 15 + 3 * m);
  x.bw = Eigen::Map<const Vec3>(d + 18 + 3 * m);
  return x;
}

Vector bloesch_pack(const bloesch::State &x, int m) {
  Vector z(21 + 3 * m);
  z.segment<3>(0) = x.p;
  z.segment<3>(3) = x.v;
  Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(z.data() + 6) = x.R;
  for (int i = 0; i < m; ++i) z.segment<3>(15 + 3 * i) = x.c[i];
  z.segment<3>(15 + 3 * m) = x.ba;
  z.segment<3>(18 + 3 * m) = x.bw;
  return z;
}

const char *result_name(bloesch::StepResult r) {
  switch (r) {
    case bloesch::StepResult::kSolved: return "solved";
    case bloesch::StepResult::kBadInput: return "bad_input";
    case bloesch::StepResult::kBadNoise: return "bad_noise";
    case bloesch::StepResult::kUndetermined: return "undetermined";
  }
  return "";
}

/// Bloesch's kernel as Python sees it.
class BloeschKernel {
 public:
  BloeschKernel(int horizon, int contacts, const std::array<double, 3> &s2a, double s2w,
                double s2ba, double s2bw, const std::array<double, 3> &stance, const std::array<double, 3> &swing,
                const nb::dict &policy)
      : contacts_(contacts) {
    check_sizes(horizon, contacts);
    check_positive3(s2a, "sigma2_a");
    check_positive(s2w, "sigma2_w");
    check_positive(s2ba, "sigma2_ba");
    check_positive(s2bw, "sigma2_bw");
    check_positive3(stance, "stance");
    check_positive3(swing, "swing");
    bloesch::Settings s;
    s.horizon = horizon;
    s.contacts = contacts;
    for (int i = 0; i < 3; ++i) {
      s.noise.s2a[i] = s2a[i];
      s.noise.stance[i] = stance[i];
      s.noise.swing[i] = swing[i];
    }
    s.noise.s2w = s2w;
    s.noise.s2ba = s2ba;
    s.noise.s2bw = s2bw;
    s.policy = policy_of(policy);
    kernel_ = std::make_unique<bloesch::Kernel>(s);
  }

  bool start(const Array &x0, const Array &P0) {
    const size_t d = 15 + 3 * contacts_;
    const MatD P = Eigen::Map<const Matrix>(checked(P0, {d, d}, "P0"), d, d);
    if (!kernel_->start(bloesch_state(x0, contacts_), P)) return false;  // a window loaded by hand stays one
    loaded_ = false;
    return true;
  }

  nb::tuple step(const nb::object &a, const nb::object &w, double dt, const Array &y, const Array &R_y, unsigned stance,
                 unsigned use, const nb::object &slip_scale) {
    require_a_started_window();
    bloesch::StepInput in;
    const size_t M = contacts_;
    in.y = checked(y, {M, 3}, "y");
    in.R_y = checked(R_y, {3 * M, 3 * M}, "R_y");
    in.stance = stance;
    in.use = use;
    Array s_;
    if (!slip_scale.is_none()) {
      s_ = array_of(slip_scale, "slip_scale");
      in.slip_scale = checked(s_, {M}, "slip_scale");
    }
    Array a_, w_;
    if (!a.is_none()) {
      a_ = array_of(a, "a");
      w_ = array_of(w, "w");
      in.has_interval = true;
      in.a = checked(a_, {3}, "a");
      in.w = checked(w_, {3}, "w");
      in.dt = dt;
    }
    bloesch::StepResult r;
    {
      nb::gil_scoped_release release;
      r = kernel_->step(in);
    }
    const Outcome &o = kernel_->outcome();
    return nb::make_tuple(std::string(result_name(r)), std::string(status_name(o.status)), o.success, o.steps,
                          kernel_->solve_seconds(), kernel_->step_seconds());
  }

  nb::object working() {
    require_nodes();
    MatD P;
    if (!kernel_->covariance(P)) return nb::none();
    const Matrix out = P;
    return nb::make_tuple(bloesch_pack(kernel_->newest(), contacts_), out);
  }

  // the debug interface
  void set_window(int n) {
    refuse_a_window(n, kernel_->capacity());
    kernel_->set_nodes(n);
    loaded_ = true;
  }

  void set_node(int j, const Array &z) {
    require_node(j);
    kernel_->node(j) = bloesch_state(z, contacts_);
  }

  void set_transition(int j, const Array &a, const Array &w, double dt, const Array &W) {
    require_node(j);
    // the rows the kernel whitens alone, from the covariance the Python's whitener holds
    bloesch::Transition t{};
    t.a = vec3(a, "a");
    t.w = vec3(w, "w");
    t.dt = dt;
    const size_t d = 15 + 3 * contacts_;
    const Eigen::Map<const Matrix> full(checked(W, {d, d}, "W"), d, d);
    if (!full.allFinite()) throw nb::value_error("W must be finite");
    Matrix L = Matrix::Identity(d, d);
    full.triangularView<Eigen::Lower>().solveInPlace(L);
    const Matrix Q = L * L.transpose();
    if (!Q.allFinite()) throw nb::value_error("W is singular");
    const int ba = kBase + 3 * contacts_, bw = ba + 3;
    for (int i = 0; i < 3; ++i) {
      const int index[3] = {i, 3 + i, ba + i};
      Mat3 S;
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) S(r, c) = Q(index[r], index[c]);
      Eigen::LLT<Mat3> llt(S);
      if (llt.info() != Eigen::Success) throw nb::value_error("the process noise axis block is not positive definite");
      t.Waxis[i].setIdentity();
      llt.matrixL().solveInPlace(t.Waxis[i]);
      if (!t.Waxis[i].allFinite()) throw nb::value_error("the process noise axis whitener is not finite");
    }
    bloesch::Mat6 S;
    const int index[6] = {6, 7, 8, bw, bw + 1, bw + 2};
    for (int r = 0; r < 6; ++r)
      for (int c = 0; c < 6; ++c) S(r, c) = Q(index[r], index[c]);
    Eigen::LLT<bloesch::Mat6> llt(S);
    if (llt.info() != Eigen::Success)
      throw nb::value_error("the process noise rotation block is not positive definite");
    t.Wrot.setIdentity();
    llt.matrixL().solveInPlace(t.Wrot);
    if (!t.Wrot.allFinite()) throw nb::value_error("the process noise rotation whitener is not finite");
    for (int i = 0; i < contacts_; ++i) {
      for (int r = 0; r < 3; ++r) {
        const double v = Q(kBase + 3 * i + r, kBase + 3 * i + r);
        if (!std::isfinite(v) || v <= 0.0) throw nb::value_error("the contact variance must be positive");
        t.wc[i][r] = 1.0 / std::sqrt(v);
      }
    }
    kernel_->transition(j) = t;
  }

  /// Returns W^T W of a transition's whitener, in the Python's order of its rows' coordinates.
  Matrix transition_information(int j) {
    require_node(j);
    const bloesch::Transition &t = kernel_->transition(j);
    const int d = 15 + 3 * contacts_, ba = kBase + 3 * contacts_, bw = ba + 3;
    Matrix S = Matrix::Zero(d, d);
    for (int i = 0; i < 3; ++i) {
      const int index[3] = {i, 3 + i, ba + i};
      const Mat3 I = t.Waxis[i].transpose() * t.Waxis[i];
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) S(index[r], index[c]) = I(r, c);
    }
    const bloesch::Mat6 I = t.Wrot.transpose() * t.Wrot;
    const int index[6] = {6, 7, 8, bw, bw + 1, bw + 2};
    for (int r = 0; r < 6; ++r)
      for (int c = 0; c < 6; ++c) S(index[r], index[c]) = I(r, c);
    for (int i = 0; i < contacts_; ++i)
      for (int r = 0; r < 3; ++r) S(kBase + 3 * i + r, kBase + 3 * i + r) = t.wc[i][r] * t.wc[i][r];
    return S;
  }

  void make_transition(int j, const Array &a, const Array &w, double dt, unsigned stance, const Array &s2a, double s2w,
                       double s2ba, double s2bw, const Array &slip_stance, const Array &slip_swing,
                       const nb::object &slip_scale) {
    require_node(j);
    bloesch::Transition t{};
    t.a = vec3(a, "a");
    t.w = vec3(w, "w");
    t.dt = dt;
    bloesch::Noise n{};
    const Vec3 sa = vec3(s2a, "s2a"), st = vec3(slip_stance, "stance"), sw = vec3(slip_swing, "swing");
    for (int i = 0; i < 3; ++i) {
      n.s2a[i] = sa[i];
      n.stance[i] = st[i];
      n.swing[i] = sw[i];
    }
    n.s2w = s2w;
    n.s2ba = s2ba;
    n.s2bw = s2bw;
    Array s_;
    const double *scale = nullptr;
    if (!slip_scale.is_none()) {
      s_ = array_of(slip_scale, "slip_scale");
      scale = checked(s_, {static_cast<size_t>(contacts_)}, "slip_scale");
    }
    if (!bloesch::make_transition(t, kernel_->node(j), stance, n, contacts_, scale))
      throw nb::value_error("the process noise is not positive definite");
    kernel_->transition(j) = t;
  }

  void set_kinematic(int j, const nb::object &y, const std::vector<int> &legs, const nb::object &W) {
    require_node(j);
    refuse_legs(legs, contacts_);
    bloesch::Kinematic f{};
    if (!y.is_none()) {
      const Array ya = array_of(y, "y"), Wa = array_of(W, "W");
      const double *yd = checked(ya, {static_cast<size_t>(contacts_), 3}, "y");
      f.k = static_cast<int>(legs.size());
      const size_t n = 3 * legs.size();
      const Eigen::Map<const Matrix> Wm(checked(Wa, {n, n}, "W"), n, n);
      f.W.topLeftCorner(n, n) = Wm;
      for (int i = 0; i < f.k; ++i) {
        f.legs[i] = static_cast<std::int8_t>(legs[i]);
        f.y[i] = Eigen::Map<const Vec3>(yd + 3 * legs[i]);
        for (int q = 0; q < i; ++q)
          if (!f.W.block<3, 3>(3 * i, 3 * q).isZero(0.0)) f.coupled = true;
      }
    }
    kernel_->kinematic(j) = f;
  }

  void set_arrival(const Array &anchor, const Array &W0, const Array &c0) {
    require_nodes();
    const bloesch::State anchor_state = bloesch_state(anchor, contacts_);
    const size_t d = 15 + 3 * contacts_;
    const Eigen::Map<const Matrix> W0m(checked(W0, {d, d + 1}, "W0"), d, d + 1);
    const Eigen::Map<const Vector> c0v(checked(c0, {d}, "c0"), d);
    bloesch::Arrival &a = kernel_->arrival();
    a.anchor = anchor_state;
    a.W.topLeftCorner(d, d + 1) = W0m;
    a.c.head(d) = c0v;
    kernel_->set_anchor_invariants();
  }

  int nodes() const { return kernel_->nodes(); }

  Vector node(int j) {
    require_node(j);
    return bloesch_pack(kernel_->node(j), contacts_);
  }

  nb::tuple arrival() {
    require_nodes();
    bloesch::Arrival &a = kernel_->arrival();
    const size_t d = 15 + 3 * contacts_;
    return nb::make_tuple(bloesch_pack(a.anchor, contacts_), Matrix(a.W.topLeftCorner(d, d + 1)), Vector(a.c.head(d)));
  }

  nb::tuple solve(const nb::dict &policy) {
    require_nodes();
    const Policy p = policy_of(policy);
    Outcome o;
    {
      nb::gil_scoped_release release;
      o = kernel_->solve(p);
    }
    return outcome_tuple(o, kernel_->solve_seconds());
  }

  /// Whether the last factorization serves the covariance (core/policy.hpp; docs/contact_aided_mhe.md, The custom
  /// C++ kernel).
  bool factorized() const { return kernel_->outcome().factorized; }

  bool marginalize() {
    require_nodes();
    refuse_a_slide(kernel_->nodes());
    return kernel_->marginalize();
  }

  bool factorize() {
    require_nodes();
    return kernel_->factorize();
  }

  double cost() const {
    require_nodes();
    return kernel_->cost();
  }

  Matrix node_rows(int j) const {
    require_node(j);
    return rows_of(*kernel_, j);
  }

  /// Adds a sample without solving (the second nullspace test).
  /// Args:
  ///     - a, w, dt: its interval; a None for the first sample
  ///     - y, R_y: all the robot's contacts' points and covariance
  ///     - stance, use: the interval's stance flags and the sample's kinematic use, by bit
  /// Returns:
  ///     - what happened, as step says it
  std::string prepare(const nb::object &a, const nb::object &w, double dt, const Array &y, const Array &R_y,
                      unsigned stance, unsigned use, const nb::object &slip_scale) {
    require_a_started_window();
    bloesch::StepInput in;
    const size_t M = contacts_;
    in.y = checked(y, {M, 3}, "y");
    in.R_y = checked(R_y, {3 * M, 3 * M}, "R_y");
    in.stance = stance;
    in.use = use;
    Array s_;
    if (!slip_scale.is_none()) {
      s_ = array_of(slip_scale, "slip_scale");
      in.slip_scale = checked(s_, {M}, "slip_scale");
    }
    Array a_, w_;
    if (!a.is_none()) {
      a_ = array_of(a, "a");
      w_ = array_of(w, "w");
      in.has_interval = true;
      in.a = checked(a_, {3}, "a");
      in.w = checked(w_, {3}, "w");
      in.dt = dt;
    }
    return result_name(kernel_->prepare(in));
  }

  void apply(const std::vector<Vector> &increments) {
    require_nodes();
    kernel_->apply(flat_increments(increments, *kernel_).data());
  }

  double epsilon(const nb::dict &policy) {
    require_nodes();
    const Policy p = policy_of(policy);
    nb::gil_scoped_release release;
    return kernel_->epsilon(p);
  }

 private:
  void require_nodes() const {
    if (!kernel_->nodes()) throw nb::value_error("no prior: start the kernel first");
  }

  void require_node(int j) const {
    require_nodes();
    refuse_a_node(j, kernel_->nodes());
  }

  /// A window set by hand holds no noise values: it solves and does not take a step.
  void require_a_started_window() const {
    require_nodes();
    if (loaded_) throw nb::value_error("this kernel holds one window, loaded by hand: it takes no step");
  }

  int contacts_;
  bool loaded_ = false;
  std::unique_ptr<bloesch::Kernel> kernel_;
};

/// A window of a script: which state each call is at, for the policy engine's calls alone. A state is a number; a
/// retraction makes the next one. Every call is logged, so two engines that agree make the same calls in the same
/// order.
class ScriptWindow {
 public:
  ScriptWindow(const std::vector<double> &norms, const std::vector<double> &costs, const std::vector<int> &no_retract)
      : norms_(norms), costs_(costs), no_retract_(no_retract) {}

  bool factorize() {
    log_.push_back("f" + std::to_string(state_));
    if (state_ >= static_cast<int>(norms_.size())) throw nb::value_error("the script ran out of states");
    if (!(norms_[state_] == norms_[state_])) return false;
    factorized_at_ = state_;
    return true;
  }
  double step_norm() const { return norms_[factorized_at_]; }
  bool retract() {
    log_.push_back("r" + std::to_string(state_));
    for (int s : no_retract_)
      if (s == state_) return false;
    state_ = ++last_;
    return true;
  }
  void retract_by(double alpha) {
    log_.push_back("t" + std::to_string(state_) + "," + std::to_string(alpha));
    state_ = ++last_;
  }
  double cost() {
    log_.push_back("c" + std::to_string(state_));
    if (state_ >= static_cast<int>(costs_.size())) throw nb::value_error("the script ran out of costs");
    return costs_[state_];
  }
  void save(int slot) { saved_[slot] = state_; }
  void restore(int slot) { state_ = saved_[slot]; }
  void save_step() {}

  int state() const { return state_; }
  const std::vector<std::string> &log() const { return log_; }

 private:
  std::vector<double> norms_, costs_;
  std::vector<int> no_retract_;
  std::vector<std::string> log_;
  int state_ = 0, last_ = 0, factorized_at_ = 0, saved_[3] = {0, 0, 0};
};

}  // namespace

NB_MODULE(_gn, m) {
  m.def("build_info", []() {
    nb::dict info;
    info["cpp_digest"] = LEGGED_CPP_DIGEST;
    info["native_target_sha256"] = LEGGED_NATIVE_TARGET;
    info["march"] = LEGGED_MARCH;
    info["flags"] = LEGGED_FLAGS;
    info["compiler"] = LEGGED_COMPILER;
    info["nanobind"] = LEGGED_NANOBIND;
    // the semantic version, as CMake's find_package(Eigen3) reports it in _gn_build_info.json
#ifdef EIGEN_PATCH_VERSION
    const std::string eigen = std::to_string(EIGEN_MAJOR_VERSION) + "." + std::to_string(EIGEN_MINOR_VERSION) + "." +
                              std::to_string(EIGEN_PATCH_VERSION);
#else
    const std::string eigen = std::to_string(EIGEN_WORLD_VERSION) + "." + std::to_string(EIGEN_MAJOR_VERSION) + "." +
                              std::to_string(EIGEN_MINOR_VERSION);
#endif
    info["eigen"] = nb::str(eigen.c_str());
    info["cplusplus"] = static_cast<long>(__cplusplus);
    info["max_contacts"] = kMaxContacts;
    info["max_steps"] = kMaxSteps;
    info["cxx_flags"] = LEGGED_CXX_FLAGS;
    info["compile_environment"] = LEGGED_COMPILE_ENVIRONMENT;
    return info;
  }, "Reports how this module was built.");

  nb::class_<HartleyKernel>(m, "HartleyKernel", "Hartley's invariant MHE, the whole step (legged/models/hartley.hpp).")
      .def(nb::init<int, int, double, const std::array<double, 3> &, double, double, double, double,
                    const nb::dict &>(),
           nb::arg("horizon"), nb::arg("contacts"), nb::arg("recentre_radius_m"), nb::arg("sigma2_a"),
           nb::arg("sigma2_w"), nb::arg("sigma2_bw"), nb::arg("sigma2_ba"), nb::arg("sigma2_c"), nb::arg("policy"))
      .def("start", &HartleyKernel::start)
      .def("step", &HartleyKernel::step, nb::arg("a").none(), nb::arg("w").none(), nb::arg("dt"), nb::arg("y"),
           nb::arg("R_y"), nb::arg("correct"), nb::arg("remove"), nb::arg("add"),
           nb::arg("slip_scale").none() = nb::none())
      .def("working", &HartleyKernel::working)
      .def("set_window", &HartleyKernel::set_window)
      .def("set_node", &HartleyKernel::set_node)
      .def("set_transition", &HartleyKernel::set_transition)
      .def("set_kinematic", &HartleyKernel::set_kinematic, nb::arg("j"), nb::arg("y").none(), nb::arg("legs"),
           nb::arg("W").none(), nb::arg("placed"))
      .def("set_arrival", &HartleyKernel::set_arrival)
      .def("nodes", &HartleyKernel::nodes)
      .def("node", &HartleyKernel::node)
      .def("arrival", &HartleyKernel::arrival)
      .def("solve", &HartleyKernel::solve)
      .def("factorized", &HartleyKernel::factorized)
      .def("marginalize", &HartleyKernel::marginalize)
      .def("factorize", &HartleyKernel::factorize)
      .def("pivot_ratio", &HartleyKernel::pivot_ratio)
      .def("transition", &HartleyKernel::transition)
      .def("kinematic", &HartleyKernel::kinematic)
      .def("node_rows", &HartleyKernel::node_rows)
      .def("prepare", &HartleyKernel::prepare, nb::arg("a").none(), nb::arg("w").none(), nb::arg("dt"), nb::arg("y"),
           nb::arg("R_y"), nb::arg("correct"), nb::arg("remove"), nb::arg("add"),
           nb::arg("slip_scale").none() = nb::none())
      .def("apply", &HartleyKernel::apply)
      .def("epsilon", &HartleyKernel::epsilon)
      .def("run", &HartleyKernel::run);

  nb::class_<BloeschKernel>(m, "BloeschKernel", "Bloesch's MHE, the whole step (legged/models/bloesch.hpp).")
      .def(nb::init<int, int, const std::array<double, 3> &, double, double, double, const std::array<double, 3> &,
                    const std::array<double, 3> &, const nb::dict &>(),
           nb::arg("horizon"), nb::arg("contacts"), nb::arg("sigma2_a"), nb::arg("sigma2_w"), nb::arg("sigma2_ba"),
           nb::arg("sigma2_bw"), nb::arg("stance"), nb::arg("swing"), nb::arg("policy"))
      .def("start", &BloeschKernel::start)
      .def("step", &BloeschKernel::step, nb::arg("a").none(), nb::arg("w").none(), nb::arg("dt"), nb::arg("y"),
           nb::arg("R_y"), nb::arg("stance"), nb::arg("use"), nb::arg("slip_scale").none() = nb::none())
      .def("working", &BloeschKernel::working)
      .def("set_window", &BloeschKernel::set_window)
      .def("set_node", &BloeschKernel::set_node)
      .def("set_transition", &BloeschKernel::set_transition)
      .def("make_transition", &BloeschKernel::make_transition, nb::arg("j"), nb::arg("a"), nb::arg("w"), nb::arg("dt"),
           nb::arg("stance"), nb::arg("s2a"), nb::arg("s2w"), nb::arg("s2ba"), nb::arg("s2bw"), nb::arg("slip_stance"),
           nb::arg("slip_swing"), nb::arg("slip_scale").none() = nb::none())
      .def("transition_information", &BloeschKernel::transition_information)
      .def("set_kinematic", &BloeschKernel::set_kinematic, nb::arg("j"), nb::arg("y").none(), nb::arg("legs"),
           nb::arg("W").none())
      .def("set_arrival", &BloeschKernel::set_arrival)
      .def("nodes", &BloeschKernel::nodes)
      .def("node", &BloeschKernel::node)
      .def("arrival", &BloeschKernel::arrival)
      .def("solve", &BloeschKernel::solve)
      .def("factorized", &BloeschKernel::factorized)
      .def("marginalize", &BloeschKernel::marginalize)
      .def("factorize", &BloeschKernel::factorize)
      .def("cost", &BloeschKernel::cost)
      .def("node_rows", &BloeschKernel::node_rows)
      .def("prepare", &BloeschKernel::prepare, nb::arg("a").none(), nb::arg("w").none(), nb::arg("dt"), nb::arg("y"),
           nb::arg("R_y"), nb::arg("stance"), nb::arg("use"), nb::arg("slip_scale").none() = nb::none())
      .def("apply", &BloeschKernel::apply)
      .def("epsilon", &BloeschKernel::epsilon);

  nb::module_ debug = m.def_submodule("debug", "What the tests read of the kernel.");
  debug.def("so3_exp", [](const Array &phi) { return Matrix(so3::exp(vec3(phi, "phi"))); });
  debug.def("so3_log", [](const Array &R) {
    Vec3 phi = Vec3::Zero();
    const bool ok = so3::log(mat3(R, "R"), phi);
    return nb::make_tuple(ok, Vector(phi));
  });
  debug.def("so3_jr", [](const Array &phi) { return Matrix(so3::jr(vec3(phi, "phi"))); });
  debug.def("so3_jl_inv", [](const Array &phi) { return Matrix(so3::jl_inv(vec3(phi, "phi"))); });
  debug.def("so3_gamma", [](int n, const Array &w, double dt) {
    if (n < 0 || n > 3) throw nb::value_error("Gamma is defined for n = 0..3");
    so3::Gammas g;
    g.set(vec3(w, "w"), dt);
    const Mat3 out = n == 0 ? g.G0 : n == 1 ? g.G1 : n == 2 ? g.G2 : g.G3;
    return Matrix(out);
  });
  debug.def("c_coefficients", [](double th2) {
    double c1, c2, c3;
    sek3::c_coefficients(th2, c1, c2, c3);
    return nb::make_tuple(c1, c2, c3);
  });
  debug.def("c_block", [](const Array &phi, const Array &rho) {
    return Matrix(sek3::c_block(vec3(phi, "phi"), vec3(rho, "rho")));
  });
  debug.def("k_block", [](const Array &phi, const Array &rho) {
    sek3::JacobianAt at;
    at.set(vec3(phi, "phi"));
    return Matrix(at.k_block(vec3(rho, "rho")));
  });
  debug.def("process_noise", [](const Array &w, const Array &a, double dt, const std::array<double, 3> &s2a, double s2w,
                                double s2bw, double s2ba) {
    Mat15 Q;
    const int terms =
        hartley::process_noise(vec3(w, "w"), vec3(a, "a"), dt, hartley_noise(s2a, s2w, s2bw, s2ba, 1.0), Q);
    return nb::make_tuple(Matrix(Q), terms);
  });
  debug.def("process_noise_exponential", [](const Array &w, const Array &a, double dt, const std::array<double, 3> &s2a,
                                            double s2w, double s2bw, double s2ba) {
    Mat15 Q;
    hartley::process_noise_exponential(vec3(w, "w"), vec3(a, "a"), dt, hartley_noise(s2a, s2w, s2bw, s2ba, 1.0), Q);
    return Matrix(Q);
  });
  debug.def("bias_block", [](const Array &w, const Array &a, double dt) {
    so3::Gammas g;
    const Vec3 w_hat = vec3(w, "w"), a_hat = vec3(a, "a");
    g.set(w_hat, dt);
    hartley::BiasBlock B;
    B.set(w_hat, a_hat, dt, g);
    Matrix out = Matrix::Zero(9, 6);
    out.block<3, 3>(0, 0) = B.Rw;
    out.block<3, 3>(3, 0) = B.vw;
    out.block<3, 3>(3, 3) = B.va;
    out.block<3, 3>(6, 0) = B.pw;
    out.block<3, 3>(6, 3) = B.pa;
    return out;
  });
  debug.def("chain_qr", [](const std::vector<int> &dims, const std::vector<Array> &rows) {
    // the rows of each node, the carried ones left to the sweep; columns d_j, d_{j+1}, the residual
    const int n = static_cast<int>(dims.size());
    if (n < 1 || rows.size() != dims.size()) throw nb::value_error("a chain holds a node or more, with rows for each");
    for (const int d : dims)
      if (d < 1 || d > kMaxDim)
        throw nb::value_error(("a node's size lies in 1 to " + std::to_string(kMaxDim)).c_str());
    ChainQr qr(n);
    qr.begin(n);
    for (int j = 0; j < n; ++j) {
      const int d = dims[j], dn = j + 1 < n ? dims[j + 1] : 0;
      if (rows[j].ndim() != 2 || rows[j].shape(1) != static_cast<size_t>(d + dn + 1))
        throw nb::value_error("rows of a node hold its columns, the next node's and the residual");
      const size_t r = rows[j].shape(0);
      if (r + (j ? d : 0) > static_cast<size_t>(kMaxRows))
        throw nb::value_error(("a node's rows and the carried ones number at most " + std::to_string(kMaxRows))
                                  .c_str());
      const Eigen::Map<const Matrix> A(rows[j].data(), r, d + dn + 1);
      double *M = qr.open(j, d, dn, static_cast<int>(r));
      const int first = qr.first_row();
      for (int c = 0; c < d + dn + 1; ++c)
        for (size_t i = 0; i < r; ++i) M[first + i + static_cast<size_t>(c) * kMaxRows] = A(i, c);
      if (!qr.close()) return nb::make_tuple(false, j);
    }
    if (!qr.back_substitute()) return nb::make_tuple(false, n);
    std::vector<Matrix> diag, next;
    std::vector<Vector> d_out, step;
    using Square = Eigen::Matrix<double, kMaxDim, kMaxDim>;
    for (int j = 0; j < n; ++j) {
      diag.push_back(Eigen::Map<const Square>(qr.r_diag(j)).topLeftCorner(dims[j], dims[j]));
      if (j + 1 < n) next.push_back(Eigen::Map<const Square>(qr.r_next(j)).topLeftCorner(dims[j], dims[j + 1]));
      d_out.push_back(Eigen::Map<const Vector>(qr.rhs(j), dims[j]));
      step.push_back(Eigen::Map<const Vector>(qr.step(j), dims[j]));
    }
    MatD P;
    qr.newest_covariance(P);
    return nb::make_tuple(true, diag, next, d_out, step, qr.step_norm(), Matrix(P));
  });
  debug.def("script", [](const nb::dict &policy, const std::vector<double> &norms, const std::vector<double> &costs,
                         const std::vector<int> &no_retract) {
    ScriptWindow window(norms, costs, no_retract);
    const Outcome o = iterate(window, policy_of(policy));
    return nb::make_tuple(std::string(status_name(o.status)), o.success, norms_of(o), window.state(), window.log(),
                          o.factorized);
  });
  debug.attr("kMaxRows") = kMaxRows;
  debug.attr("kMaxDim") = kMaxDim;
}
