/// The MHE of Bloesch's model, the whole estimator step (estimators/moving_horizon.py, estimators/bloesch_mhe.py,
/// problems/bloesch/*.py; docs/contact_aided_mhe.md), every block in closed form, the invariant arrival and the
/// current kinematics only. Increments (dp, dv, dth, dc_i, db_a, db_w), the attitude on the right, R Exp(dth):
///
///     u_p = R^T (p' - p - dt v - 1/2 dt^2 g)     e_p = u_p - 1/2 dt^2 a_hat
///     u_v = R^T (v' - v - dt g)                  e_v = u_v - dt a_hat
///     u_c = R^T (c' - c)                         e_c = u_c
///     e_th = Log(Exp(w_hat dt)^T R^T R')         e_b = b' - b
///     d e_p = [u_p]x dth - R^T dp - dt R^T dv + R^T dp' + 1/2 dt^2 db_a
///     d e_v = [u_v]x dth - R^T dv + R^T dv' + dt db_a
///     d e_c = [u_c]x dth - R^T dc + R^T dc'
///     d e_th = J_r^-1(e_th) dth' - J_l^-1(e_th) Exp(w_hat dt)^T dth + J_l^-1(e_th) J_r(w_hat dt) dt db_w
///     e^y_i = y_i - h_i, h_i = R^T (c_i - p)     d e^y_i = -[h_i]x dth + R^T dp - R^T dc_i
///
/// The arrival W_0 xi + c_0, with xi = (R^T up, R^T v, h_i, b_a, b_w)(x) - (...)(x^a), p - p^a, psi - psi^a:
///
///     Xi: [R^T up]x dth;  [R^T v]x dth + R^T dv;  [h_i]x dth + R^T dc_i - R^T dp;  db_a;  db_w;  dp;  dpsi
///     psi - psi^a = atan2(a_x h_y - a_y h_x, a_x h_x + a_y h_y)     (h_x, h_y), (a_x, a_y): R e_1's top two of x, x^a
///     d(h_x, h_y) = top two rows of -R [e_1]x dth
///     d psi = (h_x d h_y - h_y d h_x) / (h_x^2 + h_y^2)        which the anchor's heading only offsets
///     W_0' = T_22 Xi^+                                               Xi^+ = R^-1 Q^T by QR, at the new anchor
///
/// The transition's whitener is frozen at the estimate of x_j when created, and Q_B (models/bloesch/process.py) splits:
/// (p, v, b_a) by axis, (th, b_w) together, each contact by axis, so a row group is whitened alone: the rows differ
/// from the Python's by an orthogonal factor, and W^T W is the same.
#pragma once

#include <cstdint>
#include <memory>

#include "legged/core/chain_qr.hpp"
#include "legged/core/policy.hpp"
#include "legged/core/whiten.hpp"
#include "legged/lie/sek3.hpp"

namespace legged::bloesch {

using Mat6 = Eigen::Matrix<double, 6, 6>;

/// One state, all the robot's contacts in its order.
struct State {
  Vec3 p = Vec3::Zero(), v = Vec3::Zero();
  Mat3 R = Mat3::Identity();
  Vec3 c[kMaxContacts];
  Vec3 ba = Vec3::Zero(), bw = Vec3::Zero();
};

/// The noise densities of one robot (models/sensors.py ImuNoise, SlipNoise).
struct Noise {
  double s2a[3], s2w, s2ba, s2bw;
  double stance[3], swing[3];
};

/// One IMU interval and its frozen whitener.
struct Transition {
  Vec3 a, w;
  double dt = 0.0;
  Mat3 Waxis[3];                  // on (p_i, v_i, b_a,i), lower triangular
  Mat6 Wrot;                      // on (th, b_w), lower triangular
  Vec3 wc[kMaxContacts];          // on each contact, by axis
};

/// The kinematic measurements of one state.
struct Kinematic {
  int k = 0;
  std::int8_t legs[kMaxContacts] = {};
  Vec3 y[kMaxContacts];
  KinematicMatrix W;
  bool coupled = false;
};

/// The arrival.
struct Arrival {
  State anchor;
  Eigen::Matrix<double, kMaxDim, kMaxDim + 1> W;  // W_0, shape (d, d + 1)
  Eigen::Matrix<double, kMaxDim, 1> c;
  Eigen::Matrix<double, kMaxDim, 1> phi;  // the invariants at the anchor, 12 + 3m
};

/// A kernel's settings.
struct Settings {
  int horizon = 0, contacts = 0;
  Noise noise{};
  Policy policy{};
};

/// One sample's inputs. y and R_y hold all the robot's contacts.
struct StepInput {
  bool has_interval = false;
  const double *a = nullptr, *w = nullptr;
  double dt = 0.0;
  const double *y = nullptr;    // shape (M, 3), row-major
  const double *R_y = nullptr;  // shape (3M, 3M)
  unsigned stance = 0, use = 0;  // the interval's stance flags and the sample's kinematic use, by bit
  const double *slip_scale = nullptr;  // each contact's scale of the stance density over the interval, or 1
};

enum class StepResult { kSolved, kBadInput, kBadNoise, kUndetermined };

/// Sets the frozen whitener of an interval (models/bloesch/process.py Q_body).
/// Args:
///     - t: the transition, its a, w, dt set; its whiteners on return
///     - x: the estimate at its start
///     - stance: its stance flags, by bit
///     - noise: the densities
///     - m: the number of contacts
///     - slip_scale: each contact's scale of the stance density, shape (m,), or nullptr for 1; a swing contact keeps
///       the swing density
/// Returns:
///     - false: not positive definite
bool make_transition(Transition &t, const State &x, unsigned stance, const Noise &noise, int m,
                     const double *slip_scale = nullptr);

/// Returns Xi at x, shape (16 + 3m, 15 + 3m).
/// Args:
///     - x: the state
///     - m: its number of contacts
Eigen::Matrix<double, kMaxDim + 1, kMaxDim> invariant_jacobian(const State &x, int m);

/// The estimator.
class Kernel {
 public:
  /// Args:
  ///     - settings: its settings, checked by the caller
  explicit Kernel(const Settings &settings);

  /// Sets the prior at the first sample.
  /// Args:
  ///     - x0: the prior mean
  ///     - P0: its covariance, shape (15 + 3m, 15 + 3m)
  /// Returns:
  ///     - false: a prior that is not finite or not positive definite
  bool start(const State &x0, const MatD &P0);

  /// Takes one sample.
  /// Args:
  ///     - in: its inputs
  /// Returns:
  ///     - what happened
  StepResult step(const StepInput &in);

  /// Adds a sample to the window and slides it, without solving: step is this and solve.
  /// Args:
  ///     - in: its inputs
  /// Returns:
  ///     - what happened; kSolved: it is ready to solve
  StepResult prepare(const StepInput &in);

  /// Solves the window as it stands by a policy.
  /// Args:
  ///     - policy: the policy
  /// Returns:
  ///     - its outcome; factorized false where the last step was too large for the factorization before it to serve
  ///       the covariance: this model's Hessian moves with the states, at first order (docs/contact_aided_mhe.md,
  ///       The custom C++ kernel)
  Outcome solve(const Policy &policy);

  /// Returns the distance of the current states from the window's solution in its own metric, on a copy, as Hartley's
  /// (models/hartley.hpp): the last factorization is lost.
  /// Args:
  ///     - policy: the policy to the solution
  /// Returns:
  ///     - in posterior standard deviations; infinity if the policy did not stop by its rule
  double epsilon(const Policy &policy);

  /// Moves every node by an increment of each (the minimum-norm steps of the second nullspace test).
  /// Args:
  ///     - d: per node, kMaxDim apart
  void apply(const double *d);

  const Outcome &outcome() const { return outcome_; }
  const State &newest() const { return node(n_ - 1); }

  /// Reads the newest state's covariance, with a fresh sweep where the outcome asks for one.
  /// Args:
  ///     - P: filled, shape (15 + 3m, 15 + 3m)
  /// Returns:
  ///     - false: the state does not factorize
  bool covariance(MatD &P);

  double solve_seconds() const { return solve_seconds_; }
  double step_seconds() const { return step_seconds_; }

  // what the policy engine reads (core/policy.hpp)
  bool factorize();
  double step_norm() const { return qr_.step_norm(); }
  bool retract();
  void retract_by(double alpha);
  double cost() const;
  void save(int slot);
  void restore(int slot);
  void save_step();

  // the window, for the debug interface
  int nodes() const { return n_; }
  int capacity() const { return capacity_; }
  int factors_dim(int) const { return kBase + 3 * m_ + kBiases; }
  int contacts() const { return m_; }
  State &node(int j) { return slots_[(first_ + j) % capacity_].x; }
  const State &node(int j) const { return slots_[(first_ + j) % capacity_].x; }
  Transition &transition(int j) { return slots_[(first_ + j) % capacity_].t; }
  Kinematic &kinematic(int j) { return slots_[(first_ + j) % capacity_].f; }
  const Kinematic &kinematic(int j) const { return slots_[(first_ + j) % capacity_].f; }
  Arrival &arrival() { return arrival_; }
  const ChainQr &factors() const { return qr_; }

  /// Sets how many nodes the window holds, from the first slot: the debug interface loads them.
  void set_nodes(int n);
  void set_anchor_invariants();
  bool marginalize();

  /// Sets the kinematic factor of the used contacts.
  /// Args:
  ///     - f: the factor, filled
  ///     - y, R_y: as in StepInput
  ///     - use: the contacts it holds, by bit
  /// Returns:
  ///     - false: their covariance is not positive definite
  bool make_kinematic(Kinematic &f, const double *y, const double *R_y, unsigned use) const;

  /// Writes the family's rows of node j, as a factorization writes them.
  /// Args:
  ///     - j: the node
  ///     - M: column-major, lda = kMaxRows, zero
  /// Returns:
  ///     - the number of rows, 0 on a failure
  int node_rows(int j, double *M) const;

 private:
  struct Slot {
    State x;
    Transition t;
    Kinematic f;
  };

  struct Snapshot {
    int first = 0, n = 0;
    bool taken = false, has_kin0 = false;
    Kinematic kin0{};
  };

  Snapshot snapshot(bool save_kin0);
  void rollback(const Snapshot &s);
  StepResult prepare_in_place(const StepInput &in);
  bool fill_arrival(const State &x, double *M, int row, int residual) const;
  void fill_kinematic(const Kinematic &f, const State &x, double *M, int row, int residual) const;
  bool fill_transition(const State &a, const State &b, const Transition &t, double *M, int row, int next_column,
                       int residual) const;
  bool arrival_residual(const State &x, Eigen::Matrix<double, kMaxDim + 1, 1> &xi) const;

  Settings settings_;
  int m_, capacity_, first_ = 0, n_ = 0;
  std::unique_ptr<Slot[]> slots_;
  std::unique_ptr<State[]> saved_[4], backup_nodes_, retract_nodes_;
  std::unique_ptr<double[]> saved_step_, increments_;
  ChainQr qr_;
  NodeQr marginal_;
  AlignedDoubles marginal_matrix_;
  Arrival arrival_, backup_arrival_;
  Vec3 gravity_, up_;
  double solve_seconds_ = 0.0, step_seconds_ = 0.0;
  bool taken_ = false;  // a sample has been taken since start: the next needs its interval
  Outcome outcome_;
};

}  // namespace legged::bloesch
