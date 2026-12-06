/// The invariant MHE of Hartley's model, the whole estimator step (estimators/moving_horizon.py,
/// estimators/hartley_inmhe.py, problems/hartley/*.py; docs/contact_aided_mhe.md), in body-frame increments. With
/// delta = Ad_X d, Exp(delta) X = X Exp(d), so Gauss-Newton takes the same steps to the same fixed point as in left
/// increments, and by the group-affine property the factors' Jacobians no longer see the pose:
///
///     d r_j / d d_{j+1} = J_r^-1(r)
///     d r_j / d d_j = -J_l^-1(r) Phi^L_g
///     d r_j / d dtheta_j = -J_l^-1(r) B
///     d e^y_i / d d = [-[h_i]x, 0, I, -I]                      h_i = R^T (c_i - p)
///     e^0 = W~_0 Log(X_a^-1 X_s)[S_0] + c_0                    W~_0 = W_0 Ad_{X_a}
///     d e^0 / d d_s = W~_0 Ad_{X_a^-1 X_s} S_0                 the arrival's Jacobian kept at the anchor, on d
///
/// and P = Ad_F (R_kk^T R_kk)^-1 Ad_F^T in the left increment, F the state of the last factorization. The window and
/// its working frame are the Python's, and so are the failure paths, as far as docs/solvers.md says. Contacts lie in
/// columns in the order they were added. Nothing in the loop allocates.
#pragma once

#include <cstdint>
#include <memory>

#include "legged/core/chain_qr.hpp"
#include "legged/core/policy.hpp"
#include "legged/core/whiten.hpp"
#include "legged/lie/sek3.hpp"
#include "legged/models/process_noise.hpp"

namespace legged::hartley {

/// One state: the group part, the biases and which contact lies in each column.
struct State {
  Mat3 R = Mat3::Identity();
  Vec3 v = Vec3::Zero(), p = Vec3::Zero();
  Vec3 c[kMaxContacts];
  Vec3 bw = Vec3::Zero(), ba = Vec3::Zero();
  int m = 0;
  std::int8_t legs[kMaxContacts] = {};

  int dim() const { return kBase + 3 * m + kBiases; }
  int biases() const { return kBase + 3 * m; }
  int column_of(int leg) const {
    for (int i = 0; i < m; ++i)
      if (legs[i] == leg) return i;
    return -1;
  }
};

/// One IMU interval and its frozen whitener: the rows of the contacts decouple from the rest, so W = L^-1 of Q^L on (R,
/// v, p, b_w, b_a) and 1 / sqrt(s_i sigma_c^2 dt) on contact i, s_i the front end's scale of its stance density.
struct Transition {
  Vec3 a, w;
  double dt = 0.0;
  int m = 0;  // the contacts in both states, the first m columns of the next
  int columns[kMaxContacts] = {};  // their columns in the first state
  double wf[kMaxContacts] = {};  // each kept contact's whitener, by its index among the m
  Mat15 W;
};

/// The kinematic measurements of one state.
struct Kinematic {
  int k = 0;
  std::int8_t legs[kMaxContacts] = {};  // ascending
  Vec3 y[kMaxContacts];  // of the measured contacts
  KinematicMatrix W;  // lower triangular, whitens the stacked rows
  bool coupled = false;  // an off-diagonal block is not zero
  std::int8_t placed[kMaxContacts] = {};  // of the measured: added at this state
};

/// The arrival on the body-frame increment at its anchor, coordinates (R, v, p, its contacts, b_w, b_a).
struct Arrival {
  State anchor;
  int q = 0, m = 0;
  int columns[kMaxContacts] = {};  // of its contacts, in the anchor
  Eigen::Matrix<double, kMaxDim, kMaxDim> W;  // W~_0
  Eigen::Matrix<double, kMaxDim, 1> c;
};

/// A kernel's settings.
struct Settings {
  int horizon = 0, contacts = 0;
  double recentre_radius_m = 0.0;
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
  unsigned correct = 0, remove = 0, add = 0;  // the contact events (models/sensors.py contact_step), by bit
  const double *slip_scale = nullptr;  // each robot contact's scale of the stance density over the interval, or 1
};

enum class StepResult { kSolved, kBadInput, kBadEvents, kBadNoise, kUndetermined };

/// The estimator.
class Kernel {
 public:
  /// Args:
  ///     - settings: its settings, checked by the caller
  explicit Kernel(const Settings &settings);

  /// Sets the prior at the first sample.
  /// Args:
  ///     - x0: the prior mean, world frame, no contacts
  ///     - P0: its covariance in the left increment, on (R, v, p, b_w, b_a)
  /// Returns:
  ///     - false: a prior that is not finite or not positive definite
  bool start(const State &x0, const Mat15 &P0);

  /// Takes one sample.
  /// Args:
  ///     - in: its inputs
  /// Returns:
  ///     - what happened: kSolved also when the policy's outcome is a failure it kept an iterate for
  StepResult step(const StepInput &in);

  /// Adds a sample to the window, slides it and moves its working frame, without solving: step is this and solve.
  /// Args:
  ///     - in: its inputs
  /// Returns:
  ///     - what happened; kSolved: it is ready to solve
  StepResult prepare(const StepInput &in);

  /// Solves the window as it stands, from its current states, by a policy.
  /// Args:
  ///     - policy: the policy
  /// Returns:
  ///     - its outcome
  Outcome solve(const Policy &policy);

  /// Returns the distance of the current states from the window's fixed point in its own metric, on a copy: the policy
  /// runs from them and the states go back (inference/window_metric.py). The last factorization is lost: a covariance
  /// read after this has a sweep of its own.
  /// Args:
  ///     - policy: the policy to the fixed point
  /// Returns:
  ///     - in posterior standard deviations; infinity if the policy did not stop by its rule
  double epsilon(const Policy &policy);

  /// Moves every node by an increment of each, in body-frame coordinates (the minimum-norm steps of the second
  /// nullspace test).
  /// Args:
  ///     - d: per node, kMaxDim apart
  void apply(const double *d);

  /// Returns the outcome of the last solve.
  const Outcome &outcome() const { return outcome_; }

  /// Returns the newest state, working frame.
  const State &newest() const { return node(n_ - 1); }

  /// Returns the working frame's origin in the world.
  const Vec3 &origin() const { return origin_; }

  /// Reads the newest state's covariance in the left increment, working frame, with a fresh sweep where the outcome
  /// asks for one.
  /// Args:
  ///     - P: filled, shape (d, d)
  /// Returns:
  ///     - false: the state does not factorize
  bool covariance(MatD &P);

  /// Returns the seconds in the last solve and the last step, which holds no covariance.
  double solve_seconds() const { return solve_seconds_; }
  double step_seconds() const { return step_seconds_; }

  // what the policy engine reads (core/policy.hpp)
  bool factorize();
  double step_norm() const { return qr_.step_norm(); }
  bool retract();
  void retract_by(double) {}
  double cost() const { return 0.0; }
  void save(int slot);
  void restore(int slot);
  void save_step() {}

  // the window, for the debug interface: nodes in order from the oldest
  int nodes() const { return n_; }
  int capacity() const { return capacity_; }
  int factors_dim(int j) const { return node(j).dim(); }
  State &node(int j) { return slots_[(first_ + j) % capacity_].x; }
  const State &node(int j) const { return slots_[(first_ + j) % capacity_].x; }
  Transition &transition(int j) { return slots_[(first_ + j) % capacity_].t; }
  Kinematic &kinematic(int j) { return slots_[(first_ + j) % capacity_].f; }
  Arrival &arrival() { return arrival_; }
  const ChainQr &factors() const { return qr_; }

  /// Sets how many nodes the window holds, from the first slot: the debug interface loads them.
  void set_nodes(int n);
  void set_origin(const Vec3 &origin) { origin_ = origin; }
  bool marginalize();
  void translate(const Vec3 &t);

  /// Writes the family's rows of node j, as a factorization writes them: the arrival, the kinematics, the transition
  /// on (R, v, p, b_w, b_a), then its contacts.
  /// Args:
  ///     - j: the node
  ///     - M: column-major, lda = kMaxRows, zero
  /// Returns:
  ///     - the number of rows, 0 on a failure
  int node_rows(int j, double *M) const;

  /// Sets an interval's readings and its frozen whitener.
  /// Args:
  ///     - t: the transition, filled
  ///     - x: the estimate at its start
  ///     - remove: the contacts that leave the state in it, by bit
  ///     - a, w: its readings, shape (3,)
  ///     - slip_scale: each robot contact's scale of the stance density, shape (M,), or nullptr for 1
  ///     - dt: its length, s
  /// Returns:
  ///     - false: Q^L is not positive definite
  bool make_transition(Transition &t, const State &x, unsigned remove, const double *a, const double *w,
                       const double *slip_scale, double dt) const;

  /// Sets the kinematic factor of the measured contacts.
  /// Args:
  ///     - f: the factor, filled
  ///     - y, R_y: as in StepInput
  ///     - measured: the contacts it holds, by bit
  ///     - placed: those of them added at this state, by bit
  /// Returns:
  ///     - false: their covariance is not positive definite
  bool make_kinematic(Kinematic &f, const double *y, const double *R_y, unsigned measured, unsigned placed) const;

  /// Fills the arrival's W~_0 from the left increment's.
  /// Args:
  ///     - W0: W_0 on S_0 at the arrival's anchor
  void arrival_from_left(const MatD &W0);

  /// Reads the arrival's W_0 in the left increment.
  /// Args:
  ///     - W0: filled, shape (q, q)
  void arrival_to_left(MatD &W0) const;

 private:
  struct Slot {
    State x;
    Transition t;
    Kinematic f;
  };

  struct Snapshot {
    int first = 0, n = 0;
    bool taken = false, has_kin0 = false;
    Vec3 origin = Vec3::Zero();
    Kinematic kin0{};
  };

  Snapshot snapshot(bool save_kin0);
  void rollback(const Snapshot &s);
  StepResult prepare_in_place(const StepInput &in);
  bool place_first(const StepInput &in);
  bool append(const StepInput &in);
  bool fill_arrival(const State &x, double *M, int row, int residual) const;
  void fill_kinematic(const Kinematic &f, const State &x, double *M, int row, int residual) const;
  bool fill_transition(const State &a, const State &b, const Transition &t, double *M, int row, int next_column,
                       const int *map_b, int residual) const;

  Settings settings_;
  int capacity_, first_ = 0, n_ = 0;
  std::unique_ptr<Slot[]> slots_;
  std::unique_ptr<State[]> saved_[4], backup_nodes_, retract_nodes_;
  std::unique_ptr<double[]> increments_;
  ChainQr qr_;
  NodeQr marginal_;
  AlignedDoubles marginal_matrix_;
  Arrival arrival_, backup_arrival_;
  State factorized_;
  Vec3 gravity_, origin_ = Vec3::Zero();
  double solve_seconds_ = 0.0, step_seconds_ = 0.0;
  bool taken_ = false;  // a sample has been taken since start: the next needs its interval
  Outcome outcome_;
};

}  // namespace legged::hartley
