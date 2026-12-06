/// When a Gauss-Newton iteration stops: the mirror of inference/policies.py, comparison by comparison. n is the step in
/// the window metric, |A delta|.
///
///     Converged    sweep, retract, stop when n < tol, or n < floor and n > kStallRatio n_prev; the first step tests
///                  tol only
///     P3           at least min_steps, go on while the last n > tau, at most max_steps; a step that does not shrink at
///                  or above floor is a failure; the second's, if it does not end the run, is judged by the third:
///                  above settled, or none
///     BloeschGN    the Converged rule; from step 2, if n >= backtrack_floor and n > shrink n_prev, retreat along the
///                  previous full step
///     Fixed        exactly k steps
///
/// What happens at a failure, a pivot or a step that is not finite (Window::factorize returns false, or a retraction
/// that overflows), is the policy's too, as in inference/policies.py. A failure at the first factorization is reported
/// as Status::kUndetermined, where the Python raises: no iterate has a factorization.
///
/// The Window type holds the iterate and three stored states (kStart, kFactorized, kPrevious):
///
///     bool factorize()       linearize at the iterate, sweep, back substitute; false on a failure
///     double step_norm()     n of the last factorization
///     bool retract()         the iterate by the last step; false if it overflows
///     void retract_by(a)     the iterate by a times the stored previous step (Armijo's trials, after a restore)
///     double cost()          of the iterate
///     void save(slot)        the iterate into a slot; restore(slot) the reverse
///     void save_step()       the last step, kept for a retreat
#pragma once

#include <array>
#include <cmath>
#include <limits>

namespace legged {

inline constexpr int kMaxSteps = 64;  // the longest a policy runs, inference/gn.py MAX_STEPS; policies.yaml's reach 50
// below the floor, a step that no longer shrinks tenfold is rounding: inference/policies.py STALL_RATIO (CAEKF
// caekf/inmhe/window.py gauss_newton)
inline constexpr double kStallRatio = 0.1;

enum class Status { kConverged, kOneStep, kFixed, kMaxIterations, kInvalid, kUndetermined };

inline const char *status_name(Status status) {
  switch (status) {
    case Status::kConverged: return "converged";
    case Status::kOneStep: return "one_step";
    case Status::kFixed: return "fixed";
    case Status::kMaxIterations: return "max_iterations";
    case Status::kInvalid: return "invalid";
    case Status::kUndetermined: return "undetermined";
  }
  return "";
}

enum class PolicyKind { kConverged, kP3, kBloesch, kFixed };

/// A policy's values, as configs/estimators/policies.yaml has them.
struct Policy {
  PolicyKind kind = PolicyKind::kConverged;
  double tol = 0.0, floor = 0.0, settled = 0.0;  // Converged; floor and settled also P3's, floor BloeschGN's
  bool first_step_on_failure = false;
  int max_steps = 0;                            // all but Fixed
  double tau = 0.0;                             // P3
  int min_steps = 0;
  double backtrack_floor = 0.0, shrink = 0.0, armijo = 0.0;  // BloeschGN
  int max_halvings = 0;
  int k = 0;                                    // Fixed
};

/// Returns what is wrong with a policy, or nullptr: what Outcome holds and which kinds there are. Whoever hands the
/// kernel a policy asks this: the binding (policy_of) and the driver (cpp/examples/driver.cpp).
/// Args:
///     - p: the policy
/// Returns:
///     - the reason, or nullptr
inline const char *policy_error(const Policy &p) {
  switch (p.kind) {
    case PolicyKind::kConverged:
      if (p.max_steps < 1 || p.max_steps > kMaxSteps) return "max_steps is out of the kernel's range";
      if (!std::isfinite(p.tol) || !std::isfinite(p.floor) || p.tol < 0.0 || p.tol > p.floor)
        return "tol must be finite and at most floor";
      return std::isfinite(p.settled) && p.settled >= 0.0 ? nullptr : "settled must be finite and non-negative";
    case PolicyKind::kBloesch:
      if (p.max_steps < 1 || p.max_steps > kMaxSteps) return "max_steps is out of the kernel's range";
      if (!std::isfinite(p.tol) || !std::isfinite(p.floor) || p.tol < 0.0 || p.tol > p.floor)
        return "tol must be finite and at most floor";
      if (!(p.shrink > 0.0 && p.shrink < 1.0) || !(p.armijo > 0.0 && p.armijo < 1.0))
        return "shrink and armijo must lie in (0, 1)";
      if (!std::isfinite(p.backtrack_floor) || p.backtrack_floor < 0.0)
        return "backtrack_floor must be finite and non-negative";
      return p.max_halvings >= 1 ? nullptr : "max_halvings must be at least 1";
    case PolicyKind::kP3:
      if (p.max_steps < 1 || p.max_steps > kMaxSteps) return "max_steps is out of the kernel's range";
      if (p.min_steps < 1 || p.min_steps > p.max_steps) return "min_steps is out of range";
      if (!std::isfinite(p.tau) || p.tau < 0.0 || !std::isfinite(p.floor) || p.floor < 0.0)
        return "tau and floor must be finite and non-negative";
      return std::isfinite(p.settled) && p.settled > 0.0 ? nullptr : "settled must lie above zero";
    case PolicyKind::kFixed:
      return p.k < 1 || p.k > kMaxSteps ? "k is out of the kernel's range" : nullptr;
  }
  return "no stopping policy of this kind";
}

/// What the iteration did: the window is left at the iterate the policy keeps.
struct Outcome {
  Status status = Status::kConverged;
  bool success = false;
  bool factorized = false;  // the last factorization serves the covariance (docs/contact_aided_mhe.md, The custom
                            // C++ kernel)
  int steps = 0;
  std::array<double, kMaxSteps + 2> norms{};

  void add(double n) { norms[steps++] = n; }
  double last() const { return norms[steps - 1]; }
};

inline constexpr int kStart = 0, kFactorized = 1, kPrevious = 2;

namespace detail {

inline constexpr double kInfinity = std::numeric_limits<double>::infinity();

template <class Window>
Outcome finish(Outcome out, Status status, bool success, bool factorized) {
  out.status = status;
  out.success = success;
  out.factorized = factorized;
  return out;
}

/// The outcome of a run that reached its cap: an iterate that does not factorize gives way to the last that did.
template <class Window>
Outcome at_the_cap(Window &window, Outcome out) {
  if (!window.factorize()) {
    window.restore(kFactorized);
    out.add(kInfinity);
    return finish<Window>(out, Status::kMaxIterations, false, false);
  }
  return finish<Window>(out, Status::kMaxIterations, false, true);
}

template <class Window>
Outcome converged(Window &window, const Policy &policy) {
  Outcome out;
  window.save(kStart);
  double last = kInfinity;
  bool failed = false, any = false;
  for (int it = 0; it < policy.max_steps; ++it) {
    if (!window.factorize()) {
      failed = true;
      break;
    }
    window.save(kFactorized);
    any = true;
    if (!window.retract()) {
      failed = true;
      break;
    }
    const double norm = window.step_norm();
    out.add(norm);
    if (norm < policy.tol || (norm < policy.floor && norm > kStallRatio * last))
      return finish<Window>(out, Status::kConverged, true, true);
    last = norm;
  }
  if (failed) {
    if (!any) return finish<Window>(out, Status::kUndetermined, false, false);
    out.add(kInfinity);
    window.restore(kFactorized);
  }
  if (policy.first_step_on_failure && policy.max_steps > 1 && !(out.last() < policy.settled)) {
    if (out.steps == 2 && out.last() == kInfinity) {  // the state after one step is the one that failed
      window.restore(kStart);
      return finish<Window>(out, Status::kMaxIterations, false, false);
    }
    window.restore(kStart);
    if (!window.factorize() || !window.retract()) return finish<Window>(out, Status::kUndetermined, false, false);
    return finish<Window>(out, Status::kMaxIterations, false, false);
  }
  if (out.last() == kInfinity) return finish<Window>(out, Status::kMaxIterations, false, false);
  return at_the_cap(window, out);
}

template <class Window>
Outcome p3(Window &window, const Policy &policy) {
  Outcome out;
  window.save(kStart);
  bool any = false, second_grew = false;
  for (int it = 0; it < policy.max_steps; ++it) {
    if (!window.factorize()) {
      if (!any) return finish<Window>(out, Status::kUndetermined, false, false);
      window.restore(kStart);
      return finish<Window>(out, Status::kInvalid, false, false);
    }
    window.save(kFactorized);
    any = true;
    if (!window.retract()) {
      window.restore(kStart);
      return finish<Window>(out, Status::kInvalid, false, false);
    }
    const double norm = window.step_norm();
    const bool grew = it >= 1 && norm >= out.last() && norm >= policy.floor;
    out.add(norm);
    if ((it >= 2 && grew) || (second_grew && norm > policy.settled)) {
      window.restore(kStart);
      return finish<Window>(out, Status::kInvalid, false, false);
    }
    second_grew = it == 1 && grew;
    if (it + 1 >= policy.min_steps && norm <= policy.tau) return finish<Window>(out, Status::kConverged, true, true);
  }
  if (second_grew) {  // no third step to answer for it
    window.restore(kStart);
    return finish<Window>(out, Status::kInvalid, false, false);
  }
  return at_the_cap(window, out);
}

/// Goes back along a full step until the Armijo line is met; returns false if no trial meets it, the iterate then
/// where it was.
template <class Window>
bool retreat(Window &window, double last, const Policy &policy) {
  window.save(kFactorized);  // the full step, which stands if no trial meets the line
  window.restore(kPrevious);
  const double base = window.cost();
  double alpha = 1.0;
  for (int i = 0; i < policy.max_halvings; ++i) {
    alpha *= 0.5;
    window.restore(kPrevious);
    window.retract_by(alpha);
    if (window.cost() <= base - policy.armijo * alpha * last * last) return true;
  }
  window.restore(kFactorized);
  return false;
}

template <class Window>
Outcome bloesch(Window &window, const Policy &policy) {
  Outcome out;
  double last = kInfinity;
  bool has_previous = false;
  for (int it = 0; it < policy.max_steps; ++it) {
    bool swept = window.factorize();
    if (!swept && !has_previous) return finish<Window>(out, Status::kUndetermined, false, false);
    double norm = swept ? window.step_norm() : kInfinity;
    const bool wanting = !swept || (norm >= policy.backtrack_floor && norm > policy.shrink * last);
    if (has_previous && wanting) {
      retreat(window, last, policy);
      if (!window.factorize()) {
        window.restore(kPrevious);
        out.add(kInfinity);
        return finish<Window>(out, Status::kMaxIterations, false, false);
      }
      norm = window.step_norm();
    }
    window.save(kPrevious);
    window.save_step();
    has_previous = true;
    if (!window.retract()) return finish<Window>(out, Status::kUndetermined, false, false);  // the Python raises here
    out.add(norm);
    if (norm < policy.tol || (norm < policy.floor && norm > kStallRatio * last))
      return finish<Window>(out, Status::kConverged, true, true);
    last = norm;
  }
  if (!window.factorize()) {
    window.restore(kPrevious);
    out.add(kInfinity);
    return finish<Window>(out, Status::kMaxIterations, false, false);
  }
  return finish<Window>(out, Status::kMaxIterations, false, true);
}

template <class Window>
Outcome fixed(Window &window, const Policy &policy) {
  Outcome out;
  for (int it = 0; it < policy.k; ++it) {
    if (!window.factorize() || !window.retract()) return finish<Window>(out, Status::kUndetermined, false, false);
    out.add(window.step_norm());
  }
  // the last step is not small, so the covariance has a fresh sweep: at N = 0 one step is the filter
  return finish<Window>(out, policy.k == 1 ? Status::kOneStep : Status::kFixed, true, false);
}

}  // namespace detail

/// Runs one policy from a window's current states.
/// Args:
///     - window: holds the iterate (the comment at the top of this file)
///     - policy: the policy
/// Returns:
///     - the outcome
template <class Window>
Outcome iterate(Window &window, const Policy &policy) {
  switch (policy.kind) {
    case PolicyKind::kConverged: return detail::converged(window, policy);
    case PolicyKind::kP3: return detail::p3(window, policy);
    case PolicyKind::kBloesch: return detail::bloesch(window, policy);
    case PolicyKind::kFixed: return detail::fixed(window, policy);
  }
  return Outcome{};
}

}  // namespace legged
