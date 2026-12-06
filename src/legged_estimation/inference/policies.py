r"""
When a Gauss-Newton iteration stops, as named frozen dataclasses, with one engine (iterate) for every solver that runs
step by step: the reference Gauss-Newton, the acados outer loop and the custom kernel's mirror. n is the step
in the window metric, |A \delta|, the Gauss-Newton decrease being n^2 / 2. Fatrop and the acados Bloesch solver stop
internally and do not use it.

    Converged    sweep, retract, stop when n < tol, or n < floor and n > n_prev / 10: the rounding floor
                 the first step tests tol only
    P3           at least min_steps, go on while the last n > tau, at most max_steps
    BloeschGN    the Converged rule; from step 2, if n >= backtrack_floor and n > shrink n_prev, retreat along the
                 previous full step
    Fixed        exactly k steps

A floor test needs a floor: a step that shrinks less above it, or grows, is not convergence. Only a
window that has a cost may retreat; Hartley's has none, and its full steps are the first-estimate iteration. A retreat
always goes back: its first trial is alpha = 1/2, since the rule fired because the full step was found wanting, and it
halves until the Armijo line is met, cost <= cost_prev - armijo alpha n_prev^2. If no trial meets the line the full step
stands and is swept again.

What happens at a failure is the policy's too. A failure is a pivot, or a step that is not finite: the triangular solve
raises on a pivot or a number that is not finite, and the retraction on a step whose square overflows. A failure at the
first factorization raises under every policy that has a failure path (CAEKF caekf/inmhe/window.py): no iterate has a
factorization, and the covariance needs one.

    Converged    with first_step_on_failure, CAEKF's guard: a run that ends at the cap or fails, with its last step not
                 below settled, goes back to the start and keeps the state after one step, a filter's kind of estimate,
                 and reports the failure; if that state itself did not factorize, the start. Without the guard it keeps
                 the last iterate that factorized.
    P3           a failure, or a step that does not shrink at or above floor: keeps the warm start,
                 marks it invalid. A second step has one excuse: on a start far from the origin the first step's small
                 turn moves the states metres along the lever arm, the second puts that right and may exceed the first,
                 and the third is at rounding (tests/inference/gn/test_numerics.py test_a_weak_prior). So a second step
                 that does not shrink and does not end the run is judged by the third: above settled, or no third step,
                 is the failure. At the cap it keeps its last iterate and reports max_iterations: no step has failed the
                 rule, and the plan's list of failures does not name the cap.
    BloeschGN    a failed sweep from step 2 retreats like a full step that was found wanting; if that does not help it
                 keeps the last iterate that factorized. At the cap it keeps its last iterate.

An iterate kept at the cap was never factorized, and what comes next asks for its covariance: one that does not
factorize gives way to the last that did, the failure counted in the steps. Only the cap costs this extra sweep.

The comparisons, for the mirror: n < tol, n < floor, n > STALL_RATIO n_prev, n > tau, n >= backtrack_floor,
n > shrink n_prev,
n < settled, and a step that does not shrink is n >= n_prev and n >= floor; the second's is judged at step 3,
n > settled.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from legged_estimation.problems.protocol import WindowProblem

# below the floor, a step that no longer shrinks tenfold is rounding: CAEKF caekf/inmhe/window.py gauss_newton, the
# kernel's kStallRatio (cpp/include/legged/core/policy.hpp)
STALL_RATIO = 0.1


@dataclass(frozen=True)
class Converged:
    """
    To the step tolerance or the rounding floor.
    """

    tol: float
    floor: float
    max_steps: int
    first_step_on_failure: bool
    settled: float  # a last step below this is close to the fixed point though not at the stop rule

    def __post_init__(self) -> None:
        if self.tol > self.floor:
            raise ValueError(f"tol {self.tol} above floor {self.floor}: the floor test would be dead")
        if self.max_steps < 1:
            raise ValueError(f"max_steps {self.max_steps}: a run takes at least one step")


@dataclass(frozen=True)
class P3:
    """
    The custom kernel's rule: a fixed minimum of steps, more only if the last one was large.
    """

    tau: float
    min_steps: int
    max_steps: int
    floor: float  # a step below this may grow: it is rounding, not a failure
    settled: float  # a third step at or below this answers for a second that grew: Converged's settled

    def __post_init__(self) -> None:
        if self.min_steps > self.max_steps:
            raise ValueError(f"min_steps {self.min_steps} above max_steps {self.max_steps}: every window would fail")
        if self.max_steps < 1:
            raise ValueError(f"max_steps {self.max_steps}: a run takes at least one step")
        if not self.settled > 0.0:
            raise ValueError(f"settled {self.settled}: no third step would answer for a second that grew")


@dataclass(frozen=True)
class BloeschGN:
    """
    The Converged rule with a backtracking when the step stops shrinking, for a window with a cost.
    """

    tol: float
    floor: float
    max_steps: int
    backtrack_floor: float
    shrink: float
    armijo: float
    max_halvings: int

    def __post_init__(self) -> None:
        if self.tol > self.floor:
            raise ValueError(f"tol {self.tol} above floor {self.floor}: the floor test would be dead")
        if not 0.0 < self.shrink < 1.0 or not 0.0 < self.armijo < 1.0:
            raise ValueError(f"shrink {self.shrink} and armijo {self.armijo} must lie in (0, 1)")
        if self.max_steps < 1:
            raise ValueError(f"max_steps {self.max_steps}: a run takes at least one step")


@dataclass(frozen=True)
class Fixed:
    """
    Exactly k steps; one step per window is a mode, not a failure.
    """

    k: int

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"k {self.k}: a run takes at least one step")


@dataclass(frozen=True)
class Outcome:
    """
    What the iteration did.
    """

    problem: object  # the window at its last iterate
    status: str  # converged, one_step, fixed, max_iterations, invalid
    success: bool
    step_norms: tuple[float, ...]


_FAILURES = (np.linalg.LinAlgError, ValueError)


def _at_the_cap(problem: WindowProblem, factorized: WindowProblem, norms: list[float], factorize: Callable) -> Outcome:
    """
    The outcome of a run that reached its cap (module docstring).
    """
    try:
        factorize(problem)
    except _FAILURES:
        return Outcome(factorized, "max_iterations", False, (*norms, np.inf))
    return Outcome(problem, "max_iterations", False, tuple(norms))


def _converged(problem: WindowProblem, policy: Converged, factorize: Callable) -> Outcome:
    start, factorized = problem, None
    norms: list[float] = []
    last = np.inf
    try:
        for _ in range(policy.max_steps):
            factors = factorize(problem)
            step = factors.step()
            factorized = problem
            problem = problem.retract(step)
            norm = factors.step_norm()
            norms.append(norm)
            if norm < policy.tol or (norm < policy.floor and norm > STALL_RATIO * last):
                return Outcome(problem, "converged", True, tuple(norms))
            last = norm
    except _FAILURES:
        if factorized is None:
            raise
        norms.append(np.inf)
        problem = factorized
    if policy.first_step_on_failure and policy.max_steps > 1 and not norms[-1] < policy.settled:
        if len(norms) == 2 and norms[-1] == np.inf:  # the state after one step is the one that failed
            return Outcome(start, "max_iterations", False, tuple(norms))
        factors = factorize(start)
        return Outcome(start.retract(factors.step()), "max_iterations", False, tuple(norms))
    if norms[-1] == np.inf:  # the iterate that failed was left above
        return Outcome(problem, "max_iterations", False, tuple(norms))
    return _at_the_cap(problem, factorized, norms, factorize)


def _p3(problem: WindowProblem, policy: P3, factorize: Callable) -> Outcome:
    start, factorized = problem, None
    norms: list[float] = []
    second_grew = False
    try:
        for it in range(policy.max_steps):
            factors = factorize(problem)
            step = factors.step()  # a pivot or a residual that is not finite raises here, in the triangular solve
            factorized = problem
            problem = problem.retract(step)
            norm = factors.step_norm()
            grew = it >= 1 and norm >= norms[-1] and norm >= policy.floor
            norms.append(norm)
            if (it >= 2 and grew) or (second_grew and norm > policy.settled):
                return Outcome(start, "invalid", False, tuple(norms))
            second_grew = it == 1 and grew
            if it + 1 >= policy.min_steps and norm <= policy.tau:
                return Outcome(problem, "converged", True, tuple(norms))
    except _FAILURES:
        if factorized is None:
            raise
        return Outcome(start, "invalid", False, tuple(norms))
    if second_grew:  # no third step to answer for it
        return Outcome(start, "invalid", False, tuple(norms))
    return _at_the_cap(problem, factorized, norms, factorize)


def _sweep(problem: WindowProblem, factorize: Callable) -> tuple[list[np.ndarray], float]:
    factors = factorize(problem)
    return factors.step(), factors.step_norm()


def _retreat(previous: WindowProblem, step: list[np.ndarray], last: float, policy: BloeschGN) -> WindowProblem | None:
    """
    Goes back along a full step until the Armijo line is met (module docstring); returns None if no trial meets it.
    """
    alpha, base = 1.0, previous.cost()
    for _ in range(policy.max_halvings):
        alpha *= 0.5
        try:
            candidate = previous.retract([alpha * d for d in step])
            cost = candidate.cost()
        except _FAILURES:
            continue
        if cost <= base - policy.armijo * alpha * last * last:
            return candidate
    return None


def _bloesch(problem: WindowProblem, policy: BloeschGN, factorize: Callable) -> Outcome:
    norms: list[float] = []
    last = np.inf
    previous, previous_step = None, None
    for _ in range(policy.max_steps):
        try:
            step, norm = _sweep(problem, factorize)
        except _FAILURES:
            if previous is None:
                raise
            step, norm = None, np.inf
        wanting = step is None or (norm >= policy.backtrack_floor and norm > policy.shrink * last)
        if previous is not None and wanting:
            try:
                accepted = _retreat(previous, previous_step, last, policy)
                problem = problem if accepted is None else accepted
                step, norm = _sweep(problem, factorize)
            except _FAILURES:
                return Outcome(previous, "max_iterations", False, (*norms, np.inf))
        previous, previous_step = problem, step
        problem = problem.retract(step)
        norms.append(norm)
        if norm < policy.tol or (norm < policy.floor and norm > STALL_RATIO * last):
            return Outcome(problem, "converged", True, tuple(norms))
        last = norm
    return _at_the_cap(problem, previous, norms, factorize)


def _fixed(problem: WindowProblem, policy: Fixed, factorize: Callable) -> Outcome:
    norms = []
    for _ in range(policy.k):
        factors = factorize(problem)
        problem = problem.retract(factors.step())
        norms.append(factors.step_norm())
    return Outcome(problem, "one_step" if policy.k == 1 else "fixed", True, tuple(norms))


def iterate(problem: WindowProblem, policy: Converged | P3 | BloeschGN | Fixed, factorize: Callable) -> Outcome:
    """
    Runs one policy from a window's current states.
    Args:
        - problem: the window
        - policy: Converged, P3, BloeschGN or Fixed
        - factorize: linearizes and factorizes a window; returns an object with step() and step_norm()
    Returns:
        - the outcome
    """
    if isinstance(policy, Converged):
        return _converged(problem, policy, factorize)
    if isinstance(policy, P3):
        return _p3(problem, policy, factorize)
    if isinstance(policy, BloeschGN):
        if not problem.has_cost:
            raise ValueError(f"{problem.family}'s window has no cost: it cannot backtrack")
        return _bloesch(problem, policy, factorize)
    if isinstance(policy, Fixed):
        return _fixed(problem, policy, factorize)
    raise ValueError(f"unknown policy {policy!r}")
