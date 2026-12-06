r"""
The stopping policies on scripted sequences of steps, with no model: a fake window whose position is a list of
retractions, a factorization that returns the next scripted step. Each rule fires where its page says, each failure
leaves what its policy says, and a floor test needs a floor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from legged_estimation.inference.policies import BloeschGN, Converged, Fixed, P3, iterate
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions, newest_covariance
from legged_estimation.problems.elimination import ChainFactors, chain_qr
from legged_estimation.problems.protocol import FactorBlock


@dataclass(frozen=True)
class FakeWindow:
    """
    A window that remembers its retractions: its scalar state moves by each increment, and its cost is what the script
    says.
    """

    x: float = 0.0
    path: tuple[float, ...] = ()
    costs: dict = field(default_factory=dict, hash=False)
    family = "fake"
    has_cost = True

    def retract(self, increments):
        d = float(increments[0][0])
        return FakeWindow(self.x + d, (*self.path, d), self.costs)

    def cost(self) -> float:
        return self.costs[round(self.x, 12)]


def script(norms):
    """
    Returns a factorization that gives each scripted step in turn; a step is its norm, an exception raises.
    """
    it = iter(norms)

    def factorize(_):
        n = next(it)
        if isinstance(n, Exception):
            raise n
        return ChainFactors([np.eye(1)], [np.zeros((1, 0))], [np.array([-float(n)])])

    return factorize


BG = BloeschGN(1e-10, 1e-6, 20, backtrack_floor=1e-3, shrink=0.5, armijo=1e-4, max_halvings=30)


def test_converged_stops_below_the_tolerance_on_the_first_step():
    out = iterate(FakeWindow(), Converged(1e-10, 1e-6, 20, True, 1e-3), script([1e-11]))
    assert out.status == "converged" and out.success and out.step_norms == (1e-11,) and out.problem.path == (1e-11,)


def test_the_first_step_tests_the_tolerance_only():
    out = iterate(FakeWindow(), Converged(1e-10, 1e-6, 20, True, 1e-3), script([1e-7, 1e-11]))
    assert out.step_norms == (1e-7, 1e-11)


def test_converged_stops_at_the_floor_when_the_step_stops_shrinking():
    out = iterate(FakeWindow(), Converged(1e-10, 1e-6, 20, True, 1e-3), script([1e-2, 2e-7, 1e-7]))
    assert out.status == "converged" and out.step_norms == (1e-2, 2e-7, 1e-7)


def test_a_step_that_shrinks_tenfold_below_the_floor_goes_on():
    out = iterate(FakeWindow(), Converged(1e-10, 1e-6, 20, True, 1e-3), script([1e-2, 1e-4, 1e-7, 1e-9, 1e-11]))
    assert out.step_norms == (1e-2, 1e-4, 1e-7, 1e-9, 1e-11)


def test_a_step_that_grows_or_shrinks_slowly_above_the_floor_is_not_convergence():
    out = iterate(FakeWindow(), Converged(1e-10, 1e-6, 4, True, 1e-3), script([1e-1, 9e-2, 2e-1, 1e-1, 0.5, 0.5]))
    assert out.status == "max_iterations" and not out.success and len(out.step_norms) == 4


def test_converged_at_the_cap_with_a_large_last_step_keeps_one_step_from_the_start():
    out = iterate(FakeWindow(), Converged(1e-10, 1e-6, 3, True, 1e-3), script([0.5, 0.4, 0.3, 0.25]))
    assert out.status == "max_iterations" and not out.success and out.problem.path == (0.25,)
    assert out.step_norms == (0.5, 0.4, 0.3)


def test_converged_at_the_cap_with_a_small_last_step_keeps_its_last_iterate():
    out = iterate(FakeWindow(), Converged(1e-10, 1e-6, 2, True, 1e-3), script([0.5, 1e-4, 0.25]))
    assert not out.success and out.problem.path == (0.5, 1e-4) and out.step_norms == (0.5, 1e-4)


def test_the_guard_can_be_turned_off_and_one_step_is_left_alone():
    out = iterate(FakeWindow(), Converged(1e-12, 1e-8, 2, False, 1e-3), script([0.5, 0.4, 0.3]))
    assert not out.success and out.problem.path == (0.5, 0.4)
    out = iterate(FakeWindow(), Converged(1e-10, 1e-6, 1, True, 1e-3), script([0.5, 0.25]))
    assert not out.success and out.problem.path == (0.5,)


@pytest.mark.parametrize("failure", [np.linalg.LinAlgError("pivot"), ValueError("Log near pi"), np.inf])
def test_a_converged_run_that_leaves_the_domain_goes_back_and_reports_it(failure):
    out = iterate(FakeWindow(), Converged(1e-10, 1e-6, 20, True, 1e-3), script([0.5, 0.4, failure, 0.25]))
    assert out.status == "max_iterations" and not out.success and out.problem.path == (0.25,)
    assert out.step_norms == (0.5, 0.4, np.inf)


@pytest.mark.parametrize("failure", [np.linalg.LinAlgError("pivot"), ValueError("Log near pi"), np.inf])
def test_a_failure_at_the_state_after_one_step_keeps_the_start(failure):
    """
    The guard's one step leads to the state that failed: the start is what stays.
    """
    out = iterate(FakeWindow(), Converged(1e-10, 1e-6, 20, True, 1e-3), script([0.5, failure]))
    assert out.status == "max_iterations" and not out.success and out.problem.path == () and out.step_norms == (0.5,
                                                                                                                np.inf)


@pytest.mark.parametrize("failure", [np.linalg.LinAlgError("pivot"), ValueError("Log near pi"), np.inf])
def test_without_the_guard_a_failure_keeps_the_last_iterate_that_factorized(failure):
    out = iterate(FakeWindow(), Converged(1e-12, 1e-8, 5, False, 1e-3), script([0.5, 0.4, failure]))
    assert out.status == "max_iterations" and not out.success and out.problem.path == (0.5,)
    assert out.step_norms == (0.5, 0.4, np.inf)


@pytest.mark.parametrize("policy", [Converged(1e-10, 1e-6, 20, True, 1e-3), Converged(1e-12, 1e-8, 50, False, 1e-3),
                                    BloeschGN(1e-10, 1e-6, 20, 1e-3, 0.5, 1e-4, 30), P3(0.03, 2, 4, 1e-6, 1e-3)])
def test_a_failure_at_the_first_factorization_raises(policy):
    """
    No iterate has a factorization, and the covariance needs one (CAEKF caekf/inmhe/window.py).
    """
    with pytest.raises(np.linalg.LinAlgError):
        iterate(FakeWindow(), policy, script([np.linalg.LinAlgError("pivot")]))


def test_the_comparisons_at_their_thresholds():
    """
    Each rule's strictness, for the C++ mirror: a step exactly at a threshold.
    """
    # n < tol
    converged = Converged(1e-10, 1e-6, 20, True, 1e-3)
    assert iterate(FakeWindow(), converged, script([1e-10, 1e-11])).step_norms == (1e-10, 1e-11)
    assert iterate(FakeWindow(), converged, script([2e-6, 1e-6, 1e-12])).step_norms == (2e-6, 1e-6,
                                                                                       # n < floor
                                                                                       1e-12)
    x = 2e-6
    assert iterate(FakeWindow(), converged, script([x, 0.1 * x, 1e-12])).step_norms == (x, 0.1 * x,
                                                                                       # n > n_prev /
                                                                                       # 10
                                                                                                         1e-12)
    # BloeschGN's own copy of the rule
    assert iterate(FakeWindow(), BG, script([1e-10, 1e-11])).step_norms == (1e-10, 1e-11)
    assert iterate(FakeWindow(), BG, script([2e-6, 1e-6, 1e-12])).step_norms == (2e-6, 1e-6, 1e-12)
    assert iterate(FakeWindow(), BG, script([x, 0.1 * x, 1e-12])).step_norms == (x, 0.1 * x, 1e-12)
    # n < settled keeps the iterate
    at_settled = iterate(FakeWindow(), Converged(1e-10, 1e-6, 2, True, 1e-3), script([0.5, 1e-3, 0.25]))
    assert at_settled.problem.path == (0.25,)
    # go on while n > tau
    assert iterate(FakeWindow(), P3(0.03, 2, 4, 1e-6, 1e-3), script([0.5, 0.03])).status == "converged"
    costs = {0.0: 1.0, 0.25: 0.9}
    tie = iterate(FakeWindow(costs=costs), BG, script([0.5, 0.25, 1e-12]))  # n > shrink n_prev retreats
    assert tie.problem.path == (0.5, 0.25, 1e-12)


def test_p3_takes_two_steps_and_stops_if_the_last_is_small():
    out = iterate(FakeWindow(), P3(0.03, 2, 4, 1e-6, 1e-3), script([0.5, 0.01]))
    assert out.status == "converged" and out.problem.path == (0.5, 0.01)


def test_p3_tests_tau_only_from_its_minimum():
    out = iterate(FakeWindow(), P3(0.03, 2, 4, 1e-6, 1e-3), script([1e-3, 5e-4, 9.0]))
    assert out.problem.path == (1e-3, 5e-4)


@pytest.mark.parametrize("steps", [[0.7, 0.5, 0.6], [0.7, 0.5, 0.5], [1e-5, 5e-7, 1e-6], [1e-2, 1e-3, 2e-3],
                                   [0.7, 0.5, 0.4, 0.4]])
def test_p3_keeps_the_warm_start_when_a_step_does_not_shrink_at_or_above_its_floor(steps):
    """
    p3's numerical failures: a step that does not shrink, read from the third on.
    """
    out = iterate(FakeWindow(), P3(1e-9, 2, 4, 1e-6, 1e-3), script(steps))
    assert out.status == "invalid" and not out.success and out.problem.path == () and out.step_norms == tuple(steps)


def test_p3_lets_the_second_step_exceed_the_first():
    """
    A start far from the origin: the first step's small turn moves the states along the lever arm, the second puts that
    right, and the third is at rounding (tests/inference/gn/test_numerics.py test_a_weak_prior).
    """
    out = iterate(FakeWindow(), P3(0.03, 2, 4, 1e-6, 1e-3), script([5.0, 7.0, 1e-7]))
    assert out.status == "converged" and out.success and out.problem.path == (5.0, 7.0, 1e-7)
    # at settled, which is not above it
    out = iterate(FakeWindow(), P3(0.03, 2, 4, 1e-6, 1e-3), script([5.0, 7.0, 1e-3]))
    assert out.status == "converged" and out.success and out.problem.path == (5.0, 7.0, 1e-3)
    out = iterate(FakeWindow(), P3(0.03, 2, 4, 1e-6, 1e-3), script([1e-5, 2e-5]))  # at or below tau it ends the run
    assert out.status == "converged" and out.success and out.problem.path == (1e-5, 2e-5)
    out = iterate(FakeWindow(), P3(0.03, 2, 2, 1e-6, 1e-3), script([1e-5, 2e-5]))
    assert out.status == "converged" and out.success and out.problem.path == (1e-5, 2e-5)
    out = iterate(FakeWindow(), P3(0.03, 4, 6, 1e-6, 1e-3), script([5.0, 7.0, 1e-3, 1e-4]))  # judged, and it goes on
    assert out.status == "converged" and out.success and out.problem.path == (5.0, 7.0, 1e-3, 1e-4)
    out = iterate(FakeWindow(), P3(0.03, 2, 4, 1e-6, 0.02), script([5.0, 7.0, 0.02]))  # the policy's own settled
    assert out.status == "converged" and out.success and out.problem.path == (5.0, 7.0, 0.02)


@pytest.mark.parametrize("steps", [[5.0, 7.0, 1.0], [5.0, 5.0, 1.0], [5.0, 7.0, 0.03], [5.0, 7.0, 1.01e-3],
                                   [14700.0, 23300.0, 22500.0, 11000.0], [106.0, 554.0, 0.02995]])
def test_p3_keeps_the_warm_start_when_the_third_step_does_not_answer_for_a_second_that_grew(steps):
    """
    Steps that grow once and shrink without settling, or that land below tau a long way from the warm start, as the
    last here did 207 m from the truth at a start 2 km from the origin: a second step's excuse is a third at settled.
    """
    out = iterate(FakeWindow(), P3(0.03, 2, 4, 1e-6, 1e-3), script(steps))
    assert out.status == "invalid" and not out.success and out.problem.path == () and out.step_norms == tuple(steps[:3])
    out = iterate(FakeWindow(), P3(0.03, 2, 4, 1e-6, 0.02), script([5.0, 7.0, 0.0201]))  # the policy's own settled
    assert out.status == "invalid"


@pytest.mark.parametrize("settled", [0.0, -1e-3, float("nan")])
def test_p3_refuses_a_settled_no_third_step_could_meet(settled):
    with pytest.raises(ValueError, match="no third step would answer"):
        P3(0.03, 2, 4, 1e-6, settled)


def test_p3_with_no_third_step_keeps_the_warm_start_after_a_second_that_grew():
    out = iterate(FakeWindow(), P3(0.03, 2, 2, 1e-6, 1e-3), script([5.0, 7.0]))
    assert out.status == "invalid" and not out.success and out.problem.path == ()
    out = iterate(FakeWindow(), P3(0.03, 2, 2, 1e-6, 1e-3), script([7.0, 5.0, 1.0]))
    assert out.status == "max_iterations" and not out.success and out.problem.path == (7.0, 5.0)


def test_p3_lets_a_step_below_its_floor_grow():
    out = iterate(FakeWindow(), P3(0.03, 2, 4, 1e-6, 1e-3), script([1e-9, 2e-9]))
    assert out.status == "converged" and out.success and out.problem.path == (1e-9, 2e-9)
    out = iterate(FakeWindow(), P3(1e-12, 2, 4, 1e-6, 1e-3), script([1e-8, 1e-9, 2e-9, 1e-13]))
    assert out.status == "converged" and out.success and out.problem.path == (1e-8, 1e-9, 2e-9, 1e-13)
    out = iterate(FakeWindow(), P3(1e-12, 2, 4, 1e-6, 1e-3), script([1e-9, 2e-9, 1e-11, 1e-13]))  # none to judge
    assert out.status == "converged" and out.success and out.problem.path == (1e-9, 2e-9, 1e-11, 1e-13)


def test_p3_goes_on_while_the_last_step_is_large_and_stops_at_its_cap():
    out = iterate(FakeWindow(), P3(0.03, 2, 4, 1e-6, 1e-3), script([0.5, 0.2, 0.1, 0.02]))
    assert out.status == "converged" and out.problem.path == (0.5, 0.2, 0.1, 0.02)


def test_p3_at_its_cap_with_a_large_step_keeps_its_last_iterate_and_says_so():
    out = iterate(FakeWindow(), P3(0.03, 2, 4, 1e-6, 1e-3), script([0.5, 0.2, 0.1, 0.05, 0.04]))
    assert out.status == "max_iterations" and not out.success and out.problem.path == (0.5, 0.2, 0.1, 0.05)


@pytest.mark.parametrize("failure", [np.linalg.LinAlgError("pivot"), np.inf, np.nan])
def test_p3_keeps_the_warm_start_on_a_failure(failure):
    out = iterate(FakeWindow(), P3(0.03, 2, 4, 1e-6, 1e-3), script([0.5, failure]))
    assert out.status == "invalid" and not out.success and out.problem.path == ()


def test_fixed_takes_exactly_its_steps_and_reports_one_step_as_a_mode():
    out = iterate(FakeWindow(), Fixed(3), script([0.5, 0.0, 1e3]))
    assert out.status == "fixed" and out.success and out.problem.path == (0.5, 0.0, 1e3)
    out = iterate(FakeWindow(), Fixed(1), script([0.5]))
    assert out.status == "one_step" and out.success


def test_bloesch_takes_full_steps_while_they_contract():
    out = iterate(FakeWindow(), BG, script([0.5, 0.1, 1e-3, 1e-12]))
    assert out.status == "converged" and out.problem.path == (0.5, 0.1, 1e-3, 1e-12)


def test_bloesch_backtracks_the_previous_full_step_when_the_step_stops_shrinking():
    r"""
    The step at 0.5 gives 0.4 > 0.5 * 0.5: from the start of the previous step, half of it has a cost below the Armijo
    line; then a fresh factorization at the accepted point.
    """
    costs = {0.0: 1.0, 0.25: 0.9}
    out = iterate(FakeWindow(costs=costs), BG, script([0.5, 0.4, 0.01, 1e-12]))
    assert out.problem.path == (0.25, 0.01, 1e-12) and out.step_norms == (0.5, 0.01, 1e-12)


def test_bloesch_halves_until_the_armijo_line_is_met():
    costs = {0.0: 1.0, 0.25: 1.0, 0.125: 1.0 - 1e-4 * 0.25 * 0.25}
    out = iterate(FakeWindow(costs=costs), BG, script([0.5, 0.4, 1e-12]))
    assert out.problem.path == (0.125, 1e-12)


def test_bloesch_does_not_backtrack_below_its_floor():
    out = iterate(FakeWindow(), BG, script([1e-3, 9e-4, 1e-4, 1e-12]))
    assert out.problem.path == (1e-3, 9e-4, 1e-4, 1e-12)
    # a first step at the floor is tested too: 1e-3 is not below it
    costs = {0.0: 1.0, 5e-4: 0.5}
    out = iterate(FakeWindow(costs=costs), BG, script([1e-3, 1e-3, 1e-12]))
    assert out.problem.path == (5e-4, 1e-12)


def test_bloesch_at_its_cap_keeps_its_last_iterate():
    out = iterate(FakeWindow(), BloeschGN(1e-10, 1e-6, 3, 1e-3, 0.5, 1e-4, 30), script([1.0, 0.4, 0.1, 0.05]))
    assert out.status == "max_iterations" and not out.success and out.problem.path == (1.0, 0.4, 0.1)


def test_bloesch_stops_at_the_floor_when_the_step_stops_shrinking():
    out = iterate(FakeWindow(), BG, script([1e-2, 2e-7, 1e-7]))
    assert out.status == "converged" and out.step_norms == (1e-2, 2e-7, 1e-7)


def test_bloesch_goes_on_below_the_floor_while_the_step_shrinks_tenfold():
    out = iterate(FakeWindow(), BG, script([1e-2, 1e-4, 1e-7, 1e-9, 1e-11]))
    assert out.step_norms == (1e-2, 1e-4, 1e-7, 1e-9, 1e-11)


def test_bloesch_with_no_trial_on_the_line_keeps_the_full_step_and_sweeps_it_again():
    """
    A retreat's first trial is half the step, and when no trial meets the line the full step stands.
    """
    costs = {0.0: 1.0, 0.25: 1.0, 0.125: 1.0}
    policy = BloeschGN(1e-10, 1e-6, 20, 1e-3, 0.5, 1e-4, 2)
    out = iterate(FakeWindow(costs=costs), policy, script([0.5, 0.4, 0.3, 1e-12]))
    assert out.problem.path == (0.5, 0.3, 1e-12) and out.step_norms == (0.5, 0.3, 1e-12)


@pytest.mark.parametrize("failure", [np.linalg.LinAlgError("pivot"), ValueError("Log near pi"), np.inf])
def test_a_failed_sweep_of_bloesch_retreats_like_a_step_found_wanting(failure):
    costs = {0.0: 1.0, 0.25: 0.9}
    out = iterate(FakeWindow(costs=costs), BG, script([0.5, failure, 0.01, 1e-12]))
    assert out.status == "converged" and out.problem.path == (0.25, 0.01, 1e-12) and out.step_norms == (0.5, 0.01,
                                                                                                        1e-12)


@pytest.mark.parametrize("failure", [np.linalg.LinAlgError("pivot"), ValueError("Log near pi"), np.inf])
def test_bloesch_keeps_the_last_iterate_that_factorized_when_the_retreat_does_not_help(failure):
    costs = {0.0: 1.0, 0.25: 1.0, 0.125: 1.0}
    policy = BloeschGN(1e-10, 1e-6, 20, 1e-3, 0.5, 1e-4, 2)
    out = iterate(FakeWindow(costs=costs), policy, script([0.5, failure, failure]))
    assert out.status == "max_iterations" and not out.success and out.problem.path == () and out.step_norms == (0.5,
                                                                                                                np.inf)
    costs = {0.0: 1.0, 0.25: 0.9}
    out = iterate(FakeWindow(costs=costs), BG, script([0.5, 0.4, failure]))
    assert out.status == "max_iterations" and not out.success and out.problem.path == () and out.step_norms == (0.5,
                                                                                                                np.inf)
    costs = {0.6: 1.0, 0.62: 0.9}
    out = iterate(FakeWindow(costs=costs), BG, script([0.5, 0.1, 0.04, failure, failure]))
    assert out.status == "max_iterations" and not out.success and out.problem.path == (0.5, 0.1)
    assert out.step_norms == (0.5, 0.1, 0.04, np.inf)


@dataclass(frozen=True)
class FallsOffAStep:
    r"""
    A window with one factor whose Jacobian vanishes away from the start: every factorization there fails, as a real
    window's does outside its domain. The start has a factorization and a covariance.
    """

    x: float = 0.0
    family = "fake"
    has_cost = True
    tangent_dims = (1,)
    nodes = ("node",)

    def linearize(self):
        return [FactorBlock("arrival", (0,), np.array([self.x - 1.0]), (np.array([[1.0 if self.x == 0.0 else 0.0]]),))]

    def retract(self, increments):
        return FallsOffAStep(self.x + float(increments[0][0]))

    def cost(self) -> float:
        return 1.0


@pytest.mark.parametrize("policy", [BloeschGN(1e-10, 1e-6, 20, 1e-3, 0.5, 1e-4, 3),
                                    Converged(1e-10, 1e-6, 20, True, 1e-3), Converged(1e-12, 1e-8, 50, False, 1e-3)])
def test_a_persistent_failure_leaves_a_window_with_a_covariance(policy):
    """
    Through the reference solver: the window it returns can be factorized again, which is what the estimator asks of it
    next.
    """
    solution = ReferenceGN().solve(FallsOffAStep(), ReferenceOptions(policy))
    assert not solution.success and solution.status == "max_iterations" and solution.step_norms[-1] == np.inf
    assert solution.problem.x == 0.0
    assert newest_covariance(solution.problem).shape == (1, 1)


class FallsAtTheEnd:
    """
    Steps that shrink too slowly to stop, and an iterate past the k-th with no factorization.
    """

    def __init__(self, k: int) -> None:
        self.k, self.calls = k, 0

    def __call__(self, problem):
        if len(problem.path) >= self.k:
            raise np.linalg.LinAlgError("pivot")
        return ChainFactors([np.eye(1)], [np.zeros((1, 0))], [np.array([-0.9 ** len(problem.path)])])


@pytest.mark.parametrize("policy", [BloeschGN(1e-10, 1e-6, 3, 1e-9, 0.95, 1e-4, 30), P3(1e-3, 2, 3, 1e-6, 1e-3),
                                    Converged(1e-12, 1e-8, 3, False, 1e-3)])
def test_an_iterate_at_the_cap_that_does_not_factorize_gives_way_to_the_last_that_did(policy):
    out = iterate(FakeWindow(), policy, FallsAtTheEnd(3))
    assert out.status == "max_iterations" and not out.success
    assert len(out.problem.path) == 2 and out.step_norms[-1] == np.inf and len(out.step_norms) == 4


@pytest.mark.filterwarnings("ignore:overflow:RuntimeWarning")
def test_a_failed_sweep_after_an_overflow_does_not_reach_the_retraction():
    """
    The norm of a huge step overflows, and the failed sweep's infinity is not above it: it still counts as a failure.
    """
    costs = {0.0: 1.0, 5e199: 0.5}
    failure = np.linalg.LinAlgError("pivot")
    policy = BloeschGN(1e-10, 1e-6, 20, 1e-3, 0.5, 1e-4, 1)
    out = iterate(FakeWindow(costs=costs), policy, script([1e200, failure, failure]))
    assert out.status == "max_iterations" and out.problem.path == () and out.step_norms == (np.inf, np.inf)


def test_a_policy_refuses_numbers_that_contradict_each_other():
    with pytest.raises(ValueError, match="min_steps"):
        P3(0.03, 9, 4, 1e-6, 1e-3)
    with pytest.raises(ValueError, match="tol"):
        Converged(1e-3, 1e-9, 20, True, 1e-3)
    with pytest.raises(ValueError, match="tol"):
        BloeschGN(1e-3, 1e-9, 20, 1e-3, 0.5, 1e-4, 30)
    with pytest.raises(ValueError, match="shrink"):
        BloeschGN(1e-10, 1e-6, 20, 1e-3, 5.0, 1e-4, 30)
    with pytest.raises(ValueError, match="armijo"):
        BloeschGN(1e-10, 1e-6, 20, 1e-3, 0.5, 7.0, 30)
    assert Converged(0.0, 0.0, 3, True, 1e-3).tol == 0.0


def test_only_a_window_with_a_cost_may_backtrack():
    @dataclass(frozen=True)
    class NoCost(FakeWindow):
        has_cost = False
        family = "no cost"

    with pytest.raises(ValueError, match="no cost's|no cost"):
        iterate(NoCost(), BG, script([0.5]))


def test_an_unknown_policy_is_refused():
    with pytest.raises(ValueError, match="unknown policy"):
        iterate(FakeWindow(), "fixed", script([0.5]))


def test_the_reference_solver_reports_the_outcome():
    """
    On one linear factor one step is the solution, the next one is zero.
    """

    @dataclass(frozen=True)
    class Linear:
        x: np.ndarray
        family = "linear"
        has_cost = True
        tangent_dims = (2,)

        def linearize(self):
            return [FactorBlock("arrival", (0,), self.x - np.array([1.0, 2.0]), (np.eye(2),))]

        def retract(self, increments):
            return Linear(self.x + increments[0])

    solution = ReferenceGN().solve(Linear(np.zeros(2)), ReferenceOptions(Converged(1e-10, 1e-6, 20, True, 1e-3)))
    assert solution.status == "converged" and solution.success and solution.iterations == 2
    assert solution.factorized_at == "final"
    assert np.array_equal(solution.problem.x, [1.0, 2.0])
    assert solution.step_norms[0] == pytest.approx(np.sqrt(5.0), rel=1e-14) and solution.seconds > 0.0
    assert chain_qr(solution.problem.linearize(), [2]).step_norm() == 0.0
