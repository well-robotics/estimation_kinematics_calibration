r"""
Hartley's window on acados: one SQP iteration is one reference Gauss-Newton step, by the plan's criterion with the
window's own conditioning; the slots no factor weighs stay at zero, a translation changes nothing, nothing of the last
window reaches this one; and acados's failures are the engine's.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from comparisons import larger
from legged_estimation.inference.acados.hartley import AcadosHartley, AcadosHartleyOptions
from legged_estimation.inference.acados.stages import AT_THE_CAP, STAGES, StageSolver, solver_name
from legged_estimation.inference.gn_loop import qp_step
from legged_estimation.inference.native.claim import CLAIMED
from legged_estimation.inference.native.guard import check_mapped, expected_libraries
from legged_estimation.inference.policies import Converged, Fixed
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions, factorize
from legged_estimation.inference.window_metric import distance, reference_metric
from legged_estimation.problems.hartley.slots import slot_index, slot_stages, stage_layout, stage_states, window_scale
from window_logs import (HARTLEY, SHARE, hartley_windows, high_rate_window, normal_equations, one_step_criterion,
                         one_window_per_length, qp_blocks, sample)
from bounds import assert_cmp

pytestmark = pytest.mark.acados
OPTIONS = AcadosHartleyOptions(HARTLEY)
CASES = [("quadruped", None, None), ("biped", None, None), ("biped", SHARE, None), ("biped", SHARE, "four"),
         ("quadruped", SHARE, "walk")]  # the last holds correlated contacts with a gap, (0, 2, 3) of four
SOLVER = AcadosHartley()  # one acados solver per window size, for the whole session


@pytest.mark.parametrize("layout,share,pattern", CASES)
def test_one_iteration_is_one_reference_step(layout, share, pattern, rng):
    """
    At a window's start, where the arrival's xi is zero once it has slid; at states moved away, where the anchor's
    Jacobian and the exact one part but the bound is large with the step; and at its fixed point, where the reference's
    step is rounding and the bound is at its tightest: an arrival taken from automatic derivatives shows there.
    """
    worst, ratio = 0.0, 0.0
    second, kappa = {"start": 0.0, "moved": 0.0, "fixed_point": 0.0}, {"start": 0.0, "moved": 0.0, "fixed_point": 0.0}
    for window in sample(hartley_windows(layout, 5, share, pattern=pattern)[0]):
        stages = slot_stages(window)
        moved = stages.window.retract([0.02 * rng.normal(size=d) for d in stages.window.tangent_dims])
        fixed_point = ReferenceGN().solve(stages.window, ReferenceOptions(HARTLEY)).problem
        for name, at in (("start", stages.window), ("moved", moved), ("fixed_point", fixed_point)):
            step, reference = qp_step(stages, at, SOLVER.qp), factorize(at)
            c = one_step_criterion(at, stages, step, reference)
            assert c["error"] <= c["bound"]
            worst, ratio = larger(worst, c["error"]), larger(ratio, c["error"] / c["bound"])
            second[name], kappa[name] = larger(second[name], c["second"]), larger(kappa[name], c["kappa"])
    tag = f"hartley.{layout}.{share}.{pattern or 'contact_changes'}"
    assert_cmp(f"{tag}.one_step", worst, 3e-6,
               note="|A (delta - delta_ref)|, each window under its own bound. Over 40 draws at moved states at most "
               "1.68e-6, at starts 4.1e-7; a window not moved to its base reads at least 5.09e-6")
    assert_cmp(f"{tag}.one_step_over_its_bound", ratio, 1.0, note="1e-9 + 10 u kappa(Lambda_s) |A delta_ref|")
    for name in second:
        pass


@pytest.mark.parametrize("layout,share,pattern", CASES)
@pytest.mark.parametrize("steps", [2, 3, 5])
def test_k_iterations_are_the_references_k_steps(layout, share, pattern, steps):
    worst = 0.0
    for window in sample(hartley_windows(layout, 5, share, pattern=pattern)[0]):
        ours = SOLVER.solve(window, AcadosHartleyOptions(Fixed(steps)))
        theirs = ReferenceGN().solve(window, ReferenceOptions(Fixed(steps)))
        assert ours.status == "fixed" and ours.iterations == steps
        worst = larger(worst, distance(ours.problem, theirs.problem, reference_metric(theirs.problem.normalized())))
    assert_cmp(f"hartley.{layout}.{share}.{pattern or 'contact_changes'}.steps{steps}", worst, 3e-8,
               note="posterior standard deviations")


@pytest.mark.parametrize("layout,share,pattern", CASES)
def test_the_outer_loop_stops_where_the_reference_does(layout, share, pattern):
    """
    To the rounding floor, under the same policy. Each step's norm as the normal equations' rounding allows: at most
    2e-8 apart on first steps up to 7.6, 1.1e-6 on a later step of 0.4, 1.8e-9 at the floor.
    """
    worst, steps = 0.0, 0.0
    for window in sample(hartley_windows(layout, 5, share, pattern=pattern)[0]):
        ours = SOLVER.solve(window, OPTIONS)
        theirs = ReferenceGN().solve(window, ReferenceOptions(HARTLEY))
        assert ours.success and ours.status == "converged" and ours.factorized_at == "final"
        assert ours.newest_covariance is None and ours.iterations == len(ours.step_norms)
        worst = larger(worst, distance(ours.problem, theirs.problem, reference_metric(theirs.problem.normalized())))
        for a, b in zip(ours.step_norms, theirs.step_norms, strict=False):
            steps = larger(steps, abs(a - b) / (1e-8 + 1e-5 * b))
    tag = f"hartley.{layout}.{share}.{pattern or 'contact_changes'}"
    assert_cmp(f"{tag}.solution", worst, 1e-7, note="posterior standard deviations from the reference's")
    assert_cmp(f"{tag}.step_norms", steps, 1.0, note="|n - n_ref| / (1e-8 + 1e-5 n_ref)")


def test_a_slot_not_in_a_state_stays_at_zero():
    seen = 0
    for window in sample(hartley_windows()[0]):
        stages = slot_stages(window)
        layout = stage_layout(stages.slots)
        qp_step(stages, stages.window, SOLVER.qp)
        solver = SOLVER.solvers[(stages.slots, len(window.nodes))]
        z = solver.x.reshape(len(window.nodes), -1)
        for k, x in enumerate(window.nodes):
            free = np.setdiff1d(np.arange(z.shape[1]), slot_index(x, stages.slots))
            assert np.all(z[k, free] == 0.0)
            assert np.all(stages.scale[k, free] == 1.0)
            seen += len(free)
        assert stages.parameters[:, layout["free"]].sum() * 3 == sum(z.shape[1] - len(slot_index(x, stages.slots))
                                                                      for x in window.nodes)
    assert seen > 0


def test_the_scale_is_each_coordinates_curvature_at_the_start():
    for window in sample(hartley_windows()[0], 10):
        stages = slot_stages(window)
        moved, m = stages.window, stages.slots
        h = np.diag(normal_equations(moved)[1])
        index = np.concatenate([np.array(slot_index(x, m)) + (15 + 3 * m) * k for k, x in enumerate(moved.nodes)])
        assert np.max(np.abs(stages.scale.ravel()[index] * np.sqrt(h) - 1.0)) < 1e-14
        assert np.array_equal(stages.scale, window_scale(moved, m))


@pytest.mark.parametrize("offset", [0.0, 7.0, 15.0, 1e3, 1e4])
def test_a_translation_changes_nothing(offset, rng):
    """
    The same window at another place: the solver moves it to its oldest base, so the two solutions are the same but for
    the rounding of the translation itself.
    """
    worst = 0.0
    for window in sample(hartley_windows()[0], 10):
        direction = rng.normal(size=3)
        t = offset * direction / np.linalg.norm(direction) - window.nodes[0].p
        here = SOLVER.solve(window.translate(t), OPTIONS)
        there = SOLVER.solve(window, OPTIONS).problem.translate(t)
        assert here.status == "converged"
        worst = larger(worst, distance(here.problem, there, reference_metric(there.normalized())))
    assert_cmp(f"hartley.translation.{int(offset)}", worst, 2e-8 + 1e-9 * offset,
               note="posterior standard deviations: u |t| times a whitener of about 2e6, the rounding of a moved "
                    "state; over 60 draws at 1 km the largest reads 7.79e-7, at 10 km 5.93e-6")


def test_nothing_of_the_last_window_reaches_this_one():
    """
    Bit for bit: a window solved by a new solver, and after others of the same size by a solver that has seen them.
    """
    windows = [w for w in hartley_windows()[0] if len(w.nodes) == 6]
    fresh = AcadosHartley().solve(windows[-1], OPTIONS)
    used = AcadosHartley()
    for window in windows[:5]:
        used.solve(window, OPTIONS)
    again = used.solve(windows[-1], OPTIONS)
    assert all(np.array_equal(a.pack(), b.pack()) for a,
               b in zip(fresh.problem.nodes, again.problem.nodes, strict=True))
    assert fresh.step_norms == again.step_norms and fresh.iterations == again.iterations


def test_a_window_of_small_residuals_still_takes_its_step():
    """
    With every residual 1e-12 of its size acados's own residuals are below any tolerance before the first QP, which it
    would then not solve: its tolerances at zero, it solves it, ends at its iteration cap, a success here, and the step
    is 1e-12 of its size.
    """
    window = hartley_windows()[0][60]
    stages = slot_stages(window)
    at = stages.window.retract([1e-3 * np.ones(d) for d in stages.window.tangent_dims])
    solver = SOLVER._solver(stages.slots, len(window.nodes))
    P, pg = stage_states(stages, at, at.linearize())
    assert solver.solve(P, pg) == AT_THE_CAP and solver.iterations() == 1
    expected = solver.x.copy()
    assert np.max(np.abs(expected)) > 0.0
    # the same QP but its gradient: residuals scaled through the whiteners and the scale back through the increments
    layout, d = stage_layout(stages.slots), 15 + 3 * stages.slots
    small, small_global = P.copy(), pg.copy()
    for name in ("wbb", "wf", "wy"):
        small[:, layout[name]] *= 1e-12
    for name in ("s0", "s1"):
        small[:, layout[name]] *= 1e12
    small_global *= 1e-12
    assert solver.solve(small, small_global) == AT_THE_CAP and solver.iterations() == 1
    held = P[:, layout["free"]].repeat(3, axis=1) == 0.0
    mask = np.ones((len(window.nodes), d), dtype=bool)
    mask[:, 9 : 9 + 3 * stages.slots] = held
    z, z_ref = solver.x.reshape(len(window.nodes), d), expected.reshape(len(window.nodes), d)
    assert np.max(np.abs(z[mask] - 1e-12 * z_ref[mask])) <= 1e-6 * 1e-12 * np.max(np.abs(z_ref))


@pytest.mark.parametrize("layout,share,pattern", CASES)
def test_the_qp_is_the_windows_normal_equations(layout, share, pattern, rng):
    """
    Its gradient and Hessian, in units of the scale, where acados holds them, its dynamics, and the weights of its
    costs; on a slot not in a state a unit diagonal and nothing else. On start-up windows of every length, and on the
    long ones, which hold the contact sets.
    """
    windows = hartley_windows(layout, 5, share, pattern=pattern)[0]
    worst_g, worst_H = 0.0, 0.0
    for window in [*one_window_per_length(windows), *[w for w in sample(windows, 10) if len(w.nodes) > 1]]:
        stages = slot_stages(window)
        at = stages.window.retract([1e-4 * rng.normal(size=d) for d in stages.window.tangent_dims])
        qp_step(stages, at, SOLVER.qp)
        inner = SOLVER.solvers[(stages.slots, len(window.nodes))]
        g, H = qp_blocks(inner)
        g_ref, H_ref = normal_equations(at)
        index = np.concatenate([np.array(slot_index(x, stages.slots)) + inner.d * k for k, x in enumerate(at.nodes)])
        scale = stages.scale.ravel()[index]
        worst_g = larger(worst_g, np.max(np.abs(g[index] - scale * g_ref)))
        worst_H = larger(worst_H, np.max(np.abs(H[np.ix_(index, index)] - scale[:, None] * H_ref * scale)))
        free = np.setdiff1d(np.arange(g.size), index)
        assert np.all(g[free] == 0.0) and np.array_equal(H[np.ix_(free, free)], np.eye(len(free)))
        assert np.all(H[np.ix_(free, index)] == 0.0)
    tag = f"hartley.{layout}.{share}.{pattern or 'contact_changes'}"
    assert_cmp(f"{tag}.qp_gradient", worst_g, 1e-12, note="acados's QP blocks against the scaled normal equations")
    assert_cmp(f"{tag}.qp_hessian", worst_H, 1e-13, note="acados's QP blocks against the scaled normal equations")


def test_the_longest_window_the_code_holds(rng):
    """
    STAGES intervals, the one length with no recreated solver: the weights of its costs come from the generated code
    there, from the unit time steps at every other length but one state.
    """
    window = high_rate_window(0.01, rng, steps=STAGES)
    assert len(window.nodes) == STAGES + 1
    out = AcadosHartley().solve(window, OPTIONS)
    theirs = ReferenceGN().solve(window, ReferenceOptions(HARTLEY))
    assert out.status == "converged"
    assert_cmp("hartley.longest_window.solution", distance(out.problem, theirs.problem,
                                                           reference_metric(theirs.problem.normalized())), 1e-7,
               note="posterior standard deviations")
    stages = slot_stages(window)
    solver = AcadosHartley()
    qp_step(stages, stages.window, solver.qp)
    inner = solver.solvers[(stages.slots, STAGES + 1)]
    g, H = qp_blocks(inner)
    g_ref, H_ref = normal_equations(stages.window)
    index = np.concatenate([np.array(slot_index(x, stages.slots)) + inner.d * k for k, x in enumerate(window.nodes)])
    scale = stages.scale.ravel()[index]
    assert np.max(np.abs(g[index] - scale * g_ref)) <= 1e-12
    assert np.max(np.abs(H[np.ix_(index, index)] - scale[:, None] * H_ref * scale)) <= 1e-13
    with pytest.raises(ValueError, match=f"longer than the {STAGES}"):
        StageSolver("hartley", 4, STAGES + 2)


class _Stub:
    """
    A solver that gives a chosen status and increment.
    """

    def __init__(self, status: int, values: np.ndarray) -> None:
        self.status, self.x = status, values

    def solve(self, *_) -> int:
        return self.status


def test_a_failed_qp_is_a_failure_of_the_engine():
    window = hartley_windows()[0][60]
    stages = slot_stages(window)
    solver = AcadosHartley()
    solver.solvers[(stages.slots, len(window.nodes))] = _Stub(4, np.zeros(len(window.nodes) * (15 + 3 * stages.slots)))
    with pytest.raises(np.linalg.LinAlgError, match="status 4"):
        qp_step(stages, stages.window, solver.qp)
    with pytest.raises(np.linalg.LinAlgError):  # no iterate has a factorization: as the reference does
        solver.solve(window, OPTIONS)


def test_a_step_that_is_not_finite_is_refused():
    window = hartley_windows()[0][60]
    stages = slot_stages(window)
    solver = AcadosHartley()
    solver.solvers[(stages.slots, len(window.nodes))] = _Stub(2, np.full(len(window.nodes) * (15 + 3 * stages.slots),
                                                                         np.nan))
    with pytest.raises(ValueError, match="not finite"):
        qp_step(stages, stages.window, solver.qp).step()


@pytest.mark.parametrize("failing_call,kept", [(2, "start"), (3, "one_step")])
def test_a_failure_after_the_first_step_is_the_policys_to_handle(failing_call, kept):
    """
    The guard of Converged, as for the reference: back to the start and one step, reported as a failure; to the start,
    if the state after one step is the one that failed.
    """
    window = hartley_windows()[0][60]
    stages = slot_stages(window)
    solver = AcadosHartley()
    inner = solver._solver(stages.slots, len(window.nodes))
    calls = {"count": 0}
    real = inner.solve

    def fail_at(*args):
        calls["count"] += 1
        return 4 if calls["count"] == failing_call else real(*args)

    inner.solve = fail_at
    out = solver.solve(window, AcadosHartleyOptions(Converged(1e-10, 1e-6, 20, True, 1e-3)))
    assert not out.success and out.status == "max_iterations" and out.step_norms[-1] == np.inf
    expected = {"start": window, "one_step": ReferenceGN().solve(window, ReferenceOptions(Fixed(1))).problem}
    factors = reference_metric(expected["one_step"].normalized())
    bound = 1e-7 if kept == "start" else 1e-5  # one step: a first step's rounding, see the proof test
    assert distance(out.problem, expected[kept], factors) < bound
    assert distance(out.problem, expected["start" if kept == "one_step" else "one_step"], factors) > 1.0


def test_data_of_the_wrong_shape_is_refused_before_acados_reads_past_it():
    window = hartley_windows()[0][60]
    stages = slot_stages(window)
    solver = SOLVER._solver(stages.slots, len(window.nodes))
    P, pg = stage_states(stages, stages.window, stages.window.linearize())
    with pytest.raises(ValueError, match="parameters of shape"):
        solver.solve(P[:-1], pg)
    with pytest.raises(ValueError, match="p_global"):
        solver.solve(P, pg[:-1])
    total, controls = solver.n * solver.d, (solver.n - 1) * solver.d
    for name, length in (("x", total), ("u", controls), ("pi", controls)):
        with pytest.raises(ValueError, match=f"field={name}, value.*wrong length, expected {length}"):
            solver.solve(P, pg, **{name: np.zeros(length - 1)})


def test_a_variant_of_the_window_is_refused():
    window = hartley_windows()[0][60]
    with pytest.raises(ValueError, match="kinematic_linearization current only"):
        SOLVER.solve(replace(window, kinematic_linearization="step_prior"), OPTIONS)


def test_a_window_with_no_kinematic_factor_does_not_say_its_contacts():
    window = hartley_windows()[0][60]
    with pytest.raises(ValueError, match="how many contacts"):
        SOLVER.solve(replace(window, kin=tuple(None for _ in window.kin)), OPTIONS)


def test_data_that_is_not_finite_is_refused():
    window = hartley_windows()[0][60]
    bad = replace(window.trans[0], a=np.array([np.nan, 0.0, 0.0]))
    with pytest.raises(ValueError, match="not finite"):
        slot_stages(replace(window, trans=(bad, *window.trans[1:])))


@pytest.mark.parametrize("rate", [0.11, 0.5, 1.5, 2.5])
def test_a_window_above_any_rate_a_series_would_hold_is_solved_as_it_is(rate, rng):
    window = high_rate_window(rate, rng)
    out = AcadosHartley().solve(window, OPTIONS)
    theirs = ReferenceGN().solve(window, ReferenceOptions(HARTLEY))
    assert out.status == "converged"
    assert_cmp(f"hartley.rate{rate}.solution", distance(out.problem, theirs.problem,
                                                        reference_metric(theirs.problem.normalized())), 1e-7,
               note="posterior standard deviations")


def test_the_windows_of_every_length_up_to_the_horizon_are_solved(rng):
    """
    From states moved a little: a window of one state is at its place otherwise, and takes no step.
    """
    windows, _ = hartley_windows()
    lengths = sorted({len(w.nodes) for w in windows})
    assert lengths[0] == 1 and len(lengths) == 6
    for n in lengths:
        window = next(w for w in windows if len(w.nodes) == n)
        window = window.retract([1e-3 * rng.normal(size=d) for d in window.tangent_dims])
        out = SOLVER.solve(window, OPTIONS)
        theirs = ReferenceGN().solve(window, ReferenceOptions(HARTLEY))
        assert distance(out.problem, theirs.problem, reference_metric(theirs.problem.normalized())) < 1e-7, n


def test_a_solvers_name_is_of_c_identifiers():
    assert solver_name("hartley", 4, False).isidentifier() and solver_name("hartley", 4, True).isidentifier()
    assert solver_name("hartley", 4, True) != solver_name("hartley", 4, False)


def test_this_process_maps_acados_libraries_only():
    SOLVER._solver(4, 2)
    assert CLAIMED == ["acados"]
    assert check_mapped("acados") <= expected_libraries("acados")
    assert expected_libraries("acados") <= check_mapped("acados")
