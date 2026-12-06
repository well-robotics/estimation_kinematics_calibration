r"""
Bloesch's window on acados: Gauss-Newton iterations are the reference's steps and reach the window's minimum, what the
status means, what a failure keeps; nothing of the last window reaches this one.
"""

from __future__ import annotations

from dataclasses import replace

import casadi as ca
import numpy as np
import pytest

from comparisons import larger
from legged_estimation.inference.acados import bloesch as acados_bloesch
from legged_estimation.inference.acados.bloesch import AcadosBloesch, AcadosBloeschOptions
from legged_estimation.inference.acados.stages import ITERATION_CAP, STAGES, StageSolver
from legged_estimation.inference.native.claim import CLAIMED
from legged_estimation.inference.native.guard import check_mapped, expected_libraries
from legged_estimation.inference.policies import Fixed
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions, newest_covariance
from legged_estimation.inference.window_metric import distance, reference_metric
from legged_estimation.problems.bloesch import factors as bf
from legged_estimation.problems.bloesch.packing import window_scale, stage_layout, stage_parameters, transition_pattern
from legged_estimation.problems.symbolic import stages
from legged_estimation.problems.whitening import on_all_contacts
from window_logs import (SHARE, away, bloesch_minimum, bloesch_windows, normal_equations, one_window_per_length,
                         qp_blocks, sample)
from bounds import assert_cmp

pytestmark = pytest.mark.acados
# the logs measure every contact but for the holes, which hold nodes with few contacts or none, as B1 has
CASES = [("quadruped", None, 0.0), ("biped", None, 0.0), ("biped", SHARE, 0.0), ("quadruped", None, 0.1),
         ("biped", None, 0.1), ("quadruped", SHARE, 0.1)]


def _scale(windows) -> np.ndarray:
    """
    A scale for the tests that pack the stages themselves: any positive one, here a window's own.
    """
    return window_scale(windows[60])


def _options(windows, tolerance: float = 1e-5, steps: int = 20) -> AcadosBloeschOptions:
    return AcadosBloeschOptions(tolerance, steps)


@pytest.mark.parametrize("layout,share,holes", CASES)
def test_the_windows_are_solved_to_their_minimum(layout, share, holes):
    windows = bloesch_windows(layout, 5, share, holes=holes)[0]
    options = _options(windows)
    solver = AcadosBloesch()
    worst = 0.0
    for window in sample(windows):
        out = solver.solve(window, options)
        minimum = bloesch_minimum(window)
        assert out.success and out.status == "Success" and out.newest_covariance is None and out.step_norms is None
        worst = larger(worst, distance(out.problem, minimum, reference_metric(minimum.normalized())))
    assert_cmp(f"bloesch.{layout}.{share}.{holes}.solution", worst, 1e-4,
               note="posterior standard deviations from the minimum")


class _Chart:
    r"""
    The window's cost in the chart acados iterates in, z around the states at its start, from the stages' expressions in
    CasADi's virtual machine: a full step on this cost is what one SQP iteration should take.
    """

    def __init__(self, window, s: np.ndarray) -> None:
        self.P, self.pg = stage_parameters(window, s)
        self.n, self.d = len(window.nodes), window.tangent_dims[0]
        st = stages("bloesch", window.nodes[0].m)
        v = ca.vertcat(st.z, st.v)
        self.functions = {}
        for name, y, variables in (("first", st.first, v), ("middle", st.middle, v), ("last", st.last, st.z),
                                   ("alone", st.alone, st.z)):
            cost = 0.5 * ca.dot(y, y)
            J = ca.jacobian(y, variables)
            self.functions[name] = ca.Function(name, [st.z, st.v, st.p, st.p_global],
                                               [ca.gradient(cost, variables), ca.mtimes(J.T, J),
                                                ca.hessian(cost, variables)[0], cost])

    def _stage(self, k: int) -> str:
        if self.n == 1:
            return "alone"
        return "first" if k == 0 else "last" if k == self.n - 1 else "middle"

    def cost(self, z: np.ndarray) -> float:
        """
        Returns the window's cost at scaled increments, shape (n, d).
        """
        total = 0.0
        for k in range(self.n):
            next_z = np.zeros(self.d) if k == self.n - 1 else z[k + 1]
            total += float(self.functions[self._stage(k)](z[k], next_z, self.P[k], self.pg)[3])
        return total

    def _assembled(self, z: np.ndarray, which: int) -> tuple[np.ndarray, np.ndarray]:
        n, d = self.n, self.d
        g, H = np.zeros(n * d), np.zeros((n * d, n * d))
        for k in range(n):
            width = d if k == n - 1 else 2 * d
            next_z = np.zeros(d) if k == n - 1 else z[k + 1]
            out = self.functions[self._stage(k)](z[k], next_z, self.P[k], self.pg)
            at = np.arange(k * d, k * d + width)
            g[at] += np.array(out[0]).ravel()
            H[np.ix_(at, at)] += np.array(out[which])
        return g, H

    def step(self, z: np.ndarray, exact: bool) -> np.ndarray:
        """
        Returns z after a full step of Gauss-Newton, or of Newton's method.
        """
        g, H = self._assembled(z, 2 if exact else 1)
        return z - np.linalg.solve(H, g).reshape(self.n, self.d)


@pytest.mark.parametrize("layout,share,holes", CASES)
def test_the_first_gauss_newton_iteration_is_the_references_step(layout, share, holes):
    """
    From zero increments: later ones keep the chart of the start, where the reference moves it, and meet it at the
    minimum.
    """
    windows = bloesch_windows(layout, 5, share, holes=holes)[0]
    s = _scale(windows)
    worst = 0.0
    solver = AcadosBloesch()
    for window in sample(windows):
        first = solver._solver(window.nodes[0].m, len(window.nodes), _options(windows))
        first.options(1, 0.0)
        P, pg = stage_parameters(window, s)
        assert first.solve(P, pg) == 2 and first.iterations() == 1
        ours = window.retract(list(first.x.reshape(len(window.nodes), -1) * s))
        theirs = ReferenceGN().solve(window, ReferenceOptions(Fixed(1))).problem
        worst = larger(worst, distance(ours, theirs, reference_metric(theirs.normalized())))
        first.options(3, 1e-5)
    assert_cmp(f"bloesch.{layout}.{share}.{holes}.first_step", worst, 1e-7, note="posterior standard deviations")


def test_gauss_newton_stays_in_the_chart_of_the_start():
    """
    After two iterations, where the chart of the start and the reference's recentred steps part; by the third they have
    met again, near the minimum.
    """
    windows = bloesch_windows()[0]
    start = away(windows[60], np.random.default_rng(1))
    s = _scale(windows)
    chart = _Chart(start, s)
    solver = AcadosBloesch()
    first = solver._solver(4, chart.n, _options(windows))
    first.options(2, 0.0)
    z = np.zeros((chart.n, chart.d))
    for _ in range(2):
        z = chart.step(z, False)
    assert first.solve(chart.P, chart.pg) == 2
    point = start.retract(list(z * s))
    ours = start.retract(list(first.x.reshape(chart.n, -1) * s))
    factors = reference_metric(point.normalized())
    assert_cmp("bloesch.chart.two_steps", distance(ours, point, factors), 1e-8,
               note="posterior standard deviations, against the same steps on the cost in the chart")
    recentred = ReferenceGN().solve(start, ReferenceOptions(Fixed(2))).problem
    assert_cmp("bloesch.chart.two_steps.power", distance(recentred, point, factors), 1e-7, ">=",
               note="the reference's recentred steps in their place")


def test_the_cost_in_the_chart_is_the_windows():
    """
    Away from zero increments, where no other test compares them.
    """
    windows = bloesch_windows()[0]
    window = windows[60]
    s = _scale(windows)
    chart = _Chart(window, s)
    generator = np.random.default_rng(3)
    for size in (1e-3, 1e-2, 1e-1, 1.0):
        z = size * generator.normal(size=(chart.n, chart.d))
        here = window.retract(list(z * s)).cost()
        assert abs(chart.cost(z) - here) <= 1e-12 * here


def test_it_stops_on_the_gauss_newton_solver_when_that_converges():
    windows = bloesch_windows()[0]
    solver = AcadosBloesch()
    out = solver.solve(windows[60], _options(windows))
    assert out.status == "Success" and out.iterations <= 3


def test_one_solver_keeps_its_acados_solvers_per_settings():
    windows = bloesch_windows()[0]
    window = away(windows[60], np.random.default_rng(1))
    solver = AcadosBloesch()
    cases = ((window, 1e-300, 1), (window, 1e-300, 2), (window, 1e-300, 3), (windows[60], 1e-300, 1))
    seen = set()
    for start, tolerance, steps in cases:
        out = solver.solve(start, AcadosBloeschOptions(tolerance, steps))
        fresh = AcadosBloesch().solve(start, AcadosBloeschOptions(tolerance, steps))
        assert out.iterations == fresh.iterations
        assert all(np.array_equal(a.pack(), b.pack()) for a,
                   b in zip(out.problem.nodes, fresh.problem.nodes, strict=True))
        seen.add(out.problem.nodes[-1].pack().tobytes())
    assert len(seen) == len(cases)


def test_nothing_of_the_last_window_reaches_this_one():
    """
    Bit for bit: a window solved by a new solver and by one that has seen others of its size.
    """
    windows, _ = bloesch_windows()
    options = AcadosBloeschOptions(1e-5, 20)
    sized = [w for w in windows if len(w.nodes) == 6]
    start = away(sized[-1], np.random.default_rng(1))
    a = AcadosBloesch().solve(start, options)
    used = AcadosBloesch()
    for window in sized[:5]:
        used.solve(window, options)
    b = used.solve(start, options)
    assert all(np.array_equal(p.pack(), q.pack()) for p, q in zip(a.problem.nodes, b.problem.nodes, strict=True))
    assert a.iterations == b.iterations


class _Stub:
    def __init__(self, status: int, x: np.ndarray, iterations: int = 1) -> None:
        self.status, self.x, self.steps = status, x, iterations
        self.calls = 0

    def solve(self, *_) -> int:
        self.calls += 1
        return self.status

    def iterations(self) -> int:
        return self.steps


def _stubbed(window, options, stub: _Stub) -> AcadosBloesch:
    solver = AcadosBloesch()
    solver.solvers[(window.nodes[0].m, len(window.nodes), options.tolerance, options.max_steps)] = stub
    return solver


@pytest.mark.parametrize("status,name,success", [(0, "Success", True), (4, "QpFailed", False), (1, "NotANumber", False),
                                                 (2, "MaxIterExceeded", False), (9, "9", False)])
def test_what_a_status_says(status, name, success):
    windows = bloesch_windows()[0]
    window, options = windows[60], _options(windows)
    zero = np.zeros(len(window.nodes) * window.tangent_dims[0])
    out = _stubbed(window, options, _Stub(status, zero)).solve(window, options)
    assert (out.status, out.success) == (name, success)


@pytest.mark.parametrize("status", [0, 1, 4])
def test_output_that_is_not_finite_keeps_the_start_and_says_so(status):
    """
    Whatever the status says: a QP's own test reads only the first entry of its solution.
    """
    windows = bloesch_windows()[0]
    window, options = windows[60], _options(windows)
    n, d = len(window.nodes), window.tangent_dims[0]
    x = np.zeros(n * d)
    x[-1] = np.nan
    out = _stubbed(window, options, _Stub(status, x)).solve(window, options)
    assert out.problem is window and not out.success and out.status == "NotANumber"


@pytest.mark.parametrize("status,name", [(2, "MaxIterExceeded"), (4, "QpFailed"), (1, "NotANumber")])
@pytest.mark.parametrize("fails,kept", [((), "last"), (("last",), "start")])
def test_a_failed_solve_keeps_an_iterate_with_a_covariance(monkeypatch, fails, kept, status, name):
    """
    Whichever way the solve failed: an iterate whose covariance would raise gives way to the start, and the failure is
    reported either way.
    """
    windows = bloesch_windows()[0]
    window, options = windows[60], _options(windows)
    n, d = len(window.nodes), window.tangent_dims[0]
    s = window_scale(window)
    iterates = {"last": window.retract(list(np.full((n, d), 1e-1) * s)), "start": window}
    tried = []

    def covariance(problem):
        name = next(k for k, w in iterates.items() if w.nodes[0].pack().tobytes() == problem.nodes[0].pack().tobytes())
        tried.append(name)
        if name in fails:
            raise np.linalg.LinAlgError(name)
        return np.eye(d)

    monkeypatch.setattr(acados_bloesch, "newest_covariance", covariance)
    out = _stubbed(window, options, _Stub(status, np.full(n * d, 1e-1), 20)).solve(window, options)
    assert out.status == name and not out.success
    assert out.problem.nodes[0].pack().tobytes() == iterates[kept].nodes[0].pack().tobytes()
    assert tried == ["last"]


def test_a_solve_that_diverges_leaves_a_covariance():
    """
    A window that Gauss-Newton with full steps sends away, from far enough: the run goes on, and says so.
    """
    windows = bloesch_windows()[0]
    options = _options(windows)
    solver = AcadosBloesch()
    seen = solved = 0
    for k, window in enumerate(sample(windows, 40)):
        if len(window.nodes) == 1:
            continue
        for seed in range(3):
            start = away(window, np.random.default_rng(1000 * k + seed), 1.0, 0.1)
            out = solver.solve(start, options)
            solved += 1
            if not out.success:
                seen += 1
                assert newest_covariance(out.problem).shape == (window.tangent_dims[0], window.tangent_dims[0])
    assert seen > solved // 2  # 177 of 180 on the skeptic's windows at N = 5


def test_settings_that_leave_no_iteration_are_refused():
    with pytest.raises(ValueError, match="between 1 and"):
        AcadosBloeschOptions(1e-5, 0)
    with pytest.raises(ValueError, match="between 1 and"):
        AcadosBloeschOptions(1e-5, ITERATION_CAP + 1)
    assert AcadosBloeschOptions(1e-5, ITERATION_CAP).max_steps == ITERATION_CAP


def test_a_bad_scale_or_arrival_is_refused():
    windows = bloesch_windows()[0]
    window = windows[60]
    d = window.tangent_dims[0]
    with pytest.raises(ValueError, match="positive entries"):
        stage_parameters(window, np.ones(d - 1))
    with pytest.raises(ValueError, match="positive entries"):
        stage_parameters(window, np.zeros(d))
    arrival = replace(window.arrival, W0=window.arrival.W0[:-1], c0=window.arrival.c0[:-1])
    with pytest.raises(ValueError, match="does not fit"):
        stage_parameters(replace(window, arrival=arrival), np.ones(d))


def test_data_that_is_not_finite_is_refused():
    windows = bloesch_windows()[0]
    window = windows[60]
    bad = replace(window.trans[0], a=np.array([np.nan, 0.0, 0.0]))
    with pytest.raises(ValueError, match="not finite"):
        stage_parameters(replace(window, trans=(bad, *window.trans[1:])), np.ones(window.tangent_dims[0]))
    arrival = replace(window.arrival, c0=np.full_like(window.arrival.c0, np.nan))
    with pytest.raises(ValueError, match="not finite"):
        stage_parameters(replace(window, arrival=arrival), np.ones(window.tangent_dims[0]))


@pytest.mark.parametrize("holes", [0.0, 0.5])
def test_the_parameters_hold_the_window_where_the_stages_read_it(holes):
    windows = bloesch_windows("biped", 5, SHARE, holes=holes)[0]
    window = next(w for w in reversed(windows) if len(w.nodes) == 6 and (not holes or any(f is None for f in w.kin)))
    m, n, d = 2, 6, window.tangent_dims[0]
    s = 0.5 + np.arange(d) / d
    layout = stage_layout(m)
    P, pg = stage_parameters(window, s)
    assert P.shape == (n, layout["s"].stop) and np.array_equal(P[:, layout["s"]], np.tile(s, (n, 1)))
    assert np.array_equal(P[:, layout["x0"]], np.array([x.pack() for x in window.nodes]))
    assert np.array_equal(P[:-1, layout["x1"]], np.array([x.pack() for x in window.nodes[1:]]))
    assert all(np.all(P[-1, layout[name]] == 0.0) for name in ("x1", "imu", "wf"))
    pattern = transition_pattern(m)
    for k, t in enumerate(window.trans):
        assert np.array_equal(P[k, layout["imu"]], np.r_[t.a, t.w, t.dt])
        assert np.array_equal(P[k, layout["wf"]], np.array(t.W)[pattern[:, 0], pattern[:, 1]])
    for k, f in enumerate(window.kin):
        if f is None:
            assert np.all(P[k, layout["y"]] == 0.0) and np.all(P[k, layout["wy"]] == 0.0)
        else:
            assert np.array_equal(P[k, layout["y"]], f.y.ravel())
            assert np.array_equal(P[k, layout["wy"]], on_all_contacts(f.W, f.legs, m))
    z = len(window.nodes[0].pack())
    a = window.arrival
    assert np.array_equal(pg, np.r_[a.anchor.pack(), a.W0.ravel(order="F"), a.c0]) and len(pg) == z + d * (d + 1) + d


@pytest.mark.parametrize("layout,share,holes", CASES)
def test_the_qp_is_the_windows_normal_equations(layout, share, holes, rng):
    """
    Its gradient and Hessian, in units of the scale, where acados holds them, its dynamics, and the weights of its
    costs; Gauss-Newton's at moved states, on one window of each length and on long ones.
    """
    windows = bloesch_windows(layout, 5, share, holes=holes)[0]
    s = _scale(windows)
    worst_g, worst_H = 0.0, 0.0
    for window in [*one_window_per_length(windows), *[w for w in sample(windows, 8) if len(w.nodes) > 1]]:
        moved = window.retract([1e-4 * rng.normal(size=d) for d in window.tangent_dims])
        inner = StageSolver("bloesch", window.nodes[0].m, len(window.nodes))
        inner.options(1, 0.0)
        assert inner.solve(*stage_parameters(moved, s)) == 2
        g, H = qp_blocks(inner)
        g_ref, H_ref = normal_equations(moved)
        S = np.tile(s, len(window.nodes))
        worst_g = larger(worst_g, np.max(np.abs(g - S * g_ref)))
        worst_H = larger(worst_H, np.max(np.abs(H - S[:, None] * H_ref * S)))
    tag = f"bloesch.{layout}.{share}.{holes}"
    assert_cmp(f"{tag}.qp_gradient", worst_g, 1e-12, note="acados's QP blocks against the scaled normal equations")
    assert_cmp(f"{tag}.qp_hessian", worst_H, 1e-13, note="acados's QP blocks against the scaled normal equations")


def test_the_longest_window_the_code_holds():
    """
    STAGES intervals, the one length with no recreated solver: the weights of its costs come from the generated code
    there.
    """
    windows = bloesch_windows("quadruped", STAGES, steps=STAGES + 6)[0]
    window = windows[-1]
    assert len(window.nodes) == STAGES + 1
    options = _options(windows)
    out = AcadosBloesch().solve(window, options)
    minimum = bloesch_minimum(window)
    assert out.status == "Success"
    assert_cmp("bloesch.longest_window.solution",
               distance(out.problem, minimum, reference_metric(minimum.normalized())), 1e-4,
               note="posterior standard deviations from the minimum")
    inner = StageSolver("bloesch", 4, STAGES + 1)
    inner.options(1, 0.0)
    s = window_scale(window)
    assert inner.solve(*stage_parameters(window, s)) == 2
    g, H = qp_blocks(inner)
    g_ref, H_ref = normal_equations(window)
    S = np.tile(s, len(window.nodes))
    assert np.max(np.abs(g - S * g_ref)) <= 1e-12 and np.max(np.abs(H - S[:, None] * H_ref * S)) <= 1e-13


def test_a_node_that_measures_less_is_solved_as_the_reference():
    """
    No kinematics at the first, a middle, the last and every node, and contacts dropped with gaps on a correlated
    quadruped, as B1 has: the QP against the normal equations, and the solution against the minimum.
    """
    windows, log = bloesch_windows("quadruped", 5, SHARE)
    window = windows[60]
    s = _scale(windows)
    n = len(window.nodes)
    variants = [tuple(None if j == k else f for j, f in enumerate(window.kin)) for k in (0, n // 2, n - 1)]
    variants.append(tuple(None for _ in window.kin))
    for use in ((True, False, True, False), (False, True, True, True), (True, False, False, True)):
        variants.append(tuple(None if f is None else bf.kinematic_factor(f.y, log.inputs.J[0], np.array(use),
                                                                         log.kinematics) for f in window.kin))
    worst = 0.0
    options = AcadosBloeschOptions(1e-5, 20)
    for kin in variants:
        changed = replace(window, kin=kin)
        inner = StageSolver("bloesch", 4, n)
        inner.options(1, 0.0)
        assert inner.solve(*stage_parameters(changed, s)) == 2
        g, H = qp_blocks(inner)
        g_ref, H_ref = normal_equations(changed)
        S = np.tile(s, n)
        assert np.max(np.abs(g - S * g_ref)) <= 1e-12 and np.max(np.abs(H - S[:, None] * H_ref * S)) <= 1e-13
        out = AcadosBloesch().solve(changed, options)
        minimum = bloesch_minimum(changed)
        assert out.success
        worst = larger(worst, distance(out.problem, minimum, reference_metric(minimum.normalized())))
    assert_cmp("bloesch.measures_less.solution", worst, 1e-4, note="posterior standard deviations from the minimum")


def test_this_process_maps_acados_libraries_only():
    windows = bloesch_windows()[0]
    AcadosBloesch().solve(windows[60], _options(windows))
    assert CLAIMED == ["acados"]
    assert check_mapped("acados") == expected_libraries("acados")
