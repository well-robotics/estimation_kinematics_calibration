r"""
The stages Fatrop and acados solve, evaluated in CasADi's virtual machine with no compiler: their Gauss-Newton gradient
and Hessian are the window's own at the window's own states, whatever contacts a state holds, in units of the scale.
"""

from __future__ import annotations

from dataclasses import replace

import casadi as ca
import numpy as np
import pytest

from legged_estimation.estimators.bloesch_mhe import bloesch_mhe
from legged_estimation.estimators.hartley_inmhe import hartley_inmhe
from legged_estimation.estimators.moving_horizon import WindowSettings
from legged_estimation.inference.diagnostics import stack
from legged_estimation.inference.policies import BloeschGN, Converged
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions
from legged_estimation.models.hartley import state as hs
from legged_estimation.pipeline import run_estimator
from legged_estimation.problems.bloesch.packing import stage_parameters
from legged_estimation.problems.hartley.slots import slot_index, slot_stages, stage_states, window_scale
from legged_estimation.problems.symbolic import stages
from legged_estimation.simulation.bloesch import make_synthetic
from legged_estimation.simulation.hartley import make_hartley
from settings import RECENTRE_RADIUS_M

BLOESCH = BloeschGN(1e-10, 1e-6, 20, 1e-3, 0.5, 1e-4, 30)
HARTLEY = Converged(1e-10, 1e-6, 20, True, 1e-3)


class Keep:
    def __init__(self) -> None:
        self.windows = []

    def solve(self, problem, options):
        self.windows.append(problem)
        return ReferenceGN().solve(problem, options)


def _hartley_windows() -> list:
    log = make_hartley(steps=60, seed=3, pattern="walk", dropouts=2, flags=2)
    keep = Keep()
    run_estimator(hartley_inmhe(WindowSettings(4), RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics, keep,
                                ReferenceOptions(HARTLEY), "current"), log.inputs, log.x0, log.P0, 0)
    return keep.windows[::6]


def _bloesch_windows(holes: float = 0.0) -> list:
    log = make_synthetic(steps=60, seed=3)
    if holes:  # its logs measure every contact otherwise
        use = log.inputs.kin_use & (np.random.default_rng(7).random(log.inputs.kin_use.shape) >= holes)
        log = replace(log, inputs=replace(log.inputs, kin_use=use))
    keep = Keep()
    run_estimator(bloesch_mhe(WindowSettings(4), log.imu, log.slip, log.kinematics, keep,
                              ReferenceOptions(BLOESCH)), log.inputs, log.x0, log.P0, 0)
    return keep.windows[::6]


def _moved(window, rng):
    """
    Returns a window with its states moved a little: at a warm start the arrival's xi is exactly zero, and its cost does
    not show its linear term.
    """
    return window.retract([1e-4 * rng.normal(size=d) for d in window.tangent_dims])


def _stage_normal_equations(st, P: np.ndarray, pg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Returns J^\top y and J^\top J of a window's stages at zero increments, from their expressions alone.
    """
    d = st.z.shape[0]
    n = len(P)
    g, H = np.zeros(n * d), np.zeros((n * d, n * d))
    zero = np.zeros(d)
    both = ca.vertcat(st.z, st.v)
    for k in range(n):
        y = st.alone if n == 1 else st.first if k == 0 else st.last if k == n - 1 else st.middle
        variables = st.z if k == n - 1 else both
        at = np.arange(k * d, k * d + variables.shape[0])
        f = ca.Function("f", [st.z, st.v, st.p, st.p_global], [y, ca.jacobian(y, variables)])
        value, J = (np.array(v) for v in f(zero, zero, P[k], pg))
        g[at] += (J.T @ value).ravel()
        H[np.ix_(at, at)] += J.T @ J
    return g, H


def _close_on_their_own_scale(g, H, g_ref, H_ref, e) -> bool:
    """
    Each entry against its own coordinates' curvature: a window's largest entries are ten orders above its smallest, and
    one bound over all of them cannot see a small block.
    """
    d = np.sqrt(np.diag(H_ref))
    return bool(np.all(np.abs(H - H_ref) <= 1e-9 * np.outer(d, d)) and
                np.all(np.abs(g - g_ref) <= 1e-9 * d * max(1.0, float(np.linalg.norm(e)))))


def test_hartleys_stages_are_its_factors(rng):
    """
    Every window's gradient and Gauss-Newton Hessian, in units of the scale, on the coordinates its states hold, at
    states moved a little: and on a slot not held, a unit diagonal and nothing else.
    """
    st = stages("hartley", 4)
    for window in _hartley_windows():
        packed = slot_stages(window)
        moved = _moved(packed.window, rng)
        blocks = moved.linearize()
        P, pg = stage_states(packed, moved, blocks)
        g, H = _stage_normal_equations(st, P, pg)
        A, e = stack(blocks, moved.tangent_dims)
        d = hs.dim(4)
        index = np.concatenate([np.array(slot_index(x, 4)) + d * k for k, x in enumerate(moved.nodes)])
        s = packed.scale.ravel()[index]
        assert _close_on_their_own_scale(g[index], H[np.ix_(index, index)], s * (A.T @ e),
                                         s[:, None] * (A.T @ A) * s, e)
        free = np.setdiff1d(np.arange(g.size), index)
        assert np.all(g[free] == 0.0) and np.array_equal(H[np.ix_(free, free)], np.eye(len(free)))
        assert np.all(H[np.ix_(free, index)] == 0.0)


@pytest.mark.parametrize("holes", [0.0, 0.3])
def test_bloeschs_stages_are_its_factors(rng, holes):
    r"""
    With the arrival through its own \xi, in the stages' square-root form; with nodes that measure only some of their
    contacts.
    """
    st = stages("bloesch", 4)
    for window in map(lambda w: _moved(w, rng), _bloesch_windows(holes)):
        d = window.tangent_dims[0]
        s = 0.5 + np.arange(d) / d
        P, pg = stage_parameters(window, s)
        g, H = _stage_normal_equations(st, P, pg)
        A, e = stack(window.linearize(), window.tangent_dims)
        S = np.tile(s, len(window.nodes))
        assert _close_on_their_own_scale(g, H, S * (A.T @ e), S[:, None] * (A.T @ A) * S, e)


def test_a_stage_function_needs_a_family():
    with pytest.raises(ValueError, match="no window family"):
        stages("nobody", 4)


def test_the_scale_of_a_window_is_one_where_nothing_weighs_it():
    window = _hartley_windows()[-1]
    s = window_scale(window, 4)
    for k, x in enumerate(window.nodes):
        free = np.setdiff1d(np.arange(s.shape[1]), slot_index(x, 4))
        assert np.all(s[k, free] == 1.0)


def test_a_coordinate_with_no_curvature_has_a_scale_of_one():
    """
    No log reaches it: a held coordinate that no factor weighs. The shared outer loop's rule (inference/gn_loop.py),
    against a division by zero.
    """
    window = _hartley_windows()[-1]
    blocks = window.linearize()
    zeroed = [replace(b, J=tuple(np.where(np.arange(J.shape[1]) == 9, 0.0, J) for J in b.J)) for b in blocks]

    class Stub:
        tangent_dims, nodes = window.tangent_dims, window.nodes

        @staticmethod
        def linearize():
            return zeroed

    s = window_scale(Stub, 4)
    x = window.nodes[0]
    assert s[0, slot_index(x, 4)[9]] == 1.0 and np.all(np.isfinite(s))


def test_bloeschs_scale_is_the_median_of_each_coordinates_curvature():
    from legged_estimation.problems.bloesch.packing import window_scale

    window = _bloesch_windows()[-1]
    d = window.tangent_dims[0]
    curvature = np.zeros((len(window.nodes), d))
    for b in window.linearize():
        for node, J in zip(b.nodes, b.J, strict=True):
            curvature[node] += np.sum(J**2, axis=0)
    s = window_scale(window)
    assert s.shape == (d,) and np.allclose(s**-2, np.median(curvature, axis=0), rtol=1e-12)

