r"""
Windows for the tests of the generated back-ends, each at its warm start, as an estimator running the reference
Gauss-Newton on a synthetic log hands them over; a log's readings with outliers; and the normal equations of a window,
assembled from its factors with no solver.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np

from legged_estimation.estimators.bloesch_mhe import bloesch_mhe
from legged_estimation.estimators.hartley_inmhe import hartley_inmhe
from legged_estimation.estimators.moving_horizon import WindowSettings
from legged_estimation.inference.diagnostics import stack
from legged_estimation.inference.policies import BloeschGN, Converged, Fixed
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions
from legged_estimation.models.hartley.process import propagate
from legged_estimation.models.sensors import Interval
from legged_estimation.pipeline import run_estimator
from legged_estimation.problems.hartley import window as hw
from legged_estimation.problems.hartley.slots import slot_index
from legged_estimation.simulation.bloesch import make_synthetic
from legged_estimation.simulation.hartley import make_hartley
from legged_estimation.simulation.layout import correlated
from settings import RECENTRE_RADIUS_M

BLOESCH = BloeschGN(1e-10, 1e-6, 20, 1e-3, 0.5, 1e-4, 30)
HARTLEY = Converged(1e-10, 1e-6, 20, True, 1e-3)
BLOESCH_POLISH = BloeschGN(1e-11, 1e-9, 60, 1e-3, 0.5, 1e-4, 30)
SHARE = 0.6
OUTLIER_M = 0.05  # an outlier on a contact's kinematic reading, m


class Keep:
    """
    A window solver that keeps each window it is given and hands it to the reference.
    """

    def __init__(self) -> None:
        self.windows = []
        self.inner = ReferenceGN()

    def solve(self, problem, options):
        self.windows.append(problem)
        return self.inner.solve(problem, options)


@lru_cache(maxsize=None)
def hartley_windows(layout: str = "quadruped", horizon: int = 5, share: float | None = None, steps: int = 120,
                    pattern: str | None = None) -> tuple:
    """
    Returns the windows of a log of Hartley's model with contact changes, dropouts, flags and stale samples, and that
    log.
    Args:
        - layout: quadruped or biped
        - horizon: N
        - share: the joint's share of a correlated log, None for an independent one
        - steps: the log's length
        - pattern: the contact schedule, by default walk on a quadruped and trot on a biped; four holds every contact
          down through its transitions, which no flag can follow
    """
    pattern = pattern or ("walk" if layout == "quadruped" else "trot")
    log = make_hartley(steps=steps, seed=3, layout=layout, pattern=pattern, dropouts=2,
                       flags=0 if pattern == "four" else 2,
                       stale_rate=0.03)
    log = log if share is None else correlated(log, share)
    keep = Keep()
    run_estimator(hartley_inmhe(WindowSettings(horizon), RECENTRE_RADIUS_M, log.imu, log.slip,
                                log.kinematics, keep,
                                ReferenceOptions(HARTLEY), "current"), log.inputs, log.x0, log.P0, 0)
    return tuple(keep.windows), log


@lru_cache(maxsize=None)
def bloesch_windows(layout: str = "quadruped", horizon: int = 5, share: float | None = None, steps: int = 120,
                    holes: float = 0.0) -> tuple:
    """
    Returns the windows of a log of Bloesch's model, and that log.
    Args:
        - layout: quadruped or biped
        - horizon: N
        - share: the joint's share of a correlated log, None for an independent one
        - steps: the log's length
        - holes: the share of contacts a node drops from its kinematics, drawn apart from the log's own draws: its logs
          measure every contact otherwise, and a node with few or none is what B1 holds
    """
    log = make_synthetic(steps=steps, seed=3, layout=layout)
    log = log if share is None else correlated(log, share)
    if holes:
        use = log.inputs.kin_use & (np.random.default_rng(7).random(log.inputs.kin_use.shape) >= holes)
        log = replace(log, inputs=replace(log.inputs, kin_use=use))
    keep = Keep()
    run_estimator(bloesch_mhe(WindowSettings(horizon), log.imu, log.slip, log.kinematics, keep,
                              ReferenceOptions(BLOESCH)), log.inputs, log.x0, log.P0, 0)
    return tuple(keep.windows), log


def with_outliers(inputs, count: int, rng):
    """
    Returns inputs with OUTLIER_M on each contact's kinematic reading at count samples past the tenth, each contact in a
    direction of its own.
    """
    y = inputs.y.copy()
    for k in rng.choice(np.arange(10, inputs.steps), size=count, replace=False):
        u = rng.normal(size=y[k].shape)
        y[k] += OUTLIER_M * u / np.linalg.norm(u, axis=1, keepdims=True)
    return replace(inputs, y=y)


def high_rate_window(rate: float, rng, steps: int = 4) -> object:
    r"""
    Returns a window whose every interval turns by rate = |\hat\omega| dt, far above what a log reaches: states that
    share one set of contacts, each propagated from the last, each measuring its contacts at their places with a little
    noise.
    Args:
        - rate: the angle of one interval, rad
        - rng: the generator
        - steps: its number of intervals
    """
    log = make_hartley(steps=8, seed=3, pattern="four")
    y0, J = log.inputs.y[0], log.inputs.J[0]
    legs = tuple(range(len(y0)))
    window = hw.place_first(hw.first_window(log.x0, log.P0), y0, J, legs, log.kinematics)
    x = window.nodes[0]
    feet = x.feet.copy()
    axis = rng.normal(size=3)
    a, dt = np.array([0.2, -0.1, 9.8]), 0.005
    w = x.b_w + rate / dt * axis / np.linalg.norm(axis)
    interval = Interval(a, w, dt, np.ones(len(y0), dtype=bool))
    for _ in range(steps):
        x = propagate(window.nodes[-1], a, w, dt)
        y = (feet - x.p) @ x.R_WB + 1e-4 * rng.normal(size=y0.shape)
        window = hw.append(window, interval, y, J, legs, (), (), log.imu, log.slip, log.kinematics)
    return window


def sample(windows, count: int = 25) -> list:
    """
    Returns about count windows, evenly spaced.
    """
    return list(windows[:: max(len(windows) // count, 1)])


def bloesch_minimum(window):
    """
    Returns a window of Bloesch's model at its minimum.
    """
    return ReferenceGN().solve(window, ReferenceOptions(BLOESCH_POLISH)).problem


def away(window, rng, attitude: float = 0.03, feet: float = 3e-3):
    """
    Returns a window of Bloesch's model at a start away from its minimum, in the attitudes and the contacts: Newton's
    steps differ from Gauss-Newton's for more than one iteration there.
    """
    minimum = bloesch_minimum(window)
    n, d = len(window.nodes), minimum.tangent_dims[0]
    delta = np.zeros((n, d))
    delta[:, 6:9], delta[:, 9:d - 6] = attitude * rng.normal(size=(n, 3)), feet * rng.normal(size=(n, d - 15))
    return minimum.retract(list(delta))


def newton_step(window):
    """
    Returns a window of Bloesch's model after one full step of Newton's method.
    """
    g, _ = normal_equations(window)
    delta = -np.linalg.solve(window.exact_hessian(), g)
    return window.retract(np.split(delta, np.cumsum(window.tangent_dims)[:-1]))


def gauss_newton_step(window):
    """
    Returns a window after one full step of Gauss-Newton.
    """
    return ReferenceGN().solve(window, ReferenceOptions(Fixed(1))).problem


def normal_equations(window) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Returns A^\top e and A^\top A of a window at its current states, assembled from its factors.
    """
    offsets = np.cumsum([0, *window.tangent_dims])
    g, H = np.zeros(offsets[-1]), np.zeros((offsets[-1], offsets[-1]))
    for b in window.linearize():
        A = np.zeros((len(b.e), offsets[-1]))
        for node, J in zip(b.nodes, b.J, strict=True):
            A[:, offsets[node] : offsets[node + 1]] = J
        g += A.T @ b.e
        H += A.T @ A
    return g, H


def qp_blocks(solver) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns the gradient and Hessian of the QP an acados solver has just solved, assembled from its stages, after
    checking that its dynamics are z_{k+1} = v_k.
    Args:
        - solver: inference/acados/stages.py StageSolver
    """
    n, d = solver.n, solver.d
    g, H = np.zeros(n * d), np.zeros((n * d, n * d))
    s = solver.solver
    for k in range(n):
        at = np.arange(k * d, (k + 1) * d)
        g[at] += s.get_from_qp_in(k, "q").ravel()
        H[np.ix_(at, at)] += s.get_from_qp_in(k, "Q")
        if k + 1 < n:
            assert np.all(s.get_from_qp_in(k, "A") == 0.0) and np.array_equal(s.get_from_qp_in(k, "B"), np.eye(d))
            assert np.all(s.get_from_qp_in(k, "b") == 0.0)
            after = at + d
            g[after] += s.get_from_qp_in(k, "r").ravel()
            H[np.ix_(after, after)] += s.get_from_qp_in(k, "R")
            S = s.get_from_qp_in(k, "S")
            H[np.ix_(after, at)] += S
            H[np.ix_(at, after)] += S.T
    return g, H


def one_step_criterion(window, stages, step, reference) -> dict:
    r"""
    Returns |A (\delta_a - \delta_ref)|, its bound, 1e-9 + 10 u \kappa(\Lambda_s) |A \delta_ref|, with \kappa measured
    on this window, and the bound's second term and \kappa: HPIPM solves the normal equations, and cannot agree with a
    QR's rounding.
    """
    m = stages.slots
    A, _ = stack(step.blocks, window.tangent_dims)
    s = np.concatenate([stages.scale[k][slot_index(x, m)] for k, x in enumerate(window.nodes)])
    kappa = np.linalg.cond((A * s).T @ (A * s))
    ours, theirs = np.concatenate(step.step()), np.concatenate(reference.step())
    second = 10.0 * (np.finfo(float).eps / 2.0) * kappa * float(np.linalg.norm(A @ theirs))
    error = float(np.linalg.norm(A @ (ours - theirs)))
    return {"error": error, "bound": 1e-9 + second, "second": second, "kappa": kappa}


def one_window_per_length(windows, longest: int = 5) -> list:
    """
    Returns the first window of each length below the longest: start-up windows, which hold few contact sets.
    """
    return [next(w for w in windows if len(w.nodes) == n) for n in range(1, longest + 1)]


def assembled(Hd: np.ndarray, Ho: np.ndarray) -> np.ndarray:
    """
    Returns the symmetric matrix of block-tridiagonal blocks.
    Args:
        - Hd: diagonal blocks, shape (n, d, d)
        - Ho: blocks (k + 1, k), shape (n - 1, d, d)
    """
    n, d = Hd.shape[:2]
    H = np.zeros((n * d, n * d))
    for k in range(n):
        H[d * k : d * (k + 1), d * k : d * (k + 1)] = Hd[k]
    for k in range(n - 1):
        H[d * (k + 1) : d * (k + 2), d * k : d * (k + 1)] = Ho[k]
        H[d * k : d * (k + 1), d * (k + 1) : d * (k + 2)] = Ho[k].T
    return H
