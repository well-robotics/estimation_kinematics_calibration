r"""
Bloesch's window solved by acados (docs/solvers.md): Gauss-Newton SQP with full steps, stopping on acados's residuals
in scaled units. There is no line search and no safeguard: the invariant arrival leaves no saddle point in the windows
of B1 and G1.

If the solve does not end in success, what comes next asks its iterate for a covariance: one that does not factorize,
or whose retraction raises, gives way to the start; one that is not finite goes straight to the start. The failure is
reported either way.

The tangent is scaled, \delta = s \circ z, s each coordinate's curvature at the window's start
(problems/bloesch/packing.py window_scale). The iterations stay in the chart of the window's start,
x \boxplus s \circ z, which a cost's minimum does not depend on.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from legged_estimation.inference.acados.stages import ITERATION_CAP, NOT_A_NUMBER, STATUS_NAMES, SUCCESS, StageSolver
from legged_estimation.inference.protocol import Solution
from legged_estimation.inference.reference_gn import newest_covariance
from legged_estimation.problems.bloesch.packing import stage_parameters, window_scale
from legged_estimation.problems.bloesch.window import BloeschWindow


@dataclass(frozen=True)
class AcadosBloeschOptions:
    """
    acados's settings for Bloesch's window (configs/estimators/bloesch_mhe.yaml solver.acados).
    """

    tolerance: float  # on each of acados's residuals, in scaled units
    max_steps: int  # SQP iterations

    def __post_init__(self) -> None:
        if not 1 <= self.max_steps <= ITERATION_CAP:
            raise ValueError(f"max_steps must be between 1 and the generated code's {ITERATION_CAP}, got "
                             f"{self.max_steps}")


def _with_a_covariance(start: BloeschWindow, kept: list[np.ndarray]) -> BloeschWindow:
    """
    Returns the window to keep after a solve that failed: its last iterate if it factorizes, else the start.
    Args:
        - start: the window at its start
        - kept: the iterate's increments, unscaled, per node
    Returns:
        - the window
    """
    try:
        window = start.retract(kept)
        newest_covariance(window)
    except (np.linalg.LinAlgError, ValueError):
        return start
    return window


class AcadosBloesch:
    """
    Solves Bloesch's windows, with one acados solver per number of contacts and of states.
    """

    def __init__(self) -> None:
        self.solvers: dict[tuple, StageSolver] = {}

    def _solver(self, m: int, n: int, options: AcadosBloeschOptions) -> StageSolver:
        key = (m, n, options.tolerance, options.max_steps)
        if key not in self.solvers:
            self.solvers[key] = StageSolver("bloesch", m, n)
            self.solvers[key].options(options.max_steps, options.tolerance)
        return self.solvers[key]

    def solve(self, problem: BloeschWindow, options: AcadosBloeschOptions) -> Solution:
        """
        Solves a window from its current states.
        Args:
            - problem: Bloesch's window
            - options: acados's settings
        Returns:
            - the solution; the covariance is left to reference_gn.newest_covariance
        Raises:
            - ValueError: a window the stages cannot hold
        """
        t0 = time.perf_counter()
        n = len(problem.nodes)
        s = window_scale(problem)
        P, pg = stage_parameters(problem, s)
        solver = self._solver(problem.nodes[0].m, n, options)
        status = solver.solve(P, pg)
        if not np.all(np.isfinite(solver.x)):  # an iterate that is not finite keeps the start
            return Solution(problem, STATUS_NAMES[NOT_A_NUMBER], False, solver.iterations(), None, None, "final",
                            time.perf_counter() - t0)
        increments = list(solver.x.reshape(n, -1) * s)
        solved = problem.retract(increments) if status == SUCCESS else _with_a_covariance(problem, increments)
        return Solution(solved, STATUS_NAMES.get(status, str(status)), status == SUCCESS, solver.iterations(), None,
                        None, "final", time.perf_counter() - t0)
