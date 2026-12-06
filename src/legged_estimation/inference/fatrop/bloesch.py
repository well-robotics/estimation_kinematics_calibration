r"""
Bloesch's window solved by Fatrop through CasADi (docs/solvers.md): the window's cost over its scaled increments,
\delta = s \circ z with s each coordinate's curvature at the window's start (problems/bloesch/packing.py
window_scale), one NLP (ocp.py), Fatrop's interior point with its filter line search, the exact Hessian of the cost
that CasADi derives, and its inertia correction. The stopping test is Fatrop's, on the scaled problem.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import casadi as ca
import numpy as np

from legged_estimation.inference.fatrop.ocp import run, window_solver
from legged_estimation.inference.protocol import Solution
from legged_estimation.problems.bloesch.packing import stage_parameters, window_scale
from legged_estimation.problems.bloesch.window import BloeschWindow


@dataclass(frozen=True)
class FatropBloeschOptions:
    """
    Fatrop's settings for Bloesch's window (configs/estimators/bloesch_mhe.yaml solver.fatrop).
    """

    tolerance: float  # Fatrop's tol
    max_iter: int  # Fatrop's max_iter

    def __post_init__(self) -> None:
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be at least 1, got {self.max_iter}")


class FatropBloesch:
    """
    Solves Bloesch's windows, with one solver per number of contacts, of states and set of options.
    """

    def __init__(self) -> None:
        self.solvers: dict[tuple, ca.Function] = {}

    def _solver(self, m: int, n: int, options: FatropBloeschOptions) -> ca.Function:
        key = (m, n, options.tolerance, options.max_iter)
        if key not in self.solvers:
            from legged_estimation.problems.symbolic import stages

            s = stages("bloesch", m)
            self.solvers[key] = window_solver(f"bloesch_m{m}_n{n}", s.function("stages"), n, s.z.shape[0],
                                              s.p.shape[0], s.p_global.shape[0],
                                              {"tol": options.tolerance, "max_iter": options.max_iter})
        return self.solvers[key]

    def solve(self, problem: BloeschWindow, options: FatropBloeschOptions) -> Solution:
        """
        Solves a window from its current states.
        Args:
            - problem: Bloesch's window
            - options: Fatrop's settings
        Returns:
            - the solution; the covariance is left to reference_gn.newest_covariance
        """
        t0 = time.perf_counter()
        m, n = problem.nodes[0].m, len(problem.nodes)
        s = window_scale(problem)
        P, pg = stage_parameters(problem, s)
        z, stats = run(self._solver(m, n, options), n, s.size, P, pg)
        solved = problem.retract(list(z * s)) if np.all(np.isfinite(z)) else problem  # else keeps the start
        return Solution(solved, f"fatrop:{stats['return_status']}", bool(stats["success"]), int(stats["iter_count"]),
                        None, None, "final", time.perf_counter() - t0)
