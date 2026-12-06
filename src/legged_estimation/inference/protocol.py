r"""
What a window solver gives back, and the protocol every solver follows: it sees only the window problem
(problems/protocol.py) and its own options, stored apart from the estimator's settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from legged_estimation.problems.protocol import WindowProblem


@dataclass(frozen=True)
class Solution:
    """
    One solve of one window.
    """

    problem: object  # the window at the solver's output
    status: str  # how it stopped
    success: bool  # whether it stopped by its rule
    # the length of step_norms: it counts an abandoned run's failed step, and not a guard's retaken one; for a solver
    # that stops internally, its own count of steps, with a second solve's or the reference's
    iterations: int
    step_norms: tuple[float, ...] | None  # each step in the window metric, or None for a solver that stops internally
    # the newest node's block of Lambda^{-1}; None: reference_gn.newest_covariance(problem)
    newest_covariance: np.ndarray | None
    factorized_at: str  # "final": the covariance is of the output; "last_step": of the last factorization
    seconds: float  # time in the solver, s


class WindowSolver(Protocol):
    """
    A back-end: the reference Gauss-Newton, Fatrop, acados or the custom kernel.
    """

    def solve(self, problem: WindowProblem, options: object) -> Solution:
        """
        Solves a window from its current states.
        Args:
            - problem: the window (problems/protocol.py)
            - options: the back-end's options
        Returns:
            - the solution
        """
