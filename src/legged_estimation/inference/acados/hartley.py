r"""
Hartley's window solved by acados (docs/solvers.md): the shared outer Gauss-Newton loop (inference/gn_loop.py), each
step one SQP iteration of acados from zero increments and multipliers, so that its QP is the window's linearization at
the current states. The tolerances are zero, as acados would otherwise stop before the QP of a window already at its
rule, and the iteration cap (status 2) is its success. Its residual statistics are not read: with zero multipliers
res_stat is no measure at a window's minimum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from legged_estimation.inference.acados.stages import AT_THE_CAP, StageSolver
from legged_estimation.inference.gn_loop import solve_hartley
from legged_estimation.inference.policies import Converged, Fixed, P3
from legged_estimation.inference.protocol import Solution
from legged_estimation.problems.hartley.window import HartleyWindow


@dataclass(frozen=True)
class AcadosHartleyOptions:
    """
    acados's settings for Hartley's window.
    """

    policy: Converged | P3 | Fixed  # when the outer loop stops


class AcadosHartley:
    """
    Solves Hartley's windows, with one acados solver per number of contacts and of states.
    """

    def __init__(self) -> None:
        self.solvers: dict[tuple[int, int], StageSolver] = {}

    def _solver(self, slots: int, n: int) -> StageSolver:
        if (slots, n) not in self.solvers:
            self.solvers[(slots, n)] = StageSolver("hartley", slots, n)
            self.solvers[(slots, n)].options(1, 0.0)
        return self.solvers[(slots, n)]

    def qp(self, slots: int, n: int, parameters: np.ndarray, p_global: np.ndarray) -> np.ndarray:
        """
        Solves one QP of a window's stages.
        Args:
            - slots: the robot's number of contacts
            - n: the window's states
            - parameters, p_global: problems/hartley/slots.py stage_states
        Returns:
            - the scaled increments, shape (n, d)
        Raises:
            - np.linalg.LinAlgError: the QP failed
        """
        solver = self._solver(slots, n)
        status = solver.solve(parameters, p_global)
        if status != AT_THE_CAP:
            raise np.linalg.LinAlgError(f"acados's status {status}")
        return solver.x.reshape(n, -1)

    def solve(self, problem: HartleyWindow, options: AcadosHartleyOptions) -> Solution:
        """
        Solves a window from its current states.
        Args:
            - problem: Hartley's window
            - options: acados's settings
        Returns:
            - the solution; the covariance is left to reference_gn.newest_covariance
        """
        return solve_hartley(problem, options.policy, self.qp)
