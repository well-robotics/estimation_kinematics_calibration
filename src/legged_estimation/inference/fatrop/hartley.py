r"""
Hartley's window solved by Fatrop through CasADi (docs/solvers.md): the shared outer Gauss-Newton loop
(inference/gn_loop.py), each step one QP of the window's stages linearized at zero increments, y_0 + J_0 [z; v], solved
by Fatrop (ocp.py). The window has no cost, so Fatrop never sees the nonlinear stages.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from legged_estimation.inference.fatrop.ocp import run, window_solver
from legged_estimation.inference.gn_loop import solve_hartley
from legged_estimation.inference.policies import Converged, Fixed, P3
from legged_estimation.inference.protocol import Solution
from legged_estimation.problems.hartley.window import HartleyWindow
from legged_estimation.problems.symbolic import Stages

QP_OPTIONS = {"tol": 1e-12, "max_iter": 50}  # a QP with no inequality: Fatrop's first Newton step solves it


@dataclass(frozen=True)
class FatropHartleyOptions:
    """
    Fatrop's settings for Hartley's window.
    """

    policy: Converged | P3 | Fixed  # when the outer loop stops


def linearized(stages: Stages) -> ca.Function:
    """
    Returns the stages' four outputs as affine functions of (z, v), their linearization at zero.
    Args:
        - stages: problems/symbolic.py Stages
    """
    zv = ca.vertcat(stages.z, stages.v)
    zero = ca.DM.zeros(zv.numel())
    out = []
    for y in (stages.first, stages.middle, stages.last, stages.alone):
        J = ca.jacobian(y, zv)
        out.append(ca.substitute(y, zv, zero) + ca.mtimes(ca.substitute(J, zv, zero), zv))
    return ca.Function("linearized", [stages.z, stages.v, stages.p, stages.p_global], out)


class FatropHartley:
    """
    Solves Hartley's windows, with one QP solver per number of contacts and of states.
    """

    def __init__(self) -> None:
        self.solvers: dict[tuple[int, int], tuple[ca.Function, int]] = {}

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
            - np.linalg.LinAlgError: Fatrop failed
        """
        if (slots, n) not in self.solvers:
            from legged_estimation.problems.symbolic import stages

            s = stages("hartley", slots)
            d = s.z.shape[0]
            self.solvers[(slots, n)] = (window_solver(f"hartley_m{slots}_n{n}", linearized(s), n, d, s.p.shape[0],
                                                      s.p_global.shape[0], QP_OPTIONS), d)
        solver, d = self.solvers[(slots, n)]
        z, stats = run(solver, n, d, parameters, p_global)
        if not stats["success"]:
            raise np.linalg.LinAlgError(f"Fatrop's status {stats['return_status']}")
        return z

    def solve(self, problem: HartleyWindow, options: FatropHartleyOptions) -> Solution:
        """
        Solves a window from its current states.
        Args:
            - problem: Hartley's window
            - options: Fatrop's settings
        Returns:
            - the solution; the covariance is left to reference_gn.newest_covariance
        """
        return solve_hartley(problem, options.policy, self.qp)
