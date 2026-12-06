r"""
The outer Gauss-Newton loop of Hartley's window on a solver of quadratic programs, Fatrop's or acados's. Hartley's
window has no cost: its solution is the fixed point of the first-estimate Gauss-Newton steps (docs/solvers.md), and a
solver's own nonlinear iteration would stop elsewhere. So each iteration hands the solver one QP, the window's stages
(problems/hartley/symbolic.py) linearized at the current states, from zero increments, and the shared engine
(inference/policies.py) decides what to do with the step, its norm |A \delta| read from the numbers' own linearization.

The window is moved to its oldest base first and scaled by the curvature at its start (problems/hartley/slots.py). A QP
that fails, or a step that is not finite, is the engine's failure.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from legged_estimation.inference.policies import Converged, Fixed, P3, iterate
from legged_estimation.inference.protocol import Solution
from legged_estimation.problems.hartley.slots import SlotStages, moved_back, slot_index, slot_stages, stage_states
from legged_estimation.problems.hartley.window import HartleyWindow

# (slots, states, stage parameters (n, np), the arrival's (npg,)) -> the scaled increments, shape (n, d)
QpSolver = Callable[[int, int, np.ndarray, np.ndarray], np.ndarray]


class QpStep:
    """
    One Gauss-Newton step, as the engine reads it.
    """

    def __init__(self, blocks: list, increments: list[np.ndarray]) -> None:
        self.blocks, self.increments = blocks, increments

    def step(self) -> list[np.ndarray]:
        """
        Returns the increment of each node.
        Raises:
            - ValueError: a step that is not finite
        """
        if not all(np.all(np.isfinite(d)) for d in self.increments):
            raise ValueError("the QP's step is not finite")
        return self.increments

    def step_norm(self) -> float:
        r"""
        Returns |A \delta|, from the numbers' linearization.
        """
        total = 0.0
        for b in self.blocks:
            r = sum(J @ self.increments[node] for node, J in zip(b.nodes, b.J, strict=True))
            total += float(r @ r)
        return float(np.sqrt(total))


def qp_step(stages: SlotStages, window: HartleyWindow, qp: QpSolver) -> QpStep:
    """
    Takes one Gauss-Newton step of a window's stages.
    Args:
        - stages: the window as packed at its start (problems/hartley/slots.py slot_stages)
        - window: the window at its current states, at the same base
        - qp: the solver of one QP
    Returns:
        - the step
    Raises:
        - np.linalg.LinAlgError: the QP failed
    """
    blocks = window.linearize()
    z = qp(stages.slots, len(window.nodes), *stage_states(stages, window, blocks))
    delta = z * stages.scale
    return QpStep(blocks, [delta[k][slot_index(x, stages.slots)] for k, x in enumerate(window.nodes)])


def solve_hartley(problem: HartleyWindow, policy: Converged | P3 | Fixed, qp: QpSolver) -> Solution:
    """
    Solves a window of Hartley's model by Gauss-Newton steps, each one QP.
    Args:
        - problem: the window at its current states
        - policy: when the loop stops (inference/policies.py)
        - qp: the solver of one QP
    Returns:
        - the solution; the covariance is left to reference_gn.newest_covariance
    """
    t0 = time.perf_counter()
    stages = slot_stages(problem)
    out = iterate(stages.window, policy, lambda window: qp_step(stages, window, qp))
    return Solution(moved_back(problem, out.problem, stages.translation), out.status, out.success,
                    len(out.step_norms), out.step_norms, None, "final", time.perf_counter() - t0)
