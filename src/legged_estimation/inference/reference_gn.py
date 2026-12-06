r"""
The reference Gauss-Newton: the correctness benchmark of every back-end, for both families (docs/solvers.md, The
reference Gauss-Newton; CAEKF caekf/inmhe/sweep.py). Each step linearizes the window, factorizes it by one QR sweep
along the chain, takes the full step and retracts; the policy says when to stop (inference/policies.py).

The newest covariance is taken from a fresh sweep at the output, [\Lambda^{-1}]_{kk} at the current states. At N = 0
this gives an added contact the posterior attitude, as the invariant EKF does.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from legged_estimation.inference.policies import BloeschGN, Converged, Fixed, P3, iterate
from legged_estimation.inference.protocol import Solution
from legged_estimation.problems.elimination import ChainFactors, chain_qr
from legged_estimation.problems.protocol import WindowProblem


def factorize(problem: WindowProblem) -> ChainFactors:
    """
    Linearizes a window at its current states and factorizes it.
    Args:
        - problem: the window
    Returns:
        - the factorization
    """
    return chain_qr(problem.linearize(), problem.tangent_dims)


def newest_covariance(problem: WindowProblem) -> np.ndarray:
    r"""
    Returns the newest state's block of \Lambda^{-1} at a window's current states.
    Args:
        - problem: the window
    Returns:
        - shape (d_k, d_k)
    """
    return factorize(problem).newest_covariance()


@dataclass(frozen=True)
class ReferenceOptions:
    """
    The reference Gauss-Newton's options: its stopping policy.
    """

    policy: Converged | BloeschGN | P3 | Fixed


class ReferenceGN:
    """
    The solver.
    """

    def solve(self, problem: WindowProblem, options: ReferenceOptions) -> Solution:
        """
        Solves a window from its current states.
        Args:
            - problem: the window
            - options: its stopping policy
        Returns:
            - the solution; the covariance is left to newest_covariance
        """
        t0 = time.perf_counter()
        out = iterate(problem, options.policy, factorize)
        return Solution(problem=out.problem, status=out.status, success=out.success, iterations=len(out.step_norms),
                        step_norms=out.step_norms, newest_covariance=None, factorized_at="final",
                        seconds=time.perf_counter() - t0)
