r"""
The distance of a solver's output from a window's reference solution, in the window's own metric:

    \varepsilon = |R^* (X \boxminus X^*)|              R^* the chained QR factor at X^*

in posterior standard deviations: the error of any linear function of the window's states is at most \varepsilon times
its posterior standard deviation (CAEKF SOLVERS.md). The attitudes are projected onto SO(3) first, so a solver's
rounding in a rotation matrix does not read as a distance. distance is the one entry point; ChainFactors.metric is its
arithmetic.
"""

from __future__ import annotations

from legged_estimation.inference.reference_gn import factorize
from legged_estimation.problems.elimination import ChainFactors
from legged_estimation.problems.protocol import WindowProblem


def reference_metric(reference: WindowProblem) -> ChainFactors:
    """
    Returns the factorization at a window's reference solution.
    Args:
        - reference: the window at its reference states, projected onto SO(3) by the caller's normalized()
    Returns:
        - the factors
    """
    return factorize(reference)


def distance(problem: WindowProblem, reference: WindowProblem, factors: ChainFactors) -> float:
    """
    Returns the distance of a window's states from a reference solution of the same window.
    Args:
        - problem: the window at the solver's output
        - reference: the window at the reference solution
        - factors: reference_metric(reference)
    Returns:
        - in posterior standard deviations
    """
    return factors.metric(problem.normalized().boxminus(reference.normalized()))
