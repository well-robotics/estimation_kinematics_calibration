r"""
What a solve leaves to look at (docs/contact_aided_mhe.md, Positive definiteness; Numerical notes): the normal
equations in units of each coordinate's curvature, which vanish at the fixed point, and the stacked Jacobian. For a
window with a cost: Newton's method with the exact Hessian polishes a solution to the rounding floor, where
Gauss-Newton contracts slowly (CAEKF caekf/mhe/reference.py, whose constants these are).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

from legged_estimation.problems.protocol import FactorBlock, WindowProblem

CURVATURE_FLOOR = 1e-8  # of a node's largest curvature, for a coordinate without information
POLISH_TOL = 1e-11  # a Newton step in the metric below this ends a polish
POLISH_STEPS = 8  # the cap on a polish
POLISH_STALL = 0.1  # a Newton step that no longer shrinks tenfold ends a polish: it is at its rounding
def scaled_gradient(blocks: list[FactorBlock], dims: list[int]) -> float:
    r"""
    Returns max_i |(A^\top e)_i| / sqrt(\Lambda_ii): the normal equations that vanish at the fixed point (with Hartley's
    arrival, its first-estimate Jacobian), in units of each coordinate's curvature; the diagonal is floored at
    CURVATURE_FLOOR of the node's largest entry, as a coordinate without information has a zero gradient.
    Args:
        - blocks: the window's linearization
        - dims: the size of each node's increment
    Returns:
        - the largest ratio
    """
    g = [np.zeros(d) for d in dims]
    diag = [np.zeros(d) for d in dims]
    for b in blocks:
        for j, J in zip(b.nodes, b.J):
            g[j] += J.T @ b.e
            diag[j] += np.sum(J**2, axis=0)
    return float(np.max([np.max(np.abs(gj) / np.sqrt(np.maximum(dg, CURVATURE_FLOOR * max(dg.max(), 1e-300))))
                         for gj, dg in zip(g, diag)]))


def stack(blocks: list[FactorBlock], dims: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """
    Stacks a linearization into one dense Jacobian (for tests and diagnostics).
    Args:
        - blocks: the window's linearization
        - dims: the size of each node's increment
    Returns:
        - A, shape (rows, sum of dims)
        - e, shape (rows,)
    """
    offsets = np.concatenate([[0], np.cumsum(dims)])
    A = np.zeros((sum(len(b.e) for b in blocks), offsets[-1]))
    row = 0
    for b in blocks:
        for j, J in zip(b.nodes, b.J):
            A[row : row + len(b.e), offsets[j] : offsets[j + 1]] = J
        row += len(b.e)
    return A, np.concatenate([b.e for b in blocks])


def _split(delta: np.ndarray, dims: list[int]) -> list[np.ndarray]:
    return np.split(delta, np.cumsum(dims)[:-1])


def newton_step(problem: WindowProblem) -> tuple[object, float]:
    r"""
    Takes one Newton step with the exact Hessian, a Gauss-Newton step (by QR of the stacked Jacobian) where the Hessian
    is not positive definite.
    Args:
        - problem: a window with a cost
    Returns:
        - the moved window
        - the step in the window's metric, |A \delta|
    """
    A, e = stack(problem.linearize(), problem.tangent_dims)
    g = A.T @ e
    try:
        L = np.linalg.cholesky(problem.exact_hessian())
        delta = -solve_triangular(L.T, solve_triangular(L, g, lower=True), lower=False)
    except np.linalg.LinAlgError:
        Q, R = np.linalg.qr(A)
        delta = solve_triangular(R, -(Q.T @ e))
    return problem.retract(_split(delta, problem.tangent_dims)), float(np.linalg.norm(A @ delta))


def newton_polish(problem: WindowProblem, tol: float = POLISH_TOL,
                  max_steps: int = POLISH_STEPS) -> tuple[object, list[float]]:
    """
    Polishes a solution to the window's minimizer: stops when a step in the metric is below tol, or no longer shrinks
    tenfold.
    Args:
        - problem: a window with a cost, at or near a solution
        - tol: the step tolerance
        - max_steps: the cap on the steps
    Returns:
        - the polished window
        - the metric norms of its steps
    """
    steps: list[float] = []
    for _ in range(max_steps):
        problem, norm = newton_step(problem)
        steps.append(norm)
        if norm <= tol or (len(steps) > 1 and norm > POLISH_STALL * steps[-2]):
            break
    return problem, steps

