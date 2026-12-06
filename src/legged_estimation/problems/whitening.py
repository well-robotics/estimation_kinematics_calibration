r"""
Whitening a covariance (docs/contact_aided_mhe.md, Whitening and units): W = L^{-1} with
\Sigma = L L^\top, so that |W e|^2 = e^\top \Sigma^{-1} e, lower triangular. \Sigma itself is never inverted.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.linalg import solve_triangular


def whitener(Sigma: np.ndarray) -> np.ndarray:
    r"""
    Returns W = L^{-1} with \Sigma = L L^\top.
    Note: raises np.linalg.LinAlgError if \Sigma is not positive definite.
    Args:
        - Sigma: a covariance, shape (n, n)
    Returns:
        - lower triangular, shape (n, n)
    """
    L = np.linalg.cholesky(Sigma)
    return solve_triangular(L, np.eye(len(Sigma)), lower=True)


def on_all_contacts(W: np.ndarray, legs: Sequence[int], m: int) -> np.ndarray:
    """
    Returns the lower triangle of a whitener of some contacts' rows on all the robot's, zero for a contact not used, in
    the order of numpy's tril_indices. A back-end that holds every contact reads this.
    Args:
        - W: the whitener of the contacts used, shape (3k, 3k)
        - legs: the robot contact of each block of W, ascending
        - m: the robot's number of contacts
    Returns:
        - shape (3m (3m + 1) / 2,)
    Raises:
        - ValueError: an entry above the diagonal, which the triangle would lose
    """
    n = 3 * m
    out = np.zeros((n, n))
    rows = [3 * leg + r for leg in legs for r in range(3)]
    out[np.ix_(rows, rows)] = W
    if np.any(np.triu(out, 1) != 0.0):
        raise ValueError("a kinematic whitener is not lower triangular in the contacts' order")
    return out[np.tril_indices(n)]
