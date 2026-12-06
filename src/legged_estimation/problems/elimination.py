r"""
Least squares on a chain of nodes by one sweep of QR factorizations (docs/contact_aided_mhe.md, Solving one window and
Sliding the window), for nodes of any sizes: each factor touches one node or two consecutive ones, so the Gauss-Newton
Hessian \Lambda = A^\top A is block tridiagonal and its square root is block upper bidiagonal.

    [A_jj, A_{j,j+1}, e_j] = O_j [[R_jj, R_{j,j+1}, d_j], [0, \bar R_{j+1}, \bar d_{j+1}]]
        rows on node j: the carried ones and the factors whose first node is j
    \delta_k = -R_kk^{-1} d_k
    \delta_j = -R_jj^{-1} (d_j + R_{j,j+1} \delta_{j+1})          the minimizer of |e + A \delta|^2
    |A \delta|^2 = \sum_j |d_j|^2
    Cov(\delta_k) = (R_kk^\top R_kk)^{-1}
        the newest block of \Lambda^{-1}, without forming \Lambda

Eliminating the first node alone, from the factors that touch it, is the marginalization: the carried rows are the
square-root information and offset of the new arrival. QR never forms A^\top A, whose condition number is the square of
the transition weights' (docs/contact_aided_mhe.md, The Schur complement, and why QR): at 400 Hz a Schur complement
reproduced the filter's predicted covariance to a relative 1.6e-6, QR to 3e-12.

Both families use this one primitive; QR is unique up to the signs of its rows, so comparisons use R^\top R and R^\top
d.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from legged_estimation.problems.protocol import FactorBlock

PIVOT_TOLERANCE = 1e-10  # relative to the largest pivot of the node (CAEKF caekf/inmhe/sweep.py)


class UndeterminedNode(np.linalg.LinAlgError):
    """
    A node's increment is not determined by the factors that touch it (a zero pivot in the sweep).
    """


@dataclass(frozen=True)
class ChainFactors:
    """
    The factorization of one linearization: the block upper bidiagonal square root and its right-hand side.
    """

    R_diag: list[np.ndarray]  # R_jj, shape (d_j, d_j)
    R_next: list[np.ndarray]  # R_{j,j+1}, shape (d_j, d_{j+1}); empty for the last node
    d: list[np.ndarray]  # shape (d_j,)

    def step(self) -> list[np.ndarray]:
        r"""
        Returns the Gauss-Newton increments \delta_j by back substitution.
        """
        n = len(self.R_diag)
        out: list[np.ndarray] = [np.zeros(0)] * n
        for j in range(n - 1, -1, -1):
            rhs = self.d[j] if j == n - 1 else self.d[j] + self.R_next[j] @ out[j + 1]
            out[j] = -solve_triangular(self.R_diag[j], rhs, lower=False)
        return out

    def step_norm(self) -> float:
        r"""
        Returns |A \delta| of the increment, the step in the window metric (the Gauss-Newton decrease is half its
        square).
        """
        return float(np.sqrt(sum(float(v @ v) for v in self.d)))

    def newest_covariance(self) -> np.ndarray:
        r"""
        Returns (R_kk^\top R_kk)^{-1}, the newest node's block of \Lambda^{-1}, symmetrized.
        """
        Ri = solve_triangular(self.R_diag[-1], np.eye(len(self.R_diag[-1])), lower=False)
        P = Ri @ Ri.T
        return 0.5 * (P + P.T)

    def metric(self, increments: list[np.ndarray]) -> float:
        r"""
        Returns |A \delta| of any increment: the distance of a point from this linearization in the window's own metric,
        in posterior standard deviations when the factorization is at a solution.
        Args:
            - increments: per node, shape (d_j,)
        Returns:
            - the distance
        """
        total = 0.0
        for j, delta in enumerate(increments):
            row = self.R_diag[j] @ delta
            if j + 1 < len(increments):
                row = row + self.R_next[j] @ increments[j + 1]
            total += float(row @ row)
        return float(np.sqrt(total))


def _triangularize(M: np.ndarray) -> np.ndarray:
    """
    Returns the R of a QR factorization, padded with zero rows to at least as many rows as columns.
    """
    R = np.linalg.qr(M, mode="r")
    if R.shape[0] < M.shape[1]:
        R = np.vstack([R, np.zeros((M.shape[1] - R.shape[0], M.shape[1]))])
    return R


def _check(R: np.ndarray, node: int) -> None:
    pivots = np.abs(np.diag(R))
    if pivots.size and not pivots.min() > PIVOT_TOLERANCE * pivots.max():
        raise UndeterminedNode(f"Node {node} is not determined by the factors that touch it (pivot ratio "
                               f"{pivots.min() / max(pivots.max(), 1e-300):.1e}).")


def chain_qr(blocks: list[FactorBlock], dims: list[int]) -> ChainFactors:
    """
    Factorizes the stacked whitened factors of a chain, node by node.
    Args:
        - blocks: the factors; each touches one node or two consecutive ones
        - dims: the size of each node's increment
    Returns:
        - the factorization
    Raises:
        - UndeterminedNode: a zero pivot (a node, or a direction of the whole chain, without information)
        - ValueError: a factor that is not on the chain
    """
    n = len(dims)
    by_first: list[list[FactorBlock]] = [[] for _ in range(n)]
    for b in blocks:
        if len(b.nodes) > 2 or (len(b.nodes) == 2 and b.nodes[1] != b.nodes[0] + 1):
            raise ValueError(f"A factor touches nodes {b.nodes}: not a chain.")
        by_first[b.nodes[0]].append(b)
    R_diag, R_next, d = [], [], []
    carry_R, carry_d = np.zeros((0, dims[0])), np.zeros(0)
    for j in range(n):
        dj = dims[j]
        dn = dims[j + 1] if j + 1 < n else 0
        M = np.zeros((len(carry_R) + sum(len(b.e) for b in by_first[j]), dj + dn + 1))
        M[: len(carry_R), :dj], M[: len(carry_R), -1] = carry_R, carry_d
        at = len(carry_R)
        for b in by_first[j]:
            to = at + len(b.e)
            M[at:to, :dj], M[at:to, -1] = b.J[0], b.e
            if len(b.nodes) == 2:
                M[at:to, dj : dj + dn] = b.J[1]
            at = to
        R = _triangularize(M)
        _check(R[:dj, :dj], j)
        R_diag.append(R[:dj, :dj])
        R_next.append(R[:dj, dj : dj + dn])
        d.append(R[:dj, -1].copy())
        carry_R, carry_d = R[dj : dj + dn, dj : dj + dn], R[dj : dj + dn, -1]
    return ChainFactors(R_diag, R_next, d)


def eliminate_first(blocks: list[FactorBlock], dim_old: int, keep: list[int]) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Eliminates the oldest node from the factors that touch it (docs/contact_aided_mhe.md, Sliding the window): QR of
    [A_s, A_{s+1} S_0^\top, e] with the untouched columns of the next node dropped before factorizing.
    Args:
        - blocks: the factors that touch node 0 (the arrival, the transition to node 1, the kinematics)
        - dim_old: the size of node 0
        - keep: the columns of node 1 the factors touch (S_0)
    Returns:
        - W0: the new square-root information on those columns, upper triangular, shape (len(keep), len(keep))
        - c0: its offset, shape (len(keep),): the new arrival residual is W0 \xi[S_0] + c0
    Raises:
        - UndeterminedNode: node 0 is not determined by those factors
    """
    rows = []
    for b in blocks:
        r = len(b.e)
        J1 = b.J[1][:, keep] if len(b.nodes) == 2 else np.zeros((r, len(keep)))
        rows.append(np.hstack([b.J[0], J1, b.e[:, None]]))
    R = _triangularize(np.vstack(rows))
    _check(R[:dim_old, :dim_old], 0)
    q = len(keep)
    return R[dim_old : dim_old + q, dim_old : dim_old + q].copy(), R[dim_old : dim_old + q, -1].copy()
