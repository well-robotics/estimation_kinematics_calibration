r"""
Independent forms of Hartley's discrete transition, kept in the tests (the package computes B as a block of e^{A^L dt}
and \Phi_k as T_{k+1} \Phi^L T_k^{-1}):

- B from its closed rows and \Phi_k with its bias columns written out (docs/contact_aided_ekf.md, Section 5.5), in
  float64; CAEKF's caekf/hartley.py has the same two forms, and tests/reference_caekf pins these to its bits;
- \Psi_1, \Psi_2 and B summed in extended precision (numpy longdouble), the reference of both twins of the \Psi series:

    \Psi_1 = \sum_{i,j} dt^{i+j+2} / ((i+j+2) i! (j+1)!) [W^i \hat a]_\times W^j
    \Psi_2 = \sum_{i,j} dt^{i+j+3} / ((i+j+2) (i+j+3) i! (j+1)!) [W^i \hat a]_\times W^j      W = [\hat\omega]_\times
    B = [[-\Gamma_0^\top \Gamma_1, 0], [\Gamma_0^\top \Psi_1, -\Gamma_0^\top \Gamma_1], [\Gamma_0^\top \Psi_2,
    -\Gamma_0^\top \Gamma_2]]
"""

from __future__ import annotations

import numpy as np

import lie_reference
from legged_estimation.lie import so3
from legged_estimation.models.hartley.process import phi_g, psi
from legged_estimation.models.hartley.state import BASE, P_, R_, V_, State, ba, bw, dim, foot

LD = lie_reference.LD


def bias_block_series(w_hat: np.ndarray, a_hat: np.ndarray, dt: float) -> np.ndarray:
    r"""
    Returns B from its closed rows, with \Gamma_n of lie/so3.py and \Psi of process.psi.
    Returns:
        - shape (9, 6)
    """
    G0T = so3.gamma(0, w_hat, dt).T
    G1, G2 = so3.gamma(1, w_hat, dt), so3.gamma(2, w_hat, dt)
    P1, P2 = psi(w_hat, a_hat, dt)
    B = np.zeros((9, 6))
    B[0:3, 0:3] = -G0T @ G1
    B[3:6, 0:3], B[3:6, 3:6] = G0T @ P1, -G0T @ G1
    B[6:9, 0:3], B[6:9, 3:6] = G0T @ P2, -G0T @ G2
    return B


def Phi_explicit(x_post: State, x_next: State, w_hat: np.ndarray, a_hat: np.ndarray, dt: float) -> np.ndarray:
    r"""
    Returns \Phi_k written out: the group block \Phi_g and the bias columns with R = R_k^+, the propagated v_{k+1}^-,
    p_{k+1}^- and \Psi_1, \Psi_2.
    Args:
        - x_post: posterior at t_k
        - x_next: prior at t_{k+1}, f_k(x_post)
        - w_hat, a_hat: bias-corrected readings, B, shape (3,) each
        - dt: interval length, s
    Returns:
        - shape (15 + 3m, 15 + 3m)
    """
    m = x_post.m
    Phi = np.eye(dim(m))
    Phi[: BASE + 3 * m, : BASE + 3 * m] = phi_g(dt, m)
    R = x_post.R_WB
    G1, G2 = so3.gamma(1, w_hat, dt), so3.gamma(2, w_hat, dt)
    P1, P2 = psi(w_hat, a_hat, dt)
    RG1 = R @ G1
    Phi[R_, bw(m)] = -RG1
    Phi[V_, bw(m)] = -so3.skew(x_next.v) @ RG1 + R @ P1
    Phi[V_, ba(m)] = -RG1
    Phi[P_, bw(m)] = -so3.skew(x_next.p) @ RG1 + R @ P2
    Phi[P_, ba(m)] = -R @ G2
    for j in range(m):
        Phi[foot(j), bw(m)] = -so3.skew(x_post.feet[j]) @ RG1
    return Phi


def _skew(v: np.ndarray) -> np.ndarray:
    a, b, c = v
    z = LD(0)
    return np.array([[z, -c, b], [c, z, -a], [-b, a, z]], dtype=LD)


def psi_reference(w_hat: np.ndarray, a_hat: np.ndarray, dt: float, terms: int = 40) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Returns \Psi_1 and \Psi_2 summed in longdouble to i + j <= terms, with W^i \hat a / i! and W^j / (j+1)! built by
    recursion (each step one product and one division by an integer).
    Returns:
        - \Psi_1, \Psi_2, longdouble, shape (3, 3) each
    """
    W = lie_reference.skew(w_hat)
    h = LD(dt)
    A = [np.asarray(a_hat, dtype=float).astype(LD)]
    C = [np.eye(3, dtype=LD)]
    for n in range(1, terms + 1):
        A.append(W @ A[-1] / LD(n))
        C.append(C[-1] @ W / LD(n + 1))
    P1, P2 = np.zeros((3, 3), dtype=LD), np.zeros((3, 3), dtype=LD)
    for i in range(terms + 1):
        S = _skew(A[i])
        for j in range(terms + 1 - i):
            n = i + j
            term = S @ C[j]
            P1 += h ** (n + 2) / LD(n + 2) * term
            P2 += h ** (n + 3) / LD((n + 2) * (n + 3)) * term
    return P1, P2


def bias_block_reference(w_hat: np.ndarray, a_hat: np.ndarray, dt: float) -> np.ndarray:
    r"""
    Returns B from its closed rows with \Gamma_n and \Psi summed in longdouble.
    Returns:
        - longdouble, shape (9, 6)
    """
    G0T = lie_reference.gamma(0, w_hat, dt).T
    G1, G2 = lie_reference.gamma(1, w_hat, dt), lie_reference.gamma(2, w_hat, dt)
    P1, P2 = psi_reference(w_hat, a_hat, dt)
    B = np.zeros((9, 6), dtype=LD)
    B[0:3, 0:3] = -G0T @ G1
    B[3:6, 0:3], B[3:6, 3:6] = G0T @ P1, -G0T @ G1
    B[6:9, 0:3], B[6:9, 3:6] = G0T @ P2, -G0T @ G2
    return B


def blockwise(A: np.ndarray, ref: np.ndarray) -> float:
    """
    Returns the largest error of any 3 x 3 block relative to that block's own size; a block that is zero in the
    reference must be exactly zero.
    """
    worst = 0.0
    for r in range(0, ref.shape[0], 3):
        for c in range(0, ref.shape[1], 3):
            blk, rb = np.asarray(A[r : r + 3, c : c + 3], dtype=float), ref[r : r + 3, c : c + 3]
            scale = float(np.max(np.abs(rb)))
            if scale > 0:
                worst = max(worst, float(np.max(np.abs(blk.astype(LD) - rb))) / scale)
            elif np.any(blk):
                return float("inf")
    return worst
