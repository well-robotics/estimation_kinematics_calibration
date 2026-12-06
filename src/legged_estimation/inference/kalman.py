r"""
The Kalman filter's covariance operations, shared by both filters (docs/contact_aided_ekf.md, Sections 4.5 and 4.7;
Sections 5.7 and 5.9 for the InEKF, which applies them to its relative coordinates):

    P^- = F P F^\top + Q                                prediction, not symmetrized
    S = H P H^\top + R                                  checked by a Cholesky factorization
    K = P H^\top S^{-1}
    P^+ = (I - K H) P (I - K H)^\top + K R K^\top          the Joseph form
    P^+ <- 1/2 (P^+ + P^{+\top})

S is factored before it is used: a covariance that lost definiteness, or a NaN, stops at the update where it happens.
The gain is solved, never formed with an inverse; P and S are symmetric, so K = solve(S, H P)^\top.
"""

from __future__ import annotations

import numpy as np


def predict_covariance(P: np.ndarray, F: np.ndarray, Q: np.ndarray) -> np.ndarray:
    r"""
    Returns F P F^\top + Q.
    Args:
        - P: covariance at the start of the interval, shape (n, n)
        - F: error transition, shape (n, n)
        - Q: process noise of the interval, shape (n, n)
    Returns:
        - the prior covariance, shape (n, n)
    """
    return F @ P @ F.T + Q


def gain(P: np.ndarray, H: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Returns the gain K = P H^\top S^{-1} and the innovation covariance S = H P H^\top + R.
    Note: raises ValueError if S holds a NaN or an infinity, or is not positive definite.
    Args:
        - P: prior covariance, shape (n, n)
        - H: measurement Jacobian, shape (r, n)
        - R: measurement noise, shape (r, r)
    Returns:
        - K, shape (n, r)
        - S, shape (r, r)
    """
    S = H @ P @ H.T + R
    if not np.all(np.isfinite(S)):
        raise ValueError("the innovation covariance holds a NaN or an infinity")
    try:
        np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        raise ValueError("the innovation covariance is not positive definite") from None
    return np.linalg.solve(S, H @ P).T, S


def joseph(P: np.ndarray, K: np.ndarray, H: np.ndarray, R: np.ndarray) -> np.ndarray:
    r"""
    Returns the posterior covariance in the Joseph form, symmetrized.
    Args:
        - P: prior covariance, shape (n, n)
        - K: gain, shape (n, r)
        - H: measurement Jacobian, shape (r, n)
        - R: measurement noise, shape (r, r)
    Returns:
        - (I - K H) P (I - K H)^\top + K R K^\top, symmetrized, shape (n, n)
    """
    I_KH = np.eye(P.shape[0]) - K @ H
    out = I_KH @ P @ I_KH.T + K @ R @ K.T
    return 0.5 * (out + out.T)
