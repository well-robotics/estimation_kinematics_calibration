r"""
The Kalman covariance operations in JAX, the twins of inference/kalman.py, with the contacts a step does not use
masked out instead of removed, so that every step has the same shapes:

    H_r = 0, \nu_r = 0, R_rr = I, R_ru = 0          for every row r of an unused contact, u of a used one

S = H P H^\top + R is then block diagonal over (used, unused), the gain's unused columns are zero, and the mean and the
Joseph form are those of the used rows alone. S is not checked by a Cholesky factorization inside the trace: gain
returns whether it is positive definite, for the caller to report.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def predict_covariance(P: jnp.ndarray, F: jnp.ndarray, Q: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns F P F^\top + Q, not symmetrized.
    """
    return F @ P @ F.T + Q


def masked(H: jnp.ndarray, nu: jnp.ndarray, R: jnp.ndarray, rows: jnp.ndarray) -> tuple[jnp.ndarray, ...]:
    """
    Masks the rows of the contacts a step does not use.
    Args:
        - H: Jacobian of every row, shape (r, n)
        - nu: innovation of every row, shape (r,)
        - R: noise of every row, shape (r, r)
        - rows: the rows used, bool, shape (r,)
    Returns:
        - H, nu and R with the unused rows masked
    """
    both = rows[:, None] & rows[None, :]
    return (jnp.where(rows[:, None], H, 0.0), jnp.where(rows, nu, 0.0),
            jnp.where(both, R, 0.0) + jnp.diag(jnp.where(rows, 0.0, 1.0)))


def gain(P: jnp.ndarray, H: jnp.ndarray, R: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    r"""
    Returns the gain K = P H^\top S^{-1}, S = H P H^\top + R, and whether S is positive definite.
    """
    S = H @ P @ H.T + R
    ok = jnp.all(jnp.isfinite(jnp.linalg.cholesky(jax.lax.stop_gradient(S))))
    return jnp.linalg.solve(S, H @ P).T, S, ok


def joseph(P: jnp.ndarray, K: jnp.ndarray, H: jnp.ndarray, R: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns (I - K H) P (I - K H)^\top + K R K^\top, symmetrized.
    """
    I_KH = jnp.eye(P.shape[0]) - K @ H
    out = I_KH @ P @ I_KH.T + K @ R @ K.T
    return 0.5 * (out + out.T)
