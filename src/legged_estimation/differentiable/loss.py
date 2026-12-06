r"""
The training loss: the errors an estimate is scored by (evaluation/metrics.py), written in JAX so that they can be
differentiated, and the parameterization of the noise that the training moves.

    \hat v^{band} = \kappa \star \int \hat v dt        the truth's derivative kernel on the trapezoid integral
    e_v = \hat R^\top \hat v^{band} - v_b                                       body velocity in the truth's band
    \phi_W = \hat R Log(\hat R^\top R)        e_t = \phi_{xy} - mean of \phi_{xy} over the run's first tilt_offset rows
    r = (e_v / \sigma_v, e_t / \sigma_t)          L = 1/2 mean |r|^2 over the rows of the training segment

\sigma_v and \sigma_t are the truth's own noise (the dataset's truth_velocity_std_mps and truth_attitude_std_deg), so
that both errors count in the units of what the truth can resolve. The yaw and the position are not in the loss: they
are unobservable, their error a random walk the noise cannot remove, and a loss on them would chase the drift.

The noise is moved in the log-variances. Every mean is unchanged when every covariance is multiplied by one number, so
a loss on the means is flat along the common scale: the training then moves theta = theta_0 + B phi with B an
orthonormal basis of the directions orthogonal to it, and the scale is set afterwards from the covariance, which does
scale (scale_by_nees). Where some log-variances are held, the scale is pinned by them and no basis is needed.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legged_estimation.differentiable import lie


class Truth(NamedTuple):
    """
    The truth of a run's rows (row j is the run's sample k0 + j) and what the loss reads of it.
    """

    R: jnp.ndarray  # attitude, (n, 3, 3)
    v_b: jnp.ndarray  # body velocity, m/s, (n, 3)
    kernel: jnp.ndarray  # the truth's derivative kernel, (K,)


class Rows(NamedTuple):
    """
    The rows a loss reads (static index arrays).
    """

    velocity: np.ndarray  # rows whose band-limited velocity is scored
    tilt: np.ndarray  # rows whose tilt is scored
    offset: np.ndarray  # the run's first tilt_offset rows, whose mean tilt is removed


def trapezoid_integral(v: jnp.ndarray, dt: float) -> jnp.ndarray:
    """
    Returns the trapezoid integral of a sampled rate from 0, shape (n, d) (metrics.trapezoid_integral).
    """
    steps = jnp.cumsum(0.5 * dt * (v[1:] + v[:-1]), axis=0)
    return jnp.concatenate([jnp.zeros((1, v.shape[1])), steps])


def body_velocity(v: jnp.ndarray, R: jnp.ndarray, kernel: jnp.ndarray, dt: float) -> jnp.ndarray:
    r"""
    Returns \hat R^\top (\kappa \star \int \hat v) on the rows half a kernel from either end (metrics.body_velocity
    without its NaN rows), shape (n - K + 1, 3).
    """
    x = trapezoid_integral(v, dt)
    K = kernel.shape[0]
    half = K // 2
    n = x.shape[0]
    windows = jnp.stack([x[i:n - K + 1 + i] for i in range(K)], axis=0)  # (K, n - K + 1, 3)
    band = jnp.einsum("k,kjd->jd", kernel, windows)
    return jnp.einsum("kji,kj->ki", R[half:n - half], band)


def attitude_error_world(R_hat: jnp.ndarray, R_true: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns \phi_W = \hat R Log(\hat R^\top R) per row, rad, shape (n, 3) (metrics.attitude_error_world).
    """
    return jax.vmap(lambda Rh, Rt: Rh @ lie.log(Rh.T @ Rt))(R_hat, R_true)


def errors(v: jnp.ndarray, R: jnp.ndarray, truth: Truth, rows: Rows, dt: float) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Returns the scored errors of a run: body velocity on rows.velocity, m/s, and tilt on rows.tilt, rad.
    Args:
        - v: the estimate's world velocity, (n, 3)
        - R: its attitude, (n, 3, 3)
        - truth: the run's truth
        - rows: the rows scored
        - dt: the sample interval, s
    Returns:
        - e_v, (len(rows.velocity), 3)
        - e_t, (len(rows.tilt), 2)
    """
    half = truth.kernel.shape[0] // 2
    vb = body_velocity(v, R, truth.kernel, dt)
    e_v = vb[rows.velocity - half] - truth.v_b[rows.velocity]
    phi = attitude_error_world(R, truth.R)
    offset = jnp.mean(phi[rows.offset, :2], axis=0)
    return e_v, phi[rows.tilt, :2] - offset


def residuals(v: jnp.ndarray, R: jnp.ndarray, truth: Truth, rows: Rows, dt: float, sigma_v: float,
              sigma_t: float) -> jnp.ndarray:
    """
    Returns the normalized residual vector (e_v / sigma_v, e_t / sigma_t), stacked.
    """
    e_v, e_t = errors(v, R, truth, rows, dt)
    return jnp.concatenate([(e_v / sigma_v).reshape(-1), (e_t / sigma_t).reshape(-1)])


def gauge_basis(p: int) -> np.ndarray:
    """
    Returns an orthonormal basis of the directions orthogonal to the common scale (1, ..., 1), shape (p, p - 1).
    """
    Q, _ = np.linalg.qr(np.concatenate([np.ones((p, 1)), np.eye(p)[:, : p - 1]], axis=1))
    return Q[:, 1:]


class Parameterization(NamedTuple):
    """
    theta = theta_0 + E (B phi): the trained log-variances, E selecting them, B the gauge basis (or the identity).
    """

    theta0: np.ndarray  # every log-variance at the start, (P,)
    trained: np.ndarray  # the indices trained, (p,)
    basis: np.ndarray  # (p, q): the gauge basis, or the identity when the scale is pinned by a held one

    def theta(self, phi: jnp.ndarray) -> jnp.ndarray:
        """
        Returns the log-variances of the coordinates phi.
        """
        return jnp.asarray(self.theta0).at[self.trained].add(jnp.asarray(self.basis) @ phi)

    def directions(self) -> np.ndarray:
        """
        Returns each coordinate's direction in every log-variance, the held ones zero: the rows of E B, (q, P).
        """
        out = np.zeros((self.basis.shape[1], len(self.theta0)))
        out[:, self.trained] = np.asarray(self.basis).T
        return out


def parameterization(theta0: np.ndarray, trained: list[int] | None = None,
                     gauge: bool | None = None) -> Parameterization:
    """
    Returns the training's coordinates: the given log-variances (default: every one), in the directions orthogonal to
    their common scale when gauge, else in every direction. gauge defaults to whether every one is trained: a held one
    that the means see pins the scale; one they hardly see (a bias's random walk) does not, and is held with gauge.
    """
    theta0 = np.asarray(theta0, dtype=float)
    idx = np.arange(len(theta0)) if trained is None else np.asarray(trained, dtype=int)
    if gauge is None:
        gauge = trained is None
    if len(idx) == 0:
        raise ValueError("at least one log-variance must be trained")
    if gauge and len(idx) < 2:
        raise ValueError("gauge projection requires at least two trained log-variances")
    return Parameterization(theta0, idx, gauge_basis(len(idx)) if gauge else np.eye(len(idx)))


def scale_by_nees(e: np.ndarray, S: np.ndarray, truth_cov: np.ndarray, dof: int) -> float:
    r"""
    Returns the scale s of every covariance that makes the mean NEES of a run's errors equal to their dimension: the
    means do not depend on s and the estimate's covariance is s S, so mean_k e_k^\top (s S_k + \Sigma_t)^{-1} e_k is
    decreasing in s and a bisection on log s finds it.
    Args:
        - e: the errors, (n, d)
        - S: the estimate's covariance of each, at s = 1, (n, d, d)
        - truth_cov: the truth's own covariance of them, (d, d)
        - dof: their dimension d
    Returns:
        - s
    """
    def mean_nees(log_s: float) -> float:
        C = np.exp(log_s) * S + truth_cov
        return float(np.mean(np.einsum("ki,ki->k", e, np.linalg.solve(C, e[..., None])[..., 0])))

    lo, hi = -30.0, 30.0
    n_lo, n_hi = mean_nees(lo), mean_nees(hi)
    if not (n_hi <= dof <= n_lo):
        raise ValueError(f"target NEES {dof} lies outside [{n_hi:.3g}, {n_lo:.3g}] for log scale in [{lo}, {hi}]")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mean_nees(mid) > dof:
            lo = mid
        else:
            hi = mid
    return float(np.exp(0.5 * (lo + hi)))
