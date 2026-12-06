r"""
The training's optimizer, keeping its history: Levenberg-Marquardt on the residuals r(\phi) as a trust region
(More). The step minimizes the Gauss-Newton model |r + J \Delta|^2 within |\Delta| <= \rho,
(J^\top J + \lambda I) \Delta = -J^\top r with \lambda = 0 inside, J from forward-mode differentiation (as many
directions as coordinates) or central differences; the radius \rho follows the ratio of the loss's decrease to the
model's and never exceeds max_step, so that the filter only ever runs near noise it has run with. (scipy's L-BFGS-B,
whose quasi-Newton steps nothing bounds, left that region from the bad start trust_imu and stopped there:
docs/results_calibration.md.)

The coordinates are log-variances, or an orthonormal basis of them, all in one unit (a step of one multiplies a variance
by e), so the trust region is Euclidean in them. Marquardt's scaling D = diag(J^\top J) is not used: it damps least the
directions the loss hardly sees (a random walk of a bias the run cannot resolve), and their Gauss-Newton step, the
largest, would then set the length of every step. A trial whose loss is not finite or not lower is refused.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import NamedTuple

import numpy as np


class History(NamedTuple):
    """
    An optimizer's path: per accepted iterate, its coordinates, loss, wall-clock time and evaluations so far.
    """

    phi: list[np.ndarray]
    loss: list[float]
    seconds: list[float]
    evaluations: list[int]
    note: str


def trust_step(H: np.ndarray, g: np.ndarray, radius: float) -> tuple[np.ndarray, float]:
    r"""
    Returns the minimizer of the model g^\top s + 1/2 s^\top H s within |s| <= radius, and its damping: the
    Gauss-Newton step when it lies inside (\lambda = 0), else s(\lambda) = -(H + \lambda I)^{-1} g on the boundary,
    |s(\lambda)| decreasing in \lambda, found by bisection on log \lambda over the eigenvalues of H.
    Args:
        - H: the Gauss-Newton matrix, symmetric positive semi-definite, (q, q)
        - g: the gradient, (q,)
        - radius: the trust region's radius
    Returns:
        - the step, (q,)
        - \lambda
    """
    w, V = np.linalg.eigh(H)
    w = np.maximum(w, 0.0)
    b = V.T @ g
    floor = 1e-14 * max(float(w[-1]), 1e-300)

    def step(lam: float) -> np.ndarray:
        return -V @ (b / (w + lam))

    inside = step(floor)
    if np.linalg.norm(inside) <= radius:
        return inside, 0.0
    lo, hi = math.log(floor), math.log(max(float(np.linalg.norm(g)) / radius, 2 * floor))  # |s(e^hi)| <= radius
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.linalg.norm(step(math.exp(mid))) > radius:
            lo = mid
        else:
            hi = mid
    return step(math.exp(hi)), math.exp(hi)


def lm(residual_and_jacobian: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
       residual: Callable[[np.ndarray], np.ndarray], phi0: np.ndarray, basis: np.ndarray, max_iterations: int = 30,
       max_step: float = 2.0, radius: float = 1.0, tolerance: float = 1e-7,
       log: Callable[[str], None] | None = None, stall: tuple[int, float] | None = None,
       trial_jacobian: bool = False) -> History:
    """
    Runs Levenberg-Marquardt as a trust region in the log-variances.
    Args:
        - residual_and_jacobian: phi -> (r, J), shape (m,), (m, q)
        - residual: phi -> r (for a trial step)
        - phi0: the start, (q,)
        - basis: maps a step in phi to the log-variances trained, (p, q), its columns orthonormal (so that a step's
          length in phi is its length in the log-variances)
        - max_iterations: Jacobian evaluations at most, after the first
        - max_step: the largest radius
        - radius: the first radius
        - tolerance: stop when an accepted step lowers the loss by less than this, relative
        - log: where to report each iteration
        - stall: (window, drop): also stop once the loss is more than 1 - drop times the loss window accepted steps
          before (None: the tolerance alone)
        - trial_jacobian: evaluate each trial step with residual_and_jacobian, whose Jacobian an accepted step then
          keeps instead of evaluating it again: the same iterates, one evaluation fewer per step, for a Jacobian that
          costs little more than its residual (differentiable/parallel.py's pool)
    Returns:
        - the history
    """
    q = basis.shape[1]
    if not np.allclose(basis.T @ basis, np.eye(q), atol=1e-12):
        raise ValueError("the basis's columns must be orthonormal")
    t0 = time.perf_counter()
    phi = np.asarray(phi0, dtype=float)
    r, J = residual_and_jacobian(phi)
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(J))):
        raise ValueError("residual and Jacobian must be finite at phi0")
    m = len(r)
    loss = 0.5 * float(r @ r) / m
    hist = History([phi.copy()], [loss], [time.perf_counter() - t0], [1], "lm")
    evals = 1
    for _ in range(max_iterations):
        g, H = J.T @ r, J.T @ J
        while True:
            step, lam = trust_step(H, g, radius)
            length = float(np.linalg.norm(step))
            predicted = -(g @ step + 0.5 * step @ H @ step) / m
            if trial_jacobian:
                trial, trial_J = residual_and_jacobian(phi + step)
                finite = bool(np.all(np.isfinite(trial)) and np.all(np.isfinite(trial_J)))
            else:
                trial = residual(phi + step)
                finite = bool(np.all(np.isfinite(trial)))
            evals += 1
            trial_loss = 0.5 * float(trial @ trial) / m if finite else math.inf
            ratio = (loss - trial_loss) / max(predicted, 1e-300)
            if ratio < 0.25:
                radius = 0.25 * length
            elif ratio > 0.75 and length > 0.99 * radius:
                radius = min(2.0 * radius, max_step)
            if trial_loss < loss or radius < 1e-8:
                break
        if not trial_loss < loss:  # no lower loss within a radius of 1e-8: a minimum to the model's accuracy
            if log is not None:
                log(f"lm: no step lowers the loss (radius {radius:.1e}); stopped")
            break
        relative = (loss - trial_loss) / loss
        next_phi = phi + step
        if trial_jacobian:
            r_new, J_new = trial, trial_J
        else:
            r_new, J_new = residual_and_jacobian(next_phi)
            evals += 1
            if not (np.all(np.isfinite(r_new)) and np.all(np.isfinite(J_new))):
                if log is not None:
                    log("lm: non-finite residual or Jacobian at accepted step; stopped")
                break
        phi, r, J = next_phi, r_new, J_new
        loss = 0.5 * float(r @ r) / m
        hist.phi.append(phi.copy())
        hist.loss.append(loss)
        hist.seconds.append(time.perf_counter() - t0)
        hist.evaluations.append(evals)
        if log is not None:
            log(f"lm {len(hist.loss) - 1}: loss {loss:.6g} step {length:.3f} lambda {lam:.2e} radius {radius:.3f} "
                f"ratio {ratio:.2f} ({time.perf_counter() - t0:.0f} s)")
        if relative < tolerance:
            break
        if stall is not None and len(hist.loss) > stall[0] and loss > (1.0 - stall[1]) * hist.loss[-1 - stall[0]]:
            if log is not None:
                log(f"lm: the loss fell by less than {stall[1]:.0e} over the last {stall[0]} steps; stopped")
            break
    return hist
