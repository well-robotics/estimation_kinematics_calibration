r"""
Several runs as one, for a training over many logs (the G1's mocap takes): each run's steps padded at its end to the
longest with steps that change nothing, the model's twin mapped over the runs (jax.vmap), and each run's residuals on
its own rows, so that one compiled function runs the pool.

    a padded step:  no interval (dt = 0), no stance, no measurement, no contact event, the feet in the state held,
                    the run's last kinematics (whose covariance no update reads)

Over a step of zero length the mean and the covariance do not move: the transition is the identity and the process
noise zero, in each model (tests/differentiable/test_takes.py: a padded run's steps equal the run's to the bit, and its
padded steps its last).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp

from legged_estimation.differentiable import bloesch_ekf as jbekf
from legged_estimation.differentiable import hartley_inekf as jinekf
from legged_estimation.differentiable import loss as jl
from legged_estimation.differentiable.steps import Steps


def pad(steps: Steps, n: int) -> Steps:
    """
    Returns a run's steps padded to n steps with steps that change nothing (the module's docstring).
    Args:
        - steps: the run's, k of them
        - n: at least k
    """
    k = steps.dt.shape[0]
    if n < k:
        raise ValueError(f"a run of {k} steps cannot be padded to {n}")

    def tail(x: jnp.ndarray, value: jnp.ndarray) -> jnp.ndarray:
        return jnp.concatenate([x, jnp.broadcast_to(value, (n - k, *x.shape[1:])).astype(x.dtype)])

    none = jnp.zeros(steps.stance.shape[1], dtype=bool)
    return Steps(a=tail(steps.a, 0.0), w=tail(steps.w, 0.0), dt=tail(steps.dt, 0.0), stance=tail(steps.stance, none),
                 y=tail(steps.y, steps.y[-1]), JJ=tail(steps.JJ, steps.JJ[-1]), kin_use=tail(steps.kin_use, none),
                 correct=tail(steps.correct, none), remove=tail(steps.remove, none), add=tail(steps.add, none),
                 in_state=tail(steps.in_state, steps.in_state[-1]), slip_scale=tail(steps.slip_scale, 1.0))


class Pool(NamedTuple):
    """
    Runs padded to one length and stacked on a leading axis, with their priors.
    """

    steps: Steps  # every field (T, n, ...)
    x0: object  # the priors' states, every field (T, ...)
    P0: jnp.ndarray  # their covariances, (T, d, d)
    lengths: tuple[int, ...]  # each run's own steps


def stack(runs: Sequence[tuple[Steps, object, jnp.ndarray]]) -> Pool:
    """
    Pads runs, each (its steps, its prior's state, its covariance), to the longest and stacks them.
    """
    lengths = tuple(int(s.dt.shape[0]) for s, _, _ in runs)
    n = max(lengths)
    padded = [pad(s, n) for s, _, _ in runs]
    steps = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *padded)
    x0 = jax.tree_util.tree_map(lambda *x: jnp.stack([jnp.asarray(v) for v in x]), *[x for _, x, _ in runs])
    return Pool(steps, x0, jnp.stack([jnp.asarray(P) for _, _, P in runs]), lengths)


def run(family: str, theta: jnp.ndarray, pool: Pool, radius: float | None = None,
        log_s0: jnp.ndarray | float = 0.0) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Runs the model's filter over every run of a pool.
    Args:
        - family: hartley or bloesch
        - theta: the model's log-variances
        - pool: the runs
        - radius: Hartley's recentring radius, m
        - log_s0: the log of the prior covariances' common scale
    Returns:
        - the velocities, (T, n, 3), and the attitudes, (T, n, 3, 3), every run's padded steps included
    """
    if family not in ("hartley", "bloesch"):
        raise ValueError(f"unknown family {family!r}")
    if family == "hartley" and radius is None:
        raise ValueError("hartley requires a recentring radius")

    def one(steps: Steps, x0: object, P0: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        out = jinekf.run(theta, steps, x0, P0, radius, log_s0, True) if family == "hartley" else \
            jbekf.run(theta, steps, x0, P0, log_s0)
        return out.x.v, out.x.R

    return jax.vmap(one)(pool.steps, pool.x0, pool.P0)


def residuals(v: jnp.ndarray, R: jnp.ndarray, truths: Sequence[jl.Truth], rows: Sequence[jl.Rows],
              lengths: Sequence[int], dt: float, sigma_v: float, sigma_t: float,
              weights: Sequence[float] | None = None) -> jnp.ndarray:
    """
    Returns every run's residuals (loss.residuals) on its own steps and rows, one after the other, each run's times its
    weight where they are given.
    """
    weights = [1.0] * len(lengths) if weights is None else weights
    return jnp.concatenate([w * jl.residuals(v[i, :n], R[i, :n], truth, r, dt, sigma_v, sigma_t)
                            for i, (truth, r, n, w) in enumerate(zip(truths, rows, lengths, weights, strict=True))])

