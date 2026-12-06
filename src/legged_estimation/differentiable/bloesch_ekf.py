r"""
Bloesch's observability-constrained EKF in JAX, the twin of estimators/bloesch_ekf.py: a scan over a
run's steps (differentiable/steps.py) whose every step predicts over its interval and updates with the contacts its
sample uses, so that the whole run is one differentiable function of the log-variances.

    x_{k+1}^- = f(x_k^+)
    P_{k+1}^- = F_k P_k^+ F_k^\top + Q_k(x_k^+)
    K = P^- H^\top S^{-1}
    x^+ = x^- \boxplus K \nu
    P^+ = (I - K H) P^- (I - K H)^\top + K R_y K^\top

The contacts a sample does not use are masked (differentiable/kalman.py); a step that uses none keeps its prior, as the
numpy twin does. The filter keeps the prior of the step and each contact's linearization point, as the numpy twin does.
The run's prior covariance is P0 times s_0 = exp(log_s0): the scale enters the identity of the common scale only.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from legged_estimation.differentiable import bloesch_model as bm
from legged_estimation.differentiable import kalman
from legged_estimation.differentiable.params import Noise, noise
from legged_estimation.differentiable.steps import Steps, kinematic_covariance


class Carry(NamedTuple):
    """
    What a step hands to the next.
    """

    x: bm.State
    P: jnp.ndarray
    prior: bm.State  # the prior of the current step
    feet_star: jnp.ndarray  # each contact's linearization point, (m, 3)
    stance_prev: jnp.ndarray  # stance flags of the previous interval, (m,)


class Output(NamedTuple):
    """
    What a step reports.
    """

    x: bm.State
    P: jnp.ndarray
    ok: jnp.ndarray  # the innovation covariance was positive definite (or no contact was used)


def predict(c: Carry, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray, stance: jnp.ndarray, v: Noise,
            scale: jnp.ndarray) -> Carry:
    """
    Propagates the mean and the covariance over one interval.
    """
    Q = bm.Q_world(c.x, w, dt, v, stance, scale)
    x_next = bm.propagate(c.x, a, w, dt)
    touchdown = stance & ~c.stance_prev
    feet_star = jnp.where(touchdown[:, None], c.prior.feet, c.feet_star)
    F = bm.F_constrained(c.prior, x_next, dt)
    return Carry(x_next, kalman.predict_covariance(c.P, F, Q), x_next, feet_star, stance)


def update(c: Carry, y: jnp.ndarray, JJ: jnp.ndarray, use: jnp.ndarray, v: Noise) -> tuple[Carry, jnp.ndarray]:
    """
    Corrects with the kinematic measurements of the contacts the sample uses.
    Returns:
        - the carry
        - whether the innovation covariance was positive definite
    """
    any_used = jnp.any(use)
    feet_star = jnp.where((any_used & ~c.stance_prev)[:, None], c.prior.feet, c.feet_star)
    p = c.prior
    lin = bm.State(p.p, p.v, p.R, feet_star, p.b_a, p.b_w)
    rows = jnp.repeat(use, 3)
    H, nu, R = kalman.masked(bm.H_matrix(lin), (y - bm.h(c.x)).reshape(-1),
                             kinematic_covariance(JJ, v.sigma2_q, v.sigma2_kin), rows)
    K, _, ok = kalman.gain(c.P, H, R)
    x = bm.boxplus(c.x, K @ nu)
    P = kalman.joseph(c.P, K, H, R)
    x = jax.tree_util.tree_map(lambda new, old: jnp.where(any_used, new, old), x, c.x)
    P = jnp.where(any_used, P, c.P)
    return Carry(x, P, c.prior, feet_star, c.stance_prev), ok | ~any_used


def run(theta: jnp.ndarray, steps: Steps, x0: bm.State, P0: jnp.ndarray, log_s0: jnp.ndarray | float = 0.0) -> Output:
    """
    Runs the filter over a run's steps.
    Args:
        - theta: Bloesch's log-variances, shape (16,)
        - steps: the run's arrays; step 0 has no interval
        - x0: the prior mean at the first step
        - P0: its covariance, shape (15 + 3m, 15 + 3m)
        - log_s0: the log of the prior covariance's scale
    Returns:
        - every step's posterior, its covariance and the definiteness flag, stacked on a leading axis of length n
    """
    v = noise("bloesch", theta)
    m = x0.feet.shape[0]
    c = Carry(x0, jnp.exp(log_s0) * P0, x0, x0.feet, jnp.zeros(m, dtype=bool))
    c, ok0 = update(c, steps.y[0], steps.JJ[0], steps.kin_use[0], v)

    def step(carry: Carry, s: tuple) -> tuple[Carry, Output]:
        a, w, dt, stance, y, JJ, use, scale = s
        moved = dt > 0.0  # an interval of zero length (a pool's padding, differentiable/takes.py) moves nothing
        carry = jax.tree_util.tree_map(lambda new, old: jnp.where(moved, new, old),
                                       predict(carry, a, w, jnp.where(moved, dt, 1e-3), stance, v, scale), carry)
        carry, ok = update(carry, y, JJ, use, v)
        return carry, Output(carry.x, carry.P, ok)

    rest = (steps.a[1:], steps.w[1:], steps.dt[1:], steps.stance[1:], steps.y[1:], steps.JJ[1:], steps.kin_use[1:],
            steps.slip_scale[1:])
    _, out = jax.lax.scan(step, c, rest)
    first = Output(c.x, c.P, ok0)
    return jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a[None], b]), first, out)
