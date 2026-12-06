r"""
Hartley's invariant EKF in JAX, the twin of estimators/hartley_inekf.py with the exact process noise, on slotted states
(differentiable/hartley_model.py): a scan over a run's steps whose every step predicts, corrects the feet the contact
rule corrects, removes the feet that lifted off and adds those that touched down, symmetrizes and recentres.

    P_{k+1}^- = \Phi^r P_k^+ \Phi^{r\top} + D Q_k D^\top          relative coordinates, D the change to them
    z_i = R y_i - (p_{c_i} - p)        H = I on \zeta_{c_i}        \bar N = (I \otimes R) R_y (I \otimes R)^\top
    \hat X^+ = Exp(\delta) \hat X^-       \delta = K z with \delta_{c_i} += \delta_p on every contact in the state
    remove: the slot decoupled          add: slot block R^+ R_i R^{+\top}, no other, at p^+ + R^+ y_i

The contact events are the data's (models/sensors.py contact_events, in differentiable/steps.py); which contacts are
in the state over an interval is the previous step's in_state. The covariance is held in the working frame, whose
origin moves to the base beyond the recentring radius; the recentring is exact by invariance, a jnp.where on the
estimate. The correlated addition the numpy twin refuses is not checked here.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from legged_estimation.differentiable import hartley_model as hm
from legged_estimation.differentiable import kalman, lie
from legged_estimation.differentiable.params import Noise, noise
from legged_estimation.differentiable.steps import Steps, kinematic_covariance


class Carry(NamedTuple):
    """
    What a step hands to the next.
    """

    x: hm.State
    Pr: jnp.ndarray  # covariance in the relative coordinates, working frame, (15 + 3M, 15 + 3M)
    origin: jnp.ndarray  # the working frame's world origin, (3,)


class Output(NamedTuple):
    """
    What a step reports, in the working frame.
    """

    x: hm.State
    Pr: jnp.ndarray
    origin: jnp.ndarray
    ok: jnp.ndarray  # the innovation covariance was positive definite (or nothing was corrected)


def recentre(c: Carry, radius: float) -> Carry:
    """
    Moves the working frame to the base if the base is farther than the radius.
    """
    far = c.x.p @ c.x.p > radius**2
    t = -c.x.p
    T = jnp.eye(c.Pr.shape[0]).at[hm.P_, hm.R_].set(lie.skew(t))
    Pr = T @ c.Pr @ T.T
    Pr = 0.5 * (Pr + Pr.T)
    moved = Carry(hm.translate(c.x, t), Pr, c.origin - t)
    return jax.tree_util.tree_map(lambda a, b: jnp.where(far, a, b), moved, c)


def predict(c: Carry, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray, v: Noise, active: jnp.ndarray,
            scale: jnp.ndarray) -> Carry:
    """
    Propagates the mean and the covariance over one interval with the contacts in the state, each with its scale of
    the stance density.
    """
    x_next = hm.propagate(c.x, a, w, dt)
    Phi, Q = hm.world_transition(c.x, x_next, a, w, dt, v, active, scale)
    Phi = hm.relative_transition(Phi, active)
    return Carry(x_next, kalman.predict_covariance(c.Pr, Phi, hm.to_relative(Q, active)), c.origin)


def correct(c: Carry, y: jnp.ndarray, JJ: jnp.ndarray, legs: jnp.ndarray, active: jnp.ndarray,
            v: Noise) -> tuple[Carry, jnp.ndarray]:
    """
    Corrects with the kinematic measurements of the given contacts, which are in the state.
    """
    x = c.x
    M = x.feet.shape[0]
    any_used = jnp.any(legs)
    R = x.R
    z = (y @ R.T - (x.feet - x.p)).reshape(-1)
    H = jnp.zeros((3 * M, hm.dim(M)))
    for j in range(M):
        H = H.at[3 * j:3 * j + 3, hm.foot(j)].set(jnp.eye(3))
    RR = jnp.kron(jnp.eye(M), R)
    N = RR @ kinematic_covariance(JJ, v.sigma2_q, v.sigma2_kin) @ RR.T
    H, z, N = kalman.masked(H, z, N, jnp.repeat(legs, 3))
    K, _, ok = kalman.gain(c.Pr, H, N)
    dz = K @ z
    dx = dz
    for j in range(M):
        dx = dx.at[hm.foot(j)].add(jnp.where(active[j], dz[hm.P_], 0.0))
    x_new = hm.boxplus(x, dx)
    Pr = kalman.joseph(c.Pr, K, H, N)
    x_new = jax.tree_util.tree_map(lambda a, b: jnp.where(any_used, a, b), x_new, x)
    Pr = jnp.where(any_used, Pr, c.Pr)
    return Carry(x_new, Pr, c.origin), ok | ~any_used


def remove_and_add(c: Carry, y: jnp.ndarray, JJ: jnp.ndarray, remove: jnp.ndarray, add: jnp.ndarray,
                   in_state: jnp.ndarray, v: Noise) -> Carry:
    """
    Removes the feet that lifted off (their slots decoupled) and adds those that touched down at the posterior.
    """
    x = c.x
    M = x.feet.shape[0]
    R_y = kinematic_covariance(JJ, v.sigma2_q, v.sigma2_kin)
    Pr = c.Pr
    feet = x.feet
    for i in range(M):
        block = x.R @ R_y[3 * i:3 * i + 3, 3 * i:3 * i + 3] @ x.R.T
        rows = hm.foot(i)
        added = Pr.at[rows, :].set(0.0).at[:, rows].set(0.0).at[rows, rows].set(block)
        Pr = jnp.where(add[i], added, Pr)
        feet = feet.at[i].set(jnp.where(add[i], x.p + x.R @ y[i], feet[i]))
    gone = remove | ~in_state
    Pr = jnp.where(jnp.any(gone), hm.decouple(Pr, ~gone), Pr)
    feet = jnp.where(in_state[:, None], feet, x.p)
    return Carry(hm.State(x.R, x.v, x.p, feet, x.b_w, x.b_a), Pr, c.origin)


def start(x0: hm.State, P0: jnp.ndarray, slots: int, radius: float, log_s0: jnp.ndarray | float = 0.0) -> Carry:
    """
    Sets the prior at the first sample: the base and the biases, no contact.
    Args:
        - x0: the prior mean with every slot outside the state
        - P0: its covariance on (R, v, p, b_w, b_a), shape (15, 15)
        - slots: the robot's number of contacts M
        - radius: the recentring radius, m
        - log_s0: the log of the prior covariance's scale
    Returns:
        - the first carry
    """
    idx = hm.base_index(slots)
    Pr = jnp.eye(hm.dim(slots)).at[jnp.ix_(idx, idx)].set(jnp.exp(log_s0) * P0)
    return recentre(Carry(x0, Pr, jnp.zeros(3)), radius)


def run(theta: jnp.ndarray, steps: Steps, x0: hm.State, P0: jnp.ndarray, radius: float,
        log_s0: jnp.ndarray | float = 0.0, checkpoint: bool = False) -> Output:
    """
    Runs the filter over a run's steps.
    Args:
        - theta: Hartley's log-variances, shape (11,)
        - steps: the run's arrays; step 0 has no interval
        - x0: the prior mean with M slots, none in the state
        - P0: its covariance on (R, v, p, b_w, b_a), shape (15, 15)
        - radius: the recentring radius, m
        - log_s0: the log of the prior covariance's scale
        - checkpoint: whether a reverse-mode derivative recomputes each step from its carry (jax.checkpoint) rather
          than storing its intermediates: the same values, its memory then the carry per step
    Returns:
        - every step's posterior in the working frame, its relative covariance, the frame's origin and the flag
    """
    v = noise("hartley", theta)
    M = steps.y.shape[1]
    prev = jnp.concatenate([jnp.zeros((1, M), dtype=bool), steps.in_state[:-1]])

    def body(c: Carry, s: tuple, interval: bool) -> tuple[Carry, Output]:
        a, w, dt, y, JJ, correct_k, remove_k, add_k, in_state_k, prev_k, scale = s
        if interval:  # one of zero length (a pool's padding, differentiable/takes.py) moves nothing
            moved = dt > 0.0
            c = jax.tree_util.tree_map(lambda new, old: jnp.where(moved, new, old),
                                       predict(c, a, w, jnp.where(moved, dt, 1e-3), v, prev_k, scale), c)
        c, ok = correct(c, y, JJ, correct_k, prev_k, v)
        c = remove_and_add(c, y, JJ, remove_k, add_k, in_state_k, v)
        c = Carry(c.x, 0.5 * (c.Pr + c.Pr.T), c.origin)
        c = recentre(c, radius)
        return c, Output(c.x, c.Pr, c.origin, ok)

    seq = (steps.a, steps.w, steps.dt, steps.y, steps.JJ, steps.correct, steps.remove, steps.add, steps.in_state,
           prev, steps.slip_scale)
    c = start(x0, P0, M, radius, log_s0)
    c, first = body(c, jax.tree_util.tree_map(lambda s: s[0], seq), False)
    def interval(cc: Carry, s: tuple) -> tuple[Carry, Output]:
        return body(cc, s, True)

    _, out = jax.lax.scan(jax.checkpoint(interval) if checkpoint else interval, c,
                          jax.tree_util.tree_map(lambda s: s[1:], seq))
    return jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a[None], b]), first, out)
