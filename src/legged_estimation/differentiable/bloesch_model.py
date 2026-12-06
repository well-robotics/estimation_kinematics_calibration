r"""
Bloesch's model in JAX, the twin of models/bloesch/{state,process,measurement}.py: the state and its retraction, the
propagation, its observability-constrained error transition, the process noise in the body and the world frame, and
the kinematic measurement with its Jacobian.

    x = (p, v, R_WB, p_{c_0..m-1}, b_a, b_\omega)
    \delta = (\delta p, \delta v, \delta\theta, \delta p_{c_i}, \delta b_a, \delta b_\omega)      dim 15 + 3m
    x \boxplus \delta = (p + \delta p, v + \delta v, R_WB Exp(\delta\theta), ...)       the attitude on the right

The formulas are those of the numpy twin, line for line; only the selection of each foot's slip density, a flag of
the data, is a jnp.where.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from legged_estimation.differentiable import lie
from legged_estimation.differentiable.params import Noise
from legged_estimation.models.sensors import GRAVITY_W

G = jnp.asarray(GRAVITY_W)
P_, V_, TH_ = slice(0, 3), slice(3, 6), slice(6, 9)
BASE = 9


def dim(m: int) -> int:
    """
    Returns 15 + 3m.
    """
    return 15 + 3 * m


def foot(i: int) -> slice:
    """
    Returns the slice of contact i in the error.
    """
    return slice(BASE + 3 * i, BASE + 3 + 3 * i)


def ba(m: int) -> slice:
    """
    Returns the slice of the accelerometer bias.
    """
    return slice(BASE + 3 * m, BASE + 3 + 3 * m)


def bw(m: int) -> slice:
    """
    Returns the slice of the gyroscope bias.
    """
    return slice(BASE + 3 + 3 * m, BASE + 6 + 3 * m)


class State(NamedTuple):
    """
    One estimate of Bloesch's model (a pytree).
    """

    p: jnp.ndarray  # base position, W, (3,)
    v: jnp.ndarray  # base velocity, W, (3,)
    R: jnp.ndarray  # attitude R_WB, (3, 3)
    feet: jnp.ndarray  # contact points, W, (m, 3)
    b_a: jnp.ndarray  # accelerometer bias, B, (3,)
    b_w: jnp.ndarray  # gyroscope bias, B, (3,)


def from_numpy(x: object) -> State:
    """
    Returns the JAX state of a numpy models.bloesch.state.State.
    """
    return State(jnp.asarray(x.p), jnp.asarray(x.v), jnp.asarray(x.R_WB), jnp.asarray(x.feet), jnp.asarray(x.b_a),
                 jnp.asarray(x.b_w))


def boxplus(x: State, d: jnp.ndarray) -> State:
    r"""
    Returns x \boxplus \delta.
    Args:
        - x: a state with m contacts
        - d: an error, shape (15 + 3m,)
    Returns:
        - the new state
    """
    m = x.feet.shape[0]
    return State(x.p + d[P_], x.v + d[V_], x.R @ lie.exp(d[TH_]), x.feet + d[BASE:BASE + 3 * m].reshape(m, 3),
                 x.b_a + d[ba(m)], x.b_w + d[bw(m)])


def boxminus(x: State, y: State) -> jnp.ndarray:
    r"""
    Returns x \boxminus y, so that boxplus(y, boxminus(x, y)) == x.
    """
    return jnp.concatenate([x.p - y.p, x.v - y.v, lie.log(y.R.T @ x.R), (x.feet - y.feet).reshape(-1),
                            x.b_a - y.b_a, x.b_w - y.b_w])


def propagate(x: State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray) -> State:
    r"""
    Moves the state over one interval with the reading held: p' = p + dt v + 1/2 dt^2 (R \hat a + g),
    v' = v + dt (R \hat a + g), R' = R Exp(\hat\omega dt).
    """
    acc_w = x.R @ (a - x.b_a) + G
    return State(x.p + dt * x.v + 0.5 * dt * dt * acc_w, x.v + dt * acc_w, x.R @ lie.exp((w - x.b_w) * dt), x.feet,
                 x.b_a, x.b_w)


def F_from_inputs(R: jnp.ndarray, a_pos: jnp.ndarray, a_vel: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray,
                  m: int) -> jnp.ndarray:
    r"""
    Returns the error transition of propagate (the paper's Eq. 44) with explicit bias-corrected inputs.
    """
    F = jnp.eye(dim(m))
    F = F.at[P_, V_].set(dt * jnp.eye(3))
    F = F.at[P_, TH_].set(-0.5 * dt * dt * R @ lie.skew(a_pos))
    F = F.at[P_, ba(m)].set(-0.5 * dt * dt * R)
    F = F.at[V_, TH_].set(-dt * R @ lie.skew(a_vel))
    F = F.at[V_, ba(m)].set(-dt * R)
    F = F.at[TH_, TH_].set(lie.gamma(0, w, dt).T)
    F = F.at[TH_, bw(m)].set(-lie.gamma(1, w, dt).T)
    return F


def F_constrained(x_k: State, x_next: State, dt: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns F_k^* of the constrained EKF: F at x_k^* with the virtual inputs that carry it to x_{k+1}^*.
    """
    R = x_k.R
    a_pos = R.T @ ((x_next.p - x_k.p - dt * x_k.v) / (0.5 * dt * dt) - G)
    a_vel = R.T @ ((x_next.v - x_k.v) / dt - G)
    w = lie.log(R.T @ x_next.R) / dt
    return F_from_inputs(R, a_pos, a_vel, w, dt, x_k.feet.shape[0])


def Q_body(x: State, w: jnp.ndarray, dt: jnp.ndarray, noise: Noise, stance: jnp.ndarray,
           scale: jnp.ndarray | None = None) -> jnp.ndarray:
    r"""
    Returns the covariance of one step in the body frame of x (models/bloesch/process.py Q_body), each foot with its
    stance density times its scale, or its swing density.
    Args:
        - x: state at the start of the interval
        - w: angular rate reading, B, (3,)
        - dt: interval length, s
        - noise: the variances
        - stance: stance flags of the interval, (m,)
        - scale: each foot's scale of the stance density, (m,), or None for 1
    Returns:
        - Q_B, shape (15 + 3m, 15 + 3m)
    """
    m = x.feet.shape[0]
    w_hat = w - x.b_w
    S_a = jnp.diag(noise.sigma2_a)
    s_ba, s_bw = noise.sigma2_ba, noise.sigma2_bw
    I3 = jnp.eye(3)
    G2, G3 = lie.gamma(2, w_hat, dt), lie.gamma(3, w_hat, dt)
    BA, BW = ba(m), bw(m)
    Q = jnp.zeros((dim(m), dim(m)))
    Q = Q.at[P_, P_].set(dt**3 / 3 * S_a + dt**5 / 20 * s_ba * I3)
    pv = dt**2 / 2 * S_a + dt**4 / 8 * s_ba * I3
    Q = Q.at[P_, V_].set(pv).at[V_, P_].set(pv.T)
    Q = Q.at[V_, V_].set(dt * S_a + dt**3 / 3 * s_ba * I3)
    pb = -(dt**3) / 6 * s_ba * I3
    Q = Q.at[P_, BA].set(pb).at[BA, P_].set(pb.T)
    vb = -(dt**2) / 2 * s_ba * I3
    Q = Q.at[V_, BA].set(vb).at[BA, V_].set(vb.T)
    Q = Q.at[TH_, TH_].set(dt * noise.sigma2_w * I3 + s_bw * (G3 + G3.T))
    tb = -s_bw * G2.T
    Q = Q.at[TH_, BW].set(tb).at[BW, TH_].set(tb.T)
    s = jnp.ones(m) if scale is None else scale
    for i in range(m):
        density = jnp.where(stance[i], s[i] * noise.stance, noise.swing)
        Q = Q.at[foot(i), foot(i)].set(dt * jnp.diag(density))
    Q = Q.at[BA, BA].set(dt * s_ba * I3)
    Q = Q.at[BW, BW].set(dt * s_bw * I3)
    return Q


def T_matrix(R: jnp.ndarray, m: int) -> jnp.ndarray:
    """
    Returns blockdiag(R, R, I, R, ..., R, I, I).
    """
    T = jnp.eye(dim(m))
    for blk in (P_, V_, *[foot(i) for i in range(m)]):
        T = T.at[blk, blk].set(R)
    return T


def Q_world(x: State, w: jnp.ndarray, dt: jnp.ndarray, noise: Noise, stance: jnp.ndarray,
            scale: jnp.ndarray | None = None) -> jnp.ndarray:
    r"""
    Returns T Q_B T^\top at the posterior.
    """
    T = T_matrix(x.R, x.feet.shape[0])
    return T @ Q_body(x, w, dt, noise, stance, scale) @ T.T


def h(x: State) -> jnp.ndarray:
    r"""
    Returns h_i(x) = R_WB^\top (p_{c_i} - p) of every contact, shape (m, 3).
    """
    return (x.feet - x.p) @ x.R


def H_matrix(x: State) -> jnp.ndarray:
    """
    Returns the Jacobian of the stacked measurements of every contact, shape (3m, 15 + 3m).
    """
    m = x.feet.shape[0]
    H = jnp.zeros((3 * m, dim(m)))
    R_BW = x.R.T
    r_b = h(x)
    for i in range(m):
        rows = slice(3 * i, 3 * i + 3)
        H = H.at[rows, P_].set(-R_BW)
        H = H.at[rows, TH_].set(lie.skew(r_b[i]))
        H = H.at[rows, foot(i)].set(R_BW)
    return H
