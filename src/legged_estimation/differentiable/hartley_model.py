r"""
Hartley's model in JAX, the twin of models/hartley/{state,process,measurement}.py, on states of fixed shape: one slot
per contact of the robot, in the robot's order, with a mask of the slots in the state. A slot outside the state holds a
placeholder and is decoupled from everything: its rows and columns of a covariance or a transition are those of the
identity, its noise zero.

    X = (R_WB, v, p, p_{c_0}, ..., p_{c_{M-1}}) in SE_{2+M}(3)      \theta = (b_\omega, b_a)
    \delta = (\delta_R, \delta_v, \delta_p, \delta_{c_0..M-1}, \delta b_\omega, \delta b_a)          dim 15 + 3M
    x \boxplus \delta = (Exp(\delta) X, \theta + \delta\theta)                                   left, world frame
    \Phi_k = T_{k+1} \Phi^L T_k^{-1}        Q_k = T_{k+1} Q^L T_{k+1}^\top        T = blockdiag(Ad_X, I_6)
    \zeta_{c_i} = \xi_{c_i} - \xi_p                        the filter's relative coordinates, slots in the state only

The block of the state's contacts is the numpy twin's over the contacts in their addition order, permuted to the
robot's order: every formula there acts on the contacts one by one, and the base and the biases see none of a
contact's placeholder (the transition's contact rows hold their own column and the attitude only).

\Phi^L and Q^L of the base and the biases come from one Van Loan exponential in the coordinates scaled by each block's
leading standard deviation, as in the numpy twin; the scale is a similarity, so its derivative is not taken.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl

from legged_estimation.differentiable import lie
from legged_estimation.differentiable.params import Noise
from legged_estimation.models.sensors import GRAVITY_W

G = jnp.asarray(GRAVITY_W)
R_, V_, P_ = slice(0, 3), slice(3, 6), slice(6, 9)
BASE = 9


def dim(m: int) -> int:
    """
    Returns 15 + 3m.
    """
    return 15 + 3 * m


def foot(j: int) -> slice:
    """
    Returns the slice of slot j in the increment.
    """
    return slice(BASE + 3 * j, BASE + 3 + 3 * j)


def bw(m: int) -> slice:
    """
    Returns the slice of the gyroscope bias.
    """
    return slice(BASE + 3 * m, BASE + 3 + 3 * m)


def ba(m: int) -> slice:
    """
    Returns the slice of the accelerometer bias.
    """
    return slice(BASE + 3 + 3 * m, BASE + 6 + 3 * m)


def base_index(m: int) -> jnp.ndarray:
    """
    Returns the indices of (R, v, p, b_w, b_a) in an increment with m slots.
    """
    return jnp.concatenate([jnp.arange(BASE), jnp.arange(BASE + 3 * m, BASE + 6 + 3 * m)])


class State(NamedTuple):
    """
    One state of Hartley's model with M slots (a pytree); which slots are in the state is the data's, beside it.
    """

    R: jnp.ndarray  # attitude R_WB, (3, 3)
    v: jnp.ndarray  # base velocity, W, (3,)
    p: jnp.ndarray  # base position, W, (3,)
    feet: jnp.ndarray  # contact points, W, robot order, (M, 3); a placeholder in a slot outside the state
    b_w: jnp.ndarray  # gyroscope bias, B, (3,)
    b_a: jnp.ndarray  # accelerometer bias, B, (3,)


def columns(x: State) -> jnp.ndarray:
    """
    Returns the columns of the group element as rows: v, p, then the slots, shape (2 + M, 3).
    """
    return jnp.concatenate([x.v[None], x.p[None], x.feet])


def from_numpy(x: object, slots: int) -> State:
    """
    Returns the slotted JAX state of a numpy models.hartley.state.State, each contact in its robot slot and the base
    position in every other.
    """
    feet = jnp.tile(jnp.asarray(x.p), (slots, 1))
    for j, leg in enumerate(x.legs):
        feet = feet.at[leg].set(jnp.asarray(x.feet[j]))
    return State(jnp.asarray(x.R_WB), jnp.asarray(x.v), jnp.asarray(x.p), feet, jnp.asarray(x.b_w),
                 jnp.asarray(x.b_a))


def slot_mask(active: jnp.ndarray) -> jnp.ndarray:
    """
    Returns the mask of the increment's coordinates that are in the state: the base, the biases and the active slots.
    Args:
        - active: the slots in the state, (M,)
    Returns:
        - bool, (15 + 3M,)
    """
    M = active.shape[0]
    return jnp.concatenate([jnp.ones(BASE, dtype=bool), jnp.repeat(active, 3), jnp.ones(6, dtype=bool)]).reshape(
        dim(M))


def decouple(P: jnp.ndarray, active: jnp.ndarray) -> jnp.ndarray:
    """
    Returns P with the rows and columns of the slots outside the state those of the identity.
    """
    keep = slot_mask(active)
    both = keep[:, None] & keep[None, :]
    return jnp.where(both, P, 0.0) + jnp.diag(jnp.where(keep, 0.0, 1.0))


def boxplus(x: State, d: jnp.ndarray) -> State:
    r"""
    Returns x \boxplus \delta = (Exp(\delta) X, \theta + \delta\theta) over every slot.
    """
    M = x.feet.shape[0]
    n = BASE + 3 * M
    R, T = lie.compose(*lie.sek3_exp(d[:n]), x.R, columns(x))
    return State(R, T[0], T[1], T[2:], x.b_w + d[n:n + 3], x.b_a + d[n + 3:n + 6])


def translate(x: State, t: jnp.ndarray) -> State:
    """
    Returns G x for the translation by t: the base position and every slot moved.
    """
    return State(x.R, x.v, x.p + t, x.feet + t, x.b_w, x.b_a)


def propagate(x: State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray) -> State:
    r"""
    Moves the state over one interval by the exact zero-order hold (models/hartley/process.py propagate).
    """
    a_hat, w_hat = a - x.b_a, w - x.b_w
    G0, G1, G2 = (lie.gamma(n, w_hat, dt) for n in range(3))
    R = x.R
    return State(R @ G0, x.v + R @ (G1 @ a_hat) + G * dt, x.p + dt * x.v + R @ (G2 @ a_hat) + 0.5 * G * dt * dt,
                 x.feet, x.b_w, x.b_a)


def base_A(w_hat: jnp.ndarray, a_hat: jnp.ndarray) -> jnp.ndarray:
    """
    Returns the error dynamics A^L of the base and the biases, order (R, v, p, b_w, b_a), shape (15, 15).
    """
    W = lie.skew(w_hat)
    I3 = jnp.eye(3)
    A = jnp.zeros((15, 15))
    A = A.at[0:3, 0:3].set(-W).at[0:3, 9:12].set(-I3)
    A = A.at[3:6, 0:3].set(-lie.skew(a_hat)).at[3:6, 3:6].set(-W).at[3:6, 12:15].set(-I3)
    return A.at[6:9, 3:6].set(I3).at[6:9, 6:9].set(-W)


def base_transition(w_hat: jnp.ndarray, a_hat: jnp.ndarray, dt: jnp.ndarray,
                    v: Noise) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""
    Returns \Phi^L and Q^L of the base and the biases by one Van Loan exponential in scaled coordinates.
    """
    sa = jnp.max(v.sigma2_a)
    d = jax.lax.stop_gradient(jnp.repeat(jnp.sqrt(jnp.stack(
        [v.sigma2_w * dt, sa * dt, sa * dt**3 / 3, v.sigma2_bw * dt, v.sigma2_ba * dt])), 3))
    Qc = jnp.diag(jnp.concatenate([jnp.full(3, v.sigma2_w), v.sigma2_a, jnp.zeros(3), jnp.full(3, v.sigma2_bw),
                                   jnp.full(3, v.sigma2_ba)]))
    A_s = base_A(w_hat, a_hat) * d[None, :] / d[:, None]
    Q_s = Qc / jnp.outer(d, d)
    Mv = jnp.zeros((30, 30))
    Mv = Mv.at[:15, :15].set(-A_s).at[:15, 15:].set(Q_s).at[15:, 15:].set(A_s.T)
    E = jsl.expm(Mv * dt)
    Phi_s = E[15:, 15:].T
    QL_s = Phi_s @ E[:15, 15:]
    Phi = Phi_s * d[:, None] / d[None, :]
    QL = QL_s * jnp.outer(d, d)
    return Phi, 0.5 * (QL + QL.T)


def world_transition(x: State, x_next: State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray, v: Noise,
                     active: jnp.ndarray, scale: jnp.ndarray | None = None) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""
    Returns the world-frame \Phi_k and Q_k over the slots, those outside the state decoupled.
    Args:
        - x: posterior at t_k
        - x_next: prior at t_{k+1}
        - a, w: IMU readings, B, (3,) each
        - dt: interval length, s
        - v: the variances
        - active: the slots in the state over the interval, (M,)
        - scale: each slot's scale of the stance density over the interval, (M,), or None for 1
    Returns:
        - \Phi_k, Q_k, shape (15 + 3M, 15 + 3M) each
    """
    M = x.feet.shape[0]
    n = BASE + 3 * M
    w_hat, a_hat = w - x.b_w, a - x.b_a
    Phi15, Q15 = base_transition(w_hat, a_hat, dt, v)
    idx = base_index(M)
    PhiL = jnp.zeros((dim(M), dim(M))).at[jnp.ix_(idx, idx)].set(Phi15)
    QL = jnp.zeros((dim(M), dim(M))).at[jnp.ix_(idx, idx)].set(Q15)
    G0T = lie.gamma(0, w_hat, dt).T
    sc = v.stance[0]
    s = jnp.ones(M) if scale is None else scale
    for j in range(M):
        PhiL = PhiL.at[foot(j), foot(j)].set(G0T)
        QL = QL.at[foot(j), foot(j)].set(s[j] * sc * dt * jnp.eye(3))
    T1 = jnp.eye(dim(M)).at[:n, :n].set(lie.adjoint(x_next.R, columns(x_next)))
    T0_inv = jnp.eye(dim(M)).at[:n, :n].set(lie.adjoint(*lie.inverse(x.R, columns(x))))
    Phi = T1 @ PhiL @ T0_inv
    Q = T1 @ QL @ T1.T
    keep = slot_mask(active)
    both = keep[:, None] & keep[None, :]
    return jnp.where(both, Phi, 0.0) + jnp.diag(jnp.where(keep, 0.0, 1.0)), jnp.where(both, Q, 0.0)


def to_relative(P: jnp.ndarray, active: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns D P D^\top for \zeta = D \xi, the position's rows and columns subtracted from every slot in the state's.
    """
    M = active.shape[0]
    out = P
    for j in range(M):
        out = out.at[foot(j)].add(-jnp.where(active[j], out[P_], 0.0))
    for j in range(M):
        out = out.at[:, foot(j)].add(-jnp.where(active[j], out[:, P_], 0.0))
    return out


def from_relative(Pr: jnp.ndarray, active: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns D^{-1} P_\zeta D^{-\top}, symmetrized.
    """
    M = active.shape[0]
    out = Pr
    for j in range(M):
        out = out.at[foot(j)].add(jnp.where(active[j], out[P_], 0.0))
    for j in range(M):
        out = out.at[:, foot(j)].add(jnp.where(active[j], out[:, P_], 0.0))
    return 0.5 * (out + out.T)


def relative_transition(Phi: jnp.ndarray, active: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns D \Phi D^{-1}, the base position's column exactly the identity's.
    """
    M = active.shape[0]
    out = Phi
    for j in range(M):
        out = out.at[foot(j)].add(-jnp.where(active[j], out[P_], 0.0))
    out = out.at[:, P_].set(0.0)
    return out.at[P_, P_].set(jnp.eye(3))
