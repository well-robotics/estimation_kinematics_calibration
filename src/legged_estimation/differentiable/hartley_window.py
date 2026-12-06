r"""
Hartley's window in JAX, the twin of problems/hartley/{window,factors}.py with the residuals of
models/hartley/symbolic.py, on slotted states (differentiable/hartley_model.py): every node holds one slot per contact
of the robot, with a mask of the slots in its state.

    r_j = Log(f_j(\pi X_j, \theta_j)^{-1} \pi X_{j+1})      e^f_j = (r_j, \theta_{j+1} - \theta_j), weight (Q^L_j)^{-1}
    e^y_{i,j} = y_{i,j} - R_j^\top (p_{c_i,j} - p_j)                                                 weight R_y^{-1}
    e^0 = W_0 \xi_s[S_0] + c_0      \xi_s = x_s \boxminus x^a      Jacobian W_0 S_0, kept at the anchor

The group acts on SE_{2+M}(3) column by column, so a residual over every slot, its rows of the slots outside the factor
masked by its whitener, has the factor's rows and Jacobians: the kept rows read no other slot. A slot outside a node's
state carries a unit residual on its own increment, zero at every point, so that the sweep sees a node of full rank and
the slot's increment stays zero; the newest covariance's block on the state's coordinates is the variable-size
window's. The arrival's Jacobian is its value's derivative at the anchor, W_0 on the coordinates S_0 holds (its rows
padded to the node's size): the window is not a cost's, and its solution is the first-estimate fixed point.

Marginalizing x_s takes QR of its three factors on the columns of x_s and x_{s+1}, a unit row on each column of x_{s+1}
those factors do not touch (a contact added at s+1, a slot outside the state): the Gram matrix decouples those columns,
so the factor on the others is the one of the columns alone, and their rows are left out of the new arrival.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from legged_estimation.differentiable import hartley_model as hm
from legged_estimation.differentiable import lie
from legged_estimation.differentiable.bloesch_window import whitener
from legged_estimation.differentiable.params import Noise
from legged_estimation.differentiable.steps import kinematic_covariance
from legged_estimation.differentiable.window import Family, PIVOT_TOLERANCE


class Window(NamedTuple):
    """
    A window of L slotted states (a pytree; L and M static).
    """

    nodes: hm.State  # stacked, leading axis L; feet (L, M, 3)
    active: jnp.ndarray  # the slots in each node's state, (L, M)
    a: jnp.ndarray  # (L - 1, 3)
    w: jnp.ndarray  # (L - 1, 3)
    dt: jnp.ndarray  # (L - 1,)
    kept: jnp.ndarray  # the contacts each transition ties, in both of its states, (L - 1, M)
    Wf: jnp.ndarray  # transitions' whiteners over the slots, zero rows for the slots not kept, (L - 1, d, d)
    y: jnp.ndarray  # contact points in B, (L, M, 3)
    Wy: jnp.ndarray  # kinematic whiteners over every slot, zero rows for a contact not measured, (L, 3M, 3M)
    anchor: hm.State
    S0: jnp.ndarray  # the coordinates of the anchor's increment the arrival holds, (d,)
    W0: jnp.ndarray  # (d, d), columns on S0 and rows padded with zeros
    c0: jnp.ndarray  # (d,)


def transition_whitener(x: hm.State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray, v: Noise,
                        kept: jnp.ndarray, scale: jnp.ndarray | None = None) -> jnp.ndarray:
    r"""
    Returns the whitener of a transition created at x over the slots, chol(Q^L)^{-1} on the base and the biases and
    (s_i \sigma_c^2 dt)^{-1/2} on each kept contact, s_i its scale of the stance density (the front end's,
    data/frontend.py; None for 1), zero rows on the others.
    """
    M = x.feet.shape[0]
    _, Q15 = hm.base_transition(w - x.b_w, a - x.b_a, dt, v)
    idx = hm.base_index(M)
    W = jnp.zeros((hm.dim(M), hm.dim(M))).at[jnp.ix_(idx, idx)].set(whitener(Q15))
    s = jnp.ones(M) if scale is None else scale
    feet = jnp.repeat(kept, 3) / jnp.sqrt(jnp.repeat(s, 3) * v.stance[0] * dt)
    return W.at[hm.BASE:hm.BASE + 3 * M, hm.BASE:hm.BASE + 3 * M].set(jnp.diag(feet))


def kinematic_whitener(JJ: jnp.ndarray, measured: jnp.ndarray, v: Noise) -> jnp.ndarray:
    """
    Returns the stacked kinematic whitener of the contacts a node measures, over every slot's rows.
    """
    rows = jnp.repeat(measured, 3)
    R = kinematic_covariance(JJ, v.sigma2_q, v.sigma2_kin)
    Rm = jnp.where(rows[:, None] & rows[None, :], R, 0.0) + jnp.diag(jnp.where(rows, 0.0, 1.0))
    return jnp.where(rows[:, None], whitener(Rm), 0.0)


def boxminus(x: hm.State, y: hm.State) -> jnp.ndarray:
    r"""
    Returns x \boxminus y = (Log(X Y^{-1}), \theta_x - \theta_y) over every slot.
    """
    R, T = lie.compose(x.R, hm.columns(x), *lie.inverse(y.R, hm.columns(y)))
    return jnp.concatenate([lie.sek3_log(R, T), x.b_w - y.b_w, x.b_a - y.b_a])


def transition_residual(xj: hm.State, xj1: hm.State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns (Log(f_j(X_j, \theta_j)^{-1} X_{j+1}), \theta_{j+1} - \theta_j) over every slot, unwhitened.
    """
    f = hm.propagate(xj, a, w, dt)
    R, T = lie.compose(*lie.inverse(f.R, hm.columns(f)), xj1.R, hm.columns(xj1))
    return jnp.concatenate([lie.sek3_log(R, T), xj1.b_w - xj.b_w, xj1.b_a - xj.b_a])


def kinematic_residual(x: hm.State, y: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns y_i - R^\top (p_{c_i} - p) of every slot, shape (3M,).
    """
    return (y - (x.feet - x.p) @ x.R).reshape(-1)


def _node(nodes: hm.State, j: int) -> hm.State:
    return jax.tree_util.tree_map(lambda a: a[j], nodes)


def _transition(xj: hm.State, xj1: hm.State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray,
                W: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    d = hm.dim(xj.feet.shape[0])

    def f(d0: jnp.ndarray, d1: jnp.ndarray) -> jnp.ndarray:
        return W @ transition_residual(hm.boxplus(xj, d0), hm.boxplus(xj1, d1), a, w, dt)

    z = jnp.zeros(d)
    return f(z, z), jax.jacfwd(f, 0)(z, z), jax.jacfwd(f, 1)(z, z)


def _kinematic(x: hm.State, y: jnp.ndarray, W: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    def f(d0: jnp.ndarray) -> jnp.ndarray:
        return W @ kinematic_residual(hm.boxplus(x, d0), y)

    z = jnp.zeros(hm.dim(x.feet.shape[0]))
    return f(z), jax.jacfwd(f)(z)


def _placeholder(active: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Returns the unit residual of the slots outside the state: zero value, the identity on their increments.
    """
    off = ~hm.slot_mask(active)
    J = jnp.diag(jnp.where(off, 1.0, 0.0))
    return jnp.zeros(J.shape[0]), J


def _arrival(win: Window) -> tuple[jnp.ndarray, jnp.ndarray]:
    x0 = _node(win.nodes, 0)
    xi = boxminus(x0, win.anchor)
    return win.W0 @ jnp.where(win.S0, xi, 0.0) + win.c0, win.W0


def linearize(win: Window) -> list[tuple[jnp.ndarray, jnp.ndarray | None, jnp.ndarray]]:
    """
    Returns the chain's blocks at the window's states: per node, the arrival (oldest), its placeholders, its kinematics
    and its transition.
    """
    L = win.nodes.p.shape[0]
    first = jax.tree_util.tree_map(lambda a: a[:-1], win.nodes)
    second = jax.tree_util.tree_map(lambda a: a[1:], win.nodes)
    if L > 1:
        et, J0, J1 = jax.vmap(_transition)(first, second, win.a, win.w, win.dt, win.Wf)
    ek, Jk = jax.vmap(_kinematic)(win.nodes, win.y, win.Wy)
    ep, Jp = jax.vmap(_placeholder)(win.active)
    e0, J_arr = _arrival(win)
    blocks = []
    for j in range(L):
        own, nxt, e = [Jp[j], Jk[j]], [jnp.zeros_like(Jp[j]), jnp.zeros_like(Jk[j])], [ep[j], ek[j]]
        if j == 0:
            own, nxt, e = [J_arr, *own], [jnp.zeros_like(J_arr), *nxt], [e0, *e]
        if j < L - 1:
            own, nxt, e = [*own, J0[j]], [*nxt, J1[j]], [*e, et[j]]
            untouched = ~jnp.concatenate([jnp.ones(hm.BASE, dtype=bool), jnp.repeat(win.kept[j], 3),
                                          jnp.ones(6, dtype=bool)])
            blocks.append((jnp.concatenate(own), jnp.concatenate(nxt), jnp.concatenate(e), untouched))
        else:
            blocks.append((jnp.concatenate(own), None, jnp.concatenate(e)))
    return blocks


def retract(win: Window, steps: jnp.ndarray) -> Window:
    """
    Returns the window with every state moved on the left by its increment, steps (L, d).
    """
    return win._replace(nodes=jax.vmap(hm.boxplus)(win.nodes, steps))


def _no_cost(win: Window) -> jnp.ndarray:
    raise ValueError("Hartley's window is not a cost's: its arrival keeps the Jacobian at the anchor")


FAMILY = Family(linearize, retract, _no_cost, lambda win: jax.vmap(hm.slot_mask)(win.active))


def translate(win: Window, t: jnp.ndarray) -> Window:
    r"""
    Returns the window moved by the translation G by t, exact by invariance: the states and the anchor moved, the
    arrival's Jacobian W_0 Ad_G^{-1}.
    """
    M = win.nodes.feet.shape[1]
    T = jnp.eye(hm.dim(M)).at[hm.P_, hm.R_].set(lie.skew(-t))
    for j in range(M):
        T = T.at[hm.foot(j), hm.R_].set(lie.skew(-t))
    nodes = win.nodes._replace(p=win.nodes.p + t, feet=win.nodes.feet + t)
    return win._replace(nodes=nodes, anchor=hm.translate(win.anchor, t), W0=win.W0 @ jnp.where(win.S0[:, None], T, 0.0))


def marginalize_oldest(win: Window) -> tuple[Window, jnp.ndarray]:
    """
    Returns the window without its oldest state, its three factors folded into a new arrival at x_{s+1} on the
    coordinates they touch, and whether the oldest state's pivots held.
    """
    x0, x1 = _node(win.nodes, 0), _node(win.nodes, 1)
    e_a, J_a = _arrival(win)
    e_t, J0, J1 = _transition(x0, x1, win.a[0], win.w[0], win.dt[0], win.Wf[0])
    e_k, J_k = _kinematic(x0, win.y[0], win.Wy[0])
    e_p, J_p = _placeholder(win.active[0])
    d = J0.shape[1]
    keep = jnp.concatenate([jnp.ones(hm.BASE, dtype=bool), jnp.repeat(win.kept[0], 3), jnp.ones(6, dtype=bool)])
    unit = jnp.diag(jnp.where(keep, 0.0, 1.0))
    A0 = jnp.concatenate([J_a, J_p, J0, J_k, jnp.zeros_like(unit)])
    A1 = jnp.concatenate([jnp.zeros_like(J_a), jnp.zeros_like(J_p), J1, jnp.zeros_like(J_k), unit])
    Q, R = jnp.linalg.qr(jnp.concatenate([A0, A1], axis=1), mode="reduced")
    t = Q.T @ jnp.concatenate([e_a, e_p, e_t, e_k, jnp.zeros(d)])
    pivots = jnp.abs(jnp.diag(R[:d, :d]))
    ok = jnp.min(pivots) > PIVOT_TOLERANCE * jnp.max(pivots)
    W0 = jnp.where(keep[:, None], R[d:2 * d, d:], 0.0)
    c0 = jnp.where(keep, t[d:2 * d], 0.0)
    rest = jax.tree_util.tree_map(lambda a: a[1:], win.nodes)
    return Window(rest, win.active[1:], win.a[1:], win.w[1:], win.dt[1:], win.kept[1:], win.Wf[1:], win.y[1:],
                  win.Wy[1:], x1, keep, W0, c0), ok


def newest_block(P: jnp.ndarray, active: jnp.ndarray) -> jnp.ndarray:
    """
    Returns the newest covariance with the rows and columns of the slots outside the state zero.
    """
    keep = hm.slot_mask(active)
    return jnp.where(keep[:, None] & keep[None, :], P, 0.0)

