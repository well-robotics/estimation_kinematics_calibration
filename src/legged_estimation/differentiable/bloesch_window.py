r"""
Bloesch's window in JAX, the twin of problems/bloesch/{window,factors}.py with the residuals of
models/bloesch/symbolic.py: a cost, every Jacobian the automatic derivative of its residual at the current states.

    J(X) = 1/2 |W_0 \xi(x_s, x^a) + c_0|^2 + 1/2 \sum_j |W^f_j e^f_j|^2 + 1/2 \sum_j |W^y_j e^y_j|^2
    e^f_j = (R_j^\top (p_{j+1} - p_j - dt v_j - 1/2 dt^2 g) - 1/2 dt^2 \hat a,
             R_j^\top (v_{j+1} - v_j - dt g) - dt \hat a,  Log(Exp(\hat\omega dt)^\top R_j^\top R_{j+1}),
             R_j^\top (p_{c_i,j+1} - p_{c_i,j}),  b_{j+1} - b_j)
    e^y_{i,j} = y_{i,j} - R_j^\top (p_{c_i,j} - p_j)
    \xi = x_s \boxminus x^a (standard)    \xi = (\phi(x_s) - \phi(x^a), p_s - p^a, \psi_s - \psi^a) (invariant)

The whiteners are the window's data: a transition's, W^f = chol(Q_B)^{-1}, frozen at the estimate of its first state
when it was created; a sample's, the stacked kinematic one over the contacts it uses, held in all 3m rows with zeros on
the rows of the others (the Cholesky factor of a covariance whose unused rows are the identity's is the used rows'
factor, interleaved). Marginalizing x_s eliminates its increment from its three factors by QR, T_22 and t_2 the new
arrival in standard coordinates, T_22 \Xi^+ in invariant ones, anchored at x_{s+1}.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl

from legged_estimation.differentiable import bloesch_model as bm
from legged_estimation.differentiable import lie
from legged_estimation.differentiable.params import Noise
from legged_estimation.differentiable.steps import kinematic_covariance
from legged_estimation.differentiable.window import Family, PIVOT_TOLERANCE
from legged_estimation.models.bloesch.state import UP as UP_NP

UP = jnp.asarray(UP_NP)


class Window(NamedTuple):
    """
    A window of L states (a pytree; L and the arrival's kind are static).
    """

    nodes: bm.State  # stacked, leading axis L
    a: jnp.ndarray  # transitions' specific force, (L - 1, 3)
    w: jnp.ndarray  # transitions' angular rate, (L - 1, 3)
    dt: jnp.ndarray  # (L - 1,)
    Wf: jnp.ndarray  # transitions' whiteners, (L - 1, d, d)
    y: jnp.ndarray  # contact points in B, (L, m, 3)
    Wy: jnp.ndarray  # kinematic whiteners over every contact, (L, 3m, 3m); zero rows for a contact not used
    anchor: bm.State
    W0: jnp.ndarray  # (r, q)
    c0: jnp.ndarray  # (r,)


def whitener(S: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns L^{-1} for S = L L^\top, lower triangular.
    """
    return jsl.solve_triangular(jnp.linalg.cholesky(S), jnp.eye(S.shape[0]), lower=True)


def transition_whitener(x: bm.State, w: jnp.ndarray, dt: jnp.ndarray, v: Noise, stance: jnp.ndarray,
                        scale: jnp.ndarray | None = None) -> jnp.ndarray:
    """
    Returns the whitener of a transition created at x: chol(Q_B(x))^{-1}, each stance foot's density times its scale
    (the front end's, data/frontend.py; None for 1).
    """
    return whitener(bm.Q_body(x, w, dt, v, stance, scale))


def kinematic_whitener(JJ: jnp.ndarray, use: jnp.ndarray, v: Noise) -> jnp.ndarray:
    """
    Returns the stacked kinematic whitener of the contacts a sample uses, over every contact's rows (zero rows for the
    others).
    """
    rows = jnp.repeat(use, 3)
    R = kinematic_covariance(JJ, v.sigma2_q, v.sigma2_kin)
    Rm = jnp.where(rows[:, None] & rows[None, :], R, 0.0) + jnp.diag(jnp.where(rows, 0.0, 1.0))
    return jnp.where(rows[:, None], whitener(Rm), 0.0)


def transition_residual(xj: bm.State, xj1: bm.State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray) -> jnp.ndarray:
    """
    Returns the body-frame transition residual, unwhitened, shape (15 + 3m,).
    """
    Rt = xj.R.T
    a_hat, w_hat = a - xj.b_a, w - xj.b_w
    e_p = Rt @ (xj1.p - xj.p - dt * xj.v - 0.5 * dt * dt * bm.G) - 0.5 * dt * dt * a_hat
    e_v = Rt @ (xj1.v - xj.v - dt * bm.G) - dt * a_hat
    e_th = lie.log(lie.exp(w_hat * dt).T @ (Rt @ xj1.R))
    e_c = (xj1.feet - xj.feet) @ xj.R
    return jnp.concatenate([e_p, e_v, e_th, e_c.reshape(-1), xj1.b_a - xj.b_a, xj1.b_w - xj.b_w])


def kinematic_residual(x: bm.State, y: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns y_i - R^\top (p_{c_i} - p) of every contact, shape (3m,).
    """
    return (y - (x.feet - x.p) @ x.R).reshape(-1)


def invariants(x: bm.State) -> jnp.ndarray:
    r"""
    Returns \phi(x) = (R^\top up, R^\top v, R^\top (p_{c_i} - p), b_a, b_w), shape (12 + 3m,).
    """
    Rt = x.R.T
    return jnp.concatenate([Rt @ UP, Rt @ x.v, ((x.feet - x.p) @ x.R).reshape(-1), x.b_a, x.b_w])


def arrival_xi(x: bm.State, anchor: bm.State, kind: str) -> jnp.ndarray:
    r"""
    Returns the arrival's coordinates of x against the anchor, standard or invariant.
    """
    if kind == "standard":
        return bm.boxminus(x, anchor)
    hx, hy, ax, ay = x.R[0, 0], x.R[1, 0], anchor.R[0, 0], anchor.R[1, 0]
    psi = jnp.arctan2(ax * hy - ay * hx, ax * hx + ay * hy)
    return jnp.concatenate([invariants(x) - invariants(anchor), x.p - anchor.p, psi[None]])


def _node(nodes: bm.State, j: int) -> bm.State:
    return jax.tree_util.tree_map(lambda a: a[j], nodes)


def _transition(xj: bm.State, xj1: bm.State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray,
                W: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    d = bm.dim(xj.feet.shape[0])

    def f(d0: jnp.ndarray, d1: jnp.ndarray) -> jnp.ndarray:
        return W @ transition_residual(bm.boxplus(xj, d0), bm.boxplus(xj1, d1), a, w, dt)

    z = jnp.zeros(d)
    return f(z, z), jax.jacfwd(f, 0)(z, z), jax.jacfwd(f, 1)(z, z)


def _kinematic(x: bm.State, y: jnp.ndarray, W: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    def f(d0: jnp.ndarray) -> jnp.ndarray:
        return W @ kinematic_residual(bm.boxplus(x, d0), y)

    z = jnp.zeros(bm.dim(x.feet.shape[0]))
    return f(z), jax.jacfwd(f)(z)


def _arrival(win: Window, kind: str) -> tuple[jnp.ndarray, jnp.ndarray]:
    x0 = _node(win.nodes, 0)

    def f(d0: jnp.ndarray) -> jnp.ndarray:
        return win.W0 @ arrival_xi(bm.boxplus(x0, d0), win.anchor, kind) + win.c0

    z = jnp.zeros(bm.dim(x0.feet.shape[0]))
    return f(z), jax.jacfwd(f)(z)


def linearize(win: Window, kind: str) -> list[tuple[jnp.ndarray, jnp.ndarray | None, jnp.ndarray]]:
    """
    Returns the chain's blocks at the window's states: per node, the arrival (oldest), its transition and its
    kinematics.
    """
    L = win.nodes.p.shape[0]
    first = jax.tree_util.tree_map(lambda a: a[:-1], win.nodes)
    second = jax.tree_util.tree_map(lambda a: a[1:], win.nodes)
    if L > 1:
        et, J0, J1 = jax.vmap(_transition)(first, second, win.a, win.w, win.dt, win.Wf)
    ek, Jk = jax.vmap(_kinematic)(win.nodes, win.y, win.Wy)
    e0, J_arr = _arrival(win, kind)
    blocks = []
    for j in range(L):
        own, nxt, e = [Jk[j]], [jnp.zeros_like(Jk[j])], [ek[j]]
        if j == 0:
            own, nxt, e = [J_arr, *own], [jnp.zeros_like(J_arr), *nxt], [e0, *e]
        if j < L - 1:
            own, nxt, e = [*own, J0[j]], [*nxt, J1[j]], [*e, et[j]]
        blocks.append((jnp.concatenate(own), jnp.concatenate(nxt) if j < L - 1 else None, jnp.concatenate(e)))
    return blocks


def retract(win: Window, steps: jnp.ndarray) -> Window:
    """
    Returns the window with every state moved by its increment, steps (L, d).
    """
    return win._replace(nodes=jax.vmap(bm.boxplus)(win.nodes, steps))


def cost(win: Window, kind: str) -> jnp.ndarray:
    """
    Returns 1/2 |e|^2.
    """
    return 0.5 * sum(jnp.sum(e * e) for _, _, e in linearize(win, kind))


def family(kind: str) -> Family:
    """
    Returns the generic window's functions for an arrival kind.
    """
    if kind not in ("standard", "invariant"):
        raise ValueError(f"arrival must be standard or invariant, got {kind!r}")
    return Family(lambda w: linearize(w, kind), retract, lambda w: cost(w, kind))


def invariant_jacobian(x: bm.State) -> jnp.ndarray:
    r"""
    Returns \Xi, the Jacobian of the invariant \xi at x_s = x^a = x, shape (16 + 3m, 15 + 3m).
    """
    return jax.jacfwd(lambda d: arrival_xi(bm.boxplus(x, d), x, "invariant"))(jnp.zeros(bm.dim(x.feet.shape[0])))


def in_arrival_coordinates(W: jnp.ndarray, x: bm.State, kind: str) -> jnp.ndarray:
    r"""
    Returns W itself (standard) or W \Xi^+ (invariant), \Xi^+ the left inverse by QR.
    """
    if kind == "standard":
        return W
    Q, R = jnp.linalg.qr(invariant_jacobian(x), mode="reduced")
    return W @ jsl.solve_triangular(R, Q.T, lower=False)


def first_window(x0: bm.State, P0: jnp.ndarray, y: jnp.ndarray, Wy: jnp.ndarray, kind: str) -> Window:
    """
    Returns the window of the first sample with its kinematics: the prior as its arrival, c_0 = 0.
    """
    d = bm.dim(x0.feet.shape[0])
    W0 = in_arrival_coordinates(whitener(P0), x0, kind)
    nodes = jax.tree_util.tree_map(lambda a: a[None], x0)
    return Window(nodes, jnp.zeros((0, 3)), jnp.zeros((0, 3)), jnp.zeros(0), jnp.zeros((0, d, d)), y[None],
                  Wy[None], x0, W0, jnp.zeros(W0.shape[0]))


def append(win: Window, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray, Wf: jnp.ndarray, y: jnp.ndarray,
           Wy: jnp.ndarray) -> Window:
    """
    Returns the window with a new state propagated from the newest, its transition and its kinematics.
    """
    last = _node(win.nodes, -1)
    new = bm.propagate(last, a, w, dt)
    nodes = jax.tree_util.tree_map(lambda s, n: jnp.concatenate([s, n[None]]), win.nodes, new)
    return win._replace(nodes=nodes, a=jnp.concatenate([win.a, a[None]]), w=jnp.concatenate([win.w, w[None]]),
                        dt=jnp.concatenate([win.dt, dt[None]]), Wf=jnp.concatenate([win.Wf, Wf[None]]),
                        y=jnp.concatenate([win.y, y[None]]), Wy=jnp.concatenate([win.Wy, Wy[None]]))


def marginalize_oldest(win: Window, kind: str) -> tuple[Window, jnp.ndarray]:
    """
    Returns the window without its oldest state, its three factors folded into a new arrival at x_{s+1}, and whether
    the oldest state's pivots held.
    """
    x0, x1 = _node(win.nodes, 0), _node(win.nodes, 1)
    e_a, J_a = _arrival(win, kind)
    e_t, J0, J1 = _transition(x0, x1, win.a[0], win.w[0], win.dt[0], win.Wf[0])
    e_k, J_k = _kinematic(x0, win.y[0], win.Wy[0])
    d = J0.shape[1]
    A0 = jnp.concatenate([J_a, J0, J_k])
    A1 = jnp.concatenate([jnp.zeros_like(J_a), J1, jnp.zeros_like(J_k)])
    Q, R = jnp.linalg.qr(jnp.concatenate([A0, A1], axis=1), mode="reduced")
    t = Q.T @ jnp.concatenate([e_a, e_t, e_k])
    pivots = jnp.abs(jnp.diag(R[:d, :d]))
    ok = jnp.min(pivots) > PIVOT_TOLERANCE * jnp.max(pivots)
    W0 = in_arrival_coordinates(R[d:2 * d, d:2 * d], x1, kind)
    rest = jax.tree_util.tree_map(lambda a: a[1:], win.nodes)
    return Window(rest, win.a[1:], win.w[1:], win.dt[1:], win.Wf[1:], win.y[1:], win.Wy[1:], x1, W0,
                  t[d:2 * d]), ok
