r"""
The moving-horizon estimators in JAX over a whole run, the twins of estimators/moving_horizon.py with bloesch_mhe.py
and hartley_inmhe.py: each sample appends a state, its transition frozen at the newest estimate and its kinematics,
slides the window while it spans more than N intervals, moves Hartley's working frame, and solves; each transition's
stance densities scaled by the front end's slip density (Steps.slip_scale), Bloesch's on stance feet, Hartley's on
the contacts kept.

    append:  W^f = chol(Q(\theta, x_k))^{-1} at the solved x_k        W^y = chol(R_y(\theta))^{-1}
    slide:   the new arrival by QR of the oldest state's three factors, at the previous solution
    solve:   unrolled (the solver's steps differentiated) or implicit (the fixed point's derivative)

The run is a Python loop, so that the window grows as the numpy estimator's does; each step is a jitted function of what
the window holds and of the parameters. Its derivative is carried along: the tangent of every number the window holds
(its states, its whiteners, its arrival, Hartley's working frame) in every direction asked for, by forward-mode
differentiation of each step. This is the total derivative of the run: through each window's arrival (the slides),
through the whiteners frozen at earlier estimates, and, unrolled, through the warm starts (docs/calibration.md, The
MHE's derivative). A direction is of the log-variances and of the log of the prior covariance's scale, which enters the
first arrival only.

Hartley's kinematics are linearized at the current iterate only (not step_prior).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legged_estimation.differentiable import bloesch_window as bw
from legged_estimation.differentiable import hartley_model as hm
from legged_estimation.differentiable import hartley_window as hw
from legged_estimation.differentiable import lie
from legged_estimation.differentiable import window as gw
from legged_estimation.differentiable.params import noise
from legged_estimation.differentiable.steps import Steps


class Run(NamedTuple):
    """
    A run's newest states, world frame, stacked over its steps, and their tangents along the directions.
    """

    x: object  # bm.State or hm.State, leading axis n
    dx: object | None  # the same with the directions second, (n, p, ...), or None
    residual_step: np.ndarray  # the norm of the step the solution's own sweep would take next, (n,)


class HartleyCarry(NamedTuple):
    """
    Hartley's window and its working frame's world origin.
    """

    win: hw.Window
    origin: jnp.ndarray


def _node(nodes: object, j: int) -> object:
    return jax.tree_util.tree_map(lambda a: a[j], nodes)


def _next_norm(fam: gw.Family, win: object) -> jnp.ndarray:
    return gw.step_norm(gw.chain_qr(fam.linearize(win)))


def _bloesch_first(prior: tuple, theta: jnp.ndarray, log_s0: jnp.ndarray, s: tuple, kind: str,
                   solve: Callable) -> bw.Window:
    x0, P0 = prior
    v = noise("bloesch", theta)
    y, JJ, use = s
    return solve(bw.first_window(x0, jnp.exp(log_s0) * P0, y, bw.kinematic_whitener(JJ, use, v), kind))


def _bloesch_step(win: bw.Window, theta: jnp.ndarray, log_s0: jnp.ndarray, s: tuple, kind: str, horizon: int,
                  solve: Callable) -> bw.Window:
    v = noise("bloesch", theta)
    a, w, dt, stance, y, JJ, use, scale = s
    last = _node(win.nodes, -1)
    win = bw.append(win, a, w, dt, bw.transition_whitener(last, w, dt, v, stance, scale), y,
                    bw.kinematic_whitener(JJ, use, v))
    while win.nodes.p.shape[0] - 1 > horizon:
        win, _ = bw.marginalize_oldest(win, kind)
    return solve(win)


def _hartley_first(prior: tuple, theta: jnp.ndarray, log_s0: jnp.ndarray, s: tuple, radius: float,
                   solve: Callable) -> HartleyCarry:
    x0, P0 = prior
    v = noise("hartley", theta)
    y, JJ, add = s
    M = x0.feet.shape[0]
    d = hm.dim(M)
    P = jnp.exp(log_s0) * P0
    far = x0.p @ x0.p > radius**2
    t = jnp.where(far, -x0.p, 0.0)
    T = jnp.eye(15).at[hm.P_, hm.R_].set(lie.skew(t))
    P = T @ P @ T.T
    P = 0.5 * (P + P.T)
    x0 = hm.translate(x0, t)
    W0 = jnp.zeros((d, d)).at[jnp.ix_(jnp.arange(15), hm.base_index(M))].set(bw.whitener(P))
    S0 = hm.slot_mask(jnp.zeros(M, dtype=bool))
    x0 = x0._replace(feet=jnp.where(add[:, None], x0.p + y @ x0.R.T, x0.p))
    nodes = jax.tree_util.tree_map(lambda a: a[None], x0)
    win = hw.Window(nodes, add[None], jnp.zeros((0, 3)), jnp.zeros((0, 3)), jnp.zeros(0),
                    jnp.zeros((0, M), dtype=bool), jnp.zeros((0, d, d)), y[None],
                    hw.kinematic_whitener(JJ, add, v)[None], x0, S0, W0, jnp.zeros(d))
    return HartleyCarry(solve(win), -t)


def _hartley_step(c: HartleyCarry, theta: jnp.ndarray, log_s0: jnp.ndarray, s: tuple, horizon: int, radius: float,
                  solve: Callable) -> HartleyCarry:
    v = noise("hartley", theta)
    a, w, dt, y, JJ, correct, remove, add, in_state, scale = s
    win = c.win
    last = _node(win.nodes, -1)
    kept = win.active[-1] & ~remove
    Wf = hw.transition_whitener(last, a, w, dt, v, kept, scale)
    new = hm.propagate(last, a, w, dt)
    new = new._replace(feet=jnp.where(add[:, None], new.p + y @ new.R.T, jnp.where(kept[:, None], new.feet, new.p)))
    nodes = jax.tree_util.tree_map(lambda a_, n_: jnp.concatenate([a_, n_[None]]), win.nodes, new)
    win = win._replace(nodes=nodes, active=jnp.concatenate([win.active, in_state[None]]),
                       a=jnp.concatenate([win.a, a[None]]), w=jnp.concatenate([win.w, w[None]]),
                       dt=jnp.concatenate([win.dt, dt[None]]), kept=jnp.concatenate([win.kept, kept[None]]),
                       Wf=jnp.concatenate([win.Wf, Wf[None]]), y=jnp.concatenate([win.y, y[None]]),
                       Wy=jnp.concatenate([win.Wy, hw.kinematic_whitener(JJ, correct | add, v)[None]]))
    while win.nodes.p.shape[0] - 1 > horizon:
        win, _ = hw.marginalize_oldest(win)
    p = win.nodes.p[-1]
    far = p @ p > radius**2
    moved = hw.translate(win, -p)
    win = jax.tree_util.tree_map(lambda u, w_: jnp.where(far, u, w_), moved, win)
    return HartleyCarry(solve(win), c.origin + jnp.where(far, p, 0.0))


_STEPS = {"bloesch_first": _bloesch_first, "bloesch_step": _bloesch_step, "hartley_first": _hartley_first,
          "hartley_step": _hartley_step}


def _partition(tree: object) -> tuple[list, list, tuple]:
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    mask = tuple(bool(jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.inexact)) for leaf in leaves)
    return ([leaf for leaf, f in zip(leaves, mask, strict=True) if f],
            [leaf for leaf, f in zip(leaves, mask, strict=True) if not f], (treedef, mask))


def _combine(floats: list, others: list, spec: tuple) -> object:
    treedef, mask = spec
    fi, oi = iter(floats), iter(others)
    return jax.tree_util.tree_unflatten(treedef, [next(fi) if f else next(oi) for f in mask])


@functools.lru_cache(maxsize=None)
def _value(name: str, statics: tuple, family: gw.Family) -> Callable:
    f = functools.partial(_STEPS[name], **dict(statics))

    def value(carry: object, theta: jnp.ndarray, log_s0: jnp.ndarray, s: tuple) -> tuple:
        out = f(carry, theta, log_s0, s)
        win = out.win if isinstance(out, HartleyCarry) else out
        return out, _next_norm(family, win)

    return jax.jit(value)


@functools.lru_cache(maxsize=None)
def _value_and_tangent(name: str, statics: tuple, family: gw.Family, spec: tuple) -> Callable:
    f = functools.partial(_STEPS[name], **dict(statics))

    def both(floats: list, others: list, theta: jnp.ndarray, log_s0: jnp.ndarray, s: tuple, t_floats: list,
             t_theta: jnp.ndarray, t_s0: jnp.ndarray) -> tuple:
        out_spec_box: list[tuple] = []

        def g(fl: list, th: jnp.ndarray, s0: jnp.ndarray) -> tuple[list, tuple]:
            out = f(_combine(fl, others, spec), th, s0, s)
            out_floats, out_others, out_spec = _partition(out)
            if not out_spec_box:
                out_spec_box.append(out_spec)
            win = out.win if isinstance(out, HartleyCarry) else out
            return out_floats, (out_others, _next_norm(family, win))

        def one(tf: list, tt: jnp.ndarray, ts: jnp.ndarray) -> tuple:
            return jax.jvp(g, (floats, theta, log_s0), (tf, tt, ts), has_aux=True)

        primal_floats, tangents_out, (out_others, norm) = jax.vmap(one, out_axes=(None, 0, None))(
            t_floats, t_theta, t_s0)
        return _combine(primal_floats, out_others, out_spec_box[0]), norm, tangents_out

    return jax.jit(both)


def _solver(fam: gw.Family, policy: gw.Policy, route: str, method: str) -> Callable:
    if route == "unrolled":
        return lambda w: gw.solve(fam, w, policy).window
    if route == "implicit":
        return gw.implicit_solve(fam, policy, method)
    raise ValueError(f"route must be unrolled or implicit, got {route!r}")


@functools.lru_cache(maxsize=None)
def _setup(family: str, policy: gw.Policy, route: str, method: str, kind: str) -> tuple[gw.Family, Callable]:
    fam = bw.family(kind) if family == "bloesch" else hw.FAMILY
    return fam, _solver(fam, policy, route, method)


def release() -> None:
    """
    Drops the compiled steps (each window length, route and family compiles its own), and JAX's caches with them.
    """
    _value.cache_clear()
    _value_and_tangent.cache_clear()
    _setup.cache_clear()
    jax.clear_caches()


def run(family: str, theta: np.ndarray, steps: Steps, x0: object, P0: np.ndarray, horizon: int, policy: object,
        route: str = "implicit", method: str = "iterative", kind: str = "invariant", radius: float = 30.0,
        log_s0: float = 0.0, directions: np.ndarray | None = None) -> Run:
    """
    Runs an MHE over a run's steps.
    Args:
        - family: bloesch or hartley
        - theta: the log-variances
        - steps: the run's arrays (differentiable/steps.py); step 0 has no interval
        - x0: the prior mean (bloesch_model.State, or hartley_model.State with every slot outside the state)
        - P0: its covariance (Bloesch's whole one; Hartley's on the base and the biases, world frame)
        - horizon: N
        - policy: an inference.policies Converged, BloeschGN or Fixed
        - route: unrolled or implicit, the derivative of each window's solve
        - method: the implicit route's linear solve, direct or iterative
        - kind: Bloesch's arrival, invariant or standard
        - radius: Hartley's working frame's radius, m
        - log_s0: the log of the prior covariance's scale
        - directions: rows (d theta, d log_s0), shape (p, len(theta) + 1), or None for the values only
    Returns:
        - the newest states, world frame, their tangents along the directions, and each solution's next step
    """
    if family not in ("bloesch", "hartley"):
        raise ValueError(f"unknown family {family!r}")
    fam, solve = _setup(family, gw.policy_of(policy), route, method, kind)
    theta, s0 = jnp.asarray(theta), jnp.asarray(log_s0, dtype=float)
    if family == "bloesch":
        first = ("bloesch_first", (("kind", kind), ("solve", solve)))
        later = ("bloesch_step", (("kind", kind), ("horizon", horizon), ("solve", solve)))
    else:
        first = ("hartley_first", (("radius", radius), ("solve", solve)))
        later = ("hartley_step", (("horizon", horizon), ("radius", radius), ("solve", solve)))
    carry = (x0, jnp.asarray(P0))
    t_floats = None
    if directions is not None:
        directions = jnp.asarray(directions)
        t_theta, t_s0 = directions[:, :-1], directions[:, -1]
        t_floats = [jnp.zeros((directions.shape[0], *jnp.shape(f))) for f in _partition(carry)[0]]
    outs, douts, norms = [], [], []
    n = steps.y.shape[0]
    for k in range(n):
        name, statics = first if k == 0 else later
        if family == "bloesch":
            s = (steps.y[0], steps.JJ[0], steps.kin_use[0]) if k == 0 else (
                steps.a[k], steps.w[k], steps.dt[k], steps.stance[k], steps.y[k], steps.JJ[k], steps.kin_use[k],
                steps.slip_scale[k])
        else:
            s = (steps.y[0], steps.JJ[0], steps.add[0]) if k == 0 else (
                steps.a[k], steps.w[k], steps.dt[k], steps.y[k], steps.JJ[k], steps.correct[k], steps.remove[k],
                steps.add[k], steps.in_state[k], steps.slip_scale[k])
        if directions is None:
            new, norm = _value(name, statics, fam)(carry, theta, s0, s)
        else:
            floats, others, spec = _partition(carry)
            new, norm, t_floats = _value_and_tangent(name, statics, fam, spec)(
                floats, others, theta, s0, s, t_floats, t_theta, t_s0)
            _, new_others, new_spec = _partition(new)
            tangent = _combine(t_floats, new_others, new_spec)
            douts.append(_world_tangent(family, tangent))
        carry = new
        outs.append(_world(family, carry))
        norms.append(float(norm))
    # stacked here, not by jnp.stack: XLA would compile one function of every sample's arrays, which a run of 20 000
    # samples makes a compile of hours and of gigabytes
    x = jax.tree_util.tree_map(lambda *a: np.stack([np.asarray(v) for v in a]), *outs)
    dx = jax.tree_util.tree_map(lambda *a: np.stack([np.asarray(v) for v in a]), *douts) \
        if directions is not None else None
    return Run(x, dx, np.array(norms))


def _world(family: str, carry: object) -> object:
    if family == "bloesch":
        return _node(carry.nodes, -1)
    x = _node(carry.win.nodes, -1)
    return hm.translate(x, carry.origin)


def _world_tangent(family: str, tangent: object) -> object:
    """
    Returns the newest state's tangent along each direction from the carry's tangent (its leaves with the directions
    first).
    """
    if family == "bloesch":
        return jax.tree_util.tree_map(lambda a: a[:, -1], tangent.nodes)
    x = jax.tree_util.tree_map(lambda a: a[:, -1], tangent.win.nodes)
    o = tangent.origin
    return x._replace(p=x.p + o, feet=x.feet + o[:, None, :])

