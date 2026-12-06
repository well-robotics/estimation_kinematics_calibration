r"""
One window, generic over the family (differentiable/bloesch_window.py, hartley_window.py): the QR sweep along the chain,
the back substitution, the stopping rules as loops of fixed shapes, and the two derivatives of a window's solution
with respect to everything the window holds (its whiteners, its arrival).

    node j: [carried rows; the factors whose first node is j]  -> one QR      R_jj, R_{j,j+1}, d_j = Q^\top e
    \delta_k = -R_kk^{-1} d_k        \delta_j = -R_jj^{-1} (d_j + R_{j,j+1} \delta_{j+1})       n = |d|

Each QR takes the Jacobian's columns only and the right-hand side as Q^\top e: the derivative of a QR divides by its
pivots, and a residual in the span of the Jacobian, a zero residual among them, would make its last one zero. The sweep
equals problems/elimination.py chain_qr up to the signs of R's rows.

The derivatives (docs/calibration.md, The MHE's derivative), for F the condition the solution satisfies, the gradient
A^\top e at the solution's own increments (Hartley's arrival rows keep their Jacobian at the anchor):

    unrolled     forward-mode differentiation through the solver's steps, its stopping rule included (a while loop
                 is differentiable forward); the derivative of what was computed
    implicit     J T = -dF/dw dw at the solution, J = dF/d\delta: the derivative of the fixed point, whatever reached
                 it; J by automatic differentiation of F (dense), solved by LU with Jacobi's scaling and one step of
                 refinement (J's condition is about the square of the sweep's: 7e10 on a window at 200 Hz), or by the
                 iteration T <- T - \Lambda^{-1} (J T + dF/dw dw) preconditioned by the Gauss-Newton matrix
                 \Lambda = R^\top R of the solution's sweep, which at a fixed point is the unrolled iteration's own
                 tangent recursion; a coordinate that is no variable (an empty slot) has its rows of J the identity's

The stopping rules are those of inference/policies.py: converged (with the reference's numbers too), bloesch (the
retreat along the previous full step until the Armijo line), fixed. A failure (a pivot below the sweep's tolerance or a
step that is not finite) keeps the last iterate that factorized and is reported; the guard of converged and the cap's
second sweep are not mirrored, so a window that reaches them reports a status of its own, and the implicit derivative,
which needs a fixed point, is not valid there.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl

PIVOT_TOLERANCE = 1e-10
STALL_RATIO = 0.1
CONVERGED, FIXED, CAP, FAILED = 0, 1, 2, 3


class Factors(NamedTuple):
    """
    The sweep of one linearization: R_jj, R_{j,j+1}, d_j stacked over the nodes, and whether every pivot held.
    """

    R_diag: jnp.ndarray  # (L, d, d)
    R_next: jnp.ndarray  # (L - 1, d, d)
    d: jnp.ndarray  # (L, d)
    ok: jnp.ndarray  # bool


def chain_qr(blocks: list[tuple]) -> Factors:
    """
    Factorizes a chain node by node.
    Args:
        - blocks: per node, (A_own (r, d), A_next (r, d) or None at the newest node, e (r,)) of the factors whose first
          node it is, whitened, and optionally a fourth entry: the next node's columns those factors do not touch,
          bool (d,) or None
    Returns:
        - the factors
    Note: a column of the next node that no row of this node touches would leave a zero pivot in this node's QR, whose
    derivative divides by it. Such a column gets a ghost unit row: the Gram matrix decouples it, so the factor on the
    other columns does not change, and its row and column are taken out of the carried rows again.
    """
    d = blocks[0][0].shape[1]
    carry_R, carry_d = jnp.zeros((0, d)), jnp.zeros(0)
    R_diag, R_next, rhs, ok = [], [], [], jnp.asarray(True)
    for j, block in enumerate(blocks):
        A_own, A_next, e = block[:3]
        untouched = block[3] if len(block) > 3 else None
        last = A_next is None
        if last:
            M = jnp.concatenate([carry_R, A_own])
            t = jnp.concatenate([carry_d, e])
        else:
            M = jnp.concatenate([jnp.concatenate([carry_R, jnp.zeros_like(carry_R)], axis=1),
                                 jnp.concatenate([A_own, A_next], axis=1)])
            t = jnp.concatenate([carry_d, e])
            if untouched is not None:
                ghost = jnp.diag(jnp.where(untouched, 1.0, 0.0))
                M = jnp.concatenate([M, jnp.concatenate([jnp.zeros((d, d)), ghost], axis=1)])
                t = jnp.concatenate([t, jnp.zeros(d)])
        Q, R = jnp.linalg.qr(M, mode="reduced")
        qt = Q.T @ t
        pivots = jnp.abs(jnp.diag(R[:d, :d]))
        ok = ok & (jnp.min(pivots) > PIVOT_TOLERANCE * jnp.max(pivots))
        R_diag.append(R[:d, :d])
        rhs.append(qt[:d])
        if not last:
            R_next.append(R[:d, d:])
            carry_R, carry_d = R[d:2 * d, d:], qt[d:2 * d]
            if untouched is not None:
                keep = ~untouched
                carry_R = jnp.where(keep[:, None] & keep[None, :], carry_R, 0.0)
                carry_d = jnp.where(keep, carry_d, 0.0)
    return Factors(jnp.stack(R_diag), jnp.stack(R_next) if R_next else jnp.zeros((0, d, d)), jnp.stack(rhs), ok)


def back_substitute(f: Factors) -> jnp.ndarray:
    r"""
    Returns the Gauss-Newton increments, shape (L, d).
    """
    L = f.R_diag.shape[0]
    out = [None] * L
    for j in range(L - 1, -1, -1):
        b = f.d[j] if j == L - 1 else f.d[j] + f.R_next[j] @ out[j + 1]
        out[j] = -jsl.solve_triangular(f.R_diag[j], b, lower=False)
    return jnp.stack(out)


def solve_normal(f: Factors, g: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns \Lambda^{-1} g for \Lambda = R^\top R of the sweep: one triangular sweep down with R^\top, one up with R.
    Args:
        - f: the sweep
        - g: shape (L, d)
    Returns:
        - shape (L, d)
    """
    L = f.R_diag.shape[0]
    z = [None] * L
    for j in range(L):
        b = g[j] if j == 0 else g[j] - f.R_next[j - 1].T @ z[j - 1]
        z[j] = jsl.solve_triangular(f.R_diag[j], b, lower=False, trans="T")
    out = [None] * L
    for j in range(L - 1, -1, -1):
        b = z[j] if j == L - 1 else z[j] - f.R_next[j] @ out[j + 1]
        out[j] = jsl.solve_triangular(f.R_diag[j], b, lower=False)
    return jnp.stack(out)


def step_norm(f: Factors) -> jnp.ndarray:
    r"""
    Returns |A \delta| = |d|.
    """
    return jnp.sqrt(jnp.sum(f.d * f.d))


def newest_covariance(f: Factors) -> jnp.ndarray:
    r"""
    Returns (R_kk^\top R_kk)^{-1}, symmetrized.
    """
    Ri = jsl.solve_triangular(f.R_diag[-1], jnp.eye(f.R_diag.shape[1]), lower=False)
    P = Ri @ Ri.T
    return 0.5 * (P + P.T)


class Policy(NamedTuple):
    """
    A stopping rule of inference/policies.py (static).
    """

    kind: str  # converged, bloesch or fixed
    tol: float = 1e-10
    floor: float = 1e-6
    max_steps: int = 20
    backtrack_floor: float = 1e-3
    shrink: float = 0.5
    armijo: float = 1e-4
    max_halvings: int = 30


def policy_of(p: object) -> Policy:
    """
    Returns the static policy of an inference.policies dataclass (Converged, BloeschGN or Fixed).
    """
    name = type(p).__name__
    if name == "Converged":
        return Policy("converged", p.tol, p.floor, p.max_steps)
    if name == "BloeschGN":
        return Policy("bloesch", p.tol, p.floor, p.max_steps, p.backtrack_floor, p.shrink, p.armijo, p.max_halvings)
    if name == "Fixed":
        return Policy("fixed", max_steps=p.k)
    raise ValueError(f"policy {p!r} is not mirrored here")


class Family(NamedTuple):
    """
    What the generic window needs of a family's window (static functions of its window pytree).
    """

    linearize: Callable  # window -> blocks of chain_qr
    retract: Callable  # (window, increments (L, d)) -> window
    cost: Callable  # window -> 1/2 |e|^2
    free: Callable | None = None  # window -> the coordinates that are variables, bool (L, d); None: all of them


class Result(NamedTuple):
    """
    A solve's outcome.
    """

    window: object
    status: jnp.ndarray  # CONVERGED, FIXED, CAP or FAILED
    steps: jnp.ndarray  # the steps taken
    last_norm: jnp.ndarray  # the last step's norm


def _sweep(fam: Family, w: object) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    f = chain_qr(fam.linearize(w))
    step = back_substitute(f)
    norm = step_norm(f)
    ok = f.ok & jnp.all(jnp.isfinite(step))
    return step, jnp.where(ok, norm, jnp.inf), ok


def _select(c: jnp.ndarray, a: object, b: object) -> object:
    return jax.tree_util.tree_map(lambda u, v: jnp.where(c, u, v), a, b)


def _retreat(fam: Family, previous: object, step: jnp.ndarray, last: jnp.ndarray,
             p: Policy) -> tuple[object, jnp.ndarray]:
    """
    Goes back along a full step until the Armijo line is met; returns the candidate and whether one met it.
    """
    base = fam.cost(previous)

    def cond(s: tuple) -> jnp.ndarray:
        i, _, found, _ = s
        return (i < p.max_halvings) & ~found

    def body(s: tuple) -> tuple:
        i, alpha, _, _ = s
        alpha = 0.5 * alpha
        candidate = fam.retract(previous, alpha * step)
        found = fam.cost(candidate) <= base - p.armijo * alpha * last * last
        return i + 1, alpha, found, candidate

    _, _, found, candidate = jax.lax.while_loop(cond, body, (0, jnp.asarray(1.0), jnp.asarray(False), previous))
    return candidate, found


def solve(fam: Family, w0: object, p: Policy) -> Result:
    """
    Solves a window from its current states by full Gauss-Newton steps under a stopping rule.
    Args:
        - fam: the family's functions
        - w0: the window at its warm start
        - p: the stopping rule
    Returns:
        - the outcome
    """
    if p.kind == "fixed":
        def fixed(_: int, s: tuple) -> tuple:
            w, ok, norm = s
            step, n, good = _sweep(fam, w)
            retracted = fam.retract(w, jnp.where(good, step, 0.0))
            return _select(good, retracted, w), ok & good, n
        w, ok, norm = jax.lax.fori_loop(0, p.max_steps, fixed, (w0, jnp.asarray(True), jnp.asarray(0.0)))
        return Result(w, jnp.where(ok, FIXED, FAILED), jnp.asarray(p.max_steps), norm)

    bloesch = p.kind == "bloesch"
    blocks = fam.linearize(w0)
    zero_step = jnp.zeros((len(blocks), blocks[0][0].shape[1]))

    def cond(s: tuple) -> jnp.ndarray:
        return ~s[3]

    def body(s: tuple) -> tuple:
        w, last, it, _, status, previous, previous_step, has_previous = s
        step, norm, ok = _sweep(fam, w)
        fallback = w
        if bloesch:
            wanting = ~ok | ((norm >= p.backtrack_floor) & (norm > p.shrink * last))
            go_back = has_previous & wanting

            def back(_: None) -> tuple:
                candidate, found = _retreat(fam, previous, previous_step, last, p)
                again = _select(found, candidate, w)
                s2, n2, ok2 = _sweep(fam, again)
                return again, s2, n2, ok2, previous

            w, step, norm, ok, fallback = jax.lax.cond(go_back, back, lambda _: (w, step, norm, ok, w), None)
        new = fam.retract(w, jnp.where(ok, step, 0.0))
        it = it + 1
        converged = ok & ((norm < p.tol) | ((norm < p.floor) & (norm > STALL_RATIO * last)))
        failed = ~ok
        cap = it >= p.max_steps
        done = converged | failed | cap
        status = jnp.where(converged, CONVERGED, jnp.where(failed, FAILED, CAP))
        out = _select(failed, fallback, new)
        return out, norm, it, done, status, w, step, jnp.asarray(True)

    start = (w0, jnp.asarray(jnp.inf), jnp.asarray(0), jnp.asarray(False), jnp.asarray(CAP), w0, zero_step,
             jnp.asarray(False))
    w, last, it, _, status, _, _, _ = jax.lax.while_loop(cond, body, start)
    return Result(w, status, it, last)


def gradient(fam: Family, w: object) -> jnp.ndarray:
    r"""
    Returns F = A^\top e at the window's states, per node, shape (L, d): the condition its solution satisfies.
    """
    blocks = fam.linearize(w)
    L, d = len(blocks), blocks[0][0].shape[1]
    g = jnp.zeros((L, d))
    for j, (A_own, A_next, e, *_) in enumerate(blocks):
        g = g.at[j].add(A_own.T @ e)
        if A_next is not None:
            g = g.at[j + 1].add(A_next.T @ e)
    return g


def implicit_jacobian(fam: Family, w: object) -> jnp.ndarray:
    r"""
    Returns J = dF/d\delta at the window's states, dense, shape (L d, L d).
    """
    L, d = len(fam.linearize(w)), fam.linearize(w)[0][0].shape[1]

    def F(delta: jnp.ndarray) -> jnp.ndarray:
        return gradient(fam, fam.retract(w, delta.reshape(L, d))).reshape(-1)

    return jax.jacfwd(F)(jnp.zeros(L * d))


def implicit_tangent(fam: Family, w_star: object, dw: object, method: str = "direct",
                     iterations: int = 5) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""
    Returns the increments T of the solution's derivative, J T = -dF/dw dw, and the residual of the linear system.
    Args:
        - fam: the family's functions
        - w_star: the window at its solution
        - dw: a tangent of the window's data (its states' tangent is ignored: the solution does not depend on them)
        - method: direct (J assembled and solved) or iterative (preconditioned by the Gauss-Newton matrix)
        - iterations: the iterative method's sweeps
    Returns:
        - T, shape (L, d)
        - |J T + dF/dw dw| / |dF/dw dw|
    """
    blocks = fam.linearize(w_star)
    L, d = len(blocks), blocks[0][0].shape[1]
    dw = dw._replace(nodes=jax.tree_util.tree_map(jnp.zeros_like, dw.nodes))
    rhs = jax.jvp(lambda win: gradient(fam, win), (w_star,), (dw,))[1].reshape(-1)

    def J_times(T: jnp.ndarray) -> jnp.ndarray:
        return jax.jvp(lambda delta: gradient(fam, fam.retract(w_star, delta.reshape(L, d))).reshape(-1),
                       (jnp.zeros(L * d),), (T,))[1]

    if method == "direct":
        J = implicit_jacobian(fam, w_star)
        if fam.free is not None:  # a placeholder's residual is zero at every point: its rows of J are the identity's
            free = fam.free(w_star).reshape(-1)
            J = jnp.where(free[:, None] & free[None, :], J, 0.0) + jnp.diag(jnp.where(free, 0.0, 1.0))
            rhs = jnp.where(free, rhs, 0.0)
        # Jacobi's scaling, and one step of refinement with the residual from F's own derivative: J's condition is
        # about the square of the sweep's, and the solve alone loses that many digits
        diag = jnp.abs(jnp.diag(J))
        s = 1.0 / jnp.sqrt(jnp.where(diag > 0.0, diag, 1.0))
        lu = jsl.lu_factor(s[:, None] * J * s[None, :])
        T = -s * jsl.lu_solve(lu, s * rhs)
        r = J_times(T) + rhs
        if fam.free is not None:
            r = jnp.where(free, r, 0.0)
        T = T - s * jsl.lu_solve(lu, s * r)
    elif method == "iterative":
        f = chain_qr(blocks)
        T = jax.lax.fori_loop(0, iterations,
                              lambda _, T: T - solve_normal(f, (J_times(T) + rhs).reshape(L, d)).reshape(-1),
                              jnp.zeros(L * d))
    else:
        raise ValueError(f"unknown method {method!r}")
    residual = jnp.linalg.norm(J_times(T) + rhs) / jnp.maximum(jnp.linalg.norm(rhs), 1e-300)
    return T.reshape(L, d), residual


def implicit_solve(fam: Family, p: Policy, method: str = "direct", iterations: int = 5) -> Callable:
    r"""
    Returns solve(w) -> the solution's window, whose derivative is the implicit one: the solve's steps are not
    differentiated, the tangent of the solution's states is the retraction's along T of implicit_tangent, and the
    window's data pass through with their own tangents.
    """

    @jax.custom_jvp
    def solved(w: object) -> object:
        return solve(fam, w, p).window

    @solved.defjvp
    def solved_jvp(primals: tuple, tangents: tuple) -> tuple:
        (w,), (dw,) = primals, tangents
        w_star = solved(w)
        T, _ = implicit_tangent(fam, w_star, dw, method, iterations)
        _, dnodes = jax.jvp(lambda delta: fam.retract(w_star, delta).nodes, (jnp.zeros(T.shape),), (T,))
        # the window's data pass through the solve: their tangents are the input's
        return w_star, dw._replace(nodes=dnodes)

    return solved
