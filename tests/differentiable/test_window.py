r"""
One window in JAX (differentiable/window.py with bloesch_window.py, hartley_window.py) against the numpy window and the
reference Gauss-Newton of problems/ and inference/: the same solution from the same warm start, and the derivative of
the solution with respect to the log-variances, the arrival held fixed, by the three routes, which must agree with each
other and with central differences of the reference Gauss-Newton (tests/differentiable/differences.py):

    unrolled            forward-mode through the solver's steps, the stopping rule's while loop included
    implicit, direct    J T = -dF/d\theta, J assembled by automatic differentiation of F = A^\top e and solved
    implicit, iterative T <- T - \Lambda^{-1} (J T + dF/d\theta), \Lambda from the solution's sweep

The windows are those an estimator running the reference Gauss-Newton hands over on a synthetic log
(tests/window_logs.py); each transition's whitener is rebuilt from the log-variances at the estimate it was frozen at,
the newest state of the window that solved before it was created.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

import differences  # noqa: E402
from legged_estimation.differentiable import bloesch_model as jbm  # noqa: E402
from legged_estimation.differentiable import bloesch_window as jbw  # noqa: E402
from legged_estimation.differentiable import hartley_model as jhm  # noqa: E402
from legged_estimation.differentiable import hartley_window as jhw  # noqa: E402
from legged_estimation.differentiable import params  # noqa: E402
from legged_estimation.differentiable import window as jw  # noqa: E402
from legged_estimation.inference.policies import Converged  # noqa: E402
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions  # noqa: E402
from legged_estimation.models.bloesch.process import Q_body, foot_densities  # noqa: E402
from legged_estimation.models.hartley.process import transition_matrices  # noqa: E402
from legged_estimation.models.sensors import kinematic_covariance  # noqa: E402
from legged_estimation.problems.bloesch.factors import Kinematic, Transition  # noqa: E402
from legged_estimation.problems.whitening import whitener  # noqa: E402
from window_logs import BLOESCH, HARTLEY, bloesch_windows, hartley_windows  # noqa: E402

pytestmark = pytest.mark.jax

REFERENCE = Converged(1e-12, 1e-8, 50, False, 1e-3)
HORIZON = 5


def _stack(states: list) -> jbm.State:
    return jax.tree_util.tree_map(lambda *a: jnp.stack(a), *[jbm.from_numpy(x) for x in states])


def _embed(W: np.ndarray, legs: tuple[int, ...], m: int) -> np.ndarray:
    rows = [3 * i + r for i in legs for r in range(3)]
    out = np.zeros((3 * m, 3 * m))
    out[np.ix_(rows, rows)] = W
    return out


def _bloesch_case(index: int) -> dict:
    """
    A full window of the log, with what rebuilds its whiteners from the log-variances.
    """
    windows, log = bloesch_windows(horizon=HORIZON)
    win = windows[index]
    s = index - HORIZON
    biases = [windows[s + j + 1].nodes[-2] for j in range(HORIZON)]
    return {"window": win, "log": log, "first": s, "biases": biases}


def _numpy_window(case: dict, theta: np.ndarray) -> object:
    """
    The numpy window with every whitener rebuilt from the log-variances; its arrival as recorded.
    """
    win, log, s = case["window"], case["log"], case["first"]
    imu, slip, kin = params.noise_values("bloesch", theta, log.slip)
    inp = log.inputs
    trans = tuple(Transition(t.a, t.w, t.dt, whitener(Q_body(b, t.w, t.dt, imu, foot_densities(inp.stance[s + j],
                                                                                                 slip))))
                  for j, (t, b) in enumerate(zip(win.trans, case["biases"], strict=True)))
    kins = []
    for j, f in enumerate(win.kin):
        if f is None:
            kins.append(None)
        else:
            J = inp.J[s + j][list(f.legs)]
            kins.append(Kinematic(f.y, f.legs, whitener(kinematic_covariance(J, kin))))
    return replace(win, trans=trans, kin=tuple(kins))


def _jax_window(case: dict, theta: jnp.ndarray) -> jbw.Window:
    """
    The JAX window with its whiteners from the log-variances, traced.
    """
    win, log, s = case["window"], case["log"], case["first"]
    inp = log.inputs
    v = params.noise("bloesch", theta)
    m = win.nodes[0].m
    Wf = jnp.stack([jbw.transition_whitener(jbm.from_numpy(b), jnp.asarray(t.w), t.dt, v,
                                            jnp.asarray(inp.stance[s + j]))
                    for j, (t, b) in enumerate(zip(win.trans, case["biases"], strict=True))])
    Wy = []
    for j, f in enumerate(win.kin):
        J = inp.J[s + j].reshape(3 * m, -1)
        use = np.zeros(m, dtype=bool)
        if f is not None:
            use[list(f.legs)] = True
        Wy.append(jbw.kinematic_whitener(jnp.asarray(J @ J.T), jnp.asarray(use), v))
    a = win.arrival
    return jbw.Window(_stack(list(win.nodes)), jnp.asarray(np.stack([t.a for t in win.trans])),
                      jnp.asarray(np.stack([t.w for t in win.trans])), jnp.asarray([t.dt for t in win.trans]), Wf,
                      jnp.asarray(np.stack([f.y if f is not None else np.zeros((m, 3)) for f in win.kin])),
                      jnp.stack(Wy), jbm.from_numpy(a.anchor), jnp.asarray(a.W0), jnp.asarray(a.c0))


def _flat_nodes(nodes) -> np.ndarray:
    if hasattr(nodes, "R"):
        n = nodes.p.shape[0]
        return jnp.concatenate([nodes.p, nodes.v, nodes.R.reshape(n, 9), nodes.feet.reshape(n, -1), nodes.b_a,
                                nodes.b_w], axis=1).reshape(-1)
    return np.concatenate([np.concatenate([x.p, x.v, x.R_WB.ravel(), x.feet.ravel(), x.b_a, x.b_w]) for x in nodes])


@pytest.mark.parametrize("index", [12, 40])
def test_bloesch_window_whiteners_and_solution_are_the_reference(index):
    case = _bloesch_case(index)
    theta = params.theta_from_noise("bloesch", case["log"].imu, case["log"].slip, case["log"].kinematics)
    win = _numpy_window(case, theta)
    for t, u in zip(win.trans, case["window"].trans, strict=True):  # the rebuilt whiteners are the frozen ones
        np.testing.assert_allclose(t.W.T @ t.W, u.W.T @ u.W, rtol=1e-10, atol=1e-10 * np.abs(u.W.T @ u.W).max())
    jwin = _jax_window(case, jnp.asarray(theta))
    fam = jbw.family("invariant")
    out = jw.solve(fam, jwin, jw.policy_of(BLOESCH))
    ref = ReferenceGN().solve(win, ReferenceOptions(BLOESCH))
    assert int(out.status) == jw.CONVERGED and ref.status == "converged"
    assert int(out.steps) == ref.iterations
    np.testing.assert_allclose(np.asarray(_flat_nodes(out.window.nodes)), _flat_nodes(ref.problem.nodes),
                               rtol=0.0, atol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("index", [12, 40])
def test_bloesch_window_derivatives_by_three_routes_and_central_differences(index):
    case = _bloesch_case(index)
    theta = params.theta_from_noise("bloesch", case["log"].imu, case["log"].slip, case["log"].kinematics)
    fam = jbw.family("invariant")
    policy = jw.policy_of(REFERENCE)

    def unrolled(th: jnp.ndarray) -> jnp.ndarray:
        return _flat_nodes(jw.solve(fam, _jax_window(case, th), policy).window.nodes)

    def implicit(method: str):
        solved = jw.implicit_solve(fam, policy, method)
        return lambda th: _flat_nodes(solved(_jax_window(case, th)).nodes)

    th = jnp.asarray(theta)
    B = np.asarray(jax.jacfwd(unrolled)(th))
    A1 = np.asarray(jax.jacfwd(implicit("direct"))(th))
    A2 = np.asarray(jax.jacfwd(implicit("iterative"))(th))
    # per parameter, relative to its largest entry, floored at 1e-12 of the largest of all
    scale = np.maximum(np.max(np.abs(A2), axis=0), 1e-12 * np.max(np.abs(A2)))
    assert np.max(np.abs(A1 - A2) / scale) < 1e-10, np.max(np.abs(A1 - A2) / scale)
    assert np.max(np.abs(B - A2) / scale) < 1e-9, np.max(np.abs(B - A2) / scale)

    def numpy_run(t: np.ndarray) -> np.ndarray:
        return _flat_nodes(ReferenceGN().solve(_numpy_window(case, t), ReferenceOptions(REFERENCE)).problem.nodes)

    value = numpy_run(theta)
    for i, name in enumerate(params.NAMES["bloesch"]):
        fd = differences.derivative(numpy_run, theta, i)
        err, bound = differences.check(A2[:, i], fd, value, 1e-7)
        assert err <= bound, (name, err, bound)


def _slot_index(legs: tuple[int, ...], M: int) -> list[int]:
    """
    The slot coordinate of each coordinate of a state's increment whose contacts are legs, in column order.
    """
    m = len(legs)
    return [*range(9), *[9 + 3 * leg + r for leg in legs for r in range(3)], *range(9 + 3 * M, 15 + 3 * M)][:15 + 3 * m]


def _hartley_case(index: int) -> dict:
    windows, log = hartley_windows(horizon=HORIZON)
    win = windows[index]
    s = index - HORIZON
    biases = [windows[s + j + 1].nodes[-2] for j in range(HORIZON)]
    return {"window": win, "log": log, "first": s, "biases": biases, "M": log.inputs.y.shape[1]}


def _hartley_numpy_window(case: dict, theta: np.ndarray) -> object:
    win, log, s = case["window"], case["log"], case["first"]
    imu, slip, kin = params.noise_values("hartley", theta, log.slip)
    inp = log.inputs
    trans = []
    for t, b in zip(win.trans, case["biases"], strict=True):
        _, QL = transition_matrices(t.w - b.b_w, t.a - b.b_a, t.dt, imu, slip, len(t.legs))
        trans.append(replace(t, W=whitener(QL)))
    kins = []
    for j, f in enumerate(win.kin):
        if f is None or not f.legs:
            kins.append(f)
        else:
            kins.append(replace(f, W=whitener(kinematic_covariance(inp.J[s + j][list(f.legs)], kin))))
    return replace(win, trans=tuple(trans), kin=tuple(kins))


def _hartley_jax_window(case: dict, theta: jnp.ndarray) -> jhw.Window:
    win, log, s, M = case["window"], case["log"], case["first"], case["M"]
    inp = log.inputs
    v = params.noise("hartley", theta)
    nodes = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *[jhm.from_numpy(x, M) for x in win.nodes])
    active = jnp.asarray(np.stack([np.isin(np.arange(M), x.legs) for x in win.nodes]))
    kept = np.stack([np.isin(np.arange(M), t.legs) for t in win.trans])
    Wf = jnp.stack([jhw.transition_whitener(jhm.from_numpy(b, M), jnp.asarray(t.a), jnp.asarray(t.w), t.dt, v,
                                            jnp.asarray(k))
                    for t, b, k in zip(win.trans, case["biases"], kept, strict=True)])
    Wy, ys = [], []
    for j, f in enumerate(win.kin):
        J = inp.J[s + j].reshape(3 * M, -1)
        measured = np.zeros(M, dtype=bool)
        if f is not None:
            measured[list(f.legs)] = True
        Wy.append(jhw.kinematic_whitener(jnp.asarray(J @ J.T), jnp.asarray(measured), v))
        ys.append(inp.y[s + j])
    a = win.arrival
    d = 15 + 3 * M
    cols = np.array(_slot_index(a.anchor.legs, M))[a.S0]
    W0 = np.zeros((d, d))
    W0[: len(a.c0), cols] = a.W0
    c0 = np.zeros(d)
    c0[: len(a.c0)] = a.c0
    S0 = np.zeros(d, dtype=bool)
    S0[cols] = True
    return jhw.Window(nodes, active, jnp.asarray(np.stack([t.a for t in win.trans])),
                      jnp.asarray(np.stack([t.w for t in win.trans])), jnp.asarray([t.dt for t in win.trans]),
                      jnp.asarray(kept), Wf, jnp.asarray(np.stack(ys)), jnp.stack(Wy), jhm.from_numpy(a.anchor, M),
                      jnp.asarray(S0), jnp.asarray(W0), jnp.asarray(c0))


def _hartley_flat(nodes: object, legs: list[tuple[int, ...]], M: int) -> np.ndarray:
    """
    The entries of a window's states that exist: the base, the biases and each node's contacts.
    """
    out = []
    for j, ls in enumerate(legs):
        if hasattr(nodes, "R"):
            feet = nodes.feet[j][jnp.asarray(ls, dtype=int)] if ls else jnp.zeros((0, 3))
            out.append(jnp.concatenate([nodes.R[j].reshape(-1), nodes.v[j], nodes.p[j], feet.reshape(-1),
                                        nodes.b_w[j], nodes.b_a[j]]))
        else:
            x = nodes[j]
            feet = np.stack([x.feet[x.column(leg)] for leg in ls]) if ls else np.zeros((0, 3))
            out.append(np.concatenate([x.R_WB.ravel(), x.v, x.p, feet.ravel(), x.b_w, x.b_a]))
    return jnp.concatenate(out) if hasattr(nodes, "R") else np.concatenate(out)


@pytest.mark.parametrize("index", [9, 30, 60])
def test_hartley_window_whiteners_and_solution_are_the_reference(index):
    case = _hartley_case(index)
    log = case["log"]
    theta = params.theta_from_noise("hartley", log.imu, log.slip, log.kinematics)
    win = _hartley_numpy_window(case, theta)
    for t, u in zip(win.trans, case["window"].trans, strict=True):
        np.testing.assert_allclose(t.W.T @ t.W, u.W.T @ u.W, rtol=1e-10, atol=1e-10 * np.abs(u.W.T @ u.W).max())
    out = jw.solve(jhw.FAMILY, _hartley_jax_window(case, jnp.asarray(theta)), jw.policy_of(HARTLEY))
    ref = ReferenceGN().solve(win, ReferenceOptions(HARTLEY))
    assert int(out.status) == jw.CONVERGED and ref.status == "converged"
    assert int(out.steps) == ref.iterations
    legs = [x.legs for x in ref.problem.nodes]
    np.testing.assert_allclose(np.asarray(_hartley_flat(out.window.nodes, legs, case["M"])),
                               _hartley_flat(ref.problem.nodes, legs, case["M"]), rtol=0.0, atol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("index", [9, 30])
def test_hartley_window_derivatives_by_three_routes_and_central_differences(index):
    case = _hartley_case(index)
    log, M = case["log"], case["M"]
    theta = params.theta_from_noise("hartley", log.imu, log.slip, log.kinematics)
    legs = [x.legs for x in case["window"].nodes]
    policy = jw.policy_of(REFERENCE)

    def unrolled(th: jnp.ndarray) -> jnp.ndarray:
        return _hartley_flat(jw.solve(jhw.FAMILY, _hartley_jax_window(case, th), policy).window.nodes, legs, M)

    def implicit(method: str):
        solved = jw.implicit_solve(jhw.FAMILY, policy, method)
        return lambda th: _hartley_flat(solved(_hartley_jax_window(case, th)).nodes, legs, M)

    th = jnp.asarray(theta)
    B = np.asarray(jax.jacfwd(unrolled)(th))
    A1 = np.asarray(jax.jacfwd(implicit("direct"))(th))
    A2 = np.asarray(jax.jacfwd(implicit("iterative"))(th))
    scale = np.maximum(np.max(np.abs(A2), axis=0), 1e-12 * np.max(np.abs(A2)))
    assert np.max(np.abs(A1 - A2) / scale) < 1e-10, np.max(np.abs(A1 - A2) / scale)
    assert np.max(np.abs(B - A2) / scale) < 1e-9, np.max(np.abs(B - A2) / scale)

    def numpy_run(t: np.ndarray) -> np.ndarray:
        sol = ReferenceGN().solve(_hartley_numpy_window(case, t), ReferenceOptions(REFERENCE)).problem
        assert [x.legs for x in sol.nodes] == legs
        return _hartley_flat(sol.nodes, legs, M)

    value = numpy_run(theta)
    for i, name in enumerate(params.NAMES["hartley"]):
        fd = differences.derivative(numpy_run, theta, i)
        err, bound = differences.check(A2[:, i], fd, value, 1e-7)
        assert err <= bound, (name, err, bound)
