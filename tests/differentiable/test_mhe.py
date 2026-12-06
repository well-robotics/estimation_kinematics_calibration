r"""
The moving-horizon estimators in JAX over a whole run (differentiable/mhe.py) against the numpy estimators of
estimators/ with the reference Gauss-Newton, on logs drawn from their own models (simulation/): the same newest state at
every sample, slides, contact changes and moves of the working frame included; and the total derivative of every newest
state with respect to the log-variances, carried from window to window through the arrivals, the frozen whiteners and
the warm starts, by the two routes, which must agree with each other, with the identity of the common scale and with
central differences of the numpy estimators (tests/differentiable/differences.py). The front end's slip density, on
each interval and contact, reaches the twins' windows as it does the numpy estimators'.

    every covariance, P0 included, times s:   every window's solution unchanged
    \sum_i dx_k/d\theta_i + dx_k/d\log s_0 = 0
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import differences  # noqa: E402
from legged_estimation.differentiable import bloesch_model as jbm  # noqa: E402
from legged_estimation.differentiable import hartley_model as jhm  # noqa: E402
from legged_estimation.differentiable import mhe, params  # noqa: E402
from legged_estimation.differentiable.steps import from_inputs  # noqa: E402
from legged_estimation.estimators.bloesch_mhe import bloesch_mhe  # noqa: E402
from legged_estimation.estimators.hartley_inmhe import hartley_inmhe  # noqa: E402
from legged_estimation.estimators.moving_horizon import WindowSettings  # noqa: E402
from legged_estimation.inference.policies import Converged  # noqa: E402
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions  # noqa: E402
from legged_estimation.simulation.bloesch import make_synthetic  # noqa: E402
from legged_estimation.simulation.hartley import make_hartley  # noqa: E402
from window_logs import BLOESCH, HARTLEY  # noqa: E402

pytestmark = pytest.mark.jax

HORIZON = 3
REFERENCE = Converged(1e-12, 1e-8, 50, False, 1e-3)
RADIUS = 3.0  # Hartley's working frame moves on these logs, which start 5 to 20 m from the origin
FD_STEP = 2 * differences.STEP


def _bloesch_log(steps: int) -> object:
    return make_synthetic(steps=steps, seed=3)


def _hartley_log(steps: int) -> object:
    return make_hartley(steps=steps, seed=3, pattern="walk", dropouts=1, flags=1, stale_rate=0.03)


def _numpy_newest(family: str, log: object, theta: np.ndarray, policy: object) -> list:
    imu, slip, kin = params.noise_values(family, theta, log.slip)
    settings = WindowSettings(HORIZON)
    if family == "bloesch":
        est = bloesch_mhe(settings, imu, slip, kin, ReferenceGN(), ReferenceOptions(policy))
    else:
        est = hartley_inmhe(settings, RADIUS, imu, slip, kin, ReferenceGN(), ReferenceOptions(policy), "current")
    est.start(log.x0, log.P0)
    out = []
    for k in range(log.inputs.steps):
        est.step(log.inputs.step(k, 0))
        out.append(est.newest()[0])
    return out


def _legs(family: str, x: object, M: int) -> list[int]:
    return list(range(M)) if family == "bloesch" else sorted(x.legs)


def _flat_numpy(family: str, states: list, M: int) -> np.ndarray:
    parts = []
    for x in states:
        legs = _legs(family, x, M)
        if family == "bloesch":
            parts.append(np.concatenate([x.p, x.v, x.R_WB.ravel(), x.feet.ravel(), x.b_a, x.b_w]))
        else:
            feet = np.stack([x.feet[x.column(i)] for i in legs]).ravel() if legs else np.zeros(0)
            parts.append(np.concatenate([x.R_WB.ravel(), x.v, x.p, feet, x.b_w, x.b_a]))
    return np.concatenate(parts)


def _flat_jax(family: str, x: object, ref: list, M: int, direction: int | None = None) -> np.ndarray:
    """
    The JAX run's states (direction None) or their tangents along one direction, in the order of _flat_numpy.
    """
    parts = []
    for k, xr in enumerate(ref):
        pick = (lambda a: np.asarray(a[k])) if direction is None else (lambda a: np.asarray(a[k, direction]))
        legs = _legs(family, xr, M)
        if family == "bloesch":
            parts.append(np.concatenate([pick(x.p), pick(x.v), pick(x.R).ravel(), pick(x.feet).ravel(), pick(x.b_a),
                                         pick(x.b_w)]))
        else:
            feet = pick(x.feet)[legs].ravel() if legs else np.zeros(0)
            parts.append(np.concatenate([pick(x.R).ravel(), pick(x.v), pick(x.p), feet, pick(x.b_w), pick(x.b_a)]))
    return np.concatenate(parts)


def _jax_run(family: str, log: object, theta: np.ndarray, policy: object, route: str = "implicit",
             directions: np.ndarray | None = None) -> mhe.Run:
    M = log.inputs.y.shape[1]
    x0 = jbm.from_numpy(log.x0) if family == "bloesch" else jhm.from_numpy(log.x0, M)
    return mhe.run(family, theta, from_inputs(log.inputs), x0, log.P0, HORIZON, policy, route=route, radius=RADIUS,
                   directions=directions)


def _with_a_slip_scale(log: object, seed: int = 11) -> object:
    """
    The log with a slip scale on every interval and contact, as the front end's density gives one: from 1 to 1000.
    """
    from dataclasses import replace

    shape = (log.inputs.steps - 1, len(log.inputs.contacts))
    scale = np.exp(np.random.default_rng(seed).uniform(0.0, np.log(1000.0), size=shape))
    return replace(log, inputs=replace(log.inputs, slip_scale=scale))


@pytest.mark.parametrize("scaled", [False, True], ids=["dataset_density", "slip_scale"])
@pytest.mark.parametrize("family", ["bloesch", "hartley"])
def test_the_run_equals_the_numpy_estimator(family, scaled):
    log = _bloesch_log(40) if family == "bloesch" else _hartley_log(40)
    log = _with_a_slip_scale(log) if scaled else log
    M = log.inputs.y.shape[1]
    theta = params.theta_from_noise(family, log.imu, log.slip, log.kinematics)
    policy = BLOESCH if family == "bloesch" else HARTLEY
    ref = _numpy_newest(family, log, theta, policy)
    out = _jax_run(family, log, theta, policy, route="unrolled")
    err = np.max(np.abs(_flat_jax(family, out.x, ref, M) - _flat_numpy(family, ref, M)))
    assert err < 1e-10, err
    assert np.max(out.residual_step) < 1e-8


@pytest.mark.slow
@pytest.mark.parametrize("family", ["bloesch", "hartley"])
def test_the_run_derivatives_by_two_routes_the_common_scale_and_central_differences(family):
    log = _bloesch_log(24) if family == "bloesch" else _hartley_log(24)
    M = log.inputs.y.shape[1]
    theta = params.theta_from_noise(family, log.imu, log.slip, log.kinematics)
    p = len(theta)
    ref = _numpy_newest(family, log, theta, REFERENCE)
    directions = np.eye(p + 1)
    runs = {}
    for route in ("implicit", "unrolled"):
        runs[route] = _jax_run(family, log, theta, REFERENCE, route, directions)
        mhe.release()  # each route compiles a step per window length: they need not share the memory
    A = np.stack([_flat_jax(family, runs["implicit"].dx, ref, M, i) for i in range(p + 1)], axis=1)
    B = np.stack([_flat_jax(family, runs["unrolled"].dx, ref, M, i) for i in range(p + 1)], axis=1)
    scale = np.maximum(np.max(np.abs(A), axis=0), 1e-12 * np.max(np.abs(A)))
    assert np.max(np.abs(A - B) / scale) < 1e-9, np.max(np.abs(A - B) / scale)
    # the common scale: every log-variance and the prior's together, the sum of the directions by linearity
    together = A.sum(axis=1)
    cancel = np.max(np.abs(together)) / np.max(np.abs(A[:, :p].sum(axis=1)))
    assert cancel < 1e-10, cancel

    def numpy_run(t: np.ndarray) -> np.ndarray:
        states = _numpy_newest(family, log, t, REFERENCE)
        assert [_legs(family, x, M) for x in states] == [_legs(family, x, M) for x in ref]
        return _flat_numpy(family, states, M)

    # a run's positions lie metres from the origin, and their rounding, divided by the step, is the floor of the
    # differences: twice the default step keeps it low (the truncation stays near 1e-8); the accelerometer bias's walk
    # moves 24 steps by less than that floor, so each derivative is measured against the largest of the run's
    value = numpy_run(theta)
    fds = [differences.derivative(numpy_run, theta, i, FD_STEP) for i in range(p)]
    largest = max(float(np.max(np.abs(fd))) for fd in fds)
    for i, name in enumerate(params.NAMES[family]):
        err, bound = differences.check(A[:, i], fds[i], value, 1e-7, FD_STEP, scale=largest)
        assert err <= bound, (name, err, bound, float(np.max(np.abs(fds[i]))), largest)
