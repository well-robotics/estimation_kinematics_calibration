r"""
The JAX filters (differentiable/bloesch_ekf.py, hartley_inekf.py) against the numpy ones of estimators/, on logs drawn
from their own models (simulation/): the same means and covariances step by step; derivatives with respect to the
log-variances, by forward-mode automatic differentiation through the whole run, against central differences of the
numpy filters (tests/differentiable/differences.py); and the identity of the common scale, exact for every filter:

    every covariance, P0 included, times s:   x_k unchanged,  P_k times s
    \sum_i dx_k/d\theta_i + dx_k/d\log s_0 = 0        dP_k/d\log s = P_k
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

import differences  # noqa: E402
from comparisons import covariance_error, state_error  # noqa: E402
from legged_estimation.differentiable import bloesch_ekf as jekf  # noqa: E402
from legged_estimation.differentiable import bloesch_model as jbm  # noqa: E402
from legged_estimation.differentiable import hartley_inekf as jinekf  # noqa: E402
from legged_estimation.differentiable import hartley_model as jhm  # noqa: E402
from legged_estimation.differentiable import params  # noqa: E402
from legged_estimation.differentiable.steps import from_inputs  # noqa: E402
from legged_estimation.estimators.bloesch_ekf import BloeschEKF, EkfSettings  # noqa: E402
from legged_estimation.estimators.hartley_inekf import HartleyInEKF, InekfSettings  # noqa: E402
from legged_estimation.simulation.bloesch import make_synthetic  # noqa: E402
from legged_estimation.simulation.hartley import make_hartley  # noqa: E402
from settings import RECENTRE_RADIUS_M  # noqa: E402

pytestmark = pytest.mark.jax

def _bloesch_numpy(log, theta: np.ndarray, steps: int) -> list[tuple]:
    imu, slip, kin = params.noise_values("bloesch", theta, log.slip)
    f = BloeschEKF(EkfSettings(imu, slip, kin))
    f.start(log.x0, log.P0)
    out = []
    for k in range(steps):
        f.step(log.inputs.step(k, 0))
        x, P = f.newest()
        out.append((x, P.copy()))
    return out


def _flat(x) -> np.ndarray:
    """
    The numpy or JAX state's entries in one vector: p, v, R row-major, feet, b_a, b_w.
    """
    R = x.R_WB if hasattr(x, "R_WB") else x.R
    return np.concatenate([np.ravel(x.p), np.ravel(x.v), np.ravel(R), np.ravel(x.feet), np.ravel(x.b_a),
                           np.ravel(x.b_w)])


def _flat_run(states: jbm.State) -> jnp.ndarray:
    n = states.p.shape[0]
    return jnp.concatenate([states.p, states.v, states.R.reshape(n, 9), states.feet.reshape(n, -1), states.b_a,
                            states.b_w], axis=1)


def _with_a_slip_scale(log, seed: int = 11):
    shape = (log.inputs.steps - 1, len(log.inputs.contacts))
    scale = np.exp(np.random.default_rng(seed).uniform(0.0, np.log(1000.0), size=shape))
    return replace(log, inputs=replace(log.inputs, slip_scale=scale))


@pytest.mark.parametrize("scaled", [False, True], ids=["dataset_density", "slip_scale"])
def test_bloesch_ekf_equals_the_numpy_filter(scaled):
    log = make_synthetic(steps=300, seed=1)
    log = _with_a_slip_scale(log) if scaled else log
    theta = params.theta_from_noise("bloesch", log.imu, log.slip, log.kinematics)
    ref = _bloesch_numpy(log, theta, log.inputs.steps)
    out = jekf.run(jnp.asarray(theta), from_inputs(log.inputs), jbm.from_numpy(log.x0), jnp.asarray(log.P0))
    assert bool(jnp.all(out.ok))
    flat = np.asarray(_flat_run(out.x))
    worst_x = max(state_error(flat[k], _flat(x)) for k, (x, _) in enumerate(ref))
    worst_P = max(covariance_error(np.asarray(out.P[k]), P) for k, (_, P) in enumerate(ref))
    assert worst_x < 1e-10, worst_x
    assert worst_P < 1e-10, worst_P


def test_bloesch_ekf_derivatives_against_central_differences():
    steps = 80
    log = make_synthetic(steps=steps - 1, seed=2)
    theta = params.theta_from_noise("bloesch", log.imu, log.slip, log.kinematics)
    s = from_inputs(log.inputs)
    x0, P0 = jbm.from_numpy(log.x0), jnp.asarray(log.P0)

    def outputs(th: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        out = jekf.run(th, s, x0, P0)
        return _flat_run(out.x), out.P

    def numpy_run(th: np.ndarray) -> np.ndarray:
        ref = _bloesch_numpy(log, th, steps)
        return np.concatenate([np.stack([_flat(x) for x, _ in ref]).ravel(), np.stack([P for _, P in ref]).ravel()])

    dX, dP = jax.jacfwd(outputs)(jnp.asarray(theta))  # (n, 30, 16), (n, d, d, 16)
    nx = int(np.prod(dX.shape[:-1]))
    value = numpy_run(theta)
    for i, name in enumerate(params.NAMES["bloesch"]):
        fd = differences.derivative(numpy_run, theta, i)
        for ad, part, sl in ((dX, "x", slice(0, nx)), (dP, "P", slice(nx, None))):
            err, bound = differences.check(np.asarray(ad[..., i]).ravel(), fd[sl], value[sl], 1e-7)
            assert err <= bound, (name, part, err, bound)


def test_bloesch_ekf_common_scale():
    log = make_synthetic(steps=120, seed=3)
    theta = jnp.asarray(params.theta_from_noise("bloesch", log.imu, log.slip, log.kinematics))
    s = from_inputs(log.inputs)
    x0, P0 = jbm.from_numpy(log.x0), jnp.asarray(log.P0)

    def run(c_noise: jnp.ndarray, c_prior: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        out = jekf.run(theta + c_noise, s, x0, P0, log_s0=c_prior)
        return _flat_run(out.x), out.P

    (_, P), (dx_all, dP_all) = jax.jvp(lambda c: run(c, c), (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    _, (dx_noise, _) = jax.jvp(lambda c: run(c, 0.0), (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    # the noise alone moves the means; with the prior's scale added the two responses cancel, and P scales
    cancel = float(jnp.max(jnp.abs(dx_all)) / jnp.max(jnp.abs(dx_noise)))
    assert cancel < 1e-10, cancel
    rel = float(jnp.max(jnp.abs(dP_all - P)) / jnp.max(jnp.abs(P)))
    assert rel < 1e-10, rel


def _hartley_numpy(log, theta: np.ndarray, steps: int, radius: float) -> list[tuple]:
    imu, slip, kin = params.noise_values("hartley", theta, log.slip)
    f = HartleyInEKF(InekfSettings(radius, imu, slip, kin))
    f.start(log.x0, log.P0)
    out = []
    for k in range(steps):
        f.step(log.inputs.step(k, 0))
        x, P, origin = f.working()
        out.append((x, P.copy(), origin.copy()))
    return out


def _hartley_slots(x, P: np.ndarray, M: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    A numpy state and covariance (contacts in addition order) in robot-order slots: the state's flat entries, the
    covariance over every slot, and the mask of the coordinates in the state.
    """
    feet = np.zeros((M, 3))
    index = list(range(9))
    for j, leg in enumerate(x.legs):
        feet[leg] = x.feet[j]
    order = {leg: j for j, leg in enumerate(x.legs)}
    slot_rows = []
    for i in range(M):
        slot_rows += [9 + 3 * order[i] + r for r in range(3)] if i in order else [None] * 3
    index = [*range(9), *slot_rows, *range(9 + 3 * x.m, 15 + 3 * x.m)]
    keep = np.array([i is not None for i in index])
    full = np.zeros((15 + 3 * M, 15 + 3 * M))
    src = np.array([i if i is not None else 0 for i in index])
    full[np.ix_(keep, keep)] = P[np.ix_(src[keep], src[keep])]
    flat = np.concatenate([x.R_WB.ravel(), x.v, x.p, feet.ravel(), x.b_w, x.b_a])
    flat_keep = np.concatenate([np.ones(15, dtype=bool), np.repeat([i in order for i in range(M)], 3),
                                np.ones(6, dtype=bool)])
    return flat, full, (keep, flat_keep)


def _hartley_flat(out, M: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    x = out.x
    n = x.p.shape[0]
    flat = jnp.concatenate([x.R.reshape(n, 9), x.v, x.p, x.feet.reshape(n, 3 * M), x.b_w, x.b_a], axis=1)
    return flat, out.Pr


def _hartley_P(out, steps) -> jnp.ndarray:
    return jax.vmap(jhm.from_relative)(out.Pr, steps.in_state)


@pytest.mark.parametrize("radius,scaled", [(RECENTRE_RADIUS_M, False), (3.0, False), (RECENTRE_RADIUS_M, True)])
def test_hartley_inekf_equals_the_numpy_filter(radius, scaled):
    log = make_hartley(steps=300, seed=4, stale_rate=0.02, dropouts=2, flags=2)
    log = _with_a_slip_scale(log) if scaled else log
    M = log.inputs.y.shape[1]
    theta = params.theta_from_noise("hartley", log.imu, log.slip, log.kinematics)
    ref = _hartley_numpy(log, theta, log.inputs.steps, radius)
    s = from_inputs(log.inputs)
    out = jinekf.run(jnp.asarray(theta), s, jhm.from_numpy(log.x0, M), jnp.asarray(log.P0), radius)
    assert bool(jnp.all(out.ok))
    flat, _ = _hartley_flat(out, M)
    P = np.asarray(_hartley_P(out, s))
    worst_x = worst_P = 0.0
    for k, (x, Pk, origin) in enumerate(ref):
        fx, fP, (keep, fkeep) = _hartley_slots(x, Pk, M)
        assert np.array_equal(np.asarray(s.in_state[k]), np.isin(np.arange(M), x.legs))
        worst_x = max(worst_x, state_error(np.asarray(flat[k])[fkeep], fx[fkeep]),
                      state_error(np.asarray(out.origin[k]), origin))
        worst_P = max(worst_P, covariance_error(P[k][np.ix_(keep, keep)], fP[np.ix_(keep, keep)]))
    assert worst_x < 1e-10, worst_x
    assert worst_P < 1e-10, worst_P


def test_hartley_inekf_derivatives_against_central_differences():
    steps = 80
    log = make_hartley(steps=steps - 1, seed=5, stale_rate=0.02, dropouts=1, flags=1)
    M = log.inputs.y.shape[1]
    theta = params.theta_from_noise("hartley", log.imu, log.slip, log.kinematics)
    s = from_inputs(log.inputs)
    x0, P0 = jhm.from_numpy(log.x0, M), jnp.asarray(log.P0)

    def outputs(th: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        out = jinekf.run(th, s, x0, P0, RECENTRE_RADIUS_M)
        flat, _ = _hartley_flat(out, M)
        return flat, _hartley_P(out, s)

    masks = [_hartley_slots(x, P, M)[2] for x, P, _ in _hartley_numpy(log, theta, steps, RECENTRE_RADIUS_M)]

    def numpy_run(th: np.ndarray) -> np.ndarray:
        parts = []
        for (x, P, _), (keep, fkeep) in zip(_hartley_numpy(log, th, steps, RECENTRE_RADIUS_M), masks, strict=True):
            fx, fP, _ = _hartley_slots(x, P, M)
            parts.append(np.concatenate([fx[fkeep], fP[np.ix_(keep, keep)].ravel()]))
        return np.concatenate(parts)

    dX, dP = jax.jacfwd(outputs)(jnp.asarray(theta))
    value = numpy_run(theta)
    for i, name in enumerate(params.NAMES["hartley"]):
        ad = np.concatenate([np.concatenate([np.asarray(dX[k, :, i])[fkeep],
                                             np.asarray(dP[k, :, :, i])[np.ix_(keep, keep)].ravel()])
                             for k, (keep, fkeep) in enumerate(masks)])
        fd = differences.derivative(numpy_run, theta, i)
        err, bound = differences.check(ad, fd, value, 1e-7)
        assert err <= bound, (name, err, bound)


def test_hartley_inekf_common_scale():
    log = make_hartley(steps=150, seed=6, stale_rate=0.02, dropouts=1, flags=1)
    M = log.inputs.y.shape[1]
    theta = jnp.asarray(params.theta_from_noise("hartley", log.imu, log.slip, log.kinematics))
    s = from_inputs(log.inputs)
    x0, P0 = jhm.from_numpy(log.x0, M), jnp.asarray(log.P0)

    def run(c_noise: jnp.ndarray, c_prior: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        out = jinekf.run(theta + c_noise, s, x0, P0, RECENTRE_RADIUS_M, log_s0=c_prior)
        flat, _ = _hartley_flat(out, M)
        return flat, _hartley_P(out, s)

    (_, P), (dx_all, dP_all) = jax.jvp(lambda c: run(c, c), (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    _, (dx_noise, _) = jax.jvp(lambda c: run(c, 0.0), (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    cancel = float(jnp.max(jnp.abs(dx_all)) / jnp.max(jnp.abs(dx_noise)))
    assert cancel < 1e-10, cancel
    active = jax.vmap(jhm.slot_mask)(s.in_state)
    both = active[:, :, None] & active[:, None, :]
    rel = float(jnp.max(jnp.abs(jnp.where(both, dP_all - P, 0.0))) / jnp.max(jnp.abs(P)))
    assert rel < 1e-10, rel
