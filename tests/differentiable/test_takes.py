r"""
The pool of runs (differentiable/takes.py), in each model: a run padded with steps that change nothing gives its own
estimates to the bit and then holds its last; a pool, the runs mapped over, gives each run's estimates to rounding; and
its residuals are each run's on its own rows, one after the other, each times its weight where one is given.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from legged_estimation.differentiable import bloesch_ekf as jbekf  # noqa: E402
from legged_estimation.differentiable import bloesch_model as jbm  # noqa: E402
from legged_estimation.differentiable import hartley_inekf as jinekf  # noqa: E402
from legged_estimation.differentiable import hartley_model as jhm  # noqa: E402
from legged_estimation.differentiable import loss as jl  # noqa: E402
from legged_estimation.differentiable import params, takes  # noqa: E402
from legged_estimation.differentiable.steps import from_inputs  # noqa: E402
from legged_estimation.simulation.bloesch import make_synthetic  # noqa: E402
from legged_estimation.simulation.hartley import make_hartley  # noqa: E402
from settings import RECENTRE_RADIUS_M  # noqa: E402

pytestmark = pytest.mark.jax
LENGTHS = ((160, 1), (90, 2))  # two runs' steps and seeds


def _runs(family: str) -> tuple[list, jnp.ndarray]:
    """
    Two runs of a model's synthetic logs, (their steps, prior, covariance), and the log-variances they were drawn with.
    """
    if family == "hartley":
        logs = [make_hartley(steps=n, seed=seed) for n, seed in LENGTHS]
        priors = [jhm.from_numpy(log.x0, log.inputs.y.shape[1]) for log in logs]
    else:
        logs = [make_synthetic(steps=n, seed=seed) for n, seed in LENGTHS]
        priors = [jbm.from_numpy(log.x0) for log in logs]
    theta = params.theta_from_noise(family, logs[0].imu, logs[0].slip, logs[0].kinematics)
    runs = [(from_inputs(log.inputs), x0, jnp.asarray(log.P0)) for log, x0 in zip(logs, priors, strict=True)]
    return runs, jnp.asarray(theta)


def _run(family: str, theta: jnp.ndarray, steps: object, x0: object, P0: jnp.ndarray) -> tuple:
    out = jinekf.run(theta, steps, x0, P0, RECENTRE_RADIUS_M, 0.0, True) if family == "hartley" else \
        jbekf.run(theta, steps, x0, P0)
    return np.asarray(out.x.v), np.asarray(out.x.R), np.asarray(out.Pr if family == "hartley" else out.P)


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_padded_run_is_the_run_and_then_holds_its_last(family):
    runs, theta = _runs(family)
    steps, x0, P0 = runs[1]
    n = int(steps.dt.shape[0])
    v, R, P = _run(family, theta, steps, x0, P0)
    pv, pR, pP = _run(family, theta, takes.pad(steps, n + 40), x0, P0)
    for own, padded in ((v, pv), (R, pR), (P, pP)):
        assert np.array_equal(padded[:n], own)
        assert np.array_equal(padded[n:], np.broadcast_to(own[-1], padded[n:].shape))


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_pool_gives_each_runs_estimates_and_residuals(family):
    runs, theta = _runs(family)
    pool = takes.stack(runs)
    assert pool.lengths == tuple(n + 1 for n, _ in LENGTHS)
    v, R = takes.run(family, theta, pool, RECENTRE_RADIUS_M)
    kernel = jnp.asarray(np.array([-1.0, 0.0, 1.0]) / 2.0)  # a central difference
    truths, rows, own = [], [], []
    for i, (steps, x0, P0) in enumerate(runs):
        n = pool.lengths[i]
        vi, Ri, _ = _run(family, theta, steps, x0, P0)
        assert np.max(np.abs(np.asarray(v[i, :n]) - vi)) <= 1e-12 * np.max(np.abs(vi))
        assert np.max(np.abs(np.asarray(R[i, :n]) - Ri)) <= 1e-12
        truth = jl.Truth(jnp.asarray(Ri[:, ::-1, ::-1].copy()), jnp.asarray(0.9 * vi), kernel)  # any truth
        r = jl.Rows(np.arange(1, n - 1), np.arange(n), np.arange(10))
        truths.append(truth)
        rows.append(r)
        own.append(np.asarray(jl.residuals(jnp.asarray(vi), jnp.asarray(Ri), truth, r, 0.005, 7e-3, 1.7e-3)))
    pooled = np.asarray(takes.residuals(v, R, truths, rows, pool.lengths, 0.005, 7e-3, 1.7e-3))
    joined = np.concatenate(own)
    assert pooled.shape == joined.shape
    assert np.max(np.abs(pooled - joined)) <= 1e-9 * np.max(np.abs(joined))
    weighted = np.asarray(takes.residuals(v, R, truths, rows, pool.lengths, 0.005, 7e-3, 1.7e-3, (2.0, 0.5)))
    assert np.max(np.abs(weighted - np.concatenate([2.0 * own[0], 0.5 * own[1]]))) <= 1e-9 * np.max(np.abs(joined))
