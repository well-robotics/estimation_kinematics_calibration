r"""
The JAX twins of the group maps (differentiable/lie.py) against the numpy ones (lie/so3.py, lie/sek3.py), on both sides
of every switch of either; their derivatives against the identities that define the Jacobians, at and away from zero
angle, and against central differences of the numpy maps across the series' switch; the noise
parameters' round trip.

    Log(Exp(\phi) Exp(\epsilon)) = \phi + J_r^{-1}(\phi) \epsilon + O(\epsilon^2)
    Log(Exp(\epsilon) Exp(\phi)) = \phi + J_l^{-1}(\phi) \epsilon + O(\epsilon^2)
    Exp(\phi + \epsilon) = Exp(\phi) Exp(J_r(\phi) \epsilon) + O(\epsilon^2)
"""

from __future__ import annotations

import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from legged_estimation.differentiable import lie, params  # noqa: E402
from legged_estimation.lie import sek3, so3  # noqa: E402
from legged_estimation.models.sensors import ImuNoise, KinematicNoise, SlipNoise  # noqa: E402

pytestmark = pytest.mark.jax

EPS = np.finfo(float).eps
SWITCHES = (so3.SMALL_ANGLE, lie.LOG_SWITCH, so3.GAMMA_SERIES_ANGLE, lie.SWITCH)
ANGLES = (0.0, 1e-9, *[s + e for s in SWITCHES for e in (-1e-9, 1e-9)], 3e-4, 5e-3, 3e-2, 0.5, 1.0, 1.5, 2.5, 3.0)


def _directions(rng) -> list[np.ndarray]:
    random = rng.normal(size=(3, 3))
    return [np.array([1.0, 0.0, 0.0]), *(random / np.linalg.norm(random, axis=1)[:, None])]


def _close(a, b, tol: float, what: str) -> None:
    err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    assert math.isfinite(err) and err <= tol, f"{what}: {err} > {tol}"


@pytest.mark.parametrize("angle", ANGLES)
def test_the_so3_maps_are_the_numpy_ones(angle, rng):
    for u in _directions(rng):
        phi = angle * u
        _close(lie.exp(jnp.asarray(phi)), so3.exp(phi), 8 * EPS, "exp")
        _close(lie.jr(jnp.asarray(phi)), so3.jr(phi), 8 * EPS, "jr")
        _close(lie.jl(jnp.asarray(phi)), so3.jl(phi), 8 * EPS, "jl")
        _close(lie.jr_inv(jnp.asarray(phi)), so3.jr_inv(phi), 16 * EPS, "jr_inv")
        _close(lie.jl_inv(jnp.asarray(phi)), so3.jl_inv(phi), 16 * EPS, "jl_inv")
        R = so3.exp(phi)
        _close(lie.log(jnp.asarray(R)), so3.log(R), 16 * EPS * max(1.0, angle), "log")


@pytest.mark.parametrize("angle", ANGLES)
def test_gamma_is_the_numpy_one(angle, rng):
    dt = 0.005
    for u in _directions(rng):
        w = angle / dt * u
        for n in range(4):
            scale = dt**n
            _close(lie.gamma(n, jnp.asarray(w), dt) / scale, so3.gamma(n, w, dt) / scale, 600 * EPS, f"gamma {n}")


def test_the_sek3_maps_are_the_numpy_ones(rng):
    for angle in (0.0, 1e-6, 0.3, 2.5):
        for k in (2, 4):
            phi = angle * rng.normal(size=3) / math.sqrt(3)
            xi = np.concatenate([phi, rng.normal(size=3 * k)])
            R, T = sek3.exp(xi)
            Rj, Tj = lie.sek3_exp(jnp.asarray(xi))
            _close(Rj, R, 8 * EPS, "exp R")
            _close(Tj, T, 32 * EPS, "exp T")
            _close(lie.sek3_log(jnp.asarray(R), jnp.asarray(T)), sek3.log(R, T), 64 * EPS, "log")
            R2, T2 = sek3.exp(rng.normal(size=3 + 3 * k))
            for a, b in zip(lie.compose(jnp.asarray(R), jnp.asarray(T), jnp.asarray(R2), jnp.asarray(T2)),
                            sek3.compose(R, T, R2, T2), strict=True):
                _close(a, b, 16 * EPS, "compose")
            for a, b in zip(lie.inverse(jnp.asarray(R), jnp.asarray(T)), sek3.inverse(R, T), strict=True):
                _close(a, b, 16 * EPS, "inverse")
            _close(lie.adjoint(jnp.asarray(R), jnp.asarray(T)), sek3.adjoint(R, T), 16 * EPS, "adjoint")


@pytest.mark.parametrize("angle", (0.0, 1e-9, 1e-5, 3e-3, 0.4, 1.9, 2.1, 3.0))
def test_the_derivatives_are_the_jacobians(angle, rng):
    for u in _directions(rng):
        phi = jnp.asarray(angle * u)
        zero = jnp.zeros(3)
        right = jax.jacfwd(lambda e: lie.log(lie.exp(phi) @ lie.exp(e)))(zero)
        left = jax.jacfwd(lambda e: lie.log(lie.exp(e) @ lie.exp(phi)))(zero)
        _close(right, lie.jr_inv(phi), 64 * EPS, "dLog/de right")
        _close(left, lie.jl_inv(phi), 64 * EPS, "dLog/de left")
        dexp = jax.jacfwd(lambda e: lie.exp(phi + e))(zero)  # (3, 3, 3)
        expected = jnp.stack([lie.exp(phi) @ lie.skew(lie.jr(phi)[:, i]) for i in range(3)], axis=-1)
        _close(dexp, expected, 64 * EPS, "dExp")
        # Log(Exp(phi)) = phi: identity Jacobian and zero Hessian, at zero angle too
        _close(jax.jacfwd(lambda p: lie.log(lie.exp(p)))(phi), np.eye(3), 64 * EPS, "dLog Exp")
        if angle < 1.0:
            hess = jax.hessian(lambda p: lie.log(lie.exp(p))[0])(phi)
            _close(hess, np.zeros((3, 3)), 1e-12, "Hessian of Log Exp")


def test_derivatives_are_finite_at_zero_angle():
    zero = jnp.zeros(3)
    for f in (lambda p: lie.exp(p).sum(), lambda p: lie.jl(p).sum(), lambda p: lie.jr_inv(p).sum(),
              lambda p: lie.gamma(3, p, 0.01).sum(), lambda p: lie.log(lie.exp(p)).sum()):
        for d in (jax.grad(f)(zero), jax.hessian(f)(zero), jax.jacfwd(jax.hessian(f))(zero)):
            assert bool(jnp.all(jnp.isfinite(d)))


@pytest.mark.parametrize("n", range(4))
def test_gamma_derivatives_against_central_differences_across_the_switch(n, rng):
    dt = 0.01
    u = rng.normal(size=3)
    u /= np.linalg.norm(u)
    h = 1e-6
    for angle in (lie.SWITCH - 1e-3, lie.SWITCH + 1e-3, 0.05, 1e-7):
        w = angle / dt * u
        jac = np.asarray(jax.jacfwd(lambda x: lie.gamma(n, x, dt))(jnp.asarray(w)))
        for i in range(3):
            e = np.zeros(3)
            e[i] = h / dt
            fd = (so3.gamma(n, w + e, dt) - so3.gamma(n, w - e, dt)) / (2 * h / dt)
            _close(jac[:, :, i] / dt**n, fd / dt**n, 1e-8 * dt, f"dGamma_{n}/dw at {angle}")


@pytest.mark.parametrize("family", ["bloesch", "hartley"])
def test_the_parameters_round_trip(family):
    imu = ImuNoise(np.array([6.25e-3, 1.14e-2, 9.37e-3]), 3e-4, 1e-4, 1e-6)
    slip = SlipNoise(np.full(3, 1e-4) if family == "hartley" else np.array([1e-4, 2e-4, 3e-4]), np.full(3, 1e3))
    kin = KinematicNoise(1e-8, np.array([2.5e-7, 4e-8, 4e-8]))
    theta = params.theta_from_noise(family, imu, slip, kin)
    assert len(theta) == len(params.NAMES[family])
    imu2, slip2, kin2 = params.noise_values(family, theta, slip)
    for a, b in ((imu2.sigma2_a, imu.sigma2_a), (imu2.sigma2_w, imu.sigma2_w), (imu2.sigma2_ba, imu.sigma2_ba),
                 (imu2.sigma2_bw, imu.sigma2_bw), (slip2.stance, slip.stance), (slip2.swing, slip.swing),
                 (kin2.sigma2_q, kin.sigma2_q), (kin2.sigma2_kin, kin.sigma2_kin)):
        np.testing.assert_allclose(a, b, rtol=64 * EPS)  # exp(log(v)) loses |log v| units
    v = params.noise(family, jnp.asarray(theta), jnp.asarray(slip.swing))
    np.testing.assert_allclose(v.sigma2_a, imu.sigma2_a, rtol=64 * EPS)
    np.testing.assert_allclose(v.stance, slip.stance, rtol=64 * EPS)
    np.testing.assert_allclose(v.sigma2_kin, kin.sigma2_kin, rtol=64 * EPS)
    np.testing.assert_allclose(float(v.sigma2_q), kin.sigma2_q, rtol=64 * EPS)
