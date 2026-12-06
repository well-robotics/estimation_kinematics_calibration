r"""
SO(3) in numpy (lie/so3.py) and in CasADi (lie/symbolic) against independent references: pinocchio's exp3, log3, Jexp3
and Jlog3, the power series summed in extended precision (tests/lie_reference.py), and CasADi's automatic
differentiation of the identities that define the Jacobians. The angles straddle every switch of either twin by 1e-9
rad; no finite differences.

    Exp(\phi + \epsilon) = Exp(\phi) Exp(J_r(\phi) \epsilon) + O(\epsilon^2) = Exp(J_l(\phi) \epsilon) Exp(\phi) +
    O(\epsilon^2) Log(Exp(\phi) Exp(\epsilon)) = \phi + J_r^{-1}(\phi) \epsilon + O(\epsilon^2)

Pinocchio's own Jacobians cancel at small angles (its Jlog3 is off by 7e-11 at 1e-3 rad), so it is the reference only
from 0.1 rad up; the series is the reference everywhere.
"""

from __future__ import annotations

import math

import casadi as ca
import numpy as np
import pinocchio as pin
import pytest

import lie_reference as ref
from legged_estimation.lie import sek3, so3
from legged_estimation.lie.symbolic import series
from legged_estimation.lie.symbolic import so3 as cso3

SWITCHES = (so3.SMALL_ANGLE, cso3.SWITCH, so3.GAMMA_SERIES_ANGLE, sek3.C_SERIES_ANGLE)
# zero, both sides of every switch, a point inside every interval between them (a moved switch shows there), large
ANGLES = (0.0, 1e-9, *[s + e for s in SWITCHES for e in (-1e-9, 1e-9)], 3e-4, 5e-3, 9e-3, 3e-2, 0.5, 1.0, 1.5, 3.0)
NEAR_PI = math.pi - 1e-5
EPS = np.finfo(float).eps
# Matrices of unit scale, compared entrywise: a few units of rounding.
TOL = 8 * EPS


def _directions(rng) -> list[np.ndarray]:
    random = rng.normal(size=(4, 3))
    return [np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), *(random / np.linalg.norm(random, axis=1)[:, None])]


def _points(rng, angles=ANGLES):
    return [(th, th * d) for th in angles for d in _directions(rng)]


def _err(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=float) - ref.as_float(b))))


def _casadi(fn, *shapes):
    """
    Wraps a symbolic map of SX arguments into a numeric function.
    """
    args = [ca.SX.sym(f"a{i}", *s) for i, s in enumerate(shapes)]
    f = ca.Function("f", args, [fn(*args)])
    return lambda *x: np.array(f(*x)).squeeze()


def test_constants_are_caekfs():
    # The switches and term counts of CAEKF's so3.py, casadi_so3.py and casadi_sek3.py, kept for equivalence.
    assert (so3.SMALL_ANGLE, so3.GAMMA_SERIES_ANGLE, so3.GAMMA_SERIES_TERMS, so3.LOG_PI_MARGIN) == (1e-4, 0.1, 10, 1e-6)
    assert (cso3.SWITCH, series.SWITCH, series.TERMS) == (1e-3, 2.0, 18)


def test_skew_and_vee(rng):
    a, b = rng.normal(size=3), rng.normal(size=3)
    assert _err(so3.skew(a) @ b, np.cross(a, b)) <= TOL
    assert np.array_equal(so3.vee(so3.skew(a)), a)
    S = rng.normal(size=(3, 3))
    assert np.allclose(so3.skew(so3.vee(S)), 0.5 * (S - S.T), rtol=0.0, atol=TOL)


def test_exp_against_pinocchio_and_the_series(rng):
    for th, phi in _points(rng, ANGLES + (NEAR_PI,)):
        R = so3.exp(phi)
        assert _err(R, pin.exp3(phi)) <= TOL, th
        assert _err(R, ref.exp_so3(phi)) <= TOL, th
        assert _err(R.T @ R, np.eye(3)) <= TOL, th


def _log_bound(th: float) -> float:
    r"""
    Log reads the axis from the skew part, of norm \sin\theta: its rounding grows like \theta/\sin\theta.
    """
    return TOL * (th / math.sin(th) if th > 0.0 else 1.0)


def test_log_inverts_exp(rng):
    for th, phi in _points(rng):
        R = so3.exp(phi)
        assert _err(so3.log(R), phi) <= _log_bound(th), th
        assert _err(so3.log(R), pin.log3(R)) <= _log_bound(th), th


def test_log_near_pi(rng):
    for d in _directions(rng):
        # sin(theta) = 1e-5 amplifies the rounding of the skew part by 1e5
        assert _err(so3.log(pin.exp3(NEAR_PI * d)), NEAR_PI * d) <= 1e-10
        with pytest.raises(ValueError, match="pi"):
            so3.log(pin.exp3((math.pi - 1e-7) * d))


@pytest.mark.parametrize("name", ["jr", "jl", "jr_inv", "jl_inv"])
def test_jacobians_against_the_series(rng, name):
    for th, phi in _points(rng):
        assert _err(getattr(so3, name)(phi), getattr(ref, name)(phi)) <= TOL, th


def test_jacobians_against_pinocchio(rng):
    for th, phi in _points(rng, [a for a in ANGLES if a >= 0.1]):
        assert _err(so3.jr(phi), pin.Jexp3(phi)) <= TOL, th
        assert _err(so3.jr_inv(phi), pin.Jlog3(pin.exp3(phi))) <= _log_bound(th), th  # Jlog3 reads the angle from R


def test_jacobian_identities(rng):
    for th, phi in _points(rng):
        assert np.array_equal(so3.jl(phi), so3.jr(-phi)), th
        assert _err(so3.jl(phi), so3.jr(phi).T) <= TOL, th
        assert _err(so3.jl_inv(phi) @ so3.jl(phi), np.eye(3)) <= TOL, th
        assert _err(so3.jr(phi) @ so3.jr_inv(phi), np.eye(3)) <= TOL, th


def test_jacobians_are_the_derivatives_of_exp_and_log(rng):
    """
    CasADi differentiates the CasADi Exp and Log; the numpy closed forms must equal the result.
    """
    phi, eps = ca.SX.sym("phi", 3), ca.SX.sym("eps", 3)
    zero = np.zeros(3)
    maps = {
        "jr": cso3.log(ca.mtimes(cso3.exp(phi).T, cso3.exp(phi + eps))),
        "jl": cso3.log(ca.mtimes(cso3.exp(phi + eps), cso3.exp(phi).T)),
        "jr_inv": cso3.log(ca.mtimes(cso3.exp(phi), cso3.exp(eps))),
        "jl_inv": cso3.log(ca.mtimes(cso3.exp(eps), cso3.exp(phi))),
    }
    jac = {k: ca.Function(k, [phi, eps], [ca.jacobian(v, eps)]) for k, v in maps.items()}
    for th, p in _points(rng, [a for a in ANGLES if a <= 3.0]):
        for k, f in jac.items():
            bound = _log_bound(th) if k.endswith("inv") else TOL  # the inverses differentiate Log at Exp(phi)
            assert _err(np.array(f(p, zero)), getattr(so3, k)(p)) <= bound, (k, th)


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_gamma_against_the_series(rng, n):
    r"""
    Below 0.1 rad the ten-term series, exact to rounding; above, the closed forms, whose cancellation costs up to
    \epsilon/\theta^n (n = 3: about 1e-13 at the switch).
    """
    for dt in (1.0, 5e-3):
        for th, phi in _points(rng, (0.0, 1e-9, 1e-4, 0.1 - 1e-9, 0.1 + 1e-9, 0.5, 1.0, 2.0, 3.0)):
            w = phi / dt
            bound = TOL * max(1.0, th**-n) if th >= so3.GAMMA_SERIES_ANGLE else TOL
            assert _err(so3.gamma(n, w, dt) / dt**n, ref.gamma(n, w, dt) / ref.LD(dt) ** n) <= bound, (n, th, dt)


def test_gamma_identities_and_domain(rng):
    for th, phi in _points(rng, (0.0, 0.05, 0.5)):
        w, dt = phi / 5e-3, 5e-3
        assert _err(so3.gamma(0, w, dt), so3.exp(phi)) <= TOL
        assert _err(so3.gamma(1, w, dt), dt * so3.jl(phi)) <= TOL * dt
    for n in (-1, 4):
        with pytest.raises(ValueError, match="n = 0..3"):
            so3.gamma(n, np.ones(3), 1.0)
        with pytest.raises(ValueError, match="n = 0..3"):
            so3.gamma(n, np.full(3, 1e-3), 1.0)


def test_casadi_twin_equals_numpy(rng):
    phi, w, dt = ca.SX.sym("phi", 3), ca.SX.sym("w", 3), ca.SX.sym("dt")
    exp = ca.Function("e", [phi], [cso3.exp(phi)])
    log = ca.Function("l", [phi], [cso3.log(cso3.exp(phi))])
    jl = ca.Function("j", [phi], [cso3.jl(phi)])
    jl_inv = ca.Function("ji", [phi], [cso3.jl_inv(phi)])
    gam = {n: ca.Function(f"g{n}", [w, dt], [cso3.gamma(n, w, dt)]) for n in (0, 1, 2)}
    for th, p in _points(rng, [a for a in ANGLES if a <= 3.0]):
        assert _err(np.array(exp(p)), so3.exp(p)) <= TOL, th
        assert _err(np.array(log(p)).ravel(), so3.log(so3.exp(p))) <= _log_bound(th), th
        assert _err(np.array(jl(p)), so3.jl(p)) <= TOL, th
        assert _err(np.array(jl_inv(p)), so3.jl_inv(p)) <= TOL, th
        for n, f in gam.items():
            bound = TOL * 5e-3**n * (max(1.0, th**-n) if th >= so3.GAMMA_SERIES_ANGLE else 1.0)
            assert _err(np.array(f(p / 5e-3, 5e-3)), so3.gamma(n, p / 5e-3, 5e-3)) <= bound, (n, th)
    with pytest.raises(ValueError, match="n = 0, 1, 2"):
        cso3.gamma(3, w, dt)


def test_casadi_maps_are_smooth_at_zero():
    """
    Values, Jacobians and Hessians at exactly zero are finite and equal those of the second-order Taylor polynomials.
    """
    phi = ca.SX.sym("phi", 3)
    K = cso3.skew(phi)
    exact = {
        "exp": (ca.vec(cso3.exp(phi)), ca.vec(ca.SX.eye(3) + K + 0.5 * ca.mtimes(K, K))),
        "log_exp": (cso3.log(cso3.exp(phi)), phi),
        "jl": (ca.vec(cso3.jl(phi)), ca.vec(ca.SX.eye(3) + 0.5 * K + ca.mtimes(K, K) / 6)),
        "jl_inv": (ca.vec(cso3.jl_inv(phi)), ca.vec(ca.SX.eye(3) - 0.5 * K + ca.mtimes(K, K) / 12)),
    }
    for name, (f, taylor) in exact.items():
        H = [ca.Function("h", [phi], [ca.hessian(f[i], phi)[0]])(np.zeros(3)) for i in range(f.shape[0])]
        Ht = [ca.Function("h", [phi], [ca.hessian(taylor[i], phi)[0]])(np.zeros(3)) for i in range(f.shape[0])]
        J = ca.Function("j", [phi], [ca.jacobian(f, phi)])(np.zeros(3))
        Jt = ca.Function("j", [phi], [ca.jacobian(taylor, phi)])(np.zeros(3))
        assert np.all(np.isfinite(np.array(J))) and _err(np.array(J), np.array(Jt)) <= TOL, name
        for h, ht in zip(H, Ht):
            assert np.all(np.isfinite(np.array(h))) and _err(np.array(h), np.array(ht)) <= TOL, name


def test_casadi_log_domain_near_pi():
    """
    The documented limit of the CasADi Log: within 1e-3 of pi its series branch returns about pi - theta.
    """
    log = _casadi(lambda p: cso3.log(cso3.exp(p)), (3, 1))
    d = np.array([1.0, 2.0, 2.0]) / 3.0
    assert np.linalg.norm(log((math.pi - 1e-4) * d)) < 2e-4
    assert _err(log((math.pi - 2e-3) * d), (math.pi - 2e-3) * d) <= 1e-12


@pytest.mark.parametrize("name", ["g1", "g2", "g3", "g4", "beta", "c3"])
def test_series_coefficients_on_both_sides_of_the_switch(name):
    r"""
    Each coefficient, its first and its second derivative in \theta^2, against the series in extended precision: the
    eighteen-term series below 2 rad and the closed form above (evaluated at a safe dummy angle in the series branch).
    """
    coefficients = {"g1": ref.g_coefficients(1), "g2": ref.g_coefficients(2), "g3": ref.g_coefficients(3),
                    "g4": ref.g_coefficients(4), "beta": ref.beta_coefficients(), "c3": ref.c3_coefficients()}[name]
    t = ca.SX.sym("t")
    f = {"beta": series.beta, "c3": series.c3}.get(name) or (lambda th2: series.g(int(name[1]), th2))
    value = f(t)
    fn = ca.Function("f", [t], [value, ca.jacobian(value, t), ca.hessian(value, t)[0]])
    for th in (0.0, 1e-9, 1e-3, 0.5, 1.0, 2.0 - 1e-9, 2.0 + 1e-9, 2.5, 3.0):
        got = [float(v) for v in fn(th * th)]
        for d in range(3):
            want = float(ref.scalar_series(coefficients, th * th, d))
            assert abs(got[d] - want) <= 16 * EPS * max(1.0, abs(want)), (name, th, d, got[d], want)


def test_the_pages_prescriptions_lose_digits():
    r"""
    The prescriptions these maps do not follow lose digits (docs/contact_aided_ekf.md, Section 9): at \theta = 1e-2,
    three or four series terms leave about 4e-10 in \Gamma_0 and the closed form of \Gamma_3 about 1e-10, where the
    ten-term series is exact to rounding; reading the angle with arccos returns 0 at 1e-8 rad, where atan2 is exact.
    """
    phi = 1e-2 * np.array([1.0, 2.0, 2.0]) / 3.0
    K = so3.skew(phi)

    def truncated(n: int, terms: int) -> np.ndarray:
        return sum(np.linalg.matrix_power(K, m) / math.factorial(m + n) for m in range(terms))

    th = 1e-2
    U = K / th
    closed_3 = np.eye(3) / 6 + (0.5 * th**2 + math.cos(th) - 1) / th**3 * U + (th**3 / 6 - th
                                                                               + math.sin(th)) / th**3 * U @ U
    assert _err(truncated(0, 4), ref.gamma(0, phi, 1.0)) > 1e-10
    assert _err(closed_3, ref.gamma(3, phi, 1.0)) > 1e-11
    for n in range(4):
        assert _err(so3.gamma(n, phi, 1.0), ref.gamma(n, phi, 1.0)) <= TOL
    R = ref.as_float(ref.exp_so3(np.array([1e-8, 0.0, 0.0])))
    assert math.acos(min(1.0, 0.5 * (np.trace(R) - 1.0))) == 0.0
    assert _err(so3.log(R), [1e-8, 0.0, 0.0]) <= TOL * 1e-8


def test_if_else_masks_the_unselected_branch():
    r"""
    Why the dummy angle of the CasADi maps is only a precaution: a closed form evaluated at the true angle, 0/0 at zero,
    leaves the value, the Jacobian and the Hessian of the selected series finite (CasADi 3.7.2, SX).
    """
    phi = ca.SX.sym("phi", 3)
    th2 = ca.dot(phi, phi)
    th = ca.sqrt(th2)
    a = ca.if_else(th2 < cso3.SWITCH**2, 1 - th2 / 6, ca.sin(th) / th)
    out = ca.Function("a", [phi], [a, ca.jacobian(a, phi), ca.hessian(a, phi)[0]])(np.zeros(3))
    assert all(np.all(np.isfinite(np.array(v))) for v in out)
    assert float(out[0]) == 1.0 and not np.array(out[1]).any()


def test_project_is_the_nearest_rotation(rng):
    """
    A drifted rotation against the nearest rotation in the Frobenius norm, a reflection, and a rotation that stays.
    """
    R = so3.exp(rng.normal(size=3))
    drifted = R + 1e-6 * rng.normal(size=(3, 3))
    P = so3.project(drifted)
    assert np.max(np.abs(P.T @ P - np.eye(3))) < 1e-14 and np.linalg.det(P) == pytest.approx(1.0, abs=1e-14)
    for _ in range(200):
        other = so3.exp(1e-5 * rng.normal(size=3)) @ P
        assert np.linalg.norm(drifted - P) <= np.linalg.norm(drifted - other)
    assert np.max(np.abs(so3.project(P) - P)) < 1e-14 and np.max(np.abs(so3.project(R) - R)) < 1e-14
    reflection = so3.project(np.diag([1.0, 1.0, -1.0]))
    assert np.linalg.det(reflection) == pytest.approx(1.0, abs=1e-14)
    assert np.max(np.abs(reflection.T @ reflection - np.eye(3))) < 1e-14
