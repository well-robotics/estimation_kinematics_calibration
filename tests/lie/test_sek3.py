r"""
SE_k(3) in numpy (lie/sek3.py) and in CasADi (lie/symbolic/sek3.py) against independent references: pinocchio's exp6,
log6, Jexp6 and Jlog6 (SE(3), k = 1, in its (v, \omega) order), the ad-series summed in extended precision for k = 3
(tests/lie_reference.py), the group identities, and CasADi's automatic differentiation of the identities that define the
Jacobians. Columns of tens of metres, as in the 30 m working frame; no finite differences.

Pinocchio's SE(3) closed forms cancel at small angles: against the series, in this environment (pinocchio 4.1.0, columns
of 10 m, units of rounding times max(1, |rho|), 600 draws), its Jexp6 and Jlog6 are off by about 1e8 and 5e8 at 1e-3
rad and by up to about 80 and 20 at 0.1 +- 1e-9 rad (Jexp6 by about 700 at exactly 0.1); its exp6 by about 40 at 1e-3
rad. It is therefore the reference from 0.5 rad up (at most 4 there), and the series everywhere.

    Exp(\xi + \epsilon) = Exp(J_l(\xi) \epsilon) Exp(\xi) + O(\epsilon^2)
        Log(Exp(\epsilon) Exp(\xi)) = \xi + J_l^{-1}(\xi) \epsilon + O(\epsilon^2)
    X Exp(\xi) X^{-1} = Exp(Ad_X \xi)      Ad_X ad_\xi Ad_X^{-1} = ad_{Ad_X \xi}      [\xi, \eta] = ad_\xi \eta
"""

from __future__ import annotations

import math

import casadi as ca
import numpy as np
import pinocchio as pin
import pytest

import lie_reference as ref
from legged_estimation.lie import sek3, so3
from legged_estimation.lie.symbolic import sek3 as csek3

# zero, both sides of every switch, a point inside every interval between them (a moved switch shows there), large
ANGLES = (0.0, 1e-9, *[s + e for s in (so3.SMALL_ANGLE, 1e-3, 0.1, sek3.C_SERIES_ANGLE) for e in (-1e-9, 1e-9)],
          3e-4, 5e-3, 9e-3, 3e-2, 0.5, 1.0, 1.5, 3.0)
PIN_ANGLES = tuple(a for a in ANGLES if a >= 0.5)
EPS = np.finfo(float).eps
TOL = 8 * EPS
K = 3  # columns: v, p and one foot
# (phi, rho) of this package <- (v, omega) of pinocchio
SWAP = np.block([[np.zeros((3, 3)), np.eye(3)], [np.eye(3), np.zeros((3, 3))]])


def _points(rng, angles=ANGLES, k=K):
    out = []
    for th in angles:
        for _ in range(3):
            d = rng.normal(size=3)
            out.append((th, np.concatenate([th * d / np.linalg.norm(d), 10.0 * rng.normal(size=3 * k)])))
    return out


def _scale(xi) -> float:
    return max(1.0, float(np.abs(xi[3:]).max()))


def _log_factor(th: float) -> float:
    return th / math.sin(th) if th > 0.0 else 1.0


def _err(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=float) - ref.as_float(b))))


def _motion(xi) -> pin.Motion:
    return pin.Motion(xi[3:6], xi[0:3])


def test_constants_are_caekfs():
    assert (sek3.C_SERIES_ANGLE, sek3.C_SERIES_TERMS) == (2.0, 18)


def test_exp_and_log_against_pinocchio(rng):
    for th, xi in _points(rng, PIN_ANGLES + (math.pi - 1e-5,), k=1):
        R, T = sek3.exp(xi)
        M = pin.exp6(_motion(xi))
        assert _err(R, M.rotation) <= TOL and _err(T[0], M.translation) <= TOL * _scale(xi), th
        if th <= 3.0:
            v = pin.log6(M)
            bound = TOL * _scale(xi) * _log_factor(th)
            assert _err(sek3.log(R, T), np.concatenate([v.angular, v.linear])) <= bound, th
            assert _err(sek3.log(R, T), xi) <= bound, th


def test_jacobians_against_pinocchio(rng):
    for th, xi in _points(rng, PIN_ANGLES, k=1):
        assert _err(sek3.jr(xi), SWAP @ pin.Jexp6(_motion(xi)) @ SWAP) <= TOL * _scale(xi), th
        M = pin.exp6(_motion(xi))
        assert _err(sek3.jr_inv(xi), SWAP @ pin.Jlog6(M) @ SWAP) <= TOL * _scale(xi) * _log_factor(th), th


def test_columns_are_independent_se3(rng):
    """
    The k columns of SE_k(3) are k copies of SE(3) sharing the rotation: Exp and the C blocks of J_l column by column.
    """
    for th, xi in _points(rng):
        R, T = sek3.exp(xi)
        J = sek3.jl(xi)
        for i in range(K):
            one = np.concatenate([xi[:3], xi[3 + 3 * i : 6 + 3 * i]])
            if th in PIN_ANGLES:
                M = pin.exp6(_motion(one))
                assert _err(R, M.rotation) <= TOL and _err(T[i], M.translation) <= TOL * _scale(xi), th
                Jp = SWAP @ pin.Jexp6(_motion(-one)) @ SWAP  # J_l(xi) = J_r(-xi)
                assert _err(J[3 + 3 * i : 6 + 3 * i, :3], Jp[3:, :3]) <= TOL * _scale(xi), th
            assert _err(T[i], sek3.exp(one)[1][0]) <= TOL * _scale(xi), th  # (k, 3) @ (3, 3) rounds per BLAS kernel
            assert np.array_equal(J[3 + 3 * i : 6 + 3 * i, 3 + 3 * i : 6 + 3 * i], so3.jl(xi[:3]))
            others = np.delete(J[3 + 3 * i : 6 + 3 * i], np.r_[0:3, 3 + 3 * i : 6 + 3 * i], axis=1)
            assert not others.any()


@pytest.mark.parametrize("name", ["jl", "jr", "jl_inv", "jr_inv"])
def test_jacobians_against_the_ad_series(rng, name):
    for th, xi in _points(rng):
        assert _err(getattr(sek3, name)(xi), getattr(ref, name)(xi)) <= TOL * _scale(xi), (name, th)


def test_exp_against_the_series_and_log_inverts_it(rng):
    for th, xi in _points(rng):
        R, T = sek3.exp(xi)
        Rr, Tr = ref.exp_sek3(xi)
        assert _err(R, Rr) <= TOL and _err(T, Tr) <= TOL * _scale(xi), th
        assert _err(sek3.log(R, T), xi) <= TOL * _scale(xi) * _log_factor(th), th


def test_c_coefficients_on_both_sides_of_the_switch():
    coefficients = [ref.g_coefficients(3), ref.g_coefficients(4), ref.c3_coefficients()]
    for th in (0.0, 1e-9, 1e-3, 0.5, 1.0, 2.0 - 1e-9, 2.0 + 1e-9, 2.5, 3.0):
        got = sek3.c_coefficients(th)
        for c, series in zip(got, coefficients):
            want = float(ref.scalar_series(series, th * th))
            assert abs(c - want) <= 16 * EPS * abs(want), (th, c, want)


def test_jl_inv_equals_the_loop_over_c_block(rng):
    for th, xi in _points(rng):
        J = sek3.jl_inv(xi)
        Ji = so3.jl_inv(xi[:3])
        for i in range(K):
            rows = slice(3 + 3 * i, 6 + 3 * i)
            assert _err(J[rows, :3], -Ji @ sek3.c_block(xi[:3], xi[rows]) @ Ji) <= TOL * _scale(xi), th
        assert _err(J @ sek3.jl(xi), np.eye(3 + 3 * K)) <= TOL * _scale(xi), th


def test_group_identities(rng):
    for th, xi in _points(rng):
        X = sek3.exp(xi)
        Y = sek3.exp(10.0 * rng.normal(size=3 + 3 * K) * np.r_[np.full(3, 0.1), np.ones(3 * K)])
        Z = sek3.exp(rng.normal(size=3 + 3 * K))
        R, T = sek3.compose(*X, *sek3.inverse(*X))
        assert _err(R, np.eye(3)) <= TOL and _err(T, np.zeros((K, 3))) <= TOL * _scale(xi), th
        left = sek3.compose(*sek3.compose(*X, *Y), *Z)
        right = sek3.compose(*X, *sek3.compose(*Y, *Z))
        assert _err(left[0], right[0]) <= TOL and _err(left[1], right[1]) <= TOL * 100.0, th


def test_adjoint(rng):
    for th, xi in _points(rng):
        X = sek3.exp(10.0 * rng.normal(size=3 + 3 * K) * np.r_[np.full(3, 0.1), np.ones(3 * K)])
        Ad = sek3.adjoint(*X)
        lhs = sek3.compose(*sek3.compose(*X, *sek3.exp(xi)), *sek3.inverse(*X))
        rhs = sek3.exp(Ad @ xi)
        scale = _scale(Ad @ xi)
        assert _err(lhs[0], rhs[0]) <= TOL * 4 and _err(lhs[1], rhs[1]) <= TOL * 4 * scale, th
        assert _err(sek3.adjoint(*sek3.inverse(*X)) @ Ad, np.eye(3 + 3 * K)) <= TOL * scale**2, th
        lhs = ref.as_float(Ad @ ref.ad(xi).astype(float) @ np.linalg.inv(Ad))
        assert _err(lhs, ref.ad(Ad @ xi)) <= TOL * scale * _scale(xi) * 10, th


def test_bracket_is_ad(rng):
    for th, xi in _points(rng):
        eta = rng.normal(size=3 + 3 * K)
        assert _err(sek3.bracket(xi, eta), ref.ad(xi) @ eta.astype(ref.LD)) <= TOL * _scale(xi) * 4, th
        assert np.array_equal(sek3.bracket(xi, eta), -sek3.bracket(eta, xi))


def _casadi_xi():
    return ca.SX.sym("xi", 3 + 3 * K)


def test_casadi_twin_equals_numpy(rng):
    xi, eta = _casadi_xi(), ca.SX.sym("eta", 3 + 3 * K)
    R, cols = csek3.exp(xi)
    exp = ca.Function("e", [xi], [R, ca.horzcat(*cols).T])
    log = ca.Function("l", [xi], [csek3.log(R, cols)])
    Ri, ci = csek3.inverse(R, cols)
    inv = ca.Function("i", [xi], [Ri, ca.horzcat(*ci).T])
    R2, c2 = csek3.exp(eta)
    Rc, cc = csek3.compose(R, cols, R2, c2)
    comp = ca.Function("c", [xi, eta], [Rc, ca.horzcat(*cc).T])
    jl_inv = ca.Function("j", [xi], [csek3.jl_inv(xi)])
    phi, rho = ca.SX.sym("phi", 3), ca.SX.sym("rho", 3)
    c_block = ca.Function("cb", [phi, rho], [csek3.c_block(phi, rho)])
    for th, x in _points(rng):
        y = rng.normal(size=3 + 3 * K)
        s = _scale(x)
        Rn, Tn = sek3.exp(x)
        out = exp(x)
        assert _err(np.array(out[0]), Rn) <= TOL and _err(np.array(out[1]), Tn) <= TOL * s, th
        assert _err(np.array(log(x)).ravel(), sek3.log(Rn, Tn)) <= TOL * s * _log_factor(th), th
        out, want = inv(x), sek3.inverse(Rn, Tn)
        assert _err(np.array(out[0]), want[0]) <= TOL and _err(np.array(out[1]), want[1]) <= TOL * s, th
        out, want = comp(x, y), sek3.compose(Rn, Tn, *sek3.exp(y))
        assert _err(np.array(out[0]), want[0]) <= TOL and _err(np.array(out[1]), want[1]) <= TOL * s, th
        assert _err(np.array(jl_inv(x)), sek3.jl_inv(x)) <= TOL * s, th
        assert _err(np.array(c_block(x[:3], x[3:6])), sek3.c_block(x[:3], x[3:6])) <= TOL * s, th


def test_jacobians_are_the_derivatives_of_exp_and_log(rng):
    xi, eps = _casadi_xi(), ca.SX.sym("eps", 3 + 3 * K)

    def group_log(R, cols):
        return csek3.log(R, cols)

    E, E_eps = csek3.exp(xi), csek3.exp(xi + eps)
    maps = {
        "jl": group_log(*csek3.compose(*E_eps, *csek3.inverse(*E))),
        "jr": group_log(*csek3.compose(*csek3.inverse(*E), *E_eps)),
        "jl_inv": group_log(*csek3.compose(*csek3.exp(eps), *E)),
        "jr_inv": group_log(*csek3.compose(*E, *csek3.exp(eps))),
    }
    jac = {k: ca.Function(k, [xi, eps], [ca.jacobian(v, eps)]) for k, v in maps.items()}
    zero = np.zeros(3 + 3 * K)
    for th, x in _points(rng):
        for k, f in jac.items():
            bound = TOL * _scale(x) * (_log_factor(th) if k.endswith("inv") else 1.0)
            assert _err(np.array(f(x, zero)), getattr(sek3, k)(x)) <= bound, (k, th)


def test_casadi_refuses_what_numpy_refuses():
    """
    A tangent vector whose length is not 3 + 3k, and a product of two elements with different numbers of columns (a
    Hartley residual between states that carry different contacts), are errors, not a silent truncation.
    """
    with pytest.raises(ValueError, match="3 \\+ 3k"):
        csek3.exp(ca.SX.sym("xi", 8))
    with pytest.raises(ValueError, match="3 \\+ 3k"):
        csek3.jl_inv(ca.SX.sym("xi", 7))
    R = ca.SX.sym("R", 3, 3)
    with pytest.raises(ValueError):
        csek3.compose(R, [ca.SX.sym("a", 3) for _ in range(3)], R, [ca.SX.sym("b", 3) for _ in range(2)])


@pytest.mark.parametrize("k1,k2", [(1, 3), (3, 1), (0, 1), (1, 4), (2, 3)])
def test_compose_refuses_elements_with_different_columns(k1, k2):
    """
    numpy would broadcast a column or none over the others, silently; the CasADi twin refuses them too.
    """
    with pytest.raises(ValueError, match="different columns"):
        sek3.compose(np.eye(3), np.zeros((k1, 3)), np.eye(3), np.zeros((k2, 3)))
    with pytest.raises(ValueError):
        csek3.compose(ca.SX.eye(3), [ca.SX.zeros(3)] * k1, ca.SX.eye(3), [ca.SX.zeros(3)] * k2)
