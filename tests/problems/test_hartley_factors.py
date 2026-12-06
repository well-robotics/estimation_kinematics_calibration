r"""
The factors of Hartley's window against the closed forms of docs/contact_aided_mhe.md (Hartley's transition), at points
with non-zero residuals. The window takes its Jacobians from the automatic derivative of the model's residual; here they
meet those closed forms, written out in the test:

    \partial r / \partial \delta_{j+1} = J_r^{-1}(r) Ad_{X_{j+1}}^{-1}
    \partial r / \partial \delta_j = -J_r^{-1}(r) Ad_{X_{j+1}}^{-1} \Phi_g
    \partial r / \partial \delta\theta_j = -J_l^{-1}(r) B_j

and the zero-residual identity with the filter's transition. A transition's whitener stays the one of its creation while
B follows the current bias; the kinematic Jacobian has no attitude column at any point; the arrival's Jacobian stays at
the anchor. A translation changes only what it must, and a window comes back unchanged from its arrays.
"""

from __future__ import annotations

from dataclasses import fields, replace

import casadi as ca
import numpy as np
import pytest

from hartley_oracles import Phi_explicit, bias_block_series
from legged_estimation.lie import sek3, so3
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.hartley import symbolic as hsym
from legged_estimation.models.hartley.process import phi_g, propagate, transition_matrices
from legged_estimation.models.sensors import Interval, KinematicNoise
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.hartley import factors as hf
from legged_estimation.problems.hartley import window as hw
from legged_estimation.problems.whitening import whitener
from legged_estimation.simulation.layout import load_synthetic
from legged_estimation.simulation.hartley import make_hartley

CASES = [((), (), ()), ((0, 3), (0, 3), (0, 3)), ((2, 0, 1), (0, 1, 3), (0, 1)), ((0, 1, 2, 3), (3, 1), (1, 3)),
         ((1,), (1, 2, 0, 3), (1,))]
SYNTHETIC = load_synthetic()


def relative(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(np.max(np.abs(b)), 1e-300))


def magnitudes(n: int, rng) -> np.ndarray:
    return rng.uniform(1.0, 10.0, size=n) * rng.choice([-1.0, 1.0], size=n)


def random_state(legs: tuple[int, ...], rng) -> hs.State:
    m = len(legs)
    return hs.State(R_WB=so3.exp(rng.normal(size=3)), v=magnitudes(3, rng), p=magnitudes(3, rng),
                    feet=magnitudes(3 * m, rng).reshape(m, 3), legs=legs, b_w=0.01 * rng.normal(size=3),
                    b_a=0.1 * rng.normal(size=3))


def transition_case(legs_j, legs_j1, pi, rng):
    """
    Two states with their own contacts, the next one away from the prediction (a non-zero residual), and a transition
    over pi with an identity whitener.
    """
    x_j = random_state(legs_j, rng)
    a, w, dt = np.array([0.0, 0.0, 9.81]) + rng.normal(size=3), 2.0 * rng.normal(size=3), 0.01
    pred = propagate(projected(x_j, pi), a, w, dt)
    noisy = hs.boxplus(pred, 0.2 * rng.normal(size=15 + 3 * len(pi)))
    feet = {i: noisy.feet[noisy.column(i)] for i in pi}
    feet.update({i: magnitudes(3, rng) for i in legs_j1 if i not in pi})
    x_j1 = hs.State(noisy.R_WB, noisy.v, noisy.p, np.reshape([feet[i] for i in legs_j1], (-1, 3)), legs_j1, noisy.b_w,
                    noisy.b_a)
    return x_j, x_j1, hf.Transition(a, w, dt, pi, np.eye(15 + 3 * len(pi)))


def projected(x: hs.State, legs) -> hs.State:
    r"""
    Returns \pi x, written here: the contacts given, in that order.
    """
    return hs.State(x.R_WB, x.v, x.p, np.reshape([x.feet[x.legs.index(i)] for i in legs], (-1, 3)), tuple(legs), x.b_w,
                    x.b_a)


def closed_forms(t: hf.Transition, x_j: hs.State, x_j1: hs.State):
    """
    The residual and its Jacobians in closed form, on the coordinates of pi.
    """
    pj, pj1 = projected(x_j, t.legs), projected(x_j1, t.legs)
    F = propagate(pj, t.a, t.w, t.dt)
    r = sek3.log(*sek3.compose(*sek3.inverse(F.R_WB, F.T), pj1.R_WB, pj1.T))
    n = len(r)
    Ad_inv = sek3.adjoint(*sek3.inverse(pj1.R_WB, pj1.T))
    G1 = sek3.jr_inv(r) @ Ad_inv
    B = np.zeros((n, 6))
    B[: hs.BASE] = bias_block_series(t.w - pj.b_w, t.a - pj.b_a, t.dt)
    A0, A1 = np.zeros((n + 6, n + 6)), np.zeros((n + 6, n + 6))
    A0[:n, :n], A0[:n, n:] = -G1 @ phi_g(t.dt, len(t.legs)), -sek3.jl_inv(r) @ B
    A1[:n, :n] = G1
    A0[n:, n:], A1[n:, n:] = -np.eye(6), np.eye(6)
    return np.concatenate([r, pj1.theta - pj.theta]), A0, A1


def columns(x: hs.State, legs) -> list[int]:
    """
    Returns the coordinates of pi in an increment of x, written here: the base, each contact's three, the biases.
    """
    return [*range(9), *[9 + 3 * x.legs.index(i) + r for i in legs for r in range(3)],
            *range(9 + 3 * x.m, 15 + 3 * x.m)]


@pytest.mark.parametrize("legs_j,legs_j1,pi", CASES)
def test_transition_jacobians_against_the_pages_closed_forms(legs_j, legs_j1, pi, rng):
    x_j, x_j1, t = transition_case(legs_j, legs_j1, pi, rng)
    e, A0, A1 = hf.transition_residual(t, x_j, x_j1)
    e_c, J0, J1 = closed_forms(t, x_j, x_j1)
    assert np.linalg.norm(e[: 9 + 3 * len(pi)]) > 0.05  # away from a zero residual
    assert relative(e, e_c) < 1e-12
    cols_j, cols_j1 = columns(x_j, pi), columns(x_j1, pi)
    assert relative(A0[:, cols_j], J0) < 1e-11 and relative(A1[:, cols_j1], J1) < 1e-11
    assert not np.any(np.delete(A0, cols_j, axis=1)) and not np.any(np.delete(A1, cols_j1, axis=1))


def test_each_mistake_in_the_closed_forms_shows(rng):
    """
    J_r^{-1} dropped, Ad for Ad^{-1}, J_l^{-1} dropped on the bias block: each leaves what the window takes from AD.
    """
    x_j, x_j1, t = transition_case((0, 3), (0, 3), (0, 3), rng)
    _, A0, A1 = hf.transition_residual(t, x_j, x_j1)
    pj, pj1 = projected(x_j, t.legs), projected(x_j1, t.legs)
    F = propagate(pj, t.a, t.w, t.dt)
    r = sek3.log(*sek3.compose(*sek3.inverse(F.R_WB, F.T), pj1.R_WB, pj1.T))
    Ad_inv, Ad = sek3.adjoint(*sek3.inverse(pj1.R_WB, pj1.T)), sek3.adjoint(pj1.R_WB, pj1.T)
    assert relative(Ad_inv, A1[:15, :15]) > 1e-3
    assert relative(sek3.jr_inv(r) @ Ad, A1[:15, :15]) > 1e-3
    full_B = np.vstack([bias_block_series(t.w - pj.b_w, t.a - pj.b_a, t.dt), np.zeros((6, 6))])
    assert relative(-full_B, A0[:15, 15:]) > 1e-3


def test_a_transition_keeps_its_whitener_and_takes_b_at_the_current_bias(rng):
    r"""
    docs/contact_aided_mhe.md, Hartley's transition: Q^L is evaluated once, when the factor is created; B_j at the
    current iterate.
    """
    x_j, x_j1, t0 = transition_case((2, 0, 1), (0, 1, 3), (0, 1), rng)
    interval = Interval(t0.a, t0.w, t0.dt, np.ones(4, dtype=bool))
    t = hf.transition_factor(x_j, t0.legs, interval, SYNTHETIC.hartley_imu, SYNTHETIC.hartley_slip)
    W_created = t.W.copy()
    d = np.zeros(hs.dim(x_j.m))
    d[-6:] = np.concatenate([0.05 * rng.normal(size=3), 0.5 * rng.normal(size=3)])
    moved = hs.boxplus(x_j, d)
    e, A0, A1 = hf.transition_residual(t, moved, x_j1)
    e_c, J0, J1 = closed_forms(t, moved, x_j1)
    assert np.array_equal(t.W, W_created)
    _, QL = transition_matrices(t0.w - x_j.b_w, t0.a - x_j.b_a, t0.dt, SYNTHETIC.hartley_imu, SYNTHETIC.hartley_slip,
                                len(t0.legs))
    assert np.array_equal(W_created, whitener(QL))
    assert relative(e, W_created @ e_c) < 1e-12
    assert relative(A0[:, columns(moved, t.legs)], W_created @ J0) < 1e-11
    assert relative(A1[:, columns(x_j1, t.legs)], W_created @ J1) < 1e-11
    again = hf.transition_factor(moved, t0.legs, interval, SYNTHETIC.hartley_imu, SYNTHETIC.hartley_slip)
    assert relative(again.W, W_created) > 1e-6  # the bias changes Q^L: a whitener refreshed at the iterate would show
    _, A0_start, _ = hf.transition_residual(t, x_j, x_j1)
    assert relative(A0[:, -6:], A0_start[:, -6:]) > 1e-6  # and B follows it


def test_the_zero_residual_identity_is_the_filters_transition(rng):
    r"""
    At a zero residual Ad_{\pi X_{j+1}} times the rows of r_j gives [-\Phi_g, -Ad B_j | I]: the invariant EKF's
    transition in world coordinates (docs/contact_aided_mhe.md, Hartley's transition).
    """
    x_j = random_state((1, 2), rng)
    a, w, dt = np.array([0.0, 0.0, 9.81]) + rng.normal(size=3), rng.normal(size=3), 0.005
    x_j1 = propagate(x_j, a, w, dt)
    e, A0, A1 = hf.transition_residual(hf.Transition(a, w, dt, (1, 2), np.eye(21)), x_j, x_j1)
    assert np.max(np.abs(e)) < 1e-13
    Ad = hs.adjoint(x_j1)
    B = np.vstack([bias_block_series(w - x_j.b_w, a - x_j.b_a, dt), np.zeros((6, 6))])
    assert relative(Ad @ A0[:15, :15], -phi_g(dt, 2)) < 1e-13
    assert relative(Ad @ A0[:15, 15:], -Ad @ B) < 1e-13
    assert relative(Ad @ A1[:15, :15], np.eye(15)) < 1e-13
    Phi = Phi_explicit(x_j, x_j1, w - x_j.b_w, a - x_j.b_a, dt)
    assert relative(-Ad @ A0[:15, 15:], Phi[:15, 15:]) < 1e-12


def _kinematic_ad(m: int, column: int) -> ca.Function:
    xb, d, y = ca.SX.sym("xb", 21 + 3 * m), ca.SX.sym("d", 15 + 3 * m), ca.SX.sym("y", 3)
    x = hsym.boxplus(hsym.unpack(xb, m), d)
    e = y - ca.mtimes(x.R_WB.T, x.feet[column] - x.p)
    return ca.Function("kin", [xb, d, y], [e, ca.jacobian(e, d)])


def test_the_kinematic_jacobian_has_no_attitude_column_at_any_point(rng):
    x = random_state((3, 0, 2), rng)
    y = np.zeros((4, 3))
    y[[0, 2, 3]] = magnitudes(9, rng).reshape(3, 3)
    e, J = hf.kinematic_residual(hf.Kinematic(y, (0, 3), np.eye(6)), x)
    for r, leg in enumerate((0, 3)):
        e_ad, J_ad = (np.array(v) for v in _kinematic_ad(3, x.column(leg))(x.pack(), np.zeros(24), y[leg]))
        assert relative(e[3 * r : 3 * r + 3], e_ad.ravel()) < 1e-13
        assert relative(J[3 * r : 3 * r + 3], J_ad) < 1e-13
        assert not np.any(J[3 * r : 3 * r + 3, hs.R_])
    bad = J.copy()
    bad[:3, hs.R_] = so3.skew(e[:3])  # the Bloesch form's attitude column
    assert relative(bad[:3], np.array(_kinematic_ad(3, x.column(0))(x.pack(), np.zeros(24), y[0])[1])) > 1e-3


def test_the_kinematic_residuals_are_whitened_jointly(rng):
    """
    One whitener over the stacked contacts: a correlated noise reaches the rows of both, and |e|^2 is the Mahalanobis
    distance.
    """
    x = random_state((0, 1), rng)
    y = magnitudes(12, rng).reshape(4, 3)
    n = 4
    J = rng.normal(size=(4, 3, n))
    J[2:] = 0.0
    noise = KinematicNoise(sigma2_q=1e-2, sigma2_kin=np.array([1e-3, 2e-3, 3e-3]))
    f = hf.kinematic_factor(y, J, [0, 1], noise)
    e, _ = hf.kinematic_residual(f, x)
    raw, _ = hf.kinematic_residual(hf.Kinematic(y, (0, 1), np.eye(6)), x)
    Sigma = 1e-2 * np.vstack([J[0], J[1]]) @ np.vstack([J[0], J[1]]).T + np.diag(np.tile([1e-3, 2e-3, 3e-3], 2))
    assert np.any(Sigma[:3, 3:])
    assert e @ e == pytest.approx(raw @ np.linalg.solve(Sigma, raw), rel=1e-11)
    per_contact = sum(raw[i : i + 3] @ np.linalg.solve(Sigma[i : i + 3, i : i + 3], raw[i : i + 3]) for i in (0, 3))
    assert abs(e @ e - per_contact) > 1e-6 * e @ e


def _arrival_ad(m: int) -> ca.Function:
    xb, d, ab = ca.SX.sym("xb", 21 + 3 * m), ca.SX.sym("d", 15 + 3 * m), ca.SX.sym("ab", 21 + 3 * m)
    xi = hsym.boxminus(hsym.boxplus(hsym.unpack(xb, m), d), hsym.unpack(ab, m))
    return ca.Function("arrival", [xb, d, ab], [xi, ca.jacobian(xi, d)])


def test_the_arrival_residual_and_its_jacobian_at_the_anchor(rng):
    anchor = random_state((1, 3), rng)
    x = hs.boxplus(anchor, 0.3 * rng.normal(size=21))
    S0 = np.array([*range(9), *range(15, 21)])
    arrival = SqrtArrival(anchor, rng.normal(size=(15, 15)), S0, rng.normal(size=15))
    xi_ad, _ = (np.array(v) for v in _arrival_ad(2)(x.pack(), np.zeros(21), anchor.pack()))
    e, J = hf.arrival_residual(arrival, x)
    assert relative(e, arrival.W0 @ xi_ad.ravel()[S0] + arrival.c0) < 1e-12
    assert np.array_equal(J[:, S0], arrival.W0) and not np.any(np.delete(J, S0, axis=1))


def _short_window(linearization: str = "current", N: int = 3, k_stop: int = 12) -> hw.HartleyWindow:
    from legged_estimation.estimators.hartley_inmhe import hartley_inmhe
    from legged_estimation.estimators.moving_horizon import WindowSettings
    from legged_estimation.inference.policies import Converged
    from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions

    log = make_hartley(steps=k_stop + 1, seed=3, pattern="walk", stale_rate=0.1)
    est = hartley_inmhe(WindowSettings(N), 30.0, log.imu, log.slip, log.kinematics, ReferenceGN(),
                        ReferenceOptions(Converged(1e-10, 1e-6, 20, True, 1e-3)), linearization)
    est.start(log.x0, log.P0)
    for k in range(k_stop):
        est.step(log.inputs.step(k, 0))
    return est.window


@pytest.mark.parametrize("linearization", ["current", "step_prior"])
def test_a_translation_changes_only_what_it_must(linearization, rng):
    """
    A translation leaves every residual and every transition and kinematic Jacobian, and the arrival's residual; its
    Jacobian becomes W_0 Ad_G^{-1}, and every state moves by it.
    """
    w = _short_window(linearization)
    t = 100.0 * rng.normal(size=3)
    moved = w.translate(t)
    for a, b in zip(w.linearize(), moved.linearize(), strict=True):
        assert np.max(np.abs(b.e - a.e)) < 1e-8  # the rounding of 100 m, whitened
        if b.kind == "arrival":
            expected = a.J[0] @ hs.adjoint_translation(-t, w.nodes[0].m)
            assert relative(b.J[0], expected) < 1e-12
            assert relative(b.J[0], a.J[0]) > 1e-3
    for a, b in zip(w.nodes, moved.nodes, strict=True):
        assert np.array_equal(b.R_WB, a.R_WB) and np.array_equal(b.p, a.p + t) and np.array_equal(b.v, a.v)
    frozen = [(c, d) for f, g in zip(w.kin, moved.kin, strict=True) if f is not None for c,
              d in zip(f.frozen, g.frozen, strict=True)]
    assert bool(frozen) == (linearization == "step_prior")
    for c, d in frozen:  # the frozen point moves too: J_0 cancels a common shift, up to the rounding of a far point
        assert np.array_equal(d.x_lin.p, c.x_lin.p + t) and np.array_equal(d.J0, c.J0) and np.array_equal(d.e0, c.e0)


def test_a_step_of_the_translated_window_is_the_translated_step():
    """
    One Gauss-Newton step and one slide commute with the translation: the invariance the working frame stands on.
    """
    from legged_estimation.inference.reference_gn import factorize

    w = _short_window()
    t = np.array([300.0, -200.0, 50.0])
    w = w.retract([1e-3 * np.ones(d) for d in w.tangent_dims])
    a = w.retract(factorize(w).step()).marginalize_oldest()
    moved = w.translate(t)
    b = moved.retract(factorize(moved).step()).marginalize_oldest()
    for x, y in zip(a.nodes, b.nodes, strict=True):
        assert np.max(np.abs(hs.boxminus(hs.translate(x, t), y))) < 1e-9
    # a square root is unique only up to a rotation of its rows; c0 at the frozen transition's scale, the same rounding
    assert abs(b.arrival.c0 @ b.arrival.c0 - a.arrival.c0 @ a.arrival.c0) < 1e-7
    Ad = hs.adjoint_translation(t, a.nodes[0].m)
    assert relative(Ad.T @ (b.arrival.W0.T @ b.arrival.W0) @ Ad, a.arrival.W0.T @ a.arrival.W0) < 1e-7


@pytest.mark.parametrize("linearization", ["current", "step_prior"])
def test_a_window_comes_back_from_its_arrays(linearization):
    w = _short_window(linearization, k_stop=23)  # a contact placed inside the window
    assert any(f is not None and f.placed for f in w.kin)
    back = hw.window_from_arrays(w.to_arrays())
    assert back.kinematic_linearization == w.kinematic_linearization
    for a, b in zip(w.linearize(), back.linearize(), strict=True):
        assert a.kind == b.kind and a.nodes == b.nodes and np.array_equal(a.e, b.e)
        assert all(np.array_equal(x, y) for x, y in zip(a.J, b.J, strict=True))
    for x, y in zip(w.nodes, back.nodes, strict=True):
        assert x.legs == y.legs and np.array_equal(x.pack(), y.pack())
    assert _same_arrays(w.to_arrays(), back.to_arrays())


def _same_arrays(a, b) -> bool:
    """
    Whether two windows' raw data agree in every field, every array bit for bit.
    """

    def same(p, q) -> bool:
        if isinstance(p, np.ndarray):
            return np.array_equal(p, q)
        if isinstance(p, (list, tuple)):
            return len(p) == len(q) and all(same(u, v) for u, v in zip(p, q))
        return p == q

    return all(same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))


def test_a_frozen_contact_is_the_linear_model_of_its_step(rng):
    r"""
    step_prior: e_0 + J_0 (x \boxminus x_lin) at any point, the Jacobian J_0; a contact placed at this state stays
    exact.
    """
    x = random_state((0, 1), rng)
    y = magnitudes(12, rng).reshape(4, 3)
    frozen = hf.freeze(hf.Kinematic(y, (0, 1), np.eye(6), placed=(1,)), x)
    assert [c.leg for c in frozen.frozen] == [0]
    moved = hs.boxplus(x, 0.1 * rng.normal(size=21))
    e, J = hf.kinematic_residual(frozen, moved)
    e_exact, J_exact = hf.kinematic_residual(hf.Kinematic(y, (0, 1), np.eye(6)), moved)
    c = frozen.frozen[0]
    assert np.array_equal(e[:3], c.e0 + c.J0 @ hs.boxminus(moved, x)) and np.array_equal(J[:3], c.J0)
    assert np.array_equal(e[3:], e_exact[3:]) and np.array_equal(J[3:], J_exact[3:])
    assert relative(e[:3], e_exact[:3]) > 1e-3
    # e_0 and J_0 are the exact residual and its Jacobian at the point of the freeze, written out here
    R_BW = x.R_WB.T
    assert relative(c.e0, y[0] - R_BW @ (x.feet[x.column(0)] - x.p)) < 1e-14
    J_written = np.zeros((3, hs.dim(x.m)))
    J_written[:, hs.P_], J_written[:, hs.foot(x.column(0))] = R_BW, -R_BW
    assert relative(c.J0, J_written) < 1e-14 and c.x_lin is x


def test_the_window_refuses_what_it_cannot_be(rng):
    x = random_state((0,), rng)
    arrival = SqrtArrival(x, np.eye(18), np.arange(18), np.zeros(18))
    with pytest.raises(ValueError, match="kinematic_linearization"):
        hw.HartleyWindow((x,), arrival, kinematic_linearization="prior")
    with pytest.raises(ValueError, match="Nothing to marginalize"):
        hw.HartleyWindow((x,), arrival, kin=(None,)).marginalize_oldest()
    with pytest.raises(ValueError, match="not a cost's"):
        hw.HartleyWindow((x,), arrival, kin=(None,)).cost()
    with pytest.raises(ValueError, match="the prior holds contacts"):
        hw.first_window(x, np.eye(18))


def test_a_state_comes_back_from_its_packed_form(rng):
    x = random_state((2, 0, 3), rng)
    y = hs.State.unpack(x.pack(), x.legs)
    assert y.legs == x.legs and np.array_equal(y.pack(), x.pack())


def test_contacts_are_placed_by_their_kinematics(rng):
    x = random_state((3,), rng)
    y = magnitudes(12, rng).reshape(4, 3)
    placed = hw.add_contacts(x, y, [1, 0])
    assert placed.legs == (3, 1, 0)
    assert np.array_equal(placed.feet[0], x.feet[0])
    assert np.array_equal(placed.feet[1], x.p + x.R_WB @ y[1]) and np.array_equal(placed.feet[2], x.p + x.R_WB @ y[0])
    assert replace(placed, feet=placed.feet[[0]], legs=(3,)).m == 1
