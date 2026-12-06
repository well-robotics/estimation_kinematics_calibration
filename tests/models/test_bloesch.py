r"""
Bloesch's model (models/bloesch) against CasADi's exact derivatives of its own residuals and against independently
written formulas, for a biped (m = 2) and a quadruped (m = 4), with no finite differences:

- F (the paper's Eq. 44) is the Jacobian of propagate in the error coordinates, at rotation increments on both sides of
  the \Gamma switch; H is minus the Jacobian of the kinematic residual;
- the transition-residual Jacobians of docs/contact_aided_mhe.md, away from and at zero residual (-T^\top F and T^\top);
- the numpy and CasADi models give the same values; inject inverts the transition residual;
- Q_B against its table, T Q_B T^\top against the paper's printed world matrix (isotropic case), and the (p, v, b_a)
  blocks of an anisotropic \Sigma_a against the exact discretization of that subsystem;
- U: the virtual inputs carry x_k^* to x_{k+1}^*, F^* U(x_k^*) = U(x_{k+1}^*), H U = 0, the invariants' kernel is U;
- the observable error is invariant and its Jacobian exact.
"""

from __future__ import annotations

import functools

import casadi as ca
import numpy as np
import pytest
from scipy.linalg import expm, null_space

from legged_estimation.lie import so3
from legged_estimation.lie.symbolic import so3 as cso3
from legged_estimation.models.bloesch import symbolic as sym
from legged_estimation.models.bloesch.measurement import H_matrix, h
from legged_estimation.models.bloesch.process import (F_constrained, F_matrix, Q_body, Q_world, T_matrix,
                                                      foot_densities, propagate, virtual_inputs)
from legged_estimation.models.bloesch.state import (P_, TH_, UP, V_, State, U_matrix, ba, boxminus, boxplus, bw, dim,
                                                    foot, observable_basis, observable_error, observable_jacobian,
                                                    packed, tilt_basis)
from legged_estimation.models.sensors import GRAVITY_W, ImuNoise, SlipNoise

IMU = ImuNoise(sigma2_a=np.array([3e-3, 5e-3, 9e-3]), sigma2_w=1e-5, sigma2_ba=1e-4, sigma2_bw=1e-6)
SLIP = SlipNoise(stance=np.array([1e-4, 3e-4, 5e-5]), swing=np.array([1e3, 2e3, 5e2]))
ROTATIONS = (0.0, 0.003, 0.0999, 0.1001, 0.5)  # |w_hat| dt, on both sides of the Gamma switch at 0.1
MS = (2, 4)


def random_state(rng, m: int) -> State:
    return State(p=rng.normal(size=3), v=rng.normal(size=3), R_WB=so3.exp(rng.normal(size=3)),
                 feet=rng.normal(size=(m, 3)), b_a=0.1 * rng.normal(size=3), b_w=0.01 * rng.normal(size=3))


def random_imu(rng, x: State, rotation: float | None = None):
    dt = 0.005
    w = rng.normal(size=3)
    if rotation is not None:
        w = x.b_w + rotation / dt * w / np.linalg.norm(w)
    return np.array([0.0, 0.0, 9.81]) + rng.normal(size=3), w, dt


@functools.cache
def functions(m: int) -> dict[str, ca.Function]:
    n, z = dim(m), packed(m)
    xb, xb1 = ca.SX.sym("xb", z), ca.SX.sym("xb1", z)
    d, d1 = ca.SX.sym("d", n), ca.SX.sym("d1", n)
    a, w, dt, y, u = ca.SX.sym("a", 3), ca.SX.sym("w", 3), ca.SX.sym("dt"), ca.SX.sym("y", 3 * m), ca.SX.sym("u", n)
    x, x1 = sym.boxplus(sym.unpack(xb, m), d), sym.boxplus(sym.unpack(xb1, m), d1)
    step = sym.boxminus(sym.propagate(x, a, w, dt), sym.propagate(sym.unpack(xb, m), a, w, dt))
    e_t = sym.transition_residual(x, x1, a, w, dt)
    e_y = sym.kinematic_residual(x, y)
    phi = sym.invariants(x)
    return {
        "F": ca.Function("F", [xb, d, a, w, dt], [ca.jacobian(step, d)]),
        "prop": ca.Function("prop", [xb, a, w, dt], [sym.propagate(sym.unpack(xb, m), a, w, dt).pack()]),
        "trans": ca.Function("trans", [xb, xb1, d, d1, a, w, dt], [e_t, ca.jacobian(e_t, d), ca.jacobian(e_t, d1)]),
        "kin": ca.Function("kin", [xb, d, y], [e_y, ca.jacobian(e_y, d)]),
        "inject": ca.Function("inject", [xb, u, a, w, dt], [sym.inject(sym.unpack(xb, m), u, a, w, dt).pack()]),
        "invariants": ca.Function("inv", [xb, d], [phi, ca.jacobian(phi, d)]),
        "arrival": ca.Function("arr", [xb, d, xb1], [ca.jacobian(sym.orbit_difference(x, sym.unpack(xb1, m)), d)]),
        "residuals": sym.build_residuals(m),
    }


def numpy_transition(xj: State, xj1: State, a, w, dt) -> np.ndarray:
    """
    The body-frame transition residual of docs/contact_aided_mhe.md, written independently in numpy.
    """
    Rt = xj.R_WB.T
    a_hat, w_hat = a - xj.b_a, w - xj.b_w
    return np.concatenate([
        Rt @ (xj1.p - xj.p - dt * xj.v - 0.5 * dt * dt * GRAVITY_W) - 0.5 * dt * dt * a_hat,
        Rt @ (xj1.v - xj.v - dt * GRAVITY_W) - dt * a_hat,
        so3.log(so3.exp(w_hat * dt).T @ Rt @ xj1.R_WB),
        *[Rt @ (c1 - c0) for c0, c1 in zip(xj.feet, xj1.feet)],
        xj1.b_a - xj.b_a, xj1.b_w - xj.b_w,
    ])


def table_jacobians(xj: State, xj1: State, a, w, dt) -> tuple[np.ndarray, np.ndarray]:
    """
    The Jacobian table of docs/contact_aided_mhe.md (Bloesch's transition), written out.
    """
    m = xj.m
    Rt = xj.R_WB.T
    w_hat = w - xj.b_w
    dp = xj1.p - xj.p - dt * xj.v - 0.5 * dt * dt * GRAVITY_W
    dv = xj1.v - xj.v - dt * GRAVITY_W
    e_th = so3.log(so3.exp(w_hat * dt).T @ Rt @ xj1.R_WB)
    A, B = np.zeros((dim(m), dim(m))), np.zeros((dim(m), dim(m)))
    A[P_, P_], A[P_, V_], A[P_, TH_], A[P_, ba(m)] = -Rt, -dt * Rt, so3.skew(Rt @ dp), 0.5 * dt * dt * np.eye(3)
    B[P_, P_] = Rt
    A[V_, V_], A[V_, TH_], A[V_, ba(m)] = -Rt, so3.skew(Rt @ dv), dt * np.eye(3)
    B[V_, V_] = Rt
    A[TH_, TH_] = -so3.jr_inv(e_th) @ xj1.R_WB.T @ xj.R_WB
    A[TH_, bw(m)] = dt * so3.jl_inv(e_th) @ so3.jr(w_hat * dt)
    B[TH_, TH_] = so3.jr_inv(e_th)
    for i in range(m):
        f = foot(i)
        A[f, f], A[f, TH_] = -Rt, so3.skew(Rt @ (xj1.feet[i] - xj.feet[i]))
        B[f, f] = Rt
    for s in (ba(m), bw(m)):
        A[s, s], B[s, s] = -np.eye(3), np.eye(3)
    return A, B


def assert_close(a, b, rtol=1e-12):
    err = np.max(np.abs(np.asarray(a) - np.asarray(b)))
    assert err <= rtol * np.max(np.abs(b)), err


def blocks(m: int) -> list[slice]:
    return [P_, V_, TH_, *[foot(i) for i in range(m)], ba(m), bw(m)]


def blockwise_error(Q: np.ndarray, ref: np.ndarray, m: int) -> float:
    """
    The largest error of any block relative to that block's own size: the blocks of Q span about twelve orders of
    magnitude, so a global tolerance would not see the small ones. A block that is zero in the reference must be exactly
    zero.
    """
    worst = 0.0
    for b1 in blocks(m):
        for b2 in blocks(m):
            scale = np.max(np.abs(ref[b1, b2]))
            if scale > 0:
                worst = max(worst, np.max(np.abs(Q[b1, b2] - ref[b1, b2])) / scale)
            else:
                assert not np.any(Q[b1, b2]), (b1, b2)
    return worst


def van_loan(A: np.ndarray, Qc: np.ndarray, dt: float, scale: np.ndarray) -> np.ndarray:
    r"""
    \int_0^{dt} e^{A s} Q_c e^{A^\top s} ds by Van Loan's exponential, in coordinates divided by `scale` (each
    coordinate's leading-order standard deviation), so that every block keeps its relative accuracy.
    """
    n = A.shape[0]
    M = np.zeros((2 * n, 2 * n))
    A_s = A * scale[None, :] / scale[:, None]
    M[:n, :n], M[:n, n:], M[n:, n:] = -A_s, Qc / np.outer(scale, scale), A_s.T
    E = expm(M * dt)
    Q = E[n:, n:].T @ E[:n, n:] * np.outer(scale, scale)
    return 0.5 * (Q + Q.T)


@pytest.mark.parametrize("m", MS)
def test_state_round_trips(rng, m):
    x = random_state(rng, m)
    assert all(np.array_equal(a, b) for a, b in zip(State.unpack(x.pack(), m).pack(), x.pack()))
    d = 0.3 * rng.normal(size=dim(m))
    assert np.abs(boxminus(boxplus(x, d), x) - d).max() < 1e-14
    with pytest.raises(ValueError, match="entries"):
        State.unpack(x.pack(), m + 1)
    with pytest.raises(ValueError, match="contacts"):
        boxminus(x, random_state(rng, m + 1))


@pytest.mark.parametrize("m", MS)
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_F_is_the_exact_jacobian_of_propagate(rng, m, rotation):
    x = random_state(rng, m)
    a, w, dt = random_imu(rng, x, rotation)
    F = F_matrix(x, a, w, dt)
    assert_close(np.array(functions(m)["F"](x.pack(), np.zeros(dim(m)), a, w, dt)), F)


@pytest.mark.parametrize("m", MS)
def test_H_is_minus_the_kinematic_jacobian(rng, m):
    x = random_state(rng, m)
    y = rng.normal(size=3 * m)
    e, J = (np.array(v) for v in functions(m)["kin"](x.pack(), np.zeros(dim(m)), y))
    assert np.abs(e.ravel() - (y - h(x).ravel())).max() <= 1e-14
    assert np.abs(J + H_matrix(x)).max() <= 1e-14
    order = [m - 1, 0]
    rows = np.concatenate([np.arange(3 * i, 3 * i + 3) for i in order])
    assert np.array_equal(H_matrix(x, order), H_matrix(x)[rows])


@pytest.mark.parametrize("m", MS)
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_transition_table_away_from_zero_residual(rng, m, rotation):
    xj = random_state(rng, m)
    a, w, dt = random_imu(rng, xj, rotation)
    xj1 = boxplus(propagate(xj, a, w, dt), 0.1 * rng.normal(size=dim(m)))
    zero = np.zeros(dim(m))
    e, A, B = (np.array(v) for v in functions(m)["trans"](xj.pack(), xj1.pack(), zero, zero, a, w, dt))
    A_t, B_t = table_jacobians(xj, xj1, a, w, dt)
    assert np.abs(e.ravel() - numpy_transition(xj, xj1, a, w, dt)).max() <= 1e-13
    assert np.abs(A - A_t).max() <= 1e-11 and np.abs(B - B_t).max() <= 1e-11


@pytest.mark.parametrize("m", MS)
def test_transition_jacobian_at_zero_residual_is_minus_T_transpose_F(rng, m):
    xj = random_state(rng, m)
    a, w, dt = random_imu(rng, xj)
    zero = np.zeros(dim(m))
    e, A, B = (np.array(v) for v in functions(m)["trans"](xj.pack(), propagate(xj, a, w, dt).pack(), zero, zero, a,
                                                         w, dt))
    T = T_matrix(xj.R_WB, m)
    assert np.abs(e).max() < 1e-12
    assert np.abs(A + T.T @ F_matrix(xj, a, w, dt)).max() <= 1e-12
    assert np.abs(B - T.T).max() <= 1e-12


@pytest.mark.parametrize("m", MS)
def test_numpy_and_casadi_propagate_agree_and_inject_inverts_the_residual(rng, m):
    x = random_state(rng, m)
    a, w, dt = random_imu(rng, x)
    f = functions(m)
    assert np.abs(np.array(f["prop"](x.pack(), a, w, dt)).ravel() - propagate(x, a, w, dt).pack()).max() <= 1e-14
    assert np.abs(np.array(f["inject"](x.pack(), np.zeros(dim(m)), a, w, dt)).ravel()
                  - propagate(x, a, w, dt).pack()).max() <= 1e-14
    u = 0.05 * rng.normal(size=dim(m))
    x1 = State.unpack(np.array(f["inject"](x.pack(), u, a, w, dt)).ravel(), m)
    zero = np.zeros(dim(m))
    assert np.abs(np.array(f["trans"](x.pack(), x1.pack(), zero, zero, a, w, dt)[0]).ravel() - u).max() <= 1e-13


@pytest.mark.parametrize("m", MS)
def test_Q_body_blocks_against_the_table(rng, m):
    x = random_state(rng, m)
    a, w, dt = random_imu(rng, x)
    stance = np.arange(m) % 2 == 0
    Q = Q_body(x, w, dt, IMU, foot_densities(stance, SLIP))
    Sa, sba, sbw = np.diag(IMU.sigma2_a), IMU.sigma2_ba, IMU.sigma2_bw
    G2, G3 = so3.gamma(2, w - x.b_w, dt), so3.gamma(3, w - x.b_w, dt)
    I3 = np.eye(3)
    BA, BW = ba(m), bw(m)
    assert np.array_equal(Q, Q.T)
    assert_close(Q[P_, P_], dt**3 / 3 * Sa + dt**5 / 20 * sba * I3)
    assert_close(Q[P_, V_], dt**2 / 2 * Sa + dt**4 / 8 * sba * I3)
    assert_close(Q[V_, V_], dt * Sa + dt**3 / 3 * sba * I3)
    assert_close(Q[P_, BA], -(dt**3) / 6 * sba * I3)
    assert_close(Q[V_, BA], -(dt**2) / 2 * sba * I3)
    assert_close(Q[TH_, TH_], dt * IMU.sigma2_w * I3 + sbw * (G3 + G3.T))
    assert_close(Q[TH_, BW], -sbw * G2.T)
    for i in range(m):
        assert_close(Q[foot(i), foot(i)], dt * np.diag(SLIP.stance if stance[i] else SLIP.swing))
    assert_close(Q[BA, BA], dt * sba * I3)
    assert_close(Q[BW, BW], dt * sbw * I3)
    filled = [(P_, P_), (P_, V_), (V_, V_), (P_, BA), (V_, BA), (TH_, TH_), (TH_, BW), (BA, BA), (BW, BW),
              *[(foot(i), foot(i)) for i in range(m)]]
    mask = np.zeros(Q.shape, dtype=bool)
    for r, c in filled:
        mask[r, c] = mask[c, r] = True
    assert not Q[~mask].any(), "every other block is exactly zero"
    np.linalg.cholesky(Q)
    with pytest.raises(ValueError, match="slip densities"):
        Q_body(x, w, dt, IMU, foot_densities(stance[:-1], SLIP))


@pytest.mark.parametrize("m", MS)
@pytest.mark.parametrize("noise", ["isotropic", "diagonal"])
def test_world_Q_is_the_papers_matrix(rng, m, noise):
    r"""
    The matrix printed under the paper's Eq. (44), with C = R^\top and body-frame contact densities, block by block on
    each block's own scale, every other block exactly zero. With isotropic noise Q_f = \sigma_a^2 I as printed; with a
    diagonal \Sigma_a and unequal diagonal contact densities, Q_f becomes C^\top \Sigma_a C. A p-b_a coupling left
    unrotated is 2e-12 in absolute terms, below a tolerance on the largest entry (a swing block, about 10), and must
    fail here.
    """
    imu = IMU if noise == "diagonal" else ImuNoise(sigma2_a=np.full(3, 4e-3), sigma2_w=1e-5, sigma2_ba=1e-4,
                                                   sigma2_bw=1e-6)
    slip = SLIP if noise == "diagonal" else SlipNoise(stance=np.full(3, 1e-4), swing=np.full(3, 2e3))
    x = random_state(rng, m)
    a, w, dt = random_imu(rng, x)
    dens = foot_densities(np.arange(m) % 2 == 1, slip)
    Q = Q_world(x, w, dt, imu, dens)
    C, CT = x.R_WB.T, x.R_WB
    Qf = CT @ np.diag(imu.sigma2_a) @ C
    Qw, Qbf, Qbw = (s * np.eye(3) for s in (imu.sigma2_w, imu.sigma2_ba, imu.sigma2_bw))
    G2, G3 = so3.gamma(2, w - x.b_w, dt), so3.gamma(3, w - x.b_w, dt)
    BA, BW = ba(m), bw(m)
    P = np.zeros((dim(m), dim(m)))
    P[P_, P_] = dt**3 / 3 * Qf + dt**5 / 20 * Qbf
    P[P_, V_] = dt**2 / 2 * Qf + dt**4 / 8 * Qbf
    P[V_, P_] = P[P_, V_].T
    P[V_, V_] = dt * Qf + dt**3 / 3 * Qbf
    P[P_, BA], P[V_, BA] = -(dt**3) / 6 * CT @ Qbf, -(dt**2) / 2 * CT @ Qbf
    P[BA, P_], P[BA, V_] = -(dt**3) / 6 * Qbf @ C, -(dt**2) / 2 * Qbf @ C
    P[TH_, TH_] = dt * Qw + (G3 + G3.T) @ Qbw
    P[TH_, BW], P[BW, TH_] = -G2.T @ Qbw, -Qbw @ G2
    for i in range(m):
        P[foot(i), foot(i)] = dt * CT @ dens[i] @ C
    P[BA, BA], P[BW, BW] = dt * Qbf, dt * Qbw
    assert blockwise_error(Q, P, m) < 1e-14
    bad = Q.copy()
    bad[P_, BA] = -(dt**3) / 6 * Qbf
    assert blockwise_error(bad, P, m) > 1e-3


@pytest.mark.parametrize("m", MS)
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_Q_body_is_the_exact_discretization_of_the_continuous_model(rng, m, rotation):
    r"""
    Every block of Q_B against Van Loan's exponential of the continuous error model in the body frame at the start of
    the step, densities written out by name, independent of the table:

        \delta\dot p = \delta v,
            \delta\dot v = -\delta b_a - n_a,  \delta\dot b_a = n_{b_a}      attitude frozen at the start of the step
        \delta\dot\theta = -[\hat\omega]_\times \delta\theta - \delta b_\omega - n_\omega,
            \delta\dot b_\omega = n_{b_\omega}
        \delta\dot p_{c_i} = n_{c_i}

    block by block on each block's own scale, and every block that couples the three subsystems exactly zero. So Q_B
    stays exact with a diagonal \Sigma_a, where the paper takes an isotropic one.
    """
    x = random_state(rng, m)
    a, w, dt = random_imu(rng, x, rotation)
    stance = np.arange(m) % 2 == 0
    dens = foot_densities(stance, SLIP)
    Q = Q_body(x, w, dt, IMU, dens)
    I3, Z3 = np.eye(3), np.zeros((3, 3))
    s_a = float(np.max(IMU.sigma2_a))
    A1 = np.block([[Z3, I3, Z3], [Z3, Z3, -I3], [Z3, Z3, Z3]])
    Qc1 = np.zeros((9, 9))
    Qc1[3:6, 3:6], Qc1[6:9, 6:9] = np.diag(IMU.sigma2_a), IMU.sigma2_ba * I3
    sc1 = np.repeat(np.sqrt([s_a * dt**3 / 3, s_a * dt, IMU.sigma2_ba * dt]), 3)
    A2 = np.block([[-so3.skew(w - x.b_w), -I3], [Z3, Z3]])
    Qc2 = np.diag(np.repeat([IMU.sigma2_w, IMU.sigma2_bw], 3))
    sc2 = np.repeat(np.sqrt([IMU.sigma2_w * dt, IMU.sigma2_bw * dt]), 3)
    Q1, Q2 = van_loan(A1, Qc1, dt, sc1), van_loan(A2, Qc2, dt, sc2)
    ref = np.zeros((dim(m), dim(m)))
    pvb = [*range(0, 6), *range(ba(m).start, ba(m).stop)]
    tb = [*range(6, 9), *range(bw(m).start, bw(m).stop)]
    ref[np.ix_(pvb, pvb)], ref[np.ix_(tb, tb)] = Q1, Q2
    for i in range(m):
        ref[foot(i), foot(i)] = dt * dens[i]
    assert blockwise_error(Q, ref, m) < 1e-13


def test_anisotropic_accelerometer_blocks_are_the_exact_discretization(rng):
    r"""
    Van Loan's exponential of the (p, v, b_a) error subsystem in W with the attitude frozen at the start of the step,
    \delta\dot p = \delta v, \delta\dot v = -R \delta b_a - R n_a, \delta\dot b_a = n_{b_a}, with a diagonal body-frame
    \Sigma_a: its discrete covariance must equal those blocks of T Q_B T^\top, block by block.
    """
    m = 4
    x = random_state(rng, m)
    a, w, dt = random_imu(rng, x)
    R = x.R_WB
    A = np.zeros((9, 9))
    A[0:3, 3:6] = np.eye(3)
    A[3:6, 6:9] = -R
    G = np.zeros((9, 6))
    G[3:6, 0:3] = -R
    G[6:9, 3:6] = np.eye(3)
    Qc = np.zeros((6, 6))
    Qc[0:3, 0:3] = np.diag(IMU.sigma2_a)
    Qc[3:6, 3:6] = IMU.sigma2_ba * np.eye(3)
    s_a = float(np.max(IMU.sigma2_a))
    Q_vl = van_loan(A, G @ Qc @ G.T, dt, np.repeat(np.sqrt([s_a * dt**3 / 3, s_a * dt, IMU.sigma2_ba * dt]), 3))
    idx = [*range(0, 6), *range(ba(m).start, ba(m).stop)]
    Q = Q_world(x, w, dt, IMU, foot_densities(np.ones(m, bool), SLIP))
    worst = max(np.max(np.abs(Q[np.ix_(r, c)] - Q_vl[np.ix_(rr, cc)])) / np.max(np.abs(Q_vl[np.ix_(rr, cc)]))
                for r, rr in zip((idx[0:3], idx[3:6], idx[6:9]), (range(0, 3), range(3, 6), range(6, 9)))
                for c, cc in zip((idx[0:3], idx[3:6], idx[6:9]), (range(0, 3), range(3, 6), range(6, 9))))
    assert worst < 1e-13


@pytest.mark.parametrize("m", MS)
def test_virtual_inputs_carry_the_point_and_U_is_kept(rng, m):
    x, y, dt = random_state(rng, m), random_state(rng, m), 0.005
    a_pos, a_vel, w = virtual_inputs(x, y, dt)
    assert np.abs(propagate(x, a_pos + x.b_a, w + x.b_w, dt).p - y.p).max() < 1e-9
    assert np.abs(propagate(x, a_vel + x.b_a, w + x.b_w, dt).v - y.v).max() < 1e-9
    assert np.abs(propagate(x, a_vel + x.b_a, w + x.b_w, dt).R_WB - y.R_WB).max() < 1e-12
    for _ in range(5):
        x = random_state(rng, m)
        y = State(x.p + 0.01 * rng.normal(size=3), x.v + 0.05 * rng.normal(size=3),
                  x.R_WB @ so3.exp(0.01 * rng.normal(size=3)), x.feet, x.b_a, x.b_w)
        assert np.abs(F_constrained(x, y, dt) @ U_matrix(x) - U_matrix(y)).max() < 1e-9
        assert np.abs(H_matrix(x) @ U_matrix(x)).max() < 1e-12
        # the standard F keeps U along its own noiseless step; the standard filter loses it because F is taken at the
        # posterior and H at the prior, two different points
        a, w, dt_ = random_imu(rng, x)
        assert np.abs(F_matrix(x, a, w, dt_) @ U_matrix(x) - U_matrix(propagate(x, a, w, dt_))).max() < 1e-12


@pytest.mark.parametrize("m", MS)
def test_invariants_have_U_as_kernel_and_the_orbit_coordinates_complete_them(rng, m):
    x = random_state(rng, m)
    f = functions(m)
    _, J = (np.array(v) for v in f["invariants"](x.pack(), np.zeros(dim(m))))
    U = U_matrix(x)
    assert np.abs(J @ U).max() < 1e-12
    assert np.linalg.matrix_rank(J) == 11 + 3 * m
    J_orbit = np.array(f["arrival"](x.pack(), np.zeros(dim(m)), random_state(rng, m).pack()))
    assert abs(np.linalg.det(J_orbit @ U)) > 1e-3
    res = f["residuals"]
    assert np.abs(np.array(res.arrival(x.pack(), np.zeros(dim(m)), x.pack()))).max() == 0.0


def _observable_quantities(x: sym.SymState) -> ca.SX:
    """
    The observable quantities of observable_error, in CasADi (the tilt as the full body-frame gravity direction).
    """
    R_BW = x.R_WB.T
    return ca.vertcat(R_BW @ UP, R_BW @ x.v, *[R_BW @ (c - x.p) for c in x.feet], x.b_a, x.b_w)


@pytest.mark.parametrize("m", MS)
def test_observable_error_is_invariant_and_its_jacobian_exact(rng, m):
    x = random_state(rng, m)
    c, s = np.cos(0.9), np.sin(0.9)
    Rz, t = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), rng.normal(size=3)
    turned = State(Rz @ x.p + t, Rz @ x.v, Rz @ x.R_WB, x.feet @ Rz.T + t, x.b_a, x.b_w)
    assert np.abs(observable_error(turned, x)).max() < 1e-12
    J = observable_jacobian(x)
    assert np.abs(J @ U_matrix(x)).max() < 1e-12
    xb, d = ca.SX.sym("xb", packed(m)), ca.SX.sym("d", dim(m))
    quantities = _observable_quantities(sym.boxplus(sym.unpack(xb, m), d))
    J_ad = np.array(ca.Function("J", [xb, d], [ca.jacobian(quantities, d)])(x.pack(), np.zeros(dim(m))))
    B = null_space((x.R_WB.T @ UP)[None])  # any orthonormal basis of the tilt plane
    assert np.abs(B.T @ J_ad[:3] - B.T @ tilt_basis(x.R_WB.T @ UP) @ J[:2]).max() < 1e-12
    assert np.abs(J_ad[3:] - J[2:]).max() < 1e-12
    q = ca.Function("q", [xb], [_observable_quantities(sym.unpack(xb, m))])
    y = random_state(rng, m)
    q_true, q_est = (np.array(q(v.pack())).ravel() for v in (y, x))
    ref = np.concatenate([tilt_basis(x.R_WB.T @ UP).T @ (q_true[:3] - q_est[:3]), q_true[3:] - q_est[3:]])
    assert np.abs(observable_error(y, x) - ref).max() < 1e-12


@pytest.mark.parametrize("m", MS)
def test_the_attitude_error_is_on_the_right_in_both_twins(rng, m):
    r"""
    x \boxplus \delta turns R_WB by Exp(\delta\theta) on the right (a body-frame attitude error); numpy and CasADi give
    the same states and the same differences, and a left error Exp(\delta\theta) R_WB is far from them.
    """
    x = random_state(rng, m)
    d = 0.3 * rng.normal(size=dim(m))
    y = boxplus(x, d)
    assert np.abs(y.R_WB - x.R_WB @ so3.exp(d[TH_])).max() < 1e-15
    assert np.abs(y.R_WB - so3.exp(d[TH_]) @ x.R_WB).max() > 1e-2
    xb, xb1, e = ca.SX.sym("xb", packed(m)), ca.SX.sym("xb1", packed(m)), ca.SX.sym("e", dim(m))
    plus = ca.Function("plus", [xb, e], [sym.boxplus(sym.unpack(xb, m), e).pack()])
    minus = ca.Function("minus", [xb1, xb], [sym.boxminus(sym.unpack(xb1, m), sym.unpack(xb, m))])
    assert np.abs(np.array(plus(x.pack(), d)).ravel() - y.pack()).max() < 1e-14 * np.abs(y.pack()).max()
    assert np.abs(np.array(minus(y.pack(), x.pack())).ravel() - boxminus(y, x)).max() < 1e-14


def _turned(x: sym.SymState, psi, t) -> sym.SymState:
    r"""
    G x for the world motion G: a turn by psi about (0, 0, 1), up, then a translation by t; the axis is written out, not
    read from UP.
    """
    Rz = cso3.exp(psi * ca.DM([0.0, 0.0, 1.0]))
    return sym.SymState(p=ca.mtimes(Rz, x.p) + t, v=ca.mtimes(Rz, x.v), R_WB=ca.mtimes(Rz, x.R_WB),
                        feet=[ca.mtimes(Rz, c) + t for c in x.feet], b_a=x.b_a, b_w=x.b_w)


@pytest.mark.parametrize("m", MS)
def test_u_is_the_derivative_of_a_turn_about_up_and_of_a_translation(rng, m):
    r"""
    U's first three columns are the derivative of boxminus(G x, x) for a world translation G by t, the fourth for a turn
    by +\psi about (0, 0, 1), both by CasADi at zero: the sign and axis of the yaw column, not only the span (F^* U = U
    and H U = 0 hold for -U too). The heading coordinate of the invariant arrival moves by +\psi under the same turn,
    and the position coordinates by t; a roll about the body x axis leaves the heading exactly unchanged (it is the
    heading of the body x axis, not of y).
    """
    x = random_state(rng, m)
    xb, psi, t = ca.SX.sym("xb", packed(m)), ca.SX.sym("psi"), ca.SX.sym("t", 3)
    xs = sym.unpack(xb, m)
    moved = _turned(xs, psi, t)
    err = sym.boxminus(moved, xs)
    f = ca.Function("U", [xb, psi, t], [ca.jacobian(err, t), ca.jacobian(err, psi), sym.orbit_difference(moved, xs)])
    shift, yaw, _ = (np.array(v) for v in f(x.pack(), 0.0, np.zeros(3)))
    U = U_matrix(x)
    assert np.abs(shift - U[:, :3]).max() < 1e-15 and np.abs(yaw.ravel() - U[:, 3]).max() < 1e-14
    t_val = rng.normal(size=3)
    orbit = np.array(f(x.pack(), 0.3, t_val)[2]).ravel()
    assert np.abs(orbit[3] - 0.3) < 1e-14
    assert np.abs(orbit[:3] - (so3.exp(np.array([0.0, 0.0, 0.3])) @ x.p + t_val - x.p)).max() < 1e-14 * max(
        1.0, np.abs(x.p).max())
    rolled = State(x.p, x.v, x.R_WB @ so3.exp(np.array([0.7, 0.0, 0.0])), x.feet, x.b_a, x.b_w)
    xb1 = ca.SX.sym("xb1", packed(m))
    heading = ca.Function("h", [xb1, xb], [sym.orbit_difference(sym.unpack(xb1, m), sym.unpack(xb, m))[3]])
    assert float(heading(rolled.pack(), x.pack())) == 0.0


@pytest.mark.parametrize("m", MS)
def test_observable_basis_spans_the_complement_of_U(rng, m):
    x = random_state(rng, m)
    B = observable_basis(x)
    assert B.shape == (dim(m), 11 + 3 * m)
    assert np.abs(B.T @ B - np.eye(11 + 3 * m)).max() < 1e-14
    assert np.abs(U_matrix(x).T @ B).max() < 1e-13 * max(1.0, np.abs(x.feet).max())
