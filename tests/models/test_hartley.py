r"""
Hartley's model (models/hartley) against independent references, with no finite differences:

- f_k by its factorization D_k S_dt(X) \Upsilon_k, by the exact identity f_k(Exp(\delta) X) = Exp(\Phi_g \delta) f_k(X)
  at large \delta, and against a tight ODE integration of the noiseless continuous model; \Phi_g against e^{A_g dt};
- \Phi^L and Q^L (Van Loan) against e^{A^L dt} and Gauss-Legendre quadrature, block by block with blockwise relative
  tolerances, and Q^L against the impulse response of the continuous model, densities written out by name;
- \Psi_1, \Psi_2 against quadrature of their defining integrals and against the corrected closed forms
  (docs/contact_aided_ekf.md, Section 10.2); B against the bias block of e^{A^L dt};
- \Phi_k against CasADi's derivative of f_k in the invariant error, bias columns included, at rotation increments on
  both sides of the \Gamma and \Psi switches; \Phi U = U, H U = 0, F_a U = U;
- the maps between Bloesch's error and the increment, the observable Jacobian, the relative coordinates, the measurement
  and its noise in W; the CasADi twin and its residual Jacobians.
"""

from __future__ import annotations

import functools

import casadi as ca
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

import hartley_oracles as oracle
from legged_estimation.data.dataset import load_estimation
from legged_estimation.lie import sek3, so3
from legged_estimation.lie.symbolic import sek3 as csek3
from legged_estimation.lie.symbolic import so3 as cso3
from legged_estimation.models.bloesch import state as bloesch
from legged_estimation.models.bloesch import symbolic as bsym
from legged_estimation.models.hartley import symbolic as sym
from legged_estimation.models.hartley.measurement import (innovation, measurement_jacobian, relative_jacobian,
                                                          world_noise)
from legged_estimation.models.hartley.process import (A_L, Q_c, augmentation, bias_block, kept, phi_g, propagate,
                                                      psi, transition_matrices, world_transition)
from legged_estimation.models.hartley.state import (G_HAT, P_, R_, V_, State, T_matrix, U_matrix,
                                                    adjoint_translation, ba, boxminus, boxplus, bw, dim, foot,
                                                    from_relative, M_matrix, N_matrix, observable_error,
                                                    observable_jacobian, observable_rows, prior_covariance,
                                                    relative_transition, to_relative, translate)
from legged_estimation.models.sensors import GRAVITY_W, ImuNoise, SlipNoise
from bounds import assert_cmp

IMU = ImuNoise(sigma2_a=np.array([3e-3, 9e-3, 5e-3]), sigma2_w=1e-5, sigma2_ba=1e-4, sigma2_bw=1e-6)
SLIP = SlipNoise(stance=np.full(3, 2e-4), swing=np.full(3, 1e3))
CONTACTS = 4  # the robot's contacts M in these tests, unless a test sets its own
ROTATIONS = (0.0, 0.003, 0.0999, 0.1001, 0.5)
# (robot contacts M, contacts in the state m) for the maps to the common coordinates: a count fixed at 4 must fail
ROBOTS = [(2, 0), (2, 2), (4, 0), (4, 1), (4, 3), (4, 4), (6, 2), (6, 6)]
# (dt, rate, Sigma_a, sigma_w^2, sigma_c^2, sigma_bw^2, sigma_ba^2) of the continuous-model tests
CONTINUOUS = [
    (0.005, 1.0, np.array([6.25e-3, 1.14e-2, 9.37e-3]), 1e-6, 1e-4, 2e-10, 1e-6),
    (0.01, 20.0, np.array([1e-3, 1e-1, 1e-2]), 1e-3, 1e-3, 1e-4, 1e-2),
    (0.01, 4.0, np.array([1e-5, 4e-5, 2e-5]), 1e-6, 1e-4, 1e-2, 1.0),
]
CONTINUOUS_IDS = ["b1", "fast_turn", "bias_walks"]


def magnitudes(rng, n: int) -> np.ndarray:
    """
    Random vectors with every entry between 1 and 10 in magnitude: the lever arms of the increment are exercised.
    """
    return rng.uniform(1.0, 10.0, size=n) * rng.choice([-1.0, 1.0], size=n)


def random_state(rng, m: int, contacts: int = CONTACTS) -> State:
    legs = tuple(int(i) for i in rng.permutation(contacts)[:m])
    return State(R_WB=so3.exp(rng.normal(size=3)), v=magnitudes(rng, 3), p=magnitudes(rng, 3),
                 feet=magnitudes(rng, 3 * m).reshape(m, 3), legs=legs, b_w=0.01 * rng.normal(size=3),
                 b_a=0.1 * rng.normal(size=3))


def random_imu(rng, rate: float = 1.0, dt: float = 0.005):
    return np.array([0.0, 0.0, 9.81]) + rng.normal(size=3), rate * rng.normal(size=3), dt


def relerr(a, b, floor: float = 0.0) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), floor))


def blocks(m: int) -> list[slice]:
    return [R_, V_, P_, *[foot(j) for j in range(m)], bw(m), ba(m)]


def blockwise_error(Q: np.ndarray, ref: np.ndarray, m: int) -> float:
    """
    The largest error of any block relative to that block's own size: a 1e-12 block is judged on its own scale; a block
    that is zero in the reference must be exactly zero.
    """
    worst = 0.0
    for b1 in blocks(m):
        for b2 in blocks(m):
            scale = np.max(np.abs(ref[b1, b2]))
            if scale > 0:
                worst = max(worst, np.max(np.abs(Q[b1, b2] - ref[b1, b2])) / scale)
            else:
                assert not np.any(Q[b1, b2])
    return worst


@pytest.mark.parametrize("m", range(4))
def test_state_round_trips_and_a_wrong_length_is_refused(rng, m):
    x = random_state(rng, m)
    y = State.unpack(x.pack(), x.legs)
    assert np.array_equal(y.pack(), x.pack()) and y.legs == x.legs
    assert State.unpack(x.pack(), list(x.legs)).legs == x.legs
    with pytest.raises(ValueError, match="entries"):
        State.unpack(x.pack(), (*x.legs, CONTACTS))
    with pytest.raises(ValueError, match="entries"):
        State.unpack(x.pack()[:-1], x.legs)


@pytest.mark.parametrize("m", range(5))
def test_propagation_factorizes(rng, m):
    r"""
    f_k(X) = D_k S_dt(X) \Upsilon_k (docs/contact_aided_ekf.md, Section 5.3), with products on the group.
    """
    x = random_state(rng, m)
    a, w, dt = random_imu(rng)
    a_hat, w_hat = a - x.b_a, w - x.b_w
    k = 2 + m
    D_T = np.zeros((k, 3))
    D_T[0], D_T[1] = GRAVITY_W * dt, 0.5 * GRAVITY_W * dt * dt
    S_T = x.T.copy()
    S_T[1] = x.p + dt * x.v
    U_T = np.zeros((k, 3))
    U_T[0], U_T[1] = so3.gamma(1, w_hat, dt) @ a_hat, so3.gamma(2, w_hat, dt) @ a_hat
    R, T = sek3.compose(*sek3.compose(np.eye(3), D_T, x.R_WB, S_T), so3.gamma(0, w_hat, dt), U_T)
    y = propagate(x, a, w, dt)
    assert relerr(R, y.R_WB) < 1e-15 and relerr(T, y.T) < 2e-15


@pytest.mark.parametrize("m", range(5))
def test_left_increment_passes_through_the_step_exactly(rng, m):
    x = random_state(rng, m)
    a, w, dt = random_imu(rng)
    d = rng.normal(size=9 + 3 * m)
    moved = propagate(boxplus(x, np.concatenate([d, np.zeros(6)])), a, w, dt)
    y = propagate(x, a, w, dt)
    R, T = sek3.compose(*sek3.exp(phi_g(dt, m) @ d), y.R_WB, y.T)
    assert relerr(moved.R_WB, R) < 1e-14 and relerr(moved.T, T) < 1e-14


def test_propagation_is_the_exact_solution_of_the_noiseless_model(rng):
    """
    Against a tight ODE integration over 50 ms at 3 rad/s; the frozen-attitude mean of the RSS paper and a mean without
    the gravity term in the position must fail the same check.
    """
    x = random_state(rng, 2)
    a, w, dt = random_imu(rng, rate=3.0, dt=0.05)
    a_hat, W = a - x.b_a, so3.skew(w - x.b_w)

    def f(_, s):
        R = s[:9].reshape(3, 3)
        return np.concatenate([(R @ W).ravel(), R @ a_hat + GRAVITY_W, s[9:12]])

    sol = solve_ivp(f, (0.0, dt), np.concatenate([x.R_WB.ravel(), x.v, x.p]), method="DOP853", rtol=1e-13, atol=1e-15)
    R, v, p = sol.y[:9, -1].reshape(3, 3), sol.y[9:12, -1], sol.y[12:15, -1]
    y = propagate(x, a, w, dt)
    assert relerr(y.R_WB, R) < 1e-12 and relerr(y.v, v) < 1e-12 and relerr(y.p, p) < 1e-12
    acc = x.R_WB @ a_hat + GRAVITY_W
    assert relerr(x.v + acc * dt, v) > 1e-4 and relerr(x.p + x.v * dt + 0.5 * acc * dt * dt, p) > 1e-6
    assert relerr(y.p - 0.5 * GRAVITY_W * dt * dt, p) > 1e-4


def test_phi_g_is_the_exponential_of_the_bias_free_dynamics():
    dt = 0.005
    A_g = np.zeros((15, 15))
    A_g[3:6, 0:3] = so3.skew(GRAVITY_W)
    A_g[6:9, 3:6] = np.eye(3)
    assert relerr(phi_g(dt, 2), expm(A_g * dt)) < 1e-15


def quadrature(A: np.ndarray, Qc: np.ndarray, dt: float, nodes: int = 40) -> np.ndarray:
    s, w = np.polynomial.legendre.leggauss(nodes)
    s, w = 0.5 * dt * (s + 1), 0.5 * dt * w
    out = np.zeros_like(A)
    for si, wi in zip(s, w):
        E = expm(A * si)
        out += wi * E @ Qc @ E.T
    return out


@pytest.mark.parametrize("noise", ["synthetic", "b1"])
def test_van_loan_over_many_draws(noise):
    r"""
    The balanced Van Loan blocks against quadrature over 200 seeded draws of state and rates: the unscaled exponential
    misses the tolerance on a few percent of draws (the position-gyro-bias block, about 1e-16), so one draw cannot tell.
    """
    b1 = load_estimation("b1", "hartley")
    imu, slip = (IMU, SLIP) if noise == "synthetic" else (b1.imu, b1.slip)
    g = np.random.default_rng(5)
    worst = 0.0
    for _ in range(200):
        b_w, b_a = 0.01 * g.normal(size=3), 0.1 * g.normal(size=3)
        a, w, dt = np.array([0.0, 0.0, 9.81]) + g.normal(size=3), 2.0 * g.normal(size=3), 0.005
        w_hat, a_hat = w - b_w, a - b_a
        _, Q = transition_matrices(w_hat, a_hat, dt, imu, slip, 2)
        worst = max(worst, blockwise_error(Q, quadrature(A_L(w_hat, a_hat, 2), Q_c(imu, slip, 2), dt), 2))
    assert_cmp(f"hartley.van_loan.{noise}.worst_blockwise", worst, 1e-11, note="200 draws against 40-node quadrature")


def test_van_loan_against_quadrature_block_by_block(rng):
    m = 2
    x = random_state(rng, m)
    a, w, dt = random_imu(rng)
    w_hat, a_hat = w - x.b_w, a - x.b_a
    Phi, Q = transition_matrices(w_hat, a_hat, dt, IMU, SLIP, m)
    A = A_L(w_hat, a_hat, m)
    Qc = Q_c(IMU, SLIP, m)
    assert relerr(Phi, expm(A * dt)) < 1e-14
    ref = quadrature(A, Qc, dt)
    assert blockwise_error(Q, ref, m) < 1e-11
    sc = SLIP.stance[0]
    for j in range(m):
        assert np.array_equal(Q[foot(j), foot(j)], sc * dt * np.eye(3))
        assert relerr(Phi[foot(j), foot(j)], so3.gamma(0, w_hat, dt).T) < 1e-15
    assert np.array_equal(Q, Q.T)
    np.linalg.cholesky(Q)
    # what this catches: the accelerometer density also on the position, the contact block with dt^2
    Qc_bad = Qc.copy()
    Qc_bad[P_, P_] = np.diag(IMU.sigma2_a)
    assert blockwise_error(Q, quadrature(A, Qc_bad, dt), m) > 1e-3
    Q_bad = Q.copy()
    Q_bad[foot(0), foot(0)] = sc * dt * dt * np.eye(3)
    assert blockwise_error(Q_bad, ref, m) > 1e-3


@functools.cache
def impulse_response(m: int, world: bool = False) -> ca.Function:
    r"""
    G(s), the derivative of the end-of-step error with respect to an impulse at time s: the body-frame error
    Log(\hat X^{-1} X_1) of Q^L, or with world=True the world-frame error Log(X_1 \hat X^{-1}) of Q_k, at the prediction
    \hat X.
    """
    xb, a, w, s, dt = ca.SX.sym("xb", 21 + 3 * m), ca.SX.sym("a", 3), ca.SX.sym("w", 3), ca.SX.sym("s"), ca.SX.sym("dt")
    e = ca.SX.sym("e", 12 + 3 * m)  # (w, a, contacts, b_w, b_a)
    x0 = sym.unpack(xb, m)
    xs = sym.propagate(x0, a, w, s)
    R = xs.R_WB
    jumped = sym.SymState(R_WB=ca.mtimes(R, cso3.exp(-e[0:3])), v=xs.v - ca.mtimes(R, e[3:6]), p=xs.p,
                          feet=[xs.feet[j] - ca.mtimes(R, e[6 + 3 * j : 9 + 3 * j]) for j in range(m)],
                          b_w=xs.b_w + e[6 + 3 * m : 9 + 3 * m], b_a=xs.b_a + e[9 + 3 * m : 12 + 3 * m])
    x1 = sym.propagate(jumped, a, w, dt - s)
    pred = sym.propagate(x0, a, w, dt)
    if world:
        Rr, cols = csek3.compose(x1.R_WB, x1.cols, *csek3.inverse(pred.R_WB, pred.cols))
    else:
        Rr, cols = csek3.compose(*csek3.inverse(pred.R_WB, pred.cols), x1.R_WB, x1.cols)
    res = ca.vertcat(csek3.log(Rr, cols), x1.b_w - x0.b_w, x1.b_a - x0.b_a)
    return ca.Function("G", [xb, a, w, s, dt, e], [ca.jacobian(res, e)])


def from_the_model(G: ca.Function, x: State, a, w, dt, s2w, s2a, s2c, s2bw, s2ba, nodes: int = 16) -> np.ndarray:
    m = x.m
    S = np.diag(np.concatenate([np.full(3, s2w), s2a, np.full(3 * m, s2c), np.full(3, s2bw), np.full(3, s2ba)]))
    t, wt = np.polynomial.legendre.leggauss(nodes)
    out = np.zeros((dim(m), dim(m)))
    for ti, wi in zip(0.5 * dt * (t + 1), 0.5 * dt * wt):
        g = np.array(G(x.pack(), a, w, ti, dt, np.zeros(12 + 3 * m)))
        out += wi * g @ S @ g.T
    return out


def worst_block(Q: np.ndarray, ref: np.ndarray, m: int) -> float:
    return max(np.max(np.abs(Q[a, b] - ref[a, b])) / np.max(np.abs(ref[a, b])) for a in blocks(m) for b in blocks(m)
               if np.max(np.abs(ref[a, b])) > 0)


@pytest.mark.parametrize("case", CONTINUOUS, ids=CONTINUOUS_IDS)
@pytest.mark.parametrize("m", [0, 2, 4])
def test_q_l_is_the_covariance_of_the_continuous_model(rng, case, m, request):
    r"""
    Q^L against the continuous-time model itself, sharing nothing with Van Loan, A_L or Q_c. To first
    order in the noise, an impulse at time s of the held step changes the state by R^+ = R^- Exp(-\epsilon_\omega),
    v^+ = v^- - R^- \epsilon_a, c_i^+ = c_i^- - R^- \epsilon_{c_i}, \theta^+ = \theta^- + \epsilon_\theta, and the
    noiseless step carries it to the end. With G(s) = \partial(r, \Delta\theta)/\partial\epsilon by CasADi and the
    densities written out by name, Q^L = \int_0^{dt} G(s) diag(\sigma_\omega^2 I, \Sigma_a, \sigma_c^2 I_{3m},
    \sigma_{b_\omega}^2 I, \sigma_{b_a}^2 I) G(s)^\top ds. A density in the wrong size, axis or block fails it, and so
    do the body-frame couplings of the biases; the map to the world frame has its own test
    (test_world_noise_is_the_covariance_of_the_continuous_model).
    """
    dt, rate, s2a, s2w, s2c, s2bw, s2ba = case
    imu = ImuNoise(sigma2_a=s2a, sigma2_w=s2w, sigma2_ba=s2ba, sigma2_bw=s2bw)
    slip = SlipNoise(stance=np.full(3, s2c), swing=np.full(3, 1e3))
    G = impulse_response(m)
    x = State(R_WB=so3.exp(rng.normal(size=3)), v=rng.normal(size=3), p=5.0 * rng.normal(size=3),
              feet=rng.normal(size=(m, 3)), legs=tuple(range(m)), b_w=0.01 * rng.normal(size=3),
              b_a=0.1 * rng.normal(size=3))
    u = rng.normal(size=3)
    w = rate * u / np.linalg.norm(u) + x.b_w
    a = np.array([0.0, 0.0, 9.81]) + rng.normal(size=3) + x.b_a
    _, QL = transition_matrices(w - x.b_w, a - x.b_a, dt, imu, slip, m)
    ref = from_the_model(G, x, a, w, dt, s2w, s2a, s2c, s2bw, s2ba)
    case_id = request.node.callspec.id
    assert_cmp(f"hartley.q_l_vs_continuous_model.{case_id}.worst_block", worst_block(QL, ref, m), 1e-9,
               note="impulse response, densities by name, 16-node quadrature")
    # the mistakes it is there for: the walks swapped, the gyro x 1.1, the accelerometer axes reversed
    for wrong in ((s2w, s2a, s2c, s2ba, s2bw), (1.1 * s2w, s2a, s2c, s2bw, s2ba), (s2w, s2a[::-1], s2c, s2bw, s2ba)):
        assert worst_block(QL, from_the_model(G, x, a, w, dt, *wrong), m) > 1e-3


@pytest.mark.parametrize("case", CONTINUOUS, ids=CONTINUOUS_IDS)
@pytest.mark.parametrize("m", [0, 2])
def test_world_noise_is_the_covariance_of_the_continuous_model(rng, case, m, request):
    r"""
    The exact world-frame noise of the invariant EKF, Q_k = T_{k+1} Q^L T_{k+1}^\top with T_{k+1} at the prior, against
    the impulse response of test_q_l_is_the_covariance_of_the_continuous_model taken on the world error
    Log(X_1 \hat X_{k+1}^{-1}). Q^L left in the body frame, or mapped with T at the posterior, must fail it.
    """
    dt, rate, s2a, s2w, s2c, s2bw, s2ba = case
    imu = ImuNoise(sigma2_a=s2a, sigma2_w=s2w, sigma2_ba=s2ba, sigma2_bw=s2bw)
    slip = SlipNoise(stance=np.full(3, s2c), swing=np.full(3, 1e3))
    x = State(R_WB=so3.exp(rng.normal(size=3)), v=rng.normal(size=3), p=5.0 * rng.normal(size=3),
              feet=5.0 * rng.normal(size=(m, 3)), legs=tuple(range(m)), b_w=0.01 * rng.normal(size=3),
              b_a=0.1 * rng.normal(size=3))
    u = rng.normal(size=3)
    w = rate * u / np.linalg.norm(u) + x.b_w
    a = np.array([0.0, 0.0, 9.81]) + rng.normal(size=3) + x.b_a
    w_hat, a_hat = w - x.b_w, a - x.b_a
    _, Q = world_transition(x, propagate(x, a, w, dt), w_hat, a_hat, dt, imu, slip)
    ref = from_the_model(impulse_response(m, world=True), x, a, w, dt, s2w, s2a, s2c, s2bw, s2ba)
    case_id = request.node.callspec.id
    assert_cmp(f"hartley.q_world_vs_continuous_model.{case_id}.worst_block", worst_block(Q, ref, m), 1e-9,
               note="impulse response on the world error, densities by name, 16-node quadrature")
    _, QL = transition_matrices(w_hat, a_hat, dt, imu, slip, m)
    T_post = T_matrix(x)
    for wrong in (QL, T_post @ QL @ T_post.T):
        assert worst_block(wrong, ref, m) > 1e-6


def psi_quadrature(w_hat, a_hat, dt, nodes: int = 40):
    r"""
    \Psi_1 = \int_0^{dt} [\Gamma_0(\hat\omega, s) \hat a]_\times \Gamma_1(\hat\omega, s) ds and
    \Psi_2 = \int_0^{dt} (dt - r) [\Gamma_0(\hat\omega, r) \hat a]_\times \Gamma_1(\hat\omega, r) dr.
    """
    s, wq = np.polynomial.legendre.leggauss(nodes)
    s, wq = 0.5 * dt * (s + 1), 0.5 * dt * wq
    P1, P2 = np.zeros((3, 3)), np.zeros((3, 3))
    for si, wi in zip(s, wq):
        f = so3.skew(so3.gamma(0, w_hat, si) @ a_hat) @ so3.gamma(1, w_hat, si)
        P1 += wi * f
        P2 += wi * (dt - si) * f
    return P1, P2


def psi_closed(w_hat, a_hat, dt, printed: bool = False):
    r"""
    The closed forms of \Psi_1, \Psi_2 with the signs corrected (docs/contact_aided_ekf.md, Section 10.2). printed=True
    puts "+" before every term of the bracket, as the IJRR appendix prints them: two terms of \Psi_1 (WCW, W^2CW) and
    four of \Psi_2 (WC, WCW, WCW^2, W^2CW) then have the wrong sign.
    """
    vw = np.linalg.norm(w_hat)
    th = vw * dt
    W, C = so3.skew(w_hat), so3.skew(a_hat)
    s, c, s2, c2 = np.sin(th), np.cos(th), np.sin(2 * th), np.cos(2 * th)
    W2 = W @ W

    def sign(corrected: int) -> int:
        return 1 if printed else corrected

    P1 = (C @ so3.gamma(2, -w_hat, dt)
          + sign(1) * (s - th * c) / vw**3 * W @ C
          + sign(-1) * (c2 - 4 * c + 3) / (4 * vw**4) * W @ C @ W
          + sign(1) * (4 * s + s2 - 4 * th * c - 2 * th) / (4 * vw**5) * W @ C @ W2
          + sign(1) * (th**2 - 2 * th * s - 2 * c + 2) / (2 * vw**4) * W2 @ C
          + sign(-1) * (6 * th - 8 * s + s2) / (4 * vw**5) * W2 @ C @ W
          + sign(1) * (2 * th**2 - 4 * th * s - c2 + 1) / (4 * vw**6) * W2 @ C @ W2)
    P2 = (C @ so3.gamma(3, -w_hat, dt)
          + sign(-1) * (th * s + 2 * c - 2) / vw**4 * W @ C
          + sign(-1) * (6 * th - 8 * s + s2) / (8 * vw**5) * W @ C @ W
          + sign(-1) * (2 * th**2 + 8 * th * s + 16 * c + c2 - 17) / (8 * vw**6) * W @ C @ W2
          + sign(1) * (th**3 + 6 * th - 12 * s + 6 * th * c) / (6 * vw**5) * W2 @ C
          + sign(-1) * (6 * th**2 + 16 * c - c2 - 15) / (8 * vw**6) * W2 @ C @ W
          + sign(1) * (4 * th**3 + 6 * th - 24 * s - 3 * s2 + 24 * th * c) / (24 * vw**7) * W2 @ C @ W2)
    return P1, P2


@pytest.mark.parametrize("th", [1e-4, 1e-2, 0.0999, 0.1001, 0.5, 0.95])
def test_psi_series(rng, th):
    """
    The series against quadrature at every angle, and against the closed forms where those are accurate (the closed
    forms are the inaccurate side: about 3e-9 at 1e-2, 1e-12 above 0.1); B from the series against the bias block of the
    matrix exponential.
    """
    dt = 0.01
    u = rng.normal(size=3)
    w_hat, a_hat = th / dt * u / np.linalg.norm(u), magnitudes(rng, 3)
    P1, P2 = psi(w_hat, a_hat, dt)
    Q1, Q2 = psi_quadrature(w_hat, a_hat, dt)
    assert relerr(P1, Q1) < 1e-13 and relerr(P2, Q2) < 1e-13
    if th >= 1e-2:
        tol = 1e-8 if th < 0.1 else 1e-12
        C1, C2 = psi_closed(w_hat, a_hat, dt)
        assert relerr(P1, C1) < tol and relerr(P2, C2) < tol
    assert relerr(oracle.bias_block_series(w_hat, a_hat, dt), bias_block(w_hat, a_hat, dt)) < 1e-13


@functools.cache
def casadi_psi() -> ca.Function:
    w, a, dt = ca.SX.sym("w", 3), ca.SX.sym("a", 3), ca.SX.sym("dt")
    return ca.Function("psi", [w, a, dt], [*sym.psi(w, a, dt), sym.bias_block(w, a, dt, 0)])


@pytest.mark.parametrize("th", [0.0, 1e-4, 0.003, 0.05, 0.0999, 0.1001, 0.5, 0.95])
def test_psi_twins_against_the_series_in_extended_precision(rng, th):
    r"""
    Both twins of \Psi_1, \Psi_2 against their double series summed in longdouble to i + j <= 40 (hartley_oracles.py),
    each matrix on its own scale, and the CasADi B block by block. Within 5e-15 (measured: at most 2.2e-15 over 150
    draws per angle); a series one order short (i + j <= 7) misses by about 5e-14 at 0.0999. The CasADi twin stops at
    i + j <= 8 at every angle, which holds the bound only below 0.1 (1e-9 at 0.5): the windows take B_j from the
    residual's automatic derivative instead (test_the_residuals_automatic_derivative_is_the_bias_block_at_any_rate).
    """
    dt = 0.005
    u = rng.normal(size=3)
    w_hat, a_hat = th / dt * u / np.linalg.norm(u), magnitudes(rng, 3)
    R1, R2 = oracle.psi_reference(w_hat, a_hat, dt)
    P1, P2 = psi(w_hat, a_hat, dt)
    assert oracle.blockwise(P1, R1) < 5e-15 and oracle.blockwise(P2, R2) < 5e-15
    if th < 0.1:
        S1, S2, B = (np.array(v) for v in casadi_psi()(w_hat, a_hat, dt))
        assert oracle.blockwise(S1, R1) < 5e-15 and oracle.blockwise(S2, R2) < 5e-15
        assert oracle.blockwise(B, oracle.bias_block_reference(w_hat, a_hat, dt)) < 5e-15


def test_the_printed_psi_signs_are_caught():
    """
    With the IJRR's printed signs (docs/contact_aided_ekf.md, Section 10.2), at 3 rad/s and 50 ms, Psi_1 is off by up to
    about 1% and Psi_2 by 10-15%. Fixed, non-parallel vectors keep this deterministic.
    """
    dt = 0.05
    w_hat = 3.0 * np.array([1.0, 2.0, -1.0]) / np.sqrt(6.0)
    a_hat = np.array([2.0, -5.0, 9.0])
    P1, P2 = psi(w_hat, a_hat, dt)
    B1, B2 = psi_closed(w_hat, a_hat, dt, printed=True)
    assert relerr(B1, P1) > 1e-3 and relerr(B2, P2) > 5e-2


@pytest.mark.parametrize("th", [0.09999999, 0.1, 0.10000001, 0.5, 0.95, 0.99999999])
def test_psi_series_up_to_its_bound(th):
    r"""
    The series against quadrature on both sides of its switch and up to its bound |\hat\omega| dt = 1; a larger angle is
    refused.
    """
    dt = 0.01
    u = np.array([1.0, -2.0, 0.5]) / np.linalg.norm([1.0, -2.0, 0.5])
    w_hat, a_hat = th / dt * u, np.array([2.0, -5.0, 9.0])
    P1, P2 = psi(w_hat, a_hat, dt)
    Q1, Q2 = psi_quadrature(w_hat, a_hat, dt, nodes=60)
    assert np.max(np.abs(P1 - Q1)) <= 2e-13 * np.max(np.abs(Q1)) and np.max(np.abs(P2
                                                                                   - Q2)) <= 2e-13 * np.max(np.abs(Q2))
    for bad in (1.0, 1.5):
        with pytest.raises(ValueError, match="Psi"):
            psi(bad / dt * u, a_hat, dt)


@functools.cache
def transition_ad(m: int) -> ca.Function:
    r"""
    The Jacobian of (\xi', \zeta') = (Log(f(\hat X) f(Exp(-\xi) \hat X)^{-1}), \zeta) with respect to (\xi, \zeta) at
    zero: the filter's \Phi_k.
    """
    xb, e = ca.SX.sym("xb", 21 + 3 * m), ca.SX.sym("e", 15 + 3 * m)
    a, w, dt = ca.SX.sym("a", 3), ca.SX.sym("w", 3), ca.SX.sym("dt")
    x_hat = sym.unpack(xb, m)
    truth_next = sym.propagate(sym.boxplus(x_hat, -e), a, w, dt)
    out = sym.boxminus(sym.propagate(x_hat, a, w, dt), truth_next)
    return ca.Function("Phi_ad", [xb, e, a, w, dt], [ca.jacobian(out, e)])


@pytest.mark.parametrize("m", range(5))
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_transition_against_casadi(rng, m, rotation):
    x = random_state(rng, m)
    a, w, dt = random_imu(rng)
    w = x.b_w + rotation / dt * w / np.linalg.norm(w)
    w_hat, a_hat = w - x.b_w, a - x.b_a
    x_next = propagate(x, a, w, dt)
    J = np.array(transition_ad(m)(x.pack(), np.zeros(dim(m)), a, w, dt))
    Phi = oracle.Phi_explicit(x, x_next, w_hat, a_hat, dt)
    assert relerr(Phi, J) < 1e-12
    PhiL, _ = transition_matrices(w_hat, a_hat, dt, IMU, SLIP, m)
    assert relerr(T_matrix(x_next) @ PhiL @ np.linalg.inv(T_matrix(x)), J) < 1e-12
    Phi_w, _ = world_transition(x, x_next, w_hat, a_hat, dt, IMU, SLIP)
    assert relerr(Phi_w, J) < 1e-12
    # what this catches: lever arms at the posterior in the bias columns, dt I for Gamma_1 in the gyro-bias column
    bad = Phi.copy()
    G1 = so3.gamma(1, w_hat, dt)
    bad[V_, bw(m)] += (so3.skew(x_next.v) - so3.skew(x.v)) @ x.R_WB @ G1
    assert relerr(bad, J) > 1e-10
    bad = Phi.copy()
    bad[R_, bw(m)] = -x.R_WB * dt
    if rotation > 0:
        assert relerr(bad, J) > 1e-10


@pytest.mark.parametrize("m", range(5))
def test_unobservable_directions_are_kept(rng, m):
    x = random_state(rng, m)
    a, w, dt = random_imu(rng)
    w_hat, a_hat = w - x.b_w, a - x.b_a
    U = U_matrix(m)
    Phi = oracle.Phi_explicit(x, propagate(x, a, w, dt), w_hat, a_hat, dt)
    assert relerr(Phi @ U, U) < 1e-13
    assert not np.any(measurement_jacobian(m, list(range(m))) @ U)
    F, _ = augmentation(m, x.R_WB)
    assert np.array_equal(F @ U, U_matrix(m + 1))
    # a transition evaluated at the posterior instead of the prior (T_{k+1} at x_k) does not keep U
    PhiL, _ = transition_matrices(w_hat, a_hat, dt, IMU, SLIP, m)
    wrong = T_matrix(x) @ PhiL @ np.linalg.inv(T_matrix(x))
    assert relerr(wrong @ U, U) > 1e-6


@functools.cache
def bloesch_error_ad(m: int, legs: tuple[int, ...], contacts: int) -> ca.Function:
    r"""
    The Jacobian at \delta = 0 of Bloesch's error between the truth x \boxplus \delta (left increment) and the estimate
    x: the map N. Bloesch's states are built here from the group and the biases, not through State.to_bloesch.
    """
    xb, d = ca.SX.sym("xb", 21 + 3 * m), ca.SX.sym("d", 15 + 3 * m)
    absent = ca.SX.sym("absent", 3 * contacts)

    def as_bloesch(x: sym.SymState) -> bsym.SymState:
        feet = [absent[3 * i : 3 * i + 3] for i in range(contacts)]
        for j, leg in enumerate(legs):
            feet[leg] = x.feet[j]
        return bsym.SymState(p=x.p, v=x.v, R_WB=x.R_WB, feet=feet, b_a=x.b_a, b_w=x.b_w)

    x_hat = sym.unpack(xb, m)
    e = bsym.boxminus(as_bloesch(sym.boxplus(x_hat, d)), as_bloesch(x_hat))
    return ca.Function("N_ad", [xb, d, absent], [ca.jacobian(e, d)])


@pytest.mark.parametrize("contacts,m", ROBOTS)
def test_error_maps_against_casadi(rng, contacts, m):
    x = random_state(rng, m, contacts)  # random contact order, entries 1-10 m
    J = np.array(bloesch_error_ad(m, x.legs, contacts)(x.pack(), np.zeros(dim(m)), magnitudes(rng, 3 * contacts)))
    N = N_matrix(x, contacts)
    assert relerr(N, J) < 1e-14
    in_state = [*range(9), *[9 + 3 * leg + r for leg in x.legs for r in range(3)],
                *range(9 + 3 * contacts, 15 + 3 * contacts)]
    M = M_matrix(x, contacts)
    assert relerr(M[:, in_state] @ N[in_state], np.eye(dim(m))) < 1e-13
    assert relerr(np.linalg.inv(N[in_state]), M[:, in_state], floor=1.0) < 1e-13
    absent_rows = [9 + 3 * leg + r for leg in range(contacts) if leg not in x.legs for r in range(3)]
    assert not np.any(N[absent_rows])
    if m == 0:
        P_base = np.diag(rng.uniform(0.1, 1.0, 15))
        cols = [*range(0, 9), *range(9 + 3 * contacts, 15 + 3 * contacts)]
        M15 = np.linalg.inv(N[cols])
        assert relerr(prior_covariance(x, P_base), M15 @ P_base @ M15.T) < 1e-13


def test_bias_increments_go_to_the_named_bias(rng):
    x = random_state(rng, 2)
    d = np.zeros(21)
    d[bw(2).start] = 1.0
    y = boxplus(x, d)
    assert y.b_w[0] == x.b_w[0] + 1.0 and np.array_equal(y.b_a, x.b_a)
    common = y.to_bloesch(CONTACTS)
    assert np.array_equal(common.b_w, y.b_w) and np.array_equal(common.b_a, y.b_a)
    assert np.isnan(common.feet[[i for i in range(CONTACTS) if i not in y.legs]]).all()
    back = State.from_bloesch(common, y.legs)
    assert np.array_equal(back.pack(), y.pack())


@pytest.mark.parametrize("contacts,m", ROBOTS)
def test_observable_jacobian_against_casadi(rng, contacts, m):
    x = random_state(rng, m, contacts)
    basis = bloesch.tilt_basis(x.R_WB.T @ (-G_HAT))
    xb, d = ca.SX.sym("xb", 21 + 3 * m), ca.SX.sym("d", dim(m))
    xs = sym.boxplus(sym.unpack(xb, m), d)
    Rt = xs.R_WB.T
    in_body = [ca.mtimes(Rt, xs.feet[x.legs.index(leg)] - xs.p) for leg in sorted(x.legs)]
    q = ca.vertcat(ca.mtimes(ca.DM(basis.T), ca.mtimes(Rt, ca.DM(-G_HAT))), ca.mtimes(Rt, xs.v), *in_body, xs.b_a,
                   xs.b_w)
    J = np.array(ca.Function("obs", [xb, d], [ca.jacobian(q, d)])(x.pack(), np.zeros(dim(m))))
    Jh = observable_jacobian(x)
    assert relerr(Jh, J) < 1e-13
    assert np.max(np.abs(Jh @ U_matrix(m))) < 1e-14
    truth = boxplus(x, 1e-3 * rng.normal(size=dim(m))).to_bloesch(contacts)
    full = bloesch.observable_error(truth, x.to_bloesch(contacts))
    assert np.array_equal(observable_error(truth, x), full[observable_rows(x, contacts)])
    assert not np.any(np.isnan(observable_error(truth, x)))


@pytest.mark.parametrize("contacts,legs", [(4, (3, 0, 2)), (4, (1, 3)), (4, (2, 1, 0, 3)), (2, (1, 0)),
                                           (6, (5, 0, 3))])
def test_observable_error_and_jacobian_pair_their_rows(rng, contacts, legs):
    """
    A translation of one contact changes its body-frame quantity by exactly R^T Delta: observable_error and
    observable_jacobian put it in the same rows, columns not in robot order.
    """
    x = random_state(rng, len(legs), contacts)
    x = State(R_WB=x.R_WB, v=x.v, p=x.p, feet=x.feet, legs=legs, b_w=x.b_w, b_a=x.b_a)
    for j in range(x.m):
        d = np.zeros(dim(x.m))
        d[foot(j)] = rng.normal(size=3)
        e = observable_error(boxplus(x, d).to_bloesch(contacts), x)
        assert np.max(np.abs(e - observable_jacobian(x) @ d)) < 1e-13 * max(1.0, np.max(np.abs(x.feet)))


def test_noise_outside_hartleys_model_is_refused():
    anisotropic = SlipNoise(stance=np.array([2e-4, 2e-4, 1e-4]), swing=np.full(3, 1e3))
    with pytest.raises(ValueError, match="isotropic"):
        Q_c(IMU, anisotropic, 1)
    with pytest.raises(ValueError, match="isotropic"):
        transition_matrices(np.zeros(3), np.zeros(3), 5e-3, IMU, anisotropic, 1)
    with pytest.raises(ValueError, match="positive"):
        transition_matrices(np.zeros(3), np.zeros(3), 0.0, IMU, SLIP, 1)


@pytest.mark.parametrize("m", [1, 3])
def test_relative_coordinates(rng, m):
    n = dim(m)
    A = rng.normal(size=(n, n))
    P = A @ A.T
    D = np.eye(n)
    for j in range(m):
        D[foot(j), P_] = -np.eye(3)
    assert relerr(to_relative(P, m), D @ P @ D.T) < 1e-14
    assert relerr(from_relative(to_relative(P, m), m), P) < 1e-14
    x = random_state(rng, m)
    a, w, dt = random_imu(rng)
    Phi = oracle.Phi_explicit(x, propagate(x, a, w, dt), w - x.b_w, a - x.b_a, dt)
    assert relerr(relative_transition(Phi, m), D @ Phi @ np.linalg.inv(D)) < 1e-13
    assert np.array_equal(relative_transition(Phi, m)[:, P_], np.eye(n)[:, P_])
    assert np.array_equal(relative_jacobian(m, [m - 1]), measurement_jacobian(m, [m - 1]) @ np.linalg.inv(D))


@pytest.mark.parametrize("m", [1, 4])
def test_measurement_against_casadi(rng, m):
    r"""
    The world innovation z = R y - (p_c - p) at the estimate, for a noiseless y of the truth x \boxplus \delta, is H
    \delta to first order (-H \xi in the invariant EKF's error \xi = -\delta); its noise in W is R R_y R^\top block by
    block. innovation() equals the CasADi z in value at a truth a finite \delta away, in a use order that is not the
    column order: with the Jacobian check this pins the sign and the frame of the innovation, not only of H.
    """
    x = random_state(rng, m)
    xb, e = ca.SX.sym("xb", 21 + 3 * m), ca.SX.sym("e", dim(m))
    x_hat, truth = sym.unpack(xb, m), sym.boxplus(sym.unpack(xb, m), e)
    y = [ca.mtimes(truth.R_WB.T, c - truth.p) for c in truth.feet]
    z = ca.vertcat(*[ca.mtimes(x_hat.R_WB, y[j]) - (x_hat.feet[j] - x_hat.p) for j in range(m)])
    z_fn = ca.Function("z", [xb, e], [z, ca.jacobian(z, e)])
    J = np.array(z_fn(x.pack(), np.zeros(dim(m)))[1])
    order = list(range(m))
    assert relerr(measurement_jacobian(m, order), J) < 1e-14
    y_all = np.full((CONTACTS, 3), np.nan)
    for j, leg in enumerate(x.legs):
        y_all[leg] = x.R_WB.T @ (x.feet[j] - x.p)
    assert np.abs(innovation(x, y_all, list(x.legs))).max() < 1e-13
    d = 0.05 * rng.normal(size=dim(m))
    true = boxplus(x, d)
    for j, leg in enumerate(true.legs):
        y_all[leg] = true.R_WB.T @ (true.feet[j] - true.p)
    by_column = np.array(z_fn(x.pack(), d)[0]).reshape(m, 3)
    use = [int(leg) for leg in rng.permutation(x.legs)]
    expect = np.concatenate([by_column[x.column(leg)] for leg in use])
    assert np.abs(innovation(x, y_all, use) - expect).max() < 1e-13 * np.abs(x.T).max()
    assert np.abs(expect).max() > 1e-3
    Ry = rng.normal(size=(3 * m, 3 * m))
    Ry = Ry @ Ry.T
    big = np.kron(np.eye(m), x.R_WB)
    assert relerr(world_noise(x.R_WB, Ry), big @ Ry @ big.T) < 1e-14
    blockdiag = np.zeros_like(Ry)
    for r in range(m):
        blockdiag[3 * r : 3 * r + 3, 3 * r : 3 * r + 3] = Ry[3 * r : 3 * r + 3, 3 * r : 3 * r + 3]
    N = world_noise(x.R_WB, blockdiag)
    for r in range(m):
        rows = slice(3 * r, 3 * r + 3)
        assert np.array_equal(N[rows, rows], x.R_WB @ blockdiag[rows, rows] @ x.R_WB.T)
    assert not np.any(N[np.kron(np.eye(m), np.ones((3, 3))) == 0])


def test_augmentation_and_removal(rng):
    m = 2
    x = random_state(rng, m)
    F, G = augmentation(m, x.R_WB)
    assert F.shape == (dim(m + 1), dim(m)) and np.array_equal(G[foot(m)], x.R_WB)
    assert np.array_equal(F[foot(m), P_], np.eye(3)) and np.array_equal(F[dim(m + 1) - 6 :, dim(m) - 6 :], np.eye(6))
    keep = kept(3, [1])
    assert keep == [*range(9), *range(9, 12), *range(15, 18), *range(18, 24)]


@functools.cache
def residuals(m: int) -> dict[str, ca.Function]:
    xb0, xb1 = ca.SX.sym("xb0", 21 + 3 * m), ca.SX.sym("xb1", 21 + 3 * m)
    d0, d1 = ca.SX.sym("d0", dim(m)), ca.SX.sym("d1", dim(m))
    a, w, dt, y = ca.SX.sym("a", 3), ca.SX.sym("w", 3), ca.SX.sym("dt"), ca.SX.sym("y", 3 * m)
    x0, x1 = sym.boxplus(sym.unpack(xb0, m), d0), sym.boxplus(sym.unpack(xb1, m), d1)
    r = sym.transition_residual(x0, x1, a, w, dt)
    e = sym.kinematic_residual(x0, y)
    B = sym.bias_block(w - sym.unpack(xb0, m).b_w, a - sym.unpack(xb0, m).b_a, dt, m)
    return {"r": ca.Function("r", [xb0, xb1, d0, d1, a, w, dt], [r, ca.jacobian(r, d0), ca.jacobian(r, d1)]),
            "e": ca.Function("e", [xb0, d0, y], [e, ca.jacobian(e, d0)]),
            "B": ca.Function("B", [xb0, a, w, dt], [B]),
            "prop": ca.Function("p", [xb0, a, w, dt], [sym.propagate(sym.unpack(xb0, m), a, w, dt).pack()])}


@pytest.mark.parametrize("rate", [0.11, 0.5, 1.5, 2.5])
def test_the_residuals_automatic_derivative_is_the_bias_block_at_any_rate(rng, rate):
    r"""
    Where the \Psi series no longer holds: the transition Jacobian in the biases, at zero residual, against the double
    series in extended precision (hartley_oracles.py), each block on its own scale. No bound on |\hat\omega| dt is
    needed, so no solver guards the rate. Measured over 600 draws per angle: medians 2.3e-11 to 2.7e-11, at most
    1.6e-10 over five seeds: float64 rounding of the derivative on the position row's b_w block, of size 2e-7; the
    series itself holds to 2.1e-15 against the derivative in 90 digits.
    """
    m = 2
    f = residuals(m)
    zero = np.zeros(dim(m))
    n = 9 + 3 * m
    for _ in range(20):
        x = random_state(rng, m)
        x = State(R_WB=x.R_WB, v=x.v, p=x.p, feet=x.feet, legs=tuple(range(m)), b_w=x.b_w, b_a=x.b_a)
        a, w, dt = random_imu(rng)
        w = x.b_w + rate / dt * w / np.linalg.norm(w)
        y = propagate(x, a, w, dt)
        _, J0, _ = (np.array(v) for v in f["r"](x.pack(), y.pack(), zero, zero, a, w, dt))
        B = oracle.bias_block_reference(w - x.b_w, a - x.b_a, dt)
        assert oracle.blockwise(-J0[:9, n:], B) < 5e-10


@pytest.mark.parametrize("m", [0, 2, 4])
@pytest.mark.parametrize("rotation", [0.0, 0.003, 0.0999])
def test_casadi_twin_and_its_residual_jacobians(rng, m, rotation):
    r"""
    The CasADi step equals the numpy one; its bias block (\Psi series, i + j <= 8) equals e^{A^L dt}'s below 0.1 rad;
    and the transition Jacobians of docs/contact_aided_mhe.md (Hartley's transition) hold away from zero residual:
    -J_r^{-1}(r) Ad_{X_{j+1}}^{-1} \Phi_g, -J_l^{-1}(r) B_j, J_r^{-1}(r) Ad_{X_{j+1}}^{-1}.
    """
    f = residuals(m)
    x = random_state(rng, m)
    x = State(R_WB=x.R_WB, v=x.v, p=x.p, feet=x.feet, legs=tuple(range(m)), b_w=x.b_w, b_a=x.b_a)
    a, w, dt = random_imu(rng)
    w = x.b_w + rotation / dt * w / np.linalg.norm(w)
    y = propagate(x, a, w, dt)
    assert np.abs(np.array(f["prop"](x.pack(), a, w, dt)).ravel() - y.pack()).max() <= 1e-13 * np.abs(y.pack()).max()
    B = np.array(f["B"](x.pack(), a, w, dt))
    assert relerr(B[:9], bias_block(w - x.b_w, a - x.b_a, dt)) < 1e-13 and not np.any(B[9:])
    x1 = boxplus(y, 0.05 * rng.normal(size=dim(m)))
    zero = np.zeros(dim(m))
    r, J0, J1 = (np.array(v) for v in f["r"](x.pack(), x1.pack(), zero, zero, a, w, dt))
    r = r.ravel()
    n = 9 + 3 * m
    Rr, Tr = sek3.compose(*sek3.inverse(y.R_WB, y.T), x1.R_WB, x1.T)
    assert np.abs(r[:n] - sek3.log(Rr, Tr)).max() < 1e-13 * max(1.0, np.abs(r).max())
    Ad_inv = sek3.adjoint(*sek3.inverse(x1.R_WB, x1.T))
    Jr_inv = sek3.jr_inv(r[:n])
    expect0 = np.zeros((dim(m), dim(m)))
    expect0[:n, :n] = -Jr_inv @ Ad_inv @ phi_g(dt, m)
    expect0[:n, n:] = -sek3.jl_inv(r[:n]) @ B
    expect0[n:, n:] = -np.eye(6)
    expect1 = np.zeros((dim(m), dim(m)))
    expect1[:n, :n] = Jr_inv @ Ad_inv
    expect1[n:, n:] = np.eye(6)
    assert relerr(J0, expect0) < 1e-12 and relerr(J1, expect1) < 1e-12
    if m == 0:
        return
    yk = rng.normal(size=3 * m)
    e, Je = (np.array(v) for v in f["e"](x.pack(), zero, yk))
    assert np.abs(e.ravel() - (yk - ((x.feet - x.p) @ x.R_WB).ravel())).max() < 1e-13 * np.abs(x.T).max()
    # left increments: R^T (c - p) moves by R^T (delta_c - delta_p) and not with delta_R
    expect = np.zeros((3 * m, dim(m)))
    for j in range(m):
        expect[3 * j : 3 * j + 3, P_] = x.R_WB.T
        expect[3 * j : 3 * j + 3, foot(j)] = -x.R_WB.T
    assert np.abs(Je - expect).max() < 1e-13 * np.abs(x.T).max()


def _sym_translate(x: sym.SymState, t) -> sym.SymState:
    return sym.SymState(R_WB=x.R_WB, v=x.v, p=x.p + t, feet=[c + t for c in x.feet], b_w=x.b_w, b_a=x.b_a)


@pytest.mark.parametrize("m", [0, 3])
def test_the_increment_is_on_the_left_in_both_twins(rng, m):
    r"""
    x \boxplus \delta = (Exp(\delta) X, \theta + \delta\theta), world-frame increments: numpy and CasADi give the same
    states and the same differences, and a right increment X Exp(\delta) is far from them.
    """
    x = random_state(rng, m)
    d = 0.3 * rng.normal(size=dim(m))
    y = boxplus(x, d)
    assert np.abs(y.R_WB - so3.exp(d[R_]) @ x.R_WB).max() < 1e-15
    assert np.abs(y.R_WB - x.R_WB @ so3.exp(d[R_])).max() > 1e-2
    xb, xb1, e = ca.SX.sym("xb", 21 + 3 * m), ca.SX.sym("xb1", 21 + 3 * m), ca.SX.sym("e", dim(m))
    plus = ca.Function("plus", [xb, e], [sym.boxplus(sym.unpack(xb, m), e).pack()])
    minus = ca.Function("minus", [xb1, xb], [sym.boxminus(sym.unpack(xb1, m), sym.unpack(xb, m))])
    assert np.abs(np.array(plus(x.pack(), d)).ravel() - y.pack()).max() < 1e-14 * np.abs(y.pack()).max()
    assert np.abs(np.array(minus(y.pack(), x.pack())).ravel() - boxminus(y, x)).max() < 1e-13 * np.abs(d).max()


@pytest.mark.parametrize("m", [0, 2])
def test_u_is_the_derivative_of_a_turn_about_gravity_and_of_a_translation(rng, m):
    r"""
    U's first column is the derivative of boxminus(G X, X) for the rotation G about (0, 0, -1), down, by +\psi at
    \psi = 0, its other three the derivative for the translation G by t, both by CasADi: the sign and the axis of the
    yaw column, not only the span (\Phi U = U and H U = 0 hold for -U too). The axis is written out, not read from
    G_HAT.
    """
    x = random_state(rng, m)
    xb, psi_, t = ca.SX.sym("xb", 21 + 3 * m), ca.SX.sym("psi"), ca.SX.sym("t", 3)
    xs = sym.unpack(xb, m)
    down = ca.DM([0.0, 0.0, -1.0])
    turned = sym.with_group(xs, *csek3.compose(cso3.exp(psi_ * down), [ca.DM.zeros(3)] * (2 + m), xs.R_WB, xs.cols))
    moved = _sym_translate(xs, t)
    f = ca.Function("U", [xb, psi_, t], [ca.jacobian(sym.boxminus(turned, xs), psi_),
                                         ca.jacobian(sym.boxminus(moved, xs), t)])
    yaw, shift = (np.array(v) for v in f(x.pack(), 0.0, np.zeros(3)))
    U = U_matrix(m)
    assert np.abs(yaw.ravel() - U[:, 0]).max() < 1e-15 and np.abs(shift - U[:, 1:]).max() < 1e-14


def test_a_translation_moves_every_contact_and_leaves_the_residuals(rng):
    r"""
    translate moves the base and every contact by t; the transition and kinematic residuals do not change; and
    adjoint_translation is the CasADi derivative of boxminus(G (x \boxplus \delta), G x) in \delta.
    """
    m = 3
    x = random_state(rng, m)
    t = magnitudes(rng, 3)
    moved = translate(x, t)
    assert np.array_equal(moved.p, x.p + t) and np.array_equal(moved.feet, x.feet + t)
    assert np.array_equal(moved.v, x.v) and np.array_equal(moved.R_WB, x.R_WB) and np.array_equal(moved.theta, x.theta)
    a, w, dt = random_imu(rng)
    x1 = boxplus(propagate(x, a, w, dt), 0.05 * rng.normal(size=dim(m)))
    y = rng.normal(size=3 * m)
    f = residuals(m)
    zero = np.zeros(dim(m))
    r, r_moved = (np.array(f["r"](u.pack(), u1.pack(), zero, zero, a, w, dt)[0]).ravel()
                  for u, u1 in ((x, x1), (moved, translate(x1, t))))
    e, e_moved = (np.array(f["e"](u.pack(), zero, y)[0]).ravel() for u in (x, moved))
    assert np.abs(r_moved - r).max() < 1e-12 * max(1.0, np.abs(r).max())
    assert np.abs(e_moved - e).max() < 1e-13 * np.abs(moved.T).max()
    xb, d, tt = ca.SX.sym("xb", 21 + 3 * m), ca.SX.sym("d", dim(m)), ca.SX.sym("t", 3)
    xs = sym.unpack(xb, m)
    out = sym.boxminus(_sym_translate(sym.boxplus(xs, d), tt), _sym_translate(xs, tt))
    J = np.array(ca.Function("Ad", [xb, d, tt], [ca.jacobian(out, d)])(x.pack(), zero, t))
    assert np.abs(J - adjoint_translation(t, m)).max() < 1e-13 * np.abs(t).max()
    assert np.array_equal(adjoint_translation(-t, m) @ adjoint_translation(t, m), np.eye(dim(m)))


@pytest.mark.parametrize("m", [0, 1, 4])
def test_casadi_adjoint_inverse(rng, m):
    """
    sym.adjoint_inv(R, cols) equals Ad_{X^{-1}} of lie/sek3.py to rounding.
    """
    x = random_state(rng, m)
    xb = ca.SX.sym("xb", 21 + 3 * m)
    xs = sym.unpack(xb, m)
    got = np.array(ca.Function("Ad_inv", [xb], [sym.adjoint_inv(xs.R_WB, xs.cols)])(x.pack()))
    expect = sek3.adjoint(*sek3.inverse(x.R_WB, x.T))
    assert np.abs(got - expect).max() < 1e-14 * np.abs(expect).max()
    assert np.abs(got @ sek3.adjoint(x.R_WB, x.T) - np.eye(9 + 3 * m)).max() < 1e-13


def test_casadi_residuals_refuse_states_with_different_contacts():
    """
    A transition residual or a difference between states that carry different contacts is refused, as in numpy: the
    window code must project the transition onto the kept contacts first.
    """
    z2, z1 = ca.SX.sym("z2", 27), ca.SX.sym("z1", 24)
    a, w = ca.SX.sym("a", 3), ca.SX.sym("w", 3)
    with pytest.raises(ValueError):
        sym.transition_residual(sym.unpack(z2, 2), sym.unpack(z1, 1), a, w, 0.005)
    with pytest.raises(ValueError):
        sym.boxminus(sym.unpack(z2, 2), sym.unpack(z1, 1))


def test_a_slip_scale_scales_each_contacts_block_only(rng):
    r"""
    s_j \sigma_c^2 dt I in contact column j's block of Q^L (and s_j \sigma_c^2 I in Q_c), every other entry as without a
    scale; a scale of ones is no scale, bit for bit; a scale of the wrong length or not positive is refused.
    """
    m = 3
    a, w, dt = random_imu(rng)
    scale = np.array([1.0, 7.5, 250.0])
    Phi0, Q0 = transition_matrices(w, a, dt, IMU, SLIP, m)
    Phi1, Q1 = transition_matrices(w, a, dt, IMU, SLIP, m, scale)
    assert np.array_equal(Phi0, Phi1)
    expected = Q0.copy()
    for j in range(m):
        expected[foot(j), foot(j)] *= scale[j]
    assert np.allclose(Q1, expected, rtol=1e-15, atol=0.0)
    assert np.array_equal(transition_matrices(w, a, dt, IMU, SLIP, m, np.ones(m))[1], Q0)
    Qc = Q_c(IMU, SLIP, m, scale)
    assert all(np.array_equal(Qc[foot(j), foot(j)], scale[j] * SLIP.stance[0] * np.eye(3)) for j in range(m))
    for bad in (np.ones(2), np.array([1.0, 0.0, 1.0]), np.array([1.0, np.inf, 1.0])):
        with pytest.raises(ValueError, match="slip scale"):
            transition_matrices(w, a, dt, IMU, SLIP, m, bad)
