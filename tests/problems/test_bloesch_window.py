r"""
Bloesch's window against docs/contact_aided_mhe.md and the plain EKF where they must agree:
    N = 0, one Gauss-Newton step from a correlated prior is the plain Kalman update, mean and covariance, with partial
    contacts and correlated noise; on two contacts too;
    the residuals at any increment, and the transition's whitener kept;
    sliding against not sliding, QR against the Schur complement;
    the body-frame residuals give A_r U = 0 at window solutions;
    the invariant arrival has W_0 \Xi = T_22 and, from a prior without information along U, stays without it after many
    slides;
    NEES of the newest state on logs of the model, with a wrong kinematic covariance caught.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from comparisons import covariance_error, larger, state_error
from legged_estimation.estimators.bloesch_ekf import BloeschEKF, EkfSettings
from legged_estimation.estimators.bloesch_mhe import bloesch_mhe
from legged_estimation.estimators.moving_horizon import WindowSettings
from legged_estimation.inference.diagnostics import stack
from legged_estimation.inference.policies import BloeschGN, Fixed
from legged_estimation.inference.protocol import Solution
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions, factorize
from legged_estimation.lie import so3
from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.bloesch.process import F_matrix, Q_body, Q_world, foot_densities, propagate
from legged_estimation.models.sensors import Interval, kinematic_covariance
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.bloesch import factors as bf
from legged_estimation.problems.bloesch import window as bw
from legged_estimation.problems.elimination import eliminate_first
from legged_estimation.problems.whitening import whitener
from legged_estimation.simulation.bloesch import make_synthetic, make_walking
from bounds import assert_cmp
from standard_update import standard_predict, standard_update

POLICY = BloeschGN(1e-10, 1e-6, 20, 1e-3, 0.5, 1e-4, 30)


def relative(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(np.max(np.abs(b)), 1e-300))


def mhe(log, N: int, policy=POLICY, solver=None, options=None):
    return bloesch_mhe(WindowSettings(N), log.imu, log.slip, log.kinematics, solver or ReferenceGN(),
                       options or ReferenceOptions(policy))


def run(log, N: int, **kwargs):
    est = mhe(log, N, **kwargs)
    est.start(log.x0, log.P0)
    for k in range(log.inputs.steps):
        yield k, est, est.step(log.inputs.step(k, 0))


def window_at(log, N: int, k_stop: int, **kwargs) -> bw.BloeschWindow:
    for k, est, _ in run(log, N, **kwargs):
        if k == k_stop:
            return est.window
    raise AssertionError(f"the log ends before {k_stop}")


def unsolved(log, n: int, start: int) -> bw.BloeschWindow:
    """
    Returns a window over n states, the first solved, the others as propagated: it has non-zero residuals.
    """
    w = window_at(log, 100, start)
    inp = log.inputs
    for k in range(start + 1, start + n):
        s = inp.step(k, 0)
        w = bw.measure(bw.append(w, s.interval, log.imu, log.slip), s.sample, log.kinematics)
    return w


def _with_partial_contacts_and_rotated_noise(log):
    """
    Irregular subsets of contacts on 30 samples, the stale-sample rule's row selection, and each contact's noise
    rotated, so that R_meas is not diagonal.
    """
    use = log.inputs.kin_use.copy()
    use[10:40:2] = [False, True, False, True]
    use[11:41:2] = [True, False, True, False]
    turned = np.stack([so3.exp(a) @ log.inputs.J[0, i] for i,
                       a in enumerate(np.array([[0.3, 0.1, 0.0], [0.0, -0.4, 0.2], [0.1, 0.0, 0.5],
                                                [-0.2, 0.3, 0.1]]))])
    return replace(log, inputs=replace(log.inputs, kin_use=use, J=np.repeat(turned[None], log.inputs.steps, axis=0)))


def _ekf_against_one_step(log, key: str) -> None:
    """
    At every step, the window of the EKF's correlated prior and that sample's kinematics, one Gauss-Newton step, against
    the plain Kalman update of that prior.
    """
    inp = log.inputs
    f = BloeschEKF(EkfSettings(log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    worst = {"mean": 0.0, "covariance": 0.0}
    for k in range(inp.steps):
        s = inp.step(k, 0)
        if s.interval is not None:
            f.predict(s.interval)
        x_prior, P_prior = f.x, f.P.copy()
        f.update(s.sample)
        x_std, P_std = standard_update(x_prior, P_prior, s.sample, log.kinematics)
        win = bw.measure(bw.first_window(x_prior, P_prior), s.sample, log.kinematics)
        A, _ = stack(win.linearize(), win.tangent_dims)
        win = win.retract(factorize(win).step())
        worst["mean"] = larger(worst["mean"], np.linalg.norm(bs.boxminus(win.nodes[0], x_std)))
        worst["covariance"] = larger(worst["covariance"], covariance_error(np.linalg.inv(A.T @ A), P_std))
    assert_cmp(f"{key}.mean", worst["mean"], 1e-11,
               note="|x boxminus x_f|, one Gauss-Newton step against the plain Kalman update; W_0 holds \\Xi^+")
    assert_cmp(f"{key}.covariance", worst["covariance"], 1e-10, note="the Hessian at the prior, correlation scale")


def test_n0_one_gauss_newton_step_is_the_ekf_update():
    log = _with_partial_contacts_and_rotated_noise(make_synthetic(steps=150, seed=2))
    assert np.max(np.abs(kinematic_covariance(log.inputs.J[0, :1], log.kinematics)[0, 1:])) > 0.0
    _ekf_against_one_step(log, "n0.bloesch.quadruped")


def test_n0_one_gauss_newton_step_is_the_ekf_update_on_two_contacts():
    _ekf_against_one_step(make_synthetic(steps=150, seed=2, layout="biped"), "n0.bloesch.biped")


def test_the_first_window_is_the_prior_in_the_arrivals_coordinates():
    r"""
    W_0 = W \Xi^+, so W_0 \Xi = W: at its anchor the arrival's Jacobian is the prior's square-root information.
    """
    log = make_synthetic(steps=5, seed=3)
    b = bw.first_window(log.x0, log.P0)
    assert relative(b.linearize()[0].J[0], whitener(log.P0)) < 1e-11
    assert b.arrival.W0.shape == (bs.dim(4), bs.dim(4) + 1)


def test_the_arrival_jacobian_is_the_derivative_at_the_current_state(rng):
    r"""
    The arrival's Jacobian follows the iterate: W_0 d\xi/d\delta at the current state; \Xi has full rank, and its
    invariants' rows hold U in their kernel.
    """
    log = make_synthetic(steps=5, seed=3)
    x = bs.boxplus(log.x0, 0.3 * rng.normal(size=bs.dim(4)))
    d = bs.dim(4)
    arrival = SqrtArrival(log.x0, np.eye(d + 1), np.arange(d + 1), np.zeros(d + 1))
    _, J = bf.arrival_residual(arrival, x)
    Xi = bf.invariant_jacobian(x)
    assert relative(J, Xi) < 1e-12
    assert Xi.shape == (d + 1, d)
    assert np.linalg.matrix_rank(Xi) == d
    assert np.max(np.abs(Xi[: 12 + 3 * 4] @ bs.U_matrix(x))) < 1e-12


def test_the_left_inverse_is_the_moore_penrose_one(rng):
    Xi = bf.invariant_jacobian(make_synthetic(steps=2, seed=1).x0)
    Xi_plus = bf.left_inverse(Xi)
    assert np.max(np.abs(Xi_plus @ Xi - np.eye(Xi.shape[1]))) < 1e-13
    assert relative(Xi_plus, np.linalg.pinv(Xi)) < 1e-12
    # the transpose is not an inverse: the arrival would not keep the information it carries
    assert np.max(np.abs(Xi.T @ Xi - np.eye(Xi.shape[1]))) > 1e-1
    W = rng.normal(size=(Xi.shape[1], Xi.shape[1]))
    assert relative(W @ Xi_plus @ Xi, W) < 1e-12


def test_the_transition_whitener_is_kept_and_its_q_is_evaluated_at_creation(rng):
    """
    Q_B when the factor is created, at the current estimate of x_j; it does not follow the iterate.
    """
    log = make_synthetic(steps=5, seed=4)
    s = log.inputs.step(1, 0)
    x = log.x0
    t = bf.transition_factor(x, s.interval, log.imu, log.slip)
    Q = Q_body(x, s.interval.w, s.interval.dt, log.imu, foot_densities(s.interval.stance, log.slip))
    assert np.array_equal(t.W, whitener(Q))
    x1 = propagate(x, s.interval.a, s.interval.w, s.interval.dt)
    moved = bs.boxplus(x, 0.1 * rng.normal(size=bs.dim(x.m)))
    W = t.W.copy()
    e0, _, _ = bf.transition_residual(t, x, x1)
    assert np.max(np.abs(e0)) < 1e-9  # the warm start
    bf.transition_residual(t, moved, x1)
    assert np.array_equal(t.W, W)
    other = bf.transition_factor(moved, s.interval, log.imu, log.slip)
    assert relative(other.W, W) > 1e-10  # Q_B follows the gyro bias weakly: dt^3 |dw| sigma^2


def test_the_transition_jacobian_is_the_filter_at_a_zero_residual():
    r"""
    At a zero residual, -A_1^{-1} A_0 is the transition F of the filter: the same model in the two forms, each through
    its own frame (the residual is in the body frame of x_j).
    """
    log = make_synthetic(steps=5, seed=4)
    s = log.inputs.step(1, 0)
    x, i = log.x0, s.interval
    x1 = propagate(x, i.a, i.w, i.dt)
    t = bf.Transition(i.a, i.w, i.dt, np.eye(bs.dim(x.m)))
    e, A0, A1 = bf.transition_residual(t, x, x1)
    assert np.max(np.abs(e)) < 1e-13
    assert relative(-np.linalg.solve(A1, A0), F_matrix(x, i.a, i.w, i.dt)) < 1e-9


def test_q_body_and_q_world_are_the_same_noise():
    """
    The body-frame residual's noise, mapped by the same Jacobian, is the filter's Q.
    """
    log = make_synthetic(steps=5, seed=4)
    s = log.inputs.step(1, 0)
    x, i = log.x0, s.interval
    slip = foot_densities(i.stance, log.slip)
    x1 = propagate(x, i.a, i.w, i.dt)
    _, _, A1 = bf.transition_residual(bf.Transition(i.a, i.w, i.dt, np.eye(bs.dim(x.m))), x, x1)
    M = np.linalg.inv(A1)
    assert relative(M @ Q_body(x, i.w, i.dt, log.imu, slip) @ M.T, Q_world(x, i.w, i.dt, log.imu, slip)) < 1e-8


def test_the_kinematic_noise_is_stacked_over_the_contacts_used(rng):
    log = make_synthetic(steps=5, seed=4)
    x = log.x0
    y = rng.normal(size=(4, 3))
    J = rng.normal(size=(4, 3, 12))
    J[2:] = 0.0
    from legged_estimation.models.sensors import KinematicNoise

    noise = KinematicNoise(sigma2_q=1e-2, sigma2_kin=np.array([1e-3, 2e-3, 3e-3]))
    use = np.array([True, True, False, True])
    f = bf.kinematic_factor(y, J, use, noise)
    assert f.legs == (0, 1, 3)
    e, H = bf.kinematic_residual(f, x)
    Sigma = kinematic_covariance(J[[0, 1, 3]], noise)
    raw = np.concatenate([y[i] - x.R_WB.T @ (x.feet[i] - x.p) for i in f.legs])
    assert e @ e == pytest.approx(raw @ np.linalg.solve(Sigma, raw), rel=1e-11)
    assert not np.any(H[:, bs.foot(2)])
    assert bf.kinematic_factor(y, J, np.zeros(4, dtype=bool), noise) is None


def test_sliding_equals_not_sliding_and_qr_equals_schur():
    w = unsolved(make_synthetic(steps=40, seed=6), 5, 4)
    slid = w.marginalize_oldest()
    a = w.retract(factorize(w).step())
    b = slid.retract(factorize(slid).step())
    for x, y in zip(a.nodes[1:], b.nodes, strict=True):
        assert np.linalg.norm(bs.boxminus(x, y)) < 1e-12
    blocks = [b for b in w.linearize() if 0 in b.nodes]
    d = bs.dim(4)
    rows = []
    for block in blocks:
        J1 = block.J[1] if len(block.nodes) == 2 else np.zeros((len(block.e), d))
        rows.append(np.hstack([block.J[0], J1]))
    At = np.vstack(rows)
    et = np.concatenate([block.e for block in blocks])
    L, n_ = At.T @ At, -At.T @ et
    S = L[d:, d:] - L[d:, :d] @ np.linalg.solve(L[:d, :d], L[:d, d:])
    s = n_[d:] - L[d:, :d] @ np.linalg.solve(L[:d, :d], n_[:d])
    e0, A0 = bf.arrival_residual(slid.arrival, slid.nodes[0])
    assert relative(A0.T @ A0, S) < 3e-10
    assert relative(-A0.T @ e0, s) < 3e-12


def test_a_window_that_has_slid_marginalizes_through_a_stance_flip():
    """
    An arrival with an offset, and a stance that flips inside the window (the windows above have neither).
    """
    log = make_synthetic(steps=40, seed=6)
    w = window_at(log, 3, 8)
    for k in range(9, 13):
        s = log.inputs.step(k, 0)
        w = bw.measure(bw.append(w, s.interval, log.imu, log.slip), s.sample, log.kinematics)
    assert np.any(w.arrival.c0) and max(np.ptp([t.W[bs.foot(i).start,
                                                    bs.foot(i).start] for t in w.trans]) for i in range(4)) > 1e3
    slid = w.marginalize_oldest()
    a, b = w.retract(factorize(w).step()), slid.retract(factorize(slid).step())
    for x, y in zip(a.nodes[1:], b.nodes, strict=True):
        assert np.linalg.norm(bs.boxminus(x, y)) < 1e-14
    d = bs.dim(4)
    blocks = [block for block in w.linearize() if 0 in block.nodes]
    At = np.vstack([np.hstack([block.J[0], block.J[1] if len(block.nodes) == 2 else np.zeros((len(block.e),
                                                                                              d))])
                                                                                              for block in blocks])
    et = np.concatenate([block.e for block in blocks])
    L, n_ = At.T @ At, -At.T @ et
    S = L[d:, d:] - L[d:, :d] @ np.linalg.solve(L[:d, :d], L[:d, d:])
    s = n_[d:] - L[d:, :d] @ np.linalg.solve(L[:d, :d], n_[:d])
    e0, A0 = bf.arrival_residual(slid.arrival, slid.nodes[0])
    assert relative(A0.T @ A0, S) < 3e-10
    assert relative(-A0.T @ e0, s) < 3e-12


def test_one_prediction_is_one_marginalization():
    r"""
    The posterior on x_k as arrival plus the transition to f(x_k), marginalized: the information of the plain EKF's
    prediction, F at the posterior, in the arrival's coordinates, W_0 \Xi.
    """
    log = make_synthetic(steps=80, seed=6)
    inp = log.inputs
    x, P = standard_update(log.x0, log.P0, inp.step(0, 0).sample, log.kinematics)
    for k in range(1, inp.steps):
        s = inp.step(k, 0)
        win = bw.append(bw.first_window(x, P), s.interval, log.imu, log.slip).marginalize_oldest()
        _, T = bf.arrival_residual(win.arrival, win.nodes[0])
        x, P = standard_predict(x, P, s.interval, log.imu, log.slip)
        assert np.array_equal(win.nodes[0].pack(), x.pack()), k
        L = np.linalg.cholesky(P)
        D = np.linalg.solve(L, np.linalg.solve(L, np.linalg.inv(T.T @ T) - P).T)
        assert np.max(np.abs(np.linalg.eigvalsh(0.5 * (D + D.T)))) < 1e-10, k
        assert np.max(np.abs(win.arrival.c0)) < 1e-11, k
        x, P = standard_update(x, P, s.sample, log.kinematics)


def test_the_invariant_arrival_carries_the_marginal_in_its_coordinates():
    r"""
    W_0 \Xi = T_22, row for row, T_22 from the elimination of the same three factors: the same cost to first order.
    \Xi^\top in place of \Xi^+ would not be.
    """
    w = unsolved(make_synthetic(steps=40, seed=6), 5, 4)
    slid = w.marginalize_oldest()
    a = slid.arrival
    Xi = bf.invariant_jacobian(slid.nodes[0])
    d = bs.dim(4)
    T22, c0 = eliminate_first([b for b in w.linearize() if 0 in b.nodes], d, list(range(d)))
    assert relative(a.W0 @ Xi, T22) < 1e-14
    assert np.array_equal(a.c0, c0)
    _, J = bf.arrival_residual(a, slid.nodes[0])
    assert relative(J, T22) < 1e-14
    assert relative(T22 @ Xi.T @ Xi, T22) > 1e-2


def test_a_window_comes_back_from_its_arrays():
    w = unsolved(make_synthetic(steps=40, seed=6), 5, 4)
    back = bw.window_from_arrays(w.to_arrays())
    for a, b in zip(w.linearize(), back.linearize(), strict=True):
        assert a.kind == b.kind and a.nodes == b.nodes and np.array_equal(a.e, b.e)
        assert all(np.array_equal(x, y) for x, y in zip(a.J, b.J, strict=True))


def test_the_cost_is_half_the_squared_residuals_and_a_step_lowers_it():
    w = unsolved(make_synthetic(steps=40, seed=6), 5, 4)
    e = np.concatenate([b.e for b in w.linearize()])
    assert w.cost() == pytest.approx(0.5 * e @ e, rel=1e-14)
    assert w.retract(factorize(w).step()).cost() < w.cost()


def test_the_body_frame_residuals_keep_position_and_yaw_unobservable():
    w = window_at(make_synthetic(steps=40, seed=7), 5, 40)
    blocks = [b for b in w.linearize() if b.kind != "arrival"]
    A_r, _ = stack(blocks, w.tangent_dims)
    assert_cmp("nullspace.bloesch.first",
               float(np.max(np.abs(A_r @ w.unobservable_directions())) / np.max(np.abs(A_r))),
               1e-12, note="|A_r U| / max |A_r| at a window solution")


class MinimumNorm:
    r"""
    Minimum-norm Gauss-Newton steps, for a window flat along U.
    """

    def solve(self, problem, options) -> Solution:
        for _ in range(3):
            A, e = stack(problem.linearize(), problem.tangent_dims)
            delta = np.linalg.lstsq(A, -e, rcond=None)[0]
            problem = problem.retract(np.split(delta, np.cumsum(problem.tangent_dims)[:-1]))
        return Solution(problem, "ok", True, 3, None, np.eye(1), "final", 0.0)


def _leaks_along_u(steps: int = 200) -> list[float]:
    r"""
    The second nullspace test (docs/contact_aided_mhe.md): from a prior without information along U, |A U| / max |A| of
    the whole window after each solve.
    """
    log = make_walking(steps=steps, seed=4)
    M = whitener(log.P0)
    U, Lam = bs.U_matrix(log.x0), M.T @ M
    M0 = M @ (np.eye(bs.dim(4)) - U @ np.linalg.solve(U.T @ Lam @ U, U.T @ Lam))
    W0 = bf.in_arrival_coordinates(M0, log.x0)
    est = mhe(log, 4, solver=MinimumNorm(), options=object())
    est.start(log.x0, log.P0)
    a = est.window.arrival
    est.window = replace(est.window, arrival=SqrtArrival(a.anchor, W0, a.S0, a.c0))
    out = []
    for k in range(log.inputs.steps):
        est.step(log.inputs.step(k, 0))
        A, _ = stack(est.window.linearize(), est.window.tangent_dims)
        out.append(float(np.max(np.abs(A @ est.window.unobservable_directions())) / np.max(np.abs(A))))
    return out


def test_the_invariant_arrival_gains_no_information_along_u():
    assert_cmp("nullspace.bloesch.second.invariant", float(np.max(_leaks_along_u())), 1e-14,
               note="|A U| / max |A|, all slides")


def _nees(log, N: int = 3, burn: int = 40, J_scale: float = 1.0) -> float:
    inputs = replace(log.inputs, J=log.inputs.J * J_scale)
    est = mhe(log, N)
    est.start(log.x0, log.P0)
    values = []
    for k in range(inputs.steps):
        est.step(inputs.step(k, 0))
        if k >= burn:
            x, P = est.newest()
            V = bs.observable_basis(x)
            e = V.T @ bs.boxminus(log.truth[k], x)
            values.append(e @ np.linalg.solve(V.T @ P @ V, e))
    return float(np.mean(values))


def test_the_window_is_consistent_on_two_contacts():
    logs = [make_synthetic(steps=160, seed=s, layout="biped") for s in range(4)]
    dof = bs.dim(2) - 4
    value = float(np.mean([_nees(log) for log in logs])) / dof
    assert_cmp("biped.mhe.nees_per_dof", value, 1.3, note="N = 3, 4 seeds, invariant arrival; measured, not tuned")
    assert_cmp("biped.mhe.nees_per_dof_low", value, 0.7, ">=", note="likewise")


def test_the_window_is_consistent_and_a_wrong_kinematic_covariance_is_caught():
    logs = [make_synthetic(steps=160, seed=s) for s in range(4)]
    assert 0.8 * 23 <= np.mean([_nees(log) for log in logs]) <= 1.25 * 23
    assert np.mean([_nees(log, J_scale=np.sqrt(log.inputs.dt)) for log in logs]) > 2 * 23


def test_one_correction_of_the_estimator_at_n0_starts_from_the_ekf_prior():
    r"""
    The first step of the estimator: the prior as its arrival, the first sample's kinematics, one Gauss-Newton step
    against the plain Kalman update.
    """
    log = make_synthetic(steps=3, seed=9)
    est = mhe(log, 0, policy=Fixed(1))
    est.start(log.x0, log.P0)
    est.step(log.inputs.step(0, 0))
    x, _ = standard_update(log.x0, log.P0, log.inputs.step(0, 0).sample, log.kinematics)
    assert state_error(bs.boxminus(est.window.nodes[0], x), np.zeros(bs.dim(4))) < 1e-11


def test_the_window_refuses_what_it_cannot_be():
    log = make_synthetic(steps=2, seed=1)
    with pytest.raises(ValueError, match="Nothing to marginalize"):
        bw.first_window(log.x0, log.P0).marginalize_oldest()
    window = bw.first_window(log.x0, log.P0)
    i = log.inputs.step(1, 0).interval
    for dt in (0.0, -1e-3):
        with pytest.raises(ValueError, match="cannot add a state"):
            bw.append(window, replace(i, dt=dt), log.imu, log.slip)
    with pytest.raises(ValueError, match="use flags name 3 contacts"):
        bf.kinematic_factor(log.inputs.y[0], log.inputs.J[0], np.ones(3, dtype=bool), log.kinematics)


def test_a_sample_that_uses_no_contact_leaves_its_node_without_a_factor():
    """
    A node whose sample uses nothing inside a sliding window: a window of nodes with and without kinematics, every solve
    succeeding.
    """
    log = make_synthetic(steps=40, seed=3)
    use = log.inputs.kin_use.copy()
    use[[12, 13, 25]] = False
    log = replace(log, inputs=replace(log.inputs, kin_use=use))
    held = 0
    for _, est, report in run(log, 4):
        assert report.success
        held += any(f is None for f in est.window.kin)
    assert held >= 9


def test_a_real_window_retreats_when_its_full_step_does_not_contract(monkeypatch):
    """
    Independent 1 rad attitude offsets make the rule fire: the increments a retreat scales reach the window's retract as
    a list of arrays, and the run goes on to convergence or its cap with its cost lower than where it started.
    """
    w = window_at(make_synthetic(steps=60, seed=5), 5, 60)
    g = np.random.default_rng(3)
    nodes = []
    for x in w.nodes:
        d = np.zeros(bs.dim(x.m))
        u = g.normal(size=3)
        d[bs.TH_] = u / np.linalg.norm(u)
        nodes.append(bs.boxplus(x, d))
    shaken = replace(w, nodes=tuple(nodes))
    calls = []
    original = bw.BloeschWindow.cost
    monkeypatch.setattr(bw.BloeschWindow, "cost", lambda self: calls.append(1) or original(self))
    out = ReferenceGN().solve(shaken, ReferenceOptions(POLICY))
    assert calls and out.success
    assert original(out.problem) == pytest.approx(original(w), rel=1e-10)


def test_a_swing_contact_has_a_large_density_on_the_interval(rng):
    """
    The interval's stance flags reach the whitener: a contact out of stance on the interval has the swing density.
    """
    log = make_synthetic(steps=5, seed=4)
    x = log.x0
    i = Interval(np.array([0.0, 0.0, 9.81]), np.zeros(3), 0.005, np.array([True, False, True, True]))
    t = bf.transition_factor(x, i, log.imu, log.slip)
    W = t.W
    block = W[bs.foot(1), bs.foot(1)]
    other = W[bs.foot(0), bs.foot(0)]
    assert np.max(np.abs(block)) < 1e-2 * np.max(np.abs(other))
