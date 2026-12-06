r"""
The moving-horizon estimator of either family: one step's order, the short-interval rule, the path scripts/run.py takes,
and the kinematic noise of correlated contacts, which the invariant EKF refuses at an addition.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from comparisons import covariance_error, larger
from legged_estimation.estimators.bloesch_ekf import BloeschEKF, EkfSettings
from legged_estimation.estimators.bloesch_mhe import bloesch_mhe
from legged_estimation.estimators.hartley_inekf import HartleyInEKF, InekfSettings
from legged_estimation.estimators.hartley_inmhe import hartley_inmhe
from legged_estimation.estimators.moving_horizon import MovingHorizon, WindowSettings
from legged_estimation.evaluation.metrics import solver_numbers
from legged_estimation.inference.diagnostics import stack
from legged_estimation.inference.policies import BloeschGN, Converged, Fixed
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions, factorize
from legged_estimation.lie import so3
from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.sensors import kinematic_covariance
from legged_estimation.pipeline import run_estimator
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.bloesch import factors as bf
from legged_estimation.problems.bloesch import window as bw
from legged_estimation.problems.hartley import factors as hf
from legged_estimation.problems.hartley import window as hw
from legged_estimation.problems.whitening import whitener
from legged_estimation.simulation.bloesch import make_synthetic
from legged_estimation.simulation.hartley import make_hartley
from legged_estimation.simulation.layout import correlated
from settings import RECENTRE_RADIUS_M
from standard_update import standard_update
from bounds import assert_cmp

BLOESCH = BloeschGN(1e-10, 1e-6, 20, 1e-3, 0.5, 1e-4, 30)
HARTLEY = Converged(1e-10, 1e-6, 20, True, 1e-3)
SHARE = 0.6


def bloesch_estimator(log, N: int, policy=BLOESCH, solver=None):
    return bloesch_mhe(WindowSettings(N), log.imu, log.slip, log.kinematics, solver or ReferenceGN(),
                       ReferenceOptions(policy))


def hartley_estimator(log, N: int, policy=HARTLEY, linearization: str = "current", solver=None,
                      radius: float = RECENTRE_RADIUS_M):
    return hartley_inmhe(WindowSettings(N), radius, log.imu, log.slip, log.kinematics,
                         solver or ReferenceGN(),
                         ReferenceOptions(policy), linearization)


FAMILIES = {"bloesch": (lambda **kw: make_synthetic(seed=3, **kw), bloesch_estimator),
            "hartley": (lambda **kw: make_hartley(seed=3, pattern="walk", **kw), hartley_estimator)}


def _same(a, b) -> bool:
    return np.array_equal(a.pack(), b.pack())


class Spy:
    """
    A window solver that records what it was given and hands it to the reference.
    """

    def __init__(self) -> None:
        self.seen = []
        self.inner = ReferenceGN()

    def solve(self, problem, options):
        self.seen.append((len(problem.nodes), options))
        self.last = self.inner.solve(problem, options)
        return self.last


@pytest.mark.parametrize("family", list(FAMILIES))
def test_the_window_grows_to_its_horizon_and_the_solver_gets_its_options(family):
    make, build = FAMILIES[family]
    log = make(steps=12)
    spy = Spy()
    est = build(log, 3, solver=spy)
    est.start(log.x0, log.P0)
    for k in range(log.inputs.steps):
        assert est.step(log.inputs.step(k, 0)).k == k
    assert [n for n, _ in spy.seen] == [1, 2, 3, 4, *[4] * 9]
    assert {id(o) for _, o in spy.seen} == {id(est.options)}
    assert len(est.window.trans) == 3 and len(est.window.kin) == 4


def test_a_settings_error_says_what():
    with pytest.raises(ValueError, match="horizon"):
        MovingHorizon(WindowSettings(-1), None, None, None)


@pytest.mark.parametrize("family", list(FAMILIES))
def test_a_solvers_own_covariance_is_what_the_estimator_holds(family):
    """
    A back-end that returns the newest block keeps it from being computed again; the reference leaves it to
    newest_covariance.
    """
    make, build = FAMILIES[family]
    log = make(steps=3)
    sentinel = np.eye(1)

    class OwnCovariance(Spy):
        def solve(self, problem, options):
            return replace(super().solve(problem, options), newest_covariance=sentinel)

    est = build(log, 1, solver=OwnCovariance())
    est.start(log.x0, log.P0)
    est.step(log.inputs.step(0, 0))
    assert est.working()[1] is sentinel


def test_a_radius_that_is_not_positive_is_refused():
    log = make_hartley(steps=2, seed=3)
    with pytest.raises(ValueError, match="recentre_radius_m"):
        hartley_estimator(log, 1, radius=0.0)


@pytest.mark.parametrize("family", list(FAMILIES))
def test_a_prior_of_the_wrong_shape_is_refused(family):
    make, build = FAMILIES[family]
    log = make(steps=2)
    est = build(log, 1)
    with pytest.raises(ValueError, match="P0 has shape"):
        est.start(log.x0, np.eye(5))


@pytest.mark.parametrize("family", list(FAMILIES))
def test_the_run_path_holds_what_the_estimator_held_and_reported(family):
    """
    A run's rows against the estimator's own working() and reports, written out here and not through the code that
    stores them.
    """
    make, build = FAMILIES[family]
    log = make(steps=30)
    run = run_estimator(build(log, 3), log.inputs, log.x0, log.P0, 0)
    est = build(log, 3)
    est.start(log.x0, log.P0)
    a = run.arrays()
    assert "nu" not in a and "S" not in a and a["success"].all() and a["iterations"].min() >= 1
    for j in range(log.inputs.steps):
        report = est.step(log.inputs.step(j, 0))
        x, P, origin = est.working()
        assert a["status"][j] == report.status and a["success"][j] == report.success
        assert a["iterations"][j] == report.iterations
        if family == "bloesch":
            assert np.array_equal(a["p"][j], x.p) and np.array_equal(a["R"][j],
                                                                     x.R_WB) and np.array_equal(a["feet"][j], x.feet)
            assert np.array_equal(a["P_diag"][j], np.diag(P)) and np.array_equal(a["P_vth"][j], P[3:9, 3:9])
        else:
            common = x.to_bloesch(4)
            assert np.array_equal(a["p"][j], x.p + origin) and np.array_equal(a["R"][j], x.R_WB)
            assert np.array_equal(a["feet"][j], common.feet + origin, equal_nan=True)
            N = hs.N_matrix(x, 4)
            assert np.array_equal(a["P_vth"][j], (N @ P @ N.T)[3:9, 3:9])
            T = hs.adjoint_translation(origin, x.m)
            base = hs.base_index(x.m)
            assert np.array_equal(a["P_base"][j], (T @ P @ T.T)[np.ix_(base, base)])
        assert np.array_equal(a["v"][j], x.v) and np.array_equal(a["b_a"][j], x.b_a) and np.array_equal(a["b_w"][j],
                                                                                                        x.b_w)


def test_a_failed_solve_reaches_the_run():
    """
    A wide attitude prior and a start 2 rad off: the solves that wander are failures in the run's rows and in the count
    of its numbers.
    """
    log = make_hartley(steps=120, seed=7, offset=False, pattern="trot", stale_rate=0.02)
    std = np.sqrt(np.diag(log.P0)).copy()
    std[:3] = 1.0
    start = replace(log.x0, R_WB=so3.exp(np.array([2.0, 0.0, 0.0])) @ log.truth[0].R_WB)
    run = run_estimator(hartley_estimator(log, 10), log.inputs, start, np.diag(std**2), 0)
    a = run.arrays()
    failed = ~a["success"]
    assert failed.any() and not failed.all() and set(a["status"][failed]) == {"max_iterations"}
    assert a["iterations"][failed].max() == HARTLEY.max_steps or (a["iterations"][failed] >= 2).all()
    assert solver_numbers(a["seconds"], a["iterations"], a["status"], a["success"])["failures"] == int(failed.sum())


def test_the_covariance_is_taken_at_the_output_of_the_solve():
    """
    The newest block of the factorization at the output, in the coordinates of the state: the block of the dense
    inverse.
    """
    log = make_synthetic(steps=30, seed=4)
    est = bloesch_estimator(log, 4)
    est.start(log.x0, log.P0)
    for k in range(log.inputs.steps):
        est.step(log.inputs.step(k, 0))
    _, P = est.newest()
    A, _ = stack(est.window.linearize(), est.window.tangent_dims)
    d = bs.dim(4)
    assert covariance_error(P, np.linalg.inv(A.T @ A)[-d:, -d:]) < 1e-7


@pytest.mark.parametrize("radius", [0.05, 0.2])
def test_the_working_frame_changes_nothing_at_any_radius(radius):
    """
    The window in frames that follow the base within 5 cm or 20 cm, against a frame that never moves; world frame.
    """
    log = make_hartley(steps=200, seed=4, pattern="walk", stale_rate=0.03, dropouts=1, offset=False)
    far = hartley_estimator(log, 4, radius=1e9)
    near = hartley_estimator(log, 4, radius=radius)
    for est in (far, near):
        est.start(log.x0, log.P0)
    worst, origins = 0.0, set()
    for k in range(log.inputs.steps):
        far.step(log.inputs.step(k, 0))
        near.step(log.inputs.step(k, 0))
        origins.add(tuple(near.origin))
        # the warm start is within it, the solve moves it a little
        assert np.linalg.norm(near.window.nodes[-1].p) < radius + 0.02
        xa, Pa = far.newest()
        xb, Pb = near.newest()
        assert xa.legs == xb.legs
        worst = larger(worst, np.max(np.abs(hs.boxminus(xa, xb))))
        assert covariance_error(Pb, Pa) < 1e-9
    assert len(origins) > 1
    assert_cmp(f"inmhe.working_frame.radius_{radius}", worst, 1e-10,
               note="max |x boxminus x_far| over 200 steps at N = 4")


@pytest.mark.parametrize("start", [1e3, 1e5])
def test_a_far_start_stays_near_the_rounding_of_the_origin(start):
    """
    A base started far from the world origin: the prior moves the working frame at once, and the run equals the run from
    the origin, the states moved.
    """
    log = make_hartley(steps=120, seed=4, pattern="walk", offset=False)
    t = np.array([start, -start, 0.0])
    a = hartley_estimator(log, 3)
    b = hartley_estimator(log, 3)
    a.start(log.x0, log.P0)
    T = hs.adjoint_translation(t, 0)
    b.start(hs.translate(log.x0, t), T @ log.P0 @ T.T)
    assert np.array_equal(b.origin, hs.translate(log.x0, t).p)
    worst = 0.0
    for k in range(log.inputs.steps):
        a.step(log.inputs.step(k, 0))
        b.step(log.inputs.step(k, 0))
        xa, xb = a.newest()[0], b.newest()[0]
        worst = larger(worst, np.max(np.abs(hs.boxminus(hs.translate(xa, t), xb))))
    assert worst < 1e-9 * max(start, 1e3) / 1e3


def test_one_step_at_n0_on_a_correlated_log_is_the_ekf_update():
    """
    The kinematic noise of the contacts in one stacked covariance: the plain Kalman update and the window's Gauss-Newton
    step agree where the cross blocks are not zero, and a whitener per contact would not.
    """
    log = correlated(make_synthetic(steps=150, seed=2, layout="biped"), SHARE)
    inp = log.inputs
    f = BloeschEKF(EkfSettings(log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    worst = {"mean": 0.0, "covariance": 0.0}
    block_diagonal = 0.0
    for k in range(inp.steps):
        s = inp.step(k, 0)
        if s.interval is not None:
            f.predict(s.interval)
        x_prior, P_prior = f.x, f.P.copy()
        f.update(s.sample)
        x_std, P_std = standard_update(x_prior, P_prior, s.sample, log.kinematics)
        win = bw.measure(bw.first_window(x_prior, P_prior), s.sample, log.kinematics)
        A, _ = stack(win.linearize(), win.tangent_dims)
        moved = win.retract(factorize(win).step())
        worst["mean"] = larger(worst["mean"], np.linalg.norm(bs.boxminus(moved.nodes[0], x_std)))
        worst["covariance"] = larger(worst["covariance"], covariance_error(np.linalg.inv(A.T @ A), P_std))
        if win.kin[0] is not None and len(win.kin[0].legs) == 2:
            R = kinematic_covariance(s.sample.J[list(win.kin[0].legs)], log.kinematics)
            assert np.max(np.abs(R[:3, 3:])) > 0.1 * np.max(np.abs(R))
            W = np.zeros((6, 6))
            W[:3, :3], W[3:, 3:] = whitener(R[:3, :3]), whitener(R[3:, 3:])
            per_contact = replace(win, kin=(replace(win.kin[0], W=W),))
            other = per_contact.retract(factorize(per_contact).step())
            block_diagonal = larger(block_diagonal, np.linalg.norm(bs.boxminus(other.nodes[0], x_std)))
    assert_cmp("correlated.bloesch_n0.mean", worst["mean"], 1e-11,
               note="m = 2, shared joint, one step against the EKF update")
    assert_cmp("correlated.bloesch_n0.covariance", worst["covariance"], 1e-9, note="correlation scale")
    assert block_diagonal > 1e-5


def test_the_invariant_ekf_refuses_a_correlated_addition_and_the_window_takes_it():
    """
    The kinematic noise is stacked over the contacts a step uses: the filter has no joint addition, and refuses a
    correlated one; the window has no such step, and its marginalization holds the stacked noise whatever is added.
    """
    log = correlated(make_hartley(steps=300, seed=2, layout="biped", pattern="four", stale_rate=0.02), SHARE)
    f = HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    with pytest.raises(ValueError, match="correlated"):
        for k in range(log.inputs.steps):
            f.step(log.inputs.step(k, 0))
    est = hartley_estimator(log, 5)
    est.start(log.x0, log.P0)
    joint = 0
    for k in range(log.inputs.steps):
        assert est.step(log.inputs.step(k, 0)).success, k
        for g in est.window.kin:
            joint += g is not None and len(g.legs) == 2
    assert joint > 0


def _correlated_nees(log, build, N: int, burn: int = 40) -> float:
    est = build(log, N)
    est.start(log.x0, log.P0)
    total, dof = 0.0, 0
    for k in range(log.inputs.steps):
        est.step(log.inputs.step(k, 0))
        if k >= burn:
            x, P = est.newest()
            if isinstance(x, hs.State):
                e, J = hs.observable_error(log.truth[k], x), hs.observable_jacobian(x)
                total += e @ np.linalg.solve(J @ P @ J.T, e)
                dof += len(e)
            else:
                V = bs.observable_basis(x)
                e = V.T @ bs.boxminus(log.truth[k], x)
                total += e @ np.linalg.solve(V.T @ P @ V, e)
                dof += len(e)
    return total / dof


@pytest.mark.parametrize("family", list(FAMILIES))
def test_a_correlated_biped_log_gives_a_consistent_window(family):
    """
    The noise truly correlated, the estimator told so: NEES per degree of freedom about one on two contacts. This
    statistic does not see the cross block; the next tests do.
    """
    if family == "bloesch":
        logs = [correlated(make_synthetic(steps=160, seed=s, layout="biped"), SHARE) for s in range(4)]
        build = bloesch_estimator
    else:
        logs = [correlated(make_hartley(steps=160, seed=s, layout="biped", pattern="four"), SHARE) for s in range(4)]
        build = hartley_estimator
    value = float(np.mean([_correlated_nees(log, build, 3) for log in logs]))
    assert_cmp(f"correlated.{family}.nees_per_dof", value, 1.3,
               note="m = 2, shared joint, 4 seeds, N = 3; measured, not tuned")
    assert_cmp(f"correlated.{family}.nees_per_dof_low", value, 0.7, ">=", note="likewise")


def _whitened_noise(log, family: str) -> np.ndarray:
    """
    Returns the factor's own whitener on the measurement's error at the truth, z = W (y - h(truth)), over a log's fresh
    samples.
    """
    inp, out = log.inputs, []
    for k, x in enumerate(log.truth):
        if inp.joint_stale[k]:
            continue
        raw = (inp.y[k] - (x.feet - x.p) @ x.R_WB).ravel()
        if family == "hartley":
            W = hf.kinematic_factor(inp.y[k], inp.J[k], [0, 1], log.kinematics).W
        else:
            W = bf.kinematic_factor(inp.y[k], inp.J[k], np.ones(2, dtype=bool), log.kinematics).W
        out.append(W @ raw)
    return np.array(out)


def _sample_error(z: np.ndarray) -> float:
    return float(np.max(np.abs(z.T @ z / len(z) - np.eye(z.shape[1]))))


def _noise_logs(family: str, seeds=range(4), steps: int = 800):
    if family == "hartley":
        return [make_hartley(steps=steps, seed=s, layout="biped", pattern="four") for s in seeds]
    return [make_synthetic(steps=steps, seed=s, layout="biped") for s in seeds]


@pytest.mark.parametrize("family", list(FAMILIES))
def test_the_noise_of_a_correlated_log_is_what_the_estimator_is_told(family):
    r"""
    W (y - h(truth)) has the identity for its sample covariance over the log: the draws and the J of
    simulation/layout.py correlated agree, and a whitener per contact, or a cross block the J does not state, would not
    pass. Over 4 x 800 samples the sampling error stays below 0.08 on the right recipe, above 0.24 on every wrong one.
    """
    logs = [correlated(log, SHARE) for log in _noise_logs(family)]
    joint = _sample_error(np.vstack([_whitened_noise(log, family) for log in logs]))
    assert_cmp(f"correlated.{family}.whitened_noise", joint, 0.15,
               note="max |S - I| of W (y - h(truth)), 4 x 800 samples")
    told_apart = _sample_error(np.vstack([_per_contact_noise(log, family) for log in logs]))
    assert told_apart > 0.2, told_apart


def _per_contact_noise(log, family: str) -> np.ndarray:
    """
    The same statistic with each contact's own whitener: the cross block of the noise stays in the sample.
    """
    inp, out = log.inputs, []
    for k, x in enumerate(log.truth):
        if inp.joint_stale[k]:
            continue
        raw = inp.y[k] - (x.feet - x.p) @ x.R_WB
        R = kinematic_covariance(inp.J[k], log.kinematics)
        out.append(np.concatenate([whitener(R[:3, :3]) @ raw[0], whitener(R[3:, 3:]) @ raw[1]]))
    return np.array(out)


def test_the_body_frame_difference_of_two_correlated_contacts_is_consistent():
    r"""
    NEES of the two contacts' body-frame difference on Hartley's log: the statistic that sees the cross block through a
    solve. Told per contact it reads about 0.75 and with independent draws about 1.45; right, each of 4 seeds lies in
    0.95-1.07.
    """
    values = []
    for seed in range(4):
        log = correlated(make_hartley(steps=160, seed=seed, layout="biped", pattern="four"), SHARE)
        est = hartley_estimator(log, 3)
        est.start(log.x0, log.P0)
        total, dof = 0.0, 0
        for k in range(log.inputs.steps):
            est.step(log.inputs.step(k, 0))
            if k < 40:
                continue
            x, P = est.newest()
            assert x.m == 2, k
            e, J = hs.observable_error(log.truth[k], x), hs.observable_jacobian(x)
            D = np.zeros((3, len(e)))
            D[:, 5:8], D[:, 8:11] = np.eye(3), -np.eye(3)
            total += (D @ e) @ np.linalg.solve(D @ J @ P @ J.T @ D.T, D @ e)
            dof += 3
        values.append(total / dof)
    value = float(np.mean(values))
    assert_cmp("correlated.hartley.contact_difference_nees", value, 1.25,
               note=f"per dof, 4 seeds {np.round(values, 3).tolist()}")
    assert_cmp("correlated.hartley.contact_difference_nees_low", value, 0.85, ">=", note="told per contact: 0.75")


def test_one_step_of_a_hartley_window_with_a_correlated_addition_is_the_kalman_update():
    r"""
    The window-level oracle the filter cannot give, as the invariant EKF refuses this: two contacts sharing a joint, an
    arbitrary correlated prior, one Gauss-Newton step against a Kalman update with the joint R written here, mean and
    covariance.
    """
    log = correlated(make_hartley(steps=5, seed=2, layout="biped", pattern="four"), SHARE)
    g = np.random.default_rng(0)
    x = hs.State(R_WB=log.x0.R_WB, v=log.x0.v, p=log.x0.p, feet=log.truth[0].feet.copy(), legs=(0, 1), b_w=log.x0.b_w,
                 b_a=log.x0.b_a)
    d = hs.dim(2)
    A = g.normal(size=(d, d))
    P = A @ A.T * 1e-4 + 1e-5 * np.eye(d)
    y, J = log.inputs.y[0], log.inputs.J[0]
    R = kinematic_covariance(J, log.kinematics)
    assert np.max(np.abs(R[:3, 3:])) > 0.1 * np.max(np.abs(R))
    win = hw.HartleyWindow(nodes=(x,), arrival=SqrtArrival(x, whitener(P), np.arange(d), np.zeros(d)),
                           kin=(hf.Kinematic(y, (0, 1), whitener(R)),))
    moved = win.retract(factorize(win).step())
    H = np.zeros((6, d))
    r = np.zeros(6)
    for i in range(2):
        H[3 * i : 3 * i + 3, hs.P_], H[3 * i : 3 * i + 3, hs.foot(i)] = x.R_WB.T, -x.R_WB.T
        r[3 * i : 3 * i + 3] = y[i] - x.R_WB.T @ (x.feet[i] - x.p)
    K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
    delta = -K @ r
    posterior = (np.eye(d) - K @ H) @ P
    Jw, _ = stack(win.linearize(), win.tangent_dims)
    mean = float(np.max(np.abs(hs.boxminus(moved.nodes[0], x) - delta)))
    assert_cmp("correlated.hartley_n0.mean", mean, 1e-12,
               note="one step against a Kalman update with the joint R written in the test")
    assert_cmp("correlated.hartley_n0.covariance", covariance_error(np.linalg.inv(Jw.T @ Jw), posterior), 1e-10,
               note="correlation scale")
    W = np.zeros((6, 6))
    W[:3, :3], W[3:, 3:] = whitener(R[:3, :3]), whitener(R[3:, 3:])
    apart = replace(win, kin=(hf.Kinematic(y, (0, 1), W),))
    assert np.max(np.abs(hs.boxminus(apart.retract(factorize(apart).step()).nodes[0], x) - delta)) > 1e-8


def test_a_quadruped_with_correlated_contacts_moves_its_base():
    """
    With two contacts in stance together the cross block reaches the base and the biases, which the biped's log, one
    contact down at a time, cannot show: the joint whitener against one per contact, in posterior standard deviations.
    """
    log = correlated(make_synthetic(steps=150, seed=2), SHARE)
    inp = log.inputs
    f = BloeschEKF(EkfSettings(log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    moved = 0.0
    for k in range(inp.steps):
        s = inp.step(k, 0)
        if s.interval is not None:
            f.predict(s.interval)
        x_prior, P_prior = f.x, f.P.copy()
        f.update(s.sample)
        win = bw.measure(bw.first_window(x_prior, P_prior), s.sample, log.kinematics)
        if win.kin[0] is None or len(win.kin[0].legs) < 2:
            continue
        legs = win.kin[0].legs
        R = kinematic_covariance(s.sample.J[list(legs)], log.kinematics)
        W = np.zeros_like(R)
        for r in range(len(legs)):
            W[3 * r : 3 * r + 3, 3 * r : 3 * r + 3] = whitener(R[3 * r : 3 * r + 3, 3 * r : 3 * r + 3])
        joint = win.retract(factorize(win).step())
        apart = replace(win, kin=(replace(win.kin[0], W=W),))
        apart = apart.retract(factorize(apart).step())
        d = bs.boxminus(joint.nodes[0], apart.nodes[0])
        base = bs.base_and_biases(4)
        moved = larger(moved, np.max(np.abs(d[base]) / np.sqrt(np.diag(f.P)[base])))
    assert moved > 1e-2


def test_correlated_keeps_each_contacts_covariance_and_draws():
    log = make_hartley(steps=100, seed=5, layout="biped", stale_rate=0.1)
    c = correlated(log, SHARE)
    assert c.inputs.y.shape == log.inputs.y.shape and c.inputs.J.shape == (101, 2, 3, 9)
    R = kinematic_covariance(c.inputs.J[0], c.kinematics)
    assert np.max(np.abs(R[:3, :3] - log.R_contacts[0])) < 1e-15 and np.max(np.abs(R[3:,
                                                                                     3:] - log.R_contacts[1])) < 1e-15
    assert np.max(np.abs(R[:3, 3:] - SHARE**2 * np.linalg.cholesky(log.R_contacts[0])
                         @ np.linalg.cholesky(log.R_contacts[1]).T)) < 1e-15
    stale = np.flatnonzero(c.inputs.joint_stale)
    assert stale.size and all(np.array_equal(c.inputs.y[k], c.inputs.y[k - 1]) for k in stale)
    # the first contact is the first column of the Cholesky factor: it keeps its noise
    fresh = np.flatnonzero(~c.inputs.joint_stale)
    assert np.max(np.abs(c.inputs.y[fresh, 0] - log.inputs.y[fresh, 0])) < 1e-14
    assert np.max(np.abs(c.inputs.y[fresh, 1] - log.inputs.y[fresh, 1])) > 1e-6
    with pytest.raises(ValueError, match="share"):
        correlated(log, 1.0)


def test_one_step_fixed_at_n0_keeps_a_filters_order():
    """
    The order of one step with Fixed(1): the window holds one state, and the step's report says one step.
    """
    log = make_hartley(steps=6, seed=3)
    est = hartley_estimator(log, 0, policy=Fixed(1), linearization="step_prior")
    est.start(log.x0, log.P0)
    reports = [est.step(log.inputs.step(k, 0)) for k in range(log.inputs.steps)]
    assert all(r.status == "one_step" and r.iterations == 1 and r.success and r.nu is None for r in reports)
    assert len(est.window.nodes) == 1
