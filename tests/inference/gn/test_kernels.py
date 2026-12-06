r"""
The kernels as estimators: step by step against the Python estimator with the same policy on synthetic logs, N = 0
against the invariant EKF, the two nullspace tests through the kernel's own rows, the working frame far from the origin,
short intervals, and what a failure leaves. A bound sits above what is read, by far on some rows.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from comparisons import base_distance, covariance_rows_error, larger
from legged_estimation.estimators.bloesch_mhe import bloesch_mhe
from legged_estimation.estimators.gn_session import BloeschSession, HartleySession
from legged_estimation.estimators.hartley_inmhe import hartley_inmhe
from legged_estimation.estimators.moving_horizon import WindowSettings
from legged_estimation.inference import policies
from legged_estimation.inference.gn import kernel_module, policy_fields
from legged_estimation.inference.policies import BloeschGN, Converged, Fixed, P3
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions
from legged_estimation.lie import sek3
from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.sensors import contact_step
from legged_estimation.pipeline import run_estimator
from legged_estimation.problems.elimination import UndeterminedNode
from legged_estimation.simulation.bloesch import make_synthetic, make_walking
from legged_estimation.simulation.hartley import make_hartley
from legged_estimation.simulation.layout import correlated
from settings import RECENTRE_RADIUS_M
from window_logs import BLOESCH, HARTLEY, SHARE
from bounds import assert_cmp

pytestmark = pytest.mark.gn
LOGS = {"quadruped": dict(layout="quadruped", pattern="walk", dropouts=2, flags=2, stale_rate=0.03),
        "biped": dict(layout="biped", pattern="trot", dropouts=2, flags=2, stale_rate=0.03),
        "trot": dict(layout="quadruped", pattern="trot", dropouts=2, flags=2, stale_rate=0.03),
        "four": dict(layout="quadruped", pattern="four", stale_rate=0.03)}


def _hartley_session(log, horizon, policy, radius=RECENTRE_RADIUS_M):
    return HartleySession(WindowSettings(horizon), radius, log.imu, log.slip, log.kinematics, policy)


def _hartley_python(log, horizon, policy, radius=RECENTRE_RADIUS_M):
    return hartley_inmhe(WindowSettings(horizon), radius, log.imu, log.slip, log.kinematics, ReferenceGN(),
                         ReferenceOptions(policy))


def _compare(ours, theirs, log, tag, d2=1e-16, P_bound=5e-9):
    run_a = run_estimator(ours, log.inputs, log.x0, log.P0, 0)
    run_b = run_estimator(theirs, log.inputs, log.x0, log.P0, 0)
    a, b = run_a.arrays(), run_b.arrays()
    worst = 0.0
    for j in range(len(a["p"])):
        worst = larger(worst, base_distance(b, a, j))
    assert_cmp(f"gn.{tag}.mahalanobis2", worst, d2, note="d^T P^-1 d of the base and the biases, each step")
    assert_cmp(f"gn.{tag}.P_base", covariance_rows_error(a["P_base"], b["P_base"]), P_bound, note="correlation scale")
    if "in_state" in b:
        assert np.array_equal(a["in_state"], b["in_state"])
    assert np.array_equal(a["status"], b["status"])


@pytest.mark.parametrize("name", LOGS)
@pytest.mark.parametrize("horizon", [0, 1, 5, 20])
def test_hartleys_kernel_is_the_python_estimator(name, horizon):
    log = make_hartley(steps=400, seed=3, dt=5e-3, **LOGS[name])
    _compare(_hartley_session(log, horizon, HARTLEY), _hartley_python(log, horizon, HARTLEY), log,
             f"hartley.{name}.n{horizon}")


def _with_a_slip_scale(log, seed: int = 11):
    """
    The log with a slip scale on every interval and contact, as the front end's density gives one: from 1 to 1000.
    """
    shape = (log.inputs.steps - 1, len(log.inputs.contacts))
    scale = np.exp(np.random.default_rng(seed).uniform(0.0, np.log(1000.0), size=shape))
    return replace(log, inputs=replace(log.inputs, slip_scale=scale))


@pytest.mark.parametrize("name", ["quadruped", "biped"])
@pytest.mark.parametrize("horizon", [0, 5])
def test_hartleys_kernel_with_a_slip_scale_is_the_python_estimator(name, horizon):
    log = _with_a_slip_scale(make_hartley(steps=400, seed=3, dt=5e-3, **LOGS[name]))
    _compare(_hartley_session(log, horizon, HARTLEY), _hartley_python(log, horizon, HARTLEY), log,
             f"hartley.{name}.scaled.n{horizon}")


@pytest.mark.parametrize("layout", ["quadruped", "biped"])
@pytest.mark.parametrize("horizon", [0, 5])
def test_bloeschs_kernel_with_a_slip_scale_is_the_python_estimator(layout, horizon):
    log = _with_a_slip_scale(make_synthetic(steps=400, seed=3, layout=layout))
    _compare(_bloesch_session(log, horizon, BLOESCH), _bloesch_python(log, horizon, BLOESCH), log,
             f"bloesch.{layout}.scaled.n{horizon}", d2=1e-19, P_bound=5e-10)


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_slip_scale_of_ones_is_no_scale_bit_for_bit_on_each_kernel(family):
    """
    The density's scale multiplies the stance density, by an exact 1 where the front end gives 1: every field of the
    run on each kernel is the run's without a scale, bit for bit.
    """
    if family == "hartley":
        log, session, policy = make_hartley(steps=300, seed=3, dt=5e-3, **LOGS["quadruped"]), _hartley_session, HARTLEY
    else:
        log, session, policy = make_synthetic(steps=300, seed=3), _bloesch_session, BLOESCH
    ones = replace(log.inputs, slip_scale=np.ones((log.inputs.steps - 1, len(log.inputs.contacts))))
    plain = run_estimator(session(log, 5, policy), log.inputs, log.x0, log.P0, 0).arrays()
    scaled = run_estimator(session(log, 5, policy), ones, log.x0, log.P0, 0).arrays()
    for name, value in plain.items():
        if name not in ("seconds", "step_seconds"):
            floats = np.issubdtype(np.asarray(value).dtype, np.inexact)
            assert np.array_equal(scaled[name], value, equal_nan=floats), name


def test_a_slip_scale_that_is_not_positive_is_refused_by_each_kernel():
    for log, session in ((make_hartley(steps=6, seed=3, dt=5e-3, pattern="four"), _hartley_session),
                         (make_synthetic(steps=6, seed=3), _bloesch_session)):
        run = session(log, 2, HARTLEY if session is _hartley_session else BLOESCH)
        run.start(log.x0, log.P0)
        run.step(log.inputs.step(0, 0))
        step = log.inputs.step(1, 0)
        bad = replace(step, interval=replace(step.interval, slip_scale=np.zeros(len(log.inputs.contacts))))
        with pytest.raises(ValueError, match="refused input"):
            run.step(bad)


@pytest.mark.parametrize("policy", [HARTLEY, P3(0.03, 2, 4, 1e-6, 1e-3)], ids=["converged", "p3"])
def test_hartleys_whole_covariance_is_the_pythons(policy):
    """
    The runs above compare the base and the biases; here every block, the contacts' with their lever arms in Ad_F, each
    against the Python's fresh sweep at its own state. Under p3 the last step moved it by up to tau.
    """
    log = make_hartley(steps=300, seed=3, dt=5e-3, **LOGS["quadruped"])
    ours, theirs = _hartley_session(log, 5, policy), _hartley_python(log, 5, policy)
    ours.start(log.x0, log.P0)
    theirs.start(log.x0, log.P0)
    worst = 0.0
    for k in range(log.inputs.steps):
        ours.step(log.inputs.step(k, 0))
        theirs.step(log.inputs.step(k, 0))
        x_o, P_o, o_o = ours.working()
        _, P_t, o_t = theirs.working()
        T = hs.adjoint_translation(o_o - o_t, x_o.m)
        s = np.sqrt(np.diag(P_t))
        worst = larger(worst, np.max(np.abs(T @ P_o @ T.T - P_t) / np.outer(s, s)))
    assert_cmp(f"gn.hartley.whole_covariance.{type(policy).__name__}", worst, 1e-5 if isinstance(policy, P3) else 5e-9,
               note="correlation scale, every block, each step")


@pytest.mark.parametrize("name", ["quadruped", "trot"])
def test_hartleys_kernel_at_500_hz_is_the_python_estimator(name):
    """
    A log at the kernel's own rate, 5-20 m from the origin, contact changes and repeated samples in it.
    """
    log = make_hartley(steps=1000, seed=3, dt=2e-3, **LOGS[name])
    _compare(_hartley_session(log, 10, HARTLEY), _hartley_python(log, 10, HARTLEY), log,
             f"hartley.hz500.{name}.n10", d2=1e-14, P_bound=5e-8)


@pytest.mark.parametrize("layout,pattern", [("biped", "four"), ("quadruped", "walk"), ("quadruped", "trot")],
                         ids=["biped", "quadruped_walk", "quadruped_trot"])
def test_hartleys_kernel_on_correlated_contacts_is_the_python_estimator(layout, pattern):
    """
    The quadruped's samples measure some of its contacts, and the whitener reads their blocks out of the robot's: a leg
    is not a position there, as on a biped that measures both.
    """
    log = correlated(make_hartley(steps=400, seed=3, dt=5e-3, layout=layout, pattern=pattern, stale_rate=0.03), SHARE)
    _compare(_hartley_session(log, 5, HARTLEY), _hartley_python(log, 5, HARTLEY), log,
             f"hartley.correlated.{layout}.{pattern}.n5")


def _coupled_covariance(rng, m: int = 4) -> np.ndarray:
    """
    Returns a covariance of m contacts where chains 0 and 2 share a joint and the others share nothing.
    """
    blocks = [rng.normal(size=(3, 6)) for _ in range(m)]
    R = np.zeros((3 * m, 3 * m))
    for i, B in enumerate(blocks):
        R[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = B @ B.T + 1e-2 * np.eye(3)
    C = 0.4 * blocks[0] @ blocks[2].T
    R[0:3, 6:9], R[6:9, 0:3] = C, C.T
    return R


def test_the_kinematic_whitener_reads_the_contacts_it_measures_out_of_the_robots(rng):
    """
    Every subset of four contacts, chains 0 and 2 coupled and the others not: the kernel's W against the Python's on the
    subset's blocks.
    """
    from legged_estimation.problems.whitening import whitener

    log = make_hartley(steps=2, seed=3, dt=5e-3, pattern="four")
    R_y = _coupled_covariance(rng)
    y = rng.normal(size=(4, 3))
    worst = 0.0
    for add in range(1, 16):
        kernel = _hartley_kernel_of(log)
        assert kernel.start(log.x0.pack(), log.P0)
        assert kernel.step(None, None, 0.0, y, R_y, 0, 0, add)[0] == "solved"
        legs, W, _, _ = kernel.kinematic(0)
        assert legs == [i for i in range(4) if add >> i & 1]
        rows = [3 * i + r for i in legs for r in range(3)]
        reference = whitener(R_y[np.ix_(rows, rows)])
        worst = larger(worst, np.max(np.abs(W - reference)) / np.max(np.abs(reference)))
    assert_cmp("gn.kinematic_whitener.subsets", worst, 1e-14, note="largest entry relative to the largest, 15 subsets")


def _hartley_kernel_of(log, horizon: int = 2, policy=HARTLEY):
    return kernel_module().HartleyKernel(horizon=horizon, contacts=len(log.inputs.contacts),
                                         recentre_radius_m=RECENTRE_RADIUS_M, sigma2_a=tuple(log.imu.sigma2_a.tolist()),
                                         sigma2_w=log.imu.sigma2_w,
                                         sigma2_bw=log.imu.sigma2_bw, sigma2_ba=log.imu.sigma2_ba,
                                         sigma2_c=log.slip.isotropic_stance(), policy=policy_fields(policy))


def _bloesch_kernel_of(log, horizon: int = 2, policy=BLOESCH):
    return kernel_module().BloeschKernel(horizon=horizon, contacts=len(log.inputs.contacts),
                                         sigma2_a=tuple(log.imu.sigma2_a.tolist()), sigma2_w=log.imu.sigma2_w,
                                         sigma2_ba=log.imu.sigma2_ba, sigma2_bw=log.imu.sigma2_bw,
                                         stance=tuple(log.slip.stance.tolist()), swing=tuple(log.slip.swing.tolist()),
                                         policy=policy_fields(policy))


def _bloesch_session(log, horizon, policy):
    return BloeschSession(WindowSettings(horizon), log.imu, log.slip, log.kinematics, policy)


def _bloesch_python(log, horizon, policy):
    return bloesch_mhe(WindowSettings(horizon), log.imu, log.slip, log.kinematics, ReferenceGN(),
                       ReferenceOptions(policy))


def _with_holes(log, holes: float, seed: int = 7):
    use = log.inputs.kin_use & (np.random.default_rng(seed).random(log.inputs.kin_use.shape) >= holes)
    return replace(log, inputs=replace(log.inputs, kin_use=use))


@pytest.mark.parametrize("layout,share", [("quadruped", None), ("biped", None), ("biped", SHARE)],
                         ids=["quadruped", "biped", "correlated_biped"])
@pytest.mark.parametrize("horizon", [0, 1, 5])
def test_bloeschs_kernel_is_the_python_estimator(layout, share, horizon):
    log = make_synthetic(steps=400, seed=3, layout=layout)
    log = log if share is None else correlated(log, share)
    _compare(_bloesch_session(log, horizon, BLOESCH), _bloesch_python(log, horizon, BLOESCH), log,
             f"bloesch.{layout}.{share}.n{horizon}", d2=1e-19, P_bound=5e-10)


@pytest.mark.parametrize("holes,share", [(0.5, None), (0.95, None), (0.4, SHARE)], ids=["half", "few", "correlated"])
def test_bloeschs_kernel_with_contacts_missing_is_the_python_estimator(holes, share):
    """
    A sample that measures some contacts or none: what B1 holds, and these logs do not by themselves.
    """
    log = make_synthetic(steps=400, seed=3, layout="quadruped")
    log = _with_holes(log if share is None else correlated(log, share), holes)
    assert not log.inputs.kin_use.all(axis=1).all()
    _compare(_bloesch_session(log, 5, BLOESCH), _bloesch_python(log, 5, BLOESCH), log,
             f"bloesch.holes.{holes}.{share}.n5", d2=1e-19, P_bound=5e-10)


@pytest.mark.parametrize("layout", ["quadruped", "biped"])
@pytest.mark.parametrize("horizon", [0, 5])
def test_bloeschs_p3_has_the_covariance_of_its_own_state(layout, horizon):
    """
    This model's Hessian moves with the states at first order, and no rigid map carries the last factorization across a
    step up to tau: above the floor the kernel sweeps again at the output.
    """
    log = make_synthetic(steps=400, seed=3, layout=layout)
    p3 = P3(0.03, 2, 4, 1e-6, 1e-3)
    _compare(_bloesch_session(log, horizon, p3), _bloesch_python(log, horizon, p3), log,
             f"bloesch.p3.{layout}.n{horizon}", d2=1e-19, P_bound=5e-9)


def test_bloeschs_retreats_are_the_python_estimators():
    """
    Jumps of 0.3 m at N = 10, where the Python retreats: the logs above never send the policy back.
    """
    log = _with_jumps(make_synthetic(steps=200, seed=3), 10, 0.3)
    calls = []
    original = policies._retreat

    def counted(*args):
        calls.append(1)
        return original(*args)

    policies._retreat = counted
    try:
        _compare(_bloesch_session(log, 10, BLOESCH), _bloesch_python(log, 10, BLOESCH), log, "bloesch.retreats",
                 d2=1e-14, P_bound=1e-7)
    finally:
        policies._retreat = original
    assert calls, "the Python did not retreat on this log"


def test_bloeschs_cap_is_the_pythons():
    capped = BloeschGN(1e-300, 1e-300, 2, 1e300, 0.5, 1e-4, 30)
    log = make_synthetic(steps=200, seed=3)
    _compare(_bloesch_session(log, 5, capped), _bloesch_python(log, 5, capped), log, "bloesch.cap", d2=1e-19,
             P_bound=5e-9)


def test_converged_guard_on_a_real_window_is_the_pythons():
    """
    Every window ends at the cap with its last step above settled, so the guard goes back and keeps the state after one
    step, with its fresh sweep: the real kernel's restore, where the policy test holds a script.
    """
    guarded = Converged(1e-300, 1e-300, 2, True, 1e-300)
    log = make_hartley(steps=300, seed=3, dt=5e-3, **LOGS["quadruped"])
    _compare(_hartley_session(log, 5, guarded), _hartley_python(log, 5, guarded), log, "hartley.guard", d2=1e-16,
             P_bound=2e-9)


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
@pytest.mark.parametrize("k", [1, 2])
def test_a_fixed_policy_has_a_fresh_sweep_as_the_python(family, k):
    """
    Its last step is no small one, so the covariance is of the state it leaves, not of the factorization before.
    """
    policy = Fixed(k)
    if family == "hartley":
        log = make_hartley(steps=300, seed=3, dt=5e-3, **LOGS["quadruped"])
        ours, theirs = _hartley_session(log, 5, policy), _hartley_python(log, 5, policy)
    else:
        log = make_synthetic(steps=300, seed=3)
        ours, theirs = _bloesch_session(log, 5, policy), _bloesch_python(log, 5, policy)
    _compare(ours, theirs, log, f"{family}.fixed{k}", d2=1e-12, P_bound=5e-9)


def _dense(kernel, dims):
    """
    Returns the whole window's rows from a kernel's, A and e.
    """
    at = np.cumsum([0, *dims])
    rows, residuals = [], []
    for j in range(len(dims)):
        M = kernel.node_rows(j)
        A = np.zeros((len(M), at[-1]))
        columns = M.shape[1] - 1
        A[:, at[j] : at[j] + columns] = M[:, :-1]
        rows.append(A)
        residuals.append(M[:, -1])
    return np.vstack(rows), np.concatenate(residuals)


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_the_rows_of_a_window_know_nothing_of_the_unobservable_directions(family):
    """
    The first nullspace test: |A_r U| / max |A_r| at a window's solution, A_r the rows but the arrival, as the kernel
    writes them: U in the body-frame coordinates of Hartley's window, at Bloesch's own estimate.
    """
    from legged_estimation.inference.gn import bloesch_kernel, hartley_kernel
    from window_logs import bloesch_minimum, bloesch_windows, hartley_windows, sample

    worst = 0.0
    for window in sample(hartley_windows()[0] if family == "hartley" else bloesch_windows()[0], 20):
        if family == "hartley":
            solved = ReferenceGN().solve(window, ReferenceOptions(HARTLEY)).problem
            solved = solved.translate(-solved.nodes[0].p)
            kernel = hartley_kernel(solved, HARTLEY)
            U = [np.linalg.solve(_ad(x), hs.U_matrix(x.m)) for x in solved.nodes]
            q = len(solved.arrival.c0)
        else:
            solved = bloesch_minimum(window)
            kernel = bloesch_kernel(solved, BLOESCH)
            U = [bs.U_matrix(x) for x in solved.nodes]
            q = bs.dim(solved.nodes[0].m)
        dims = solved.tangent_dims
        for j in range(len(dims)):
            M = kernel.node_rows(j)
            A = M[q if j == 0 else 0 :, :-1]
            if len(A):
                columns = np.vstack(U[j : j + 2]) if j + 1 < len(dims) else U[j]
                worst = larger(worst, np.max(np.abs(A @ columns)) / np.max(np.abs(A)))
    assert_cmp(f"gn.nullspace.{family}.first", worst, 1e-12, note="|A_r U| / max |A_r| at a window's solution")


def test_hartleys_window_stays_flat_along_yaw_through_the_kernels_marginalization():
    """
    The second nullspace test, as tests/problems/test_hartley_window.py: a prior with U projected out of P_0^-1,
    minimum-norm steps from the Python's lstsq on the kernel's rows, the kernel's slide, and |A u_psi| / max |A| of the
    whole window after each solve.
    """
    log = make_hartley(steps=160, seed=12, pattern="walk")
    kernel = _hartley_kernel_of(log, 4)
    assert kernel.start(log.x0.pack(), log.P0)
    U0 = hs.U_matrix(0)
    W = np.linalg.inv(np.linalg.cholesky(log.P0))
    Lam = W.T @ W
    M0 = W @ (np.eye(15) - U0 @ np.linalg.solve(U0.T @ Lam @ U0, U0.T @ Lam))
    kernel.set_arrival(log.x0.pack(), [], M0, [*range(15)], np.zeros(15))
    from legged_estimation.models.sensors import contact_step, kinematic_covariance

    in_state = np.zeros(len(log.inputs.contacts), dtype=bool)
    worst = 0.0
    bits = lambda flags: sum(1 << int(i) for i in np.flatnonzero(flags))
    for k in range(log.inputs.steps):
        step = log.inputs.step(k, 0)
        sample, interval = step.sample, step.interval
        events = contact_step(in_state, sample.contact, sample.fresh)
        in_state = events.in_state
        y, R_y = np.ascontiguousarray(sample.y), kinematic_covariance(sample.J, log.kinematics)
        if interval is None:
            assert kernel.prepare(None, None, 0.0, y, R_y, 0, 0, bits(events.add)) == "solved"
        else:
            assert kernel.prepare(np.asarray(interval.a), np.asarray(interval.w), interval.dt, y, R_y,
                                  bits(events.correct), bits(events.remove), bits(events.add)) == "solved"
        nodes = [kernel.node(j) for j in range(kernel.nodes())]
        dims = [hs.dim(len(legs)) for _, legs in nodes]
        for _ in range(3):
            A, e = _dense(kernel, dims)
            d = np.linalg.lstsq(A, -e, rcond=None)[0]
            kernel.apply(np.split(d, np.cumsum(dims)[:-1]))
        A, _ = _dense(kernel, dims)
        # u_psi in the body-frame coordinates: Ad_X^-1 of the constant left direction, the states moved to their oldest
        # base: the body-frame rows do not read a translation, and the left direction's lever arm would read its
        # rounding
        states = [hs_state(*kernel.node(j)) for j in range(kernel.nodes())]
        states = [hs.translate(x, -states[0].p) for x in states]
        u = np.concatenate([np.linalg.solve(_ad(x), hs.U_matrix(x.m)[:, 0]) for x in states])
        worst = larger(worst, np.max(np.abs(A @ u)) / np.max(np.abs(A)))
    assert_cmp("gn.nullspace.hartley.second", worst, 1e-15, note="|A u_psi| / max |A|, all slides, the working frame's")


def hs_state(z, legs):
    return hs.State.unpack(z, tuple(legs))


def _ad(x: hs.State) -> np.ndarray:
    T = np.eye(hs.dim(x.m))
    n = hs.BASE + 3 * x.m
    T[:n, :n] = sek3.adjoint(x.R_WB, x.T)
    return T


def test_bloeschs_window_stays_flat_along_u_through_the_kernels_marginalization():
    from legged_estimation.models.sensors import kinematic_covariance
    from legged_estimation.problems.bloesch import factors as bf
    from legged_estimation.problems.whitening import whitener

    log = make_walking(steps=200, seed=4)
    m = len(log.inputs.contacts)
    kernel = _bloesch_kernel_of(log, 4)
    assert kernel.start(log.x0.pack(), log.P0)
    M = whitener(log.P0)
    U, Lam = bs.U_matrix(log.x0), M.T @ M
    M0 = M @ (np.eye(bs.dim(m)) - U @ np.linalg.solve(U.T @ Lam @ U, U.T @ Lam))
    kernel.set_arrival(log.x0.pack(), bf.in_arrival_coordinates(M0, log.x0), np.zeros(bs.dim(m)))
    bits = lambda flags: sum(1 << int(i) for i in np.flatnonzero(flags))
    worst = 0.0
    for k in range(log.inputs.steps):
        step = log.inputs.step(k, 0)
        sample, interval = step.sample, step.interval
        y, R_y = np.ascontiguousarray(sample.y), kinematic_covariance(sample.J, log.kinematics)
        if interval is None:
            assert kernel.prepare(None, None, 0.0, y, R_y, 0, bits(sample.kin_use)) == "solved"
        else:
            assert kernel.prepare(np.asarray(interval.a), np.asarray(interval.w), interval.dt, y, R_y,
                                  bits(interval.stance), bits(sample.kin_use)) == "solved"
        dims = [bs.dim(m)] * kernel.nodes()
        for _ in range(3):
            A, e = _dense(kernel, dims)
            d = np.linalg.lstsq(A, -e, rcond=None)[0]
            kernel.apply(np.split(d, np.cumsum(dims)[:-1]))
        A, _ = _dense(kernel, dims)
        u = np.vstack([bs.U_matrix(bs.State.unpack(kernel.node(j), m)) for j in range(kernel.nodes())])
        worst = larger(worst, np.max(np.abs(A @ u)) / np.max(np.abs(A)))
    assert_cmp("gn.nullspace.bloesch.second", worst, 1e-14, note="|A U| / max |A|, all slides")


@pytest.mark.parametrize("distance", [1e3, 1e5, 1e7])
def test_the_working_frame_holds_far_from_the_origin(distance):
    """
    The same log started far away: the frame moves to the base at the first step, and the run is the near one's but for
    the rounding of the translation.
    """
    log = make_hartley(steps=300, seed=3, dt=5e-3, offset=False, **LOGS["quadruped"])
    t = distance * np.array([0.6, 0.8, 0.0])
    near = _hartley_session(log, 5, HARTLEY)
    T = hs.adjoint_translation(t, 0)
    far = _hartley_session(log, 5, HARTLEY)
    near.start(log.x0, log.P0)
    far.start(hs.translate(log.x0, t), T @ log.P0 @ T.T)
    worst, covariance = 0.0, 0.0
    for k in range(log.inputs.steps):
        assert near.step(log.inputs.step(k, 0)).success and far.step(log.inputs.step(k, 0)).success
        x_n, P_n, o_n = near.working()
        x_f, P_f, o_f = far.working()
        offset = o_f - (o_n + t)
        d = hs.boxminus(hs.translate(x_f, offset), x_n)
        s = np.sqrt(np.diag(P_n))
        worst = larger(worst, np.max(np.abs(d) / s))
        T_o = hs.adjoint_translation(offset, x_f.m)
        covariance = larger(covariance, np.max(np.abs(T_o @ P_f @ T_o.T - P_n) / np.outer(s, s)))
    assert_cmp(f"gn.far.{distance:g}.state", worst, 1e-8 + 1e-14 * distance,
               note="sigma, by entry: the origin's own rounding and the frame's")
    assert_cmp(f"gn.far.{distance:g}.covariance", covariance, 1e-7 + 1e-16 * distance**2,
               note="correlation scale: the prior moved out by T P T^T and back reads u (|t| sigma_R)^2 against "
                    "sigma_p^2")


def test_the_working_frame_moves_where_the_pythons_does():
    log = make_hartley(steps=800, seed=3, dt=5e-3, **LOGS["quadruped"])
    ours, theirs = _hartley_session(log, 5, HARTLEY, radius=0.5), _hartley_python(log, 5, HARTLEY, radius=0.5)
    ours.start(log.x0, log.P0)
    theirs.start(log.x0, log.P0)
    moves = 0
    last = np.zeros(3)
    worst = 0.0
    for k in range(log.inputs.steps):
        ours.step(log.inputs.step(k, 0))
        theirs.step(log.inputs.step(k, 0))
        x_o, _, o_o = ours.working()
        x_t, P_t, o_t = theirs.working()
        assert np.array_equal(o_o == 0.0, o_t == 0.0)
        worst = larger(worst, np.max(np.abs(o_o - o_t)))
        moves += not np.array_equal(o_t, last)
        last = o_t
    assert moves > 3
    assert_cmp("gn.frame.origin", worst, 1e-10, note=f"m, {moves} moves at a radius of 0.5 m")


def _estimators(family: str, policy=None, horizon: int = 5, log_name: str = "quadruped"):
    """
    Returns a log and, on it, the session and the Python estimator of a family, started.
    """
    if family == "hartley":
        log = make_hartley(steps=30, seed=3, dt=5e-3, **LOGS[log_name])
        policy = HARTLEY if policy is None else policy
        ours, theirs = _hartley_session(log, horizon, policy), _hartley_python(log, horizon, policy)
    else:
        log = make_synthetic(steps=30, seed=3)
        policy = BLOESCH if policy is None else policy
        ours, theirs = _bloesch_session(log, horizon, policy), _bloesch_python(log, horizon, policy)
    ours.start(log.x0, log.P0)
    theirs.start(log.x0, log.P0)
    return log, ours, theirs


def _spoiled(step, what: str, value: float):
    """
    Returns a sample with one thing not finite or negative, on every contact.
    """
    if what in ("a", "w"):
        v = np.array(getattr(step.interval, what))
        v[1] = value
        return replace(step, interval=replace(step.interval, **{what: v}))
    if what == "dt":
        return replace(step, interval=replace(step.interval, dt=value))
    return replace(step, sample=replace(step.sample, **{what: np.full_like(getattr(step.sample, what), value)}))


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
@pytest.mark.parametrize("what,value", [("a", np.nan), ("w", np.inf), ("dt", np.nan), ("dt", np.inf), ("dt", -1.0),
                                        ("y", np.inf), ("J", np.nan)],
                         ids=["a", "w", "dt_nan", "dt_inf", "dt_negative", "y", "J"])
def test_a_step_of_input_that_is_not_finite_is_refused_and_leaves_the_window(family, what, value):
    log, session, _ = _estimators(family)
    for k in range(20):
        session.step(log.inputs.step(k, 0))
    x, P, _ = session.working()
    nodes = session.kernel.nodes()
    step = log.inputs.step(20, 0)
    with pytest.raises(ValueError, match="sample 20: the kernel refused input"):
        session.step(_spoiled(step, what, value))
    after, P_after, _ = session.working()
    assert np.array_equal(after.pack(), x.pack()) and np.array_equal(P_after, P) and session.kernel.nodes() == nodes
    assert session.step(step).success


def _first_touchdown(log) -> int:
    """
    Returns a sample at which a contact joins the state, past the first few.
    """
    step = log.inputs.step(0, 0).sample
    in_state = contact_step(np.zeros(len(step.contact), dtype=bool), step.contact, step.fresh).in_state
    for k in range(1, log.inputs.steps):
        sample = log.inputs.step(k, 0).sample
        events = contact_step(in_state, sample.contact, sample.fresh)
        if k >= 8 and events.add.any():
            return k
        in_state = events.in_state
    raise AssertionError("no contact joined the state")


def _pairs(family: str, horizon: int = 5):
    """
    Returns a log, the sample at which something happens on it, and two runs of each engine, started.
    """
    if family == "hartley":
        log = make_hartley(steps=60, seed=3, dt=5e-3, pattern="walk", stale_rate=0.0)
        runs = [_hartley_session(log, horizon, HARTLEY), _hartley_session(log, horizon, HARTLEY),
                _hartley_python(log, horizon, HARTLEY), _hartley_python(log, horizon, HARTLEY)]
        target = _first_touchdown(log)
    else:
        log = make_synthetic(steps=60, seed=3)
        runs = [_bloesch_session(log, horizon, BLOESCH), _bloesch_session(log, horizon, BLOESCH),
                _bloesch_python(log, horizon, BLOESCH), _bloesch_python(log, horizon, BLOESCH)]
        target = 20
    for run in runs:
        run.start(log.x0, log.P0)
    return log, target, runs


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
@pytest.mark.parametrize("what", ["a", "y", "J"])
def test_a_sample_that_was_refused_changes_nothing(family, what):
    """
    Not the contacts in the state: after it a run goes on bit for bit as one that never saw it, on each engine.
    """
    log, target, (ours, ours_clean, theirs, theirs_clean) = _pairs(family)
    runs = (ours, ours_clean, theirs, theirs_clean)
    for k in range(target):
        step = log.inputs.step(k, 0)
        for run in runs:
            run.step(step)
    step = log.inputs.step(target, 0)
    if what in ("y", "J"):
        spoiled = _spoiled(step, what, np.nan)
    else:
        spoiled = _spoiled(step, what, np.inf)
    for run in (ours, theirs):
        with pytest.raises((ValueError, np.linalg.LinAlgError)):
            run.step(spoiled)
    for k in range(target, target + 6):
        step = log.inputs.step(k, 0)
        for run in runs:
            run.step(step)
    for a, b in ((ours, ours_clean), (theirs, theirs_clean)):
        x_a, P_a, _ = a.working()
        x_b, P_b, _ = b.working()
        assert np.array_equal(x_a.pack(), x_b.pack()) and np.array_equal(P_a, P_b)


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_first_sample_that_was_refused_leaves_the_window_and_the_run_goes_on(family):
    """
    What it would have placed or measured is nowhere: not in the node, the arrival or the rows. The next sample goes on
    from the prior, as in the Python. Hartley's session then holds no kernel: a prior holds no contacts, and only a
    sample that was taken says the robot's size.
    """
    log = make_hartley(steps=40, seed=3, dt=5e-3, pattern="four") if family == "hartley" else make_synthetic(steps=40,
                                                                                                              seed=3)
    log = replace(log, kinematics=replace(log.kinematics, sigma2_kin=np.full(3, 1e-300)))
    if family == "hartley":
        ours, theirs = _hartley_session(log, 5, HARTLEY), _hartley_python(log, 5, HARTLEY)
        fresh = _hartley_kernel_of(log, 5)
        state = hs
    else:
        ours, theirs = _bloesch_session(log, 5, BLOESCH), _bloesch_python(log, 5, BLOESCH)
        fresh = _bloesch_kernel_of(log, 5)
        state = bs
    assert fresh.start(log.x0.pack(), log.P0)
    ours.start(log.x0, log.P0)
    theirs.start(log.x0, log.P0)
    first = log.inputs.step(0, 0)
    singular = replace(first, sample=replace(first.sample, J=np.ones_like(np.array(first.sample.J, dtype=float))))
    for run in (ours, theirs):
        with pytest.raises(np.linalg.LinAlgError):
            run.step(singular)
    x_o, P_o, _ = ours.working()
    x_t, P_t, _ = theirs.working()
    assert np.array_equal(P_o.shape, P_t.shape)
    if family == "hartley":
        assert x_o.legs == x_t.legs == () and ours.kernel is None
    else:
        assert ours.kernel.nodes() == fresh.nodes() == 1
        assert np.array_equal(ours.kernel.node_rows(0), fresh.node_rows(0))
    worst = 0.0
    for k in range(1, 12):
        step = log.inputs.step(k, 0)
        assert ours.step(step).status == theirs.step(step).status
        x_o, _, _ = ours.working()
        x_t, P_t, _ = theirs.working()
        worst = larger(worst, np.max(np.abs(state.boxminus(x_o, x_t)) / np.sqrt(np.diag(P_t))))
    assert_cmp(f"gn.refused_first.{family}.state", worst, 1e-6, note="sigma, by entry, on the 11 samples after it")


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_kernel_that_refused_a_first_sample_is_one_that_never_saw_it(family):
    log = make_hartley(steps=5, seed=3, dt=5e-3, pattern="four") if family == "hartley" else make_synthetic(steps=5,
                                                                                                             seed=3)
    make = (lambda: _hartley_kernel_of(log, 5)) if family == "hartley" else (lambda: _bloesch_kernel_of(log, 5))
    refused, clean = make(), make()
    y = np.ascontiguousarray(log.inputs.y[0], dtype=float)
    R_y = 1e-4 * np.eye(3 * len(y))
    bits = (0, 0, 0b1111) if family == "hartley" else (0, 0b1111)
    for kernel in (refused, clean):
        assert kernel.start(log.x0.pack(), log.P0)
    assert refused.step(None, None, 0.0, y, -R_y, *bits)[0] == "bad_noise"
    assert refused.nodes() == clean.nodes() == 1
    assert np.array_equal(refused.node_rows(0), clean.node_rows(0))
    if family == "hartley":
        assert refused.kinematic(0)[0] == clean.kinematic(0)[0] == []
    for kernel in (refused, clean):
        assert kernel.step(None, None, 0.0, y, R_y, *bits)[0] == "solved"
    assert np.array_equal(refused.node_rows(0), clean.node_rows(0))


def test_a_first_sample_of_another_size_leaves_no_kernel():
    log = make_hartley(steps=30, seed=3, dt=5e-3, pattern="four")
    ours, clean, theirs = _hartley_session(log, 5, HARTLEY), _hartley_session(log, 5, HARTLEY), _hartley_python(log, 5,
                                                                                                               HARTLEY)
    for run in (ours, clean, theirs):
        run.start(log.x0, log.P0)
    first = log.inputs.step(0, 0)
    short = replace(first, sample=replace(first.sample, contact=first.sample.contact[:2]))
    for run in (ours, theirs):
        with pytest.raises(ValueError, match="the contact flags name 2 contacts, the sample holds 4"):
            run.step(short)
    assert ours.kernel is None
    for k in range(20):
        step = log.inputs.step(k, 0)
        for run in (ours, clean, theirs):
            run.step(step)
    x_a, P_a, _ = ours.working()
    x_b, P_b, _ = clean.working()
    assert np.array_equal(x_a.pack(), x_b.pack()) and np.array_equal(P_a, P_b)


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
@pytest.mark.parametrize("horizon", [0, 5])
def test_only_the_first_sample_comes_with_no_interval(family, horizon):
    """
    A later one, or the first over again, is refused on each engine and changes nothing; start takes one again.
    """
    log, _, (ours, ours_clean, theirs, theirs_clean) = _pairs(family, horizon)
    runs = (ours, ours_clean, theirs, theirs_clean)
    first = log.inputs.step(0, 0)
    for run in runs:
        run.step(first)
    for run in (ours, theirs):
        with pytest.raises(ValueError, match="no interval"):
            run.step(first)
    for k in range(1, 20):
        step = log.inputs.step(k, 0)
        for run in runs:
            run.step(step)
    later = replace(log.inputs.step(20, 0), interval=None)
    for run in (ours, theirs):
        with pytest.raises(ValueError, match="no interval"):
            run.step(later)
    for k in range(20, 26):
        step = log.inputs.step(k, 0)
        for run in runs:
            run.step(step)
    for a, b in ((ours, ours_clean), (theirs, theirs_clean)):
        x_a, P_a, _ = a.working()
        x_b, P_b, _ = b.working()
        assert np.array_equal(x_a.pack(), x_b.pack()) and np.array_equal(P_a, P_b)
    for run in (ours, theirs):
        run.start(log.x0, log.P0)
        assert run.step(first).success


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_first_sample_that_came_with_an_interval_is_a_first_sample(family):
    """
    One with no interval after it is refused on each engine.
    """
    log, _, (ours, _, theirs, _) = _pairs(family)
    for run in (ours, theirs):
        assert run.step(log.inputs.step(1, 0)).success
        with pytest.raises(ValueError, match="no interval"):
            run.step(log.inputs.step(0, 0))


def test_a_solve_that_raises_leaves_the_frame_where_it_was():
    """
    A sample that would have moved the working frame 125 km and does not factorize: the frame is the window's, and the
    window stays.
    """
    log = make_hartley(steps=80, seed=3, dt=5e-3, pattern="walk", offset=False)
    dirty, clean = _hartley_python(log, 5, HARTLEY), _hartley_python(log, 5, HARTLEY)
    for run in (dirty, clean):
        run.start(log.x0, log.P0)
    for k in range(30):
        step = log.inputs.step(k, 0)
        for run in (dirty, clean):
            run.step(step)
    window, origin = dirty.window, dirty.origin.copy()
    step = log.inputs.step(30, 0)
    a = np.array(step.interval.a)
    a[1] = 1e10
    with pytest.raises(UndeterminedNode):
        dirty.step(replace(step, interval=replace(step.interval, a=a)))
    assert dirty.window is window and np.array_equal(dirty.origin, origin)
    for k in range(30, 36):
        step = log.inputs.step(k, 0)
        for run in (dirty, clean):
            run.step(step)
    x_a, P_a, origin_a = dirty.working()
    x_b, P_b, origin_b = clean.working()
    assert np.array_equal(x_a.pack(), x_b.pack()) and np.array_equal(P_a, P_b) and np.array_equal(origin_a, origin_b)


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_flags_that_do_not_name_the_samples_contacts_are_refused(family):
    """
    On a kept sample, by each engine: the bits past the short end would read as no contact.
    """
    log, _, (ours, ours_clean, theirs, theirs_clean) = _pairs(family)
    runs = (ours, ours_clean, theirs, theirs_clean)
    for k in range(20):
        step = log.inputs.step(k, 0)
        for run in runs:
            run.step(step)
    step = log.inputs.step(20, 0)
    if family == "hartley":
        changed = [(replace(step, sample=replace(step.sample, contact=step.sample.contact[:1])),
                    "the contact flags name 1 contacts, the sample holds 4", True),
                   (replace(step, sample=replace(step.sample, contact=np.r_[step.sample.contact, False])),
                    "the contact flags name 5 contacts, the sample holds 4", True)]
    else:
        stance, use = step.interval.stance, step.sample.kin_use
        changed = [(replace(step, interval=replace(step.interval, stance=stance[:2])),
                    "the stance flags name 2 contacts, the sample holds 4", True),
                   (replace(step, interval=replace(step.interval, stance=np.r_[stance, False])),
                    "the stance flags name 5 contacts, the sample holds 4", False),
                   (replace(step, sample=replace(step.sample, kin_use=use[:2])),
                    "the use flags name 2 contacts, the sample holds 4", True),
                   (replace(step, sample=replace(step.sample, kin_use=np.r_[use, False])),
                    "the use flags name 5 contacts, the sample holds 4", False)]
    for flags, says, python_refuses in changed:
        with pytest.raises(ValueError, match=says):
            ours.step(flags)
        if python_refuses:
            with pytest.raises(ValueError):
                theirs.step(flags)
    for k in range(20, 26):
        step = log.inputs.step(k, 0)
        for run in runs:
            run.step(step)
    for a, b in ((ours, ours_clean), (theirs, theirs_clean)):
        x_a, P_a, _ = a.working()
        x_b, P_b, _ = b.working()
        assert np.array_equal(x_a.pack(), x_b.pack()) and np.array_equal(P_a, P_b)


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_kernel_started_again_is_a_fresh_one(family):
    """
    The last outcome and, in Hartley's session, the contacts in the state are forgotten.
    """
    if family == "hartley":
        log = make_hartley(steps=30, seed=3, dt=5e-3, pattern="four")
        make, policy = (lambda: _hartley_kernel_of(log, 5)), HARTLEY
        bits, later = (0, 0, 0b1111), (0b1111, 0, 0)
    else:
        log = make_synthetic(steps=30, seed=3)
        make, policy = (lambda: _bloesch_kernel_of(log, 5)), BLOESCH
        bits, later = (0, 0b1111), (0b1111, 0b1111)
    used, fresh = make(), make()
    y = np.ascontiguousarray(log.inputs.y[0], dtype=float)
    R_y = 1e-4 * np.eye(3 * len(y))
    a, w = np.ascontiguousarray(log.inputs.a[0]), np.ascontiguousarray(log.inputs.w[0])
    assert used.start(log.x0.pack(), log.P0)
    assert used.step(None, None, 0.0, y, R_y, *bits)[0] == "solved"
    assert used.step(a, w, log.inputs.dt, y, R_y, *later)[0] == "solved"
    assert used.factorized()
    for kernel in (used, fresh):
        assert kernel.start(log.x0.pack(), log.P0)
    assert not used.factorized()
    for kernel in (used, fresh):
        assert kernel.step(None, None, 0.0, y, R_y, *bits)[0] == "solved"
        assert kernel.step(a, w, log.inputs.dt, y, R_y, *later)[0] == "solved"
    newest = (lambda kernel: kernel.node(1)[0]) if family == "hartley" else (lambda kernel: kernel.node(1))
    assert np.array_equal(newest(used), newest(fresh))
    python = (_hartley_python if family == "hartley" else _bloesch_python)(log, 5, policy)
    python_fresh = (_hartley_python if family == "hartley" else _bloesch_python)(log, 5, policy)
    python_fresh.start(log.x0, log.P0)
    python.start(log.x0, log.P0)
    python.step(log.inputs.step(0, 0))
    python.step(log.inputs.step(1, 0))
    python.working()  # holds its covariance until the next step
    python.start(log.x0, log.P0)
    assert np.array_equal(python.working()[1], python_fresh.working()[1]), "a covariance of the last run"
    for run in (python, python_fresh):
        run.step(log.inputs.step(0, 0))
        run.step(log.inputs.step(1, 0))
    assert np.array_equal(python.working()[0].pack(), python_fresh.working()[0].pack()), "time of the last run"
    if family == "hartley":
        ran, unused = _hartley_session(log, 5, policy), _hartley_session(log, 5, policy)
        ran.start(log.x0, log.P0)
        ran.step(log.inputs.step(0, 0))
        ran.start(log.x0, log.P0)
        unused.start(log.x0, log.P0)
        second = log.inputs.step(1, 0)  # no first sample: no contact is in the state
        for run in (ran, unused):
            run.step(second)
        x_a, P_a, _ = ran.working()
        x_b, P_b, _ = unused.working()
        assert np.array_equal(x_a.pack(), x_b.pack()) and np.array_equal(P_a, P_b)


@pytest.mark.parametrize("event", ["correct", "add"])
def test_each_contact_a_sample_measures_is_read(event):
    """
    One corrected and one placed, each alone not finite: refused on both engines.
    """
    log, target, (ours, _, theirs, _) = _pairs("hartley")
    for k in range(target):
        step = log.inputs.step(k, 0)
        ours.step(step)
        theirs.step(step)
    step = log.inputs.step(target, 0)
    events = contact_step(ours.in_state, step.sample.contact, step.sample.fresh)
    legs = np.flatnonzero(getattr(events, event))
    assert len(legs)
    y = np.array(step.sample.y)
    y[legs[0]] = np.nan
    spoiled = replace(step, sample=replace(step.sample, y=y))
    with pytest.raises(ValueError, match="the kernel refused input"):
        ours.step(spoiled)
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        theirs.step(spoiled)


@pytest.mark.parametrize("size,same", [(1e4, True), (1e5, False)])
def test_where_a_far_contact_fails_the_kernels_first_pivot_and_not_the_pythons(size, same):
    """
    Body-frame coordinates hold a position in the Jacobian (docs/solvers.md, The custom kernel): from about 1e5 m the
    kernel's first pivot test fails, where the Python's left increments have not got there.
    """
    log, target, (ours, _, theirs, _) = _pairs("hartley")
    for k in range(target):
        step = log.inputs.step(k, 0)
        ours.step(step)
        theirs.step(step)
    step = log.inputs.step(target, 0)
    events = contact_step(ours.in_state, step.sample.contact, step.sample.fresh)
    y = np.array(step.sample.y)
    y[events.add] = size
    far = replace(step, sample=replace(step.sample, y=y))
    assert theirs.step(far).status == "converged"
    if same:
        assert ours.step(far).status == "converged"
    else:
        with pytest.raises(UndeterminedNode):
            ours.step(far)


def _the_unread_contacts(family: str, step) -> np.ndarray:
    return ~step.sample.kin_use if family == "bloesch" else ~step.sample.contact


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_contact_a_sample_does_not_measure_may_read_anything(family):
    log, ours, theirs = _estimators(family)
    if family == "bloesch":
        log = _with_holes(log, 0.5)
    done = 0
    for k in range(log.inputs.steps):
        step = log.inputs.step(k, 0)
        unread = _the_unread_contacts(family, step)
        if unread.any() and k:
            y, J = np.array(step.sample.y), np.array(step.sample.J)
            y[unread], J[unread] = np.nan, np.inf
            step = replace(step, sample=replace(step.sample, y=y, J=J))
            done += 1
        a, b = ours.step(step), theirs.step(step)
        assert a.status == b.status, k
    assert done > 3


def test_what_a_failing_covariance_leaves_on_each_kernel(rng):
    """
    A covariance that is not positive definite on a contact the sample measures: reported apart from a node that is not
    determined, the window as it was, where the Python raises LinAlgError before it changes it.
    """
    log = make_synthetic(steps=30, seed=3)
    kernel = _bloesch_kernel_of(log, 5)
    assert kernel.start(log.x0.pack(), log.P0)
    y = np.ascontiguousarray(log.inputs.y[0], dtype=float)
    R_y = 1e-4 * np.eye(3 * len(y))
    assert kernel.step(None, None, 0.0, y, R_y, 0, 0b1111)[0] == "solved"
    a, w = np.ascontiguousarray(log.inputs.a[0]), np.ascontiguousarray(log.inputs.w[0])
    before = kernel.nodes()
    assert kernel.step(a, w, log.inputs.dt, y, -R_y, 0b1111, 0b1111)[0] == "bad_noise"
    assert kernel.nodes() == before
    assert kernel.step(a, w, log.inputs.dt, y, R_y, 0b1111, 0b1111)[0] == "solved"
    other = make_hartley(steps=30, seed=3, dt=5e-3, pattern="four")
    kernel = _hartley_kernel_of(other, 5)
    assert kernel.start(other.x0.pack(), other.P0)
    assert kernel.step(None, None, 0.0, y, -R_y, 0, 0, 0b1111)[0] == "bad_noise"
    assert kernel.step(None, None, 0.0, y, R_y, 0, 0, 0b1111)[0] == "solved"
    before = kernel.nodes()
    assert kernel.step(a, w, log.inputs.dt, y, -R_y, 0b1111, 0, 0)[0] == "bad_noise"
    assert kernel.nodes() == before


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_kernel_refuses_a_prior_itself(family):
    """
    A kernel is used with no session in front of it too (cpp/examples/driver.cpp).
    """
    if family == "hartley":
        log = make_hartley(steps=3, seed=3, dt=5e-3, pattern="four")
        kernel = _hartley_kernel_of(log)
    else:
        log = make_synthetic(steps=3, seed=3)
        kernel = _bloesch_kernel_of(log)
    assert kernel.start(log.x0.pack(), -log.P0) is False
    assert kernel.start(log.x0.pack(), np.full_like(log.P0, np.nan)) is False
    assert kernel.start(log.x0.pack(), log.P0) is True


def test_the_session_raises_what_the_kernel_reported():
    from legged_estimation.estimators.gn_session import _report

    log = make_synthetic(steps=3, seed=3)
    inputs = log.inputs.step(1, 0)
    def said(what):
        return (what, "converged", True, 2, 0.0, 0.0)

    with pytest.raises(np.linalg.LinAlgError, match="sample 1: a covariance"):
        _report(inputs, said("bad_noise"))
    with pytest.raises(UndeterminedNode, match="sample 1: a node"):
        _report(inputs, said("undetermined"))
    with pytest.raises(ValueError, match="sample 1: contact events"):
        _report(inputs, said("bad_events"))
    with pytest.raises(ValueError, match="sample 1: the kernel refused input"):
        _report(inputs, said("bad_input"))
    assert _report(inputs, said("solved")).iterations == 2


def test_events_the_state_cannot_have_are_refused():
    log = make_hartley(steps=30, seed=3, dt=5e-3, **LOGS["quadruped"])
    session = _hartley_session(log, 5, HARTLEY)
    session.start(log.x0, log.P0)
    k = 0
    while True:  # a sample with a contact in the state and another not
        session.step(log.inputs.step(k, 0))
        k += 1
        legs = session.working()[0].legs
        if 0 < len(legs) < len(log.inputs.contacts):
            break
    kernel = session.kernel
    step = log.inputs.step(k, 0)
    y = np.ascontiguousarray(step.sample.y, dtype=float)
    R_y = 1e-4 * np.eye(3 * len(y))
    a, w = np.asarray(step.interval.a), np.asarray(step.interval.w)
    absent = next(i for i in range(len(y)) if i not in legs)
    outside = 1 << len(y)
    assert kernel.step(a, w, 5e-3, y, R_y, outside, 0, 0)[0] == "bad_events"
    assert kernel.step(a, w, 5e-3, y, R_y, 0, 0, 1 << legs[0])[0] == "bad_events"
    assert kernel.step(a, w, 5e-3, y, R_y, 1 << legs[0], 1 << legs[0], 0)[0] == "bad_events"
    assert kernel.step(a, w, 5e-3, y, R_y, 1 << absent, 0, 0)[0] == "bad_events"
    assert kernel.step(a, w, 5e-3, y, R_y, 0, 1 << absent, 0)[0] == "bad_events"
    assert kernel.step(a, w, 5e-3, y, R_y, 0, 0, 0)[0] == "solved"


def test_settings_the_kernel_cannot_hold_are_refused_when_built():
    module = kernel_module()
    args = dict(recentre_radius_m=30.0, sigma2_a=(1.0, 1.0, 1.0), sigma2_w=1.0, sigma2_bw=1.0, sigma2_ba=1.0,
                sigma2_c=1.0, policy=policy_fields(HARTLEY))
    with pytest.raises(ValueError, match="the horizon must lie in"):
        module.HartleyKernel(horizon=-1, contacts=4, **args)
    with pytest.raises(ValueError, match="the horizon must lie in"):
        module.HartleyKernel(horizon=2**31 - 1, contacts=4, **args)
    with pytest.raises(ValueError, match="holds 1 to 4 contacts"):
        module.HartleyKernel(horizon=1, contacts=5, **args)
    with pytest.raises(ValueError, match="holds 1 to 4 contacts"):
        module.HartleyKernel(horizon=1, contacts=0, **args)
    with pytest.raises(ValueError, match="no cost: it cannot backtrack"):
        module.HartleyKernel(horizon=1, contacts=4, **{**args, "policy": policy_fields(BLOESCH)})
    one = (1.0, 1.0, 1.0)
    other = dict(sigma2_a=one, sigma2_w=1.0, sigma2_ba=1.0, sigma2_bw=1.0, stance=one, swing=one,
                 policy=policy_fields(BLOESCH))
    with pytest.raises(ValueError, match="the horizon must lie in"):
        module.BloeschKernel(horizon=-1, contacts=4, **other)
    with pytest.raises(ValueError, match="holds 1 to 4 contacts"):
        module.BloeschKernel(horizon=1, contacts=5, **other)


def _an_arrival(family: str) -> tuple:
    """
    Returns the arguments of a kernel's set_arrival, for a prior with no contacts on Hartley's and four on Bloesch's.
    """
    if family == "hartley":
        z = np.zeros(21)
        z[:9] = np.eye(3).ravel()
        return z, [], np.eye(15), [*range(15)], np.zeros(15)
    z = np.zeros(33)
    z[6:15] = np.eye(3).ravel()
    return z, np.zeros((27, 28)), np.zeros(27)


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_kernel_that_was_not_started_refuses_what_needs_a_window(family):
    """
    Before start it holds no node: a step would read before its slots.
    """
    y, R_y = np.zeros((4, 3)), np.eye(12)
    if family == "hartley":
        kernel = _hartley_kernel_of(make_hartley(steps=2, seed=3, dt=5e-3, pattern="four"))
        calls = [lambda: kernel.step(None, None, 0.0, y, R_y, 0, 0, 0),
                 lambda: kernel.prepare(None, None, 0.0, y, R_y, 0, 0, 0), lambda: kernel.kinematic(0),
                 lambda: kernel.transition(0), lambda: kernel.solve(policy_fields(HARTLEY)),
                 lambda: kernel.epsilon(policy_fields(HARTLEY))]
    else:
        kernel = _bloesch_kernel_of(make_synthetic(steps=2, seed=3))
        calls = [lambda: kernel.step(None, None, 0.0, y, R_y, 0, 0),
                 lambda: kernel.prepare(None, None, 0.0, y, R_y, 0, 0), lambda: kernel.transition_information(0),
                 kernel.cost, lambda: kernel.solve(policy_fields(BLOESCH)),
                 lambda: kernel.epsilon(policy_fields(BLOESCH))]
    calls += [kernel.working, kernel.factorize, kernel.marginalize, kernel.arrival, lambda: kernel.node(0),
              lambda: kernel.node_rows(0), lambda: kernel.apply([]),
              lambda: kernel.set_arrival(*_an_arrival(family))]
    for call in calls:
        with pytest.raises(ValueError, match="no prior: start the kernel first"):
            call()


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_node_the_window_does_not_hold_is_refused(family):
    if family == "hartley":
        log = make_hartley(steps=2, seed=3, dt=5e-3, pattern="four")
        kernel = _hartley_kernel_of(log)
    else:
        log = make_synthetic(steps=2, seed=3)
        kernel = _bloesch_kernel_of(log)
    assert kernel.start(log.x0.pack(), log.P0)
    a, w, z = np.zeros(3), np.zeros(3), np.array(log.x0.pack(), dtype=float)
    if family == "hartley":
        calls = (lambda j: kernel.set_node(j, z, []), lambda j: kernel.set_transition(j, a, w, 1e-3, [], np.eye(15)),
                 lambda j: kernel.set_kinematic(j, None, [], None, []), kernel.transition, kernel.kinematic)
    else:
        d = len(log.P0)
        calls = (lambda j: kernel.set_node(j, z), lambda j: kernel.set_transition(j, a, w, 1e-3, np.eye(d)),
                 lambda j: kernel.set_kinematic(j, None, [], None), kernel.transition_information,
                 lambda j: kernel.make_transition(j, a, w, 1e-3, 0, np.ones(3), 1.0, 1.0, 1.0, np.ones(3), np.ones(3)))
    # 1 first: its slot lies in the storage, so a check left out fails on the refusal the test expected, and not on a
    # write before the storage, whose outcome is undefined (a failed assertion at one build, a hang at another)
    for j in (1, -1):
        for call in (kernel.node, kernel.node_rows, *calls):
            with pytest.raises(ValueError, match=f"no node {j}: the window holds 1"):
                call(j)
    dimension = 15 if family == "hartley" else len(log.P0)
    with pytest.raises(ValueError, match="the window holds 1 nodes, the increments 2"):
        kernel.apply([np.zeros(dimension), np.zeros(dimension)])
    with pytest.raises(ValueError, match="the window holds 1 nodes, the increments 0"):
        kernel.apply([])
    for wrong in (3, dimension + 3, 100):
        with pytest.raises(ValueError, match=f"node 0 has {dimension} coordinates, its increment {wrong}"):
            kernel.apply([np.zeros(wrong)])
    with pytest.raises(ValueError, match="a window of one node has none to marginalize"):
        kernel.marginalize()


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_window_its_slots_cannot_hold_is_refused(family):
    if family == "hartley":
        kernel = _hartley_kernel_of(make_hartley(steps=2, seed=3, dt=5e-3, pattern="four"), 2)
        load = lambda n: kernel.set_window(n, np.zeros(3))
    else:
        kernel = _bloesch_kernel_of(make_synthetic(steps=2, seed=3), 2)
        load = kernel.set_window
    for n in (-1, 0, 6, 1000):
        with pytest.raises(ValueError, match=f"a window of {n} nodes: this kernel holds 1 to 5"):
            load(n)
    load(5)
    assert kernel.nodes() == 5


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_window_that_was_refused_leaves_a_started_kernel_started(family):
    """
    It takes the next step: only a window loaded by hand refuses one.
    """
    R_y = 1e-4 * np.eye(12)
    if family == "hartley":
        log = make_hartley(steps=2, seed=3, dt=5e-3, pattern="four")
        kernel = _hartley_kernel_of(log)
        refused = [lambda: kernel.set_window(0, np.zeros(3)), lambda: kernel.set_window(1, np.zeros(1))]
        first, bits = np.ascontiguousarray(log.inputs.y[0], dtype=float), (0, 0, 0b1111)
    else:
        log = make_synthetic(steps=2, seed=3)
        kernel = _bloesch_kernel_of(log)
        refused = [lambda: kernel.set_window(0)]
        first, bits = np.ascontiguousarray(log.inputs.y[0], dtype=float), (0, 0b1111)
    assert kernel.start(log.x0.pack(), log.P0)
    for call in refused:
        with pytest.raises(ValueError):
            call()
    assert kernel.step(None, None, 0.0, first, R_y, *bits)[0] == "solved"


def test_hartleys_kernel_refuses_contacts_its_factors_cannot_hold():
    """
    A contact out of the robot would index past the slots, and one the state does not hold has no column.
    """
    log = make_hartley(steps=2, seed=3, dt=5e-3, pattern="four")
    kernel = _hartley_kernel_of(log)
    with pytest.raises(ValueError, match="origin must have shape"):
        kernel.set_window(1, np.zeros(1))
    kernel.set_window(1, np.zeros(3))
    a, w, y = np.zeros(3), np.zeros(3), np.zeros((4, 3))
    state = lambda m: np.array([*np.eye(3).ravel(), *np.zeros(12 + 3 * m)])
    for legs, says in (([4], "no contact 4: the robot has 4"), ([-1], "no contact -1: the robot has 4"),
                       ([100000], "no contact 100000: the robot has 4"), ([0, 0], "contact 0 is named twice")):
        m, n = len(legs), 3 * len(legs)
        with pytest.raises(ValueError, match=says):
            kernel.set_node(0, state(m), legs)
        with pytest.raises(ValueError, match=says):
            kernel.set_transition(0, a, w, 1e-3, legs, np.eye(15 + n))
        with pytest.raises(ValueError, match=says):
            kernel.set_kinematic(0, y, legs, np.eye(n), [])
        with pytest.raises(ValueError, match=says):
            kernel.set_kinematic(0, y, [], np.eye(0), legs)
        with pytest.raises(ValueError, match=says):
            kernel.set_arrival(state(m), legs, np.eye(15), [*range(15)], np.zeros(15))
    kernel.set_node(0, state(0), [])
    with pytest.raises(ValueError, match="contact 1 is not in node 0"):
        kernel.set_transition(0, a, w, 1e-3, [1], np.eye(18))
    with pytest.raises(ValueError, match="contact 1 is not in node 0"):
        kernel.set_kinematic(0, y, [1], np.eye(3), [])
    kernel.set_node(0, state(1), [1])
    kernel.set_kinematic(0, y, [1], np.eye(3), [])
    with pytest.raises(ValueError, match="contact 1 is not in node 0"):
        kernel.set_node(0, state(0), [])
    kernel.set_node(0, state(1), [1])  # the same contact, another state: what a test does between factorizations
    kernel.set_window(1, np.zeros(3))  # a window loaded anew holds no factors of the last
    assert kernel.kinematic(0)[0] == []
    kernel.set_node(0, state(0), [])
    kernel.set_node(0, state(1), [1])
    kernel.set_kinematic(0, y, [1], np.eye(3), [])
    too_many = [*range(9), 15, 16, 17, *range(9, 15)]
    with pytest.raises(ValueError, match="an arrival holds the base, some of its anchor's contacts"):
        kernel.set_arrival(state(0), [], np.eye(18), too_many, np.zeros(18))
    with pytest.raises(ValueError, match="an arrival holds the base, some of its anchor's contacts"):
        kernel.set_arrival(state(0), [], np.eye(16), [*range(16)], np.zeros(16))
    with pytest.raises(ValueError, match="an arrival holds the base, some of its anchor's contacts"):
        kernel.set_arrival(state(0), [], np.eye(14), [*range(14)], np.zeros(14))
    far = [*range(9), 30, 31, 32, *range(9, 15)]
    with pytest.raises(ValueError, match="an arrival's contact its anchor does not hold"):
        kernel.set_arrival(state(1), [1], np.eye(18), far, np.zeros(18))
    before = [*range(9), 0, 1, 2, *range(9, 15)]
    with pytest.raises(ValueError, match="an arrival's contact its anchor does not hold"):
        kernel.set_arrival(state(1), [1], np.eye(18), before, np.zeros(18))


def test_bloeschs_kernel_refuses_contacts_its_factors_cannot_hold():
    log = make_synthetic(steps=2, seed=3)
    kernel = _bloesch_kernel_of(log)
    kernel.set_window(1)
    y = np.zeros((4, 3))
    for legs, says in (([4], "no contact 4: the robot has 4"), ([100000], "no contact 100000: the robot has 4"),
                       ([0, 0], "contact 0 is named twice")):
        with pytest.raises(ValueError, match=says):
            kernel.set_kinematic(0, y, legs, np.eye(3 * len(legs)))


def test_the_long_runs_read_what_they_are_given():
    log = make_hartley(steps=2, seed=3, dt=5e-3, pattern="four")
    kernel = _hartley_kernel_of(log)
    assert kernel.start(log.x0.pack(), log.P0)
    one = (np.zeros((1, 3)), np.zeros((1, 3)), np.ones(1), np.zeros((1, 4, 3)), np.eye(12), np.zeros((1, 3)), 0,
           policy_fields(HARTLEY))
    with pytest.raises(ValueError, match="dt must have one dimension"):
        kernel.run(one[0], one[1], np.array(5e-3), *one[3:])
    for bad in (np.nan, -1.0, 1e30):
        with pytest.raises(ValueError, match="flags must hold bits"):
            kernel.run(*one[:5], np.array([[0.0, bad, 0.0]]), *one[6:])
        with pytest.raises(ValueError, match="flags must hold bits"):
            kernel.run(np.zeros((2, 3)), np.zeros((2, 3)), np.ones(2), np.zeros((2, 4, 3)), np.eye(12),
                       np.array([[0.0, 0.0, 0.0], [0.0, 0.0, bad]]), *one[6:])


def test_hartleys_kernel_refuses_a_retreat_at_each_call_that_takes_a_policy():
    log = make_hartley(steps=2, seed=3, dt=5e-3, pattern="four")
    kernel = _hartley_kernel_of(log)
    assert kernel.start(log.x0.pack(), log.P0)
    long_run = lambda fields: kernel.run(np.zeros((1, 3)), np.zeros((1, 3)), np.ones(1), np.zeros((1, 4, 3)),
                                         np.eye(12), np.zeros((1, 3)), 0, fields)
    for call in (kernel.solve, kernel.epsilon, long_run):
        with pytest.raises(ValueError, match="no cost"):
            call(policy_fields(BLOESCH))


@pytest.mark.parametrize("family,policy,kept", [("hartley", P3(0.03, 2, 4, 1e-6, 1e-3), True),
                                                ("hartley", HARTLEY, True), ("hartley", Fixed(1), False),
                                                ("bloesch", P3(0.03, 2, 4, 1e-6, 1e-3), False),
                                                ("bloesch", BLOESCH, True), ("bloesch", Fixed(1), False)],
                         ids=["hartley-p3", "hartley-converged", "hartley-fixed", "bloesch-p3", "bloesch-own",
                              "bloesch-fixed"])
def test_what_a_solve_says_of_its_factorization(family, policy, kept):
    """
    Through the kernel's own solve: the last factorization serves the covariance on each policy that says so, and after
    epsilon on none, as that factorization is the copy's.
    """
    if family == "hartley":
        log = make_hartley(steps=30, seed=3, dt=5e-3, pattern="four")
        kernel, _ = _hartley_kernel_of(log, 5), _hartley_session(log, 5, HARTLEY)
    else:
        log = make_synthetic(steps=30, seed=3)
        kernel, _ = _bloesch_kernel_of(log, 5), _bloesch_session(log, 5, BLOESCH)
    fields = policy_fields(policy)
    M = len(log.inputs.contacts)
    y = np.ascontiguousarray(log.inputs.y[0], dtype=float)
    R_y = 1e-4 * np.eye(3 * M)
    assert kernel.start(log.x0.pack(), log.P0)
    if family == "hartley":
        assert kernel.prepare(None, None, 0.0, y, R_y, 0, 0, (1 << M) - 1) == "solved"
    else:
        assert kernel.prepare(None, None, 0.0, y, R_y, 0, (1 << M) - 1) == "solved"
    done = 0
    for k in range(20):
        a, w = np.ascontiguousarray(log.inputs.a[k]), np.ascontiguousarray(log.inputs.w[k])
        y = np.ascontiguousarray(log.inputs.y[k + 1], dtype=float)
        if family == "hartley":
            assert kernel.prepare(a, w, log.inputs.dt, y, R_y, (1 << M) - 1, 0, 0) == "solved"
        else:
            assert kernel.prepare(a, w, log.inputs.dt, y, R_y, (1 << M) - 1, (1 << M) - 1) == "solved"
        status, _, _, norms, _ = kernel.solve(fields)
        assert status in ("converged", "one_step")
        assert kernel.factorized() == kept, (k, norms)
        assert kernel.epsilon(policy_fields(HARTLEY if family == "hartley" else BLOESCH)) < 1e3
        assert not kernel.factorized()
        done += 1
    assert done == 20


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_kernel_loaded_with_one_window_takes_no_step(family):
    """
    It holds no noise values, and a step would whiten with whatever stands in for them. Starting it makes it a kernel
    like another.
    """
    from legged_estimation.inference.gn import bloesch_kernel, hartley_kernel
    from window_logs import bloesch_windows, hartley_windows

    y, R_y = np.zeros((4, 3)), np.eye(12)
    if family == "hartley":
        windows, log = hartley_windows()
        kernel = hartley_kernel(windows[30], HARTLEY)
        calls = [lambda: kernel.step(None, None, 0.0, y, R_y, 0, 0, 0),
                 lambda: kernel.prepare(None, None, 0.0, y, R_y, 0, 0, 0),
                 lambda: kernel.run(np.zeros((1, 3)), np.zeros((1, 3)), np.ones(1), np.zeros((1, 4, 3)), R_y,
                                    np.zeros((1, 3)), 0, policy_fields(HARTLEY))]
    else:
        windows, log = bloesch_windows()
        kernel = bloesch_kernel(windows[30], BLOESCH)
        calls = [lambda: kernel.step(None, None, 0.0, y, R_y, 0, 0),
                 lambda: kernel.prepare(None, None, 0.0, y, R_y, 0, 0)]
    for call in calls:
        with pytest.raises(ValueError, match="loaded by hand: it takes no step"):
            call()
    assert kernel.working() is not None
    assert not kernel.start(log.x0.pack() * np.nan, log.P0)  # a prior that was refused changes nothing
    for call in calls:
        with pytest.raises(ValueError, match="loaded by hand: it takes no step"):
            call()
    assert kernel.start(log.x0.pack(), log.P0)
    assert kernel.nodes() == 1


def test_shapes_are_refused_with_their_names():
    log = make_hartley(steps=5, seed=3, dt=5e-3, **LOGS["four"])
    session = _hartley_session(log, 2, HARTLEY)
    session.start(log.x0, log.P0)
    session.step(log.inputs.step(0, 0))
    y, R_y, a = np.zeros((4, 3)), np.zeros((12, 12)), np.zeros(3)
    with pytest.raises(ValueError, match=r"^y must have shape"):
        session.kernel.step(None, None, 0.0, np.zeros((3, 3)), R_y, 0, 0, 0)
    with pytest.raises(ValueError, match=r"^R_y must have shape"):
        session.kernel.step(None, None, 0.0, y, np.zeros((3, 3)), 0, 0, 0)
    with pytest.raises(ValueError, match=r"^w must be an array"):
        session.kernel.step(a, None, 1e-3, y, R_y, 0, 0, 0)
    with pytest.raises(ValueError, match=r"^a must be an array"):
        session.kernel.prepare("no", a, 1e-3, y, R_y, 0, 0, 0)
    with pytest.raises(ValueError, match=r"^W must be an array"):
        session.kernel.set_kinematic(0, y, [], None, [])
    bloesch = make_synthetic(steps=5, seed=3)
    other = _bloesch_session(bloesch, 2, BLOESCH)
    other.start(bloesch.x0, bloesch.P0)
    other.step(bloesch.inputs.step(0, 0))
    with pytest.raises(ValueError, match=r"^w must be an array"):
        other.kernel.step(a, None, 1e-3, y, R_y, 0, 0)
    with pytest.raises(ValueError, match=r"^a must be an array"):
        other.kernel.prepare("no", a, 1e-3, y, R_y, 0, 0)
    with pytest.raises(ValueError, match=r"^W must be an array"):
        other.kernel.set_kinematic(0, y, [], None)
    with pytest.raises(ValueError, match=r"^y must be an array"):
        other.kernel.set_kinematic(0, "no", [], np.eye(3))


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_first_factorization_that_fails_raises_as_the_python_does(family):
    """
    A prior with no information on the base leaves the first node undetermined, where the Python raises UndeterminedNode
    at the same step.
    """
    if family == "hartley":
        log = make_hartley(steps=5, seed=3, dt=5e-3, **LOGS["four"])
        P0 = np.diag(np.full(15, 1e30))
        ours, theirs = _hartley_session(log, 2, HARTLEY), _hartley_python(log, 2, HARTLEY)
    else:
        log = make_synthetic(steps=5, seed=3)
        P0 = np.diag(np.full(len(log.P0), 1e30))
        ours, theirs = _bloesch_session(log, 2, BLOESCH), _bloesch_python(log, 2, BLOESCH)
    P0[0, 0] = 1e-30
    ours.start(log.x0, P0)
    theirs.start(log.x0, P0)
    with pytest.raises(UndeterminedNode):
        theirs.step(log.inputs.step(0, 0))
    with pytest.raises(UndeterminedNode, match="sample 0"):
        ours.step(log.inputs.step(0, 0))


def _with_jumps(log, every: int, size: float):
    """
    Returns a log whose contact points jump every so many samples: from about 1 m p3's steps may grow, and from about 30
    m the iteration is lost, where two engines differ by amplified rounding.
    """
    rng = np.random.default_rng(1)
    y = np.array(log.inputs.y)
    for k in range(every - 1, len(y), every):
        y[k] = y[k] + size * rng.normal(size=y[k].shape)
    return replace(log, inputs=replace(log.inputs, y=y))


def test_a_window_marked_invalid_holds_its_warm_start_exactly():
    """
    Steps that grow: p3 goes back to where the window started and says so, bit for bit, and its covariance is of that
    state. The steps run on the kernel directly, prepare and then solve, to read the warm start.
    """
    from legged_estimation.models.sensors import contact_step, kinematic_covariance

    log = _with_jumps(make_hartley(steps=120, seed=3, dt=5e-3, **LOGS["four"]), 25, 3.0)
    p3 = P3(0.03, 2, 4, 1e-6, 1e-3)
    kernel = _hartley_kernel_of(log, 5, p3)
    assert kernel.start(log.x0.pack(), log.P0)
    bits = lambda flags: sum(1 << int(i) for i in np.flatnonzero(flags))
    in_state = np.zeros(len(log.inputs.contacts), dtype=bool)
    marked = 0
    for k in range(log.inputs.steps):
        step = log.inputs.step(k, 0)
        sample, interval = step.sample, step.interval
        events = contact_step(in_state, sample.contact, sample.fresh)
        in_state = events.in_state
        y, R_y = np.ascontiguousarray(sample.y), kinematic_covariance(sample.J, log.kinematics)
        if interval is None:
            assert kernel.prepare(None, None, 0.0, y, R_y, 0, 0, bits(events.add)) == "solved"
        else:
            assert kernel.prepare(np.asarray(interval.a), np.asarray(interval.w), interval.dt, y, R_y,
                                  bits(events.correct), bits(events.remove), bits(events.add)) == "solved"
        before = [kernel.node(j)[0].copy() for j in range(kernel.nodes())]
        status, success, _, _, _ = kernel.solve(policy_fields(p3))
        if status == "invalid":
            marked += 1
            assert not success
            for j, z in enumerate(before):
                assert np.array_equal(kernel.node(j)[0], z), (k, j)
    assert marked > 0


@pytest.mark.parametrize("policy", [P3(0.03, 2, 4, 1e-6, 1e-3), Fixed(1)], ids=["p3", "one_step"])
def test_jumps_in_the_measurements_go_as_in_the_python(policy):
    """
    Measurements that jump after a good start: the statuses and the states each step.
    """
    log = _with_jumps(make_hartley(steps=120, seed=3, dt=5e-3, **LOGS["four"]), 25, 3.0)
    ours, theirs = _hartley_session(log, 5, policy), _hartley_python(log, 5, policy)
    ours.start(log.x0, log.P0)
    theirs.start(log.x0, log.P0)
    states = 0.0
    for k in range(log.inputs.steps):
        a, b = ours.step(log.inputs.step(k, 0)), theirs.step(log.inputs.step(k, 0))
        assert a.status == b.status, k
        x_o, P_o, o_o = ours.working()
        x_t, P_t, o_t = theirs.working()
        assert np.all(np.isfinite(x_o.pack())) and np.all(np.isfinite(P_o))
        s = np.sqrt(np.diag(P_t))
        states = larger(states, np.max(np.abs(hs.boxminus(hs.translate(x_o, o_o - o_t), x_t)) / s))
    assert_cmp(f"gn.jumps.{type(policy).__name__}", states, 1e-5, note="sigma, by entry, each step")


def test_a_cap_of_one_step_has_the_covariance_of_its_iterate():
    """
    A cap of one step ends every window at the cap, past the guard, whose factorization is of the iterate it keeps:
    against the Python's sweep at that iterate.
    """
    log = make_hartley(steps=300, seed=3, dt=5e-3, **LOGS["four"])
    stopped = Converged(1e-10, 1e-6, 1, True, 1e-3)
    ours, theirs = _hartley_session(log, 5, stopped), _hartley_python(log, 5, stopped)
    ours.start(log.x0, log.P0)
    theirs.start(log.x0, log.P0)
    worst = 0.0
    for k in range(log.inputs.steps):
        a, b = ours.step(log.inputs.step(k, 0)), theirs.step(log.inputs.step(k, 0))
        assert a.status == b.status
        _, P_o, o_o = ours.working()
        _, P_t, o_t = theirs.working()
        T = hs.adjoint_translation(o_o - o_t, len(P_o) // 3 - 5)
        moved = T @ P_o @ T.T
        s = np.sqrt(np.diag(P_t))
        worst = larger(worst, np.max(np.abs(moved - P_t) / np.outer(s, s)))
    assert_cmp("gn.covariance_at_the_cap", worst, 5e-9, note="correlation scale, one step per window")


def _hartley_moved(window, rng, size: float = 1e-3):
    return window.retract([size * rng.normal(size=d) for d in window.tangent_dims])


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_epsilon_is_the_pythons_distance_and_leaves_the_window(family, rng):
    """
    The distance of a window's states from its fixed point, in C++ on a copy, against the Python's own: the kernel's
    states and arrival come back as they were.
    """
    from legged_estimation.inference.gn import bloesch_kernel, hartley_kernel
    from legged_estimation.inference.window_metric import distance, reference_metric
    from window_logs import bloesch_minimum, bloesch_windows, hartley_windows, sample

    worst = 0.0
    windows = hartley_windows()[0] if family == "hartley" else bloesch_windows()[0]
    target = policy_fields(HARTLEY if family == "hartley" else BLOESCH)
    for window in sample(windows, 25):
        moved = _hartley_moved(window, rng)
        kernel = (hartley_kernel if family == "hartley" else bloesch_kernel)(moved, HARTLEY if family == "hartley"
                                                                             else BLOESCH)
        before = [kernel.node(j) for j in range(kernel.nodes())]
        ours = kernel.epsilon(target)
        for j, node in enumerate(before):
            now = kernel.node(j)
            assert np.array_equal(now[0], node[0]) if family == "hartley" else np.array_equal(now, node)
        if family == "hartley":
            theirs = ReferenceGN().solve(moved, ReferenceOptions(HARTLEY)).problem
        else:
            theirs = bloesch_minimum(moved)
        python = distance(moved, theirs, reference_metric(theirs.normalized()))
        worst = larger(worst, abs(ours - python) / max(python, 1.0))
    assert_cmp(f"gn.epsilon.{family}", worst, 3e-12,
               note="|C++ - Python| over the Python's, at a distance of about 1e-3 per coordinate; each stops at its "
                    "own rule's last step")


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_window_with_no_fixed_point_within_the_policy_reads_infinity(family):
    from legged_estimation.inference.gn import bloesch_kernel, hartley_kernel
    from window_logs import bloesch_windows, hartley_windows

    never = Converged(1e-300, 1e-300, 1, False, 1e-3)
    windows = hartley_windows()[0] if family == "hartley" else bloesch_windows()[0]
    window = _hartley_moved(windows[30], np.random.default_rng(1))
    kernel = (hartley_kernel if family == "hartley" else bloesch_kernel)(window, never)
    before = kernel.node(0)
    assert kernel.epsilon(policy_fields(never)) == np.inf
    now = kernel.node(0)
    assert np.array_equal(now[0], before[0]) if family == "hartley" else np.array_equal(now, before)


def test_the_retreat_is_the_pythons(monkeypatch, rng):
    """
    Starts far enough from the minimum that a full step is found wanting, where the policy's retreat takes over: the
    Python's and the kernel's end in the same place, and the Python did retreat.
    """
    from legged_estimation.inference.gn import bloesch_kernel
    from legged_estimation.inference.window_metric import distance, reference_metric
    from legged_estimation.models.bloesch.state import State
    from window_logs import away, bloesch_windows

    calls = []
    original = policies._retreat

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(policies, "_retreat", counted)
    worst, along, compared = 0.0, 0.0, 0
    for window in bloesch_windows()[0][10:]:
        start = away(window, rng, attitude=0.3, feet=0.1)
        before = len(calls)
        try:
            theirs = ReferenceGN().solve(start, ReferenceOptions(BLOESCH))
        except np.linalg.LinAlgError:
            continue
        if len(calls) == before or not theirs.success:
            continue
        kernel = bloesch_kernel(start, BLOESCH)
        status, success, steps, norms, _ = kernel.solve(policy_fields(BLOESCH))
        assert status == theirs.status and success
        states = tuple(State.unpack(kernel.node(j), start.nodes[0].m) for j in range(kernel.nodes()))
        ours = replace(start, nodes=states)
        reference = theirs.problem
        worst = larger(worst, distance(ours, reference, reference_metric(reference.normalized())))
        # the way there, the retreat's own trials in it: the steps above rounding are the same steps
        assert np.all(np.isfinite(norms)) and np.all(np.isfinite(theirs.step_norms))
        path = [n for n in theirs.step_norms if n > 1e-6]
        assert len([n for n in norms if n > 1e-6]) == len(path)
        for a, b in zip(norms, path, strict=False):
            along = larger(along, abs(a - b) / b)
        compared += 1
    assert compared >= 3, compared
    assert_cmp("gn.retreat.solution", worst, 2e-10, note=f"sigma, {compared} windows where the Python retreated")
    assert_cmp("gn.retreat.steps", along, 1e-6, note="relative, the steps above 1e-6 on the way to the minimum")


def test_a_retreat_with_no_trial_on_the_line_is_the_pythons(rng):
    """
    An Armijo line no trial can meet, one halving allowed: the full step stands and is swept again.
    """
    from legged_estimation.inference.gn import bloesch_kernel
    from legged_estimation.inference.window_metric import distance, reference_metric
    from legged_estimation.models.bloesch.state import State
    from window_logs import away, bloesch_windows

    hopeless = BloeschGN(1e-10, 1e-6, 20, 1e-3, 0.5, 0.9999, 1)
    worst, compared = 0.0, 0
    for window in bloesch_windows()[0][10:60]:
        start = away(window, rng, attitude=0.3, feet=0.1)
        try:
            theirs = ReferenceGN().solve(start, ReferenceOptions(hopeless))
        except np.linalg.LinAlgError:
            continue
        kernel = bloesch_kernel(start, hopeless)
        status, success, _, _, _ = kernel.solve(policy_fields(hopeless))
        assert status == theirs.status and success == theirs.success
        if theirs.success:
            states = tuple(State.unpack(kernel.node(j), start.nodes[0].m) for j in range(kernel.nodes()))
            reference = theirs.problem
            worst = larger(worst, distance(replace(start, nodes=states), reference,
                                           reference_metric(reference.normalized())))
            compared += 1
    assert compared >= 3, compared
    assert_cmp("gn.retreat.no_trial", worst, 1e-9, note=f"sigma, {compared} windows")


@pytest.mark.parametrize("size", [1e-8, 1e-3, 0.5])
def test_the_retraction_is_the_groups(size, rng):
    """
    X Exp(d) against the Python's Exp(Ad_X d) X, on both families' way of moving a state.
    """
    from legged_estimation.inference.gn import bloesch_kernel, hartley_kernel
    from window_logs import bloesch_windows, hartley_windows

    worst = 0.0
    window = next(w for w in hartley_windows()[0] if len(w.nodes) == 6)
    window = window.translate(-window.nodes[0].p)
    kernel = hartley_kernel(window, HARTLEY)
    body = [size * rng.normal(size=d) for d in window.tangent_dims]
    kernel.apply(body)
    for j, x in enumerate(window.nodes):
        moved = hs_state(*kernel.node(j))
        expected = hs.boxplus(x, _ad(x) @ body[j])
        worst = larger(worst, np.max(np.abs(moved.pack() - expected.pack())))
    other = next(w for w in bloesch_windows()[0] if len(w.nodes) == 6)
    kernel = bloesch_kernel(other, BLOESCH)
    increments = [size * rng.normal(size=d) for d in other.tangent_dims]
    kernel.apply(increments)
    for j, x in enumerate(other.nodes):
        worst = larger(worst, np.max(np.abs(kernel.node(j) - bs.boxplus(x, increments[j]).pack())))
    assert_cmp(f"gn.retraction.{size:g}", worst, 1e-13, note="largest entry, the positions below a metre")


def test_a_kept_warm_start_has_its_own_covariance_as_the_pythons():
    """
    p3 marks a window whose steps do not shrink and keeps its warm start: its covariance is of that state, from a fresh
    sweep there, as the Python's, and so is the state.
    """
    log = _with_jumps(make_hartley(steps=120, seed=3, dt=5e-3, **LOGS["four"]), 25, 3.0)
    p3 = P3(0.03, 2, 4, 1e-6, 1e-3)
    ours, theirs = _hartley_session(log, 5, p3), _hartley_python(log, 5, p3)
    ours.start(log.x0, log.P0)
    theirs.start(log.x0, log.P0)
    marked, worst, states = 0, 0.0, 0.0
    for k in range(log.inputs.steps):
        step = log.inputs.step(k, 0)
        a, b = ours.step(step), theirs.step(step)
        assert a.status == b.status, k
        marked += b.status == "invalid"
        x_o, P_o, o_o = ours.working()
        x_t, P_t, o_t = theirs.working()
        assert x_o.legs == x_t.legs
        T = hs.adjoint_translation(o_o - o_t, x_o.m)
        s = np.sqrt(np.diag(P_t))
        states = larger(states, np.max(np.abs(hs.boxminus(hs.translate(x_o, o_o - o_t), x_t)) / s))
        if b.status == "invalid":
            worst = larger(worst, np.max(np.abs(T @ P_o @ T.T - P_t) / np.outer(s, s)))
    assert marked > 0
    assert_cmp("gn.covariance_of_a_kept_start", worst, 1e-5, note=f"correlation scale, {marked} windows marked")
    assert_cmp("gn.state_of_a_kept_start", states, 1e-5, note="sigma, by entry, each step")


def test_bloeschs_kept_warm_start_is_the_pythons():
    log = _with_jumps(make_synthetic(steps=120, seed=3), 25, 3.0)
    p3 = P3(0.03, 2, 4, 1e-6, 1e-3)
    ours, theirs = _bloesch_session(log, 5, p3), _bloesch_python(log, 5, p3)
    ours.start(log.x0, log.P0)
    theirs.start(log.x0, log.P0)
    marked, covariance, states = 0, 0.0, 0.0
    for k in range(log.inputs.steps):
        step = log.inputs.step(k, 0)
        a, b = ours.step(step), theirs.step(step)
        assert a.status == b.status, k
        marked += b.status == "invalid"
        x_o, P_o, _ = ours.working()
        x_t, P_t, _ = theirs.working()
        s = np.sqrt(np.diag(P_t))
        states = larger(states, np.max(np.abs(bs.boxminus(x_o, x_t)) / s))
        covariance = larger(covariance, np.max(np.abs(P_o - P_t) / np.outer(s, s)))
    assert marked > 0
    assert_cmp("gn.bloesch.covariance_of_a_kept_start", covariance, 1e-7, note=f"correlation scale, {marked} windows")
    assert_cmp("gn.bloesch.state_of_a_kept_start", states, 1e-6, note="sigma, by entry, each step")


def test_a_state_that_does_not_factorize_has_no_covariance_as_in_the_python():
    """
    One step per window takes no measure of what it leaves: at an interval whose rate is out of reach the sweep at the
    output fails, here as in the Python.
    """
    log = make_synthetic(steps=120, seed=3)
    axis = np.array([1.0, 0.0, 0.0])
    fast = replace(log, inputs=replace(log.inputs, w=log.inputs.w + 0.9 / log.inputs.dt * axis))
    policy = Fixed(1)
    ours, theirs = _bloesch_session(fast, 0, policy), _bloesch_python(fast, 0, policy)
    ours.start(fast.x0, fast.P0)
    theirs.start(fast.x0, fast.P0)
    failed = None
    for k in range(fast.inputs.steps):
        step = fast.inputs.step(k, 0)
        try:
            theirs.step(step)
            ours.step(step)
            theirs.working()
        except np.linalg.LinAlgError:
            failed = k
            break
        ours.working()
    assert failed is not None
    with pytest.raises(UndeterminedNode):
        ours.working()


def test_a_sweep_that_failed_has_no_pivots_to_read():
    """
    A first factorization that fails leaves its nodes without pivots, on a window of as many nodes as the last sweep's:
    the ratio is no number, and not what that sweep left. Process-noise inputs that overflow are refused as bad_noise.
    """
    log = make_hartley(steps=4, seed=3, dt=5e-3, pattern="four")
    kernel = _hartley_kernel_of(log)
    assert kernel.start(log.x0.pack(), log.P0)
    y = np.ascontiguousarray(log.inputs.y[0], dtype=float)
    R_y = 1e-4 * np.eye(12)
    assert kernel.step(None, None, 0.0, y, R_y, 0, 0, 0b1111)[0] == "solved"
    w = np.zeros(3)
    for _ in range(4):
        assert kernel.step(np.ascontiguousarray(log.inputs.a[0]), w, 5e-3, y, R_y, 0b1111, 0, 0)[0] == "solved"
        assert 0.0 < kernel.pivot_ratio() <= 1.0
    assert kernel.nodes() == 3
    for a_val, dt in ((1e200, 5e-3), (1e50, 1e150)):
        assert kernel.step(np.array([a_val, 0.0, 0.0]), w, dt, y, R_y, 0b1111, 0, 0)[0] == "bad_noise"
        assert kernel.nodes() == 3
    anchor, legs, W0, S0, c0 = kernel.arrival()
    kernel.set_arrival(anchor, legs, np.zeros_like(W0), S0, np.zeros_like(c0))
    assert kernel.step(np.ascontiguousarray(log.inputs.a[0]), w, 5e-3, y, R_y, 0, 0, 0)[0] == "undetermined"
    assert kernel.nodes() == 3 and np.isnan(kernel.pivot_ratio())


def test_a_kernel_that_reports_no_covariance_raises_in_its_session():
    class NoCovariance:
        def working(self):
            return None

    log = make_hartley(steps=3, seed=3, dt=5e-3, pattern="four")
    session = _hartley_session(log, 2, HARTLEY)
    session.start(log.x0, log.P0)
    session.kernel = NoCovariance()
    with pytest.raises(UndeterminedNode, match="does not factorize"):
        session.working()


def test_a_slide_whose_oldest_node_is_undetermined_raises_as_the_python_does():
    """
    The marginalization holds its own pivot test: a contact of the oldest state that lifts off with no measurement there
    and no arrival has nothing on it.
    """
    from legged_estimation.inference.gn import hartley_kernel
    from legged_estimation.problems.arrival import SqrtArrival
    from window_logs import hartley_windows

    window = next(w for w in hartley_windows()[0] if len(w.nodes) > 1 and w.nodes[0].m > len(w.trans[0].legs))
    q = len(window.arrival.c0)
    nothing = SqrtArrival(window.arrival.anchor, np.zeros((q, q)), window.arrival.S0, np.zeros(q))
    empty = replace(window, arrival=nothing, kin=(None, *window.kin[1:]))
    with pytest.raises(UndeterminedNode):
        empty.marginalize_oldest()
    kernel = hartley_kernel(empty, HARTLEY)
    assert kernel.marginalize() is False
    assert kernel.nodes() == len(empty.nodes)


def test_a_slide_of_bloeschs_window_whose_pivots_part_fails_there():
    """
    Every contact stays in this model's state, so a transition alone determines the oldest node: the pivot test meets an
    arrival with one row 1e20 times the rest.
    """
    from legged_estimation.inference.gn import bloesch_kernel
    from legged_estimation.problems.arrival import SqrtArrival
    from window_logs import bloesch_windows

    window = next(w for w in bloesch_windows()[0] if len(w.nodes) > 1)
    W0 = np.array(window.arrival.W0)
    W0[0] *= 1e20
    parted = replace(window, arrival=SqrtArrival(window.arrival.anchor, W0, window.arrival.S0, window.arrival.c0))
    with pytest.raises(UndeterminedNode):
        parted.marginalize_oldest()
    kernel = bloesch_kernel(parted, BLOESCH)
    assert kernel.marginalize() is False
    assert kernel.nodes() == len(parted.nodes)


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_slide_that_fails_on_the_way_is_reported(family):
    """
    A prior with nothing on the base, and no solve to find that first: the slide meets it at its own pivot test.
    """
    y, R_y = np.zeros((4, 3)), 1e-4 * np.eye(12)
    a, w = np.array([0.0, 0.0, 9.81]), np.zeros(3)
    if family == "hartley":
        log = make_hartley(steps=3, seed=3, dt=5e-3, pattern="four")
        P0 = np.diag(np.full(15, 1e30))
        P0[0, 0] = 1e-30
        kernel = _hartley_kernel_of(log, 0)
        assert kernel.start(log.x0.pack(), P0)
        assert kernel.prepare(None, None, 0.0, y, R_y, 0, 0, 0) == "solved"
        assert kernel.prepare(a, w, 5e-3, y, R_y, 0, 0, 0) == "undetermined"
    else:
        log = make_synthetic(steps=3, seed=3)
        P0 = np.diag(np.full(len(log.P0), 1e30))
        P0[0, 0] = 1e-30
        kernel = _bloesch_kernel_of(log, 0)
        assert kernel.start(log.x0.pack(), P0)
        assert kernel.prepare(None, None, 0.0, y, R_y, 0, 0) == "solved"
        assert kernel.prepare(a, w, 5e-3, y, R_y, 0, 0) == "undetermined"


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
@pytest.mark.parametrize("policy", [P3(0.03, 2, 4, 1e-6, 1e-3), HARTLEY, Fixed(1)], ids=["p3", "converged", "one_step"])
def test_a_reading_too_large_to_square_follows_the_policy_as_in_the_python(family, policy):
    """
    A step whose entries are finite and whose square is not: not a failure of the sweep, which holds every entry, but of
    the retraction, where each policy has its path. Converged's retry and Fixed raise here and raise in the Python.
    """
    kept = policy if family == "hartley" or not isinstance(policy, Converged) else None
    log, ours, theirs = _estimators(family, kept, log_name="four")
    for k in range(20):
        step = log.inputs.step(k, 0)
        ours.step(step)
        theirs.step(step)
    step = log.inputs.step(20, 0)
    huge = replace(step, sample=replace(step.sample, y=np.full_like(step.sample.y, 1e160)))
    try:
        expected = theirs.step(huge).status
    except ValueError:
        expected = None
    if expected is None:
        with pytest.raises(ValueError):
            ours.step(huge)
    else:
        assert ours.step(huge).status == expected
