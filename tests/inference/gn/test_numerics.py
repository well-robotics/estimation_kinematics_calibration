r"""
The kernel's numerics: a straight trot at 500 Hz for 5 km, epsilon on every window in C++, on a copy, with exports the
Python checks to rounding; a sweep of weak priors; intervals that jitter, samples dropped, intervals of 1e-5, 1e-7 and
0 s.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from comparisons import larger
from legged_estimation.data.dataset import load_estimation
from legged_estimation.estimators.gn_session import HartleySession
from legged_estimation.estimators.moving_horizon import WindowSettings
from legged_estimation.inference.gn import GnOptions, GnWindowSolver, hartley_arrays, kernel_module, policy_fields
from legged_estimation.inference.policies import Fixed
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions, factorize
from legged_estimation.inference.window_metric import distance, reference_metric
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.sensors import kinematic_covariance
from legged_estimation.pipeline import load_policy
from legged_estimation.problems.hartley.window import window_from_arrays
from legged_estimation.simulation.hartley import make_hartley
from legged_estimation.simulation.straight_walk import StraightWalk, contact_events
from settings import RECENTRE_RADIUS_M
from window_logs import with_outliers
from bounds import assert_cmp

pytestmark = pytest.mark.gn
HZ = 500.0
SPEED = 2.0
CHUNK = 10000
FLOOR_OF_THE_WALK = 1e-6  # the policy's floor on a long walk (CAEKF be8a0db), below which epsilon does not resolve


class _Setup:
    """
    B1's hand-tuned noise values, which the bounds below were measured with, a four-contact layout's kinematic
    covariance and the prior of B1's configuration.
    """

    def __init__(self) -> None:
        values = load_estimation("b1", "hartley", "hand_tuned")
        log = make_hartley(steps=2, imu=values.imu, slip=values.slip, sigma2_kin=values.kinematics.sigma2_kin)
        self.imu, self.slip, self.prior = values.imu, values.slip, values.prior
        self.R_contact = log.R_contacts
        self.R_y = kinematic_covariance(log.inputs.J[0], log.kinematics)


@pytest.fixture(scope="module")
def setup():
    return _Setup()


def _kernel(setup, horizon: int, policy):
    imu = setup.imu
    return kernel_module().HartleyKernel(horizon=horizon, contacts=4, recentre_radius_m=RECENTRE_RADIUS_M,
                                         sigma2_a=tuple(imu.sigma2_a.tolist()), sigma2_w=imu.sigma2_w,
                                         sigma2_bw=imu.sigma2_bw, sigma2_ba=imu.sigma2_ba,
                                         sigma2_c=setup.slip.isotropic_stance(), policy=policy_fields(policy))


def _prior(setup, start: np.ndarray, v: np.ndarray, wide_yaw: float,
           wide_translation: float) -> tuple[hs.State, np.ndarray]:
    s = setup.prior
    std = np.concatenate([np.full(3, s.std_position_m), np.full(3, s.std_velocity_mps), np.full(3, s.std_attitude_rad),
                          np.full(3, s.std_bias_acc_mps2), np.full(3, s.std_bias_gyro_radps)])
    x = hs.State(R_WB=np.eye(3), v=v, p=start, feet=np.zeros((0, 3)), legs=(), b_w=np.zeros(3), b_a=np.zeros(3))
    near = hs.State(R_WB=np.eye(3), v=v, p=np.array([0.0, 0.0, start[2]]), feet=np.zeros((0, 3)), legs=(),
                    b_w=np.zeros(3), b_a=np.zeros(3))
    # in left increments, kept at a far start: the yaw's uncertainty turns about the origin there; widened along U
    U = hs.U_matrix(0)
    return x, hs.prior_covariance(near, np.diag(std**2)) + U @ np.diag([wide_yaw**2, *[wide_translation**2] * 3]) @ U.T


def _started(setup, horizon: int, policy, start=None, wide_yaw: float = 0.0, wide_translation: float = 0.0,
             seed: int = 0, hz: float = HZ):
    walk = StraightWalk(hz, SPEED, setup.imu, setup.R_contact, seed, start)
    x0, P0 = _prior(setup, walk.p.copy(), walk.v.copy(), wide_yaw, wide_translation)
    kernel = _kernel(setup, horizon, policy)
    assert kernel.start(x0.pack(), P0)
    y, contact = walk.first()
    first = kernel.step(None, None, 0.0, y, setup.R_y, 0, 0, int(contact @ (1 << np.arange(4))))
    assert first[0] == "solved"
    return walk, kernel, contact


def _run_chunk(setup, walk, kernel, last, target, dt=None, n: int = CHUNK):
    chunk = walk.chunk(n, dt)
    flags = contact_events(last, chunk)
    epsilons, norms, steps, failures, ratios = kernel.run(chunk.a, chunk.w, chunk.dt, chunk.y, setup.R_y, flags, 1,
                                                          target)
    assert np.all(np.isfinite(norms))
    return chunk, np.array(epsilons), np.array(steps), np.array(failures), np.array(ratios)


def _left_pivot_ratio(window) -> float:
    """
    Returns the smallest pivot over the largest, per node, of the Python's chain in left increments.
    """
    factors = factorize(window)
    smallest = 1.0
    for R in factors.R_diag:
        pivots = np.abs(np.diag(R))
        smallest = min(smallest, float(np.min(pivots) / np.max(pivots)))
    return smallest


@pytest.mark.slow
@pytest.mark.parametrize("horizon", [10, 25])
def test_a_straight_walk_of_five_kilometres(setup, horizon):
    p3, target = load_policy("p3"), policy_fields(load_policy("converged"))
    walk, kernel, last = _started(setup, horizon, p3)
    total = int(round(5000.0 / SPEED * HZ))
    worst, failures, exports, disagree, apart, walked, pivot, pivot_left = 0.0, 0, 0, 0.0, 0.0, 0, 1.0, 1.0
    reference = ReferenceOptions(load_policy("converged"))
    while walked < total:
        chunk, epsilons, _, failed, ratios = _run_chunk(setup, walk, kernel, last, target)
        last = chunk.contact[-1]
        walked += CHUNK
        assert np.all(np.isfinite(epsilons)), f"a window with no fixed point near {walked / HZ * SPEED} m"
        worst = larger(worst, float(np.max(epsilons)))
        failures += int(np.sum(failed != 0))
        pivot = min(pivot, float(np.min(ratios)))
        x, _, _, _ = kernel.working()
        assert np.all(np.isfinite(x))
        if walked % (10 * CHUNK) == 0:
            # the Python on the window as it stands, its own distance from its own fixed point, and the two fixed points
            window = window_from_arrays(hartley_arrays(kernel))
            theirs = ReferenceGN().solve(window, reference).problem
            metric = reference_metric(theirs.normalized())
            python = distance(window, theirs, metric)
            disagree = larger(disagree, abs(python - float(epsilons[-1])))
            ours = GnWindowSolver().solve(window, GnOptions(load_policy("converged"))).problem
            apart = larger(apart, distance(ours, theirs, metric))
            pivot_left = min(pivot_left, _left_pivot_ratio(window))
            exports += 1
    assert exports >= 10
    assert_cmp(f"gn.walk.n{horizon}.epsilon", worst, 1e-3,
               note=f"sigma, every window of {walked} over {walked / HZ * SPEED:.0f} m, by C++ on a copy to its floor "
                    f"of {FLOOR_OF_THE_WALK:g}")
    assert_cmp(f"gn.walk.n{horizon}.failures", failures, 0, "==", note="windows p3 marked")
    assert_cmp(f"gn.walk.n{horizon}.python_at_the_exports", disagree, 2.0 * FLOOR_OF_THE_WALK,
               note=f"|epsilon, C++ - epsilon, Python| at {exports} windows exported from the walk")
    assert_cmp(f"gn.walk.n{horizon}.fixed_points_at_the_exports", apart, 2.0 * FLOOR_OF_THE_WALK,
               note="the kernel's fixed point from the Python's, in the Python's metric, sigma")


@pytest.mark.parametrize("yaw,translation,far", [(0.5, 0.0, 0.0), (3.0, 0.0, 0.0), (0.0, 30.0, 0.0), (0.0, 100.0, 0.0),
                                                 (3.0, 100.0, 0.0), (0.0, 0.0, 200.0), (0.0, 0.0, 2000.0),
                                                 (0.0, 0.0, 20000.0)])
def test_a_weak_prior(setup, yaw, translation, far):
    """
    A sweep of weak priors at N = 25: the prior widened along U, and the start far from the origin with the left
    increment's covariance kept, so that the yaw's uncertainty turns about the distant origin. At 20 km the first step
    turns the attitude by 1.4e-4 to 4.3e-4 rad, mostly in pitch, moving the position metres along the lever arm; the
    second turns it by at most 2e-7 rad and its size lies in the transition rows, up to 10 sigma, which can exceed the
    first; and the third is at rounding. That is why p3 judges a second step that grew by the third
    (inference/policies.py): every window is measured, and none is marked.
    """
    p3, target = load_policy("p3"), policy_fields(load_policy("converged"))
    walk, kernel, last = _started(setup, 25, p3, start=np.array([far, 0.0, 0.45]), wide_yaw=yaw,
                                  wide_translation=translation)
    first = kernel.pivot_ratio()
    assert kernel.factorize()
    first_left = _left_pivot_ratio(window_from_arrays(hartley_arrays(kernel)))
    chunk, epsilons, steps, failed, ratios = _run_chunk(setup, walk, kernel, last, target, n=2000)
    assert np.all(np.isfinite(epsilons))
    x, _, P, _ = kernel.working()
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(P))
    tag = f"{yaw:g}.{translation:g}.{far:g}"
    assert_cmp(f"gn.weak_prior.{tag}.epsilon", float(np.max(epsilons)), 1e-3, note="sigma, all 2000 windows at 500 Hz")
    assert_cmp(f"gn.weak_prior.{tag}.failures", int(np.sum(failed != 0)), 0, "==",
               note=f"windows p3 marked; {int(np.sum(steps > 2))} took a third step")
    assert 1e-10 < min(first, float(np.min(ratios))) <= 1.0 and 1e-10 < first_left <= 1.0


@pytest.mark.slow
def test_a_weak_prior_far_away_over_seeds(setup):
    """
    Both of the sweep's far ends at once: 3 rad and 100 m wider, 20 km out. No reading is thrown, yet settled is a line:
    on one window of seed 58 the steps read 3.89, 6.62, 1.03e-3, the fourth 1.5e-5, and the third lands just above it,
    so the window holds its warm start, 7.5 sigma from the fixed point (inference/policies.py, P3). The row holds
    how rare that is here; it does not ask for none. Epsilon is read from six more steps: converged's stop does not
    resolve here, its steps staying around 1e-6 to 6e-5, above its floor, and most windows reach its cap.
    """
    p3, target = load_policy("p3"), policy_fields(Fixed(6))
    marked, worst, thirds = 0, 0.0, 0
    for seed in range(100):
        walk, kernel, last = _started(setup, 25, p3, start=np.array([20000.0, 0.0, 0.45]), wide_yaw=3.0,
                                      wide_translation=100.0, seed=seed)
        _, epsilons, steps, failed, _ = _run_chunk(setup, walk, kernel, last, target, n=2000)
        marked += int(np.sum(failed != 0))
        thirds += int(np.sum(steps > 2))
        worst = max(worst, float(np.max(epsilons[failed == 0])))
    assert_cmp("gn.weak_prior_seeds.marked", marked, 5, "<=",
               note=f"windows p3 marked, of 200000 over seeds 0 to 99; {thirds} took a third step; the bound is the "
                    "measured 1 and some room, not the plan's")
    assert_cmp("gn.weak_prior_seeds.epsilon", worst, 1e-3,
               note="sigma, from six more steps, the windows it did not mark")


class _Stepper:
    """
    A session's kernel with its solve taken apart, so that a test reads each window's steps and its warm start.
    """

    def __init__(self, kernel, policy) -> None:
        self.kernel, self.fields = kernel, policy_fields(policy)
        self.windows: list[tuple[str, list[float], bool]] = []

    def step(self, *arguments):
        result = self.kernel.prepare(*arguments)
        if result != "solved":
            return result, "converged", True, 0, 0.0, 0.0
        warm = self.kernel.node(self.kernel.nodes() - 1)[0]
        status, success, steps, norms, seconds = self.kernel.solve(self.fields)
        newest = self.kernel.node(self.kernel.nodes() - 1)[0]
        self.windows.append((status, norms, np.array_equal(newest, warm)))
        return "undetermined" if status == "undetermined" else "solved", status, success, steps, seconds, seconds

    def __getattr__(self, name):
        return getattr(self.kernel, name)


def test_a_window_that_truly_diverges_keeps_its_warm_start():
    """
    30 readings thrown 5 m off on a walk at 500 Hz, B1's hand-tuned noise: steps that grow once, and shrink or not
    without settling (inference/policies.py, P3's second step). Whatever the third step does above settled, the window
    holds its warm start exactly.
    """
    values = load_estimation("b1", "hartley", "hand_tuned")
    log = make_hartley(steps=3000, seed=0, dt=2e-3, pattern="trot", phase=125, imu=values.imu, slip=values.slip,
                       sigma2_kin=values.kinematics.sigma2_kin)
    rng = np.random.default_rng(510)
    y = log.inputs.y.copy()
    for k in rng.choice(np.arange(50, 2900), size=30, replace=False):
        u = rng.normal(size=3)
        y[k, rng.integers(0, y.shape[1])] += 5.0 * u / np.linalg.norm(u)
    inputs = replace(log.inputs, y=y)
    p3 = load_policy("p3")
    session = HartleySession(WindowSettings(10), RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics, p3)
    session.start(log.x0, log.P0)
    session.step(inputs.step(0, 0))
    stepper = _Stepper(session.kernel, p3)
    session.kernel = stepper
    for k in range(1, inputs.steps):
        session.step(inputs.step(k, 0))
    grew = [w for w in stepper.windows if len(w[1]) >= 2 and w[1][1] >= w[1][0] and w[1][1] > p3.tau]
    unmarked = [w for w in grew if w[0] != "invalid" or not w[2] or len(w[1]) != 3]
    assert len(grew) >= 3, "the log did not reach the rule"
    assert_cmp("gn.diverging.unmarked", len(unmarked), 0, "==", note=f"of {len(grew)} second steps that grew above tau")


def test_a_third_step_below_tau_does_not_answer_for_a_second_that_grew(setup):
    """
    A start 2 km from the origin, 40 readings thrown 30 m off: under a third step judged at tau, steps of 106, 554, 0.03
    sigma stood, on a fixed point 207 m and 0.104 rad from the truth from a warm start 1.18 m and 0.0018 rad from it
    (inference/policies.py, P3's second step). Each window of that kind holds its warm start.
    """
    p3 = load_policy("p3")
    fields = policy_fields(p3)
    walk, kernel, last = _started(setup, 25, p3, start=np.array([2000.0, 0.0, 0.45]))
    n = 1000
    chunk = walk.chunk(n)
    flags = contact_events(last, chunk)
    rng = np.random.default_rng(690)
    y = chunk.y.copy()
    for k in rng.choice(np.arange(20, n - 30), size=40, replace=False):
        u = rng.normal(size=3)
        y[k, rng.integers(0, 4)] += 30.0 * u / np.linalg.norm(u)
    judged, stood = 0, 0
    for k in range(n):
        bits = (int(flags[k, 0]), int(flags[k, 1]), int(flags[k, 2]))
        assert kernel.prepare(chunk.a[k], chunk.w[k], float(chunk.dt[k]), y[k], setup.R_y, *bits) == "solved"
        warm = kernel.node(kernel.nodes() - 1)[0]
        status, _, _, norms, _ = kernel.solve(fields)
        if len(norms) >= 3 and norms[1] >= norms[0] and norms[1] > p3.tau and p3.settled < norms[2] <= p3.tau:
            judged += 1
            stood += status != "invalid" or not np.array_equal(kernel.node(kernel.nodes() - 1)[0], warm)
    assert judged >= 3, "the log did not reach the rule"
    assert_cmp("gn.far_thrown.stood", stood, 0, "==",
               note=f"of {judged} windows whose second step grew above tau and whose third lies between settled "
                    "and tau")


def _intervals(kind: str, n: int, rng) -> np.ndarray:
    dt = np.full(n, 1.0 / HZ)
    if kind == "jitter":
        return dt * rng.uniform(0.8, 1.2, size=n)
    where = rng.choice(n - 1, size=40, replace=False)
    dt[where] *= rng.integers(2, 52, size=40)  # 1 to 50 samples lost: one reading held over them
    return dt


@pytest.mark.parametrize("kind", ["jitter", "dropped"])
def test_intervals_that_are_not_the_nominal_one(setup, kind, rng):
    p3, target = load_policy("p3"), policy_fields(load_policy("converged"))
    walk, kernel, last = _started(setup, 25, p3)
    dt = _intervals(kind, 3000, rng)
    chunk, epsilons, steps, failed, ratios = _run_chunk(setup, walk, kernel, last, target, dt=dt, n=3000)
    solved = steps != 0
    assert solved.all()
    assert np.all(np.isfinite(epsilons))
    x, _, P, _ = kernel.working()
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(P))
    assert_cmp(f"gn.intervals.{kind}.epsilon", float(np.max(epsilons[solved])), 1e-3,
               note=f"sigma, {int(solved.sum())} windows")
    assert_cmp(f"gn.intervals.{kind}.failures", int(np.sum(failed != 0)), 0, "==")


def test_a_chunks_contact_events_are_the_rules(setup):
    # the walk's flags are fresh, so the rule of models/sensors.py gives these
    walk = StraightWalk(HZ, SPEED, setup.imu, setup.R_contact, 0)
    _, first = walk.first()
    chunk = walk.chunk(300)
    flags = contact_events(first, chunk)
    assert np.array_equal(first, walk.pairs[0])
    changes = np.flatnonzero(flags[:, 1] != 0)
    assert len(changes) >= 2 and np.all(flags[changes, 2] != 0)
    assert flags[0, 0] == float(first @ (1 << np.arange(4)))


def _main_line(log, horizon: int, outliers: int, tag: str, rng) -> None:
    """
    p3 on a 500 Hz log, each window against its own fixed point; the newest state and the covariance against the same
    kernel to the converged policy. With outliers, that many samples have 5 cm on each contact's kinematics.
    """
    from legged_estimation.estimators.gn_session import HartleySession
    from legged_estimation.estimators.moving_horizon import WindowSettings

    inputs = with_outliers(log.inputs, outliers, rng) if outliers else log.inputs
    settings = WindowSettings(horizon)
    p3 = load_policy("p3")
    main = HartleySession(settings, RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics, p3)
    converged = HartleySession(settings, RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics, load_policy("converged"))
    main.start(log.x0, log.P0)
    converged.start(log.x0, log.P0)
    target = policy_fields(load_policy("converged"))
    epsilon, newest, covariance, marked, longer = 0.0, 0.0, 0.0, 0, 0
    for k in range(inputs.steps):
        step = inputs.step(k, 0)
        report = main.step(step)
        assert converged.step(step).success
        marked += report.status == "invalid"
        longer += report.iterations > 2
        x_m, P_m, o_m = main.working()
        x_c, P_c, o_c = converged.working()
        assert x_m.legs == x_c.legs and np.all(np.isfinite(x_m.pack())) and np.all(np.isfinite(P_m))
        if report.status != "invalid":
            s = np.sqrt(np.diag(P_c))
            d = hs.boxminus(hs.translate(x_m, o_m - o_c), x_c)
            newest = larger(newest, float(d @ np.linalg.solve(P_c, d)))
            T = hs.adjoint_translation(o_m - o_c, x_m.m)
            covariance = larger(covariance, np.max(np.abs(T @ P_m @ T.T - P_c) / np.outer(s, s)))
            epsilon = larger(epsilon, main.kernel.epsilon(target))
    assert_cmp(f"gn.main_line.{tag}.epsilon", epsilon, 1e-3, note=f"sigma, each window of {inputs.steps}, not marked")
    assert_cmp(f"gn.main_line.{tag}.newest", newest, 1e-8, note="d^T P^-1 d against the converged run, whole state")
    assert_cmp(f"gn.main_line.{tag}.covariance", covariance, 1e-5, note="correlation scale, the contacts' blocks in it")
    assert_cmp(f"gn.main_line.{tag}.marked", marked, 0, "==",
               note=f"windows marked invalid; {longer} took a third step")


# The 500 Hz logs: the trot and the four contacts, repeated samples, dropouts, one-frame contacts, 5-20 m from the
# origin; B1's noise values. Each is (horizon, the generator's arguments).
HZ500 = {
    "hz500_trot_n10": (10, {"steps": 30000, "pattern": "trot", "flags": 20}),
    "hz500_trot_n25": (25, {"steps": 30000, "pattern": "trot", "flags": 20}),
    "hz500_four_n10": (10, {"steps": 15000, "pattern": "four", "flags": 0}),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(HZ500))
@pytest.mark.parametrize("outliers", [0, 200])
def test_the_main_line_at_500_hz(name, outliers, rng):
    """
    The main line on the 500 Hz logs (HZ500).
    """
    horizon, recipe = HZ500[name]
    values = load_estimation("b1", "hartley", "hand_tuned")
    log = make_hartley(**recipe, seed=0, layout="quadruped", dt=2.0e-3, phase=125, dropouts=20, stale_rate=1.0e-2,
                       offset=True, imu=values.imu, slip=values.slip, sigma2_kin=values.kinematics.sigma2_kin)
    _main_line(log, horizon, outliers, f"{name}.outliers{outliers}", rng)
