r"""
The estimators online (online.py), on every robot (the 23-DoF G1 reading a 29-DoF take's joints by name): fed a stored
log's readings one at a time from its still window's start, each step reads the inputs a run on the stored grid steps
through (data/preprocessing.py prepare_inputs, models/sensors.py Inputs.step), field for field, and gives the run's
estimate, bit for bit, through the contacts' first changes. Cycles dropped from the readings, whose times jitter by up
to a fifth of a cycle, are the log's repeats there, as the adapters fill a dropped cycle; a mocap take's own cycles,
placed by their counter, are its store's grid. Readings that view one refilled buffer give what fresh arrays give. A
start while the IMU moves, or with a contact out of stance at the still window's end, is refused and starts again; a
reading that does not move to a later sample, or comes after too long a gap, is refused.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

from legged_estimation.config import load_yaml
from legged_estimation.data.preprocessing import still_window
from legged_estimation.online import OnlineEstimator, Reading, StartRefused
from legged_estimation.paths import DATASETS
from legged_estimation.pipeline import (build_estimator, build_inputs, initial_estimate, load_recording, make_run,
                                        run_values)

JITTER = 0.2  # of a cycle: a reading's time is the grid's to within it


def _readings(log, start: int, stop: int, drop: frozenset = frozenset(), jitter: float = JITTER, seed: int = 0):
    rng = np.random.default_rng(seed)
    for k in range(start, stop):
        if k not in drop:
            yield Reading(t=(k + jitter * rng.uniform(-1.0, 1.0)) * log.dt, q=log.q_joint[k], qd=log.qd_joint[k],
                          tau=log.tau_joint[k], acc=log.acc[k], gyro=log.gyro[k])


def _check_against(online: OnlineEstimator, readings, inputs, reference, start: int, k0: int, steps: int) -> int:
    """
    Feeds the readings and checks every estimate's inputs and state against the batch's from k0 on; returns how many.
    """
    out = [e for r in readings for e in online.steps(r)]
    assert [e.k + start for e in out] == list(range(k0, k0 + steps))
    for e in out:
        k = e.k + start
        expected = inputs.step(k, k0)
        _same_inputs(e.inputs, expected)
        reference.step(expected)
        x, P = reference.newest()
        assert np.array_equal(e.x.pack(), x.pack()) and np.array_equal(e.P, P), k
        assert e.t == online.t0 + e.k * online.dt
    return len(out)


def _repeated(log, drop: frozenset):
    """
    The log with each dropped sample the one before it again, every field, as the adapters fill a dropped cycle.
    """
    fields = {}
    for name in ("acc", "gyro", "q_joint", "qd_joint", "tau_joint"):
        x = getattr(log, name).copy()
        for k in sorted(drop):
            x[k] = x[k - 1]
        fields[name] = x
    return replace(log, **fields)


@lru_cache(maxsize=None)
def _recording(dataset: str, robot: str | None = None):
    return load_recording(dataset, robot)


def _same_inputs(online, batch) -> None:
    for name in ("y", "J", "contact", "fresh", "kin_use"):
        assert np.array_equal(getattr(online.sample, name), getattr(batch.sample, name)), name
    assert (online.interval is None) == (batch.interval is None)
    if batch.interval is not None:
        for name in ("a", "w", "dt", "stance", "slip_scale"):
            assert np.array_equal(getattr(online.interval, name), getattr(batch.interval, name)), name


def _compare(dataset: str, robot: str, estimator: str, solver: str, steps: int, drop: tuple[int, ...]) -> None:
    recording = _recording(dataset, robot)
    drop = frozenset(drop)
    batch = replace(recording, sensors=_repeated(recording.sensors, drop), truth=None)
    _, inputs = build_inputs(batch)
    config = make_run("online", f"{dataset}_{estimator}", dataset, estimator, solver, "origin", robot=robot)
    values = run_values(config)
    k0, x0, P0 = initial_estimate(config, batch, inputs, values)
    reference = build_estimator(config, values)
    reference.start(x0, P0)
    start = still_window(batch.sensors, batch.spec).start
    window = slice(k0, k0 + steps)
    assert (inputs.contact[window] != inputs.contact[k0]).any(), "the window holds no contact change"
    if drop:
        assert (inputs.kin_use[window] != ~inputs.joint_stale[window, None]).any(), "no repeat with a leg in swing"
    overrides = load_yaml(DATASETS / dataset / "dataset.yaml").get("overrides")
    online = OnlineEstimator(robot, estimator, solver, overrides=overrides)
    _check_against(online, _readings(recording.sensors, start, k0 + steps, drop), inputs, reference, start, k0, steps)


# B1 starts at 3 s and trots from 17.4 s (sample 3481), its first lift-offs and touchdowns about 3489 to 3557; the take
# starts at 2.5 s and its skill from 19.3 s, its feet's first changes about 9937 to 10153
B1_DROPS = (300, 301, 1000, 3489, 3490, 3551, 3552, 3557)
TAKE_DROPS = (300, 301, 1300, 9937, 9938, 10150, 10153)


@pytest.mark.parametrize("dataset, robot, estimator, steps, drop", [
    pytest.param("b1", "b1", "hartley_inekf", 3600, B1_DROPS, marks=pytest.mark.b1),
    pytest.param("b1", "b1", "bloesch_ekf", 3600, B1_DROPS, marks=pytest.mark.b1),
    pytest.param("g1_arma0_take1", "g1_29dof", "hartley_inekf", 9100, TAKE_DROPS, marks=pytest.mark.g1),
    pytest.param("g1_arma0_take1", "g1_29dof", "bloesch_ekf", 9100, TAKE_DROPS, marks=pytest.mark.g1),
    pytest.param("g1_arma0_take1", "g1_23dof", "hartley_inekf", 9100, TAKE_DROPS, marks=pytest.mark.g1)])
def test_online_is_the_run_on_the_stored_log(dataset, robot, estimator, steps, drop):
    from legged_estimation.paths import ROBOTS

    if not (ROBOTS / robot / "robot.yaml").is_file():
        pytest.skip(f"robots/{robot} is not present")
    _compare(dataset, robot, estimator, "none", steps, drop)


@pytest.mark.gn
@pytest.mark.b1
@pytest.mark.parametrize("estimator", ["hartley_inmhe", "bloesch_mhe"])
def test_online_on_the_kernel_is_the_run_on_the_stored_log(estimator):
    _compare("b1", "b1", estimator, "gn", 3600, B1_DROPS)


@pytest.mark.g1
def test_a_takes_own_cycles_placed_by_their_counter_are_its_stores_grid():
    """
    The take's cycles as recorded, each with its publication stamp, which lags its cycle by up to one, and its counter:
    the cycle's slot on the store's grid (data/rosbag.py grid_indices). Where the store fills a dropped cycle, the
    online estimator repeats the last reading, and the run is the batch's on the store.
    """
    import zarr

    from legged_estimation.data import rosbag

    recording = _recording("g1_arma0_take1")
    log, spec = recording.sensors, recording.spec
    stamps = np.asarray(zarr.open_group(str(spec.directory / spec.store), mode="r")["data/sensor/stamp_ns"][:])
    slots, _ = rosbag.grid_indices(stamps, log.dt)
    assert len(slots) < log.steps  # the store has dropped cycles
    _, inputs = build_inputs(replace(recording, truth=None))
    config = make_run("online", "take", "g1_arma0_take1", "hartley_inekf", "none", "origin")
    values = run_values(config)
    k0, x0, P0 = initial_estimate(config, replace(recording, truth=None), inputs, values)
    reference = build_estimator(config, values)
    reference.start(x0, P0)
    start, steps = still_window(log, spec).start, 9100
    online = OnlineEstimator("g1_29dof", "hartley_inekf",
                             overrides=load_yaml(DATASETS / "g1_arma0_take1" / "dataset.yaml")["overrides"])
    readings = (Reading(t=s * 1e-9, q=log.q_joint[k], qd=log.qd_joint[k], tau=log.tau_joint[k], acc=log.acc[k],
                        gyro=log.gyro[k], cycle=int(k)) for s, k in zip(stamps, slots, strict=True)
                if start <= k < k0 + steps)
    first = int(np.flatnonzero(slots >= start)[0])
    assert slots[first] == start  # the still window starts on a cycle of its own
    assert _check_against(online, readings, inputs, reference, start, k0, steps) == steps


@pytest.mark.b1
def test_a_start_that_would_be_wrong_is_refused_and_starts_again():
    """
    The IMU turning over the still window, or no contact in stance at its end (no foot's force reaches an entry force
    of 1e6 N), refuses the start; the readings before it give no estimate, and the next still window starts.
    """
    log = _recording("b1").sensors
    start = still_window(log, _recording("b1").spec).start
    assert OnlineEstimator("b1", "hartley_inekf").step(next(_readings(log, start, start + 1))) is None
    moving = replace(log, gyro=log.gyro + 0.3 * np.sin(np.arange(log.steps) * log.dt * 2 * np.pi)[:, None] *
                     (np.arange(log.steps) < start + 400)[:, None])
    turning = OnlineEstimator("b1", "hartley_inekf")
    readings = _readings(moving, start, start + 801)
    with pytest.raises(ValueError, match="the IMU moves"):
        for r in readings:
            turning.step(r)
    estimates = [turning.step(r) for r in readings]  # still again: a new window, then the start
    assert estimates[:-1] == [None] * 400 and estimates[-1] is not None and estimates[-1].k == 800
    never = {"enter": 1.0e4, "leave": 1.0e3, "probability_center": 0.9, "probability_scale": 0.09}  # times the load
    lifted = OnlineEstimator("b1", "hartley_inekf", overrides={"frontend": {"load_shares": never}})
    with pytest.raises(StartRefused, match=r"contacts \['FR', 'FL', 'RR', 'RL'\] are not in stance"):
        for r in _readings(log, start, start + 400):
            lifted.step(r)
    silent = OnlineEstimator("b1", "hartley_inekf")
    with pytest.raises(StartRefused, match="not gravity's"):
        for r in _readings(replace(log, acc=0.0 * log.acc), start, start + 400):
            silent.step(r)
    assert silent.k == 399 and silent.buffer == []
    with pytest.raises(ValueError, match="not a whole number of 0.005 s samples"):
        OnlineEstimator("b1", "hartley_inekf", overrides={"frontend": {"enter_after_s": 0.003}})


@pytest.mark.b1
@pytest.mark.parametrize("refused_on", ["a repeat", "the reading"])
def test_a_refusal_in_a_gap_keeps_the_calls_later_samples_for_the_next_window(refused_on):
    """
    The still window's last sample dropped (refused on a repeat in the gap: the reading passed in opens the next
    window), or the window refused on its last reading and the next one dropped (the gap repeats the refused window's
    last reading): either way the next window holds the samples a log would, and its start is a fresh estimator's on
    them.
    """
    log = _recording("b1").sensors
    start = still_window(log, _recording("b1").spec).start
    moving = replace(log, gyro=log.gyro + 0.3 * np.sin(np.arange(log.steps) * log.dt * 2 * np.pi)[:, None] *
                     (np.arange(log.steps) < start + 400)[:, None])
    drop = frozenset({start + 398, start + 399}) if refused_on == "a repeat" else frozenset({start + 400})
    online = OnlineEstimator("b1", "hartley_inekf")
    readings = list(_readings(moving, start, start + 1200, drop, jitter=0.0))
    estimates, refusals = [], 0
    for r in readings:
        try:
            estimates += online.steps(r)
        except StartRefused:
            refusals += 1
    assert refusals == 1 and len(estimates) == 400 and estimates[0].k == 800
    # the next window as the log holds it: samples 400 to 799, the dropped ones the last reading before them again
    repeated = _repeated(moving, drop)
    fresh = OnlineEstimator("b1", "hartley_inekf")
    again = [e for r in _readings(repeated, start + 400, start + 1200, jitter=0.0) for e in fresh.steps(r)]
    assert len(again) == 400
    for a, b in zip(estimates, again, strict=True):
        assert a.k == b.k + 400 and np.array_equal(a.x.pack(), b.x.pack()) and np.array_equal(a.P, b.P)


@pytest.mark.b1
def test_readings_that_view_one_refilled_buffer_give_what_fresh_arrays_give():
    """
    A loop that refills one buffer in place and passes views of it: each reading keeps its own copy.
    """
    log = _recording("b1").sensors
    start = still_window(log, _recording("b1").spec).start
    fresh, viewed = OnlineEstimator("b1", "bloesch_ekf"), OnlineEstimator("b1", "bloesch_ekf")
    buffer = np.empty(3 * 12 + 6)
    a = [e for r in _readings(log, start, start + 1000) for e in fresh.steps(r)]
    b = []
    for r in _readings(log, start, start + 1000):
        buffer[:] = np.concatenate([r.q, r.qd, r.tau, r.acc, r.gyro])
        b += viewed.steps(Reading(t=r.t, q=buffer[:12], qd=buffer[12:24], tau=buffer[24:36], acc=buffer[36:39],
                                  gyro=buffer[39:42]))
    assert len(a) == len(b) == 600
    assert all(np.array_equal(x.x.pack(), y.x.pack()) and np.array_equal(x.P, y.P) for x, y in zip(a, b))


def test_a_reading_that_does_not_move_on_is_refused():
    log = type("Log", (), {"dt": 0.005, "q_joint": np.zeros((3, 12)), "qd_joint": np.zeros((3, 12)),
                           "tau_joint": np.zeros((3, 12)), "acc": np.tile([0.0, 0.0, 9.81], (3, 1)),
                           "gyro": np.zeros((3, 3))})()
    online = OnlineEstimator("b1", "bloesch_ekf")
    first, second, third = _readings(log, 0, 3, jitter=0.0)
    online.step(first)
    online.step(second)
    with pytest.raises(ValueError, match="falls on sample 1, not after the last one, 1"):
        online.step(replace(second, t=second.t + 0.4 * log.dt))
    with pytest.raises(ValueError, match="falls on sample 0"):
        online.step(first)
    with pytest.raises(ValueError, match="21 cycles after the last one, more than 0.1 s"):
        online.step(replace(third, t=second.t + 21 * log.dt))
    with pytest.raises(ValueError, match="cycle counter, or none"):
        online.step(replace(third, cycle=2))
    with pytest.raises(ValueError, match="12 joints"):
        online.step(replace(third, q=third.q[:11]))
    assert len(online.steps(replace(third, t=second.t + 20 * log.dt))) == 0  # 19 repeats bridge 0.1 s
    assert online.k == 21


def test_each_robot_runs_its_own_estimator_by_default():
    """
    With no estimator named, a robot runs its own (robot.yaml online): Hartley's invariant EKF on every robot here; a
    solver given without an estimator is refused.
    """
    from legged_estimation.paths import ROBOTS

    robots = [n for n in ("b1", "g1_29dof", "g1_23dof") if (ROBOTS / n / "robot.yaml").is_file()]
    assert {"b1", "g1_29dof"} <= set(robots)
    for robot in robots:
        online = OnlineEstimator(robot)
        assert online.name == "hartley_inekf" and online.family == "hartley"
        assert type(online.estimator).__name__ == "HartleyInEKF"
    with pytest.raises(ValueError, match="solver is given"):
        OnlineEstimator("b1", solver="gn")


def test_non_finite_reading_and_still_window_nan_are_refused():
    """
    A reading with non-finite timestamp, joint or IMU values is refused before any state changes, and still_refusal
    rejects NaN gyro/accel arrays.
    """
    import math

    from legged_estimation.data.preprocessing import still_refusal
    from legged_estimation.lie import so3

    online = OnlineEstimator("b1", "hartley_inekf")
    zeros_j, zeros_3 = np.zeros(12), np.zeros(3)
    good = Reading(0.0, zeros_j, zeros_j, zeros_j, np.array([0.0, 0.0, 9.81]), zeros_3)
    for bad in (replace(good, t=float("nan")), replace(good, q=np.full(12, np.nan)),
                replace(good, acc=np.array([0.0, np.inf, 9.81])), replace(good, gyro=np.array([np.nan, 0.0, 0.0]))):
        with pytest.raises(ValueError, match="finite"):
            online.step(bad)
        assert online.t0 is None and online.k == -1
    assert still_refusal(np.tile([0.0, 0.0, 9.81], (10, 1)), np.full((10, 3), np.nan)) is not None
    with pytest.raises(ValueError, match="pi"):
        so3.jr_inv(np.array([math.pi, 0.0, 0.0]))
