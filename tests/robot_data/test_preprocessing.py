"""
Preprocessing: repeated samples, the accelerometer scale, which IMU sample an interval holds, the run's still window,
the contact front end's flags and density as the inputs' own, and times in seconds.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from legged_estimation.data.dataset import load_dataset_spec, steps
from legged_estimation.data.frontend import run_frontend
from legged_estimation.data.log import stale_mask
from legged_estimation.data.preprocessing import check_times, hold_offset, prepare_inputs, still_slice, still_window
from legged_estimation.models.sensors import kinematic_use, stance_on_intervals
from legged_estimation.robot.description import load_robot
from legged_estimation.robot.dynamics import Dynamics
from legged_estimation.robot.kinematics import Kinematics
from bounds import assert_cmp


def test_stale_samples_are_flagged_only_when_every_column_repeats():
    x = np.array([[0.0, 5.0], [1.0, 5.0], [1.0, 5.0], [3.0, 6.0], [4.0, 6.0]])  # column 1 alone repeats at 1 and 4
    assert stale_mask(x).tolist() == [False, False, True, False, False]


@pytest.mark.parametrize("lag,dt,offset", [(2.35e-3, 5e-3, 1), (1e-3, 5e-3, 1), (-1e-3, 5e-3, 0), (0.9e-3, 2e-3, 1)])
def test_an_interval_holds_the_sample_nearest_its_middle(lag, dt, offset):
    assert hold_offset(lag, dt) == offset


@pytest.mark.parametrize("lag,dt,message", [(0.0, 5e-3, "synchronized"), (2e-4, 5e-3, "synchronized"),
                                             (5e-3, 5e-3, "synchronized"), (7e-3, 5e-3, "only 0 or 1")])
def test_ambiguous_or_uncovered_holds_are_refused(lag, dt, message):
    with pytest.raises(ValueError, match=message):
        hold_offset(lag, dt)


def _short(rng: np.random.Generator, repeats: tuple[int, ...] = (7,)):
    """
    A short log of the B1 model held by known forces (tests/frontend_logs.py), its IMU noisy, and the B1 dataset with no
    accelerometer scale and a still window of the log's first 0.1 s.
    """
    from frontend_logs import armature_of, consistent_log

    robot = load_robot("b1")
    forces = np.broadcast_to([[3.0, -2.0, 160.0], [-4.0, 1.0, 170.0], [2.0, 2.0, 150.0], [0.0, -3.0, 180.0]],
                             (60, 4, 3)).copy()
    forces[30:45, 2] *= 0.1
    log = consistent_log(Dynamics(robot, armature_kgm2=armature_of(robot)), Kinematics(robot), forces, repeats=repeats)
    log = replace(log, acc=log.acc + rng.normal(0.0, 0.1, log.acc.shape), gyro=log.gyro + rng.normal(0.0, 0.1, (60, 3)))
    spec = load_dataset_spec("b1")
    spec = replace(spec, imu=replace(spec.imu, accel_scale="none"), still_window_s=(0.0, 0.1), startup_still_s=0.1,
                   frontend=replace(spec.frontend, armature_kgm2=armature_of(robot)))
    return log, spec


def test_a_synchronized_imu_holds_the_reading_of_the_intervals_start(rng):
    """
    The rule for an IMU read with the joints: interval k holds raw reading k, where B1's rule holds raw k + 1; it takes
    a lag of 0 only, and an unknown rule is refused.
    """
    assert hold_offset(0.0, 2e-3, "interval_start") == 0
    with pytest.raises(ValueError, match="nearest_to_midpoint"):
        hold_offset(1e-3, 2e-3, "interval_start")
    with pytest.raises(ValueError, match="unknown"):
        hold_offset(0.0, 2e-3, "first")
    log, nearest = _short(rng)
    start = replace(nearest, imu=replace(nearest.imu, lag_s=0.0, hold="interval_start"))
    held, ahead = prepare_inputs(log, start), prepare_inputs(log, nearest)
    assert np.array_equal(held.a, log.acc[:-1]) and np.array_equal(held.w, log.gyro[:-1])
    assert np.array_equal(ahead.a, log.acc[1:]) and np.array_equal(ahead.w, log.gyro[1:])


def test_the_inputs_flags_and_density_are_the_front_ends_from_the_still_windows_start(rng):
    """
    The front end starts at the still window's start in swing: before it no contact, no repeat and the dataset's
    density; from it the front end's flags, the AND rule's stance and the causal use rule. A repeat of the run's first
    sample is not one, and an IMU repeat is held as read.
    """
    log, spec = _short(rng, repeats=(7, 30))
    later = replace(spec, still_window_s=(0.035, 0.135))  # from sample 7, a repeat in the log
    repeat = (np.arange(60) == 20)[:, None]
    log = replace(log, acc=np.where(repeat, log.acc[19], log.acc), gyro=np.where(repeat, log.gyro[19], log.gyro))
    for s in (spec, later):
        inputs = prepare_inputs(log, s)
        sw = still_window(log, s)
        trace = run_frontend(log, s.frontend, 1.0, start=sw.start, still=still_slice(log, s))
        assert np.array_equal(inputs.contact, trace.contact) and np.array_equal(inputs.slip_scale, trace.slip_scale)
        assert not inputs.contact[: sw.start + 1].any() and inputs.contact[sw.start + 1].all()
        assert np.all(inputs.slip_scale[: sw.start] == 1.0)
        assert np.array_equal(inputs.stance, stance_on_intervals(inputs.contact))
        assert np.array_equal(inputs.kin_use, kinematic_use(inputs.contact, inputs.joint_stale))
        assert not inputs.joint_stale[: sw.start + 1].any() and inputs.joint_stale[30]
        assert inputs.imu_stale[20] and np.array_equal(inputs.a[19], log.acc[20])  # held, as read
    assert stale_mask(log.q_joint)[7] and not prepare_inputs(log, later).joint_stale[7]
    assert not prepare_inputs(log, later).kin_use[30].any()  # every leg in contact at a repeat drops it


def test_the_still_window_is_the_robots_start_up_of_the_logs():
    spec = load_dataset_spec("b1")
    log = type("Log", (), {"dt": 5e-3, "steps": 43200})()
    assert still_slice(log, spec) == slice(200, 600)  # [1, 3) s of [1, 16) s
    assert still_slice(log, replace(spec, startup_still_s=15.0)) == slice(200, 3200)
    assert still_slice(log, replace(spec, startup_still_s=100.0)) == slice(200, 3200)
    with pytest.raises(ValueError, match="whole number"):
        still_slice(log, replace(spec, startup_still_s=2.0001))


def test_times_convert_to_whole_samples_only():
    assert steps(17.405, 0.005, "t") == 3481 and steps(16.0, 0.005, "t") == 3200 and steps(0.0, 0.005, "t") == 0
    with pytest.raises(ValueError, match="whole number"):
        steps(0.0123, 0.005, "t")
    with pytest.raises(ValueError, match="whole number"):
        steps(3481.000002 * 0.005, 0.005, "t")  # 2e-6 samples off: a relative bound would accept it


@pytest.mark.b1
def test_b1_counts_and_the_held_sample(b1_recording, b1_inputs):
    log = b1_recording.sensors
    assert_cmp("preprocessing.joint_stale", int(b1_inputs.joint_stale.sum()), 425, "==")
    assert_cmp("preprocessing.imu_stale", int(b1_inputs.imu_stale.sum()), 422, "==")
    only = np.flatnonzero(b1_inputs.joint_stale & ~b1_inputs.imu_stale).tolist()
    assert only == [1334, 3088, 41771]
    sw = still_window(log, b1_recording.spec)
    assert (sw.start, sw.end) == (200, 600)
    assert abs(sw.accel_scale - 1.01519318113593) <= 1e-15
    assert np.array_equal(b1_inputs.a, log.acc[1:] * sw.accel_scale) and np.array_equal(b1_inputs.w, log.gyro[1:])
    assert_cmp("preprocessing.kin_use.dropped", int((~b1_inputs.kin_use).sum()), 901, "==")


@pytest.mark.b1
def test_timestamps_off_the_grid_and_another_mounting_are_refused(b1_recording):
    log = b1_recording.sensors
    bad = replace(log, t=log.t + np.where(np.arange(log.steps) == 7, 1e-6, 0.0))
    with pytest.raises(ValueError, match="nominal dt"):
        check_times(bad)
    spec = replace(b1_recording.spec, imu=replace(b1_recording.spec.imu, mounting_rpy_rad=(0.0, 0.0, 0.01)))
    with pytest.raises(ValueError, match="mounted at"):
        prepare_inputs(log, spec)


@pytest.mark.b1
def test_kinematics_and_log_must_pair(b1_recording):
    """
    A kinematics built from a description with another contact order would put one contact's points next to another's
    force flags: refused.
    """
    log = b1_recording.sensors
    with pytest.raises(ValueError, match="pair"):
        prepare_inputs(log, b1_recording.spec, Kinematics(log.robot.with_contacts(("RL", "RR", "FL", "FR"))))
    moved = replace(log.robot.contacts[1], offset_m=log.robot.contacts[1].offset_m + 1e-3)
    other = replace(log.robot, contacts=(log.robot.contacts[0], moved, *log.robot.contacts[2:]))
    with pytest.raises(ValueError, match="FL offset_m"):
        prepare_inputs(log, b1_recording.spec, Kinematics(other))
    with pytest.raises(ValueError, match="contact_signal"):
        replace(log, contact_signal=log.contact_signal[:, :3])
    with pytest.raises(ValueError, match="q_joint"):
        replace(log, q_joint=np.hstack([log.q_joint, log.q_joint[:, :1]]))
