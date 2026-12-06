r"""
From a sensor log to estimator inputs, causally: the inputs of sample k read sample k and those before it, never a later
one, so that a run on a stored log and an online one (online.py) step through the same inputs. Only sensors enter; the
truth is not an argument.

    stale_k = (x_k == x_{k-1}) in every column           a repeat of the previous onboard packet
    s_a = g / |mean of a over the still window|          the accelerometer's scale
    interval k holds raw sample k + j                    the sample nearest its middle once the lag is removed
    j = round(lag/dt + 1/2)                              B1: j = 1; j = 0 for an IMU read with the joints
    C_k, s_{i,k}                                         the contact front end's flags and slip density
    use_k = \neg(stale_k \wedge C_k)                     Bloesch: models/sensors.py kinematic_use

A run starts with the robot standing still: its still window is the first startup_still_s of the log's own, [s_0,
min(s_1, s_0 + startup_still_s)), the accelerometer's scale, the tilt and the gyro's bias come from it, and the first
step is at its end. The front end starts at s_0, in swing, as online at the robot's start; before s_0 a log's samples
are not the run's: no contact, no repeat, and a slip density of the dataset's. A repeated IMU sample is held as read,
the previous one, never interpolated towards the next; a repeated joint sample is flagged, never filled: what a repeat
means for an update is each model's rule (models/sensors.py). dt is the dataset's nominal interval; the timestamps are
checked against it and never differenced.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from legged_estimation.data.dataset import DatasetSpec, steps
from legged_estimation.data.frontend import run_frontend
from legged_estimation.data.log import SensorLog, stale_mask
from legged_estimation.models.sensors import GRAVITY_NORM, Inputs, kinematic_use, stance_on_intervals
from legged_estimation.robot.kinematics import Kinematics

HOLD_AMBIGUITY = 0.05  # samples: a lag this close to a whole number of samples leaves no sample nearest the middle
# A start is refused above these (startup_refusal): the rms about its mean over the still window of the rate and of the
# specific force. Standing, every log here reads 0.007 to 0.019 rad/s and 0.07 to 0.14 m/s^2 (the IMU's noise and the
# controller's sway), so the bounds stand 2.6 and 3.7 times above them.
STILL_GYRO_RADPS = 0.05
STILL_ACC_MPS2 = 0.5


def accelerometer_scale(acc: np.ndarray, window: slice) -> float:
    """
    Returns g / |mean specific force| over a still window.
    Args:
        - acc: specific force, m/s^2, shape (T, 3)
        - window: the still samples
    Returns:
        - the scale factor
    """
    return GRAVITY_NORM / float(np.linalg.norm(acc[window].mean(axis=0)))


def hold_offset(lag_s: float, dt: float, hold: str = "nearest_to_midpoint") -> int:
    """
    Returns which raw sample an interval holds: interval k holds raw sample k + offset. Under nearest_to_midpoint it is
    the one whose time minus the lag is nearest the interval's middle (B1's IMU, 2.35 ms behind the joints); under
    interval_start, the papers' rule for an IMU read with the joints (lag 0), it is the reading of t_k.
    Note: when the lag is within HOLD_AMBIGUITY samples of a whole number, two samples are about equally near the
    middle and the choice would rest on timestamp noise, so nearest_to_midpoint refuses it; a synchronized IMU takes
    interval_start, which refuses any lag but 0.
    Args:
        - lag_s: the IMU's lag behind the joint clock, s
        - dt: sample interval, s
        - hold: the dataset's rule, nearest_to_midpoint or interval_start
    Returns:
        - the offset, 0 or 1
    """
    if hold == "interval_start":
        if lag_s != 0.0:
            raise ValueError(f"the hold interval_start takes an IMU read with the joints; an IMU lag of {lag_s} s "
                             f"takes nearest_to_midpoint")
        return 0
    if hold != "nearest_to_midpoint":
        raise ValueError(f"unknown IMU hold rule {hold!r}")
    x = lag_s / dt + 0.5
    if abs((x - np.floor(x)) - 0.5) < HOLD_AMBIGUITY:
        raise ValueError(f"an IMU lag of {lag_s} s is within {HOLD_AMBIGUITY} samples of a whole number of {dt} s "
                         f"samples, so no sample is nearest the middle; a synchronized IMU holds the reading of t_k, "
                         f"the hold interval_start")
    offset = int(round(x))
    if offset not in (0, 1):
        raise ValueError(f"an IMU lag of {lag_s} s holds sample k + {offset}; only 0 or 1 keep every interval covered")
    return offset


@dataclass(frozen=True)
class StillWindow:
    """
    The statistics of the still window that initialization uses; the run starts at its end.
    """

    start: int  # first sample
    end: int  # one past the last sample, = the run's first step k0
    accel_scale: float  # g / |mean specific force|
    up_b: np.ndarray  # mean scaled specific force over the window, B, m/s^2, shape (3,)
    gyro_mean: np.ndarray  # mean angular rate over the window, B, rad/s, shape (3,)


def still_slice(log: SensorLog, spec: DatasetSpec) -> slice:
    """
    Returns a run's still window: the first startup_still_s of the log's, [s_0, min(s_1, s_0 + startup_still_s)).
    Args:
        - log: the sensor log
        - spec: the dataset
    Returns:
        - its samples
    """
    start = steps(spec.still_window_s[0], log.dt, f"{spec.name} still_window_s start")
    end = steps(spec.still_window_s[1], log.dt, f"{spec.name} still_window_s end")
    end = min(end, start + steps(spec.startup_still_s, log.dt, f"{spec.name} startup still_s"))
    if end >= log.steps:
        raise ValueError(f"{spec.name}: the still window ends at sample {end}; the log has {log.steps}")
    return slice(start, end)


def still_window(log: SensorLog, spec: DatasetSpec) -> StillWindow:
    """
    Computes a run's still window's statistics from the IMU's samples as read.
    Args:
        - log: the sensor log
        - spec: the dataset
    Returns:
        - the statistics
    """
    window = still_slice(log, spec)
    scale = accelerometer_scale(log.acc, window) if spec.imu.accel_scale == "still_window" else 1.0
    return StillWindow(start=window.start, end=window.stop, accel_scale=scale,
                       up_b=(log.acc[window] * scale).mean(axis=0), gyro_mean=log.gyro[window].mean(axis=0))


def still_refusal(acc: np.ndarray, gyro: np.ndarray) -> str | None:
    """
    Says why the IMU's readings over a still window would give a wrong start, or None: it moves (the mean gives the
    tilt and the gyro's bias), or its specific force is not gravity's (below half of g, as an accelerometer that reads
    nothing), whose direction is the tilt.
    Args:
        - acc, gyro: the IMU's readings over the still window, as read, shape (n, 3) each
    Returns:
        - the reason, or None
    """
    acc, gyro = np.asarray(acc, dtype=float), np.asarray(gyro, dtype=float)
    spread_w = float(np.sqrt(np.mean(np.sum((gyro - gyro.mean(axis=0)) ** 2, axis=1))))
    spread_a = float(np.sqrt(np.mean(np.sum((acc - acc.mean(axis=0)) ** 2, axis=1))))
    if not (spread_w <= STILL_GYRO_RADPS and spread_a <= STILL_ACC_MPS2):
        return (f"the IMU moves over the still window: rate rms {spread_w:.3f} rad/s (at most {STILL_GYRO_RADPS}), "
                f"specific force rms {spread_a:.3f} m/s^2 (at most {STILL_ACC_MPS2})")
    norm = float(np.linalg.norm(acc.mean(axis=0)))
    if not norm >= 0.5 * GRAVITY_NORM:
        return f"the specific force over the still window is {norm:.3f} m/s^2, not gravity's"
    return None


def stance_refusal(contact_end: np.ndarray, contacts: tuple[str, ...]) -> str | None:
    """
    Says which contacts are out of stance at a still window's end, which the prior would place, or None.
    Args:
        - contact_end: the front end's flags at its last sample, shape (m,)
        - contacts: the contacts' names, in the flags' order
    """
    out = [name for name, on in zip(contacts, np.asarray(contact_end, dtype=bool), strict=True) if not on]
    return f"contacts {out} are not in stance at the still window's end" if out else None


def startup_refusal(acc: np.ndarray, gyro: np.ndarray, contact_end: np.ndarray,
                    contacts: tuple[str, ...]) -> str | None:
    """
    Says why a start would be wrong, or None: the IMU's readings over the still window (still_refusal) or a contact out
    of stance at its end (stance_refusal).
    Args:
        - acc, gyro: the IMU's readings over the still window, as read, shape (n, 3) each
        - contact_end: the front end's flags at its last sample, shape (m,)
        - contacts: the contacts' names, in the flags' order
    Returns:
        - the reason, or None for a start that holds
    """
    return still_refusal(acc, gyro) or stance_refusal(contact_end, contacts)


def check_times(log: SensorLog) -> None:
    """
    Raises if a timestamp is more than 1e-9 s from k dt: the estimators use the nominal dt.
    """
    k = np.arange(log.steps)
    err = np.abs(log.t - k * log.dt).max()
    if err > 1e-9:
        raise ValueError(f"timestamps depart from k dt by up to {err} s; the estimators assume the nominal dt")


def run_stale(x: np.ndarray, start: int) -> np.ndarray:
    """
    Flags the repeated samples of a run that starts at sample start: none before it, and its first sample is fresh.
    """
    stale = stale_mask(x)
    stale[: start + 1] = False
    return stale


def prepare_inputs(log: SensorLog, spec: DatasetSpec, kinematics: Kinematics | None = None) -> Inputs:
    """
    Builds the estimator inputs from the sensors only: the IMU's held readings, the kinematics, and the contact front
    end's flags and slip density from the still window's start.
    Args:
        - log: the sensor log, with the joints' velocities and torques
        - spec: the dataset
        - kinematics: the robot's kinematics (default: built from the log's robot)
    Returns:
        - the inputs
    """
    kinematics = Kinematics(log.robot) if kinematics is None else kinematics
    if kinematics.robot is not log.robot:
        diff = kinematics.robot.difference(log.robot)
        if diff is not None:
            raise ValueError(f"the kinematics and the log do not pair ({diff}); build both from one description")
    if tuple(log.robot.imu_rpy_rad) != tuple(spec.imu.mounting_rpy_rad):
        raise ValueError(f"{spec.name}: the IMU is mounted at {spec.imu.mounting_rpy_rad} rad, the log's description "
                         f"at {log.robot.imu_rpy_rad}; read the log through the dataset's mounting "
                         "(pipeline.load_recording)")
    if abs(log.dt - spec.dt_s) > 1e-12 * spec.dt_s:
        raise ValueError(f"{spec.name}: the log's dt is {log.dt} s, the robot's cycle {spec.dt_s} s (robot.yaml clock)")
    check_times(log)
    sw = still_window(log, spec)
    raw = np.concatenate([log.acc * sw.accel_scale, log.gyro], axis=1)
    offset = hold_offset(spec.imu.lag_s, log.dt, spec.imu.hold)
    held = raw[offset : log.steps - 1 + offset]
    y, J = kinematics.contacts_log(log.q_joint)
    trace = run_frontend(log, spec.frontend, sw.accel_scale, start=sw.start, where=spec.name,
                         still=still_slice(log, spec))
    joint_stale = run_stale(log.q_joint, sw.start)
    return Inputs(
        dt=log.dt,
        a=held[:, :3],
        w=held[:, 3:],
        y=y,
        J=J,
        contact=trace.contact,
        stance=stance_on_intervals(trace.contact),
        kin_use=kinematic_use(trace.contact, joint_stale),
        imu_stale=run_stale(np.concatenate([log.acc, log.gyro], axis=1), sw.start),
        joint_stale=joint_stale,
        contacts=log.robot.contact_names,
        kinds=tuple(c.kind for c in log.robot.contacts),
        slip_scale=trace.slip_scale,
    )
