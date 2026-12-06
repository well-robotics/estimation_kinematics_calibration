r"""
The estimators online: one call per reading of the robot's sensors, on its clock, through the inputs a run on a stored
log steps through (data/preprocessing.py prepare_inputs), field for field, into the same estimator.

    estimator = OnlineEstimator("g1_29dof")              the robot's own: robot.yaml online, Hartley's InEKF
    estimator = OnlineEstimator("g1_29dof", "hartley_inmhe", solver="gn")
    estimate = estimator.step(Reading(t, q, qd, tau, acc, gyro))      None while the robot stands at its start

The start: the first startup_still_s of readings (robot.yaml startup.still_s) are the still window. The accelerometer's
scale, the tilt and the gyro's bias come from them (data/preprocessing.py still_window), the contact front end reads
them from the first one, in swing, its forces set at their load (data/frontend.py at_load), and the estimator starts at
the next reading, k_0, in its own frame (pipeline.py initial_state, frame origin): no position and no yaw is measured. A
start is refused while the IMU moves over the still window or with a contact out of stance at its end
(data/preprocessing.py startup_refusal), as the prior would hold a wrong tilt or a wrong contact.

The clock is the nominal grid of the first reading (robot.yaml clock.dt_s): a reading's sample k is its controller's
cycle counter, from the first reading's, when the reading carries one, else the nearest to its time,

    k = c - c_0      or      k = round((t - t_0) / dt)

and the cycles between the last sample and k were dropped: each is the last reading again, a repeat as in a log
(data/rosbag.py: its joints are no new measurement). A time must be the cycle's own, within a quarter of a cycle (two
readings' errors then differ by less than half of one, the first's anchoring the grid); a message's publication stamp
is not (the BeyondMimic bags' lag their cycles by up to a cycle, which data/rosbag.py places by the whole log's phase):
give the counter. A reading that does not move to a later sample is refused, and so is one after a gap longer than
MAX_GAP_S, which no repeat would bridge; the estimator never reads a measured interval. A refused start (StartRefused)
starts again: the call's samples after the refused window, and every later reading, fill the next still window. Each
sample's inputs read it and the sample before it alone:

    interval k-1     a = the held raw specific force times the scale, w the held rate (raw k-1+j, j the IMU's hold)
                     stance = C_{k-1} and C_k            s = 1 / (min(p_{k-1}, p_k) + epsilon)
    sample k         y_k, J_k the kinematics of q_k      fresh = q_k is not q_{k-1}      use = not(stale and C_k)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from legged_estimation.data.dataset import RobotSettings, apply_overrides, load_estimation, load_robot_settings, steps
from legged_estimation.data.frontend import (ContactFrontend, at_load, contact_probability, enter_samples,
                                             frontend_models, still_load)
from legged_estimation.data.preprocessing import accelerometer_scale, hold_offset, stance_refusal, still_refusal
from legged_estimation.estimators.protocol import Estimator, StepReport
from legged_estimation.models.sensors import Interval, Sample, StepInputs

MAX_GAP_S = 0.1  # the longest gap between two readings that repeats bridge, s


class StartRefused(ValueError):
    """
    A still window that would give a wrong start (data/preprocessing.py still_refusal, stance_refusal).
    """


@dataclass(frozen=True)
class Reading:
    """
    One cycle of the robot's sensors. Its arrays are copied, read-only, so that a loop may refill its own buffers.
    """

    t: float  # its time on the robot's clock, s
    q: np.ndarray  # joint angles, sensor order (robot.yaml joint_names), rad, shape (n,)
    qd: np.ndarray  # joint velocities, rad/s, shape (n,)
    tau: np.ndarray  # joint torques, N m, shape (n,)
    acc: np.ndarray  # specific force, B, m/s^2, shape (3,)
    gyro: np.ndarray  # angular rate, B, rad/s, shape (3,)
    cycle: int | None = None  # the controller's cycle counter, which places the reading where it is given

    def __post_init__(self) -> None:
        object.__setattr__(self, "t", float(self.t))
        for name in ("q", "qd", "tau", "acc", "gyro"):
            a = np.array(getattr(self, name), dtype=float)
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        if self.cycle is not None:
            object.__setattr__(self, "cycle", int(self.cycle))


@dataclass(frozen=True)
class Estimate:
    """
    The estimate after one sample, in the run's own frame: its origin and its yaw at the start.
    """

    k: int  # the sample on the grid, 0 the first reading
    t: float  # its time on the grid, t_0 + k dt, s
    x: object  # the newest state, the estimator's model's (models/<model>/state.py State)
    P: np.ndarray  # its covariance in the model's error coordinates
    contact: np.ndarray  # the front end's flags C_k, shape (m,)
    inputs: StepInputs  # what the step read
    report: StepReport  # how the step went


class OnlineEstimator:
    """
    One estimator on a robot's live readings (the module's docstring).
    """

    def __init__(self, robot: str, estimator: str | None = None, solver: str | None = None, noise: str = "calibrated",
                 overrides: Mapping | None = None):
        """
        Args:
            - robot: robots/<robot>/
            - estimator: configs/estimators/<estimator>.yaml (bloesch_ekf, hartley_inekf, bloesch_mhe, hartley_inmhe);
              the robot's own (robot.yaml online) by default, with its solver
            - solver: a window estimator's (none for a filter, the default; gn, the custom kernel, on the robot)
            - noise: calibrated or hand_tuned (robots/<robot>/estimation.yaml)
            - overrides: of the robot's settings (data/dataset.py apply_overrides), a unit's IMU mounting say
        """
        from legged_estimation.config import load_yaml
        from legged_estimation.paths import CONFIGS
        from legged_estimation.pipeline import make_estimator
        from legged_estimation.robot.description import load_robot

        base = load_robot_settings(robot)
        self.settings: RobotSettings = apply_overrides(base, overrides, "overrides") if overrides else base
        if estimator is None:
            if solver is not None:
                raise ValueError("a solver is given with an estimator: the robot's own estimator has its own")
            estimator, solver = self.settings.online
        solver = "none" if solver is None else solver
        self.name: str = estimator
        self.robot = load_robot(robot, imu_rpy_rad=self.settings.imu.mounting_rpy_rad)
        self.family: str = load_yaml(CONFIGS / "estimators" / f"{estimator}.yaml")["family"]
        self.values = load_estimation(robot, self.family, noise)
        self.estimator: Estimator = make_estimator(estimator, solver, self.values)
        self.dt = self.settings.dt_s
        self.dynamics, self.kinematics = frontend_models(self.robot, self.settings.frontend)
        self.offset = hold_offset(self.settings.imu.lag_s, self.dt, self.settings.imu.hold)
        self.still = steps(self.settings.startup_still_s, self.dt, f"robots/{robot} startup still_s")
        enter_samples(self.settings.frontend, self.dt, f"robots/{robot}")  # its timing on this cycle, checked now
        self.t0: float | None = None
        self.c0: int | None = None  # the first reading's cycle counter, if the readings carry one
        self.k = -1  # the newest sample on the grid
        self.last: Reading | None = None
        self.buffer: list[Reading] = []
        self.front: ContactFrontend | None = None
        self.frontend = self.settings.frontend  # its forces in newtons once a start sets them at its load
        self.scale = 1.0
        self.started = False
        self.previous: dict | None = None  # the newest sample's raw IMU, flags, probability and joints

    def steps(self, reading: Reading) -> list[Estimate]:
        """
        Takes one reading: the cycles dropped before it, each a repeat of the last one, then it.
        Args:
            - reading: the newest
        Returns:
            - the estimate after each sample it gave, none while the still window fills
        """
        n = self.robot.n_joints
        if any(np.shape(getattr(reading, f)) != (n,) for f in ("q", "qd", "tau")) or \
                any(np.shape(getattr(reading, f)) != (3,) for f in ("acc", "gyro")):
            raise ValueError(f"a reading holds {n} joints in sensor order and the IMU's 3 axes")
        if not (np.isfinite(reading.t)
                and all(np.all(np.isfinite(getattr(reading, f))) for f in ("q", "qd", "tau", "acc", "gyro"))):
            raise ValueError("a reading must hold finite timestamp, joint and IMU values")
        if self.t0 is None:
            self.t0, self.c0, k = reading.t, reading.cycle, 0
        elif (reading.cycle is None) != (self.c0 is None):
            raise ValueError("every reading carries the controller's cycle counter, or none does")
        else:
            k = reading.cycle - self.c0 if self.c0 is not None else int(round((reading.t - self.t0) / self.dt))
            if k <= self.k:
                raise ValueError(f"a reading at {reading.t} s falls on sample {k}, not after the last one, {self.k}")
            if (k - self.k) * self.dt > MAX_GAP_S + 0.5 * self.dt:
                raise ValueError(f"a reading at {reading.t} s comes {k - self.k} cycles after the last one, more than "
                                 f"{MAX_GAP_S} s: restart the estimator")
        out, refused = [], None
        for r in [self.last] * (k - self.k - 1) + [reading]:
            self.last = r  # consumed, even by a start that is refused: a later gap repeats it
            try:
                out += self._sample(r)
            except StartRefused as error:  # the call's later samples open the next still window
                refused = error
        if refused is not None:
            raise refused
        return out

    def step(self, reading: Reading) -> Estimate | None:
        """
        Takes one reading (steps) and returns the newest estimate, or None while the still window fills.
        """
        out = self.steps(reading)
        return out[-1] if out else None

    def _sample(self, reading: Reading) -> list[Estimate]:
        self.k += 1
        if self.front is None:
            self.buffer.append(reading)
            if len(self.buffer) == self.still:
                self._initialize()
            return []
        return [self._estimate(reading)]

    def _initialize(self) -> None:
        """
        The still window's statistics and the front end over it from its first sample, or a refusal; whatever happens,
        the next readings fill a new window.
        """
        buffer, self.buffer = self.buffer, []
        acc = np.array([r.acc for r in buffer], dtype=float)
        gyro = np.array([r.gyro for r in buffer], dtype=float)
        refusal = still_refusal(acc, gyro)
        if refusal is not None:
            raise StartRefused(f"{self.robot.name}: no start: {refusal}")
        scale = accelerometer_scale(acc, slice(0, len(buffer))) if self.settings.imu.accel_scale == "still_window" \
            else 1.0
        frontend = self.settings.frontend
        if frontend.load_shares is not None:  # the window's load from its forces, which do not depend on the flags
            probe = ContactFrontend(self.dynamics, self.kinematics, at_load(frontend, 1.0), self.dt, scale)
            normal = np.array([probe.step(r.q, r.qd, r.tau, r.acc, r.gyro).normal_n for r in buffer])
            frontend = at_load(frontend, still_load(normal, slice(0, len(buffer))))
        front = ContactFrontend(self.dynamics, self.kinematics, frontend, self.dt, scale)
        out = None
        for r in buffer:
            out = front.step(r.q, r.qd, r.tau, r.acc, r.gyro)
        refusal = stance_refusal(out.contact, self.robot.contact_names)
        if refusal is not None:
            raise StartRefused(f"{self.robot.name}: no start: {refusal}")
        self.scale, self.frontend = scale, frontend
        self.up_b = (acc * scale).mean(axis=0)
        self.gyro_mean = gyro.mean(axis=0)
        self.front = front
        self.previous = {"acc": acc[-1], "gyro": gyro[-1], "contact": out.contact,
                         "p": contact_probability(out.normal_n, frontend),
                         "q": np.asarray(buffer[-1].q, dtype=float)}

    def _estimate(self, reading: Reading) -> Estimate:
        """
        One sample's inputs from it and the one before it (the module's docstring), then the estimator's step; the
        first one starts the estimator from the still window's prior.
        """
        from legged_estimation.pipeline import model_prior, still_prior

        prev = self.previous
        q = np.asarray(reading.q, dtype=float)
        acc, gyro = np.asarray(reading.acc, dtype=float), np.asarray(reading.gyro, dtype=float)
        out = self.front.step(q, reading.qd, reading.tau, acc, gyro)
        p = contact_probability(out.normal_n, self.frontend)
        y, J = self.kinematics.contacts(q)
        fresh = not np.array_equal(q, prev["q"])
        interval = None
        if self.started:
            held_a, held_w = (acc, gyro) if self.offset == 1 else (prev["acc"], prev["gyro"])
            density = 1.0 / (np.minimum(prev["p"], p) + self.frontend.probability_floor)
            interval = Interval(a=held_a * self.scale, w=held_w, dt=self.dt, stance=prev["contact"] & out.contact,
                                slip_scale=density)
        else:
            x0, P_base = still_prior(self.up_b, self.gyro_mean, y, self.values.prior)
            self.estimator.start(*model_prior(self.family, x0, P_base, self.values.prior, y))
            self.started = True
        inputs = StepInputs(k=self.k, interval=interval,
                            sample=Sample(y=y, J=J, contact=out.contact, fresh=fresh,
                                          kin_use=~((not fresh) & out.contact)))
        report = self.estimator.step(inputs)
        self.previous = {"acc": acc, "gyro": gyro, "contact": out.contact, "p": p, "q": q}
        x, P = self.estimator.newest()
        return Estimate(k=self.k, t=self.t0 + self.k * self.dt, x=x, P=P, contact=out.contact, inputs=inputs,
                        report=report)
