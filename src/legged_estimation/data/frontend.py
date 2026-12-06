r"""
The contact front end: each contact's normal force, flag and slip density at each sample from the joints and the IMU
alone, online and causal (docs/contact.md). The robot's own foot-force reading is not read; nothing of an estimate or
of the truth enters, so the flags and densities stay data.

    pi, b from robot/dynamics.py on the model with the armature         joint rows, the frame that moves with the base
    z_k = K pi_k + tau_k - b_k
    ybar_k = gamma_k ybar_j + (1 - gamma_k) z_k     gamma_k = 1 / (1 + K h_k), h_k = (k - j) dt, j the last fresh one
    tau_ext_k = K pi_k - ybar_k                     ybar_0 = z_0, so tau_ext_0 = b_0 - tau_0
    f_k = (J J^\top + lambda I)^{-1} J tau_ext_k    each contact's force on the robot, B; lambda 1e-8 of J J^\top's
                                                     largest diagonal entry
    n_{i,k} = f_{i,k} . u_k                          the normal force; u_k the specific force's direction, or that of
    u_k = s_k / |s_k|    s_k = gamma_k s_j + (1 - gamma_k) f_{s,k}    the specific force low-passed at K, or B's z
    C_{i,k}: stance once n >= F_enter for enter samples in a row, swing at the first n < F_leave
    p_{i,k} = 1 / (1 + exp(-(n_{i,k} - F_0) / s))  s_{i,k} = 1 / (min(p_{i,k}, p_{i,k+1}) + epsilon)
    (F_enter, F_leave, F_0, s) = shares L       L = the median over the still window of the contacts' mean n

The forces are in newtons, or (load_shares) shares of the load L each contact carries over the still window, which a
run measures at its start, before any flag is read: the thresholds follow the weight the robot stands with, as it is
estimated at the contact point, so a robot carrying more keeps its contacts, and so does a point whose force reads low
(a toe ahead of the sole's centre of pressure). Every robot here shares B1's: its 100 and 50 N, 150 and 15 N over its
own 167.9 N (robots/*/robot.yaml).

The observer is the backward Euler of the first-order low-pass of pi_dot + b - tau = J^\top f with gain K: y = K pi -
tau_ext obeys y_dot = K (z - y), and one step of length h gives the update above. A sample whose joint angles repeat
the previous ones exactly is a repeated packet (data/log.py stale_mask, the rule of the filters' fresh flag):
every output is held, the hysteresis does not count it, and the next fresh sample advances the observer, and the
specific force's low-pass, over the whole interval since the last one. The exit force lies below the entry force:
entering stance waits for enter samples, leaving it does not, as a foot kept in stance after it lifts pulls the base
along. The IMU is read as it arrives, the newest raw sample at t_k, never interpolated towards the next one; the
accelerometer's scale is the inputs' own, a constant from the still window at the start of a run, which only the
M_{., v} f_s term reads: from the window's end, where every run's first step is, no output reads a later sample. A run's
front end starts at the still window's start, in swing (data/preprocessing.py prepare_inputs). Where the specific force
vanishes the last normal direction is kept.

The slip density is the expected precision of a slip that is the stance density with probability p and the swing
density with 1 - p, for epsilon = stance / swing: p / sigma_st^2 + (1 - p) / sigma_sw^2 = (p + (1 - p) epsilon) /
sigma_st^2, which 1 / (p + epsilon) is to first order in epsilon.

The armature is fitted where the true contact force is zero, on the swing samples (fit_armature): one value per depth
along the contacts' chains (a quadruped's hip, thigh and calf; a humanoid leg's six), picked by the truth's labels in
evaluation or, with no motion capture, by the front end's own labels until they stop changing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from legged_estimation.data.dataset import FRONTEND_NORMALS, FrontendSpec, steps
from legged_estimation.data.log import SensorLog, stale_mask
from legged_estimation.robot.description import RobotDescription
from legged_estimation.robot.dynamics import BASE_DOF, Dynamics
from legged_estimation.robot.kinematics import Kinematics

MIN_SPECIFIC_FORCE = 1e-6  # m/s^2: below this the specific force has no direction and the last one is kept
DAMPING = 1e-8  # the damped normal equations of the contact forces, relative to the largest diagonal entry


def contact_forces(tau_ext: np.ndarray, J: np.ndarray) -> np.ndarray:
    r"""
    Solves J^\top f = tau_ext for the contacts' forces by the damped normal equations, sample by sample.
    Args:
        - tau_ext: the external joint torques, sensor order, shape (T, n)
        - J: the contacts' Jacobians dy_i/dq, B, sensor order, shape (T, m, 3, n)
    Returns:
        - the forces on the robot, B, N, shape (T, m, 3)
    """
    steps_, m, _, n = J.shape
    out = np.empty((steps_, m, 3))
    for k in range(steps_):
        A = J[k].reshape(3 * m, n)
        G = A @ A.T
        out[k] = np.linalg.solve(G + DAMPING * np.max(np.diag(G)) * np.eye(3 * m), A @ tau_ext[k]).reshape(m, 3)
    return out


def still_load(normal_n: np.ndarray, still: slice) -> float:
    """
    Returns a still window's load per contact: the median over its samples of the contacts' mean normal force, N (the
    observer's first samples, which rise from none, do not move it).
    """
    return float(np.median(np.asarray(normal_n, dtype=float)[still].mean(axis=1)))


def at_load(frontend: FrontendSpec, load_n: float) -> FrontendSpec:
    """
    Returns the settings with their forces in newtons at a still window's load per contact: the shares times the load,
    or the settings as they are where they hold newtons.
    """
    if frontend.load_shares is None:
        return frontend
    if not (np.isfinite(load_n) and load_n > 0.0):
        raise ValueError(f"the still window's load per contact must be positive, got {load_n} N")
    enter, leave, centre, scale = (float(share * load_n) for share in frontend.load_shares)
    return replace(frontend, enter_n=enter, leave_n=leave, probability_center_n=centre, probability_scale_n=scale,
                   load_shares=None)


def contact_probability(force_n: np.ndarray, frontend: FrontendSpec) -> np.ndarray:
    """
    Returns the probability of contact of each contact at each sample from its normal force.
    Args:
        - force_n: normal forces, N, shape (T, m)
        - frontend: the front end's settings, its probability's centre and scale, in newtons (at_load)
    Returns:
        - p, shape (T, m)
    """
    if frontend.load_shares is not None:
        raise ValueError("the forces are shares of the still load: set them at the run's load first (at_load)")
    with np.errstate(over="ignore"):  # far below the centre exp overflows to inf, which is p = 0
        return 1.0 / (1.0 + np.exp(-(force_n - frontend.probability_center_n) / frontend.probability_scale_n))


def slip_scale(probability: np.ndarray, floor: float) -> np.ndarray:
    """
    Returns each interval's stance slip density in units of the dataset's, from the probabilities at its two ends.
    Args:
        - probability: p_{i,k}, shape (T, m)
        - floor: epsilon
    Returns:
        - s_{i,k} = 1 / (min(p_{i,k}, p_{i,k+1}) + epsilon), shape (T-1, m)
    """
    return 1.0 / (np.minimum(probability[:-1], probability[1:]) + floor)


@dataclass(frozen=True)
class FrontendStep:
    """
    What the front end gives at one sample.
    """

    tau_ext: np.ndarray  # the external joint torques, sensor order, N m, shape (n,)
    force: np.ndarray  # each contact's force on the robot, B, N, shape (m, 3)
    normal_n: np.ndarray  # each contact's normal force, N, shape (m,)
    contact: np.ndarray  # the flags, shape (m,)


@dataclass(frozen=True)
class FrontendTerms:
    """
    What the front end reads of a log, sample by sample: the joint rows of the momentum terms, the torques, the
    contacts' Jacobians, the specific force and which samples are fresh.
    """

    pi: np.ndarray  # the momentum's joint rows, sensor order, shape (T, n)
    b: np.ndarray  # the velocity-product and specific-force terms of those rows, shape (T, n)
    tau: np.ndarray  # the joint torques, N m, shape (T, n)
    J: np.ndarray  # the contacts' Jacobians, B, shape (T, m, 3, n)
    f_s: np.ndarray  # the specific force, scaled, B, m/s^2, shape (T, 3)
    qd: np.ndarray  # the joint velocities as read, rad/s, shape (T, n)
    fresh: np.ndarray  # whether each sample is a new packet, shape (T,)


@dataclass(frozen=True)
class FrontendTrace:
    """
    What the front end gives over a log.
    """

    tau_ext: np.ndarray  # shape (T, n)
    force: np.ndarray  # shape (T, m, 3)
    normal_n: np.ndarray  # shape (T, m)
    contact: np.ndarray  # C_k, shape (T, m)
    probability: np.ndarray  # p_{i,k}, shape (T, m)
    slip_scale: np.ndarray  # s_{i,k}, shape (T-1, m)
    still_load_n: float | None = None  # the still window's load per contact the forces were set at (load_shares)


def observer_update(ybar: np.ndarray, z: np.ndarray, h: float, gain: float) -> np.ndarray:
    """
    One backward Euler step of the low-pass y_dot = K (z - y) over an interval h.
    Args:
        - ybar: the low-pass at the last fresh sample
        - z: K pi + tau - b at this sample
        - h: the interval since the last fresh sample, s
        - gain: K, 1/s
    Returns:
        - the low-pass at this sample
    """
    gamma = 1.0 / (1.0 + gain * h)
    return gamma * ybar + (1.0 - gamma) * z


def hysteresis_step(state: np.ndarray, run: np.ndarray, normal_n: np.ndarray, enter_n: float, leave_n: float,
                    enter: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Advances the flags by one fresh sample: a contact in swing enters stance once its normal force has been at or above
    the entry force for enter samples in a row; one in stance leaves it at the first sample below the exit force.
    Args:
        - state: the flags, shape (m,)
        - run: how many samples in a row each contact in swing has been at or above the entry force, shape (m,)
        - normal_n: the normal forces, N, shape (m,)
        - enter_n, leave_n: the entry and exit forces, N, enter_n >= leave_n
        - enter: samples at or above the entry force before stance starts, at least 1
    Returns:
        - the flags and the runs
    """
    run = np.where(~state & (normal_n >= enter_n), run + 1, 0)
    state = np.where(state, normal_n >= leave_n, run >= enter)
    return state, np.where(state, 0, run)


def hysteresis(normal_n: np.ndarray, enter_n: float, leave_n: float, enter: int,
               fresh: np.ndarray | None = None) -> np.ndarray:
    """
    Runs hysteresis_step over a log from swing, holding the flags over repeated samples.
    Args:
        - normal_n: the normal forces, N, shape (T, m)
        - enter_n, leave_n: the entry and exit forces, N
        - enter: samples at or above the entry force before stance starts
        - fresh: whether each sample is a new packet, shape (T,) (default: every one)
    Returns:
        - the flags, shape (T, m)
    """
    _check_rule(enter_n, leave_n, enter)
    out = np.zeros(normal_n.shape, dtype=bool)
    state = np.zeros(normal_n.shape[1], dtype=bool)
    run = np.zeros(normal_n.shape[1], dtype=int)
    for k in range(len(normal_n)):
        if k == 0 or fresh is None or fresh[k]:
            state, run = hysteresis_step(state, run, normal_n[k], enter_n, leave_n, enter)
        out[k] = state
    return out


def _check_rule(enter_n: float, leave_n: float, enter: int) -> None:
    if not (np.isfinite(enter_n) and np.isfinite(leave_n) and enter_n >= leave_n):
        raise ValueError(f"the hysteresis needs finite forces with entry at or above exit, got {enter_n} N and "
                         f"{leave_n} N")
    if enter < 1:
        raise ValueError(f"stance must start after at least one sample at the entry force, got {enter}")


class FrontendCore:
    """
    The front end's step on one sample's terms: the observer, the forces, the normal and the flags. A first sample is
    always fresh.
    """

    def __init__(self, gain_per_s: float, enter_n: float, leave_n: float, enter: int, dt: float, m: int,
                 normal: str = "specific_force"):
        """
        Args:
            - gain_per_s: the observer's gain K, 1/s
            - enter_n, leave_n: the hysteresis's entry and exit forces, N
            - enter: samples at or above the entry force before stance starts
            - dt: the sample interval, s
            - m: number of contacts
            - normal: FRONTEND_NORMALS
        """
        if not (np.isfinite(gain_per_s) and gain_per_s > 0.0 and dt > 0.0):
            raise ValueError(f"the observer needs a positive gain and interval, got {gain_per_s} 1/s and {dt} s")
        _check_rule(enter_n, leave_n, enter)
        if normal not in FRONTEND_NORMALS:
            raise ValueError(f"the normal must be one of {FRONTEND_NORMALS}, got {normal!r}")
        self.gain, self.enter_n, self.leave_n, self.enter, self.dt = gain_per_s, enter_n, leave_n, enter, dt
        self.normal = normal
        self.low_passed: np.ndarray | None = None  # the specific force low-passed at the observer's gain
        self.ybar: np.ndarray | None = None
        self.since = 0  # repeated samples since the last fresh one
        self.direction = np.array([0.0, 0.0, 1.0])
        self.state = np.zeros(m, dtype=bool)
        self.run = np.zeros(m, dtype=int)
        self.last: FrontendStep | None = None

    def step(self, pi: np.ndarray | None, b: np.ndarray | None, tau: np.ndarray | None, J: np.ndarray | None,
             f_s: np.ndarray | None, fresh: bool) -> FrontendStep:
        """
        Advances by one sample.
        Args:
            - pi, b, tau: the joint rows of the momentum terms and the torques, shape (n,) each (unread on a repeat)
            - J: the contacts' Jacobians, shape (m, 3, n)
            - f_s: the specific force, B, shape (3,)
            - fresh: whether the sample is a new packet
        Returns:
            - the outputs, held over a repeat
        """
        if self.last is not None and not fresh:
            self.since += 1
            return self.last
        z = self.gain * np.asarray(pi) + np.asarray(tau) - np.asarray(b)
        h = (self.since + 1) * self.dt
        self.ybar = z if self.ybar is None else observer_update(self.ybar, z, h, self.gain)
        self.since = 0
        tau_ext = self.gain * np.asarray(pi) - self.ybar
        force = contact_forces(tau_ext[None], np.asarray(J)[None])[0]
        if self.normal == "body_z":
            normal_n = force[:, 2].copy()
        else:
            up = np.asarray(f_s, dtype=float)
            if self.normal == "specific_force_low_passed":
                self.low_passed = up.copy() if self.low_passed is None else \
                    observer_update(self.low_passed, up, h, self.gain)
                up = self.low_passed
            norm = float(np.linalg.norm(up))
            if norm > MIN_SPECIFIC_FORCE:
                self.direction = up / norm
            normal_n = force @ self.direction
        self.state, self.run = hysteresis_step(self.state, self.run, normal_n, self.enter_n, self.leave_n,
                                               self.enter)
        self.last = FrontendStep(tau_ext=tau_ext, force=force, normal_n=normal_n, contact=self.state.copy())
        return self.last


def enter_samples(frontend: FrontendSpec, dt: float, where: str) -> int:
    """
    Returns the samples at or above the entry force before stance starts: one more than the entry time's.
    """
    return steps(frontend.enter_after_s, dt, f"{where} frontend.enter_after_s") + 1


class ContactFrontend:
    """
    The front end online: one call per sample with that sample's readings, no look-ahead.
    """

    def __init__(self, dynamics: Dynamics, kinematics: Kinematics, frontend: FrontendSpec, dt: float,
                 accel_scale: float, where: str = "frontend"):
        """
        Args:
            - dynamics: the robot's dynamics, with the front end's armature
            - kinematics: the robot's kinematics, from the same description
            - frontend: the front end's settings
            - dt: the sample interval, s
            - accel_scale: the accelerometer's scale (data/preprocessing.py still_window)
            - where: the settings' source, for messages
        """
        if dynamics.robot is not kinematics.robot:
            diff = dynamics.robot.difference(kinematics.robot)
            if diff is not None:
                raise ValueError(f"the dynamics and the kinematics do not pair ({diff}); build both from one "
                                 "description")
        self.dynamics, self.kinematics, self.accel_scale = dynamics, kinematics, accel_scale
        self.core = FrontendCore(frontend.gain_per_s, frontend.enter_n, frontend.leave_n,
                                 enter_samples(frontend, dt, where), dt, kinematics.robot.m, frontend.normal)
        self.last_q: np.ndarray | None = None

    def step(self, q: np.ndarray, qd: np.ndarray, tau: np.ndarray, acc: np.ndarray, gyro: np.ndarray) -> FrontendStep:
        """
        Reads one sample.
        Args:
            - q, qd, tau: the joints' angles, velocities and torques, sensor order, shape (n,) each
            - acc, gyro: the IMU's newest raw reading, B, shape (3,) each
        Returns:
            - the outputs at this sample
        """
        fresh = self.last_q is None or not np.array_equal(q, self.last_q)
        self.last_q = np.array(q, dtype=float)
        if not fresh:
            return self.core.step(None, None, None, None, None, False)
        f_s = np.asarray(acc, dtype=float) * self.accel_scale
        pi, b = self.dynamics.momentum_terms(q, gyro, qd, f_s)
        _, J = self.kinematics.contacts(q)
        return self.core.step(pi[BASE_DOF:], b[BASE_DOF:], tau, J, f_s, True)


def frontend_terms(log: SensorLog, dynamics: Dynamics, kinematics: Kinematics, accel_scale: float,
                   where: str = "frontend") -> FrontendTerms:
    """
    Evaluates what the front end reads at every sample of a log.
    Args:
        - log: the sensor log, with joint velocities and torques
        - dynamics: the robot's dynamics
        - kinematics: the robot's kinematics
        - accel_scale: the accelerometer's scale (data/preprocessing.py still_window)
        - where: the log's name, for messages
    Returns:
        - the terms
    """
    if log.qd_joint is None or log.tau_joint is None:
        raise ValueError(f"{where}: the contact front end needs the joints' velocities and torques; the log has none")
    for model in (dynamics, kinematics):
        if model.robot is not log.robot:
            diff = model.robot.difference(log.robot)
            if diff is not None:
                raise ValueError(f"the front end's models and the log do not pair ({diff}); build them from one "
                                 "description")
    f_s, w = log.acc * accel_scale, log.gyro
    q, qd, tau = log.q_joint, log.qd_joint, log.tau_joint
    fresh = ~stale_mask(log.q_joint)
    pi, b = dynamics.momentum_log(q, w, qd, f_s)
    _, J = kinematics.contacts_log(q)
    return FrontendTerms(pi=pi[:, BASE_DOF:], b=b[:, BASE_DOF:], tau=np.asarray(tau, dtype=float), J=J,
                         f_s=np.asarray(f_s, dtype=float), qd=np.asarray(qd, dtype=float), fresh=fresh)


def run_core(terms: FrontendTerms, frontend: FrontendSpec, dt: float, where: str = "frontend",
             start: int = 0) -> FrontendTrace:
    """
    Runs the front end's step over a log's terms from a sample on, the first one in swing.
    Args:
        - terms: frontend_terms
        - frontend: the front end's settings (its armature is the terms' model's, not read here)
        - dt: the sample interval, s
        - where: the settings' source, for messages
        - start: the first sample the front end reads; before it the trace has no force (NaN), no contact and the
          dataset's slip density (a scale of 1)
    Returns:
        - the trace
    """
    steps_, m = terms.J.shape[0], terms.J.shape[1]
    if not 0 <= start < steps_:
        raise ValueError(f"{where}: the front end starts at sample {start}, outside the log's {steps_}")
    core = FrontendCore(frontend.gain_per_s, frontend.enter_n, frontend.leave_n, enter_samples(frontend, dt, where),
                        dt, m, frontend.normal)
    tau_ext = np.full(terms.tau.shape, np.nan)
    force = np.full((steps_, m, 3), np.nan)
    normal_n = np.full((steps_, m), np.nan)
    contact = np.zeros((steps_, m), dtype=bool)
    for k in range(start, steps_):
        out = core.step(terms.pi[k], terms.b[k], terms.tau[k], terms.J[k], terms.f_s[k], bool(terms.fresh[k]))
        tau_ext[k], force[k], normal_n[k], contact[k] = out.tau_ext, out.force, out.normal_n, out.contact
    probability = contact_probability(normal_n, frontend)
    scale = np.ones((steps_ - 1, m))
    scale[start:] = slip_scale(probability[start:], frontend.probability_floor)
    return FrontendTrace(tau_ext=tau_ext, force=force, normal_n=normal_n, contact=contact, probability=probability,
                         slip_scale=scale)


def causal_observer(pi: np.ndarray, b: np.ndarray, tau: np.ndarray, fresh: np.ndarray, dt: float,
                    gain: float) -> np.ndarray:
    """
    Runs the front end's observer alone over a log, holding its output over repeated samples: its response to any
    rows, such as an armature's (swing_fit, below).
    Args:
        - pi, b, tau: shape (T, r) each
        - fresh: shape (T,)
        - dt: the sample interval, s
        - gain: K, 1/s
    Returns:
        - K pi - ybar, shape (T, r)
    """
    out = np.empty(np.shape(pi))
    ybar = None
    since = 0
    for k in range(len(pi)):
        if ybar is not None and not fresh[k]:
            since += 1
            out[k] = out[k - 1]
            continue
        z = gain * pi[k] + tau[k] - b[k]
        ybar = z if ybar is None else observer_update(ybar, z, (since + 1) * dt, gain)
        since = 0
        out[k] = gain * pi[k] - ybar
    return out


def frontend_models(robot: RobotDescription, frontend: FrontendSpec) -> tuple[Dynamics, Kinematics]:
    """
    Builds the front end's models of a robot: the dynamics with the front end's armature and the kinematics.
    """
    return Dynamics(robot, armature_kgm2=frontend.armature_kgm2), Kinematics(robot)


def run_core_at(terms: FrontendTerms, frontend: FrontendSpec, dt: float, where: str = "frontend", start: int = 0,
                still: slice | None = None) -> FrontendTrace:
    """
    Runs the front end's step over a log's terms (run_core), its forces in newtons or, with load_shares, set at the
    still window's load per contact, from a first run whose forces are any (the normal forces do not depend on them).
    Args:
        - terms, frontend, dt, where, start: as run_core's
        - still: the still window the load is measured over (data/preprocessing.py still_slice), needed with shares
    Returns:
        - the trace, with the load where the forces are shares
    """
    if frontend.load_shares is None:
        return run_core(terms, frontend, dt, where, start)
    if still is None:
        raise ValueError(f"{where}: the front end's forces are shares of the still load: give the still window")
    load = still_load(run_core(terms, at_load(frontend, 1.0), dt, where, start).normal_n, still)
    return replace(run_core(terms, at_load(frontend, load), dt, where, start), still_load_n=load)


def run_frontend(log: SensorLog, frontend: FrontendSpec, accel_scale: float, start: int = 0,
                 where: str = "frontend", still: slice | None = None) -> FrontendTrace:
    """
    Runs the front end over a log from a sample on (run_core_at).
    Args:
        - log: the sensor log, with joint velocities and torques
        - frontend: the settings (a dataset's spec.frontend)
        - accel_scale: the accelerometer's scale (data/preprocessing.py still_window)
        - start: the first sample it reads
        - where: the log's name, for messages
        - still: the still window, where the forces are shares of its load
    Returns:
        - the trace
    """
    dynamics, kinematics = frontend_models(log.robot, frontend)
    return run_core_at(frontend_terms(log, dynamics, kinematics, accel_scale, where), frontend, log.dt, where, start,
                       still)


def interior(flags: np.ndarray, margin: int) -> np.ndarray:
    """
    Returns the samples whose flag holds over the margin on both sides: a phase without its edges.
    Args:
        - flags: shape (T, m)
        - margin: samples on each side, at least 0
    Returns:
        - shape (T, m)
    """
    flags = np.asarray(flags, dtype=bool)
    out = flags.copy()
    for shift in range(1, margin + 1):
        out[shift:] &= flags[:-shift]
        out[:-shift] &= flags[shift:]
        out[:shift] = False
        out[-shift:] = False
    return out


def swing_fit(r0: np.ndarray, u: np.ndarray, swing: np.ndarray, groups: dict) -> dict:
    """
    Fits one armature per group of joints by least squares on the swing samples, where the true contact force is zero.
    Args:
        - r0: the external joint torques without an armature, sensor order, N m, shape (T, n)
        - u: the observer's response to the joint velocities, shape (T, n)
        - swing: whether each joint's leg is in swing, shape (T, n)
        - groups: a name -> the joints' sensor indices
    Returns:
        - the name -> the armature, kg m^2
    """
    out = {}
    for name, joints in groups.items():
        mask = np.asarray(swing)[:, joints]
        r, x = np.asarray(r0)[:, joints][mask], np.asarray(u)[:, joints][mask]
        if not len(x) or not np.any(x):
            raise ValueError(f"group {name!r} has no swing sample with motion to fit")
        out[name] = float(-np.sum(r * x) / np.sum(x * x))
    return out


def contact_chains(kinematics: Kinematics) -> list[list[int]]:
    """
    Returns each contact's joints from the root body to the contact, in that order, as sensor indices: the joints on
    the contact frame's support and not on the IMU frame's (none of the IMU's on the root body).
    Args:
        - kinematics: the robot's kinematics
    Returns:
        - per contact, its chain's joints
    """
    model = kinematics.model
    imu = set(model.supports[model.frames[kinematics.imu_id].parentJoint])
    return [[int(kinematics.sensor_column[model.joints[j].idx_v]) for j in model.supports[model.frames[f].parentJoint]
             if j not in imu] for f in kinematics.contact_ids]


def joint_depths(kinematics: Kinematics) -> dict[int, list[int]]:
    """
    Groups the joints on the contacts' chains by their depth along them: 1 the first joint from the root body (a
    quadruped's hip, a humanoid's first hip joint), and so on; a joint on no chain (a humanoid's arm) is in none.
    Args:
        - kinematics: the robot's kinematics
    Returns:
        - depth -> the joints' sensor indices
    """
    groups: dict[int, set[int]] = {}
    for chain in contact_chains(kinematics):
        for depth, joint in enumerate(chain, 1):
            groups.setdefault(depth, set()).add(joint)
    return {depth: sorted(joints) for depth, joints in sorted(groups.items())}


@dataclass(frozen=True)
class ArmatureFit:
    """
    An armature fitted on the swing samples (fit_armature).
    """

    by_depth: dict[int, float]  # the least-squares fit per depth along the chains, kg m^2, a negative one kept
    armature_kgm2: dict[str, float]  # per joint by name, a negative fit as 0, a joint on no chain 0
    iterations: int  # the fits made
    converged: bool  # the last two fits picked the same swing samples (always, with labels given)
    history: list[dict[int, float]]  # by_depth after each fit


def fit_margin(gain_per_s: float, dt: float) -> int:
    """
    Returns the samples left out on each side of a transition when fitting the armature: four time constants of the
    observer's low-pass, 1 / K, whose tail of a stance's force, gamma^k with gamma = 1 / (1 + K dt), then holds a few
    percent of it (3% at K dt = 0.375; exp(-4), 1.8%, in continuous time).
    """
    return int(np.ceil(4.0 / (gain_per_s * dt)))


def fit_armature(log: SensorLog, frontend: FrontendSpec, accel_scale: float, labels: np.ndarray | None = None,
                 margin: int | None = None, window: slice | None = None, initial: dict[str, float] | None = None,
                 max_iterations: int = 20, still: slice | None = None) -> ArmatureFit:
    r"""
    Fits each depth's armature by least squares on the swing samples, where the true contact force is zero: the
    external torque the observer reports there with an armature a is r0 + a u, r0 without one and u the observer's
    response to dq_J (pi is linear in a), so a_g = -sum r0 u / sum u u over the swing samples of the joints of depth g.
    With labels (the truth's, in evaluation) the swing samples are theirs; without, the front end's own: from an initial
    armature (default none), it labels the log with the armature found so far, fits again, and stops when two fits in a
    row pick the same samples, a fixed point that needs no motion capture. A negative fit is taken as 0.
    Args:
        - log: the sensor log, with joint velocities and torques
        - frontend: the front end's settings, all but the armature read
        - accel_scale: the accelerometer's scale (data/preprocessing.py still_window)
        - labels: the contact flags that pick the swing samples, shape (T, m), or None for the front end's own
        - margin: samples on each side of a transition left out of a swing phase (default: fit_margin, as the
          low-pass's tail biases the fit upwards near a lift-off)
        - window: the samples fitted on (default: the whole log)
        - initial: the armature the front end starts from, by joint name (default: none)
        - max_iterations: the most fits without labels
        - still: the still window, where the front end's forces are shares of its load (each fit's own, run_core_at)
    Returns:
        - the fit
    """
    names = log.robot.joint_names
    zero = replace(frontend, armature_kgm2=dict.fromkeys(names, 0.0))
    dynamics, kinematics = frontend_models(log.robot, zero)
    terms = frontend_terms(log, dynamics, kinematics, accel_scale)
    gain = frontend.gain_per_s
    margin = fit_margin(gain, log.dt) if margin is None else margin
    r0 = causal_observer(terms.pi, terms.b, terms.tau, terms.fresh, log.dt, gain)
    zeros = np.zeros_like(terms.qd)
    u = causal_observer(terms.qd, zeros, zeros, terms.fresh, log.dt, gain)
    contact_of = np.full(len(names), -1)
    for i, chain in enumerate(contact_chains(kinematics)):
        contact_of[chain] = i
    depths = joint_depths(kinematics)
    window = slice(0, log.steps) if window is None else window
    inside = np.zeros(log.steps, dtype=bool)
    inside[window] = True
    a = np.array([float((initial or {}).get(n, 0.0)) for n in names])
    history: list[dict[int, float]] = []
    masks: list[np.ndarray] = []
    converged = False
    for _ in range(1 if labels is not None else max_iterations):
        if labels is None:
            flags = run_core_at(replace(terms, pi=terms.pi + a * terms.qd), frontend, log.dt, still=still).contact
        else:
            flags = np.asarray(labels, dtype=bool)
        swing = interior(~flags, margin)[:, np.maximum(contact_of, 0)] & (contact_of >= 0) & inside[:, None]
        fit = swing_fit(r0, u, swing, depths)
        history.append(fit)
        a = np.zeros(len(names))
        for depth, joints in depths.items():
            a[joints] = max(fit[depth], 0.0)
        masks.append(swing)
        if labels is not None or (len(masks) > 1 and np.array_equal(masks[-1], masks[-2])):
            converged = True
            break
        if len(masks) > 2 and np.array_equal(masks[-1], masks[-3]):  # a two-cycle: no fixed point
            break
    return ArmatureFit(by_depth=history[-1], armature_kgm2={n: float(v) for n, v in zip(names, a, strict=True)},
                       iterations=len(history), converged=converged, history=history)
