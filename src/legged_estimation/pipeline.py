r"""
From configuration to results: the dataset through its adapter, the robot's kinematics, the inputs, the initial state
and prior, and a run of an estimator from the first sample to the last, one row per sample.

A dataset names its adapter (dataset.yaml adapter: b1 is src/legged_estimation/data/b1.py) and its robot
(robots/<robot>/robot.yaml and estimation.yaml); a new robot adds those things and nothing here changes. A run (the
matrix configs/runs.yaml) may read a log through another robot's description, change some of the robot's settings
(data/dataset.py apply_overrides) or take its hand-tuned noise values.

The initial state (docs/contact_aided_ekf.md: the prior must not hold y_0) comes from the still window and, for the two
quantities no sensor observes, from the truth at its end k0 (frame truth_at_start) or zero (frame origin):

    up_B = mean specific force over the still window / its norm          roll and pitch from the accelerometer
    \psi_0 = the truth's yaw at k0                                      unobservable: it only fixes the world frame
    p_0 = the truth's position at k0                                    likewise
    b_{\omega,0} = mean angular rate over the still window
    b_{a,0} = 0
    v_0 = 0

Bloesch's prior puts the contacts at their kinematics of k0 with a large variance, at least foot_floor_factor times the
largest |y|^2 sigma_\theta^2 ("prior without y_0"); Hartley's maps the base and bias prior by M_15 P M_15^\top and adds
the contacts at the first step, from their kinematics.

Every run reads one contact pipeline: the contact front end on the joints and the IMU (data/frontend.py), its flags
and its slip density, which every estimator takes (data/preprocessing.py prepare_inputs).
"""

from __future__ import annotations

import fnmatch
import importlib
import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from legged_estimation.data.dataset import (NOISE_SOURCES, DatasetSpec, EstimationValues, PriorSpec, load_dataset_spec,
                                            load_estimation)
from legged_estimation.data.log import Recording
from legged_estimation.data.preprocessing import prepare_inputs, still_window
from legged_estimation.evaluation.metrics import Trajectory, evaluate, solver_numbers, summarize
from legged_estimation.models.bloesch import state as bloesch
from legged_estimation.models.hartley import state as hartley
from legged_estimation.models.sensors import Inputs
from legged_estimation.robot.description import RobotDescription, load_robot
from legged_estimation.robot.kinematics import Kinematics

if TYPE_CHECKING:
    from legged_estimation.config import Reader
    from legged_estimation.estimators.gn_session import BloeschSession, HartleySession
    from legged_estimation.estimators.moving_horizon import WindowSettings
    from legged_estimation.estimators.protocol import Estimator, StepReport
    from legged_estimation.inference.policies import P3, BloeschGN, Converged, Fixed
    from legged_estimation.inference.protocol import WindowSolver


def load_recording(dataset: str, robot: RobotDescription | str | None = None,
                   overrides: Mapping | None = None) -> Recording:
    """
    Reads a dataset through its adapter.
    Args:
        - dataset: datasets/<dataset>/
        - robot: the robot to read it through, by name (default: the dataset's), or a description of it (a reordered one
          reorders the joints and contacts of the result), which must carry the dataset's IMU mounting
        - overrides: of the robot's settings (data/dataset.py apply_overrides)
    Returns:
        - the recording
    """
    name = robot.name if isinstance(robot, RobotDescription) else robot
    spec: DatasetSpec = load_dataset_spec(dataset, robot=name, overrides=overrides)
    if not isinstance(robot, RobotDescription):
        robot = load_robot(spec.robot, imu_rpy_rad=spec.imu.mounting_rpy_rad)
    adapter = importlib.import_module(f"legged_estimation.data.{spec.adapter}")
    return adapter.load(spec, robot)


def build_inputs(recording: Recording) -> tuple[Kinematics, Inputs]:
    """
    Builds the robot's kinematics and the estimator inputs of a recording (sensors only).
    Returns:
        - the kinematics and the inputs
    """
    kinematics = Kinematics(recording.sensors.robot)
    return kinematics, prepare_inputs(recording.sensors, recording.spec, kinematics)


def yaw(R: np.ndarray) -> float:
    """
    Returns the ZYX yaw of a rotation matrix, rad.
    """
    return math.atan2(R[1, 0], R[0, 0])


def rotation_from_up_and_yaw(up_b: np.ndarray, psi: float) -> np.ndarray:
    r"""
    Returns R_WB = R_z(\psi) R_y(\vartheta) R_x(\varphi) whose body-frame up direction R_WB^\top e_z is up_b / |up_b|.
    Args:
        - up_b: the up direction in B (any length), shape (3,)
        - psi: yaw, rad
    Returns:
        - shape (3, 3)
    """
    u = up_b / np.linalg.norm(up_b)
    roll = math.atan2(u[1], u[2])
    pitch = math.atan2(-u[0], math.hypot(u[1], u[2]))
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(psi),
                              math.sin(psi))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


FRAMES = ("truth_at_start", "origin")


def initial_state(recording: Recording, inputs: Inputs, prior: PriorSpec,
                  frame: str = "truth_at_start") -> tuple[int, bloesch.State, np.ndarray]:
    """
    Returns the first sample of a run, its state and the covariance of the base and biases.
    Note: the tilt comes from the mean specific force with b_a = 0, so its error is the accelerometer bias error over g;
    the diagonal P_base leaves that correlation out.
    Args:
        - recording: the recording (its truth fixes the position and the yaw only, in the frame truth_at_start)
        - inputs: its inputs
        - prior: the prior's standard deviations
        - frame: truth_at_start (position and yaw the truth's at k0) or origin (both zero; start_transform maps the
          run to the world when there is a truth)
    Returns:
        - k0, the end of the still window
        - x0, its contacts at the kinematics of k0
        - P_base, covariance of (p, v, theta, b_a, b_w), shape (15, 15)
    """
    if frame not in FRAMES:
        raise ValueError(f"frame must be one of {FRAMES}, got {frame!r}")
    sw = still_window(recording.sensors, recording.spec)
    k0 = sw.end
    if frame == "origin":
        return (k0, *still_prior(sw.up_b, sw.gyro_mean, inputs.y[k0], prior))
    if recording.truth is None:
        raise ValueError("the frame truth_at_start needs the truth's position and yaw at k0; this recording has no "
                         "truth (use frame origin)")
    return (k0, *still_prior(sw.up_b, sw.gyro_mean, inputs.y[k0], prior, yaw(recording.truth.R_WB[k0]),
                             recording.truth.p[k0]))


def still_prior(up_b: np.ndarray, gyro_mean: np.ndarray, y0: np.ndarray, prior: PriorSpec, yaw_rad: float = 0.0,
                p0: np.ndarray | None = None) -> tuple[bloesch.State, np.ndarray]:
    """
    Returns a run's first state from its still window (the module's docstring) and the covariance of its base and
    biases.
    Args:
        - up_b: the mean scaled specific force over the still window, B, m/s^2, shape (3,)
        - gyro_mean: the mean rate over it, the gyro's bias, B, rad/s, shape (3,)
        - y0: the contact points at the first step's sample, B, m, shape (m, 3)
        - prior: the prior's standard deviations
        - yaw_rad, p0: the frame's yaw and origin (default: zero, the frame origin)
    Returns:
        - x0, its contacts at y0
        - P_base, covariance of (p, v, theta, b_a, b_w), shape (15, 15)
    """
    p0 = np.zeros(3) if p0 is None else np.array(p0, dtype=float)
    R0 = rotation_from_up_and_yaw(up_b, yaw_rad)
    x0 = bloesch.State(p=p0, v=np.zeros(3), R_WB=R0, feet=p0 + np.asarray(y0) @ R0.T, b_a=np.zeros(3),
                       b_w=np.array(gyro_mean, dtype=float))
    std = np.concatenate([np.full(3, prior.std_position_m), np.full(3, prior.std_velocity_mps),
                          np.full(3, prior.std_attitude_rad), np.full(3, prior.std_bias_acc_mps2),
                          np.full(3, prior.std_bias_gyro_radps)])
    return x0, np.diag(std**2)


def model_prior(family: str, x0: bloesch.State, P_base: np.ndarray, prior: PriorSpec,
                y0: np.ndarray) -> tuple[bloesch.State | hartley.State, np.ndarray]:
    """
    Returns a model's prior from the first state: Hartley's base and biases (hartley_prior), or Bloesch's with its
    contacts at y0 (ekf_prior).
    Args:
        - family: bloesch or hartley
        - x0, P_base: still_prior's
        - prior: the prior's values
        - y0: the contact points at the first step's sample, B, m, shape (m, 3)
    Returns:
        - the state and its covariance in the model's error coordinates
    """
    if family == "hartley":
        return hartley_prior(x0, P_base)
    if family != "bloesch":
        raise ValueError(f"family must be bloesch or hartley, got {family!r}")
    return x0, ekf_prior(P_base, prior, y0)


def ekf_prior(P_base: np.ndarray, prior: PriorSpec, y0: np.ndarray) -> np.ndarray:
    r"""
    Returns Bloesch's initial covariance: the base and biases as given, the contacts uncorrelated with a variance of at
    least foot_floor_factor max_i |y_i|^2 max \sigma_\theta^2, so that the prior holds no kinematics of the first
    sample, which the first update then uses ("prior without y_0").
    Args:
        - P_base: covariance of (p, v, theta, b_a, b_w), shape (15, 15)
        - prior: the prior values
        - y0: the contact points of the first sample in B, m, shape (m, 3)
    Returns:
        - P_0, shape (15 + 3m, 15 + 3m)
    """
    m = len(y0)
    variance = max(prior.foot_variance_m2, prior.foot_floor_factor * float(np.max(np.sum(np.square(y0), axis=1)))
                   * float(np.max(np.diag(P_base)[6:9])))
    P0 = np.zeros((bloesch.dim(m), bloesch.dim(m)))
    idx = bloesch.base_and_biases(m)
    P0[np.ix_(idx, idx)] = P_base
    P0[bloesch.feet(m), bloesch.feet(m)] = variance * np.eye(3 * m)
    return P0


def hartley_prior(x0: bloesch.State, P_base: np.ndarray) -> tuple[hartley.State, np.ndarray]:
    r"""
    Returns the invariant estimators' start: the base and the biases of x0 without contacts, and their covariance
    mapped to the left increment with the position's lever arm, M_15 P_base M_15^\top (never the diagonal copied).
    Args:
        - x0: the initial state
        - P_base: covariance of (p, v, theta, b_a, b_w), shape (15, 15)
    Returns:
        - the state without contacts
        - its covariance in the order (R, v, p, b_w, b_a), shape (15, 15)
    """
    x = hartley.State.from_bloesch(x0, ())
    return x, hartley.prior_covariance(x, P_base)


@dataclass
class Run:
    """
    A run from sample k0, one row per sample: the newest state
    in Bloesch's container (NaN for contacts not in a Hartley state), the diagonal of its covariance in Bloesch's error
    and the (v, theta) block, the innovations, each model's own covariance of its base and biases, for Hartley's model
    its native diagonal, and the inference's report.
    Everything is in the world frame when run_estimator is given the transform to it, else in the run's own frame.
    """

    k0: int
    p: np.ndarray  # shape (n, 3)
    v: np.ndarray  # shape (n, 3)
    R: np.ndarray  # shape (n, 3, 3)
    feet: np.ndarray  # shape (n, M, 3)
    b_a: np.ndarray  # shape (n, 3)
    b_w: np.ndarray  # shape (n, 3)
    P_diag: np.ndarray  # diagonal of P in Bloesch's error, shape (n, 15 + 3M)
    P_vth: np.ndarray  # covariance of (v, theta) in Bloesch's error, shape (n, 6, 6)
    nu: np.ndarray  # innovations, B, NaN where not used, shape (n, M, 3)
    S: np.ndarray  # their covariance blocks, shape (n, M, 3, 3)
    status: np.ndarray  # the inference's status per step, shape (n,)
    success: np.ndarray  # whether the inference stopped by its rule, shape (n,)
    iterations: np.ndarray  # solver iterations per step (0 for a filter), shape (n,)
    seconds: np.ndarray  # solver time per step (0 for a filter), s, shape (n,)
    step_seconds: np.ndarray  # time of the whole step, s, shape (n,)
    in_state: np.ndarray | None = None  # Hartley: contacts in the state, shape (n, M)
    columns: np.ndarray | None = None  # Hartley: each contact's column, -1 if absent, shape (n, M)
    # each model's own covariance of its base and biases, shape (n, 15, 15): Bloesch's (p, v, theta, b_a, b_w),
    # Hartley's native (R, v, p, b_w, b_a)
    P_base: np.ndarray | None = None
    P_slots: np.ndarray | None = None  # Hartley: native diagonal by robot contact, NaN if absent, shape (n, 15 + 3M)
    failure: dict | None = None  # a run that failed: the sample whose step raised and the error, its rows those before

    @staticmethod
    def empty(k0: int, n: int, contacts: int, native: bool) -> Run:
        """
        Allocates a run of n samples for a robot with M contacts; native adds Hartley's fields.
        """
        d = bloesch.dim(contacts)
        return Run(k0=k0, p=np.empty((n, 3)), v=np.empty((n, 3)), R=np.empty((n, 3, 3)),
                   feet=np.empty((n, contacts, 3)), b_a=np.empty((n, 3)), b_w=np.empty((n, 3)),
                   P_diag=np.empty((n, d)), P_vth=np.empty((n, 6, 6)), nu=np.full((n, contacts, 3), np.nan),
                   S=np.full((n, contacts, 3, 3), np.nan), status=np.empty(n, dtype="U32"),
                   success=np.empty(n, dtype=bool),
                   iterations=np.empty(n, dtype=int), seconds=np.empty(n), step_seconds=np.empty(n),
                   in_state=np.zeros((n, contacts), dtype=bool) if native else None,
                   columns=np.full((n, contacts), -1) if native else None,
                   P_base=np.empty((n, 15, 15)), P_slots=np.empty((n, d)) if native else None)

    def store_bloesch(self, j: int, x: bloesch.State, P: np.ndarray,
                      world: tuple[np.ndarray, np.ndarray] | None = None) -> None:
        """
        Writes row j from a state of Bloesch's model and its covariance.
        Args:
            - j: the row
            - x, P: the state and its covariance, in the run's own frame
            - world: the rotation and translation from the run's own frame to the world, or None to stay in the former
        """
        if world is not None:
            T = bloesch.frame_map(world[0], x.m)
            x, P = bloesch.in_frame(x, *world), T @ P @ T.T
        self.p[j], self.v[j], self.R[j], self.feet[j], self.b_a[j], self.b_w[j] = x.p, x.v, x.R_WB, x.feet, x.b_a, x.b_w
        self.P_diag[j] = np.diag(P)
        self.P_vth[j] = P[3:9, 3:9]
        base = bloesch.base_and_biases(x.m)
        self.P_base[j] = P[np.ix_(base, base)]

    def store_hartley(self, j: int, x: hartley.State, P: np.ndarray, origin: np.ndarray,
                      world: tuple[np.ndarray, np.ndarray] | None = None) -> None:
        """
        Writes row j from a state of Hartley's model and the covariance of its invariant error, both in the working
        frame whose origin in the run's own frame is given: Bloesch's covariance N P N^T at the working-frame state (a
        translation does not change it, and there no lever arm enters), the native fields moved by the frame's adjoint.
        Args:
            - j: the row
            - x, P: the state and the covariance of its invariant error, in the working frame
            - origin: the working frame's origin in the run's own frame, m, shape (3,)
            - world: the rotation and translation from the run's own frame to the world, or None to stay in the former
        """
        contacts, m = self.feet.shape[1], x.m
        N = hartley.N_matrix(x, contacts)
        P_B = N @ P @ N.T
        if np.any(origin):
            T = hartley.adjoint_translation(origin, m)
            x, P = hartley.translate(x, origin), T @ P @ T.T
        if world is not None:
            T = hartley.frame_map(*world, m)
            x, P = hartley.in_frame(x, *world), T @ P @ T.T
            T = bloesch.frame_map(world[0], contacts)
            P_B = T @ P_B @ T.T
        xs = x.to_bloesch(contacts)
        self.p[j], self.v[j], self.R[j], self.feet[j], self.b_a[j], self.b_w[j] = (xs.p, xs.v, xs.R_WB, xs.feet,
                                                                                    xs.b_a, xs.b_w)
        d = np.diag(P_B).copy()
        slots = np.concatenate([np.diag(P)[: hartley.BASE], np.full(3 * contacts, np.nan),
                                np.diag(P)[hartley.BASE + 3 * m :]])
        for leg in range(contacts):
            if leg in x.legs:
                c = x.column(leg)
                self.columns[j, leg] = c
                slots[hartley.BASE + 3 * leg : hartley.BASE + 3 + 3 * leg] = np.diag(P)[hartley.foot(c)]
            else:
                d[bloesch.foot(leg)] = np.nan
        self.in_state[j] = self.columns[j] >= 0
        self.P_diag[j], self.P_vth[j], self.P_slots[j] = d, P_B[3:9, 3:9], slots
        base = hartley.base_index(m)
        self.P_base[j] = P[np.ix_(base, base)]

    def store_step(self, j: int, estimator: Estimator, report: StepReport,
                   world: tuple[np.ndarray, np.ndarray] | None = None) -> None:
        """
        Writes row j from an estimator after its step: its working-frame estimate and its report.
        Args:
            - j: the row
            - estimator: an estimator (estimators/protocol.py)
            - report: the step's report
            - world: the rotation and translation from the run's own frame to the world, or None to stay in the former
        """
        x, P, origin = estimator.working()
        if self.in_state is None:
            self.store_bloesch(j, x, P, world)
        else:
            self.store_hartley(j, x, P, origin, world)
        if report.nu is not None:
            self.nu[j], self.S[j] = report.nu, report.S
        self.status[j], self.success[j], self.iterations[j] = report.status, report.success, report.iterations
        self.seconds[j], self.step_seconds[j] = report.solve_seconds, report.step_seconds

    def truncated(self, n: int, k: int, error: BaseException) -> Run:
        """
        Returns the run's first n rows, with the failure of the step at sample k.
        """
        def head(x: np.ndarray | None) -> np.ndarray | None:
            return None if x is None else x[:n]

        rows = {name: head(getattr(self, name)) for name in ESTIMATE_FIELDS + REPORT_FIELDS}
        return replace(self, **rows, failure={"k": int(k), "rows": int(n), "error": f"{type(error).__name__}: {error}"})

    def arrays(self) -> dict[str, np.ndarray]:
        """
        Returns the run as named arrays, the fields that are set. A window estimator has no innovations. in_state tells
        the family.
        """
        out = {"k0": np.asarray(self.k0)}
        for name in ESTIMATE_FIELDS + REPORT_FIELDS:
            value = getattr(self, name)
            if value is not None and not (name in ("nu", "S") and np.all(np.isnan(value))):
                out[name] = value
        return out


ESTIMATE_FIELDS = ("p", "v", "R", "feet", "b_a", "b_w", "P_diag", "P_vth", "nu", "S", "in_state", "columns", "P_base",
                   "P_slots")
REPORT_FIELDS = ("status", "success", "iterations", "seconds", "step_seconds")


def run_estimator(estimator: Estimator, inputs: Inputs, x0: bloesch.State | hartley.State, P0: np.ndarray, k0: int,
                  k1: int | None = None, world: tuple[np.ndarray, np.ndarray] | None = None,
                  keep_failure: bool = False) -> Run:
    """
    Runs an estimator from sample k0 to k1: started with the prior at k0, then stepped at every sample.
    Args:
        - estimator: an estimator (estimators/protocol.py)
        - inputs: the inputs
        - x0, P0: the prior at k0, in the estimator's model
        - k0: first sample
        - k1: last sample, inclusive (default: the end of the inputs)
        - world: the rotation and translation from the prior's frame to the world (start_transform), or None to store
          the run in the prior's frame
        - keep_failure: a step that raises ends the run there, its rows before it kept with the failure (Run.failure),
          instead of raising
    Returns:
        - the run
    """
    k1 = inputs.steps - 1 if k1 is None else k1
    run = Run.empty(k0, k1 - k0 + 1, len(inputs.contacts), isinstance(x0, hartley.State))
    estimator.start(x0, P0)
    for j, k in enumerate(range(k0, k1 + 1)):
        try:
            report = estimator.step(inputs.step(k, k0))
        except Exception as error:  # any estimator's: a failed run is recorded to its last step, never dropped
            if not keep_failure:
                raise
            return run.truncated(j, k, error)
        run.store_step(j, estimator, report, world)
    return run


def start_transform(recording: Recording, k0: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns the rotation about gravity and the translation that take a run in the frame origin to the world: the
    truth's yaw and position at k0.
    Returns:
        - R_z, shape (3, 3)
        - t, m, shape (3,)
    """
    psi = yaw(recording.truth.R_WB[k0])
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), recording.truth.p[k0].copy()


SOLVERS = ("none", "reference_gn", "fatrop", "acados", "gn")
PLAIN = "plain"  # the variant that changes nothing: a run's name has no suffix for it


@dataclass(frozen=True)
class RunConfig:
    """
    One run (configs/runs.yaml): the dataset, the robot it is read through, the estimator's settings
    (configs/estimators/*.yaml with the run's overrides applied), the window solver, the initial frame, the robot's
    settings it changes and where its noise values come from.
    """

    path: str  # where the run is defined, for messages
    name: str  # <dataset>_<estimator>[_<solver>][_<variant>]
    dataset: str
    estimator: str
    settings: dict  # the estimator file's keys, overrides applied
    overrides: tuple[str, ...]  # the keys the run overrides
    solver: str  # none for a filter
    frame: str
    robot: str | None = None  # the robot it is read through (default: the dataset's)
    robot_settings: dict = field(default_factory=dict)  # of the robot's settings (data/dataset.py apply_overrides)
    noise: str = "calibrated"  # data/dataset.py NOISE_SOURCES


def make_run(path: str, name: str, dataset: str, estimator: str, solver: str, frame: str,
             estimator_overrides: Mapping | None = None, robot: str | None = None,
             robot_settings: Mapping | None = None, noise: str = "calibrated") -> RunConfig:
    """
    Builds one run strictly: an estimator override must name a key the estimator file has and have its type.
    Args:
        - path: where the run is defined, for messages
        - name: the run's name
        - dataset, estimator, solver, frame: RunConfig's
        - estimator_overrides: of the estimator file's keys
        - robot: the robot the log is read through (default: the dataset's)
        - robot_settings: of the robot's settings
        - noise: calibrated or hand_tuned
    Returns:
        - the run
    """
    from legged_estimation.config import load_yaml
    from legged_estimation.paths import CONFIGS

    if solver not in SOLVERS:
        raise ValueError(f"{path}: solver {solver!r} is not one of {SOLVERS}")
    if frame not in FRAMES:
        raise ValueError(f"{path}: frame {frame!r} is not one of {FRAMES}")
    if noise not in NOISE_SOURCES:
        raise ValueError(f"{path}: noise {noise!r} is not one of {NOISE_SOURCES}")
    settings = dict(load_yaml(CONFIGS / "estimators" / f"{estimator}.yaml"))
    overrides = dict(estimator_overrides or {})
    for key, value in overrides.items():
        if key not in settings:
            raise ValueError(f"{path}: override {key!r} is not a setting of {estimator}")
        if type(value) is not type(settings[key]):
            raise ValueError(f"{path}: override {key!r} must be a {type(settings[key]).__name__} like the setting in "
                             f"configs/estimators/{estimator}.yaml, got {value!r}")
        settings[key] = value
    return RunConfig(path, name, dataset, estimator, settings, tuple(overrides), solver, frame, robot,
                     dict(robot_settings or {}), noise)


def _variant(r: Reader) -> dict:
    out = {"estimator_overrides": dict(r.raw("estimator")) if "estimator" in r.keys() else {},
           "robot_settings": dict(r.raw("settings")) if "settings" in r.keys() else {},
           "robot": r.str("robot") if "robot" in r.keys() else None,
           "noise": r.str("noise", NOISE_SOURCES) if "noise" in r.keys() else "calibrated"}
    r.done()
    return out


def load_runs(path: Path | None = None, datasets_dir: Path | None = None) -> dict[str, RunConfig]:
    """
    Reads the run matrix strictly: each group's datasets (a pattern matches the dataset directories) times its
    estimators, solvers and variants, one run each, named <dataset>_<estimator>[_<solver>][_<variant>] (no solver for
    a filter, no variant for plain).
    Args:
        - path: the matrix (default: configs/runs.yaml)
        - datasets_dir: where the patterns are matched (default: datasets/)
    Returns:
        - the runs by name, in the matrix's order
    """
    from legged_estimation.config import Reader, load_yaml
    from legged_estimation.paths import CONFIGS, DATASETS, ROBOTS

    path = CONFIGS / "runs.yaml" if path is None else Path(path)
    datasets_dir = DATASETS if datasets_dir is None else Path(datasets_dir)
    where = str(path)
    r = Reader(load_yaml(path), where)
    v = r.section("variants")
    variants = {PLAIN: _variant(Reader({}, f"{where}.variants.{PLAIN}"))}
    for key in v.keys():
        if key == PLAIN:
            raise ValueError(f"{v.where}: {PLAIN} is the run without a variant and is not defined")
        variants[key] = _variant(v.section(key))
    v.done()
    known = sorted(p.parent.name for p in datasets_dir.glob("*/dataset.yaml"))
    runs: dict[str, RunConfig] = {}
    for i, g in enumerate(r.items("groups")):
        optional = g.bool("optional") if "optional" in g.keys() else False
        datasets = []
        for pattern in g.strs("datasets"):
            matched = fnmatch.filter(known, pattern)
            if not matched and not optional:
                raise ValueError(f"{g.where}: no dataset matches {pattern!r}")
            datasets += [d for d in matched if d not in datasets]
        frame, estimators, solvers, names = g.str("frame", FRAMES), g.strs("estimators"), g.strs("solvers"), \
            g.strs("variants")
        g.done()
        for d in datasets:
            for e in estimators:
                for s in solvers:
                    for name in names:
                        if name not in variants:
                            raise ValueError(f"{where}.groups[{i}]: no variant {name!r}, only {sorted(variants)}")
                        robot_override = variants[name]["robot"]
                        if optional and robot_override is not None and not (ROBOTS / robot_override / "robot.yaml"
                                                                            ).is_file():
                            continue
                        run = "_".join([d, e] + ([s] if s != "none" else []) + ([name] if name != PLAIN else []))
                        if run in runs:
                            raise ValueError(f"{where}.groups[{i}]: run {run} is defined twice")
                        runs[run] = make_run(f"{where} run {run}", run, d, e, s, frame, **variants[name])
    r.done()
    return runs


def load_run(name: str, path: Path | None = None) -> RunConfig:
    """
    Returns one run of the matrix by name.
    """
    runs = load_runs(path)
    if name not in runs:
        raise ValueError(f"no run {name!r} in {path or 'configs/runs.yaml'} (scripts/run.py --list)")
    return runs[name]


def run_values(config: RunConfig) -> EstimationValues:
    """
    Returns a run's noise values and prior: its robot's (robots/<robot>/estimation.yaml), for its estimator's model,
    from its noise source.
    """
    robot = config.robot or load_dataset_spec(config.dataset).robot
    return load_estimation(robot, config.settings["family"], config.noise)


def build_estimator(config: RunConfig, values: EstimationValues) -> Estimator:
    """
    Returns the estimator a run configuration names, with its noise values (run_values).
    Args:
        - config: the configuration
        - values: the noise values
    """
    where = f"{config.path} on configs/estimators/{config.estimator}.yaml"
    return _estimator(config.settings, config.solver, config.estimator, where, values)


def make_estimator(estimator: str, solver: str, values: EstimationValues,
                   overrides: Mapping | None = None) -> Estimator:
    """
    Returns an estimator file's estimator on a solver with a robot's noise values, outside the run matrix (online.py).
    Args:
        - estimator: configs/estimators/<estimator>.yaml
        - solver: none for a filter; reference_gn, fatrop, acados or gn for a window
        - values: the noise values and the prior (data/dataset.py load_estimation)
        - overrides: of the estimator file's keys, as a run's
    Returns:
        - the estimator
    """
    where = f"configs/estimators/{estimator}.yaml"
    return build_estimator(make_run(where, estimator, "", estimator, solver, "origin", overrides), values)


def _fatrop_settings(section: Reader, family: str) -> dict:
    """
    Reads a Fatrop block of an estimator file strictly. Hartley's window has none: its outer loop stops by the
    estimator's policy.
    """
    if family == "hartley":
        if "fatrop" in section.keys():
            raise ValueError("Hartley's window has no solver.fatrop: its outer loop stops by the estimator's policy")
        return {}
    s = section.section("fatrop")
    out = {"tolerance": s.float("tolerance", positive=True), "max_iter": s.int("max_iter", minimum=1)}
    s.done()
    return out


def _acados_settings(section: Reader, family: str) -> dict:
    """
    Reads an acados block of an estimator file strictly. Hartley's window has none: its outer loop stops by the
    estimator's policy.
    """
    if family == "hartley":
        if "acados" in section.keys():
            raise ValueError("Hartley's window has no solver.acados: its outer loop stops by the estimator's policy")
        return {}
    s = section.section("acados")
    out = {"tolerance": s.float("tolerance", positive=True), "max_steps": s.int("max_steps", minimum=1)}
    s.done()
    return out


def _solver(section: Reader | None, solver_name: str, family: str, policy_name: str,
            where: str) -> tuple[object, object]:
    from legged_estimation.config import Reader
    from legged_estimation.inference.registry import solver_and_options

    readers = {"fatrop": _fatrop_settings, "acados": _acados_settings}
    section = Reader({}, f"{where} solver") if section is None else section
    try:
        unknown = sorted(set(section.keys()) - set(readers))
        if unknown:
            raise ValueError(f"solver has no back-end {unknown}, only {sorted(readers)}")
        settings = readers[solver_name](section, family) if solver_name in readers else None
        return solver_and_options(solver_name, family, load_policy(policy_name), settings)
    except ValueError as refused:
        raise ValueError(f"{where}: {refused}") from refused


def _check_for_acados(horizon: int, family: str, settings_file: dict, where: str) -> None:
    """
    Refuses at read time what the generated solvers cannot hold, which would otherwise fail once the run has started: a
    horizon longer than the generated code; on Hartley's model a policy that needs a cost.
    """
    from legged_estimation.inference.acados.stages import STAGES
    from legged_estimation.inference.policies import BloeschGN

    if horizon > STAGES:
        raise ValueError(f"{where}: horizon {horizon} is longer than the {STAGES} intervals of acados's generated code")
    if family == "bloesch":
        return
    if isinstance(load_policy(settings_file.get("policy")), BloeschGN):
        raise ValueError(f"{where}: Hartley's window has no cost: policy {settings_file.get('policy')!r} cannot "
                         "backtrack")


def _gn_session(settings: WindowSettings, family: str, r: Reader, policy: Converged | P3 | BloeschGN | Fixed,
                values: EstimationValues, where: str) -> BloeschSession | HartleySession:
    """
    Returns the estimator on the custom kernel: the session is the main loop itself (estimators/gn_session.py). Refuses
    what the kernel does not hold, naming the run file, before the first sample.
    """
    from legged_estimation.estimators.gn_session import BloeschSession, HartleySession
    from legged_estimation.inference.gn import policy_fields
    from legged_estimation.inference.policies import BloeschGN

    try:
        policy_fields(policy)
    except ValueError as too_long:
        raise ValueError(f"{where}: {too_long}") from too_long
    if family == "hartley" and isinstance(policy, BloeschGN):
        raise ValueError(f"{where}: Hartley's window has no cost: a BloeschGN policy cannot backtrack")
    if family == "bloesch":
        return BloeschSession(settings, values.imu, values.slip, values.kinematics, policy)
    return HartleySession(settings, r.float("recentre_radius_m", positive=True), values.imu, values.slip,
                          values.kinematics, policy)


def _estimator(settings_file: dict, solver_name: str, name: str, where: str, values: EstimationValues) -> Estimator:
    from legged_estimation.config import Reader

    r = Reader(settings_file, where)
    family, method = r.str("family", ("bloesch", "hartley")), r.str("method", ("ekf", "inekf", "mhe"))
    if method == "mhe":
        from legged_estimation.estimators.moving_horizon import WindowSettings

        settings = WindowSettings(r.int("horizon", minimum=0))
        section = r.section("solver") if "solver" in r.keys() else None
        solver, options = _solver(section, solver_name, family, r.str("policy"), where)
        if solver_name == "acados":
            _check_for_acados(settings.horizon, family, settings_file, where)
        if solver_name == "gn":
            out = _gn_session(settings, family, r, options.policy, values, where)
        elif family == "bloesch":
            from legged_estimation.estimators.bloesch_mhe import bloesch_mhe

            out = bloesch_mhe(settings, values.imu, values.slip, values.kinematics, solver, options)
        else:
            from legged_estimation.estimators.hartley_inmhe import hartley_inmhe

            out = hartley_inmhe(settings, r.float("recentre_radius_m", positive=True), values.imu, values.slip,
                                values.kinematics, solver, options)
    else:
        if solver_name != "none":
            raise ValueError(f"{where}: {name} is a filter, solver must be none, got {solver_name!r}")
        if (family, method) == ("bloesch", "ekf"):
            from legged_estimation.estimators.bloesch_ekf import BloeschEKF, EkfSettings

            out = BloeschEKF(EkfSettings(values.imu, values.slip, values.kinematics))
        elif (family, method) == ("hartley", "inekf"):
            from legged_estimation.estimators.hartley_inekf import HartleyInEKF, InekfSettings

            out = HartleyInEKF(InekfSettings(r.float("recentre_radius_m", positive=True), values.imu, values.slip,
                                             values.kinematics))
        else:
            raise ValueError(f"{where}: no estimator {family} {method}")
    r.done()
    return out


def resolved_solver(config: RunConfig) -> dict:
    """
    Returns what a run's solver resolves to, for its provenance: the registry's choice is not in the artifact's key.
    Args:
        - config: the configuration
    Returns:
        - the solver's class and its options, empty for a filter
    """
    if config.settings["method"] != "mhe":
        return {}
    from legged_estimation.config import Reader

    where = f"{config.path} on configs/estimators/{config.estimator}.yaml"
    r = Reader(config.settings, where)
    family = r.str("family")
    section = r.section("solver") if "solver" in r.keys() else None
    solver, options = _solver(section, config.solver, family, r.str("policy"), where)
    # on the custom kernel the session is the main loop, and the window solver holds only one window at a time
    name = {"hartley": "HartleySession", "bloesch": "BloeschSession"}[family] if config.solver == "gn" else None
    return {"solver_class": name or type(solver).__name__, "options": asdict(options)}


def load_policy(name: str) -> Converged | P3 | BloeschGN | Fixed:
    """
    Reads a stopping policy from configs/estimators/policies.yaml.
    Args:
        - name: its name
    Returns:
        - the policy (inference/policies.py)
    """
    from legged_estimation.config import Reader, load_yaml
    from legged_estimation.inference.policies import P3, BloeschGN, Converged, Fixed
    from legged_estimation.paths import CONFIGS

    r = Reader(load_yaml(CONFIGS / "estimators" / "policies.yaml"), "configs/estimators/policies.yaml")
    if name not in r.keys():
        raise ValueError(f"no stopping policy {name!r} in configs/estimators/policies.yaml, only {r.keys()}")
    s = r.section(name)
    kind = s.str("kind", ("converged", "p3", "bloesch", "fixed"))
    if kind == "converged":
        out = Converged(s.float("tol", positive=True), s.float("floor", positive=True), s.int("max_steps", minimum=1),
                        s.bool("first_step_on_failure"), s.float("settled", positive=True))
    elif kind == "p3":
        out = P3(s.float("tau", positive=True), s.int("min_steps", minimum=1), s.int("max_steps", minimum=1),
                 s.float("floor", positive=True), s.float("settled", positive=True))
    elif kind == "bloesch":
        out = BloeschGN(s.float("tol", positive=True), s.float("floor", positive=True), s.int("max_steps", minimum=1),
                        s.float("backtrack_floor", positive=True), s.float("shrink", positive=True),
                        s.float("armijo", positive=True), s.int("max_halvings", minimum=1))
    else:
        out = Fixed(s.int("k", minimum=1))
    s.done()
    return out


def initial_estimate(config: RunConfig, recording: Recording, inputs: Inputs,
                     values: EstimationValues) -> tuple[int, object, np.ndarray]:
    """
    Returns a run's first sample and its prior in the estimator's model.
    Returns:
        - k0, the end of the still window
        - x0: the prior mean
        - P0: its covariance in the model's error coordinates
    """
    k0, x0, P_base = initial_state(recording, inputs, values.prior, config.frame)
    return (k0, *model_prior(config.settings["family"], x0, P_base, values.prior, inputs.y[k0]))


def run_config(config: RunConfig, recording: Recording | None = None, k1: int | None = None,
               wrap_solver: Callable[[WindowSolver], WindowSolver] | None = None,
               keep_failure: bool = False) -> tuple[Run, Recording, Inputs]:
    """
    Runs a configuration over its dataset from the end of the still window. A run in the frame origin is mapped to the
    world by the truth's start transform when the recording has a truth, and stays in its own frame when it has none.
    Args:
        - config: the configuration
        - recording: the recording, if already read
        - k1: last sample, inclusive (default: the end of the log)
        - wrap_solver: what a window estimator's solver is replaced by, given that solver (a recorder of its windows)
        - keep_failure: a step that raises ends the run there (run_estimator)
    Returns:
        - the run, the recording and its inputs
    """
    if wrap_solver is not None and config.settings["method"] != "mhe":
        raise ValueError(f"{config.path}: a {config.settings['method']} has no window solver to record")
    if wrap_solver is not None and config.solver == "gn":
        raise ValueError(f"{config.path}: the custom kernel's session holds its windows in C++: it has no window "
                         "solver to record")
    if recording is None:
        recording = load_recording(config.dataset, config.robot, config.robot_settings)
    inputs = build_inputs(recording)[1]
    values = run_values(config)
    estimator = build_estimator(config, values)
    if wrap_solver is not None:
        estimator.solver = wrap_solver(estimator.solver)
    k0, x0, P0 = initial_estimate(config, recording, inputs, values)
    world = start_transform(recording, k0) if config.frame == "origin" and recording.truth is not None else None
    return run_estimator(estimator, inputs, x0, P0, k0, k1, world, keep_failure), recording, inputs


def score(run: Run, recording: Recording, inputs: Inputs) -> tuple[dict, dict]:
    """
    Scores a run in the world frame against its recording's truth.
    Returns:
        - every segment's metrics (evaluation/metrics.py evaluate)
        - the headline numbers (summarize)
    """
    if recording.truth is None:
        raise ValueError("this recording has no truth to score against")
    traj = Trajectory.from_arrays(run.arrays())
    spec, dt = recording.spec.evaluation, recording.sensors.dt
    numbers = summarize(traj, recording.truth, spec, dt, inputs.stance)
    return (evaluate(traj, recording.truth, spec, dt, inputs.stance),
            {**numbers, **solver_numbers(run.seconds, run.iterations, run.status, run.success)})
