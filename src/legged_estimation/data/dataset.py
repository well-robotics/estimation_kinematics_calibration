r"""
A robot's settings and a dataset as the estimators read them. robots/<robot>/robot.yaml holds, beside the description
(robot/description.py), what belongs to the robot: how its IMU is timed and scaled, its contact front end, its cycle and
its start-up; robots/<robot>/estimation.yaml its noise densities, per model, and its prior. datasets/<name>/dataset.yaml
holds what belongs to one log: its store, its still window, its evaluation and what of the robot's settings that unit
had otherwise (overrides: an IMU mounted at another angle, say). load_dataset_spec merges the two, for the dataset's
robot or another one that reads the same store (the 23-DoF description on a 29-DoF log).

Times are in seconds, so a value keeps its meaning at another sample rate; steps() converts one to samples and refuses
a time that is not a whole number of samples:

    k = round(t / dt)
    |t / dt - k| <= 1e-9

The bound is absolute: the rounding of t / dt stays below it up to about 1e7 samples (4.7e-10 at 5e6).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from legged_estimation.config import Reader, load_yaml
from legged_estimation.models.sensors import ImuNoise, KinematicNoise, SlipNoise
from legged_estimation.paths import DATASETS, ROBOTS

# which raw IMU sample interval k holds: the one nearest its middle once the lag is removed, or the reading of t_k, for
# an IMU read with the joints (lag 0; data/preprocessing.py hold_offset)
HOLD_RULES = ("nearest_to_midpoint", "interval_start")
# the contact front end's normal force: along the specific force, along it low-passed at the observer's gain, or along
# B's z axis (data/frontend.py)
FRONTEND_NORMALS = ("specific_force", "specific_force_low_passed", "body_z")
FRONTEND_FORCES = ("enter_n", "leave_n", "probability_center_n", "probability_scale_n")  # the front end's, N
LOAD_SHARES = ("enter", "leave", "probability_center", "probability_scale")  # the same, as shares of the still load
ACCEL_SCALES = ("still_window", "none")
FAMILIES = ("bloesch", "hartley")
NOISE_SOURCES = ("calibrated", "hand_tuned")


@dataclass(frozen=True)
class ImuSpec:
    """
    How the IMU readings are timed and scaled; they are in the robot's B (robot.yaml imu_frame).
    """

    lag_s: float  # the IMU's lag behind the joint clock, s
    hold: str  # which raw sample an interval holds: nearest_to_midpoint or interval_start
    accel_scale: str  # still_window (g / |mean| over the still window) or none
    mounting_rpy_rad: tuple[float, float, float]  # this unit's IMU rotated from the description's B, rad (URDF rpy)


@dataclass(frozen=True)
class FrontendSpec:
    """
    The contact front end on the joints and the IMU (data/frontend.py; docs/contact.md): the momentum observer's gain on
    the model with each joint's armature, the normal force's direction, the hysteresis on it, and the probability of
    contact that sets each interval's slip density. Its forces are in newtons, or shares of the still window's load per
    contact (load_shares), which a run measures at its start and its forces then are (data/frontend.py at_load).
    """

    gain_per_s: float  # the momentum observer's gain K, 1/s (a cut-off of K / 2 pi)
    armature_kgm2: dict[str, float]  # each joint's armature by its name, kg m^2
    normal: str  # FRONTEND_NORMALS
    enter_n: float  # a contact's flag enters stance at or above this normal force, N (NaN with load_shares)
    leave_n: float  # and leaves it at the first sample below this one, N, at most enter_n (NaN with load_shares)
    enter_after_s: float  # how long the force must stay at or above enter_n before stance starts, s
    probability_center_n: float  # the normal force at which the probability of contact is 1/2, N (NaN with shares)
    probability_scale_n: float  # the logistic's scale, N (NaN with load_shares)
    probability_floor: float  # epsilon in the slip density's 1 / (p + epsilon)
    # the four forces (LOAD_SHARES) as shares of the still window's load per contact, or None for the newtons above
    load_shares: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class RobotSettings:
    """
    What belongs to the robot beside its description (robots/<robot>/robot.yaml imu, frontend, clock, startup, online).
    """

    imu: ImuSpec
    frontend: FrontendSpec
    startup_still_s: float  # how long the robot stands still at the start of a run: the still window's length, s
    dt_s: float  # the controller's cycle, the estimators' nominal interval, s
    online: tuple[str, str]  # the estimator that runs on the robot and its solver (online.py's default)


@dataclass(frozen=True)
class EvaluationSpec:
    """
    The evaluation's constants for this dataset.
    """

    timeline_s: dict[str, tuple[float, float]]  # named segments, [start, end) in s
    truth_velocity_std_mps: float
    truth_attitude_std_deg: float
    drift_window_s: float
    drift_min_distance_m: float
    yaw_align_s: float
    tilt_offset_s: float
    tilt_two_offset_every_s: float
    tilt_nees_two_offset_every_s: float
    first_part_s: float
    bias_settle_s: float
    results_segment: str  # the segment the headline numbers come from


@dataclass(frozen=True)
class DatasetSpec:
    """
    One dataset directory, with the settings of the robot it is read through merged in.
    """

    name: str
    version: int
    directory: Path
    robot: str  # the robot it is read through: the dataset's own or an override
    adapter: str
    store: str
    imu: ImuSpec
    still_window_s: tuple[float, float]  # the log's still window, s; a run's is at most startup_still_s of it
    frontend: FrontendSpec
    startup_still_s: float
    dt_s: float  # the robot's cycle, which the log's dt must be
    evaluation: EvaluationSpec


@dataclass(frozen=True)
class PriorSpec:
    """
    The initial prior's standard deviations, and Bloesch's foot variance rule.
    """

    std_position_m: float
    std_velocity_mps: float
    std_attitude_rad: float
    std_bias_acc_mps2: float
    std_bias_gyro_radps: float
    foot_variance_m2: float
    foot_floor_factor: float


@dataclass(frozen=True)
class EstimationValues:
    """
    The noise and prior values an estimator reads for one robot and one model.
    """

    imu: ImuNoise
    slip: SlipNoise
    kinematics: KinematicNoise
    prior: PriorSpec


LFS_POINTER = b"version https://git-lfs.github.com/spec/"


def is_lfs_pointer(path: Path) -> bool:
    """
    Whether a file is a Git LFS pointer instead of its content (a clone without git lfs pull).
    Args:
        - path: the file
    Returns:
        - True for a pointer
    """
    with open(path, "rb") as f:
        return f.read(len(LFS_POINTER)) == LFS_POINTER


def steps(t_s: float, dt: float, what: str) -> int:
    """
    Converts a time to a whole number of samples.
    Args:
        - t_s: time, s
        - dt: sample interval, s
        - what: what the time is, for the message
    Returns:
        - round(t_s / dt)
    """
    x = t_s / dt
    k = round(x)
    if abs(x - k) > 1e-9:
        raise ValueError(f"{what}: {t_s} s is not a whole number of {dt} s samples ({x})")
    return int(k)


def _imu(r: Reader, base: ImuSpec | None = None) -> ImuSpec:
    """
    Reads an imu section, every key, or those it holds on top of base.
    """
    def get(key: str, read: Callable[[], object]) -> object:
        return read() if base is None or key in r.keys() else getattr(base, key)

    rpy = get("mounting_rpy_rad", lambda: tuple(float(v) for v in r.floats("mounting_rpy_rad", (3,))))
    out = ImuSpec(lag_s=get("lag_s", lambda: r.float("lag_s")), hold=get("hold", lambda: r.str("hold", HOLD_RULES)),
                  accel_scale=get("accel_scale", lambda: r.str("accel_scale", ACCEL_SCALES)), mounting_rpy_rad=rpy)
    r.done()
    return out


def _frontend(r: Reader, base: FrontendSpec | None = None) -> FrontendSpec:
    """
    Reads a frontend section, every key, or those it holds on top of base.
    """
    def get(key: str, read: Callable[[], object]) -> object:
        return read() if base is None or key in r.keys() else getattr(base, key)

    def armature() -> dict[str, float]:
        a = r.section("armature_kgm2")
        out = {joint: a.float(joint) for joint in a.keys()}
        a.done()
        return out

    newtons = [key for key in FRONTEND_FORCES if key in r.keys()]
    if "load_shares" in r.keys():  # the forces as shares of the still load, in place of any in newtons
        if newtons:
            raise ValueError(f"{r.where}: the forces in newtons {newtons} or as load_shares, not both")
        s = r.section("load_shares")
        shares = tuple(s.float(key, positive=True) for key in LOAD_SHARES)
        s.done()
        forces = dict.fromkeys(FRONTEND_FORCES, float("nan"))
    elif base is None or newtons or base.load_shares is None:
        if base is not None and base.load_shares is not None and len(newtons) < len(FRONTEND_FORCES):
            raise ValueError(f"{r.where}: forces in newtons in place of load_shares are all four of {FRONTEND_FORCES}")
        forces = {key: get(key, lambda key=key: r.float(key, positive=key == "probability_scale_n"))
                  for key in FRONTEND_FORCES}
        shares = None
    else:  # the base's shares
        forces, shares = {key: getattr(base, key) for key in FRONTEND_FORCES}, base.load_shares
    out = FrontendSpec(gain_per_s=get("gain_per_s", lambda: r.float("gain_per_s", positive=True)),
                       armature_kgm2=get("armature_kgm2", armature),
                       normal=get("normal", lambda: r.str("normal", FRONTEND_NORMALS)),
                       enter_after_s=get("enter_after_s", lambda: r.float("enter_after_s")),
                       probability_floor=get("probability_floor", lambda: r.float("probability_floor", positive=True)),
                       load_shares=shares, **forces)
    r.done()
    if any(value < 0.0 for value in out.armature_kgm2.values()):
        raise ValueError(f"{r.where}.armature_kgm2: an armature is at least 0, got {out.armature_kgm2}")
    if shares is not None and not shares[0] >= shares[1]:
        raise ValueError(f"{r.where}.load_shares: enter must be at least leave, got {shares[0]} and {shares[1]}")
    if shares is None and not out.enter_n >= out.leave_n:
        raise ValueError(f"{r.where}: enter_n must be at least leave_n, got {out.enter_n} and {out.leave_n}")
    if out.enter_after_s < 0.0:
        raise ValueError(f"{r.where}.enter_after_s must be at least 0, got {out.enter_after_s}")
    return out


def load_robot_settings(name: str, robots_dir: Path = ROBOTS) -> RobotSettings:
    """
    Reads the settings of robots/<name>/robot.yaml strictly, its description left to robot/description.py.
    Args:
        - name: the robot
        - robots_dir: the robots directory
    Returns:
        - the settings
    """
    r = Reader(load_yaml(Path(robots_dir) / name / "robot.yaml"), f"robots/{name}/robot.yaml")
    imu, frontend = _imu(r.section("imu")), _frontend(r.section("frontend"))
    s = r.section("startup")
    still = s.float("still_s", positive=True)
    s.done()
    c = r.section("clock")
    dt = c.float("dt_s", positive=True)
    c.done()
    o = r.section("online")
    online = (o.str("estimator", ("bloesch_ekf", "hartley_inekf", "bloesch_mhe", "hartley_inmhe")), o.str("solver"))
    o.done()
    return RobotSettings(imu, frontend, still, dt, online)


def apply_overrides(settings: RobotSettings, overrides: Mapping, where: str) -> RobotSettings:
    """
    Returns a robot's settings with some of them changed: imu and frontend by key, startup_still_s.
    Args:
        - settings: the robot's
        - overrides: {imu: {...}, frontend: {...}, startup_still_s: s}, any of them
        - where: their source, for messages
    """
    r = Reader(overrides, where)
    imu = _imu(r.section("imu"), settings.imu) if "imu" in r.keys() else settings.imu
    frontend = _frontend(r.section("frontend"), settings.frontend) if "frontend" in r.keys() else settings.frontend
    still = r.float("startup_still_s", positive=True) if "startup_still_s" in r.keys() else settings.startup_still_s
    r.done()
    return RobotSettings(imu, frontend, still, settings.dt_s, settings.online)


def load_dataset_spec(name: str, datasets_dir: Path = DATASETS, robot: str | None = None,
                      overrides: Mapping | None = None) -> DatasetSpec:
    """
    Reads datasets/<name>/dataset.yaml strictly and merges the robot's settings in, with the dataset's overrides and
    then the caller's.
    Args:
        - name: the dataset's directory name
        - datasets_dir: the datasets directory
        - robot: the robot to read it through (default: the dataset's)
        - overrides: of the robot's settings, as apply_overrides reads them, after the dataset's
    Returns:
        - the dataset's description
    """
    directory = Path(datasets_dir) / name
    r = Reader(load_yaml(directory / "dataset.yaml"), f"datasets/{name}/dataset.yaml")
    if r.str("name") != name:
        raise ValueError(f"{r.where}: name must be {name!r}")
    version = r.int("version", minimum=1)
    own_robot, adapter, store = r.str("robot"), r.str("adapter"), r.str("store")
    robot = own_robot if robot is None else robot
    settings = load_robot_settings(robot)
    if "overrides" in r.keys():
        settings = apply_overrides(settings, r.raw("overrides"), f"{r.where}.overrides")
    if overrides:
        settings = apply_overrides(settings, overrides, f"{r.where} with the run's overrides")
    still = r.floats("still_window_s", (2,))
    if not 0.0 <= still[0] < still[1]:
        raise ValueError(f"{r.where}.still_window_s: need 0 <= start < end, got {still}")
    e = r.section("evaluation")
    t = e.section("timeline_s")
    timeline = {}
    for key in t.keys():
        seg = t.floats(key, (2,))
        timeline[key] = (float(seg[0]), float(seg[1]))
    t.done()
    evaluation = EvaluationSpec(
        timeline_s=timeline,
        truth_velocity_std_mps=e.float("truth_velocity_std_mps", positive=True),
        truth_attitude_std_deg=e.float("truth_attitude_std_deg", positive=True),
        drift_window_s=e.float("drift_window_s", positive=True),
        drift_min_distance_m=e.float("drift_min_distance_m", positive=True),
        yaw_align_s=e.float("yaw_align_s", positive=True),
        tilt_offset_s=e.float("tilt_offset_s", positive=True),
        tilt_two_offset_every_s=e.float("tilt_two_offset_every_s", positive=True),
        tilt_nees_two_offset_every_s=e.float("tilt_nees_two_offset_every_s", positive=True),
        first_part_s=e.float("first_part_s", positive=True),
        bias_settle_s=e.float("bias_settle_s", positive=True),
        results_segment=e.str("results_segment", tuple(timeline)),
    )
    e.done()
    r.done()
    return DatasetSpec(name, version, directory, robot, adapter, store, settings.imu,
                       (float(still[0]), float(still[1])), settings.frontend, settings.startup_still_s, settings.dt_s,
                       evaluation)


def _noise(r: Reader) -> tuple[ImuNoise, SlipNoise, KinematicNoise]:
    i = r.section("imu")
    imu = ImuNoise(sigma2_a=i.floats("sigma2_a", (3,)), sigma2_w=i.float("sigma2_w"), sigma2_ba=i.float("sigma2_ba"),
                   sigma2_bw=i.float("sigma2_bw"))
    i.done()
    s = r.section("slip")
    slip = SlipNoise(stance=s.floats("stance", (3,)), swing=s.floats("swing", (3,)))
    s.done()
    k = r.section("kinematics")
    kinematics = KinematicNoise(sigma2_q=k.float("sigma2_q"), sigma2_kin=k.floats("sigma2_kin", (3,)))
    k.done()
    r.done()
    return imu, slip, kinematics


def load_estimation(robot: str, family: str, source: str = "calibrated",
                    robots_dir: Path = ROBOTS) -> EstimationValues:
    """
    Reads robots/<robot>/estimation.yaml strictly: one model's noise densities, calibrated or hand-tuned, and the
    prior. A robot that shares another's values names it (same_as).
    Args:
        - robot: the robot
        - family: bloesch or hartley
        - source: calibrated (noise.<family>) or hand_tuned (the values before the calibration, for comparison)
        - robots_dir: the robots directory
    Returns:
        - the noise densities and the prior
    """
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
    if source not in NOISE_SOURCES:
        raise ValueError(f"source must be one of {NOISE_SOURCES}, got {source!r}")
    r = Reader(load_yaml(Path(robots_dir) / robot / "estimation.yaml"), f"robots/{robot}/estimation.yaml")
    if "same_as" in r.keys():
        other = r.str("same_as")
        r.done()
        return load_estimation(other, family, source, robots_dir)
    n = r.section("noise")
    calibrated = {f: _noise(n.section(f)) for f in FAMILIES}
    n.done()
    hand_tuned = _noise(r.section("hand_tuned"))
    p = r.section("prior")
    prior = PriorSpec(*(p.float(f, positive=True) for f in PriorSpec.__dataclass_fields__))
    p.done()
    r.done()
    imu, slip, kinematics = calibrated[family] if source == "calibrated" else hand_tuned
    return EstimationValues(imu, slip, kinematics, prior)


def with_noise(values: EstimationValues, imu: ImuNoise, slip: SlipNoise,
               kinematics: KinematicNoise) -> EstimationValues:
    """
    Returns the values with other noise densities, the prior kept.
    """
    return replace(values, imu=imu, slip=slip, kinematics=kinematics)
