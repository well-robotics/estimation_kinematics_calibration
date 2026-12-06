r"""
The adapter of the logs scripts/import_bag.py writes from ROS 2 bags (datasets/<name>/: a zarr format 2 store with its
README.md and SOURCE.md): one sample per hardware cycle, placed on the controller's nominal grid t_k = k dt.

    x_i = (s_i - s_0) / dt                              s_i the cycle's stamp
    phi = frac(x) at its 0.1th percentile, taken about the circular mean of frac(x): the earliest arrivals' phase
    k_i = floor(x_i - phi) + {-1, 0, 1} - k_0          each stamp late in its slot by [0, dt), or as near (grid_indices)

On the BeyondMimic logs the stamps follow the 500 Hz clock with no drift over minutes, each one late by up to about
1.4 ms; rounding their differences instead counts a stamp 1.5 dt after the previous one, from that latency alone, as a
dropped cycle, and the grid then drifts from the clock (118 ms over g1_walk's 277 s). A grid sample no cycle fills is a
dropped cycle: it repeats the previous cycle exactly, so preprocessing takes it as stale (models/sensors.py): its
joints are no new measurement and its IMU reading is held. The stamps are given up for the grid, as the estimators
take the nominal dt. A cycle stamped past its slot, into the next, goes back to its own (grid_indices); a log on which
more than 1% of the cycles leave their floor slots, or whose median spacing is 1% off the nominal dt, is refused, as
its stamps follow no periodic clock at that rate.

The joints are read by name, so a description may name fewer joints than the store holds (another description of the
same robot, the 23-DoF G1's on a 29-DoF log). The contact signal, for the diagnostics, is each contact frame's own
wrench estimate in the store, its z in the frame's axes, the last one at or after each cycle's stamp and before the
next cycle's, held over cycles without one; it is absent if a contact frame has none. The truth is the store's
data/state where it has one, already on this grid: the pose and twist of the IMU's own axes (scripts/mocap_truth.py
fits them on the gyro), which the description's B is once turned by the unit's mounting.
"""

from __future__ import annotations

import numpy as np
import zarr

from legged_estimation.data.dataset import DatasetSpec, is_lfs_pointer
from legged_estimation.data.log import Recording, SensorLog, Truth
from legged_estimation.robot.description import RobotDescription

MOVED_LIMIT = 0.01  # cycles moved to keep their order, as a share of the log, beyond which the stamps are refused
PHASE_QUANTILE = 0.1  # percent: the earliest arrivals, robust to a few early stamps
RATE_TOLERANCE = 0.01  # the cycles' median spacing, as a share of the nominal dt, beyond which the clock is refused


def grid_indices(stamp_ns: np.ndarray, dt: float) -> tuple[np.ndarray, int]:
    """
    Places the cycles on the nominal grid by the rule in the module's docstring.
    Note: a cycle's slot is floor(x_i - phi), one before it or one after it: with r_i = x_i - phi, the strictly
    increasing choice whose stamps fall least outside their slots, sum over i of the distance from r_i - k_i to [0, 1),
    found exactly by dynamic programming. A stamp past its slot thus goes back to it, two in a row included, and an
    early one moves on, without shifting the cycles around them.
    Args:
        - stamp_ns: the cycles' stamps, increasing, ns, shape (N,)
        - dt: the nominal interval, s
    Returns:
        - k_i, strictly increasing from 0, shape (N,)
        - the number of cycles not in their floor slot
    """
    s = np.asarray(stamp_ns, dtype=np.int64)
    if len(s) < 2 or np.any(np.diff(s) <= 0):
        raise ValueError("the cycles' stamps must increase strictly")
    x = (s - s[0]).astype(np.float64) * 1e-9 / dt
    spacing = float(np.median(np.diff(x)))
    if abs(spacing - 1.0) > RATE_TOLERANCE:
        raise ValueError(f"the cycles' median spacing is {spacing * dt} s, not the nominal {dt} s")
    frac = x - np.floor(x)
    centre = (np.angle(np.mean(np.exp(2j * np.pi * frac))) / (2 * np.pi)) % 1.0
    about = (frac - centre + 0.5) % 1.0 - 0.5 + centre
    r = x - np.percentile(about, PHASE_QUANTILE)
    floor = np.floor(r).astype(np.int64)
    within = (r - floor).tolist()
    gaps = np.concatenate([[0], np.diff(floor)]).tolist()
    shifts = (-1, 0, 1)
    best = [within[0], 0.0, 1.0 - within[0]]  # the cost of a stamp's slot at floor - 1, floor, floor + 1
    back = []
    for i in range(1, len(within)):
        cost = (within[i], 0.0, 1.0 - within[i])
        step, choice, d = [], [], gaps[i]
        for a in shifts:
            options = [(best[b + 1], b) for b in shifts if d + a - b >= 1]
            if not options:
                step.append(np.inf)
                choice.append(0)
                continue
            value, b = min(options)
            step.append(value + cost[a + 1])
            choice.append(b)
        best = step
        back.append(choice)
    if not np.isfinite(min(best)):
        raise ValueError(f"no increasing slots for the cycles on a {dt} s grid: the stamps follow no periodic clock")
    a = int(np.argmin(best)) - 1
    chosen = [a]
    for choice in reversed(back):
        a = choice[a + 1]
        chosen.append(a)
    k = floor + np.array(chosen[::-1], dtype=np.int64)
    moved = int(np.count_nonzero(chosen))
    if moved > MOVED_LIMIT * len(k):
        raise ValueError(f"{moved} of {len(k)} cycles move from their floor slots on a {dt} s grid: the stamps follow "
                         f"no periodic clock")
    return k - k[0], moved


def cycle_of_grid(k: np.ndarray) -> np.ndarray:
    """
    For each grid sample, the cycle it holds: its own, or at a dropped cycle the previous one.
    Args:
        - k: the cycles' grid indices from grid_indices, shape (N,)
    Returns:
        - the cycle index of each grid sample, shape (k[-1] + 1,)
    """
    return np.searchsorted(k, np.arange(k[-1] + 1), side="right") - 1


def latest_per_cycle(event_ns: np.ndarray, values: np.ndarray, stamp_ns: np.ndarray) -> np.ndarray:
    """
    The last event stamped at or after each cycle's stamp and before the next cycle's, held over cycles without one;
    zero before the first.
    Args:
        - event_ns: the events' stamps, ns, shape (E,)
        - values: their values, shape (E, ...)
        - stamp_ns: the cycles' stamps, ns, shape (N,)
    Returns:
        - per cycle, shape (N, ...)
    """
    owner = np.searchsorted(stamp_ns, event_ns, side="right") - 1
    out = np.zeros((len(stamp_ns), *values.shape[1:]), dtype=np.float64)
    have = np.zeros(len(stamp_ns), dtype=bool)
    ok = owner >= 0
    out[owner[ok]] = values[ok]  # a later event of the same cycle overwrites an earlier one
    have[owner[ok]] = True
    filled = np.maximum.accumulate(np.where(have, np.arange(len(stamp_ns)), -1))
    return np.where((filled >= 0).reshape(-1, *([1] * (values.ndim - 1))), out[np.maximum(filled, 0)], 0.0)


def load(spec: DatasetSpec, robot: RobotDescription) -> Recording:
    """
    Reads a store scripts/import_bag.py wrote.
    Args:
        - spec: the dataset
        - robot: the robot description (its joint and contact orders are the output's)
    Returns:
        - the recording, on the nominal grid
    """
    if spec.robot != robot.name:
        raise ValueError(f"dataset {spec.name} is read through {spec.robot!r}, not {robot.name!r}")
    path = spec.directory / spec.store
    if is_lfs_pointer(path / ".zattrs"):
        raise ValueError(f"{path} holds Git LFS pointers, not the data: run git lfs pull")
    root = zarr.open_group(str(path), mode="r")
    attrs = dict(root.attrs)
    dt = float(attrs["dt"])
    joints = list(attrs["joint_names"])
    missing = [j for j in robot.joint_names if j not in joints]
    if missing:
        raise ValueError(f"{spec.name}: the store has no joints {missing} of {robot.name}")
    column = [joints.index(j) for j in robot.joint_names]
    sensor = root["data/sensor"]
    stamps = np.asarray(sensor["stamp_ns"][:])
    k, _ = grid_indices(stamps, dt)
    cycle = cycle_of_grid(k)

    def read(name: str, columns: list[int] | None = None) -> np.ndarray:
        x = np.asarray(sensor[name][:], dtype=np.float64)
        return (x if columns is None else x[:, columns])[cycle]

    frames = [c.frame for c in robot.contacts]
    wrench = root["data/wrench"] if "wrench" in root["data"] else None
    signal = None
    if wrench is not None and all(f in wrench for f in frames):
        signal = np.stack([latest_per_cycle(np.asarray(wrench[f]["stamp_ns"][:]),
                                            np.asarray(wrench[f]["force"][:], dtype=np.float64)[:, 2], stamps)
                           for f in frames], axis=1)[cycle]
    log = SensorLog(robot=robot, dt=dt, t=np.arange(len(cycle)) * dt, acc=read("imu_acc"), gyro=read("imu_gyro"),
                    q_joint=read("joint_pos", column), contact_signal=signal, qd_joint=read("joint_vel", column),
                    tau_joint=read("joint_tau", column))
    truth = _truth(root, robot, len(cycle)) if "state" in root["data"] else None
    return Recording(sensors=log, truth=truth, spec=spec)


def _truth(root: zarr.Group, robot: RobotDescription, steps: int) -> Truth:
    state = root["data/state"]
    recorded = state.attrs.get("imu_rpy_rad")  # the mounting the feet were placed with; a store before the record
    if recorded is not None and tuple(float(v) for v in recorded) != tuple(robot.imu_rpy_rad):  # has none
        raise ValueError(f"the store's truth places the contacts with the IMU mounted at {recorded} rad; the "
                         f"description reads them at {list(robot.imu_rpy_rad)}: re-import the takes "
                         "(scripts/import_bag.py --settings-of)")
    names = list(state.attrs["contacts"])
    if sorted(names) != sorted(robot.contact_names):
        raise ValueError(f"the store's truth names contacts {names}, the robot {list(robot.contact_names)}")
    leg = [names.index(n) for n in robot.contact_names]
    fields = {k: np.asarray(v[:]) for k, v in state.arrays()}
    if fields["base_pos_w"].shape[0] != steps:
        raise ValueError(f"the store's truth has {fields['base_pos_w'].shape[0]} samples, the grid {steps}")
    return Truth(p=fields["base_pos_w"], R_WB=fields["base_rot_wb"], v_w=fields["base_linvel_w"],
                 v_b=fields["base_linvel_b"], w_b=fields["base_angvel_b"],
                 foot_contact_w=fields["foot_contact_pos_w"][:, leg],
                 foot_contact_vel_w=fields["foot_contact_vel_w"][:, leg],
                 foot_w=fields["foot_pos_w"][:, leg], contact=fields["contact"].astype(bool)[:, leg],
                 velocity_kernel=np.asarray(state.attrs["velocity_kernel"], dtype=np.float64))
