r"""
The adapter of the imported ROS 2 bags (data/rosbag.py): each cycle to its slot of the nominal grid however late its
stamp within the slot, a dropped cycle filled as a stale repeat, a clock that is not periodic refused, an event matched
to the cycle it follows; on the G1 walk log (marker g1) the grid, the stale fills, the joints by name through another
description of the robot, the store's manifest and arrays, and the bag's URDF against the robot's.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pinocchio as pin
import pytest
import zarr

from legged_estimation.data import rosbag
from legged_estimation.data.dataset import is_lfs_pointer, load_dataset_spec
from legged_estimation.data.preprocessing import stale_mask
from legged_estimation.paths import DATASETS, ROBOTS
from legged_estimation.robot.description import load_robot

DT = 2e-3
OWN = {"dataset.yaml", "SOURCE.md", "MANIFEST.sha256", "README.md"}


def _stamps(slots: np.ndarray, late: np.ndarray, start_ns: int = 1_761_243_665_989_482_016) -> np.ndarray:
    return start_ns + np.round((slots + late) * DT * 1e9).astype(np.int64)


def test_each_cycle_goes_to_its_slot_however_late_its_stamp(rng):
    """
    Cycles stamped late in their slot by up to 0.7 dt, a few by 0.98 dt, with runs of dropped cycles: every cycle lands
    in its own slot, counted from the first. The few 0.98 dt late stamps look early in the next slot, and each goes back
    to its own (moved); differencing the stamps instead would count some late stamps 1.5 dt apart as a drop.
    """
    slots = np.sort(rng.choice(np.arange(20000), 19800, replace=False))
    late = rng.uniform(0.0, 0.7, len(slots))
    late[rng.choice(len(slots), 40, replace=False)] = 0.98
    k, moved = rosbag.grid_indices(_stamps(slots, late), DT)
    assert np.array_equal(k, slots - slots[0]) and moved <= 40
    differenced = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(_stamps(slots, late)) * 1e-9 / DT)))])
    assert not np.array_equal(differenced, slots - slots[0])


def test_a_stamp_beyond_its_slot_moves_on_and_a_clock_that_is_not_periodic_is_refused(rng):
    slots = np.arange(5000)
    late = rng.uniform(0.0, 0.5, len(slots))
    late[1000] = 1.2  # stamped in the next slot: it keeps its place after cycle 999, and cycle 1001 moves on
    k, moved = rosbag.grid_indices(_stamps(slots, late), DT)
    assert np.array_equal(k, slots) and moved <= 10  # back to its own slot, and the earliest few stamps on theirs
    late[1001] = 1.2  # two in a row: both go back, and the cycles after them stay
    k, moved = rosbag.grid_indices(_stamps(slots, late), DT)
    assert np.array_equal(k, slots) and moved <= 11
    with pytest.raises(ValueError, match="no periodic clock"):
        rosbag.grid_indices(_stamps(slots * 0.996, late), DT)  # a clock 0.4% slow: two cycles in a slot every 250
    with pytest.raises(ValueError, match="nominal"):
        rosbag.grid_indices(_stamps(slots * 1.02, late), DT)  # 2% fast: a slot skipped every 50, not a drop
    with pytest.raises(ValueError, match="increase"):
        rosbag.grid_indices(_stamps(slots, late)[::-1], DT)


def test_a_dropped_slot_holds_the_previous_cycle_and_events_go_to_the_cycle_they_follow():
    k = np.array([0, 1, 4, 5])
    assert rosbag.cycle_of_grid(k).tolist() == [0, 1, 1, 1, 2, 3]
    cycles = np.array([0, 10, 20, 30, 40])
    events = np.array([5, 7, 25, 41])  # two after cycle 0 (the later kept), none after cycles 1 and 3
    values = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
    assert rosbag.latest_per_cycle(events, values, cycles)[:, 0].tolist() == [2.0, 2.0, 3.0, 3.0, 4.0]
    assert rosbag.latest_per_cycle(np.array([15]), values[:1], cycles)[:, 0].tolist() == [0.0, 1.0, 1.0, 1.0, 1.0]


def _g1_walk():
    store = DATASETS / "g1_walk" / "g1_walk.zarr"
    if not (store / ".zattrs").exists() or is_lfs_pointer(store / ".zattrs"):
        pytest.skip("datasets/g1_walk holds no data here (git lfs pull)")
    from legged_estimation.pipeline import load_recording

    return load_recording("g1_walk")


@pytest.mark.g1
def test_on_the_walk_log_the_grid_fills_the_dropped_cycles_as_stale_samples():
    recording = _g1_walk()
    log = recording.sensors
    root = zarr.open_group(str(DATASETS / "g1_walk" / "g1_walk.zarr"), mode="r")
    cycles = root["data/sensor/stamp_ns"].shape[0]
    assert log.steps == 138453 and cycles == 138174 and np.array_equal(log.t, np.arange(log.steps) * log.dt)
    assert log.dt == DT and log.contact_signal.shape == (log.steps, 2) and recording.truth is None
    filled = log.steps - cycles
    assert int(stale_mask(log.q_joint).sum()) == 543 + filled  # the robot's own repeats and the dropped cycles
    assert int(stale_mask(np.concatenate([log.acc, log.gyro], axis=1)).sum()) == 741 + filled


@pytest.mark.g1
def test_another_description_of_the_robot_reads_its_joints_by_name():
    recording = _g1_walk()
    spec = load_dataset_spec("g1_walk")
    if (ROBOTS / "g1_23dof" / "robot.yaml").is_file():
        narrow = load_robot("g1_23dof")
    else:
        narrow = replace(recording.sensors.robot, joint_names=recording.sensors.robot.joint_names[:12])
    other = rosbag.load(replace(spec, robot=narrow.name), narrow)
    columns = [recording.sensors.robot.joint_names.index(j) for j in narrow.joint_names]
    for field in ("q_joint", "qd_joint", "tau_joint"):
        assert np.array_equal(getattr(other.sensors, field), getattr(recording.sensors, field)[:, columns])
    assert np.array_equal(other.sensors.gyro, recording.sensors.gyro)
    with pytest.raises(ValueError, match="no joints"):
        rosbag.load(spec, replace(recording.sensors.robot, joint_names=(*recording.sensors.robot.joint_names, "x")))


@pytest.mark.g1
@pytest.mark.parametrize("name", sorted(d.name for d in (DATASETS.iterdir() if DATASETS.is_dir() else ())
                                        if (d / "dataset.yaml").exists()
                                        and "adapter: rosbag" in (d / "dataset.yaml").read_text()
                                        and (d / "MANIFEST.sha256").exists()))
def test_every_imported_store_holds_its_manifest_and_its_arrays_sums(name):
    """
    Every file of the manifest has its sum, the directory holds nothing else but this repository's own files, and the
    store's arrays have the sums its attrs record; a dataset that reads another's store (../<dataset>/) lists that
    store's files and holds none of its own.
    """
    root = DATASETS / name
    entries = {}
    for line in (root / "MANIFEST.sha256").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        entries[path.removeprefix("./")] = digest
    store = root / load_dataset_spec(name).store
    if is_lfs_pointer(store / ".zattrs"):
        pytest.skip(f"datasets/{name} holds no data here (git lfs pull)")
    assert [p for p, d in entries.items() if hashlib.sha256((root / p).read_bytes()).hexdigest() != d] == []
    own = {p.name for p in root.iterdir() if p.is_file() and p.name in OWN}
    inside = {p for p in entries if not p.startswith("../")}
    files = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    assert files == inside | own, sorted(files ^ (inside | own))
    assert any(p.endswith(".zarr/.zattrs") and (root / p).resolve() == (store / ".zattrs").resolve() for p in entries)
    for array, digest in dict(zarr.open_group(str(store), mode="r").attrs["sha256"]).items():
        assert hashlib.sha256(np.ascontiguousarray(zarr.open_group(str(store), mode="r")[array][:]).tobytes()
                              ).hexdigest() == digest, array


@pytest.mark.g1
def test_the_bags_urdf_is_the_robots_in_every_joint():
    """
    The URDF the robot ran (the bag's /robot_description) and robots/g1_29dof's: every movable joint's placement and
    axis equal; the inertias equal but the torso's, where the bag's merges a lidar and a camera (72 g).
    """
    path = DATASETS / "g1_walk" / "robot_description.urdf"
    if not path.exists():
        pytest.skip("datasets/g1_walk holds no data here")
    ran = pin.buildModelFromXML(path.read_text())
    ours = pin.buildModelFromUrdf(str(load_robot("g1_29dof").urdf))
    assert [ran.names[i] for i in range(1, ran.njoints)] == [ours.names[i] for i in range(1, ours.njoints)]
    differ = []
    for j in range(1, ours.njoints):
        assert np.array_equal(ran.jointPlacements[j].homogeneous, ours.jointPlacements[j].homogeneous), ours.names[j]
        a, b = ran.inertias[j], ours.inertias[j]
        if a.mass != b.mass or not np.array_equal(a.lever, b.lever) or not np.array_equal(a.inertia, b.inertia):
            differ.append(ours.names[j])
    assert differ == ["waist_pitch_joint"]  # the torso, after the waist's last joint
    assert abs(sum(i.mass for i in ran.inertias) - sum(i.mass for i in ours.inertias) - 0.072) < 1e-9
