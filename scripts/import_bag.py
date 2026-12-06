r"""
Imports a ROS 2 bag of the BeyondMimic stack (mcap with its schemas, the controller manager's introspection data) into a
dataset's store: per hardware cycle the joints and the IMU, and where the bag has them the robot's own foot wrenches, as
recorded; the robot's own odometry is not imported. It runs once per dataset in build/bagenv
(scripts/bag_requirements.txt), and the store it writes is a snapshot that is never edited.

    build/bagenv/bin/python scripts/import_bag.py <name> --zip <archive> --member <bag in it> [--metadata <yaml in it>]
    build/bagenv/bin/python scripts/import_bag.py <name> --mcap <file>
    build/bagenv/bin/python scripts/import_bag.py <name> --zip ... --member ... --takes <take.csv in it> ...
    options: --rate 500 (the controller's nominal rate, Hz), --imu base_imu (the IMU's hardware interface)

With --takes, each OptiTrack take (a Motive CSV of a marker body on the pelvis) becomes a dataset of its own,
<name>_take<i>: the cycles the take covers, its frames as recorded, and a truth on the adapter's grid, all takes
aligned and calibrated together (scripts/mocap_truth.py, whose docstring is the method; --robot, the description whose
kinematics places the feet, with the unit's IMU mounting from --settings-of, a dataset of the same unit, as its runs
read it; and --mocap-utc-offset-h, the mocap PC's clock). The truth's pose is the IMU's own axes, fitted on the gyro,
so the feet are placed in them; the store records the mounting, which the adapter checks (data/rosbag.py).

Each cycle's introspection values hold state_interface.<joint>/{position, velocity, effort} for every joint and
state_interface.<imu>/{orientation.{w,x,y,z}, angular_velocity.{x,y,z}, linear_acceleration.{x,y,z}}. Their names come
in a separate message, matched by names_version; a cycle of a version whose names message the bag does not hold (a bag
cut after the names were sent) takes its names from the same cycle's introspection_data/full message, where the bag
has one, and is otherwise dropped and counted, as is a version whose names lack any of them. Where a cycle is in both
topics, the two are compared, and the count of disagreements recorded. The joints are the ones the names list, in
their order. An array is stored in float32 where every one of its values is a float32 exactly (the robot's SDK sends
float32), else in float64; stamps are int64 nanoseconds. Nothing is resampled or filled here: the adapter
(data/rosbag.py) places the cycles on the grid.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import subprocess
import sys
import zipfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from typing import IO

import numcodecs
import numpy as np
import zarr
from mcap.reader import NonSeekingReader
from mcap_ros2.decoder import DecoderFactory

REPO = Path(__file__).resolve().parents[1]
NAMES = "/controller_manager/introspection_data/names"
VALUES = "/controller_manager/introspection_data/values"
FULL = "/controller_manager/introspection_data/full"  # each cycle's names with its values, where the bag has it
DESCRIPTION = "/robot_description"
WRENCH_PREFIX = "/wrench_"
FIELDS = ("position", "velocity", "effort")
IMU_KEYS = {"imu_quat_wxyz": [f"orientation.{a}" for a in "wxyz"],
            "imu_gyro": [f"angular_velocity.{a}" for a in "xyz"],
            "imu_acc": [f"linear_acceleration.{a}" for a in "xyz"]}
COMPRESSOR = numcodecs.Blosc(cname="zstd", clevel=5, shuffle=numcodecs.Blosc.BITSHUFFLE)  # B1's store's


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def stamp_ns(header: object) -> int:
    return int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)


def joints_of(names: list[str], imu: str) -> list[str] | None:
    """
    The joints a names message lists in full, in its order, or None if it lacks a joint field or an IMU field.
    """
    present = set(names)
    joints = []
    for name in names:
        if name.startswith("state_interface.") and name.endswith("/position"):
            joint = name[len("state_interface."):-len("/position")]
            if joint != imu:
                joints.append(joint)
    full = all(f"state_interface.{j}/{f}" in present for j in joints for f in FIELDS)
    imu_full = all(f"state_interface.{imu}/{k}" in present for keys in IMU_KEYS.values() for k in keys)
    return joints if joints and full and imu_full else None


def compact(x: np.ndarray) -> np.ndarray:
    """
    The array in float32 if every value is a float32 exactly, else in float64.
    """
    x = np.asarray(x, dtype=np.float64)
    single = x.astype(np.float32)
    return single if np.array_equal(single.astype(np.float64), x) else x


def read_bag(stream: IO[bytes], imu: str) -> dict:
    """
    Reads the topics the store keeps from a bag, in the bag's order.
    """
    reader = NonSeekingReader(stream, validate_crcs=True, decoder_factories=[DecoderFactory()])
    names: dict[int, list[str]] = {}
    values: list[tuple[int, int, int, np.ndarray]] = []
    full: dict[int, tuple[tuple[str, ...], np.ndarray]] = {}
    wrench: dict[str, list[tuple]] = {}
    description = None
    topics = Counter()
    first_ns = last_ns = None
    for _, channel, message, decoded in reader.iter_decoded_messages():
        topic = channel.topic
        topics[topic] += 1
        first_ns = message.log_time if first_ns is None else min(first_ns, message.log_time)
        last_ns = message.log_time if last_ns is None else max(last_ns, message.log_time)
        if topic == NAMES:
            names[int(decoded.names_version)] = list(decoded.names)
        elif topic == VALUES:
            values.append((stamp_ns(decoded.header), message.log_time, int(decoded.names_version),
                           np.asarray(decoded.values, dtype=np.float64)))
        elif topic == FULL:
            full[stamp_ns(decoded.header)] = (tuple(x.name for x in decoded.statistics),
                                              np.array([x.value for x in decoded.statistics], dtype=np.float64))
        elif topic.startswith(WRENCH_PREFIX) and type(decoded).__name__ == "WrenchStamped":
            f, t = decoded.wrench.force, decoded.wrench.torque
            wrench.setdefault(topic, []).append((stamp_ns(decoded.header), message.log_time, decoded.header.frame_id,
                                                 (f.x, f.y, f.z), (t.x, t.y, t.z)))
        elif topic == DESCRIPTION and description is None:
            description = decoded.data
    return {"names": names, "values": values, "full": full, "wrench": wrench,
            "description": description,
            "topics": dict(sorted(topics.items())), "first_ns": first_ns, "last_ns": last_ns, "imu": imu}


def sensor_arrays(bag: dict) -> tuple[dict[str, np.ndarray], list[str], dict]:
    """
    The cycles' arrays from the introspection values, sorted by stamp, and the account of what was dropped.
    """
    imu = bag["imu"]
    layouts = {}
    for ver, names in bag["names"].items():
        joints = joints_of(names, imu)
        if joints is not None:
            index = {n: i for i, n in enumerate(names)}
            layouts[ver] = (len(names), joints, index)
    joint_lists = {tuple(j) for _, j, _ in layouts.values()}
    if len(joint_lists) != 1:
        raise SystemExit(f"the names versions list different joints ({len(joint_lists)} lists): not one robot")
    joints = list(joint_lists.pop())
    columns = {"joint_pos": [f"state_interface.{j}/position" for j in joints],
               "joint_vel": [f"state_interface.{j}/velocity" for j in joints],
               "joint_tau": [f"state_interface.{j}/effort" for j in joints]}
    columns |= {key: [f"state_interface.{imu}/{k}" for k in keys] for key, keys in IMU_KEYS.items()}
    take = {ver: {key: np.array([index[c] for c in cols]) for key, cols in columns.items()}
            for ver, (_, _, index) in layouts.items()}
    kept, dropped, recovered, compared, disagreed = [], Counter(), 0, 0, 0
    for stamp, log_time, ver, vals in bag["values"]:
        if ver not in layouts or layouts[ver][0] != len(vals):
            # a version whose names the bag does not hold: the cycle's full message names its values, if there is one
            named = bag["full"].get(stamp)
            if named is not None and joints_of(list(named[0]), imu) == joints:
                index = {n: i for i, n in enumerate(named[0])}
                kept.append((stamp, log_time, {key: named[1][[index[c] for c in cols]]
                                               for key, cols in columns.items()}))
                recovered += 1
            else:
                dropped[ver] += 1
            continue
        kept.append((stamp, log_time, {key: vals[ix] for key, ix in take[ver].items()}))
        named = bag["full"].get(stamp)
        if named is not None:  # the two topics of one cycle agree
            index = {n: i for i, n in enumerate(named[0])}
            compared += 1
            disagreed += any(not np.array_equal(named[1][[index[c] for c in cols]], kept[-1][2][key])
                             for key, cols in columns.items())
    if not kept:
        raise SystemExit("no introspection values with a full names message")
    order = np.argsort(np.array([k[0] for k in kept]), kind="stable")
    stamps = np.array([kept[i][0] for i in order], dtype=np.int64)
    arrays = {"stamp_ns": stamps, "log_time_ns": np.array([kept[i][1] for i in order], dtype=np.int64)}
    for key in columns:
        arrays[key] = compact(np.stack([kept[i][2][key] for i in order]))
    account = {"cycles": len(kept), "dropped_by_names_version": {str(k): v for k, v in sorted(dropped.items())},
               "recovered_from_full": recovered, "compared_with_full": compared, "disagreeing_with_full": disagreed,
               "names_versions": {str(v): {"names": layouts[v][0] if v in layouts else len(bag["names"][v]),
                                           "full": v in layouts} for v in sorted(bag["names"])},
               "out_of_order": int(np.sum(np.diff(np.array([k[0] for k in kept])) < 0)),
               "repeated_stamps": int(np.sum(np.diff(stamps) == 0))}
    return arrays, joints, account


def write_array(group: zarr.Group, name: str, data: np.ndarray, attrs: dict) -> str:
    array = group.create_array(name, data=data, chunks=data.shape, compressors=COMPRESSOR, overwrite=False)
    array.attrs.update(attrs)
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def write_store(path: Path, bag: dict, cycles: tuple[dict, list[str], dict], rate: float, source: dict,
                interval_ns: tuple[int, int] | None = None, extra: dict | None = None) -> dict:
    """
    Writes the store: the cycles (sensor_arrays) within interval_ns if given, the wrenches stamped there,
    and extra's groups of arrays and attrs (a take's mocap and truth).
    """
    sensors, joints, account = cycles
    if interval_ns is not None:
        keep = (sensors["stamp_ns"] >= interval_ns[0]) & (sensors["stamp_ns"] <= interval_ns[1])
        sensors = {key: value[keep] for key, value in sensors.items()}
        account = {**account, "cycles_kept": int(keep.sum()), "interval_ns": [int(v) for v in interval_ns]}

    def within(rows: list[tuple]) -> list[tuple]:
        return rows if interval_ns is None else [r for r in rows if interval_ns[0] <= r[0] <= interval_ns[1]]

    root = zarr.open_group(str(path), mode="w-", zarr_format=2)
    digests = {}
    sensor = root.create_group("data/sensor")
    units = {"stamp_ns": ("ns", "the cycle's header stamp"), "log_time_ns": ("ns", "the bag's receive time"),
             "joint_pos": ("rad", "the joints' angles, state_interface.<joint>/position"),
             "joint_vel": ("rad/s", "the joints' velocities, state_interface.<joint>/velocity"),
             "joint_tau": ("N m", "the joints' torques, state_interface.<joint>/effort (the motors' estimate)"),
             "imu_quat_wxyz": ("1", "the IMU's own orientation estimate, w x y z"),
             "imu_gyro": ("rad/s", "angular rate in the IMU's frame"),
             "imu_acc": ("m/s^2", "specific force in the IMU's frame")}
    for key, data in sensors.items():
        attrs = {"units": units[key][0], "description": units[key][1]}
        if key.startswith("joint_"):
            attrs["columns"] = joints
        digests[f"data/sensor/{key}"] = write_array(sensor, key, data, attrs)
    for topic, all_rows in sorted(bag["wrench"].items()):
        rows = sorted(within(all_rows), key=lambda r: r[0])
        if not rows:
            continue
        frames = sorted({r[2] for r in rows})
        if len(frames) != 1:
            raise SystemExit(f"{topic} names {len(frames)} frames")
        group = root.create_group(f"data/wrench/{frames[0]}")
        group.attrs.update({"topic": topic, "frame_id": frames[0],
                            "description": "the robot's own estimate of the wrench on the frame, in its axes"})
        for key, col, unit in (("stamp_ns", 0, "ns"), ("log_time_ns", 1, "ns"), ("force", 3, "N"),
                               ("torque", 4, "N m")):
            data = np.array([r[col] for r in rows], dtype=np.int64 if unit == "ns" else np.float64)
            digests[f"data/wrench/{frames[0]}/{key}"] = write_array(group, key, data if unit == "ns" else compact(data),
                                                                    {"units": unit})
    attrs = {}
    for group_name, (group_attrs, arrays) in (extra or {}).get("groups", {}).items():
        group = root.create_group(group_name)
        group.attrs.update(group_attrs)
        for key, (data, array_attrs) in arrays.items():
            digests[f"{group_name}/{key}"] = write_array(group, key, data, array_attrs)
    attrs.update((extra or {}).get("attrs", {}))
    root.attrs.update({"format": "legged_estimation bag import 1", "dt": 1.0 / rate, "rate_hz": rate,
                       "joint_names": joints, "imu": bag["imu"], "source": source, "cycles": account,
                       "bag": {"first_log_time_ns": bag["first_ns"], "last_log_time_ns": bag["last_ns"],
                               "messages": bag["topics"]},
                       "importer": importer(), "sha256": digests, **attrs})
    return {"joints": len(joints), **account, "topics": bag["topics"]}


def importer() -> dict:
    git = ["git", "--no-optional-locks", "-C", str(REPO)]
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    dirty = subprocess.run([*git, "status", "--porcelain", "--", "scripts/import_bag.py", "scripts/mocap_truth.py"],
                           capture_output=True, text=True).stdout
    return {"script_sha256": sha256_of(Path(__file__)), "mocap_truth_sha256": sha256_of(Path(__file__).with_name(
                "mocap_truth.py")), "commit": commit.strip(), "script_dirty": bool(dirty.strip()),
            "python": sys.version.split()[0],
            "packages": {p: version(p) for p in ("mcap", "mcap-ros2-support", "zstandard", "lz4", "numpy", "zarr",
                                                 "numcodecs")}}


OWN = ("dataset.yaml", "SOURCE.md", "MANIFEST.sha256", "README.md")  # a dataset's own files


def manifest(directory: Path) -> None:
    """
    Writes MANIFEST.sha256 over every file of the import in a dataset's directory (sha256sum's format), its own
    files (OWN) left out.
    """
    lines = [f"{sha256_of(f)}  ./{f.relative_to(directory)}" for f in sorted(directory.rglob("*"))
             if f.is_file() and f.name not in OWN]
    (directory / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")


def take_dataset_yaml(name: str, args: argparse.Namespace, mounting: tuple, still_s: tuple[float, float],
                      skill_s: float | None, end_s: float, has_truth: bool, why: str) -> str:
    """
    The take's dataset.yaml: its still window as measured, its timeline (stand, wait, the skill), the evaluation's
    constants of the arma0 takes, and the unit's IMU mounting.
    """
    import mocap_truth as mt

    s0, s1 = still_s
    run = s0 + min(2.0, s1 - s0)  # robots/g1_29dof/robot.yaml startup.still_s
    timeline = {"stand": (s0, s1)}
    if skill_s is not None and skill_s > s1:
        timeline["wait"] = (s1, skill_s)
    if skill_s is not None:
        timeline["skill"] = (max(skill_s, s1), end_s)
    else:
        timeline["rest"] = (s1, end_s)
    segment = "skill" if skill_s is not None else "rest"
    dt = 1.0 / args.rate
    first = round(max(0.5, round((timeline[segment][0] - run) / dt) * dt), 3)
    rows = "\n".join(f"    {k}: [{a!r}, {b!r}]" for k, (a, b) in timeline.items())
    truth = ("the truth is the take's (scripts/mocap_truth.py), its velocity and attitude noise as B1's motion "
             "capture's" if has_truth else f"no truth ({why}); these keep the schema's shape")
    lines = [
        f"# Take {name.rsplit('take', 1)[1]} of the BeyondMimic ablation's {args.name.removeprefix('g1_')} bag of a "
        "29-DoF G1 as the estimators read it (SOURCE.md),",
        f"# written by scripts/import_bag.py --takes. Times are in seconds from the take's first cycle "
        f"(dt {round(dt * 1000, 3):g} ms).",
        f"name: {name}", "version: 1", f"robot: {args.robot}", "adapter: rosbag", f"store: {name}.zarr",
        f"# The unit's IMU mounting, datasets/{args.settings_of}/dataset.yaml's: the truth's feet are placed with it.",
        "overrides:", "  imu:", f"    mounting_rpy_rad: [{', '.join(repr(float(v)) for v in mounting)}]",
        f"# Still from {s0} s: every {mt.STILL_BIN_S} s bin with the truth's speed under {mt.STILL_SPEED_MPS} m/s and",
        f"# the gyro's norm under {mt.STILL_RATE_RADPS} rad/s at their 95th percentiles "
        "(mocap_truth.py measured_still).",
        f"still_window_s: [{s0!r}, {s1!r}]",
        "evaluation:", f"  # {truth}.",
        f"  # The skill from {mt.SKILL_LEAD_S} s before the truth's body first turns faster than "
        f"{mt.SKILL_RATE_RADPS} rad/s",
        f"  # or moves faster than {mt.SKILL_SPEED_MPS} m/s, to the take's last whole tenth of a second.",
        "  timeline_s:", rows,
        "  truth_velocity_std_mps: 7.0e-3", "  truth_attitude_std_deg: 0.1", "  drift_window_s: 2.0",
        "  drift_min_distance_m: 0.5", "  yaw_align_s: 1.0", "  tilt_offset_s: 1.0",
        "  tilt_two_offset_every_s: 5.0e-2", "  tilt_nees_two_offset_every_s: 2.4e-2",
        f"  first_part_s: {first!r}  # from the run's start through the {segment}'s start",
        "  bias_settle_s: 2.0", f"  results_segment: {segment}"]
    return "\n".join(lines) + "\n"


def take_source_md(name: str, source: dict, take: dict, checks: dict, has_truth: bool, why: str,
                   command: str) -> str:
    """
    The take's SOURCE.md: where it came from, how it was imported, and the truth's account of itself.
    """
    rows = [("source", f"`{source['archive']}`, sha256 `{source['archive_sha256']}`"),
            ("bag", f"`{source['member']}`"), ("take", f"`{take['member']}`"), ("command", f"`{command}`"),
            ("check", f"`cd datasets/{name} && sha256sum --strict -c MANIFEST.sha256`"),
            ("clock", f"offset {take['offset']:+.4f} s from the mocap PC's clock to the stamps, the two rates' "
                      f"magnitudes correlating at {take['correlation']:.5f}"),
            ("truth", "kept" if has_truth else f"left out: {why}")]
    rows += [(k, f"{v}") for k, v in checks.items()]
    table = "\n".join(f"| {k} | {v} |" for k, v in rows)
    return f"""# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
{table}

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
"""


def take_datasets(args: argparse.Namespace, archive: zipfile.ZipFile, bag: dict, cycles: tuple, source: dict,
                  metadata: bytes | None) -> list[dict]:
    """
    One dataset per OptiTrack take, each with its truth (scripts/mocap_truth.py), every take aligned and calibrated
    with the others. A take's still window is measured from its truth and its gyro, and the calibration and the truth
    are made again on those windows; a take whose clock does not align (mocap_truth.py ALIGNED) or that is not still
    at its start (STILL_MIN_S) keeps no truth, its estimates run all the same.
    """
    import mocap_truth as mt

    from legged_estimation.data.dataset import load_dataset_spec
    from legged_estimation.robot.description import load_robot
    from legged_estimation.robot.kinematics import Kinematics

    sensors, joints, _ = cycles
    dt = 1.0 / args.rate
    mounting = load_dataset_spec(args.settings_of, robot=args.robot).imu.mounting_rpy_rad
    robot = load_robot(args.robot, imu_rpy_rad=mounting)
    kinematics = Kinematics(robot)
    columns = [joints.index(j) for j in robot.joint_names]
    takes = []
    first_s, last_s = sensors["stamp_ns"][0] * 1e-9, sensors["stamp_ns"][-1] * 1e-9
    for i, member in enumerate(args.takes, start=1):
        take = mt.read_take(archive.read(member).decode(), args.mocap_utc_offset_h)
        span = (take["start"] + take["t"][0], take["start"] + take["t"][-1])
        if span[1] < first_s or span[0] > last_s:
            raise SystemExit(f"{member} spans {span[0]:.1f} to {span[1]:.1f} s by its clock, outside the bag's cycles "
                             f"({first_s:.1f} to {last_s:.1f} s)")
        take["name"], take["member"] = f"{args.name}_take{i}", member
        take["offset"], take["correlation"] = mt.align(take, mt.grid_signal(sensors, take, dt, margin_s=3.5))
        mt.cut(take, sensors, dt, columns)
        takes.append(take)
    calibration = mt.calibrate(takes, mt.accel_scale(takes))
    for take in takes:  # the still windows from a first truth, then the calibration and the truth on them
        take["still_s"] = mt.measured_still(mt.truth(take, calibration, kinematics, dt), take, dt)
        take["aligned"] = take["correlation"] >= mt.ALIGNED
    still_ok = [t for t in takes if t["still_s"] is not None]
    calibration = mt.calibrate(takes, mt.accel_scale(still_ok or takes))
    command = " ".join(["scripts/import_bag.py", *sys.argv[1:]])
    out = []
    for take in takes:
        name = take["name"]
        truth = mt.truth(take, calibration, kinematics, dt)
        has_truth = take["aligned"] and take["still_s"] is not None
        why = "; ".join(w for w, bad in ((f"the clock aligns at {take['correlation']:.4f} only", not take["aligned"]),
                                         ("not still for 0.5 s", take["still_s"] is None)) if bad)
        still_s = take["still_s"] or mt.STILL_S
        end_s = int(len(take["t_grid"]) * dt * 10) / 10.0
        skill = mt.skill_start(truth, dt, still_s[1])
        directory = REPO / "datasets" / name
        store = directory / f"{name}.zarr"
        if store.exists():
            raise SystemExit(f"{store} exists: a store is written once")
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "mocap_take.csv").write_bytes(archive.read(take["member"]))
        if metadata is not None:
            (directory / "bag_metadata.yaml").write_bytes(metadata)
        if bag["description"] is not None:
            (directory / "robot_description.urdf").write_bytes(bag["description"].encode("utf-8"))
        extra = mt.store_extra(take, truth, calibration, robot)
        if not has_truth:
            extra["groups"].pop("data/state")
        summary = write_store(store, bag, cycles, args.rate, {**source, "take": take["member"]},
                              interval_ns=take["interval_ns"], extra=extra)
        manifest(directory)
        (directory / "dataset.yaml").write_text(take_dataset_yaml(name, args, mounting, still_s, skill, end_s,
                                                                  has_truth, why))
        (directory / "SOURCE.md").write_text(take_source_md(name, source, take, truth["checks"], has_truth, why,
                                                            command))
        out.append({name: {"offset_s": take["offset"], "correlation": take["correlation"],
                           "samples": len(take["t_grid"]), "still_s": still_s, "skill_s": skill,
                           "truth": has_truth, **truth["checks"], "cycles": summary["cycles_kept"]}})
    print(json.dumps({"calibration": mt.calibration_attrs(calibration)}, indent=1))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("name", help="the dataset's directory under datasets/ (with --takes, its stem)")
    parser.add_argument("--zip", type=Path, help="the archive holding the bag")
    parser.add_argument("--member", help="the bag's path in the archive")
    parser.add_argument("--metadata", help="the bag's metadata.yaml in the archive, copied as bag_metadata.yaml")
    parser.add_argument("--mcap", type=Path, help="the bag as a file")
    parser.add_argument("--rate", type=float, default=500.0, help="the controller's nominal rate, Hz")
    parser.add_argument("--imu", default="base_imu", help="the IMU's hardware interface")
    parser.add_argument("--takes", nargs="+", help="OptiTrack takes in the archive, one dataset each")
    parser.add_argument("--robot", default="g1_29dof", help="with --takes, the description that places the feet")
    parser.add_argument("--settings-of", default="g1_walk",
                        help="with --takes, a dataset of the same unit whose IMU mounting the feet are placed with")
    parser.add_argument("--mocap-utc-offset-h", type=float, default=-7.0,
                        help="with --takes, the mocap PC's clock, hours from UTC (the takes' Capture Start Time)")
    args = parser.parse_args()
    if args.takes and args.zip is None:
        raise SystemExit("--takes reads its takes from the --zip archive")
    directory = REPO / "datasets" / args.name
    store = directory / f"{args.name}.zarr"
    if not args.takes and store.exists():
        raise SystemExit(f"{store} exists: a store is written once")
    metadata = None
    with contextlib.ExitStack() as stack:
        archive = None
        if args.zip is not None:
            archive = stack.enter_context(zipfile.ZipFile(args.zip))
            info = archive.getinfo(args.member)
            source = {"archive": str(args.zip.resolve()), "archive_sha256": sha256_of(args.zip),
                      "archive_bytes": args.zip.stat().st_size, "member": args.member, "member_bytes": info.file_size,
                      "member_crc32": f"{info.CRC:08x}"}
            with archive.open(args.member) as stream:
                bag = read_bag(stream, args.imu)
            if args.metadata:
                metadata = archive.read(args.metadata)
                source["metadata"] = args.metadata
        elif args.mcap is not None:
            source = {"file": str(args.mcap.resolve()), "file_sha256": sha256_of(args.mcap),
                      "file_bytes": args.mcap.stat().st_size}
            with open(args.mcap, "rb") as stream:
                bag = read_bag(stream, args.imu)
        else:
            raise SystemExit("give --zip and --member, or --mcap")
        cycles = sensor_arrays(bag)
        if args.takes:
            print(json.dumps(take_datasets(args, archive, bag, cycles, source, metadata), indent=1))
            return 0
    directory.mkdir(parents=True, exist_ok=True)
    if metadata is not None:
        (directory / "bag_metadata.yaml").write_bytes(metadata)
    summary = write_store(store, bag, cycles, args.rate, source)
    if bag["description"] is not None:
        (directory / "robot_description.urdf").write_bytes(bag["description"].encode("utf-8"))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
