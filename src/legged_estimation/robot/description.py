r"""
A robot as the estimators see it: a URDF, the joints in sensor order, the contacts in the estimators' leg order, and
the frame B whose origin and axes the IMU readings and the kinematics are expressed in: the URDF's IMU frame turned by
the unit's mounting (robot.yaml imu.mounting_rpy_rad, a dataset's override; robot/kinematics.py urdf_model).

A robot is a description, never a subclass: a new robot adds robots/<name>/ (its model files and robot.yaml) and
nothing in the estimators changes. A contact point is fixed to a URDF frame:

    p_C = origin(frame) + R(offset_frame) offset_m      offset given in the axes of offset_frame, in metres

Only point contacts exist; a flat (6-D) contact is reserved for flat feet and refused.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

from legged_estimation.config import Reader, load_yaml
from legged_estimation.paths import ROBOTS
from legged_estimation.digests import sha256

ContactKind = Literal["point", "flat"]


@dataclass(frozen=True)
class ContactSpec:
    """
    One contact of the robot.
    """

    name: str  # "FR"
    kind: ContactKind  # "point"; "flat" is reserved for flat feet (G1) and not implemented
    frame: str  # URDF frame whose origin the offset starts from, e.g. "FR_foot"
    offset_frame: str  # URDF frame whose axes the offset is written in, rigidly attached to frame, e.g. "FR_calf"
    offset_m: np.ndarray  # the offset, m, shape (3,)


@dataclass(frozen=True)
class RobotDescription:
    """
    The robot: model file, joint order, contacts and the IMU frame.
    """

    name: str
    directory: Path
    urdf: Path
    urdf_sha256: str
    imu_frame: str  # the URDF frame of the IMU: B's origin, and its axes before the mounting
    joint_names: tuple[str, ...]  # sensor order; mapped to pinocchio by name, never by index
    contacts: tuple[ContactSpec, ...]  # m = len(contacts); this order is the estimators' leg order
    imu_rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)  # B's axes in imu_frame's, URDF rpy: the unit's mounting

    @property
    def m(self) -> int:
        """
        Number of contacts.
        """
        return len(self.contacts)

    @property
    def n_joints(self) -> int:
        """
        Number of joints read by the sensors.
        """
        return len(self.joint_names)

    @property
    def contact_names(self) -> tuple[str, ...]:
        """
        The contacts' names in leg order.
        """
        return tuple(c.name for c in self.contacts)

    def with_contacts(self, order: tuple[str, ...]) -> RobotDescription:
        """
        Returns the same robot with its contacts reordered (the leg-permutation check of the brief).
        Args:
            - order: every contact name once, in the new leg order
        Returns:
            - the reordered description
        """
        by_name = {c.name: c for c in self.contacts}
        if sorted(order) != sorted(by_name):
            raise ValueError(f"{order} is not a permutation of {tuple(by_name)}")
        return replace(self, contacts=tuple(by_name[n] for n in order))

    def with_imu_mounting(self, rpy_rad: Sequence[float]) -> RobotDescription:
        """
        Returns the same robot with its IMU mounted at another angle.
        Args:
            - rpy_rad: B's axes in imu_frame's, URDF rpy, rad, three values
        Returns:
            - the description
        """
        rpy = tuple(float(v) for v in rpy_rad)
        if len(rpy) != 3 or not all(np.isfinite(rpy)):
            raise ValueError(f"an IMU mounting is three finite angles, got {rpy_rad}")
        return replace(self, imu_rpy_rad=rpy)

    def difference(self, other: RobotDescription) -> str | None:
        """
        Returns the first difference between two descriptions that changes a measurement, or None: the model file, the
        IMU frame, the joint order and every contact field (offsets compared bit for bit).
        """
        for field in ("urdf_sha256", "imu_frame", "imu_rpy_rad", "joint_names"):
            if getattr(self, field) != getattr(other, field):
                return f"{field}: {getattr(self, field)!r} and {getattr(other, field)!r}"
        if self.contact_names != other.contact_names:
            return f"contacts: {self.contact_names} and {other.contact_names}"
        for a, b in zip(self.contacts, other.contacts):
            for field in ("kind", "frame", "offset_frame"):
                if getattr(a, field) != getattr(b, field):
                    return f"contact {a.name} {field}: {getattr(a, field)!r} and {getattr(b, field)!r}"
            if np.asarray(a.offset_m).tobytes() != np.asarray(b.offset_m).tobytes():
                return f"contact {a.name} offset_m: {a.offset_m} and {b.offset_m}"
        return None


SETTINGS = ("imu", "frontend", "clock", "startup", "online")  # robot.yaml's other sections, data/dataset.py's


def load_robot(name: str, robots_dir: Path = ROBOTS, imu_rpy_rad: Sequence[float] | None = None) -> RobotDescription:
    """
    Reads robots/<name>/robot.yaml's description and checks the URDF against its recorded sha256.
    Args:
        - name: robot name
        - robots_dir: the robots directory
        - imu_rpy_rad: the IMU's mounting, URDF rpy, rad (default: robot.yaml's imu.mounting_rpy_rad)
    Returns:
        - the description
    """
    directory = Path(robots_dir) / name
    r = Reader(load_yaml(directory / "robot.yaml"), f"robots/{name}/robot.yaml")
    if r.str("name") != name:
        raise ValueError(f"{r.where}: name must be {name!r}")
    urdf = directory / r.str("urdf")
    recorded = r.str("urdf_sha256")
    if sha256(urdf) != recorded:
        raise ValueError(f"{urdf}: sha256 differs from urdf_sha256 in {r.where}; record the edited model's sum")
    imu_frame = r.str("imu_frame")
    joint_names = r.strs("joint_names")
    if len(set(joint_names)) != len(joint_names):
        raise ValueError(f"{r.where}.joint_names: duplicate joint names")
    contacts = []
    for c in r.items("contacts"):
        spec = ContactSpec(name=c.str("name"), kind=c.str("kind", ("point", "flat")), frame=c.str("frame"),
                           offset_frame=c.str("offset_frame"), offset_m=c.floats("offset_m", (3,)))
        c.done()
        contacts.append(spec)
    if len({c.name for c in contacts}) != len(contacts):
        raise ValueError(f"{r.where}.contacts: duplicate contact names")
    own = r.section("imu").floats("mounting_rpy_rad", (3,))  # the section's other keys are the settings'
    for key in SETTINGS[1:]:
        r.raw(key)
    r.done()
    robot = RobotDescription(name, directory, urdf, recorded, imu_frame, joint_names, tuple(contacts))
    return robot.with_imu_mounting(own if imu_rpy_rad is None else imu_rpy_rad)
