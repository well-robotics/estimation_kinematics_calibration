r"""
The adapter of the Unitree B1 dataset (datasets/b1/: a zarr format 2 store, README.md there).

It reads the onboard sensors into a SensorLog and the ground truth (data/state) into a Truth, both reordered by name to
the robot description: joints to robot.yaml's joint order, legs to its contact order. The robot model and the contact
offsets come from robots/b1/robot.yaml, never from the store's attrs; the adapter checks that the offsets equal the
attrs' bit for bit and that the robot's B is the URDF root, whose pose the truth is (no mounting turns it).

    R_WB = quaternion (w, x, y, z), body to world, by the explicit formula      not renormalized (|q| = 1 to 3e-16)
"""

from __future__ import annotations

import numpy as np
import zarr

from legged_estimation.data.dataset import DatasetSpec, is_lfs_pointer
from legged_estimation.data.log import Recording, SensorLog, Truth
from legged_estimation.robot.description import RobotDescription
from legged_estimation.robot.kinematics import frame_at_root


def quaternion_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """
    Converts unit quaternions (w, x, y, z), body to world, to rotation matrices.
    Args:
        - q: quaternions, shape (..., 4)
    Returns:
        - R_WB, shape (..., 3, 3)
    """
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def load(spec: DatasetSpec, robot: RobotDescription) -> Recording:
    """
    Reads the B1 store.
    Args:
        - spec: datasets/b1/dataset.yaml
        - robot: the robot description (its joint and contact orders are the output's)
    Returns:
        - the recording
    """
    if spec.robot != robot.name:
        raise ValueError(f"dataset {spec.name} is recorded on {spec.robot!r}, not {robot.name!r}")
    if is_lfs_pointer(spec.directory / spec.store / ".zattrs"):
        raise ValueError(f"{spec.directory / spec.store} holds Git LFS pointers, not the data: run git lfs pull")
    root = zarr.open_group(str(spec.directory / spec.store), mode="r")
    attrs = dict(root.attrs)
    sensor = {k: np.asarray(v[:]) for k, v in root["data/sensor"].arrays()}
    state = {k: np.asarray(v[:]) for k, v in root["data/state"].arrays()}
    legs = list(attrs["leg_order"])
    if sorted(legs) != sorted(robot.contact_names):
        raise ValueError(f"store legs {legs} differ from robot contacts {robot.contact_names}")
    leg = [legs.index(n) for n in robot.contact_names]
    joints = list(attrs["joint_names"])
    if sorted(joints) != sorted(robot.joint_names):
        raise ValueError(f"store joints {joints} differ from robot joint_names {robot.joint_names}")
    joint = [joints.index(n) for n in robot.joint_names]
    offsets = attrs["contact_point_offsets_calf_frame_mm"]
    for c in robot.contacts:
        stored = np.asarray(offsets[c.name], dtype=float) / 1000.0
        if not np.array_equal(stored, c.offset_m):
            raise ValueError(f"contact {c.name}: robot.yaml offset {c.offset_m} differs from the store's {stored}")
    if not frame_at_root(robot, robot.imu_frame):
        raise ValueError(f"the store's truth is the pose of the URDF root (trunk); the robot's B {robot.imu_frame!r} "
                         f"turned by {robot.imu_rpy_rad} rad is not fixed there with an identity placement")
    steps_ = state["base_pos_w"].shape[0]

    def per_leg(a: np.ndarray) -> np.ndarray:
        return a.reshape(steps_, len(legs), 3)[:, leg]

    log = SensorLog(
        robot=robot,
        dt=float(attrs["dt"]),
        t=np.asarray(root["data/time"][:]),
        acc=sensor["imu_acc_b"],
        gyro=sensor["imu_gyro_b"],
        q_joint=sensor["joint_pos"][:, joint],
        contact_signal=sensor["foot_force"][:, leg],
        qd_joint=sensor["joint_vel"][:, joint],
        tau_joint=sensor["joint_tau"][:, joint],
    )
    truth = Truth(
        p=state["base_pos_w"],
        R_WB=quaternion_wxyz_to_matrix(state["base_quat_wxyz"]),
        v_w=state["base_linvel_w"],
        v_b=state["base_linvel_b"],
        w_b=state["base_angvel_b"],
        foot_contact_w=per_leg(state["foot_contact_pos_w"]),
        foot_contact_vel_w=per_leg(state["foot_contact_vel_w"]),
        foot_w=per_leg(state["foot_pos_w"]),
        contact=state["contact"].astype(bool)[:, leg],
        velocity_kernel=np.asarray(attrs["velocity_kernel"]["coefficients"], dtype=float),
    )
    return Recording(sensors=log, truth=truth, spec=spec)
