"""
The robot description: robots/b1/robot.yaml read strictly, its URDF checked against the recorded sum, its contact
offsets equal to the dataset's bit for bit, and a reordered description reordering everything after it.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace

import numpy as np
import pytest

from legged_estimation.paths import DATASETS, ROBOTS
from legged_estimation.robot.description import load_robot


@pytest.mark.b1
def test_b1_description():
    robot = load_robot("b1")
    assert robot.m == 4 and robot.n_joints == 12 and robot.imu_frame == "imu_link"
    assert robot.contact_names == ("FR", "FL", "RR", "RL")
    attrs = json.loads((DATASETS / "b1" / "b1.zarr" / ".zattrs").read_text())
    assert list(robot.joint_names) == attrs["joint_names"]
    for c in robot.contacts:
        assert np.array_equal(c.offset_m, np.asarray(attrs["contact_point_offsets_calf_frame_mm"][c.name]) / 1000.0)


@pytest.mark.parametrize("edit,message", [
    (("name: b1", "name: b2"), "name must be"),
    (("FR_thigh_joint, FR_calf_joint,", "FR_thigh_joint, FR_thigh_joint,"), "duplicate joint"),
    (("{name: FL,", "{name: FR,"), "duplicate contact"),
    (("kind: point", "kind: wheel"), "is not one of"),
])
def test_robot_yaml_errors_are_refused(tmp_path, edit, message):
    shutil.copytree(ROBOTS / "b1", tmp_path / "b1")
    path = tmp_path / "b1" / "robot.yaml"
    text = path.read_text()
    assert edit[0] in text
    path.write_text(text.replace(edit[0], edit[1], 1))
    with pytest.raises(ValueError, match=message):
        load_robot("b1", tmp_path)


def test_kinematics_refuses_unknown_frames_and_joints():
    from legged_estimation.robot.kinematics import Kinematics

    robot = load_robot("b1")
    with pytest.raises(ValueError, match="imu_frame"):
        Kinematics(replace(robot, imu_frame="no_such_frame"))
    with pytest.raises(ValueError, match="not a frame"):
        Kinematics(replace(robot, contacts=(replace(robot.contacts[0], frame="no_such"),) + robot.contacts[1:]))
    with pytest.raises(ValueError, match="same joint"):
        Kinematics(replace(robot, contacts=(replace(robot.contacts[0], offset_frame="FR_thigh"),) + robot.contacts[1:]))
    with pytest.raises(ValueError, match="only in joint_names"):
        Kinematics(replace(robot, joint_names=robot.joint_names[:-1] + ("ghost_joint",)))


def test_a_git_lfs_pointer_is_refused(tmp_path):
    from legged_estimation.data import b1
    from legged_estimation.data.dataset import load_dataset_spec

    spec = load_dataset_spec("b1")
    store = tmp_path / spec.store
    store.mkdir()
    (store / ".zattrs").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n")
    with pytest.raises(ValueError, match="git lfs pull"):
        b1.load(replace(spec, directory=tmp_path), load_robot("b1"))


def test_an_edited_urdf_is_refused_until_its_sum_is_recorded(tmp_path):
    shutil.copytree(ROBOTS / "b1", tmp_path / "b1")
    with open(tmp_path / "b1" / "b1.urdf", "a") as f:
        f.write("\n<!-- edited -->\n")
    with pytest.raises(ValueError, match="sha256 differs"):
        load_robot("b1", tmp_path)


def test_with_contacts_reorders_and_refuses_a_non_permutation():
    robot = load_robot("b1")
    swapped = robot.with_contacts(("FL", "FR", "RL", "RR"))
    assert swapped.contact_names == ("FL", "FR", "RL", "RR") and swapped.contacts[0] is robot.contacts[1]
    with pytest.raises(ValueError):
        robot.with_contacts(("FR", "FL", "RR"))
    assert replace(robot).contacts == robot.contacts


def test_the_imu_mounting_turns_b_in_the_kinematics_and_the_dynamics(rng):
    """
    A mounting turns B by R = R(rpy) in the IMU frame's axes: the contact points and their Jacobians are R^T times the
    unmounted ones, the momentum terms are those of the unmounted model at the readings turned back, R w and R f_s, with
    their base rows turned; a description carries it from robot.yaml by default, compares it, and a bad one is refused.
    """
    import pinocchio as pin

    from legged_estimation.robot.dynamics import BASE_DOF, Dynamics
    from legged_estimation.robot.kinematics import Kinematics

    flat = load_robot("g1_29dof")
    assert flat.imu_rpy_rad == (0.0, 0.0, 0.0)
    rpy = (-0.0228585694737, 0.0267719215062, -0.000923111872717)
    turned = load_robot("g1_29dof", imu_rpy_rad=rpy)
    assert turned.imu_rpy_rad == rpy and turned.difference(flat.with_imu_mounting(rpy)) is None
    assert flat.difference(turned).startswith("imu_rpy_rad")
    R = pin.rpy.rpyToMatrix(*rpy)
    q = rng.normal(scale=0.3, size=flat.n_joints)
    (y0, J0), (y1, J1) = Kinematics(flat).contacts(q), Kinematics(turned).contacts(q)
    assert np.abs(y1 - y0 @ R).max() < 1e-15 and np.abs(J1 - np.einsum("xy,mxn->myn", R, J0)).max() < 1e-15
    qd, w, f_s = rng.normal(size=flat.n_joints), rng.normal(size=3), rng.normal(size=3) + [0.0, 0.0, 9.8]
    (p0, b0), (p1, b1) = Dynamics(flat).momentum_terms(q, R @ w, qd, R @ f_s), Dynamics(turned).momentum_terms(q, w, qd,
                                                                                                                f_s)
    assert np.abs(p1[BASE_DOF:] - p0[BASE_DOF:]).max() < 1e-12 and np.abs(b1[BASE_DOF:] - b0[BASE_DOF:]).max() < 1e-12
    for rows in (slice(0, 3), slice(3, 6)):
        assert np.abs(p1[rows] - R.T @ p0[rows]).max() < 1e-12 and np.abs(b1[rows] - R.T @ b0[rows]).max() < 1e-12
    with pytest.raises(ValueError, match="three finite angles"):
        flat.with_imu_mounting((0.0, np.nan, 0.0))


@pytest.mark.b1
def test_the_adapter_follows_the_descriptions_contact_order(b1_recording):
    from legged_estimation.pipeline import load_recording

    robot = b1_recording.sensors.robot
    order = ("RL", "FR", "RR", "FL")
    other = load_recording("b1", robot.with_contacts(order))
    perm = [robot.contact_names.index(n) for n in order]
    assert np.array_equal(other.sensors.contact_signal, b1_recording.sensors.contact_signal[:, perm])
    assert np.array_equal(other.truth.foot_contact_w, b1_recording.truth.foot_contact_w[:, perm])
    assert np.array_equal(other.truth.contact, b1_recording.truth.contact[:, perm])
    assert np.array_equal(other.sensors.q_joint, b1_recording.sensors.q_joint)


@pytest.mark.b1
def test_the_adapter_follows_the_descriptions_joint_order(b1_recording):
    """
    A description listing the joints in another order gets the joint columns in that order, and its kinematics gives
    the same contact points: both map joints by name.
    """
    from legged_estimation.pipeline import load_recording
    from legged_estimation.robot.kinematics import Kinematics

    robot = b1_recording.sensors.robot
    order = tuple(reversed(robot.joint_names))
    other = load_recording("b1", replace(robot, joint_names=order))
    perm = [robot.joint_names.index(n) for n in order]
    assert np.array_equal(other.sensors.q_joint, b1_recording.sensors.q_joint[:, perm])
    k = np.arange(0, other.sensors.steps, 997)
    y_other, J_other = Kinematics(other.sensors.robot).contacts_log(other.sensors.q_joint[k])
    y, J = Kinematics(robot).contacts_log(b1_recording.sensors.q_joint[k])
    assert np.array_equal(y_other, y) and np.array_equal(J_other, J[:, :, :, perm])


@pytest.mark.b1
def test_the_adapter_refuses_offsets_that_differ_from_the_store(b1_recording):
    from legged_estimation.data import b1
    from legged_estimation.data.dataset import load_dataset_spec

    robot = b1_recording.sensors.robot
    moved = replace(robot.contacts[2], offset_m=robot.contacts[2].offset_m + np.array([0.0, 0.0, 1e-12]))
    bad = replace(robot, contacts=robot.contacts[:2] + (moved,) + robot.contacts[3:])
    with pytest.raises(ValueError, match="differs from the store"):
        b1.load(load_dataset_spec("b1"), bad)
