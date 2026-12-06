r"""
Kinematics: the contact point against the dataset's truth, the Jacobian against CasADi's exact derivative of the same
pinocchio model (never finite differences), with the IMU frame at the root (B1) and on a moving frame (a chain that
shares a joint), and a reordered description reordering the result.
"""

from __future__ import annotations

from dataclasses import replace

import casadi as ca
import numpy as np
import pytest

cpin = pytest.importorskip("pinocchio.casadi", reason="pinocchio's CasADi bindings, in conda-forge's build "
                           "(environment.yml); the PyPI wheel has none")

from legged_estimation.data.dataset import load_estimation  # noqa: E402
from legged_estimation.models.sensors import kinematic_covariance  # noqa: E402
from legged_estimation.robot.description import load_robot  # noqa: E402
from legged_estimation.robot.kinematics import Kinematics  # noqa: E402
from bounds import assert_cmp


def _ad_oracle(kin: Kinematics) -> ca.Function:
    """
    y_i = R_WI^T (p_C - p_I) for every contact and dy/dq over the pinocchio joints, by CasADi AD.
    """
    cmodel = cpin.Model(kin.model)
    cdata = cmodel.createData()
    q = ca.SX.sym("q", kin.model.nq)
    cpin.framesForwardKinematics(cmodel, cdata, q)
    oMi = cdata.oMf[kin.imu_id]
    ys = [ca.mtimes(oMi.rotation.T, cdata.oMf[f].translation - oMi.translation) for f in kin.contact_ids]
    y = ca.vertcat(*ys)
    return ca.Function("y", [q], [y, ca.jacobian(y, q)])


def _compare(kin: Kinematics, q_sensor: np.ndarray) -> tuple[float, float]:
    oracle = _ad_oracle(kin)
    y, J = kin.contacts(q_sensor)
    y_ad, J_ad = (np.array(v) for v in oracle(q_sensor[kin.pin_of_sensor]))
    J_ad_sensor = np.zeros_like(J_ad)
    J_ad_sensor[:, kin.sensor_column] = J_ad
    ey = float(np.abs(y.ravel() - y_ad.ravel()).max())
    eJ = float(np.abs(J.reshape(-1, J.shape[2]) - J_ad_sensor).max())
    return ey, eJ


@pytest.mark.b1
def test_contact_point_matches_the_truth(b1_recording):
    kin = Kinematics(b1_recording.sensors.robot)
    k = np.arange(0, b1_recording.sensors.steps, 37)
    y, _ = kin.contacts_log(b1_recording.sensors.q_joint[k])
    tr = b1_recording.truth
    y_truth = np.einsum("kji,kfj->kfi", tr.R_WB[k], tr.foot_contact_w[k] - tr.p[k][:, None, :])
    assert_cmp("kinematics.y_vs_truth.max_abs_m", float(np.abs(y - y_truth).max()), 1e-12, note="every 37th sample")


@pytest.mark.b1
def test_jacobian_is_the_exact_derivative_on_the_log(b1_recording, rng):
    kin = Kinematics(b1_recording.sensors.robot)
    worst_y = worst_J = 0.0
    samples = [b1_recording.sensors.q_joint[k] for k in (0, 12345, 30000)]
    samples += [b1_recording.sensors.q_joint[20000] + rng.normal(0.0, 0.3, 12) for _ in range(3)]
    for q in samples:
        ey, eJ = _compare(kin, q)
        worst_y, worst_J = max(worst_y, ey), max(worst_J, eJ)
        _, J = kin.contacts(q)
        for i in range(4):
            other = [c for c in range(12) if c not in range(3 * i, 3 * i + 3)]
            assert np.abs(J[i][:, other]).max() == 0.0, "a foot depends on its own leg only"
    assert_cmp("kinematics.y_vs_ad.max_abs_m", worst_y, 1e-14)
    assert_cmp("kinematics.J_vs_ad.max_abs", worst_J, 1e-13)


def test_imu_on_a_moving_frame_couples_the_chains(rng):
    r"""
    The IMU on the FR hip link: the FR foot no longer depends on the FR hip joint, exactly (the Jacobian difference of a
    joint that moves both frames cancels only to rounding, so the column is set to zero), and the other feet do.
    """
    robot = replace(load_robot("b1"), imu_frame="FR_hip")
    kin = Kinematics(robot)
    hip = robot.joint_names.index("FR_hip_joint")
    noise = load_estimation("b1", "hartley").kinematics
    for _ in range(20):
        q = np.array([0.0, 0.8, -1.6] * 4) + rng.normal(0.0, 0.3, 12)
        ey, eJ = _compare(kin, q)
        assert ey <= 1e-14 and eJ <= 1e-13
        _, J = kin.contacts(q)
        assert np.abs(J[0][:, hip]).max() == 0.0, "the FR foot does not move relative to its own hip link"
        assert np.abs(J[1][:, hip]).max() > 1e-2, "the FL foot moves relative to the FR hip link"
        assert np.abs(kinematic_covariance(J[[0, 1]], noise)[:3, 3:]).max() == 0.0, "disjoint paths: uncorrelated"
        R = kinematic_covariance(J[[1, 2]], noise)
        assert np.abs(R[:3, 3:]).max() > 0.0, "two chains through the shared hip joint are correlated"
        assert np.allclose(R[:3, 3:], noise.sigma2_q * J[1] @ J[2].T, rtol=0.0, atol=1e-18)


@pytest.mark.parametrize("imu_frame", ["FR_hip", "FR_thigh"])
def test_joints_off_the_path_have_exactly_zero_columns(rng, imu_frame):
    r"""
    Over 200 poses: a joint on the supports of both frames, or of neither, has a zero column, exactly, and the two
    contacts whose paths share no joint (FR and FL) are exactly uncorrelated.
    """
    robot = replace(load_robot("b1"), imu_frame=imu_frame)
    kin = Kinematics(robot)
    noise = load_estimation("b1", "hartley").kinematics
    shared = [robot.joint_names.index(n) for n in ("FR_hip_joint", "FR_thigh_joint")[: 1 + (imu_frame == "FR_thigh")]]
    for _ in range(200):
        q = np.array([0.0, 0.8, -1.6] * 4) + rng.normal(0.0, 0.3, 12)
        _, J = kin.contacts(q)
        assert np.abs(J[0][:, shared]).max() == 0.0
        assert np.abs(J[0][:, 3:]).max() == 0.0
        assert np.abs(kinematic_covariance(J[[0, 1]], noise)[:3, 3:]).max() == 0.0


def test_the_offset_is_written_in_the_offset_frames_axes(tmp_path, rng):
    r"""
    On a URDF whose FR foot frame is rotated against the calf: with frame FR_calf and offset_frame FR_foot, the point is
    p_C = origin(FR_calf) + R(FR_foot) offset (neither the rotation of frame nor none at all), and its Jacobian is the
    exact derivative.
    """
    robot = load_robot("b1")
    text = robot.urdf.read_text()
    joint = '<joint name="FR_foot_fixed" type="fixed">\n    <origin rpy="0 0 0" xyz="0 0 -0.35"/>'
    assert text.count(joint) == 1
    urdf = tmp_path / "rotated.urdf"
    urdf.write_text(text.replace(joint, joint.replace('rpy="0 0 0"', 'rpy="0.3 -0.2 0.5"')))
    fr = replace(robot.contacts[0], frame="FR_calf", offset_frame="FR_foot")
    rotated = replace(robot, urdf=urdf, contacts=(fr, *robot.contacts[1:]))
    kin = Kinematics(rotated)
    q = np.array([0.0, 0.8, -1.6] * 4) + rng.normal(0.0, 0.3, 12)
    y, _ = kin.contacts(q)
    data = kin.model.createData()
    import pinocchio as pin

    pin.framesForwardKinematics(kin.model, data, q[kin.pin_of_sensor])
    origin = data.oMf[kin.model.getFrameId("FR_calf")].translation
    axes = data.oMf[kin.model.getFrameId("FR_foot")].rotation
    assert np.abs(y[0] - (origin + axes @ fr.offset_m)).max() <= 1e-15
    assert np.abs(y[0] - (origin + data.oMf[kin.model.getFrameId("FR_calf")].rotation @ fr.offset_m)).max() > 1e-4
    assert np.abs(y[0] - (origin + fr.offset_m)).max() > 1e-4
    ey, eJ = _compare(kin, q)
    assert ey <= 1e-14 and eJ <= 1e-13


def test_reordered_contacts_reorder_the_result(rng):
    robot = load_robot("b1")
    order = ("RL", "FR", "RR", "FL")
    q = np.array([0.0, 0.8, -1.6] * 4) + rng.normal(0.0, 0.3, 12)
    y, J = Kinematics(robot).contacts(q)
    y2, J2 = Kinematics(robot.with_contacts(order)).contacts(q)
    perm = [robot.contact_names.index(n) for n in order]
    assert np.array_equal(y2, y[perm]) and np.array_equal(J2, J[perm])


def test_flat_contacts_are_refused():
    robot = load_robot("b1")
    flat = replace(robot, contacts=(replace(robot.contacts[0], kind="flat"),) + robot.contacts[1:])
    with pytest.raises(ValueError, match="not implemented"):
        Kinematics(flat)
