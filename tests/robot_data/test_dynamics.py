r"""
The free-flyer dynamics of robot/dynamics.py against pinocchio's RNEA, by exact identities: the equation of motion sees
the base's translation only through the specific force, and the momentum terms give its joint rows with no second
derivative of a measurement; an armature changes the joints' diagonal only; a base
moved to another frame of the root body is the same body described from there.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pinocchio as pin
import pytest

from legged_estimation.robot.description import load_robot
from legged_estimation.robot.dynamics import BASE_DOF, Dynamics


@pytest.fixture(scope="module")
def dynamics() -> Dynamics:
    return Dynamics(load_robot("b1"))


def _random_motion(dyn: Dynamics, rng: np.random.Generator):
    q_joint = rng.uniform(-1.0, 1.0, dyn.robot.n_joints)
    nu = rng.normal(size=dyn.nv)
    dnu = rng.normal(size=dyn.nv)
    R = pin.rpy.rpyToMatrix(*rng.uniform(-0.5, 0.5, 3))
    return q_joint, nu, dnu, R


def _pin_configuration(dyn: Dynamics, q_joint: np.ndarray, R: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = dyn.q0.copy()
    q[:3], q[3:7] = p, pin.Quaternion(R).coeffs()
    q[dyn.q_index] = q_joint
    return q


def _pin_vector(dyn: Dynamics, v: np.ndarray) -> np.ndarray:
    out = np.empty(dyn.nv)
    out[dyn.rows] = v
    return out


def test_the_equation_of_motion_sees_the_base_only_through_the_specific_force(dynamics, rng):
    """
    RNEA with gravity, the base's whole twist and any pose equals, row for row, RNEA without gravity in the frame that
    moves with the base (v_B = 0), its linear acceleration the specific force: the Galilean and equivalence identity the
    observer rests on.
    """
    model = pin.buildModelFromUrdf(str(dynamics.robot.urdf), pin.JointModelFreeFlyer())
    data = model.createData()
    worst = 0.0
    for _ in range(20):
        q_joint, nu, dnu, R = _random_motion(dynamics, rng)
        q = _pin_configuration(dynamics, q_joint, R, rng.normal(size=3))
        v, a = _pin_vector(dynamics, nu), _pin_vector(dynamics, dnu)
        tau = pin.rnea(model, data, q, v, a)
        f_s = a[:3] + np.cross(v[3:6], v[:3]) - R.T @ model.gravity.linear
        v0, a0 = v.copy(), a.copy()
        v0[:3], a0[:3] = 0.0, f_s
        tau0 = pin.rnea(dynamics.model, dynamics.data, q, v0, a0)
        worst = max(worst, np.max(np.abs(tau - tau0)) / np.max(np.abs(tau)))
    assert worst < 1e-13


def test_the_momentum_terms_are_the_joint_rows(dynamics, rng):
    r"""
    pi_dot + b equals M (f_s, dw, ddq_J) + C nu' nu' in every row, with pi_dot = M dnu' + Mdot nu' and Mdot = C + C^\top
    (an exact identity of pinocchio's Coriolis matrix), nu' = (0, w, dq_J): the observer differentiates pi, never q.
    """
    worst = 0.0
    for _ in range(20):
        q_joint, nu, dnu, R = _random_motion(dynamics, rng)
        w, qd, f_s = nu[3:BASE_DOF], nu[BASE_DOF:], rng.normal(size=3) * 10.0
        dw, qdd = dnu[3:BASE_DOF], dnu[BASE_DOF:]
        pi, b = dynamics.momentum_terms(q_joint, w, qd, f_s)
        q = _pin_configuration(dynamics, q_joint, np.eye(3), np.zeros(3))
        v1 = _pin_vector(dynamics, np.concatenate([np.zeros(3), w, qd]))
        a1 = _pin_vector(dynamics, np.concatenate([f_s, dw, qdd]))
        lhs = pin.rnea(dynamics.model, dynamics.data, q, v1, a1)[dynamics.rows]
        M = dynamics.mass_matrix(q_joint)
        C = pin.computeCoriolisMatrix(dynamics.model, dynamics.data, q, v1)[np.ix_(dynamics.rows, dynamics.rows)]
        nu1 = np.concatenate([np.zeros(3), w, qd])
        dnu1 = np.concatenate([np.zeros(3), dw, qdd])
        pi_dot = M @ dnu1 + (C + C.T) @ nu1
        assert np.allclose(pi, M @ nu1, rtol=0.0, atol=1e-12)
        worst = max(worst, np.max(np.abs(pi_dot + b - lhs)) / np.max(np.abs(lhs)))
    assert worst < 1e-13


def test_the_rows_are_in_sensor_order(dynamics):
    """
    Row 6 + i is the sensor's joint i, mapped by name, as the kinematics maps its columns.
    """
    model = dynamics.model
    for i, name in enumerate(dynamics.robot.joint_names):
        assert dynamics.rows[BASE_DOF + i] == model.joints[model.getJointId(name)].idx_v
    assert sorted(dynamics.rows) == list(range(dynamics.nv))


def test_an_imu_on_a_moving_link_is_refused():
    robot = load_robot("b1")
    with pytest.raises(ValueError, match="moving link"):
        Dynamics(replace(robot, imu_frame="FR_hip"))
    with pytest.raises(ValueError, match="not a frame"):
        Dynamics(replace(robot, imu_frame="nowhere"))


ARMATURE = {"hip": 0.0, "thigh": 0.07, "calf": 0.17}  # kg m^2 by the joint's role, the user's fit on B1's swing phases


def _armature(robot) -> dict[str, float]:
    return {name: ARMATURE[name.split("_")[1]] for name in robot.joint_names}


def test_an_armature_adds_to_the_joints_diagonal_only(dynamics, rng):
    """
    An armature a adds diag(a) to the joints' block of M and nothing elsewhere: b and the base rows of pi stay as they
    were, bit for bit, and the joint rows of pi gain a dq_J.
    """
    armature = _armature(dynamics.robot)
    geared = Dynamics(dynamics.robot, armature_kgm2=armature)
    a = np.array([armature[n] for n in dynamics.robot.joint_names])
    assert np.array_equal(geared.armature, a) and not np.any(dynamics.armature)
    assert not np.any(np.asarray(geared.model.armature)[:BASE_DOF])
    for _ in range(10):
        q = np.tile([0.0, 0.8, -1.6], 4) + rng.uniform(-0.3, 0.3, 12)
        dM = geared.mass_matrix(q) - dynamics.mass_matrix(q)
        assert np.allclose(dM, np.diag(np.concatenate([np.zeros(BASE_DOF), a])), rtol=0.0, atol=1e-14)
        w, qd, f_s = rng.normal(size=3), rng.normal(size=12), rng.normal(size=3) * 10.0
        (pi1, b1), (pi0, b0) = geared.momentum_terms(q, w, qd, f_s), dynamics.momentum_terms(q, w, qd, f_s)
        assert np.array_equal(b1, b0) and np.array_equal(pi1[:BASE_DOF], pi0[:BASE_DOF])
        assert np.allclose(pi1[BASE_DOF:], pi0[BASE_DOF:] + a * qd, rtol=0.0, atol=1e-12)


def test_with_an_armature_the_momentum_terms_are_rneas(rng):
    r"""
    pi_dot + b equals pinocchio's RNEA on the model with the armature, which adds a ddq_J to the joint rows: the
    identity of test_the_momentum_terms_are_the_joint_rows holds with it.
    """
    robot = load_robot("b1")
    geared = Dynamics(robot, armature_kgm2=_armature(robot))
    worst = 0.0
    for _ in range(20):
        q_joint, nu, dnu, _ = _random_motion(geared, rng)
        w, qd, f_s = nu[3:BASE_DOF], nu[BASE_DOF:], rng.normal(size=3) * 10.0
        pi, b = geared.momentum_terms(q_joint, w, qd, f_s)
        q = _pin_configuration(geared, q_joint, np.eye(3), np.zeros(3))
        v1 = _pin_vector(geared, np.concatenate([np.zeros(3), w, qd]))
        a1 = _pin_vector(geared, np.concatenate([f_s, dnu[3:BASE_DOF], dnu[BASE_DOF:]]))
        lhs = pin.rnea(geared.model, geared.data, q, v1, a1)[geared.rows]
        M = geared.mass_matrix(q_joint)
        C = pin.computeCoriolisMatrix(geared.model, geared.data, q, v1)[np.ix_(geared.rows, geared.rows)]
        nu1 = np.concatenate([np.zeros(3), w, qd])
        dnu1 = np.concatenate([np.zeros(3), dnu[3:BASE_DOF], dnu[BASE_DOF:]])
        worst = max(worst, np.max(np.abs(M @ dnu1 + (C + C.T) @ nu1 + b - lhs)) / np.max(np.abs(lhs)))
    assert worst < 1e-13


def test_an_armature_must_name_every_joint_with_a_finite_value():
    robot = load_robot("b1")
    armature = _armature(robot)
    with pytest.raises(ValueError, match="every joint"):
        Dynamics(robot, armature_kgm2={k: v for k, v in armature.items() if k != robot.joint_names[0]})
    with pytest.raises(ValueError, match="every joint"):
        Dynamics(robot, armature_kgm2={**armature, "elbow": 0.0})
    for bad in (-0.1, np.inf, np.nan):
        with pytest.raises(ValueError, match="finite"):
            Dynamics(robot, armature_kgm2={**armature, robot.joint_names[0]: bad})


# frames fixed to B1's root body: moved along it, and moved and turned (robots/b1/b1.urdf)
ROOT_FRAMES = ("FR_hip_rotor", "left_side_camera_link")


def _urdf_model() -> pin.Model:
    model = pin.buildModelFromUrdf(str(load_robot("b1").urdf), pin.JointModelFreeFlyer())
    model.gravity.linear[:] = 0.0
    return model


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    return pin.rpy.rpyToMatrix(*rng.uniform(-np.pi, np.pi, 3))


@pytest.mark.parametrize("frame", ROOT_FRAMES)
def test_a_base_moved_to_a_frame_of_the_root_body_is_the_same_body(frame, rng):
    r"""
    Re-based at a frame fixed to the root body, with T its placement on the root joint, the model is the URDF's seen
    from that frame: at the base pose oM_n = oM_o T, the base twist and acceleration T^-1 . the URDF base's, RNEA's
    joint rows are the URDF's and its base rows T^-1 . the URDF's base wrench, the mass matrix is X^\top M X with
    X = diag(T's action, I), the mass the same; the frame is the base's own, exactly.
    """
    moved = Dynamics(replace(load_robot("b1"), imu_frame=frame))
    model = _urdf_model()
    data = model.createData()
    T = model.frames[model.getFrameId(frame)].placement
    assert np.array_equal(moved.model.frames[moved.model.getFrameId(frame)].placement.homogeneous, np.eye(4))
    X = np.eye(moved.nv)
    X[:6, :6] = T.action
    worst = {"rnea": 0.0, "mass_matrix": 0.0}
    for _ in range(10):
        q_n = moved.q0.copy()
        q_n[:7] = pin.SE3ToXYZQUAT(pin.SE3(_random_rotation(rng), rng.normal(size=3)))
        q_n[moved.q_index] = rng.uniform(-1.0, 1.0, moved.robot.n_joints)
        v_n, a_n = rng.normal(size=moved.nv), rng.normal(size=moved.nv)
        q_o, v_o, a_o = q_n.copy(), v_n.copy(), a_n.copy()
        q_o[:7] = pin.SE3ToXYZQUAT(pin.XYZQUATToSE3(q_n[:7]) * T.inverse())
        v_o[:6] = T.act(pin.Motion(v_n[:6])).vector
        a_o[:6] = T.act(pin.Motion(a_n[:6])).vector
        tau_n = pin.rnea(moved.model, moved.data, q_n, v_n, a_n)
        tau_o = pin.rnea(model, data, q_o, v_o, a_o)
        expected = np.concatenate([T.actInv(pin.Force(tau_o[:6])).vector, tau_o[6:]])
        worst["rnea"] = max(worst["rnea"], np.max(np.abs(tau_n - expected)) / np.max(np.abs(tau_o)))
        M_n = pin.crba(moved.model, moved.data, q_n)
        M_o = pin.crba(model, data, q_o)
        M_n, M_o = (np.triu(M) + np.triu(M, 1).T for M in (M_n, M_o))
        worst["mass_matrix"] = max(worst["mass_matrix"], np.max(np.abs(M_n - X.T @ M_o @ X)) / np.max(np.abs(M_o)))
    assert worst["rnea"] < 1e-13 and worst["mass_matrix"] < 1e-13, worst
    assert abs(moved.mass - sum(i.mass for i in model.inertias)) < 1e-12


@pytest.mark.parametrize("frame", ROOT_FRAMES)
def test_moved_to_the_imu_the_momentum_terms_are_the_urdfs_rnea(frame, rng):
    r"""
    pi_dot + b of a Dynamics whose IMU is offset on the root body equals the URDF model's RNEA, without gravity, for the
    motion it describes: the IMU at rest in the frame that moves with it, turning at w, accelerating at f_s; the joint
    rows are the URDF's and the base rows T^-1 . its base wrench.
    """
    robot = replace(load_robot("b1"), imu_frame=frame)
    moved = Dynamics(robot)
    model = _urdf_model()
    data = model.createData()
    T = model.frames[model.getFrameId(frame)].placement
    worst = 0.0
    for _ in range(20):
        q_joint, nu, dnu, _ = _random_motion(moved, rng)
        w, qd, f_s = nu[3:BASE_DOF], nu[BASE_DOF:], rng.normal(size=3) * 10.0
        dw, qdd = dnu[3:BASE_DOF], dnu[BASE_DOF:]
        pi, b = moved.momentum_terms(q_joint, w, qd, f_s)
        q = _pin_configuration(moved, q_joint, np.eye(3), np.zeros(3))
        nu1, dnu1 = np.concatenate([np.zeros(3), w, qd]), np.concatenate([np.zeros(3), dw, qdd])
        M = moved.mass_matrix(q_joint)
        C = pin.computeCoriolisMatrix(moved.model, moved.data, q, _pin_vector(moved, nu1))
        C = C[np.ix_(moved.rows, moved.rows)]
        lhs = M @ dnu1 + (C + C.T) @ nu1 + b
        q_o = q.copy()
        q_o[:7] = pin.SE3ToXYZQUAT(T.inverse())
        v_o, a_o = _pin_vector(moved, nu1), _pin_vector(moved, np.concatenate([f_s, dw, qdd]))
        v_o[:6] = T.act(pin.Motion(np.zeros(3), w)).vector
        a_o[:6] = T.act(pin.Motion(f_s, dw)).vector
        tau_o = pin.rnea(model, data, q_o, v_o, a_o)
        expected = np.concatenate([T.actInv(pin.Force(tau_o[:6])).vector, tau_o[moved.v_index]])
        worst = max(worst, np.max(np.abs(lhs - expected)) / np.max(np.abs(expected)))
    assert worst < 1e-13


def test_an_imu_at_the_roots_origin_leaves_the_model_as_the_urdfs():
    """
    B1's IMU is its root's origin with no rotation: re-basing does nothing, every inertia, joint and frame placement is
    the URDF model's bit for bit.
    """
    dyn, model = Dynamics(load_robot("b1")), _urdf_model()
    for a, b in zip(dyn.model.inertias, model.inertias, strict=True):
        assert a.mass == b.mass and np.array_equal(a.lever, b.lever) and np.array_equal(a.inertia, b.inertia)
    for a, b in zip(dyn.model.jointPlacements, model.jointPlacements, strict=True):
        assert np.array_equal(a.homogeneous, b.homogeneous)
    for a, b in zip(dyn.model.frames, model.frames, strict=True):
        assert np.array_equal(a.placement.homogeneous, b.placement.homogeneous)


@pytest.mark.parametrize("frame", ROOT_FRAMES)
def test_the_kinematics_and_the_moved_base_see_the_same_contacts(frame, rng):
    """
    The kinematics (its own fixed-base model, robot/kinematics.py) puts each contact point in the IMU frame where the
    re-based free flyer at the identity does, and its Jacobian's joint columns are the free flyer's point Jacobian's.
    """
    from legged_estimation.robot.kinematics import Kinematics

    robot = replace(load_robot("b1"), imu_frame=frame)
    moved, kin = Dynamics(robot), Kinematics(robot)
    model = pin.Model(moved.model)
    ids = []
    for c in robot.contacts:
        foot, axes = model.frames[model.getFrameId(c.frame)], model.frames[model.getFrameId(c.offset_frame)]
        assert foot.parentJoint == axes.parentJoint
        point = foot.placement.translation + axes.placement.rotation @ np.asarray(c.offset_m)
        ids.append(model.addFrame(pin.Frame(f"{c.name}_point", foot.parentJoint, pin.SE3(np.eye(3), point),
                                            pin.FrameType.OP_FRAME)))
    data = model.createData()
    for _ in range(5):
        q_joint = np.tile([0.0, 0.8, -1.6], 4) + rng.uniform(-0.3, 0.3, 12)
        q = _pin_configuration(moved, q_joint, np.eye(3), np.zeros(3))
        y, J = kin.contacts(q_joint)
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacements(model, data)
        for i, fid in enumerate(ids):
            assert np.allclose(data.oMf[fid].translation, y[i], rtol=0.0, atol=1e-14)
            J_ff = pin.getFrameJacobian(model, data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3]
            assert np.allclose(J_ff[:, moved.v_index], J[i], rtol=0.0, atol=1e-14)
