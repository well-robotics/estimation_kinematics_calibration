r"""
The two G1 descriptions (robots/g1_29dof, robots/g1_23dof): two point feet on the pelvis IMU, the Jacobian against
CasADi's exact derivative of the same pinocchio model (never finite differences), each foot on its own leg only, the
23-DoF's legs equal to the 29-DoF's, the dynamics at the pelvis IMU and refused at the torso's, and the contact front
end recovering the feet's forces on a log drawn on each model.
"""

from __future__ import annotations

from dataclasses import replace

import casadi as ca
import numpy as np
import pytest

cpin = pytest.importorskip("pinocchio.casadi", reason="pinocchio's CasADi bindings, in conda-forge's build "
                           "(environment.yml); the PyPI wheel has none")

from frontend_logs import DT, consistent_log  # noqa: E402
from legged_estimation.data import frontend as fe  # noqa: E402
from legged_estimation.data.dataset import FrontendSpec, load_estimation  # noqa: E402
from legged_estimation.models.sensors import kinematic_covariance  # noqa: E402
from legged_estimation.paths import ROBOTS as ROBOTS_DIR  # noqa: E402
from legged_estimation.robot.description import load_robot  # noqa: E402
from legged_estimation.robot.dynamics import Dynamics  # noqa: E402
from legged_estimation.robot.kinematics import Kinematics  # noqa: E402

ALL_ROBOTS = {"g1_29dof": 29, "g1_23dof": 23}
ROBOTS = {k: v for k, v in ALL_ROBOTS.items() if (ROBOTS_DIR / k / "robot.yaml").is_file()}
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
# the hardware interface's initial pose (robots/g1_29dof/urdf/g1/ros2_control.xacro), the other joints at 0
STANDING = {"hip_pitch": -0.1, "knee": 0.3, "ankle_pitch": -0.2, "shoulder_pitch": 0.2, "elbow": 1.28}
FORCES = np.array([[3.0, -2.0, 170.0], [-4.0, 1.0, 160.0]])  # N on each foot, about standing's share of 33 kg


def _leg(robot, side: str) -> list[int]:
    return [robot.joint_names.index(f"{side}_{j}_joint") for j in LEG]


def _standing(robot) -> np.ndarray:
    return np.array([next((v for k, v in STANDING.items() if f"_{k}_" in name), 0.0) for name in robot.joint_names])


def _ad_oracle(kin: Kinematics) -> ca.Function:
    """
    y_i = R_WI^T (p_C - p_I) for every contact and dy/dq over the pinocchio joints, by CasADi AD.
    """
    cmodel = cpin.Model(kin.model)
    cdata = cmodel.createData()
    q = ca.SX.sym("q", kin.model.nq)
    cpin.framesForwardKinematics(cmodel, cdata, q)
    oMi = cdata.oMf[kin.imu_id]
    y = ca.vertcat(*[ca.mtimes(oMi.rotation.T, cdata.oMf[f].translation - oMi.translation) for f in kin.contact_ids])
    return ca.Function("y", [q], [y, ca.jacobian(y, q)])


@pytest.mark.parametrize("name", list(ROBOTS))
def test_each_description_has_two_point_feet_on_the_pelvis_imu(name):
    robot = load_robot(name)
    assert robot.n_joints == ROBOTS[name] and robot.m == 2 and robot.imu_frame == "imu_in_pelvis"
    assert robot.contact_names == ("left_foot", "right_foot")
    assert [c.frame for c in robot.contacts] == ["LL_FOOT", "LR_FOOT"]
    Kinematics(robot)  # the URDF's movable joints are exactly the logged ones, each of one degree of freedom


@pytest.mark.parametrize("name", list(ROBOTS))
def test_the_jacobian_is_the_exact_derivative_and_each_foot_reads_its_own_leg(name, rng):
    robot = load_robot(name)
    kin = Kinematics(robot)
    oracle = _ad_oracle(kin)
    worst_y = worst_J = 0.0
    for q in [_standing(robot)] + [_standing(robot) + rng.normal(0.0, 0.3, robot.n_joints) for _ in range(5)]:
        y, J = kin.contacts(q)
        y_ad, J_ad = (np.array(v) for v in oracle(q[kin.pin_of_sensor]))
        J_ad_sensor = np.zeros_like(J_ad)
        J_ad_sensor[:, kin.sensor_column] = J_ad
        worst_y = max(worst_y, float(np.abs(y.ravel() - y_ad.ravel()).max()))
        worst_J = max(worst_J, float(np.abs(J.reshape(-1, J.shape[2]) - J_ad_sensor).max()))
        for i, side in enumerate(("left", "right")):
            others = [c for c in range(robot.n_joints) if c not in _leg(robot, side)]
            assert np.abs(J[i][:, others]).max() == 0.0, "a foot depends on its own leg only"
        R = kinematic_covariance(J, load_estimation("b1", "hartley").kinematics)
        assert np.abs(R[:3, 3:]).max() == 0.0, "the two feet's kinematic noise is independent"
    assert worst_y < 1e-14 and worst_J < 1e-13, (worst_y, worst_J)


def test_the_23dof_legs_are_the_29dofs(rng):
    """
    The same joint angles put the 23-DoF's feet where the 29-DoF's are, with the same Jacobian: their legs, sole frames
    and pelvis IMU frames are the same in the URDFs (robots/g1_23dof/SOURCE.md), and a unit's mounting turns both
    alike (the BeyondMimic unit's here, as a dataset's override gives it to either).
    """
    if "g1_23dof" not in ROBOTS:
        pytest.skip("robots/g1_23dof is not present")
    rpy = (-0.0228585694737, 0.0267719215062, -0.000923111872717)
    r29, r23 = load_robot("g1_29dof", imu_rpy_rad=rpy), load_robot("g1_23dof", imu_rpy_rad=rpy)
    k29, k23 = Kinematics(r29), Kinematics(r23)
    i29, i23 = k29.model.frames[k29.imu_id].placement, k23.model.frames[k23.imu_id].placement
    assert np.array_equal(i29.translation, i23.translation)
    turn = i29.rotation.T @ i23.rotation
    assert np.abs(turn - np.eye(3)).max() < 1e-15
    legs = [r29.joint_names[c] for side in ("left", "right") for c in _leg(r29, side)]
    for _ in range(20):
        angles = dict(zip(r29.joint_names, rng.uniform(-0.6, 0.6, r29.n_joints)))
        y29, J29 = k29.contacts(np.array([angles[j] for j in r29.joint_names]))
        y23, J23 = k23.contacts(np.array([angles[j] for j in r23.joint_names]))
        assert np.abs(y29 - np.einsum("ij,mj->mi", turn, y23)).max() < 1e-15
        J23_legs = J23[:, :, [r23.joint_names.index(j) for j in legs]]
        assert np.abs(J29[:, :, [r29.joint_names.index(j) for j in legs]]
                      - np.einsum("ij,mjn->min", turn, J23_legs)).max() < 1e-15


@pytest.mark.parametrize("name", list(ROBOTS))
def test_the_dynamics_take_the_pelvis_imu_and_refuse_the_torsos(name):
    robot = load_robot(name)
    Dynamics(robot)
    with pytest.raises(ValueError, match="moving link"):
        Dynamics(replace(robot, imu_frame="imu_in_torso"))


@pytest.mark.parametrize("name", list(ROBOTS))
def test_the_front_end_recovers_the_feet_forces_of_a_log_drawn_on_the_model(name):
    """
    At rest the front end returns each foot's force from the first sample: for a point on a leg of six joints it is a
    least-squares force, exact when the torques hold a force without a moment. Moving, its momentum residual follows the
    observer's low-pass of J^T f up to the backward difference of the momentum, under 1 N m against generalized forces
    of up to about 46 N m (measured 0.71 N m on both models).
    """
    robot = load_robot(name)
    kin = Kinematics(robot)
    armature = {joint: 0.01 for joint in robot.joint_names}
    geared = Dynamics(robot, armature_kgm2=armature)
    settings = FrontendSpec(gain_per_s=75.0, armature_kgm2=armature, normal="specific_force", enter_n=100.0,
                            leave_n=50.0, enter_after_s=0.0, probability_center_n=100.0, probability_scale_n=15.0,
                            probability_floor=1e-3)
    rest = consistent_log(geared, kin, np.broadcast_to(FORCES, (50, 2, 3)).copy(), moving=False, q0=_standing(robot))
    trace = fe.run_frontend(rest, settings, 1.0)  # a short log: no accelerometer scale
    assert np.max(np.abs(trace.force - FORCES)) < 1e-5 * np.max(np.abs(FORCES))  # the damped solve's
    assert trace.contact.all()
    log = consistent_log(geared, kin, np.broadcast_to(FORCES, (400, 2, 3)).copy(), q0=_standing(robot))
    _, J = kin.contacts_log(log.q_joint)
    generalized = np.einsum("tmxn,mx->tn", J, FORCES)
    expected = fe.causal_observer(np.zeros_like(generalized), np.zeros_like(generalized), -generalized,
                                  np.ones(log.steps, dtype=bool), DT, 75.0)
    assert np.max(np.abs(fe.run_frontend(log, settings, 1.0).tau_ext - expected)[100:]) < 1.0
