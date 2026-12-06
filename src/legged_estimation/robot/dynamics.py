r"""
The rigid-body dynamics of the robot on a free-flyer base, for the contact front end (data/frontend.py): the generalized
momentum and the velocity-product terms of the equation of motion, in the IMU frame B, from the sensors only.

The model is the URDF on a free-flyer joint (pinocchio), the base twist in B, the joints in sensor order:

    M(q_J) dnu + C(q_J, nu) nu + g(q) = S^\top tau + sum_i J_i^\top f_i          nu = (v_B, w_B, dq_J)

By Galilean invariance and the equivalence principle the equation sees the base's translation only through the specific
force the accelerometer reads. Evaluated in the inertial frame that moves with the base at the instant, v_B = 0, with
gravity folded into the base's linear acceleration, it holds row for row with nothing of R, v or p:

    M(q_J) (f_s, dw, ddq_J) + c(q_J, w, dq_J) = S^\top tau + sum_i J_i^\top f_i      f_s = a - b_a, c = C nu' nu'

with nu' = (0, w, dq_J) (tests/robot_data/test_dynamics.py checks it against pinocchio's RNEA). With pi = M nu' and
Mdot = C + C^\top, the left side is the momentum observer's form

    pi_dot + b                                                   b = M_{., v} f_s - C^\top nu'

which needs no second derivative of a measurement: the observer differentiates pi inside its low-pass.

The free flyer is the IMU's frame, so that the readings are the base's own. The IMU may be any frame fixed to the URDF's
root body (G1's in its pelvis is offset from the pelvis's origin): with T = 1M_I its placement on the root joint, the
model is re-based exactly at it, the root body's inertia taken to the IMU frame and every joint and frame on the root
body placed from it,

    I_1 <- T^-1 . I_1        1M_j <- T^-1 1M_j (each child joint j)        1M_f <- T^-1 1M_f (each frame f on it)

the same rigid body described from another of its points: q's base pose and nu's base twist are then the IMU's. An IMU
on a moving link is refused; a robot whose root is the IMU, as B1's, is left untouched. Gravity is set to
zero in the model, as it enters through f_s; the joints carry no friction and, by default, no armature, as the URDF has
neither. An armature per joint, the rotors' inertia reflected through the gearbox, may be added (for the contact front
end from the joint torques): pinocchio
adds it to the joint's diagonal entry of M, so it changes the joint rows of pi by a dq_J and leaves b and the base rows
as they were.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pinocchio as pin

from legged_estimation.robot.description import RobotDescription
from legged_estimation.robot.kinematics import urdf_model

BASE_DOF = 6  # rows of the base in nu: linear, then angular, in B


def rebase_at_frame(model: pin.Model, frame_id: int) -> None:
    """
    Moves a free-flyer model's base to a frame fixed to its root body, in place: the root body's inertia, the
    placements of the joints on it and of its frames are expressed from that frame, which becomes the root joint's own
    (an exact identity). A frame already at the root joint's origin, with no rotation, leaves the model as it was.
    Args:
        - model: the model, its joint 1 the free flyer
        - frame_id: the frame, its parent joint 1
    """
    T = model.frames[frame_id].placement
    if np.array_equal(T.homogeneous, np.eye(4)):
        return
    inverse = T.inverse()
    model.inertias[1] = T.actInv(model.inertias[1])
    for j in range(2, model.njoints):
        if model.parents[j] == 1:
            model.jointPlacements[j] = inverse * model.jointPlacements[j]
    for i in range(len(model.frames)):
        frame = model.frames[i]
        if frame.parentJoint == 1 and frame.type != pin.FrameType.JOINT:
            frame.placement = inverse * frame.placement
            model.frames[i] = frame
    frame = model.frames[frame_id]
    frame.placement = pin.SE3.Identity()
    model.frames[frame_id] = frame


class Dynamics:
    """
    The momentum terms of one robot, from its joint angles and velocities and the IMU readings.
    """

    def __init__(self, robot: RobotDescription, armature_kgm2: Mapping[str, float] | None = None):
        """
        Builds the free-flyer model with no gravity and maps its joints to the sensor order by name.
        Args:
            - robot: the robot description
            - armature_kgm2: each joint's armature by its name, kg m^2, at least 0, every joint named (default: none)
        """
        if armature_kgm2 is not None:
            if set(armature_kgm2) != set(robot.joint_names):
                raise ValueError(f"an armature must name every joint and nothing else: missing "
                                 f"{sorted(set(robot.joint_names) - set(armature_kgm2))}, unknown "
                                 f"{sorted(set(armature_kgm2) - set(robot.joint_names))}")
            bad = {n: a for n, a in armature_kgm2.items() if not (np.isfinite(a) and a >= 0.0)}
            if bad:
                raise ValueError(f"an armature must be finite and at least 0, got {bad}")
        self.robot = robot
        self.model = urdf_model(robot, pin.JointModelFreeFlyer())
        self.model.gravity.linear[:] = 0.0
        imu_id = self.model.getFrameId(robot.imu_frame)
        if self.model.frames[imu_id].parentJoint != 1:
            raise ValueError(f"the IMU frame {robot.imu_frame!r} is on a moving link, not on the free flyer's body "
                             "(the URDF root); the IMU must be fixed to the root body")
        rebase_at_frame(self.model, imu_id)
        names_pin = list(self.model.names)[2:]  # skip "universe" and the free flyer
        if sorted(names_pin) != sorted(robot.joint_names):
            raise ValueError(f"the URDF must expose exactly the logged joints: only in the URDF "
                             f"{sorted(set(names_pin) - set(robot.joint_names))}, only in joint_names "
                             f"{sorted(set(robot.joint_names) - set(names_pin))}")
        joints = [self.model.joints[self.model.getJointId(n)] for n in robot.joint_names]
        multi = [n for n, j in zip(robot.joint_names, joints, strict=True) if j.nq != 1 or j.nv != 1]
        if multi:
            raise ValueError(f"every joint must have one degree of freedom; {multi} do not")
        self.q_index = np.array([j.idx_q for j in joints])  # sensor joint i is q[q_index[i]]
        self.v_index = np.array([j.idx_v for j in joints])  # and nu[v_index[i]]
        self.rows = np.concatenate([np.arange(BASE_DOF), self.v_index])  # nu's order: the base, then sensor order
        self.armature = np.zeros(robot.n_joints)  # each joint's armature, sensor order, kg m^2
        if armature_kgm2 is not None:
            self.armature = np.array([float(armature_kgm2[n]) for n in robot.joint_names])
            armature = np.array(self.model.armature, dtype=float)
            armature[self.v_index] = self.armature  # the base's six entries stay zero
            self.model.armature = armature
        self.data = self.model.createData()
        self.q0 = pin.neutral(self.model)  # the base at the origin, level: M and C do not depend on its pose

    @property
    def mass(self) -> float:
        """
        The model's total mass, kg.
        """
        return float(sum(inertia.mass for inertia in self.model.inertias))

    @property
    def nv(self) -> int:
        """
        Number of generalized velocities, 6 + n.
        """
        return self.model.nv

    def mass_matrix(self, q_joint: np.ndarray) -> np.ndarray:
        """
        Returns M(q_J) in nu's order (the base, then the joints in sensor order).
        Args:
            - q_joint: joint angles in sensor order, rad, shape (n,)
        Returns:
            - M, symmetric, shape (6 + n, 6 + n)
        """
        q = self.q0.copy()
        q[self.q_index] = q_joint
        M = pin.crba(self.model, self.data, q)
        M = np.triu(M) + np.triu(M, 1).T
        return M[np.ix_(self.rows, self.rows)]

    def momentum_terms(self, q_joint: np.ndarray, w: np.ndarray, qd_joint: np.ndarray,
                       f_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Returns the momentum observer's terms at one sample, rows in nu's order (the base, then sensor order):

            pi = M nu'                                       nu' = (0, w, dq_J)
            b = M_{., v} f_s - C(q_J, nu')^\top nu'
        Args:
            - q_joint: joint angles in sensor order, rad, shape (n,)
            - w: the base's angular rate, B, rad/s, shape (3,)
            - qd_joint: joint velocities in sensor order, rad/s, shape (n,)
            - f_s: the specific force at the base, B, m/s^2, shape (3,)
        Returns:
            - pi, shape (6 + n,)
            - b, shape (6 + n,)
        """
        q = self.q0.copy()
        q[self.q_index] = q_joint
        nu = np.zeros(self.nv)
        nu[3:BASE_DOF] = w
        nu[self.v_index] = qd_joint
        M = pin.crba(self.model, self.data, q)
        M = np.triu(M) + np.triu(M, 1).T
        C = pin.computeCoriolisMatrix(self.model, self.data, q, nu)
        pi = M @ nu
        b = M[:, :3] @ np.asarray(f_s, dtype=float) - C.T @ nu
        return pi[self.rows], b[self.rows]

    def momentum_log(self, q_joint: np.ndarray, w: np.ndarray, qd_joint: np.ndarray,
                     f_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Evaluates momentum_terms at every sample of a log.
        Args:
            - q_joint, qd_joint: shape (T, n) each
            - w, f_s: shape (T, 3) each
        Returns:
            - pi, b: shape (T, 6 + n) each
        """
        steps = len(q_joint)
        pi = np.empty((steps, self.nv))
        b = np.empty((steps, self.nv))
        for k in range(steps):
            pi[k], b[k] = self.momentum_terms(q_joint[k], w[k], qd_joint[k], f_s[k])
        return pi, b
