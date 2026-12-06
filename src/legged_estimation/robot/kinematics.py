r"""
Contact-point kinematics relative to the IMU frame, over every joint of the chain from the IMU frame to the contact
(brief, Changing robots; docs/contact_aided_ekf.md, Section 2.2).

The model is the URDF with a fixed base (pinocchio, joints mapped to the sensor order by name). With I the IMU frame
and C a contact frame, both placed in the model's root frame O (the URDF root link, not the world), and Jv, Jw their
LOCAL_WORLD_ALIGNED linear and angular frame Jacobians, all expressed in O:

    y = R_OI^\top (p_C - p_I)                                  the contact point in B, m
    J = R_OI^\top (Jv_C - Jv_I) + [y]_\times R_OI^\top Jw_I    dy/dq over all joints, sensor order, m/rad

I is the URDF's IMU frame turned by the unit's mounting (urdf_model), so y and J are in the axes the IMU reads in.
When the IMU frame is fixed to the root (B1: imu_link on trunk, zero origin), R_OI = I, p_I = 0 and J_I = 0 exactly,
and y and J are the contact frame's own placement and Jacobian bit for bit. A joint not on the chain from the IMU frame
to the contact, the symmetric difference of the two frames' supports, has a zero column, set exactly: for a joint that
moves both frames the difference above cancels only to rounding. Point contacts only: a flat contact raises.
"""

from __future__ import annotations

import numpy as np
import pinocchio as pin

from legged_estimation.robot.description import RobotDescription


def urdf_model(robot: RobotDescription, root: pin.JointModel | None = None) -> pin.Model:
    """
    Builds the robot's pinocchio model from its URDF, the IMU frame turned by the unit's mounting.
    Args:
        - robot: the robot description
        - root: the root joint (default: none, a fixed base)
    Returns:
        - the model
    """
    model = pin.buildModelFromUrdf(str(robot.urdf)) if root is None else pin.buildModelFromUrdf(str(robot.urdf), root)
    if not model.existFrame(robot.imu_frame):
        raise ValueError(f"imu_frame {robot.imu_frame!r} is not a frame of {robot.urdf.name}")
    if any(robot.imu_rpy_rad):
        imu = model.getFrameId(robot.imu_frame)
        frame = model.frames[imu]
        frame.placement = frame.placement * pin.SE3(pin.rpy.rpyToMatrix(*robot.imu_rpy_rad), np.zeros(3))
        model.frames[imu] = frame
    return model


def frame_at_root(robot: RobotDescription, frame: str) -> bool:
    """
    Returns whether a frame of the robot's model is fixed to its root link with an identity placement: then its pose is
    the root's (B1: imu_link on trunk; an IMU frame with a mounting is not).
    """
    model = urdf_model(robot)
    if not model.existFrame(frame):
        raise ValueError(f"{frame!r} is not a frame of {robot.urdf.name}")
    f = model.frames[model.getFrameId(frame)]
    return f.parentJoint == 0 and f.placement.isIdentity()


class Kinematics:
    """
    The contact points and their Jacobians of one robot, from its joint angles.
    """

    def __init__(self, robot: RobotDescription):
        """
        Builds the fixed-base model and adds one operational frame per contact.
        Args:
            - robot: the robot description
        """
        for c in robot.contacts:
            if c.kind != "point":
                raise ValueError(f"contact {c.name}: kind {c.kind!r} is not implemented (point contacts only)")
        self.robot = robot
        self.model = urdf_model(robot)
        names_pin = list(self.model.names)[1:]  # skip "universe"
        if sorted(names_pin) != sorted(robot.joint_names):
            raise ValueError(f"the URDF must expose exactly the logged joints (fix the others in "
                             f"robots/{robot.name}/): only in the URDF "
                             f"{sorted(set(names_pin) - set(robot.joint_names))}, "
                             "only in joint_names "
                             f"{sorted(set(robot.joint_names) - set(names_pin))}")
        multi = [n for n in names_pin if self.model.joints[self.model.getJointId(n)].nq != 1
                 or self.model.joints[self.model.getJointId(n)].nv != 1]
        if multi:
            raise ValueError(f"every joint must have one degree of freedom; {multi} do not")
        sensor_index = {n: i for i, n in enumerate(robot.joint_names)}
        # q_pin = q_sensor[pin_of_sensor]; a Jacobian column idx_v of joint n goes to sensor column sensor_index[n].
        self.pin_of_sensor = np.array([sensor_index[n] for n in names_pin])
        self.sensor_column = np.empty(self.model.nv, dtype=int)
        for n in names_pin:
            self.sensor_column[self.model.joints[self.model.getJointId(n)].idx_v] = sensor_index[n]
        self.imu_id = self.model.getFrameId(robot.imu_frame)
        self.contact_ids = []
        for c in robot.contacts:
            for f in (c.frame, c.offset_frame):
                if not self.model.existFrame(f):
                    raise ValueError(f"contact {c.name}: {f!r} is not a frame of {robot.urdf.name}")
            frame = self.model.frames[self.model.getFrameId(c.frame)]
            axes = self.model.frames[self.model.getFrameId(c.offset_frame)]
            if frame.parentJoint != axes.parentJoint:
                raise ValueError(f"contact {c.name}: {c.frame} and {c.offset_frame} are not on the same joint")
            offset = axes.placement.rotation @ np.asarray(c.offset_m, dtype=float)
            placement = pin.SE3(frame.placement.rotation, frame.placement.translation + offset)
            contact = pin.Frame(f"{c.name}_contact", frame.parentJoint, self.model.getFrameId(c.frame), placement,
                                pin.FrameType.OP_FRAME)
            self.contact_ids.append(self.model.addFrame(contact))
        # the joints between the IMU frame and each contact: on the support of exactly one of the two frames
        imu_support = set(self.model.supports[self.model.frames[self.imu_id].parentJoint])
        self.off_path = []
        for fid in self.contact_ids:
            path = (imu_support ^ set(self.model.supports[self.model.frames[fid].parentJoint])) - {0}
            off = np.ones(self.model.nv, dtype=bool)
            off[[self.model.joints[j].idx_v for j in path]] = False
            self.off_path.append(off)
        self.data = self.model.createData()

    def contacts(self, q_joint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Evaluates the contact points and their Jacobians at one joint sample.
        Args:
            - q_joint: joint angles in sensor order, rad, shape (n,)
        Returns:
            - y: contact points in B, m, shape (m, 3)
            - J: dy_i/dq over every joint, sensor order, m/rad, shape (m, 3, n)
        """
        q = np.asarray(q_joint, dtype=float)[self.pin_of_sensor]
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        oMi = self.data.oMf[self.imu_id]
        R_IO = oMi.rotation.T
        p_I = oMi.translation
        J_I = pin.getFrameJacobian(self.model, self.data, self.imu_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        m, n = len(self.contact_ids), self.model.nv
        y = np.empty((m, 3))
        J = np.zeros((m, 3, n))
        for i, fid in enumerate(self.contact_ids):
            y[i] = R_IO @ (self.data.oMf[fid].translation - p_I)
            J_C = pin.getFrameJacobian(self.model, self.data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            J_pin = R_IO @ (J_C[:3] - J_I[:3]) + pin.skew(y[i]) @ (R_IO @ J_I[3:])
            J_pin[:, self.off_path[i]] = 0.0
            J[i][:, self.sensor_column] = J_pin
        return y, J

    def contacts_log(self, q_joint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Evaluates contacts at every sample of a log.
        Args:
            - q_joint: joint angles in sensor order, rad, shape (T, n)
        Returns:
            - y: shape (T, m, 3)
            - J: shape (T, m, 3, n)
        """
        steps = len(q_joint)
        m, n = len(self.contact_ids), self.model.nv
        y = np.empty((steps, m, 3))
        J = np.empty((steps, m, 3, n))
        for k in range(steps):
            y[k], J[k] = self.contacts(q_joint[k])
        return y, J
