r"""
Synthetic logs for the contact front end's tests (data/frontend.py): a motion of a robot's model (B1's unless a pose is
given) and the joint torques that hold it with known contact forces on the model with an armature,
tau = M_a (f_s, dw, ddq_J) + c - J^\top f, so that the front end on the same model recovers the forces up to its
low-pass, and the model without the armature misses a ddq_J.
"""

from __future__ import annotations

import numpy as np
import pinocchio as pin

from legged_estimation.data.log import SensorLog
from legged_estimation.robot.dynamics import BASE_DOF, Dynamics
from legged_estimation.robot.kinematics import Kinematics

DT = 5e-3
ROLES = {"hip": 0.0, "thigh": 0.07, "calf": 0.17}  # kg m^2 by the joint's role, the user's fit on B1's swing phases


def armature_of(robot) -> dict[str, float]:
    """
    The user's armature by joint name: hip 0, thigh 0.07, calf 0.17 kg m^2.
    """
    return {name: ROLES[name.split("_")[1]] for name in robot.joint_names}


def consistent_log(dyn: Dynamics, kin: Kinematics, forces: np.ndarray, moving: bool = True,
                   repeats: tuple[int, ...] = (), tilt: float = 0.0, q0: np.ndarray | None = None) -> SensorLog:
    """
    A log of a robot's model held by the given forces.
    Args:
        - dyn: the model the torques are made on (its armature included)
        - kin: the kinematics of the same robot
        - forces: each contact's force on the robot per sample, B, N, shape (T, m, 3)
        - moving: whether the joints and the base move
        - repeats: samples whose joint packet repeats the previous one exactly (the IMU stays fresh)
        - tilt: the specific force's tilt from B's z axis, rad, about B's x axis
        - q0: the joints' mean pose in sensor order, shape (n,) (default: B1's legs, hip 0, thigh 0.8, calf -1.6)
    Returns:
        - the log, the IMU without bias or noise
    """
    steps = len(forces)
    t = np.arange(steps) * DT
    n = dyn.robot.n_joints
    phase = np.linspace(0.0, 2.0, n)
    q0 = np.tile([0.0, 0.8, -1.6], n // 3) if q0 is None else np.asarray(q0, dtype=float)
    amp, hz = (0.25, 1.5) if moving else (0.0, 0.0)
    arg = 2 * np.pi * hz * t[:, None] + phase
    q = q0 + amp * np.sin(arg)
    qd = amp * 2 * np.pi * hz * np.cos(arg)
    qdd = -amp * (2 * np.pi * hz) ** 2 * np.sin(arg)
    w = (0.3 * np.sin(2 * np.pi * 0.7 * t)[:, None] * [1.0, -0.5, 0.8]) if moving else np.zeros((steps, 3))
    dw = (0.3 * 2 * np.pi * 0.7 * np.cos(2 * np.pi * 0.7 * t)[:, None] * [1.0, -0.5, 0.8]) if moving else w
    up = np.array([0.0, -np.sin(tilt), np.cos(tilt)]) * 9.81
    f_s = up + (0.5 * np.sin(2 * np.pi * 0.5 * t)[:, None] * [0.2, 0.1, 1.0] if moving else np.zeros((steps, 3)))
    _, J = kin.contacts_log(q)
    tau = np.empty((steps, n))
    for k in range(steps):
        qp = dyn.q0.copy()
        qp[dyn.q_index] = q[k]
        v, a = np.zeros(dyn.nv), np.zeros(dyn.nv)
        v[3:BASE_DOF], v[dyn.v_index] = w[k], qd[k]
        a[:3], a[3:BASE_DOF], a[dyn.v_index] = f_s[k], dw[k], qdd[k]
        tau[k] = pin.rnea(dyn.model, dyn.data, qp, v, a)[dyn.v_index] - np.einsum("mxn,mx->n", J[k], forces[k])
    for k in repeats:
        q[k], qd[k], tau[k] = q[k - 1], qd[k - 1], tau[k - 1]
    return SensorLog(robot=dyn.robot, dt=DT, t=t, acc=f_s, gyro=w, q_joint=q,
                     contact_signal=np.zeros((steps, dyn.robot.m)),
                     qd_joint=qd, tau_joint=tau)
