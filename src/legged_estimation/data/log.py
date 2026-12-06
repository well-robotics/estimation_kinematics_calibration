r"""
A recording: the sensor log the estimators see, and the truth that only evaluation and the choice of the initial frame
read. prepare_inputs takes a SensorLog, so preprocessing cannot reach the truth by type.

Shapes: T samples, m contacts in the robot description's order, n joints in its sensor order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from legged_estimation.robot.description import RobotDescription


def stale_mask(x: np.ndarray) -> np.ndarray:
    """
    Flags the samples that repeat the previous one exactly: a repeat of the previous onboard packet.
    Args:
        - x: a sampled signal, shape (T, d)
    Returns:
        - True where sample k equals sample k-1 in every column, shape (T,); sample 0 is never stale
    """
    stale = np.zeros(len(x), dtype=bool)
    stale[1:] = np.all(x[1:] == x[:-1], axis=1)
    return stale


@dataclass(frozen=True)
class SensorLog:
    """
    The onboard sensors, aligned at the sample index k, t_k = k dt.
    """

    robot: RobotDescription
    dt: float  # nominal sample interval, s
    t: np.ndarray  # sample times, s, shape (T,)
    acc: np.ndarray  # specific force in B, m/s^2, shape (T, 3)
    gyro: np.ndarray  # angular rate in B, rad/s, shape (T, 3)
    q_joint: np.ndarray  # joint angles, sensor order, rad, shape (T, n)
    # the robot's own foot-force reading (B1: raw units, roughly N; G1: its estimate of each sole's force) per contact,
    # shape (T, m), or None: for the diagnostics alone (scripts/frontend.py forces, scripts/g1_check.py audit); no
    # input of an estimator reads it
    contact_signal: np.ndarray | None = None
    # the joints' velocities and torques, sensor order, rad/s and N m, shape (T, n) each, or None for a log without
    # them; the contact front end reads them (data/frontend.py)
    qd_joint: np.ndarray | None = None
    tau_joint: np.ndarray | None = None

    def __post_init__(self) -> None:
        steps = len(self.t)
        shapes = {"t": (steps,), "acc": (steps, 3), "gyro": (steps, 3), "q_joint": (steps, self.robot.n_joints)}
        if self.contact_signal is not None:
            shapes["contact_signal"] = (steps, self.robot.m)
        for name in ("qd_joint", "tau_joint"):
            if getattr(self, name) is not None:
                shapes[name] = (steps, self.robot.n_joints)
        for name, shape in shapes.items():
            if np.shape(getattr(self, name)) != shape:
                raise ValueError(f"SensorLog.{name} has shape {np.shape(getattr(self, name))}, expected {shape} "
                                 f"({steps} samples, robot {self.robot.name})")
        if not self.dt > 0.0:
            raise ValueError(f"SensorLog.dt must be positive, got {self.dt}")

    @property
    def steps(self) -> int:
        """
        Number of samples T.
        """
        return len(self.t)


@dataclass(frozen=True)
class Truth:
    """
    The ground truth, for evaluation and the initial frame only: the pose and twist of B (the robot description's
    imu_frame), which an adapter must deliver in that frame.
    """

    p: np.ndarray  # position of B, W, m, shape (T, 3)
    R_WB: np.ndarray  # attitude of B, shape (T, 3, 3)
    v_w: np.ndarray  # velocity of B, W, m/s, shape (T, 3)
    v_b: np.ndarray  # velocity of B, B, m/s, shape (T, 3)
    w_b: np.ndarray  # angular velocity of B, B, rad/s, shape (T, 3)
    foot_contact_w: np.ndarray  # contact points, W, m, shape (T, m, 3)
    foot_contact_vel_w: np.ndarray  # their velocities, W, m/s, shape (T, m, 3)
    foot_w: np.ndarray  # URDF foot centres, W, m, shape (T, m, 3)
    contact: np.ndarray  # stance labels, shape (T, m)
    velocity_kernel: np.ndarray  # derivative row of the truth's local cubic velocity fit, shape (K,)


@dataclass(frozen=True)
class Recording:
    """
    What an adapter returns: the sensor log, the truth (None when there is none) and the dataset's description.
    """

    sensors: SensorLog
    truth: Truth | None
    spec: "DatasetSpec"  # noqa: F821 (data.dataset)
