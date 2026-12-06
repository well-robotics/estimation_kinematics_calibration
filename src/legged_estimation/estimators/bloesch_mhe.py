r"""
The contact-aided MHE of Bloesch's model (docs/contact_aided_mhe.md), with the invariant arrival (never called the
invariant MHE: that is Hartley's): one step adds a state and its factors, slides the window and solves it. The arrival
holds no information on position and yaw, so the window gains none, as the observability-constrained EKF.

The first arrival is the EKF's prior (pipeline.ekf_prior), with the kinematics of the first sample in the window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from legged_estimation.estimators.moving_horizon import MovingHorizon, WindowSettings
from legged_estimation.inference.protocol import WindowSolver
from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, Sample, SlipNoise
from legged_estimation.problems.bloesch import window as bw


@dataclass(frozen=True)
class BloeschFamily:
    """
    The window operations of Bloesch's model.
    """

    imu: ImuNoise
    slip: SlipNoise
    kinematics: KinematicNoise

    def prior_in_working_frame(self, x0: bs.State, P0: np.ndarray) -> tuple[bs.State, np.ndarray, np.ndarray]:
        """
        Returns the prior: this model works in the world.
        """
        if np.shape(P0) != (bs.dim(x0.m),) * 2:
            raise ValueError(f"P0 has shape {np.shape(P0)}, the state {bs.dim(x0.m)} coordinates")
        return x0, P0, np.zeros(3)

    def first_window(self, x0: bs.State, P0: np.ndarray) -> bw.BloeschWindow:
        """
        Returns the window of the first sample, the prior as its arrival.
        """
        return bw.first_window(x0, P0)

    def first_sample(self, window: bw.BloeschWindow, sample: Sample) -> bw.BloeschWindow:
        """
        Returns the window with the first sample's kinematics.
        """
        return bw.measure(window, sample, self.kinematics)

    def add_interval(self, window: bw.BloeschWindow, interval: Interval, sample: Sample) -> bw.BloeschWindow:
        """
        Returns the window with a new state and its kinematics.
        """
        return bw.measure(bw.append(window, interval, self.imu, self.slip), sample, self.kinematics)

    def working_frame(self, window: bw.BloeschWindow, origin: np.ndarray) -> tuple[bw.BloeschWindow, np.ndarray]:
        """
        Returns the window as it is: this model's Jacobians hold no lever arm from the origin.
        """
        return window, origin

    def world(self, x: bs.State, P: np.ndarray, origin: np.ndarray) -> tuple[bs.State, np.ndarray]:
        """
        Returns the state and its covariance as they are.
        """
        return x, P


def bloesch_mhe(settings: WindowSettings, imu: ImuNoise, slip: SlipNoise, kinematics: KinematicNoise,
                solver: WindowSolver, options: object) -> MovingHorizon:
    """
    Returns the MHE of Bloesch's model.
    Args:
        - settings: the horizon
        - imu, slip, kinematics: noise values
        - solver: a window solver
        - options: its options
    Returns:
        - the estimator
    """
    return MovingHorizon(settings, BloeschFamily(imu, slip, kinematics), solver, options)
