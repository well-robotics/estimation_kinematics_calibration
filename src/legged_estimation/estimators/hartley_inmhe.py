r"""
The invariant MHE of Hartley's model (docs/contact_aided_mhe.md): the window gains a state per IMU interval, with the
contacts chosen by models/sensors.py contact_step, online; it slides by marginalizing its oldest state; a solver takes
the first-estimate iteration to its fixed point.

The first window holds the prior on the base and the biases as its arrival, and the contacts in contact at the start,
placed by their kinematics with no prior. The window is held in a working frame whose origin stays within
recentre_radius_m of the newest base: left increments put the lever arm from the origin
into the transition's Jacobians, and through them the arrival's, so the rounding floor of the steps and the pivots of
the sweep depend on it. The frame moves after the slide, on the warm start. A translation is exact by invariance.

The arrival's Jacobian stays at its anchor (the first estimate). kinematic_linearization step_prior, with one step at
N = 0, is the invariant EKF step by step: the tests' check that the window and the filter are one model; the estimator
runs with current.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from legged_estimation.estimators.moving_horizon import MovingHorizon, WindowSettings
from legged_estimation.inference.protocol import WindowSolver
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, Sample, SlipNoise, contact_step
from legged_estimation.problems.hartley import window as hw


def check_contact_flags(sample: Sample) -> None:
    """
    Refuses a sample whose flags do not name the contacts it measures.
    Args:
        - sample: the measurements
    Raises:
        - ValueError: another number of flags than of contact points
    """
    if len(sample.contact) != len(sample.y):
        raise ValueError(f"the contact flags name {len(sample.contact)} contacts, the sample holds {len(sample.y)}")


@dataclass
class HartleyFamily:
    """
    The window operations of Hartley's model; it follows which contacts are in the state.
    """

    kinematic_linearization: str
    recentre_radius_m: float
    imu: ImuNoise
    slip: SlipNoise
    kinematics: KinematicNoise

    def __post_init__(self) -> None:
        if not self.recentre_radius_m > 0.0:
            raise ValueError(f"recentre_radius_m must be positive, got {self.recentre_radius_m}")
        self.slip.isotropic_stance()

    def prior_in_working_frame(self, x0: hs.State, P0: np.ndarray) -> tuple[hs.State, np.ndarray, np.ndarray]:
        """
        Returns the prior, moved to the working frame if the base is farther than the radius from the origin, and the
        frame's origin in the world.
        Args:
            - x0: the prior mean, world frame
            - P0: its covariance in the left increment, shape (15 + 3m, 15 + 3m)
        Returns:
            - the mean and its covariance in the working frame
            - the origin, m, shape (3,)
        """
        if np.shape(P0) != (hs.dim(x0.m),) * 2:
            raise ValueError(f"P0 has shape {np.shape(P0)}, the state {hs.dim(x0.m)} coordinates")
        if x0.p @ x0.p <= self.recentre_radius_m**2:
            return x0, P0, np.zeros(3)
        t = -x0.p
        T = hs.adjoint_translation(t, x0.m)
        P = T @ P0 @ T.T
        return hs.translate(x0, t), 0.5 * (P + P.T), -t

    def first_window(self, x0: hs.State, P0: np.ndarray) -> hw.HartleyWindow:
        """
        Returns the window of the first sample, the prior as its arrival.
        """
        return hw.first_window(x0, P0, self.kinematic_linearization)

    def first_sample(self, window: hw.HartleyWindow, sample: Sample) -> hw.HartleyWindow:
        """
        Places the contacts in contact at the first sample by their kinematics.
        """
        check_contact_flags(sample)
        events = contact_step(np.zeros(len(sample.contact), dtype=bool), sample.contact, sample.fresh)
        return hw.place_first(window, sample.y, sample.J, np.flatnonzero(events.add).tolist(), self.kinematics)

    def add_interval(self, window: hw.HartleyWindow, interval: Interval, sample: Sample) -> hw.HartleyWindow:
        """
        Returns the window with a new state, its contacts chosen by the rule of models/sensors.py, and its factors.
        """
        check_contact_flags(sample)
        in_state = np.zeros(len(sample.contact), dtype=bool)
        in_state[list(window.nodes[-1].legs)] = True  # the window's: a sample that was refused changes nothing
        events = contact_step(in_state, sample.contact, sample.fresh)
        return hw.append(window, interval, sample.y, sample.J, np.flatnonzero(events.correct).tolist(),
                         np.flatnonzero(events.remove).tolist(), np.flatnonzero(events.add).tolist(), self.imu,
                         self.slip, self.kinematics)

    def working_frame(self, window: hw.HartleyWindow, origin: np.ndarray) -> tuple[hw.HartleyWindow, np.ndarray]:
        """
        Moves the working frame to the newest base if it is farther than the radius from the origin.
        Args:
            - window: the window, in the working frame
            - origin: the working frame's origin in the world, m, shape (3,)
        Returns:
            - the window and the origin after any move
        """
        p = window.nodes[-1].p
        if p @ p <= self.recentre_radius_m**2:
            return window, origin
        return window.translate(-p), origin + p

    def world(self, x: hs.State, P: np.ndarray, origin: np.ndarray) -> tuple[hs.State, np.ndarray]:
        """
        Returns a state and the covariance of its invariant error in the world.
        Args:
            - x: the state, in the working frame
            - P: its covariance, in the working frame
            - origin: the working frame's origin in the world, m, shape (3,)
        Returns:
            - the state and its covariance, world frame
        """
        if not np.any(origin):
            return x, P
        T = hs.adjoint_translation(origin, x.m)
        return hs.translate(x, origin), T @ P @ T.T


def hartley_inmhe(settings: WindowSettings, recentre_radius_m: float, imu: ImuNoise, slip: SlipNoise,
                  kinematics: KinematicNoise, solver: WindowSolver, options: object,
                  kinematic_linearization: str = "current") -> MovingHorizon:
    """
    Returns the invariant MHE of Hartley's model.
    Args:
        - settings: the horizon
        - recentre_radius_m: the working frame moves to the base beyond this distance, m
        - imu, slip, kinematics: noise values
        - solver: a window solver
        - options: its options
        - kinematic_linearization: current, or step_prior (the tests' N = 0 match with the invariant EKF)
    Returns:
        - the estimator
    """
    family = HartleyFamily(kinematic_linearization, recentre_radius_m, imu, slip, kinematics)
    return MovingHorizon(settings, family, solver, options)
