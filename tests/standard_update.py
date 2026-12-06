r"""
The plain EKF of Bloesch's model, F at the posterior and H at the prior: the prediction one marginalization of a window
gives, and the update one Gauss-Newton step of a window of one state gives, with the prior as its arrival. The
observability-constrained EKF evaluates F and H elsewhere and equals no window step, so the N = 0 identity of the window
is checked against these.
"""

from __future__ import annotations

import numpy as np

from legged_estimation.inference.kalman import gain, joseph, predict_covariance
from legged_estimation.models.bloesch.measurement import H_matrix, h
from legged_estimation.models.bloesch.process import F_matrix, Q_world, foot_densities, propagate
from legged_estimation.models.bloesch.state import State, boxplus
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, Sample, SlipNoise, kinematic_covariance


def standard_update(x: State, P: np.ndarray, sample: Sample, kinematics: KinematicNoise) -> tuple[State, np.ndarray]:
    """
    Returns the posterior of the plain Kalman update with the contacts the sample uses.
    Args:
        - x, P: the prior
        - sample: the measurements
        - kinematics: their noise
    Returns:
        - the posterior mean and covariance
    """
    legs = np.flatnonzero(sample.kin_use)
    if len(legs) == 0:
        return x, P
    H = H_matrix(x, legs)
    nu = (sample.y - h(x))[legs].ravel()
    R = kinematic_covariance(sample.J[legs], kinematics)
    K, _ = gain(P, H, R)
    return boxplus(x, K @ nu), joseph(P, K, H, R)


def standard_predict(x: State, P: np.ndarray, interval: Interval, imu: ImuNoise,
                     slip: SlipNoise) -> tuple[State, np.ndarray]:
    """
    Returns the plain EKF prediction over an interval, F at the posterior: what one marginalization of a window gives.
    Args:
        - x, P: the posterior at the start of the interval
        - interval: the IMU interval
        - imu, slip: the noise densities
    Returns:
        - the prior at its end and its covariance
    """
    Q = Q_world(x, interval.w, interval.dt, imu, foot_densities(interval.stance, slip))
    F = F_matrix(x, interval.a, interval.w, interval.dt)
    return propagate(x, interval.a, interval.w, interval.dt), predict_covariance(P, F, Q)
