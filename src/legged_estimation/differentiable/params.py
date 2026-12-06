r"""
The noise parameters as the derivative sees them: the log-variances, one vector per model family
(docs/calibration.md, What is calibrated).

    \theta_i = \log \sigma_i^2           d/d\theta_i = \sigma_i^2 d/d\sigma_i^2

    hartley (11): sigma2_w, sigma2_a (3, body diagonal), sigma2_bw, sigma2_ba, slip (isotropic stance), sigma2_q,
                  sigma2_kin (3, body diagonal)
    bloesch (16): the same with the stance slip (3) and the swing slip (3) in place of the one slip

The prior covariance P0 is not a parameter; its scale s_0 enters the identity of the common scale only (every
covariance, P0 included, multiplied by one number leaves every mean as it is).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legged_estimation.models.sensors import ImuNoise, KinematicNoise, SlipNoise

NAMES = {
    "hartley": ("sigma2_w", "sigma2_a_x", "sigma2_a_y", "sigma2_a_z", "sigma2_bw", "sigma2_ba", "slip", "sigma2_q",
                "sigma2_kin_x", "sigma2_kin_y", "sigma2_kin_z"),
    "bloesch": ("sigma2_w", "sigma2_a_x", "sigma2_a_y", "sigma2_a_z", "sigma2_bw", "sigma2_ba", "stance_x",
                "stance_y", "stance_z", "swing_x", "swing_y", "swing_z", "sigma2_q", "sigma2_kin_x", "sigma2_kin_y",
                "sigma2_kin_z"),
}


class Noise(NamedTuple):
    """
    The variances the models read, as JAX arrays (a pytree).
    """

    sigma2_w: jnp.ndarray  # gyro density, rad^2/s
    sigma2_a: jnp.ndarray  # accelerometer density, body diagonal, m^2/s^3, shape (3,)
    sigma2_bw: jnp.ndarray  # gyro bias random walk, rad^2/s^3
    sigma2_ba: jnp.ndarray  # accelerometer bias random walk, m^2/s^5
    stance: jnp.ndarray  # slip density in stance, body diagonal, m^2/s, shape (3,)
    swing: jnp.ndarray  # slip density in swing, body diagonal, m^2/s, shape (3,); Bloesch only
    sigma2_q: jnp.ndarray  # encoder variance per joint, rad^2
    sigma2_kin: jnp.ndarray  # kinematic-model variance, body diagonal, m^2, shape (3,)


def theta_from_noise(family: str, imu: ImuNoise, slip: SlipNoise, kinematics: KinematicNoise) -> np.ndarray:
    """
    Returns the log-variances of a family's noise.
    Args:
        - family: bloesch or hartley
        - imu, slip, kinematics: the noise (Hartley's stance slip must be isotropic)
    Returns:
        - theta, shape (16,) or (11,)
    """
    head = [imu.sigma2_w, *imu.sigma2_a, imu.sigma2_bw, imu.sigma2_ba]
    tail = [kinematics.sigma2_q, *kinematics.sigma2_kin]
    if family == "hartley":
        middle = [slip.isotropic_stance()]
    elif family == "bloesch":
        middle = [*slip.stance, *slip.swing]
    else:
        raise ValueError(f"unknown family {family!r}")
    return np.log(np.array(head + middle + tail, dtype=float))


def noise(family: str, theta: jnp.ndarray, swing: jnp.ndarray | None = None) -> Noise:
    """
    Returns the variances of log-variances, inside a traced computation.
    Args:
        - family: bloesch or hartley
        - theta: shape (16,) or (11,)
        - swing: Hartley's model has no swing density; the value to carry, shape (3,) (default ones)
    Returns:
        - the variances
    """
    v = jnp.exp(jnp.asarray(theta))
    if family == "hartley":
        if v.shape != (11,):
            raise ValueError(f"hartley's theta has 11 entries, got shape {v.shape}")
        return Noise(v[0], v[1:4], v[4], v[5], jnp.full(3, v[6]), jnp.ones(3) if swing is None else swing, v[7],
                     v[8:11])
    if family == "bloesch":
        if v.shape != (16,):
            raise ValueError(f"bloesch's theta has 16 entries, got shape {v.shape}")
        return Noise(v[0], v[1:4], v[4], v[5], v[6:9], v[9:12], v[12], v[13:16])
    raise ValueError(f"unknown family {family!r}")


def noise_values(family: str, theta: np.ndarray, slip: SlipNoise) -> tuple[ImuNoise, SlipNoise, KinematicNoise]:
    """
    Returns the numpy noise of log-variances, for the numpy estimators.
    Args:
        - family: bloesch or hartley
        - theta: shape (16,) or (11,)
        - slip: Hartley's swing density is not a parameter: the one this slip holds is kept
    Returns:
        - the IMU, slip and kinematic noise
    """
    v = np.exp(np.asarray(theta, dtype=float))
    imu = ImuNoise(v[1:4], float(v[0]), float(v[5]), float(v[4]))
    if family == "hartley":
        return imu, SlipNoise(np.full(3, v[6]), slip.swing), KinematicNoise(float(v[7]), v[8:11])
    if family == "bloesch":
        return imu, SlipNoise(v[6:9], v[9:12]), KinematicNoise(float(v[12]), v[13:16])
    raise ValueError(f"unknown family {family!r}")
