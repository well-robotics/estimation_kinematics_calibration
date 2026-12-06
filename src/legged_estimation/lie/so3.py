r"""
Rotation-vector maps of SO(3) and the integrated rotation matrices, in numpy (docs/contact_aided_ekf.md, Sections 1
and 9).

    Exp(\phi) = I + (\sin\theta/\theta) [\phi]_\times + ((1-\cos\theta)/\theta^2) [\phi]_\times^2      \theta = |\phi|
    Exp(\phi + \epsilon) \approx Exp(\phi) Exp(J_r(\phi) \epsilon) \approx Exp(J_l(\phi) \epsilon) Exp(\phi)
    J_l(\phi) = J_r(-\phi) = J_r(\phi)^\top
    \Gamma_n(\omega, dt) = \sum_{m \ge 0} dt^{m+n} / (m+n)! [\omega]_\times^m
    \Gamma_0 = Exp(\omega dt)
    \Gamma_1 = dt J_l(\omega dt)

Every closed form is 0/0 at zero angle, the normal case (a robot at rest, a fresh residual), so each function switches
to a Taylor expansion that is exact to rounding: below \theta = 1e-4 for Exp, Log and the Jacobians, and below
\theta = 0.1 (ten terms) for \Gamma_n, whose closed forms lose about 1e-16/\theta^n. Log reads the angle with atan2 and
raises within 1e-6 of \pi. A switch at 1e-2 with four terms would leave about 4e-10 in \Gamma_0, and the arccos of the
trace returns 0 below about 1e-8 rad (tests/lie/test_so3.py). Nothing here knows about frames; the call sites name them.
"""

from __future__ import annotations

import math

import numpy as np

SMALL_ANGLE = 1e-4
GAMMA_SERIES_ANGLE = 0.1
GAMMA_SERIES_TERMS = 10
LOG_PI_MARGIN = 1e-6
_I3 = np.eye(3)
_I3.flags.writeable = False


def skew(w: np.ndarray) -> np.ndarray:
    r"""
    Returns [w]_\times, so that skew(a) @ b == np.cross(a, b).
    Args:
        - w: a vector, shape (3,)
    Returns:
        - the skew matrix, shape (3, 3)
    """
    a, b, c = np.asarray(w).tolist()
    return np.array([[0.0, -c, b], [c, 0.0, -a], [-b, a, 0.0]])


def vee(S: np.ndarray) -> np.ndarray:
    r"""
    Returns w with [w]_\times = 1/2 (S - S^\top), the skew part of a 3x3 matrix.
    Args:
        - S: shape (3, 3)
    Returns:
        - shape (3,)
    """
    return 0.5 * np.array([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]])


def _one_minus_cos_over_th2(th: float) -> float:
    r"""
    Evaluates (1 - \cos\theta)/\theta^2 in the half-angle form; 1 - \cos\theta itself loses digits at small angles.
    """
    s = math.sin(0.5 * th) / (0.5 * th)
    return 0.5 * s * s


def exp(phi: np.ndarray) -> np.ndarray:
    r"""
    Evaluates Exp(\phi).
    Args:
        - phi: rotation vector, rad, shape (3,)
    Returns:
        - rotation matrix, shape (3, 3)
    """
    th2 = float(phi @ phi)
    K = skew(phi)
    if th2 < SMALL_ANGLE**2:
        a, b = 1.0 - th2 / 6.0, 0.5 - th2 / 24.0
    else:
        th = math.sqrt(th2)
        a, b = math.sin(th) / th, _one_minus_cos_over_th2(th)
    return _I3 + a * K + b * (K @ K)


def log(R: np.ndarray) -> np.ndarray:
    r"""
    Evaluates Log(R), the principal rotation vector.
    Note: the angle is read with atan2 from the skew part and the trace, which stays accurate at small angles; the
    estimators take Log only of rotations far from \pi (one step, one correction, one window), and an angle within
    1e-6 of \pi raises.
    Args:
        - R: rotation matrix, shape (3, 3)
    Returns:
        - rotation vector, rad, shape (3,)
    """
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = math.sqrt(v @ v)
    c = 0.5 * (float(np.trace(R)) - 1.0)
    th = math.atan2(s, c)
    if th > math.pi - LOG_PI_MARGIN:
        raise ValueError(f"Log of a rotation within {LOG_PI_MARGIN} rad of pi is not supported (angle {th})")
    if s < SMALL_ANGLE and c > 0.0:
        # theta / sin(theta) = 1 + theta^2 / 6 + ..., with theta^2 ~ s^2 to this order (c > 0: not near pi)
        return (1.0 + s * s / 6.0) * v
    return (th / s) * v


def jr(phi: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the right Jacobian J_r(\phi) = I - ((1-\cos\theta)/\theta^2) [\phi]_\times +
    ((\theta-\sin\theta)/\theta^3) [\phi]_\times^2.
    Args:
        - phi: rotation vector, rad, shape (3,)
    Returns:
        - J_r(\phi), shape (3, 3)
    """
    th2 = float(phi @ phi)
    K = skew(phi)
    if th2 < SMALL_ANGLE**2:
        a, b = 0.5 - th2 / 24.0, 1.0 / 6.0 - th2 / 120.0
    else:
        th = math.sqrt(th2)
        a, b = _one_minus_cos_over_th2(th), (th - math.sin(th)) / (th2 * th)
    return _I3 - a * K + b * (K @ K)


def jr_inv(phi: np.ndarray) -> np.ndarray:
    r"""
    Evaluates J_r(\phi)^{-1} = I + 1/2 [\phi]_\times + (1/\theta^2 - (1+\cos\theta)/(2\theta\sin\theta))
    [\phi]_\times^2.
    Args:
        - phi: rotation vector, rad, shape (3,), angle below \pi
    Returns:
        - J_r(\phi)^{-1}, shape (3, 3)
    """
    th2 = float(phi @ phi)
    K = skew(phi)
    if th2 < SMALL_ANGLE**2:
        c = 1.0 / 12.0 + th2 / 720.0
    else:
        th = math.sqrt(th2)
        sin_th = math.sin(th)
        if th >= math.pi - LOG_PI_MARGIN or abs(sin_th) < 1e-12:
            raise ValueError(f"J_r^-1 of a rotation within {LOG_PI_MARGIN} rad of pi is not supported (angle {th})")
        c = 1.0 / th2 - (1.0 + math.cos(th)) / (2.0 * th * sin_th)
    return _I3 + 0.5 * K + c * (K @ K)


def jl(phi: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the left Jacobian J_l(\phi) = J_r(-\phi).
    """
    return jr(-phi)


def jl_inv(phi: np.ndarray) -> np.ndarray:
    r"""
    Evaluates J_l(\phi)^{-1} = J_r(-\phi)^{-1}.
    """
    return jr_inv(-phi)


def project(R: np.ndarray) -> np.ndarray:
    r"""
    Returns the rotation nearest a matrix, U diag(1, 1, det(U V^\top)) V^\top from its singular value decomposition.
    Args:
        - R: shape (3, 3)
    Returns:
        - shape (3, 3)
    """
    U, _, Vt = np.linalg.svd(R)
    return U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt


def gamma(n: int, w: np.ndarray, dt: float) -> np.ndarray:
    r"""
    Evaluates the integrated rotation matrix \Gamma_n(\omega, dt), n = 0..3.
    Note: \omega is a rate (rad/s), not a rotation increment.
    Args:
        - n: order, 0 to 3
        - w: angular rate, rad/s, shape (3,)
        - dt: interval, s
    Returns:
        - \Gamma_n, shape (3, 3)
    """
    if n not in (0, 1, 2, 3):
        raise ValueError(f"Gamma is defined here for n = 0..3, got {n}")
    phi = w * dt
    th = float(np.linalg.norm(phi))
    K = skew(phi)
    if th < GAMMA_SERIES_ANGLE:
        # dt^n * sum_m K^m / (m + n)!, ten terms: exact to rounding below 0.1 rad
        S, Km = np.zeros((3, 3)), np.eye(3)
        for m in range(GAMMA_SERIES_TERMS):
            S += Km / math.factorial(m + n)
            Km = Km @ K
        return dt**n * S
    U = K / th
    U2 = U @ U
    I3 = np.eye(3)
    s, c = math.sin(th), math.cos(th)
    if n == 0:
        return I3 + s * U + (1 - c) * U2
    if n == 1:
        return dt * (I3 + (1 - c) / th * U + (th - s) / th * U2)
    if n == 2:
        return dt**2 * (0.5 * I3 + (th - s) / th**2 * U + (0.5 * th**2 + c - 1) / th**2 * U2)
    return dt**3 * (I3 / 6 + (0.5 * th**2 + c - 1) / th**3 * U + (th**3 / 6 - th + s) / th**3 * U2)
