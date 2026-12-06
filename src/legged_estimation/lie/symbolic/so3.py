r"""
SO(3) maps in CasADi, the twins of lie/so3.py (docs/contact_aided_ekf.md, Section 1; docs/contact_aided_mhe.md, Lie
tools), with values, Jacobians and Hessians finite and exact at exactly zero angle (every solve starts at zero
increments, and every fresh anchor gives a zero residual).

    Exp(\phi) = I + a(\theta^2) [\phi]_\times + b(\theta^2) [\phi]_\times^2
    a = \sin\theta/\theta                     series in \theta^2 below 1e-3
    b = (1-\cos\theta)/\theta^2                series in \theta^2 below 1e-3
    Log(R) = (\theta/\sin\theta) v
        \theta/\sin\theta = \arcsin(s)/s as a series in s^2 below 1e-3, atan2 above
    v = vee(R)
    \sin\theta = |v|
    J_l(\phi) = I + g_2 [\phi]_\times + g_3 [\phi]_\times^2
    J_l^{-1}(\phi) = I - 1/2 [\phi]_\times + \beta [\phi]_\times^2
    \Gamma_n(\omega, dt) = dt^n (I/n! + g_{n+1} K + g_{n+2} K^2)      n = 0, 1, 2
    K = [\omega dt]_\times

The Exp and Log series keep terms to \theta^6, exact to rounding at the switch; inside the series branch the closed form
is evaluated at a safe dummy argument (a precaution: CasADi's if_else masks the unselected branch, series.py). Log reads
the series branch whenever |vee(R)| = \sin\theta < 1e-3, near \pi too: within 1e-3 of \pi it returns about (\pi -
\theta) times the axis. The numpy twin returns the true vector down to 1e-6 of \pi and raises closer, so the two
disagree between 1e-6 and 1e-3 of \pi; the estimators' residual rotations stay far from there. Below \pi - 1e-3 the two
agree to rounding on both sides of both switches (1e-4 in numpy, 1e-3 here).
"""

from __future__ import annotations

import math

import casadi as ca

from legged_estimation.lie.symbolic.series import beta, g

SWITCH = 1e-3


def skew(w: ca.SX | ca.MX) -> ca.SX:
    r"""
    Returns [w]_\times.
    Args:
        - w: a 3-vector (SX or MX)
    Returns:
        - shape (3, 3)
    """
    return ca.vertcat(
        ca.horzcat(0, -w[2], w[1]),
        ca.horzcat(w[2], 0, -w[0]),
        ca.horzcat(-w[1], w[0], 0),
    )


def vee(S: ca.SX) -> ca.SX:
    r"""
    Returns w with [w]_\times = 1/2 (S - S^\top), the skew part of a 3x3 matrix.
    """
    return 0.5 * ca.vertcat(S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1])


def exp(phi: ca.SX) -> ca.SX:
    r"""
    Evaluates Exp(\phi).
    Args:
        - phi: rotation vector, shape (3,)
    Returns:
        - rotation matrix, shape (3, 3)
    """
    th2 = ca.dot(phi, phi)
    small = th2 < SWITCH**2
    th = ca.sqrt(ca.if_else(small, 1.0, th2))  # a safe dummy angle inside the series branch
    half = 0.5 * th
    sinc_half = ca.sin(half) / half
    a = ca.if_else(small, 1 - th2 / 6 + th2**2 / 120 - th2**3 / 5040, ca.sin(th) / th)
    # (1 - cos th) / th^2 in the half-angle form, exact where the series is not used
    b = ca.if_else(small, 0.5 - th2 / 24 + th2**2 / 720 - th2**3 / 40320, 0.5 * sinc_half**2)
    K = skew(phi)
    return ca.SX.eye(3) + a * K + b * ca.mtimes(K, K)


def log(R: ca.SX) -> ca.SX:
    r"""
    Evaluates Log(R), the principal rotation vector.
    Args:
        - R: rotation matrix, shape (3, 3)
    Returns:
        - rotation vector, shape (3,)
    """
    v = vee(R)
    s2 = ca.dot(v, v)
    small = s2 < SWITCH**2
    s = ca.sqrt(ca.if_else(small, 1.0, s2))  # safe dummy inside the series branch
    c = 0.5 * (ca.trace(R) - 1)
    # arcsin(s) / s = 1 + s^2/6 + 3 s^4/40 + 5 s^6/112 + ... (theta below pi/2 near the switch)
    ratio = ca.if_else(small, 1 + s2 / 6 + 3 * s2**2 / 40 + 5 * s2**3 / 112, ca.atan2(s, c) / s)
    return ratio * v


def jl(phi: ca.SX) -> ca.SX:
    r"""
    Returns J_l(\phi) = I + g_2 [\phi]_\times + g_3 [\phi]_\times^2.
    """
    th2 = ca.dot(phi, phi)
    K = skew(phi)
    return ca.SX.eye(3) + g(2, th2) * K + g(3, th2) * ca.mtimes(K, K)


def jl_inv(phi: ca.SX) -> ca.SX:
    r"""
    Returns J_l^{-1}(\phi) = I - 1/2 [\phi]_\times + \beta [\phi]_\times^2.
    """
    K = skew(phi)
    return ca.SX.eye(3) - 0.5 * K + beta(ca.dot(phi, phi)) * ca.mtimes(K, K)


def gamma(n: int, w: ca.SX, dt: ca.SX | float) -> ca.SX:
    r"""
    Returns \Gamma_n(\omega, dt).
    Args:
        - n: 0, 1 or 2; any other is refused
        - w: the angular rate, rad/s, shape (3,)
        - dt: interval length, s
    Returns:
        - shape (3, 3)
    """
    if n not in (0, 1, 2):
        raise ValueError(f"the CasADi Gamma is defined for n = 0, 1, 2, got {n}")
    phi = w * dt
    th2 = ca.dot(phi, phi)
    K = skew(phi)
    return dt**n * (ca.SX.eye(3) / math.factorial(n) + g(n + 1, th2) * K + g(n + 2, th2) * ca.mtimes(K, K))
