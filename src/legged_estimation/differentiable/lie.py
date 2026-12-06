r"""
SO(3) and SE_k(3) in JAX, the twins of lie/so3.py and lie/sek3.py, written as the CasADi twins are (lie/symbolic/) so
that every value and every derivative is finite and exact at exactly zero angle: each map is a function of
\theta^2 through entire functions summed as series below two radians and taken from their closed forms above.

    g_q(\theta^2) = \sum_{l \ge 0} (-\theta^2)^l / (2l + q)!        q = 1..5
    \beta(\theta^2) = 1/\theta^2 - (1+\cos\theta)/(2\theta\sin\theta)
    Exp(\phi) = I + g_1 [\phi]_\times + g_2 [\phi]_\times^2
    J_l(\phi) = I + g_2 [\phi]_\times + g_3 [\phi]_\times^2
    J_l^{-1}(\phi) = I - 1/2 [\phi]_\times + \beta [\phi]_\times^2
    J_r(\phi) = J_l(-\phi)
    \Gamma_n(\omega, dt) = dt^n (I/n! + g_{n+1} K + g_{n+2} K^2)      K = [\omega dt]_\times,  n = 0..3
    Log(R) = (\theta/\sin\theta) v                  v = vee(R), \sin\theta = |v|
        \theta/\sin\theta = \arcsin(s)/s as a series in s^2 below 1e-3, atan2 above

A branch that is not selected is evaluated at a safe argument (the series at zero, the closed form at one radian), so
that neither its value nor its derivative can be infinite: jnp.where selects values and tangents, and a reverse pass
would otherwise multiply a zero by an infinity. The numpy twin switches to shorter series at 1e-4 (Exp, Log, the
Jacobians) and 0.1 (\Gamma_n); the two agree to rounding on both sides of every switch (tests/differentiable).

SE_k(3) as in lie/sek3.py: an element is the pair (R, T), T of shape (k, 3) holding the columns t_i as rows.

    X_1 X_2 = (R_1 R_2, R_1 t'_i + t_i)
    X^{-1} = (R^\top, -R^\top t_i)
    Exp(\xi) = (Exp \phi, J_l(\phi) \rho_i)        Log X = (\phi, J_l^{-1}(\phi) t_i)
    Ad_X = [[R, 0], [[t_i]_\times R, R]]

Log is taken of rotations far from \pi only (a residual, a correction, a step); unlike the numpy twin it does not raise
near \pi, where its series branch would be wrong.
"""

from __future__ import annotations

import math
from fractions import Fraction

import jax.numpy as jnp

SWITCH = 2.0  # rad: series below, closed forms above
TERMS = 18
LOG_SWITCH = 1e-3  # |vee(R)| = sin(theta) below which Log reads its series


def _bernoulli(n: int) -> list[Fraction]:
    """
    Returns the Bernoulli numbers B_0..B_n (B_1 = -1/2), exactly.
    """
    B = [Fraction(1)]
    for m in range(1, n + 1):
        B.append(-sum(math.comb(m + 1, k) * B[k] for k in range(m)) / (m + 1))
    return B


_BERN = _bernoulli(2 * TERMS + 2)
_G = {q: [(-1) ** j / math.factorial(2 * j + q) for j in range(TERMS)] for q in (1, 2, 3, 4, 5)}
_BETA = [float(abs(_BERN[2 * k]) / math.factorial(2 * k)) for k in range(1, TERMS + 1)]
_I3 = jnp.eye(3)


def _horner(coeffs: list[float], t: jnp.ndarray) -> jnp.ndarray:
    out = jnp.asarray(coeffs[-1], dtype=t.dtype)
    for c in reversed(coeffs[:-1]):
        out = out * t + c
    return out


def _closed(q: int, th: jnp.ndarray) -> jnp.ndarray:
    s, c = jnp.sin(th), jnp.cos(th)
    if q == 1:
        return s / th
    if q == 2:
        h = 0.5 * th
        return 0.5 * (jnp.sin(h) / h) ** 2
    if q == 3:
        return (th - s) / th**3
    if q == 4:
        return (0.5 * th**2 + c - 1.0) / th**4
    return (th**3 / 6.0 - th + s) / th**5


def g(q: int, th2: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns g_q(\theta^2) = \sum_l (-\theta^2)^l / (2l + q)! for q = 1..5.
    Args:
        - q: the order, 1 to 5
        - th2: \theta^2, a scalar
    Returns:
        - g_q, a scalar
    """
    small = th2 < SWITCH**2
    series = _horner(_G[q], jnp.where(small, th2, 0.0))
    closed = _closed(q, jnp.sqrt(jnp.where(small, 1.0, th2)))
    return jnp.where(small, series, closed)


def beta(th2: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns \beta(\theta^2) = 1/\theta^2 - (1+\cos\theta)/(2\theta\sin\theta), the [\phi]_\times^2 coefficient of
    J_l^{-1}, for an angle below \pi.
    """
    small = th2 < SWITCH**2
    series = _horner(_BETA, jnp.where(small, th2, 0.0))
    th = jnp.sqrt(jnp.where(small, 1.0, th2))
    closed = 1.0 / th**2 - (1.0 + jnp.cos(th)) / (2.0 * th * jnp.sin(th))
    return jnp.where(small, series, closed)


def skew(w: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns [w]_\times, with skew(a) @ b = a \times b.
    Args:
        - w: shape (3,)
    Returns:
        - shape (3, 3)
    """
    z = jnp.zeros_like(w[0])
    return jnp.stack([jnp.stack([z, -w[2], w[1]]), jnp.stack([w[2], z, -w[0]]), jnp.stack([-w[1], w[0], z])])


def vee(S: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns w with [w]_\times = 1/2 (S - S^\top).
    Args:
        - S: shape (3, 3)
    Returns:
        - shape (3,)
    """
    return 0.5 * jnp.stack([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]])


def exp(phi: jnp.ndarray) -> jnp.ndarray:
    r"""
    Evaluates Exp(\phi).
    Args:
        - phi: rotation vector, rad, shape (3,)
    Returns:
        - rotation matrix, shape (3, 3)
    """
    th2 = phi @ phi
    K = skew(phi)
    return _I3 + g(1, th2) * K + g(2, th2) * (K @ K)


def log(R: jnp.ndarray) -> jnp.ndarray:
    r"""
    Evaluates Log(R), the principal rotation vector, for a rotation far from \pi.
    Args:
        - R: rotation matrix, shape (3, 3)
    Returns:
        - rotation vector, rad, shape (3,)
    """
    v = vee(R)
    s2 = v @ v
    small = s2 < LOG_SWITCH**2
    t = jnp.where(small, s2, 0.0)
    s = jnp.sqrt(jnp.where(small, 1.0, s2))
    c = 0.5 * (jnp.trace(R) - 1.0)
    # arcsin(s)/s = 1 + s^2/6 + 3 s^4/40 + 5 s^6/112 + 35 s^8/1152, theta below pi/2 near the switch
    series = 1.0 + t * (1.0 / 6.0 + t * (3.0 / 40.0 + t * (5.0 / 112.0 + t * 35.0 / 1152.0)))
    ratio = jnp.where(small, series, jnp.arctan2(s, c) / s)
    return ratio * v


def jl(phi: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns J_l(\phi) = I + g_2 [\phi]_\times + g_3 [\phi]_\times^2.
    """
    th2 = phi @ phi
    K = skew(phi)
    return _I3 + g(2, th2) * K + g(3, th2) * (K @ K)


def jr(phi: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns J_r(\phi) = J_l(-\phi).
    """
    return jl(-phi)


def jl_inv(phi: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns J_l^{-1}(\phi) = I - 1/2 [\phi]_\times + \beta [\phi]_\times^2, for an angle below \pi.
    """
    K = skew(phi)
    return _I3 - 0.5 * K + beta(phi @ phi) * (K @ K)


def jr_inv(phi: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns J_r^{-1}(\phi) = J_l^{-1}(-\phi).
    """
    return jl_inv(-phi)


def gamma(n: int, w: jnp.ndarray, dt: jnp.ndarray | float) -> jnp.ndarray:
    r"""
    Evaluates the integrated rotation matrix \Gamma_n(\omega, dt), n = 0..3.
    Args:
        - n: order, 0 to 3
        - w: angular rate, rad/s, shape (3,)
        - dt: interval, s
    Returns:
        - shape (3, 3)
    """
    if n not in (0, 1, 2, 3):
        raise ValueError(f"Gamma is defined here for n = 0..3, got {n}")
    phi = w * dt
    th2 = phi @ phi
    K = skew(phi)
    return dt**n * (_I3 / math.factorial(n) + g(n + 1, th2) * K + g(n + 2, th2) * (K @ K))


def sek3_exp(xi: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""
    Evaluates Exp(\xi) = (Exp \phi, J_l(\phi) \rho_i) of SE_k(3).
    Args:
        - xi: tangent vector (\phi, \rho_1, ..., \rho_k), shape (3 + 3k,)
    Returns:
        - R, shape (3, 3)
        - T, shape (k, 3)
    """
    phi, rho = xi[:3], xi[3:].reshape(-1, 3)
    return exp(phi), rho @ jl(phi).T


def sek3_log(R: jnp.ndarray, T: jnp.ndarray) -> jnp.ndarray:
    r"""
    Evaluates Log X = (\phi, J_l^{-1}(\phi) t_i) of SE_k(3), \phi = Log R far from \pi.
    Args:
        - R: shape (3, 3)
        - T: shape (k, 3)
    Returns:
        - shape (3 + 3k,)
    """
    phi = log(R)
    return jnp.concatenate([phi, (T @ jl_inv(phi).T).reshape(-1)])


def compose(R1: jnp.ndarray, T1: jnp.ndarray, R2: jnp.ndarray, T2: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""
    Returns X_1 X_2 = (R_1 R_2, R_1 t'_i + t_i) of SE_k(3).
    """
    return R1 @ R2, T2 @ R1.T + T1


def inverse(R: jnp.ndarray, T: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""
    Returns X^{-1} = (R^\top, -R^\top t_i) of SE_k(3).
    """
    return R.T, -T @ R


def adjoint(R: jnp.ndarray, T: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns Ad_X of SE_k(3), with X Exp(\xi) X^{-1} = Exp(Ad_X \xi).
    Args:
        - R: shape (3, 3)
        - T: shape (k, 3)
    Returns:
        - shape (3 + 3k, 3 + 3k)
    """
    k = T.shape[0]
    Ad = jnp.zeros((3 + 3 * k, 3 + 3 * k), dtype=R.dtype)
    Ad = Ad.at[:3, :3].set(R)
    for i in range(k):
        rows = slice(3 + 3 * i, 6 + 3 * i)
        Ad = Ad.at[rows, :3].set(skew(T[i]) @ R)
        Ad = Ad.at[rows, rows].set(R)
    return Ad
