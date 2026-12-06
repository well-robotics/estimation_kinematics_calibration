r"""
Independent references for the Lie tests: the power series of the maps, summed in extended precision (numpy longdouble,
64-bit mantissa on x86-64) with exact rational coefficients, so that they carry no rounding of their own at the float64
level and share no code with the implementation.

    Exp(\xi) = \sum_n \hat\xi^n / n!
        J_l(\xi) = \sum_n ad_\xi^n / (n+1)!      J_l^{-1}(\xi) = \sum_n B_n ad_\xi^n / n!
    \Gamma_n(\omega, dt) = dt^n \sum_m [\omega dt]_\times^m / (m+n)!      B_n Bernoulli numbers, B_1 = -1/2
    ad_\xi = [[[\phi]_\times, 0], [[\rho_i]_\times, [\phi]_\times]]      \xi = (\phi, \rho_1, ..., \rho_k)

The series converge for every angle used (J_l^{-1} below 2\pi); eighty terms leave below 1e-19 up to 3 rad.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

LD = np.longdouble
TERMS = 80


def bernoulli(n: int) -> list[Fraction]:
    """
    Returns B_0..B_n with B_1 = -1/2, by the Akiyama-Tanigawa algorithm (which gives B_1 = +1/2; the sign is flipped).
    """
    out, a = [], [Fraction(0)] * (n + 1)
    for m in range(n + 1):
        a[m] = Fraction(1, m + 1)
        for j in range(m, 0, -1):
            a[j - 1] = j * (a[j - 1] - a[j])
        out.append(a[0])
    out[1] = -out[1]
    return out


_B = bernoulli(TERMS)


def _ld(q: Fraction) -> np.longdouble:
    return LD(q.numerator) / LD(q.denominator)


def skew(w) -> np.ndarray:
    a, b, c = (LD(v) for v in np.asarray(w, dtype=float))
    return np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]], dtype=LD)


def ad(xi) -> np.ndarray:
    xi = np.asarray(xi, dtype=float)
    k = len(xi) // 3 - 1
    A = np.zeros((3 + 3 * k, 3 + 3 * k), dtype=LD)
    P = skew(xi[:3])
    for i in range(k + 1):
        A[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = P
    for i in range(k):
        A[3 + 3 * i : 6 + 3 * i, :3] = skew(xi[3 + 3 * i : 6 + 3 * i])
    return A


def power_series(M: np.ndarray, coefficients: list[Fraction]) -> np.ndarray:
    """
    Returns sum_n c_n M^n in longdouble.
    """
    out, Mn = np.zeros(M.shape, dtype=LD), np.eye(M.shape[0], dtype=LD)
    for c in coefficients:
        out += _ld(c) * Mn
        Mn = Mn @ M
    return out


def exp_so3(phi) -> np.ndarray:
    return power_series(skew(phi), [Fraction(1, math.factorial(n)) for n in range(TERMS)])


def jl(xi) -> np.ndarray:
    """
    J_l of SO(3) (xi of length 3) or of SE_k(3).
    """
    A = skew(xi) if len(xi) == 3 else ad(xi)
    return power_series(A, [Fraction(1, math.factorial(n + 1)) for n in range(TERMS)])


def jl_inv(xi) -> np.ndarray:
    A = skew(xi) if len(xi) == 3 else ad(xi)
    return power_series(A, [_B[n] / math.factorial(n) for n in range(TERMS)])


def jr(xi) -> np.ndarray:
    return jl(-np.asarray(xi, dtype=float))


def jr_inv(xi) -> np.ndarray:
    return jl_inv(-np.asarray(xi, dtype=float))


def gamma(n: int, w, dt: float) -> np.ndarray:
    phi = np.asarray(w, dtype=float) * dt
    return LD(dt) ** n * power_series(skew(phi), [Fraction(1, math.factorial(m + n)) for m in range(TERMS)])


def exp_sek3(xi) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Exp(\xi) as (R, T), T row i the column t_i = J_l(\phi) \rho_i.
    """
    xi = np.asarray(xi, dtype=float)
    J = jl(xi[:3])
    return exp_so3(xi[:3]), np.array([J @ np.asarray(r, dtype=LD) for r in xi[3:].reshape(-1, 3)], dtype=LD)


def scalar_series(coefficients: list[Fraction], t: float, derivative: int = 0) -> np.longdouble:
    """
    Returns the derivative-th derivative of sum_l c_l t^l at t, in longdouble.
    """
    t = LD(t)
    out = LD(0)
    for l, c in enumerate(coefficients):
        if l < derivative:
            continue
        out += _ld(c) * LD(math.perm(l, derivative)) * t ** (l - derivative)
    return out


def g_coefficients(q: int) -> list[Fraction]:
    r"""
    g_q(\theta^2) = \sum_l (-\theta^2)^l / (2l + q)!
    """
    return [Fraction((-1) ** l, math.factorial(2 * l + q)) for l in range(TERMS // 2)]


def beta_coefficients() -> list[Fraction]:
    r"""
    \beta(\theta^2) = \sum_{k \ge 1} |B_{2k}| / (2k)! \theta^{2k-2}
    """
    return [abs(_B[2 * k]) / math.factorial(2 * k) for k in range(1, TERMS // 2)]


def c3_coefficients() -> list[Fraction]:
    return [Fraction((-1) ** j * (j + 1), math.factorial(2 * j + 5)) for j in range(TERMS // 2)]


def as_float(a) -> np.ndarray:
    return np.asarray(a, dtype=float)
