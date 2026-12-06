r"""
SE_{2+m}(3) in CasADi, the twin of lie/sek3.py (docs/contact_aided_ekf.md, Section 5.1): an element is a rotation R
and the list of its columns.

    Exp(\xi) = (Exp \phi, J_l(\phi) \rho_i)
    Log X = (\phi, J_l^{-1}(\phi) t_i)
    X^{-1} = (R^\top, -R^\top t_i)
    X_1 X_2 = (R_1 R_2, R_1 t'_i + t_i)
    J_l^{-1}(\xi): diagonal J_l^{-1}(\phi), first block column -J_l^{-1}(\phi) C(\phi, \rho_i) J_l^{-1}(\phi)

C(\phi, \rho) uses c_1 = g_3, c_2 = g_4 and c_3 of series.py, series below two radians.
"""

from __future__ import annotations

import casadi as ca

from legged_estimation.lie.symbolic import so3
from legged_estimation.lie.symbolic.series import c3, g


def _columns(xi: ca.SX) -> int:
    """
    Returns k of a tangent vector of SE_k(3), which has 3 + 3k entries; any other length is refused.
    """
    if xi.shape[0] < 3 or xi.shape[0] % 3:
        raise ValueError(f"a tangent vector of SE_k(3) has 3 + 3k entries, got {xi.shape[0]}")
    return xi.shape[0] // 3 - 1


def c_block(phi: ca.SX, rho: ca.SX) -> ca.SX:
    r"""
    Returns C(\phi, \rho) (lie/sek3.py c_block).
    """
    th2 = ca.dot(phi, phi)
    P, Pr = so3.skew(phi), so3.skew(rho)
    PPr, PrP = ca.mtimes(P, Pr), ca.mtimes(Pr, P)
    PPrP = ca.mtimes(PPr, P)
    return (0.5 * Pr + g(3, th2) * (PPr + PrP + PPrP) + g(4, th2) * (ca.mtimes(P, PPr) + ca.mtimes(PrP, P) - 3 * PPrP)
            + c3(th2) * (ca.mtimes(PPrP, P) + ca.mtimes(P, PPrP)))


def exp(xi: ca.SX) -> tuple[ca.SX, list[ca.SX]]:
    r"""
    Returns Exp(\xi) = (Exp \phi, J_l(\phi) \rho_i).
    Args:
        - xi: (\phi, \rho_1, ..., \rho_k), shape (3 + 3k,); any other length is refused
    Returns:
        - the rotation, shape (3, 3)
        - the k columns, shape (3,) each
    """
    k = _columns(xi)
    phi = xi[0:3]
    J = so3.jl(phi)
    return so3.exp(phi), [ca.mtimes(J, xi[3 + 3 * i : 6 + 3 * i]) for i in range(k)]


def log(R: ca.SX, cols: list) -> ca.SX:
    r"""
    Returns Log X = (\phi, J_l^{-1}(\phi) t_i).
    Args:
        - R: the rotation of X, shape (3, 3)
        - cols: its k columns, shape (3,) each
    Returns:
        - shape (3 + 3k,)
    """
    phi = so3.log(R)
    Ji = so3.jl_inv(phi)
    return ca.vertcat(phi, *[ca.mtimes(Ji, t) for t in cols])


def inverse(R: ca.SX, cols: list) -> tuple[ca.SX, list[ca.SX]]:
    r"""
    Returns X^{-1} = (R^\top, -R^\top t_i).
    Args:
        - R: the rotation of X, shape (3, 3)
        - cols: its k columns, shape (3,) each
    Returns:
        - the rotation and the k columns
    """
    return R.T, [-ca.mtimes(R.T, t) for t in cols]


def compose(R1: ca.SX, cols1: list, R2: ca.SX, cols2: list) -> tuple[ca.SX, list[ca.SX]]:
    r"""
    Returns X_1 X_2 = (R_1 R_2, R_1 t'_i + t_i).
    Args:
        - R1, cols1: X_1: its rotation, shape (3, 3), and its k columns, shape (3,) each
        - R2, cols2: X_2, the same; two elements with different k are refused
    Returns:
        - the rotation and the k columns
    """
    return ca.mtimes(R1, R2), [ca.mtimes(R1, t2) + t1 for t1, t2 in zip(cols1, cols2, strict=True)]


def jl_inv(xi: ca.SX) -> ca.SX:
    r"""
    Returns J_l^{-1}(\xi) of SE_k(3) (lie/sek3.py jl_inv).
    Args:
        - xi: (\phi, \rho_1, ..., \rho_k), shape (3 + 3k,); any other length is refused
    Returns:
        - shape (3 + 3k, 3 + 3k)
    """
    k = _columns(xi)
    phi = xi[0:3]
    Ji = so3.jl_inv(phi)
    J = ca.SX.zeros(3 + 3 * k, 3 + 3 * k)
    J[0:3, 0:3] = Ji
    for i in range(k):
        rows = slice(3 + 3 * i, 6 + 3 * i)
        J[rows, rows] = Ji
        J[rows, 0:3] = -ca.mtimes(Ji, ca.mtimes(c_block(phi, xi[rows]), Ji))
    return J
