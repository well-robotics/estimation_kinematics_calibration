r"""
The matrix Lie group SE_{2+m}(3) of docs/contact_aided_ekf.md (Section 5.1) in numpy: a rotation with
k = 2 + m columns that all transform like points under it (velocity, position and the feet in stance).

    X = (R, t_1, ..., t_k)
    X^{-1} = (R^\top, -R^\top t_i)
    X_1 X_2 = (R_1 R_2, R_1 t'_i + t_i)                 the columns never interact
    Exp(\xi) = (Exp \phi, J_l(\phi) \rho_i)              \xi = (\phi, \rho_1, ..., \rho_k) in R^{3+3k}
    Log X = (\phi, J_l^{-1}(\phi) t_i)
    Ad_X = [[R, 0], [[t_i]_\times R, R]]      X Exp(\xi) = Exp(Ad_X \xi) X
    J_l(\xi) = [[J_l(\phi), 0], [C(\phi, \rho_i), J_l(\phi)]]
    J_r(\xi) = J_l(-\xi)

An element is stored as the pair (R, T) with T of shape (k, 3), row i holding t_i. C(\phi, \rho) is the block of SE(3)
(docs/contact_aided_ekf.md, Section 5.1): Barfoot's Q(\rho, \phi), moved from the upper right to the lower left by the
(\phi, \rho) order. Its coefficients c_1, c_2, c_3 cancel catastrophically at small angles (c_2 like \epsilon/\theta^4),
so they are evaluated by their series below two radians, where eighteen terms are exact to rounding, and by the closed
forms above.
"""

from __future__ import annotations

import math

import numpy as np

from legged_estimation.lie import so3

C_SERIES_ANGLE = 2.0
C_SERIES_TERMS = 18

# c1 = sum_j (-1)^j th^2j / (2j+3)!, c2 = sum_j (-1)^j th^2j / (2j+4)!, c3 = sum_j (-1)^j (j+1) th^2j / (2j+5)!
_C1 = np.array([(-1) ** j / math.factorial(2 * j + 3) for j in range(C_SERIES_TERMS)])
_C2 = np.array([(-1) ** j / math.factorial(2 * j + 4) for j in range(C_SERIES_TERMS)])
_C3 = np.array([(-1) ** j * (j + 1) / math.factorial(2 * j + 5) for j in range(C_SERIES_TERMS)])
_POWERS = np.arange(C_SERIES_TERMS)


def c_coefficients(th: float) -> tuple[float, float, float]:
    r"""
    Returns c_1 = (\theta - \sin\theta)/\theta^3, c_2 = (\theta^2 + 2\cos\theta - 2)/(2\theta^4) and
    c_3 = (2\theta - 3\sin\theta + \theta\cos\theta)/(2\theta^5) of docs/contact_aided_ekf.md (Section 5.1), by series
    below two radians.
    """
    if th < C_SERIES_ANGLE:
        powers = (th * th) ** _POWERS
        return float(_C1 @ powers), float(_C2 @ powers), float(_C3 @ powers)
    s, c = math.sin(th), math.cos(th)
    return ((th - s) / th**3, (th * th + 2 * c - 2) / (2 * th**4), (2 * th - 3 * s + th * c) / (2 * th**5))


def c_block(phi: np.ndarray, rho: np.ndarray) -> np.ndarray:
    r"""
    Returns the off-diagonal block C(\phi, \rho) of J_l:

        C = 1/2 P_\rho + c_1 (P P_\rho + P_\rho P + P P_\rho P) + c_2 (P^2 P_\rho + P_\rho P^2 - 3 P P_\rho P)
            + c_3 (P P_\rho P^2 + P^2 P_\rho P)      P = [\phi]_\times,  P_\rho = [\rho]_\times

    Args:
        - phi: rotation part, rad, shape (3,)
        - rho: one column of the tangent vector, shape (3,)
    Returns:
        - shape (3, 3)
    """
    c1, c2, c3 = c_coefficients(float(np.linalg.norm(phi)))
    P, Pr = so3.skew(phi), so3.skew(rho)
    PPr, PrP = P @ Pr, Pr @ P
    PPrP = PPr @ P
    return (0.5 * Pr + c1 * (PPr + PrP + PPrP) + c2 * (P @ PPr + PrP @ P - 3 * PPrP)
            + c3 * (PPrP @ P + P @ PPrP))


def _columns(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xi = np.asarray(xi, dtype=float)
    return xi[:3], xi[3:].reshape(-1, 3)


def exp(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Evaluates Exp(\xi) = (Exp \phi, J_l(\phi) \rho_i).
    Args:
        - xi: tangent vector (\phi, \rho_1, ..., \rho_k), shape (3 + 3k,)
    Returns:
        - R, shape (3, 3)
        - T, shape (k, 3)
    """
    phi, rho = _columns(xi)
    return so3.exp(phi), rho @ so3.jl(phi).T


def log(R: np.ndarray, T: np.ndarray) -> np.ndarray:
    r"""
    Evaluates Log X = (\phi, J_l^{-1}(\phi) t_i) with \phi = Log R, angle below \pi.
    Args:
        - R: shape (3, 3)
        - T: shape (k, 3)
    Returns:
        - shape (3 + 3k,)
    """
    phi = so3.log(R)
    return np.concatenate([phi, (np.asarray(T, dtype=float) @ so3.jl_inv(phi).T).ravel()])


def compose(R1: np.ndarray, T1: np.ndarray, R2: np.ndarray, T2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Returns X_1 X_2 = (R_1 R_2, R_1 t'_i + t_i).
    Args:
        - R1, T1: X_1: its rotation, shape (3, 3), and its k columns as rows, shape (k, 3)
        - R2, T2: X_2, the same; two elements with different k are refused
    Returns:
        - the rotation, shape (3, 3)
        - the columns as rows, shape (k, 3)
    """
    if np.shape(T1) != np.shape(T2):
        raise ValueError(f"SE_k(3) elements with different columns: {np.shape(T1)} and {np.shape(T2)}")
    return R1 @ R2, T2 @ R1.T + T1


def inverse(R: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Returns X^{-1} = (R^\top, -R^\top t_i).
    Args:
        - R, T: X: its rotation, shape (3, 3), and its k columns as rows, shape (k, 3)
    Returns:
        - the rotation, shape (3, 3)
        - the columns as rows, shape (k, 3)
    """
    return R.T, -T @ R


def adjoint(R: np.ndarray, T: np.ndarray) -> np.ndarray:
    r"""
    Returns Ad_X, with X Exp(\xi) X^{-1} = Exp(Ad_X \xi).
    Args:
        - R: shape (3, 3)
        - T: shape (k, 3)
    Returns:
        - shape (3 + 3k, 3 + 3k)
    """
    k = len(T)
    Ad = np.zeros((3 + 3 * k, 3 + 3 * k))
    Ad[:3, :3] = R
    for i in range(k):
        rows = slice(3 + 3 * i, 6 + 3 * i)
        Ad[rows, :3] = so3.skew(T[i]) @ R
        Ad[rows, rows] = R
    return Ad


def jl(xi: np.ndarray) -> np.ndarray:
    r"""
    Returns the left Jacobian, Exp(\xi + \epsilon) \approx Exp(J_l(\xi) \epsilon) Exp(\xi).
    Args:
        - xi: shape (3 + 3k,)
    Returns:
        - block lower triangular, diagonal J_l(\phi), first block column C(\phi, \rho_i), shape (3 + 3k, 3 + 3k)
    """
    phi, rho = _columns(xi)
    J = np.kron(np.eye(1 + len(rho)), so3.jl(phi))
    for i, r in enumerate(rho):
        J[3 + 3 * i : 6 + 3 * i, :3] = c_block(phi, r)
    return J


def jr(xi: np.ndarray) -> np.ndarray:
    r"""
    Returns the right Jacobian J_r(\xi) = J_l(-\xi).
    """
    return jl(-np.asarray(xi, dtype=float))


def jl_inv(xi: np.ndarray) -> np.ndarray:
    r"""
    Returns J_l(\xi)^{-1}: diagonal J_l^{-1}(\phi), first block column -J_l^{-1}(\phi) C(\phi, \rho_i) J_l^{-1}(\phi),
    so that Log(Exp(\epsilon) E) \approx r + J_l^{-1}(r) \epsilon for E = Exp(r).
    Args:
        - xi: shape (3 + 3k,)
    Returns:
        - shape (3 + 3k, 3 + 3k)
    """
    phi, rho = _columns(xi)
    Ji = so3.jl_inv(phi)
    n = 3 + 3 * len(rho)
    J = np.zeros((n, n))
    J[:3, :3] = Ji
    # c_block(phi, r) stacked over the columns: one angle and one [phi]x, the numbers of a loop over c_block
    c1, c2, c3 = c_coefficients(math.sqrt(phi @ phi))
    P = so3.skew(phi)
    x, y, z = rho.T
    Pr = np.zeros((len(rho), 3, 3))
    Pr[:, 0, 1], Pr[:, 0, 2], Pr[:, 1, 0], Pr[:, 1, 2], Pr[:, 2, 0], Pr[:, 2, 1] = -z, y, z, -x, -y, x
    PPr, PrP = P @ Pr, Pr @ P
    PPrP = PPr @ P
    C = 0.5 * Pr + c1 * (PPr + PrP + PPrP) + c2 * (P @ PPr + PrP @ P - 3 * PPrP) + c3 * (PPrP @ P + P @ PPrP)
    J[3:, :3] = (-Ji @ C @ Ji).reshape(-1, 3)
    for i in range(len(rho)):
        rows = slice(3 + 3 * i, 6 + 3 * i)
        J[rows, rows] = Ji
    return J


def jr_inv(xi: np.ndarray) -> np.ndarray:
    r"""
    Returns J_r(\xi)^{-1} = J_l^{-1}(-\xi), so that Log(E Exp(\epsilon)) \approx r + J_r^{-1}(r) \epsilon.
    """
    return jl_inv(-np.asarray(xi, dtype=float))


def bracket(xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
    r"""
    Returns the Lie bracket [\xi, \eta] = (\phi \times \psi, \phi \times \sigma_i - \psi \times \rho_i) of \xi = (\phi,
    \rho_i) and \eta = (\psi, \sigma_i).
    """
    phi, rho = _columns(xi)
    psi, sigma = _columns(eta)
    return np.concatenate([np.cross(phi, psi), (np.cross(phi, sigma) - np.cross(psi, rho)).ravel()])
