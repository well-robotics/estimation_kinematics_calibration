r"""
The process model of Hartley et al. (RSS 2018, IJRR 2020) in the conventions of docs/contact_aided_ekf.md and
docs/contact_aided_mhe.md: the exact zero-order-hold step, its transition and its noise, and the addition of a contact.

    f_k(X, \theta) = (R \Gamma_0, v + R \Gamma_1 \hat a + g dt, p + dt v + R \Gamma_2 \hat a + 1/2 g dt^2, p_{c_i})
        \Gamma_n = \Gamma_n(\hat\omega, dt)
    f_k(Exp(\delta) X) = Exp(\Phi_g \delta) f_k(X)      \Phi_g constant
    f_k(X, \theta + \delta\theta) \approx f_k(X, \theta) Exp(B \delta\theta)
    \Phi^L, Q^L = e^{A^L dt}, \int_0^{dt} e^{A^L s} Q_c e^{A^L s \top} ds
        body frame at the end of the step; Van Loan

with B the bias block of \Phi^L. In the world frame, \Phi_k = T_{k+1} \Phi^L T_k^{-1} and Q_k = T_{k+1} Q^L
T_{k+1}^\top, with T = blockdiag(Ad_X, I_6) at the posterior (T_k) and the prior (T_{k+1}).

Noise: the body-frame densities of models/sensors.py. The accelerometer density may be a diagonal (the papers' general
\Sigma^a), which Van Loan integrates exactly. The slip density must be isotropic, \sigma_c^2 I: the papers write a
general \Sigma^v in the contact frame, and isotropy, the official code's choice, makes the contact frame's rotation drop
out. A contact in swing is not in the state; the swing density is not used. A contact may carry its own scale of the
stance density over an interval (the front end's, data/frontend.py): s_j \sigma_c^2 I is still isotropic, so each foot
block stays exact and uncorrelated with every other.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm

from legged_estimation.lie import sek3, so3
from legged_estimation.models.hartley.state import (BASE, P_, R_, V_, State, T_matrix, ba, base_index, bw, dim,
                                                     foot)
from legged_estimation.models.sensors import GRAVITY_W, ImuNoise, SlipNoise

PSI_SERIES_ANGLE = 0.1  # |w_hat| dt below which Psi's series stops at i + j <= 8
PSI_TERMS = (8, 18)  # i + j at most this below PSI_SERIES_ANGLE, and below 1 rad


def propagate(x: State, a: np.ndarray, w: np.ndarray, dt: float) -> State:
    r"""
    Moves the state over one interval with the IMU reading held and the biases of x: the exact solution of the
    noiseless model, f_k of docs/contact_aided_ekf.md (Section 5.3).
    Args:
        - x: state at the start of the interval
        - a: specific force reading, B, m/s^2, shape (3,)
        - w: angular rate reading, B, rad/s, shape (3,)
        - dt: interval length, s
    Returns:
        - the prediction at the end of the interval, with the same contacts
    """
    a_hat, w_hat = a - x.b_a, w - x.b_w
    G0, G1, G2 = (so3.gamma(n, w_hat, dt) for n in range(3))
    R = x.R_WB
    return State(R_WB=R @ G0, v=x.v + R @ (G1 @ a_hat) + GRAVITY_W * dt,
                 p=x.p + dt * x.v + R @ (G2 @ a_hat) + 0.5 * GRAVITY_W * dt * dt,
                 feet=np.array(x.feet, dtype=float).reshape(-1, 3).copy(), legs=x.legs, b_w=x.b_w.copy(),
                 b_a=x.b_a.copy())


def phi_g(dt: float, m: int) -> np.ndarray:
    r"""
    Returns \Phi_g, the transition of a left increment of the group part through one step: I on the diagonal,
    [g]_\times dt from attitude to velocity, 1/2 [g]_\times dt^2 from attitude to position, dt I from velocity to
    position.
    Args:
        - dt: interval length, s
        - m: number of contacts
    Returns:
        - shape (9 + 3m, 9 + 3m)
    """
    Phi = np.eye(BASE + 3 * m)
    G = so3.skew(GRAVITY_W)
    Phi[V_, R_] = G * dt
    Phi[P_, R_] = 0.5 * G * dt * dt
    Phi[P_, V_] = dt * np.eye(3)
    return Phi


def base_A(w_hat: np.ndarray, a_hat: np.ndarray) -> np.ndarray:
    r"""
    Returns the error dynamics A^L of the base and the biases, order (R, v, p, b_w, b_a).
    Args:
        - w_hat, a_hat: bias-corrected readings, B, rad/s and m/s^2, shape (3,) each
    Returns:
        - shape (15, 15)
    """
    A = np.zeros((15, 15))
    W = so3.skew(w_hat)
    I3 = np.eye(3)
    A[0:3, 0:3] = -W
    A[0:3, 9:12] = -I3
    A[3:6, 0:3] = -so3.skew(a_hat)
    A[3:6, 3:6] = -W
    A[3:6, 12:15] = -I3
    A[6:9, 3:6] = I3
    A[6:9, 6:9] = -W
    return A


def A_L(w_hat: np.ndarray, a_hat: np.ndarray, m: int) -> np.ndarray:
    r"""
    Returns the body-frame error dynamics A^L of docs/contact_aided_ekf.md (Section 5.4), with -[\hat\omega]_\times on
    every contact.
    Args:
        - w_hat, a_hat: bias-corrected readings, B, shape (3,) each
        - m: number of contacts
    Returns:
        - shape (15 + 3m, 15 + 3m)
    """
    A = np.zeros((dim(m), dim(m)))
    idx = base_index(m)
    A[np.ix_(idx, idx)] = base_A(w_hat, a_hat)
    for j in range(m):
        A[foot(j), foot(j)] = -so3.skew(w_hat)
    return A


def foot_densities(slip: SlipNoise, m: int, scale: np.ndarray | None = None) -> np.ndarray:
    r"""
    Returns the stance slip density of each contact column, s_j \sigma_c^2.
    Args:
        - slip: noise densities; the stance slip density must be isotropic (else ValueError)
        - m: number of contacts
        - scale: each column's s_j, positive and finite, shape (m,), or None for s_j = 1
    Returns:
        - shape (m,)
    """
    sc = slip.isotropic_stance()
    if scale is None:
        return np.full(m, sc)
    scale = np.asarray(scale, dtype=float)
    if scale.shape != (m,) or not np.all((scale > 0.0) & np.isfinite(scale)):
        raise ValueError(f"a slip scale must be one positive, finite number per contact column ({m}), got {scale}")
    return sc * scale


def Q_c(imu: ImuNoise, slip: SlipNoise, m: int, scale: np.ndarray | None = None) -> np.ndarray:
    r"""
    Returns the body-frame noise density Q_c = blockdiag(\sigma_\omega^2 I, \Sigma_a, 0, s_j \sigma_c^2 I per
    contact, \sigma_{b_\omega}^2 I, \sigma_{b_a}^2 I).
    Args:
        - imu, slip: noise densities; the stance slip density must be isotropic (else ValueError)
        - m: number of contacts
        - scale: each contact column's scale of the stance density, shape (m,), or None for none
    Returns:
        - shape (15 + 3m, 15 + 3m)
    """
    sc = foot_densities(slip, m, scale)
    Q = np.zeros((dim(m), dim(m)))
    Q[R_, R_] = imu.sigma2_w * np.eye(3)
    Q[V_, V_] = np.diag(imu.sigma2_a)
    for j in range(m):
        Q[foot(j), foot(j)] = sc[j] * np.eye(3)
    Q[bw(m), bw(m)] = imu.sigma2_bw * np.eye(3)
    Q[ba(m), ba(m)] = imu.sigma2_ba * np.eye(3)
    return Q


def base_transition(w_hat: np.ndarray, a_hat: np.ndarray, dt: float, imu: ImuNoise) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Returns \Phi^L and Q^L of the base and the biases (15 x 15, order R, v, p, b_w, b_a) by one Van Loan exponential,

        exp([[-A^L, Q_c], [0, A^{L\top}]] dt) = [[*, E_12], [0, E_22]]
        \Phi^L = E_22^\top
        Q^L = E_22^\top E_12

    computed in coordinates scaled by each block's leading-order standard deviation (\sigma_\omega \sqrt{dt},
    \sigma_a \sqrt{dt}, \sigma_a \sqrt{dt^3/3}, \sigma_{b_\omega} \sqrt{dt}, \sigma_{b_a} \sqrt{dt}), so that every
    block keeps its relative accuracy: with the B1 values the blocks of Q^L span 1e-20 (position against gyro bias) to
    1e-5 (velocity), and the unscaled exponential misses a blockwise 1e-11 on a few draws in a hundred.
    Args:
        - w_hat, a_hat: bias-corrected readings, B, shape (3,) each
        - dt: interval length, s
        - imu: IMU noise densities
    Returns:
        - \Phi^L, shape (15, 15)
        - Q^L, symmetrized, shape (15, 15)
    """
    if not dt > 0:
        raise ValueError(f"an interval must be positive, got {dt}")
    sa = float(np.max(imu.sigma2_a))
    d = np.repeat(np.sqrt([imu.sigma2_w * dt, sa * dt, sa * dt**3 / 3, imu.sigma2_bw * dt, imu.sigma2_ba * dt]), 3)
    Qc = np.diag(np.concatenate([np.full(3, imu.sigma2_w), imu.sigma2_a, np.zeros(3), np.full(3, imu.sigma2_bw),
                                 np.full(3, imu.sigma2_ba)]))
    A_s = base_A(w_hat, a_hat) * d[None, :] / d[:, None]
    Q_s = Qc / np.outer(d, d)
    M = np.zeros((30, 30))
    M[:15, :15], M[:15, 15:], M[15:, 15:] = -A_s, Q_s, A_s.T
    E = expm(M * dt)
    Phi_s = E[15:, 15:].T
    QL_s = Phi_s @ E[:15, 15:]
    Phi = Phi_s * d[:, None] / d[None, :]
    QL = QL_s * np.outer(d, d)
    return Phi, 0.5 * (QL + QL.T)


def transition_matrices(w_hat: np.ndarray, a_hat: np.ndarray, dt: float, imu: ImuNoise, slip: SlipNoise,
                        m: int, scale: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Returns \Phi^L and Q^L over the base, m contacts and the biases: the 15 x 15 Van Loan part, plus \Gamma_0^\top and
    s_j \sigma_c^2 dt I per contact, uncorrelated with everything else (docs/contact_aided_ekf.md, Section 5.6).
    Args:
        - w_hat, a_hat: bias-corrected readings, B, shape (3,) each
        - dt: interval length, s
        - imu, slip: noise densities
        - m: number of contacts
        - scale: each contact column's scale of the stance density over the interval, shape (m,), or None for none
    Returns:
        - \Phi^L, shape (15 + 3m, 15 + 3m)
        - Q^L, shape (15 + 3m, 15 + 3m)
    """
    sc = foot_densities(slip, m, scale)
    Phi15, Q15 = base_transition(w_hat, a_hat, dt, imu)
    Phi, Q = np.zeros((dim(m), dim(m))), np.zeros((dim(m), dim(m)))
    idx = base_index(m)
    Phi[np.ix_(idx, idx)], Q[np.ix_(idx, idx)] = Phi15, Q15
    G0T = so3.gamma(0, w_hat, dt).T
    for j in range(m):
        Phi[foot(j), foot(j)] = G0T
        Q[foot(j), foot(j)] = sc[j] * dt * np.eye(3)
    return Phi, Q


def bias_block(w_hat: np.ndarray, a_hat: np.ndarray, dt: float) -> np.ndarray:
    r"""
    Returns B, the bias block of \Phi^L = e^{A^L dt} on the base rows (R, v, p), columns (b_\omega, b_a): how a bias
    change moves the end of the step, seen from the body at its end; f(X, \theta + \delta\theta) \approx f(X, \theta)
    Exp(B \delta\theta). The contact rows are zero.
    Args:
        - w_hat, a_hat: bias-corrected readings, B, rad/s and m/s^2, shape (3,) each
        - dt: interval length, s
    Returns:
        - shape (9, 6)
    """
    return expm(base_A(w_hat, a_hat) * dt)[0:9, 9:15]


def psi(w_hat: np.ndarray, a_hat: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Returns \Psi_1 and \Psi_2 by their double series (docs/contact_aided_ekf.md, Section 5.5), exact and stable at every
    rate below \theta = |\hat\omega| dt = 1:

        \Psi_1 = \sum_{i,j} dt^{i+j+2} / ((i+j+2) i! (j+1)!) [W^i \hat a]_\times W^j
        \Psi_2 = \sum_{i,j} dt^{i+j+3} / ((i+j+2) (i+j+3) i! (j+1)!) [W^i \hat a]_\times W^j
            W = [\hat\omega]_\times

    truncated at i + j <= 8 below \theta = 0.1 and i + j <= 18 below 1.
    Args:
        - w_hat, a_hat: bias-corrected readings, B, rad/s and m/s^2, shape (3,) each
        - dt: interval length, s
    Returns:
        - \Psi_1, \Psi_2, shape (3, 3) each; ValueError at \theta >= 1
    """
    th = float(np.linalg.norm(w_hat)) * dt
    if th >= 1.0:
        raise ValueError(f"Psi's series is set up for |w| dt < 1, got {th}")
    K = PSI_TERMS[0] if th < PSI_SERIES_ANGLE else PSI_TERMS[1]
    W = so3.skew(w_hat)
    Wa = [np.asarray(a_hat, dtype=float)]
    Wj = [np.eye(3)]
    for _ in range(K):
        Wa.append(W @ Wa[-1])
        Wj.append(Wj[-1] @ W)
    P1, P2 = np.zeros((3, 3)), np.zeros((3, 3))
    for i in range(K + 1):
        Si = so3.skew(Wa[i])
        for j in range(K + 1 - i):
            n = i + j
            term = Si @ Wj[j] / (math.factorial(i) * math.factorial(j + 1))
            P1 += dt ** (n + 2) / (n + 2) * term
            P2 += dt ** (n + 3) / ((n + 2) * (n + 3)) * term
    return P1, P2


def world_transition(x: State, x_next: State, w_hat: np.ndarray, a_hat: np.ndarray, dt: float, imu: ImuNoise,
                     slip: SlipNoise, scale: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Returns the world-frame \Phi_k = T_{k+1} \Phi^L T_k^{-1} and Van Loan's exact Q_k = T_{k+1} Q^L T_{k+1}^\top, with
    T_k at the posterior x and T_{k+1} at the prior.
    Args:
        - x: posterior at t_k
        - x_next: prior at t_{k+1}, f_k(x)
        - w_hat, a_hat: bias-corrected readings, B, shape (3,) each
        - dt: interval length, s
        - imu, slip: noise densities
        - scale: each contact column's scale of the stance density over the interval, shape (m,), or None for none
    Returns:
        - \Phi_k, Q_k, shape (15 + 3m, 15 + 3m) each
    """
    PhiL, QL = transition_matrices(w_hat, a_hat, dt, imu, slip, x.m, scale)
    T1 = T_matrix(x_next)
    T0_inv = np.eye(dim(x.m))
    n = BASE + 3 * x.m
    T0_inv[:n, :n] = sek3.adjoint(*sek3.inverse(x.R_WB, x.T))
    return T1 @ PhiL @ T0_inv, T1 @ QL @ T1.T


def augmentation(m: int, R_WB: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Returns F_a and G_a of a contact appended to m contacts: \xi_c = \xi_p + R^+ n_y to first order, inserted after the
    contacts and before the biases.
    Args:
        - m: contacts before the addition
        - R_WB: posterior attitude
    Returns:
        - F_a, shape (15 + 3(m+1), 15 + 3m)
        - G_a, shape (15 + 3(m+1), 3)
    """
    F = np.zeros((dim(m + 1), dim(m)))
    n = BASE + 3 * m
    F[:n, :n] = np.eye(n)
    F[n : n + 3, P_] = np.eye(3)
    F[n + 3 :, n:] = np.eye(6)
    G = np.zeros((dim(m + 1), 3))
    G[n : n + 3] = R_WB
    return F, G


def kept(m: int, gone: list[int]) -> list[int]:
    """
    Returns the indices of the increment that remain when the contact columns gone are removed (the exact marginal).
    Args:
        - m: number of contacts before the removal
        - gone: the contact columns removed
    Returns:
        - indices into an increment of size 15 + 3m, in order
    """
    keep_cols = [j for j in range(m) if j not in gone]
    return [*range(BASE), *[r for j in keep_cols for r in range(BASE + 3 * j, BASE + 3 + 3 * j)],
            *range(BASE + 3 * m, BASE + 6 + 3 * m)]
