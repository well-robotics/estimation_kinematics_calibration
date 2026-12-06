r"""
The kinematic measurement of Hartley's model (docs/contact_aided_ekf.md, Sections 2.2 and 5.8) for contacts in the
state, in use order:

    z_i = R y_i - (p_{c_i} - p)                     world-frame innovation at the prior
    H_i = [0, 0, -I, ..., I, ..., 0]
        constant: z = H \delta to first order for the truth x \boxplus \delta
    \bar N = (I \otimes R) R_y (I \otimes R)^\top       the stacked R_y of models/sensors.py in W, block by block

The invariant EKF's error is \xi = -\delta, so z = -H \xi and its correction is Exp(K z) \hat X with K = P H^\top
S^{-1}. In the relative coordinates of state.py the Jacobian is I on \zeta_{c_i} and nothing else. The body-frame
innovation is \nu_i = R^\top z_i = y_i - R^\top (p_{c_i} - p), the residual of Bloesch's model.
"""

from __future__ import annotations

import numpy as np

from legged_estimation.models.hartley.state import P_, State, dim, foot


def innovation(x: State, y: np.ndarray, legs: list[int]) -> np.ndarray:
    r"""
    Returns the stacked world-frame innovations z_i = R y_i - (p_{c_i} - p) of the given robot contacts.
    Args:
        - x: the prior, with every given contact in its state
        - y: contact points of all M robot contacts relative to the base, B, m, shape (M, 3)
        - legs: the robot contacts measured, in use order
    Returns:
        - shape (3k,) for k contacts
    """
    R = x.R_WB
    return np.concatenate([R @ y[i] - (x.feet[x.column(i)] - x.p) for i in legs]) if legs else np.zeros(0)


def measurement_jacobian(m: int, columns: list[int]) -> np.ndarray:
    r"""
    Returns the stacked constant Jacobian H of the innovations of the given contact columns: -I on \xi_p, I on
    \xi_{c_i}.
    Returns:
        - shape (3k, 15 + 3m)
    """
    H = np.zeros((3 * len(columns), dim(m)))
    for r, j in enumerate(columns):
        H[3 * r : 3 * r + 3, P_] = -np.eye(3)
        H[3 * r : 3 * r + 3, foot(j)] = np.eye(3)
    return H


def relative_jacobian(m: int, columns: list[int]) -> np.ndarray:
    r"""
    Returns H D^{-1} of the given contact columns: I on \zeta_{c_i}, nothing else.
    Returns:
        - shape (3k, 15 + 3m)
    """
    H = np.zeros((3 * len(columns), dim(m)))
    for r, j in enumerate(columns):
        H[3 * r : 3 * r + 3, foot(j)] = np.eye(3)
    return H


def world_noise(R_WB: np.ndarray, R_y: np.ndarray) -> np.ndarray:
    r"""
    Returns \bar N = (I \otimes R) R_y (I \otimes R)^\top, computed block by block, R R_{y,rs} R^\top.
    Args:
        - R_WB: the prior attitude, shape (3, 3)
        - R_y: covariance of the stacked measurements, B, m^2, shape (3k, 3k)
    Returns:
        - shape (3k, 3k)
    """
    k = R_y.shape[0] // 3
    N = np.zeros_like(R_y)
    for r in range(k):
        for s in range(k):
            block = R_y[3 * r : 3 * r + 3, 3 * s : 3 * s + 3]
            if r == s or block.any():
                N[3 * r : 3 * r + 3, 3 * s : 3 * s + 3] = R_WB @ block @ R_WB.T
    return N
