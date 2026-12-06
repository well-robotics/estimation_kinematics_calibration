r"""
The kinematic measurement of Bloesch's model (docs/contact_aided_ekf.md, Sections 2.2 and 4.6): each contact
point relative to the base,
in B, for the contacts a step uses (rows in use order). Its covariance is the stacked R_y of models/sensors.py.

    h_i(x) = R_WB^\top (p_{c_i} - p)
    \partial h_i / \partial \delta:  -R_WB^\top on p,  [h_i(x)]_\times on \theta,  R_WB^\top on p_{c_i}
"""

from __future__ import annotations

import numpy as np

from legged_estimation.lie import so3
from legged_estimation.models.bloesch.state import P_, TH_, State, dim, foot


def h(x: State) -> np.ndarray:
    r"""
    Predicts the kinematic measurements of all m contacts, h_i(x) = R_WB^\top (p_{c_i} - p).
    Args:
        - x: a state
    Returns:
        - contact points relative to the base, B, m, shape (m, 3)
    """
    return (x.feet - x.p) @ x.R_WB


def H_matrix(x: State, contacts: np.ndarray | None = None) -> np.ndarray:
    r"""
    Returns the Jacobian of the stacked measurements of the given contacts in the error coordinates.
    Args:
        - x: the linearization point
        - contacts: the contacts measured, in use order; None for all m
    Returns:
        - H, shape (3k, 15 + 3m) for k contacts
    """
    used = range(x.m) if contacts is None else [int(i) for i in contacts]
    H = np.zeros((3 * len(used), dim(x.m)))
    R_BW = x.R_WB.T
    r_b = h(x)
    for r, i in enumerate(used):
        rows = slice(3 * r, 3 * r + 3)
        H[rows, P_] = -R_BW
        H[rows, TH_] = so3.skew(r_b[i])
        H[rows, foot(i)] = R_BW
    return H
