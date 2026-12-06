r"""
A window's raw data, the flat form the C++ kernel's bindings take and give back. It holds what a solver needs to
evaluate the factors at its own iterates: states, readings, measurements, frozen whiteners and the arrival; never
residuals at an iterate, only step_prior's frozen linear models. Row and column orders are those of the family's window
(problems/bloesch/window.py, problems/hartley/window.py), which also give the inverse, window_from_arrays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindowArrays:
    """
    One window as arrays. Lists run over the nodes (states, legs, y, measured, placed, W_kinematic, frozen) or over the
    intervals (imu, transition_legs, W_transition).
    """

    family: str  # "bloesch" or "hartley"
    states: list[np.ndarray]  # each node's packed state, shape (21 + 3m_j,)
    legs: list[tuple[int, ...]]  # the robot contact of each column of each node
    anchor: np.ndarray  # the arrival's anchor, packed
    anchor_legs: tuple[int, ...]  # its contacts
    W0: np.ndarray  # the arrival's square-root information, shape (r, q)
    S0: np.ndarray  # the coordinates of xi it holds, shape (q,)
    c0: np.ndarray  # its offset, shape (r,)
    kinematic_linearization: str  # Hartley: current or step_prior; Bloesch: current
    imu: list[tuple[np.ndarray, np.ndarray, float]]  # (a, w, dt) of each interval
    transition_legs: list[tuple[int, ...]]  # the contacts of each transition
    W_transition: list[np.ndarray]  # each transition's whitener
    y: list[np.ndarray | None]  # all the robot's contact points at each node, or None
    measured: list[tuple[int, ...] | None]  # the contacts each node measures, or None
    placed: list[tuple[int, ...] | None]  # the contacts added at each node (Hartley)
    W_kinematic: list[np.ndarray | None]  # each node's stacked kinematic whitener, shape (3k, 3k)
    frozen: list[list | None]  # Hartley step_prior: (leg, e0, J0, packed x_lin, its legs) per frozen contact
