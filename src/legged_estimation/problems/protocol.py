r"""
What a window solver sees of a window problem: states on a chain of nodes, and factors that each touch one node or two
consecutive ones, whitened, with their Jacobians in each node's increment. Linearizing, moving the states and measuring
a distance are the problem's; the solver knows no model.

    e_f(x + d) = e_f(x) + J_f d + O(|d|^2)         a factor's whitened residual
    cost = 1/2 sum_f |e_f|^2                       when the problem has one (has_cost)

Hartley's window has no cost: its arrival keeps the Jacobian at the anchor, so A^\top e is not the gradient of any
function, and its zero is not a stationary point of the window cost (docs/contact_aided_mhe.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from legged_estimation.problems.arrays import WindowArrays


@dataclass(frozen=True)
class FactorBlock:
    """
    One whitened factor at the current states.
    """

    kind: str  # "arrival", "transition" or "kinematic"
    nodes: tuple[int, ...]  # the node it touches, or two consecutive ones
    e: np.ndarray  # whitened residual, shape (r,)
    J: tuple[np.ndarray, ...]  # its Jacobian on each node's increment, shape (r, d_node) each


class WindowProblem(Protocol):
    """
    A window: states, factors and the operations a solver needs.
    """

    family: str  # "bloesch" or "hartley"
    has_cost: bool  # whether A^T e is the gradient of 1/2 sum |e|^2 at every point
    nodes: tuple  # the states, oldest first

    @property
    def tangent_dims(self) -> list[int]:
        """
        The size of each node's increment.
        """

    @property
    def state_dims(self) -> list[int]:
        """
        The size of each node's increment of the model's state: all of tangent_dims, as no window holds auxiliary
        states.
        """

    def linearize(self) -> list[FactorBlock]:
        """
        Evaluates every factor at the current states: arrival, then each node's transition, then each node's kinematics.
        """

    def retract(self, increments: list[np.ndarray]) -> WindowProblem:
        """
        Returns the window with every state moved by its increment.
        """

    def boxminus(self, other: WindowProblem) -> list[np.ndarray]:
        """
        Returns the increment of each node from another window's states with the same contacts.
        """

    def cost(self) -> float:
        """
        Returns 1/2 sum |e|^2 (a window with has_cost only).
        """

    def unobservable_directions(self) -> np.ndarray:
        """
        Returns U of the whole window, one column per unobservable direction, stacked over the nodes.
        """

    def normalized(self) -> WindowProblem:
        """
        Returns the window with its attitudes projected onto SO(3).
        """

    def marginalize_oldest(self) -> WindowProblem:
        """
        Returns the window without its oldest state, the factors that touch it folded into a new arrival.
        """

    def to_arrays(self) -> WindowArrays:
        """
        Returns the window's raw data (problems/arrays.py).
        """
