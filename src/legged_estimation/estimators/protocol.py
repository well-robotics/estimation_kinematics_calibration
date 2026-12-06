r"""
The protocol every estimator follows: started once from a prior, then stepped sample by sample with the inputs of
models/sensors.py (the interval that ends at the sample, then the sample's measurements), and asked for its newest
estimate in its own model's error coordinates, world frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.sensors import StepInputs


@dataclass(frozen=True)
class StepReport:
    """
    What one step saw: the kinematic innovations in B and their covariance blocks, and how the inference went.
    """

    k: int  # the sample index
    # innovations y_i - h_i(x^-), B, m, shape (m, 3); NaN for contacts not corrected; None for a window
    nu: np.ndarray | None
    # their covariance blocks, B, m^2, shape (m, 3, 3); NaN for contacts not corrected; None for a window
    S: np.ndarray | None
    status: str  # "ok" for a filter step; a window solver's status
    iterations: int  # solver iterations (0 for a filter)
    solve_seconds: float  # time in the solver (0 for a filter), s
    step_seconds: float  # time of the whole step, s
    success: bool = True  # whether the inference stopped by its rule


class Estimator(Protocol):
    """
    An estimator of one model.
    """

    def start(self, x0: bs.State | hs.State, P0: np.ndarray) -> None:
        """
        Sets the prior at the first sample, before that sample's measurements.
        """

    def step(self, inputs: StepInputs) -> StepReport:
        """
        Takes one sample: the interval that ends there (none at the first sample), then its measurements.
        """

    def newest(self) -> tuple[object, np.ndarray]:
        """
        Returns the newest state and its covariance in the model's error coordinates, world frame.
        """

    def working(self) -> tuple[object, np.ndarray, np.ndarray]:
        """
        Returns the newest state and its covariance in the estimator's working frame, and that frame's origin in the
        world, m, shape (3,): a run maps them to the common coordinates before any lever arm enters.
        """
