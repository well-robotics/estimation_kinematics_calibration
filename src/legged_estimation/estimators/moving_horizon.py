r"""
The moving-horizon estimator of either family (docs/contact_aided_mhe.md): one window, gaining a state per IMU
interval, sliding by marginalizing its oldest state, solved by a window solver.

    append: the transition, frozen at the solved x_k; the warm start; the kinematics
    slide:  while the window spans more than N intervals, marginalize its oldest state
    solve:  from the warm start
    output: the newest state and its block of \Lambda^{-1}

The family supplies its window's operations (estimators/bloesch_mhe.py, estimators/hartley_inmhe.py); the solver sees
only the window and its options.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from legged_estimation.estimators.protocol import StepReport
from legged_estimation.inference.protocol import WindowSolver
from legged_estimation.inference.reference_gn import newest_covariance
from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.sensors import Interval, Sample, StepInputs
from legged_estimation.problems.protocol import WindowProblem


@dataclass(frozen=True)
class WindowSettings:
    """
    What every window estimator shares.
    """

    horizon: int  # N, the number of intervals the window spans


class Family(Protocol):
    """
    A family's window operations.
    """

    def prior_in_working_frame(self, x0: bs.State | hs.State,
                               P0: np.ndarray) -> tuple[bs.State | hs.State, np.ndarray, np.ndarray]:
        """
        Returns the prior in the working frame, its covariance there and the frame's origin in the world; refuses a
        covariance of the wrong shape.
        """

    def first_window(self, x0: bs.State | hs.State, P0: np.ndarray) -> WindowProblem:
        """
        Returns the window of the first sample before its measurements.
        """

    def first_sample(self, window: WindowProblem, sample: Sample) -> WindowProblem:
        """
        Returns the window with the first sample's measurements.
        """

    def add_interval(self, window: WindowProblem, interval: Interval, sample: Sample) -> WindowProblem:
        """
        Returns the window with a new state at the end of an interval and that sample's measurements.
        """

    def working_frame(self, window: WindowProblem, origin: np.ndarray) -> tuple[WindowProblem, np.ndarray]:
        """
        Returns the window and its origin after any move of the working frame.
        """

    def world(self, x: bs.State | hs.State, P: np.ndarray,
              origin: np.ndarray) -> tuple[bs.State | hs.State, np.ndarray]:
        """
        Returns a state and covariance of the working frame in the world.
        """


class MovingHorizon:
    """
    The estimator: a window, its family, its solver and the solver's options.
    """

    def __init__(self, settings: WindowSettings, family: Family, solver: WindowSolver, options: object) -> None:
        """
        Args:
            - settings: the horizon
            - family: the family's window operations
            - solver: a window solver
            - options: the solver's options, kept apart from the settings
        """
        if settings.horizon < 0:
            raise ValueError(f"the horizon must not be negative, got {settings.horizon}")
        self.settings, self.family, self.solver, self.options = settings, family, solver, options
        self.window = None
        self.origin = np.zeros(3)
        self._taken = False
        self._covariance = None

    def start(self, x0: bs.State | hs.State, P0: np.ndarray) -> None:
        """
        Sets the prior at the first sample.
        Args:
            - x0: the prior mean
            - P0: its covariance in the model's error coordinates
        """
        self.window, self.origin = None, np.zeros(3)  # a prior that was refused leaves no run to step on
        self._taken, self._covariance = False, None
        x0, P0, origin = self.family.prior_in_working_frame(x0, np.asarray(P0, dtype=float))
        self.window, self.origin = self.family.first_window(x0, P0), origin

    def step(self, inputs: StepInputs) -> StepReport:
        """
        Takes one sample: a new state with its factors, the slide, the solve.
        Args:
            - inputs: the interval that ends at the sample (none at the first sample) and its measurements
        Returns:
            - the step's report; a window solver does not form the filter's innovations, so nu and S are None
        """
        t0 = time.perf_counter()
        if self.window is None:
            raise ValueError("no prior: start the estimator first")
        interval = inputs.interval
        if interval is None:
            if self._taken:
                raise ValueError(f"sample {inputs.k}: only the first sample comes with no interval")
            window = self.family.first_sample(self.window, inputs.sample)
        else:
            window = self.family.add_interval(self.window, interval, inputs.sample)
        while len(window.nodes) - 1 > self.settings.horizon:
            window = window.marginalize_oldest()
        window, origin = self.family.working_frame(window, self.origin)
        solution = self.solver.solve(window, self.options)
        # all kept until here: a sample that was refused changes nothing
        self.window, self.origin, self._taken = solution.problem, origin, True
        self._covariance = solution.newest_covariance
        return StepReport(k=inputs.k, nu=None, S=None, status=solution.status, iterations=solution.iterations,
                          solve_seconds=solution.seconds, step_seconds=time.perf_counter() - t0,
                          success=solution.success)

    def working(self) -> tuple[object, np.ndarray, np.ndarray]:
        """
        Returns the newest state, its covariance in the model's error coordinates and the working frame's origin in the
        world.
        """
        if self.window is None:
            raise ValueError("no prior: start the estimator first")
        if self._covariance is None:
            self._covariance = newest_covariance(self.window)
        return self.window.nodes[-1], self._covariance, self.origin

    def newest(self) -> tuple[object, np.ndarray]:
        """
        Returns the newest state and its covariance, world frame.
        """
        return self.family.world(*self.working())
