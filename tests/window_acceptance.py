r"""
The acceptance of a window back-end on recorded logs: an estimator runs the reference Gauss-Newton over a stretch of a
log, every k-th window is kept at its warm start beside the reference's solution, and the back-end solves each kept
start again; every solution must lie within 1e-3 posterior standard deviations of the reference's, with no failure.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from legged_estimation.inference.window_metric import distance, reference_metric
from legged_estimation.pipeline import RunConfig, build_estimator, make_run, run_config, run_values

BOUND_SIGMA = 1e-3  # every window within this many posterior standard deviations of the reference


@dataclass(frozen=True)
class Kept:
    """
    One window at its warm start and the reference's solution of it.
    """

    start: object
    reference: object


class Capture:
    """
    Stands in for an estimator's solver: lets it solve each window, and keeps every k-th window with its solution.
    """

    def __init__(self, solver, every: int) -> None:
        self.solver, self.every = solver, every
        self.calls = 0
        self.kept: list[Kept] = []

    def solve(self, problem, options):
        out = self.solver.solve(problem, options)
        if self.calls % self.every == 0 and out.success:
            self.kept.append(Kept(problem, out.problem))
        self.calls += 1
        return out


def config_for(dataset: str, estimator: str, solver: str, frame: str, robot_settings: tuple = (),
               **settings) -> RunConfig:
    """
    Returns a run of an estimator file with its settings changed, and some of the robot's, not one of the matrix's.
    """
    return make_run(f"window acceptance of {estimator} on {dataset}", f"{dataset}_{estimator}_{solver}", dataset,
                    estimator, solver, frame, settings, robot_settings=dict(robot_settings))


@lru_cache(maxsize=None)
def captured(dataset: str, estimator: str, frame: str, k1: int, every: int, settings: tuple = (),
             robot_settings: tuple = ()) -> tuple:
    """
    Returns the kept windows of the reference Gauss-Newton's run over a log's first samples, and the run configuration.
    Args:
        - dataset: the log
        - estimator: the estimator file (a window estimator)
        - frame: the run's initial frame (truth_at_start needs a truth)
        - k1: the last sample, inclusive
        - every: keep every k-th window
        - settings: (key, value) pairs that change the estimator file's settings
        - robot_settings: (key, value) pairs that change the robot's (data/dataset.py apply_overrides)
    """
    config = config_for(dataset, estimator, "reference_gn", frame, robot_settings, **dict(settings))
    holder = []

    def wrap(solver):
        holder.append(Capture(solver, every))
        return holder[-1]

    run_config(config, k1=k1, wrap_solver=wrap)
    return tuple(holder[0].kept), config


def scores(kept, config: RunConfig, solver: str) -> tuple[np.ndarray, int]:
    """
    Solves each kept window with a back-end, from its stored start.
    Args:
        - kept: the kept windows
        - config: the reference's run configuration
        - solver: the back-end's name (fatrop, acados)
    Returns:
        - each window's distance from the reference, in posterior standard deviations
        - how many solves failed
    """
    estimator = build_estimator(replace(config, solver=solver), run_values(config))
    out = np.empty(len(kept))
    failures = 0
    for j, k in enumerate(kept):
        solution = estimator.solver.solve(k.start, estimator.options)
        failures += not solution.success
        out[j] = distance(solution.problem, k.reference, reference_metric(k.reference.normalized()))
    return out, failures
