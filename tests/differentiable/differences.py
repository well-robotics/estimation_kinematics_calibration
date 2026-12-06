r"""
Central differences of the numpy estimators, the check of the differentiable back-end's derivatives: with D(h) the
central difference over the step h,

    D(h) = (f(\theta + h e_i) - f(\theta - h e_i)) / (2h) = f' + h^2 f'''/6 + O(h^4)
    R = (4 D(h/2) - D(h)) / 3 = f' + O(h^4)                    Richardson's extrapolation

The error of R is its truncation, O(h^4), plus the rounding of the runs divided by the step, about
c \epsilon max|f| / h whatever the derivative's size. A derivative is therefore checked against

    |ad - R| <= rtol max|R| + c \epsilon max|f| / h          c = 1e3

which holds a parameter that moves the estimate by 1e-8 of its size to its rounding, where a bound relative to the
derivative alone would ask the differences for more digits than the runs have. In log-variances h = 1e-2 leaves the
truncation near 1e-9 of a derivative. Where one parameter's derivative is far below the others', as a bias's random walk
over a short run, its rounding can exceed that floor (a run of iterative window solves rounds more than one evaluation);
a check over several parameters then takes max|R| as the largest of theirs (scale), a derivative's error being
measured against the derivatives the run has.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

STEP = 1e-2
ROUNDING = 1e3 * np.finfo(float).eps


def derivative(f: Callable[[np.ndarray], np.ndarray], theta: np.ndarray, i: int, h: float = STEP) -> np.ndarray:
    """
    Returns Richardson's extrapolation of central differences of f along theta_i.
    Args:
        - f: a function of the log-variances returning an array
        - theta: the point
        - i: the parameter
        - h: the larger step
    Returns:
        - df/dtheta_i, the shape of f's value
    """

    def central(step: float) -> np.ndarray:
        e = np.zeros_like(theta)
        e[i] = step
        return (np.asarray(f(theta + e)) - np.asarray(f(theta - e))) / (2 * step)

    return (4 * central(h / 2) - central(h)) / 3


def check(ad: np.ndarray, fd: np.ndarray, value: np.ndarray, rtol: float, h: float = STEP,
          scale: float | None = None) -> tuple[float, float]:
    """
    Returns a derivative's error and its bound.
    Args:
        - ad: the derivative to check
        - fd: the extrapolated difference
        - value: f at the point, whose size sets the rounding
        - rtol: the bound relative to the derivative's largest entry
        - h: the step of the difference
        - scale: the derivatives' largest entry over every parameter checked (default: this one's, max |fd|)
    Returns:
        - max |ad - fd|
        - rtol scale + c eps max |f| / h
    """
    err = float(np.max(np.abs(np.asarray(ad) - fd)))
    scale = float(np.max(np.abs(fd))) if scale is None else scale
    return err, rtol * scale + ROUNDING * float(np.max(np.abs(value))) / h
