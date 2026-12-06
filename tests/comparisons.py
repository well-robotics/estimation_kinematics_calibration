r"""
The tests' comparisons, in one place. Each asserts first that both sides are NaN at the same entries, compares the
finite entries, and returns a finite number or fails: Python's max and a test "e > worst" both skip a NaN, and a check
built on them passes a number that became NaN.

    relative_error      max |a - b| / |b|                                 an exact zero in b must match exactly
    state_error         max |a - b| / max(1, |b|)                         entries of unit scale: positions, rotations
    covariance_error    max |P_ij - P_ref,ij| / sqrt(P_ref,ii P_ref,jj)   the correlation scale
    max_norm_error      max |P - P_ref| / max |P_ref|                     CAEKF's own (tests/test_paper_equivalence.py)
    larger              a running maximum of any of these
    base_distance       d^T P^{-1} d of two runs' rows, d in the coordinates of Hartley's native base covariance
"""

from __future__ import annotations

import math

import numpy as np


def _pair(a, b) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, (a.shape, b.shape)
    assert np.array_equal(np.isnan(a), np.isnan(b)), "the two sides are NaN at different entries"
    return a, b


def _finite(error: float) -> float:
    assert math.isfinite(error), f"the comparison gave {error}"
    return error


def larger(worst: float, value: float) -> float:
    """
    Returns the larger of a running maximum and a new value, failing on a value that is not finite: Python's max skips a
    NaN.
    """
    return max(worst, _finite(float(value)))


def relative_error(a, b) -> float:
    """
    Returns max |a - b| / |b| over the finite entries; an exact zero in b must be matched exactly.
    """
    a, b = _pair(a, b)
    ok = ~np.isnan(b)
    if not ok.any():
        return 0.0
    zero = b[ok] == 0.0
    assert np.all(a[ok][zero] == 0.0), "an exact zero of the reference is not matched"
    if zero.all():
        return 0.0
    return _finite(float(np.max(np.abs(a[ok][~zero] - b[ok][~zero]) / np.abs(b[ok][~zero]))))


def state_error(a, b) -> float:
    """
    Returns max |a - b| / max(1, |b|) over the finite entries.
    """
    a, b = _pair(a, b)
    ok = ~np.isnan(b)
    if not ok.any():
        return 0.0
    return _finite(float(np.max(np.abs(a[ok] - b[ok]) / np.maximum(1.0, np.abs(b[ok])))))


def covariance_error(P, P_ref) -> float:
    """
    Returns max |P_ij - P_ref,ij| / sqrt(P_ref,ii P_ref,jj) over the finite entries.
    """
    P, P_ref = _pair(P, P_ref)
    variances = np.diag(P_ref)
    assert np.all(variances[~np.isnan(variances)] > 0.0), "a reference variance is not positive"
    d = np.sqrt(variances)
    scale = np.outer(d, d)
    ok = ~np.isnan(P_ref) & ~np.isnan(scale)
    if not ok.any():
        return 0.0
    return _finite(float(np.max(np.abs(P[ok] - P_ref[ok]) / scale[ok])))


def covariance_rows_error(P, P_ref) -> float:
    """
    Returns the worst covariance_error over rows of covariances, shape (n, d, d).
    """
    return max((covariance_error(a, b) for a, b in zip(P, P_ref, strict=True)), default=0.0)


def max_norm_error(P, P_ref) -> float:
    """
    Returns max |P - P_ref| / max |P_ref| over the finite entries.
    """
    P, P_ref = _pair(P, P_ref)
    ok = ~np.isnan(P_ref)
    if not ok.any():
        return 0.0
    return _finite(float(np.max(np.abs(P[ok] - P_ref[ok])) / np.max(np.abs(P_ref[ok]))))


def base_distance(ours, stored, j: int) -> float:
    r"""
    Returns d^\top P^{-1} d at one row of two runs of one model: d = x_ours \boxminus x_stored on the contact-free
    states, which has the coordinates and the order of P_base, in Hartley's model (R, v, p, b_w, b_a) in the left
    increment (CAEKF tests/test_inmhe_fatrop.py), in Bloesch's (p, v, theta, b_a, b_w).
    Args:
        - ours, stored: the runs' fields p, v, R, b_a, b_w; ours also P_base, and in_state if it is Hartley's
        - j: the row
    Returns:
        - the squared distance, in ours' covariance
    """
    from legged_estimation.models.bloesch import state as bs
    from legged_estimation.models.hartley import state as hs

    def base(run):
        if "in_state" in ours:
            return hs.State(R_WB=run["R"][j], v=run["v"][j], p=run["p"][j], feet=np.zeros((0, 3)), legs=(),
                            b_w=run["b_w"][j], b_a=run["b_a"][j])
        return bs.State(p=run["p"][j], v=run["v"][j], R_WB=run["R"][j], feet=np.zeros((0, 3)), b_a=run["b_a"][j],
                        b_w=run["b_w"][j])

    d = (hs.boxminus if "in_state" in ours else bs.boxminus)(base(ours), base(stored))
    return float(d @ np.linalg.solve(ours["P_base"][j], d))
