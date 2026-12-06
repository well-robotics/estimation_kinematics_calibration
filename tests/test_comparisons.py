r"""
The tests' comparisons cannot pass on a NaN or a mismatch of NaN patterns, and they measure what they say.
"""

from __future__ import annotations

import numpy as np
import pytest

from comparisons import (base_distance, covariance_error, covariance_rows_error, larger, max_norm_error, relative_error,
                         state_error)
from legged_estimation.lie import so3
from legged_estimation.models.hartley import state as hs

ALL = (relative_error, state_error, covariance_error, max_norm_error)


def test_a_running_maximum_fails_on_what_is_not_finite():
    assert larger(1.0, 2.0) == 2.0 and larger(2.0, 1.0) == 2.0
    for bad in (float("nan"), float("inf")):
        with pytest.raises(AssertionError):
            larger(1.0, bad)


def test_a_reference_variance_that_is_not_positive_fails():
    good = np.array([[2.0, 0.5], [0.5, 3.0]])
    for bad in (-1.0, 0.0):
        reference = good.copy()
        reference[1, 1] = bad
        with pytest.raises(AssertionError, match="not positive"):
            covariance_error(good, reference)


@pytest.mark.parametrize("compare", ALL)
def test_a_nan_on_one_side_fails(compare):
    good = np.array([[2.0, 0.5], [0.5, 3.0]])
    bad = good.copy()
    bad[0, 1] = np.nan
    with pytest.raises(AssertionError):
        compare(bad, good)
    with pytest.raises(AssertionError):
        compare(good, bad)


@pytest.mark.parametrize("compare", ALL)
def test_an_infinity_fails(compare):
    good = np.array([[2.0, 0.5], [0.5, 3.0]])
    bad = good.copy()
    bad[0, 1] = np.inf
    with pytest.raises(AssertionError):
        compare(bad, good)


@pytest.mark.parametrize("compare", ALL)
def test_equal_nan_patterns_compare_the_finite_entries(compare):
    a = np.array([[2.0, np.nan], [np.nan, np.nan]])
    assert compare(a, a) == 0.0


def test_the_scales():
    assert relative_error([1.01], [1.0]) == pytest.approx(0.01)
    assert state_error([1e-3 + 1e-6], [1e-3]) == pytest.approx(1e-6)
    assert state_error([3.0], [2.0]) == pytest.approx(0.5)
    P = np.diag([1e-8, 1.0])
    Q = P.copy()
    Q[0, 0] += 1e-9
    assert covariance_error(Q, P) == pytest.approx(0.1)
    assert max_norm_error(Q, P) == pytest.approx(1e-9)
    assert covariance_rows_error([Q, P], [P, P]) == pytest.approx(0.1)
    with pytest.raises(AssertionError, match="exact zero"):
        relative_error([1e-300], [0.0])


def _row(x):
    return {"R": x.R_WB[None], "v": x.v[None], "p": x.p[None], "b_w": x.b_w[None], "b_a": x.b_a[None]}


def test_the_base_distance_reads_a_known_increment_in_its_own_covariance():
    r"""
    On a correlated covariance, one marginal standard deviation along each coordinate, with the correlated coordinates
    moved with it (P e_i / sqrt(P_ii)), reads exactly 1: each block is paired with its own variance, in the left
    increment.
    """
    g = np.random.default_rng(0)
    A = g.normal(size=(15, 15))
    P = A @ A.T * 1e-4 + 1e-6 * np.eye(15)
    x = hs.State(R_WB=so3.exp(g.normal(size=3)), v=g.normal(size=3), p=10.0 * g.normal(size=3), feet=np.zeros((0, 3)),
                 legs=(),
                 b_w=1e-2 * g.normal(size=3), b_a=1e-1 * g.normal(size=3))
    stored = _row(x)
    for i in range(15):
        moved = hs.boxplus(x, P[:, i] / np.sqrt(P[i, i]))
        ours = {**_row(moved), "P_base": P[None], "in_state": np.zeros((1, 0), dtype=bool)}
        assert abs(base_distance(ours, stored, 0) - 1.0) < 1e-9, i


def test_the_base_distance_is_in_each_models_coordinates():
    """
    One rotated attitude and one moved velocity, in the covariance's own order: Bloesch's (p, v, theta, b_a, b_w),
    Hartley's (R, v, p, b_w, b_a) in the left increment.
    """
    phi = np.array([0.0, 1e-3, 0.0])
    stored = {"p": np.zeros((1, 3)), "v": np.zeros((1, 3)), "R": np.eye(3)[None], "b_a": np.zeros((1, 3)),
              "b_w": np.zeros((1, 3))}
    ours = {**stored, "R": so3.exp(phi)[None], "v": np.array([[0.0, 2e-3, 0.0]])}
    P_bloesch = np.eye(15)
    P_bloesch[7, 7], P_bloesch[4, 4] = 4.0, 16.0  # theta_y and v_y
    assert base_distance({**ours, "P_base": P_bloesch[None]}, stored, 0) == pytest.approx(1e-6 / 4.0 + 4e-6 / 16.0,
                                                                                          rel=1e-9)
    P_hartley = np.eye(15)
    P_hartley[1, 1], P_hartley[4, 4] = 4.0, 16.0  # phi_y and rho_v y
    hartley = {**ours, "P_base": P_hartley[None], "in_state": np.zeros((1, 2), dtype=bool)}
    assert base_distance(hartley, stored, 0) == pytest.approx(1e-6 / 4.0 + 4e-6 / 16.0, rel=1e-3)
