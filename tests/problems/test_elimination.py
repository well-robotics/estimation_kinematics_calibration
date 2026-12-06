r"""
The one QR primitive of the window problems, against dense linear algebra: the sweep against least squares and the block
of the dense inverse, the elimination of the first node against the Schur complement on the kept columns, each refusing
what it cannot solve (CAEKF tests/test_inmhe.py, its sweep tests). A whitener whitens, and is lower triangular.
"""

from __future__ import annotations

import numpy as np
import pytest

from legged_estimation.inference.diagnostics import scaled_gradient, stack
from legged_estimation.problems.elimination import UndeterminedNode, chain_qr, eliminate_first
from legged_estimation.problems.protocol import FactorBlock
from legged_estimation.problems.whitening import whitener


def _block(e, **J) -> FactorBlock:
    nodes = tuple(sorted(int(k[1:]) for k in J))
    return FactorBlock("kinematic", nodes, e, tuple(J[f"n{j}"] for j in nodes))


def random_chain(dims, rng) -> list[FactorBlock]:
    """
    A chain of random factors over nodes of different sizes: a square prior on the first node, a factor between each
    pair, and rows on some single nodes, so that a node is touched by several factors.
    """
    blocks = [_block(rng.normal(size=dims[0]), n0=rng.normal(size=(dims[0], dims[0])) + 4 * np.eye(dims[0]))]
    for j in range(len(dims) - 1):
        r = dims[j + 1] + 1
        blocks.append(FactorBlock("transition", (j, j + 1), rng.normal(size=r),
                                  (rng.normal(size=(r, dims[j])), rng.normal(size=(r, dims[j + 1])))))
        if j % 2 == 0:
            blocks.append(FactorBlock("kinematic", (j + 1,), rng.normal(size=3), (rng.normal(size=(3, dims[j + 1])),)))
    return blocks


@pytest.mark.parametrize("dims", [[6], [15, 21, 18, 27, 15], [27, 15], [18, 18, 18]])
def test_sweep_is_the_least_squares_solution(dims, rng):
    blocks = random_chain(dims, rng)
    A, e = stack(blocks, dims)
    factors = chain_qr(blocks, dims)
    delta = np.linalg.lstsq(A, -e, rcond=None)[0]
    assert np.max(np.abs(np.concatenate(factors.step()) - delta)) <= 1e-10 * np.max(np.abs(delta))
    assert abs(factors.step_norm() - np.linalg.norm(A @ delta)) <= 1e-10 * np.linalg.norm(A @ delta)
    covariance = np.linalg.inv(A.T @ A)[-dims[-1] :, -dims[-1] :]
    assert np.max(np.abs(factors.newest_covariance() - covariance)) <= 1e-9 * np.max(np.abs(covariance))


@pytest.mark.parametrize("dims", [[6], [15, 21, 18, 27, 15], [18, 18, 18]])
def test_the_metric_is_the_stacked_jacobian_on_any_increment(dims, rng):
    blocks = random_chain(dims, rng)
    A, _ = stack(blocks, dims)
    d = [rng.normal(size=n) for n in dims]
    expected = np.linalg.norm(A @ np.concatenate(d))
    assert abs(chain_qr(blocks, dims).metric(d) - expected) <= 1e-11 * expected


def test_the_factors_may_come_in_any_order(rng):
    dims = [15, 21, 18]
    blocks = random_chain(dims, rng)
    a, b = chain_qr(blocks, dims), chain_qr(blocks[::-1], dims)
    for x, y in zip(a.step(), b.step(), strict=True):
        assert np.max(np.abs(x - y)) <= 1e-10 * np.max(np.abs(x))


def test_eliminate_first_is_the_schur_complement_on_the_kept_columns(rng):
    d0, d1 = 9, 12
    keep = [5, 1, 7, 0, 3, 11]
    J0 = [rng.normal(size=(d0, d0)) + 4 * np.eye(d0), rng.normal(size=(8, d0))]
    J1 = np.zeros((8, d1))
    J1[:, keep] = rng.normal(size=(8, len(keep)))
    blocks = [_block(rng.normal(size=d0), n0=J0[0]), FactorBlock("transition", (0, 1), rng.normal(size=8), (J0[1], J1))]
    W0, c0 = eliminate_first(blocks, d0, keep)
    A = np.vstack([np.hstack([J0[0], np.zeros((d0, d1))]), np.hstack([J0[1], J1])])
    e = np.concatenate([b.e for b in blocks])
    L, g = A.T @ A, A.T @ e
    S = L[d0:, d0:] - L[d0:, :d0] @ np.linalg.solve(L[:d0, :d0], L[:d0, d0:])
    s = g[d0:] - L[d0:, :d0] @ np.linalg.solve(L[:d0, :d0], g[:d0])
    assert np.max(np.abs(W0.T @ W0 - S[np.ix_(keep, keep)])) <= 1e-11 * np.max(np.abs(S))
    assert np.max(np.abs(W0.T @ c0 - s[keep])) <= 1e-11 * np.max(np.abs(s))
    assert not np.any(np.delete(np.delete(S, keep, axis=0), keep, axis=1))


def test_eliminate_first_gives_as_many_rows_as_columns_when_short_of_rows(rng):
    """
    Fewer rows than columns: the block is padded with zero rows, an information of lower rank on the kept columns.
    """
    d0, q = 3, 6
    J0, J1 = np.eye(d0), np.zeros((d0, q))
    J1[:, :2] = rng.normal(size=(d0, 2))
    blocks = [_block(np.zeros(3), n0=np.eye(d0)), FactorBlock("transition", (0, 1), rng.normal(size=d0), (J0, J1))]
    W0, c0 = eliminate_first(blocks, d0, list(range(q)))
    assert W0.shape == (q, q) and c0.shape == (q,) and np.linalg.matrix_rank(W0) == 2


def test_the_sweep_refuses_what_it_cannot_solve():
    """
    An undetermined node that is not the last, a pivot that is zero only to rounding, an undetermined oldest node in the
    elimination, a factor that skips a node, a node without any factor.
    """
    J = np.zeros((3, 3))
    J[0, 0], J[1, 1] = 1.0, 1.0
    full = np.eye(3)
    with pytest.raises(UndeterminedNode, match="Node 0"):
        chain_qr([_block(np.zeros(3), n0=J), _block(np.zeros(3), n1=full)], [3, 3])
    with pytest.raises(UndeterminedNode):
        chain_qr([_block(np.zeros(3), n0=np.diag([1.0, 1.0, 1e-13]))], [3])
    chain_qr([_block(np.zeros(3), n0=np.diag([1.0, 1.0, 1e-9]))], [3])
    with pytest.raises(UndeterminedNode):
        eliminate_first([_block(np.zeros(3), n0=J),
                         FactorBlock("transition", (0, 1), np.zeros(3), (np.zeros((3, 3)), full))], 3,
                        [0, 1, 2])
    with pytest.raises(ValueError, match="not a chain"):
        chain_qr([_block(np.zeros(3), n0=full), _block(np.zeros(3), n1=full), _block(np.zeros(3), n2=full),
                  FactorBlock("transition", (0, 2), np.zeros(3), (full, full))], [3, 3, 3])
    with pytest.raises(UndeterminedNode, match="Node 1"):
        chain_qr([_block(np.zeros(3), n0=full)], [3, 3])


def test_the_pivot_test_is_relative_to_the_node():
    """
    Whitened nodes reach 1e5 and above, and a node of small numbers is not undetermined: the test reads the ratio, in
    the sweep and the marginalization alike.
    """
    full = np.eye(3)
    large, small = np.diag([1e5, 1e5, 1e-9]), 1e-12 * np.diag([1.0, 1.0, 1e-9])
    with pytest.raises(UndeterminedNode):
        chain_qr([_block(np.zeros(3), n0=large)], [3])
    chain_qr([_block(np.zeros(3), n0=small)], [3])
    with pytest.raises(UndeterminedNode):
        eliminate_first([_block(np.zeros(3), n0=large),
                         FactorBlock("transition", (0, 1), np.zeros(3), (np.zeros((3, 3)), full))], 3, [0, 1, 2])
    eliminate_first([_block(np.zeros(3), n0=small),
                     FactorBlock("transition", (0, 1), np.zeros(3), (np.zeros((3, 3)), full))], 3, [0, 1, 2])


def test_the_scaled_gradient_does_not_skip_a_nan():
    """
    On any node: Python's max keeps a number it met first.
    """
    full = np.eye(3)
    good = [_block(np.ones(3), n0=full), _block(np.ones(3), n1=full),
            FactorBlock("transition", (0, 1), np.zeros(3), (full, full))]
    assert np.isfinite(scaled_gradient(good, [3, 3]))
    for node in ("n0", "n1"):
        bad = [*good, _block(np.array([np.nan, 0.0, 0.0]), **{node: full})]
        assert np.isnan(scaled_gradient(bad, [3, 3])), node


def test_whitener_whitens_and_is_lower_triangular(rng):
    A = rng.normal(size=(6, 6))
    Sigma = A @ A.T + np.eye(6)
    W = whitener(Sigma)
    assert np.max(np.abs(W @ Sigma @ W.T - np.eye(6))) < 1e-12
    assert not np.any(np.triu(W, 1))
    with pytest.raises(np.linalg.LinAlgError):
        whitener(-np.eye(3))


def test_the_scaled_gradient_is_the_jacobi_scaled_gradient_of_the_stack(rng):
    dims = [9, 12, 6]
    blocks = random_chain(dims, rng)
    A, e = stack(blocks, dims)
    g, dg = A.T @ e, np.sum(A**2, axis=0)
    offsets = np.concatenate([[0], np.cumsum(dims)])
    expected = max(float(np.max(np.abs(g[a:b]) / np.sqrt(np.maximum(dg[a:b], 1e-8 * dg[a:b].max()))))
                   for a, b in zip(offsets[:-1], offsets[1:]))
    assert abs(scaled_gradient(blocks, dims) - expected) <= 1e-12 * expected


def test_a_coordinate_with_almost_no_curvature_is_floored_in_the_scaled_gradient():
    """
    A coordinate 1e-10 weaker than the node's strongest, with a residual that reaches it: unfloored its ratio would be
    the residual.
    """
    J = np.diag([1.0, 1e-10])
    e = np.array([0.0, 1.0])
    assert scaled_gradient([_block(e, n0=J)], [2]) == pytest.approx(1e-10 / 1e-4, rel=1e-12)
