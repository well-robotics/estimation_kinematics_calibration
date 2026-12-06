r"""
The exact Hessian of Bloesch's window, assembled factor by factor, against CasADi's Hessian of the whole window's cost
written here at once; Newton's method reaches a minimizer Gauss-Newton has come near, where the exact Hessian
is positive definite.
"""

from __future__ import annotations

import casadi as ca
import numpy as np
import pytest

from legged_estimation.inference.diagnostics import newton_polish, newton_step, stack
from legged_estimation.inference.reference_gn import factorize
from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.bloesch import symbolic as bsym
from legged_estimation.simulation.bloesch import make_synthetic
from test_bloesch_window import POLICY, unsolved, window_at


def whole_window_hessian(w) -> np.ndarray:
    """
    Returns the Hessian of 1/2 sum |e|^2 of the whole window from one CasADi expression in all its increments.
    """
    m = w.nodes[0].m
    n = len(w.nodes)
    d = bs.dim(m)
    delta = ca.SX.sym("d", n * d)
    xs = [bsym.boxplus(bsym.unpack(ca.DM(x.pack()), m), delta[j * d : (j + 1) * d]) for j, x in enumerate(w.nodes)]
    anchor = bsym.unpack(ca.DM(w.arrival.anchor.pack()), m)
    xi = ca.vertcat(bsym.invariants(xs[0]) - bsym.invariants(anchor), bsym.orbit_difference(xs[0], anchor))
    e = [ca.mtimes(ca.DM(w.arrival.W0), xi) + ca.DM(w.arrival.c0)]
    for j, t in enumerate(w.trans):
        e.append(ca.mtimes(ca.DM(t.W), bsym.transition_residual(xs[j], xs[j + 1], ca.DM(t.a), ca.DM(t.w), t.dt)))
    for j, f in enumerate(w.kin):
        if f is not None:
            r = bsym.kinematic_residual(xs[j], ca.DM(f.y.ravel()))
            e.append(ca.mtimes(ca.DM(f.W), r[[3 * i + c for i in f.legs for c in range(3)]]))
    cost = 0.5 * ca.sumsqr(ca.vertcat(*e))
    return np.array(ca.Function("H", [delta], [ca.densify(ca.hessian(cost, delta)[0])])(np.zeros(n * d)))


def _indefinite(self) -> np.ndarray:
    d = np.ones(sum(self.tangent_dims))
    d[0] = -1.0
    return np.diag(d)


def test_the_hessian_by_factors_is_the_hessian_of_the_whole_cost():
    w = unsolved(make_synthetic(steps=40, seed=6), 3, 4)
    H = w.exact_hessian()
    H_ad = whole_window_hessian(w)
    assert np.max(np.abs(H - H_ad)) <= 1e-9 * np.max(np.abs(H_ad))
    # not the Gauss-Newton Hessian: the residuals are not zero here
    A, _ = stack(w.linearize(), w.tangent_dims)
    assert np.max(np.abs(H - A.T @ A)) > 1e-6


def test_a_newton_step_is_the_exact_hessians_at_a_window_with_residuals():
    w = unsolved(make_synthetic(steps=40, seed=6), 3, 4)
    A, e = stack(w.linearize(), w.tangent_dims)
    delta = -np.linalg.solve(whole_window_hessian(w), A.T @ e)
    moved, norm = newton_step(w)
    assert norm == pytest.approx(float(np.linalg.norm(A @ delta)), rel=1e-7)
    expected = w.retract(np.split(delta, np.cumsum(w.tangent_dims)[:-1]))
    for a, b in zip(moved.nodes, expected.nodes, strict=True):
        assert np.max(np.abs(bs.boxminus(a, b))) < 1e-7
    gn = w.retract(factorize(w).step())
    assert max(float(np.max(np.abs(bs.boxminus(a, b)))) for a, b in zip(moved.nodes, gn.nodes, strict=True)) > 1e-6


def test_newton_reaches_the_minimizer_from_near_it():
    w = window_at(make_synthetic(steps=60, seed=5), 5, 60)
    g = np.random.default_rng(0)
    near = w.retract([1e-7 * g.normal(size=d) for d in w.tangent_dims])
    polished, steps = newton_polish(near)
    assert steps[-1] < 1e-7 and len(steps) <= 8
    assert factorize(polished).step_norm() < POLICY.floor
    assert np.linalg.eigvalsh(polished.exact_hessian())[0] > 0.0


def test_newton_falls_back_to_gauss_newton_where_the_hessian_is_indefinite(monkeypatch):
    w = window_at(make_synthetic(steps=40, seed=5), 3, 40)
    monkeypatch.setattr(type(w), "exact_hessian", _indefinite)
    moved, norm = newton_step(w)
    assert norm == pytest.approx(factorize(w).step_norm(), rel=1e-9)
    for a, b in zip(moved.nodes, w.retract(factorize(w).step()).nodes, strict=True):
        assert np.max(np.abs(bs.boxminus(a, b))) < 1e-9

