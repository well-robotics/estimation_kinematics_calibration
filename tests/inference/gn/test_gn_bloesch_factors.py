r"""
The rows of Bloesch's kernel against the window's Python (problems/bloesch/*.py), every block in closed form against the
automatic derivatives, on both sides of the switches, with zero and nonzero residuals; the whiteners' W^T W; the
marginalization against the reference.
"""

from __future__ import annotations

import numpy as np
import pytest

from comparisons import larger
from legged_estimation.inference.gn import bloesch_kernel, kernel_module, policy_fields
from legged_estimation.inference.policies import BloeschGN
from legged_estimation.lie import so3
from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.bloesch.process import Q_body, foot_densities, propagate
from legged_estimation.models.sensors import ImuNoise, SlipNoise
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.bloesch import factors as bf
from legged_estimation.problems.bloesch.window import BloeschWindow
from legged_estimation.problems.elimination import eliminate_first
from legged_estimation.problems.protocol import FactorBlock
from legged_estimation.problems.symbolic import numeric
from legged_estimation.problems.whitening import whitener
from window_logs import SHARE, bloesch_windows, sample
from bounds import assert_cmp

pytestmark = pytest.mark.gn
POLICY = BloeschGN(1e-10, 1e-6, 20, 1e-3, 0.5, 1e-4, 30)
M = 4
D = 15 + 3 * M
ROTATIONS = (0.0, 0.99e-4, 1.01e-4, 0.99e-3, 1.01e-3, 0.0999, 0.1001, 0.5, 2.0)
RATES = (1e-6, 0.0999, 0.1001, 0.5, 2.0)


def _state(rng) -> bs.State:
    return bs.State(p=rng.normal(size=3), v=rng.normal(size=3), R_WB=so3.exp(rng.normal(size=3)),
                    feet=rng.normal(size=(M, 3)), b_a=0.1 * rng.normal(size=3), b_w=0.01 * rng.normal(size=3))


def _moved(x: bs.State, rotation: float, rng) -> bs.State:
    d = np.zeros(D)
    if rotation:
        phi = rng.normal(size=3)
        d = rotation * rng.normal(size=D)
        d[6:9] = rotation * phi / np.linalg.norm(phi)
    return bs.boxplus(x, d)


def _arrival(anchor: bs.State) -> SqrtArrival:
    W0 = np.hstack([np.eye(D), np.zeros((D, 1))])
    return SqrtArrival(anchor, W0, np.arange(D + 1), np.zeros(D))


def _kernel(window):
    return bloesch_kernel(window, POLICY)


def _transition_rows(a, b, acc, w, dt):
    """
    Returns the kernel's unwhitened rows in the Python's order, and the automatic derivatives.
    """
    t = bf.Transition(acc, w, dt, np.eye(D))
    window = BloeschWindow(nodes=(a, b), arrival=_arrival(a), trans=(t,), kin=(None, None))
    M_ = _kernel(window).node_rows(0)[D:]
    ba = 9 + 3 * M
    # the kernel's rows: (p_i, v_i, b_a,i) per axis, th, b_w, the contacts
    index = np.zeros(D, dtype=int)
    for i in range(3):
        index[0 + i] = 3 * i        # p_i
        index[3 + i] = 3 * i + 1    # v_i
        index[ba + i] = 3 * i + 2   # b_a,i
        index[6 + i] = 9 + i        # th
        index[ba + 3 + i] = 12 + i  # b_w
    for r in range(3 * M):
        index[9 + r] = 15 + r
    e, J0, J1 = numeric(bf._functions(M)["transition"], a.pack(), b.pack(), acc, w, dt)
    return M_[index], e, J0, J1


def _relative(A, B) -> float:
    """
    Returns the largest relative difference block by block over (p, v, th, the contacts, b_a, b_w). The blocks of p, v
    and the contacts on th are made of a residual, [u]x: below 1e-2 they count as 1e-2, each side having computed them
    from unit-sized numbers.
    """
    worst = 0.0
    for r in range(D // 3):
        for c in range(D // 3):
            block = B[3 * r : 3 * r + 3, 3 * c : 3 * c + 3]
            error = np.max(np.abs(A[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] - block))
            of_a_residual = c == 2 and r != 2
            scale = max(np.max(np.abs(block)), 1e-2 if of_a_residual else 0.0)
            worst = larger(worst, error / scale if scale > 0.0 else error)
    return worst


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_a_transitions_blocks_are_the_automatic_derivatives(rotation, rng):
    worst, residual = 0.0, 0.0
    for _ in range(20):
        a, dt = _state(rng), rng.uniform(1e-3, 0.02)
        acc, w = 5.0 * rng.normal(size=3), rng.normal(size=3)
        b = _moved(propagate(a, acc, w, dt), rotation, rng)
        M_, e, J0, J1 = _transition_rows(a, b, acc, w, dt)
        worst = larger(worst, _relative(M_[:, :D], J0))
        worst = larger(worst, _relative(M_[:, D : 2 * D], J1))
        residual = larger(residual, np.max(np.abs(M_[:, -1] - e)) / max(np.max(np.abs(e)), 1e-2))
    assert_cmp(f"gn.bloesch.transition.{rotation:g}", worst, 1e-12, note="block by block, relative, below 1e-2 to 1e-2")
    assert_cmp(f"gn.bloesch.transition_residual.{rotation:g}", residual, 1e-12, note="relative, below 1e-2 to 1e-2")


@pytest.mark.parametrize("rate", RATES)
def test_a_transitions_blocks_at_every_rate(rate, rng):
    worst = 0.0
    for _ in range(20):
        a, dt = _state(rng), rng.uniform(1e-3, 0.02)
        direction = rng.normal(size=3)
        w = a.b_w + rate / dt * direction / np.linalg.norm(direction)
        acc = 5.0 * rng.normal(size=3)
        b = _moved(propagate(a, acc, w, dt), 1e-3, rng)
        M_, _, J0, J1 = _transition_rows(a, b, acc, w, dt)
        worst = larger(worst, _relative(M_[:, :D], J0))
        worst = larger(worst, _relative(M_[:, D : 2 * D], J1))
    assert_cmp(f"gn.bloesch.transition_rate.{rate:g}", worst, 1e-12, note="block by block, relative")


def test_the_kinematic_rows_are_the_pythons(rng):
    worst = 0.0
    for _ in range(30):
        x = _state(rng)
        y = rng.normal(size=(M, 3))
        legs = (0, 2, 3)
        W = whitener(np.cov(rng.normal(size=(9, 40))))
        f = bf.Kinematic(y, legs, W)
        window = BloeschWindow(nodes=(x,), arrival=_arrival(x), kin=(f,))
        M_ = _kernel(window).node_rows(0)[D:]
        e, J = bf.kinematic_residual(f, x)
        worst = larger(worst, np.max(np.abs(M_[:, :-1] - J)) / np.max(np.abs(J)))
        worst = larger(worst, np.max(np.abs(M_[:, -1] - e)) / np.max(np.abs(e)))
    assert_cmp("gn.bloesch.kinematic", worst, 1e-12, note="whitened by a dense triangular W")


@pytest.mark.parametrize("distance", [0.0, 1e-5, 0.01, 0.3])
def test_the_invariant_arrival_is_the_automatic_derivatives(distance, rng):
    worst, worst_e = 0.0, 0.0
    for _ in range(30):
        anchor = _state(rng)
        x = _moved(anchor, distance, rng)
        xi, J_xi = numeric(bf._functions(M)["arrival"], x.pack(), anchor.pack())
        for drop in (0, D):  # W_0 reads every row of xi but one: the first's, then the last's, the heading
            W0 = np.delete(np.eye(D + 1), drop, axis=0)
            c0 = rng.normal(size=D)
            a = SqrtArrival(anchor, W0, np.arange(D + 1), c0)
            window = BloeschWindow(nodes=(x,), arrival=a, kin=(None,))
            M_ = _kernel(window).node_rows(0)
            worst = larger(worst, np.max(np.abs(M_[:, :-1] - W0 @ J_xi)) / np.max(np.abs(J_xi)))
            worst_e = larger(worst_e, np.max(np.abs(M_[:, -1] - W0 @ xi - c0)) / max(np.max(np.abs(xi)), 1.0))
    assert_cmp(f"gn.bloesch.arrival.{distance:g}", worst, 1e-12, note="W_0 Xi, relative")
    assert_cmp(f"gn.bloesch.arrival_residual.{distance:g}", worst_e, 1e-12, note="W_0 xi + c_0")


def test_the_cost_is_half_the_rows_squared(rng):
    windows = bloesch_windows()[0]
    window = windows[60]
    kernel = _kernel(window)
    total = 0.0
    for j in range(len(window.nodes)):
        total += 0.5 * float(kernel.node_rows(j)[:, -1] @ kernel.node_rows(j)[:, -1])
    assert kernel.cost() == pytest.approx(total, rel=1e-12)
    assert kernel.cost() == pytest.approx(window.cost(), rel=1e-9)


@pytest.mark.parametrize("stance", [0b1111, 0b0101, 0b0000])
def test_a_kernels_whitener_is_the_pythons(stance, rng):
    imu = ImuNoise(np.array([1.1e-3, 2.0e-3, 1.5e-3]), 3.0e-5, 1.0e-4, 2.0e-6)
    slip = SlipNoise(np.array([4e-4, 5e-4, 6e-4]), np.array([1.0, 2.0, 3.0]))
    one = (1.0, 1.0, 1.0)
    kernel = kernel_module().BloeschKernel(horizon=2, contacts=M, sigma2_a=one, sigma2_w=1.0,
                                           sigma2_ba=1.0, sigma2_bw=1.0, stance=one, swing=one,
                                           policy=policy_fields(POLICY))
    worst = 0.0
    for _ in range(30):
        x = _state(rng)
        kernel.set_window(2)
        kernel.set_node(0, x.pack())
        acc, w, dt = rng.normal(size=3), rng.normal(size=3), rng.uniform(1e-3, 0.02)
        kernel.make_transition(0, acc, w, dt, stance, imu.sigma2_a, imu.sigma2_w, imu.sigma2_ba, imu.sigma2_bw,
                               slip.stance, slip.swing)
        flags = np.array([bool(stance >> i & 1) for i in range(M)])
        W = whitener(Q_body(x, w, dt, imu, foot_densities(flags, slip)))
        reference = W.T @ W
        s = np.sqrt(np.diag(reference))
        worst = larger(worst, np.max(np.abs(kernel.transition_information(0) - reference) / np.outer(s, s)))
    assert_cmp(f"gn.bloesch.whitener.{stance}", worst, 5e-14, note="W^T W at the correlation scale")


@pytest.mark.parametrize("layout,share", [("quadruped", None), ("biped", None), ("biped", SHARE)],
                         ids=["quadruped", "biped", "correlated_biped"])
def test_the_marginalization_is_the_references(layout, share):
    worst_info, scaled, worst_offset, floor = 0.0, 0.0, 0.0, 0.0
    for window in sample(bloesch_windows(layout, 5, share)[0], 60):
        if len(window.nodes) < 2:
            continue
        kernel = _kernel(window)
        assert kernel.marginalize()
        theirs = window.marginalize_oldest().arrival
        anchor, W0, c0 = kernel.arrival()
        assert np.array_equal(anchor, theirs.anchor.pack())
        info, info_ref = W0.T @ W0, theirs.W0.T @ theirs.W0
        worst_info = larger(worst_info, np.max(np.abs(info - info_ref)) / np.max(np.abs(info_ref)))
        s = np.sqrt(np.maximum(np.diag(info_ref), 1e-300))
        scaled = larger(scaled, np.max(np.abs(info - info_ref) / np.outer(s, s)))
        # on the increment of the anchor, where the square root is square: W_0 Xi
        Xi = bf.invariant_jacobian(theirs.anchor)
        T, T_ref = W0 @ Xi, theirs.W0 @ Xi
        difference = np.linalg.solve(T, c0) - np.linalg.solve(T_ref, theirs.c0)
        worst_offset = larger(worst_offset, np.max(np.abs(T_ref @ difference)))
        floor = larger(floor, _pythons_own_floor(window, T_ref, theirs.c0))
    tag = f"{layout}.{share}"
    assert_cmp(f"gn.bloesch.marginal.information.{tag}", worst_info, 1e-9, note="W_0^T W_0, relative")
    assert_cmp(f"gn.bloesch.marginal.information_correlation.{tag}", scaled, 1e-9, note="at the correlation scale")
    assert_cmp(f"gn.bloesch.marginal.offset.{tag}", worst_offset, 1e-11,
               note="the minimizer's difference in the reference's metric, sigma; the plan's 1e-12 lies at the "
                    "Python's own floor beside it")


def _pythons_own_floor(window, T_ref: np.ndarray, c_ref: np.ndarray) -> float:
    x0, x1, t = window.nodes[0], window.nodes[1], window.trans[0]
    e, J = bf.arrival_residual(window.arrival, x0)
    blocks = [FactorBlock("arrival", (0,), e, (J,))]
    e, A0, A1 = bf.transition_residual(t, x0, x1)
    blocks.append(FactorBlock("transition", (0, 1), e, (A0, A1)))
    if window.kin[0] is not None:
        e, J = bf.kinematic_residual(window.kin[0], x0)
        blocks.append(FactorBlock("kinematic", (0,), e, (J,)))
    T, c = eliminate_first(blocks[::-1], bs.dim(x0.m), list(range(bs.dim(x1.m))))
    return float(np.max(np.abs(T_ref @ (np.linalg.solve(T, c) - np.linalg.solve(T_ref, c_ref)))))
