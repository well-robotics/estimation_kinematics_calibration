r"""
The rows of Hartley's kernel against the window's Python (problems/hartley/*.py): block by block against the automatic
derivatives with p translated to 0, on both sides of the switches, with zero and nonzero residuals; far from the origin
the whitened rows themselves, which hold no lever arm, and the residuals apart, which hold a position's rounding (the
plan's correction 12); the marginalization against the reference, contact changes included.
"""

from __future__ import annotations

import numpy as np
import pytest

from comparisons import larger
from legged_estimation.inference.gn import hartley_kernel, kernel_module, policy_fields
from legged_estimation.inference.policies import Converged
from legged_estimation.lie import sek3, so3
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.hartley.process import propagate
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.elimination import eliminate_first
from legged_estimation.problems.hartley import factors as hf
from legged_estimation.problems.hartley.window import HartleyWindow
from legged_estimation.problems.protocol import FactorBlock
from legged_estimation.problems.symbolic import numeric
from window_logs import SHARE, hartley_windows, sample
from bounds import assert_cmp

pytestmark = pytest.mark.gn
POLICY = Converged(1e-10, 1e-6, 20, True, 1e-3)
# the residual's rotation: both sides of so3's 1e-4, of 1e-3, of th^2 = 1e-2 and of C's 2 rad, and zero
ROTATIONS = (0.0, 0.99e-4, 1.01e-4, 0.99e-3, 1.01e-3, 0.0999, 0.1001, 0.5, 1.999, 2.001)
# |w_hat| dt: both sides of Gamma's 0.1 and of B's cuts
RATES = (1e-6, 0.0049, 0.0051, 0.0199, 0.0201, 0.0499, 0.0501, 0.0999, 0.1001, 0.5, 0.999, 1.001)


def _ad(x: hs.State) -> np.ndarray:
    """
    Returns blockdiag(Ad_X, I_6).
    """
    T = np.eye(hs.dim(x.m))
    n = hs.BASE + 3 * x.m
    T[:n, :n] = sek3.adjoint(x.R_WB, x.T)
    return T


def _state(rng, m: int = 3, at_origin: bool = True, legs=None) -> hs.State:
    feet = rng.normal(size=(m, 3))
    return hs.State(R_WB=so3.exp(rng.normal(size=3)), v=rng.normal(size=3),
                    p=np.zeros(3) if at_origin else 15.0 * rng.normal(size=3),
                    feet=feet + (0.0 if at_origin else 15.0 * rng.normal(size=3)),
                    legs=tuple(legs if legs is not None else range(m)), b_w=0.01 * rng.normal(size=3),
                    b_a=0.1 * rng.normal(size=3))


def _moved(x: hs.State, rotation: float, rng) -> hs.State:
    """
    Returns a state whose residual from x has this rotation, and translations of the same size if it is not zero.
    """
    d = np.zeros(hs.dim(x.m))
    if rotation:
        phi = rng.normal(size=3)
        d[:3] = rotation * phi / np.linalg.norm(phi)
        d[3:hs.BASE + 3 * x.m] = rotation * rng.normal(size=hs.BASE + 3 * x.m - 3)
        d[hs.BASE + 3 * x.m :] = 0.01 * rotation * rng.normal(size=6)
    return hs.boxplus(x, d)


def _window_of_two(a: hs.State, b: hs.State, acc, w, dt) -> HartleyWindow:
    t = hf.Transition(acc, w, dt, a.legs, np.eye(hs.dim(a.m)))
    arrival = SqrtArrival(a, np.eye(15 + 3 * a.m), np.arange(15 + 3 * a.m), np.zeros(15 + 3 * a.m))
    return HartleyWindow(nodes=(a, b), arrival=arrival, trans=(t,), kin=(None, None))


def test_a_window_with_no_readings_is_sized_by_the_contacts_it_names(rng):
    """
    By their names, not their count, the arrival's among them; a robot names at least one.
    """
    acc, w = np.array([0.0, 0.0, 9.81]), np.zeros(3)
    a, b = _state(rng, 1, legs=(3,)), _state(rng, 1, legs=(3,))
    assert hartley_kernel(_window_of_two(a, b, acc, w, 1e-3), POLICY).node(0)[1] == [3]
    a, b = _state(rng, 0), _state(rng, 0)
    alone = HartleyWindow(nodes=(a, b), arrival=SqrtArrival(_state(rng, 1, legs=(2,)), np.eye(18), np.arange(18),
                                                            np.zeros(18)),
                          trans=(hf.Transition(acc, w, 1e-3, (), np.eye(15)),), kin=(None, None))
    assert hartley_kernel(alone, POLICY).arrival()[1] == [2]
    assert hartley_kernel(_window_of_two(a, b, acc, w, 1e-3), POLICY).node(0)[1] == []


def _blocks(A: np.ndarray, B: np.ndarray, m: int) -> float:
    """
    Returns the largest relative difference of a transition's Jacobian on one state, block by block over (R, v, p, the
    contacts, b_w, b_a). The blocks K makes, of v, p and the contacts on R and b_w, are made of a residual, which each
    side computes from unit-sized numbers, to the rounding of those: below 1e-2 they count as 1e-2.
    """
    worst = 0.0
    blocks = 5 + m
    b_w = 3 + m
    for r in range(blocks):
        for c in range(blocks):
            block = B[3 * r : 3 * r + 3, 3 * c : 3 * c + 3]
            error = np.max(np.abs(A[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] - block))
            of_a_residual = 1 <= r < b_w and c in (0, b_w)
            scale = max(np.max(np.abs(block)), 1e-2 if of_a_residual else 0.0)
            worst = larger(worst, error / scale if scale > 0.0 else error)
    return worst


def _transition_rows(window: HartleyWindow):
    """
    Returns the kernel's transition rows of the first node in the Python's order.
    """
    kernel = hartley_kernel(window, POLICY)
    M = kernel.node_rows(0)
    a, b = window.nodes
    q = len(window.arrival.c0)
    m = a.m
    rows = M[q:]
    order = [*range(9), *range(15, 15 + 3 * m), *range(9, 15)]
    return rows[order]


def _ad_rows(window: HartleyWindow):
    a, b = window.nodes
    t = window.trans[0]
    e, J0, J1 = numeric(hf._transition_function(a.m), a.pack(), b.pack(), t.a, t.w, t.dt)
    return e, J0 @ _ad(a), J1 @ _ad(b)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_a_transitions_blocks_are_the_automatic_derivatives(rotation, rng):
    worst, residual = 0.0, 0.0
    for _ in range(20):
        a, dt = _state(rng), rng.uniform(1e-3, 0.02)
        acc, w = rng.normal(size=3) * 5.0, rng.normal(size=3)
        b = _moved(propagate(a, acc, w, dt), rotation, rng)
        window = _window_of_two(a, b, acc, w, dt)
        M = _transition_rows(window)
        e, J0, J1 = _ad_rows(window)
        d = hs.dim(a.m)
        worst = larger(worst, _blocks(M[:, :d], J0, a.m))
        worst = larger(worst, _blocks(M[:, d : 2 * d], J1, a.m))
        residual = larger(residual, np.max(np.abs(M[:, -1] - e)) / max(np.max(np.abs(e)), 1e-2))
    assert_cmp(f"gn.hartley.transition.{rotation:g}", worst, 1e-12, note="block by block, relative, p at 0")
    assert_cmp(f"gn.hartley.transition_residual.{rotation:g}", residual, 1e-12, note="relative, below 1e-2 to 1e-2")


@pytest.mark.parametrize("rate", RATES)
def test_a_transitions_blocks_at_every_rate_of_the_series(rate, rng):
    worst = 0.0
    for _ in range(20):
        a, dt = _state(rng), rng.uniform(1e-3, 0.02)
        direction = rng.normal(size=3)
        w = a.b_w + rate / dt * direction / np.linalg.norm(direction)
        acc = rng.normal(size=3) * 5.0
        b = _moved(propagate(a, acc, w, dt), 1e-3, rng)
        window = _window_of_two(a, b, acc, w, dt)
        M = _transition_rows(window)
        _, J0, J1 = _ad_rows(window)
        d = hs.dim(a.m)
        worst = larger(worst, _blocks(M[:, :d], J0, a.m))
        worst = larger(worst, _blocks(M[:, d : 2 * d], J1, a.m))
    assert_cmp(f"gn.hartley.transition_rate.{rate:g}", worst, 1e-12, note="block by block, relative, p at 0")


def test_a_transition_drops_a_contact_and_the_next_state_adds_one(rng):
    # the columns of the first state the transition holds are not its first ones, and the next state holds one more
    a = _state(rng, m=3, legs=(2, 0, 3))
    acc, w, dt = rng.normal(size=3), rng.normal(size=3), 5e-3
    kept = (2, 3)
    b0 = propagate(hf.restrict(a, kept), acc, w, dt)
    b = hs.State(b0.R_WB, b0.v, b0.p, np.vstack([b0.feet, rng.normal(size=3)]), (2, 3, 0), b0.b_w, b0.b_a)
    t = hf.Transition(acc, w, dt, kept, np.eye(21))
    arrival = SqrtArrival(a, np.eye(24), np.arange(24), np.zeros(24))
    window = HartleyWindow(nodes=(a, b), arrival=arrival, trans=(t,), kin=(None, None))
    kernel = hartley_kernel(window, POLICY)
    M = kernel.node_rows(0)[24:]
    e, A0, A1 = hf.transition_residual(t, a, b)
    order = [*range(9), *range(15, 21), *range(9, 15)]
    assert M.shape == (21, 24 + 24 + 1)
    assert_cmp("gn.hartley.transition_drops_a_contact", float(np.max(np.abs(M[order][:, :24] - A0 @ _ad(a)))), 5e-15)
    assert np.max(np.abs(M[order][:, 24:48] - A1 @ _ad(b))) < 5e-15
    assert np.max(np.abs(M[order][:, -1] - e)) < 5e-15


def test_the_kinematic_rows_are_the_pythons(rng):
    worst = 0.0
    for _ in range(30):
        at = _state(rng, m=3, legs=(1, 3, 0))
        y = rng.normal(size=(4, 3))
        W = np.linalg.inv(np.linalg.cholesky(np.cov(rng.normal(size=(9, 40)))))
        f = hf.Kinematic(y, (0, 1, 3), W, ())
        q = 15 + 3 * at.m
        arrival = SqrtArrival(at, np.eye(q), np.arange(q), np.zeros(q))
        window = HartleyWindow(nodes=(at,), arrival=arrival, trans=(), kin=(f,), kinematic_linearization="current")
        kernel = hartley_kernel(window, POLICY)
        M = kernel.node_rows(0)[q:]
        e, J = hf.kinematic_residual(f, at)
        worst = larger(worst, np.max(np.abs(M[:, :-1] - J @ _ad(at))) / np.max(np.abs(J @ _ad(at))))
        worst = larger(worst, np.max(np.abs(M[:, -1] - e)) / np.max(np.abs(e)))
    assert_cmp("gn.hartley.kinematic.current", worst, 1e-12,
               note="whitened by a dense triangular W, p at 0")


@pytest.mark.parametrize("distance", [0.0, 1e-5, 0.01, 0.3])
def test_the_arrival_rows_are_the_pythons(distance, rng):
    worst = 0.0
    for _ in range(30):
        anchor = _state(rng, m=3, legs=(0, 2, 3))
        keep = [*range(9), *range(12, 18), *range(18, 24)]  # the base, the last two contacts, the biases
        q = len(keep)
        W0, c0 = np.triu(rng.normal(size=(q, q))), rng.normal(size=q)
        d = distance * rng.normal(size=hs.dim(3))
        x = hs.boxplus(anchor, d)
        a = SqrtArrival(anchor, W0, np.array(keep), c0)
        window = HartleyWindow(nodes=(x,), arrival=a, trans=(), kin=(None,))
        kernel = hartley_kernel(window, POLICY)
        M = kernel.node_rows(0)
        e, J = hf.arrival_residual(a, x)
        worst = larger(worst, np.max(np.abs(M[:, :-1] - J @ _ad(x))) / np.max(np.abs(J @ _ad(x))))
        worst = larger(worst, np.max(np.abs(M[:, -1] - e)) / np.max(np.abs(e)))
    assert_cmp(f"gn.hartley.arrival.{distance:g}", worst, 1e-12, note="relative, p at 0")


def _pythons_rows(blocks, ad, dims, j: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns the Python's rows of node j taken to body-frame increments, in the kernel's order: the arrival, the
    kinematics, the transition with its contacts' rows last.
    """
    dn = dims[j + 1] if j + 1 < len(dims) else 0
    rows, residuals = [], []
    for kind in ("arrival", "kinematic", "transition"):
        for b in blocks:
            if b.kind != kind or b.nodes[0] != j:
                continue
            row = np.zeros((len(b.e), dims[j] + dn))
            row[:, : dims[j]] = b.J[0] @ ad[j]
            if len(b.nodes) == 2:
                row[:, dims[j] :] = b.J[1] @ ad[j + 1]
            order = np.arange(len(b.e))
            if kind == "transition":
                contacts = (len(b.e) - 15) // 3
                order = [*range(9), *range(9 + 3 * contacts, 15 + 3 * contacts), *range(9, 9 + 3 * contacts)]
            rows.append(row[order])
            residuals.append(b.e[order])
    if not rows:  # a newest node with nothing measured holds no rows of its own
        return np.zeros((0, dims[j] + dn)), np.zeros(0)
    return np.vstack(rows), np.concatenate(residuals)


@pytest.mark.parametrize("layout,share,pattern", [("quadruped", None, None), ("biped", None, None),
                                                  ("biped", SHARE, "four"), ("quadruped", SHARE, "walk")],
                         ids=["quadruped", "biped", "correlated_biped", "correlated_quadruped"])
def test_the_whitened_rows_of_a_window_are_the_pythons(layout, share, pattern):
    """
    Far from the origin. The body-frame Jacobian's whitened rows hold no lever arm: row by row, each against its own
    largest entry. The whitened residual holds a position's rounding through the whitener: at most a few u |p| max |A|.
    On this window's rows the orthogonal factor of docs/solvers.md is a permutation.
    """
    worst_rows, worst_residual, farthest = 0.0, 0.0, 0.0
    for window in sample(hartley_windows(layout, 5, share, pattern=pattern)[0], 20):
        kernel = hartley_kernel(window, POLICY)
        blocks = window.linearize()
        ad = [_ad(x) for x in window.nodes]
        dims = window.tangent_dims
        reach = max(np.max(np.abs(x.p)) for x in window.nodes)
        farthest = max(farthest, reach)
        for j in range(len(window.nodes)):
            M = kernel.node_rows(j)
            A, e = M[:, :-1], M[:, -1]
            A_py, e_py = _pythons_rows(blocks, ad, dims, j)
            assert A.shape == A_py.shape
            if not len(A):
                continue
            largest = np.max(np.abs(A_py), axis=1)
            worst_rows = larger(worst_rows, np.max(np.max(np.abs(A - A_py), axis=1) / largest))
            scale = np.finfo(float).eps * max(reach, 1.0) * np.max(np.abs(A_py))
            worst_residual = larger(worst_residual, np.max(np.abs(e - e_py)) / scale)
    tag = f"{layout}.{share}.{pattern}"
    assert_cmp(f"gn.hartley.whitened.rows.{tag}", worst_rows, 5e-14,
               note=f"each row's largest difference over its largest entry, up to {farthest:.1f} m from the origin")
    assert_cmp(f"gn.hartley.whitened.residual.{tag}", worst_residual, 4.0, note="|e - e_py| over u max(|p|, 1) max |A|")


@pytest.mark.parametrize("layout,share,pattern", [("quadruped", None, None), ("biped", None, None),
                                                  ("biped", SHARE, "four")],
                         ids=["quadruped", "biped", "correlated_biped"])
def test_the_marginalization_is_the_references(layout, share, pattern):
    """
    The arrival taken back to left increments against the reference's, its information and its offset: the minimizer of
    the kernel's arrival, in the metric of the reference's. Contact changes are in these logs' windows.
    """
    worst_info, scaled, worst_offset, far_offset, floor, changes, windows = 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0
    for far in (False, True):
        for window in sample(hartley_windows(layout, 5, share, pattern=pattern)[0], 60):
            if len(window.nodes) < 2:
                continue
            if not far:
                window = window.translate(-window.nodes[0].p)
            kernel = hartley_kernel(window, POLICY)
            assert kernel.marginalize()
            theirs = window.marginalize_oldest().arrival
            anchor, legs, W0, S0, c0 = kernel.arrival()
            assert np.array_equal(S0, theirs.S0) and tuple(legs) == theirs.anchor.legs
            if not far:
                changes += window.nodes[0].legs != window.nodes[1].legs
                windows += 1
            info, info_ref = W0.T @ W0, theirs.W0.T @ theirs.W0
            worst_info = larger(worst_info, np.max(np.abs(info - info_ref)) / np.max(np.abs(info_ref)))
            s = np.sqrt(np.diag(info_ref))
            scaled = larger(scaled, np.max(np.abs(info - info_ref) / np.outer(s, s)))
            difference = np.linalg.solve(W0, c0) - np.linalg.solve(theirs.W0, theirs.c0)
            offset = float(np.max(np.abs(theirs.W0 @ difference)))
            if far:
                far_offset = larger(far_offset, offset)
            else:
                worst_offset = larger(worst_offset, offset)
                floor = larger(floor, _pythons_own_floor(window, theirs))
    assert changes > 0
    tag = f"{layout}.{share}.{pattern}"
    assert_cmp(f"gn.hartley.marginal.information.{tag}", worst_info, 1e-9,
               note=f"relative, {changes} of {windows} windows with a change of contacts")
    assert_cmp(f"gn.hartley.marginal.information_correlation.{tag}", scaled, 1e-9, note="at the correlation scale")
    assert_cmp(f"gn.hartley.marginal.offset.{tag}", worst_offset, 5e-11,
               note="the minimizer's difference in the reference's metric, sigma, its oldest base at the origin; the "
                    "plan's 1e-12 lies below the Python's own floor beside it: a factor's entries reach 1e5")
    assert_cmp(f"gn.hartley.marginal.offset_far.{tag}", far_offset, 5e-11, note="the same 5-20 m from the origin")


def _pythons_own_floor(window, theirs) -> float:
    """
    Returns what the offset's reading is between the Python's marginalization and itself with its rows reversed.
    """
    x0, x1, t = window.nodes[0], window.nodes[1], window.trans[0]
    e, J = hf.arrival_residual(window.arrival, x0)
    blocks = [FactorBlock("arrival", (0,), e, (J,))]
    e, A0, A1 = hf.transition_residual(t, x0, x1)
    blocks.append(FactorBlock("transition", (0, 1), e, (A0, A1)))
    if window.kin[0] is not None and window.kin[0].legs:
        e, J = hf.kinematic_residual(window.kin[0], x0)
        blocks.append(FactorBlock("kinematic", (0,), e, (J,)))
    W, c = eliminate_first(blocks[::-1], hs.dim(x0.m), list(theirs.S0))
    return float(np.max(np.abs(theirs.W0 @ (np.linalg.solve(W, c) - np.linalg.solve(theirs.W0, theirs.c0)))))


def test_a_kernels_whitener_is_the_pythons(rng):
    """
    The transition's W^T W built by the kernel's series against the Python's Van Loan, on (R, v, p, b_w, b_a) and on a
    contact.
    """
    from legged_estimation.models.hartley.process import transition_matrices
    from legged_estimation.models.sensors import ImuNoise, SlipNoise

    imu = ImuNoise(np.array([1.1e-3, 2.0e-3, 1.5e-3]), 3.0e-5, 1.0e-4, 2.0e-6)
    slip = SlipNoise(np.full(3, 4e-4), np.full(3, 1.0))
    kernel = kernel_module().HartleyKernel(horizon=2, contacts=4, recentre_radius_m=30.0,
                                           sigma2_a=tuple(imu.sigma2_a.tolist()),
                                           sigma2_w=imu.sigma2_w, sigma2_bw=imu.sigma2_bw, sigma2_ba=imu.sigma2_ba,
                                           sigma2_c=slip.isotropic_stance(), policy=policy_fields(POLICY))
    x0 = hs.State(np.eye(3), np.zeros(3), np.zeros(3), np.zeros((0, 3)), (), 0.01 * rng.normal(size=3),
                  0.3 * rng.normal(size=3))
    assert kernel.start(x0.pack(), np.eye(15))
    y, R_y = rng.normal(size=(4, 3)), 1e-4 * np.eye(12)
    assert kernel.step(None, None, 0.0, y, R_y, 0, 0, 0b0101)[0] == "solved"
    a, w, dt = rng.normal(size=3), rng.normal(size=3), 5e-3
    x = hs.State.unpack(*kernel.node(0))
    assert kernel.step(a, w, dt, y, R_y, 0b0001, 0b0100, 0)[0] == "solved"
    _, _, stored_dt, kept, W, wf, _ = kernel.transition(0)
    assert stored_dt == dt and kept == 1
    _, Q = transition_matrices(w - x.b_w, a - x.b_a, dt, imu, slip, 0)
    information = W.T @ W
    reference = hf.whitener(Q).T @ hf.whitener(Q)
    s = np.sqrt(np.diag(reference))
    assert_cmp("gn.hartley.whitener", float(np.max(np.abs(information - reference) / np.outer(s, s))), 5e-14,
               note="W^T W at the correlation scale")
    assert wf == pytest.approx(1.0 / np.sqrt(4e-4 * dt), rel=1e-15)
