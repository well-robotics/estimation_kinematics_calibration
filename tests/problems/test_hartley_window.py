r"""
Hartley's window against docs/contact_aided_mhe.md, in the order of CAEKF tests/test_inmhe.py:
    one correction is one Gauss-Newton step and one prediction is one marginalization, against the invariant EKF;
    the N = 0 window with one step and the step's linear models is the invariant EKF, step by step, with stale samples,
    dropouts, deferred additions and a correlated prior; on a robot with two contacts too;
    contacts come and go inside a window, QR against the Schur complement, sliding against not sliding;
    a solution is a solution: the first-estimate normal equations, one more step below the floor, a large step not taken
    for convergence;
    the two nullspace tests: the residuals keep U at window solutions, and the arrival at its anchor gives the window no
    yaw information slide after slide, where the exact Jacobian does;
    NEES of the newest state on logs of the model, a wrong covariance caught, a wandering solve recovering.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import casadi as ca
import numpy as np
import pytest

from comparisons import covariance_error, larger, max_norm_error
from legged_estimation.estimators.hartley_inekf import HartleyInEKF, InekfSettings
from legged_estimation.estimators.hartley_inmhe import hartley_inmhe
from legged_estimation.estimators.moving_horizon import WindowSettings
from legged_estimation.inference.diagnostics import scaled_gradient, stack
from legged_estimation.inference.policies import Converged, Fixed
from legged_estimation.inference.protocol import Solution
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions, factorize, newest_covariance
from legged_estimation.lie import so3
from legged_estimation.lie.symbolic import sek3 as csek3
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.hartley import symbolic as hsym
from legged_estimation.models.hartley.process import propagate, transition_matrices
from legged_estimation.models.sensors import contact_events, stance_on_intervals
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.hartley import factors as hf
from legged_estimation.problems.hartley import window as hw
from legged_estimation.problems.whitening import whitener
from legged_estimation.simulation.hartley import make_hartley, stale_at_touchdowns
from settings import RECENTRE_RADIUS_M
from bounds import assert_cmp

CONVERGED = Converged(1e-10, 1e-6, 20, True, 1e-3)
# N = 0 against the invariant EKF: the brief's bound is on max |dP| / max |P| (CAEKF's own pair: 8.8e-12). In the
# correlation scale
# the rounding of the attitude variance shows, and CAEKF's own pair reaches 2.3e-10
# (tests/reference_caekf/test_windows.py).
N0_MEAN, N0_MAX_NORM, N0_CORRELATION = 1e-10, 1e-10, 5e-10
N0_CORRELATION_PLAN = 1e-10  # the plan's, which CAEKF's own pair does not meet (README, Ask first)


def relative(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(np.max(np.abs(b)), 1e-300))


def inmhe(log, N: int, policy=CONVERGED, linearization: str = "current", solver=None):
    return hartley_inmhe(WindowSettings(N), RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics,
                         solver or ReferenceGN(), ReferenceOptions(policy), linearization)


def inekf(log) -> HartleyInEKF:
    return HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics))


def run(log, N: int, **kwargs):
    """
    Yields each step of the estimator along a log.
    """
    est = inmhe(log, N, **kwargs)
    est.start(log.x0, log.P0)
    for k in range(log.inputs.steps):
        yield k, est, est.step(log.inputs.step(k, 0))


def window_at(log, N: int, k_stop: int, **kwargs) -> hw.HartleyWindow:
    for k, est, _ in run(log, N, **kwargs):
        if k == k_stop:
            return est.window
    raise AssertionError(f"the log ends before {k_stop}")


def same_order(f_x: hs.State, x: hs.State) -> tuple[hs.State, list[int]]:
    """
    Returns the filter's state in the window's contact order, and the index map of its covariance.
    """
    order = [*range(hs.BASE), *[hs.BASE + 3 * f_x.column(i) + r for i in x.legs for r in range(3)],
             *range(hs.BASE + 3 * f_x.m, hs.BASE + 6 + 3 * f_x.m)]
    return hf.restrict(f_x, x.legs), order


def posterior_window(x: hs.State, P: np.ndarray, **kwargs) -> hw.HartleyWindow:
    """
    Returns a window of one state with a full posterior as its arrival.
    """
    d = hs.dim(x.m)
    return hw.HartleyWindow(nodes=(x,), arrival=SqrtArrival(x, whitener(P), np.arange(d), np.zeros(d)), kin=(None,),
                            **kwargs)


def test_one_correction_is_one_gauss_newton_step():
    log = make_hartley(steps=120, seed=5, pattern="walk")
    inp = log.inputs
    ev = contact_events(inp.contact, inp.joint_stale, 0)
    f = inekf(log)
    f.start(log.x0, log.P0)
    f.step(inp.step(0, 0))
    checked = 0
    for k in range(1, 121):
        s = inp.step(k, 0)
        f.predict(s.interval)
        legs, gone, added = (np.flatnonzero(e[k]).tolist() for e in (ev.correct, ev.remove, ev.add))
        if legs:
            x_prior, P_prior = f.x, f.P.copy()
            kin = hf.kinematic_factor(s.sample.y, s.sample.J, sorted(legs), log.kinematics)
            win = replace(posterior_window(x_prior, P_prior), kin=(kin,))
            factors = factorize(win)
            A, _ = stack(win.linearize(), win.tangent_dims)
            win = win.retract(factors.step())
        f.correct(s.sample, legs, added)
        if legs:
            assert np.max(np.abs(hs.boxminus(win.nodes[0], f.x))) < 1e-12
            # the Hessian at the prior is the filter's posterior; at the updated point it differs to first order
            assert relative(np.linalg.inv(A.T @ A), f.P) < 1e-10
            assert relative(newest_covariance(win), f.P) > 1e-9
            checked += 1
        f.remove(gone)
        f.add(s.sample, added)
    assert checked > 50


def test_one_prediction_is_one_marginalization():
    r"""
    The posterior on x_k as arrival plus the transition to x_{k+1}, marginalized: the information of the filter's
    prediction with the exact Q, on the contacts that stay. Q mapped with T_k in place of T_{k+1} would differ.
    """
    log = make_hartley(steps=80, seed=6, pattern="walk")
    inp = log.inputs
    ev = contact_events(inp.contact, inp.joint_stale, 0)
    f = inekf(log)
    f.start(log.x0, log.P0)
    f.step(inp.step(0, 0))
    for k in range(1, 81):
        s = inp.step(k, 0)
        x, P = f.x, f.P.copy()
        kept = tuple(i for i in x.legs if not ev.remove[k, i])
        t = hf.transition_factor(x, kept, s.interval, log.imu, log.slip)
        win = hw.HartleyWindow(nodes=(x, propagate(hf.restrict(x, kept), s.interval.a, s.interval.w, s.interval.dt)),
                               arrival=SqrtArrival(x, whitener(P), np.arange(hs.dim(x.m)), np.zeros(hs.dim(x.m))),
                               trans=(t,),
                               kin=(None, None)).marginalize_oldest()
        f.predict(s.interval)
        legs, gone, added = (np.flatnonzero(e[k]).tolist() for e in (ev.correct, ev.remove, ev.add))
        P_full = f.P.copy()
        keep = [c for c in range(hs.dim(f.x.m))
                if c not in {hs.BASE + 3 * f.x.column(i) + r for i in gone for r in range(3)}]
        P_kept = P_full[np.ix_(keep, keep)]
        W0 = np.zeros((len(win.arrival.c0), hs.dim(win.nodes[0].m)))
        W0[:, win.arrival.S0] = win.arrival.W0
        L = np.linalg.cholesky(P_kept)
        D = np.linalg.solve(L, np.linalg.solve(L, np.linalg.inv(W0.T @ W0) - P_kept).T)
        assert np.max(np.abs(np.linalg.eigvalsh(0.5 * (D + D.T)))) < 1e-8
        assert np.max(np.abs(win.arrival.c0)) < 1e-9
        f.correct(s.sample, legs, added)
        f.remove(gone)
        f.add(s.sample, added)
    x = f.x
    w_hat, a_hat, dt = inp.w[-1] - x.b_w, inp.a[-1] - x.b_a, inp.dt
    _, QL = transition_matrices(w_hat, a_hat, dt, log.imu, log.slip, x.m)
    x_next = propagate(x, inp.a[-1], inp.w[-1], dt)
    Q_right, Q_wrong = hs.T_matrix(x_next) @ QL @ hs.T_matrix(x_next).T, hs.T_matrix(x) @ QL @ hs.T_matrix(x).T
    assert relative(Q_wrong, Q_right) > 1e-6


def against_the_filter(log, P0=None, stale_events: bool = False, linearization: str = "step_prior") -> dict:
    """
    Runs the N = 0 window with one step beside the invariant EKF.
    Returns:
        - the largest differences of the means and covariances, on the contacts of the window
    """
    inp = log.inputs
    P0 = log.P0 if P0 is None else P0
    f = inekf(log)
    f.start(log.x0, P0)
    window_inputs = replace(inp, joint_stale=np.zeros_like(inp.joint_stale)) if stale_events else inp
    est = inmhe(log, 0, policy=Fixed(1), linearization=linearization)
    est.start(log.x0, P0)
    worst = {"mean": 0.0, "max_norm": 0.0, "correlation": 0.0}
    for k in range(inp.steps):
        f.step(inp.step(k, 0))
        est.step(window_inputs.step(k, 0))
        x, P = est.newest()
        fx, fP = f.newest()
        if set(x.legs) != set(fx.legs):
            worst["mean"] = np.inf
            continue
        xf, order = same_order(fx, x)
        worst["mean"] = larger(worst["mean"], np.max(np.abs(hs.boxminus(x, xf))))
        worst["max_norm"] = larger(worst["max_norm"], max_norm_error(P, fP[np.ix_(order, order)]))
        worst["correlation"] = larger(worst["correlation"], covariance_error(P, fP[np.ix_(order, order)]))
    return worst


def _record(key: str, worst: dict) -> None:
    assert_cmp(f"{key}.mean", worst["mean"], N0_MEAN, note="N = 0 step_prior against the InEKF, max |x boxminus x_f|")
    assert_cmp(f"{key}.max_norm", worst["max_norm"], N0_MAX_NORM, note="max |dP| / max |P|, the brief's metric")
    assert_cmp(f"{key}.correlation", worst["correlation"], N0_CORRELATION,
               note="the correlation scale, CAEKF's own pair 2.3e-10")


@pytest.mark.parametrize("seed", [2, 3])
def test_the_n0_window_with_the_steps_linear_models_is_the_invariant_ekf(seed):
    r"""
    N = 0, one undamped step per window, the arrival's Jacobian at its anchor, the kinematic residual of a corrected
    contact kept as the linear model of its step, an added contact's at the posterior: the means equal the filter's step
    by step, and \Lambda^{-1} at the solution its covariance, additions included. The log must hold skipped corrections,
    deferred additions and a contact added and another removed at one step.
    """
    log = stale_at_touchdowns(make_hartley(steps=300, seed=seed, dropouts=2, flags=2, stale_rate=0.03, pattern="walk"),
                              3)
    ev = contact_events(log.inputs.contact, log.inputs.joint_stale, 0)
    assert ev.skipped.any() and ev.deferred.any() and (ev.add.any(axis=1) & ev.remove.any(axis=1)).any()
    worst = against_the_filter(log)
    _record(f"n0.synthetic.seed{seed}", worst)


def test_the_n0_match_from_a_correlated_prior():
    """
    A prior correlated in the left increment (a Bloesch prior mapped with the lever arm of a position 5-20 m from the
    origin), as on B1.
    """
    log = stale_at_touchdowns(make_hartley(steps=300, seed=2, pattern="walk", stale_rate=0.03, dropouts=2, flags=2), 3)
    ev = contact_events(log.inputs.contact, log.inputs.joint_stale, 0)
    assert ev.skipped.any() and ev.deferred.any() and (ev.add.any(axis=1) & ev.remove.any(axis=1)).any()
    P_base = np.diag(np.concatenate([np.full(3, 1e-4), np.full(3, 1e-3), np.full(3, 1e-4), np.full(3, 1e-3),
                                     np.full(3, 1e-6)]))
    P0 = hs.prior_covariance(log.x0, P_base)
    assert np.max(np.abs(P0 - np.diag(np.diag(P0)))) > 1e-3 * np.max(np.abs(P0))
    worst = against_the_filter(log, P0)
    _record("n0.correlated_prior", worst)


def test_the_n0_match_on_two_contacts():
    log = stale_at_touchdowns(make_hartley(steps=300, seed=2, layout="biped", pattern="walk", dropouts=2, flags=2,
                                           stale_rate=0.03), 3)
    worst = against_the_filter(log)
    _record("n0.biped", worst)


@pytest.mark.parametrize("first", ["stale", "contactless"])
def test_the_n0_match_from_a_first_sample_with_nothing_to_place(first):
    """
    The first sample may hold a repeated joint reading, whose contacts are deferred, or no contact at all.
    """
    log = make_hartley(steps=120, seed=2, pattern="walk", stale_rate=0.03)
    inp = log.inputs
    if first == "stale":
        stale = inp.joint_stale.copy()
        stale[0] = True
        log = replace(log, inputs=replace(inp, joint_stale=stale))
    else:
        contact = inp.contact.copy()
        contact[0] = False
        log = replace(log, inputs=replace(inp, contact=contact, stance=stance_on_intervals(contact)))
    est = inmhe(log, 0, policy=Fixed(1), linearization="step_prior")
    est.start(log.x0, log.P0)
    est.step(log.inputs.step(0, 0))
    assert est.window.nodes[0].m == 0
    _record(f"n0.first_sample_{first}", against_the_filter(log))


def test_each_n0_mistake_leaves_the_filter():
    """
    The window with masks that differ from the filter's (stale samples taken as fresh), and the default linearization
    (the kinematic residual re-evaluated at the corrected state).
    """
    log = stale_at_touchdowns(make_hartley(steps=200, seed=4, stale_rate=0.05, pattern="walk"), 3)
    assert against_the_filter(log, stale_events=True)["mean"] > 1e-9
    assert against_the_filter(log, linearization="current")["mean"] > 1e-9


@pytest.mark.parametrize("pattern", ["trot", "walk"])
def test_contacts_come_and_go_inside_the_window(pattern):
    """
    Touchdowns, lift-offs, a contact added and another removed at one step, one-sample flags and dropouts, nodes without
    a contact (trot): every window stays determined and its newest covariance positive definite.
    """
    log = make_hartley(steps=160, seed=7, pattern=pattern, dropouts=2, flags=2, stale_rate=0.03)
    contact = log.inputs.contact.copy()
    contact[[50, 51, 90]] = False  # samples with no contact: states of size 15
    log = replace(log, inputs=replace(log.inputs, contact=contact, stance=stance_on_intervals(contact)))
    seen = {"no contact": False, "no continuing contact": False, "add and remove": False}
    for k, est, report in run(log, 4):
        assert report.success
        _, P = est.newest()
        np.linalg.cholesky(P)
        seen["no contact"] |= any(n.m == 0 for n in est.window.nodes)
        seen["no continuing contact"] |= any(not t.legs for t in est.window.trans)
        if k > 0 and len(est.window.trans):
            kept, new = est.window.trans[-1].legs, est.window.nodes[-1].legs
            gone = set(est.window.nodes[-2].legs) - set(kept)
            seen["add and remove"] |= bool(gone) and bool(set(new) - set(kept))
        # U over nodes of different sizes: the residuals keep it there too
        A_r, _ = stack([b for b in est.window.linearize() if b.kind != "arrival"], est.window.tangent_dims)
        if len(A_r):
            assert np.max(np.abs(A_r @ est.window.unobservable_directions())) <= 1e-11 * np.max(np.abs(A_r))
    assert all(seen.values()), seen


def test_the_qr_marginalization_against_the_schur_complement():
    win = window_at(make_hartley(steps=30, seed=8, pattern="walk"), 6, 6)
    x0, x1, t = win.nodes[0], win.nodes[1], win.trans[0]
    e_a, J_a = hf.arrival_residual(win.arrival, x0)
    rows = [(e_a, J_a, np.zeros((len(e_a), hs.dim(x1.m))))]
    if win.kin[0] is not None and win.kin[0].legs:
        e_y, J_y = hf.kinematic_residual(win.kin[0], x0)
        rows.append((e_y, J_y, np.zeros((len(e_y), hs.dim(x1.m)))))
    e_t, A0, A1 = hf.transition_residual(t, x0, x1)
    rows.append((e_t, A0, A1))
    A = np.vstack([np.hstack([r[1], r[2]]) for r in rows])
    e = np.concatenate([r[0] for r in rows])
    d0 = hs.dim(x0.m)
    Lam, eta = A.T @ A, -A.T @ e
    S = Lam[d0:, d0:] - Lam[d0:, :d0] @ np.linalg.solve(Lam[:d0, :d0], Lam[:d0, d0:])
    s = eta[d0:] - Lam[d0:, :d0] @ np.linalg.solve(Lam[:d0, :d0], eta[:d0])
    slid = win.marginalize_oldest()
    W0 = np.zeros((len(slid.arrival.c0), hs.dim(x1.m)))
    W0[:, slid.arrival.S0] = slid.arrival.W0
    assert relative(W0.T @ W0, S) < 3e-8
    assert relative(-W0.T @ slid.arrival.c0, s) < 1e-12


def test_one_step_with_a_slide_equals_one_step_without():
    win = window_at(make_hartley(steps=30, seed=9, pattern="walk"), 6, 6)
    g = np.random.default_rng(1)
    a = win.retract([1e-3 * g.normal(size=d) for d in win.tangent_dims])  # away from the solution
    b = a.marginalize_oldest()
    a = a.retract(factorize(a).step())
    b = b.retract(factorize(b).step())
    for xa, xb in zip(a.nodes[1:], b.nodes, strict=True):
        assert np.max(np.abs(hs.boxminus(xa, xb))) < 1e-12


def _schur_and_slide(win: hw.HartleyWindow) -> tuple[float, float, float]:
    """
    Returns the marginalization against the Schur complement (W^T W and W^T c on the kept columns) and one step with a
    slide against one without, at a window's current states.
    """
    x0, x1 = win.nodes[0], win.nodes[1]
    d0, d1 = hs.dim(x0.m), hs.dim(x1.m)
    rows = [b for b in win.linearize() if 0 in b.nodes]
    A = np.vstack([np.hstack([b.J[0], b.J[1] if len(b.nodes) == 2 else np.zeros((len(b.e), d1))]) for b in rows])
    e = np.concatenate([b.e for b in rows])
    Lam, eta = A.T @ A, -A.T @ e
    S = Lam[d0:, d0:] - Lam[d0:, :d0] @ np.linalg.solve(Lam[:d0, :d0], Lam[:d0, d0:])
    s = eta[d0:] - Lam[d0:, :d0] @ np.linalg.solve(Lam[:d0, :d0], eta[:d0])
    slid = win.marginalize_oldest()
    W0 = np.zeros((len(slid.arrival.c0), d1))
    W0[:, slid.arrival.S0] = slid.arrival.W0
    a, b = win.retract(factorize(win).step()), slid.retract(factorize(slid).step())
    moved = float(np.max([np.max(np.abs(hs.boxminus(p, q))) for p, q in zip(a.nodes[1:], b.nodes, strict=True)]))
    return relative(W0.T @ W0, S), relative(-W0.T @ slid.arrival.c0, s), moved


@pytest.mark.parametrize("pattern", ["trot", "walk"])
def test_the_marginalization_holds_through_the_contact_events(pattern):
    """
    On the windows that hold the events, away from their solutions (at a solution the right-hand side is rounding): a
    contact gone at the slide, a touchdown on the next node, an oldest node with no contact, a slid arrival with an
    offset.
    """
    log = make_hartley(steps=160, seed=7, pattern=pattern, dropouts=2, flags=2, stale_rate=0.03)
    contact = log.inputs.contact.copy()
    contact[[50, 51, 90]] = False
    log = replace(log, inputs=replace(log.inputs, contact=contact, stance=stance_on_intervals(contact)))
    g = np.random.default_rng(3)
    seen = {"strict": 0, "oldest empty": 0, "lift-off": 0, "touchdown": 0, "offset": 0}
    worst = [0.0, 0.0, 0.0]
    for _, est, _ in run(log, 4):
        win = est.window
        if len(win.nodes) < 2:
            continue
        shaken = win.retract([1e-3 * g.normal(size=d) for d in win.tangent_dims])
        S, s, moved = _schur_and_slide(shaken)
        worst = [larger(worst[0], S), larger(worst[1], s), larger(worst[2], moved)]
        x0, x1, t = win.nodes[0], win.nodes[1], win.trans[0]
        seen["strict"] += len(t.legs) < x1.m
        seen["oldest empty"] += x0.m == 0
        seen["lift-off"] += len(t.legs) < x0.m
        seen["touchdown"] += len(t.legs) < x1.m
        seen["offset"] += bool(np.any(shaken.arrival.c0))
    assert all(seen.values()), seen
    assert worst[0] < 1e-6 and worst[1] < 1e-6 and worst[2] < 1e-11, worst


def test_the_qr_rows_come_in_the_documented_order():
    """
    The carried or arrival rows, transition j, kinematic j: QR hides the order in R^T R, and its signs and rounding show
    it. The C++ kernel follows it.
    """
    win = window_at(make_hartley(steps=30, seed=8, pattern="walk"), 6, 12)
    d0, d1 = win.tangent_dims[:2]
    blocks = win.linearize()
    arrival, transition = blocks[0], blocks[1]
    kinematic = next(b for b in blocks if b.kind == "kinematic" and b.nodes == (0,))
    rows = [np.hstack([arrival.J[0], np.zeros((len(arrival.e), d1)), arrival.e[:, None]]),
            np.hstack([transition.J[0], transition.J[1], transition.e[:, None]]),
            np.hstack([kinematic.J[0], np.zeros((len(kinematic.e), d1)), kinematic.e[:, None]])]
    R = np.linalg.qr(np.vstack(rows), mode="r")
    factors = factorize(win)
    assert np.array_equal(factors.R_diag[0], R[:d0, :d0]) and np.array_equal(factors.R_next[0], R[:d0, d0:-1])
    slid = win.marginalize_oldest()
    keep = list(slid.arrival.S0)
    M = np.vstack([np.hstack([arrival.J[0], np.zeros((len(arrival.e), len(keep))), arrival.e[:, None]]),
                   np.hstack([transition.J[0], transition.J[1][:, keep], transition.e[:, None]]),
                   np.hstack([kinematic.J[0], np.zeros((len(kinematic.e), len(keep))), kinematic.e[:, None]])])
    R = np.linalg.qr(M, mode="r")
    assert np.array_equal(slid.arrival.W0, R[d0 : d0 + len(keep), d0 : d0 + len(keep)])
    assert np.array_equal(slid.arrival.c0, R[d0 : d0 + len(keep), -1])


def test_a_kinematic_factor_measures_its_contacts_in_ascending_order():
    """
    The slots of the generated back-ends rely on it, whatever order the events came in.
    """
    log = make_hartley(steps=80, seed=3, pattern="walk", dropouts=2, flags=2)
    for _, est, _ in run(log, 3):
        for f in est.window.kin:
            if f is not None:
                assert list(f.legs) == sorted(f.legs)


def test_a_slide_keeps_only_the_columns_the_factors_touch():
    """
    A contact placed at the oldest state has no prior: its columns stay outside S_0 of the arrival, and every other's
    are in it.
    """
    log = make_hartley(steps=120, seed=3, pattern="walk")
    seen = 0
    for _, est, _ in run(log, 2):
        win = est.window
        x0 = win.nodes[0]
        S0 = set(win.arrival.S0.tolist())
        for leg in x0.legs:
            cols = {hs.BASE + 3 * x0.column(leg) + r for r in range(3)}
            placed = leg in win.kin[0].placed
            assert cols.isdisjoint(S0) if placed else cols <= S0, (leg, x0.legs, win.arrival.S0)
            seen += placed
    assert seen > 0


def test_every_solution_satisfies_the_first_estimate_normal_equations():
    """
    What defines the fixed point: at every step of an N = 10 walk log with stale samples, deferred touchdowns, dropouts
    and flags, the first-estimate gradient in units of each coordinate's curvature is below 1e-8.
    """
    log = stale_at_touchdowns(make_hartley(steps=120, seed=1, pattern="walk", stale_rate=0.03, dropouts=2, flags=2), 2)
    worst = 0.0
    for k, est, report in run(log, 10):
        assert report.success, k
        worst = larger(worst, scaled_gradient(est.window.linearize(), est.window.tangent_dims))
    assert worst < 1e-8, worst


def _shaken(win: hw.HartleyWindow, rng) -> hw.HartleyWindow:
    """
    Returns the window with independent 0.3 rad attitude offsets on its states.
    """
    nodes = []
    for x in win.nodes:
        d = np.zeros(hs.dim(x.m))
        u = rng.normal(size=3)
        d[0:3] = 0.3 * u / np.linalg.norm(u)
        nodes.append(hs.boxplus(x, d))
    return replace(win, nodes=tuple(nodes))


def test_a_large_step_is_not_convergence(rng):
    r"""
    From independent 0.3 rad offsets the first steps stay far above the floor. Gauss-Newton goes on, and what it reports
    as converged satisfies the normal equations. (Steps that shrink slowly above the floor:
    tests/inference/test_policies.py.)
    """
    win = window_at(make_hartley(steps=40, seed=11), 5, 40)
    out = ReferenceGN().solve(_shaken(win, rng), ReferenceOptions(Converged(1e-10, 1e-6, 30, True, 1e-3)))
    assert out.success and out.iterations > 2 and out.step_norms[1] > 1e3
    assert scaled_gradient(out.problem.linearize(), out.problem.tangent_dims) < 1e-8


def test_one_more_step_after_convergence_stays_below_the_floor(rng):
    r"""
    What a report of convergence means, on warm starts and from a slow start.
    """
    log = make_hartley(steps=80, seed=1, pattern="walk", stale_rate=0.03, dropouts=1)
    worst = 0.0
    for k, est, report in run(log, 10):
        assert report.success, k
        worst = larger(worst, factorize(est.window).step_norm())
    assert worst < CONVERGED.floor, worst
    out = ReferenceGN().solve(_shaken(est.window, rng), ReferenceOptions(Converged(1e-10, 1e-6, 40, True, 1e-3)))
    assert out.success and factorize(out.problem).step_norm() < CONVERGED.floor


def test_the_guard_keeps_the_state_after_the_first_step_only_for_a_window_that_wandered(rng):
    """
    With both tolerances zero no stop rule can fire. At the cap with a last step small in the window metric the last
    iterate is the better one; a window with a large last step goes back and takes one step.
    """
    win = window_at(make_hartley(steps=20, seed=11), 5, 20)
    near = win.retract([1e-6 * rng.normal(size=d) for d in win.tangent_dims])
    a = ReferenceGN().solve(near, ReferenceOptions(Converged(0.0, 0.0, 3, True, 1e-3)))
    b = ReferenceGN().solve(near, ReferenceOptions(Fixed(3)))
    assert not a.success and a.status == "max_iterations" and a.iterations == 3 and a.step_norms[-1] < 1e-3
    assert all(np.array_equal(x.pack(), y.pack()) for x, y in zip(a.problem.nodes, b.problem.nodes, strict=True))
    far = _shaken(win, rng)
    c = ReferenceGN().solve(far, ReferenceOptions(Converged(0.0, 0.0, 2, True, 1e-12)))
    d = ReferenceGN().solve(far, ReferenceOptions(Fixed(1)))
    assert not c.success and c.step_norms[-1] >= 1e-12
    assert all(np.array_equal(x.pack(), y.pack()) for x, y in zip(c.problem.nodes, d.problem.nodes, strict=True))


def _world_transition_ad(m: int) -> ca.Function:
    """
    The world-frame residual Log(X_{j+1} f(X_j)^{-1}), a test-local mistake (docs/contact_aided_mhe.md, Why the
    residuals are written in the body frame).
    """
    xb0, xb1 = ca.SX.sym("xb0", 21 + 3 * m), ca.SX.sym("xb1", 21 + 3 * m)
    d0, d1 = ca.SX.sym("d0", 15 + 3 * m), ca.SX.sym("d1", 15 + 3 * m)
    a, w, dt = ca.SX.sym("a", 3), ca.SX.sym("w", 3), ca.SX.sym("dt")
    x0, x1 = hsym.boxplus(hsym.unpack(xb0, m), d0), hsym.boxplus(hsym.unpack(xb1, m), d1)
    F = hsym.propagate(x0, a, w, dt)
    R, cols = csek3.compose(x1.R_WB, x1.cols, *csek3.inverse(F.R_WB, F.cols))
    e = ca.vertcat(csek3.log(R, cols), x1.b_w - x0.b_w, x1.b_a - x0.b_a)
    return ca.Function("world", [xb0, xb1, d0, d1, a, w, dt], [ca.jacobian(e, d0), ca.jacobian(e, d1)])


def _leaks_at_a_window_solution(offset: bool) -> tuple[float, float]:
    r"""
    Returns |A_r U| of the window's residuals, and of the world-frame residual, each relative to its Jacobian, at a
    window solution of noisy data.
    """
    win = window_at(make_hartley(steps=40, seed=11, offset=offset), 5, 40)
    blocks = [b for b in win.linearize() if b.kind != "arrival"]
    A_r, _ = stack(blocks, win.tangent_dims)
    leak = float(np.max(np.abs(A_r @ win.unobservable_directions())) / np.max(np.abs(A_r)))
    worst = 0.0
    for j, t in enumerate(win.trans):
        pj, pj1 = hf.restrict(win.nodes[j], t.legs), hf.restrict(win.nodes[j + 1], t.legs)
        m = len(t.legs)
        z = np.zeros(15 + 3 * m)
        J0, J1 = (np.array(v) for v in _world_transition_ad(m)(pj.pack(), pj1.pack(), z, z, t.a, t.w, t.dt))
        worst = larger(worst, np.max(np.abs(t.W @ (J0 + J1) @ hs.U_matrix(m))) / np.max(np.abs(t.W @ J1)))
    return leak, worst


@pytest.mark.parametrize("offset", [False, True])
def test_the_residuals_keep_the_unobservable_directions_at_window_solutions(offset):
    r"""
    The first nullspace test: at window solutions of noisy data |A_r U| is at rounding; the world-frame residual leaks,
    and more far from the origin.
    """
    leak, world = _leaks_at_a_window_solution(offset)
    assert_cmp(f"nullspace.hartley.first.offset_{offset}", leak, 1e-12, note="|A_r U| / max |A_r| at a window solution")
    assert world > 1e3 * leak
    assert _leaks_at_a_window_solution(True)[1] > _leaks_at_a_window_solution(False)[1]


@dataclass(frozen=True)
class MinimumNormOptions:
    """
    The test's solver: its number of steps, and whether to re-anchor the arrival at every step (W_0 unchanged).
    """

    steps: int = 3
    reanchor: bool = False


class MinimumNorm:
    r"""
    Minimum-norm Gauss-Newton steps, for a window whose \Lambda is singular along U.
    """

    def solve(self, problem, options: MinimumNormOptions) -> Solution:
        for _ in range(options.steps):
            A, e = stack(problem.linearize(), problem.tangent_dims)
            delta = np.linalg.lstsq(A, -e, rcond=None)[0]
            problem = problem.retract(np.split(delta, np.cumsum(problem.tangent_dims)[:-1]))
            if options.reanchor:
                e0, _ = hf.arrival_residual(problem.arrival, problem.nodes[0])
                a = problem.arrival
                problem = replace(problem, arrival=SqrtArrival(problem.nodes[0], a.W0, a.S0, e0))
        return Solution(problem, "ok", True, options.steps, None, np.eye(1), "final", 0.0)


def _yaw_leaks(reanchor: bool = False, steps: int = 160) -> list[float]:
    r"""
    The second nullspace test: a prior with the unobservable directions projected out of P_0^{-1} (without inverting
    it), many slides at N = 4, and after each solve |A u_\psi| / max |A| for the whole window, the arrival included.
    """
    log = make_hartley(steps=steps, seed=12, pattern="walk")
    U0 = hs.U_matrix(0)
    W = whitener(log.P0)
    Lam = W.T @ W
    M0 = W @ (np.eye(15) - U0 @ np.linalg.solve(U0.T @ Lam @ U0, U0.T @ Lam))
    est = hartley_inmhe(WindowSettings(4), RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics, MinimumNorm(),
                        MinimumNormOptions(reanchor=reanchor))
    est.start(log.x0, log.P0)
    est.window = replace(est.window, arrival=SqrtArrival(log.x0, M0, np.arange(15), np.zeros(15)))
    out = []
    for k in range(log.inputs.steps):
        est.step(log.inputs.step(k, 0))
        A, _ = stack(est.window.linearize(), est.window.tangent_dims)
        u_psi = est.window.unobservable_directions()[:, 0]
        out.append(float(np.max(np.abs(A @ u_psi)) / np.max(np.abs(A))))
    return out


def test_the_arrival_at_its_anchor_gives_no_yaw_information_slide_after_slide():
    """
    With the Jacobian at the anchor the window's yaw information stays at rounding (docs/contact_aided_mhe.md).
    Re-anchoring at every iteration with W_0 unchanged is no leak: the directions are constant in the left increments.
    """
    assert_cmp("nullspace.hartley.second.anchor", float(np.max(_yaw_leaks())), 1e-14,
               note="|A u_psi| / max |A|, all slides")
    assert np.max(_yaw_leaks(reanchor=True, steps=60)) < 1e-13


def _nees(log, N: int = 3, burn: int = 40) -> float:
    total, dof = 0.0, 0
    for k, est, _ in run(log, N):
        if k >= burn:
            x, P = est.newest()
            e = hs.observable_error(log.truth[k], x)
            J = hs.observable_jacobian(x)
            total += e @ np.linalg.solve(J @ P @ J.T, e)
            dof += len(e)
    return total / dof


def test_the_window_is_consistent_on_two_contacts():
    logs = [make_hartley(steps=160, seed=s, layout="biped", stale_rate=0.02, pattern="four") for s in range(4)]
    value = float(np.mean([_nees(log) for log in logs]))
    assert_cmp("biped.inmhe.nees_per_dof", value, 1.3, note="N = 3, 4 seeds; measured, not tuned")
    assert_cmp("biped.inmhe.nees_per_dof_low", value, 0.7, ">=", note="likewise")


def test_the_estimator_is_consistent_and_a_wrong_covariance_is_caught():
    logs = [make_hartley(steps=160, seed=s, stale_rate=0.02, dropouts=1) for s in range(4)]
    assert 0.8 <= np.mean([_nees(log) for log in logs]) <= 1.25
    scaled = [replace(log, inputs=replace(log.inputs, J=log.inputs.J * np.sqrt(log.inputs.dt))) for log in logs]
    assert np.mean([_nees(log) for log in scaled]) > 2.0


def test_a_wandering_solve_keeps_the_state_after_the_first_step():
    r"""
    A wide attitude prior and a start 2 rad off: Gauss-Newton wanders on these windows, and a window that kept its last
    iterate would give its arrival that iterate for good. With the state after the first step, as a filter has, the
    solves that fail are reported and the estimate recovers.
    """
    log = make_hartley(steps=800, seed=7, offset=False, pattern="trot", stale_rate=0.02)
    std = np.sqrt(np.diag(log.P0)).copy()
    std[:3] = 1.0
    start = replace(log.x0, R_WB=so3.exp(np.array([2.0, 0.0, 0.0])) @ log.truth[0].R_WB)
    est = inmhe(log, 10)
    est.start(start, np.diag(std**2))
    reports = [est.step(log.inputs.step(k, 0)) for k in range(121)]
    assert 0 < sum(not r.success for r in reports) < 40 and reports[-1].success
    up_hat, up_true = est.window.nodes[-1].R_WB.T @ hs.G_HAT, log.truth[120].R_WB.T @ hs.G_HAT
    assert np.degrees(np.arctan2(np.linalg.norm(np.cross(up_hat, up_true)), up_hat @ up_true)) < 5.0


def test_a_window_refuses_events_its_state_cannot_have():
    log = make_hartley(steps=4, seed=3, pattern="four")
    est = inmhe(log, 3)
    est.start(log.x0, log.P0)
    est.step(log.inputs.step(0, 0))
    win = hw.append(est.window, log.inputs.step(1, 0).interval, log.inputs.y[1], log.inputs.J[1], [0], [], [], log.imu,
                    log.slip,
                    log.kinematics)
    win = hw.append(win, log.inputs.step(2, 0).interval, log.inputs.y[2], log.inputs.J[2], [1], [0], [], log.imu,
                    log.slip, log.kinematics)
    s = log.inputs.step(3, 0)

    def append(correct, remove, add):
        return hw.append(win, s.interval, s.sample.y, s.sample.J, correct, remove, add, log.imu, log.slip,
                         log.kinematics)

    assert append([1], [], []).nodes[-1].legs == win.nodes[-1].legs
    with pytest.raises(ValueError, match="contact 0 is removed but not in the state"):
        append([], [0], [])
    with pytest.raises(ValueError, match="contact 0 is corrected but does not stay"):
        append([0], [], [])
    with pytest.raises(ValueError, match="contact 1 is corrected but does not stay"):
        append([1], [1], [])
    with pytest.raises(ValueError, match="contact 1 is added but stays"):
        append([], [], [1])
    for events in (([9], [], []), ([], [9], []), ([], [], [9])):
        with pytest.raises(ValueError, match="contact 9 is outside the robot's 4 contacts"):
            append(*events)


def test_the_n0_match_with_an_observers_slip_scale(rng):
    """
    Each interval's slip scale per contact (the front end's, data/frontend.py) enters the filter's Q_k and the
    window's frozen whitener the same way, by robot contact: the N = 0 match holds with scales from 1 to 1000, and the
    scales change the estimate.
    """
    log = stale_at_touchdowns(make_hartley(steps=300, seed=2, pattern="walk", dropouts=2, flags=2, stale_rate=0.03), 3)
    inp = log.inputs
    scale = np.exp(rng.uniform(0.0, np.log(1000.0), size=(inp.steps - 1, len(inp.contacts))))
    scaled = replace(log, inputs=replace(inp, slip_scale=scale))
    worst = against_the_filter(scaled)
    _record("n0.slip_scale", worst)
    ends = []
    for case in (log, scaled):
        f = inekf(case)
        f.start(case.x0, case.P0)
        for k in range(case.inputs.steps):
            f.step(case.inputs.step(k, 0))
        ends.append(f.newest()[0].pack())
    assert np.max(np.abs(ends[0] - ends[1])) > 1e-6
