r"""
The sessions' own lines: what they refuse and when, the world frame they hand back, and a window the kernel holds and
gives back. Then how the module is loaded, once per process.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from comparisons import larger
from legged_estimation.estimators.bloesch_mhe import bloesch_mhe
from legged_estimation.estimators.gn_session import BloeschSession, HartleySession
from legged_estimation.estimators.hartley_inmhe import hartley_inmhe
from legged_estimation.estimators.moving_horizon import WindowSettings
from legged_estimation.inference.gn import hartley_arrays, hartley_kernel
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions
from legged_estimation.inference.window_metric import distance, reference_metric
from legged_estimation.models.hartley import state as hs
from legged_estimation.problems.hartley.window import window_from_arrays
from legged_estimation.simulation.bloesch import make_synthetic
from legged_estimation.simulation.hartley import make_hartley
from settings import RECENTRE_RADIUS_M
from window_logs import BLOESCH, HARTLEY, hartley_windows, sample

pytestmark = pytest.mark.gn


def _session(log, radius=RECENTRE_RADIUS_M):
    return HartleySession(WindowSettings(3), radius, log.imu, log.slip, log.kinematics, HARTLEY)


def test_settings_and_priors_are_refused_when_given():
    log = make_hartley(steps=4, seed=3, dt=5e-3, pattern="four")
    with pytest.raises(ValueError, match="horizon must not be negative"):
        HartleySession(WindowSettings(-1), RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics, HARTLEY)
    session = _session(log)
    with pytest.raises(ValueError, match="P0 has shape"):
        session.start(log.x0, np.eye(3))
    with pytest.raises(ValueError, match="the prior holds contacts"):
        session.start(hs.State(np.eye(3), np.zeros(3), np.zeros(3), np.zeros((1, 3)), (0,), np.zeros(3), np.zeros(3)),
                      np.eye(18))
    bloesch = make_synthetic(steps=4, seed=3)
    other = BloeschSession(WindowSettings(1), bloesch.imu, bloesch.slip, bloesch.kinematics, BLOESCH)
    with pytest.raises(ValueError, match="P0 has shape"):
        other.start(bloesch.x0, np.eye(3))
    with pytest.raises(ValueError, match="use flags name"):
        other.start(bloesch.x0, bloesch.P0)
        step = bloesch.inputs.step(0, 0)
        other.step(replace(step, sample=replace(step.sample, kin_use=np.zeros(1, dtype=bool))))


def _both(family: str):
    if family == "hartley":
        log = make_hartley(steps=8, seed=3, dt=5e-3, pattern="four")
        return log, _session(log), hartley_inmhe(WindowSettings(3), RECENTRE_RADIUS_M, log.imu, log.slip,
                                                 log.kinematics, ReferenceGN(), ReferenceOptions(HARTLEY), "current")
    log = make_synthetic(steps=8, seed=3)
    return log, BloeschSession(WindowSettings(3), log.imu, log.slip, log.kinematics, BLOESCH), bloesch_mhe(
        WindowSettings(3), log.imu, log.slip, log.kinematics, ReferenceGN(),
        ReferenceOptions(BLOESCH))


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
@pytest.mark.parametrize("damage", ["nan", "negative"])
def test_a_prior_that_is_not_positive_definite_is_refused_where_the_python_refuses_it(family, damage):
    log, session, python = _both(family)
    P0 = np.array(log.P0)
    P0[0, 0] = np.nan if damage == "nan" else -1.0
    refusal = ValueError if damage == "nan" else np.linalg.LinAlgError  # from the triangular solve, or from Cholesky
    with pytest.raises(refusal):
        python.start(log.x0, P0)
    with pytest.raises(refusal):
        session.start(log.x0, P0)


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_mean_that_is_not_finite_is_refused_when_it_is_given(family):
    log, session, _ = _both(family)
    x0 = replace(log.x0, v=np.full(3, np.nan))
    with pytest.raises(ValueError, match="mean is not finite"):
        session.start(x0, log.P0)


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_session_that_holds_no_prior_says_so(family):
    log, session, python = _both(family)
    for run in (session, python):
        with pytest.raises(ValueError, match="no prior: start the estimator first"):
            run.step(log.inputs.step(0, 0))
        with pytest.raises(ValueError, match="no prior: start the estimator first"):
            run.step(log.inputs.step(1, 0))
        with pytest.raises(ValueError, match="no prior: start the estimator first"):
            run.working()


@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_a_refused_prior_leaves_no_window_behind(family):
    """
    A step after a refused prior, as after a refused restart, is a refusal and not a step on what was there, on each
    engine; nor does the state read as though the window had gone back to the origin.
    """
    log, session, python = _both(family)
    P0 = np.array(log.P0)
    P0[0, 0] = -1.0
    for run in (session, python):
        with pytest.raises(np.linalg.LinAlgError):
            run.start(log.x0, P0)
        for k in range(2):
            with pytest.raises(ValueError, match="no prior: start the estimator first"):
                run.step(log.inputs.step(k, 0))
        run.start(log.x0, log.P0)
        assert run.step(log.inputs.step(0, 0)).success
        assert run.step(log.inputs.step(1, 0)).success
        with pytest.raises(np.linalg.LinAlgError):
            run.start(log.x0, P0)
        with pytest.raises(ValueError, match="no prior: start the estimator first"):
            run.step(log.inputs.step(2, 0))
        with pytest.raises(ValueError, match="no prior: start the estimator first"):
            run.working()
        run.start(log.x0, log.P0)
        assert run.step(log.inputs.step(0, 0)).success


def test_before_its_first_sample_a_session_holds_the_prior():
    log, session, python = _both("hartley")
    session.start(log.x0, log.P0)
    python.start(log.x0, log.P0)
    x, P, origin = session.working()
    x_p, P_p, origin_p = python.working()
    assert np.array_equal(x.pack(), log.x0.pack()) and np.array_equal(P, log.P0) and not np.any(origin)
    world, P_world = session.newest()
    assert np.array_equal(world.pack(), log.x0.pack()) and np.array_equal(P_world, log.P0)
    moved_back, P_back = python.newest()
    assert np.max(np.abs(moved_back.pack() - log.x0.pack())) < 1e-12
    assert np.max(np.abs(P_back - log.P0)) < 1e-9 * np.max(np.abs(log.P0))
    log, session, _ = _both("bloesch")
    session.start(log.x0, log.P0)
    assert np.array_equal(session.newest()[0].pack(), log.x0.pack())
    assert np.max(np.abs(session.newest()[1] - log.P0)) < 1e-12 * np.max(np.abs(log.P0))


def test_the_world_frame_is_the_working_frame_moved_back():
    log = make_hartley(steps=120, seed=3, dt=5e-3, pattern="walk")
    session = _session(log, radius=0.2)
    session.start(log.x0, log.P0)
    for k in range(log.inputs.steps):
        session.step(log.inputs.step(k, 0))
    x, P, origin = session.working()
    assert np.any(origin)
    world, P_world = session.newest()
    assert np.array_equal(world.p, x.p + origin)
    T = hs.adjoint_translation(origin, x.m)
    assert np.array_equal(P_world, T @ P @ T.T)
    bloesch = make_synthetic(steps=5, seed=3)
    other = BloeschSession(WindowSettings(2), bloesch.imu, bloesch.slip, bloesch.kinematics, BLOESCH)
    other.start(bloesch.x0, bloesch.P0)
    for k in range(bloesch.inputs.steps):
        other.step(bloesch.inputs.step(k, 0))
    x, P, origin = other.working()
    assert not np.any(origin)
    world, P_world = other.newest()
    assert np.array_equal(world.pack(), x.pack()) and np.array_equal(P_world, P)


def test_a_window_the_kernel_holds_comes_back_as_it_went_in():
    """
    What the numerics tests export for the Python to check: the states, the whiteners and the measurements bit for bit;
    the arrival through its map to body-frame coordinates and back.
    """
    worst, fixed_points = 0.0, 0.0
    for window in sample(hartley_windows()[0], 40):
        a = window.to_arrays()
        kernel = hartley_kernel(window, HARTLEY)
        b = hartley_arrays(kernel)
        for z, zb in zip(a.states, b.states, strict=True):
            assert np.array_equal(np.asarray(z, dtype=float), zb)
        assert [tuple(x) for x in a.legs] == b.legs
        assert np.array_equal(a.c0, b.c0) and np.array_equal(np.asarray(a.S0), b.S0)
        for (acc, w, dt), (acc_b, w_b, dt_b) in zip(a.imu, b.imu, strict=True):
            assert np.array_equal(acc, acc_b) and np.array_equal(w, w_b) and dt == dt_b
        for W, W_b in zip(a.W_kinematic, b.W_kinematic, strict=True):
            nothing = W is None or np.size(W) == 0
            assert nothing == (W_b is None) and (nothing or np.array_equal(W, W_b))
        worst = larger(worst, np.max(np.abs(a.W0 - b.W0)) / np.max(np.abs(a.W0)))
        theirs = ReferenceGN().solve(window, ReferenceOptions(HARTLEY)).problem
        ours = ReferenceGN().solve(window_from_arrays(b), ReferenceOptions(HARTLEY)).problem
        fixed_points = larger(fixed_points, distance(ours, theirs, reference_metric(theirs.normalized())))
    assert worst < 5e-14 and fixed_points < 1e-7


def test_the_module_is_claimed_and_checked_once_for_the_process(monkeypatch):
    """
    What a process maps is read before and after the load, the first time: a window at a time comes through here.
    """
    from legged_estimation.inference.native import gn as native

    calls = []
    native.load_gn.cache_clear()
    monkeypatch.setattr(native, "claim", lambda name: calls.append(("claim", name)))
    monkeypatch.setattr(native, "check_mapped", lambda name: calls.append(("check", name)))
    module = native.load_gn()
    assert calls == [("claim", "gn"), ("check", "gn"), ("check", "gn")]
    assert native.load_gn() is module and len(calls) == 3


def test_a_module_built_from_another_tree_is_refused_on_any_run(monkeypatch):
    from legged_estimation.inference.native import gn as native

    native.load_gn.cache_clear()
    monkeypatch.setattr(native, "cpp_tree_digest", lambda: "0" * 64)
    with pytest.raises(RuntimeError, match="built from another tree"):
        native.load_gn()

