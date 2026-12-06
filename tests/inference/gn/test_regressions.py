r"""
Regression tests for the C++ Gauss-Newton kernel, its nanobind bindings, and the session wrappers: atomic rollback on
kBadNoise and kUndetermined, SO(3) log guards, Bloesch pitch singularity, and constructor / debug validation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from legged_estimation.estimators.gn_session import BloeschSession, HartleySession
from legged_estimation.estimators.moving_horizon import WindowSettings
from legged_estimation.inference.gn import kernel_module, policy_fields
from legged_estimation.inference.policies import BloeschGN, Converged
from legged_estimation.lie import so3
from legged_estimation.models.bloesch import state as bstate
from legged_estimation.models.hartley import state as hstate
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, Sample, SlipNoise, StepInputs
from legged_estimation.problems.elimination import UndeterminedNode

pytestmark = pytest.mark.gn

HARTLEY_POLICY = policy_fields(Converged(1e-10, 1e-6, 10, True, 1e-3))
BLOESCH_POLICY = policy_fields(BloeschGN(1e-10, 1e-6, 10, 1e-3, 0.5, 1e-4, 10))


def test_so3_log_and_gamma_guards():
    debug = kernel_module().debug
    ok, _ = debug.so3_log(np.eye(3) / 3.0)
    assert ok is False
    ok_inf, _ = debug.so3_log(np.full((3, 3), np.inf))
    assert ok_inf is False
    for bad in (-1, 4):
        with pytest.raises(ValueError, match="0..3"):
            debug.so3_gamma(bad, np.zeros(3), 0.005)


def test_kernel_constructors_refuse_non_positive_noise_and_bad_policy():
    gn = kernel_module()
    with pytest.raises(ValueError, match="positive"):
        gn.HartleyKernel(2, 2, 30.0, [0.0, 1e-3, 1e-3], 1e-5, 1e-9, 1e-6, 1e-3, HARTLEY_POLICY)
    with pytest.raises(ValueError, match="positive"):
        gn.HartleyKernel(2, 2, np.nan, [1e-3, 1e-3, 1e-3], 1e-5, 1e-9, 1e-6, 1e-3, HARTLEY_POLICY)
    with pytest.raises(ValueError, match="positive"):
        gn.BloeschKernel(2, 2, [1e-3, 1e-3, 1e-3], 1e-5, 1e-6, 1e-9, [1e-3, -1.0, 1e-3], [1.0, 1.0, 1.0],
                         BLOESCH_POLICY)
    bad_policy = {**HARTLEY_POLICY, "tol": float("nan")}
    with pytest.raises(ValueError):
        gn.HartleyKernel(2, 2, 30.0, [1e-3, 1e-3, 1e-3], 1e-5, 1e-9, 1e-6, 1e-3, bad_policy)


def test_bloesch_start_refuses_vertical_pitch_singularity():
    gn = kernel_module()
    k = gn.BloeschKernel(2, 2, [1e-3, 1e-3, 1e-3], 1e-5, 1e-6, 1e-9, [1e-3, 1e-3, 1e-3], [1.0, 1.0, 1.0],
                         BLOESCH_POLICY)
    R = so3.exp(np.array([0.0, 0.5 * math.pi, 0.0]))
    x0 = bstate.State(p=np.zeros(3), v=np.zeros(3), R_WB=R, feet=np.zeros((2, 3)),
                      b_a=np.zeros(3), b_w=np.zeros(3)).pack()
    assert k.start(x0, 1e-2 * np.eye(21)) is False


def test_bloesch_set_transition_validates_before_mutating():
    gn = kernel_module()
    k = gn.BloeschKernel(2, 2, [1e-3, 1e-3, 1e-3], 1e-5, 1e-6, 1e-9, [1e-3, 1e-3, 1e-3], [1.0, 1.0, 1.0],
                         BLOESCH_POLICY)
    x0 = bstate.State(p=np.zeros(3), v=np.zeros(3), R_WB=np.eye(3), feet=np.zeros((2, 3)),
                      b_a=np.zeros(3), b_w=np.zeros(3)).pack()
    assert k.start(x0, 1e-2 * np.eye(21))
    k.set_window(2)
    k.set_node(0, x0)
    k.set_node(1, x0)
    k.set_transition(0, np.array([0.0, 0.0, 9.81]), np.zeros(3), 0.005, np.eye(21))
    before = k.transition_information(0).copy()
    with pytest.raises(ValueError):
        k.set_transition(0, np.array([0.0, 0.0, 9.81]), np.zeros(3), 0.005, np.zeros((21, 21)))
    assert np.array_equal(k.transition_information(0), before)


def test_hartley_rollback_on_undetermined_and_bad_noise_keeps_state_and_session_synced():
    gn = kernel_module()
    k = gn.HartleyKernel(1, 2, 30.0, [1e-3, 1e-3, 1e-3], 1e-5, 1e-9, 1e-6, 1e-3, HARTLEY_POLICY)
    x0_state = hstate.State(R_WB=np.eye(3), v=np.zeros(3), p=np.zeros(3), feet=np.zeros((0, 3)), legs=(),
                            b_w=np.zeros(3), b_a=np.zeros(3))
    assert k.start(x0_state.pack(), 1e-2 * np.eye(15))
    y = np.array([[0.0, 0.15, -0.4], [0.0, -0.15, -0.4]])
    R_y = 1e-4 * np.eye(6)
    res = k.step(None, None, 0.0, y, R_y, 0, 0, 0b11, None)
    assert res[0] == "solved" and k.nodes() == 1
    before_node = k.node(0)[0].copy()
    # Overflowing dt fails noise construction and must roll back cleanly, even repeatedly.
    for _ in range(5):
        r = k.step(np.array([0.0, 0.0, 9.81]), np.zeros(3), 1e200, y, R_y, 0b11, 0, 0, None)
        assert r[0] == "bad_noise"
        assert k.nodes() == 1 and np.array_equal(k.node(0)[0], before_node)
    # Zero arrival makes the first sweep singular (kUndetermined); repeated calls must never exceed capacity.
    anchor, legs, W0, S0, c0 = k.arrival()
    k.set_arrival(anchor, legs, np.zeros_like(W0), S0, np.zeros_like(c0))
    for _ in range(5):
        r = k.step(np.array([0.0, 0.0, 9.81]), np.zeros(3), 0.005, y, R_y, 0, 0, 0, None)
        assert r[0] == "undetermined"
        assert k.nodes() == 1 and np.array_equal(k.node(0)[0], before_node)

    # Session wrapper must not update in_state when a step fails.
    imu = ImuNoise(np.full(3, 1e-3), 1e-5, 1e-6, 1e-9)
    slip = SlipNoise(np.full(3, 1e-3), np.ones(3))
    kin = KinematicNoise(1e-6, np.full(3, 1e-5))
    sess = HartleySession(WindowSettings(1), 30.0, imu, slip, kin, Converged(1e-10, 1e-6, 10, True, 1e-3))
    sess.start(x0_state, 1e-2 * np.eye(15))
    J = np.zeros((2, 3, 6))
    sess.step(StepInputs(k=0, interval=None,
                         sample=Sample(y=y, J=J, contact=np.array([True, False]), fresh=True,
                                       kin_use=np.array([True, False]))))
    assert np.array_equal(sess.in_state, [True, False])
    anchor, legs, W0, S0, c0 = sess.kernel.arrival()
    sess.kernel.set_arrival(anchor, legs, np.zeros_like(W0), S0, np.zeros_like(c0))
    with pytest.raises(UndeterminedNode):
        sess.step(StepInputs(k=1, interval=Interval(a=np.array([0.0, 0.0, 9.81]), w=np.zeros(3), dt=0.005,
                                                    stance=np.array([False, True])),
                             sample=Sample(y=y, J=J, contact=np.array([False, True]), fresh=True,
                                           kin_use=np.array([False, True]))))
    assert np.array_equal(sess.in_state, [True, False])


def test_bloesch_rollback_on_undetermined_keeps_window_at_capacity():
    imu = ImuNoise(np.full(3, 1e-3), 1e-5, 1e-6, 1e-9)
    slip = SlipNoise(np.full(3, 1e-3), np.ones(3))
    kin = KinematicNoise(1e-6, np.full(3, 1e-5))
    sess = BloeschSession(WindowSettings(1), imu, slip, kin, BloeschGN(1e-10, 1e-6, 10, 1e-3, 0.5, 1e-4, 10))
    y = np.array([[0.0, 0.15, -0.4], [0.0, -0.15, -0.4]])
    sess.start(bstate.State(p=np.zeros(3), v=np.zeros(3), R_WB=np.eye(3), feet=y.copy(),
                            b_a=np.zeros(3), b_w=np.zeros(3)), 1e-2 * np.eye(21))
    J = np.zeros((2, 3, 6))
    sess.step(StepInputs(k=0, interval=None,
                         sample=Sample(y=y, J=J, contact=np.array([True, True]), fresh=True,
                                       kin_use=np.array([True, True]))))
    before = sess.kernel.node(0).copy()
    anchor, W0, c0 = sess.kernel.arrival()
    sess.kernel.set_arrival(anchor, np.zeros_like(W0), np.zeros_like(c0))
    for _ in range(5):
        with pytest.raises(UndeterminedNode):
            sess.step(StepInputs(k=1, interval=Interval(a=np.array([0.0, 0.0, 9.81]), w=np.zeros(3), dt=0.005,
                                                        stance=np.array([True, True])),
                                 sample=Sample(y=y, J=J, contact=np.array([True, True]), fresh=True,
                                               kin_use=np.array([False, False]))))
        assert sess.kernel.nodes() == 1 and np.array_equal(sess.kernel.node(0), before)
