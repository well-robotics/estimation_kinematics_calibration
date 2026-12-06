r"""
The invariant EKF against the official C++ code (RossHartley/invariant-ekf devel 016df59, RightInvariant), whose
output on a synthetic log is tests/golden/official_inekf.npz (tests/golden/PROVENANCE.md). The official code shares no
code or derivation with this repository; the file pins every density's block, the frames, the order of correct,
remove and add, and the official process noise (OfficialInEKF, the one place it is computed).

First the file's inputs are this repository's generator's (make_hartley with dropouts, one-sample flags and stale
samples), and its contact events this repository's rule's; then the filter with the official process noise follows
the official states, contact columns and covariances to the rounding of the two codes (CAEKF's tolerances).
"""

from __future__ import annotations

import numpy as np
import pytest

from legged_estimation.estimators.hartley_inekf import HartleyInEKF, InekfSettings
from legged_estimation.inference.kalman import predict_covariance
from legged_estimation.models.hartley.process import Q_c, propagate, world_transition
from legged_estimation.models.hartley.state import (State, T_matrix, base_index, foot, relative_transition,
                                                    to_relative)
from legged_estimation.models.sensors import Interval, contact_events, kinematic_covariance
from legged_estimation.paths import REPO_ROOT
from legged_estimation.simulation.hartley import make_hartley
from settings import RECENTRE_RADIUS_M


class OfficialInEKF(HartleyInEKF):
    r"""
    The filter with the official code's process noise in place of the exact one: \Phi_k T_k Q_c T_k^\top \Phi_k^\top dt
    with T_k at the posterior, all the noise of the step injected at its start (rank 12 + 3m of 15 + 3m).
    """

    def predict(self, interval: Interval) -> None:
        s, x = self.settings, self.x
        x_next = propagate(x, interval.a, interval.w, interval.dt)
        Phi, _ = world_transition(x, x_next, interval.w - x.b_w, interval.a - x.b_a, interval.dt, s.imu, s.slip)
        T = T_matrix(x)
        Q = Phi @ T @ Q_c(s.imu, s.slip, x.m) @ T.T @ Phi.T * interval.dt
        self.x = x_next
        self._Pr = predict_covariance(self._Pr, relative_transition(Phi, x.m), to_relative(Q, x.m))


@pytest.fixture(scope="module")
def golden():
    return dict(np.load(REPO_ROOT / "tests" / "golden" / "official_inekf.npz"))


@pytest.fixture(scope="module")
def log():
    return make_hartley(steps=200, seed=2, pattern="trot", dropouts=2, flags=2, stale_rate=0.03)


def test_the_inputs_are_this_generators(golden, log, locked_environment):
    """
    The generator gives the golden inputs: bit for bit in the locked environment; elsewhere (another BLAS
    or CPU: 6.8e-15 and 7.5e-15 relative in a and y under PyPI's numpy) to 1e-13 of their largest entry.
    """
    inp = log.inputs
    assert float(golden["dt"]) == inp.dt
    exact = locked_environment
    for f in ("a", "w", "y"):
        mine, theirs = getattr(inp, f), golden[f]
        if exact:
            assert np.array_equal(theirs, mine), f
        else:
            assert mine.shape == theirs.shape and np.abs(mine - theirs).max() <= 1e-13 * np.abs(theirs).max(), f
    R = np.stack([[kinematic_covariance(inp.J[k][[i]], log.kinematics) for i in range(4)] for k in range(inp.steps)])
    assert np.abs(R - golden["R_meas"]).max() <= 1e-15 * np.abs(golden["R_meas"]).max()
    ev = contact_events(inp.contact, inp.joint_stale, 0)
    for f in ("correct", "remove", "add"):
        assert np.array_equal(getattr(ev, f), golden[f]), f
    x0 = State(R_WB=golden["R0"], v=golden["v0"], p=golden["p0"], feet=np.zeros((0, 3)), legs=(), b_w=golden["b_w0"],
               b_a=golden["b_a0"])
    assert np.array_equal(x0.pack(), log.x0.pack()) and np.array_equal(golden["P0"], log.P0)
    for name in ("sigma2_a", "sigma2_w", "sigma2_ba", "sigma2_bw"):
        assert np.array_equal(golden[name], getattr(log.imu, name)), name
    assert np.array_equal(golden["slip_stance"], log.slip.stance)


def test_the_official_filter_on_a_short_log(golden, log):
    inp = log.inputs
    f = OfficialInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    for k in range(inp.steps):
        f.step(inp.step(k, 0))
        x, P = f.x, f.P
        assert np.max(np.abs(x.R_WB - golden["R"][k])) < 1e-11 and np.max(np.abs(x.v - golden["v"][k])) < 1e-10, k
        assert np.max(np.abs(x.p - golden["p"][k])) < 1e-10 and np.max(np.abs(x.theta - golden["theta"][k])) < 1e-11, k
        for leg in range(4):
            assert (golden["columns"][k, leg] >= 0) == (leg in x.legs), (k, leg)
            if leg in x.legs:
                c = x.column(leg)
                assert c == golden["columns"][k, leg], (k, leg)
                assert np.max(np.abs(x.feet[c] - golden["feet"][k, leg])) < 1e-10, (k, leg)
                d = np.diag(P)[foot(c)]
                assert np.max(np.abs(d - golden["P_feet"][k, leg])) <= 1e-9 * np.max(d), (k, leg)
        if k % 10 == 0:
            base = base_index(x.m)
            ref = golden["P_base_every_10"][k // 10]
            scale = np.sqrt(np.outer(np.diag(ref), np.diag(ref)))
            assert np.max(np.abs(P[np.ix_(base, base)] - ref) / scale) < 1e-9, k
