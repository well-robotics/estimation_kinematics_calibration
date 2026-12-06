r"""
Changing the robot changes no estimator: the two filters run unchanged on a biped (m = 2, synthetic logs of each model,
their NEES and NIS measured and recorded, never tuned), on B1 read with its contacts in another order (every field of
the run equals the original order's, contacts permuted), and from the frame origin (mapped back by the start transform
when the run is stored, every field equal to the frame truth_at_start's). A recording without a truth runs in its own
frame and is not scored.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from comparisons import state_error
from contact_order import PERMUTED, worst_field_difference
from legged_estimation.data.dataset import load_estimation
from legged_estimation.estimators.bloesch_ekf import BloeschEKF, EkfSettings
from legged_estimation.estimators.hartley_inekf import HartleyInEKF, InekfSettings
from legged_estimation.models.bloesch import state as bstate
from legged_estimation.models.hartley import state as hstate
from legged_estimation.pipeline import (build_inputs, ekf_prior, hartley_prior, initial_state, load_recording,
                                        make_run, run_config, run_estimator, score, start_transform)
from legged_estimation.simulation.bloesch import make_synthetic
from legged_estimation.simulation.hartley import make_hartley
from settings import RECENTRE_RADIUS_M
from bounds import assert_cmp

STEPS_B1 = 4000


def _nees_nis(observable, steps_run, stance) -> tuple[float, float]:
    nees, dof, nis, nis_dof = 0.0, 0, 0.0, 0
    for k, report, (e, J, P) in steps_run:
        if k < 60:
            continue
        nees += e @ np.linalg.solve(J @ P @ J.T, e)
        dof += len(e)
        for i in range(report.nu.shape[0]):
            if stance[k - 1, i] and not np.isnan(report.nu[i, 0]):
                nis += report.nu[i] @ np.linalg.solve(report.S[i], report.nu[i])
                nis_dof += 3
    return nees / dof, nis / nis_dof


# NEES and NIS per degree of freedom on the biped's logs, both sides: the windows' band on the same logs
# (tests/problems/test_bloesch_window.py, test_hartley_window.py); measured 0.90 to 1.14 at M7
BAND = (0.7, 1.3)


def _in_band(key: str, nees: float, nis: float, note: str) -> None:
    for name, value in (("nees", nees), ("nis", nis)):
        assert_cmp(f"{key}.{name}_per_dof", float(value), BAND[1], note=note)
        assert_cmp(f"{key}.{name}_per_dof_low", float(value), BAND[0], ">=", note=note)


def test_bloesch_ekf_on_a_biped():
    rows = []
    for seed in range(4):
        log = make_synthetic(steps=400, seed=seed, layout="biped")
        inp = log.inputs
        f = BloeschEKF(EkfSettings(log.imu, log.slip, log.kinematics))
        f.start(log.x0, log.P0)

        def run(f=f, inp=inp, log=log):
            for k in range(inp.steps):
                report = f.step(inp.step(k, 0))
                x, P = f.newest()
                yield k, report, (bstate.observable_error(log.truth[k], x), bstate.observable_jacobian(x), P)

        rows.append(_nees_nis(None, run(), inp.stance))
    nees, nis = np.mean(rows, axis=0)
    _in_band("biped.ekf_constrained", nees, nis, "measured, not tuned; 4 seeds")


def test_hartley_inekf_on_a_biped():
    rows = []
    for seed in range(4):
        log = make_hartley(steps=400, seed=seed, layout="biped", stale_rate=0.02)
        inp = log.inputs
        f = HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics))
        f.start(log.x0, log.P0)

        def run(f=f, inp=inp, log=log):
            for k in range(inp.steps):
                report = f.step(inp.step(k, 0))
                yield k, report, (hstate.observable_error(log.truth[k], f.x), hstate.observable_jacobian(f.x), f.P)

        rows.append(_nees_nis(None, run(), inp.stance))
    nees, nis = np.mean(rows, axis=0)
    _in_band("biped.inekf", nees, nis, "measured, not tuned; 4 seeds")


def test_hartley_inekf_with_both_biped_contacts_down():
    r"""
    The biped's trot alternates single support; here both contacts stay down except for dropouts, so a step corrects two
    contacts, and one contact is removed and added again while the other is corrected.
    """
    rows, both = [], 0
    for seed in range(4):
        log = make_hartley(steps=400, seed=seed, layout="biped", pattern="four", dropouts=3, stale_rate=0.02)
        inp = log.inputs
        f = HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics))
        f.start(log.x0, log.P0)

        def run(f=f, inp=inp, log=log):
            nonlocal both
            for k in range(inp.steps):
                report = f.step(inp.step(k, 0))
                both += int((~np.isnan(report.nu[:, 0])).sum() == 2)
                yield k, report, (hstate.observable_error(log.truth[k], f.x), hstate.observable_jacobian(f.x), f.P)

        rows.append(_nees_nis(None, run(), inp.stance))
    assert both > 100
    nees, nis = np.mean(rows, axis=0)
    _in_band("biped.inekf_double_support", nees, nis, f"measured, not tuned; {both} steps correct both")


def _runs(recording, frame: str = "truth_at_start"):
    _, inputs = build_inputs(recording)
    values, other = load_estimation("b1", "bloesch"), load_estimation("b1", "hartley")
    k0, x0, P_base = initial_state(recording, inputs, values.prior, frame)
    k1 = k0 + STEPS_B1
    world = start_transform(recording, k0) if frame == "origin" else None
    ekf = BloeschEKF(EkfSettings(values.imu, values.slip, values.kinematics))
    r_ekf = run_estimator(ekf, inputs, x0, ekf_prior(P_base, values.prior, inputs.y[k0]), k0, k1, world)
    settings = InekfSettings(RECENTRE_RADIUS_M, other.imu, other.slip, other.kinematics)
    r_in = run_estimator(HartleyInEKF(settings), inputs, *hartley_prior(x0, P_base), k0, k1, world)
    return k0, r_ekf, r_in


@pytest.mark.b1
def test_permuted_contacts_permute_the_estimates(b1_recording):
    robot = b1_recording.sensors.robot
    order = PERMUTED
    perm = [robot.contact_names.index(n) for n in order]
    _, base_ekf, base_in = _runs(b1_recording)
    _, ekf, inekf = _runs(load_recording("b1", robot.with_contacts(order)))
    for name, ours, ref in (("ekf", ekf, base_ekf), ("inekf", inekf, base_in)):
        assert_cmp(f"permuted_contacts.{name}.every_field", worst_field_difference(ours, ref, perm), 1e-9,
                   note=f"{STEPS_B1} steps, order {order}; states by max(1, |b|), covariances at the correlation scale")


@pytest.mark.b1
def test_the_frame_origin_maps_onto_the_world(b1_recording):
    _, base_ekf, base_in = _runs(b1_recording)
    _, ekf, inekf = _runs(b1_recording, "origin")
    identity = list(range(4))
    for name, ours, ref in (("ekf", ekf, base_ekf), ("inekf", inekf, base_in)):
        assert_cmp(f"origin_frame.{name}.every_field", worst_field_difference(ours, ref, identity), 1e-9,
                   note=f"{STEPS_B1} steps; states by max(1, |b|), covariances at the correlation scale")


@pytest.mark.b1
@pytest.mark.parametrize("estimator", ["bloesch_ekf", "hartley_inekf"])
def test_a_recording_without_a_truth_runs_in_its_own_frame(b1_recording, estimator):
    """
    On a robot there is no truth: a run in the frame origin starts at the origin with zero yaw, stays in that frame and
    is not scored. The same run with the truth is mapped to the world by the start transform.
    """
    config = make_run("here", "x", "b1", estimator, "none", "origin")
    no_truth = replace(b1_recording, truth=None)
    _, inputs = build_inputs(no_truth)
    k0, x0, _ = initial_state(no_truth, inputs, load_estimation("b1", "hartley").prior, "origin")
    assert np.array_equal(x0.p, np.zeros(3)) and abs(np.arctan2(x0.R_WB[1, 0], x0.R_WB[0, 0])) < 1e-15
    own, _, inputs = run_config(config, no_truth, k1=k0 + 200)
    assert np.max(np.abs(own.p[0][:2])) < 0.05 and len(own.p) == 201
    with pytest.raises(ValueError, match="no truth"):
        score(own, no_truth, inputs)
    mapped, _, _ = run_config(config, b1_recording, k1=k0 + 200)
    R_z, t = start_transform(b1_recording, k0)
    assert state_error(mapped.p, own.p @ R_z.T + t) <= 1e-9
    assert state_error(mapped.R, R_z @ own.R) <= 1e-12
    assert state_error(mapped.v, own.v @ R_z.T) <= 1e-12
    assert not np.array_equal(mapped.p, own.p)
