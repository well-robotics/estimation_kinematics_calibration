r"""
The two filters on logs drawn from their own models (simulation/), where a right covariance gives

    NEES = e^\top (J P J^\top)^{-1} e \approx dim e,  NIS \approx 3 per contact in stance

and each deliberate mistake must leave its band (CAEKF tests/test_consistency.py and test_inekf.py): the kinematic
covariance scaled by dt, the OR contact rule, IMU densities halved (as measured on interpolated samples), the slip
density placed in W instead of B, the invariant filter's correction on the right, its contacts left out of T. Along a
run, the constrained EKF keeps F^* U(x_k^*) = U(x_{k+1}^*) except in the rows of a contact whose point moves, and H U =
0 at the points it uses; the invariant EKF keeps \Phi U = U and F_a U = U (H U = 0 is the model's,
tests/models/test_hartley.py). The Kalman update refuses an innovation covariance that is not positive definite, and the
kinematic noise of several contacts reaches both filters as one stacked covariance. The working frame changes nothing,
at any radius and any distance from the origin.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from legged_estimation.estimators import bloesch_ekf, hartley_inekf
from legged_estimation.estimators.bloesch_ekf import BloeschEKF, EkfSettings
from legged_estimation.estimators.hartley_inekf import HartleyInEKF, InekfSettings
from comparisons import covariance_error, covariance_rows_error, relative_error, state_error
from legged_estimation.inference.kalman import gain, joseph
from legged_estimation.lie import sek3, so3
from legged_estimation.models.bloesch import process as bprocess
from legged_estimation.models.bloesch import state as bstate
from legged_estimation.models.bloesch.measurement import H_matrix, h
from legged_estimation.models.hartley import measurement as hmeasurement
from legged_estimation.models.hartley import process as hprocess
from legged_estimation.models.hartley import state as hstate
from legged_estimation.models.sensors import KinematicNoise, contact_step, kinematic_covariance, stance_on_intervals
from legged_estimation.pipeline import ESTIMATE_FIELDS, run_estimator
from legged_estimation.simulation.bloesch import make_synthetic, make_walking
from legged_estimation.simulation.hartley import make_hartley
from settings import RECENTRE_RADIUS_M

SEEDS = range(8)
BLOESCH_BANDS = {"nees23": (0.85 * 23, 1.15 * 23), "nees5": (0.85 * 5, 1.25 * 5), "nis": (0.93 * 3, 1.07 * 3)}
HARTLEY_BANDS = {"nees": (0.8, 1.25), "nis": (0.93, 1.07)}


def bloesch_statistics(log, stance=None, kinematics=None, imu=None) -> dict:
    inp = log.inputs
    if stance is not None:
        inp = replace(inp, stance=stance)
    f = BloeschEKF(EkfSettings(imu or log.imu, log.slip, kinematics or log.kinematics))
    f.start(log.x0, log.P0)
    nees23, nees5, nis = [], [], []
    for k in range(inp.steps):
        report = f.step(inp.step(k, 0))
        if k < 60:
            continue
        x, P = f.newest()
        e = bstate.boxminus(log.truth[k], x)
        V = bstate.observable_basis(x)
        ev = V.T @ e
        nees23.append(ev @ np.linalg.solve(V.T @ P @ V, ev))
        R = x.R_WB
        J = np.zeros((5, P.shape[0]))
        J[:3, 3:6], J[:3, 6:9], J[3:5, 6:9] = R.T, so3.skew(R.T @ x.v), R[:2]
        e5 = J @ e
        nees5.append(e5 @ np.linalg.solve(J @ P @ J.T, e5))
        for i in range(4):
            if log.inputs.stance[k - 1, i]:
                nis.append(report.nu[i] @ np.linalg.solve(report.S[i], report.nu[i]))
    return {"nees23": float(np.mean(nees23)), "nees5": float(np.mean(nees5)), "nis": float(np.mean(nis))}


def averaged(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def inside(stats: dict, bands: dict) -> bool:
    return all(bands[k][0] <= stats[k] <= bands[k][1] for k in bands)


@pytest.fixture(scope="module")
def bloesch_logs():
    return [make_synthetic(steps=400, seed=s) for s in SEEDS]


def test_bloesch_filter_is_consistent(bloesch_logs):
    stats = averaged([bloesch_statistics(log) for log in bloesch_logs])
    assert inside(stats, BLOESCH_BANDS), stats


def _scaled_kinematics(log, scale: float) -> KinematicNoise:
    return KinematicNoise(sigma2_q=log.kinematics.sigma2_q * scale, sigma2_kin=log.kinematics.sigma2_kin * scale)


BLOESCH_MISTAKES = {
    "kinematic covariance times dt": lambda log: bloesch_statistics(
        log, kinematics=_scaled_kinematics(log, log.inputs.dt)),
    "OR contact rule": lambda log: bloesch_statistics(
        log, stance=log.inputs.contact[:-1] | log.inputs.contact[1:]),
    "IMU densities from interpolated samples": lambda log: bloesch_statistics(
        log, imu=replace(log.imu, sigma2_a=0.5 * log.imu.sigma2_a, sigma2_w=0.5 * log.imu.sigma2_w)),
}


@pytest.mark.parametrize("name", list(BLOESCH_MISTAKES))
def test_bloesch_mistake_is_detected(bloesch_logs, name):
    stats = averaged([BLOESCH_MISTAKES[name](log) for log in bloesch_logs])
    assert not inside(stats, BLOESCH_BANDS), (name, stats)


def test_world_frame_slip_is_detected(bloesch_logs, monkeypatch):
    def world_slip(x, w, dt, imu, slip):
        T = bprocess.T_matrix(x.R_WB, x.m)
        Q = T @ bprocess.Q_body(x, w, dt, imu, slip) @ T.T
        for i in range(x.m):
            Q[bstate.foot(i), bstate.foot(i)] = dt * slip[i]  # the mistake: not rotated from B
        return Q

    monkeypatch.setattr(bloesch_ekf, "Q_world", world_slip)
    stats = averaged([bloesch_statistics(log) for log in bloesch_logs])
    assert not inside(stats, BLOESCH_BANDS), stats


def test_the_constrained_filter_keeps_the_chain_along_a_run(monkeypatch):
    r"""
    Records the F and H points the filter itself uses: F^* maps U(x_k^*) onto U(x_{k+1}^*) except in the rows of a
    contact whose point moves, a stance contact keeps its point, a contact not in stance on the previous interval sits
    at its current prior (the paper keeps its old foothold; docs/contact_aided_ekf.md, Section 4.9), and H U = 0.
    """
    used = {"F": [], "H": []}
    monkeypatch.setattr(bloesch_ekf, "F_constrained",
                        lambda x, y, dt: used["F"].append((x, y)) or bprocess.F_constrained(x, y, dt))
    original_H = bloesch_ekf.H_matrix
    monkeypatch.setattr(bloesch_ekf, "H_matrix", lambda x, legs=None: used["H"].append(x) or original_H(x, legs))
    log = make_walking(steps=600, seed=3)
    inp = log.inputs
    f = BloeschEKF(EkfSettings(log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    for k in range(inp.steps):
        f.step(inp.step(k, 0))
    assert len(used["H"]) == inp.steps and len(used["F"]) == inp.steps - 1
    for k in range(1, inp.steps):
        previous, point = used["H"][k - 1], used["H"][k]
        x_k, x_next = used["F"][k - 1]
        for a, b in ((x_k, previous), (x_next, point)):
            assert all(np.array_equal(getattr(a, f_), getattr(b, f_)) for f_ in ("p", "v", "R_WB", "b_a", "b_w"))
        D = bprocess.F_constrained(previous, point, inp.dt) @ bstate.U_matrix(previous) - bstate.U_matrix(point)
        for i in range(4):
            if inp.stance[k - 1, i]:
                assert np.array_equal(point.feet[i], previous.feet[i])
                assert np.abs(D[bstate.foot(i)]).max() < 1e-9
            else:
                assert np.array_equal(point.feet[i], x_next.feet[i])
            D[bstate.foot(i)] = 0.0
        assert np.abs(D).max() < 1e-9
        assert np.abs(original_H(point) @ bstate.U_matrix(point)).max() < 1e-12


def hartley_statistics(log, contact=None, kinematics=None) -> dict:
    inp = log.inputs
    if contact is not None:
        inp = replace(inp, contact=contact, stance=stance_on_intervals(contact))
    f = HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, kinematics or log.kinematics))
    f.start(log.x0, log.P0)
    acc = {"nees": 0.0, "dof": 0, "nis": 0.0, "nis_dof": 0}
    for k in range(inp.steps):
        report = f.step(inp.step(k, 0))
        np.linalg.cholesky(f.P)
        if k < 60:
            continue
        e, J = hstate.observable_error(log.truth[k], f.x), hstate.observable_jacobian(f.x)
        acc["nees"] += e @ np.linalg.solve(J @ f.P @ J.T, e)
        acc["dof"] += len(e)
        for i in range(4):
            if not np.isnan(report.nu[i, 0]):
                acc["nis"] += report.nu[i] @ np.linalg.solve(report.S[i], report.nu[i])
                acc["nis_dof"] += 3
    return {"nees": acc["nees"] / acc["dof"], "nis": acc["nis"] / acc["nis_dof"]}


@pytest.fixture(scope="module")
def hartley_logs():
    return [make_hartley(steps=400, seed=s, stale_rate=0.02, dropouts=2, flags=2) for s in SEEDS]


def test_the_invariant_filter_is_consistent(hartley_logs):
    stats = averaged([hartley_statistics(log) for log in hartley_logs])
    assert inside(stats, HARTLEY_BANDS), stats


@pytest.mark.parametrize("name", ["R x dt", "OR contact rule", "right correction", "contacts outside T"])
def test_invariant_mistake_is_detected(hartley_logs, name, monkeypatch):
    def right_correction(x, d):
        n = hstate.BASE + 3 * x.m
        R, T = sek3.compose(x.R_WB, x.T, *sek3.exp(d[:n]))
        return x.with_group(R, T, x.theta + d[n:])

    def contacts_outside_T(x, x_next, w_hat, a_hat, dt, imu, slip, scale=None):
        # the slip density as sigma_c^2 dt I in W, without the attitude's lever arm [p_{c_i}]_x R
        Phi, Q = hprocess.world_transition(x, x_next, w_hat, a_hat, dt, imu, slip, scale)
        _, QL = hprocess.transition_matrices(w_hat, a_hat, dt, imu, slip, x.m, scale)
        for j in range(x.m):
            Q[hstate.foot(j), :] = 0.0
            Q[:, hstate.foot(j)] = 0.0
            Q[hstate.foot(j), hstate.foot(j)] = QL[hstate.foot(j), hstate.foot(j)]
        return Phi, Q

    def mistake(log):
        if name == "R x dt":
            return hartley_statistics(log, kinematics=_scaled_kinematics(log, log.inputs.dt))
        if name == "OR contact rule":
            C = log.inputs.contact
            return hartley_statistics(log, contact=np.vstack([C[:-1] | C[1:], C[-1:]]))
        return hartley_statistics(log)

    if name == "right correction":
        monkeypatch.setattr(hartley_inekf, "boxplus", right_correction)
    elif name == "contacts outside T":
        monkeypatch.setattr(hartley_inekf, "world_transition", contacts_outside_T)
    try:
        stats = averaged([mistake(log) for log in hartley_logs])
    except np.linalg.LinAlgError:  # the mistake broke the covariance itself
        return
    except ValueError as error:
        assert "positive definite" in str(error), error  # the Kalman update's refusal, nothing else
        return
    assert not inside(stats, HARTLEY_BANDS), (name, stats)


def test_the_invariant_filter_keeps_the_unobservable_directions(monkeypatch):
    seen = {"Phi": 0, "F": 0}
    original_transition, original_augmentation = hartley_inekf.world_transition, hartley_inekf.augmentation

    def transition(x, x_next, *args, **kwargs):
        Phi, Q = original_transition(x, x_next, *args, **kwargs)
        U = hstate.U_matrix(x.m)
        assert np.max(np.abs(Phi @ U - U)) < 1e-12
        seen["Phi"] += 1
        return Phi, Q

    def augment(m, R_WB):
        F, G = original_augmentation(m, R_WB)
        assert np.max(np.abs(F @ hstate.U_matrix(m) - hstate.U_matrix(m + 1))) == 0.0
        seen["F"] += 1
        return F, G

    monkeypatch.setattr(hartley_inekf, "world_transition", transition)
    monkeypatch.setattr(hartley_inekf, "augmentation", augment)
    log = make_hartley(steps=200, seed=4, dropouts=2)
    inp = log.inputs
    f = HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    for k in range(inp.steps):
        f.step(inp.step(k, 0))
    assert seen["Phi"] == inp.steps - 1 and seen["F"] > 0


def test_innovation_covariances_are_reported_per_contact_in_the_body_frame():
    r"""
    S written out from the blocks of the prior, R^\top (P_cc - P_cp - P_pc + P_pp) R + R_i, and \nu = y - R^\top (p_c -
    p) in the body frame, also when the state's columns are not in contact order.
    """
    log = make_hartley(steps=400, seed=6, dropouts=4)
    inp = log.inputs
    f = HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    f.step(inp.step(0, 0))
    checked, reordered = 0, 0
    for k in range(1, inp.steps):
        f.predict(inp.step(k, 0).interval)
        x, P = f.x, f.P.copy()
        in_state = f._in_state.copy()
        sample = inp.step(k, 0).sample
        events = contact_step(in_state, sample.contact, sample.fresh)
        legs = np.flatnonzero(events.correct).tolist()
        report_nu, report_S = f.correct(sample, legs, np.flatnonzero(events.add).tolist())
        f.remove(np.flatnonzero(events.remove).tolist())
        f.add(sample, np.flatnonzero(events.add).tolist())
        f._Pr = 0.5 * (f._Pr + f._Pr.T)
        f._in_state = events.in_state
        for leg in legs:
            c = hstate.foot(x.column(leg))
            R_i = kinematic_covariance(sample.J[[leg]], log.kinematics)
            S = x.R_WB.T @ (P[c, c] - P[c, hstate.P_] - P[hstate.P_, c] + P[hstate.P_, hstate.P_]) @ x.R_WB + R_i
            assert np.max(np.abs(report_S[leg] - S)) <= 1e-11 * np.max(np.abs(S)), k
            nu = sample.y[leg] - x.R_WB.T @ (x.feet[x.column(leg)] - x.p)
            assert np.max(np.abs(report_nu[leg] - nu)) <= 1e-12, k
            checked += 1
            reordered += list(x.legs) != sorted(x.legs)
    assert checked > 100 and reordered > 0


def test_the_kalman_update_refuses_a_bad_innovation_covariance(rng):
    P = np.eye(3)
    H = rng.normal(size=(2, 3))
    with pytest.raises(ValueError, match="positive definite"):
        gain(P, H, -10.0 * np.eye(2))
    with pytest.raises(ValueError, match="NaN"):
        gain(P, H, np.full((2, 2), np.nan))
    A = rng.normal(size=(3, 3))
    P = A @ A.T + np.eye(3)
    R = np.diag([0.3, 0.5])
    K, S = gain(P, H, R)
    assert np.allclose(K, P @ H.T @ np.linalg.inv(H @ P @ H.T + R), rtol=1e-13, atol=0.0)
    Pp = joseph(P, K, H, R)
    assert np.array_equal(Pp, Pp.T)
    assert np.allclose(Pp, P - K @ H @ P, rtol=0.0, atol=1e-13 * np.abs(P).max())


def test_joseph_is_the_joseph_form_for_any_gain(rng):
    r"""
    For a gain that is not optimal (I - K H) P differs from the Joseph form, which stays a covariance: a filter's
    rounding, or a wrong gain, cannot make it indefinite.
    """
    A = rng.normal(size=(4, 4))
    P = A @ A.T + np.eye(4)
    H = rng.normal(size=(2, 4))
    R = np.array([[0.4, 0.1], [0.1, 0.3]])
    K = 0.5 * gain(P, H, R)[0] + 0.1 * rng.normal(size=(4, 2))
    I_KH = np.eye(4) - K @ H
    Pp = joseph(P, K, H, R)
    written_out = I_KH @ P @ I_KH.T + K @ R @ K.T
    assert np.abs(Pp - written_out).max() <= 1e-14 * np.abs(written_out).max()
    assert np.linalg.eigvalsh(Pp).min() > 0.0
    plain = I_KH @ P
    assert np.abs(Pp - 0.5 * (plain + plain.T)).max() > 1e-3


def _shared_joint(J: np.ndarray, a: int, b: int) -> np.ndarray:
    """
    Puts one joint on the chains of contacts a and b: contact a's first virtual joint also moves contact b.
    """
    out = J.copy()
    out[b, :, 3 * a] = out[a, :, 3 * a]
    return out


def test_the_ekf_update_uses_the_stacked_kinematic_noise():
    r"""
    One update with a joint on two chains against the update written out: R_y has the cross blocks \sigma_q^2 J_i
    J_j^\top, and S and the posterior use them. The per-contact block-diagonal form gives another answer.
    """
    log = make_synthetic(steps=30, seed=2)
    inp = log.inputs
    f = BloeschEKF(EkfSettings(log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    for k in range(25):
        f.step(inp.step(k, 0))
    step = inp.step(25, 0)
    f.predict(step.interval)
    x, P = f.x, f.P.copy()
    assert inp.stance[24, 0] and inp.stance[24, 3]
    sample = replace(step.sample, J=_shared_joint(step.sample.J, 0, 3))
    legs = np.flatnonzero(sample.kin_use)
    R_y = kinematic_covariance(sample.J[legs], log.kinematics)
    cross = R_y[0:3, 9:12]
    assert np.abs(cross).max() > 1e-7
    H = H_matrix(f.linearization_point(), legs)  # the constrained filter's point, the step's prior
    S_ref = H @ P @ H.T + R_y
    K = P @ H.T @ np.linalg.inv(S_ref)
    nu_ref = (sample.y - h(x))[legs].ravel()
    x_ref = bstate.boxplus(x, K @ nu_ref)
    I_KH = np.eye(P.shape[0]) - K @ H
    P_ref = I_KH @ P @ I_KH.T + K @ R_y @ K.T
    nu, S = f.update(sample)
    assert state_error(f.x.pack(), x_ref.pack()) <= 1e-13
    assert covariance_error(f.P, 0.5 * (P_ref + P_ref.T)) <= 1e-11
    assert covariance_error(S[0], S_ref[:3, :3]) <= 1e-12 and np.abs(nu[0] - nu_ref[:3]).max() <= 1e-15
    blocks = np.zeros_like(R_y)
    for i in range(len(legs)):
        blocks[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = R_y[3 * i : 3 * i + 3, 3 * i : 3 * i + 3]
    K_b = P @ H.T @ np.linalg.inv(H @ P @ H.T + blocks)
    assert np.abs(K_b @ nu_ref - K @ nu_ref).max() > 1e-7


def _inekf_with_contacts(steps: int = 40):
    log = make_hartley(steps=60, seed=3, pattern="four")
    inp = log.inputs
    f = HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    for k in range(steps):
        f.step(inp.step(k, 0))
    step = inp.step(steps, 0)
    f.predict(step.interval)
    return f, log, step


def test_the_invariant_correction_uses_the_stacked_kinematic_noise():
    r"""
    One correction of two contacts on a shared joint against the update written out in \xi, with
    N = (I \otimes R) R_y (I \otimes R)^\top: the filter's relative coordinates give the same posterior.
    """
    f, log, step = _inekf_with_contacts()
    x, P = f.x, f.P.copy()
    assert x.m == 4
    sample = replace(step.sample, J=_shared_joint(step.sample.J, 0, 1))
    legs = [0, 1, 2]
    R_y = kinematic_covariance(sample.J[legs], log.kinematics)
    assert np.abs(R_y[0:3, 3:6]).max() > 1e-8
    H = hmeasurement.measurement_jacobian(x.m, [x.column(i) for i in legs])
    z = hmeasurement.innovation(x, sample.y, legs)
    N = np.zeros_like(R_y)
    for r in range(3):
        for s in range(3):
            N[3 * r : 3 * r + 3, 3 * s : 3 * s + 3] = x.R_WB @ R_y[3 * r : 3 * r + 3, 3 * s : 3 * s + 3] @ x.R_WB.T
    S_ref = H @ P @ H.T + N
    K = P @ H.T @ np.linalg.inv(S_ref)
    x_ref = hstate.boxplus(x, K @ z)
    I_KH = np.eye(P.shape[0]) - K @ H
    P_ref = I_KH @ P @ I_KH.T + K @ N @ K.T
    f.correct(sample, legs, [])
    assert state_error(f.x.pack(), x_ref.pack()) <= 1e-11
    assert covariance_error(f.P, 0.5 * (P_ref + P_ref.T)) <= 1e-9
    blocks = np.zeros_like(N)
    for r in range(3):
        blocks[3 * r : 3 * r + 3, 3 * r : 3 * r + 3] = N[3 * r : 3 * r + 3, 3 * r : 3 * r + 3]
    K_b = P @ H.T @ np.linalg.inv(H @ P @ H.T + blocks)
    assert np.abs((K_b - K) @ z).max() > 1e-6


def _touchdown(log, added: int = 2):
    """
    Returns the first step at which added contacts touch down, and the filter before it.
    """
    inp = log.inputs
    f = HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    for k in range(1, inp.steps):
        f.step(inp.step(k - 1, 0))
        if (inp.contact[k] & ~inp.contact[k - 1]).sum() >= added:
            return f, inp.step(k, 0), np.flatnonzero(inp.contact[k] & ~inp.contact[k - 1]).tolist()
    raise AssertionError("no such step")


def test_two_contacts_added_with_a_shared_joint_are_refused():
    log = make_hartley(steps=80, seed=1, pattern="trot")
    f, step, added = _touchdown(log)
    with pytest.raises(ValueError, match="correlated"):
        f.step(replace(step, sample=replace(step.sample, J=_shared_joint(step.sample.J, added[0], added[1]))))


def test_an_added_contact_may_share_a_joint_with_a_contact_not_measured():
    """
    Only the contacts this step uses are correlated with the addition; a joint shared with a contact in swing is no
    reason to refuse.
    """
    log = make_hartley(steps=80, seed=1, pattern="walk")
    inp = log.inputs
    f = HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    k = next(k for k in range(1, inp.steps) if (inp.contact[k] & ~inp.contact[k - 1]).any() and (~inp.contact[k]).any())
    for j in range(k):
        f.step(inp.step(j, 0))
    step = inp.step(k, 0)
    added = int(np.flatnonzero(inp.contact[k] & ~inp.contact[k - 1])[0])
    swinging = int(np.flatnonzero(~inp.contact[k])[0])
    f.step(replace(step, sample=replace(step.sample, J=_shared_joint(step.sample.J, added, swinging))))
    assert added in f.x.legs


def test_a_prior_with_contacts_is_refused():
    r"""
    docs/contact_aided_ekf.md, Section 6.3: the prior covers the base and the biases, and the first step adds the
    contacts. A prior that held them would use y_0 twice.
    """
    log = make_hartley(steps=5, seed=0, pattern="four")
    f = HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics))
    x = hstate.State(R_WB=log.x0.R_WB, v=log.x0.v, p=log.x0.p, feet=log.x0.p[None], legs=(0,), b_w=log.x0.b_w,
                     b_a=log.x0.b_a)
    with pytest.raises(ValueError, match="holds contacts"):
        f.start(x, np.eye(18))


def test_a_touchdown_without_a_measurement_freezes_the_prior_of_that_step():
    r"""
    The foothold's linearization point is its prior at the touchdown sample, also when that sample has no kinematic
    update (four such steps on B1: 7182, 11538, 25134, 32198). Otherwise the update of the next sample would take a
    later prior.
    """
    log = make_walking(steps=60, seed=3)
    inp = log.inputs
    k = 20
    legs = np.flatnonzero(inp.stance[k] & ~inp.stance[k - 1])
    assert len(legs)
    kin_use = inp.kin_use.copy()
    kin_use[k, :] = False
    inp = replace(inp, kin_use=kin_use)
    f = BloeschEKF(EkfSettings(log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    for j in range(k + 1):
        f.step(inp.step(j, 0))
    prior_at_k = f.prior.feet.copy()
    assert np.abs(f.feet_star[legs] - prior_at_k[legs]).max() > 1e-3  # the point the filter last used: an older prior
    f.predict(inp.step(k + 1, 0).interval)
    assert np.array_equal(f.feet_star[legs], prior_at_k[legs])


def _run_at_radius(log, radius: float):
    f = HartleyInEKF(InekfSettings(radius, log.imu, log.slip, log.kinematics))
    moves = []
    original = f.recentre

    def counted():
        before = f.origin.copy()
        original()
        if np.any(f.origin != before):
            moves.append(f.x.m)

    f.recentre = counted
    return run_estimator(f, log.inputs, log.x0, log.P0, 0), moves, f


def test_recentring_with_contacts_changes_nothing():
    r"""
    The working frame is exact by invariance. With a radius of 0.05 m it moves at most steps, with contacts in the
    state, and every field of the run equals that of a radius of 30 m (never moving on this log) to rounding. In the
    relative coordinates a translation moves only the position row: the contacts' rows do not change.
    """
    log = make_hartley(steps=400, seed=5, dropouts=2)
    near, moves_near, _ = _run_at_radius(log, 0.05)
    far, moves_far, _ = _run_at_radius(log, RECENTRE_RADIUS_M)
    assert len(moves_near) > 10 and sum(m >= 2 for m in moves_near) > 5
    assert len(moves_far) <= 1
    a, b = near.arrays(), far.arrays()
    for key in ESTIMATE_FIELDS:
        if key in ("in_state", "columns"):
            assert np.array_equal(a[key], b[key]), key
        elif key in ("p", "v", "R", "feet", "b_a", "b_w"):
            assert state_error(a[key], b[key]) <= 1e-9, key
        elif key == "nu":
            assert state_error(a[key], b[key]) <= 1e-9, key
        elif key in ("P_vth", "P_base"):
            assert covariance_rows_error(a[key], b[key]) <= 1e-9, key
        elif key == "S":
            assert covariance_rows_error(a[key].reshape(-1, 3, 3), b[key].reshape(-1, 3, 3)) <= 1e-9, key
        else:
            assert relative_error(a[key], b[key]) <= 1e-9, key


def test_newest_is_the_estimate_in_the_world_after_the_frame_moved():
    """
    newest() maps the working frame to the world, the state and the covariance of its invariant error: at a radius of
    0.05 m, moving at most steps, against a frame that never moves.
    """
    log = make_hartley(steps=300, seed=5, dropouts=2, offset=False)
    near = HartleyInEKF(InekfSettings(0.05, log.imu, log.slip, log.kinematics))
    far = HartleyInEKF(InekfSettings(1e30, log.imu, log.slip, log.kinematics))
    near.start(log.x0, log.P0)
    far.start(log.x0, log.P0)
    moved = 0
    for k in range(log.inputs.steps):
        near.step(log.inputs.step(k, 0))
        far.step(log.inputs.step(k, 0))
        moved += bool(np.any(near.origin))
        xa, Pa = near.newest()
        xb, Pb = far.newest()
        assert xa.legs == xb.legs
        assert state_error(xa.pack(), xb.pack()) <= 1e-9
        assert covariance_error(Pa, Pb) <= 1e-8
    assert moved > 100 and np.linalg.norm(near.x.p) < 0.06 < np.linalg.norm(far.x.p)
    x, _, origin = near.working()
    assert np.array_equal(near.newest()[0].p, x.p + origin)


def _moved_prior(log, d: np.ndarray):
    T = hstate.adjoint_translation(d, log.x0.m)
    return hstate.translate(log.x0, d), T @ log.P0 @ T.T


@pytest.mark.parametrize("distance", [1e3, 1e5, 1e7])
def test_a_filter_far_from_the_origin_gives_the_estimates_near_it(rng, distance):
    r"""
    Without the working frame the covariance's lever arm grows with the square of the distance; with it the distance
    does not matter (CAEKF tests/test_working_frame.py).
    """
    log = make_hartley(steps=800, seed=6, stale_rate=0.03, offset=False)
    u = rng.normal(size=3)
    d = distance * u / np.linalg.norm(u)
    never = 1e30
    ref = run_estimator(HartleyInEKF(InekfSettings(never, log.imu, log.slip, log.kinematics)), log.inputs,
                        log.x0, log.P0, 0)
    far = run_estimator(HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics)),
                        log.inputs,
                        *_moved_prior(log, d), 0)
    assert np.max(np.abs(far.p - d - ref.p)) < 1e-5 * max(1.0, distance / 1e4)  # d itself rounds at 2e-16 d
    assert np.max(np.abs(far.v - ref.v)) < 1e-8
    assert np.max(np.abs(far.P_vth - ref.P_vth)) <= 1e-6 * np.max(np.abs(ref.P_vth))


def test_a_correlated_addition_is_refused():
    """
    A contact added with a noise correlated with a contact the same step measures (a joint on both chains) would need
    the joint addition, which is not implemented: refused.
    """
    log = make_hartley(steps=80, seed=1, pattern="walk")
    inp = log.inputs
    f = HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    k = next(k for k in range(1, inp.steps)
             if (inp.contact[k] & ~inp.contact[k - 1]).any() and (inp.contact[k] & inp.contact[k - 1]).any())
    for j in range(k):
        f.step(inp.step(j, 0))
    step = inp.step(k, 0)
    added = int(np.flatnonzero(inp.contact[k] & ~inp.contact[k - 1])[0])
    kept = int(np.flatnonzero(inp.contact[k] & inp.contact[k - 1])[0])
    J = step.sample.J.copy()
    J[added, :, 3 * kept] = J[kept, :, 3 * kept]  # one joint on both chains
    with pytest.raises(ValueError, match="correlated"):
        f.step(replace(step, sample=replace(step.sample, J=J)))


def test_bloeschs_estimators_scale_the_stance_density_alone():
    """
    The front end's slip scale on Bloesch's model, the filter's and the window's: a scale of ones is no scale, bit for
    bit; a scale c on every interval is the stance density c Sigma_st, the swing density unscaled, to rounding.
    """
    from legged_estimation.estimators.bloesch_mhe import bloesch_mhe
    from legged_estimation.estimators.moving_horizon import WindowSettings
    from legged_estimation.inference.policies import BloeschGN
    from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions
    from legged_estimation.simulation.bloesch import make_synthetic

    log = make_synthetic(steps=60, seed=1)
    T, m = log.inputs.steps, len(log.inputs.contacts)
    scaled = replace(log.slip, stance=3.0 * log.slip.stance)

    def ekf(slip, scale):
        return BloeschEKF(EkfSettings(log.imu, slip, log.kinematics))

    def mhe(slip, scale):
        return bloesch_mhe(WindowSettings(2), log.imu, slip, log.kinematics, ReferenceGN(),
                           ReferenceOptions(BloeschGN(1e-10, 1e-6, 20, 1e-3, 0.5, 1e-4, 30)))

    for make in (ekf, mhe):
        runs = {}
        for name, slip, scale in (("none", log.slip, None), ("ones", log.slip, np.ones((T - 1, m))),
                                  ("three", log.slip, np.full((T - 1, m), 3.0)), ("dense", scaled, None)):
            f = make(slip, scale)
            f.start(log.x0, log.P0)
            inputs = replace(log.inputs, slip_scale=scale)
            for k in range(T):
                f.step(inputs.step(k, 0))
            x, P = f.newest()
            runs[name] = (x.pack(), P)
        assert all(np.array_equal(a, b) for a, b in zip(runs["none"], runs["ones"], strict=True)), make.__name__
        assert np.abs(runs["three"][0] - runs["dense"][0]).max() <= 1e-12, make.__name__
        assert np.abs(runs["three"][1] - runs["dense"][1]).max() <= 1e-12 * np.abs(runs["dense"][1]).max()
        assert np.abs(runs["three"][1] - runs["none"][1]).max() > 1e-6 * np.abs(runs["none"][1]).max()