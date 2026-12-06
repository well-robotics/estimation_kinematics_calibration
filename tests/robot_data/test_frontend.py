r"""
The contact front end of data/frontend.py: its hysteresis is the rule of its docstring; on torques made with an
armature it recovers the contacts' forces with the armature and misses a ddq_J without it; online and over a log it is
the same step for step, repeated packets held, for each normal; it is causal; its normal follows the specific force,
low-passed at the observer's gain or not; its settings load from robot.yaml, its forces as shares of the still
window's load, the same on every robot.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import yaml

from frontend_logs import DT, armature_of, consistent_log
from legged_estimation.data import frontend as fe
from legged_estimation.data.dataset import FRONTEND_NORMALS, FrontendSpec, load_robot_settings
from legged_estimation.data.preprocessing import still_slice, still_window
from legged_estimation.robot.description import load_robot
from legged_estimation.robot.dynamics import Dynamics
from legged_estimation.robot.kinematics import Kinematics
from bounds import assert_cmp

FORCES = np.array([[3.0, -2.0, 160.0], [-4.0, 1.0, 170.0], [2.0, 2.0, 150.0], [0.0, -3.0, 180.0]])
B1_STILL_LOAD_N = 167.90360331353608  # B1's log's still window, per foot (data/frontend.py still_load)
B1_FORCES_N = (100.0, 50.0, 150.0, 15.0)  # its forces there: the hysteresis's, the probability's centre and scale


@pytest.fixture(scope="module")
def robot():
    return load_robot("b1")


@pytest.fixture(scope="module")
def b1_settings():
    return fe.at_load(load_robot_settings("b1").frontend, B1_STILL_LOAD_N)  # B1's, at its log's load


def _settings(robot, gain: float = 75.0, armature: bool = True, enter_after_s: float = 0.0,
              normal: str = "specific_force") -> FrontendSpec:
    joints = armature_of(robot) if armature else {name: 0.0 for name in robot.joint_names}
    return FrontendSpec(gain_per_s=gain, armature_kgm2=joints, normal=normal, enter_n=100.0, leave_n=50.0,
                        enter_after_s=enter_after_s, probability_center_n=150.0, probability_scale_n=15.0,
                        probability_floor=1e-3)


def test_the_hysteresis_is_its_docstrings_rule():
    """
    Stance at or above the entry force, swing below the exit force, the flag kept between them; entering stance waits
    for that many fresh samples at or above the entry force, leaving it does not, and a repeated sample neither counts
    nor switches.
    """
    n = np.array([0.0, 120.0, 80.0, 40.0, 80.0, 100.0, 49.9, 50.0])[:, None]
    assert fe.hysteresis(n, 100.0, 50.0, 1)[:, 0].tolist() == [False, True, True, False, False, True, False, False]
    n = np.array([0.0, 120.0, 130.0, 80.0, 40.0, 30.0, 80.0])[:, None]
    assert fe.hysteresis(n, 100.0, 50.0, 1)[:, 0].tolist() == [False, True, True, True, False, False, False]
    assert fe.hysteresis(n, 100.0, 50.0, 2)[:, 0].tolist() == [False, False, True, True, False, False, False]
    n = np.array([120.0, 130.0, 40.0, 120.0, 90.0, 120.0, 130.0])[:, None]  # the run restarts below the entry force
    assert fe.hysteresis(n, 100.0, 50.0, 2)[:, 0].tolist() == [False, True, False, False, False, False, True]
    n = np.array([0.0, 120.0, 120.0, 130.0])[:, None]
    fresh = np.array([True, True, False, True])
    assert fe.hysteresis(n, 100.0, 50.0, 2, fresh)[:, 0].tolist() == [False, False, False, True]
    assert fe.hysteresis(n, 100.0, 50.0, 2)[:, 0].tolist() == [False, False, True, True]
    assert fe.hysteresis(n, 75.0, 75.0, 1)[:, 0].tolist() == [False, True, True, True]  # no hysteresis
    with pytest.raises(ValueError, match="entry at or above exit"):
        fe.hysteresis(n, 50.0, 100.0, 1)
    with pytest.raises(ValueError, match="at least one sample"):
        fe.hysteresis(n, 100.0, 50.0, 0)


def test_the_low_passed_normal_is_the_observers_low_pass_of_the_specific_force(robot):
    """
    Along the low-passed specific force the normal is f . s / |s|, s the backward Euler low-pass of the specific force
    at the observer's gain, held over a repeated packet and advanced over both intervals at the next fresh one.
    """
    kin = Kinematics(robot)
    _, J = kin.contacts(np.tile([0.0, 0.8, -1.6], 4))
    force = FORCES
    tau = -np.einsum("mxn,mx->n", J, force)  # tau_ext = J^T f from the first sample, pi and b zero
    up, turned = np.array([0.0, 0.0, 9.81]), np.array([0.0, -3.0, 9.3])
    f_s = [up] * 3 + [turned] * 6
    fresh = [True] * 5 + [False] + [True] * 3
    core = fe.FrontendCore(75.0, 100.0, 50.0, 1, DT, 4, "specific_force_low_passed")
    s, since = None, 0
    zero = np.zeros(robot.n_joints)
    for k in range(len(f_s)):
        out = core.step(zero, zero, tau, J, f_s[k], fresh[k])
        if not fresh[k]:
            since += 1
            continue
        gamma = 1.0 / (1.0 + 75.0 * (since + 1) * DT)
        s = f_s[k] if s is None else gamma * s + (1.0 - gamma) * f_s[k]
        since = 0
        assert np.allclose(out.normal_n, out.force @ (s / np.linalg.norm(s)), rtol=1e-12, atol=0.0), k
        assert np.max(np.abs(out.force - force)) < 1e-6 * np.max(np.abs(force))  # the damped solve's 1e-8
    assert not np.allclose(s / np.linalg.norm(s), turned / np.linalg.norm(turned))  # still on its way


def test_the_forces_are_recovered_with_the_armature_and_missed_without_it(robot):
    """
    At rest the front end returns J^T f from the first sample. Moving, on torques made with the armature, it follows the
    low-pass of J^T f up to the backward difference of the momentum with the armature in its model, and misses about
    a ddq_J without it.
    """
    kin = Kinematics(robot)
    geared = Dynamics(robot, armature_kgm2=armature_of(robot))
    rest = consistent_log(geared, kin, np.broadcast_to(FORCES, (50, 4, 3)).copy(), moving=False)
    trace = fe.run_frontend(rest, _settings(robot), 1.0)
    assert np.max(np.abs(trace.force - FORCES)) < 1e-6 * np.max(np.abs(FORCES))
    assert trace.contact.all()  # every normal force above 100 N from the first sample
    log = consistent_log(geared, kin, np.broadcast_to(FORCES, (400, 4, 3)).copy())
    _, J = kin.contacts_log(log.q_joint)
    generalized = np.einsum("tmxn,mx->tn", J, FORCES)
    fresh = np.ones(log.steps, dtype=bool)
    expected = fe.causal_observer(np.zeros_like(generalized), np.zeros_like(generalized), -generalized, fresh, DT,
                                  75.0)
    with_it = fe.run_frontend(log, _settings(robot), 1.0).tau_ext
    without = fe.run_frontend(log, _settings(robot, armature=False), 1.0).tau_ext
    error_with = np.max(np.abs(with_it - expected)[100:])
    error_without = np.max(np.abs(without - expected)[100:])
    # the backward difference of the momentum, about dt/2 times its second derivative (0.275 N m on this motion),
    # against generalized forces of up to 63 N m; without the armature about 3.8 N m
    assert error_with < 0.3
    assert error_without > 10.0 * error_with


@pytest.mark.parametrize("normal", FRONTEND_NORMALS)
def test_online_and_over_a_log_the_front_end_is_the_same(robot, normal):
    """
    ContactFrontend fed one sample at a time equals run_frontend over the log bit for bit; a repeated joint packet
    holds every output and the next fresh sample advances the observer over both intervals.
    """
    kin = Kinematics(robot)
    geared = Dynamics(robot, armature_kgm2=armature_of(robot))
    forces = np.broadcast_to(FORCES, (300, 4, 3)).copy()
    forces[120:180, 1] *= 0.1  # a foot unloads and loads again
    log = consistent_log(geared, kin, forces, repeats=(10, 11, 150))
    settings = _settings(robot, enter_after_s=5e-3, normal=normal)
    trace = fe.run_frontend(log, settings, 1.0)
    online = fe.ContactFrontend(geared, kin, settings, DT, accel_scale=1.0)
    for k in range(log.steps):
        out = online.step(log.q_joint[k], log.qd_joint[k], log.tau_joint[k], log.acc[k], log.gyro[k])
        assert np.array_equal(out.tau_ext, trace.tau_ext[k]) and np.array_equal(out.force, trace.force[k])
        assert np.array_equal(out.normal_n, trace.normal_n[k]) and np.array_equal(out.contact, trace.contact[k])
    for k in (10, 11, 150):
        assert np.array_equal(trace.tau_ext[k], trace.tau_ext[k - 1])
    assert not trace.contact[130:170, 1].any() and trace.contact[200:, 1].all()
    terms = fe.frontend_terms(log, geared, kin, 1.0)
    tau_ext = fe.causal_observer(terms.pi, terms.b, terms.tau, terms.fresh, DT, 75.0)
    assert np.array_equal(tau_ext, trace.tau_ext)
    assert trace.slip_scale.shape == (log.steps - 1, 4) and np.all(np.isfinite(trace.slip_scale))


def test_the_front_end_is_causal(robot):
    """
    What it gives at sample k does not change when the log ends at k: no sample after k is read. From a later start it
    reads nothing before it: the trace is the one of the log cut there, and before it holds no force and no contact.
    """
    kin = Kinematics(robot)
    geared = Dynamics(robot, armature_kgm2=armature_of(robot))
    log = consistent_log(geared, kin, np.broadcast_to(FORCES, (200, 4, 3)).copy(), repeats=(60,))
    full = fe.run_frontend(log, _settings(robot), 1.0)
    for end in (61, 120):
        cut = replace(log, t=log.t[:end], acc=log.acc[:end], gyro=log.gyro[:end], q_joint=log.q_joint[:end],
                      contact_signal=None, qd_joint=log.qd_joint[:end], tau_joint=log.tau_joint[:end])
        part = fe.run_frontend(cut, _settings(robot), 1.0)
        for name in ("tau_ext", "force", "normal_n", "contact", "probability"):
            assert np.array_equal(getattr(part, name), getattr(full, name)[:end]), name
    late = fe.run_frontend(log, _settings(robot), 1.0, start=40)
    tail = replace(log, t=log.t[40:] - log.t[40], acc=log.acc[40:], gyro=log.gyro[40:], q_joint=log.q_joint[40:],
                   contact_signal=None, qd_joint=log.qd_joint[40:], tau_joint=log.tau_joint[40:])
    alone = fe.run_frontend(tail, _settings(robot), 1.0)
    for name in ("tau_ext", "force", "normal_n", "contact", "probability"):
        assert np.array_equal(getattr(late, name)[40:], getattr(alone, name)), name
    assert np.isnan(late.normal_n[:40]).all() and not late.contact[:40].any() and np.all(late.slip_scale[:40] == 1.0)
    assert np.array_equal(late.slip_scale[40:], alone.slip_scale)


def test_the_normal_follows_the_specific_force(robot):
    """
    Standing with the specific force tilted from B's z axis, each contact's force along it is its normal force; B's z
    axis reads its projection.
    """
    kin = Kinematics(robot)
    geared = Dynamics(robot, armature_kgm2=armature_of(robot))
    tilt = 0.3
    up = np.array([0.0, -np.sin(tilt), np.cos(tilt)])
    load = np.array([160.0, 120.0, 140.0, 180.0])
    forces = np.broadcast_to(load[:, None] * up + [[5.0, 0.0, 0.0]], (20, 4, 3)).copy()
    log = consistent_log(geared, kin, forces, moving=False, tilt=tilt)
    for normal in ("specific_force", "specific_force_low_passed"):  # a constant specific force: its low-pass is itself
        along = fe.run_frontend(log, _settings(robot, normal=normal), 1.0)
        assert np.allclose(along.normal_n, load, rtol=1e-6, atol=0.0), normal
    body = fe.run_frontend(log, _settings(robot, normal="body_z"), 1.0)
    assert np.allclose(body.normal_n, load * np.cos(tilt), rtol=1e-6, atol=0.0)


def test_a_log_without_torques_and_unpaired_models_are_refused(robot):
    kin = Kinematics(robot)
    geared = Dynamics(robot, armature_kgm2=armature_of(robot))
    log = consistent_log(geared, kin, np.broadcast_to(FORCES, (5, 4, 3)).copy(), moving=False)
    with pytest.raises(ValueError, match="velocities and torques"):
        fe.frontend_terms(replace(log, tau_joint=None), geared, kin, 1.0)
    with pytest.raises(ValueError, match="pair"):
        fe.frontend_terms(log, geared, Kinematics(robot.with_contacts(("RL", "RR", "FL", "FR"))), 1.0)
    with pytest.raises(ValueError, match="normal"):
        fe.run_frontend(log, _settings(robot, normal="world_z"), 1.0)
    with pytest.raises(ValueError, match="outside"):
        fe.run_frontend(log, _settings(robot), 1.0, start=5)


def test_the_settings_load_and_are_checked(tmp_path, robot):
    """
    robot.yaml's frontend section: B1's values, its forces as shares of the still load that are its 100 and 50 N, 150
    and 15 N at its log's load, the armature naming every joint; an exit share above the entry share, forces both in
    newtons and as shares, a negative armature or an unknown normal is refused, and so are forces in newtons over the
    shares unless all four are given.
    """
    from legged_estimation.data.dataset import apply_overrides
    from legged_estimation.paths import ROBOTS

    f = load_robot_settings("b1").frontend
    assert (f.gain_per_s, f.normal, f.enter_after_s, f.probability_floor) == (75.0, "specific_force_low_passed", 5e-3,
                                                                              1e-3)
    at = fe.at_load(f, B1_STILL_LOAD_N)
    forces = (at.enter_n, at.leave_n, at.probability_center_n, at.probability_scale_n)
    assert np.max(np.abs(np.subtract(forces, B1_FORCES_N))) < 1e-9 and at.load_shares is None
    with pytest.raises(ValueError, match="shares of the still load"):
        fe.contact_probability(np.zeros((1, 4)), f)
    settings = load_robot_settings("b1")
    newtons = dict(zip(("enter_n", "leave_n", "probability_center_n", "probability_scale_n"), B1_FORCES_N))
    assert apply_overrides(settings, {"frontend": newtons}, "test").frontend == replace(f, load_shares=None, **newtons)
    with pytest.raises(ValueError, match="all four"):
        apply_overrides(settings, {"frontend": {"enter_n": 1.0e6}}, "test")
    roles = {"hip": 0.0, "thigh": 0.08738, "calf": 0.15339}  # the front end's own fit (scripts/frontend.py armature)
    assert f.armature_kgm2 == {name: roles[name.split("_")[1]] for name in robot.joint_names}
    text = (ROBOTS / "b1" / "robot.yaml").read_text()
    for change, match in ((("leave: 0.297789916436", "leave: 0.9"), "at least leave"),
                          (("  enter_after_s: 0.005", "  enter_n: 100.0\n  enter_after_s: 0.005"), "not both"),
                          (("FR_hip_joint: 0.0", "FR_hip_joint: -0.1"), "at least 0"),
                          (("normal: specific_force_low_passed\n", "normal: world_z\n"), "normal")):
        (tmp_path / "b1").mkdir(exist_ok=True)
        (tmp_path / "b1" / "robot.yaml").write_text(text.replace(*change))
        assert yaml.safe_load((tmp_path / "b1" / "robot.yaml").read_text())["frontend"]
        with pytest.raises(ValueError, match=match):
            load_robot_settings("b1", tmp_path)


@pytest.fixture(scope="module")
def b1_frontend(b1_recording):
    log, spec = b1_recording.sensors, b1_recording.spec
    sw = still_window(log, spec)
    dynamics, kinematics = fe.frontend_models(log.robot, spec.frontend)
    terms = fe.frontend_terms(log, dynamics, kinematics, sw.accel_scale)
    return terms, fe.run_core_at(terms, spec.frontend, log.dt, where=spec.name, start=sw.start,
                                 still=still_slice(log, spec))


@pytest.mark.b1
def test_on_b1_the_front_end_labels_follow_the_truth_and_its_forces_the_reading(b1_recording, b1_frontend):
    """
    Without the robot's foot-force reading, the front end's flags agree with the truth's stance labels as the reading's
    do away from the transitions (docs/contact.md), beat them in the posture phase, hold every foot from the still
    window's second sample to its end, where the runs start, and its normal forces follow the reading, which is not an
    input, at a slope near 1 and no lag; standing they carry the mass the torques imply.
    """
    from legged_estimation.evaluation import contact_labels as cl
    from legged_estimation.evaluation.metrics import segments

    log = b1_recording.sensors
    _, trace = b1_frontend
    truth = b1_recording.truth.contact
    seg = segments(b1_recording.spec.evaluation, log.dt)
    trot, posture = slice(*seg["trot"]), slice(*seg["posture"])
    assert_cmp("frontend.b1.trot_agreement", float(cl.agreement(trace.contact, truth, trot).min()), 0.965, ">=",
               note="worst foot, every trot sample, against the truth's stance labels (not an input)")
    assert_cmp("frontend.b1.trot_agreement_settled", float(cl.agreement_settled(trace.contact, truth, trot, 5).min()),
               0.99, ">=", note="worst foot, trot samples 5 or more from a truth transition")
    assert_cmp("frontend.b1.posture_agreement", float(cl.agreement_settled(trace.contact, truth, posture, 5).min()),
               0.96, ">=", note="worst foot, posture phase, 5 or more samples from a truth transition")
    reading = b1_recording.sensors.contact_signal >= 100.0
    assert np.all(cl.agreement_settled(trace.contact, truth, posture, 5) >
                  cl.agreement_settled(reading, truth, posture, 5))
    sw = still_window(log, b1_recording.spec)
    k0 = sw.end
    assert trace.contact[k0].all() and trace.contact[sw.start + 1 : k0].all() and not trace.contact[sw.start].any()
    fit = cl.force_fit(trace.normal_n, log.contact_signal, trot, 10)
    assert_cmp("frontend.b1.reading_correlation", min(fit["correlation"]), 0.95, ">=", note="worst foot, trot")
    assert_cmp("frontend.b1.reading_slope_low", min(fit["slope"]), 0.9, ">=", note="the reading against the force")
    assert_cmp("frontend.b1.reading_slope_high", max(fit["slope"]), 1.1, "<=", note="the same, from above")
    assert fit["lag"] == [0.0, 0.0, 0.0, 0.0]
    standing = float(trace.normal_n[sw.start : k0].sum(axis=1).mean() / 9.81)
    assert_cmp("frontend.b1.standing_mass_kg", standing, 72.0, "<=", note="sum of normal forces / g, still window")
    assert_cmp("frontend.b1.standing_mass_kg_low", standing, 66.0, ">=", note="the same, from below")
    cl.event_delays(trace.contact, truth, trot, 10)


@pytest.mark.b1
@pytest.mark.slow
def test_on_b1_the_armature_fits_on_the_swing_phases(b1_recording, b1_frontend):
    """
    In swing the true contact force is zero, so the external torque the observer reports there without an armature is
    the model's error. Fitted on the front end's own swing samples, with no motion capture, the armature reaches a
    fixed point that the truth's labels over the trot confirm to 3%, the hip's near zero; the observer with the
    dataset's armature reports less torque in swing than without one.
    """
    from legged_estimation.evaluation.metrics import segments

    log, spec = b1_recording.sensors, b1_recording.spec
    _, trace = b1_frontend
    sw = still_window(log, spec)
    own = fe.fit_armature(log, spec.frontend, sw.accel_scale, window=slice(sw.end, log.steps),
                          still=still_slice(log, spec))
    start, end = segments(spec.evaluation, log.dt)["trot"]
    truth = fe.fit_armature(log, spec.frontend, sw.accel_scale, labels=b1_recording.truth.contact,
                            window=slice(start, end))
    assert own.converged and abs(own.by_depth[1]) < 0.01 and abs(truth.by_depth[1]) < 0.01
    for depth in (2, 3):
        assert abs(own.by_depth[depth] - truth.by_depth[depth]) <= 0.03 * truth.by_depth[depth], depth
    for name, value in spec.frontend.armature_kgm2.items():  # robot.yaml holds the own fit to its printed decimals
        depth = next(d for d, joints in fe.joint_depths(fe.frontend_models(log.robot, spec.frontend)[1]).items()
                     if log.robot.joint_names.index(name) in joints)
        assert value == round(max(own.by_depth[depth], 0.0), 5), (name, value, own.by_depth[depth])
    zero = replace(spec.frontend, armature_kgm2={name: 0.0 for name in log.robot.joint_names})
    plain = fe.frontend_terms(log, *fe.frontend_models(log.robot, zero), sw.accel_scale)
    r0 = fe.causal_observer(plain.pi, plain.b, plain.tau, plain.fresh, log.dt, zero.gain_per_s)
    contact_of = np.zeros(log.robot.n_joints, dtype=int)
    for i, chain in enumerate(fe.contact_chains(fe.frontend_models(log.robot, zero)[1])):
        contact_of[chain] = i
    swing = fe.interior(~b1_recording.truth.contact, fe.fit_margin(zero.gain_per_s, log.dt))[:, contact_of]
    swing[:start] = False
    swing[end:] = False
    rms_with = float(np.sqrt(np.mean(trace.tau_ext[swing] ** 2)))
    rms_without = float(np.sqrt(np.mean(r0[swing] ** 2)))
    assert_cmp("frontend.b1.swing_torque_rms_ratio", rms_with / rms_without, 0.8, "<=",
               note="swing torque rms with the armature over without it")

@pytest.mark.b1
def test_on_b1_the_forces_are_set_at_the_still_windows_load(b1_recording, b1_frontend):
    """
    On B1 the front end measures the still window's load, 167.9 N per foot, and its forces are B1's 100 and 50 N, 150
    and 15 N there: the flags are those of the forces in newtons.
    """
    log, spec = b1_recording.sensors, b1_recording.spec
    terms, trace = b1_frontend
    assert trace.still_load_n == pytest.approx(B1_STILL_LOAD_N, rel=1e-12)
    at = fe.at_load(spec.frontend, B1_STILL_LOAD_N)
    newtons = fe.run_core(terms, at, log.dt, start=still_window(log, spec).start)
    assert np.array_equal(trace.contact, newtons.contact) and np.allclose(trace.slip_scale, newtons.slip_scale,
                                                                          rtol=1e-12, atol=0.0)


def test_every_robot_shares_the_front_end_but_its_armature():
    """
    The front end's settings are the same on every robot here, its forces B1's shares of the still load, but for the
    armature, the robot's own reflected rotor inertia, and the entry's delay, one sample of the robot's own clock.
    """
    from legged_estimation.paths import ROBOTS

    names = [n for n in ("b1", "g1_29dof", "g1_23dof") if (ROBOTS / n / "robot.yaml").is_file()]
    assert {"b1", "g1_29dof"} <= set(names)
    settings = {name: load_robot_settings(name) for name in names}
    shared = {name: replace(s.frontend, armature_kgm2={}, enter_after_s=0.0) for name, s in settings.items()}
    assert len({repr(f) for f in shared.values()}) == 1, shared
    assert all(s.frontend.enter_after_s == s.dt_s for s in settings.values())


def test_the_joints_by_depth_along_the_contacts_chains(robot):
    """
    Each contact's chain runs from the root body to the contact; B1's depths are its hips, thighs and calves.
    """
    kin = Kinematics(robot)
    names = robot.joint_names
    chains = [[names[i] for i in chain] for chain in fe.contact_chains(kin)]
    assert chains == [[f"{c}_hip_joint", f"{c}_thigh_joint", f"{c}_calf_joint"] for c in robot.contact_names]
    depths = {d: sorted(names[i].split("_")[1] for i in joints) for d, joints in fe.joint_depths(kin).items()}
    assert depths == {1: ["hip"] * 4, 2: ["thigh"] * 4, 3: ["calf"] * 4}


def _trotting_forces(steps: int, period: int = 80) -> np.ndarray:
    """
    Diagonal pairs alternating between stance, 200 N up, and swing, no force, every period samples.
    """
    forces = np.zeros((steps, 4, 3))
    pair = (np.arange(steps) // period) % 2
    for i, first in enumerate((0, 1, 1, 0)):  # FR and RL, then FL and RR
        forces[pair == first, i] = [3.0, -2.0, 200.0]
    return forces


def test_the_armature_is_the_fixed_point_of_the_front_ends_own_labels(robot, b1_settings):
    """
    On a log made with an armature whose feet alternate between stance and swing, the front end's own labels, from no
    armature, settle on swing samples where the fit finds the armature the log was made with, as the true labels do,
    once four of the observer's time constants are left out at both ends of every swing phase; the fit is per depth, a
    negative one taken as 0.
    """
    kin = Kinematics(robot)
    true = armature_of(robot)
    forces = _trotting_forces(800)
    log = consistent_log(Dynamics(robot, armature_kgm2=true), kin, forces)
    window = slice(0, log.steps)
    assert fe.fit_margin(75.0, DT) == 11  # four of the low-pass's time constants, 1 / (K dt) = 2.7 samples
    own = fe.fit_armature(log, b1_settings, 1.0, window=window)
    labelled = fe.fit_armature(log, b1_settings, 1.0, labels=np.linalg.norm(forces, axis=2) > 0.0, window=window)
    assert own.converged and 2 <= own.iterations < 20 and labelled.converged and labelled.iterations == 1
    for fit in (own, labelled):
        assert abs(fit.by_depth[1]) < 2e-3, fit.by_depth  # the hips' armature is zero
        assert abs(fit.by_depth[2] - 0.07) < 0.03 * 0.07 and abs(fit.by_depth[3] - 0.17) < 0.03 * 0.17, fit.by_depth
        assert all(v >= 0.0 for v in fit.armature_kgm2.values())
    assert own.armature_kgm2["FR_thigh_joint"] == max(own.by_depth[2], 0.0)
    near = fe.fit_armature(log, b1_settings, 1.0, labels=np.linalg.norm(forces, axis=2) > 0.0, margin=2,
                           window=window)
    assert near.by_depth[2] > 1.2 * 0.07  # near a lift-off the low-pass's tail of the stance's force inflates it
