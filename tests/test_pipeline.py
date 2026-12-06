r"""
The run matrix (configs/runs.yaml) and the path scripts/run.py takes: every run loads and builds the estimator its name
says, a variant changes what it names and nothing else, and a mistake is reported against the run. Every run reads the
contact front end's inputs. A prior or a covariance in another frame maps exactly.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import yaml

from legged_estimation.config import load_yaml
from legged_estimation.data.dataset import load_estimation
from legged_estimation.estimators.bloesch_mhe import BloeschFamily
from legged_estimation.estimators.hartley_inekf import HartleyInEKF, InekfSettings
from legged_estimation.estimators.hartley_inmhe import HartleyFamily
from legged_estimation.estimators.moving_horizon import MovingHorizon
from legged_estimation.evaluation.metrics import solver_numbers
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions
from legged_estimation.inference.registry import solver_and_options
from legged_estimation.lie import so3
from legged_estimation.models.bloesch import state as bstate
from legged_estimation.models.hartley import state as hstate
from legged_estimation.paths import CONFIGS, DATASETS, ROBOTS
from legged_estimation.pipeline import (build_estimator, load_policy, load_run, load_runs, make_run, resolved_solver,
                                        run_estimator, run_values)
from legged_estimation.simulation.hartley import make_hartley
from settings import RECENTRE_RADIUS_M

RUNS = load_runs()
FAMILY = {"bloesch_ekf": "bloesch", "hartley_inekf": "hartley", "bloesch_mhe": "bloesch", "hartley_inmhe": "hartley"}
FILTERS = {"bloesch_ekf": "BloeschEKF", "hartley_inekf": "HartleyInEKF"}
SESSIONS = {"bloesch": "BloeschSession", "hartley": "HartleySession"}
WINDOW_SOLVERS = {("reference_gn", "bloesch"): "ReferenceGN", ("reference_gn", "hartley"): "ReferenceGN",
                  ("fatrop", "bloesch"): "FatropBloesch", ("fatrop", "hartley"): "FatropHartley",
                  ("acados", "bloesch"): "AcadosBloesch", ("acados", "hartley"): "AcadosHartley"}
POLICY = {"bloesch": "bloesch", "hartley": "converged"}  # the estimator files' policies
G1 = sorted(p.parent.name for p in DATASETS.glob("g1_*/dataset.yaml"))


def _matrix(tmp_path, groups: list, variants: dict | None = None):
    path = tmp_path / "runs.yaml"
    path.write_text(yaml.safe_dump({"variants": variants or {}, "groups": groups}))
    return path


def _group(estimator: str = "hartley_inekf", solver: str = "none", variants: tuple = ("plain",)) -> dict:
    return {"datasets": ["b1"], "frame": "truth_at_start", "estimators": [estimator], "solvers": [solver],
            "variants": list(variants)}


@pytest.mark.parametrize("name", list(RUNS))
def test_every_run_builds_what_its_name_says(name):
    """
    Each run's name is its dataset, estimator, solver and variant, and it builds that estimator on that solver with
    the variant's change alone: the robot, the noise source, the robot's settings or the estimator's keys.
    """
    config = RUNS[name]
    family = FAMILY[config.estimator]
    variant = name.removeprefix("_".join([config.dataset, config.estimator] + (
        [config.solver] if config.solver != "none" else []))).removeprefix("_") or "plain"
    assert config.robot == ("g1_23dof" if variant == "23dof" else None)
    assert config.noise == ("hand_tuned" if variant == "hand_tuned" else "calibrated")
    assert config.robot_settings == ({"startup_still_s": 15.0} if variant == "still15" else {})
    assert config.overrides == {"p3": ("policy",), "n0": ("horizon",)}.get(variant, ())
    assert config.frame == ("truth_at_start" if config.dataset == "b1" else "origin")
    estimator = build_estimator(config, run_values(config))
    if config.solver == "none":
        assert type(estimator).__name__ == FILTERS[config.estimator]
        return
    policy = "p3" if variant == "p3" else POLICY[family]
    if config.solver == "gn":
        assert type(estimator).__name__ == SESSIONS[family] and estimator.policy == load_policy(policy)
        return
    assert isinstance(estimator, MovingHorizon)
    assert type(estimator.solver).__name__ == WINDOW_SOLVERS[(config.solver, family)]
    assert estimator.settings.horizon == (0 if variant == "n0" else 10)
    assert isinstance(estimator.family, BloeschFamily if family == "bloesch" else HartleyFamily)
    if config.solver == "reference_gn":
        assert type(estimator.options) is ReferenceOptions and estimator.options.policy == load_policy(policy)


def test_the_matrix_runs_every_estimator_on_every_log():
    """
    B1 on every solver with its variants; every G1 log on every estimator and both lines, and through the 23-DoF
    description on the kernel; a run's noise is its robot's, the 23-DoF's the 29-DoF's.
    """
    estimators = ("bloesch_ekf", "hartley_inekf", "bloesch_mhe_gn", "hartley_inmhe_gn")
    for dataset in ["b1", *G1]:
        for e in estimators:
            assert f"{dataset}_{e}" in RUNS
        for e in ("bloesch_mhe", "hartley_inmhe"):
            for solver in ("fatrop", "acados"):
                assert f"{dataset}_{e}_{solver}" in RUNS
    has_23dof = (ROBOTS / "g1_23dof" / "robot.yaml").is_file()
    for dataset in G1:
        if has_23dof:
            for e in estimators:
                assert f"{dataset}_{e}_23dof" in RUNS
    for e in ("bloesch_ekf", "hartley_inekf", "bloesch_mhe_gn", "hartley_inmhe_gn"):
        assert {f"b1_{e}_hand_tuned", f"b1_{e}_still15"} <= set(RUNS)


def test_a_runs_values_are_its_robots_for_its_model_from_its_source(monkeypatch):
    """
    run_values asks for the robot the log is read through, the estimator's model and the run's noise source.
    """
    import legged_estimation.pipeline as pipeline

    asked = []
    monkeypatch.setattr(pipeline, "load_estimation", lambda *args: asked.append(args))
    cases = [(RUNS["b1_bloesch_ekf_hand_tuned"], ("b1", "bloesch", "hand_tuned")),
             (RUNS["b1_hartley_inmhe_gn"], ("b1", "hartley", "calibrated")),
             (replace(RUNS["b1_hartley_inekf"], robot="g1_29dof"), ("g1_29dof", "hartley", "calibrated"))]
    if "g1_walk_hartley_inekf_23dof" in RUNS:
        cases.append((RUNS["g1_walk_hartley_inekf_23dof"], ("g1_23dof", "hartley", "calibrated")))
    if "g1_run_bloesch_ekf" in RUNS:
        cases.append((RUNS["g1_run_bloesch_ekf"], ("g1_29dof", "bloesch", "calibrated")))
    for config, _ in cases:
        run_values(config)
    assert asked == [expected for _, expected in cases]


def test_the_noise_values_are_each_models_and_sources_and_a_robot_may_share_anothers(tmp_path):
    """
    estimation.yaml's noise blocks by model and source, read strictly; same_as reads the other robot's.
    """
    from legged_estimation.paths import ROBOTS

    lines = (ROBOTS / "b1" / "estimation.yaml").read_text().split("\n")
    values, block = {"bloesch": "1.0e-6", "hartley": "2.0e-6", "hand_tuned": "3.0e-6"}, None
    for i, line in enumerate(lines):  # each block's gyro density set apart, B1's file otherwise as it is
        if line.strip().rstrip(":") in values and line.endswith(":"):
            block = line.strip().rstrip(":")
        elif line.strip().startswith("sigma2_w: "):
            lines[i] = line[:line.index("sigma2_w: ")] + f"sigma2_w: {values[block]}"
    text = "\n".join(lines)
    assert text.count("sigma2_w: ") == 3
    for robot, body in (("one", text), ("two", "same_as: one\n")):
        (tmp_path / robot).mkdir()
        (tmp_path / robot / "estimation.yaml").write_text(body)
    for robot in ("one", "two"):
        got = {(f, s): load_estimation(robot, f, s, tmp_path).imu.sigma2_w for f in ("bloesch", "hartley")
               for s in ("calibrated", "hand_tuned")}
        assert got == {("bloesch", "calibrated"): 1e-6, ("hartley", "calibrated"): 2e-6,
                       ("bloesch", "hand_tuned"): 3e-6, ("hartley", "hand_tuned"): 3e-6}, robot
    with pytest.raises(ValueError, match="family"):
        load_estimation("one", "nobody", "calibrated", tmp_path)
    with pytest.raises(ValueError, match="source"):
        load_estimation("one", "hartley", "tuned", tmp_path)
    (tmp_path / "one" / "estimation.yaml").write_text(text + "extra: 1.0\n")
    with pytest.raises(ValueError, match="unknown key"):
        load_estimation("one", "hartley", "calibrated", tmp_path)


def test_the_back_ends_settings_are_the_estimator_files():
    assert load_yaml(CONFIGS / "estimators" / "bloesch_mhe.yaml")["solver"] == {
        "fatrop": {"tolerance": 1e-8, "max_iter": 50}, "acados": {"tolerance": 1e-5, "max_steps": 20}}
    assert "solver" not in load_yaml(CONFIGS / "estimators" / "hartley_inmhe.yaml")


@pytest.mark.parametrize("groups,variants,message", [
    ([_group(variants=("nope",))], None, r"no variant 'nope'"),
    ([_group(variants=("bad",))], {"bad": {"estimator": {"bad_key": 1.0}}}, r"run b1_hartley_inekf_bad.*bad_key"),
    ([_group(variants=("bad",))], {"bad": {"estimator": {"recentre_radius_m": 30}}},
     r"run b1_hartley_inekf_bad.*recentre_radius_m"),
    ([_group(variants=("bad",))], {"bad": {"noise": "tuned"}}, r"noise.*not one of"),
    ([_group(variants=("bad",))], {"bad": {"colour": "red"}}, r"unknown key"),
    ([_group(), _group()], None, r"b1_hartley_inekf is defined twice"),
    ([{**_group(), "datasets": ["nope_*"]}], None, r"no dataset matches 'nope_\*'"),
    ([_group(solver="ipopt")], None, r"solver 'ipopt' is not one of"),
    ([_group()], {"plain": {"noise": "hand_tuned"}}, r"plain is the run without a variant")])
def test_a_mistake_in_the_matrix_names_its_run(tmp_path, groups, variants, message):
    path = _matrix(tmp_path, groups, variants)
    with pytest.raises(ValueError, match=message) as refused:
        load_runs(path)
    assert str(path) in str(refused.value)


def test_an_unknown_run_is_refused():
    with pytest.raises(ValueError, match="no run 'b1_kalman'.*--list"):
        load_run("b1_kalman")


def test_a_policy_that_needs_a_cost_is_refused_on_hartleys_kernel():
    config = make_run("here", "x", "b1", "hartley_inmhe", "gn", "truth_at_start", {"policy": "bloesch"})
    with pytest.raises(ValueError, match="no cost: a BloeschGN policy cannot backtrack") as refused:
        build_estimator(config, run_values(config))
    assert str(refused.value).startswith("here")


def test_a_policy_too_long_for_the_kernel_is_refused_when_built(monkeypatch):
    import legged_estimation.pipeline as pipeline
    from legged_estimation.inference.policies import Converged

    config = make_run("here", "x", "b1", "hartley_inmhe", "gn", "truth_at_start")
    monkeypatch.setattr(pipeline, "load_policy", lambda name: Converged(1e-10, 1e-6, 65, True, 1e-3))
    with pytest.raises(ValueError, match="at most 64 steps") as refused:
        build_estimator(config, run_values(config))
    assert str(refused.value).startswith("here")


@pytest.mark.parametrize("name,session", [("b1_hartley_inmhe_gn", "HartleySession"),
                                          ("b1_bloesch_mhe_gn_p3", "BloeschSession")])
def test_a_gn_runs_record_names_its_session(name, session):
    assert resolved_solver(RUNS[name])["solver_class"] == session


def test_a_window_estimator_refuses_no_solver_and_a_filter_refuses_one():
    with pytest.raises(ValueError, match="here.*no window solver"):
        config = make_run("here", "x", "b1", "hartley_inmhe", "none", "origin")
        build_estimator(config, run_values(config))
    with pytest.raises(ValueError, match="here.*a filter"):
        config = make_run("here", "x", "b1", "hartley_inekf", "reference_gn", "origin")
        build_estimator(config, run_values(config))


@pytest.mark.parametrize("name", ["converged", "p3", "bloesch", "one_step"])
def test_every_policy_loads_and_an_unknown_one_is_refused(name):
    assert load_policy(name) is not None
    with pytest.raises(ValueError, match="no stopping policy"):
        load_policy("absent")


def test_a_stopping_policy_a_run_names_is_checked_with_the_run_named():
    config = make_run("here", "x", "b1", "hartley_inmhe", "reference_gn", "origin", {"policy": "nope"})
    with pytest.raises(ValueError, match="here.*no stopping policy 'nope'"):
        build_estimator(config, run_values(config))


def test_the_radius_comes_from_the_estimators_file():
    config = RUNS["b1_hartley_inekf"]
    assert build_estimator(config, run_values(config)).settings.recentre_radius_m == 30.0


def test_the_filter_and_the_window_of_hartley_share_their_working_frame_radius():
    """
    The N = 0 match needs both in one frame, and B1's base never reaches the radius, so no run on it would show a
    difference.
    """
    filter_file = load_yaml(CONFIGS / "estimators" / "hartley_inekf.yaml")
    window_file = load_yaml(CONFIGS / "estimators" / "hartley_inmhe.yaml")
    assert filter_file["recentre_radius_m"] == window_file["recentre_radius_m"]
    config = RUNS["b1_hartley_inmhe_reference_gn"]
    assert build_estimator(config, run_values(config)).family.recentre_radius_m == window_file["recentre_radius_m"]
    pair = [RUNS[name].settings["recentre_radius_m"]
            for name in ("b1_hartley_inekf", "b1_hartley_inmhe_reference_gn_n0")]
    assert pair[0] == pair[1] == window_file["recentre_radius_m"]


def test_the_registry_gives_the_reference_solver_its_policy_and_nothing_else():
    """
    The registry's choice is pinned here.
    """
    policy = load_policy("converged")
    solver, options = solver_and_options("reference_gn", "hartley", policy)
    assert type(solver) is ReferenceGN and options == ReferenceOptions(policy) and options.policy is policy
    with pytest.raises(ValueError, match="no window solver 'ipopt'"):
        solver_and_options("ipopt", "hartley", policy)


def test_the_solver_numbers_count_failures_and_statuses():
    seconds = np.array([1e-3, 2e-3, 3e-3, 4e-3])
    numbers = solver_numbers(seconds, np.array([2, 4, 3, 7]),
                             np.array(["converged", "converged", "converged", "invalid"]),
                             np.array([True, True, True, False]))
    assert numbers["failures"] == 1 and numbers["it_max"] == 7 and numbers["it"] == 4.0 and numbers["ms"] == 2.5
    assert numbers["status"] == {"converged": 3, "invalid": 1}


def test_the_frame_maps_of_bloesch(rng):
    m = 3
    x = bstate.State(p=rng.normal(size=3), v=rng.normal(size=3), R_WB=so3.exp(rng.normal(size=3)),
                     feet=rng.normal(size=(m, 3)), b_a=rng.normal(size=3), b_w=rng.normal(size=3))
    R_z, t = so3.exp(np.array([0.0, 0.0, 0.7])), rng.normal(size=3)
    d = 1e-3 * rng.normal(size=bstate.dim(m))
    moved = bstate.in_frame(x, R_z, t)
    # the error of the moved state is the mapped error: boxplus commutes with the frame change
    lhs = bstate.in_frame(bstate.boxplus(x, d), R_z, t)
    rhs = bstate.boxplus(moved, bstate.frame_map(R_z, m) @ d)
    assert np.abs(lhs.pack() - rhs.pack()).max() <= 1e-14
    assert np.array_equal(moved.b_w, x.b_w) and np.array_equal(moved.b_a, x.b_a)


def test_the_frame_maps_of_hartley(rng):
    legs = (2, 0, 1)
    m = len(legs)
    x = hstate.State(R_WB=so3.exp(rng.normal(size=3)), v=rng.normal(size=3), p=rng.normal(size=3),
                     feet=rng.normal(size=(m, 3)), legs=legs, b_w=rng.normal(size=3), b_a=rng.normal(size=3))
    R_z, t = so3.exp(np.array([0.0, 0.0, -1.1])), rng.normal(size=3)
    d = 1e-3 * rng.normal(size=hstate.dim(m))
    moved = hstate.in_frame(x, R_z, t)
    lhs = hstate.in_frame(hstate.boxplus(x, d), R_z, t)
    rhs = hstate.boxplus(moved, hstate.frame_map(R_z, t, m) @ d)
    assert np.abs(lhs.pack() - rhs.pack()).max() <= 1e-14
    assert moved.legs == legs
    assert np.array_equal(hstate.frame_map(np.eye(3), t, m), hstate.adjoint_translation(t, m))


def test_a_run_holds_what_the_estimator_held():
    """
    run_estimator against a loop stepped by hand, bit for bit: every sample once, from the first to the last, through
    the protocol's working frame.
    """
    log = make_hartley(steps=40, seed=2, dropouts=1)
    run = run_estimator(HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics)),
                        log.inputs, log.x0,
                        log.P0, 0)
    f = HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics))
    f.start(log.x0, log.P0)
    assert len(run.p) == log.inputs.steps == 41
    for k in range(log.inputs.steps):
        report = f.step(log.inputs.step(k, 0))
        x, _ = f.newest()
        xs = x.to_bloesch(4)
        assert np.array_equal(run.p[k], xs.p) and np.array_equal(run.R[k], xs.R_WB), k
        assert np.array_equal(run.nu[k], report.nu, equal_nan=True), k
    assert np.array_equal(run.iterations, np.zeros(41, dtype=int)) and np.array_equal(run.seconds, np.zeros(41))


def test_a_run_that_fails_keeps_its_steps_before_the_failure():
    """
    With keep_failure, an estimator that raises at a step ends the run there: the rows before it are the full run's,
    and the failure names the sample and the error; without it, the error is raised.
    """
    log = make_hartley(steps=40, seed=2, dropouts=1)

    class Failing(HartleyInEKF):
        def step(self, inputs: object) -> object:
            if inputs.k == 25:
                raise np.linalg.LinAlgError("the innovation covariance is not positive definite")
            return super().step(inputs)

    def make(kind: type) -> HartleyInEKF:
        return kind(InekfSettings(RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics))

    full = run_estimator(make(HartleyInEKF), log.inputs, log.x0, log.P0, 0)
    cut = run_estimator(make(Failing), log.inputs, log.x0, log.P0, 0, keep_failure=True)
    assert cut.failure == {"k": 25, "rows": 25, "error": "LinAlgError: the innovation covariance is not positive "
                                                        "definite"}
    assert len(cut.p) == 25 and np.array_equal(cut.p, full.p[:25]) and np.array_equal(cut.P_vth, full.P_vth[:25])
    assert all(len(v) == 25 for k, v in cut.arrays().items() if k != "k0")
    with pytest.raises(np.linalg.LinAlgError):
        run_estimator(make(Failing), log.inputs, log.x0, log.P0, 0)


def _short_recording(signal: bool):
    """
    A short log of the B1 model held by known forces (tests/frontend_logs.py), with or without the robot's reading, no
    truth, on the B1 dataset's description with no accelerometer scale and a still window of its first 0.1 s.
    """
    from frontend_logs import armature_of, consistent_log

    from legged_estimation.data.dataset import load_dataset_spec
    from legged_estimation.data.log import Recording
    from legged_estimation.robot.description import load_robot
    from legged_estimation.robot.dynamics import Dynamics
    from legged_estimation.robot.kinematics import Kinematics

    robot = load_robot("b1")
    forces = np.broadcast_to([[3.0, -2.0, 160.0], [-4.0, 1.0, 170.0], [2.0, 2.0, 150.0], [0.0, -3.0, 180.0]],
                             (120, 4, 3)).copy()
    forces[40:80, 1] *= 0.1
    log = consistent_log(Dynamics(robot, armature_kgm2=armature_of(robot)), Kinematics(robot), forces, repeats=(30,))
    log = replace(log, contact_signal=np.linalg.norm(forces, axis=2) if signal else None)
    spec = load_dataset_spec("b1")
    spec = replace(spec, imu=replace(spec.imu, accel_scale="none"), still_window_s=(0.0, 0.1), startup_still_s=0.1,
                   frontend=replace(spec.frontend, armature_kgm2=armature_of(robot)))
    return Recording(sensors=log, truth=None, spec=spec)


def test_the_inputs_are_the_front_ends_with_or_without_the_reading():
    """
    The inputs read the joints and the IMU only: they are the same field for field whether or not the log holds the
    robot's reading, and their flags and slip density are the front end's from the still window's start.
    """
    from legged_estimation.data.frontend import run_frontend
    from legged_estimation.pipeline import build_inputs

    with_reading, without = _short_recording(True), _short_recording(False)
    (_, a), (_, b) = build_inputs(with_reading), build_inputs(without)
    for name in a.__dataclass_fields__:
        x, y = getattr(a, name), getattr(b, name)
        assert (x is None and y is None) or np.array_equal(x, y), name
    from legged_estimation.data.preprocessing import still_slice

    trace = run_frontend(without.sensors, without.spec.frontend, 1.0, still=still_slice(without.sensors, without.spec))
    assert np.array_equal(a.contact, trace.contact) and np.array_equal(a.slip_scale, trace.slip_scale)
    assert not a.contact[:, 1].all() and a.contact[1:, 0].all() and not a.contact[0].any()  # stance from sample 1
    assert a.joint_stale[30] and a.kin_use[30].sum() == (~a.contact[30]).sum()


def test_a_run_reads_its_robot_through_the_datasets_mounting():
    """
    A dataset's IMU mounting reaches the description the log is read through, and inputs built with another one are
    refused.
    """
    from legged_estimation.data.preprocessing import prepare_inputs

    recording = _short_recording(False)
    turned = replace(recording.spec, imu=replace(recording.spec.imu, mounting_rpy_rad=(0.0, 0.01, 0.0)))
    with pytest.raises(ValueError, match="mounted at"):
        prepare_inputs(recording.sensors, turned)
    from legged_estimation.data.dataset import load_dataset_spec

    b1 = load_dataset_spec("b1")
    tilted = load_dataset_spec("b1", overrides={"imu": {"mounting_rpy_rad": [0.01, -0.02, 0.0]}})
    assert tilted.imu.mounting_rpy_rad == (0.01, -0.02, 0.0) and tilted.imu.lag_s == b1.imu.lag_s
    if (DATASETS / "g1_walk" / "dataset.yaml").is_file():
        spec = load_dataset_spec("g1_walk")
        assert spec.imu.mounting_rpy_rad == (-0.0228585694737, 0.0267719215062, -0.000923111872717)
        flat = load_dataset_spec("g1_walk", overrides={"imu": {"mounting_rpy_rad": [0.0, 0.0, 0.0]}})
        assert flat.imu.mounting_rpy_rad == (0.0, 0.0, 0.0) and flat.imu.lag_s == spec.imu.lag_s
        if (ROBOTS / "g1_23dof" / "robot.yaml").is_file():
            assert load_dataset_spec("g1_walk", robot="g1_23dof").imu == spec.imu


@pytest.mark.b1
def test_on_b1_the_inputs_are_the_front_ends(b1_recording, b1_inputs):
    """
    On B1 the inputs' flags and slip density are the front end's from the still window's start, 1 s, and the run starts
    2 s later.
    """
    from legged_estimation.data.frontend import run_frontend
    from legged_estimation.data.preprocessing import still_slice, still_window

    sw = still_window(b1_recording.sensors, b1_recording.spec)
    assert (sw.start, sw.end) == (200, 600)
    trace = run_frontend(b1_recording.sensors, b1_recording.spec.frontend, sw.accel_scale, start=sw.start,
                         still=still_slice(b1_recording.sensors, b1_recording.spec))
    assert np.array_equal(b1_inputs.contact, trace.contact) and np.array_equal(b1_inputs.slip_scale, trace.slip_scale)
    assert not b1_inputs.contact[:200].any() and b1_inputs.contact[sw.end].all()
