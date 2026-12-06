r"""
Fatrop through CasADi on the two windows: Bloesch's NLP reaches the reference Gauss-Newton's minimum, and each QP of
Hartley's outer loop is one reference Gauss-Newton step; over whole synthetic logs both estimators are the reference's
step for step; the run files name the solver and its options; and the process maps conda's Fatrop and BLASFEO only.
"""

from __future__ import annotations

import numpy as np
import pytest

from bounds import assert_cmp
from comparisons import base_distance, larger
from window_logs import BLOESCH, BLOESCH_POLISH, HARTLEY, SHARE, bloesch_windows, hartley_windows, sample
from legged_estimation.estimators.bloesch_mhe import bloesch_mhe
from legged_estimation.estimators.hartley_inmhe import hartley_inmhe
from legged_estimation.estimators.moving_horizon import WindowSettings
from legged_estimation.inference.fatrop.bloesch import FatropBloesch, FatropBloeschOptions
from legged_estimation.inference.fatrop.hartley import FatropHartley, FatropHartleyOptions
from legged_estimation.inference.native.guard import check_mapped, expected_libraries
from legged_estimation.inference.policies import Fixed
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions
from legged_estimation.inference.window_metric import distance, reference_metric
from legged_estimation.pipeline import build_estimator, load_run, resolved_solver, run_estimator, run_values
from settings import RECENTRE_RADIUS_M

pytestmark = pytest.mark.fatrop
HARTLEY_FATROP = FatropHartleyOptions(HARTLEY)


def _bloesch_options(windows, tolerance: float = 1e-8) -> FatropBloeschOptions:
    return FatropBloeschOptions(tolerance, 50)


def _largest_distance(ours, theirs) -> float:
    """
    Returns the largest squared distance of the base and the biases over a run, in the reference's covariance.
    """
    a, b = theirs.arrays(), ours.arrays()
    worst = 0.0
    for j in range(len(a["p"])):
        worst = larger(worst, base_distance(a, b, j))
    return worst


@pytest.mark.parametrize("layout,share", [("quadruped", None), ("biped", None), ("biped", SHARE)])
def test_bloeschs_nlp_reaches_the_references_minimum(layout, share):
    windows = bloesch_windows(layout, 5, share)[0]
    options = _bloesch_options(windows)
    solver = FatropBloesch()
    worst = 0.0
    for window in sample(windows, 25):
        out = solver.solve(window, options)
        assert out.success, out.status
        reference = ReferenceGN().solve(window, ReferenceOptions(BLOESCH_POLISH)).problem
        worst = larger(worst, distance(out.problem, reference, reference_metric(reference.normalized())))
    assert_cmp(f"fatrop.bloesch.{layout}.{share}.window", worst, 1e-5, note="posterior standard deviations")


@pytest.mark.parametrize("layout,share", [("quadruped", None), ("biped", None), ("biped", SHARE)])
@pytest.mark.parametrize("steps", [1, 3])
def test_k_qps_of_hartleys_loop_are_the_references_k_steps(layout, share, steps):
    worst = 0.0
    for window in sample(hartley_windows(layout, 5, share)[0], 10):
        out = FatropHartley().solve(window, FatropHartleyOptions(Fixed(steps)))
        assert out.success and out.iterations == steps
        reference = ReferenceGN().solve(window, ReferenceOptions(Fixed(steps))).problem
        worst = larger(worst, distance(out.problem, reference, reference_metric(reference.normalized())))
    assert_cmp(f"fatrop.hartley.{layout}.{share}.steps{steps}", worst, 1e-7,
               note="posterior standard deviations; the QP solved to Fatrop's tol 1e-12")


@pytest.mark.parametrize("layout,share", [("quadruped", None), ("biped", None), ("biped", SHARE)])
@pytest.mark.parametrize("horizon", [0, 5])
def test_hartley_on_fatrop_is_the_reference(layout, share, horizon):
    log = hartley_windows(layout, horizon, share, steps=200)[1]

    def run(solver, options):
        est = hartley_inmhe(WindowSettings(horizon), RECENTRE_RADIUS_M, log.imu, log.slip, log.kinematics, solver,
                            options)
        return run_estimator(est, log.inputs, log.x0, log.P0, 0)

    ours, theirs = run(FatropHartley(), HARTLEY_FATROP), run(ReferenceGN(), ReferenceOptions(HARTLEY))
    assert ours.success.all()
    assert_cmp(f"run.hartley.{layout}.{share}.n{horizon}", _largest_distance(ours, theirs), 1e-14,
               note="d^T P^-1 d, each step")


@pytest.mark.parametrize("layout,share", [("quadruped", None), ("biped", None), ("biped", SHARE)])
@pytest.mark.parametrize("horizon", [0, 5])
def test_bloesch_on_fatrop_is_the_reference(layout, share, horizon):
    windows, log = bloesch_windows(layout, horizon, share, steps=200)
    options = _bloesch_options(windows)

    def run(solver, opts):
        est = bloesch_mhe(WindowSettings(horizon), log.imu, log.slip, log.kinematics, solver, opts)
        return run_estimator(est, log.inputs, log.x0, log.P0, 0)

    ours, theirs = run(FatropBloesch(), options), run(ReferenceGN(), ReferenceOptions(BLOESCH))
    assert ours.success.all()
    assert_cmp(f"run.bloesch.{layout}.{share}.n{horizon}", _largest_distance(ours, theirs), 1e-11,
               note="d^T P^-1 d, each step")


def test_a_qp_that_fails_is_the_loops_failure(monkeypatch):
    """
    At the first step it raises, as the reference's first factorization does; at a later one the loop's policy decides.
    """
    solver = FatropHartley()
    real, calls = solver.qp, []

    def failing(*args):
        calls.append(1)
        if len(calls) > limit:
            raise np.linalg.LinAlgError("Fatrop's status 3")
        return real(*args)

    monkeypatch.setattr(solver, "qp", failing)
    limit = 0
    with pytest.raises(np.linalg.LinAlgError, match="status 3"):
        solver.solve(hartley_windows()[0][40], HARTLEY_FATROP)
    calls.clear()
    limit = 1
    out = solver.solve(hartley_windows()[0][40], HARTLEY_FATROP)
    assert not out.success and len(calls) == 2


def test_step_priors_window_is_refused():
    from dataclasses import replace

    window = replace(hartley_windows()[0][40], kinematic_linearization="step_prior")
    with pytest.raises(ValueError, match="kinematic_linearization current only"):
        FatropHartley().solve(window, HARTLEY_FATROP)


def test_options_are_checked():
    with pytest.raises(ValueError, match="max_iter"):
        FatropBloeschOptions(1e-8, 0)


@pytest.mark.parametrize("name,solver_class", [("b1_hartley_inmhe_fatrop", "FatropHartley"),
                                               ("b1_bloesch_mhe_fatrop", "FatropBloesch")])
def test_a_run_names_its_solver_and_options(name, solver_class):
    config = load_run(name)
    resolved = resolved_solver(config)
    assert resolved["solver_class"] == solver_class
    estimator = build_estimator(config, run_values(config))
    assert type(estimator.solver).__name__ == solver_class and estimator.settings.horizon == config.settings["horizon"]
    if solver_class == "FatropBloesch":
        assert resolved["options"]["tolerance"] == estimator.options.tolerance
    else:
        assert estimator.options == FatropHartleyOptions(estimator.options.policy)


def test_a_block_with_an_unknown_setting_is_refused():
    config = load_run("b1_bloesch_mhe_fatrop")
    settings = {**config.settings, "solver": {**config.settings["solver"],
                                              "fatrop": {**config.settings["solver"]["fatrop"], "speed": 1.0}}}
    with pytest.raises(ValueError, match="speed"):
        build_estimator(type(config)(**{**config.__dict__, "settings": settings}), run_values(config))
    hartley = load_run("b1_hartley_inmhe_fatrop")
    settings = {**hartley.settings, "solver": {"fatrop": {"tolerance": 1e-8}}}
    with pytest.raises(ValueError, match="no solver.fatrop"):
        build_estimator(type(hartley)(**{**hartley.__dict__, "settings": settings}), run_values(hartley))


def test_the_registry_gives_each_family_its_solver_and_settings():
    from legged_estimation.inference.registry import solver_and_options

    solver, options = solver_and_options("fatrop", "hartley", HARTLEY, {})
    assert type(solver) is FatropHartley and options == HARTLEY_FATROP
    solver, options = solver_and_options("fatrop", "bloesch", BLOESCH, {"tolerance": 1e-8, "max_iter": 50})
    assert type(solver) is FatropBloesch and options == FatropBloeschOptions(1e-8, 50)


def test_this_process_maps_condas_fatrop_and_blasfeo_only():
    FatropHartley().solve(hartley_windows()[0][40], HARTLEY_FATROP)
    assert check_mapped("fatrop") == expected_libraries("fatrop")


def test_building_a_solver_claims_the_process_and_checks_the_maps_before_and_after(monkeypatch):
    from legged_estimation.inference.fatrop import ocp

    events = []
    monkeypatch.setattr(ocp, "claim", lambda backend: events.append(("claim", backend)))
    monkeypatch.setattr(ocp, "check_mapped", lambda backend: events.append(("check", backend)))
    real = ocp.ca.nlpsol
    monkeypatch.setattr(ocp.ca, "nlpsol", lambda *a, **k: (events.append(("build", a[0])), real(*a, **k))[1])
    FatropHartley().qp(4, 2, *_one_qp())
    assert [e[0] for e in events] == ["claim", "check", "build", "check"]
    assert events[0][1] == events[1][1] == events[3][1] == "fatrop"


def _one_qp():
    from legged_estimation.problems.hartley.slots import slot_stages, stage_states

    window = next(w for w in hartley_windows()[0] if len(w.nodes) == 2)
    stages = slot_stages(window)
    return stage_states(stages, stages.window, stages.window.linearize())
