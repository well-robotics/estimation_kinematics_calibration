r"""
The two window estimators on acados over whole logs, against the same estimators on the reference Gauss-Newton: each
step's distance in the run's own covariance, on m = 2, on a correlated biped, on four contacts; and the configuration's
path: the run files, the Jacobi scale by the contacts' names, a build that links what it must.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from comparisons import base_distance, larger
from contact_order import PERMUTED, assert_contacts_change, b1_from_its_still_window, worst_field_difference
from legged_estimation.estimators.bloesch_mhe import bloesch_mhe
from legged_estimation.estimators.hartley_inmhe import hartley_inmhe
from legged_estimation.estimators.moving_horizon import WindowSettings
from legged_estimation.inference.acados.bloesch import AcadosBloesch, AcadosBloeschOptions
from legged_estimation.inference.acados.hartley import AcadosHartley, AcadosHartleyOptions
from legged_estimation.inference.acados import stages as stages_module
from legged_estimation.inference.acados.stages import STAGES, StageSolver, directory_of, solver_name
from legged_estimation.inference.native import cache
from legged_estimation.inference.native.acados import compile_flags, template
from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions
from legged_estimation.pipeline import (build_estimator, build_inputs, initial_estimate, load_run, make_run,
                                        resolved_solver, run_config, run_estimator, run_values)
from legged_estimation.provenance import GENERATED_PREFIXES, mapped_libraries
from settings import RECENTRE_RADIUS_M
from window_logs import BLOESCH, HARTLEY, SHARE, bloesch_windows, hartley_windows
from bounds import assert_cmp

pytestmark = pytest.mark.acados
STEPS_B1 = 2500


def _bloesch_options(windows) -> AcadosBloeschOptions:
    return AcadosBloeschOptions(1e-5, 20)


def _hartley_run(log, horizon: int, solver, options):
    return run_estimator(hartley_inmhe(WindowSettings(horizon), RECENTRE_RADIUS_M, log.imu, log.slip,
                                       log.kinematics, solver, options, "current"), log.inputs, log.x0,
                         log.P0, 0)


def _bloesch_run(log, horizon: int, solver, options):
    return run_estimator(bloesch_mhe(WindowSettings(horizon), log.imu, log.slip, log.kinematics,
                                     solver, options), log.inputs, log.x0, log.P0, 0)


def _largest_distance(ours, theirs) -> float:
    """
    Returns the largest squared distance of the base and the biases over a run, in the reference's covariance.
    """
    a, b = theirs.arrays(), ours.arrays()
    worst = 0.0
    for j in range(len(a["p"])):
        worst = larger(worst, base_distance(a, b, j))
    return worst


@pytest.mark.parametrize("layout,share,pattern", [("quadruped", None, None), ("biped", None, None),
                                                  ("biped", SHARE, None), ("biped", SHARE, "four")])
@pytest.mark.parametrize("horizon", [0, 5])
def test_hartley_on_acados_is_the_reference(layout, share, pattern, horizon):
    """
    On a whole log the correlated trot cannot show its noise, as its cross block lies at one sample; four carries the
    correlation across its contact changes, which its dropouts make.
    """
    log = hartley_windows(layout, horizon, share, steps=200, pattern=pattern)[1]
    ours = _hartley_run(log, horizon, AcadosHartley(), AcadosHartleyOptions(HARTLEY))
    theirs = _hartley_run(log, horizon, ReferenceGN(), ReferenceOptions(HARTLEY))
    assert ours.success.all()
    assert_cmp(f"run.hartley.{layout}.{share}.{pattern or 'contact_changes'}.n{horizon}",
               _largest_distance(ours, theirs), 1e-14, note="d^T P^-1 d, each step")


@pytest.mark.parametrize("layout,share,holes", [("quadruped", None, 0.0), ("biped", None, 0.0), ("biped", SHARE, 0.0),
                                                ("quadruped", None, 0.1), ("biped", None, 0.1)])
@pytest.mark.parametrize("horizon", [0, 5])
def test_bloesch_on_acados_is_the_reference(layout, share, holes, horizon):
    windows, log = bloesch_windows(layout, horizon, share, steps=200, holes=holes)
    options = _bloesch_options(windows)
    solver = AcadosBloesch()
    ours = _bloesch_run(log, horizon, solver, options)
    theirs = _bloesch_run(log, horizon, ReferenceGN(), ReferenceOptions(BLOESCH))
    assert ours.success.all()
    assert_cmp(f"run.bloesch.{layout}.{share}.{holes}.n{horizon}", _largest_distance(ours, theirs), 1e-11,
               note="d^T P^-1 d, each step")


@pytest.mark.parametrize("name,solver_class", [("b1_hartley_inmhe_acados", "AcadosHartley"),
                                               ("b1_bloesch_mhe_acados", "AcadosBloesch")])
def test_a_run_names_its_solver_and_options(name, solver_class):
    config = load_run(name)
    resolved = resolved_solver(config)
    assert resolved["solver_class"] == solver_class and config.solver == "acados"
    estimator = build_estimator(config, run_values(config))
    assert type(estimator.solver).__name__ == solver_class and estimator.settings.horizon == 10
    if solver_class == "AcadosBloesch":
        assert (resolved["options"]["tolerance"], resolved["options"]["max_steps"]) == (1e-5, 20)
    else:
        assert estimator.options.policy == HARTLEY


def test_a_block_with_an_unknown_setting_is_refused():
    from legged_estimation.config import Reader
    from legged_estimation.pipeline import _acados_settings

    with pytest.raises(ValueError, match="surprise"):
        _acados_settings(Reader({"acados": {"tolerance": 1e-5, "max_steps": 20, "surprise": 1}}, "here"), "bloesch")
    assert _acados_settings(Reader({}, "here"), "hartley") == {}
    with pytest.raises(ValueError, match="no solver.acados"):
        _acados_settings(Reader({"acados": {"tolerance": 1e-5}}, "here"), "hartley")


@pytest.mark.parametrize("family,m", [("hartley", 4), ("hartley", 2), ("bloesch", 4)])
@pytest.mark.parametrize("one_state", [False, True])
def test_a_build_records_and_links_what_it_must(family, m, one_state):
    directory = Path(directory_of(family, m, one_state))
    name = solver_name(family, m, one_state)
    record = json.loads((directory / "BUILD.json").read_text())
    assert record["name"] == name and record["options"]["m"] == m and record["options"]["hessian"] == "GAUSS_NEWTON"
    assert "libacados.so" in record["needed"] and not any("fatrop" in n for n in record["needed"])
    assert record["toolchain"]["cmake"].startswith("cmake version")
    assert (directory / f"libacados_ocp_solver_{name}.so").exists() and not (directory / "cmake").exists()
    assert all(flag in (directory / "CMakeLists.txt").read_text() for flag in compile_flags())
    assert record["compile_flags"] == list(compile_flags()) and record["casadi"]
    assert len(record["renderer_sha256"]) == 64


def test_a_build_does_not_change_between_two_calls():
    """
    Past the cache of this process: the key is computed again, from the real template's description.
    """
    args = ("hartley", 4, False)
    assert directory_of.__wrapped__(*args) == directory_of(*args)


def test_a_published_entry_is_loaded_as_it_is(monkeypatch):
    """
    acados would otherwise compile it again in place, at its own -O2: nothing here may get so far as to ask, and nothing
    of such a build lies in the entry.
    """
    acados = template()
    directories = {one_state: Path(directory_of("hartley", 4, one_state))
                   for one_state in (False, True)}

    def refuse(*_, **__):
        raise AssertionError("acados was asked to reuse, generate or build a published entry")

    monkeypatch.setattr(acados.AcadosOcpSolver, "is_code_reuse_possible", staticmethod(refuse))
    monkeypatch.setattr(acados.AcadosOcpSolver, "generate", staticmethod(refuse))
    monkeypatch.setattr(acados.AcadosOcpSolver, "build", staticmethod(refuse))
    for one_state, n in ((False, 3), (True, 1)):
        solver = StageSolver("hartley", 4, n)
        assert solver.solver.generated is False
        directory = directories[one_state]
        cache._check_entry(directory)  # nothing lies beside the solver that its build did not leave
        name = solver_name("hartley", 4, one_state)
        assert not (directory / "Makefile").exists() and not (directory / f"{name}.json").exists()
        assert not list(directory.rglob("*.o"))


def test_what_is_mapped_is_checked_after_a_solver_loads(monkeypatch):
    calls = []

    def check(backend: str) -> None:
        name = solver_name("hartley", 4, False)
        assert any(name in path for path in mapped_libraries(GENERATED_PREFIXES))
        calls.append(backend)

    monkeypatch.setattr(stages_module, "check_mapped", check)
    StageSolver("hartley", 4, 4)
    assert calls == ["acados"]


@pytest.mark.parametrize("estimator,overrides,message", [
    ("bloesch_mhe", {"horizon": STAGES + 1}, "horizon 65"),
    ("hartley_inmhe", {"horizon": STAGES + 1}, "horizon 65"),
    ("hartley_inmhe", {"policy": "bloesch"}, "cannot backtrack")])
def test_a_run_the_generated_solvers_cannot_hold_is_refused_when_built(estimator, overrides, message):
    config = make_run("here", "x", "b1", estimator, "acados", "truth_at_start", overrides)
    with pytest.raises(ValueError, match=message):
        build_estimator(config, run_values(config))


def test_settings_the_generated_solvers_cannot_hold_are_refused_when_read():
    from legged_estimation.config import Reader
    from legged_estimation.pipeline import _solver, _check_for_acados

    hartley = {"policy": "converged"}
    with pytest.raises(ValueError, match="horizon 65"):
        _check_for_acados(STAGES + 1, "hartley", hartley, "here")
    _check_for_acados(STAGES, "hartley", hartley, "here")
    _check_for_acados(STAGES, "bloesch", {}, "here")
    with pytest.raises(ValueError, match="here: solver has no back-end"):
        _solver(Reader({"acadoss": {}}, "there"), "reference_gn", "hartley", "converged", "here")


@pytest.mark.b1
@pytest.mark.parametrize("name", ["b1_hartley_inmhe_acados", "b1_bloesch_mhe_acados"])
def test_permuted_contacts_permute_the_estimates(name):
    """
    B1 with its contacts in another order, through the path of a run of the matrix: the slots, the scale and the
    whiteners move with them, and nothing else does.
    """
    order = PERMUTED
    base = b1_from_its_still_window()
    perm = [base.sensors.robot.contact_names.index(n) for n in order]
    config = load_run(name)
    values = run_values(config)
    runs, scales = [], []

    class Spy:
        def __init__(self, solver) -> None:
            self.solver = solver

        def solve(self, problem, options):
            scales.append(getattr(options, "scale", None))
            return self.solver.solve(problem, options)

    for recording in (base, b1_from_its_still_window(order)):
        inputs = build_inputs(recording)[1]
        k0 = initial_estimate(config, recording, inputs, values)[0]
        assert_contacts_change(inputs, k0, k0 + STEPS_B1)
        runs.append(run_config(config, recording, k0 + STEPS_B1, Spy)[0])
    ref, ours = runs
    assert ref.success.all() and ours.success.all()
    assert_cmp(f"permuted_contacts.{name}.every_field", worst_field_difference(ours, ref, perm), 1e-8,
               note=f"{STEPS_B1} steps, order {order}; states by max(1, |b|), covariances at the correlation scale")
