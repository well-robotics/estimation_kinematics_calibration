r"""
The results pages' headline numbers, run again from the matrix (configs/runs.yaml): each estimator's velocity error
over B1's trot and whole log (docs/results_b1.md), and its median over the G1's held-out takes (docs/results_g1.md),
each on the solver it runs on the robot. A change that moves one moves the pages: run scripts/run.py and
scripts/report.py again, then the values here.
"""

from __future__ import annotations

import numpy as np
import pytest

from legged_estimation.config import load_yaml
from legged_estimation.paths import CONFIGS
from legged_estimation.pipeline import load_run, run_config, score

RTOL = 1e-4  # the pages print four digits: 4.054 cm/s holds to its last one

# vel_body_rmse_norm, m/s: the trot and the whole log (results/runs/79b188cc3a51)
B1 = {"b1_hartley_inekf": (0.04054301023478623, 0.03695444974160517),
      "b1_bloesch_ekf": (0.04043128674977809, 0.037132574079612075),
      "b1_hartley_inmhe_gn": (0.04053917407050247, 0.036951089869226496),
      "b1_bloesch_mhe_gn": (0.040720644366518434, 0.0373515257560253)}

# the median over the held-out takes of the skill's vel_body_rmse_norm, m/s (results/runs/324401ff062e)
G1 = {"hartley_inekf": 0.22267230096523857, "bloesch_ekf": 0.2328652263248765,
      "hartley_inmhe_gn": 0.22295329951009432, "bloesch_mhe_gn": 0.23394067398125823}


def _marks(name: str) -> list:
    return [pytest.mark.gn] if name.endswith("_gn") else []


def held_out_takes() -> list[str]:
    """
    Returns the held-out takes' names (configs/g1_takes.yaml), as scripts/report.py reads them.
    """
    plan = load_yaml(CONFIGS / "g1_takes.yaml")
    return [f"g1_{bag}_take{i}" for bag, b in plan["bags"].items() if b["split"] == "held_out"
            for i in range(1, len(b["takes"]) + 1)]


@pytest.mark.b1
@pytest.mark.slow
@pytest.mark.parametrize("name", [pytest.param(n, marks=_marks(n)) for n in B1])
def test_b1_scores_what_its_results_page_shows(name):
    run, recording, inputs = run_config(load_run(name))
    metrics, _ = score(run, recording, inputs)
    trot, whole = B1[name]
    assert metrics["trot"]["vel_body_rmse_norm"] == pytest.approx(trot, rel=RTOL)
    assert metrics["all"]["vel_body_rmse_norm"] == pytest.approx(whole, rel=RTOL)


@pytest.mark.g1
@pytest.mark.slow
@pytest.mark.parametrize("estimator", [pytest.param(e, marks=_marks(e)) for e in G1])
def test_the_g1s_held_out_takes_score_what_its_results_page_shows(estimator):
    takes = held_out_takes()
    assert len(takes) == 15
    errors = []
    for take in takes:
        run, recording, inputs = run_config(load_run(f"{take}_{estimator}"))
        errors.append(score(run, recording, inputs)[0]["skill"]["vel_body_rmse_norm"])
    assert float(np.median(errors)) == pytest.approx(G1[estimator], rel=RTOL)
