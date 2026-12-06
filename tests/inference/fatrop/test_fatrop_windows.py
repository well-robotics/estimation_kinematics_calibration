r"""
The fatrop window back-end on recorded logs (tests/window_acceptance.py): windows kept from the reference
Gauss-Newton's run on the contact front end's flags and slip density, solved again from their warm starts. On B1, on
G1's walk from its start to 120 s and on each mocap take, every window lies within 1e-3 posterior standard deviations
of the reference, with no failure; on G1's run and stunt clips the largest distance and the failures are printed, with
no bound. B1's first 600 samples of the trot in the default run, from its whole still window; B1's whole log and G1's
logs in the slow run.
"""

from __future__ import annotations

import numpy as np
import pytest

from bounds import assert_cmp
from window_acceptance import BOUND_SIGMA, captured, scores

pytestmark = [pytest.mark.fatrop]
SOLVER = "fatrop"
ESTIMATORS = ("hartley_inmhe", "bloesch_mhe")
TROT = 3481  # the start of B1's trot, 17.405 s at 200 Hz
STILL15 = (("startup_still_s", 15.0),)  # the default run from B1's whole still window, 16 s, near the trot
# (dataset, frame, last sample, every k-th window kept): bounded, and printed only
G1_BOUNDED = [("g1_walk", "origin", 60_000, 50), ("g1_arma0_take1", "truth_at_start", 13_000, 25),
              ("g1_arma0_take2", "truth_at_start", 5_500, 25), ("g1_arma0_take3", "truth_at_start", 5_500, 25)]
G1_PRINTED = [("g1_run", "origin", 60_000, 50), ("g1_tkd_clip1", "origin", 4_900, 10),
              ("g1_side_flip", "origin", 3_200, 10), ("g1_double_high_kick", "origin", 3_600, 10),
              ("g1_merge2", "origin", 4_800, 10)]


def _check(kept, config, tag):
    assert kept, f"{tag}: no window kept"
    epsilon, failures = scores(kept, config, SOLVER)
    assert_cmp(f"{SOLVER}.{tag}.epsilon", float(np.max(epsilon)), BOUND_SIGMA,
               note=f"sigma, {len(epsilon)} windows; median {np.median(epsilon):.1e}")
    assert_cmp(f"{SOLVER}.{tag}.failures", failures, 0, "==", note="solves that did not succeed")


@pytest.mark.b1
@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_b1_windows_at_the_start_of_the_trot(estimator):
    kept, config = captured("b1", estimator, "truth_at_start", TROT + 600, 10, robot_settings=STILL15)
    _check(kept, config, f"b1.{estimator}.start")


@pytest.mark.b1
@pytest.mark.slow
@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_b1_windows_over_the_whole_log(estimator):
    kept, config = captured("b1", estimator, "truth_at_start", 43199, 40)
    _check(kept, config, f"b1.{estimator}.whole")


@pytest.mark.g1
@pytest.mark.slow
@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("dataset, frame, k1, every", G1_BOUNDED)
def test_g1_windows_on_the_walk_and_the_takes(dataset, frame, k1, every, estimator):
    kept, config = captured(dataset, estimator, frame, k1, every)
    _check(kept, config, f"{dataset}.{estimator}")


@pytest.mark.g1
@pytest.mark.slow
@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("dataset, frame, k1, every", G1_PRINTED)
def test_g1_windows_on_the_run_and_the_stunts_are_printed(dataset, frame, k1, every, estimator):
    kept, config = captured(dataset, estimator, frame, k1, every)
    epsilon, failures = scores(kept, config, SOLVER)
    print(f"{SOLVER}.{dataset}.{estimator}: {len(epsilon)} windows, largest {np.max(epsilon):.2e} sigma, median "
          f"{np.median(epsilon):.1e}, {failures} failures")
    assert len(epsilon) and not np.isnan(epsilon).any()
