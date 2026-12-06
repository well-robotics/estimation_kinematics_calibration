r"""
The contact labels' checks of evaluation/contact_labels.py on arrays whose answers are known: agreement, overall and
away from the transitions, the events and their delays, the switches, the force fit at its lag; and data/frontend.py's
armature fit on the swing samples, which both the front end and these checks use.
"""

from __future__ import annotations

import numpy as np
import pytest

from legged_estimation.data import frontend as fe
from legged_estimation.evaluation import contact_labels as cl

TRUTH = np.array([0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0], dtype=bool)


def test_agreement_overall_and_away_from_the_transitions():
    late = np.roll(TRUTH, 1)  # every switch a sample late
    truth, labels = np.stack([TRUTH, TRUTH], axis=1), np.stack([late, TRUTH], axis=1)
    assert np.allclose(cl.agreement(labels, truth, slice(None)), [1.0 - 4 / 14, 1.0])  # four switches
    settled = cl.settled(truth, 1)[:, 0]
    assert np.flatnonzero(settled).tolist() == [3, 4, 7, 10]
    assert np.allclose(cl.agreement_settled(labels, truth, slice(None), 1), [1.0, 1.0])
    assert fe.interior(TRUTH[:, None], 0)[:, 0].tolist() == TRUTH.tolist()


def test_events_and_their_delays():
    truth = TRUTH[:, None]
    late = np.roll(TRUTH, 1)[:, None]
    touchdowns, liftoffs = cl.events(truth)
    assert touchdowns[0].tolist() == [2, 9] and liftoffs[0].tolist() == [6, 12]
    out = cl.event_delays(late, truth, slice(None), 2)
    assert out["touchdown"]["median"] == [1.0] and out["liftoff"]["median"] == [1.0]
    assert out["touchdown"]["unmatched"] == [0] and out["touchdown"]["extra"] == [0]
    chatter = TRUTH.copy()
    chatter[4] = False  # a spurious lift-off and touchdown inside a stance
    out = cl.event_delays(chatter[:, None], truth, slice(None), 0)
    assert out["liftoff"]["extra"] == [1] and out["touchdown"]["extra"] == [1] and out["liftoff"]["unmatched"] == [0]
    assert cl.switches(chatter[:, None], slice(None)).tolist() == [6]
    assert cl.switches(truth, slice(0, 3)).tolist() == [1]
    assert cl.switches(truth, slice(2, 5)).tolist() == [1]  # the rise at the window's first sample is the window's
    with pytest.raises(ValueError, match="at least 0"):
        cl.event_delays(truth, truth, slice(None), -1)


def test_the_force_fit_finds_the_lag_slope_and_offset(rng):
    x = np.cumsum(rng.normal(size=(400, 2)), axis=0)
    reading = np.empty_like(x)
    reading[3:, 0] = 2.0 * x[:-3, 0] + 5.0  # the reading lags the estimate by 3 samples
    reading[:3, 0] = 0.0
    reading[:, 1] = 0.5 * x[:, 1] - 1.0
    fit = cl.force_fit(x, reading, slice(20, 380), 5)
    assert fit["lag"] == [3.0, 0.0]
    assert np.allclose(fit["slope"], [2.0, 0.5]) and np.allclose(fit["offset"], [5.0, -1.0])
    assert np.allclose(fit["correlation"], 1.0) and max(fit["residual_rms"]) < 1e-9
    with pytest.raises(ValueError, match="outside the log"):
        cl.force_fit(x, reading, slice(2, 380), 5)
    late = x.copy()
    late[:16] = np.nan  # a front end that starts at sample 16: a lag of 5 from sample 20 reaches before it
    with pytest.raises(ValueError, match="without an estimate"):
        cl.force_fit(late, reading, slice(20, 380), 5)
    assert cl.force_fit(late, reading, slice(21, 380), 5)["lag"] == [3.0, 0.0]


def test_the_armature_fit_is_least_squares_on_the_swing_samples(rng):
    u = rng.normal(size=(300, 3))
    a = np.array([0.0, 0.07, 0.17])
    r0 = -a * u
    swing = rng.uniform(size=(300, 3)) < 0.5
    r0[~swing] += 50.0  # stance samples carry the contact force, which the fit must not read
    fit = fe.swing_fit(r0, u, swing, {"hip": [0], "thigh": [1], "calf": [2]})
    assert np.allclose([fit["hip"], fit["thigh"], fit["calf"]], a, rtol=0.0, atol=1e-12)
    with pytest.raises(ValueError, match="no swing sample"):
        fe.swing_fit(r0, u, np.zeros_like(swing), {"hip": [0]})
