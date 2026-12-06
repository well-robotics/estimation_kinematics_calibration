r"""
What both models share: the input slices, the noise types, the stacked kinematic covariance, and the contact rules
(the AND rule, Bloesch's stale-sample rule, Hartley's contact events).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from legged_estimation.models.sensors import (
    GRAVITY_NORM,
    GRAVITY_W,
    ImuNoise,
    Inputs,
    KinematicNoise,
    SlipNoise,
    contact_events,
    kinematic_covariance,
    kinematic_use,
    stance_on_intervals,
)
from legged_estimation.simulation.hartley import make_hartley
from bounds import assert_cmp


def test_and_rule():
    C = np.array([[1, 0, 1, 1], [1, 1, 0, 1], [0, 1, 1, 1]], dtype=bool)
    assert stance_on_intervals(C).tolist() == [[True, False, False, True], [False, True, False, True]]


def test_stale_joint_sample_drops_the_legs_in_contact_only():
    # at the stale sample legs 0, 2 and 3 are in contact, leg 1 is not: from C_k alone, no later sample read
    contact = np.array([[True, False, False, True], [True, False, True, True], [False, False, True, True]])
    stale = np.array([False, True, False])
    use = kinematic_use(contact, stale)
    assert use[1].tolist() == [False, True, False, False]
    assert use[0].all() and use[2].all()
    assert np.array_equal(kinematic_use(contact[:2], stale[:2]), use[:2])  # causal


def _table(T: int, rows: dict[int, list[int]]) -> np.ndarray:
    out = np.zeros((T, 4), dtype=bool)
    for k, legs in rows.items():
        out[k, legs] = True
    return out


def test_contact_rule_truth_table():
    r"""
    Stale samples at k = 0, 2, 5, 6. Leg 0: touchdown at a stale sample (k = 2), added at 3, kept without corrections
    through the stale k = 5, 6, lifts off at 7. Leg 1: touchdown during two stale samples (k = 5, 6), added at 7, the
    step where leg 0 is removed. Legs 2 and 3: in contact at a stale first sample, added at 1, lift off at the stale
    k = 5; leg 3's one-sample flag at the stale k = 6 is never added.
    """
    T = 9
    stale = np.zeros(T, dtype=bool)
    stale[[0, 2, 5, 6]] = True
    C = np.zeros((T, 4), dtype=bool)
    C[2:7, 0] = True
    C[5:, 1] = True
    C[:5, 2] = True
    C[:5, 3] = True
    C[6, 3] = True
    ev = contact_events(C, stale, 0)
    assert np.array_equal(ev.add, _table(T, {1: [2, 3], 3: [0], 7: [1]}))
    assert np.array_equal(ev.remove, _table(T, {5: [2, 3], 7: [0]}))
    assert np.array_equal(ev.correct, _table(T, {3: [2, 3], 4: [0, 2, 3], 8: [1]}))
    assert np.array_equal(ev.skipped, _table(T, {2: [2, 3], 5: [0], 6: [0]}))
    assert np.array_equal(ev.deferred, _table(T, {0: [2, 3], 2: [0], 5: [1], 6: [1, 3]}))
    assert np.array_equal(ev.in_state, _table(T, {1: [2, 3], 2: [2, 3], 3: [0, 2, 3], 4: [0, 2, 3], 5: [0], 6: [0],
                                                  7: [1], 8: [1]}))
    as_fresh = contact_events(C, np.zeros(T, dtype=bool), 0)
    assert not np.array_equal(as_fresh.add, ev.add) and not np.array_equal(as_fresh.correct, ev.correct)


def test_contact_rule_from_a_later_start():
    T = 10
    C = np.zeros((T, 4), dtype=bool)
    C[:, 0] = True
    C[2:, 1] = True
    stale = np.zeros(T, dtype=bool)
    ev = contact_events(C, stale, 4)
    for f in ("in_state", "correct", "remove", "add", "skipped", "deferred"):
        assert not getattr(ev, f)[:4].any(), f
    assert np.array_equal(ev.add[4], [True, True, False, False]) and not ev.add[5:].any()
    stale[4] = True
    ev = contact_events(C, stale, 4)
    assert np.array_equal(ev.deferred[4], [True, True, False, False]) and not ev.add[4].any()
    assert np.array_equal(ev.add[5], [True, True, False, False])


def test_stacked_covariance_blocks(rng):
    noise = KinematicNoise(sigma2_q=1e-4, sigma2_kin=np.array([2.0e-6, 3.0e-6, 5.0e-6]))
    J = rng.normal(size=(3, 3, 5))
    R = kinematic_covariance(J, noise)
    # (sigma2_q J) J^T rounds its two triangles differently; CAEKF does not symmetrize it either.
    assert R.shape == (9, 9) and np.abs(R - R.T).max() <= 1e-15 * np.abs(R).max()
    for i in range(3):
        for j in range(3):
            block = noise.sigma2_q * J[i] @ J[j].T + (np.diag(noise.sigma2_kin) if i == j else 0.0)
            assert np.allclose(R[3 * i:3 * i + 3, 3 * j:3 * j + 3], block, rtol=1e-14, atol=0.0)
    J[:, :, :] = 0.0
    J[0, :, 0:2] = 1.0
    J[1, :, 2:4] = 1.0
    assert np.abs(kinematic_covariance(J[:2], noise)[:3, 3:]).max() == 0.0, "disjoint chains are uncorrelated"


def test_gravity_is_the_documented_constant():
    """
    g = (0, 0, -9.81) in W, z up, and its norm is exactly GRAVITY_NORM: the unit directions of both models (Bloesch's
    UP, Hartley's G_HAT) divide by it.
    """
    assert GRAVITY_W.tolist() == [0.0, 0.0, -9.81] and GRAVITY_NORM == 9.81
    assert np.linalg.norm(GRAVITY_W) == GRAVITY_NORM


def test_noise_values_are_refused_when_they_would_break_a_covariance():
    with pytest.raises(ValueError, match="positive"):
        ImuNoise(sigma2_a=np.array([1.0, 0.0, 1.0]), sigma2_w=1.0, sigma2_ba=1.0, sigma2_bw=1.0)
    with pytest.raises(ValueError, match="three entries"):
        ImuNoise(sigma2_a=np.array([1.0]), sigma2_w=1.0, sigma2_ba=1.0, sigma2_bw=1.0)
    with pytest.raises(ValueError, match="positive"):
        KinematicNoise(sigma2_q=0.0, sigma2_kin=np.ones(3))
    slip = SlipNoise(stance=np.array([1e-4, 1e-4, 2e-4]), swing=np.full(3, 1e3))
    with pytest.raises(ValueError, match="isotropic"):
        slip.isotropic_stance()
    assert SlipNoise(stance=np.full(3, 1e-4), swing=np.full(3, 1e3)).isotropic_stance() == 1e-4


@pytest.mark.parametrize("field", ["sigma2_w", "sigma2_ba", "sigma2_bw"])
@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), np.ones(3)])
def test_every_imu_scalar_is_checked(field, value):
    good = dict(sigma2_a=np.ones(3), sigma2_w=1.0, sigma2_ba=1.0, sigma2_bw=1.0)
    with pytest.raises(ValueError, match=field):
        ImuNoise(**{**good, field: value})


@pytest.mark.parametrize("build", [
    lambda: SlipNoise(stance=np.array([1e-4, 0.0, 1e-4]), swing=np.ones(3)),
    lambda: SlipNoise(stance=np.ones(3), swing=np.array([1.0, -1.0, 1.0])),
    lambda: SlipNoise(stance=np.full(3, 1e-4), swing=np.full(3, np.inf)),
    lambda: ImuNoise(sigma2_a=np.array([1.0, np.inf, 1.0]), sigma2_w=1.0, sigma2_ba=1.0, sigma2_bw=1.0),
    lambda: KinematicNoise(sigma2_q=np.inf, sigma2_kin=np.ones(3)),
    lambda: SlipNoise(stance=np.ones(2), swing=np.ones(3)),
    lambda: KinematicNoise(sigma2_q=1e-8, sigma2_kin=np.array([1e-7, 0.0, 1e-7])),
    lambda: KinematicNoise(sigma2_q=1e-8, sigma2_kin=np.ones(4)),
    lambda: KinematicNoise(sigma2_q=-1e-8, sigma2_kin=np.ones(3)),
])
def test_slip_and_kinematic_noise_are_checked(build):
    with pytest.raises(ValueError):
        build()


def test_a_step_slices_the_interval_before_it_and_the_sample_at_it():
    r"""
    Step k holds interval k - 1 (a, w, stance) and every sample field at k; each array holds values found at one index
    only, so a field read one index off fails.
    """
    T, m, n = 6, 2, 3
    inp = Inputs(dt=0.01, a=np.arange(15.0).reshape(5, 3), w=-np.arange(15.0).reshape(5, 3),
                 y=np.arange(36.0).reshape(T, m, 3), J=np.arange(T * m * 3 * n, dtype=float).reshape(T, m, 3, n),
                 contact=np.array([[1, 0], [0, 1], [1, 1], [0, 0], [1, 0], [0, 1]], dtype=bool),
                 stance=np.array([[1, 0], [0, 1], [0, 0], [1, 1], [0, 1]], dtype=bool),
                 kin_use=np.array([[0, 1], [1, 0], [1, 1], [0, 1], [1, 0], [0, 0]], dtype=bool),
                 imu_stale=np.zeros(T, dtype=bool), joint_stale=np.array([False, False, True, False, False, True]),
                 contacts=("a", "b"), kinds=("point", "point"))
    first = inp.step(1, 1)
    assert first.interval is None and np.array_equal(first.sample.y, inp.y[1])
    for k in range(2, T):
        s = inp.step(k, 1)
        assert s.k == k and s.interval.dt == 0.01
        assert np.array_equal(s.interval.a, inp.a[k - 1]) and np.array_equal(s.interval.w, inp.w[k - 1])
        assert np.array_equal(s.interval.stance, inp.stance[k - 1])
        assert np.array_equal(s.sample.y, inp.y[k]) and np.array_equal(s.sample.J, inp.J[k])
        assert np.array_equal(s.sample.contact, inp.contact[k]) and np.array_equal(s.sample.kin_use, inp.kin_use[k])
        assert s.sample.fresh == (not inp.joint_stale[k])
    with pytest.raises(ValueError):
        inp.step(0, 1)
    with pytest.raises(ValueError):
        inp.step(T, 1)
    with pytest.raises(ValueError, match=r"\[\('b', 'flat'\)\] are not points"):
        replace(inp, kinds=("point", "flat"))
    with pytest.raises(ValueError, match="1 contact kinds for the 2 contacts"):
        replace(inp, kinds=("point",))


@pytest.mark.b1
def test_b1_contact_rules(b1_inputs):
    """
    On B1's front end flags the causal use rule drops 901 repeated samples, every one from the run's start on, and is
    the rule that also waits for C_{k+1} (a leg in stance on an interval either side) at every sample.
    """
    k0 = 600
    assert_cmp("sensors.kin_use.dropped", int((~b1_inputs.kin_use).sum()), 901, "==")
    assert_cmp("sensors.kin_use.dropped_from_k0", int((~b1_inputs.kin_use[k0:]).sum()), 901, "==")
    adjacent = np.zeros_like(b1_inputs.kin_use)
    adjacent[1:] |= b1_inputs.stance
    adjacent[:-1] |= b1_inputs.stance
    assert np.array_equal(~(b1_inputs.joint_stale[:, None] & adjacent), b1_inputs.kin_use)
    ev = contact_events(b1_inputs.contact, b1_inputs.joint_stale, k0)
    counts = {f: int(getattr(ev, f).sum()) for f in ("correct", "add", "remove", "skipped", "deferred")}
    assert_cmp("sensors.events", tuple(counts.values()), (109152, 1011, 1007, 901, 0), "==",
               "correct, add, remove, skipped, deferred")
    ks = np.arange(k0 + 1, len(b1_inputs.contact))
    expect = b1_inputs.stance[ks - 1] & b1_inputs.kin_use[ks] & ~ev.deferred[ks - 1]
    assert np.array_equal(ev.correct[ks], expect)


def test_a_slip_scale_reaches_its_interval_and_is_checked():
    """
    The contact observer's scale of interval k - 1 rides on step k's interval; a scale of the wrong shape, zero,
    negative or infinite is refused (a zero would be a hard constraint, an infinity no information).
    """
    log = make_hartley(steps=4, seed=0)
    m = len(log.inputs.contacts)
    scale = 1.0 + np.arange(4 * m, dtype=float).reshape(4, m)
    inputs = replace(log.inputs, slip_scale=scale)
    assert all(np.array_equal(inputs.step(k, 0).interval.slip_scale, scale[k - 1]) for k in range(1, 5))
    assert log.inputs.step(2, 0).interval.slip_scale is None
    for bad in (np.ones((5, m)), np.zeros((4, m)), -np.ones((4, m)), np.full((4, m), np.inf)):
        with pytest.raises(ValueError, match="slip_scale"):
            replace(log.inputs, slip_scale=bad)

