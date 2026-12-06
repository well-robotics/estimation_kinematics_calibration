r"""
What "the same run with its contacts in another order" means, field by field, for the robots' check of every variant
(tests/estimators/test_changing_robots.py and each back-end's estimators): the contacts' slots move, and nothing else
does.
"""

from __future__ import annotations

import functools

import numpy as np

from comparisons import covariance_error, covariance_rows_error, relative_error, state_error
from legged_estimation.models.bloesch import state as bstate
from legged_estimation.models.hartley import state as hstate

# B1's contacts in an order that leaves none in its place, read by every variant's permuted run
PERMUTED = ("RL", "RR", "FR", "FL")
# B1 from its whole still window, the run's first step at 16 s, 1.4 s before the trot: the permuted runs' steps reach
# the contacts' changes (from the 2 s start-up, at 3 s, 2500 steps would end while B1 still stands)
STILL15 = {"startup_still_s": 15.0}


@functools.lru_cache(maxsize=None)
def b1_from_its_still_window(order: tuple[str, ...] | None = None) -> object:
    """
    Returns B1's recording read with STILL15, through its description with its contacts in an order (default: its own).
    """
    from legged_estimation.pipeline import load_recording
    from legged_estimation.robot.description import load_robot

    robot = load_robot("b1")
    return load_recording("b1", robot if order is None else robot.with_contacts(order), STILL15)


def assert_contacts_change(inputs: object, k0: int, k1: int) -> None:
    """
    Asserts that a run from k0 to k1 sees contacts lifted and placed, so that a permutation of them can show.
    """
    from legged_estimation.models.sensors import contact_events

    events = contact_events(inputs.contact, inputs.joint_stale, k0)
    assert events.remove[k0 : k1 + 1].any() and events.add[k0 + 1 : k1 + 1].any(), (k0, k1)


def _slots(values: np.ndarray, first: int, perm: list[int]) -> np.ndarray:
    """
    Returns rows whose coordinates hold, from first on, three per contact in robot order, with the contacts permuted.
    """
    out = values.copy()
    for new, old in enumerate(perm):
        out[:, first + 3 * new : first + 3 * new + 3] = values[:, first + 3 * old : first + 3 * old + 3]
    return out


def _columns_differ_only_within_a_step(in_state: np.ndarray, columns: np.ndarray, ref: np.ndarray) -> None:
    """
    Asserts that two contacts added at different steps keep their order: only contacts added in the same step may swap.
    """
    added = np.zeros(in_state.shape[1], dtype=int)
    for j in range(len(in_state)):
        added[in_state[j] & (~in_state[j - 1] if j else True)] = j
        legs = np.flatnonzero(in_state[j])
        for a, i in enumerate(legs):
            for l in legs[a + 1 :]:
                if added[i] != added[l]:
                    assert (columns[j, i] < columns[j, l]) == (ref[j, i] < ref[j, l]), (j, i, l)
        assert sorted(columns[j, legs]) == sorted(ref[j, legs]) == list(range(len(legs))), j


def worst_field_difference(ours, ref, perm: list[int]) -> float:
    r"""
    Returns the largest difference over every field of two runs but the timings and the iteration counts, the
    reference's contacts permuted: the start, the statuses, success and the booleans exactly, and no status a fallback's
    on either side (a back-end that gave a window up hands it to the reference Gauss-Newton, which would hide it); NaN
    patterns exactly (tests/comparisons.py); states by max(1, |b|); innovations in units of their standard deviation;
    covariances at the correlation scale; diagonals entry by entry. A contact's column may differ only among contacts
    added in the same step. The iteration counts may differ by a step at a stopping rule's rounding (M7: on B1 a
    kernel's run in the two orders differs on 79 of 2501 rows, every field within 1.1e-10).
    Args:
        - ours: the run on the permuted contacts
        - ref: the run in the robot's order
        - perm: for each of ours's contacts, its index in the reference
    Returns:
        - the difference
    """
    assert ours.k0 == ref.k0
    assert np.array_equal(ours.status, ref.status) and np.array_equal(ours.success, ref.success)
    fallbacks = [s for s in (*ours.status, *ref.status) if str(s).startswith("fallback")]
    assert not fallbacks, f"{len(fallbacks)} windows fell back, the first {fallbacks[0]}"
    errors = [state_error(ours.p, ref.p), state_error(ours.v, ref.v), state_error(ours.R, ref.R),
              state_error(ours.b_w, ref.b_w), state_error(ours.b_a, ref.b_a), state_error(ours.feet, ref.feet[:, perm]),
              covariance_rows_error(ours.P_vth, ref.P_vth)]
    nu_ref, S_ref = ref.nu[:, perm], ref.S[:, perm]
    assert np.array_equal(np.isnan(ours.nu), np.isnan(nu_ref))
    for j, i in zip(*np.nonzero(~np.isnan(nu_ref[:, :, 0]))):
        errors.append(state_error(np.zeros(3), (ours.nu[j, i] - nu_ref[j, i]) / np.sqrt(np.diag(S_ref[j, i]))))
        errors.append(covariance_error(ours.S[j, i], S_ref[j, i]))
    errors.append(relative_error(ours.P_diag, _slots(ref.P_diag, bstate.foot(0).start, perm)))
    errors.append(covariance_rows_error(ours.P_base, ref.P_base))
    if ours.in_state is not None:
        assert np.array_equal(ours.in_state, ref.in_state[:, perm])
        _columns_differ_only_within_a_step(ours.in_state, ours.columns, ref.columns[:, perm])
        errors.append(relative_error(ours.P_slots, _slots(ref.P_slots, hstate.foot(0).start, perm)))
    return max(errors)
