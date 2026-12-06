r"""
The robots' comparison of a run with its contacts permuted (tests/contact_order.py): a run against its own
permutation reads zero, and a change to any field it compares is seen, as a difference or as a refusal.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from contact_order import _slots, worst_field_difference
from legged_estimation.models.bloesch import state as bstate
from legged_estimation.models.hartley import state as hstate
from legged_estimation.pipeline import Run

PERM = [1, 0]
STEP = 1e-6


def _spd(rng, n: int, rows: int) -> np.ndarray:
    a = rng.normal(size=(rows, n, n))
    return a @ np.swapaxes(a, 1, 2) + n * np.eye(n)


@pytest.fixture
def runs(rng):
    """
    A Hartley run of two contacts, both in the state from the first row, and the same run with its contacts swapped.
    """
    n, m = 5, 2
    ref = Run.empty(0, n, m, native=True)
    for name in ("p", "v", "b_a", "b_w"):
        getattr(ref, name)[:] = rng.normal(size=(n, 3))
    ref.R[:] = rng.normal(size=(n, 3, 3))
    ref.feet[:] = rng.normal(size=(n, m, 3))
    ref.P_diag[:] = rng.uniform(1, 2, size=ref.P_diag.shape)
    ref.P_slots[:] = rng.uniform(1, 2, size=ref.P_slots.shape)
    ref.P_vth[:] = _spd(rng, 6, n)
    ref.P_base[:] = _spd(rng, 15, n)
    ref.nu[1:] = rng.normal(size=(n - 1, m, 3))
    ref.S[1:] = _spd(rng, 3, (n - 1) * m).reshape(n - 1, m, 3, 3)
    ref.status[:], ref.success[:], ref.iterations[:] = "converged", True, 2
    ref.seconds[:], ref.step_seconds[:] = 1e-4, 2e-4
    ref.in_state[:] = True
    ref.columns[:] = [0, 1]
    ours = dataclasses.replace(
        ref, feet=ref.feet[:, PERM], nu=ref.nu[:, PERM], S=ref.S[:, PERM], in_state=ref.in_state[:, PERM],
        columns=ref.columns[:, PERM], P_diag=_slots(ref.P_diag, bstate.foot(0).start, PERM),
        P_slots=_slots(ref.P_slots, hstate.foot(0).start, PERM))
    return ours, ref


def test_a_run_against_its_own_permutation_reads_zero(runs):
    ours, ref = runs
    assert worst_field_difference(ours, ref, PERM) == 0.0


@pytest.mark.parametrize("field", ["p", "v", "R", "b_a", "b_w", "feet", "P_vth", "nu", "S", "P_diag", "P_base",
                                   "P_slots"])
def test_a_change_to_a_field_is_seen(runs, field):
    ours, ref = runs
    changed = getattr(ours, field).copy()
    index = (2,) + (0,) * (changed.ndim - 1)
    changed[index] += STEP * max(1.0, abs(changed[index]))
    assert worst_field_difference(dataclasses.replace(ours, **{field: changed}), ref, PERM) >= STEP / 10


def test_the_timings_and_the_iteration_counts_are_not_compared(runs):
    ours, ref = runs
    other = dataclasses.replace(ours, iterations=ours.iterations + 1, seconds=2 * ours.seconds,
                                step_seconds=2 * ours.step_seconds)
    assert worst_field_difference(other, ref, PERM) == 0.0


@pytest.mark.parametrize("change", ["status", "fallback", "success", "k0", "nan", "in_state", "columns"])
def test_what_must_agree_exactly_is_refused_otherwise(runs, change):
    ours, ref = runs
    if change == "status":
        status = ours.status.copy()
        status[3] = "max_iterations"
        other = dataclasses.replace(ours, status=status)
    elif change == "fallback":
        status = np.array(["fallback:NotGaussNewton"] * len(ours.status))
        other, ref = dataclasses.replace(ours, status=status), dataclasses.replace(ref, status=status.copy())
    elif change == "success":
        success = ours.success.copy()
        success[3] = False
        other = dataclasses.replace(ours, success=success)
    elif change == "k0":
        other = dataclasses.replace(ours, k0=1)
    elif change == "nan":
        nu = ours.nu.copy()
        nu[2, 0] = np.nan
        other = dataclasses.replace(ours, nu=nu)
    elif change == "in_state":
        in_state = ours.in_state.copy()
        in_state[3, 0] = False
        other = dataclasses.replace(ours, in_state=in_state)
    else:
        columns = ours.columns.copy()
        columns[3] = [0, 0]
        other = dataclasses.replace(ours, columns=columns)
    with pytest.raises(AssertionError):
        worst_field_difference(other, ref, PERM)
