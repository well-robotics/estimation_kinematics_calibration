r"""
The kernel's chain QR against the Python's sweep on random chains, and its policies against inference/policies.py on
scripted sequences, item by item and call by call: a script fixes each state's step norm, cost and whether it retracts,
and two engines that agree make the same calls and keep the same state.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from comparisons import larger
from legged_estimation.inference.gn import kernel_module, policy_fields
from legged_estimation.inference.policies import BloeschGN, Converged, Fixed, P3, iterate
from legged_estimation.pipeline import load_policy
from legged_estimation.problems.elimination import UndeterminedNode, chain_qr
from legged_estimation.problems.protocol import FactorBlock
from bounds import assert_cmp

pytestmark = pytest.mark.gn


@pytest.fixture(scope="module")
def debug():
    return kernel_module().debug


def _chain(rng, dims: list[int]):
    """
    Returns factors of a chain: a prior on the first node, a transition on each pair, a measurement on some; and their
    rows per node as the kernel reads them.
    """
    blocks, rows = [], [[] for _ in dims]
    d0 = dims[0]
    J, e = rng.normal(size=(d0, d0)), rng.normal(size=d0)
    blocks.append(FactorBlock("arrival", (0,), e, (J,)))
    rows[0].append((J, None, e))
    for j in range(len(dims) - 1):
        r = dims[j + 1]
        A0, A1, e = rng.normal(size=(r, dims[j])), rng.normal(size=(r, r)), rng.normal(size=r)
        blocks.append(FactorBlock("transition", (j, j + 1), e, (A0, A1)))
        rows[j].append((A0, A1, e))
    for j in range(0, len(dims), 2):
        k = 6
        J, e = rng.normal(size=(k, dims[j])), rng.normal(size=k)
        blocks.append(FactorBlock("kinematic", (j,), e, (J,)))
        rows[j].append((J, None, e))
    stacked = []
    for j, node in enumerate(rows):
        dn = dims[j + 1] if j + 1 < len(dims) else 0
        M = np.zeros((sum(len(e) for _, _, e in node), dims[j] + dn + 1))
        at = 0
        for A0, A1, e in node:
            to = at + len(e)
            M[at:to, : dims[j]], M[at:to, -1] = A0, e
            if A1 is not None:
                M[at:to, dims[j] : dims[j] + dn] = A1
            at = to
        stacked.append(M)
    return blocks, stacked


@pytest.mark.parametrize("dims", [[15], [15, 15], [21, 27, 24, 18], [27] * 11, [15, 18, 21, 24, 27, 24, 21, 18, 15]],
                         ids=lambda d: f"{len(d)}_{d[0]}")
def test_the_chain_is_the_pythons_sweep(debug, dims, rng):
    worst = 0.0
    for _ in range(5):
        blocks, rows = _chain(rng, dims)
        theirs = chain_qr(blocks, dims)
        out = debug.chain_qr(dims, rows)
        assert out[0] is True
        _, diag, nxt, d, step, norm, P = out
        for j in range(len(dims)):
            # QR is unique up to the signs of its rows
            signs = np.sign(np.diag(diag[j])) * np.sign(np.diag(theirs.R_diag[j]))
            scale = np.max(np.abs(theirs.R_diag[j]))
            worst = larger(worst, np.max(np.abs(signs[:, None] * diag[j] - theirs.R_diag[j])) / scale)
            if j + 1 < len(dims):
                worst = larger(worst, np.max(np.abs(signs[:, None] * nxt[j] - theirs.R_next[j])) / scale)
            worst = larger(worst, np.max(np.abs(signs * d[j] - theirs.d[j])) / max(np.max(np.abs(theirs.d[j])), 1.0))
        for ours, reference in zip(step, theirs.step(), strict=True):
            worst = larger(worst, np.max(np.abs(ours - reference)) / max(np.max(np.abs(reference)), 1.0))
        worst = larger(worst, abs(norm - theirs.step_norm()) / theirs.step_norm())
        reference = theirs.newest_covariance()
        worst = larger(worst, np.max(np.abs(P - reference)) / np.max(np.abs(reference)))
    assert_cmp(f"gn.chain_qr.{len(dims)}_{dims[0]}", worst, 1e-12,
               note="relative: R, d, the step, its norm and the covariance against the Python's sweep")


def test_a_pivot_below_its_tolerance_stops_the_sweep_at_that_node(debug, rng):
    dims = [15, 15, 15]
    blocks, rows = _chain(rng, dims)
    for ratio, fails in ((1e-11, True), (1e-9, False)):
        changed = [r.copy() for r in rows]
        # a node's last column made small, so its pivot is the ratio of the largest, to rounding
        changed[0][:, 14] *= ratio
        out = debug.chain_qr(dims, changed)
        assert out[0] is (not fails), (ratio, out[0])
        if fails:
            assert out[1] == 0
    changed = [r.copy() for r in rows]
    changed[2][0, 0] = np.nan
    assert debug.chain_qr(dims, changed)[0] is False


def test_a_chain_of_too_few_rows_is_padded_as_the_pythons(debug, rng):
    # the first node's rows alone are fewer than its columns and the next's: the Python pads with zero rows
    dims = [15, 15]
    A, e = rng.normal(size=(15, 15)), rng.normal(size=15)
    M0 = np.hstack([A, np.zeros((15, 15)), e[:, None]])
    M1 = np.hstack([rng.normal(size=(15, 15)), rng.normal(size=(15, 1))])
    out = debug.chain_qr(dims, [M0, M1])
    blocks = [FactorBlock("arrival", (0,), e, (A,)), FactorBlock("kinematic", (1,), M1[:, -1], (M1[:, :-1],))]
    theirs = chain_qr(blocks, dims)
    assert out[0] is True
    assert np.max(np.abs(np.abs(out[3][1]) - np.abs(theirs.d[1]))) < 1e-12


class _Script:
    """
    What a script fixes, and the calls made on it.
    """

    def __init__(self, norms, costs, no_retract) -> None:
        self.norms, self.costs, self.no_retract = norms, costs, set(no_retract)
        self.log: list[str] = []
        self.last = 0


class _Window:
    """
    A state of a script, for the Python's engine.
    """

    has_cost = True
    family = "script"

    def __init__(self, script: _Script, state: int) -> None:
        self.script, self.state = script, state

    def retract(self, step):
        s = self.script
        alpha = step[0]
        if alpha == 1.0:
            s.log.append(f"r{self.state}")
            if self.state in s.no_retract:
                raise ValueError("a retraction that overflows")
        else:
            s.log.append(f"t{self.state},{alpha:.6f}")
        s.last += 1
        return _Window(s, s.last)

    def cost(self):
        self.script.log.append(f"c{self.state}")
        return self.script.costs[self.state]


class _Factors:
    def __init__(self, norm: float) -> None:
        self.norm = norm

    def step(self):
        return [1.0]

    def step_norm(self):
        return self.norm


def _factorize(window: _Window) -> _Factors:
    s = window.script
    s.log.append(f"f{window.state}")
    n = s.norms[window.state]
    if math.isnan(n):
        raise UndeterminedNode("scripted")
    return _Factors(n)


def _python(policy, norms, costs, no_retract):
    s = _Script(norms, costs, no_retract)
    try:
        out = iterate(_Window(s, 0), policy, _factorize)
    except (np.linalg.LinAlgError, ValueError):
        return "undetermined", False, None, None, s.log
    return out.status, out.success, list(out.step_norms), out.problem.state, s.log


POLICIES = [("converged", load_policy("converged")), ("polish", Converged(1e-12, 1e-8, 50, False, 1e-3)),
            ("p3", load_policy("p3")),
            ("bloesch", load_policy("bloesch")), ("one_step", Fixed(1)), ("three_steps", Fixed(3)),
            ("no_guard", Converged(1e-10, 1e-6, 5, False, 1e-3)), ("short_cap", Converged(1e-10, 1e-6, 2, True, 1e-3)),
            ("one_step_cap", Converged(1e-10, 1e-6, 1, True, 1e-3)),
            ("p3_long", P3(0.03, 3, 6, 1e-6, 1e-3)), ("p3_late", P3(0.03, 4, 6, 1e-6, 1e-3)),
            ("p3_short", P3(0.03, 2, 2, 1e-6, 1e-3)),
            ("p3_one", P3(1.0, 1, 1, 1e-6, 1e-3)), ("p3_settled", P3(0.03, 2, 4, 1e-6, 0.02)),
            # policies P3 and the kernel accept outside floor <= settled <= tau: a run file may set tau below settled
            ("p3_settled_above_tau", P3(1e-4, 2, 4, 1e-6, 1e-2)),
            ("p3_settled_below_floor", P3(0.03, 4, 6, 1e-2, 1e-3)),
            ("p3_tau_below_settled", P3(1e-4, 2, 4, 1e-6, 1e-3)),
            ("bloesch_short", BloeschGN(1e-10, 1e-6, 4, 1e-3, 0.5, 1e-4, 2))]
# each comparison at its threshold and on both sides: tol 1e-10 and 1e-12, floor 1e-6, 1e-8 and 1e-2, settled and
# backtrack floor 1e-3, settled 0.02 and 1e-2, tau 0.03 and 1e-4
VALUES = [1e-13, 0.99e-12, 1e-12, 1.01e-12, 0.99e-10, 1e-10, 1.01e-10, 3e-9, 0.99e-8, 1e-8, 1.01e-8, 1e-7, 0.99e-6,
          1e-6, 1.01e-6, 3e-5, 0.99e-4, 1e-4, 1.01e-4, 0.99e-3, 1e-3, 1.01e-3, 0.0099, 0.01, 0.0101, 0.0199, 0.02,
          0.0201, 0.0299, 0.03, 0.0301, 0.04, 0.2, 0.5, 1.0, 5.0, 100.0, np.nan]


@pytest.mark.parametrize("name,policy", POLICIES, ids=[p[0] for p in POLICIES])
def test_the_policies_are_the_pythons_call_by_call(debug, name, policy, rng):
    fields = policy_fields(policy)
    statuses = set()
    for _ in range(1500):
        size = 150
        norms = [float(rng.choice(VALUES, p=None)) for _ in range(size)]
        if rng.random() < 0.5:  # shrinking runs, where the rules decide and not the cap
            start = 10.0 ** rng.uniform(-2, 1)
            for i in range(size):
                if not math.isnan(norms[i]) and rng.random() < 0.8:
                    norms[i] = start * 10.0 ** (-rng.uniform(0.0, 2.0) * i)
        costs = [float(c) for c in rng.uniform(0.0, 10.0, size=size)]
        no_retract = [int(i) for i in np.flatnonzero(rng.random(8) < 0.03)]
        theirs = _python(policy, norms, costs, no_retract)
        ours = debug.script(fields, norms, costs, no_retract)
        statuses.add(theirs[0])
        assert ours[0] == theirs[0], (norms[:8], no_retract, ours, theirs)
        assert ours[1] == theirs[1], (norms[:8], no_retract, ours, theirs)
        if theirs[0] != "undetermined":
            assert ours[2] == theirs[2], (norms[:8], no_retract, ours, theirs)
            assert ours[3] == theirs[3], (norms[:8], no_retract, ours, theirs)
            assert ours[4] == theirs[4], (norms[:8], no_retract, ours, theirs)
    assert len(statuses) >= (1 if isinstance(policy, Fixed) else 2)


@pytest.mark.parametrize("below_the_line", [0.25, 0.75], ids=["above_the_line", "on_it"])
def test_armijos_line_decides_a_trial(debug, below_the_line):
    """
    A second step of the size of the first sends the iteration back along it: a trial below the base by less than the
    line asks for the next trial, and by more ends the retreat. The line at alpha = 1/2 lies 0.5 armijo n^2 below the
    base.
    """
    policy = BloeschGN(1e-10, 1e-6, 4, 1e-3, 0.5, 1e-4, 2)
    costs, norms = [1.0] * 40, [1.0] * 40
    costs[2] = 1.0 - below_the_line * 1e-4  # state 0 the start, 1 the full step, 2 the first trial
    theirs = _python(policy, norms, costs, [])
    ours = debug.script(policy_fields(policy), norms, costs, [])
    assert ours[4] == theirs[4] and ours[3] == theirs[3]
    trials = [item for item in theirs[4] if item.startswith("t0,")]
    assert trials[:1] == ["t0,0.500000"]
    assert ("t0,0.250000" in trials) == (below_the_line < 0.5)


def test_a_step_that_overflows_is_a_failure(debug, rng):
    """
    A residual whose step leaves the doubles, with every pivot sound: the sweep reports it at the end, where the
    Python's retraction raises.
    """
    A = 1e-3 * np.eye(15)
    assert debug.chain_qr([15], [np.hstack([A, np.full((15, 1), 1e306)])])[0] is False
    assert debug.chain_qr([15], [np.hstack([A, np.full((15, 1), 1e2)])])[0] is True


def test_a_policy_longer_than_the_kernel_holds_is_refused(debug):
    with pytest.raises(ValueError, match="at most 64 steps"):
        policy_fields(Converged(1e-10, 1e-6, 65, True, 1e-3))
    with pytest.raises(ValueError, match="at most 64 steps"):
        policy_fields(Fixed(65))
    assert policy_fields(Fixed(64))["k"] == 64
    with pytest.raises(ValueError, match="no stopping policy"):
        debug.script({"kind": "none"}, [1.0], [1.0], [])
    with pytest.raises(ValueError, match="no stopping policy"):
        policy_fields(object())


@pytest.mark.parametrize("fields,message", [
    ({"kind": "converged", "tol": 1e-10, "floor": 1e-6, "settled": 1e-3, "first_step_on_failure": True,
      "max_steps": 65}, "max_steps"),
    ({"kind": "converged", "tol": 1e-10, "floor": 1e-6, "settled": 1e-3, "first_step_on_failure": True,
      "max_steps": 0}, "max_steps"),
    ({"kind": "p3", "tau": 0.03, "min_steps": 2, "max_steps": 65, "floor": 1e-6, "settled": 1e-3}, "max_steps"),
    ({"kind": "p3", "tau": 0.03, "min_steps": 3, "max_steps": 2, "floor": 1e-6, "settled": 1e-3}, "min_steps"),
    ({"kind": "fixed", "k": 0}, "k is out"), ({"kind": "fixed", "k": 65}, "k is out"),
    ({"kind": "bloesch", "tol": 1e-10, "floor": 1e-6, "max_steps": 65, "backtrack_floor": 1e-3, "shrink": 0.5,
      "armijo": 1e-4, "max_halvings": 2}, "max_steps"),
    ({"kind": "converged"}, "needs tol"),
    ({"kind": "fixed", "k": "two"}, "k has the wrong type"),
], ids=["cap_above", "cap_zero", "p3_cap", "p3_min", "k_zero", "k_above", "bloesch_cap", "missing", "wrong_type"])
def test_a_raw_policy_the_kernel_cannot_hold_is_a_value_error(debug, fields, message):
    with pytest.raises(ValueError, match=message):
        debug.script(fields, [1.0], [1.0], [])


@pytest.mark.parametrize("make", [lambda: Fixed(0), lambda: Converged(1e-10, 1e-6, 0, True, 1e-3),
                                  lambda: P3(0.03, 0, 0, 1e-6, 1e-3),
                                  lambda: BloeschGN(1e-10, 1e-6, 0, 1e-3, 0.5, 1e-4, 2)],
                         ids=["fixed", "converged", "p3", "bloesch"])
def test_a_policy_of_no_step_is_refused_when_made(make):
    with pytest.raises(ValueError, match="at least one step"):
        make()


GUARD, NO_GUARD = Converged(1e-10, 1e-6, 2, True, 1e-3), Converged(1e-10, 1e-6, 2, False, 1e-3)
BG = BloeschGN(1e-10, 1e-6, 2, 1e-3, 0.5, 1e-4, 2)
P_3 = P3(0.03, 2, 4, 1e-6, 1e-3)


@pytest.mark.parametrize("policy,norms,status,factorized", [
    (Converged(1e-10, 1e-6, 5, True, 1e-3), [1.0, 1e-11], "converged", True),
    (NO_GUARD, [1.0, 0.5, 0.1], "max_iterations", True),  # the cap factorizes the iterate it keeps
    (GUARD, [1.0, 0.5, 0.1, 0.1], "max_iterations", False),  # the state after one step, from the start
    (P_3, [1.0, 1e-2], "converged", True),
    (P_3, [1.0, 2.0, 4.0], "invalid", False),
    (P_3, [1.0, 2.0, 0.5], "invalid", False),  # the third does not answer for the second
    (P3(0.03, 2, 2, 1e-6, 1e-3), [1.0, 2.0], "invalid", False),  # no third to answer for it
    (P_3, [1.0, 0.5, 0.2, 0.1, 0.1], "max_iterations", True),
    (Fixed(1), [1.0], "one_step", False),
    (Fixed(3), [1.0, 0.5, 0.2], "fixed", False),
    (BG, [1.0, 1e-11], "converged", True),
    (BG, [1.0, 0.01, 0.01], "max_iterations", True),
], ids=["converged", "cap", "guard", "p3", "p3_invalid", "p3_third", "p3_no_third", "p3_cap", "one_step", "fixed",
        "bloesch", "bloesch_cap"])
def test_a_policy_says_whether_its_last_factorization_serves_the_covariance(debug, policy, norms, status, factorized):
    """
    The kernel's covariance is its last factorization's where a policy stopped by its rule or at its cap, and a fresh
    sweep's where it went back or where the last step is no small one. This is what keeps the fresh sweep from being
    paid on the main line.
    """
    out = debug.script(policy_fields(policy), norms + [1.0] * 8, [1.0] * (len(norms) + 8), [])
    assert out[0] == status and out[5] is factorized


@pytest.mark.parametrize("dims,rows,says", [
    ([15], [], "a chain holds a node or more"),
    ([], [], "a chain holds a node or more"),
    ([100], [np.zeros((100, 101))], "a node's size lies in 1 to"),
    ([0], [np.zeros((1, 1))], "a node's size lies in 1 to"),
    ([-1], [np.zeros((1, 0))], "a node's size lies in 1 to"),
    ([15], [np.zeros((1000, 16))], "a node's rows and the carried ones number at most"),
    ([15], [np.array(1.0)], "rows of a node hold its columns"),
    ([15], [np.zeros((15, 3))], "rows of a node hold its columns"),
])
def test_the_debug_chain_refuses_what_its_slots_cannot_hold(dims, rows, says):
    with pytest.raises(ValueError, match=says):
        kernel_module().debug.chain_qr(dims, rows)


def test_a_script_of_a_retreat_says_when_its_costs_run_out():
    fields = policy_fields(BloeschGN(1e-10, 1e-6, 4, 1e-3, 0.5, 1e-4, 3))
    with pytest.raises(ValueError, match="the script ran out of costs"):
        kernel_module().debug.script(fields, [1.0, 1.0, 1.0], [], [])


@pytest.mark.parametrize("settled", [0.0, -1e-3, float("nan")])
def test_the_kernel_refuses_a_settled_no_third_step_could_meet(settled):
    fields = {**policy_fields(P3(0.03, 2, 4, 1e-6, 1e-3)), "settled": settled}
    with pytest.raises(ValueError, match="settled must lie above zero"):
        kernel_module().debug.script(fields, [1.0], [1.0], [])
