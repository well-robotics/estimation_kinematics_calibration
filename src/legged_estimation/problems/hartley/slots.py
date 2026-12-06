r"""
The slot layout of the generated back-ends: Fatrop and acados want every state the same size, Hartley's window has a
state per contact set, and the group acts column by column, so every state carries one column per contact of the robot
and a slot whose contact is not in it holds the base position, which no factor weighs. Its gradient is zero and its
Hessian's diagonal is one, so its increment is zero and the solution is the variable-size window's
(docs/contact_aided_mhe.md).

    packed   R row-major (9), v, p, the m slots, b_w, b_a: 21 + 3m
    tangent  R, v, p, the m slots, b_w, b_a: 15 + 3m

Each window is moved first by the translation G that takes its oldest base to the origin, exact by invariance
(HartleyWindow.translate), which removes the lever arm of left increments from the attitude's curvature; the solution is
moved back.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from legged_estimation.models.hartley import state as hs
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.hartley.factors import Transition
from legged_estimation.problems.hartley.window import HartleyWindow
from legged_estimation.problems.protocol import FactorBlock
from legged_estimation.problems.whitening import on_all_contacts

BASE_COLUMNS = 9  # (R, v, p) of a tangent


def slot_count(window: HartleyWindow) -> int:
    """
    Returns the robot's number of contacts: y of a kinematic factor holds them all.
    """
    for f in window.kin:
        if f is not None:
            return len(f.y)
    raise ValueError("a window without any kinematic factor does not say how many contacts the robot has")


def slot_index(x: hs.State, slots: int) -> list[int]:
    """
    Returns the slot-tangent index of each coordinate of a state's increment (R, v, p, its contacts in column order,
    b_w, b_a).
    Args:
        - x: the state
        - slots: the robot's number of contacts
    """
    return [*range(BASE_COLUMNS), *[BASE_COLUMNS + 3 * leg + r for leg in x.legs for r in range(3)],
            *range(BASE_COLUMNS + 3 * slots, BASE_COLUMNS + 3 * slots + 6)]


def pack_state(x: hs.State, slots: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns a state in the slot layout, the base position in every slot it does not hold, and the mask of the slots it
    holds.
    Args:
        - x: the state
        - slots: the robot's number of contacts
    Returns:
        - packed, shape (21 + 3m,)
        - mask, 1 for a contact in the state, shape (m,)
    """
    z = np.empty(21 + 3 * slots)
    z[:9], z[9:12], z[12:15] = x.R_WB.ravel(), x.v, x.p
    z[15 : 15 + 3 * slots] = np.tile(x.p, slots)
    z[15 + 3 * slots : 18 + 3 * slots], z[18 + 3 * slots :] = x.b_w, x.b_a
    mask = np.zeros(slots)
    for j, leg in enumerate(x.legs):
        z[15 + 3 * leg : 18 + 3 * leg], mask[leg] = x.feet[j], 1.0
    return z, mask


def _transition_blocks(t: Transition, slots: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns the lower triangles of a transition's base and bias block and of each slot's block; every other entry must
    be zero, as the contacts' noise is uncorrelated with the rest.
    """
    k = len(t.legs)
    bb = [*range(BASE_COLUMNS), *range(BASE_COLUMNS + 3 * k, BASE_COLUMNS + 3 * k + 6)]
    W = np.array(t.W)
    Wbb = W[np.ix_(bb, bb)]
    inside = np.zeros(W.shape, dtype=bool)
    inside[np.ix_(bb, bb)] = True
    wf = np.zeros((slots, 6))
    lower3 = np.tril_indices(3)
    for q, leg in enumerate(t.legs):
        rows = np.arange(BASE_COLUMNS + 3 * q, BASE_COLUMNS + 3 * q + 3)
        wf[leg] = W[np.ix_(rows, rows)][lower3]
        inside[np.ix_(rows, rows)] = np.tri(3, dtype=bool)
    if np.any(W[~inside] != 0.0) or np.any(np.triu(Wbb, 1) != 0.0):
        raise ValueError("a transition's whitener couples a contact with the base, or is not lower triangular")
    return Wbb[np.tril_indices(15)], wf.ravel()


def _at_its_oldest_base(window: HartleyWindow) -> tuple[HartleyWindow, np.ndarray]:
    """
    Returns the window moved to its oldest base, and what moved it.
    Raises:
        - ValueError: step_prior's window: the kinematics at the iterate are all Fatrop and acados solve
    """
    if window.kinematic_linearization != "current":
        raise ValueError("Fatrop and acados solve kinematic_linearization current only")
    t = -window.nodes[0].p
    return window.translate(t), np.array(t)


def _arrival_on_slots(a: SqrtArrival, slots: int) -> np.ndarray:
    """
    Returns an arrival's W_0 on the slot tangent: its coordinates are the anchor's, with the oldest node's contacts.
    """
    columns = slot_index(a.anchor, slots)
    W0 = np.zeros((len(a.c0), 15 + 3 * slots))
    W0[:, [columns[i] for i in a.S0]] = a.W0
    return W0


def window_scale(window: HartleyWindow, slots: int) -> np.ndarray:
    r"""
    Returns a window's increments' scale at its current states, each coordinate in units of its curvature, the rule of
    the shared outer loop (inference/gn_loop.py): one on a slot not in the state, and on a coordinate with none.

        s_i = \Lambda_ii^(-1/2)      \Lambda_ii the Gauss-Newton diagonal

    Args:
        - window: the window
        - slots: the robot's number of contacts
    Returns:
        - shape (n, 15 + 3m)
    """
    curvature = [np.zeros(d) for d in window.tangent_dims]
    for b in window.linearize():
        for node, J in zip(b.nodes, b.J, strict=True):
            curvature[node] += np.sum(J**2, axis=0)
    out = np.ones((len(window.nodes), 15 + 3 * slots))
    for k, (x, h) in enumerate(zip(window.nodes, curvature, strict=True)):
        positive = h > 0.0
        out[k, np.array(slot_index(x, slots))[positive]] = 1.0 / np.sqrt(h[positive])
    return out


def stage_layout(m: int) -> dict[str, slice]:
    """
    Returns where each field lies in a stage's parameters (problems/hartley/symbolic.py stages).
    Args:
        - m: the number of contacts
    Returns:
        - x0 and x1, the node's state and the next one's, packed; imu; wbb and wf, a transition's whitener; y; wy, the
          lower triangle of a kinematic whitener; s0 and s1, the two nodes' scale; free, 1 for a slot the node does not
          hold
    """
    n, z = 15 + 3 * m, 21 + 3 * m
    sizes = (("x0", z), ("x1", z), ("imu", 7), ("wbb", 120), ("wf", 6 * m), ("y", 3 * m),
             ("wy", 3 * m * (3 * m + 1) // 2), ("s0", n), ("s1", n), ("free", m))
    out, start = {}, 0
    for name, size in sizes:
        out[name] = slice(start, start + size)
        start += size
    return out


@dataclass(frozen=True)
class SlotStages:
    """
    A window as its stages read it; one Gauss-Newton step changes only the states and the arrival's residual.
    """

    window: HartleyWindow  # the window at its oldest base
    translation: np.ndarray  # what moved it, m, shape (3,)
    slots: int  # the robot's number of contacts
    parameters: np.ndarray  # shape (n, stage size): everything but the states, which stage_states fills
    W0: np.ndarray  # the arrival's whitened Jacobian on the slot tangent, its rows filled to d: shape (d, d)
    scale: np.ndarray  # shape (n, d)


def slot_stages(window: HartleyWindow) -> SlotStages:
    """
    Moves a window to its oldest base and packs it as stages, with the scale of its start.
    Args:
        - window: the window, kinematic_linearization current only
    Returns:
        - what the stages read
    Raises:
        - ValueError: a variant, or a factor's data that is not finite
    """
    moved, t = _at_its_oldest_base(window)
    slots = slot_count(window)
    layout = stage_layout(slots)
    n, d = len(moved.nodes), 15 + 3 * slots
    scale = window_scale(moved, slots)
    P = np.zeros((n, layout["free"].stop))
    P[:, layout["s0"]] = scale
    P[:-1, layout["s1"]] = scale[1:]
    for k, f in enumerate(moved.kin):
        P[k, layout["free"]] = 1.0 - pack_state(moved.nodes[k], slots)[1]
        if f is not None:
            P[k, layout["y"]] = f.y.ravel()
            P[k, layout["wy"]] = on_all_contacts(f.W, f.legs, slots)
    for k, t_j in enumerate(moved.trans):
        P[k, layout["imu"]] = np.concatenate([t_j.a, t_j.w, [t_j.dt]])
        P[k, layout["wbb"]], P[k, layout["wf"]] = _transition_blocks(t_j, slots)
    W0 = np.zeros((d, d))
    rows = _arrival_on_slots(moved.arrival, slots)
    W0[: len(rows)] = rows
    if not np.all(np.isfinite(P)) or not np.all(np.isfinite(W0)):
        raise ValueError("the packed window is not finite")
    return SlotStages(moved, t, slots, P, W0, scale)


def stage_states(stages: SlotStages, window: HartleyWindow, blocks: list[FactorBlock]) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns what one Gauss-Newton step reads, at a window's current states.
    Args:
        - stages: the window as packed at its start
        - window: the window at its current states, at the same base
        - blocks: its linearization, the arrival first
    Returns:
        - the stages' parameters, shape (n, stage size)
        - p_global: e_0, W_0 column-major
    """
    layout = stage_layout(stages.slots)
    P = stages.parameters.copy()
    packed = np.array([pack_state(x, stages.slots)[0] for x in window.nodes])
    P[:, layout["x0"]] = packed
    P[:-1, layout["x1"]] = packed[1:]
    d = 15 + 3 * stages.slots
    e0 = np.zeros(d)
    e0[: len(blocks[0].e)] = blocks[0].e
    return P, np.concatenate([e0, stages.W0.ravel(order="F")])


def moved_back(window: HartleyWindow, solved: HartleyWindow, translation: np.ndarray) -> HartleyWindow:
    """
    Returns a window at the states of its solved copy at its oldest base.
    Args:
        - window: the window as it was given
        - solved: its copy at the oldest base, at the solver's states
        - translation: what moved it
    Returns:
        - the window at those states
    """
    return replace(window, nodes=tuple(hs.translate(x, -translation) for x in solved.nodes))
