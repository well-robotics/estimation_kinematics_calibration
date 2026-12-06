r"""
The window of Hartley's model (docs/contact_aided_mhe.md): states with their own contacts, the transition and kinematic
factors, the arrival with its Jacobian kept at the anchor, and the marginalization of the oldest state.

    x_{k+1} <- f_k(\pi x_k)                  warm start: its transition residual starts at zero
    \hat p_{c_i} = \hat p_b + \hat R y_{i,k+1}     a contact that touches down, placed by its kinematics
    P_{k+1} = [\Lambda^{-1}]_{k+1,k+1}
        the covariance of x_{k+1} \boxminus x^*_{k+1}, the invariant EKF's coordinates

The window is not a cost's: with the arrival's Jacobian at the anchor the Gauss-Newton iteration converges to the
first-estimate fixed point, where the normal equations built with W_0 S_0 vanish; A^\top e there is not the
gradient of any function, and its zero is not a stationary point of the window cost. So a solver takes every step, and
no merit test applies. A window is immutable: each operation returns a new one.

Left increments put the world origin's lever arm into the transition's Jacobians, and through them the arrival's, so the
estimator keeps the window in a working frame near the base; a translation is exact by invariance (translate), and the
arrival's Jacobian becomes W_0 Ad_G^{-1}.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from legged_estimation.lie import so3
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.hartley.process import propagate
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, SlipNoise
from legged_estimation.problems.arrays import WindowArrays
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.elimination import eliminate_first
from legged_estimation.problems.hartley.factors import (KINEMATIC_LINEARIZATIONS, FrozenContact, Kinematic, Transition,
                                                        arrival_residual, base_and_contacts, freeze, kinematic_factor,
                                                        kinematic_residual, restrict, transition_factor,
                                                        transition_residual)
from legged_estimation.problems.protocol import FactorBlock
from legged_estimation.problems.whitening import whitener


def add_contacts(x: hs.State, y: np.ndarray, legs: Sequence[int]) -> hs.State:
    r"""
    Appends the given robot contacts, in that order, at \hat p_b + \hat R y_i.
    Args:
        - x: the state
        - y: contact points of all the robot's contacts, B, m, shape (M, 3)
        - legs: the robot contacts to add
    Returns:
        - the state with them
    """
    legs = [int(i) for i in legs]
    feet = np.vstack([np.reshape(x.feet, (-1, 3)), *[x.p + x.R_WB @ y[i] for i in legs]])
    return hs.State(R_WB=x.R_WB, v=x.v, p=x.p, feet=feet.reshape(-1, 3), legs=(*x.legs, *legs), b_w=x.b_w, b_a=x.b_a)


@dataclass(frozen=True)
class HartleyWindow:
    r"""
    States x_s, ..., x_k; trans[i] links nodes[i] and nodes[i+1]; kin[i] measures nodes[i] (None: nothing).
    """

    nodes: tuple[hs.State, ...]
    arrival: SqrtArrival
    trans: tuple[Transition, ...] = ()
    kin: tuple[Kinematic | None, ...] = ()
    kinematic_linearization: str = "current"

    family = "hartley"
    has_cost = False

    def __post_init__(self) -> None:
        if self.kinematic_linearization not in KINEMATIC_LINEARIZATIONS:
            raise ValueError(f"kinematic_linearization must be one of {KINEMATIC_LINEARIZATIONS}, got "
                             f"{self.kinematic_linearization!r}")

    @property
    def tangent_dims(self) -> list[int]:
        """
        The size of each node's increment.
        """
        return [hs.dim(x.m) for x in self.nodes]

    def _blocks(self, j: int) -> list[FactorBlock]:
        """
        The factors that start at node j: its transition to node j + 1 and its kinematics.
        """
        out = []
        if j < len(self.trans):
            e, A0, A1 = transition_residual(self.trans[j], self.nodes[j], self.nodes[j + 1])
            out.append(FactorBlock("transition", (j, j + 1), e, (A0, A1)))
        f = self.kin[j]
        if f is not None and f.legs:
            e, J = kinematic_residual(f, self.nodes[j])
            out.append(FactorBlock("kinematic", (j,), e, (J,)))
        return out

    def linearize(self) -> list[FactorBlock]:
        """
        Evaluates every factor at the current states: arrival, each transition, each node's kinematics.
        """
        e, J = arrival_residual(self.arrival, self.nodes[0])
        out = [FactorBlock("arrival", (0,), e, (J,))]
        blocks = [b for j in range(len(self.nodes)) for b in self._blocks(j)]
        order = {"transition": 0, "kinematic": 1}
        return out + sorted(blocks, key=lambda b: order[b.kind])

    def retract(self, increments: list[np.ndarray]) -> HartleyWindow:
        """
        Returns the window with every state moved by its increment, on the left for the group part, additively for the
        biases.
        """
        return replace(self, nodes=tuple(hs.boxplus(x, d) for x, d in zip(self.nodes, increments, strict=True)))

    def boxminus(self, other: HartleyWindow) -> list[np.ndarray]:
        """
        Returns the increment of each node from another window's states with the same contacts.
        """
        return [hs.boxminus(a, b) for a, b in zip(self.nodes, other.nodes, strict=True)]

    def cost(self) -> float:
        """
        This window has no cost (module docstring).
        """
        raise ValueError("Hartley's window is not a cost's: its arrival keeps the Jacobian at the anchor")

    def unobservable_directions(self) -> np.ndarray:
        """
        Returns U of the whole window, the same two blocks of columns on every node (yaw, then the translations).
        """
        return np.vstack([hs.U_matrix(x.m) for x in self.nodes])

    def normalized(self) -> HartleyWindow:
        """
        Returns the window with its attitudes projected onto SO(3).
        """
        return replace(self, nodes=tuple(replace(x, R_WB=so3.project(x.R_WB)) for x in self.nodes))

    def translate(self, t: np.ndarray) -> HartleyWindow:
        r"""
        Returns the window moved by the translation G by t, exact by invariance: the transition and kinematic residuals
        do not change, the arrival's Jacobian becomes W_0 Ad_G^{-1} (only its attitude columns change), and the frozen
        points move.
        Args:
            - t: the translation, m, shape (3,)
        Returns:
            - the moved window
        """
        a = self.arrival
        n = hs.dim(a.anchor.m)
        J = np.zeros((len(a.c0), n))
        J[:, a.S0] = a.W0
        J = J @ hs.adjoint_translation(-t, a.anchor.m)
        kin = tuple(None if f is None else replace(f,
                                                   frozen=tuple(replace(c,
                                                                        x_lin=hs.translate(c.x_lin,
                                                                                           t)) for c in f.frozen))
                    for f in self.kin)
        return replace(self, nodes=tuple(hs.translate(x, t) for x in self.nodes),
                       arrival=SqrtArrival(hs.translate(a.anchor, t), J[:, a.S0], a.S0, a.c0), kin=kin)

    def marginalize_oldest(self) -> HartleyWindow:
        """
        Returns the window without its oldest state: the factors that touch it (arrival, transition, kinematics) folded
        into a new arrival anchored at the current estimate of the next state, on the columns those factors touch.
        """
        if len(self.nodes) < 2:
            raise ValueError("Nothing to marginalize into.")
        x1, t = self.nodes[1], self.trans[0]
        e, J = arrival_residual(self.arrival, self.nodes[0])
        blocks = [FactorBlock("arrival", (0,), e, (J,)), *self._blocks(0)]
        keep = sorted([*base_and_contacts(x1, t.legs), *range(hs.BASE + 3 * x1.m, hs.BASE + 6 + 3 * x1.m)])
        W0, c0 = eliminate_first(blocks, self.tangent_dims[0], keep)
        return replace(self, nodes=self.nodes[1:], arrival=SqrtArrival(x1, W0, np.array(keep), c0),
                       trans=self.trans[1:], kin=self.kin[1:])

    def to_arrays(self) -> WindowArrays:
        """
        Returns the window's raw data (problems/arrays.py).
        """
        a = self.arrival
        return WindowArrays(
            family=self.family, states=[x.pack() for x in self.nodes], legs=[x.legs for x in self.nodes],
            anchor=a.anchor.pack(), anchor_legs=a.anchor.legs, W0=a.W0, S0=a.S0, c0=a.c0,
            kinematic_linearization=self.kinematic_linearization,
            imu=[(t.a, t.w, t.dt) for t in self.trans], transition_legs=[t.legs for t in self.trans],
            W_transition=[t.W for t in self.trans],
            y=[None if f is None else f.y for f in self.kin],
            measured=[None if f is None else f.legs for f in self.kin],
            placed=[None if f is None else f.placed for f in self.kin],
            W_kinematic=[None if f is None else f.W for f in self.kin],
            frozen=[None if f is None else [(c.leg, c.e0, c.J0, c.x_lin.pack(),
                                             c.x_lin.legs) for c in f.frozen] for f in self.kin])


def transition_whitener(W_base: np.ndarray, w_feet: list[float], m: int) -> np.ndarray:
    """
    Returns a transition's whitener in the coordinates of its state: the base and biases' block and each kept
    contact's diagonal, from the kernel's parts.
    Args:
        - W_base: the base's and biases' block, shape (15, 15)
        - w_feet: each kept contact's whitener, the same on its three coordinates, length m
        - m: the contacts the transition keeps
    Returns:
        - shape (15 + 3m, 15 + 3m)
    """
    full = np.zeros((hs.dim(m), hs.dim(m)))
    base = hs.base_index(m)
    full[np.ix_(base, base)] = W_base
    feet = np.setdiff1d(np.arange(hs.dim(m)), base)
    full[feet, feet] = np.repeat(np.asarray(w_feet, dtype=float), 3)
    return full


def window_from_arrays(a: WindowArrays) -> HartleyWindow:
    """
    Returns the window of its raw data, the inverse of HartleyWindow.to_arrays.
    """
    kin = []
    for y, measured, placed, W, frozen in zip(a.y, a.measured, a.placed, a.W_kinematic, a.frozen, strict=True):
        if measured is None:
            kin.append(None)
            continue
        kin.append(Kinematic(y, tuple(measured), W, tuple(placed),
                             tuple(FrozenContact(leg, e0, J0, hs.State.unpack(z, legs)) for leg, e0, J0, z,
                                   legs in frozen)))
    trans = [Transition(i[0], i[1], i[2], tuple(legs), W) for i, legs,
             W in zip(a.imu, a.transition_legs, a.W_transition,
                                                                                 strict=True)]
    return HartleyWindow(nodes=tuple(hs.State.unpack(z, legs) for z, legs in zip(a.states, a.legs, strict=True)),
                         arrival=SqrtArrival(hs.State.unpack(a.anchor, a.anchor_legs), a.W0, a.S0, a.c0),
                         trans=tuple(trans),
                         kin=tuple(kin), kinematic_linearization=a.kinematic_linearization)


def first_window(x0: hs.State, P0: np.ndarray, kinematic_linearization: str = "current") -> HartleyWindow:
    r"""
    Returns the window of the first sample before its measurements: the prior on the base and the biases as its arrival
    (15 coordinates, c_0 = 0).
    Args:
        - x0: the prior mean, without contacts (else ValueError)
        - P0: its covariance in the left increment, shape (15, 15)
        - kinematic_linearization: current, or step_prior (the tests' N = 0 match with the invariant EKF)
    Returns:
        - the window
    """
    if x0.m:
        raise ValueError(f"the prior holds contacts {x0.legs}: it covers the base and the biases, and the first "
                         "sample places the contacts")
    return HartleyWindow(nodes=(x0,), arrival=SqrtArrival(x0, whitener(P0), np.arange(15), np.zeros(15)), kin=(None,),
                         kinematic_linearization=kinematic_linearization)


def place_first(window: HartleyWindow, y: np.ndarray, J: np.ndarray, legs: Sequence[int],
                noise: KinematicNoise) -> HartleyWindow:
    """
    Places the contacts in contact at the first sample by their kinematics, with no prior: the arrival's anchor gets
    them, and its coordinates skip their columns.
    Args:
        - window: the first window
        - y, J: contact points and joint Jacobians of all the robot's contacts, shapes (M, 3), (M, 3, n)
        - legs: the contacts to place, ascending
        - noise: kinematic noise
    Returns:
        - the window
    """
    x0 = add_contacts(window.nodes[0], y, legs)
    a = window.arrival
    S0 = np.array([*range(hs.BASE), *range(hs.BASE + 3 * x0.m, hs.BASE + 6 + 3 * x0.m)])
    f = kinematic_factor(y, J, sorted(x0.legs), noise, placed=x0.legs)
    return replace(window, nodes=(x0,), arrival=SqrtArrival(x0, a.W0, S0, a.c0), kin=(f,))


def _check_events(x_k: hs.State, kept: tuple[int, ...], gone: set[int], correct: Sequence[int], add: Sequence[int],
                  contacts: int) -> None:
    """
    Refuses contact events the state cannot have: every contact named exists, what is removed is in the state, what is
    corrected stays in it, and what is added is not.
    """
    for i in (*gone, *correct, *add):
        if not 0 <= int(i) < contacts:
            raise ValueError(f"contact {int(i)} is outside the robot's {contacts} contacts")
    for i in gone:
        if i not in x_k.legs:
            raise ValueError(f"contact {i} is removed but not in the state, which holds {x_k.legs}")
    for i in correct:
        if int(i) not in kept:
            raise ValueError(f"contact {int(i)} is corrected but does not stay in the state, which keeps {kept}")
    for i in add:
        if int(i) in kept:
            raise ValueError(f"contact {int(i)} is added but stays in the state, which keeps {kept}")


def append(window: HartleyWindow, interval: Interval, y: np.ndarray, J: np.ndarray, correct: Sequence[int],
           remove: Sequence[int], add: Sequence[int], imu: ImuNoise, slip: SlipNoise,
           kinematics: KinematicNoise) -> HartleyWindow:
    r"""
    Adds a state at the end of an interval: by f_k over the contacts that stay, the ones that touch down placed by their
    kinematics, with its transition factor (Q^L at the current bias of x_k) and kinematic factor. A corrected contact is
    frozen here, at the warm start, under step_prior.
    Args:
        - window: the window
        - interval: the IMU interval
        - y, J: contact points and joint Jacobians of all the robot's contacts at its end, shapes (M, 3), (M, 3, n)
        - correct, remove, add: the contact events of the sample (models/sensors.py contact_step), robot contact indices
        - imu, slip, kinematics: noise values
    Returns:
        - the window
    """
    x_k = window.nodes[-1]
    gone = {int(i) for i in remove}
    kept = tuple(i for i in x_k.legs if i not in gone)
    _check_events(x_k, kept, gone, correct, add, len(y))
    t = transition_factor(x_k, kept, interval, imu, slip)
    new = add_contacts(propagate(restrict(x_k, kept), interval.a, interval.w, interval.dt), y, add)
    f = kinematic_factor(y, J, sorted({int(i) for i in correct} | {int(i) for i in add}), kinematics, placed=add)
    if window.kinematic_linearization == "step_prior":
        f = freeze(f, new)
    return replace(window, nodes=(*window.nodes, new), trans=(*window.trans, t), kin=(*window.kin, f))
