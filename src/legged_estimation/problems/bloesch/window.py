r"""
The window of Bloesch's model (docs/contact_aided_mhe.md): every state holds all m contacts, and the window is a cost's:

    J(X) = 1/2 |W_0 \xi(x_s, x^a) + c_0|^2 + 1/2 \sum_j |W^f_j e^f_j|^2 + 1/2 \sum_j |W^y_j e^y_j|^2

A swing contact's rows stay, with the finite swing density. Marginalizing x_s uses
only the three factors that touch it, linearized at the current estimates, and eliminates its increment
by QR of their stacked whitened Jacobian: the carried block T_22 and offset become the new arrival, anchored at x_{s+1}.
The invariant arrival takes the same T_22 into its coordinates at the new anchor: W_0 = T_22 \Xi^+, with \Xi the (16 +
3m, 15 + 3m) Jacobian of \xi, so W_0 \Xi = T_22 and the cost is the same to first order. One window with N = 0 whose
arrival is the EKF prior, solved by one Gauss-Newton step, is one EKF correction exactly.

A window is immutable: each operation returns a new one.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from legged_estimation.lie import so3
from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.bloesch.process import propagate
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, Sample, SlipNoise
from legged_estimation.problems.arrays import WindowArrays
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.bloesch.factors import (Kinematic, Transition, arrival_curvature, arrival_residual,
                                                        in_arrival_coordinates, kinematic_curvature, kinematic_factor,
                                                        kinematic_residual, transition_curvature, transition_factor,
                                                        transition_residual)
from legged_estimation.problems.elimination import eliminate_first
from legged_estimation.problems.protocol import FactorBlock
from legged_estimation.problems.whitening import whitener


@dataclass(frozen=True)
class BloeschWindow:
    r"""
    States x_s, ..., x_k; trans[i] links nodes[i] and nodes[i+1]; kin[i] measures nodes[i] (None: nothing).
    """

    nodes: tuple[bs.State, ...]
    arrival: SqrtArrival
    trans: tuple[Transition, ...] = ()
    kin: tuple[Kinematic | None, ...] = ()

    family = "bloesch"
    has_cost = True

    @property
    def tangent_dims(self) -> list[int]:
        """
        The size of each node's increment.
        """
        return [bs.dim(x.m) for x in self.nodes]

    @property
    def state_dims(self) -> list[int]:
        """
        The size of each node's increment of the model's state: all of it, as this window has no auxiliary states.
        """
        return self.tangent_dims

    def linearize(self) -> list[FactorBlock]:
        """
        Evaluates every factor at the current states: arrival, each transition, each node's kinematics.
        """
        e, J = arrival_residual(self.arrival, self.nodes[0])
        out = [FactorBlock("arrival", (0,), e, (J,))]
        for j, t in enumerate(self.trans):
            e, A0, A1 = transition_residual(t, self.nodes[j], self.nodes[j + 1])
            out.append(FactorBlock("transition", (j, j + 1), e, (A0, A1)))
        for j, f in enumerate(self.kin):
            if f is not None:
                e, J = kinematic_residual(f, self.nodes[j])
                out.append(FactorBlock("kinematic", (j,), e, (J,)))
        return out

    def retract(self, increments: list[np.ndarray]) -> BloeschWindow:
        """
        Returns the window with every state moved by its increment.
        """
        return replace(self, nodes=tuple(bs.boxplus(x, d) for x, d in zip(self.nodes, increments, strict=True)))

    def boxminus(self, other: BloeschWindow) -> list[np.ndarray]:
        """
        Returns the increment of each node from another window's states.
        """
        return [bs.boxminus(a, b) for a, b in zip(self.nodes, other.nodes, strict=True)]

    def cost(self) -> float:
        """
        Returns 1/2 sum |e|^2 at the current states.
        """
        return 0.5 * sum(float(b.e @ b.e) for b in self.linearize())

    def exact_hessian(self) -> np.ndarray:
        r"""
        Returns the exact Hessian of the cost at the current states, factor by factor (block tridiagonal, dense here).
        Returns:
            - shape (sum of dims, sum of dims)
        """
        d = bs.dim(self.nodes[0].m)
        H = np.zeros((d * len(self.nodes), d * len(self.nodes)))
        for b in self.linearize():
            first = b.nodes[0] * d
            J = np.hstack(b.J)
            size = J.shape[1]
            if b.kind == "arrival":
                C = arrival_curvature(self.arrival, self.nodes[0], b.e)
            elif b.kind == "transition":
                j = b.nodes[0]
                C = transition_curvature(self.trans[j], self.nodes[j], self.nodes[j + 1], b.e)
            else:
                j = b.nodes[0]
                C = kinematic_curvature(self.kin[j], self.nodes[j], b.e)
            H[first : first + size, first : first + size] += J.T @ J + C
        return 0.5 * (H + H.T)

    def unobservable_directions(self) -> np.ndarray:
        """
        Returns U of the whole window, stacked over the nodes, each at its own estimate.
        """
        return np.vstack([bs.U_matrix(x) for x in self.nodes])

    def normalized(self) -> BloeschWindow:
        """
        Returns the window with its attitudes projected onto SO(3).
        """
        return replace(self, nodes=tuple(replace(x, R_WB=so3.project(x.R_WB)) for x in self.nodes))

    def marginalize_oldest(self) -> BloeschWindow:
        """
        Returns the window without its oldest state: the three factors that touch it (arrival, transition, kinematics)
        folded into a new arrival anchored at the current estimate of the next state.
        """
        if len(self.nodes) < 2:
            raise ValueError("Nothing to marginalize into.")
        x0, x1, t = self.nodes[0], self.nodes[1], self.trans[0]
        e, J = arrival_residual(self.arrival, x0)
        blocks = [FactorBlock("arrival", (0,), e, (J,))]
        e, A0, A1 = transition_residual(t, x0, x1)
        blocks.append(FactorBlock("transition", (0, 1), e, (A0, A1)))
        if self.kin[0] is not None:
            e, J = kinematic_residual(self.kin[0], x0)
            blocks.append(FactorBlock("kinematic", (0,), e, (J,)))
        d = bs.dim(x1.m)
        T22, c0 = eliminate_first(blocks, bs.dim(x0.m), list(range(d)))
        W0 = in_arrival_coordinates(T22, x1)
        return replace(self, nodes=self.nodes[1:], arrival=SqrtArrival(x1, W0, np.arange(W0.shape[1]), c0),
                       trans=self.trans[1:],
                       kin=self.kin[1:])

    def to_arrays(self) -> WindowArrays:
        """
        Returns the window's raw data (problems/arrays.py).
        """
        a = self.arrival
        legs = tuple(range(self.nodes[0].m))
        return WindowArrays(
            family=self.family, states=[x.pack() for x in self.nodes], legs=[legs for _ in self.nodes],
            anchor=a.anchor.pack(),
            anchor_legs=legs, W0=a.W0, S0=a.S0, c0=a.c0, kinematic_linearization="current",
            imu=[(t.a, t.w, t.dt) for t in self.trans], transition_legs=[legs for _ in self.trans],
            W_transition=[t.W for t in self.trans], y=[None if f is None else f.y for f in self.kin],
            measured=[None if f is None else f.legs for f in self.kin], placed=[None for _ in self.kin],
            W_kinematic=[None if f is None else f.W for f in self.kin], frozen=[None for _ in self.kin])


def window_from_arrays(a: WindowArrays) -> BloeschWindow:
    """
    Returns the window of its raw data, the inverse of BloeschWindow.to_arrays.
    """
    m = len(a.legs[0])
    kin = [None if legs is None else Kinematic(y, tuple(legs), W) for y, legs,
           W in zip(a.y, a.measured, a.W_kinematic, strict=True)]
    trans = [Transition(i[0], i[1], i[2], W) for i, W in zip(a.imu, a.W_transition, strict=True)]
    return BloeschWindow(nodes=tuple(bs.State.unpack(z, m) for z in a.states),
                         arrival=SqrtArrival(bs.State.unpack(a.anchor, m), a.W0, a.S0, a.c0),
                         trans=tuple(trans), kin=tuple(kin))


def first_window(x0: bs.State, P0: np.ndarray) -> BloeschWindow:
    r"""
    Returns the window of the first sample before its measurements: the initial prior as its arrival, L^{-1} \Xi^+ with
    P_0 = L L^\top, c_0 = 0, anchored at the mean: the same Gaussian in the arrival's own coordinates.
    Args:
        - x0: the prior mean
        - P0: its covariance, shape (15 + 3m, 15 + 3m)
    Returns:
        - the window
    """
    W0 = in_arrival_coordinates(whitener(P0), x0)
    return BloeschWindow(nodes=(x0,), arrival=SqrtArrival(x0, W0, np.arange(W0.shape[1]), np.zeros(bs.dim(x0.m))),
                         kin=(None,))


def measure(window: BloeschWindow, sample: Sample, noise: KinematicNoise) -> BloeschWindow:
    """
    Returns the window with the kinematic factor of its newest state set.
    Args:
        - window: the window
        - sample: the measurements at the newest state
        - noise: kinematic noise
    Returns:
        - the window
    """
    return replace(window, kin=(*window.kin[:-1], kinematic_factor(sample.y, sample.J, sample.kin_use, noise)))


def append(window: BloeschWindow, interval: Interval, imu: ImuNoise, slip: SlipNoise) -> BloeschWindow:
    """
    Adds a state at the end of an interval, initialized by propagation, with its transition factor (whitener evaluated
    now, at the current estimate of the previous state).
    Args:
        - window: the window
        - interval: the IMU interval
        - imu, slip: noise densities
    Returns:
        - the window
    """
    if not interval.dt > 0.0:
        raise ValueError(f"an interval of {interval.dt} s cannot add a state")
    x_k = window.nodes[-1]
    return replace(window, nodes=(*window.nodes, propagate(x_k, interval.a, interval.w, interval.dt)),
                   trans=(*window.trans, transition_factor(x_k, interval, imu, slip)), kin=(*window.kin, None))
