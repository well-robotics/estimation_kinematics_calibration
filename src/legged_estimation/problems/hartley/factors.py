r"""
The factors of Hartley's window (docs/contact_aided_mhe.md), with whiteners frozen when each is created:

    r_j = Log(f_j(\pi X_j, \theta_j)^{-1} \pi X_{j+1})
        \pi: the base and the contacts in C_j and C_{j+1}
    e^f_j = (r_j, \theta_{j+1} - \theta_j)
        weight (Q^L_j)^{-1}, at the bias of x_j when created
    e^y_{i,j} = y_{i,j} - R_j^\top (p_{c_i,j} - p_{b,j})
        no attitude column at any point; weight R_y^{-1}, stacked
    e^0 = W_0 \xi_s[S_0] + c_0
        \xi_s = x_s \boxminus x^a; Jacobian W_0 S_0, kept at the anchor

The Jacobians of r_j, with B_j at the current bias, come from the automatic derivative of the model's residual
(models/hartley/symbolic.py; problems/symbolic.py says how far it is exact). kinematic_linearization step_prior keeps a
corrected contact's kinematic residual as the linear model of the step that corrected it, e_0 + J_0 (x \boxminus x_lin):
with it, one step at N = 0 is the invariant EKF's step exactly, the tests' check that the two are one model.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass

import casadi as ca
import numpy as np

from legged_estimation.models.hartley import state as hs
from legged_estimation.models.hartley.process import transition_matrices
from legged_estimation.models.hartley.symbolic import build_residuals
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, SlipNoise, kinematic_covariance
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.symbolic import at_zero_increments, numeric
from legged_estimation.problems.whitening import whitener

KINEMATIC_LINEARIZATIONS = ("current", "step_prior")


@functools.cache
def _transition_function(m: int) -> ca.Function:
    return at_zero_increments(build_residuals(m).transition, (2, 3))


@functools.cache
def _kinematic_function(m: int) -> ca.Function:
    return at_zero_increments(build_residuals(m).kinematic, (1,))


def base_and_contacts(x: hs.State, legs: Sequence[int]) -> list[int]:
    """
    Returns the coordinates of (R, v, p) and of the given robot contacts in an increment of x.
    """
    return [*range(hs.BASE), *[hs.BASE + 3 * x.column(i) + r for i in legs for r in range(3)]]


def restrict(x: hs.State, legs: Sequence[int]) -> hs.State:
    r"""
    Returns \pi x: the base, the biases and the given robot contacts, in that order.
    """
    legs = tuple(legs)
    if legs == x.legs:
        return x
    return hs.State(R_WB=x.R_WB, v=x.v, p=x.p, feet=np.reshape(x.feet[[x.column(i) for i in legs]], (-1, 3)), legs=legs,
                    b_w=x.b_w, b_a=x.b_a)


@dataclass(frozen=True)
class Transition:
    """
    One IMU interval: the reading, the contacts that take part and the whitener of its residual.
    """

    a: np.ndarray  # specific force held over the interval, B, m/s^2, shape (3,)
    w: np.ndarray  # angular rate held over the interval, B, rad/s, shape (3,)
    dt: float  # interval length, s
    legs: tuple[int, ...]  # the robot contacts in C_j and C_{j+1}, in the column order of x_j
    W: np.ndarray  # whitens (r, dtheta), shape (15 + 3m', 15 + 3m')


@dataclass(frozen=True)
class FrozenContact:
    r"""
    A corrected contact's residual kept as the linear model of its step (kinematic_linearization step_prior).
    """

    leg: int  # the robot contact
    e0: np.ndarray  # its residual at the step's prior, shape (3,)
    J0: np.ndarray  # its Jacobian there, shape (3, 15 + 3m)
    x_lin: hs.State  # the prior


@dataclass(frozen=True)
class Kinematic:
    """
    The kinematic measurements of one state: the contacts measured there and their stacked whitener.
    """

    y: np.ndarray  # contact points of all the robot's contacts, B, m, shape (M, 3)
    legs: tuple[int, ...]  # robot contacts measured (fresh samples), all in the state, ascending
    W: np.ndarray  # whitens the stacked measurements, shape (3k, 3k)
    placed: tuple[int, ...] = ()  # contacts added at this state: never frozen, their residual stays exact
    frozen: tuple[FrozenContact, ...] = ()  # step_prior only


def transition_factor(x_j: hs.State, legs: Sequence[int], interval: Interval, imu: ImuNoise,
                      slip: SlipNoise) -> Transition:
    r"""
    Creates the factor of the interval after x_j over the given contacts, its whitener from Q^L at the current bias of
    x_j (Van Loan; frozen for the life of the factor), each contact with the interval's scale of the stance density if
    the inputs carry one (data/frontend.py).
    Args:
        - x_j: the current estimate at the start of the interval
        - legs: the contacts in both states, in the column order of x_j
        - interval: the IMU interval
        - imu, slip: noise densities
    Returns:
        - the factor
    """
    scale = None if interval.slip_scale is None else np.asarray(interval.slip_scale)[list(legs)]
    _, QL = transition_matrices(interval.w - x_j.b_w, interval.a - x_j.b_a, interval.dt, imu, slip, len(legs), scale)
    return Transition(np.asarray(interval.a, dtype=float), np.asarray(interval.w, dtype=float), float(interval.dt),
                      tuple(legs), whitener(QL))


def kinematic_factor(y: np.ndarray, J: np.ndarray, legs: Sequence[int], noise: KinematicNoise,
                     placed: Sequence[int] = ()) -> Kinematic:
    """
    Creates the kinematic factor of one state, with the noise of its contacts stacked into one covariance
    (models/sensors.py kinematic_covariance): a joint two chains share correlates their rows.
    Args:
        - y: contact points of all the robot's contacts, B, m, shape (M, 3)
        - J: their joint Jacobians, m/rad, shape (M, 3, n)
        - legs: the robot contacts measured, ascending
        - noise: kinematic noise
        - placed: the contacts added at this state
    Returns:
        - the factor
    """
    legs = tuple(int(i) for i in legs)
    W = whitener(kinematic_covariance(J[list(legs)], noise)) if legs else np.zeros((0, 0))
    return Kinematic(np.asarray(y, dtype=float), legs, W, tuple(int(i) for i in placed))


def freeze(f: Kinematic, x: hs.State) -> Kinematic:
    """
    Returns the factor with its corrected contacts kept as their linear model at the warm start x (step_prior).
    """
    e_all, J_all = numeric(_kinematic_function(x.m), x.pack(), f.y[list(x.legs)].ravel())
    frozen = []
    for leg in f.legs:
        if leg in f.placed:
            continue
        rows = slice(3 * x.column(leg), 3 * x.column(leg) + 3)
        frozen.append(FrozenContact(leg, e_all[rows], J_all[rows], x))
    return Kinematic(f.y, f.legs, f.W, f.placed, tuple(frozen))


def transition_residual(t: Transition, x_j: hs.State, x_j1: hs.State) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Evaluates the whitened transition residual and its Jacobians on the increments of the two states
    (docs/contact_aided_mhe.md, Hartley's transition).
    Args:
        - t: the factor
        - x_j, x_j1: the states at its two ends
    Returns:
        - e, shape (15 + 3m',)
        - Jacobian on x_j, shape (15 + 3m', 15 + 3m_j)
        - Jacobian on x_j1, shape (15 + 3m', 15 + 3m_j1)
    """
    pj, pj1 = restrict(x_j, t.legs), restrict(x_j1, t.legs)
    e, J0, J1 = numeric(_transition_function(len(t.legs)), pj.pack(), pj1.pack(), t.a, t.w, t.dt)
    A0 = np.zeros((len(e), hs.dim(x_j.m)))
    A1 = np.zeros((len(e), hs.dim(x_j1.m)))
    A0[:, [*base_and_contacts(x_j, t.legs), *range(hs.BASE + 3 * x_j.m, hs.BASE + 6 + 3 * x_j.m)]] = J0
    A1[:, [*base_and_contacts(x_j1, t.legs), *range(hs.BASE + 3 * x_j1.m, hs.BASE + 6 + 3 * x_j1.m)]] = J1
    return t.W @ e, t.W @ A0, t.W @ A1


def kinematic_residual(f: Kinematic, x: hs.State) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Evaluates the whitened kinematic residuals of the measured contacts and their Jacobian on the increment of x. A
    frozen contact's residual is its linear model; an added contact's stays exact.
    Args:
        - f: the factor
        - x: the state
    Returns:
        - e, shape (3k,)
        - Jacobian, shape (3k, 15 + 3m)
    """
    e_all, J_all = numeric(_kinematic_function(x.m), x.pack(), f.y[list(x.legs)].ravel())
    frozen = {c.leg: c for c in f.frozen}
    e = np.zeros(3 * len(f.legs))
    J = np.zeros((3 * len(f.legs), hs.dim(x.m)))
    for r, leg in enumerate(f.legs):
        rows = slice(3 * r, 3 * r + 3)
        if leg in frozen:
            c = frozen[leg]
            e[rows], J[rows] = c.e0 + c.J0 @ hs.boxminus(x, c.x_lin), c.J0
        else:
            source = slice(3 * x.column(leg), 3 * x.column(leg) + 3)
            e[rows], J[rows] = e_all[source], J_all[source]
    return f.W @ e, f.W @ J


def arrival_residual(arrival: SqrtArrival, x: hs.State) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Evaluates the arrival residual W_0 \xi[S_0] + c_0 and its Jacobian on the increment of x, W_0 S_0, kept at the
    anchor.
    Args:
        - arrival: the arrival
        - x: the oldest state
    Returns:
        - e, shape (r,)
        - Jacobian, shape (r, 15 + 3m)
    """
    xi = hs.boxminus(x, arrival.anchor)
    J = np.zeros((len(arrival.c0), hs.dim(x.m)))
    J[:, arrival.S0] = arrival.W0
    return arrival.W0 @ xi[arrival.S0] + arrival.c0, J
