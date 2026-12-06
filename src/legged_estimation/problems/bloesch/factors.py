r"""
The factors of Bloesch's window (docs/contact_aided_mhe.md), whitened once, when each is created:

    e^f_j = the body-frame transition residual (models/bloesch/symbolic.py)
        weight Q_B^{-1}, at the estimate of x_j when created
    e^y_{i,j} = y_{i,j} - R_j^\top (p_{c_i,j} - p_j)
        weight R_y^{-1}, stacked over the contacts the sample uses
    e^0 = W_0 \xi + c_0                                                       the invariant arrival

The arrival's Jacobian is the derivative of its \xi at the current state, W_0 d\xi/d\delta: this window is a cost's.
\xi holds the 12 + 3m quantities \phi(x) a translation and a rotation about gravity leave unchanged, then the
position and heading against the anchor, in 16 + 3m coordinates; the window then gains no information on position and
yaw. Every Jacobian comes from the automatic derivative of the model's residual.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.bloesch.process import Q_body, foot_densities
from legged_estimation.models.bloesch.symbolic import build_residuals
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, SlipNoise, kinematic_covariance
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.symbolic import at_zero_increments, curvature_at_zero, numeric
from legged_estimation.problems.whitening import whitener

@functools.cache
def _functions(m: int) -> dict:
    res = build_residuals(m)
    return {"transition": at_zero_increments(res.transition, (2, 3)),
            "kinematic": at_zero_increments(res.kinematic, (1,)),
            "arrival": at_zero_increments(res.arrival, (1,))}


@functools.cache
def _curvatures(m: int) -> dict:
    res = build_residuals(m)
    return {"transition": curvature_at_zero(res.transition, (2, 3)),
            "kinematic": curvature_at_zero(res.kinematic, (1,)),
            "arrival": curvature_at_zero(res.arrival, (1,))}


@dataclass(frozen=True)
class Transition:
    """
    One IMU interval: its reading and the frozen whitener of its body-frame residual.
    """

    a: np.ndarray  # specific force held over the interval, B, m/s^2, shape (3,)
    w: np.ndarray  # angular rate held over the interval, B, rad/s, shape (3,)
    dt: float  # interval length, s
    W: np.ndarray  # whitens the residual, shape (15 + 3m, 15 + 3m)


@dataclass(frozen=True)
class Kinematic:
    """
    The kinematic measurements of one state and their stacked whitener.
    """

    y: np.ndarray  # contact points in B, m, shape (m, 3)
    legs: tuple[int, ...]  # the contacts this sample uses (kin_use), ascending
    W: np.ndarray  # whitens the stacked measurements, shape (3k, 3k)


def transition_factor(x_j: bs.State, interval: Interval, imu: ImuNoise, slip: SlipNoise) -> Transition:
    r"""
    Creates a transition factor, its whitener from Q_B evaluated now, at the current estimate of x_j, each stance
    contact's density scaled by the interval's slip scale if the inputs carry one (models/bloesch/process.py
    foot_densities).
    Args:
        - x_j: the current estimate at the start of the interval
        - interval: the IMU interval
        - imu, slip: noise densities
    Returns:
        - the factor
    """
    Q = Q_body(x_j, interval.w, interval.dt, imu, foot_densities(interval.stance, slip, interval.slip_scale))
    return Transition(np.asarray(interval.a, dtype=float), np.asarray(interval.w, dtype=float), float(interval.dt),
                      whitener(Q))


def kinematic_factor(y: np.ndarray, J: np.ndarray, use: np.ndarray, noise: KinematicNoise) -> Kinematic | None:
    """
    Creates the kinematic factor of one state, with the noise of the contacts it uses stacked into one covariance
    (models/sensors.py kinematic_covariance): a joint two chains share correlates their rows.
    Args:
        - y: contact points in B, m, shape (m, 3)
        - J: their joint Jacobians, m/rad, shape (m, 3, n)
        - use: the contacts to use, shape (m,)
        - noise: kinematic noise
    Returns:
        - the factor, or None if the sample uses none
    """
    if len(use) != len(y):
        raise ValueError(f"the use flags name {len(use)} contacts, the sample holds {len(y)}")
    legs = tuple(int(i) for i in np.flatnonzero(use))
    if not legs:
        return None
    return Kinematic(np.asarray(y, dtype=float), legs, whitener(kinematic_covariance(J[list(legs)], noise)))


def transition_residual(t: Transition, x_j: bs.State, x_j1: bs.State) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates the whitened transition residual and its Jacobians on the increments of the two states.
    Args:
        - t: the factor
        - x_j, x_j1: the states at its two ends
    Returns:
        - e, shape (15 + 3m,)
        - Jacobian on x_j, shape (15 + 3m, 15 + 3m)
        - Jacobian on x_j1, shape (15 + 3m, 15 + 3m)
    """
    e, A0, A1 = numeric(_functions(x_j.m)["transition"], x_j.pack(), x_j1.pack(), t.a, t.w, t.dt)
    return t.W @ e, t.W @ A0, t.W @ A1


def kinematic_residual(f: Kinematic, x: bs.State) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluates the whitened kinematic residuals of the contacts used and their Jacobian on the increment of x.
    Args:
        - f: the factor
        - x: the state
    Returns:
        - e, shape (3k,)
        - Jacobian, shape (3k, 15 + 3m)
    """
    e, J = numeric(_functions(x.m)["kinematic"], x.pack(), f.y.ravel())
    rows = [3 * i + r for i in f.legs for r in range(3)]
    return f.W @ e[rows], f.W @ J[rows]


def arrival_residual(arrival: SqrtArrival, x: bs.State) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Evaluates the arrival residual W_0 \xi + c_0 and its Jacobian on the increment of x.
    Args:
        - arrival: the arrival
        - x: the oldest state
    Returns:
        - e, shape (r,)
        - Jacobian, shape (r, 15 + 3m)
    """
    xi, J_xi = numeric(_functions(x.m)["arrival"], x.pack(), arrival.anchor.pack())
    return arrival.W0 @ xi + arrival.c0, arrival.W0 @ J_xi


def transition_curvature(t: Transition, x_j: bs.State, x_j1: bs.State, e: np.ndarray) -> np.ndarray:
    r"""
    Returns the second term of the exact Hessian of a transition factor's cost, d (J^\top W^\top e) / d\delta.
    Args:
        - t: the factor
        - x_j, x_j1: the states at its two ends
        - e: its whitened residual there
    Returns:
        - on the two increments stacked, shape (2 (15 + 3m), 2 (15 + 3m))
    """
    return numeric(_curvatures(x_j.m)["transition"], x_j.pack(), x_j1.pack(), t.a, t.w, t.dt, t.W.T @ e)[0]


def kinematic_curvature(f: Kinematic, x: bs.State, e: np.ndarray) -> np.ndarray:
    r"""
    Returns the second term of the exact Hessian of a kinematic factor's cost.
    Args:
        - f: the factor
        - x: the state
        - e: its whitened residual there, shape (3k,)
    Returns:
        - on the increment of x, shape (15 + 3m, 15 + 3m)
    """
    lam = np.zeros(3 * x.m)
    lam[[3 * i + r for i in f.legs for r in range(3)]] = f.W.T @ e
    return numeric(_curvatures(x.m)["kinematic"], x.pack(), f.y.ravel(), lam)[0]


def arrival_curvature(arrival: SqrtArrival, x: bs.State, e: np.ndarray) -> np.ndarray:
    r"""
    Returns the second term of the exact Hessian of the arrival's cost.
    Args:
        - arrival: the arrival
        - x: the oldest state
        - e: its whitened residual there
    Returns:
        - on the increment of x, shape (15 + 3m, 15 + 3m)
    """
    return numeric(_curvatures(x.m)["arrival"], x.pack(), arrival.anchor.pack(), arrival.W0.T @ e)[0]


def invariant_jacobian(x: bs.State) -> np.ndarray:
    r"""
    Returns \Xi, the Jacobian of the invariant arrival's \xi at x_s = x^a = x, of full column rank: the first 12 + 3m
    rows annihilate U(x), the last four are invertible on it.
    Args:
        - x: the state
    Returns:
        - shape (16 + 3m, 15 + 3m)
    """
    return numeric(_functions(x.m)["arrival"], x.pack(), x.pack())[1]


def left_inverse(Xi: np.ndarray) -> np.ndarray:
    r"""
    Returns \Xi^+ with \Xi^+ \Xi = I, by QR: the Moore-Penrose inverse of a matrix of full column rank.
    Args:
        - Xi: shape (r, n), r >= n
    Returns:
        - shape (n, r)
    """
    Q, R = np.linalg.qr(Xi)
    return solve_triangular(R, Q.T, lower=False)


def in_arrival_coordinates(W: np.ndarray, x: bs.State) -> np.ndarray:
    r"""
    Rewrites a square-root information on the increment at x for an arrival anchored at x, W \Xi^+: the same cost to
    first order.
    Args:
        - W: shape (r, 15 + 3m)
        - x: its linearization point, the new anchor
    Returns:
        - W_0, shape (r, 16 + 3m)
    """
    return W @ left_inverse(invariant_jacobian(x))
