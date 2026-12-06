r"""
Bloesch's model in CasADi: the MHE's residuals of docs/contact_aided_mhe.md as functions of increments around reference
states, so that every Jacobian (and a solver's exact Hessian) is exact automatic differentiation. The numpy closed forms
of process.py and measurement.py are their twins.

A state enters as a packed reference \bar x (21 + 3m numbers: p, v, R row-major, contacts, b_a, b_\omega) and an
increment \delta in R^{15+3m}, x = \bar x \boxplus \delta. The residuals, before whitening:

    e^p_j = R_j^\top (p_{j+1} - p_j - dt v_j - 1/2 dt^2 g) - 1/2 dt^2 \hat a_j
        transition, in the body frame of x_j: Q_B is attitude-free
    e^v_j = R_j^\top (v_{j+1} - v_j - dt g) - dt \hat a_j
    e^\theta_j = Log(Exp(\hat\omega_j dt)^\top R_j^\top R_{j+1})
    e^{c_i}_j = R_j^\top (p_{c_i,j+1} - p_{c_i,j})
    e^b_j = b_{j+1} - b_j
    e^y_{i,j} = y_{i,j} - R_j^\top (p_{c_i,j} - p_j)                               kinematics
    \xi_s = (\phi(x_s) - \phi(x^a), p_s - p^a, \psi_s - \psi^a)                     the invariant arrival
    \phi(x) = (R^\top \hat g, R^\top v, R^\top (p_{c_i} - p), b_a, b_\omega) in R^{12+3m}       \hat g up

The body-frame transition residual is invariant under a world translation and a rotation about gravity, so a window
gains no information on position and yaw from it. \phi is invariant at every point (rank 11 + 3m, the four
unobservable directions its kernel), so along those directions only the last four coordinates of \xi move, and their
Jacobian there is invertible: \psi is the heading of the body x axis, the angle between the two horizontal headings
(smooth through zero, no wrapping).
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca

from legged_estimation.lie.symbolic import so3 as cso3
from legged_estimation.models.bloesch.state import UP, dim, packed
from legged_estimation.models.sensors import GRAVITY_W


@dataclass
class SymState:
    """
    A state of Bloesch's model as CasADi expressions.
    """

    p: ca.SX
    v: ca.SX
    R_WB: ca.SX
    feet: list[ca.SX]
    b_a: ca.SX
    b_w: ca.SX

    def pack(self) -> ca.SX:
        """
        Flattens in the order of State.pack (R row-major).
        """
        return ca.vertcat(self.p, self.v, ca.reshape(self.R_WB.T, 9, 1), *self.feet, self.b_a, self.b_w)


def unpack(z: ca.SX | ca.DM, m: int) -> SymState:
    """
    Reads a packed state.
    Args:
        - z: p, v, R_WB row-major, the contacts, b_a, b_w (State.pack), shape (21 + 3m,)
        - m: number of contacts
    Returns:
        - the state, its entries slices of z
    """
    f = 15 + 3 * m
    return SymState(p=z[0:3], v=z[3:6], R_WB=ca.reshape(z[6:15], 3, 3).T,
                    feet=[z[15 + 3 * i : 18 + 3 * i] for i in range(m)], b_a=z[f : f + 3], b_w=z[f + 3 : f + 6])


def boxplus(x: SymState, d: ca.SX) -> SymState:
    r"""
    Returns x \boxplus \delta: vector parts added, attitude right-multiplied.
    Args:
        - x: the state
        - d: the increment, order (p, v, theta, c_0..c_{m-1}, b_a, b_w), shape (15 + 3m,)
    Returns:
        - the moved state
    """
    m = len(x.feet)
    f = 9 + 3 * m
    return SymState(p=x.p + d[0:3], v=x.v + d[3:6], R_WB=ca.mtimes(x.R_WB, cso3.exp(d[6:9])),
                    feet=[x.feet[i] + d[9 + 3 * i : 12 + 3 * i] for i in range(m)], b_a=x.b_a + d[f : f + 3],
                    b_w=x.b_w + d[f + 3 : f + 6])


def boxminus(x: SymState, y: SymState) -> ca.SX:
    r"""
    Returns x \boxminus y, attitude part Log(R_y^\top R_x).
    """
    return ca.vertcat(x.p - y.p, x.v - y.v, cso3.log(ca.mtimes(y.R_WB.T, x.R_WB)),
                      *[a - b for a, b in zip(x.feet, y.feet, strict=True)], x.b_a - y.b_a, x.b_w - y.b_w)


def propagate(x: SymState, a: ca.SX | ca.DM, w: ca.SX | ca.DM, dt: ca.SX | float) -> SymState:
    """
    The one-step model of process.propagate, the reading held over the interval.
    Args:
        - x: state at the start of the interval
        - a: specific force reading, B, m/s^2, shape (3,)
        - w: angular rate reading, B, rad/s, shape (3,)
        - dt: interval length, s
    Returns:
        - the state at the end of the interval
    """
    g = ca.DM(GRAVITY_W)
    acc_w = ca.mtimes(x.R_WB, a - x.b_a) + g
    return SymState(p=x.p + dt * x.v + 0.5 * dt * dt * acc_w, v=x.v + dt * acc_w,
                    R_WB=ca.mtimes(x.R_WB, cso3.exp((w - x.b_w) * dt)), feet=list(x.feet), b_a=x.b_a, b_w=x.b_w)


def transition_residual(xj: SymState, xj1: SymState, a: ca.SX | ca.DM, w: ca.SX | ca.DM,
                        dt: ca.SX | float) -> ca.SX | ca.DM:
    """
    The body-frame transition residual of the interval from x_j to x_{j+1} (module docstring), unwhitened.
    Args:
        - xj, xj1: the states at the two ends, with the same contacts
        - a: specific force reading, B, m/s^2, shape (3,)
        - w: angular rate reading, B, rad/s, shape (3,)
        - dt: interval length, s
    Returns:
        - order (p, v, theta, c_0..c_{m-1}, b_a, b_w), in the body frame of x_j; shape (15 + 3m,)
    """
    g = ca.DM(GRAVITY_W)
    Rt = xj.R_WB.T
    a_hat = a - xj.b_a
    w_hat = w - xj.b_w
    e_p = ca.mtimes(Rt, xj1.p - xj.p - dt * xj.v - 0.5 * dt * dt * g) - 0.5 * dt * dt * a_hat
    e_v = ca.mtimes(Rt, xj1.v - xj.v - dt * g) - dt * a_hat
    e_th = cso3.log(ca.mtimes(cso3.exp(w_hat * dt).T, ca.mtimes(Rt, xj1.R_WB)))
    e_c = [ca.mtimes(Rt, c1 - c0) for c0, c1 in zip(xj.feet, xj1.feet, strict=True)]
    return ca.vertcat(e_p, e_v, e_th, *e_c, xj1.b_a - xj.b_a, xj1.b_w - xj.b_w)


def inject(xj: SymState, u: ca.SX, a: ca.SX, w: ca.SX, dt: ca.SX) -> SymState:
    r"""
    Inverts transition_residual in its second state: returns the x_{j+1} whose residual from x_j is u,

        p' = p + dt v + 1/2 dt^2 g + R (1/2 dt^2 \hat a + u_p)
        v' = v + dt g + R (dt \hat a + u_v)
        R' = R Exp(\hat\omega dt) Exp(u_\theta)
        c_i' = c_i + R u_{c_i}
        b' = b + u_b

    with the biases of x_j, so that the process noise can be a decision variable (an optimal-control input) instead of a
    residual. transition_residual inverts it for |u_\theta| below \pi - 1e-3 (the CasADi Log, lie/symbolic/so3.py); with
    u = 0 it is propagate.
    Args:
        - xj: the state at the start of the interval
        - u: the body-frame transition residual, order (p, v, theta, c_0..c_{m-1}, b_a, b_w), shape (15 + 3m,)
        - a, w: IMU reading of the interval
        - dt: interval length, s
    Returns:
        - the state at the end of the interval
    """
    m = len(xj.feet)
    f = 9 + 3 * m
    g = ca.DM(GRAVITY_W)
    a_hat = a - xj.b_a
    w_hat = w - xj.b_w
    return SymState(p=xj.p + dt * xj.v + 0.5 * dt * dt * g + ca.mtimes(xj.R_WB, 0.5 * dt * dt * a_hat + u[0:3]),
                    v=xj.v + dt * g + ca.mtimes(xj.R_WB, dt * a_hat + u[3:6]),
                    R_WB=ca.mtimes(ca.mtimes(xj.R_WB, cso3.exp(w_hat * dt)), cso3.exp(u[6:9])),
                    feet=[xj.feet[i] + ca.mtimes(xj.R_WB, u[9 + 3 * i : 12 + 3 * i]) for i in range(m)],
                    b_a=xj.b_a + u[f : f + 3], b_w=xj.b_w + u[f + 3 : f + 6])


def kinematic_residual(x: SymState, y: ca.SX | ca.DM) -> ca.SX | ca.DM:
    r"""
    The kinematic residuals y_i - R^\top (p_{c_i} - p) of every contact, unwhitened.
    Args:
        - x: the state
        - y: measured contact points relative to the base, B, m, contacts stacked, shape (3m,)
    Returns:
        - B, m, shape (3m,)
    """
    return ca.vertcat(*[y[3 * i : 3 * i + 3] - ca.mtimes(x.R_WB.T, c - x.p) for i, c in enumerate(x.feet)])


def invariants(x: SymState) -> ca.SX | ca.DM:
    r"""
    The quantities \phi(x) that a world translation and a rotation about gravity leave unchanged.
    Note: their Jacobian has rank 11 + 3m (the gravity direction is a unit vector) and annihilates exactly the four
    unobservable directions.
    Args:
        - x: the state
    Returns:
        - R^\top UP (3), R^\top v (3, m/s), R^\top (p_{c_i} - p) (3m, m), b_a, b_w; shape (12 + 3m,)
    """
    Rt = x.R_WB.T
    return ca.vertcat(ca.mtimes(Rt, ca.DM(UP)), ca.mtimes(Rt, x.v), *[ca.mtimes(Rt, c - x.p) for c in x.feet], x.b_a,
                      x.b_w)


def orbit_difference(x: SymState, anchor: SymState) -> ca.SX:
    r"""
    The four coordinates along the unobservable directions, relative to the anchor.
    Args:
        - x: the state
        - anchor: the arrival's anchor
    Returns:
        - p - p^a (W, m) and the heading difference \psi - \psi^a of the body x axis, the angle from the anchor's
          horizontal heading to x's, positive for a turn about UP (rad); shape (4,)
    """
    hx, hy, ax, ay = x.R_WB[0, 0], x.R_WB[1, 0], anchor.R_WB[0, 0], anchor.R_WB[1, 0]
    return ca.vertcat(x.p - anchor.p, ca.atan2(ax * hy - ay * hx, ax * hx + ay * hy))


@dataclass(frozen=True)
class Residuals:
    """
    CasADi Functions of the residual kinds of a model with m contacts, in the increments around reference states.
    Note: each takes (references, increments, data) and returns the unwhitened residual; Jacobians are taken with
    casadi.jacobian on the same expressions.
    """

    m: int
    transition: ca.Function  # (xbar_j, xbar_j1, d_j, d_j1, a, w, dt) -> e (15 + 3m)
    kinematic: ca.Function  # (xbar, d, y) -> e (3m)
    arrival: ca.Function  # (xbar, d, anchor) -> (phi(x) - phi(anchor), p - p_a, psi - psi_a) (16 + 3m)


def build_residuals(m: int) -> Residuals:
    """
    Builds the residual Functions of a model with m contacts.
    Args:
        - m: number of contacts
    Returns:
        - the three Functions, each in increments around packed reference states (Residuals)
    """
    n, z = dim(m), packed(m)
    xb0, xb1, anc = ca.SX.sym("xbar0", z), ca.SX.sym("xbar1", z), ca.SX.sym("anchor", z)
    d0, d1 = ca.SX.sym("d0", n), ca.SX.sym("d1", n)
    a, w, dt, y = ca.SX.sym("a", 3), ca.SX.sym("w", 3), ca.SX.sym("dt"), ca.SX.sym("y", 3 * m)
    x0, x1 = boxplus(unpack(xb0, m), d0), boxplus(unpack(xb1, m), d1)
    a0 = unpack(anc, m)
    return Residuals(
        m=m,
        transition=ca.Function("transition", [xb0, xb1, d0, d1, a, w, dt], [transition_residual(x0, x1, a, w, dt)]),
        kinematic=ca.Function("kinematic", [xb0, d0, y], [kinematic_residual(x0, y)]),
        arrival=ca.Function("arrival", [xb0, d0, anc],
                            [ca.vertcat(invariants(x0) - invariants(a0), orbit_difference(x0, a0))]),
    )

