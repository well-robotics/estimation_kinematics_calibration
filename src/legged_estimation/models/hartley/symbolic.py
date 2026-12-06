r"""
Hartley's model in CasADi: the state, its increment, the exact step and the residuals of docs/contact_aided_mhe.md, as
the automatic-differentiation references of the tests and the expressions of the window solvers. The numpy closed forms
of state.py, process.py and measurement.py are their twins.

A state is packed as R row-major (9), the columns v, p, p_{c_1}, ... (3 each) and (b_\omega, b_a): 21 + 3m numbers for m
contacts. The residuals, before whitening:

    r = Log(f_j(X_j)^{-1} X_{j+1}),  \theta_{j+1} - \theta_j      transition (body frame at the end of the step)
    e^y_i = y_i - R^\top (p_{c_i} - p)                           kinematics

    \partial r / \partial \delta_j = -J_r^{-1}(r) Ad_{X_{j+1}}^{-1} \Phi_g
    \partial r / \partial \delta\theta_j = -J_l^{-1}(r) B_j
    \partial r / \partial \delta_{j+1} = J_r^{-1}(r) Ad_{X_{j+1}}^{-1}

with B_j the bias block of e^{A^L dt}. The window code takes these Jacobians from the automatic derivative of
transition_residual, exact at every angle, and needs no bound on the rate. psi and bias_block write B_j out by the \Psi
series of process.psi with i + j <= 8 at every angle, CAEKF's expression: exact to rounding below |\hat\omega| dt = 0.1
(process.PSI_SERIES_ANGLE), about 1e-9 at 0.5. They serve the tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import casadi as ca

from legged_estimation.lie.symbolic import sek3 as csek3
from legged_estimation.lie.symbolic import so3 as cso3
from legged_estimation.models.hartley.process import PSI_TERMS
from legged_estimation.models.sensors import GRAVITY_W


@dataclass
class SymState:
    """
    A state of Hartley's model as CasADi expressions: the group element (R_WB and the columns v, p, contacts) and the
    biases.
    """

    R_WB: ca.SX
    v: ca.SX
    p: ca.SX
    feet: list
    b_w: ca.SX
    b_a: ca.SX

    @property
    def cols(self) -> list:
        """
        The columns of the group element: v, p, then the contacts.
        """
        return [self.v, self.p, *self.feet]

    def pack(self) -> ca.SX:
        """
        Flattens as R_WB row-major, v, p, contacts, b_w, b_a (State.pack).
        """
        return ca.vertcat(ca.reshape(self.R_WB.T, 9, 1), self.v, self.p, *self.feet, self.b_w, self.b_a)


def unpack(z: ca.SX | ca.DM, m: int) -> SymState:
    """
    Reads a packed state.
    Args:
        - z: R_WB row-major, v, p, the contacts, b_w, b_a (State.pack), shape (21 + 3m,)
        - m: number of contacts
    Returns:
        - the state, its entries slices of z
    """
    f = 15 + 3 * m
    return SymState(R_WB=ca.reshape(z[0:9], 3, 3).T, v=z[9:12], p=z[12:15],
                    feet=[z[15 + 3 * i : 18 + 3 * i] for i in range(m)], b_w=z[f : f + 3], b_a=z[f + 3 : f + 6])


def with_group(x: SymState, R: ca.SX, cols: list, b_w: ca.SX | None = None, b_a: ca.SX | None = None) -> SymState:
    """
    Returns x with its group element replaced (and its biases, if given).
    """
    return SymState(R, cols[0], cols[1], list(cols[2:]), x.b_w if b_w is None else b_w, x.b_a if b_a is None else b_a)


def boxplus(x: SymState, d: ca.SX) -> SymState:
    r"""
    Returns x \boxplus \delta = (Exp(\delta) X, \theta + \delta\theta).
    Args:
        - x: the state
        - d: the increment, order (\delta_R, \delta_v, \delta_p, \delta_{c_i}, \delta b_\omega, \delta b_a), shape (15 +
          3m,)
    Returns:
        - the moved state
    """
    n = 9 + 3 * len(x.feet)
    R, cols = csek3.compose(*csek3.exp(d[0:n]), x.R_WB, x.cols)
    return with_group(x, R, cols, x.b_w + d[n : n + 3], x.b_a + d[n + 3 : n + 6])


def boxminus(x: SymState, y: SymState) -> ca.SX:
    r"""
    Returns x \boxminus y = (Log(X Y^{-1}), \theta_x - \theta_y); x and y must carry the same contacts.
    """
    R, cols = csek3.compose(x.R_WB, x.cols, *csek3.inverse(y.R_WB, y.cols))
    return ca.vertcat(csek3.log(R, cols), x.b_w - y.b_w, x.b_a - y.b_a)


def propagate(x: SymState, a: ca.SX | ca.DM, w: ca.SX | ca.DM, dt: ca.SX | float) -> SymState:
    r"""
    The exact zero-order-hold step f_k of process.propagate.
    Args:
        - x: state at the start of the interval
        - a: specific force reading, B, m/s^2, shape (3,)
        - w: angular rate reading, B, rad/s, shape (3,)
        - dt: interval length, s
    Returns:
        - the prediction at the end of the interval, with the same contacts
    """
    g_w = ca.DM(GRAVITY_W)
    a_hat, w_hat = a - x.b_a, w - x.b_w
    R = x.R_WB
    return SymState(R_WB=ca.mtimes(R, cso3.gamma(0, w_hat, dt)),
                    v=x.v + ca.mtimes(R, ca.mtimes(cso3.gamma(1, w_hat, dt), a_hat)) + g_w * dt,
                    p=x.p + dt * x.v + ca.mtimes(R, ca.mtimes(cso3.gamma(2, w_hat, dt), a_hat)) + 0.5 * g_w * dt * dt,
                    feet=list(x.feet), b_w=x.b_w, b_a=x.b_a)


def adjoint_inv(R: ca.SX, cols: list) -> ca.SX:
    r"""
    Returns Ad_X^{-1} = Ad_{X^{-1}}: R^\top on the diagonal, -R^\top [t_i]_\times in the first block column.
    Args:
        - R: the rotation of X, B to W, shape (3, 3)
        - cols: its k columns, W, shape (3,) each
    Returns:
        - shape (3 + 3k, 3 + 3k)
    """
    k = len(cols)
    Ad = ca.SX.zeros(3 + 3 * k, 3 + 3 * k)
    Ad[0:3, 0:3] = R.T
    for i, t in enumerate(cols):
        rows = slice(3 + 3 * i, 6 + 3 * i)
        Ad[rows, rows] = R.T
        Ad[rows, 0:3] = -ca.mtimes(R.T, cso3.skew(t))
    return Ad


def psi(w_hat: ca.SX, a_hat: ca.SX, dt: ca.SX) -> tuple[ca.SX, ca.SX]:
    r"""
    Returns \Psi_1 and \Psi_2 by the double series of process.psi, i + j <= 8 at every angle: exact to rounding below
    |\hat\omega| dt = 0.1 only (module docstring).
    Args:
        - w_hat, a_hat: bias-corrected readings, B, rad/s and m/s^2, shape (3,) each
        - dt: interval length, s
    Returns:
        - \Psi_1, \Psi_2, shape (3, 3) each
    """
    terms = PSI_TERMS[0]
    W = cso3.skew(w_hat)
    Wa, Wj = [a_hat], [ca.SX.eye(3)]
    for _ in range(terms):
        Wa.append(ca.mtimes(W, Wa[-1]))
        Wj.append(ca.mtimes(Wj[-1], W))
    P1, P2 = ca.SX.zeros(3, 3), ca.SX.zeros(3, 3)
    for i in range(terms + 1):
        Si = cso3.skew(Wa[i])
        for j in range(terms + 1 - i):
            n = i + j
            term = ca.mtimes(Si, Wj[j]) / (math.factorial(i) * math.factorial(j + 1))
            P1 += dt ** (n + 2) / (n + 2) * term
            P2 += dt ** (n + 3) / ((n + 2) * (n + 3)) * term
    return P1, P2


def bias_block(w_hat: ca.SX, a_hat: ca.SX, dt: ca.SX, m: int) -> ca.SX:
    r"""
    Returns B on the group part of the increment: (-\Gamma_0^\top \Gamma_1, 0), (\Gamma_0^\top \Psi_1, -\Gamma_0^\top
    \Gamma_1), (\Gamma_0^\top \Psi_2, -\Gamma_0^\top \Gamma_2), the rows of process.bias_block, with \Psi of psi above.
    Args:
        - w_hat, a_hat: bias-corrected readings, B, rad/s and m/s^2, shape (3,) each
        - dt: interval length, s
        - m: number of contacts
    Returns:
        - columns (b_w, b_a), zero contact rows; shape (9 + 3m, 6)
    """
    G0T = cso3.gamma(0, w_hat, dt).T
    G1, G2 = cso3.gamma(1, w_hat, dt), cso3.gamma(2, w_hat, dt)
    P1, P2 = psi(w_hat, a_hat, dt)
    B = ca.SX.zeros(9 + 3 * m, 6)
    B[0:3, 0:3] = -ca.mtimes(G0T, G1)
    B[3:6, 0:3], B[3:6, 3:6] = ca.mtimes(G0T, P1), -ca.mtimes(G0T, G1)
    B[6:9, 0:3], B[6:9, 3:6] = ca.mtimes(G0T, P2), -ca.mtimes(G0T, G2)
    return B


def transition_residual(xj: SymState, xj1: SymState, a: ca.SX | ca.DM, w: ca.SX | ca.DM,
                        dt: ca.SX | float) -> ca.SX | ca.DM:
    r"""
    The transition residual (Log(f_j(X_j)^{-1} X_{j+1}), \theta_{j+1} - \theta_j), unwhitened.
    Args:
        - xj, xj1: the states at the two ends, with the same contacts in the same columns (else ValueError)
        - a: specific force reading, B, m/s^2, shape (3,)
        - w: angular rate reading, B, rad/s, shape (3,)
        - dt: interval length, s
    Returns:
        - order (R, v, p, c_i, b_w, b_a), the group part in the body frame at the end of the step; shape (15 + 3m,)
    """
    F = propagate(xj, a, w, dt)
    R, cols = csek3.compose(*csek3.inverse(F.R_WB, F.cols), xj1.R_WB, xj1.cols)
    return ca.vertcat(csek3.log(R, cols), xj1.b_w - xj.b_w, xj1.b_a - xj.b_a)


def kinematic_residual(x: SymState, y: ca.SX | ca.DM) -> ca.SX | ca.DM:
    r"""
    The kinematic residuals y_i - R^\top (p_{c_i} - p) of every contact column, unwhitened.
    Args:
        - x: the state
        - y: measured contact points relative to the base, B, m, in column order, shape (3m,)
    Returns:
        - B, m, shape (3m,)
    """
    return ca.vertcat(*[y[3 * i : 3 * i + 3] - ca.mtimes(x.R_WB.T, c - x.p) for i, c in enumerate(x.feet)])


@dataclass(frozen=True)
class Residuals:
    """
    CasADi Functions of the residual kinds of a model with m contacts, in the increments around reference states, as in
    Bloesch's symbolic.py.
    Note: each takes (references, increments, data) and returns the unwhitened residual; Jacobians are taken with
    casadi.jacobian on the same expressions. The arrival's coordinates xi are the residual; its Jacobian in the window
    is W_0 S_0, kept at the anchor (docs/contact_aided_mhe.md, Hartley's arrival: the Jacobian at the anchor), not the
    derivative of this expression.
    """

    m: int
    transition: ca.Function  # (xbar_j, xbar_j1, d_j, d_j1, a, w, dt) -> e (15 + 3m)
    kinematic: ca.Function  # (xbar, d, y) -> e (3m), y in column order
    arrival: ca.Function  # (xbar, d, anchor) -> xi (15 + 3m)


def build_residuals(m: int) -> Residuals:
    """
    Builds the residual Functions of a model with m contacts in the state.
    Args:
        - m: number of contacts
    Returns:
        - the three Functions, each in increments around packed reference states (Residuals)
    """
    n, z = 15 + 3 * m, 21 + 3 * m
    xb0, xb1, anc = ca.SX.sym("xbar0", z), ca.SX.sym("xbar1", z), ca.SX.sym("anchor", z)
    d0, d1 = ca.SX.sym("d0", n), ca.SX.sym("d1", n)
    a, w, dt, y = ca.SX.sym("a", 3), ca.SX.sym("w", 3), ca.SX.sym("dt"), ca.SX.sym("y", 3 * m)
    x0, x1 = boxplus(unpack(xb0, m), d0), boxplus(unpack(xb1, m), d1)
    return Residuals(
        m=m,
        transition=ca.Function("transition", [xb0, xb1, d0, d1, a, w, dt], [transition_residual(x0, x1, a, w, dt)]),
        kinematic=ca.Function("kinematic", [xb0, d0, y], [kinematic_residual(x0, y)]),
        arrival=ca.Function("arrival", [xb0, d0, anc], [boxminus(x0, unpack(anc, m))]),
    )
