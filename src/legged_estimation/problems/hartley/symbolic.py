r"""
The stages of Hartley's window for Fatrop and acados, independent of any window (a cache entry is built before one
exists): CasADi expressions in the slot layout of problems/hartley/slots.py, from the model's residuals and their
automatic derivatives, so that the factors are the window's own (docs/contact_aided_mhe.md):

    e^f = (W_bb (\phi, \rho_v, \rho_p, \theta_{j+1} - \theta_j), W_i \rho_{c_i})
        W_i = 0 for a slot not in both states
    e^y = W^y (y - R^\top (p_c - p))
        rows of a contact not measured: zero
    e^0 = e_0 + W_0 \delta_0
        the arrival, its Jacobian the anchor's

A slot whose contact is not in a state holds a finite placeholder, which no factor weighs: SE_{2+m}(3) acts column by
column and the Jacobians are block lower triangular in the columns, so a zero-weighted column changes no other
residual.
"""

from __future__ import annotations

import casadi as ca

from legged_estimation.models.hartley import symbolic as hsym
from legged_estimation.problems.hartley.slots import BASE_COLUMNS, stage_layout
from legged_estimation.problems.symbolic import Stages, lower_triangular



def transition_whitener(wbb: ca.SX, wf: ca.SX, m: int) -> ca.SX:
    """
    Returns a transition's whitener in the slot tangent, from the lower triangles of its base and bias block and of each
    contact's block.
    Args:
        - wbb: shape (120,)
        - wf: shape (6m,)
        - m: the number of slots
    Returns:
        - shape (15 + 3m, 15 + 3m)
    """
    n = 15 + 3 * m
    base = [*range(BASE_COLUMNS), *range(BASE_COLUMNS + 3 * m, n)]
    Wbb = lower_triangular(wbb, 15)
    W = ca.SX(n, n)
    for p, row in enumerate(base):
        for q, col in enumerate(base[: p + 1]):
            W[row, col] = Wbb[p, q]
    for i in range(m):
        Wi = lower_triangular(wf[6 * i : 6 * i + 6], 3)
        rows = slice(BASE_COLUMNS + 3 * i, BASE_COLUMNS + 3 + 3 * i)
        W[rows, rows] = Wi
    return W


def stages(m: int) -> Stages:
    r"""
    Returns the window's stages (problems/symbolic.py Stages) in the slot layout. The arrival keeps the Jacobian at the
    anchor, so it is linear in its increment and its residual comes from the numbers; a slot no factor weighs has a unit
    residual on its own increment, zero at the start, so that its increment stays zero (docs/contact_aided_mhe.md):

        x_k = \bar x_k \boxplus s_k \circ z
        x_{k+1} = \bar x_{k+1} \boxplus s_{k+1} \circ v
        y_k = (W^f e_k(x_k, x_{k+1}), W^y e^y_k(x_k), f_k \circ z_slots)      f_k: 1 for a slot node k does not hold
        y_0 = (e_0 + W_0 (s_0 \circ z), y_k)      k = 0

    Args:
        - m: the number of contacts, the slots of every state
    Returns:
        - the stages; parameters as slots.stage_layout says, p_global e_0, W_0 column-major
    """
    n = 15 + 3 * m
    r = hsym.build_residuals(m)
    layout = stage_layout(m)
    dz, dv = ca.SX.sym("z", n), ca.SX.sym("v", n)
    p, pg = ca.SX.sym("p", layout["free"].stop), ca.SX.sym("p_global", n + n * n)
    x0, x1, imu, wbb, wf, y, wy, s0, s1, free = (p[layout[name]] for name in ("x0", "x1", "imu", "wbb", "wf", "y", "wy",
                                                                               "s0", "s1", "free"))
    e0, W0 = pg[:n], ca.reshape(pg[n:], n, n)
    d0, d1 = s0 * dz, s1 * dv
    transition = ca.mtimes(transition_whitener(wbb, wf, m), r.transition(x0, x1, d0, d1, imu[0:3], imu[3:6], imu[6]))
    kinematic = ca.mtimes(lower_triangular(wy, 3 * m), r.kinematic(x0, d0, y))
    held = ca.vertcat(*[free[i] * dz[BASE_COLUMNS + 3 * i : BASE_COLUMNS + 3 + 3 * i] for i in range(m)])
    arrival = e0 + ca.mtimes(W0, d0)
    own = ca.vertcat(kinematic, held)
    middle = ca.vertcat(transition, own)
    return Stages(dz, dv, p, pg, ca.vertcat(arrival, middle), middle, own, ca.vertcat(arrival, own))
