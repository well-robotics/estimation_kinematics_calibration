r"""
Evaluating a residual and its automatic derivative at zero increments, from the Functions of a model's symbolic.py: the
model defines the residual once, and the window takes its Jacobians from it, exact at every step angle; the residual's
Log is exact to rounding below pi - 1e-3 and wrong without an error above it. stages gives the expressions Fatrop and
acados solve, from those same residuals.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np


def at_zero_increments(fn: ca.Function, increments: tuple[int, ...]) -> ca.Function:
    """
    Returns a Function of a residual and its Jacobians with respect to its increments, those set to zero.
    Args:
        - fn: a Function of references, increments and data, one output
        - increments: the positions of the increments among its inputs
    Returns:
        - a Function of the other inputs, outputs the residual and one Jacobian per increment
    """
    args = [ca.SX.sym(fn.name_in(i), fn.size_in(i)) for i in range(fn.n_in())]
    e = fn(*args)
    if isinstance(e, (tuple, list)):
        e = e[0]
    outputs = [ca.densify(ca.jacobian(e, args[i])) for i in increments]
    full = ca.Function(f"{fn.name()}_full", args, [e, *outputs])
    kept = [a for i, a in enumerate(args) if i not in increments]
    values = [ca.DM.zeros(fn.size_in(i)) if i in increments else args[i] for i in range(fn.n_in())]
    return ca.Function(f"{fn.name()}_at_zero", kept, full(*values))


def curvature_at_zero(fn: ca.Function, increments: tuple[int, ...]) -> ca.Function:
    r"""
    Returns a Function of the curvature of a residual r with respect to its increments, those set to zero: the second
    term of the exact Hessian of 1/2 |W r|^2,

        H = J^\top W^\top W J + d (J^\top \lambda) / d\delta       \lambda = W^\top W r held fixed

    Args:
        - fn: a Function of references, increments and data, one output
        - increments: the positions of the increments among its inputs
    Returns:
        - a Function of the other inputs and \lambda, its output d (J^\top \lambda) / d\delta on the increments stacked
    """
    args = [ca.SX.sym(fn.name_in(i), fn.size_in(i)) for i in range(fn.n_in())]
    e = fn(*args)
    if isinstance(e, (tuple, list)):
        e = e[0]
    d = ca.vertcat(*[args[i] for i in increments])
    lam = ca.SX.sym("lam", e.size1())
    full = ca.Function(f"{fn.name()}_curvature", [*args, lam],
                       [ca.densify(ca.jacobian(ca.mtimes(ca.jacobian(e, d).T, lam), d))])
    kept = [a for i, a in enumerate(args) if i not in increments]
    values = [ca.DM.zeros(fn.size_in(i)) if i in increments else args[i] for i in range(fn.n_in())]
    return ca.Function(f"{fn.name()}_curvature_at_zero", [*kept, lam], [full(*values, lam)])


def lower_triangular(v: ca.SX, n: int) -> ca.SX:
    """
    Returns the n x n lower triangular matrix with these entries, in the order of numpy's tril_indices.
    Args:
        - v: the entries, shape (n (n + 1) / 2,)
        - n: its size
    """
    out = ca.SX(n, n)
    for q, (r, c) in enumerate(zip(*np.tril_indices(n), strict=True)):
        out[int(r), int(c)] = v[q]
    return out


@dataclass(frozen=True)
class Stages:
    r"""
    A window as an optimal control problem over its scaled increments, for a solver that takes one (Fatrop, acados).
    Node k holds z_k, and the control of its interval is the next node's:

        z_{k+1} = v_k
        \delta_k = s_k \circ z_k
        min 1/2 |y_0|^2 + ... + 1/2 |y_N|^2      whitened residuals at \bar x \boxplus \delta

    The dynamics are linear, so a Gauss-Newton iteration from zero increments is a Gauss-Newton step of the window.
    Later iterations keep the chart of the start, where a window's own steps move it: they meet at a cost's minimum, and
    only a cost has one.
    """

    z: ca.SX  # the node's scaled increment, shape (d,)
    v: ca.SX  # the next node's, shape (d,)
    p: ca.SX  # a stage's parameters
    p_global: ca.SX  # the arrival's
    first: ca.SX  # y_0: the arrival and the oldest node's factors
    middle: ca.SX  # y_k
    last: ca.SX  # y_N: the newest node's own factors
    alone: ca.SX  # y_0 of a window of one state: the arrival and that node's own factors

    def function(self, name: str) -> ca.Function:
        """
        Returns the Function of all four, whose generated code keys a build.
        """
        return ca.Function(name, [self.z, self.v, self.p, self.p_global], [self.first, self.middle, self.last,
                                                                           self.alone])


def stages(family: str, m: int) -> Stages:
    """
    Returns a window's stages, independent of any window.
    Args:
        - family: bloesch or hartley
        - m: the robot's number of contacts
    Returns:
        - the stages
    """
    if family == "hartley":
        from legged_estimation.problems.hartley.symbolic import stages as hartley_stages

        return hartley_stages(m)
    if family == "bloesch":
        from legged_estimation.problems.bloesch.symbolic import stages as bloesch_stages

        return bloesch_stages(m)
    raise ValueError(f"no window family {family!r}")


def numeric(fn: ca.Function, *args: np.ndarray | float) -> list[np.ndarray]:
    """
    Evaluates a Function on numbers.
    Returns:
        - each output as a dense array, a residual flattened
    """
    arrays = [np.array(v) for v in fn.call([ca.DM(a) for a in args])]
    return [a.ravel() if a.shape[1] == 1 else a for a in arrays]
