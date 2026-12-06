r"""
A window's stages (problems/symbolic.py Stages) as one CasADi NLP for Fatrop, conda's CasADi plugin with no code of our
own. Node k holds z_k and, below the newest, the control v_k, with the dynamics z_{k+1} = v_k; the cost is the sum of
the stages' 1/2 |y_k|^2. Fatrop is told the structure (structure_detection manual: N = n - 1, nx = d at every node,
nu = d below the newest, no stage constraints), since its detection refuses a window of one state.

A process holds one native back-end (inference/native/claim.py): building the first solver loads the plugin, and what
it maps is checked before and after.
"""

from __future__ import annotations

import casadi as ca
import numpy as np

from legged_estimation.inference.native.claim import CLAIMED, claim, release
from legged_estimation.inference.native.guard import check_mapped


def window_nlp(stages: ca.Function, n: int, d: int, n_parameters: int, n_global: int) -> dict:
    """
    Returns the NLP of a window of n states.
    Args:
        - stages: a Function (z, v, p, p_global) -> (first, middle, last, alone), Stages.function's outputs
        - n: the number of states
        - d: each node's increment
        - n_parameters: a stage's parameters
        - n_global: the arrival's
    Returns:
        - x (z_0, v_0, z_1, v_1, ..., z_{n-1}), f, g and p (each stage's parameters, then p_global), as nlpsol reads
    """
    Z = [ca.SX.sym(f"z{k}", d) for k in range(n)]
    V = [ca.SX.sym(f"v{k}", d) for k in range(n - 1)]
    P, PG = ca.SX.sym("P", n_parameters, n), ca.SX.sym("PG", n_global)
    zero = ca.DM.zeros(d)
    cost, g, x = 0, [], []
    for k in range(n):
        y = stages(Z[k], V[k] if k < n - 1 else zero, P[:, k], PG)
        cost += 0.5 * ca.sumsqr(y[3] if n == 1 else y[0] if k == 0 else y[1] if k < n - 1 else y[2])
        x.append(Z[k])
        if k < n - 1:
            g.append(Z[k + 1] - V[k])
            x.append(V[k])
    return {"x": ca.vertcat(*x), "f": cost, "g": ca.vertcat(*g) if g else ca.SX(0, 1), "p": ca.vertcat(ca.vec(P), PG)}


def window_solver(name: str, stages: ca.Function, n: int, d: int, n_parameters: int, n_global: int,
                  fatrop: dict) -> ca.Function:
    """
    Returns Fatrop's solver of the windows of n states.
    Args:
        - name: the solver's name
        - stages, n, d, n_parameters, n_global: as window_nlp
        - fatrop: Fatrop's own options (tol, max_iter, ...)
    Returns:
        - the nlpsol Function
    """
    fresh = not CLAIMED
    claim("fatrop")
    try:
        check_mapped("fatrop")
    except BaseException:
        if fresh:
            release("fatrop")
        raise
    options = {"structure_detection": "manual", "N": n - 1, "nx": [d] * n, "nu": [d] * (n - 1) + [0], "ng": [0] * n,
               "expand": True, "print_time": False, "fatrop": {"print_level": 0, **fatrop}}
    solver = ca.nlpsol(name, "fatrop", window_nlp(stages, n, d, n_parameters, n_global), options)
    check_mapped("fatrop")
    return solver


def run(solver: ca.Function, n: int, d: int, parameters: np.ndarray, p_global: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Solves one window from zero increments.
    Args:
        - solver: window_solver's
        - n, d: the window's states and each node's increment
        - parameters: the stages', shape (n, n_parameters)
        - p_global: the arrival's, shape (n_global,)
    Returns:
        - the scaled increments z, shape (n, d)
        - Fatrop's statistics (success, return_status, iter_count)
    """
    p = np.concatenate([np.asarray(parameters, dtype=float).ravel(), np.asarray(p_global, dtype=float).ravel()])
    out = solver(x0=np.zeros(n * d + (n - 1) * d), p=p, lbg=0.0, ubg=0.0)
    x = np.asarray(out["x"]).ravel()
    return np.array([x[2 * d * k : 2 * d * k + d] for k in range(n)]), solver.stats()
