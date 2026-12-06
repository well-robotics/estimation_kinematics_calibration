r"""
Bloesch's window (docs/contact_aided_mhe.md) as its stages read it (problems/bloesch/symbolic.py stages), for Fatrop and
acados. A transition's whitener passes compactly. Q_B couples only (p, v, b_a) axis by axis, as \Sigma_a is diagonal and
\sigma_{b_a}^2 isotropic, and (\theta, b_\omega) through \Gamma_2 and \Gamma_3; the slip densities are diagonal. Its
Cholesky factor in the natural order has no fill, and neither has the inverse: 3 x 6 + 21 + 3m structural entries. A
kinematic whitener holds its lower triangle on all m contacts, zero for one not used, as a shared joint correlates
them.
"""

from __future__ import annotations

import numpy as np

from legged_estimation.models.bloesch import state as bs
from legged_estimation.problems.bloesch.window import BloeschWindow
from legged_estimation.problems.whitening import on_all_contacts


def transition_pattern(m: int) -> np.ndarray:
    """
    Returns the (row, column) of each structural entry of a transition's whitener: lower triangular within each group of
    coordinates that its noise couples, zero across groups.
    Args:
        - m: the number of contacts
    Returns:
        - shape (39 + 3m, 2)
    """
    feet = 9
    b_a, b_w = feet + 3 * m, feet + 3 * m + 3
    groups = [[i, 3 + i, b_a + i] for i in range(3)] + [[6, 7, 8, b_w, b_w + 1, b_w + 2]] + [[r] for r in range(feet,
                                                                                                                b_a)]
    return np.array([(r, c) for g in groups for a, r in enumerate(g) for c in g[: a + 1]])


def window_scale(window: BloeschWindow) -> np.ndarray:
    r"""
    Returns a window's increment scale at its current states, one vector for every node, as each stage reads it for both
    of its nodes: the median over the nodes of each coordinate's curvature, one where there is none.

        s_i = median_k(\Lambda^k_ii)^(-1/2)      \Lambda^k the Gauss-Newton diagonal of node k

    Args:
        - window: the window
    Returns:
        - shape (15 + 3m,)
    """
    d = bs.dim(window.nodes[0].m)
    curvature = np.zeros((len(window.nodes), d))
    for b in window.linearize():
        for node, J in zip(b.nodes, b.J, strict=True):
            curvature[node] += np.sum(J**2, axis=0)
    median = np.median(curvature, axis=0)
    out = np.ones(d)
    positive = median > 0.0
    out[positive] = 1.0 / np.sqrt(median[positive])
    return out


def compact_whitener(W: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    """
    Returns a whitener's structural entries, after checking that every other entry is exactly zero.
    Args:
        - W: the whitener, shape (k, k)
        - pattern: its (row, column) pairs, shape (q, 2)
    Returns:
        - shape (q,)
    Raises:
        - ValueError: an entry outside the pattern
    """
    outside = np.ones(W.shape, dtype=bool)
    outside[pattern[:, 0], pattern[:, 1]] = False
    if np.any(W[outside] != 0.0):
        raise ValueError("a transition's whitener has entries outside the structural pattern of Q_B")
    return W[pattern[:, 0], pattern[:, 1]]


def stage_layout(m: int) -> dict[str, slice]:
    """
    Returns where each field lies in a stage's parameters (problems/bloesch/symbolic.py stages).
    Args:
        - m: the number of contacts
    Returns:
        - x0 and x1, the node's state and the next one's, packed; imu; wf, a compact whitener; y; wy, the lower triangle
          of a kinematic whitener; s, the increments' scale
    """
    sizes = (("x0", bs.packed(m)), ("x1", bs.packed(m)), ("imu", 7), ("wf", len(transition_pattern(m))), ("y", 3 * m),
             ("wy", 3 * m * (3 * m + 1) // 2), ("s", bs.dim(m)))
    out, start = {}, 0
    for name, size in sizes:
        out[name] = slice(start, start + size)
        start += size
    return out


def stage_parameters(window: BloeschWindow, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Packs a window as stages: a stage's fields of the next node or the interval are left zero on the newest node, which
    has neither.
    Args:
        - window: the window
        - scale: the increments' scale, delta = s o z, shape (15 + 3m,)
    Returns:
        - the stages' parameters, shape (n, stage size)
        - p_global: the anchor, W_0 column-major, c_0
    Raises:
        - ValueError: a scale of the wrong shape, an arrival whose rows are not the tangent's, a whitener outside its
          pattern, data that is not finite
    """
    m, n = window.nodes[0].m, len(window.nodes)
    d = bs.dim(m)
    if np.shape(scale) != (d,) or not np.all(np.asarray(scale) > 0.0):
        raise ValueError(f"the scale needs {d} positive entries, got shape {np.shape(scale)}")
    a = window.arrival
    if a.W0.shape[0] != d:
        raise ValueError(f"an arrival of {a.W0.shape[0]} rows does not fit the stages' {d}")
    layout, pattern = stage_layout(m), transition_pattern(m)
    P = np.zeros((n, layout["s"].stop))
    P[:, layout["s"]] = scale
    for k, x in enumerate(window.nodes):
        P[k, layout["x0"]] = x.pack()
        f = window.kin[k]
        if f is not None:
            P[k, layout["y"]] = f.y.ravel()
            P[k, layout["wy"]] = on_all_contacts(f.W, f.legs, m)
    for k, t in enumerate(window.trans):
        P[k, layout["x1"]] = window.nodes[k + 1].pack()
        P[k, layout["imu"]] = np.concatenate([t.a, t.w, [t.dt]])
        P[k, layout["wf"]] = compact_whitener(np.array(t.W), pattern)
    p_global = np.concatenate([a.anchor.pack(), a.W0.ravel(order="F"), a.c0])
    if not np.all(np.isfinite(P)) or not np.all(np.isfinite(p_global)):
        raise ValueError("the packed window is not finite")
    return P, p_global

