r"""
The window machinery on a linear Gaussian chain, where a Kalman filter is the exact answer (docs/contact_aided_mhe.md,
Sliding the window; CAEKF tests/test_inmhe.py): a base (position, velocity) and a contact coordinate. In Hartley's form
the coordinate appears at a touchdown with only a relative measurement and leaves at a lift-off; in Bloesch's it is
always in the state, its process noise large in swing. Each window is solved exactly by one sweep, its oldest node
marginalized by eliminate_first, for N = 0, 1, 5, 10; each mistake the page lists must leave the filter.
"""

from __future__ import annotations

import numpy as np
import pytest

from legged_estimation.inference.diagnostics import stack
from legged_estimation.problems.elimination import chain_qr, eliminate_first
from legged_estimation.problems.protocol import FactorBlock
from legged_estimation.problems.whitening import whitener

MISTAKES = ["c0 dropped", "Lambda0 diagonalized", "Schur of the whole window", "smoothed marginal as prior",
            "prior on the new coordinate", "columns dropped after the QR"]
FIXED_MISTAKES = ["c0 dropped", "Lambda0 diagonalized", "Schur of the whole window", "smoothed marginal as prior"]


class LinearToy:
    """
    The chain's data and matrices.
    """

    dt, q, qf, r, q_swing = 0.1, 0.05, 0.01, 0.02, 25.0

    def __init__(self, steps: int, seed: int) -> None:
        g = np.random.default_rng(seed)
        self.foot = (np.arange(steps + 1) // 4) % 3 != 2  # touchdowns, lift-offs, swings
        self.z = g.normal(size=steps + 1) * 0.3
        self.zb = g.normal(size=steps + 1) * 0.3
        self.steps = steps

    def F(self) -> np.ndarray:
        return np.array([[1.0, self.dt], [0.0, 1.0]])

    def Qb(self) -> np.ndarray:
        dt, q = self.dt, self.q
        return q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])


def _kalman_changing(toy: LinearToy, P0: np.ndarray) -> list:
    """
    The filter that adds the coordinate at a touchdown and removes it at a lift-off.
    """
    x, P, has = np.zeros(2), P0.copy(), False
    out = []
    for k in range(toy.steps + 1):
        if k > 0:
            F = np.eye(len(x))
            F[:2, :2] = toy.F()
            Q = np.zeros((len(x), len(x)))
            Q[:2, :2] = toy.Qb()
            if has:
                Q[2, 2] = toy.qf
            x, P = F @ x, F @ P @ F.T + Q
            if has and not toy.foot[k]:
                x, P, has = x[:2], P[:2, :2], False
        Hb = np.zeros((1, len(x)))
        Hb[0, 1] = 1.0
        S = Hb @ P @ Hb.T + toy.r
        K = P @ Hb.T / S
        x, P = x + (K * (toy.zb[k] - Hb @ x)).ravel(), (np.eye(len(x)) - K @ Hb) @ P
        if has:
            Hf = np.zeros((1, 3))
            Hf[0, 0], Hf[0, 2] = -1.0, 1.0
            S = Hf @ P @ Hf.T + toy.r
            K = P @ Hf.T / S
            x, P = x + (K * (toy.z[k] - Hf @ x)).ravel(), (np.eye(3) - K @ Hf) @ P
        elif toy.foot[k]:
            Fa = np.vstack([np.eye(2), [1.0, 0.0]])
            x = np.concatenate([x, [x[0] + toy.z[k]]])
            P = Fa @ P @ Fa.T
            P[2, 2] += toy.r
            has = True
        out.append((x.copy(), 0.5 * (P + P.T)))
    return out


def _kalman_fixed(toy: LinearToy, P0: np.ndarray) -> list:
    """
    The filter with the coordinate always in the state: a large density when it is not in contact on both ends.
    """
    x, P = np.zeros(3), P0.copy()
    out = []
    for k in range(toy.steps + 1):
        if k > 0:
            F = np.eye(3)
            F[:2, :2] = toy.F()
            Q = np.zeros((3, 3))
            Q[:2, :2] = toy.Qb()
            Q[2, 2] = toy.qf if toy.foot[k - 1] and toy.foot[k] else toy.q_swing
            x, P = F @ x, F @ P @ F.T + Q
        H = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
        z = np.array([toy.zb[k], toy.z[k]])
        S = H @ P @ H.T + toy.r * np.eye(2)
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ (z - H @ x)
        I = np.eye(3) - K @ H
        P = I @ P @ I.T + toy.r * K @ K.T
        out.append((x.copy(), 0.5 * (P + P.T)))
    return out


class _Window:
    """
    The window on the toy: nodes are vectors, factors whitened linear residuals, the arrival W0 (x_s - anchor)[S0] + c0.
    """

    def __init__(self, toy: LinearToy, fixed: bool) -> None:
        self.toy, self.fixed = toy, fixed

    def measured(self, k: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        toy, w = self.toy, 1.0 / np.sqrt(self.toy.r)
        J = np.zeros((1, len(x)))
        J[0, 1] = w
        rows_J, rows_e = [J], [np.array([w * (x[1] - toy.zb[k])])]
        if len(x) == 3:
            J = np.zeros((1, 3))
            J[0, 0], J[0, 2] = -w, w
            rows_J.append(J)
            rows_e.append(np.array([w * (x[2] - x[0] - toy.z[k])]))
        return np.vstack(rows_J), np.concatenate(rows_e)

    def transition(self, k: int, x0: np.ndarray, x1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        toy = self.toy
        Wb = whitener(toy.Qb())
        both = len(x0) == 3 and len(x1) == 3
        J0, J1 = np.zeros((2 + both, len(x0))), np.zeros((2 + both, len(x1)))
        J0[:2, :2], J1[:2, :2] = -Wb @ toy.F(), Wb
        e = Wb @ (x1[:2] - toy.F() @ x0[:2])
        if both:
            q = toy.qf if not self.fixed or (toy.foot[k] and toy.foot[k + 1]) else toy.q_swing
            w = 1.0 / np.sqrt(q)
            J0[2, 2], J1[2, 2] = -w, w
            e = np.concatenate([e, [w * (x1[2] - x0[2])]])
        return e, J0, J1

    @staticmethod
    def arrival(x: np.ndarray, arrival) -> FactorBlock:
        anchor, W0, S0, c0 = arrival
        J = np.zeros((len(c0), len(x)))
        J[:, S0] = W0
        return FactorBlock("arrival", (0,), W0 @ (x - anchor)[S0] + c0, (J,))

    def blocks(self, nodes, stamps, arrival) -> list[FactorBlock]:
        out = [self.arrival(nodes[0], arrival)]
        for j in range(len(nodes) - 1):
            e, J0, J1 = self.transition(stamps[j], nodes[j], nodes[j + 1])
            out.append(FactorBlock("transition", (j, j + 1), e, (J0, J1)))
        for j, k in enumerate(stamps):
            Jm, em = self.measured(k, nodes[j])
            out.append(FactorBlock("kinematic", (j,), em, (Jm,)))
        return out


def toy_window(toy: LinearToy, P0: np.ndarray, N: int, fixed: bool = False, mistake: str | None = None) -> list:
    """
    Runs the window along the toy; a mistake the page lists is made in the marginalization.
    """
    w = _Window(toy, fixed)
    start = np.zeros(3 if fixed or toy.foot[0] else 2)
    if len(start) == 3:
        start[2] = toy.z[0]
    nodes, stamps = [start], [0]
    if fixed:
        arrival = (np.zeros(3), whitener(P0), np.arange(3), np.zeros(3))
    else:
        arrival = (start.copy(), whitener(P0), np.arange(2), np.zeros(2))
        if mistake == "prior on the new coordinate" and toy.foot[0]:
            arrival = (start.copy(), np.diag([*np.diag(whitener(P0)), 1.0]), np.arange(3), np.zeros(3))
    out = []
    for k in range(toy.steps + 1):
        if k > 0:
            x = nodes[-1]
            new = np.zeros(3 if fixed or toy.foot[k] else 2)
            new[:2] = toy.F() @ x[:2]
            if len(new) == 3:
                new[2] = x[2] if len(x) == 3 else new[0] + toy.z[k]
            nodes.append(new)
            stamps.append(k)
            while len(nodes) - 1 > N:
                e, J0, J1 = w.transition(stamps[0], nodes[0], nodes[1])
                Jm, em = w.measured(stamps[0], nodes[0])
                factors = [w.arrival(nodes[0], arrival), FactorBlock("kinematic", (0,), em, (Jm,)),
                           FactorBlock("transition", (0, 1), e, (J0, J1))]
                touched = J1.shape[0] == 3
                keep = [0, 1, 2] if touched else [0, 1]
                if mistake == "Schur of the whole window":  # the factors that stay on node 1 as well
                    factors = []
                    for b in w.blocks(nodes, stamps, arrival):
                        if 0 in b.nodes or 1 in b.nodes:
                            J = {n: j for n, j in zip(b.nodes, b.J, strict=True)}
                            factors.append(FactorBlock(b.kind, (0, 1), b.e,
                                                       (J.get(0, np.zeros((len(b.e), len(nodes[0])))),
                                                                             J.get(1,
                                                                                   np.zeros((len(b.e),
                                                                                             len(nodes[1])))))))
                if mistake == "columns dropped after the QR" and len(nodes[1]) == 3 and not touched:
                    W0, c0 = eliminate_first(factors, len(nodes[0]), [2, 0, 1])  # the untouched column first
                    W0, c0 = W0[1:, 1:], c0[1:]
                else:
                    W0, c0 = eliminate_first(factors, len(nodes[0]), keep)
                if mistake == "c0 dropped":
                    c0 = np.zeros_like(c0)
                if mistake == "Lambda0 diagonalized":
                    W0 = np.diag(np.sqrt(np.diag(W0.T @ W0)))
                if mistake == "prior on the new coordinate" and len(nodes[1]) == 3 and not touched:
                    W0 = np.block([[W0, np.zeros((len(W0), 1))], [np.zeros((1, len(keep))), np.ones((1, 1))]])
                    c0, keep = np.concatenate([c0, [0.0]]), [*keep, 2]
                arrival = (nodes[1].copy(), W0, np.array(keep), c0)
                nodes, stamps = nodes[1:], stamps[1:]
                if mistake == "smoothed marginal as prior":
                    A, _ = stack(w.blocks(nodes, stamps, arrival), [len(v) for v in nodes])
                    d0 = len(nodes[0])
                    arrival = (nodes[0].copy(), whitener(np.linalg.inv(A.T @ A)[:d0, :d0]), np.arange(d0), np.zeros(d0))
        dims = [len(v) for v in nodes]
        factors = chain_qr(w.blocks(nodes, stamps, arrival), dims)
        nodes = [v + d for v, d in zip(nodes, factors.step(), strict=True)]
        out.append((nodes[-1].copy(), chain_qr(w.blocks(nodes, stamps, arrival), dims).newest_covariance()))
    return out


@pytest.mark.parametrize("N", [0, 1, 5, 10])
def test_the_window_with_a_changing_contact_equals_the_kalman_filter(N):
    toy = LinearToy(40, seed=N)
    P0 = np.diag([0.5, 0.2])
    for (xk, Pk), (xw, Pw) in zip(_kalman_changing(toy, P0), toy_window(toy, P0, N), strict=True):
        assert len(xk) == len(xw)
        assert np.max(np.abs(xk - xw)) < 1e-11 and np.max(np.abs(Pk - Pw)) < 1e-11 * np.max(np.abs(Pk))


@pytest.mark.parametrize("N", [0, 1, 5, 10])
def test_the_window_with_every_contact_in_the_state_equals_the_kalman_filter(N):
    toy = LinearToy(40, seed=N)
    P0 = np.diag([0.5, 0.2, 1.0])
    for (xk, Pk), (xw, Pw) in zip(_kalman_fixed(toy, P0), toy_window(toy, P0, N, fixed=True), strict=True):
        assert np.max(np.abs(xk - xw)) < 1e-11 and np.max(np.abs(Pk - Pw)) < 1e-11 * np.max(np.abs(Pk))


@pytest.mark.parametrize("N", [1, 3, 5, 10])
@pytest.mark.parametrize("mistake", MISTAKES)
def test_the_toy_catches_the_listed_mistakes(mistake, N):
    toy = LinearToy(40, seed=3)
    P0 = np.diag([0.5, 0.2])
    filtered = _kalman_changing(toy, P0)
    window = toy_window(toy, P0, N, mistake=mistake)
    worst = np.max([np.max(np.abs(xk - xw)) if len(xk) == len(xw) else np.inf for (xk, _),
                    (xw, _) in zip(filtered, window)])
    assert worst > 1e-6, mistake


@pytest.mark.parametrize("N", [1, 5, 10])
@pytest.mark.parametrize("mistake", FIXED_MISTAKES)
def test_the_toy_with_every_contact_in_the_state_catches_the_mistakes_it_can_show(mistake, N):
    """
    A coordinate that is always in the state has no new prior and no dropped column.
    """
    toy = LinearToy(40, seed=3)
    P0 = np.diag([0.5, 0.2, 1.0])
    filtered = _kalman_fixed(toy, P0)
    window = toy_window(toy, P0, N, fixed=True, mistake=mistake)
    worst = np.max([np.max(np.abs(xk - xw)) for (xk, _), (xw, _) in zip(filtered, window, strict=True)])
    assert worst > 1e-6, mistake
