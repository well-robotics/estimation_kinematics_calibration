r"""
A straight trot at constant velocity, drawn chunk by chunk for as long as asked (CAEKF prototypes/inmhe_fast/tools/
straight_walk.py): how far does an estimator get once its yaw uncertainty has turned into a position uncertainty? The
other logs never leave a few metres from their start. The body keeps its attitude, the feet in stance stay where they
landed.

    a = -g + n_a, w = n_w                          noise drawn per interval, density / dt
    y_i = R^T (c_i - p) + n_y                      c_i placed half a phase ahead of the hip at each touchdown
    correct = C_k and C_{k-1}, remove = C_{k-1} and not C_k, add = C_k and not C_{k-1}
        the contact rule of models/sensors.py on fresh samples

A chunk may stretch an interval (dropped samples) or jitter them; the time an interval spans is the one its readings
hold over.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from legged_estimation.models.sensors import GRAVITY_W, ImuNoise
from legged_estimation.simulation.layout import load_synthetic

READING_FLOOR = 1e-3  # of the nominal interval: below this an interval's reading is drawn as if it were this long


@dataclass(frozen=True)
class WalkChunk:
    """
    Some samples of a walk, one row per sample after the first of the walk.
    """

    a: np.ndarray  # shape (n, 3)
    w: np.ndarray  # shape (n, 3)
    dt: np.ndarray  # shape (n,)
    y: np.ndarray  # shape (n, 4, 3)
    contact: np.ndarray  # shape (n, 4)


class StraightWalk:
    """
    The walk's state: where it has got to, the feet in stance and the generator.
    """

    def __init__(self, hz: float, speed_mps: float, imu: ImuNoise, R_contact: np.ndarray, seed: int,
                 start: np.ndarray | None = None) -> None:
        """
        Args:
            - hz: the nominal rate, Hz
            - speed_mps: along x, m/s
            - imu: noise densities
            - R_contact: each contact's kinematic covariance, m^2, shape (4, 3, 3)
            - seed: the generator's seed
            - start: the base's first position, m, shape (3,); above the origin by default
        """
        layout = load_synthetic().straight_walk
        self.hips, self.height = layout.hips, layout.height
        self.pairs = tuple(np.isin(np.arange(len(layout.hips)), group) for group in layout.trot)
        self.dt, self.imu, self.rng = 1.0 / hz, imu, np.random.default_rng(seed)
        self.v = np.array([speed_mps, 0.0, 0.0])
        self.phase = int(round(layout.phase_s * hz))
        self.L = np.linalg.cholesky(R_contact)
        self.p = np.array([0.0, 0.0, self.height]) if start is None else np.asarray(start, dtype=float).copy()
        self.k = 0
        self.feet = np.zeros((4, 3))

    def _place(self, contact: np.ndarray) -> None:
        if self.k % self.phase == 0:
            for i in np.flatnonzero(contact):
                self.feet[i] = self.p + self.hips[i] + self.v * self.dt * self.phase / 2.0
                self.feet[i, 2] = self.p[2] - self.height

    def first(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns the first sample's contact points and flags.
        """
        contact = self.pairs[0]
        self._place(contact)
        return self._measure(contact), contact

    def _measure(self, contact: np.ndarray) -> np.ndarray:
        y = np.zeros((4, 3))
        for i in np.flatnonzero(contact):
            y[i] = self.feet[i] - self.p
        return y + np.einsum("ijk,ik->ij", self.L, self.rng.normal(size=(4, 3)))

    def chunk(self, n: int, dt: np.ndarray | None = None) -> WalkChunk:
        """
        Draws the next samples.
        Args:
            - n: how many
            - dt: each interval's length, s, shape (n,); the nominal one by default
        Returns:
            - the chunk
        """
        dt = np.full(n, self.dt) if dt is None else np.asarray(dt, dtype=float)
        sa, sw = np.sqrt(self.imu.sigma2_a), np.sqrt(self.imu.sigma2_w)
        safe = np.maximum(dt, READING_FLOOR * self.dt)[:, None]
        a = -GRAVITY_W + self.rng.normal(size=(n, 3)) * sa / np.sqrt(safe)
        w = self.rng.normal(size=(n, 3)) * sw / np.sqrt(safe)
        y, contact = np.zeros((n, 4, 3)), np.zeros((n, 4), dtype=bool)
        for j in range(n):
            self.k += 1
            self.p = self.p + self.v * dt[j]
            contact[j] = self.pairs[(self.k // self.phase) % 2]
            self._place(contact[j])
            y[j] = self._measure(contact[j])
        return WalkChunk(a, w, dt, y, contact)


def contact_events(previous: np.ndarray, chunk: WalkChunk) -> np.ndarray:
    """
    Returns the contact events of a chunk's samples, all fresh, by bit.
    Args:
        - previous: the flags before the chunk, shape (m,)
        - chunk: the samples
    Returns:
        - correct, remove, add per sample, as numbers the kernel's run reads, shape (n, 3)
    """
    bits = 1 << np.arange(chunk.contact.shape[1])
    out = np.zeros((len(chunk.dt), 3))
    before = previous
    for j, contact in enumerate(chunk.contact):
        out[j] = (contact & before) @ bits, (before & ~contact) @ bits, (contact & ~before) @ bits
        before = contact
    return out
