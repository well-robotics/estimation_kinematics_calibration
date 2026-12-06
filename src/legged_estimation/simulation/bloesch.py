r"""
Synthetic logs drawn from Bloesch's discrete model itself (CAEKF caekf/synthetic.py, draw for draw on the quadruped),
so that an estimator's covariances can be judged exactly:

    x_{k+1} = f(x_k) \boxplus T_k e_k
    e_k ~ N(0, Q_B(x_k))
        body-frame residual, the distribution the MHE's transition factor assumes
    y_{i,k} = h_i(x_k) + n_{y_i}                 per sample, body frame
    n_{y_i} ~ N(0, R_i)
    R_i = diag(\sigma_{kin}^2 (1 + 0.2 i))

Contacts in stance over an interval (the AND rule) slip with the stance density; the others really move (a swing),
which an estimator that treats them as stance cannot explain.

    make_synthetic: fixed sinusoidal IMU inputs, for a few hundred steps (nothing keeps the body over its contacts:
                    after a few seconds it sinks and the legs grow to metres, where the linearization breaks)
    make_walking: IMU inputs that are a feedback on the truth and keep the robot walking over its contacts, for long
                  runs

The trajectory's shape (the sinusoids, the controller gains, the swing) is CAEKF's and lives here; the noise values,
the prior and the contact layout are configs/simulation/synthetic.yaml's.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from legged_estimation.lie import so3
from legged_estimation.models.bloesch.measurement import h
from legged_estimation.models.bloesch.process import Q_body, T_matrix, foot_densities, propagate
from legged_estimation.models.bloesch.state import State, boxplus, dim, foot
from legged_estimation.models.sensors import (GRAVITY_W, ImuNoise, Inputs, KinematicNoise, SlipNoise,
                                              stance_on_intervals)
from legged_estimation.simulation.layout import (VIRTUAL_KINEMATICS, Layout, SyntheticConfig, load_synthetic,
                                                 virtual_jacobians)

B_A0 = np.array([0.05, -0.03, 0.08])  # the truth's biases at the start (CAEKF)
B_W0 = np.array([0.01, -0.005, 0.008])


@dataclass(frozen=True)
class SyntheticLog:
    """
    A synthetic log of Bloesch's model: the inputs, the truth, a prior drawn around it, and the noise it was drawn with.
    """

    inputs: Inputs
    truth: list[State]
    x0: State  # the initial estimate, drawn from N(truth[0], P0)
    P0: np.ndarray  # shape (15 + 3m, 15 + 3m)
    imu: ImuNoise
    slip: SlipNoise
    kinematics: KinematicNoise  # the virtual sensor's (layout.py)
    R_contacts: np.ndarray  # each contact's kinematic covariance, m^2, shape (m, 3, 3)


def trot(steps: int, phase: int, layout: Layout) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns the contact flags of a trot (the layout's two groups alternate every phase samples) and the stance flags of
    its intervals (the AND rule).
    Args:
        - steps: number of intervals
        - phase: samples per phase
        - layout: the contact layout
    Returns:
        - flags per sample, shape (steps + 1, m)
        - flags per interval, shape (steps, m)
    """
    k = np.arange(steps + 1)
    contact = np.zeros((steps + 1, layout.m), dtype=bool)
    first = (k // phase) % 2 == 0
    for i in layout.trot[0]:
        contact[first, i] = True
    for i in layout.trot[1]:
        contact[~first, i] = True
    return contact, stance_on_intervals(contact)


def _draw_step(x: State, a: np.ndarray, w: np.ndarray, dt: float, stance: np.ndarray, imu: ImuNoise, slip: SlipNoise,
               rng: np.random.Generator) -> tuple[State, list[int]]:
    r"""
    One step of the truth: the noiseless step plus a body-frame process noise drawn from Q_B over the contacts in
    stance (a swing contact gets none; the caller moves it).
    Returns:
        - the next state, the swing contacts where the noiseless step left them
        - the swing contacts
    """
    m = x.m
    swing = [i for i in range(m) if not stance[i]]
    keep = [r for r in range(dim(m)) if not any(foot(i).start <= r < foot(i).stop for i in swing)]
    QB = Q_body(x, w, dt, imu, foot_densities(stance, slip))
    e = np.zeros(dim(m))
    e[keep] = np.linalg.cholesky(QB[np.ix_(keep, keep)]) @ rng.normal(size=len(keep))
    return boxplus(propagate(x, a, w, dt), T_matrix(x.R_WB, m) @ e), swing


def _finish(truth: list[State], a: np.ndarray, w: np.ndarray, contact: np.ndarray, layout: Layout, dt: float,
            rng: np.random.Generator, cfg: SyntheticConfig) -> SyntheticLog:
    """
    Draws the kinematic measurements and an initial estimate from the prior, and assembles the log.
    """
    m = layout.m
    R_leg = np.array([np.diag(cfg.bloesch_kin * (1.0 + 0.2 * i)) for i in range(m)])
    y = np.stack([h(s) + np.stack([np.linalg.cholesky(R_leg[i]) @ rng.normal(size=3) for i in range(m)])
                  for s in truth])
    v = cfg.bloesch_prior_variance
    P0 = np.diag(np.concatenate([np.full(3, v["p"]), np.full(3, v["v"]), np.full(3, v["theta"]),
                                 np.full(3 * m, v["contact"]), np.full(3, v["b_a"]), np.full(3, v["b_w"])]))
    x0 = boxplus(truth[0], np.linalg.cholesky(P0) @ rng.normal(size=dim(m)))
    steps = len(a)
    J = np.repeat(virtual_jacobians(R_leg)[None], steps + 1, axis=0)
    stance = stance_on_intervals(contact)
    inputs = Inputs(dt=dt, a=a, w=w, y=y, J=J, contact=contact, stance=stance,
                    kin_use=np.ones((steps + 1, m), dtype=bool), imu_stale=np.zeros(steps + 1, dtype=bool),
                    joint_stale=np.zeros(steps + 1, dtype=bool), contacts=layout.contacts, kinds=("point",) * m)
    return SyntheticLog(inputs=inputs, truth=truth, x0=x0, P0=P0, imu=cfg.bloesch_imu, slip=cfg.bloesch_slip,
                        kinematics=VIRTUAL_KINEMATICS, R_contacts=R_leg)


def make_synthetic(steps: int = 400, seed: int = 0, layout: str = "quadruped", dt: float = 0.005,
                   phase: int = 10) -> SyntheticLog:
    """
    Draws one log with fixed sinusoidal IMU inputs, for a few hundred steps.
    Args:
        - steps: number of intervals K
        - seed: random seed
        - layout: a layout of configs/simulation/synthetic.yaml
        - dt: interval length, s
        - phase: samples per contact phase of the trot
    Returns:
        - the log
    """
    cfg = load_synthetic()
    lay = cfg.layouts[layout]
    rng = np.random.default_rng(seed)
    R0 = so3.exp(np.array([0.05, -0.04, rng.uniform(-np.pi, np.pi)]))
    p0 = np.array([0.0, 0.0, 0.5])
    x = State(p=p0, v=np.array([0.4, 0.1, 0.0]), R_WB=R0, feet=p0 + lay.hips @ R0.T, b_a=B_A0.copy(),
              b_w=B_W0.copy())
    contact, stance = trot(steps, phase, lay)
    j = np.arange(steps)
    a = np.stack([0.3 * np.sin(0.2 * j), 0.4 * np.cos(0.15 * j), 9.81 + 0.5 * np.sin(0.3 * j)], 1)
    w = np.stack([0.6 * np.sin(0.1 * j), -0.5 * np.cos(0.12 * j), np.full(steps, 0.9)], 1)
    truth = [x]
    for n in range(steps):
        nxt, swing = _draw_step(x, a[n], w[n], dt, stance[n], cfg.bloesch_imu, cfg.bloesch_slip, rng)
        feet = nxt.feet.copy()
        for i in swing:  # a real swing: forward, and up then down within the phase
            up = 1.0 if (n % phase) < phase // 2 else -1.0
            feet[i] += dt * np.array([0.6, 0.0, 0.4 * up])
        x = State(nxt.p, nxt.v, nxt.R_WB, feet, nxt.b_a, nxt.b_w)
        truth.append(x)
    return _finish(truth, a, w, contact, lay, dt, rng, cfg)


def make_walking(steps: int = 4000, seed: int = 0, layout: str = "quadruped", dt: float = 0.005,
                 phase: int = 20) -> SyntheticLog:
    r"""
    Draws a long log in which the robot keeps walking: the body near 0.45 m, forward at about 0.4 m/s while turning at
    0.3 rad/s, every swing contact landing under its hip. The IMU readings are a feedback on the truth at the start of
    each interval, chosen before that interval's noise is drawn, so the truth still moves exactly by the model:

        a_k = R_k^\top (a^W_k - g) + b_{a,k}                    a^W_k tracks a velocity and a height, plus excitation
        \omega_k = -2 (R_k^\top e_z) \times e_z + \omega^{exc}_k + b_{\omega,k}     levels the body and turns it

    Args:
        - steps: number of intervals K
        - seed: random seed
        - layout: a layout of configs/simulation/synthetic.yaml
        - dt: interval length, s
        - phase: samples per contact phase of the trot
    Returns:
        - the log
    """
    cfg = load_synthetic()
    lay = cfg.layouts[layout]
    rng = np.random.default_rng(seed)
    R0 = so3.exp(np.array([0.03, -0.02, rng.uniform(-np.pi, np.pi)]))
    p0 = np.array([0.0, 0.0, 0.45])
    feet = p0 + lay.hips @ R0.T
    feet[:, 2] = 0.0
    x = State(p=p0, v=R0 @ np.array([0.4, 0.0, 0.0]), R_WB=R0, feet=feet, b_a=B_A0.copy(), b_w=B_W0.copy())
    contact, stance = trot(steps, phase, lay)
    e_z = np.array([0.0, 0.0, 1.0])
    a, w, truth = np.zeros((steps, 3)), np.zeros((steps, 3)), [x]
    for n in range(steps):
        t = n * dt
        heading = np.array([x.R_WB[0, 0], x.R_WB[1, 0], 0.0])
        v_ref = 0.4 * heading / np.linalg.norm(heading) + np.array(
            [0.15 * np.sin(2.1 * t), 0.15 * np.cos(1.7 * t), 0.05 * np.sin(3.3 * t)])
        a_w = 2.0 * (v_ref - x.v) + 4.0 * (0.45 - x.p[2]) * e_z + np.array(
            [0.5 * np.sin(5.0 * t), 0.5 * np.cos(4.3 * t), 0.8 * np.sin(6.1 * t)])
        a[n] = x.R_WB.T @ (a_w - GRAVITY_W) + x.b_a
        omega = -2.0 * np.cross(x.R_WB.T @ e_z, e_z) + np.array([0.4 * np.sin(3.0 * t), 0.4 * np.cos(2.5 * t), 0.3])
        w[n] = omega + x.b_w
        nxt, swing = _draw_step(x, a[n], w[n], dt, stance[n], cfg.bloesch_imu, cfg.bloesch_slip, rng)
        feet = nxt.feet.copy()
        left = phase - (n + 1) % phase  # samples left in this phase
        for i in swing:  # towards the touchdown point under the hip (Raibert), with an 8 cm lift
            target = nxt.p + nxt.R_WB @ lay.hips[i] + nxt.v * phase * dt / 2
            feet[i, :2] += (target[:2] - feet[i, :2]) / left
            feet[i, 2] = 0.08 * np.sin(np.pi * ((n + 1) % phase) / phase)
        x = State(nxt.p, nxt.v, nxt.R_WB, feet, nxt.b_a, nxt.b_w)
        truth.append(x)
    return _finish(truth, a, w, contact, lay, dt, rng, cfg)
