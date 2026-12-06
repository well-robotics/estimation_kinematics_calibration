r"""
Synthetic logs drawn from Hartley's discrete model itself (CAEKF caekf/synthetic_hartley.py, draw for draw on the
quadruped), so that the invariant estimators' covariances can be judged exactly:

    X_{k+1} = f_k(X_k) Exp(r_k)
    \theta_{k+1} = \theta_k + \Delta\theta_k
    (r_k, \Delta\theta_k) ~ N(0, Q^L_k)                  over the contacts in stance
    y_{i,k} = R_k^\top (p_{c_i,k} - p_k) + n_{y_i}          every contact, every sample
    n_{y_i} ~ N(0, R_i)

Q^L_k is evaluated at the truth's bias. The IMU readings are a feedback on the truth chosen before each interval's noise
is drawn, so the truth moves exactly by the model over long runs. A contact not in stance on an interval gets no noise:
in a real swing it moves towards its next touchdown point; in a one-sample dropout of its flag, or a one-sample flag
during a swing, the flags are wrong and the contact does what the true schedule says.

The defaults exercise what the invariant model is sensitive to: a start 5 to 20 m from the world origin with a random
heading (the lever arms of the world-frame error), an anisotropic accelerometer density in B, an isotropic slip
density (the model needs it), non-diagonal kinematic covariances (R_i rotated per contact by Exp(axis_i)), and a robot
that keeps turning.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from legged_estimation.lie import sek3, so3
from legged_estimation.models.bloesch.state import State as Full
from legged_estimation.models.hartley.process import propagate, transition_matrices
from legged_estimation.models.hartley.state import BASE, State, boxplus, dim
from legged_estimation.models.sensors import (GRAVITY_W, ImuNoise, Inputs, KinematicNoise, SlipNoise, kinematic_use,
                                              stance_on_intervals)
from legged_estimation.simulation.bloesch import B_A0, B_W0
from legged_estimation.simulation.layout import VIRTUAL_KINEMATICS, Layout, load_synthetic, virtual_jacobians

PATTERNS = ("trot", "walk", "four", "static")


@dataclass(frozen=True)
class HartleyLog:
    """
    A synthetic log of Hartley's model (k0 = 0): the inputs, the truth (every contact, in Bloesch's container), a prior
    on the base and the biases drawn around it, and the noise it was drawn with.
    """

    inputs: Inputs
    truth: list[Full]
    x0: State  # initial estimate of the base and biases: truth[0] = Exp(delta) x0, delta ~ N(0, P0)
    P0: np.ndarray  # shape (15, 15), order (R, v, p, b_w, b_a)
    imu: ImuNoise
    slip: SlipNoise
    kinematics: KinematicNoise  # the virtual sensor's (layout.py)
    R_contacts: np.ndarray  # each contact's kinematic covariance, m^2, shape (m, 3, 3)
    draws: list[np.ndarray] = field(default_factory=list)  # (r_k, dtheta_k) of every interval
    true_contact: np.ndarray | None = None  # the schedule the truth followed, shape (K + 1, m)


def schedule(pattern: str, steps: int, phase: int, layout: Layout) -> np.ndarray:
    """
    Returns the true contact schedule, shape (steps + 1, m).
    Args:
        - pattern: trot (the layout's two groups alternate every phase samples), walk (each contact swings for phase
          samples in the order of the two groups, the others down), four (every contact down) or static (every
          contact down, the body held still)
        - steps: number of intervals
        - phase: samples per phase
        - layout: the contact layout
    """
    if pattern not in PATTERNS:
        raise ValueError(f"unknown pattern {pattern!r}, one of {PATTERNS}")
    k = np.arange(steps + 1)
    C = np.ones((steps + 1, layout.m), dtype=bool)
    if pattern == "trot":
        first = (k // phase) % 2 == 0
        C[:] = False
        for i in layout.trot[0]:
            C[first, i] = True
        for i in layout.trot[1]:
            C[~first, i] = True
    elif pattern == "walk":
        order = (*layout.trot[0], *layout.trot[1])
        quarter = (k // phase) % len(order)
        for slot, leg in enumerate(order):
            C[quarter == slot, leg] = False
    return C


def make_hartley(steps: int = 400, seed: int = 0, layout: str = "quadruped", dt: float = 0.005,
                 pattern: str = "trot", phase: int = 20, dropouts: int = 0, flags: int = 0, stale_rate: float = 0.0,
                 offset: bool = True, imu: ImuNoise | None = None, slip: SlipNoise | None = None,
                 sigma2_kin: np.ndarray | None = None) -> HartleyLog:
    """
    Draws one log of Hartley's model.
    Args:
        - steps: number of intervals K
        - seed: random seed
        - layout: a layout of configs/simulation/synthetic.yaml
        - dt: interval length, s
        - pattern: trot, walk, four or static (schedule)
        - phase: samples per contact phase
        - dropouts: one-sample dropouts of a contact's flag inside a stance (it is removed and added again, after the
          other contacts: the state's columns reorder)
        - flags: one-sample contact flags inside a swing
        - stale_rate: probability that a joint sample repeats the previous one (y and J copied)
        - offset: start 5-20 m from the world origin with a random heading; else at the origin
        - imu, slip, sigma2_kin: noise values in place of the configuration's hartley block (the slip's stance density
          is used, isotropic; sigma2_kin is contact 0's before its rotation)
    Returns:
        - the log
    """
    cfg = load_synthetic()
    if layout not in cfg.layouts:
        raise ValueError(f"no layout {layout!r} in configs/simulation/synthetic.yaml, only {tuple(cfg.layouts)}")
    lay = cfg.layouts[layout]
    m = lay.m
    imu = cfg.hartley_imu if imu is None else imu
    slip = cfg.hartley_slip if slip is None else slip
    sigma2_kin = cfg.hartley_kin if sigma2_kin is None else sigma2_kin
    rng = np.random.default_rng(seed)
    true_C = schedule(pattern, steps, phase, lay)
    contact = _with_artifacts(true_C, dropouts, flags, rng)
    still = pattern == "static"
    yaw = rng.uniform(-np.pi, np.pi)
    R0 = so3.exp(np.array([0.03, -0.02, 0.0])) @ so3.exp(np.array([0.0, 0.0, yaw]))
    p0 = np.array([0.0, 0.0, 0.45])
    if offset:
        ang = rng.uniform(-np.pi, np.pi)
        p0[:2] = rng.uniform(5.0, 20.0) * np.array([np.cos(ang), np.sin(ang)])
    feet = p0 + lay.hips @ R0.T
    feet[:, 2] = 0.0
    v0 = np.zeros(3) if still else R0 @ np.array([0.4, 0.0, 0.0])
    x = Full(p=p0, v=v0, R_WB=R0, feet=feet, b_a=B_A0.copy(), b_w=B_W0.copy())
    e_z = np.array([0.0, 0.0, 1.0])
    a, w, truth, draws = np.zeros((steps, 3)), np.zeros((steps, 3)), [x], []
    for n in range(steps):
        t = n * dt
        if still:
            a_w = -2.0 * x.v + 4.0 * (p0 - x.p)
            omega = -2.0 * np.cross(x.R_WB.T @ e_z, e_z)
        else:
            heading = np.array([x.R_WB[0, 0], x.R_WB[1, 0], 0.0])
            v_ref = 0.4 * heading / np.linalg.norm(heading) + np.array(
                [0.15 * np.sin(2.1 * t), 0.15 * np.cos(1.7 * t), 0.05 * np.sin(3.3 * t)])
            a_w = 2.0 * (v_ref - x.v) + 4.0 * (0.45 - x.p[2]) * e_z + np.array(
                [0.5 * np.sin(5.0 * t), 0.5 * np.cos(4.3 * t), 0.8 * np.sin(6.1 * t)])
            omega = -2.0 * np.cross(x.R_WB.T @ e_z, e_z) + np.array([0.4 * np.sin(3.0 * t), 0.4 * np.cos(2.5 * t), 0.3])
        a[n] = x.R_WB.T @ (a_w - GRAVITY_W) + x.b_a
        w[n] = omega + x.b_w
        stance = contact[n] & contact[n + 1]
        x, draw = _draw_step(x, a[n], w[n], dt, stance, imu, slip, rng)
        draws.append(draw)
        feet = x.feet.copy()
        for i in range(m):
            if not stance[i] and not (true_C[n, i] and true_C[n + 1, i]):
                feet[i] = _swing(feet[i], x, i, n, true_C, dt, phase, lay)
        x = Full(x.p, x.v, x.R_WB, feet, x.b_a, x.b_w)
        truth.append(x)
    y, R_leg, joint_stale = _measure(truth, lay, sigma2_kin, stale_rate, rng)
    x0, P0 = _prior(truth[0], cfg.hartley_prior_std, rng)
    J = np.repeat(virtual_jacobians(R_leg)[None], steps + 1, axis=0)
    stance_k = stance_on_intervals(contact)
    inputs = Inputs(dt=dt, a=a, w=w, y=y, J=J, contact=contact, stance=stance_k,
                    kin_use=kinematic_use(contact, joint_stale), imu_stale=np.zeros(steps + 1, dtype=bool),
                    joint_stale=joint_stale, contacts=lay.contacts, kinds=("point",) * m)
    return HartleyLog(inputs=inputs, truth=truth, x0=x0, P0=P0, imu=imu, slip=slip,
                      kinematics=VIRTUAL_KINEMATICS, R_contacts=R_leg, draws=draws, true_contact=true_C)


def stale_at_touchdowns(log: HartleyLog, n: int) -> HartleyLog:
    """
    Returns the log with n touchdown samples made stale (y and J repeat the previous sample, every other touchdown from
    the second), so that the contact rule defers those additions; random stale samples rarely fall there.
    """
    inp = log.inputs
    C = inp.contact
    td = [k for k in range(2, len(C) - 2) if (C[k] & ~C[k - 1] & C[k + 1]).any() and not inp.joint_stale[k - 1]]
    y, J, stale = inp.y.copy(), inp.J.copy(), inp.joint_stale.copy()
    for k in td[1 : 1 + 2 * n : 2]:
        y[k], J[k], stale[k] = y[k - 1], J[k - 1], True
    inputs = replace(inp, y=y, J=J, joint_stale=stale, kin_use=kinematic_use(inp.contact, stale))
    return replace(log, inputs=inputs)


def _with_artifacts(true_C: np.ndarray, dropouts: int, flags: int, rng: np.random.Generator) -> np.ndarray:
    """
    Returns the reported flags: the schedule with one-sample dropouts inside stances and one-sample flags in swings.
    """
    C = true_C.copy()
    steps, m = len(C) - 1, C.shape[1]
    inner = [(k, i) for k in range(2, steps - 1) for i in range(m)]
    stance_inner = [(k, i) for k, i in inner if true_C[k - 2 : k + 3, i].all()]
    swing_inner = [(k, i) for k, i in inner if not true_C[k - 2 : k + 3, i].any()]
    for pool, n, value in ((stance_inner, dropouts, False), (swing_inner, flags, True)):
        if n > len(pool):
            raise ValueError(f"asked for {n} artifacts, only {len(pool)} places")
        for j in rng.choice(len(pool), size=n, replace=False):
            k, i = pool[j]
            C[k, i] = value
    return C


def _draw_step(x: Full, a: np.ndarray, w: np.ndarray, dt: float, stance: np.ndarray, imu: ImuNoise, slip: SlipNoise,
               rng: np.random.Generator) -> tuple[Full, np.ndarray]:
    r"""
    One step of the truth: X_{k+1} = f_k(X_k) Exp(r) over the contacts in stance, the biases plus \Delta\theta; the
    other contacts are left where they are.
    Returns:
        - the next state
        - the draw (r, \Delta\theta)
    """
    legs = tuple(i for i in range(x.m) if stance[i])
    xs = State.from_bloesch(x, legs)
    m = len(legs)
    _, QL = transition_matrices(w - x.b_w, a - x.b_a, dt, imu, slip, m)
    draw = np.linalg.cholesky(QL) @ rng.normal(size=dim(m))
    pred = propagate(xs, a, w, dt)
    n = BASE + 3 * m
    R, T = sek3.compose(pred.R_WB, pred.T, *sek3.exp(draw[:n]))
    nxt = pred.with_group(R, T, pred.theta + draw[n:])
    feet = x.feet.copy()
    for j, leg in enumerate(legs):
        feet[leg] = nxt.feet[j]
    return Full(p=nxt.p, v=nxt.v, R_WB=nxt.R_WB, feet=feet, b_a=nxt.b_a, b_w=nxt.b_w), draw


def _swing(foot: np.ndarray, x: Full, i: int, n: int, true_C: np.ndarray, dt: float, phase: int,
           layout: Layout) -> np.ndarray:
    """
    Moves a contact not in stance on [t_n, t_{n+1}]: in a real swing towards its touchdown point under the hip
    (Raibert) with an 8 cm lift, landing at the next contact sample of the schedule; in a true stance it stays put.
    """
    if true_C[n, i] and true_C[n + 1, i]:
        return foot
    after = np.flatnonzero(true_C[n + 1 :, i])
    before = np.flatnonzero(true_C[: n + 1, i])
    td = n + 1 + (after[0] if len(after) else len(true_C) - n - 1 + phase)
    lo = before[-1] if len(before) else n - phase
    target = x.p + x.R_WB @ layout.hips[i] + x.v * phase * dt / 2
    out = foot.copy()
    out[:2] += (target[:2] - foot[:2]) / max(td - n, 1)
    out[2] = 0.08 * np.sin(np.pi * min((n + 1 - lo) / max(td - lo, 1), 1.0))
    return out


def _measure(truth: list[Full], layout: Layout, sigma2_kin: np.ndarray, stale_rate: float,
             rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Draws the kinematic measurements of every contact with per-contact anisotropic, non-diagonal covariances; a stale
    sample repeats the previous one.
    Returns:
        - y, shape (K + 1, m, 3)
        - each contact's covariance, shape (m, 3, 3)
        - the stale flags, shape (K + 1,)
    """
    m = layout.m
    rot = [so3.exp(layout.axes[i]) for i in range(m)]
    R_leg = np.array([rot[i] @ np.diag(sigma2_kin * (1.0 + 0.2 * i)) @ rot[i].T for i in range(m)])
    L = np.linalg.cholesky(R_leg)
    y = np.stack([(s.feet - s.p) @ s.R_WB + np.einsum("ijk,ik->ij", L, rng.normal(size=(m, 3))) for s in truth])
    stale = np.zeros(len(truth), dtype=bool)
    if stale_rate > 0:
        stale[1:] = rng.uniform(size=len(truth) - 1) < stale_rate
        for k in np.flatnonzero(stale):
            y[k] = y[k - 1]
    return y, R_leg, stale


def _prior(x_true: Full, std: dict[str, float], rng: np.random.Generator) -> tuple[State, np.ndarray]:
    r"""
    Draws the initial estimate of the base and biases so that the truth is \hat x_0 \boxplus \delta exactly,
    \delta ~ N(0, P0): \hat x_0 = (Exp(-\delta) X, \theta - \delta\theta).
    """
    s = np.concatenate([np.full(3, std[k]) for k in ("R", "v", "p", "b_w", "b_a")])
    d = s * rng.normal(size=15)
    return boxplus(State.from_bloesch(x_true, ()), -d), np.diag(s**2)
