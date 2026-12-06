r"""
What both models share: the inputs every estimator reads, the noise types, the covariance of the kinematic measurements
and the contact rules (docs/contact_aided_ekf.md).

Frames: W the world (z up), B the IMU frame. The interval [t_k, t_{k+1}) holds one IMU reading. The kinematic
measurement of contact i at sample k and its covariance, stacked over the contacts a step uses:

    y_i = R_WB^\top (p_{c_i} - p) + n_{y_i}                         contact point in B
    R_y = (\sigma_q^2 J) J^\top + blockdiag(\Sigma_{kin}, ..., \Sigma_{kin})   J = [J_i] stacked, (3k, n)

R_y is per sample, never multiplied by dt. Its off-diagonal blocks J_i \sigma_q^2 J_j^\top vanish when the contacts'
joint chains are disjoint (every leg of a quadruped with the IMU on the trunk); a joint shared by two chains (a
humanoid's waist under a torso IMU) correlates them, and every estimator whitens the stacked block jointly; per foot,
R_i, it is the same matrix when the chains are disjoint.

Contact rules on the detected contacts C_k:

    stance_k = C_k \wedge C_{k+1}                                    Bloesch: the AND rule over an interval
    use_k = \neg(stale_k \wedge C_k)                                   Bloesch: a repeated joint sample is not a new one
    C'_k = C_k \wedge (C'_{k-1} \vee fresh_k)
        Hartley: feet in the state after step k, C'_{k_0-1} empty
    correct_k = C'_{k-1} \wedge C_k \wedge fresh_k                     Hartley: corrected with y_k
    remove_k = C'_{k-1} \wedge \neg C_k                                Hartley: lifted off
    add_k = \neg C'_{k-1} \wedge C_k \wedge fresh_k                    Hartley: placed by y_k

A repeated joint sample would count one measurement twice, so Bloesch's update drops it for every leg in contact at it,
from C_k alone, as an online step must, and Hartley's estimators skip its correction and defer a touchdown to the next
fresh sample. A leg in swing keeps it: its foot is a state of its own, held by the swing density.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRAVITY_NORM = 9.81
GRAVITY_W = np.array([0.0, 0.0, -GRAVITY_NORM])
GRAVITY_W.setflags(write=False)


def _positive3(name: str, a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.shape != (3,):
        raise ValueError(f"{name} must have three entries (a body-frame diagonal), got shape {a.shape}")
    if not np.all((a > 0.0) & np.isfinite(a)):
        raise ValueError(f"{name} must be positive and finite: a zero variance is a hard constraint, an infinite one "
                         f"no information, got {a}")
    a = a.copy()
    a.setflags(write=False)
    return a


def _positive(name: str, v: float) -> float:
    if not (np.isscalar(v) and 0.0 < float(v) < np.inf):
        raise ValueError(f"{name} must be a positive, finite number, got {v!r}")
    return float(v)


@dataclass(frozen=True)
class ImuNoise:
    """
    The IMU's noise densities (continuous time).
    """

    sigma2_a: np.ndarray  # accelerometer density, body frame, diagonal, m^2/s^3, shape (3,)
    sigma2_w: float  # gyro density, isotropic, rad^2/s
    sigma2_ba: float  # accelerometer bias random walk, isotropic, m^2/s^5
    sigma2_bw: float  # gyro bias random walk, isotropic, rad^2/s^3

    def __post_init__(self) -> None:
        object.__setattr__(self, "sigma2_a", _positive3("sigma2_a", self.sigma2_a))
        for name in ("sigma2_w", "sigma2_ba", "sigma2_bw"):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))


@dataclass(frozen=True)
class SlipNoise:
    """
    The slip densities of a contact point (continuous time, body frame, diagonal).
    """

    stance: np.ndarray  # m^2/s, shape (3,)
    swing: np.ndarray  # m^2/s, shape (3,); Bloesch's model only (a swing foot is in its state)

    def __post_init__(self) -> None:
        object.__setattr__(self, "stance", _positive3("slip stance", self.stance))
        object.__setattr__(self, "swing", _positive3("slip swing", self.swing))

    def isotropic_stance(self) -> float:
        """
        Returns the stance density as one scalar, which Hartley's model needs (its foot noise is rotated by the
        attitude over the interval); raises if it is not isotropic.
        """
        if not np.all(self.stance == self.stance[0]):
            raise ValueError(f"Hartley's model needs an isotropic stance slip density, got {self.stance}")
        return float(self.stance[0])


@dataclass(frozen=True)
class KinematicNoise:
    """
    The noise of the kinematic measurement, per sample.
    """

    sigma2_q: float  # encoder noise per joint, rad^2
    sigma2_kin: np.ndarray  # kinematic-model noise, body frame, diagonal, m^2, shape (3,)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sigma2_q", _positive("sigma2_q", self.sigma2_q))
        object.__setattr__(self, "sigma2_kin", _positive3("sigma2_kin", self.sigma2_kin))


def kinematic_covariance(J: np.ndarray, noise: KinematicNoise) -> np.ndarray:
    r"""
    Returns the covariance of the stacked kinematic measurements of the contacts a step uses.
    Args:
        - J: their Jacobians dy_i/dq, in use order, m/rad, shape (k, 3, n)
        - noise: kinematic noise
    Returns:
        - R_y = (\sigma_q^2 J) J^\top + blockdiag(\Sigma_{kin}), m^2, shape (3k, 3k)
    """
    k = J.shape[0]
    stacked = J.reshape(3 * k, J.shape[2])
    return (noise.sigma2_q * stacked) @ stacked.T + np.kron(np.eye(k), np.diag(noise.sigma2_kin))


@dataclass(frozen=True)
class Interval:
    """
    One IMU interval [t_k, t_{k+1}).
    """

    a: np.ndarray  # specific force held over the interval, B, m/s^2, shape (3,)
    w: np.ndarray  # angular rate held over the interval, B, rad/s, shape (3,)
    dt: float  # interval length, s
    stance: np.ndarray  # stance flags of the interval (AND rule), shape (m,)
    # each contact's stance slip density over the interval in units of the dataset's, shape (m,), or None for the
    # dataset's own: the contact front end's (data/frontend.py)
    slip_scale: np.ndarray | None = None


@dataclass(frozen=True)
class Sample:
    """
    The measurements at the end of an interval (sample k).
    """

    y: np.ndarray  # contact points in B, m, shape (m, 3)
    J: np.ndarray  # their joint Jacobians, sensor order, m/rad, shape (m, 3, n)
    contact: np.ndarray  # detected contact flags C_k, shape (m,)
    fresh: bool  # the joint sample is not a repeat of the previous one
    kin_use: np.ndarray  # Bloesch: kinematic measurements to use (stale-sample rule), shape (m,)


@dataclass(frozen=True)
class StepInputs:
    """
    One estimator step: the interval that ends at sample k (None at the first step) and the measurements at k.
    """

    k: int
    interval: Interval | None
    sample: Sample


@dataclass(frozen=True)
class Inputs:
    """
    Everything an estimator reads, aligned at the sample index k = 0..T-1 (interval k is [t_k, t_{k+1})).
    """

    dt: float  # nominal interval, s
    a: np.ndarray  # specific force held over each interval, B, m/s^2, shape (T-1, 3)
    w: np.ndarray  # angular rate held over each interval, B, rad/s, shape (T-1, 3)
    y: np.ndarray  # contact points in B, m, shape (T, m, 3)
    J: np.ndarray  # their joint Jacobians, sensor order, m/rad, shape (T, m, 3, n)
    contact: np.ndarray  # detected contact flags C_k, shape (T, m)
    stance: np.ndarray  # stance per interval (AND rule), shape (T-1, m)
    kin_use: np.ndarray  # Bloesch: kinematic measurements to use, shape (T, m)
    imu_stale: np.ndarray  # repeated IMU samples (held, as read), shape (T,)
    joint_stale: np.ndarray  # repeated joint samples (flagged), shape (T,)
    contacts: tuple[str, ...]  # contact names in leg order, length m
    kinds: tuple[str, ...]  # contact kinds, length m: "point", the only kind the measurement models hold
    # each interval's stance slip density per contact in units of the dataset's, shape (T-1, m), or None (Interval)
    slip_scale: np.ndarray | None = None

    def __post_init__(self) -> None:
        if len(self.kinds) != len(self.contacts):
            raise ValueError(f"{len(self.kinds)} contact kinds for the {len(self.contacts)} contacts {self.contacts}")
        others = [(name, kind) for name, kind in zip(self.contacts, self.kinds, strict=True) if kind != "point"]
        if others:
            raise ValueError(f"contacts {others} are not points: the measurement models hold point contacts only "
                             "(a flat foot's 6-D model is not implemented)")
        if self.slip_scale is not None:
            if np.shape(self.slip_scale) != (len(self.y) - 1, len(self.contacts)):
                raise ValueError(f"slip_scale has shape {np.shape(self.slip_scale)}, the log {len(self.y) - 1} "
                                 f"intervals of {len(self.contacts)} contacts")
            if not np.all((np.asarray(self.slip_scale) > 0.0) & np.isfinite(self.slip_scale)):
                raise ValueError("slip_scale must be positive and finite: a density scaled to zero is a hard "
                                 "constraint, to infinity no information")

    @property
    def steps(self) -> int:
        """
        Number of samples T.
        """
        return len(self.y)

    def step(self, k: int, start: int) -> StepInputs:
        """
        Slices one estimator step.
        Args:
            - k: the sample index
            - start: the first step of the run (it has no interval)
        Returns:
            - interval k-1 (None if k == start) and the measurements at k
        """
        if not start <= k < self.steps:
            raise ValueError(f"step {k} is outside [{start}, {self.steps})")
        interval = None
        if k > start:
            scale = None if self.slip_scale is None else self.slip_scale[k - 1]
            interval = Interval(a=self.a[k - 1], w=self.w[k - 1], dt=self.dt, stance=self.stance[k - 1],
                                slip_scale=scale)
        sample = Sample(y=self.y[k], J=self.J[k], contact=self.contact[k], fresh=not bool(self.joint_stale[k]),
                        kin_use=self.kin_use[k])
        return StepInputs(k=k, interval=interval, sample=sample)


def stance_on_intervals(contact: np.ndarray) -> np.ndarray:
    """
    Applies the AND rule: contact i is in stance over [t_k, t_{k+1}] iff it is detected at both ends.
    Args:
        - contact: detected contact flags C_k, shape (T, m)
    Returns:
        - stance flags per interval, shape (T-1, m)
    """
    return contact[:-1] & contact[1:]


def kinematic_use(contact: np.ndarray, joint_stale: np.ndarray) -> np.ndarray:
    """
    Selects the kinematic measurements Bloesch's estimators use: a repeated joint sample is dropped for every leg in
    contact at it, causally; a leg in swing keeps it (its swing foot is a state of its own).
    Args:
        - contact: the contact flags C_k, shape (T, m)
        - joint_stale: repeated joint samples, shape (T,)
    Returns:
        - use flags per sample and contact, shape (T, m)
    """
    return ~(np.asarray(joint_stale, dtype=bool)[:, None] & np.asarray(contact, dtype=bool))


@dataclass(frozen=True)
class ContactStep:
    """
    What Hartley's estimators do with each contact at one step.
    """

    correct: np.ndarray  # in the state before and after, fresh sample: corrected with y_k, shape (m,)
    remove: np.ndarray  # in the state before, no contact at k: removed, shape (m,)
    add: np.ndarray  # not in the state before, contact and fresh sample: added at y_k, shape (m,)
    skipped: np.ndarray  # in the state before and after, repeated sample: kept, not corrected, shape (m,)
    deferred: np.ndarray  # not in the state before, contact but repeated sample: added at the next fresh one, (m,)
    in_state: np.ndarray  # C'_k: in the state after the step, shape (m,)


def contact_step(in_state: np.ndarray, contact: np.ndarray, fresh: bool) -> ContactStep:
    """
    Applies Hartley's contact rule at one step.
    Args:
        - in_state: C'_{k-1}, the contacts in the state before the step, shape (m,)
        - contact: C_k, shape (m,)
        - fresh: the joint sample at k is not a repeat
    Returns:
        - the step's events and C'_k
    """
    prev = np.asarray(in_state, dtype=bool)
    c = np.asarray(contact, dtype=bool)
    return ContactStep(
        correct=prev & c & fresh,
        remove=prev & ~c,
        add=~prev & c & fresh,
        skipped=prev & c & (not fresh),
        deferred=~prev & c & (not fresh),
        in_state=c & (prev | fresh),
    )


@dataclass(frozen=True)
class ContactEvents:
    """
    Hartley's contact events over a whole log; every array has shape (T, m), and steps before the start are False.
    """

    in_state: np.ndarray
    correct: np.ndarray
    remove: np.ndarray
    add: np.ndarray
    skipped: np.ndarray
    deferred: np.ndarray


def contact_events(contact: np.ndarray, joint_stale: np.ndarray, start: int) -> ContactEvents:
    """
    Applies contact_step from the start of a run, with no contact in the state before it.
    Args:
        - contact: C_k, shape (T, m)
        - joint_stale: repeated joint samples, shape (T,)
        - start: the first step
    Returns:
        - the events
    """
    contact = np.asarray(contact, dtype=bool)
    steps, m = contact.shape
    out = {f: np.zeros((steps, m), dtype=bool) for f in ContactEvents.__dataclass_fields__}
    prev = np.zeros(m, dtype=bool)
    for k in range(start, steps):
        s = contact_step(prev, contact[k], not bool(joint_stale[k]))
        for f in out:
            out[f][k] = getattr(s, f)
        prev = s.in_state
    return ContactEvents(**out)
