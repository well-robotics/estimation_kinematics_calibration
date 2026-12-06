r"""
The state of Hartley's model, its increment, the maps to Bloesch's error and the relative coordinates of the invariant
filter (docs/contact_aided_ekf.md; docs/contact_aided_mhe.md).

    X = (R_WB, v, p, p_{c_{i_1}}, ..., p_{c_{i_m}}) in SE_{2+m}(3)
        only the contacts in stance, in the order they were added
    \theta = (b_\omega, b_a)
    x \boxplus \delta = (Exp(\delta) X, \theta + \delta\theta)      left: world-frame increments
    \delta = (\delta_R, \delta_v, \delta_p, \delta_{c_i}, \delta b_\omega, \delta b_a)

The invariant EKF's error \xi = Log(\hat X X^{-1}), \zeta = \hat\theta - \theta is minus this increment and has the same
covariance. Every covariance is in the block order (R, v, p, c_{i_1}, ..., b_\omega, b_a), gyroscope bias first.

    U = [[\hat g, 0], [0, 0], [0, I], [0, I], ..., [0, 0]]
        constant: the yaw (\hat g down) and a translation of the base and every contact

Bloesch's error at x (state.py of models/bloesch, right attitude error, all M contacts of the robot) maps to the
increment to first order by M (docs/contact_aided_ekf.md, Section 5.2), and back by N = M^{-1}:

    \delta_R = R \delta\vartheta
    \delta_v = \delta v + [v]_\times R \delta\vartheta
    \delta_p = \delta p + [p]_\times R \delta\vartheta
    \delta_{c_i} = \delta p_{c_i} + [p_{c_i}]_\times R \delta\vartheta

Relative coordinates: the invariant EKF holds its covariance in \zeta_{c_i} = \xi_{c_i} - \xi_p, an exact linear change
of coordinates D, so that the variance of the base position, which grows without bound on a long walk, enters no other
block (the papers hold the covariance of \xi itself; docs/contact_aided_ekf.md, Section 5.7).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from legged_estimation.lie import sek3, so3
from legged_estimation.models.bloesch import state as bloesch
from legged_estimation.models.sensors import GRAVITY_NORM, GRAVITY_W

R_ = slice(0, 3)
V_ = slice(3, 6)
P_ = slice(6, 9)
BASE = 9
G_HAT = GRAVITY_W / GRAVITY_NORM  # the unit gravity direction of docs/contact_aided_ekf.md: down
G_HAT.setflags(write=False)


def dim(m: int) -> int:
    """
    Returns the size of the increment of a state with m contacts, 15 + 3m.
    """
    return 15 + 3 * m


def foot(j: int) -> slice:
    """
    Returns the slice of contact column j (addition order) in the increment.
    """
    return slice(BASE + 3 * j, BASE + 3 + 3 * j)


def bw(m: int) -> slice:
    """
    Returns the slice of the gyroscope bias in an increment with m contacts.
    """
    return slice(BASE + 3 * m, BASE + 3 + 3 * m)


def ba(m: int) -> slice:
    """
    Returns the slice of the accelerometer bias in an increment with m contacts.
    """
    return slice(BASE + 3 + 3 * m, BASE + 6 + 3 * m)


def base_index(m: int) -> list[int]:
    """
    Returns the indices of (R, v, p, b_w, b_a) in an increment with m contacts.
    """
    return [*range(BASE), *range(BASE + 3 * m, BASE + 6 + 3 * m)]


def packed(m: int) -> int:
    """
    Returns the length of a packed state with m contacts, 21 + 3m.
    """
    return 21 + 3 * m


@dataclass(frozen=True)
class State:
    """
    One state of Hartley's model. Treated as immutable; every function returns a new one.
    """

    R_WB: np.ndarray  # attitude, B to W, shape (3, 3)
    v: np.ndarray  # base velocity, W, m/s, shape (3,)
    p: np.ndarray  # base position, W, m, shape (3,)
    feet: np.ndarray  # contact points in stance, W, m, shape (m, 3), in the order they were added
    legs: tuple[int, ...]  # the robot contact (0..M-1) of each column
    b_w: np.ndarray  # gyroscope bias, B, rad/s, shape (3,)
    b_a: np.ndarray  # accelerometer bias, B, m/s^2, shape (3,)

    def __post_init__(self) -> None:
        if np.shape(self.feet) != (len(self.legs), 3) or len(set(self.legs)) != len(self.legs):
            raise ValueError(f"contact points of shape {np.shape(self.feet)} do not match the contacts {self.legs}")

    @property
    def m(self) -> int:
        """
        The number of contacts in the state.
        """
        return len(self.legs)

    @property
    def T(self) -> np.ndarray:
        """
        The columns of the group element as rows: v, p, then the contacts, shape (2 + m, 3).
        """
        T = np.empty((2 + self.m, 3))
        T[0], T[1], T[2:] = self.v, self.p, self.feet
        return T

    @property
    def theta(self) -> np.ndarray:
        """
        The biases (b_w, b_a), shape (6,).
        """
        return np.concatenate([self.b_w, self.b_a])

    def column(self, leg: int) -> int:
        """
        Returns the column of a robot contact in the state.
        """
        return self.legs.index(leg)

    def with_group(self, R_WB: np.ndarray, T: np.ndarray, theta: np.ndarray | None = None) -> State:
        """
        Returns the state with another group element and, if given, other biases.
        Args:
            - R_WB: the rotation, shape (3, 3)
            - T: the columns v, p and the contacts as rows, W, shape (2 + m, 3)
            - theta: (b_w, b_a), shape (6,), or None to keep this state's
        Returns:
            - the state
        """
        th = self.theta if theta is None else theta
        return State(R_WB=R_WB, v=T[0].copy(), p=T[1].copy(), feet=T[2:].copy(), legs=self.legs, b_w=th[:3].copy(),
                     b_a=th[3:].copy())

    def pack(self) -> np.ndarray:
        """
        Flattens as R_WB row-major, v, p, contacts, b_w, b_a (symbolic.unpack): shape (21 + 3m,).
        """
        return np.concatenate([self.R_WB.ravel(), self.v, self.p, np.ravel(self.feet), self.b_w, self.b_a])

    @staticmethod
    def unpack(z: np.ndarray, legs: Sequence[int]) -> State:
        """
        Inverts pack.
        Args:
            - z: shape (21 + 3m,)
            - legs: the robot contact of each column, m of them
        Returns:
            - the state
        """
        z = np.asarray(z, dtype=float).ravel()
        m = len(legs)
        if z.shape != (packed(m),):
            raise ValueError(f"a packed state with {m} contacts has {packed(m)} entries, got {z.shape}")
        f = 15 + 3 * m
        return State(R_WB=z[0:9].reshape(3, 3).copy(), v=z[9:12].copy(), p=z[12:15].copy(),
                     feet=z[15:f].reshape(m, 3).copy(), legs=tuple(legs), b_w=z[f : f + 3].copy(),
                     b_a=z[f + 3 : f + 6].copy())

    def to_bloesch(self, contacts: int) -> bloesch.State:
        """
        Returns the state in Bloesch's container, for evaluation: all the robot's contacts, NaN for those not in stance.
        Args:
            - contacts: the robot's number of contacts M
        """
        feet = np.full((contacts, 3), np.nan)
        for j, leg in enumerate(self.legs):
            feet[leg] = self.feet[j]
        return bloesch.State(p=self.p.copy(), v=self.v.copy(), R_WB=self.R_WB.copy(), feet=feet, b_a=self.b_a.copy(),
                             b_w=self.b_w.copy())

    @staticmethod
    def from_bloesch(x: bloesch.State, legs: tuple[int, ...]) -> State:
        """
        Returns the state of Hartley's model with the given robot contacts in stance, in that column order.
        """
        return State(R_WB=x.R_WB.copy(), v=x.v.copy(), p=x.p.copy(), feet=np.reshape(x.feet[list(legs)], (-1, 3)),
                     legs=tuple(legs), b_w=x.b_w.copy(), b_a=x.b_a.copy())


def boxplus(x: State, d: np.ndarray) -> State:
    r"""
    Returns x \boxplus \delta = (Exp(\delta) X, \theta + \delta\theta).
    Args:
        - x: a state with m contacts
        - d: increment, shape (15 + 3m,)
    Returns:
        - the new state
    """
    n = BASE + 3 * x.m
    R, T = sek3.compose(*sek3.exp(d[:n]), x.R_WB, x.T)
    return x.with_group(R, T, x.theta + d[n:])


def boxminus(x: State, y: State) -> np.ndarray:
    r"""
    Returns x \boxminus y = (Log(X Y^{-1}), \theta_x - \theta_y), so that boxplus(y, boxminus(x, y)) == x.
    Args:
        - x, y: states with the same contacts in the same columns
    Returns:
        - shape (15 + 3m,)
    """
    if x.legs != y.legs:
        raise ValueError(f"different contacts: {x.legs} and {y.legs}")
    R, T = sek3.compose(x.R_WB, x.T, *sek3.inverse(y.R_WB, y.T))
    return np.concatenate([sek3.log(R, T), x.theta - y.theta])


def translate(x: State, t: np.ndarray) -> State:
    r"""
    Returns G x for the translation G = (I, 0, t, t, ...): the base position and the contacts moved by t. The model's
    transition and kinematic residuals do not change under it (docs/contact_aided_ekf.md, Section 7.1).
    Args:
        - x: the state
        - t: the translation, m, shape (3,)
    Returns:
        - the moved state
    """
    return State(R_WB=x.R_WB, v=x.v, p=x.p + t, feet=np.reshape(x.feet, (-1, 3)) + t, legs=x.legs, b_w=x.b_w,
                 b_a=x.b_a)


def adjoint_translation(t: np.ndarray, m: int) -> np.ndarray:
    r"""
    Returns blockdiag(Ad_G, I_6) for the translation G by t: \xi'_p = \xi_p + [t]_\times \xi_R and likewise every
    contact. Its inverse is the same with -t.
    Returns:
        - shape (15 + 3m, 15 + 3m)
    """
    T = np.eye(dim(m))
    S = so3.skew(t)
    T[P_, R_] = S
    for j in range(m):
        T[foot(j), R_] = S
    return T


def in_frame(x: State, R_z: np.ndarray, t: np.ndarray) -> State:
    """
    Returns x seen from a frame turned about gravity by R_z and moved by t: the left action on the group part.
    Args:
        - x: the state
        - R_z: the rotation about gravity, shape (3, 3)
        - t: the translation, m, shape (3,)
    Returns:
        - the state in the other frame
    """
    return State(R_WB=R_z @ x.R_WB, v=R_z @ x.v, p=R_z @ x.p + t, feet=x.feet @ R_z.T + t, legs=x.legs, b_w=x.b_w,
                 b_a=x.b_a)


def frame_map(R_z: np.ndarray, t: np.ndarray, m: int) -> np.ndarray:
    r"""
    Returns the map of the invariant error under in_frame, blockdiag(Ad_G, I_6) for G = (R_z, 0, t, .., t): R_z on the
    attitude, velocity, position and contact blocks, and [t]_\times R_z from the attitude to the position and the
    contacts. The biases are in the body frame.
    Args:
        - R_z: the rotation about gravity, shape (3, 3)
        - t: the translation, m, shape (3,)
        - m: number of contacts
    Returns:
        - shape (15 + 3m, 15 + 3m)
    """
    T = np.eye(dim(m))
    T[R_, R_], T[V_, V_], T[P_, P_] = R_z, R_z, R_z
    S = so3.skew(t) @ R_z
    T[P_, R_] = S
    for j in range(m):
        T[foot(j), foot(j)] = R_z
        T[foot(j), R_] = S
    return T


def adjoint(x: State) -> np.ndarray:
    r"""
    Returns Ad_X of the group part, shape (9 + 3m, 9 + 3m).
    """
    return sek3.adjoint(x.R_WB, x.T)


def T_matrix(x: State) -> np.ndarray:
    r"""
    Returns T = blockdiag(Ad_X, I_6), which maps the body-frame (left-invariant) error to the world-frame one at x.
    """
    T = np.eye(dim(x.m))
    n = BASE + 3 * x.m
    T[:n, :n] = adjoint(x)
    return T


def U_matrix(m: int) -> np.ndarray:
    r"""
    Returns the four unobservable directions, constant in these coordinates (docs/contact_aided_ekf.md, Section 7.1):
    the yaw (\hat g, 0, ...) and a translation of the base and every contact.
    Returns:
        - shape (15 + 3m, 4)
    """
    U = np.zeros((dim(m), 4))
    U[R_, 0] = G_HAT
    U[P_, 1:] = np.eye(3)
    for j in range(m):
        U[foot(j), 1:] = np.eye(3)
    return U


def M_matrix(x: State, contacts: int) -> np.ndarray:
    r"""
    Returns M, the first-order map from Bloesch's error at x to the left increment (docs/contact_aided_ekf.md,
    Section 5.2). The invariant EKF's error is minus this; covariances map with M P M^\top either way.
    Args:
        - x: a state with m contacts
        - contacts: the robot's number of contacts M
    Returns:
        - shape (15 + 3m, 15 + 3M); the columns of the contacts not in stance are zero
    """
    m = x.m
    out = np.zeros((dim(m), bloesch.dim(contacts)))
    R = x.R_WB
    out[R_, bloesch.TH_] = R
    out[V_, bloesch.V_] = np.eye(3)
    out[V_, bloesch.TH_] = so3.skew(x.v) @ R
    out[P_, bloesch.P_] = np.eye(3)
    out[P_, bloesch.TH_] = so3.skew(x.p) @ R
    for j, leg in enumerate(x.legs):
        out[foot(j), bloesch.foot(leg)] = np.eye(3)
        out[foot(j), bloesch.TH_] = so3.skew(x.feet[j]) @ R
    out[bw(m), bloesch.bw(contacts)] = np.eye(3)
    out[ba(m), bloesch.ba(contacts)] = np.eye(3)
    return out


def N_matrix(x: State, contacts: int) -> np.ndarray:
    r"""
    Returns N = M^{-1} on the coordinates in the state, the map from the left increment to Bloesch's error:
    \delta\vartheta = R^\top \delta_R, \delta v = \delta_v - [v]_\times \delta_R, \delta p = \delta_p - [p]_\times
    \delta_R, \delta p_{c_i} = \delta_{c_i} - [p_{c_i}]_\times \delta_R. Used to export covariances in Bloesch's
    convention.
    Args:
        - x: a state with m contacts
        - contacts: the robot's number of contacts M
    Returns:
        - shape (15 + 3M, 15 + 3m); the rows of the contacts not in stance are zero
    """
    m = x.m
    out = np.zeros((bloesch.dim(contacts), dim(m)))
    out[bloesch.TH_, R_] = x.R_WB.T
    out[bloesch.V_, V_] = np.eye(3)
    out[bloesch.V_, R_] = -so3.skew(x.v)
    out[bloesch.P_, P_] = np.eye(3)
    out[bloesch.P_, R_] = -so3.skew(x.p)
    for j, leg in enumerate(x.legs):
        out[bloesch.foot(leg), foot(j)] = np.eye(3)
        out[bloesch.foot(leg), R_] = -so3.skew(x.feet[j])
    out[bloesch.bw(contacts), bw(m)] = np.eye(3)
    out[bloesch.ba(contacts), ba(m)] = np.eye(3)
    return out


def prior_covariance(x: State, P_base: np.ndarray) -> np.ndarray:
    r"""
    Maps a prior on the base and the biases from Bloesch's error, order (p, v, \theta, b_a, b_\omega), to the 15 base
    and bias coordinates of the increment, order (R, v, p, b_\omega, b_a): M_15 P M_15^\top at x, with the lever arm
    [p]_\times of the position (docs/contact_aided_ekf.md, Section 6.3: never copy the diagonal).
    Args:
        - x: the prior mean (its contacts are ignored)
        - P_base: shape (15, 15)
    Returns:
        - shape (15, 15)
    """
    base = State(R_WB=x.R_WB, v=x.v, p=x.p, feet=np.zeros((0, 3)), legs=(), b_w=x.b_w, b_a=x.b_a)
    M15 = M_matrix(base, 0)
    return M15 @ P_base @ M15.T


def observable_rows(x: State, contacts: int) -> list[int]:
    """
    Returns the rows of Bloesch's observable error that exist for x: tilt, body velocity, the body-frame contacts in
    stance (in robot order) and the biases.
    """
    return [*range(5), *[5 + 3 * leg + r for leg in sorted(x.legs) for r in range(3)],
            *range(5 + 3 * contacts, 11 + 3 * contacts)]


def observable_error(x_true: bloesch.State, x_est: State) -> np.ndarray:
    r"""
    Returns the exact error of the observable quantities of Bloesch's observable_error on the contacts in the state.
    Returns:
        - shape (11 + 3m,)
    """
    contacts = x_true.m
    return bloesch.observable_error(x_true, x_est.to_bloesch(contacts))[observable_rows(x_est, contacts)]


def observable_jacobian(x: State) -> np.ndarray:
    r"""
    Returns the Jacobian of the quantities of observable_error at x with respect to the increment
    (truth = x \boxplus \delta): tilt B^\top R^\top [\hat u]_\times \delta_R, body velocity R^\top \delta_v, contact
    R^\top (\delta_{c_i} - \delta_p), biases. It annihilates the constant U, and J P J^\top is the covariance of those
    quantities.
    Returns:
        - shape (11 + 3m, 15 + 3m)
    """
    m = x.m
    up = -G_HAT
    R_BW = x.R_WB.T
    J = np.zeros((11 + 3 * m, dim(m)))
    J[0:2, R_] = bloesch.tilt_basis(R_BW @ up).T @ R_BW @ so3.skew(up)
    J[2:5, V_] = R_BW
    for r, leg in enumerate(sorted(x.legs)):
        rows = slice(5 + 3 * r, 8 + 3 * r)
        J[rows, foot(x.column(leg))] = R_BW
        J[rows, P_] = -R_BW
    J[5 + 3 * m : 8 + 3 * m, ba(m)] = np.eye(3)
    J[8 + 3 * m : 11 + 3 * m, bw(m)] = np.eye(3)
    return J


def to_relative(P: np.ndarray, m: int) -> np.ndarray:
    r"""
    Returns D P D^\top for \zeta = D \xi: the position's rows and columns subtracted from every contact's.
    Args:
        - P: a covariance of the increment, shape (15 + 3m, 15 + 3m)
        - m: number of contacts
    Returns:
        - the covariance of \zeta, same shape
    """
    out = P.copy()
    for j in range(m):
        out[foot(j)] -= out[P_]
    for j in range(m):
        out[:, foot(j)] -= out[:, P_]
    return out


def from_relative(Pr: np.ndarray, m: int) -> np.ndarray:
    r"""
    Returns D^{-1} P_\zeta D^{-\top}, symmetrized: the position's rows and columns added to every contact's.
    Args:
        - Pr: a covariance of \zeta, shape (15 + 3m, 15 + 3m)
        - m: number of contacts
    Returns:
        - the covariance of the increment, same shape
    """
    out = Pr.copy()
    for j in range(m):
        out[foot(j)] += out[P_]
    for j in range(m):
        out[:, foot(j)] += out[:, P_]
    return 0.5 * (out + out.T)


def relative_transition(Phi: np.ndarray, m: int) -> np.ndarray:
    r"""
    Returns D \Phi D^{-1}: \zeta_{k+1} from \zeta_k. The base position's column is exactly the identity's, because \Phi
    keeps the translation in U; written so, the rounding of that sum cannot carry the position's growing variance into
    the other blocks.
    Args:
        - Phi: a transition of the increment, shape (15 + 3m, 15 + 3m)
        - m: number of contacts
    Returns:
        - the transition of \zeta, same shape
    """
    out = Phi.copy()
    for j in range(m):
        out[foot(j)] -= out[P_]
    out[:, P_] = 0.0
    out[P_, P_] = np.eye(3)
    return out
