r"""
The state of Bloesch's model, its error coordinates and the directions the sensors cannot observe
(docs/contact_aided_ekf.md, Sections 4.1 and 7.1; docs/contact_aided_mhe.md, States and increments).

    x = (p, v, R_WB, p_{c_0}, ..., p_{c_{m-1}}, b_a, b_\omega)      p, v, p_{c_i} in W;  b_a, b_\omega in B
    x \boxplus \delta = (p + \delta p, v + \delta v, R_WB Exp(\delta\theta), p_{c_i} + \delta p_{c_i}, b_a + \delta b_a,
    b_\omega + \delta b_\omega)
    \delta = (\delta p, \delta v, \delta\theta, \delta p_{c_0}, ..., \delta p_{c_{m-1}}, \delta b_a, \delta b_\omega) in
    R^{15+3m}

The attitude error is on the right, in the body frame; the paper's left error on the JPL quaternion of R_BW is the same
vector. Every contact of the robot is in the state, in stance or not, in the robot's contact order; footholds are world
positions, so a stance foot stays put and the joint encoders measure it relative to the base.

    U(x) = [[I, \hat g \times p], [0, \hat g \times v], [0, R_WB^\top \hat g], [I, \hat g \times p_{c_i}], [0, 0]]
        \hat g = (0, 0, 1)

The four columns of U are the unobservable directions: a translation of the world and a rotation about gravity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space

from legged_estimation.lie import so3
from legged_estimation.models.sensors import GRAVITY_NORM, GRAVITY_W

P_ = slice(0, 3)
V_ = slice(3, 6)
TH_ = slice(6, 9)
BASE = 9
UP = -GRAVITY_W / GRAVITY_NORM  # \hat g of U and of the invariants: up
UP.setflags(write=False)


def dim(m: int) -> int:
    """
    Returns the size of the error of a state with m contacts, 15 + 3m.
    """
    return 15 + 3 * m


def foot(i: int) -> slice:
    """
    Returns the slice of contact i in the error.
    """
    return slice(BASE + 3 * i, BASE + 3 + 3 * i)


def feet(m: int) -> slice:
    """
    Returns the slice of all m contacts in the error.
    """
    return slice(BASE, BASE + 3 * m)


def ba(m: int) -> slice:
    """
    Returns the slice of the accelerometer bias in an error with m contacts.
    """
    return slice(BASE + 3 * m, BASE + 3 + 3 * m)


def bw(m: int) -> slice:
    """
    Returns the slice of the gyroscope bias in an error with m contacts.
    """
    return slice(BASE + 3 + 3 * m, BASE + 6 + 3 * m)


def base_and_biases(m: int) -> list[int]:
    """
    Returns the indices of (p, v, theta, b_a, b_w) in an error with m contacts.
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
    One estimate of Bloesch's model. Treated as immutable: every function returns a new State, and the MHE's arrival
    keeps an old one as its anchor.
    """

    p: np.ndarray  # base position, W, m, shape (3,)
    v: np.ndarray  # base velocity, W, m/s, shape (3,)
    R_WB: np.ndarray  # attitude, B to W, shape (3, 3)
    feet: np.ndarray  # contact points, W, m, shape (m, 3), robot contact order
    b_a: np.ndarray  # accelerometer bias, B, m/s^2, shape (3,)
    b_w: np.ndarray  # gyroscope bias, B, rad/s, shape (3,)

    @property
    def m(self) -> int:
        return len(self.feet)

    def pack(self) -> np.ndarray:
        """
        Flattens the state for CasADi parameters: p, v, R_WB row-major, feet, b_a, b_w.
        Returns:
            - shape (21 + 3m,)
        """
        return np.concatenate([self.p, self.v, self.R_WB.ravel(), self.feet.ravel(), self.b_a, self.b_w])

    @staticmethod
    def unpack(z: np.ndarray, m: int) -> State:
        """
        Inverts pack.
        Args:
            - z: shape (21 + 3m,)
            - m: number of contacts
        Returns:
            - the state
        """
        z = np.asarray(z, dtype=float).ravel()
        if z.shape != (packed(m),):
            raise ValueError(f"a packed state with {m} contacts has {packed(m)} entries, got {z.shape}")
        f = 15 + 3 * m
        return State(p=z[0:3].copy(), v=z[3:6].copy(), R_WB=z[6:15].reshape(3, 3).copy(),
                     feet=z[15:f].reshape(m, 3).copy(), b_a=z[f : f + 3].copy(), b_w=z[f + 3 : f + 6].copy())


def boxplus(x: State, d: np.ndarray) -> State:
    r"""
    Returns x \boxplus \delta: vector parts added, attitude right-multiplied by Exp(\delta\theta).
    Args:
        - x: a state with m contacts
        - d: an error, shape (15 + 3m,)
    Returns:
        - the new state
    """
    m = x.m
    return State(p=x.p + d[P_], v=x.v + d[V_], R_WB=x.R_WB @ so3.exp(d[TH_]),
                 feet=x.feet + d[feet(m)].reshape(m, 3), b_a=x.b_a + d[ba(m)], b_w=x.b_w + d[bw(m)])


def boxminus(x: State, y: State) -> np.ndarray:
    r"""
    Returns x \boxminus y, so that boxplus(y, boxminus(x, y)) == x; attitude part Log(R_WB(y)^\top R_WB(x)).
    Args:
        - x, y: states with the same contacts
    Returns:
        - the error, shape (15 + 3m,)
    """
    m = x.m
    if y.m != m:
        raise ValueError(f"states with {m} and {y.m} contacts")
    d = np.empty(dim(m))
    d[P_] = x.p - y.p
    d[V_] = x.v - y.v
    d[TH_] = so3.log(y.R_WB.T @ x.R_WB)
    d[feet(m)] = (x.feet - y.feet).ravel()
    d[ba(m)] = x.b_a - y.b_a
    d[bw(m)] = x.b_w - y.b_w
    return d


def in_frame(x: State, R_z: np.ndarray, t: np.ndarray) -> State:
    """
    Returns x seen from a frame turned about gravity by R_z and moved by t: positions, velocity, attitude and contacts.
    Args:
        - x: the state
        - R_z: the rotation about gravity, shape (3, 3)
        - t: the translation, m, shape (3,)
    Returns:
        - the state in the other frame
    """
    return State(p=R_z @ x.p + t, v=R_z @ x.v, R_WB=R_z @ x.R_WB, feet=x.feet @ R_z.T + t, b_a=x.b_a, b_w=x.b_w)


def frame_map(R_z: np.ndarray, m: int) -> np.ndarray:
    """
    Returns the map of the error under in_frame: R_z on the position, velocity and contact errors. The attitude error
    and the biases are in the body frame.
    Args:
        - R_z: the rotation about gravity, shape (3, 3)
        - m: number of contacts
    Returns:
        - shape (15 + 3m, 15 + 3m)
    """
    T = np.eye(dim(m))
    T[P_, P_], T[V_, V_] = R_z, R_z
    for i in range(m):
        T[foot(i), foot(i)] = R_z
    return T


def U_matrix(x: State) -> np.ndarray:
    r"""
    Returns the four unobservable directions at x: a world translation (3) and a rotation about gravity (1).
    Args:
        - x: a state with m contacts
    Returns:
        - U(x), shape (15 + 3m, 4)
    """
    U = np.zeros((dim(x.m), 4))
    U[P_, :3] = np.eye(3)
    U[P_, 3] = np.cross(UP, x.p)
    U[V_, 3] = np.cross(UP, x.v)
    U[TH_, 3] = x.R_WB.T @ UP
    for i in range(x.m):
        U[foot(i), :3] = np.eye(3)
        U[foot(i), 3] = np.cross(UP, x.feet[i])
    return U


def observable_basis(x: State) -> np.ndarray:
    """
    Returns an orthonormal basis of the 11 + 3m directions orthogonal to U(x).
    Args:
        - x: a state with m contacts
    Returns:
        - shape (15 + 3m, 11 + 3m)
    """
    return null_space(U_matrix(x).T)


def tilt_basis(z: np.ndarray) -> np.ndarray:
    """
    Returns an orthonormal basis of the plane orthogonal to the unit vector z.
    Args:
        - z: unit vector, shape (3,)
    Returns:
        - shape (3, 2)
    """
    a = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    b1 = np.cross(z, a)
    b1 /= np.linalg.norm(b1)
    return np.stack([b1, np.cross(z, b1)], axis=1)


def observable_error(x_true: State, x_est: State) -> np.ndarray:
    r"""
    Returns the error of the 11 + 3m observable quantities, each computed exactly rather than from the linearized error:

        e_tilt = B^\top (R^\top \hat g - \hat R^\top \hat g)
        e_v = R^\top v - \hat R^\top \hat v
        e_{c_i} = R^\top (p_{c_i} - p) - \hat R^\top (\hat p_{c_i} - \hat p)
        e_b = (b_a - \hat b_a, b_\omega - \hat b_\omega)

    with B an orthonormal basis orthogonal to \hat R^\top \hat g. The quantities do not change when the world is shifted
    or turned about gravity, so the error stays exact however far the unobservable position and yaw have drifted;
    projecting the linearized error on observable_basis would let a yaw error \psi leak in at order \psi^2 times the leg
    length.
    Args:
        - x_true: the truth
        - x_est: the estimate
    Returns:
        - the error: tilt (2), body velocity (3), body-frame contacts (3m), b_a (3), b_w (3); shape (11 + 3m,)
    """
    B = tilt_basis(x_est.R_WB.T @ UP)
    return np.concatenate([
        B.T @ ((x_true.R_WB - x_est.R_WB).T @ UP),
        x_true.R_WB.T @ x_true.v - x_est.R_WB.T @ x_est.v,
        ((x_true.feet - x_true.p) @ x_true.R_WB - (x_est.feet - x_est.p) @ x_est.R_WB).ravel(),
        x_true.b_a - x_est.b_a,
        x_true.b_w - x_est.b_w,
    ])


def observable_jacobian(x: State) -> np.ndarray:
    r"""
    Returns the Jacobian of the quantities of observable_error at x with respect to the error (x_true = x \boxplus
    \delta); its rows annihilate U(x), and J P J^\top is their covariance.
    Args:
        - x: the estimate, m contacts
    Returns:
        - shape (11 + 3m, 15 + 3m)
    """
    m = x.m
    R_BW = x.R_WB.T
    z = R_BW @ UP
    J = np.zeros((11 + 3 * m, dim(m)))
    J[0:2, TH_] = tilt_basis(z).T @ so3.skew(z)  # Exp(d theta)^T z = z + z x d theta
    J[2:5, V_] = R_BW
    J[2:5, TH_] = so3.skew(R_BW @ x.v)
    r = (x.feet - x.p) @ x.R_WB
    for i in range(m):
        rows = slice(5 + 3 * i, 8 + 3 * i)
        J[rows, P_] = -R_BW
        J[rows, TH_] = so3.skew(r[i])
        J[rows, foot(i)] = R_BW
    J[5 + 3 * m : 8 + 3 * m, ba(m)] = np.eye(3)
    J[8 + 3 * m : 11 + 3 * m, bw(m)] = np.eye(3)
    return J
