r"""
The process model of Bloesch et al. (RSS 2012), shared by the EKF and the MHE: one-step propagation, its error
Jacobian and the process covariance, in closed form (docs/contact_aided_ekf.md, Sections 4.4 and 4.5;
docs/contact_aided_mhe.md, Bloesch's transition).

Continuous model, each noise in the frame where it arises:

    \dot v = R_WB (\tilde a - b_a - n_a) + g             n_a accelerometer noise, B, density \Sigma_a = diag(\sigma_a^2)
    \dot R_WB = R_WB [\tilde\omega - b_\omega - n_\omega]_\times
        n_\omega gyro noise, B, isotropic density \sigma_\omega^2
    \dot p_{c_i} = R_WB n_{c_i}                          slip, B, diagonal density \Sigma_{c_i} (stance or swing)
    \dot b_a = n_{b_a}                    random walks, isotropic densities \sigma_{b_a}^2, \sigma_{b_\omega}^2
    \dot b_\omega = n_{b_\omega}

Discrete model: one IMU interval with the reading held, position and velocity with the attitude at the start of the
step, as in the paper. F and Q below are exact for this propagation (the attitude rows of Q to first order in the
noise); a better integrator would be a different model.

Q is built once, in the body frame of the state at the start of the step, where it does not depend on the attitude
(the table of docs/contact_aided_ekf.md, Section 4.5). The MHE uses it as is; the EKF uses T Q_B T^\top, T rotating
the position, velocity and contact rows into W, the matrix printed under the paper's Eq. (44). A diagonal body-frame
\Sigma_a generalizes the paper's isotropic Q_f and stays exact, because the noise enters through the start-of-step
attitude. The gyro and gyro-bias densities must be isotropic, since \Gamma_n rotates them in the attitude rows; the
accelerometer-bias density reaches only the (p, v, b_a) blocks, through identities in B, and is isotropic, though a
diagonal one would keep these closed forms exact too.

Contact enters through the slip density only, over a whole interval: stance iff the contact is detected at both ends
(the AND rule, models/sensors.py).
"""

from __future__ import annotations

import numpy as np

from legged_estimation.lie import so3
from legged_estimation.models.bloesch.state import P_, TH_, V_, State, ba, bw, dim, foot
from legged_estimation.models.sensors import GRAVITY_W, ImuNoise, SlipNoise


def foot_densities(stance: np.ndarray, slip: SlipNoise, scale: np.ndarray | None = None) -> list[np.ndarray]:
    r"""
    Returns the slip density \Sigma_{c_i} of each contact over one interval: the stance density times the front end's
    scale s_i on a stance interval (the AND rule), the swing density on a swing one, whatever s_i says there. The swing
    density keeps a foot that left the ground from dragging the base, which the scaled stance density, at most
    1 / epsilon times the stance's, would not (docs/contact.md).
    Args:
        - stance: stance flags of the interval (AND rule), shape (m,)
        - slip: the slip densities
        - scale: each contact's scale of the stance density over the interval, shape (m,), or None for 1
    Returns:
        - m body-frame densities, m^2/s, shape (3, 3) each
    """
    stance_d, swing_d = np.diag(slip.stance), np.diag(slip.swing)
    s = np.ones(len(stance)) if scale is None else np.asarray(scale, dtype=float)
    return [s[i] * stance_d if on else swing_d for i, on in enumerate(np.asarray(stance, dtype=bool))]


def propagate(x: State, a: np.ndarray, w: np.ndarray, dt: float) -> State:
    r"""
    Moves the state over one interval with the IMU reading held:

        p' = p + dt v + 1/2 dt^2 (R \hat a + g)      \hat a = \tilde a - b_a
        v' = v + dt (R \hat a + g)
        R' = R Exp(\hat\omega dt)                    \hat\omega = \tilde\omega - b_\omega

    Args:
        - x: state at the start of the interval
        - a: specific force reading, B, m/s^2, shape (3,)
        - w: angular rate reading, B, rad/s, shape (3,)
        - dt: interval length, s
    Returns:
        - the noiseless prediction at the end of the interval
    """
    acc_w = x.R_WB @ (a - x.b_a) + GRAVITY_W
    return State(p=x.p + dt * x.v + 0.5 * dt * dt * acc_w, v=x.v + dt * acc_w,
                 R_WB=x.R_WB @ so3.exp((w - x.b_w) * dt),  # right multiplication: the gyro measures in B
                 feet=x.feet.copy(), b_a=x.b_a.copy(), b_w=x.b_w.copy())


def F_from_inputs(R_WB: np.ndarray, a_pos: np.ndarray, a_vel: np.ndarray, w: np.ndarray, dt: float,
                  m: int) -> np.ndarray:
    r"""
    Returns the error transition of propagate (the paper's Eq. 44), not e^{A dt}:

        F = [[I, dt I, -1/2 dt^2 R [a_pos]_\times, 0, -1/2 dt^2 R, 0],
             [0, I, -dt R [a_vel]_\times, 0, -dt R, 0],
             [0, 0, \Gamma_0^\top, 0, 0, -\Gamma_1^\top],
             [0, 0, 0, I_{3m}, 0, 0], [0, 0, 0, 0, I, 0], [0, 0, 0, 0, 0, I]]      \Gamma_n = \Gamma_n(w, dt)

    Note: the inputs are explicit so that the constrained filter can pass different accelerations to the position and
    velocity rows (virtual inputs); the standard EKF passes the same bias-corrected reading twice.
    Args:
        - R_WB: attitude at the start of the step, shape (3, 3)
        - a_pos: bias-corrected specific force of the position rows, B, m/s^2, shape (3,)
        - a_vel: bias-corrected specific force of the velocity rows, B, m/s^2, shape (3,)
        - w: bias-corrected angular rate, B, rad/s, shape (3,)
        - dt: interval length, s
        - m: number of contacts
    Returns:
        - F, shape (15 + 3m, 15 + 3m)
    """
    F = np.eye(dim(m))
    F[P_, V_] = dt * np.eye(3)
    F[P_, TH_] = -0.5 * dt * dt * R_WB @ so3.skew(a_pos)
    F[P_, ba(m)] = -0.5 * dt * dt * R_WB
    F[V_, TH_] = -dt * R_WB @ so3.skew(a_vel)
    F[V_, ba(m)] = -dt * R_WB
    F[TH_, TH_] = so3.gamma(0, w, dt).T
    F[TH_, bw(m)] = -so3.gamma(1, w, dt).T
    return F


def F_matrix(x: State, a: np.ndarray, w: np.ndarray, dt: float) -> np.ndarray:
    """
    Returns F_k of the standard EKF, at the posterior x = x_k^+.
    Args:
        - x: posterior at the start of the interval
        - a, w: IMU readings, B, shape (3,) each
        - dt: interval length, s
    Returns:
        - F_k, shape (15 + 3m, 15 + 3m)
    """
    a_hat = a - x.b_a
    return F_from_inputs(x.R_WB, a_hat, a_hat, w - x.b_w, dt, x.m)


def virtual_inputs(x_k: State, x_next: State, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Returns the bias-corrected inputs that carry x_k^* exactly to x_{k+1}^* under propagate (docs/contact_aided_ekf.md,
    Section 4.9); position and velocity imply different accelerations:

        a_1^* = R_k^{*\top} ((p_{k+1}^* - p_k^* - dt v_k^*) / (1/2 dt^2) - g)
            R_k^{*\top}, not the transpose the paper prints (Eq. 77-78)
        a_2^* = R_k^{*\top} ((v_{k+1}^* - v_k^*) / dt - g)
        \omega^* = Log(R_k^{*\top} R_{k+1}^*) / dt                          a rate: the paper's Eq. 79 drops the dt

    Args:
        - x_k: linearization point at the start of the interval
        - x_next: linearization point at its end
        - dt: interval length, s
    Returns:
        - a_1^*, a_2^*, B, m/s^2, shape (3,) each
        - \omega^*, B, rad/s, shape (3,)
    """
    R = x_k.R_WB
    a_pos = R.T @ ((x_next.p - x_k.p - dt * x_k.v) / (0.5 * dt * dt) - GRAVITY_W)
    a_vel = R.T @ ((x_next.v - x_k.v) / dt - GRAVITY_W)
    return a_pos, a_vel, so3.log(R.T @ x_next.R_WB) / dt


def F_constrained(x_k: State, x_next: State, dt: float) -> np.ndarray:
    r"""
    Returns F_k^* of the observability-constrained EKF: F at x_k^* with the virtual inputs, so that
    F_k^* U(x_k^*) = U(x_{k+1}^*) whenever the two points have the same contacts.
    Args:
        - x_k: linearization point at the start of the interval (the prior x_k^-)
        - x_next: linearization point at its end (the prior x_{k+1}^- = f(x_k^+))
        - dt: interval length, s
    Returns:
        - F_k^*, shape (15 + 3m, 15 + 3m)
    """
    a_pos, a_vel, w = virtual_inputs(x_k, x_next, dt)
    return F_from_inputs(x_k.R_WB, a_pos, a_vel, w, dt, x_k.m)


def _set_sym(Q: np.ndarray, rows: slice, cols: slice, block: np.ndarray) -> None:
    """
    Sets an off-diagonal block and its transpose.
    """
    Q[rows, cols] = block
    Q[cols, rows] = block.T


def Q_body(x: State, w: np.ndarray, dt: float, imu: ImuNoise, slip: list[np.ndarray]) -> np.ndarray:
    r"""
    Returns the covariance of one step in the body frame of x (the table of docs/contact_aided_ekf.md, Section 4.5):

        Q_pp = 1/3 dt^3 \Sigma_a + 1/20 dt^5 \sigma_{b_a}^2 I
        Q_pv = 1/2 dt^2 \Sigma_a + 1/8 dt^4 \sigma_{b_a}^2 I
        Q_vv = dt \Sigma_a + 1/3 dt^3 \sigma_{b_a}^2 I
        Q_{p b_a} = -1/6 dt^3 \sigma_{b_a}^2 I
        Q_{v b_a} = -1/2 dt^2 \sigma_{b_a}^2 I
        Q_{\theta\theta} = dt \sigma_\omega^2 I + \sigma_{b_\omega}^2 (\Gamma_3 + \Gamma_3^\top)
        Q_{\theta b_\omega} = -\sigma_{b_\omega}^2 \Gamma_2^\top
        Q_{c_i c_i} = dt \Sigma_{c_i}
        Q_{b_a b_a} = dt \sigma_{b_a}^2 I
        Q_{b_\omega b_\omega} = dt \sigma_{b_\omega}^2 I

    Note: it depends on the state only through \hat\omega = \tilde\omega - b_\omega in \Gamma_2, \Gamma_3.
    Args:
        - x: state at the start of the interval
        - w: angular rate reading, B, rad/s, shape (3,)
        - dt: interval length, s
        - imu: IMU noise densities
        - slip: the m contact densities of the interval, from foot_densities
    Returns:
        - Q_B, shape (15 + 3m, 15 + 3m)
    """
    m = x.m
    if len(slip) != m:
        raise ValueError(f"{len(slip)} slip densities for {m} contacts")
    w_hat = w - x.b_w
    S_a = np.diag(imu.sigma2_a)
    s_ba, s_bw = imu.sigma2_ba, imu.sigma2_bw
    I3 = np.eye(3)
    G2, G3 = so3.gamma(2, w_hat, dt), so3.gamma(3, w_hat, dt)
    BA, BW = ba(m), bw(m)
    Q = np.zeros((dim(m), dim(m)))
    Q[P_, P_] = dt**3 / 3 * S_a + dt**5 / 20 * s_ba * I3
    _set_sym(Q, P_, V_, dt**2 / 2 * S_a + dt**4 / 8 * s_ba * I3)
    Q[V_, V_] = dt * S_a + dt**3 / 3 * s_ba * I3
    _set_sym(Q, P_, BA, -(dt**3) / 6 * s_ba * I3)
    _set_sym(Q, V_, BA, -(dt**2) / 2 * s_ba * I3)
    Q[TH_, TH_] = dt * imu.sigma2_w * I3 + s_bw * (G3 + G3.T)
    _set_sym(Q, TH_, BW, -s_bw * G2.T)
    for i in range(m):
        Q[foot(i), foot(i)] = dt * slip[i]
    Q[BA, BA] = dt * s_ba * I3
    Q[BW, BW] = dt * s_bw * I3
    return Q


def T_matrix(R_WB: np.ndarray, m: int) -> np.ndarray:
    r"""
    Returns T = blockdiag(R, R, I, R, ..., R, I, I), which rotates the position, velocity and contact rows of a
    body-frame residual into W.
    Args:
        - R_WB: attitude, shape (3, 3)
        - m: number of contacts
    Returns:
        - T, shape (15 + 3m, 15 + 3m)
    """
    T = np.eye(dim(m))
    for blk in (P_, V_, *[foot(i) for i in range(m)]):
        T[blk, blk] = R_WB
    return T


def Q_world(x: State, w: np.ndarray, dt: float, imu: ImuNoise, slip: list[np.ndarray]) -> np.ndarray:
    r"""
    Returns the paper's Q_k (the matrix under Eq. 44), T Q_B T^\top at the posterior x = x_k^+.
    Args and Returns: see Q_body.
    """
    T = T_matrix(x.R_WB, x.m)
    return T @ Q_body(x, w, dt, imu, slip) @ T.T
