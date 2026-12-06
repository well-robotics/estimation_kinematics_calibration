r"""
The contact-aided invariant EKF of Hartley et al. (RSS 2018, IJRR 2020) in the conventions of docs/contact_aided_ekf.md,
on the model of models/hartley: the state is one element of SE_{2+m}(3) and the biases, the error is right-invariant
and expressed in the world frame.

    \xi = Log(\hat X X^{-1})                                   estimate relative to truth, minus the left increment
    \zeta = \hat\theta - \theta                                  the bias error
    \hat x_{k+1}^- = f_k(\hat x_k^+)
    P_{k+1}^- = \Phi_k P_k^+ \Phi_k^\top + Q_k
    \Phi_k = T_{k+1} \Phi^L T_k^{-1}
    Q_k = T_{k+1} Q^L T_{k+1}^\top
    z_i = \hat R^- y_i - (\hat p_{c_i}^- - \hat p^-)            world innovation, constant H
    \bar N = (I \otimes \hat R^-) R_y (I \otimes \hat R^-)^\top       R_y stacked over the contacts corrected
    \hat X^+ = Exp(K_\xi z) \hat X^-                            correction on the left; the Joseph form
    \hat\theta^+ = \hat\theta^- + K_\zeta z

A contact that lifts off is removed (its rows and columns deleted, the exact marginal); a contact that touches down is
added after the correction at \hat p_c = \hat p^+ + \hat R^+ y_i, with P <- F_a P F_a^\top + G_a R_i G_a^\top, inserted
after the contacts and before the biases. Within a step: correct, remove, add (models/sensors.py, contact_step decides
which).

The covariance is held in the relative coordinates \zeta_{c_i} = \xi_{c_i} - \xi_p (the subscript tells them from the
bias error \zeta; the name is the plan's) and in a working frame whose origin
stays within recentre_radius of the base (configs/estimators/hartley_inekf.yaml): the right-invariant covariance
carries the lever arm from the origin, and a translation is exact by invariance. Q_k is Van Loan's exact process noise.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from legged_estimation.inference.kalman import gain, joseph, predict_covariance
from legged_estimation.lie import so3
from legged_estimation.models.hartley.measurement import innovation, relative_jacobian, world_noise
from legged_estimation.models.hartley.process import augmentation, kept, propagate, world_transition
from legged_estimation.models.hartley.state import (P_, R_, State, adjoint_translation, boxplus, dim, foot,
                                                    from_relative, relative_transition, to_relative, translate)
from legged_estimation.models.sensors import (ImuNoise, Interval, KinematicNoise, Sample, SlipNoise, StepInputs,
                                              contact_step, kinematic_covariance)
from legged_estimation.estimators.protocol import StepReport

@dataclass(frozen=True)
class InekfSettings:
    """
    The invariant EKF's working frame and noise values.
    """

    recentre_radius_m: float  # the working frame moves to the base beyond this distance, m
    imu: ImuNoise
    slip: SlipNoise
    kinematics: KinematicNoise

    def __post_init__(self) -> None:
        if not self.recentre_radius_m > 0.0:
            raise ValueError(f"recentre_radius_m must be positive, got {self.recentre_radius_m}")
        self.slip.isotropic_stance()


class HartleyInEKF:
    """
    The filter: a state in the working frame, its covariance in the relative coordinates, and the working frame's
    world origin.
    """

    def __init__(self, settings: InekfSettings) -> None:
        self.settings = settings
        self.x: State | None = None
        self._Pr: np.ndarray | None = None
        self.origin = np.zeros(3)

    @property
    def P(self) -> np.ndarray:
        r"""
        The covariance of the invariant error \xi, in the working frame.
        """
        return from_relative(self._Pr, self.x.m)

    def start(self, x0: State, P0: np.ndarray) -> None:
        """
        Sets the prior at the first sample: the base and the biases only, the first step adds the contacts from their
        kinematics (docs/contact_aided_ekf.md, Section 6.3). A prior that holds contacts is refused: the first step's
        kinematics would use y_0 twice.
        Args:
            - x0: the prior mean, world frame, without contacts
            - P0: its covariance in the invariant error, shape (15, 15)
        """
        if x0.m:
            raise ValueError(f"the prior holds contacts {x0.legs}: it covers the base and the biases, and the first "
                             "step adds the contacts")
        if np.shape(P0) != (dim(x0.m),) * 2:
            raise ValueError(f"P0 has shape {np.shape(P0)}, the state {dim(x0.m)} coordinates")
        self.x, self.origin = x0, np.zeros(3)
        self._Pr = to_relative(np.asarray(P0, dtype=float), x0.m)
        self._in_state = np.zeros(0, dtype=bool)
        self.recentre()

    def step(self, inputs: StepInputs) -> StepReport:
        """
        Predicts over the interval that ends at the sample (none at the first sample), then corrects, removes and adds
        contacts by the rule of models/sensors.py (contact_step), symmetrizes and recentres.
        """
        t0 = time.perf_counter()
        sample = inputs.sample
        if len(self._in_state) == 0:
            self._in_state = np.zeros(len(sample.contact), dtype=bool)
        if inputs.interval is not None:
            self.predict(inputs.interval)
        events = contact_step(self._in_state, sample.contact, sample.fresh)
        nu, S = self.correct(sample, np.flatnonzero(events.correct).tolist(), np.flatnonzero(events.add).tolist())
        self.remove(np.flatnonzero(events.remove).tolist())
        self.add(sample, np.flatnonzero(events.add).tolist())
        self._Pr = 0.5 * (self._Pr + self._Pr.T)
        self.recentre()
        self._in_state = events.in_state
        return StepReport(k=inputs.k, nu=nu, S=S, status="ok", iterations=0, solve_seconds=0.0,
                          step_seconds=time.perf_counter() - t0)

    def newest(self) -> tuple[State, np.ndarray]:
        """
        Returns the newest state and the covariance of its invariant error, world frame.
        """
        if not np.any(self.origin):
            return self.x, self.P
        T = adjoint_translation(self.origin, self.x.m)
        return translate(self.x, self.origin), T @ self.P @ T.T

    def working(self) -> tuple[State, np.ndarray, np.ndarray]:
        """
        Returns the newest state and the covariance of its invariant error in the working frame, and that frame's origin
        in the world, m, shape (3,).
        """
        return self.x, self.P, self.origin

    def recentre(self) -> None:
        r"""
        Moves the working frame to the base if the base is farther than the radius: x <- G x, P <- Ad_G P Ad_G^\top for
        G the translation by -p, exact by invariance; the working frame's world origin accumulates in self.origin.
        """
        if self.x.p @ self.x.p <= self.settings.recentre_radius_m**2:
            return
        t = -self.x.p
        T = np.eye(len(self._Pr))
        T[P_, R_] = so3.skew(t)  # Ad_G in the relative coordinates: the contacts' rows do not change
        self.x, self.origin = translate(self.x, t), self.origin - t
        self._Pr = T @ self._Pr @ T.T
        self._Pr = 0.5 * (self._Pr + self._Pr.T)

    def predict(self, interval: Interval) -> None:
        """
        Propagates the mean (exact zero-order hold) and the covariance over one interval, with the contacts in the
        state, each with the interval's scale of the stance density if the inputs carry one (data/frontend.py).
        """
        s, x = self.settings, self.x
        x_next = propagate(x, interval.a, interval.w, interval.dt)
        scale = None if interval.slip_scale is None else np.asarray(interval.slip_scale)[list(x.legs)]
        Phi, Q = world_transition(x, x_next, interval.w - x.b_w, interval.a - x.b_a, interval.dt, s.imu, s.slip, scale)
        Phi = relative_transition(Phi, x.m)
        Q = to_relative(Q, x.m)
        self.x = x_next
        self._Pr = predict_covariance(self._Pr, Phi, Q)

    def correct(self, sample: Sample, legs: list[int], added: list[int]) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Corrects with the kinematic measurements of the given robot contacts, which must be in the state.
        Note: an added contact's noise must be uncorrelated with every other contact this step uses, corrected or added
        with it (disjoint chains); otherwise its addition would need the joint update, which is not implemented, and a
        ValueError is raised.
        Args:
            - sample: the sample's measurements
            - legs: robot contacts to correct
            - added: robot contacts this step adds after the correction
        Returns:
            - the body-frame innovations R^\top z_i, m, shape (M, 3), NaN for contacts not corrected
            - their covariance blocks R^\top S_ii R, m^2, shape (M, 3, 3), NaN for contacts not corrected
        """
        contacts = len(sample.contact)
        nu_out = np.full((contacts, 3), np.nan)
        S_out = np.full((contacts, 3, 3), np.nan)
        if added:
            used = legs + added
            R_all = kinematic_covariance(sample.J[used], self.settings.kinematics)
            for r, i in enumerate(used):
                if i in added:
                    rows = slice(3 * r, 3 * r + 3)
                    others = np.delete(np.arange(3 * len(used)), np.arange(3 * r, 3 * r + 3))
                    if np.any(R_all[rows][:, others]):
                        raise ValueError(f"contact {i} is added with a noise correlated with another measured contact; "
                                         "the joint addition is not implemented: the legs' chains must share no joint")
        x = self.x
        if not legs:
            return nu_out, S_out
        R = x.R_WB
        columns = [x.column(i) for i in legs]
        Hm = relative_jacobian(x.m, columns)
        z = innovation(x, sample.y, legs)
        N = world_noise(R, kinematic_covariance(sample.J[legs], self.settings.kinematics))
        K, S = gain(self._Pr, Hm, N)
        self._apply(K @ z)
        self._Pr = joseph(self._Pr, K, Hm, N)
        for r, i in enumerate(legs):
            rows = slice(3 * r, 3 * r + 3)
            nu_out[i] = R.T @ z[rows]
            S_out[i] = R.T @ S[rows, rows] @ R
        return nu_out, S_out

    def _apply(self, dz: np.ndarray) -> None:
        """
        Applies a correction in the relative coordinates, on the left.
        """
        x = self.x
        dx = dz.copy()
        for j in range(x.m):
            dx[foot(j)] += dz[P_]
        self.x = boxplus(x, dx)

    def remove(self, legs: list[int]) -> None:
        """
        Removes contacts from the state: the exact marginal of the others.
        Args:
            - legs: robot contacts, in the state
        """
        if not legs:
            return
        x = self.x
        gone = [x.column(i) for i in legs]
        keep = kept(x.m, gone)
        keep_cols = [j for j in range(x.m) if j not in gone]
        self._Pr = self._Pr[np.ix_(keep, keep)]
        self.x = State(R_WB=x.R_WB, v=x.v, p=x.p, feet=np.reshape(x.feet[keep_cols], (-1, 3)),
                       legs=tuple(x.legs[j] for j in keep_cols), b_w=x.b_w, b_a=x.b_a)

    def add(self, sample: Sample, legs: list[int]) -> None:
        """
        Adds contacts placed by their kinematics at the current (posterior) estimate, in the given order, after the
        contacts in the state: the update an infinite prior on the contact would receive from its measurement.
        Args:
            - sample: the sample's measurements
            - legs: robot contacts, not in the state
        """
        for i in legs:
            x = self.x
            if i in x.legs:
                raise ValueError(f"contact {i} is already in the state")
            F, G = augmentation(x.m, x.R_WB)
            F[foot(x.m), P_] = 0.0  # the new contact relative to the base holds only its measurement noise
            R_i = kinematic_covariance(sample.J[[i]], self.settings.kinematics)
            self._Pr = F @ self._Pr @ F.T + G @ R_i @ G.T
            self.x = State(R_WB=x.R_WB, v=x.v, p=x.p, feet=np.vstack([np.reshape(x.feet, (-1, 3)),
                                                                      x.p + x.R_WB @ sample.y[i]]),
                           legs=(*x.legs, i), b_w=x.b_w, b_a=x.b_a)
