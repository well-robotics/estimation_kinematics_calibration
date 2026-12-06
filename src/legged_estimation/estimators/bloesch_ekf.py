r"""
The contact-aided EKF of Bloesch et al. (RSS 2012), observability-constrained (docs/contact_aided_ekf.md), on the
model of models/bloesch:

    x_{k+1}^- = f(x_k^+)
    P_{k+1}^- = F_k P_k^+ F_k^\top + Q_k                  F_k and Q_k at the posterior x_k^+ \nu = y - h(x^-)
    S = H P^- H^\top + R_y                                H at the prior x^-; R_y stacked over the contacts used
    K = P^- H^\top S^{-1}
    x^+ = x^- \boxplus K \nu                               attitude corrected on the right
    P^+ = (I - K H) P^- (I - K H)^\top + K R_y K^\top      the Joseph form; no covariance reset

Contact enters in three places: the slip density of each interval (the AND rule), which repeated samples are used
(sensors.kinematic_use), and the linearization points. Swing contacts are measured too: with
a large swing density their measurement keeps the contact estimate near the real foot.

The filter (docs/contact_aided_ekf.md, Sections 4.9 and 7.3) keeps the mean, the innovation and Q of the standard EKF,
and moves only the points where F and H are evaluated, so that position and yaw stay unobservable:

    x_k^* = (p_k^-, v_k^-, R_k^-, p_{c_i, l_i}^-, b_k^-)
        the prior; a stance contact at its prior of its touchdown step l_i
    F_k^* = F(x_k^*; a_1^*, a_2^*, \omega^*)                    virtual inputs carry x_k^* to x_{k+1}^* = f(x_k^+)
    H_k^* = H(x_k^*)

A contact not in stance on the previous interval is linearized at its current prior, so a touchdown update uses the
first estimate of the new foothold, which then stays fixed through the stance.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from legged_estimation.inference.kalman import gain, joseph, predict_covariance
from legged_estimation.models.bloesch.measurement import H_matrix, h
from legged_estimation.models.bloesch.process import F_constrained, Q_world, foot_densities, propagate
from legged_estimation.models.bloesch.state import State, boxplus, dim
from legged_estimation.models.sensors import (ImuNoise, Interval, KinematicNoise, Sample, SlipNoise, StepInputs,
                                              kinematic_covariance)
from legged_estimation.estimators.protocol import StepReport

@dataclass(frozen=True)
class EkfSettings:
    """
    The EKF's noise values.
    """

    imu: ImuNoise
    slip: SlipNoise
    kinematics: KinematicNoise


class BloeschEKF:
    """
    The filter: a state, its covariance, and the points F and H are taken at.
    """

    def __init__(self, settings: EkfSettings) -> None:
        self.settings = settings
        self.x: State | None = None
        self.P: np.ndarray | None = None

    def start(self, x0: State, P0: np.ndarray) -> None:
        """
        Sets the prior at the first sample.
        Args:
            - x0: the prior mean with m contacts
            - P0: its covariance, shape (15 + 3m, 15 + 3m)
        """
        if np.shape(P0) != (dim(x0.m),) * 2:
            raise ValueError(f"P0 has shape {np.shape(P0)}, the state {dim(x0.m)} coordinates")
        self.x, self.P = x0, np.array(P0, dtype=float)
        # the prior of the current step, each contact's linearization point, and the stance flags of the previous
        # interval (a contact in stance there keeps its point)
        self.prior = x0
        self.feet_star = x0.feet.copy()
        self.stance_prev = np.zeros(x0.m, dtype=bool)

    def step(self, inputs: StepInputs) -> StepReport:
        """
        Predicts over the interval that ends at the sample (none at the first sample), then updates with the
        sample's kinematic measurements.
        """
        t0 = time.perf_counter()
        if inputs.interval is not None:
            self.predict(inputs.interval)
        nu, S = self.update(inputs.sample)
        return StepReport(k=inputs.k, nu=nu, S=S, status="ok", iterations=0, solve_seconds=0.0,
                          step_seconds=time.perf_counter() - t0)

    def newest(self) -> tuple[State, np.ndarray]:
        """
        Returns the newest state and its covariance.
        """
        return self.x, self.P

    def working(self) -> tuple[State, np.ndarray, np.ndarray]:
        """
        Returns the newest state, its covariance and the working frame's origin: this filter works in the world.
        """
        return self.x, self.P, np.zeros(3)

    def predict(self, interval: Interval) -> None:
        """
        Propagates the mean and the covariance over one interval.
        """
        s = self.settings
        a, w, dt = interval.a, interval.w, interval.dt
        slip = foot_densities(interval.stance, s.slip, interval.slip_scale)
        # Q belongs to the posterior at the start of the interval
        Q = Q_world(self.x, w, dt, s.imu, slip)
        x_next = propagate(self.x, a, w, dt)
        stance = np.asarray(interval.stance, dtype=bool)
        touchdown = stance & ~self.stance_prev  # first stance interval: its prior at k is the first estimate
        self.feet_star[touchdown] = self.prior.feet[touchdown]
        self.stance_prev = stance.copy()
        F = F_constrained(self.prior, x_next, dt)
        self.x = self.prior = x_next
        self.P = predict_covariance(self.P, F, Q)

    def linearization_point(self) -> State:
        r"""
        Returns the point where H is evaluated: the prior of this step x_k^- even after an update, each contact in
        stance on the previous interval at its first estimate and the others at their prior; a step's contacts may then
        be split over several updates without breaking H_k U(x_k^*) = 0.
        """
        moving = ~self.stance_prev
        self.feet_star[moving] = self.prior.feet[moving]
        p = self.prior
        return State(p.p, p.v, p.R_WB, self.feet_star.copy(), p.b_a, p.b_w)

    def update(self, sample: Sample) -> tuple[np.ndarray, np.ndarray]:
        """
        Corrects with the kinematic measurements of the contacts the sample uses (kin_use).
        Returns:
            - the innovations, B, m, shape (m, 3), NaN for contacts not used
            - their covariance blocks, B, m^2, shape (m, 3, 3), NaN for contacts not used
        """
        m = self.x.m
        legs = np.flatnonzero(sample.kin_use)
        nu_out = np.full((m, 3), np.nan)
        S_out = np.full((m, 3, 3), np.nan)
        if len(legs) == 0:
            return nu_out, S_out
        H = H_matrix(self.linearization_point(), legs)
        nu = (sample.y - h(self.x))[legs].ravel()
        R = kinematic_covariance(sample.J[legs], self.settings.kinematics)
        K, S = gain(self.P, H, R)
        self.x = boxplus(self.x, K @ nu)
        self.P = joseph(self.P, K, H, R)
        for n, i in enumerate(legs):
            nu_out[i] = nu[3 * n : 3 * n + 3]
            S_out[i] = S[3 * n : 3 * n + 3, 3 * n : 3 * n + 3]
        return nu_out, S_out
