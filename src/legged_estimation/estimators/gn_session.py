r"""
The moving-horizon estimators on the custom Gauss-Newton kernel, behind the estimator protocol (estimators/protocol.py):
the kernel holds the whole step, the window, its slide, its working frame and its solve (estimators/moving_horizon.py in
C++), and this wrapper hands it each sample. What the kernel does not hold stays in the one place it lives in Python:
the contact rule (models/sensors.py contact_step) and the covariance of the kinematics (kinematic_covariance), which it
reads as a 3M x 3M matrix for all the robot's contacts.

The kernel reports a failure, and this wrapper raises: a first factorization that fails is UndeterminedNode, a
covariance that is not positive definite LinAlgError, input that is not finite, a negative interval or events the state
cannot have a ValueError. A sample reads what the Python estimator reads: its interval and the contacts it measures.
Where the two differ: where converged's guard or Fixed fail on a retry the Python raises ValueError and this
UndeterminedNode (docs/solvers.md).
"""

from __future__ import annotations

import numpy as np

from legged_estimation.estimators.hartley_inmhe import HartleyFamily, check_contact_flags
from legged_estimation.estimators.moving_horizon import WindowSettings
from legged_estimation.estimators.protocol import StepReport
from legged_estimation.inference.gn import kernel_module, policy_fields
from legged_estimation.inference.policies import BloeschGN, Converged, Fixed, P3
from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.sensors import (ImuNoise, Interval, KinematicNoise, SlipNoise, StepInputs, contact_step,
                                              kinematic_covariance)
from legged_estimation.problems.elimination import UndeterminedNode
from legged_estimation.problems.whitening import whitener


def _bits(flags: np.ndarray) -> int:
    return sum(1 << int(i) for i in np.flatnonzero(flags))


def _scale(interval: Interval) -> np.ndarray | None:
    """
    Returns an interval's slip scale as the kernel reads it, or None for none.
    """
    return None if interval.slip_scale is None else np.ascontiguousarray(interval.slip_scale, dtype=float)


def _report(inputs: StepInputs, result: tuple) -> StepReport:
    """
    Returns a step's report from what the kernel said, or raises for what it refused: the Python's class of exception
    but where docs/solvers.md, The custom kernel, lists another.
    """
    what, status, success, steps, solve_seconds, step_seconds = result
    if what == "bad_input":
        raise ValueError(f"sample {inputs.k}: the kernel refused input that is not finite, an interval that is not "
                         "positive or a later sample with no interval")
    if what == "bad_events":
        raise ValueError(f"sample {inputs.k}: contact events the state cannot have")
    if what == "bad_noise":
        raise np.linalg.LinAlgError(f"sample {inputs.k}: a covariance of the new factors is not positive definite")
    if what == "undetermined":
        raise UndeterminedNode(f"sample {inputs.k}: a node is not determined by the factors that touch it")
    return StepReport(k=inputs.k, nu=None, S=None, status=status, iterations=steps, solve_seconds=solve_seconds,
                      step_seconds=step_seconds, success=success)


def _check_prior(x0: bs.State | hs.State, P0: np.ndarray) -> np.ndarray:
    """
    Returns a prior's covariance, the prior checked where the Python estimator checks it: when it is set.
    Raises:
        - ValueError: a mean that is not finite
        - np.linalg.LinAlgError: a covariance that is not positive definite
    """
    if not np.all(np.isfinite(x0.pack())):
        raise ValueError("the prior's mean is not finite")
    P0 = np.asarray(P0, dtype=float)
    whitener(P0)
    return P0


class HartleySession:
    """
    Hartley's invariant MHE on the kernel. A prior holds no contacts, so the kernel, whose size is the robot's, is built
    at the first sample.
    """

    def __init__(self, settings: WindowSettings, recentre_radius_m: float, imu: ImuNoise, slip: SlipNoise,
                 kinematics: KinematicNoise, policy: Converged | P3 | Fixed) -> None:
        """
        Args:
            - settings: the horizon
            - recentre_radius_m: the working frame moves to the base beyond this distance, m
            - imu, slip, kinematics: noise values
            - policy: the stopping policy
        """
        if settings.horizon < 0:
            raise ValueError(f"the horizon must not be negative, got {settings.horizon}")
        self.settings, self.kinematics = settings, kinematics
        self.family = HartleyFamily("current", recentre_radius_m, imu, slip, kinematics)
        self.policy = policy
        self.imu, self.slip = imu, slip
        self.kernel = None
        self.prior = None
        self.in_state = np.zeros(0, dtype=bool)

    def _make_kernel(self, contacts: int) -> None:
        if self.prior is None:
            raise ValueError("no prior: start the estimator first")
        imu = self.imu
        kernel = kernel_module().HartleyKernel(
            horizon=self.settings.horizon, contacts=contacts, recentre_radius_m=self.family.recentre_radius_m,
            sigma2_a=tuple(imu.sigma2_a.tolist()), sigma2_w=imu.sigma2_w, sigma2_bw=imu.sigma2_bw,
            sigma2_ba=imu.sigma2_ba, sigma2_c=self.slip.isotropic_stance(), policy=policy_fields(self.policy))
        x0, P0 = self.prior
        if not kernel.start(x0.pack(), P0):
            raise ValueError("the prior is not finite or not positive definite")
        self.kernel = kernel

    def start(self, x0: hs.State, P0: np.ndarray) -> None:
        """
        Sets the prior at the first sample.
        Args:
            - x0: the prior mean, without contacts
            - P0: its covariance in the left increment, shape (15, 15)
        """
        if x0.m:
            raise ValueError(f"the prior holds contacts {x0.legs}: it covers the base and the biases, and the first "
                             "sample places the contacts")
        if np.shape(P0) != (hs.dim(x0.m),) * 2:
            raise ValueError(f"P0 has shape {np.shape(P0)}, the state {hs.dim(x0.m)} coordinates")
        self.prior, self.kernel = None, None
        self.prior = (x0, _check_prior(x0, P0))
        self.in_state = np.zeros(0, dtype=bool)

    def step(self, inputs: StepInputs) -> StepReport:
        """
        Takes one sample.
        Args:
            - inputs: the interval that ends at the sample and its measurements
        Returns:
            - the step's report
        """
        made_here = self.kernel is None
        if made_here:
            self._make_kernel(len(inputs.sample.contact))
        try:
            return self._take(inputs)
        except Exception:
            if made_here:
                self.kernel = None  # a sample that was refused changes nothing, the robot's size among it
            raise

    def _take(self, inputs: StepInputs) -> StepReport:
        sample, interval = inputs.sample, inputs.interval
        y = np.ascontiguousarray(sample.y, dtype=float)
        check_contact_flags(sample)
        R_y = kinematic_covariance(sample.J, self.kinematics)
        if interval is None:
            events = contact_step(np.zeros(len(sample.contact), dtype=bool), sample.contact, sample.fresh)
            report = _report(inputs, self.kernel.step(None, None, 0.0, y, R_y, 0, 0, _bits(events.add)))
            self.in_state = events.in_state
            return report
        a, w = np.ascontiguousarray(interval.a, dtype=float), np.ascontiguousarray(interval.w, dtype=float)
        # empty until a first sample was taken: no contact is in the state
        before = self.in_state if len(self.in_state) else np.zeros(len(sample.contact), dtype=bool)
        events = contact_step(before, sample.contact, sample.fresh)
        report = _report(inputs, self.kernel.step(a, w, interval.dt, y, R_y, _bits(events.correct),
                                                  _bits(events.remove), _bits(events.add), _scale(interval)))
        self.in_state = events.in_state
        return report

    def working(self) -> tuple[hs.State, np.ndarray, np.ndarray]:
        """
        Returns the newest state, its covariance in the left increment, working frame, and that frame's origin in the
        world: the prior itself, in the world, before the first sample.
        """
        if self.prior is None:
            raise ValueError("no prior: start the estimator first")
        if self.kernel is None:
            return self.prior[0], self.prior[1], np.zeros(3)
        out = self.kernel.working()
        if out is None:
            raise UndeterminedNode("the newest state's window does not factorize")
        z, legs, P, origin = out
        return hs.State.unpack(z, tuple(legs)), P, origin

    def newest(self) -> tuple[hs.State, np.ndarray]:
        """
        Returns the newest state and its covariance, world frame.
        """
        return self.family.world(*self.working())


class BloeschSession:
    """
    Bloesch's MHE on the kernel, with the invariant arrival.
    """

    def __init__(self, settings: WindowSettings, imu: ImuNoise, slip: SlipNoise, kinematics: KinematicNoise,
                 policy: Converged | P3 | BloeschGN | Fixed) -> None:
        """
        Args:
            - settings: the horizon
            - imu, slip, kinematics: noise values
            - policy: the stopping policy
        """
        if settings.horizon < 0:
            raise ValueError(f"the horizon must not be negative, got {settings.horizon}")
        self.settings, self.imu, self.slip, self.kinematics, self.policy = settings, imu, slip, kinematics, policy
        self.kernel = None
        self.contacts = 0  # the kernel's: its states hold every contact, set by start

    def start(self, x0: bs.State, P0: np.ndarray) -> None:
        """
        Sets the prior at the first sample.
        Args:
            - x0: the prior mean
            - P0: its covariance, shape (15 + 3m, 15 + 3m)
        """
        if np.shape(P0) != (bs.dim(x0.m),) * 2:
            raise ValueError(f"P0 has shape {np.shape(P0)}, the state {bs.dim(x0.m)} coordinates")
        self.kernel = None
        P0 = _check_prior(x0, P0)
        imu, slip = self.imu, self.slip
        kernel = kernel_module().BloeschKernel(
            horizon=self.settings.horizon, contacts=x0.m, sigma2_a=tuple(imu.sigma2_a.tolist()), sigma2_w=imu.sigma2_w,
            sigma2_ba=imu.sigma2_ba, sigma2_bw=imu.sigma2_bw, stance=tuple(slip.stance.tolist()),
            swing=tuple(slip.swing.tolist()), policy=policy_fields(self.policy))
        if not kernel.start(x0.pack(), P0):
            raise ValueError("the prior is not finite or not positive definite")
        self.kernel, self.contacts = kernel, x0.m

    def step(self, inputs: StepInputs) -> StepReport:
        """
        Takes one sample.
        Args:
            - inputs: the interval that ends at the sample and its measurements
        Returns:
            - the step's report
        """
        if self.kernel is None:
            raise ValueError("no prior: start the estimator first")
        sample, interval = inputs.sample, inputs.interval
        y = np.ascontiguousarray(sample.y, dtype=float)
        if len(sample.kin_use) != len(sample.y):
            raise ValueError(f"the use flags name {len(sample.kin_use)} contacts, the sample holds {len(sample.y)}")
        R_y = kinematic_covariance(sample.J, self.kinematics)
        use = _bits(sample.kin_use)
        if interval is None:
            return _report(inputs, self.kernel.step(None, None, 0.0, y, R_y, 0, use))
        if len(interval.stance) != len(sample.y):
            raise ValueError(f"the stance flags name {len(interval.stance)} contacts, the sample holds {len(sample.y)}")
        return _report(inputs, self.kernel.step(np.ascontiguousarray(interval.a, dtype=float),
                                                np.ascontiguousarray(interval.w, dtype=float), interval.dt, y, R_y,
                                                _bits(interval.stance), use, _scale(interval)))

    def working(self) -> tuple[bs.State, np.ndarray, np.ndarray]:
        """
        Returns the newest state, its covariance and the origin: this model works in the world.
        """
        if self.kernel is None:
            raise ValueError("no prior: start the estimator first")
        out = self.kernel.working()
        if out is None:
            raise UndeterminedNode("the newest state's window does not factorize")
        return bs.State.unpack(out[0], self.contacts), out[1], np.zeros(3)

    def newest(self) -> tuple[bs.State, np.ndarray]:
        """
        Returns the newest state and its covariance.
        """
        x, P, _ = self.working()
        return x, P
