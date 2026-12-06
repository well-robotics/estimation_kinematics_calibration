r"""
The synthetic logs' configuration (configs/simulation/synthetic.yaml): each model's noise values and prior, and the
contact layouts (the hips in B, the trot's groups, the axes that rotate Hartley's kinematic covariances).

A synthetic log is read by the estimators like a robot's: its contacts measured relative to B with a per-sample
covariance. The generators state that covariance R_i directly, and express it through the model's own noise path with
a virtual sensor: three joints per contact, J_i the lower Cholesky factor of R_i over its own three columns, and

    sigma_q^2 = 1
    Sigma_kin = 1e-300 I                         so that (sigma_q^2 J) J^\top + blockdiag(Sigma_kin) = R_i to rounding
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from legged_estimation.config import Reader, load_yaml
from legged_estimation.models.sensors import ImuNoise, KinematicNoise, SlipNoise
from legged_estimation.paths import CONFIGS

if TYPE_CHECKING:
    from legged_estimation.simulation.bloesch import SyntheticLog
    from legged_estimation.simulation.hartley import HartleyLog

VIRTUAL_KINEMATICS = KinematicNoise(sigma2_q=1.0, sigma2_kin=np.full(3, 1e-300))


@dataclass(frozen=True)
class Layout:
    """
    Where the contacts are and how they alternate.
    """

    name: str
    hips: np.ndarray  # the contacts' nominal points in B, m, shape (m, 3)
    trot: tuple[tuple[int, ...], tuple[int, ...]]  # the two groups that alternate in a trot
    axes: np.ndarray  # one rotation vector per contact (Hartley's non-diagonal kinematic covariances), shape (m, 3)

    @property
    def m(self) -> int:
        """
        The number of contacts.
        """
        return len(self.hips)

    @property
    def contacts(self) -> tuple[str, ...]:
        """
        The contact names, in order.
        """
        return tuple(f"c{i}" for i in range(self.m))


@dataclass(frozen=True)
class WalkLayout:
    """
    The straight walk's layout (simulation/straight_walk.py).
    """

    hips: np.ndarray  # the contacts' nominal points in B, m, shape (m, 3)
    height: float  # the base above the ground, m
    trot: tuple[tuple[int, ...], tuple[int, ...]]  # the two groups that alternate
    phase_s: float  # how long a group stands, s


@dataclass(frozen=True)
class SyntheticConfig:
    """
    Both models' synthetic noise values and priors, and the layouts.
    """

    bloesch_imu: ImuNoise
    bloesch_slip: SlipNoise
    bloesch_kin: np.ndarray  # diagonal kinematic variances of contact 0, m^2, shape (3,)
    bloesch_prior_variance: dict[str, float]
    hartley_imu: ImuNoise
    hartley_slip: SlipNoise
    # diagonal kinematic variances of contact 0 before its rotation Exp(axis_0), m^2, shape (3,)
    hartley_kin: np.ndarray
    hartley_prior_std: dict[str, float]
    layouts: dict[str, Layout]
    straight_walk: WalkLayout


def _imu(r: Reader) -> ImuNoise:
    return ImuNoise(sigma2_a=r.floats("sigma2_a", (3,)), sigma2_w=r.float("sigma2_w"), sigma2_ba=r.float("sigma2_ba"),
                    sigma2_bw=r.float("sigma2_bw"))


def load_synthetic() -> SyntheticConfig:
    """
    Reads configs/simulation/synthetic.yaml strictly.
    """
    r = Reader(load_yaml(CONFIGS / "simulation" / "synthetic.yaml"), "configs/simulation/synthetic.yaml")
    b = r.section("bloesch")
    bn = b.section("noise")
    b_imu = _imu(bn)
    b_slip = SlipNoise(stance=bn.floats("slip_stance", (3,)), swing=bn.floats("slip_swing", (3,)))
    b_kin = bn.floats("sigma2_kin", (3,), positive=True)
    bn.done()
    bp = b.section("prior_variance")
    b_prior = {k: bp.float(k, positive=True) for k in ("p", "v", "theta", "contact", "b_a", "b_w")}
    bp.done()
    b.done()
    h = r.section("hartley")
    hn = h.section("noise")
    h_imu = _imu(hn)
    stance = hn.floats("slip_stance", (3,))
    h_slip = SlipNoise(stance=stance, swing=stance)
    h_slip.isotropic_stance()
    h_kin = hn.floats("sigma2_kin", (3,), positive=True)
    hn.done()
    hp = h.section("prior_std")
    h_prior = {k: hp.float(k, positive=True) for k in ("R", "v", "p", "b_w", "b_a")}
    hp.done()
    h.done()
    layouts = {}
    lr = r.section("layouts")
    for name in lr.keys():
        s = lr.section(name)
        hips = s.table("hips", 3)
        trot = s.int_groups("trot")
        axes = s.table("axes", 3)
        s.done()
        m = len(hips)
        if hips.shape != (m, 3) or axes.shape != (m, 3) or sorted(sum(trot, ())) != list(range(m)) or len(trot) != 2:
            raise ValueError(f"configs/simulation/synthetic.yaml layouts.{name}: hips and axes (m, 3), trot two groups "
                             f"covering every contact once")
        layouts[name] = Layout(name, hips, trot, axes)
    lr.done()
    w = r.section("straight_walk")
    walk = WalkLayout(w.table("hips", 3), w.float("height", positive=True), w.int_groups("trot"),
                      w.float("phase_s", positive=True))
    w.done()
    r.done()
    return SyntheticConfig(b_imu, b_slip, b_kin, b_prior, h_imu, h_slip, h_kin, h_prior, layouts, walk)


def virtual_jacobians(R_contacts: np.ndarray) -> np.ndarray:
    """
    Returns the virtual sensor Jacobians that express given contact covariances (see the module docstring).
    Args:
        - R_contacts: one covariance per contact, m^2, shape (m, 3, 3)
    Returns:
        - J, shape (m, 3, 3m): contact i's lower Cholesky factor in columns 3i..3i+2
    """
    m = len(R_contacts)
    J = np.zeros((m, 3, 3 * m))
    for i in range(m):
        J[i, :, 3 * i : 3 * i + 3] = np.linalg.cholesky(R_contacts[i])
    return J


def correlated(log: SyntheticLog | HartleyLog, share: float) -> SyntheticLog | HartleyLog:
    r"""
    Returns a log whose kinematic noise is correlated between contacts, as a joint two chains share would make it, with
    no new draws: each contact keeps its covariance R_i, and the cross blocks become share^2 L_i L_j^\top (R_i = L_i
    L_i^\top).

        J_i = [sqrt(1 - share^2) L_i at its own three columns, share L_i at three shared ones]
        y_i - h_i <- L_i \sum_j C_ij L_j^{-1} (y_j - h_j)
            C the Cholesky factor of the contacts' correlation, per axis

    Note: the draws of the log stay as they were; a repeated sample repeats the new noise too.
    Args:
        - log: a log with inputs, truth and R_contacts, drawn with independent contacts (VIRTUAL_KINEMATICS)
        - share: the shared joint's part, 0 <= share < 1
    Returns:
        - the log, its J with 3m + 3 columns; the invariant EKF refuses it, it has no joint addition
    """
    if not 0.0 <= share < 1.0:
        raise ValueError(f"share must be in [0, 1), got {share}")
    inp = log.inputs
    m = inp.y.shape[1]
    L = np.linalg.cholesky(log.R_contacts)
    C = np.linalg.cholesky((1.0 - share**2) * np.eye(m) + share**2 * np.ones((m, m)))
    y = inp.y.copy()
    for k, x in enumerate(log.truth):
        if inp.joint_stale[k]:
            y[k] = y[k - 1]
            continue
        true_y = (x.feet - x.p) @ x.R_WB
        z = np.linalg.solve(L, (inp.y[k] - true_y)[..., None])[..., 0]
        y[k] = true_y + (L @ (C @ z)[..., None])[..., 0]
    J = np.zeros((m, 3, 3 * m + 3))
    for i in range(m):
        J[i, :, 3 * i : 3 * i + 3] = np.sqrt(1.0 - share**2) * L[i]
        J[i, :, 3 * m :] = share * L[i]
    return replace(log, inputs=replace(inp, y=y, J=np.repeat(J[None], inp.steps, axis=0)))
