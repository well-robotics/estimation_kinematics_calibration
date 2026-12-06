r"""
A log's inputs as arrays of fixed shapes for a scan from its first step: everything the data decide (the AND rule, the
stale-sample rule, Hartley's contact events) is read from models/sensors.py beforehand, so that the scan only masks.

    step j = 0..n-1 holds sample k = start + j and, for j > 0, the interval k - 1 that ends at it
    JJ_j = J_k J_k^\top        J_k stacked over every contact, (3m, n_q): R_y(\theta) = \sigma_q^2 JJ_j + I \otimes
    \Sigma_{kin}
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legged_estimation.models.sensors import Inputs, contact_events


class Steps(NamedTuple):
    """
    The arrays of a run; index 0 has no interval (its a, w, dt and stance are placeholders that nothing reads).
    """

    a: jnp.ndarray  # specific force held over the interval ending at the step, B, (n, 3)
    w: jnp.ndarray  # angular rate, B, (n, 3)
    dt: jnp.ndarray  # interval length, s, (n,)
    stance: jnp.ndarray  # stance flags of the interval (AND rule), (n, m)
    y: jnp.ndarray  # contact points in B, (n, m, 3)
    JJ: jnp.ndarray  # J J^T of the stacked kinematic Jacobians, (n, 3m, 3m)
    kin_use: jnp.ndarray  # Bloesch: measurements to use, (n, m)
    correct: jnp.ndarray  # Hartley: corrected feet, (n, m)
    remove: jnp.ndarray  # Hartley: removed feet, (n, m)
    add: jnp.ndarray  # Hartley: added feet, (n, m)
    in_state: jnp.ndarray  # Hartley: feet in the state after the step, (n, m)
    slip_scale: jnp.ndarray  # each contact's scale of the stance density over the interval, 1 without one, (n, m)


def from_inputs(inputs: Inputs, start: int = 0, stop: int | None = None) -> Steps:
    """
    Slices a run's steps out of the inputs.
    Args:
        - inputs: the log's inputs, with the front end's slip scale or none
        - start: the run's first sample (no interval)
        - stop: one past its last sample (default: the log's end)
    Returns:
        - the arrays, n = stop - start steps
    """
    stop = inputs.steps if stop is None else stop
    if not 0 <= start < stop <= inputs.steps:
        raise ValueError(f"steps [{start}, {stop}) outside the log's {inputs.steps}")
    n, m = stop - start, inputs.y.shape[1]
    a, w = np.zeros((n, 3)), np.zeros((n, 3))
    dt = np.full(n, float(inputs.dt))
    stance = np.zeros((n, m), dtype=bool)
    a[1:], w[1:], stance[1:] = inputs.a[start:stop - 1], inputs.w[start:stop - 1], inputs.stance[start:stop - 1]
    scale = np.ones((n, m))
    if inputs.slip_scale is not None:
        scale[1:] = inputs.slip_scale[start:stop - 1]
    J = inputs.J[start:stop].reshape(n, 3 * m, -1)
    events = contact_events(inputs.contact, inputs.joint_stale, start)
    return Steps(a=jnp.asarray(a), w=jnp.asarray(w), dt=jnp.asarray(dt), stance=jnp.asarray(stance),
                 y=jnp.asarray(inputs.y[start:stop]), JJ=jnp.asarray(J @ J.transpose(0, 2, 1)),
                 kin_use=jnp.asarray(inputs.kin_use[start:stop]), correct=jnp.asarray(events.correct[start:stop]),
                 remove=jnp.asarray(events.remove[start:stop]), add=jnp.asarray(events.add[start:stop]),
                 in_state=jnp.asarray(events.in_state[start:stop]), slip_scale=jnp.asarray(scale))


def kinematic_covariance(JJ: jnp.ndarray, sigma2_q: jnp.ndarray, sigma2_kin: jnp.ndarray) -> jnp.ndarray:
    r"""
    Returns R_y = \sigma_q^2 J J^\top + I \otimes \Sigma_{kin} over every contact; a step's block over the contacts it
    uses is the numpy kinematic_covariance of those contacts.
    Args:
        - JJ: J J^\top, shape (3m, 3m)
        - sigma2_q: encoder variance, rad^2
        - sigma2_kin: kinematic-model variance, body diagonal, m^2, shape (3,)
    Returns:
        - shape (3m, 3m)
    """
    m = JJ.shape[0] // 3
    return sigma2_q * JJ + jnp.kron(jnp.eye(m), jnp.diag(sigma2_kin))
