r"""
The kernel on B1 through the path of a run of the matrix. Over the whole log, on the contact front end's flags and slip
density, each MHE on the kernel is the Python reference Gauss-Newton's step by step: the newest state's (v, theta) in
the reference's posterior metric, d^T P_{v theta}^{-1} d, and p and the biases by their variances,

    m_k = d_{v theta}^\top P_{v theta}^{-1} d_{v theta} + \sum_{i in p, b_a, b_w} d_i^2 / P_ii      d = x_kernel - x_ref

at most 1e-8 at every step, and every diagonal entry of the covariance within 1e-5 of the reference's, relative.
Changing the robot changes nothing in the kernel: B1 with its contacts in another order, every field of the run against
the robot's order. On a biped, tests/inference/gn/test_kernels.py compares the kernel with the Python estimator.
"""

from __future__ import annotations

import numpy as np
import pytest

from comparisons import relative_error
from contact_order import PERMUTED, assert_contacts_change, b1_from_its_still_window, worst_field_difference
from legged_estimation.lie import so3
from legged_estimation.pipeline import build_inputs, initial_estimate, load_run, run_config, run_values
from bounds import assert_cmp

pytestmark = pytest.mark.gn
STEPS_B1 = 2500


@pytest.mark.b1
@pytest.mark.parametrize("name", ["b1_hartley_inmhe_gn", "b1_hartley_inmhe_gn_p3", "b1_bloesch_mhe_gn",
                                  "b1_bloesch_mhe_gn_p3"])
def test_permuted_contacts_permute_the_estimates(name):
    order = PERMUTED
    base = b1_from_its_still_window()
    perm = [base.sensors.robot.contact_names.index(n) for n in order]
    config = load_run(name)
    values = run_values(config)
    runs = []
    for recording in (base, b1_from_its_still_window(order)):
        inputs = build_inputs(recording)[1]
        k0 = initial_estimate(config, recording, inputs, values)[0]
        assert_contacts_change(inputs, k0, k0 + STEPS_B1)
        runs.append(run_config(config, recording, k0 + STEPS_B1)[0])
    ref, ours = runs
    assert_cmp(f"permuted_contacts.{name}.every_field", worst_field_difference(ours, ref, perm), 1e-8,
               note=f"{STEPS_B1} steps, order {order}; states by max(1, |b|), covariances at the correlation scale")


@pytest.mark.b1
@pytest.mark.slow
@pytest.mark.parametrize("estimator", ["hartley_inmhe", "bloesch_mhe"])
def test_the_kernel_is_the_python_estimator_over_the_whole_b1_log(b1_recording, estimator):
    kernel, reference = (run_config(load_run(f"b1_{estimator}_{solver}"), b1_recording)[0]
                         for solver in ("gn", "reference_gn"))
    assert kernel.success.all() and reference.success.all()
    theta = np.stack([so3.log(R_ref.T @ R) for R, R_ref in zip(kernel.R, reference.R, strict=True)])
    d = np.concatenate([kernel.v - reference.v, theta], axis=1)
    m = np.einsum("ki,kij,kj->k", d, np.linalg.inv(reference.P_vth), d)
    P = reference.P_diag
    rest = [(kernel.p - reference.p, P[:, 0:3]), (kernel.b_a - reference.b_a, P[:, -6:-3]),
            (kernel.b_w - reference.b_w, P[:, -3:])]
    m += sum(np.sum(e * e / P, axis=1) for e, P in rest)
    assert_cmp(f"gn.b1_whole.{estimator}.mahalanobis2", float(m.max()), 1e-8,
               note=f"{len(m)} steps, the newest state against the reference's; median {np.median(m):.1e}")
    assert_cmp(f"gn.b1_whole.{estimator}.P_diag", relative_error(kernel.P_diag, reference.P_diag), 1e-5,
               note="every diagonal entry of the newest covariance, every step")
