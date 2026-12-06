r"""
The training's loss and optimizers (differentiable/loss.py, optimize.py): the errors are the scoring's
(evaluation/metrics.py) to rounding; the loss is flat along the common scale of the noise, exactly when the prior's
covariance scales with it; its gradient through the JAX invariant EKF, by the forward route and the reverse, equals
central differences of the numpy filter's loss, on synthetic logs and on B1 at the noise before the tuning, where the
training starts (scripts/train.py); Levenberg-Marquardt, started from noise far from the truth, finds the noise a
synthetic log was drawn with from the velocity's error at each sample; the Jacobian whose columns worker processes
compute (differentiable/parallel.py) is the one of a single process, its residual the twin's, for the filters' twins and
the MHE twin's; on B1 the MHE twin is the numpy MHE, and its loss's gradient by the implicit route is central
differences of the numpy MHE's and close to the invariant EKF's; and the twin reads the front end's slip density, and
the training's runs are the matrix's.
"""

from __future__ import annotations

import importlib.util
from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

import differences  # noqa: E402
from legged_estimation.data.log import Truth  # noqa: E402
from legged_estimation.differentiable import hartley_inekf as jinekf  # noqa: E402
from legged_estimation.differentiable import hartley_model as jhm  # noqa: E402
from legged_estimation.differentiable import loss as jl  # noqa: E402
from legged_estimation.differentiable import optimize, parallel, params  # noqa: E402
from legged_estimation.differentiable.steps import from_inputs  # noqa: E402
from legged_estimation.estimators.hartley_inekf import HartleyInEKF, InekfSettings  # noqa: E402
from legged_estimation.evaluation import metrics  # noqa: E402
from legged_estimation.models.sensors import ImuNoise, SlipNoise  # noqa: E402
from legged_estimation.paths import REPO_ROOT  # noqa: E402
from legged_estimation.pipeline import load_run  # noqa: E402
from legged_estimation.simulation.hartley import make_hartley  # noqa: E402
from settings import RECENTRE_RADIUS_M  # noqa: E402

pytestmark = pytest.mark.jax

DT = 0.005
SIGMA_V, SIGMA_T = 7e-3, np.deg2rad(0.1)
B1_IMU = ImuNoise(np.array([6.25e-3, 1.14e-2, 9.37e-3]), 1e-6, 1e-6, 2e-10)
B1_SLIP = SlipNoise(np.full(3, 1e-4), np.full(3, 1e3))


def _kernel(K: int = 21) -> np.ndarray:
    """
    The derivative row of a centred local cubic fit over K samples, as the truth's velocity kernel.
    """
    t = (np.arange(K) - K // 2) * DT
    V = np.vander(t, 4, increasing=True)
    return np.linalg.pinv(V)[1]


def _log(steps: int, seed: int) -> object:
    return make_hartley(steps=steps, seed=seed, pattern="trot", phase=50, dropouts=1, flags=1, stale_rate=0.02,
                        imu=B1_IMU, slip=B1_SLIP)


def _truth(log: object) -> tuple[Truth, np.ndarray, np.ndarray]:
    """
    The log's truth as a recording's: its velocity the kernel's derivative of the true position, as a dataset's truth
    velocity is the local cubic fit of the motion capture's (zero in the half kernel at either end, which no loss
    reads). The model's own velocity carries the process noise as acceleration, white at every sample, and no estimate
    in the truth's band could follow it.
    """
    n = len(log.truth)
    R = np.stack([x.R_WB for x in log.truth])
    p = np.stack([x.p for x in log.truth])
    v_w = np.nan_to_num(metrics.kernel_derivative(p, _kernel()))
    v_b = np.einsum("kji,kj->ki", R, v_w)
    zeros = np.zeros((n, 3))
    truth = Truth(p, R, v_w, v_b, zeros, np.zeros((n, 4, 3)), np.zeros((n, 4, 3)), np.zeros((n, 4, 3)),
                  np.zeros((n, 4), dtype=bool), _kernel())
    return truth, R, v_b


def _rows(n: int, start: int = 100) -> jl.Rows:
    half = len(_kernel()) // 2
    sel = np.arange(start, n)
    return jl.Rows(sel[(sel >= half) & (sel < n - half)], sel, np.arange(200))


def _numpy_run(log: object, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    imu, slip, kin = params.noise_values("hartley", theta, log.slip)
    f = HartleyInEKF(InekfSettings(RECENTRE_RADIUS_M, imu, slip, kin))
    f.start(log.x0, log.P0)
    v, R = [], []
    for k in range(log.inputs.steps):
        f.step(log.inputs.step(k, 0))
        x, _ = f.newest()
        v.append(x.v)
        R.append(x.R_WB)
    return np.stack(v), np.stack(R)


def test_the_errors_are_the_scorings():
    log = _log(600, 0)
    truth, R_t, v_b = _truth(log)
    theta = params.theta_from_noise("hartley", log.imu, log.slip, log.kinematics)
    v, R = _numpy_run(log, theta)
    n = len(v)
    traj = metrics.Trajectory(0, np.zeros((n, 3)), v, R)
    vb_scored = metrics.body_velocity(traj, truth, DT)
    phi_scored = metrics.attitude_error_world(R, R_t)
    rows = _rows(n)
    e_v, e_t = jl.errors(jnp.asarray(v), jnp.asarray(R), jl.Truth(jnp.asarray(R_t), jnp.asarray(v_b),
                                                                  jnp.asarray(truth.velocity_kernel)), rows, DT)
    np.testing.assert_allclose(np.asarray(e_v), vb_scored[rows.velocity] - v_b[rows.velocity], rtol=0, atol=1e-13)
    offset = phi_scored[:200, :2].mean(axis=0)
    np.testing.assert_allclose(np.asarray(e_t), phi_scored[rows.tilt, :2] - offset, rtol=0, atol=1e-14)


def test_lm_keeps_the_trials_jacobian_and_stops_at_a_stall():
    """
    On Rosenbrock's residuals from (-1.2, 1): with the trial's Jacobian kept, Levenberg-Marquardt takes the same steps
    in one evaluation fewer per step; with a stall (window, drop) it stops at the first step whose loss is above
    1 - drop times the loss window steps before, its iterates the full run's.
    """
    def residual(phi: np.ndarray) -> np.ndarray:
        return np.array([10.0 * (phi[1] - phi[0] ** 2), 1.0 - phi[0]])

    def both(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return residual(phi), np.array([[-20.0 * phi[0], 10.0], [-1.0, 0.0]])

    start = np.array([-1.2, 1.0])
    full = optimize.lm(both, residual, start, np.eye(2), max_iterations=100, tolerance=1e-15)
    kept = optimize.lm(both, residual, start, np.eye(2), max_iterations=100, tolerance=1e-15, trial_jacobian=True)
    assert all(np.array_equal(a, b) for a, b in zip(full.phi, kept.phi, strict=True)) and kept.loss == full.loss
    assert kept.evaluations[-1] == full.evaluations[-1] - (len(full.loss) - 1)
    for window, drop in ((1, 0.5), (2, 0.5), (3, 0.9)):
        stalled = optimize.lm(both, residual, start, np.eye(2), max_iterations=100, tolerance=1e-15,
                              stall=(window, drop))
        k = len(stalled.loss) - 1
        assert k == next(j for j in range(window, len(full.loss)) if full.loss[j] > (1 - drop) * full.loss[j - window])
        assert k < len(full.loss) - 1 and all(np.array_equal(a, b) for a, b in zip(stalled.phi, full.phi, strict=False))


def test_the_gauge_basis_of_a_subset():
    par = jl.parameterization(np.zeros(11), [0, 1, 2, 3, 6, 7, 8, 9, 10], gauge=True)
    B = par.basis
    assert B.shape == (9, 8)
    np.testing.assert_allclose(B.T @ B, np.eye(8), atol=1e-14)
    np.testing.assert_allclose(B.T @ np.ones(9), 0.0, atol=1e-14)
    theta = np.asarray(par.theta(jnp.arange(8.0)))
    assert theta[4] == 0.0 and theta[5] == 0.0  # the held ones stay
    assert abs(theta.sum()) < 1e-12  # the trained ones' common scale stays
    D = par.directions()  # each coordinate in every log-variance, as the MHE twin's tangents take them
    assert D.shape == (8, 11) and np.all(D[:, [4, 5]] == 0.0)
    np.testing.assert_allclose(D.T @ np.arange(8.0), theta, atol=1e-14)
    assert jl.parameterization(np.zeros(11), [0, 1]).basis.shape == (2, 2)  # a held one that pins it: every direction


def test_the_twin_reads_the_front_ends_slip_density(rng):
    """
    The twin's steps carry each interval's slip scale, the inputs' own, and a scale of 1 for inputs without one and at
    a run's first step, which has no interval.
    """
    inputs = _log(300, 1).inputs
    T, m = len(inputs.y), inputs.y.shape[1]
    assert np.all(np.asarray(from_inputs(inputs).slip_scale) == 1.0)
    scale = rng.uniform(1.0, 1000.0, (T - 1, m))
    steps = from_inputs(replace(inputs, slip_scale=scale), 20, 120)
    assert np.all(np.asarray(steps.slip_scale[0]) == 1.0)
    assert np.array_equal(np.asarray(steps.slip_scale[1:]), scale[20:119])


def test_the_trainings_runs_are_the_matrixs():
    """
    scripts/train.py trains and scores runs of configs/runs.yaml on the contact front end's inputs, as every run.
    """
    train = _train_script()
    for name in (*train.TRAINED.values(), *[n for f in train.FAMILIES for n in train.ESTIMATORS[f]],
                 *train.REFERENCE_MHE.values()):
        assert load_run(name).dataset == train.DATASET


def test_the_report_lists_an_estimator_that_failed(tmp_path, capsys):
    """
    An evaluation one of whose estimators could not run on the noise, its error recorded in evaluation.json, is
    reported with that error beside the estimators that ran.
    """
    import json

    train = _train_script()
    ran = {"numbers": {"vel_all": 4.0, "vel_trot": 4.2, "tilt_trot": [0.5, 0.57], "nees_vel": 4.3},
           "parts": {"train": {"vel_rmse_cm_s": 3.6},
                     "held_out": {"vel_rmse_cm_s": 4.75, "tilt_rmse_deg": [0.64, 0.69]}}}
    failed = {"error": "ValueError: the innovation covariance is not positive definite"}
    run = tmp_path / "evaluation"
    run.mkdir()
    (run / "evaluation.json").write_text(json.dumps({"source": "x", "scale": 0.2, "estimators": {
        "b1_hartley_inekf": ran, "b1_ekf_standard": failed}}))
    train.report([run], tmp_path / "bundle.json")
    out = capsys.readouterr().out
    assert "| calibrated | b1_hartley_inekf | 4.000 |" in out
    assert "| calibrated | b1_ekf_standard | failed: ValueError" in out


def test_the_fit_splits_its_jacobian_over_the_cpus_beside_its_own(monkeypatch):
    """
    LM's Jacobian goes to WORKERS worker processes by default, fewer on a process with fewer CPUs beside its own, and
    to none with fewer than two.
    """
    train = _train_script()
    for cpus, workers in ((12, train.WORKERS), (4, 3), (3, 2), (2, 0), (1, 0)):
        monkeypatch.setattr(train.os, "sched_getaffinity", lambda pid, n=cpus: set(range(n)))
        assert train.default_workers() == workers


def test_the_evaluation_scores_the_mhe_on_the_kernel_built_from_this_tree(monkeypatch):
    """
    scripts/train.py evaluate scores the invariant MHE on the custom kernel by default, and on the reference
    Gauss-Newton where the kernel's _gn is missing or built from another C++ tree.
    """
    train = _train_script()
    built = {"gn": {"cpp_digest": "tree"}, "cpp_tree_digest": "tree"}
    reference = train.REFERENCE_MHE["hartley"]
    for native, mhe in ((built, "b1_hartley_inmhe_gn"), ({**built, "gn": None}, reference),
                        ({**built, "cpp_tree_digest": "another"}, reference),
                        ({**built, "gn": {"missing": "x"}}, reference)):
        monkeypatch.setattr(train.provenance, "native_build", lambda native=native: native)
        assert train.default_estimators("hartley") == [train.TRAINED["hartley"], mhe]


def _jax_problem(log: object):
    truth, R_t, v_b = _truth(log)
    M = log.inputs.y.shape[1]
    s = from_inputs(log.inputs)
    x0, P0 = jhm.from_numpy(log.x0, M), jnp.asarray(log.P0)
    jt = jl.Truth(jnp.asarray(R_t), jnp.asarray(v_b), jnp.asarray(truth.velocity_kernel))
    rows = _rows(log.inputs.steps)

    def residual(theta: jnp.ndarray, log_s0: jnp.ndarray = 0.0, checkpoint: bool = False) -> jnp.ndarray:
        out = jinekf.run(theta, s, x0, P0, RECENTRE_RADIUS_M, log_s0, checkpoint)
        return jl.residuals(out.x.v, out.x.R, jt, rows, DT, SIGMA_V, SIGMA_T)

    return residual, jt, rows


def test_the_loss_is_flat_along_the_common_scale_and_its_gradient_is_central_differences():
    log = _log(300, 1)
    residual, jt, rows = _jax_problem(log)
    theta = params.theta_from_noise("hartley", log.imu, log.slip, log.kinematics)

    def loss(th: jnp.ndarray, s0: jnp.ndarray = 0.0) -> jnp.ndarray:
        r = residual(th, s0)
        return 0.5 * jnp.mean(r * r)

    g = np.asarray(jax.grad(loss)(jnp.asarray(theta)))
    remat = np.asarray(jax.grad(lambda th: 0.5 * jnp.mean(residual(th, 0.0, True) ** 2))(jnp.asarray(theta)))
    # the checkpointed scan: the same derivative, to the rounding of XLA's code for the host's vector units (1.2e-14 of
    # the largest entry on the i7-14700K, AVX2; within 1e-14 on an AVX-512 Xeon)
    assert np.max(np.abs(remat - g)) <= 1e-13 * np.max(np.abs(g))
    # the two routes the derivative takes: J^T r / m of the forward Jacobian (LM) and the reverse gradient (gradients)
    r = np.asarray(residual(jnp.asarray(theta)))
    J = np.asarray(jax.jacfwd(residual)(jnp.asarray(theta)))
    assert np.max(np.abs(J.T @ r / len(r) - g)) < 1e-12 * np.max(np.abs(g))
    common = float(jax.jvp(lambda c: loss(jnp.asarray(theta) + c, c), (0.0,), (1.0,))[1])
    assert abs(common) < 1e-10 * np.max(np.abs(g)), (common, np.max(np.abs(g)))

    def numpy_loss(th: np.ndarray) -> np.ndarray:
        v, R = _numpy_run(log, th)
        res = np.asarray(jl.residuals(jnp.asarray(v), jnp.asarray(R), jt, rows, DT, SIGMA_V, SIGMA_T))
        return np.array([0.5 * np.mean(res * res)])

    # the gradient as one vector, against its largest entry: the loss divides errors of centimetres per second by the
    # truth's 7 mm/s while the velocities that round are half a metre per second, so the differences' floor (near
    # 3e-10 here at every parameter, falling as the step grows until the truncation takes over) lies above
    # c eps |L| / h, and a parameter whose entry is 1e-6 of the largest (sigma2_bw) is resolved only to that floor;
    # its state derivative is checked alone in test_jax_filters.py, and the loss is a fixed function of the states
    value = numpy_loss(theta)
    fd = np.array([differences.derivative(numpy_loss, theta, i)[0] for i in range(len(theta))])
    err, bound = differences.check(g, fd, value, 1e-7)
    assert err <= bound, (dict(zip(params.NAMES["hartley"], g - fd)), err, bound)


@pytest.mark.slow
def test_lm_finds_the_noise_a_log_was_drawn_with():
    """
    On the error of the velocity at each sample, whose expected minimum is the noise the log was drawn with (the filter
    of the model's own noise is its least-squares estimate at each sample), Levenberg-Marquardt finds the accelerometer
    and the slip from 500 and 10 times off. The scoring's band-limited velocity is not such a criterion: a centred
    combination of a causal filter's estimates, whose errors are correlated in time, it prefers a wider band (e^2.5
    times the accelerometer and the slip on this log), and the training on it finds what lowers that score.
    """
    log = make_hartley(steps=3000, seed=2, pattern="trot", phase=50, imu=B1_IMU, slip=B1_SLIP)  # the model exact
    M = log.inputs.y.shape[1]
    s = from_inputs(log.inputs)
    x0, P0 = jhm.from_numpy(log.x0, M), jnp.asarray(log.P0)
    v_true = jnp.asarray(np.stack([x.v for x in log.truth]))
    rows = _rows(log.inputs.steps).velocity

    def residual(theta: jnp.ndarray) -> jnp.ndarray:
        out = jinekf.run(theta, s, x0, P0, RECENTRE_RADIUS_M)
        return ((out.x.v[rows] - v_true[rows]) / SIGMA_V).reshape(-1)

    truth_theta = params.theta_from_noise("hartley", log.imu, log.slip, log.kinematics)
    # the IMU and the slip trained, the gyro's and the biases' random walks among them (directions the velocity
    # hardly sees, which the trust region keeps from setting the step); the kinematics held at their (virtual) truth
    # pin the scale
    trained = [0, 1, 2, 3, 4, 5, 6]
    start = truth_theta.copy()
    start[[1, 2, 3]] -= np.log(500.0)  # the accelerometer at rest
    start[0] -= np.log(2.0)
    start[4] += np.log(5.0)
    start[6] += np.log(10.0)
    par = jl.parameterization(start, trained)
    f = jax.jit(lambda phi: residual(par.theta(phi)))
    J = jax.jit(jax.jacfwd(lambda phi: residual(par.theta(phi))))
    hist = optimize.lm(lambda phi: (np.asarray(f(phi)), np.asarray(J(phi))), lambda phi: np.asarray(f(phi)),
                       np.zeros(len(trained)), par.basis, max_iterations=30)
    found = np.asarray(par.theta(jnp.asarray(hist.phi[-1])))
    assert hist.loss[-1] < 0.2 * hist.loss[0], hist.loss
    for i in (1, 2, 3, 6):  # within a factor 1.5 of the truth
        assert abs(found[i] - truth_theta[i]) < np.log(1.5), (params.NAMES["hartley"][i], found[i] - truth_theta[i])


def _train_script() -> object:
    spec = importlib.util.spec_from_file_location("train_script", REPO_ROOT / "scripts" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.b1
@pytest.mark.slow
def test_b1_the_gradient_before_the_tuning_is_central_differences():
    """
    On B1 at the noise before the tuning, the start of scripts/train.py, the gradient of the loss over the first 20 s
    of the training part through the JAX twin equals central differences of the numpy filter's loss on the same rows.
    """
    train = _train_script()
    ctx = train.context(train.TRAINED["hartley"])
    theta = params.theta_from_noise("hartley", *train.pretuning(ctx))
    twin = train.jax_problem(ctx, (train.TRAIN_S[0], train.TRAIN_S[0] + 20.0))
    g = np.asarray(jax.grad(lambda th: 0.5 * jnp.mean(twin.residual(th) ** 2))(jnp.asarray(theta)))

    def numpy_loss(th: np.ndarray) -> np.ndarray:
        run, _ = train.run_with(ctx, *params.noise_values("hartley", th, ctx.values.slip), twin.stop - 1)
        r = np.asarray(twin.residual_of(run.v, run.R))
        return np.array([0.5 * np.mean(r * r)])

    value = numpy_loss(theta)
    assert abs(value[0] - 0.5 * float(jnp.mean(twin.residual(jnp.asarray(theta)) ** 2))) < 1e-9 * value[0]
    fd = np.array([differences.derivative(numpy_loss, theta, i)[0] for i in range(len(theta))])
    err, bound = differences.check(g, fd, value, 1e-7)
    assert err <= bound, (dict(zip(params.NAMES["hartley"], g - fd)), err, bound)


# Hartley's noise as an earlier calibration on B1 found it, all eleven log-variances fitted from the noise before the
# tuning; variances in the order of params.NAMES
CALIBRATED = (3.682e-06, 4.543e-04, 1.025e-02, 7.664e-03, 8.959e-14, 6.010e-10, 5.831e-05, 1.388e-05, 4.930e-06,
              1.865e-10, 1.319e-11)
INMHE_SPAN = (17.405, 27.405)  # the first 10 s of the training part
_INMHE_WORKER = {}  # each worker process's context, built once


def _inmhe_loss(theta: np.ndarray) -> float:
    """
    The training's loss over INMHE_SPAN of the numpy invariant MHE (N = 10, the reference Gauss-Newton) with the
    noise, scored by the JAX twin's residuals.
    """
    if not _INMHE_WORKER:
        train = _train_script()
        _INMHE_WORKER["train"] = train
        _INMHE_WORKER["mhe"] = train.context("b1_hartley_inmhe_reference_gn")
        _INMHE_WORKER["twin"] = train.jax_problem(train.context(train.TRAINED["hartley"]), INMHE_SPAN)
    w = _INMHE_WORKER
    noise = params.noise_values("hartley", np.asarray(theta), w["mhe"].values.slip)
    run, _ = w["train"].run_with(w["mhe"], *noise, w["twin"].stop - 1)
    r = np.asarray(w["twin"].residual_of(run.v, run.R))
    return 0.5 * float(np.mean(r * r))


@pytest.mark.b1
@pytest.mark.slow
def test_b1_the_mhe_twin_is_the_numpy_mhe():
    """
    Over the first 10 s of B1's training part, at an earlier calibration's noise, the MHE twin (scripts/train.py
    mhe_run: N, the policy and the radius of the invariant MHE's estimator file) gives the numpy invariant MHE's
    newest velocity and attitude at every sample (the reference Gauss-Newton), and every window ends at its fixed point.
    """
    from legged_estimation.differentiable import mhe

    train = _train_script()
    run = train.mhe_run("hartley", INMHE_SPAN)
    theta = np.log(np.asarray(CALIBRATED))
    out = mhe.run("hartley", theta, run.steps, run.x0, run.P0, run.horizon, run.policy, route="implicit",
                  radius=run.radius)
    ctx = train.context("b1_hartley_inmhe_reference_gn")
    numpy_run, _ = train.run_with(ctx, *params.noise_values("hartley", theta, ctx.values.slip), len(run.steps.dt) +
                                  ctx.k0 - 1)
    assert np.max(np.abs(np.asarray(out.x.v) - numpy_run.v)) < 1e-9
    assert np.max(np.abs(np.asarray(out.x.R) - numpy_run.R)) < 1e-9
    assert np.max(out.residual_step) < run.policy.floor


@pytest.mark.b1
@pytest.mark.slow
def test_b1_the_inmhe_loss_has_the_inekf_gradient():
    """
    The training's loss through the invariant MHE (N = 10) over the first 10 s of the training part, at the noise before
    the tuning and at an earlier calibration's noise: its gradient by the implicit route through the MHE twin
    (differentiable/parallel.py mhe_columns) is central differences of the numpy MHE's loss (the reference
    Gauss-Newton), and it has the invariant EKF twin's gradient: at the start the two point the same way (cosine 0.99)
    and agree to 5% of the largest entry; at the calibrated noise they differ by less than 1% of the start's largest
    entry.
    """
    import concurrent.futures
    import multiprocessing

    train = _train_script()
    ctx = train.context(train.TRAINED["hartley"])
    twin = train.jax_problem(ctx, INMHE_SPAN)
    run = train.mhe_run("hartley", INMHE_SPAN)
    points = {"pretuning": params.theta_from_noise("hartley", *train.pretuning(ctx)),
              "calibrated": np.log(np.asarray(CALIBRATED))}
    h = 2 * differences.STEP
    wanted = []
    for theta in points.values():
        wanted.append(theta)
        for i in range(len(theta)):
            for step in (h / 2, h):
                e = np.zeros_like(theta)
                e[i] = step
                wanted += [theta + e, theta - e]
    with concurrent.futures.ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
        values = list(pool.map(_inmhe_loss, wanted))
    table = {x.tobytes(): v for x, v in zip(wanted, values, strict=True)}
    found = {}
    for name, theta in points.items():
        g_ekf = np.asarray(jax.grad(lambda th: 0.5 * jnp.mean(twin.residual(th) ** 2))(jnp.asarray(theta)))
        g_fd = np.array([differences.derivative(lambda th: np.array([table[th.tobytes()]]), theta, i, h)[0]
                         for i in range(len(theta))])
        r, T, unsettled = parallel.mhe_columns(run, theta, np.eye(len(theta)))
        g_mhe = T @ r / len(r)
        assert unsettled == 0, (name, unsettled)
        assert abs(0.5 * float(np.mean(r * r)) - table[theta.tobytes()]) < 1e-9 * table[theta.tobytes()], name
        err, bound = differences.check(g_mhe, g_fd, np.array([table[theta.tobytes()]]), 1e-4, h)
        assert err <= bound, (name, dict(zip(params.NAMES["hartley"], g_mhe - g_fd)), err, bound)
        found[name] = {"loss_mhe": table[theta.tobytes()],
                       "loss_ekf": 0.5 * float(jnp.mean(twin.residual(jnp.asarray(theta)) ** 2)),
                       "cos": float(g_mhe @ g_ekf / np.linalg.norm(g_mhe) / np.linalg.norm(g_ekf)),
                       "max_diff": float(np.max(np.abs(g_mhe - g_ekf))), "max_ekf": float(np.max(np.abs(g_ekf))),
                       "ift_against_differences": err / float(np.max(np.abs(g_fd))),
                       "g_ekf": g_ekf.tolist(), "g_mhe": g_mhe.tolist(), "g_fd": g_fd.tolist()}
    start = found["pretuning"]
    assert start["cos"] >= 0.99 and start["max_diff"] <= 0.05 * start["max_ekf"], start
    assert found["calibrated"]["max_diff"] <= 0.01 * start["max_ekf"], found["calibrated"]


def _dies(*_args: object) -> None:
    import os

    os._exit(3)


def test_a_worker_that_dies_is_reported_not_waited_for():
    """
    A worker that dies ends the call with its exit code (differentiable/parallel.py JacobianPool._receive), where a
    plain recv could wait for ever on the end of the pipe that spawn keeps in this process until the worker takes it.
    """
    with parallel.JacobianPool(_dies, (), 2, 1) as pool, pytest.raises(RuntimeError, match="died, exit code 3"):
        pool(np.zeros(2))


@pytest.mark.slow
def test_the_mhe_jacobian_over_processes_is_one_process_s():
    """
    The MHE twin's Jacobian whose directions two worker processes carry (differentiable/parallel.py MhePool; three and
    two of five) is the one a single process computes, its residual and its windows not at a fixed point the same, at
    two points in turn, on a synthetic log.
    """
    from legged_estimation.inference.policies import Converged

    log = _log(80, 3)
    truth, R_t, v_b = _truth(log)
    M = log.inputs.y.shape[1]
    run = parallel.MheRun("hartley", parallel.numpy_tree(from_inputs(log.inputs)),
                          parallel.numpy_tree(jhm.from_numpy(log.x0, M)), np.asarray(log.P0), 5,
                          Converged(1e-10, 1e-6, 20, True, 1e-3), RECENTRE_RADIUS_M,
                          jl.Truth(R_t, v_b, truth.velocity_kernel), _rows(log.inputs.steps, 20), DT, SIGMA_V, SIGMA_T)
    theta = params.theta_from_noise("hartley", log.imu, log.slip, log.kinematics)
    directions = np.eye(len(theta))[[0, 1, 4, 6, 9]]
    points = [theta, theta + 0.2 * np.cos(np.arange(len(theta)))]
    with parallel.MhePool(run, directions, 2) as pool:
        found = [(*pool(t), pool.unsettled) for t in points]
    assert [len(c) for c in pool.split] == [3, 2]
    for t, (r, J, unsettled) in zip(points, found, strict=True):
        r_ref, T_ref, unsettled_ref = parallel.mhe_columns(run, t, directions)
        assert np.max(np.abs(r - r_ref)) <= 1e-14 * np.max(np.abs(r_ref))
        assert np.max(np.abs(J - T_ref.T)) <= 1e-12 * np.max(np.abs(T_ref)), np.max(np.abs(J - T_ref.T))
        assert unsettled == unsettled_ref


@pytest.mark.slow
def test_the_jacobian_over_processes_is_one_process_s():
    """
    The Jacobian whose columns three worker processes compute (differentiable/parallel.py; four, three and three of the
    ten) is jax.jacfwd's in this process, and its residual the residual, to rounding, at two points in turn.
    """
    log = _log(300, 1)
    truth, R_t, v_b = _truth(log)
    M = log.inputs.y.shape[1]
    run = parallel.HartleyRun(parallel.numpy_tree(from_inputs(log.inputs)),
                              parallel.numpy_tree(jhm.from_numpy(log.x0, M)), np.asarray(log.P0), RECENTRE_RADIUS_M,
                              jl.Truth(R_t, v_b, truth.velocity_kernel), _rows(log.inputs.steps), DT, SIGMA_V,
                              SIGMA_T)
    par = jl.parameterization(params.theta_from_noise("hartley", log.imu, log.slip, log.kinematics), gauge=True)
    f = parallel.hartley_residual(run, par)
    forward, jacobian = jax.jit(f), jax.jit(jax.jacfwd(f))  # compiled whole, as the workers' (not op by op)
    points = [0.3 * np.cos(np.arange(10.0)), np.zeros(10)]
    with parallel.JacobianPool(parallel.hartley_residual, (run, par), 10, 3) as pool:
        found = [pool(phi) for phi in points]
    assert [len(c) for c in pool.split] == [4, 3, 3]
    for phi, (r, J) in zip(points, found, strict=True):
        r_ref = np.asarray(forward(jnp.asarray(phi)))
        J_ref = np.asarray(jacobian(jnp.asarray(phi)))
        assert np.max(np.abs(r - r_ref)) <= 1e-14 * np.max(np.abs(r_ref))
        assert np.max(np.abs(J - J_ref)) <= 1e-12 * np.max(np.abs(J_ref)), np.max(np.abs(J - J_ref))


@pytest.mark.b1
@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_b1_the_workers_residual_is_the_twins(family):
    """
    On B1, the residual the workers build from the twin's arrays (differentiable/parallel.py) is the twin's
    (scripts/train.py), which gives LM its trial steps, for each model: over the first 2 s of the training part, at the
    bad start trust_imu and away from it, in the directions the fit trains (Bloesch's swing held).
    """
    train = _train_script()
    ctx = train.context(train.TRAINED[family])
    twin = train.jax_problem(ctx, (train.TRAIN_S[0], train.TRAIN_S[0] + 2.0))
    trained = [i for i, name in enumerate(params.NAMES[family]) if name not in train.FIXED[family]]
    theta = params.theta_from_noise(family, *train.named_noise(ctx, "trust_imu"))
    par = jl.parameterization(theta, trained, gauge=True)
    recipe = parallel.hartley_residual if family == "hartley" else parallel.bloesch_residual
    f = recipe(twin.arrays, par)
    q = par.basis.shape[1]
    for phi in (np.zeros(q), 0.5 * np.sin(np.arange(float(q)))):
        r = np.asarray(f(jnp.asarray(phi)))
        r_twin = np.asarray(twin.residual(par.theta(jnp.asarray(phi))))
        assert np.max(np.abs(r - r_twin)) <= 1e-14 * np.max(np.abs(r_twin))


@pytest.mark.g1
@pytest.mark.parametrize("family", ["hartley", "bloesch"])
def test_g1_the_workers_residual_over_takes_is_the_pools(family):
    """
    On two of the G1's mocap takes, the residual the workers build from the pool's arrays (differentiable/parallel.py
    pool_residual) is the pooled twin's (scripts/train.py takes_problem), at B1's calibrated noise and away from it, in
    the directions the takes' fit trains; and each take's rows are those its score reads.
    """
    train = _train_script()
    problem = train.takes_problem(family, ["g1_hist25_take2", "g1_hist25_take3"])
    b1 = train.load_estimation("b1", family)
    trained = [i for i, name in enumerate(params.NAMES[family]) if name not in train.TAKES_FIXED[family]]
    par = jl.parameterization(params.theta_from_noise(family, b1.imu, b1.slip, b1.kinematics), trained, gauge=True)
    f = jax.jit(parallel.pool_residual(problem.arrays, par))
    q = par.basis.shape[1]
    for phi in (np.zeros(q), 0.3 * np.sin(np.arange(float(q)))):
        r = np.asarray(f(jnp.asarray(phi)))
        r_pool = np.asarray(problem.residual(par.theta(jnp.asarray(phi))))
        assert np.max(np.abs(r - r_pool)) <= 1e-14 * np.max(np.abs(r_pool))
    for rows, n in zip(problem.rows, problem.arrays.pool.lengths, strict=True):
        assert rows.tilt.tolist() == list(range(n)) and 0 < rows.velocity[0] and rows.velocity[-1] < n - 1


def test_lm_rejects_non_finite_jacobian_and_scale_by_nees_checks_bracket():
    def bad_start(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.ones(2), np.array([[np.nan, 0.0], [0.0, 1.0]])

    with pytest.raises(ValueError, match="finite"):
        optimize.lm(bad_start, lambda phi: np.ones(2), np.zeros(2), np.eye(2))

    def bad_trial(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = phi - np.array([1.0, 1.0])
        J = np.eye(2) if np.linalg.norm(phi) < 0.5 else np.full((2, 2), np.nan)
        return r, J

    hist = optimize.lm(bad_trial, lambda phi: phi - 1.0, np.zeros(2), np.eye(2), max_iterations=10,
                       trial_jacobian=True)
    assert np.all(np.isfinite(hist.phi[-1])) and hist.loss[-1] < hist.loss[0]

    with pytest.raises(ValueError, match="outside"):
        jl.scale_by_nees(np.zeros((10, 3)), np.broadcast_to(np.eye(3), (10, 3, 3)), np.eye(3), 3)


def test_train_export_replaces_multiline_comment_block_without_duplicate_keys(tmp_path, monkeypatch):
    import json

    import yaml

    from legged_estimation import paths

    train = _train_script()
    robots = tmp_path / "robots"
    (robots / "b1").mkdir(parents=True)
    original = (
        "noise:\n"
        "  # First comment line about hartley\n"
        "  # Second comment line about hartley\n"
        "  hartley:\n"
        "    imu:\n"
        "      sigma2_a: [1.0, 1.0, 1.0]\n"
        "      sigma2_w: 1.0\n"
        "      sigma2_bw: 1.0\n"
        "      sigma2_ba: 1.0\n"
        "    slip:\n"
        "      stance: [1.0, 1.0, 1.0]\n"
        "    kinematics:\n"
        "      sigma2_q: 1.0\n"
        "      sigma2_kin: [1.0, 1.0, 1.0]\n"
        "  bloesch:\n"
        "    imu:\n"
        "      sigma2_a: [2.0, 2.0, 2.0]\n"
    )
    (robots / "b1" / "estimation.yaml").write_text(original)
    monkeypatch.setattr(paths, "ROBOTS", robots)
    noise = {"imu": {"sigma2_a": [3.0, 3.0, 3.0], "sigma2_w": 3.0, "sigma2_bw": 3.0, "sigma2_ba": 3.0},
             "slip": {"stance": [3.0, 3.0, 3.0], "swing": [1.0, 1.0, 1.0]},
             "kinematics": {"sigma2_q": 3.0, "sigma2_kin": [3.0, 3.0, 3.0]}}
    ev_new = tmp_path / "new"
    ev_old = tmp_path / "old"
    ev_new.mkdir()
    ev_old.mkdir()
    (ev_new / "evaluation.json").write_text(json.dumps({
        "family": "hartley", "source": "20260101T000000Z-fit_test", "scale": 1.0, "noise": noise,
        "estimators": {"b1_hartley_inekf": {"parts": {"held_out": {"vel_rmse_cm_s": 4.0}}}}}))
    (ev_old / "evaluation.json").write_text(json.dumps({
        "family": "hartley", "source": "tuned", "scale": None, "noise": noise,
        "estimators": {"b1_hartley_inekf": {"parts": {"held_out": {"vel_rmse_cm_s": 5.0}}}}}))
    out = train.export(ev_new, ev_old, robot="b1")
    text = out.read_text()
    assert text.count("  hartley:") == 1 and text.count("  bloesch:") == 1
    parsed = yaml.safe_load(text)
    assert parsed["noise"]["hartley"]["imu"]["sigma2_w"] == 3.0
    assert parsed["noise"]["bloesch"]["imu"]["sigma2_a"] == [2.0, 2.0, 2.0]
