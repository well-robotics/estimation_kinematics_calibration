r"""
Calibrates the noise of each model on B1 against the motion capture, its EKF and its MHE by the derivatives of their
JAX twins (differentiable/; the MHE's by the implicit function theorem at each window's solution), and scores the noise
found with the package's estimators:

    python scripts/train.py fit --family hartley|bloesch [--start pretuning|trust_imu]   LM on the EKF twin
    python scripts/train.py fit-mhe --family hartley [--start trust_imu] [--workers 3]  LM on the MHE twin, by IFT
    python scripts/train.py gradients --family hartley <fit directories>     the EKF twin's gradient and the MHE's
    python scripts/train.py evaluate pretuning|tuned|trust_imu|<a fit's result directory> [--family ...]
    python scripts/train.py export <an evaluation's result directory> <hand-tuned evaluation>
    python scripts/train.py report <result directories> --out <bundle.json>   the tables of the results page
    python scripts/train.py fit-takes --family hartley|bloesch      LM on the G1's training takes, from B1's noise
    python scripts/train.py evaluate-takes b1|<a takes fit's result directory> --family ...   every G1 take scored
    python scripts/train.py export-takes <its evaluation> <B1's noise's evaluation>   into robots/g1_29dof/

The loss (differentiable/loss.py) is the scored errors over the training part of the trot, [17.405, 100) s: the body
velocity in the truth's band over the truth's 7 mm/s and the tilt less its first second's mean over its 0.1 deg, L = 1/2
mean |r|^2. The run starts where every run starts (the end of the start-up still window, 3 s), so that the noise trained
is the noise of a run; the rest of the trot, [100, 176) s, is held out. The log-variances, Hartley's eleven and
Bloesch's thirteen (its swing density held: FIXED), move in the directions orthogonal to their common scale, which the
means do not see when the prior scales with them; the scale is set afterwards so that the velocity NEES over the
training part is its dimension (loss.scale_by_nees, the scored NEES), on every log-variance, Bloesch's swing's too.
Log-variances held (--hold) keep their start, and the others move orthogonally to their own common scale: the biases'
random walks lie in directions the loss hardly sees, where a variance free to move falls towards zero, and once there no
longer changes the loss (the Jacobian's smallest singular values, 1e-3 of its largest).

The noise before the hand tuning (robots/b1/estimation.yaml hand_tuned), the start: the accelerometer's and the gyro's
densities at rest (the still window's variance times dt; estimation.yaml records the rest accelerometer as 200-900 times
below the tuned and the rest gyro as 5.6e-7), the gyro bias and the encoder before steps 14 and 03 (1e-9, 1e-6), the
accelerometer bias at its prior (1e-6, not identifiable in the log), and the slip and the kinematic-model noise at ten
times the tuned values (no earlier value of theirs is recorded here). --start trust_imu starts instead from a tuning
that trusts the IMU and not the legs (TRUST_IMU), 8.6 times worse.

results/training/<commit12>/<UTC>-<tag>/ holds history.json (every accepted iterate: its log-variances, loss and time,
and the checks at the start: the derivative along the common scale, with the prior and without, and the Jacobian's
singular values), or evaluation.json (the scored numbers per estimator, the velocity and tilt RMSE of the training and
the held-out part, the noise and its scale) with errors.npz (each run's errors every 10th row), and provenance.json.
XLA's compiled code is kept in build/jax-cache/ (JAX_COMPILATION_CACHE_DIR, which the Jacobian's workers inherit), so
that a run after the first does not compile again.

The G1's noise is calibrated on its mocap takes (configs/g1_takes.yaml), all its training takes at once
(differentiable/takes.py), from B1's calibrated noise with the biases' walks held there (TAKES_FIXED): each take's run
from its own start and prior, its loss over the rows its score reads (take_rows), each take's residuals over their own
rms at the start, so that every take counts alike and none the filter handles badly sets the noise for the rest; it is
adopted only if, against B1's noise, the held-out takes' skill is scored better, their stance no worse, and the height
drifts on the long logs without a truth (DRIFT_LOGS) no larger (export_takes).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import multiprocessing
import os
import sys
import textwrap
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

from legged_estimation import provenance
from legged_estimation.data.dataset import EstimationValues, load_dataset_spec, load_estimation
from legged_estimation.data.dataset import steps as to_steps
from legged_estimation.data.log import Recording
from legged_estimation.evaluation import metrics
from legged_estimation.lie import so3
from legged_estimation.models.sensors import ImuNoise, Inputs, KinematicNoise, SlipNoise
from legged_estimation.paths import BUILD, CONFIGS
from legged_estimation.pipeline import (RunConfig, build_estimator, build_inputs, initial_estimate, load_policy,
                                        load_recording, load_run, run_estimator, run_values, score, start_transform)

DATASET = "b1"
TRAIN_S = (17.405, 100.0)  # the trot from its start to 100 s
HELD_OUT_S = (100.0, 176.0)  # the rest of the trot
FAMILIES = ("hartley", "bloesch")
TRAINED = {"hartley": "b1_hartley_inekf", "bloesch": "b1_bloesch_ekf"}  # the runs whose filters are trained
MHE = {"hartley": "b1_hartley_inmhe_gn", "bloesch": "b1_bloesch_mhe_gn"}  # each model's MHE on the custom kernel
ESTIMATORS = {f: (TRAINED[f], MHE[f]) for f in FAMILIES}  # evaluate's default: the model's filter and its MHE
# the MHE N = 10 on the reference Gauss-Newton, in the custom kernel's place where its _gn is not built from this tree
REFERENCE_MHE = {"hartley": "b1_hartley_inmhe_reference_gn", "bloesch": "b1_bloesch_mhe_reference_gn"}
FIXED = {"hartley": (), "bloesch": ("swing_x", "swing_y", "swing_z")}  # held at the start whatever --hold says
BEFORE_STEP_14 = 1.0e-9  # the gyro bias's random walk, rad^2/s^3
BEFORE_STEP_03 = 1.0e-6  # the encoder's noise, rad^2 (1e-3 rad)
UNRECORDED = 10.0  # the slip and the kinematic-model noise: this many times the tuned values
# A tuning by someone who takes the IMU for a precision instrument and the legs for bouncing, slipping guesses: the
# IMU's densities and the biases' walks far below the tuned values, the slip, the encoder and the kinematic model far
# above; the training part's velocity RMSE is 97 cm/s, 8.6 times the pre-tuning start's 11.3.
TRUST_IMU = {"sigma2_w": 1.0e-9, "sigma2_a": (1.0e-6, 1.0e-6, 1.0e-6), "sigma2_bw": 1.0e-14, "sigma2_ba": 1.0e-10,
             "slip": 1.0e-1, "sigma2_q": 1.0e-3, "sigma2_kin": (1.0e-2, 1.0e-2, 1.0e-2)}
GUESSES = {"trust_imu": TRUST_IMU}  # the bad tunings by name
NAMED = ("pretuning", "tuned", *GUESSES)  # the noise a fit starts from, or an evaluation scores, by name
# LM's Jacobian's worker processes by default, two of its ten directions each: 8.5 s a Jacobian against 25 s in one
# process, and ten workers no faster
WORKERS = 5
# the MHE twin's Jacobian's worker processes by default (differentiable/parallel.py MhePool): one carries every
# direction, as its tangents are vectorized and cost little beside the run's own (on B1, 47.5 ms a step with Hartley's
# ten directions against 43.9 with one, Bloesch's 23.4 with twelve against 20.4), and each holds 3.7 to 5.3 GB
MHE_WORKERS = 1
# LM stops once its loss is above 1 - 5e-4 times its loss three steps before: from the noise before the tuning its
# scores no longer move at their printed digits after the fifteenth step, and this stops it at the twenty-second
STALL = (3, 5e-4)
# LM's steps at most: from trust_imu the EKF twin's loss of Bloesch rests near 6.29 from the 19th step to the 32nd
# before it falls to 5.14 by the 38th
ITERATIONS = 60
SERIES_EVERY = 10  # the rows kept of each run's errors
G1_ROBOT = "g1_29dof"  # the robot the G1's takes calibrate; the 23-DoF's estimation.yaml takes its noise (same_as)
FILTERS = {"hartley": "hartley_inekf", "bloesch": "bloesch_ekf"}  # each model's filter, configs/estimators/
# held at B1's calibration on the takes: the biases' walks, which seconds-long takes do not resolve, and Bloesch's swing
TAKES_FIXED = {"hartley": ("sigma2_bw", "sigma2_ba"),
               "bloesch": ("sigma2_bw", "sigma2_ba", "swing_x", "swing_y", "swing_z")}
DRIFT_LOGS = ("g1_walk", "g1_run")  # the G1's long logs without a truth, whose height drift the adoption reads


class Context(NamedTuple):
    """
    A run's recording, inputs, values and prior.
    """

    config: RunConfig
    recording: Recording
    inputs: Inputs
    values: EstimationValues
    k0: int
    x0: object
    P0: np.ndarray


def context(name: str) -> Context:
    """
    Reads a run of configs/runs.yaml and what it starts from: its recording, its inputs on the contact front end, its
    prior, and as its noise values the hand-tuned ones (robots/<robot>/estimation.yaml hand_tuned), which the starts
    derive from (named_noise) whatever the calibration exports.
    """
    config = load_run(name)
    recording = load_recording(config.dataset, config.robot, config.robot_settings)
    _, inputs = build_inputs(recording)
    values = run_values(replace(config, noise="hand_tuned"))
    k0, x0, P0 = initial_estimate(config, recording, inputs, values)
    return Context(config, recording, inputs, values, k0, x0, P0)


def pretuning(ctx: Context) -> tuple[ImuNoise, SlipNoise, KinematicNoise]:
    """
    Returns the noise before the tuning (the module's docstring).
    """
    dt = ctx.recording.sensors.dt
    a, b = (to_steps(t, dt, "still_window_s") for t in ctx.recording.spec.still_window_s)
    acc = np.var(ctx.inputs.a[a:b], axis=0) * dt
    gyro = float(np.mean(np.var(ctx.inputs.w[a:b], axis=0)) * dt)
    v = ctx.values
    imu = ImuNoise(acc, gyro, v.imu.sigma2_ba, BEFORE_STEP_14)
    return (imu, SlipNoise(UNRECORDED * v.slip.stance, v.slip.swing),
            KinematicNoise(BEFORE_STEP_03, UNRECORDED * v.kinematics.sigma2_kin))


def named_noise(ctx: Context, name: str) -> tuple[ImuNoise, SlipNoise, KinematicNoise]:
    """
    Returns the noise before the tuning (pretuning), the hand tuning (tuned, the context's) or a tuning that trusts the
    IMU and not the legs (trust_imu, TRUST_IMU); the swing's slip, Bloesch's only, kept.
    """
    if name == "pretuning":
        return pretuning(ctx)
    if name == "tuned":
        return ctx.values.imu, ctx.values.slip, ctx.values.kinematics
    if name in GUESSES:
        u = GUESSES[name]
        return (ImuNoise(np.asarray(u["sigma2_a"]), u["sigma2_w"], u["sigma2_ba"], u["sigma2_bw"]),
                SlipNoise(np.full(3, u["slip"]), ctx.values.slip.swing),
                KinematicNoise(u["sigma2_q"], np.asarray(u["sigma2_kin"])))
    raise ValueError(f"unknown noise {name!r}: one of {NAMED}")


def rows_in(k0: int, dt: float, span_s: tuple[float, float], n: int) -> np.ndarray:
    """
    Returns the rows j of a run of n rows from k0 whose sample k0 + j lies in the span, s.
    """
    a, b = (to_steps(t, dt, "span") for t in span_s)
    j = np.arange(n)
    return j[(j + k0 >= a) & (j + k0 < b)]


def jsonable(x: object) -> object:
    """
    Returns a numpy value as JSON's.
    """
    return np.asarray(x).tolist()


class Twin(NamedTuple):
    """
    The JAX twin's training problem over a span: the run long enough for the truth's kernel at the span's end.
    """

    residual: Callable  # the log-variances (and the log of the prior's scale) -> r
    errors: Callable  # the log-variances -> (e_v, e_t)
    residual_of: Callable  # any run's (v, R), from k0 to stop - 1 -> r
    stop: int  # one past the run's last sample
    arrays: object  # what the residual reads, in numpy (differentiable/parallel.py's HartleyRun, for its workers)


def family_of(ctx: Context) -> str:
    """
    The model a context's estimator is of.
    """
    return ctx.config.settings["family"]


def jax_problem(ctx: Context, span_s: tuple[float, float]) -> Twin:
    """
    Returns the JAX twin's problem over a span, the filter of the context's model. Hartley's scan is checkpointed: a
    reverse-mode derivative recomputes each step, forward mode is unchanged.
    """
    import jax.numpy as jnp

    from legged_estimation.differentiable import bloesch_ekf as jbekf
    from legged_estimation.differentiable import bloesch_model as jbm
    from legged_estimation.differentiable import hartley_inekf as jinekf
    from legged_estimation.differentiable import hartley_model as jhm
    from legged_estimation.differentiable import loss as jl
    from legged_estimation.differentiable import parallel
    from legged_estimation.differentiable.steps import from_inputs

    rec, dt = ctx.recording, ctx.recording.sensors.dt
    spec = rec.spec.evaluation
    kernel = rec.truth.velocity_kernel
    half = len(kernel) // 2
    stop = to_steps(span_s[1], dt, "span") + half
    n = stop - ctx.k0
    steps = from_inputs(ctx.inputs, ctx.k0, stop)
    sel = rows_in(ctx.k0, dt, span_s, n)
    rows = jl.Rows(sel[(sel >= half) & (sel < n - half)], sel, np.arange(to_steps(spec.tilt_offset_s, dt, "offset")))
    truth = jl.Truth(jnp.asarray(rec.truth.R_WB[ctx.k0:stop]), jnp.asarray(rec.truth.v_b[ctx.k0:stop]),
                     jnp.asarray(kernel))
    hartley = family_of(ctx) == "hartley"
    x0 = jhm.from_numpy(ctx.x0, ctx.inputs.y.shape[1]) if hartley else jbm.from_numpy(ctx.x0)
    P0 = jnp.asarray(ctx.P0)
    radius = ctx.config.settings.get("recentre_radius_m")
    sigma_v, sigma_t = spec.truth_velocity_std_mps, float(np.deg2rad(spec.truth_attitude_std_deg))

    def run(theta: jnp.ndarray, log_s0: jnp.ndarray | float = 0.0) -> tuple[jnp.ndarray, jnp.ndarray]:
        out = jinekf.run(theta, steps, x0, P0, radius, log_s0, True) if hartley else \
            jbekf.run(theta, steps, x0, P0, log_s0)
        return out.x.v, out.x.R

    def residual_of(v: jnp.ndarray, R: jnp.ndarray) -> jnp.ndarray:
        return jl.residuals(jnp.asarray(v), jnp.asarray(R), truth, rows, dt, sigma_v, sigma_t)

    def residual(theta: jnp.ndarray, log_s0: jnp.ndarray | float = 0.0) -> jnp.ndarray:
        return residual_of(*run(theta, log_s0))

    def errors(theta: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        v, R = run(theta)
        return jl.errors(v, R, truth, rows, dt)

    common = (parallel.numpy_tree(truth), rows, dt, sigma_v, sigma_t)
    arrays = parallel.HartleyRun(parallel.numpy_tree(steps), parallel.numpy_tree(x0), np.asarray(P0), radius,
                                 *common) if hartley else \
        parallel.BloeschRun(parallel.numpy_tree(steps), parallel.numpy_tree(x0), np.asarray(P0), *common)
    return Twin(residual, errors, residual_of, stop, arrays)


def rmse_parts(e_v: np.ndarray, e_t: np.ndarray) -> dict:
    """
    Returns the velocity RMSE (norm, cm/s) and the tilt RMSE (per axis, deg) of a segment's errors.
    """
    e_v, e_t = np.asarray(e_v), np.asarray(e_t)
    return {"vel_rmse_cm_s": float(100 * np.sqrt(np.mean(np.sum(e_v * e_v, axis=1)))),
            "tilt_rmse_deg": [float(x) for x in np.rad2deg(np.sqrt(np.mean(e_t * e_t, axis=0)))]}


def default_workers() -> int:
    """
    Returns LM's Jacobian's worker processes by default: WORKERS, fewer on a process with fewer CPUs beside its own,
    none with fewer than two.
    """
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    others = cpus - 1
    return min(WORKERS, others) if others >= 2 else 0


class Trained(NamedTuple):
    """
    LM's fit of a twin (train_twin).
    """

    hist: object  # optimize.History, in the training's coordinates
    par: object  # the parameterization (loss.parameterization)
    thetas: list  # every accepted iterate's log-variances
    best: int  # the iterate of the lowest loss
    checks: dict  # at the start: the loss, its gradient, its derivative along the common scale
    jacobians: dict  # the Jacobian's singular values at the start and at the last iterate
    compile_seconds: object  # the workers' compilation, s (None in this process)


def train_twin(residual: Callable, recipe: Callable, arrays: object, theta0: np.ndarray, trained: list[int],
               iterations: int, workers: int, stall: tuple[int, float] | None) -> Trained:
    """
    Runs LM on a twin's residuals (theta, log_s0) -> r from theta0, in the trained log-variances' directions
    orthogonal to their common scale: its Jacobian split over workers by a recipe of differentiable/parallel.py on the
    twin's arrays, which start compiling before the checks at the start, its trial steps evaluated with their Jacobians
    (optimize.lm trial_jacobian), or with no workers both in this process.
    """
    import jax
    import jax.numpy as jnp

    from legged_estimation.differentiable import loss as jl
    from legged_estimation.differentiable import optimize, parallel

    par = jl.parameterization(theta0, trained, gauge=True)
    q = par.basis.shape[1]
    pool = parallel.JacobianPool(recipe, (arrays, par), q, workers) if workers else None

    def coords(phi: jnp.ndarray) -> jnp.ndarray:
        return residual(par.theta(phi))

    def say(text: str) -> None:
        print(text, flush=True)

    # the checks at the start: the loss along the common scale, the prior with it (zero) and held (the prior's share),
    # from one reverse pass: along the scale the derivative is the gradient's sum, plus log s0's with the prior
    t0 = time.perf_counter()

    def loss_at(theta: jnp.ndarray, log_s0: jnp.ndarray | float) -> jnp.ndarray:
        r = residual(theta, log_s0)
        return 0.5 * jnp.mean(r * r)

    value0, (g0, g_s0) = jax.jit(jax.value_and_grad(loss_at, argnums=(0, 1)))(jnp.asarray(theta0), 0.0)
    held = float(jnp.sum(g0))
    along = held + float(g_s0)
    say(f"start: loss {float(value0):.6g}, along the common scale {along:.2e} (prior with it), {held:.2e} (prior "
        f"held), |gradient| {float(jnp.max(jnp.abs(g0))):.3e} ({time.perf_counter() - t0:.0f} s)")
    checks = {"loss": float(value0), "gradient": [float(x) for x in g0], "along_scale_with_prior": along,
              "along_scale_prior_held": held}
    f = jax.jit(coords)
    if pool is None:
        def twice(phi: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
            r = coords(phi)
            return r, r

        both = jax.jit(jax.jacfwd(twice, has_aux=True))  # J and r from one forward pass

        def r_and_J(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            Jv, r = both(jnp.asarray(phi))
            return np.asarray(r), np.asarray(Jv)
    else:
        r_and_J = pool

    singular = {}  # the Jacobian's singular values at each point evaluated, trial steps among them

    def residual_and_jacobian(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r, J = r_and_J(phi)
        sv = np.linalg.svd(J, compute_uv=False) if np.all(np.isfinite(J)) else np.full(J.shape[1], np.nan)
        singular[np.asarray(phi, dtype=float).tobytes()] = sv
        return r, J

    def trial(phi: np.ndarray) -> np.ndarray:
        return np.asarray(f(jnp.asarray(phi)))

    try:
        hist = optimize.lm(residual_and_jacobian, trial, np.zeros(q), par.basis, max_iterations=iterations,
                           tolerance=1e-6, log=say, stall=stall, trial_jacobian=pool is not None)
        compile_seconds = pool.ready() if pool is not None else None
    finally:
        if pool is not None:
            pool.close()
    jacobians = {}
    if singular:  # at LM's start and at its last iterate, never at a refused trial step
        jacobians = {"start": next(iter(singular.values())),
                     "end": singular.get(np.asarray(hist.phi[-1], dtype=float).tobytes())}
        jacobians = {k: v for k, v in jacobians.items() if v is not None}
    thetas = [np.asarray(par.theta(jnp.asarray(phi))) for phi in hist.phi]
    return Trained(hist, par, thetas, int(np.argmin(hist.loss)), checks, jacobians, compile_seconds)


def fit(iterations: int, start: str, hold: list[str], workers: int | None = None,
        stall: tuple[int, float] | None = STALL, family: str = "hartley") -> Path:
    """
    Trains a model's filter's log-variances from a start by LM on its EKF twin and writes its history. LM's radius grows
    to 2 at most, and it stops once its loss stalls (stall; optimize.lm) or by the tolerance; with workers (default:
    default_workers), its Jacobian is split by its columns over that many processes (differentiable/parallel.py), which
    start compiling before the checks at the start and evaluate its trial steps with their Jacobians (optimize.lm
    trial_jacobian). The model's FIXED log-variances are held with the --hold ones.
    """
    import jax.numpy as jnp

    from legged_estimation.differentiable import parallel, params

    workers = default_workers() if workers is None else workers
    tag = (f"{DATASET}_{family}_fit_lm" + (f"_workers{workers}" if workers else "") + f"_from_{start}"
           + "".join(f"_hold_{name}" for name in hold))
    record = provenance.start("training", tag, config={"method": "lm", "family": family,
                                                        "iterations": iterations, "start": start, "hold": hold,
                                                        "workers": workers, "stall": stall,
                                                        "train_s": TRAIN_S, "trained": TRAINED[family]},
                              argv=sys.argv, dataset=DATASET, robot=load_dataset_spec(DATASET).robot)
    t_start = time.perf_counter()
    ctx = context(TRAINED[family])
    names = params.NAMES[family]
    theta0 = params.theta_from_noise(family, *named_noise(ctx, start))
    unknown = set(hold) - set(names)
    if unknown:
        raise ValueError(f"--hold {sorted(unknown)}: not among {names}")
    trained = [i for i, name in enumerate(names) if name not in hold and name not in FIXED[family]]
    twin = jax_problem(ctx, TRAIN_S)
    recipe = parallel.hartley_residual if family == "hartley" else parallel.bloesch_residual
    done = train_twin(twin.residual, recipe, twin.arrays, theta0, trained, iterations, workers, stall)
    hist, par, thetas, best = done.hist, done.par, done.thetas, done.best
    wall = time.perf_counter() - t_start
    parts = {name: rmse_parts(*twin.errors(jnp.asarray(th))) for name, th in (("start", theta0), ("end", thetas[best]))}
    print(f"training part: {parts}", flush=True)
    print(f"wall-clock time from the fit's start to the optimizer's end: {wall:.0f} s", flush=True)
    out = {"method": "lm", "start": start, "hold": hold, "family": family, "fixed": list(FIXED[family]),
           "workers": workers, "stall": stall, "trial_jacobian": bool(workers),
           "names": list(names),
           "theta0": theta0.tolist(), "basis": par.basis.tolist(), "phi": [p.tolist() for p in hist.phi],
           "theta": [th.tolist() for th in thetas], "loss": hist.loss, "seconds": hist.seconds,
           "evaluations": hist.evaluations, "best": best, "note": hist.note,
           "wall_seconds": wall, "compile_seconds": done.compile_seconds,
           "checks": done.checks, "singular_values": {k: v.tolist() for k, v in done.jacobians.items()},
           "training_part": parts}
    record = provenance.finish(record)
    return provenance.write_result(record, {"history.json": json.dumps(out, indent=1).encode()})


class MheProblem(NamedTuple):
    """
    The training's loss through a model's MHE twin (differentiable/mhe.py): its residuals at log-variances, and their
    Jacobian along the training's coordinates by the implicit function theorem at each window's solution, carried from
    window to window, its directions split over worker processes.
    """

    residual: Callable  # theta -> r
    residual_and_jacobian: Callable  # phi -> (r, J) in the parameterization's coordinates
    unsettled: Callable  # () -> the windows not at a fixed point at the last point evaluated
    close: Callable


def mhe_run(family: str, span_s: tuple[float, float] = TRAIN_S) -> object:
    """
    Returns what the loss through the model's MHE twin reads over a span (differentiable/parallel.py MheRun): its EKF
    twin's steps, prior, truth and rows (jax_problem), with N, the stopping policy and Hartley's radius of the MHE's
    estimator file (MHE), the custom kernel's, which the twin mirrors with the reference Gauss-Newton's arithmetic.
    """
    from legged_estimation.differentiable import parallel

    a = jax_problem(context(TRAINED[family]), span_s).arrays
    settings = load_run(MHE[family]).settings
    return parallel.MheRun(family, a.steps, a.x0, a.P0, int(settings["horizon"]), load_policy(settings["policy"]),
                           float(settings.get("recentre_radius_m", 30.0)), a.truth, a.rows, a.dt, a.sigma_v,
                           a.sigma_t)


def mhe_problem(family: str, par: object, workers: int) -> MheProblem:
    """
    Returns the loss's residuals through the model's MHE twin over the training part (mhe_run), scored as its EKF
    twin's are, and their Jacobian in par's coordinates by the implicit route, its directions (par.directions, in
    every log-variance) split over workers processes (differentiable/parallel.py MhePool).
    """
    import jax.numpy as jnp

    from legged_estimation.differentiable import parallel

    run = mhe_run(family)
    pool = parallel.MhePool(run, par.directions(), workers)
    last = {}

    def residual(theta: np.ndarray) -> np.ndarray:
        r, _, last["unsettled"] = parallel.mhe_columns(run, np.asarray(theta))
        return r

    def residual_and_jacobian(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r, J = pool(np.asarray(par.theta(jnp.asarray(phi))))
        last["unsettled"] = pool.unsettled
        return r, J

    return MheProblem(residual, residual_and_jacobian, lambda: last.get("unsettled"), pool.close)


def fit_mhe(family: str, start: str, iterations: int, workers: int = MHE_WORKERS,
            stall: tuple[int, float] | None = STALL) -> Path:
    """
    Trains a model's MHE's log-variances by Levenberg-Marquardt from a start, through its JAX twin: the Jacobian by the
    implicit function theorem at each window's solution, carried from window to window (mhe_problem), and writes its
    history as fit does, with each evaluation's seconds and its windows not at a fixed point. Each trial step is
    evaluated with its Jacobian (optimize.lm trial_jacobian): a step takes one run with its tangents.
    """
    import jax.numpy as jnp

    from legged_estimation.differentiable import loss as jl
    from legged_estimation.differentiable import optimize, params

    tag = f"{DATASET}_{family}_fit_mhe_lm_from_{start}"
    record = provenance.start("training", tag, config={"method": "lm", "route": "mhe", "jacobian": "implicit",
                                                        "family": family, "iterations": iterations, "start": start,
                                                        "workers": workers, "stall": stall, "train_s": TRAIN_S,
                                                        "trained": MHE[family]},
                              argv=sys.argv, dataset=DATASET, robot=load_dataset_spec(DATASET).robot)
    t_start = time.perf_counter()
    ctx = context(TRAINED[family])
    names = params.NAMES[family]
    theta0 = params.theta_from_noise(family, *named_noise(ctx, start))
    trained = [i for i, name in enumerate(names) if name not in FIXED[family]]
    par = jl.parameterization(theta0, trained, gauge=True)
    q = par.basis.shape[1]
    problem = mhe_problem(family, par, workers)
    evaluations = []  # each evaluation's seconds and its windows not at a fixed point

    def say(text: str) -> None:
        print(text, flush=True)

    def residual_and_jacobian(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t0 = time.perf_counter()
        r, J = problem.residual_and_jacobian(phi)
        evaluations.append({"seconds": time.perf_counter() - t0, "unsettled": problem.unsettled()})
        say(f"evaluation {len(evaluations)}: {evaluations[-1]['seconds']:.0f} s, windows not at a fixed point "
            f"{evaluations[-1]['unsettled']}")
        return r, J

    def trial(phi: np.ndarray) -> np.ndarray:
        return problem.residual(np.asarray(par.theta(jnp.asarray(phi))))

    try:
        hist = optimize.lm(residual_and_jacobian, trial, np.zeros(q), par.basis, max_iterations=iterations,
                           tolerance=1e-6, log=say, stall=stall, trial_jacobian=True)
    finally:
        problem.close()
    wall = time.perf_counter() - t_start
    thetas = [np.asarray(par.theta(jnp.asarray(phi))) for phi in hist.phi]
    best = int(np.argmin(hist.loss))
    twin = jax_problem(ctx, TRAIN_S)
    parts = {name: rmse_parts(*twin.errors(jnp.asarray(th))) for name, th in (("start", theta0), ("end", thetas[best]))}
    say(f"wall-clock time: {wall:.0f} s; the EKF twin's training part at the start and the MHE's end: {parts}")
    out = {"method": "lm", "route": "mhe", "jacobian": "implicit", "start": start, "family": family,
           "fixed": list(FIXED[family]), "workers": workers, "stall": stall, "trial_jacobian": True,
           "names": list(names), "evaluation_records": evaluations,
           "theta0": theta0.tolist(),
           "basis": par.basis.tolist(), "phi": [p.tolist() for p in hist.phi],
           "theta": [th.tolist() for th in thetas], "loss": hist.loss, "seconds": hist.seconds,
           "evaluations": hist.evaluations, "best": best, "note": hist.note,
           "wall_seconds": wall, "training_part_ekf_twin": parts}
    record = provenance.finish(record)
    return provenance.write_result(record, {"history.json": json.dumps(out, indent=1).encode()})


def gradients(family: str, sources: list[Path], workers: int = MHE_WORKERS) -> Path:
    """
    The loss's gradient through the model's EKF twin (JAX's reverse mode) and through its MHE twin (the implicit route,
    J^T r / m from the MHE's Jacobian), in the trained log-variances' own directions (the model's FIXED ones left out),
    at the two bad starts and at each fit's best iterate: their cosine, their largest difference over the EKF's largest
    entry, the losses, and the MHE's windows not at a fixed point.
    """
    import jax
    import jax.numpy as jnp

    from legged_estimation.differentiable import parallel, params

    tag = f"{DATASET}_{family}_gradients"
    record = provenance.start("training", tag, config={"family": family, "sources": [str(s) for s in sources],
                                                        "workers": workers, "jacobian": "implicit",
                                                        "train_s": TRAIN_S},
                              argv=sys.argv, dataset=DATASET, robot=load_dataset_spec(DATASET).robot)
    ctx = context(TRAINED[family])
    twin = jax_problem(ctx, TRAIN_S)
    names = params.NAMES[family]
    points = {start: params.theta_from_noise(family, *named_noise(ctx, start)) for start in ("pretuning", "trust_imu")}
    points |= {Path(s).name: calibrated_noise(Path(s))[1] for s in sources}
    trained = [i for i, name in enumerate(names) if name not in FIXED[family]]
    grad = jax.jit(jax.value_and_grad(lambda th: 0.5 * jnp.mean(twin.residual(th) ** 2)))
    directions = np.eye(len(names))[trained]  # every trained direction, the same at every point
    found = {}
    with parallel.MhePool(mhe_run(family), directions, workers) as pool:
        mhe = {label: (*pool(np.asarray(theta)), pool.unsettled) for label, theta in points.items()}
    for label, theta in points.items():
        r, J, unsettled = mhe[label]
        value, g = grad(jnp.asarray(theta))
        g_ekf = np.asarray(g)[trained]
        g_mhe = (J.T @ r) / len(r)  # d/dphi of 1/2 mean r^2, phi along the trained log-variances
        found[label] = {"loss_ekf": float(value), "loss_mhe": float(0.5 * np.mean(r * r)),
                        "cos": float(g_mhe @ g_ekf / np.linalg.norm(g_mhe) / np.linalg.norm(g_ekf)),
                        "max_diff_over_max_ekf": float(np.max(np.abs(g_mhe - g_ekf)) / np.max(np.abs(g_ekf))),
                        "names": [names[i] for i in trained], "g_ekf": g_ekf.tolist(), "g_mhe": g_mhe.tolist(),
                        "unsettled": unsettled}
        print(label, json.dumps({k: found[label][k] for k in ("loss_ekf", "loss_mhe", "cos",
                                                                "max_diff_over_max_ekf")}), flush=True)
    record = provenance.finish(record)
    return provenance.write_result(record, {"gradients.json": json.dumps(found, indent=1).encode()})


def nees_scale(ctx: Context, imu: ImuNoise, slip: SlipNoise, kin: KinematicNoise) -> float:
    """
    Returns the scale of every covariance that makes the scored velocity NEES over the training part 3, from one run of
    the numpy filter with the noise (loss.scale_by_nees).
    """
    from legged_estimation.differentiable import loss as jl

    run, _ = run_with(ctx, imu, slip, kin)
    traj = metrics.Trajectory.from_arrays(run.arrays())
    truth, dt = ctx.recording.truth, ctx.recording.sensors.dt
    n = len(traj.p)
    half = len(truth.velocity_kernel) // 2
    sel = rows_in(traj.k0, dt, TRAIN_S, n)
    sel = sel[(sel >= half) & (sel < n - half)]
    e = metrics.body_velocity(traj, truth, dt)[sel] - truth.v_b[traj.k0 + sel]
    S = np.empty((len(sel), 3, 3))
    for i, j in enumerate(sel):
        Rh = traj.R[j]
        J = np.hstack([Rh.T, so3.skew(Rh.T @ traj.v[j])])
        S[i] = J @ traj.P_vth[j] @ J.T
    std = ctx.recording.spec.evaluation.truth_velocity_std_mps
    return jl.scale_by_nees(e, S, std**2 * np.eye(3), 3)


def run_with(ctx: Context, imu: ImuNoise, slip: SlipNoise, kin: KinematicNoise,
             k1: int | None = None) -> tuple[object, float]:
    """
    Runs a context's estimator with the noise in place of estimation.yaml's, in the world; the prior does not depend on
    the noise.
    Args:
        - ctx: the run file's context
        - imu, slip, kin: the noise
        - k1: the last sample, inclusive (default: the log's end)
    Returns:
        - the run
        - its wall-clock time, s
    """
    values = replace(ctx.values, imu=imu, slip=slip, kinematics=kin)
    estimator = build_estimator(ctx.config, values)
    world = start_transform(ctx.recording, ctx.k0) if ctx.config.frame == "origin" and ctx.recording.truth is not None \
        else None  # a log without a truth stays in its own frame
    t0 = time.perf_counter()
    run = run_estimator(estimator, ctx.inputs, ctx.x0, ctx.P0, ctx.k0, k1, world)
    return run, time.perf_counter() - t0


def evaluate_one(name: str, imu: ImuNoise, slip: SlipNoise, kin: KinematicNoise) -> tuple[dict, dict]:
    """
    Runs and scores one estimator with the noise: its numbers and segments (pipeline.score), the training and held-out
    parts.
    Returns:
        - the scores
        - its errors every SERIES_EVERY rows (body velocity, cm/s; tilt, deg)
    """
    ctx = context(name)
    run, seconds = run_with(ctx, imu, slip, kin)
    rec = ctx.recording
    segments, numbers = score(run, rec, ctx.inputs)
    traj = metrics.Trajectory.from_arrays(run.arrays())
    truth, dt = rec.truth, rec.sensors.dt
    spec = rec.spec.evaluation
    n, k0 = len(traj.p), traj.k0
    e_v = metrics.body_velocity(traj, truth, dt) - truth.v_b[k0:k0 + n]
    phi = metrics.attitude_error_world(traj.R, truth.R_WB[k0:k0 + n])
    e_t = phi[:, :2] - phi[:to_steps(spec.tilt_offset_s, dt, "offset"), :2].mean(axis=0)
    parts = {}
    for part, span in (("train", TRAIN_S), ("held_out", HELD_OUT_S)):
        sel = rows_in(k0, dt, span, n)
        sel = sel[~np.isnan(e_v[sel, 0])]
        parts[part] = rmse_parts(e_v[sel], e_t[sel])
    keep = np.arange(0, n, SERIES_EVERY)
    series = {"t": ((k0 + keep) * dt).astype(np.float32), "e_v": (100 * e_v[keep]).astype(np.float32),
              "e_t": np.rad2deg(e_t[keep]).astype(np.float32)}
    return {"numbers": numbers, "trot": segments["trot"], "parts": parts, "seconds": seconds}, series


def noise_record(imu: ImuNoise, slip: SlipNoise, kin: KinematicNoise) -> dict:
    """
    Returns the noise as JSON.
    """
    return {"imu": {k: np.asarray(v).tolist() for k, v in asdict(imu).items()},
            "slip": {k: np.asarray(v).tolist() for k, v in asdict(slip).items()},
            "kinematics": {k: np.asarray(v).tolist() for k, v in asdict(kin).items()}}


def default_estimators(family: str) -> list[str]:
    """
    Returns the estimators an evaluation scores by default (ESTIMATORS): the model's filter and its MHE N = 10 on the
    custom kernel, or, with a note, on the reference Gauss-Newton where the kernel's _gn is not built from this tree
    (provenance.native_build, as tests/portability.py reads it).
    """
    native = provenance.native_build()
    gn = native["gn"]
    if gn is not None and "missing" not in gn and gn.get("cpp_digest") == native["cpp_tree_digest"]:
        return list(ESTIMATORS[family])
    print(f"the custom kernel's _gn is not built from this tree (pip install -e .): the MHE runs on the reference "
          f"Gauss-Newton, {REFERENCE_MHE[family]}, about 20 min", flush=True)
    return [REFERENCE_MHE[family] if name == MHE[family] else name for name in ESTIMATORS[family]]


def calibrated_noise(source: Path) -> tuple[str, np.ndarray]:
    """
    Returns a fit's model and its best iterate's log-variances (history.json).
    """
    history = json.loads((Path(source) / "history.json").read_text())
    return history.get("family", "hartley"), np.asarray(history["theta"][history["best"]])


def evaluate(source: str, estimators: list[str] | None, jobs: int, family: str = "hartley") -> Path:
    """
    Scores named noise of a model, or a fit's best iterate scaled by the velocity NEES (the fit's own model's), with
    the package's estimators (default: the model's, default_estimators).
    """
    from legged_estimation.differentiable import params

    if source not in NAMED:
        family, theta = calibrated_noise(Path(source))
    estimators = estimators or default_estimators(family)
    tag = f"{DATASET}_{family}_evaluate_" + (source if source in NAMED else Path(source).name)
    record = provenance.start("training", tag, config={"source": source, "estimators": estimators, "family": family,
                                                        "train_s": TRAIN_S, "held_out_s": HELD_OUT_S},
                              argv=sys.argv, dataset=DATASET, robot=load_dataset_spec(DATASET).robot)
    ctx = context(TRAINED[family])
    scale = None
    if source in NAMED:
        imu, slip, kin = named_noise(ctx, source)
    else:
        scale = nees_scale(ctx, *params.noise_values(family, theta, ctx.values.slip))
        print(f"scale by the training part's velocity NEES: {scale:.6g}", flush=True)
        imu, slip, kin = params.noise_values(family, theta + np.log(scale), ctx.values.slip)
    results, files = {}, {}
    spawn = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=jobs, mp_context=spawn) as pool:
        futures = {name: pool.submit(evaluate_one, name, imu, slip, kin) for name in estimators}
        for name, future in futures.items():
            try:
                results[name], series = future.result()
            except (ValueError, np.linalg.LinAlgError) as failed:  # this noise breaks the estimator: say so, go on
                results[name] = {"error": f"{type(failed).__name__}: {failed}"}
                print(name, "failed:", results[name]["error"], flush=True)
                continue
            files |= {f"{name}.{key}": value for key, value in series.items()}
            print(name, json.dumps({k: results[name]["numbers"].get(k) for k in
                                    ("vel_all", "vel_trot", "tilt_trot", "nees_vel")}, default=jsonable),
                  json.dumps(results[name]["parts"]), flush=True)
    out = {"source": source, "scale": scale, "family": family, "noise": noise_record(imu, slip, kin),
           "theta": params.theta_from_noise(family, imu, slip, kin).tolist(), "estimators": results}
    record = provenance.finish(record)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **files)
    return provenance.write_result(record, {"evaluation.json": json.dumps(out, indent=1, default=jsonable).encode(),
                                            "errors.npz": buffer.getvalue()})


def noise_block(family: str, noise: dict, note: str) -> str:
    """
    Returns robots/<robot>/estimation.yaml's noise.<family> block for a noise record (noise_record), every float with a
    decimal point and a signed exponent.
    """
    def num(x: float) -> str:
        return f"{float(x):.4e}"

    def vec(x: list[float]) -> str:
        return "[" + ", ".join(num(v) for v in x) + "]"

    imu, slip, kin = noise["imu"], noise["slip"], noise["kinematics"]
    comment = [f"  # {line}" for line in textwrap.wrap(note, 116, break_on_hyphens=False)]
    return "\n".join([*comment, f"  {family}:", "    imu:", f"      sigma2_a: {vec(imu['sigma2_a'])}",
                      f"      sigma2_w: {num(imu['sigma2_w'])}", f"      sigma2_ba: {num(imu['sigma2_ba'])}",
                      f"      sigma2_bw: {num(imu['sigma2_bw'])}", "    slip:", f"      stance: {vec(slip['stance'])}",
                      f"      swing: {vec(slip['swing'])}", "    kinematics:",
                      f"      sigma2_q: {num(kin['sigma2_q'])}", f"      sigma2_kin: {vec(kin['sigma2_kin'])}"])


def export(evaluation: Path, hand_tuned: Path, robot: str = DATASET) -> Path:
    """
    Writes an evaluation's calibrated noise (a fit's, scaled) into robots/<robot>/estimation.yaml as its model's
    noise.<family>, if it holds out better than the hand-tuned noise's evaluation: the model's filter's velocity RMSE
    over the held-out part.
    """
    from legged_estimation.paths import ROBOTS

    new, old = (json.loads((Path(d) / "evaluation.json").read_text()) for d in (evaluation, hand_tuned))
    family = new["family"]
    if old["family"] != family or old["source"] != "tuned" or new["scale"] is None:
        raise SystemExit("export takes a fit's evaluation and the hand-tuned noise's, of one model")
    filt = TRAINED[family]
    ours, theirs = (e["estimators"][filt]["parts"]["held_out"]["vel_rmse_cm_s"] for e in (new, old))
    if not ours < theirs:
        raise SystemExit(f"the calibrated noise holds out at {ours:.3f} cm/s, the hand-tuned at {theirs:.3f}: kept")
    path = ROBOTS / robot / "estimation.yaml"
    text = path.read_text()
    lines = text.split("\n")
    header = lines.index(f"  {family}:")
    start = header
    while start > 0 and lines[start - 1].startswith("  #"):
        start -= 1
    end = header + 1
    while end < len(lines) and lines[end].startswith("    "):
        end += 1
    fit = Path(new["source"]).name.split("Z-", 1)[-1]
    note = f"scripts/train.py {fit}: the trot held out at {ours:.3f} cm/s, hand-tuned {theirs:.3f}"
    path.write_text("\n".join(lines[:start] + [noise_block(family, new["noise"], note)] + lines[end:]))
    print(f"{path}: noise.{family} from {evaluation}")
    return path


def takes_of(split: str) -> list[str]:
    """
    Returns configs/g1_takes.yaml's takes of a split (train or held_out), as datasets.
    """
    from legged_estimation.config import load_yaml

    plan = load_yaml(CONFIGS / "g1_takes.yaml")
    return [f"g1_{bag}_take{i}" for bag, b in plan["bags"].items() if b["split"] == split
            for i in range(1, len(b["takes"]) + 1)]


class Pooled(NamedTuple):
    """
    A model's EKF twin's training problem over several takes at once (differentiable/takes.py).
    """

    residual: Callable  # the log-variances (and the log of the priors' scale) -> r, every take's rows in turn
    errors: Callable  # the log-variances -> (e_v, e_t), every take's in turn
    arrays: object  # what the residual reads, in numpy (differentiable/parallel.py's PoolRun)
    rows: list  # each take's rows (loss.Rows)
    take_rms: Callable  # the log-variances -> each take's rms of its unweighted residuals


def take_rows(ctx: Context, n: int) -> object:
    """
    Returns a take's rows of a run of n rows from its start, those its score reads (evaluation/metrics.py evaluate,
    from the start: the robot stands still there): the velocity's half the truth's kernel from either end, every tilt,
    the tilt's offset over its first tilt_offset_s.
    """
    from legged_estimation.differentiable import loss as jl

    dt, spec = ctx.recording.sensors.dt, ctx.recording.spec.evaluation
    half = len(ctx.recording.truth.velocity_kernel) // 2
    j = np.arange(n)
    return jl.Rows(j[(j >= half) & (j < n - half)], j, np.arange(to_steps(spec.tilt_offset_s, dt, "tilt_offset_s")))


def takes_problem(family: str, names: list[str], weights: list[float] | None = None) -> Pooled:
    """
    Returns the takes' pooled problem: each take's run from its start (its still window's end) to its end with its own
    prior, its loss over its rows (take_rows), its residuals times its weight where they are given.
    """
    import jax.numpy as jnp

    from legged_estimation.differentiable import bloesch_model as jbm
    from legged_estimation.differentiable import hartley_model as jhm
    from legged_estimation.differentiable import loss as jl
    from legged_estimation.differentiable import parallel, takes
    from legged_estimation.differentiable.steps import from_inputs

    contexts = [context(f"{name}_{FILTERS[family]}") for name in names]
    first = contexts[0]
    dt, spec = first.recording.sensors.dt, first.recording.spec.evaluation
    runs, truths, rows = [], [], []
    for ctx in contexts:
        e = ctx.recording.spec.evaluation
        if ctx.recording.sensors.dt != dt or (e.truth_velocity_std_mps, e.truth_attitude_std_deg) != \
                (spec.truth_velocity_std_mps, spec.truth_attitude_std_deg):
            raise ValueError(f"{ctx.config.dataset}: the takes of a pool share their period and their truth's noise")
        steps = from_inputs(ctx.inputs, ctx.k0)
        rows.append(take_rows(ctx, int(steps.dt.shape[0])))
        truth = ctx.recording.truth
        truths.append(jl.Truth(jnp.asarray(truth.R_WB[ctx.k0:]), jnp.asarray(truth.v_b[ctx.k0:]),
                               jnp.asarray(truth.velocity_kernel)))
        x0 = jhm.from_numpy(ctx.x0, ctx.inputs.y.shape[1]) if family == "hartley" else jbm.from_numpy(ctx.x0)
        runs.append((steps, x0, jnp.asarray(ctx.P0)))
    pool = takes.stack(runs)
    radius = first.config.settings.get("recentre_radius_m")
    sigma_v, sigma_t = spec.truth_velocity_std_mps, float(np.deg2rad(spec.truth_attitude_std_deg))

    def residual(theta: jnp.ndarray, log_s0: jnp.ndarray | float = 0.0) -> jnp.ndarray:
        v, R = takes.run(family, theta, pool, radius, log_s0)
        return takes.residuals(v, R, truths, rows, pool.lengths, dt, sigma_v, sigma_t, weights)

    def take_rms(theta: jnp.ndarray) -> list[float]:
        v, R = takes.run(family, theta, pool, radius)
        return [float(jnp.sqrt(jnp.mean(jl.residuals(v[i, :n], R[i, :n], truth, r, dt, sigma_v, sigma_t) ** 2)))
                for i, (truth, r, n) in enumerate(zip(truths, rows, pool.lengths, strict=True))]

    def errors(theta: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        v, R = takes.run(family, theta, pool, radius)
        e = [jl.errors(v[i, :n], R[i, :n], truth, r, dt)
             for i, (truth, r, n) in enumerate(zip(truths, rows, pool.lengths, strict=True))]
        return jnp.concatenate([a for a, _ in e]), jnp.concatenate([b for _, b in e])

    arrays = parallel.PoolRun(family, takes.Pool(parallel.numpy_tree(pool.steps), parallel.numpy_tree(pool.x0),
                                                 np.asarray(pool.P0), pool.lengths),
                              radius, tuple(parallel.numpy_tree(t) for t in truths), tuple(rows), dt, sigma_v,
                              sigma_t, None if weights is None else tuple(float(w) for w in weights))
    return Pooled(residual, errors, arrays, rows, take_rms)


def reweight_takes(problem: Pooled, weights: list[float]) -> Pooled:
    """
    Returns a pooled problem over the same takes with new per-take residual weights, without reloading the logs.
    """
    import jax
    import jax.numpy as jnp

    from legged_estimation.differentiable import takes

    a = problem.arrays
    steps, x0 = (jax.tree_util.tree_map(jnp.asarray, t) for t in (a.pool.steps, a.pool.x0))
    pool = takes.Pool(steps, x0, jnp.asarray(a.pool.P0), a.pool.lengths)
    truths = tuple(jax.tree_util.tree_map(jnp.asarray, t) for t in a.truths)
    w = tuple(float(x) for x in weights)

    def residual(theta: jnp.ndarray, log_s0: jnp.ndarray | float = 0.0) -> jnp.ndarray:
        v, R = takes.run(a.family, theta, pool, a.radius, log_s0)
        return takes.residuals(v, R, truths, a.rows, pool.lengths, a.dt, a.sigma_v, a.sigma_t, w)

    return Pooled(residual, problem.errors, a._replace(weights=w), problem.rows, problem.take_rms)


def fit_takes(family: str, iterations: int, workers: int | None = None,
              stall: tuple[int, float] | None = STALL) -> Path:
    """
    Trains a model's filter's log-variances on the G1's training takes, all at once, by LM on their pooled EKF twin
    from B1's calibrated noise, TAKES_FIXED held there, each take's residuals over their rms there, and writes its
    history as fit does.
    """
    import jax.numpy as jnp

    from legged_estimation.differentiable import parallel, params

    names = takes_of("train")
    workers = default_workers() if workers is None else workers
    tag = f"{G1_ROBOT}_{family}_fit_takes_lm" + (f"_workers{workers}" if workers else "") + "_from_b1"
    record = provenance.start("training", tag, config={"method": "lm", "family": family, "iterations": iterations,
                                                        "start": "b1", "fixed": TAKES_FIXED[family],
                                                        "workers": workers, "stall": stall, "takes": names},
                              argv=sys.argv, dataset="g1_takes", robot=G1_ROBOT)
    t_start = time.perf_counter()
    b1 = load_estimation(DATASET, family)
    theta0 = params.theta_from_noise(family, b1.imu, b1.slip, b1.kinematics)
    base = takes_problem(family, names)
    rms = base.take_rms(jnp.asarray(theta0))
    print("each take's rms at the start:", dict(zip(names, np.round(rms, 2).tolist(), strict=True)), flush=True)
    problem = reweight_takes(base, [1.0 / r for r in rms])
    trained = [i for i, name in enumerate(params.NAMES[family]) if name not in TAKES_FIXED[family]]
    done = train_twin(problem.residual, parallel.pool_residual, problem.arrays, theta0, trained, iterations, workers,
                      stall)
    wall = time.perf_counter() - t_start
    parts = {name: rmse_parts(*problem.errors(jnp.asarray(th)))
             for name, th in (("start", theta0), ("end", done.thetas[done.best]))}
    print(f"the training takes: {parts}", flush=True)
    print(f"wall-clock time from the fit's start to the optimizer's end: {wall:.0f} s", flush=True)
    hist = done.hist
    out = {"method": "lm", "route": "takes", "start": "b1", "family": family, "fixed": list(TAKES_FIXED[family]),
           "workers": workers, "stall": stall, "trial_jacobian": bool(workers), "takes": names,
           "take_rms_at_start": rms,
           "names": list(params.NAMES[family]), "theta0": theta0.tolist(), "basis": done.par.basis.tolist(),
           "phi": [p.tolist() for p in hist.phi], "theta": [th.tolist() for th in done.thetas], "loss": hist.loss,
           "seconds": hist.seconds, "evaluations": hist.evaluations, "best": done.best, "note": hist.note,
           "wall_seconds": wall, "compile_seconds": done.compile_seconds, "checks": done.checks,
           "singular_values": {k: v.tolist() for k, v in done.jacobians.items()}, "training_part": parts}
    record = provenance.finish(record)
    return provenance.write_result(record, {"history.json": json.dumps(out, indent=1).encode()})


def _take_velocity_nees(name: str, family: str, imu: ImuNoise, slip: SlipNoise,
                        kin: KinematicNoise) -> tuple[np.ndarray, np.ndarray]:
    """
    A worker's run of a take's filter with the noise: its velocity errors over its rows (take_rows) and their
    covariances at a scale of 1, for the NEES scale.
    """
    ctx = context(f"{name}_{FILTERS[family]}")
    run, _ = run_with(ctx, imu, slip, kin)
    traj = metrics.Trajectory.from_arrays(run.arrays())
    truth, dt = ctx.recording.truth, ctx.recording.sensors.dt
    sel = take_rows(ctx, len(traj.p)).velocity
    e = metrics.body_velocity(traj, truth, dt)[sel] - truth.v_b[traj.k0 + sel]
    S = np.empty((len(sel), 3, 3))
    for i, j in enumerate(sel):
        Rh = traj.R[j]
        J = np.hstack([Rh.T, so3.skew(Rh.T @ traj.v[j])])
        S[i] = J @ traj.P_vth[j] @ J.T
    return e, S


def _score_log(name: str, family: str, imu: ImuNoise, slip: SlipNoise, kin: KinematicNoise) -> dict:
    """
    A worker's score of one G1 log's filter with the noise: a take's skill and stance (velocity RMSE, cm/s; tilt RMSE,
    deg; velocity NEES) and its truth's speed over the stance; a log without a truth, its height's least-squares slope
    over its results segment, cm/s.
    """
    ctx = context(f"{name}_{FILTERS[family]}")
    try:
        run, _ = run_with(ctx, imu, slip, kin)
    except (ValueError, np.linalg.LinAlgError) as failed:  # this noise breaks the filter on this log: say so
        return {"error": f"{type(failed).__name__}: {failed}"}
    rec, dt = ctx.recording, ctx.recording.sensors.dt
    if rec.truth is None:
        a, b = metrics.segments(rec.spec.evaluation, dt)[rec.spec.evaluation.results_segment]
        rows = slice(max(a - run.k0, 0), b - run.k0)
        t, z = np.arange(len(run.p))[rows] * dt, run.p[rows, 2]
        return {"height_drift_cm_s": 100.0 * float(np.polyfit(t, z, 1)[0]) if np.isfinite(z).all() else None}
    parts = metrics.evaluate(metrics.Trajectory.from_arrays(run.arrays()), rec.truth, rec.spec.evaluation, dt,
                             ctx.inputs.stance)
    out = {part: {"vel_cm_s": 100.0 * parts[part]["vel_body_rmse_norm"], "tilt_deg": parts[part]["tilt_rmse_deg"],
                  "nees_vel": parts[part].get("nees_vel_mean")} for part in ("skill", "stand") if part in parts}
    a, b = metrics.segments(rec.spec.evaluation, dt)["stand"]
    out["truth_stand_speed_rms_mps"] = float(np.sqrt(np.mean(np.sum(rec.truth.v_b[a:b] ** 2, axis=1))))
    return out


def evaluate_takes(source: str, family: str, jobs: int) -> Path:
    """
    Scores a model's filter on every G1 take and on DRIFT_LOGS (_score_log) with B1's calibrated noise (source b1) or a
    takes fit's best iterate scaled so that the training takes' velocity NEES is 3; the medians per split.
    """
    from legged_estimation.differentiable import loss as jl
    from legged_estimation.differentiable import params

    if source != "b1":
        family, theta = calibrated_noise(Path(source))
    b1 = load_estimation(DATASET, family)
    scale = None
    if source == "b1":
        imu, slip, kin = b1.imu, b1.slip, b1.kinematics
    tag = f"{G1_ROBOT}_{family}_evaluate_takes_" + ("b1" if source == "b1" else Path(source).name)
    record = provenance.start("training", tag, config={"source": source, "family": family},
                              argv=sys.argv, dataset="g1_takes", robot=G1_ROBOT)
    train, held = takes_of("train"), takes_of("held_out")
    spawn = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=jobs, mp_context=spawn) as pool:
        if source != "b1":
            unscaled = params.noise_values(family, theta, b1.slip)
            found = list(pool.map(_take_velocity_nees, train, *zip(*[(family, *unscaled)] * len(train))))
            e = np.concatenate([x for x, _ in found])
            S = np.concatenate([x for _, x in found])
            std = load_dataset_spec(train[0]).evaluation.truth_velocity_std_mps
            scale = jl.scale_by_nees(e, S, std**2 * np.eye(3), 3)
            print(f"scale by the training takes' velocity NEES: {scale:.6g}", flush=True)
            imu, slip, kin = params.noise_values(family, theta + np.log(scale), b1.slip)
        logs = train + held + list(DRIFT_LOGS)
        scores = dict(zip(logs, pool.map(_score_log, logs, *zip(*[(family, imu, slip, kin)] * len(logs))),
                          strict=True))

    def median(names: list[str], part: str, key: str) -> float | None:
        values = [scores[n][part][key] for n in names if part in scores[n] and scores[n][part][key] is not None]
        return float(np.median(values)) if values else None

    summary = {split: {f"{part}_{key}_median": median(names, part, key)
                       for part in ("skill", "stand") for key in ("vel_cm_s", "nees_vel")}
               for split, names in (("train", train), ("held_out", held))}
    summary["errors"] = sorted(n for n in logs if "error" in scores[n])
    summary["height_drift_cm_s"] = {n: scores[n].get("height_drift_cm_s") for n in DRIFT_LOGS}
    summary["truth_stand_speed_rms_mps_median"] = float(np.median([scores[n]["truth_stand_speed_rms_mps"]
                                                                   for n in train + held
                                                                   if "truth_stand_speed_rms_mps" in scores[n]]))
    print(json.dumps(summary, indent=1), flush=True)
    out = {"source": source, "scale": scale, "family": family, "noise": noise_record(imu, slip, kin),
           "theta": params.theta_from_noise(family, imu, slip, kin).tolist(), "summary": summary, "logs": scores}
    record = provenance.finish(record)
    return provenance.write_result(record, {"evaluation.json": json.dumps(out, indent=1, default=jsonable).encode()})


def export_takes(evaluation: Path, baseline: Path, waive: tuple[str, ...] = ()) -> Path:
    """
    Writes a takes fit's evaluated noise into robots/g1_29dof/estimation.yaml as its model's noise.<family> if, against
    the evaluation of B1's noise (baseline), the held-out takes' median skill velocity is lower, their median stance
    velocity no higher, and each DRIFT_LOGS's height drift no larger in size; else writes B1's noise there, with what
    did not hold. A rule waived (stance, by the user's decision) does not block and is written beside the noise.
    """
    from legged_estimation.paths import ROBOTS

    new, old = (json.loads((Path(d) / "evaluation.json").read_text()) for d in (evaluation, baseline))
    family = new["family"]
    if old["family"] != family or old["source"] != "b1" or new["scale"] is None:
        raise SystemExit("export-takes takes a takes fit's evaluation and B1's noise's, of one model")
    a, b = new["summary"], old["summary"]
    held_new, held_old = a["held_out"], b["held_out"]
    failed = []
    if not held_new["skill_vel_cm_s_median"] < held_old["skill_vel_cm_s_median"]:
        failed.append(f"the held-out skill, {held_new['skill_vel_cm_s_median']:.3f} against "
                      f"{held_old['skill_vel_cm_s_median']:.3f} cm/s")
    waived = []
    if not held_new["stand_vel_cm_s_median"] <= held_old["stand_vel_cm_s_median"]:
        (waived if "stance" in waive else failed).append(
            f"the held-out stance, {held_new['stand_vel_cm_s_median']:.3f} against "
            f"{held_old['stand_vel_cm_s_median']:.3f} cm/s")
    for log in DRIFT_LOGS:
        d_new, d_old = a["height_drift_cm_s"][log], b["height_drift_cm_s"][log]
        if d_new is None or (d_old is not None and abs(d_new) > abs(d_old)):
            failed.append(f"{log}'s height drift, {d_new} against {d_old} cm/s")
    if a["errors"]:
        failed.append(f"runs that failed on {a['errors']}")
    path = ROBOTS / G1_ROBOT / "estimation.yaml"
    lines = path.read_text().split("\n")
    header = lines.index(f"  {family}:")
    start = header
    while start > 0 and lines[start - 1].startswith("  #"):
        start -= 1
    end = header + 1
    while end < len(lines) and lines[end].startswith("    "):
        end += 1
    fit = Path(new["source"]).name.split("Z-", 1)[-1]
    if failed:  # B1's calibration stays the G1's
        note = f"B1's calibration (robots/b1/estimation.yaml): {fit} held out worse on {'; '.join(failed)}"
        noise = old["noise"]
    else:
        note = (f"scripts/train.py {fit}: the held-out takes' skill at {held_new['skill_vel_cm_s_median']:.2f} cm/s, "
                f"B1's noise {held_old['skill_vel_cm_s_median']:.2f}"
                + (f"; adopted by the user's decision over {'; '.join(waived)}" if waived else ""))
        noise = new["noise"]
    path.write_text("\n".join(lines[:start] + [noise_block(family, noise, note)] + lines[end:]))
    print(f"{path}: noise.{family}: {note}")
    return path


def report(directories: list[Path], bundle: Path) -> None:
    """
    Prints the tables of the calibration's results page from fit and evaluation results, and writes their numbers as one
    JSON file.
    """
    fits, evaluations = {}, {}
    for d in directories:
        if (d / "history.json").exists():
            fits[d.name] = json.loads((d / "history.json").read_text())
        if (d / "evaluation.json").exists():
            evaluations[d.name] = json.loads((d / "evaluation.json").read_text())
    print("| model | route | start | iterates | seconds | loss start | loss end | train vel cm/s (EKF twin) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, h in fits.items():
        end = (h.get("training_part") or h["training_part_ekf_twin"])["end"]
        route = {"mhe": "MHE twin, JAX IFT", "takes": "EKF twin, JAX (takes)"}.get(h.get("route"), "EKF twin, JAX")
        print(f"| {h['family']} | {route} | {h['start']} | {len(h['loss'])} | {h['seconds'][-1]:.0f} | "
              f"{h['loss'][0]:.4g} | {min(h['loss']):.4g} | {end['vel_rmse_cm_s']:.3f} |")
    print()
    print("| noise | estimator | vel all | vel trot | tilt trot | NEES vel | train vel | held-out vel | held-out tilt |"
          "\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, e in evaluations.items():
        for est, r in e["estimators"].items():
            noise = e["source"] if e["scale"] is None else "calibrated"
            if "error" in r:
                print(f"| {noise} | {est} | failed: {r['error']} |" + " |" * 6)
                continue
            nb, parts = r["numbers"], r["parts"]
            tilt = nb["tilt_trot"]
            print(f"| {noise} | {est} | {nb['vel_all']:.3f} | "
                  f"{nb['vel_trot']:.3f} | {tilt[0]:.3f}, {tilt[1]:.3f} | {nb['nees_vel']:.3f} | "
                  f"{parts['train']['vel_rmse_cm_s']:.3f} | {parts['held_out']['vel_rmse_cm_s']:.3f} | "
                  f"{parts['held_out']['tilt_rmse_deg'][0]:.3f}, {parts['held_out']['tilt_rmse_deg'][1]:.3f} |")
    bundle.write_text(json.dumps({"fits": fits, "evaluations": evaluations}))
    print(f"\n{bundle}")


def main() -> int:
    """
    Parses the command line and runs one stage.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--iterations", type=int, default=ITERATIONS)
    f.add_argument("--start", choices=NAMED, default="pretuning")
    f.add_argument("--hold", nargs="*", default=[], help="log-variances held at the start")
    f.add_argument("--workers", type=int, default=None,
                   help=f"processes LM's Jacobian is split over (default: {WORKERS}, fewer on fewer CPUs; 0: this one)")
    f.add_argument("--stall", nargs=2, type=float, default=list(STALL), metavar=("WINDOW", "DROP"),
                   help="LM stops once its loss falls by less than DROP, relative, over WINDOW steps (0 0: by the "
                        "tolerance alone)")
    f.add_argument("--family", choices=FAMILIES, default="hartley")
    m = sub.add_parser("fit-mhe")
    m.add_argument("--family", choices=FAMILIES, default="hartley")
    m.add_argument("--start", choices=NAMED, default="pretuning")
    m.add_argument("--iterations", type=int, default=ITERATIONS)
    m.add_argument("--workers", type=int, default=MHE_WORKERS, help="worker processes for the MHE twin's directions")
    m.add_argument("--stall", nargs=2, type=float, default=list(STALL), metavar=("WINDOW", "DROP"))
    ft = sub.add_parser("fit-takes")
    ft.add_argument("--family", choices=FAMILIES, default="hartley")
    ft.add_argument("--iterations", type=int, default=ITERATIONS)
    ft.add_argument("--workers", type=int, default=None)
    ft.add_argument("--stall", nargs=2, type=float, default=list(STALL), metavar=("WINDOW", "DROP"))
    et = sub.add_parser("evaluate-takes")
    et.add_argument("source", help="b1 (B1's calibrated noise) or a takes fit's result directory")
    et.add_argument("--family", choices=FAMILIES, default="hartley")
    et.add_argument("--jobs", type=int, default=8)
    xt = sub.add_parser("export-takes")
    xt.add_argument("evaluation", type=Path)
    xt.add_argument("baseline", type=Path, help="the evaluation of B1's noise (evaluate-takes b1)")
    xt.add_argument("--waive", nargs="*", choices=("stance",), default=[], help="rules that do not block (the user's)")
    g = sub.add_parser("gradients")
    g.add_argument("sources", type=Path, nargs="*", help="fits whose best iterates are compared too")
    g.add_argument("--family", choices=FAMILIES, default="hartley")
    g.add_argument("--workers", type=int, default=MHE_WORKERS, help="worker processes for the MHE twin's directions")
    e = sub.add_parser("evaluate")
    e.add_argument("source")
    e.add_argument("--family", choices=FAMILIES, default="hartley", help="named noise's model (a fit's is its own)")
    e.add_argument("--estimators", nargs="+", default=None, help="default: the model's filter and MHE")
    e.add_argument("--jobs", type=int, default=4)
    x = sub.add_parser("export")
    x.add_argument("evaluation", type=Path, help="a fit's evaluation")
    x.add_argument("hand_tuned", type=Path, help="the hand-tuned noise's evaluation (evaluate tuned), of one model")
    r = sub.add_parser("report")
    r.add_argument("directories", type=Path, nargs="+")
    r.add_argument("--out", type=Path, required=True, help="the JSON bundle")
    args = parser.parse_args()
    # before jax is imported: the compiled code of every run, its workers' included, kept across runs
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(BUILD / "jax-cache"))
    if args.stage in ("fit", "fit-mhe", "fit-takes"):
        window, drop = args.stall
        stall = (int(window), drop) if window > 0 else None
        if args.stage == "fit":
            print(fit(args.iterations, args.start, args.hold, args.workers, stall, args.family))
        elif args.stage == "fit-takes":
            print(fit_takes(args.family, args.iterations, args.workers, stall))
        else:
            print(fit_mhe(args.family, args.start, args.iterations, args.workers, stall))
    elif args.stage == "gradients":
        print(gradients(args.family, args.sources, args.workers))
    elif args.stage == "evaluate":
        print(evaluate(args.source, args.estimators, args.jobs, args.family))
    elif args.stage == "export":
        export(args.evaluation, args.hand_tuned)
    elif args.stage == "evaluate-takes":
        print(evaluate_takes(args.source, args.family, args.jobs))
    elif args.stage == "export-takes":
        export_takes(args.evaluation, args.baseline, tuple(args.waive))
    else:
        report(args.directories, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
