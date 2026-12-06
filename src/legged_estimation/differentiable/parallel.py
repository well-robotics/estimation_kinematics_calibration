r"""
The training's forward-mode Jacobian split by its columns over worker processes, for CPUs. A run is one sequential
scan, so a single process gains little from more cores (pmap over host devices in one process was slower here, 17 s
against 10 s for ten directions on 20 s of B1), while each column of the Jacobian is a tangent of its own. Each worker,
pinned to a core of its own, builds the residual once from a recipe that pickles, compiles the derivative along its
share of the coordinate directions (a block of the identity's rows, np.array_split) with the primal computed once among
them, and answers each phi with its columns; the caller stacks them into J, beside the first worker's r.

    HartleyRun         what the invariant EKF twin's residuals over a run read, in numpy arrays
    hartley_residual   the recipe: phi -> r in the training's coordinates (scripts/train.py's twin)
    BloeschRun         what Bloesch's EKF twin's residuals over a run read, in numpy arrays
    bloesch_residual   its recipe
    PoolRun            what a model's twin's residuals over a pool of runs read (differentiable/takes.py)
    pool_residual      its recipe
    JacobianPool       phi -> (r, J) from the workers
    MheRun             what the residuals over a run of a model's MHE twin read (differentiable/mhe.py)
    mhe_columns        its residuals and their derivatives along directions, by the implicit route
    MhePool            theta -> (r, J) from workers that each carry a share of the directions through the MHE twin

The MHE twin is a loop over the run's samples, each a compiled step with its tangents (differentiable/mhe.py), not one
function that JAX could differentiate: its workers carry their directions through it and are not pinned, as a run of
hours on a shared machine is better left to the scheduler.

The workers are spawned, not forked: a forked child would inherit the parent's XLA runtime and its threads.
"""

from __future__ import annotations

import functools
import multiprocessing
import os
import time
import traceback
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legged_estimation.differentiable import bloesch_ekf as jbekf
from legged_estimation.differentiable import bloesch_model as bm
from legged_estimation.differentiable import hartley_inekf as jinekf
from legged_estimation.differentiable import hartley_model as hm
from legged_estimation.differentiable import loss as jl
from legged_estimation.differentiable import takes
from legged_estimation.differentiable.steps import Steps


class HartleyRun(NamedTuple):
    """
    What the invariant EKF twin's residuals over a run read, every array in numpy so that it pickles.
    """

    steps: Steps  # the run's steps
    x0: hm.State  # the prior mean, every slot outside the state
    P0: np.ndarray  # its covariance, (15, 15)
    radius: float  # the recentring radius, m
    truth: jl.Truth  # the truth of the run's rows
    rows: jl.Rows  # the rows the loss reads
    dt: float  # the sample period, s
    sigma_v: float  # the truth's velocity standard deviation, m/s
    sigma_t: float  # the truth's attitude standard deviation, rad


class BloeschRun(NamedTuple):
    """
    What Bloesch's EKF twin's residuals over a run read, every array in numpy so that it pickles.
    """

    steps: Steps  # the run's steps
    x0: bm.State  # the prior mean
    P0: np.ndarray  # its covariance, (15 + 3m, 15 + 3m)
    truth: jl.Truth  # the truth of the run's rows
    rows: jl.Rows  # the rows the loss reads
    dt: float  # the sample period, s
    sigma_v: float  # the truth's velocity standard deviation, m/s
    sigma_t: float  # the truth's attitude standard deviation, rad


class MheRun(NamedTuple):
    """
    What the loss's residuals over a run of a model's MHE twin read (differentiable/mhe.py), every array in numpy so
    that it pickles.
    """

    family: str  # hartley or bloesch
    steps: Steps  # the run's steps
    x0: object  # the prior mean: hm.State with every slot outside the state, or bm.State
    P0: np.ndarray  # its covariance (Hartley's on the base and the biases, world frame)
    horizon: int  # N, the intervals a window spans
    policy: object  # the windows' stopping policy (inference/policies.py Converged or BloeschGN)
    radius: float  # Hartley's working frame's radius, m
    truth: jl.Truth  # the truth of the run's rows
    rows: jl.Rows  # the rows the loss reads
    dt: float  # the sample period, s
    sigma_v: float  # the truth's velocity standard deviation, m/s
    sigma_t: float  # the truth's attitude standard deviation, rad


class PoolRun(NamedTuple):
    """
    What a model's twin's residuals over a pool of runs read (differentiable/takes.py), every array in numpy so that it
    pickles.
    """

    family: str  # hartley or bloesch
    pool: takes.Pool  # the runs padded to one length and stacked, with their priors
    radius: float | None  # Hartley's recentring radius, m
    truths: tuple[jl.Truth, ...]  # each run's truth of its steps
    rows: tuple[jl.Rows, ...]  # the rows each run's loss reads
    dt: float  # the sample period, s
    sigma_v: float  # the truth's velocity standard deviation, m/s
    sigma_t: float  # the truth's attitude standard deviation, rad
    weights: tuple[float, ...] | None = None  # each run's weight of its residuals


def numpy_tree(tree: object) -> object:
    """
    Returns a pytree with every leaf a numpy array.
    """
    return jax.tree_util.tree_map(np.asarray, tree)


def hartley_residual(run: HartleyRun, par: jl.Parameterization) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """
    Returns phi -> r: the loss's residuals of the twin's run at the log-variances par.theta(phi), the scan
    checkpointed (forward mode is unchanged by it).
    """
    steps, x0, truth = (jax.tree_util.tree_map(jnp.asarray, t) for t in (run.steps, run.x0, run.truth))
    P0 = jnp.asarray(run.P0)

    def residual(phi: jnp.ndarray) -> jnp.ndarray:
        out = jinekf.run(par.theta(phi), steps, x0, P0, run.radius, 0.0, True)
        return jl.residuals(out.x.v, out.x.R, truth, run.rows, run.dt, run.sigma_v, run.sigma_t)

    return residual


def bloesch_residual(run: BloeschRun, par: jl.Parameterization) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """
    Returns phi -> r: the loss's residuals of Bloesch's EKF twin's run at the log-variances par.theta(phi).
    """
    steps, x0, truth = (jax.tree_util.tree_map(jnp.asarray, t) for t in (run.steps, run.x0, run.truth))
    P0 = jnp.asarray(run.P0)

    def residual(phi: jnp.ndarray) -> jnp.ndarray:
        out = jbekf.run(par.theta(phi), steps, x0, P0, 0.0)
        return jl.residuals(out.x.v, out.x.R, truth, run.rows, run.dt, run.sigma_v, run.sigma_t)

    return residual


def pool_residual(run: PoolRun, par: jl.Parameterization) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """
    Returns phi -> r: every run's residuals of the model's twin over a pool at the log-variances par.theta(phi).
    """
    steps, x0 = (jax.tree_util.tree_map(jnp.asarray, t) for t in (run.pool.steps, run.pool.x0))
    pool = takes.Pool(steps, x0, jnp.asarray(run.pool.P0), tuple(int(n) for n in run.pool.lengths))
    truths = tuple(jax.tree_util.tree_map(jnp.asarray, t) for t in run.truths)

    def residual(phi: jnp.ndarray) -> jnp.ndarray:
        v, R = takes.run(run.family, par.theta(phi), pool, run.radius)
        return takes.residuals(v, R, truths, run.rows, pool.lengths, run.dt, run.sigma_v, run.sigma_t, run.weights)

    return residual


@functools.partial(jax.jit, static_argnums=(4, 5, 6))
def _mhe_residual(v: jnp.ndarray, R: jnp.ndarray, truth: jl.Truth, rows: jl.Rows,
                  dt: float, sigma_v: float, sigma_t: float) -> jnp.ndarray:
    return jl.residuals(v, R, truth, rows, dt, sigma_v, sigma_t)


@functools.partial(jax.jit, static_argnums=(6, 7, 8))
def _mhe_along(v: jnp.ndarray, R: jnp.ndarray, dv: jnp.ndarray, dR: jnp.ndarray, truth: jl.Truth,
               rows: jl.Rows, dt: float, sigma_v: float, sigma_t: float) -> jnp.ndarray:
    def residual(vv: jnp.ndarray, RR: jnp.ndarray) -> jnp.ndarray:
        return jl.residuals(vv, RR, truth, rows, dt, sigma_v, sigma_t)

    return jax.vmap(lambda a, b: jax.jvp(residual, (v, R), (a, b))[1])(dv, dR)


def mhe_columns(run: MheRun, theta: np.ndarray, directions: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray | None, int]:
    """
    Returns the loss's residuals over a run of the MHE twin at the log-variances, their derivatives along directions of
    the log-variances by the implicit function theorem at each window's solution, carried from window to window
    (mhe.run, route implicit), and the windows that did not end at a fixed point (their next Gauss-Newton step above
    the policy's floor), where that derivative does not hold.
    Args:
        - run: the run
        - theta: the log-variances, (p,)
        - directions: rows of d theta, (k, p), or None for the residuals alone
    Returns:
        - r, (m,)
        - the derivatives of r, (k, m), or None
        - the windows not at a fixed point
    """
    from legged_estimation.differentiable import mhe

    truth = jax.tree_util.tree_map(jnp.asarray, run.truth)
    rows = jax.tree_util.tree_map(jnp.asarray, run.rows)
    tangents = None if directions is None else np.hstack([directions, np.zeros((len(directions), 1))])
    out = mhe.run(run.family, np.asarray(theta, dtype=float), run.steps, run.x0, run.P0, run.horizon, run.policy,
                  route="implicit", radius=run.radius, directions=tangents)
    v, R = jnp.asarray(out.x.v), jnp.asarray(out.x.R)
    r = _mhe_residual(v, R, truth, rows, run.dt, run.sigma_v, run.sigma_t)
    floor = getattr(run.policy, "floor", np.inf)
    unsettled = int(np.sum(~np.isfinite(out.residual_step) | (out.residual_step > floor)))
    if directions is None:
        return np.asarray(r), None, unsettled
    T = _mhe_along(v, R, jnp.moveaxis(out.dx.v, 1, 0), jnp.moveaxis(out.dx.R, 1, 0), truth, rows, run.dt,
                   run.sigma_v, run.sigma_t)
    return np.asarray(r), np.asarray(T), unsettled


def columns(f: Callable[[jnp.ndarray], jnp.ndarray], directions: jnp.ndarray) -> Callable:
    """
    Returns phi -> (f(phi), the derivatives of f along each direction, (k, m)): one primal, k tangents (jax.jacfwd's
    pushforward on a block of the identity).
    """
    def at(phi: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        return jax.vmap(lambda v: jax.jvp(f, (phi,), (v,)), out_axes=(None, 0))(directions)

    return at


def _serve(build: Callable, args: tuple, directions: np.ndarray, core: int | None, primal: bool,
           conn: object) -> None:
    """
    A worker: pins itself to its core, builds the residual and compiles its columns, then answers each phi with
    ("columns", (r or None, T)) until it receives None; ("ready", seconds) after the compilation, ("error", text) on a
    failure.
    """
    try:
        if core is not None and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {core})
        t0 = time.perf_counter()
        V = jnp.asarray(directions)
        step = jax.jit(columns(build(*args), V)).lower(jnp.zeros(V.shape[1])).compile()
        conn.send(("ready", time.perf_counter() - t0))
        while True:
            phi = conn.recv()
            if phi is None:
                break
            r, T = step(jnp.asarray(phi))
            conn.send(("columns", (np.asarray(r) if primal else None, np.asarray(T))))
    except Exception:  # noqa: BLE001 (the caller raises it)
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


def _serve_mhe(run: MheRun, directions: np.ndarray, core: int | None, primal: bool, conn: object) -> None:
    """
    A worker of MhePool: answers each theta with ("columns", (r or None, T, the windows not at a fixed point)) along
    its directions (mhe_columns) until it receives None; ("ready", 0.0) at its start, ("error", text) on a failure.
    """
    try:
        if core is not None and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {core})
        conn.send(("ready", 0.0))
        while True:
            theta = conn.recv()
            if theta is None:
                break
            r, T, unsettled = mhe_columns(run, theta, directions)
            conn.send(("columns", (r if primal else None, T, unsettled)))
    except Exception:  # noqa: BLE001 (the caller raises it)
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


class JacobianPool:
    """
    phi -> (r, J) of the residual a recipe builds, J's columns split over worker processes, one per core.
    Args:
        - build: the recipe, a function that pickles (a module's): build(*args) -> (phi -> r), traceable by JAX
        - args: its arguments, which pickle
        - q: the coordinates' dimension
        - workers: the processes, at most q
        - cores: the cores they are pinned to, in turn (default: the cores this process may run on)
    The workers start compiling at once; the first call waits for them (ready).
    """

    def __init__(self, build: Callable, args: tuple, q: int, workers: int, cores: list[int] | None = None):
        if cores is None:
            cores = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [None]
        eye = np.eye(q)
        self._spawn(_serve, lambda cols: (build, args, eye[cols]), q, workers, cores)

    def _spawn(self, target: Callable, args_of: Callable, q: int, workers: int, cores: list) -> None:
        """
        Starts the workers, q columns split over at most q of them: each runs target(*args_of(its columns), its core,
        whether it sends the residual, its end of a pipe), spawned.
        """
        workers = max(1, min(int(workers), q))
        context = multiprocessing.get_context("spawn")
        self.q = q
        self.split = np.array_split(np.arange(q), workers)
        self.compile_seconds: list[float] | None = None
        self._conns, self._procs = [], []
        for i, cols in enumerate(self.split):
            mine, theirs = context.Pipe()
            p = context.Process(target=target, args=(*args_of(cols), cores[i % len(cores)], i == 0, theirs),
                                daemon=True)
            p.start()
            theirs.close()
            self._conns.append(mine)
            self._procs.append(p)

    def _receive(self, conn: object, tag: str) -> object:
        """
        Waits for a worker's answer, and raises if the worker dies first: one killed before it took its end of the pipe
        leaves that end open here (spawn hands it over through this process), and a plain recv would wait for ever.
        """
        proc = self._procs[self._conns.index(conn)]
        while not conn.poll(1.0):
            if not proc.is_alive():
                raise RuntimeError(f"a Jacobian worker died, exit code {proc.exitcode} (-9: killed, the kernel's "
                                   "out-of-memory killer among others)")
        try:
            kind, payload = conn.recv()
        except EOFError as closed:
            proc.join(timeout=5)
            raise RuntimeError(f"a Jacobian worker died, exit code {proc.exitcode}") from closed
        if kind == "error":
            raise RuntimeError(f"a Jacobian worker failed:\n{payload}")
        if kind != tag:
            raise RuntimeError(f"a Jacobian worker answered {kind!r}, not {tag!r}")
        return payload

    def ready(self) -> list[float]:
        """
        Waits for every worker's compilation; returns each one's seconds from its start of the build.
        """
        if self.compile_seconds is None:
            self.compile_seconds = [float(self._receive(c, "ready")) for c in self._conns]
        return self.compile_seconds

    def __call__(self, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.ready()
        phi = np.asarray(phi, dtype=float)
        for c in self._conns:
            c.send(phi)
        parts = [self._receive(c, "columns") for c in self._conns]
        r = parts[0][0]
        J = np.empty((len(r), self.q))
        for cols, (_, T) in zip(self.split, parts, strict=True):
            J[:, cols] = T.T
        return r, J

    def close(self) -> None:
        """
        Stops the workers.
        """
        for c in self._conns:
            try:
                c.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p in self._procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
        for c in self._conns:
            c.close()
        self._conns, self._procs = [], []

    def __enter__(self) -> JacobianPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class MhePool(JacobianPool):
    """
    theta -> (r, J) of the loss through a run of a model's MHE twin, J's columns its derivatives along the rows of
    directions (q, p), split over worker processes that are not pinned (mhe_columns in each); unsettled holds the last
    call's windows not at a fixed point.
    Args:
        - run: the run
        - directions: rows of d theta, (q, p): a parameterization's coordinates (loss.Parameterization.directions)
        - workers: the processes, at most q
    """

    def __init__(self, run: MheRun, directions: np.ndarray, workers: int):
        directions = np.asarray(directions, dtype=float)
        self._spawn(_serve_mhe, lambda cols: (run, directions[cols]), len(directions), workers, [None])
        self.unsettled: int | None = None

    def __call__(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.ready()
        theta = np.asarray(theta, dtype=float)
        for c in self._conns:
            c.send(theta)
        parts = [self._receive(c, "columns") for c in self._conns]
        r = parts[0][0]
        J = np.empty((len(r), self.q))
        for cols, (_, T, _) in zip(self.split, parts, strict=True):
            J[:, cols] = T.T
        self.unsettled = parts[0][2]
        return r, J

    def __enter__(self) -> MhePool:
        return self
