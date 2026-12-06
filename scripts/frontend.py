r"""
The contact front end's checks on a new robot's log (data/frontend.py; docs/contact.md), each written with its
provenance to results/frontend/<commit12>/<UTC>-<check>/<check>.json:

    python scripts/frontend.py forces [--dataset b1]     its normal forces' modes per foot, where the thresholds go
    python scripts/frontend.py armature [--labels truth] the armature fitted on the swing phases, the front end's own
    python scripts/frontend.py sweep [--jobs 20]         the contact point, the forces and the IMU mounting on the G1
    python scripts/frontend.py sweep --points sole --forces share --mountings measured --estimators hartley_inmhe_gn

Neither of the first two needs a truth: the armature on the front end's own labels is for a robot without motion
capture; --labels truth fits it on the truth's stance labels instead. The truth's labels and the robot's reading are
read here, never by an estimator.

The sweep runs the filters (SWEEP_ESTIMATORS) with B1's calibrated noise over every combination of the contact points
(SWEEP_POINTS), the front end's forces (SWEEP_FORCES) and the IMU mounting (SWEEP_MOUNTINGS) on the G1's logs:
configs/g1_takes.yaml's training takes, scored against their truth over the skill and the stance, and the logs without
a truth, whose height drift over their results segment it reports; the held-out takes only have their start checked
(data/preprocessing.py startup_refusal, as online.py refuses one), and their truth is not read. The truth of a take
holds the base's pose and twist in the IMU's own axes, which neither the point nor the mounting moves.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import sys
from dataclasses import asdict, replace

import numpy as np

from legged_estimation import provenance
from legged_estimation.config import load_yaml
from legged_estimation.data import frontend as fe
from legged_estimation.data.dataset import (FRONTEND_FORCES, LOAD_SHARES, load_dataset_spec, load_estimation,
                                            load_robot_settings, steps, with_noise)
from legged_estimation.data.log import Recording
from legged_estimation.data.preprocessing import startup_refusal, still_slice, still_window
from legged_estimation.evaluation import contact_labels as cl
from legged_estimation.evaluation.metrics import Trajectory, evaluate, segments
from legged_estimation.paths import CONFIGS
from legged_estimation.pipeline import (build_estimator, build_inputs, initial_estimate, load_recording, load_run,
                                        run_estimator, start_transform)
from legged_estimation.robot.description import load_robot

CHECKS = ("forces", "armature", "sweep")
FORCE_BIN_N = 10.0  # the histogram's bin of normal force, N
# The sweep's contact points: each foot's offset in its offset frame, the G1's sole frames LL_FOOT and LR_FOOT (0.04 0
# -0.037 in the ankle-roll link): below the ankle, at the sole frame, at the toe (robots/g1_29dof/robot.yaml)
SWEEP_POINTS = {"below_ankle": (-0.04, 0.0, 0.0), "sole": (0.0, 0.0, 0.0), "toe": (0.08, 0.0, 0.0)}
# its forces, N: the entry, the exit, the probability's centre and scale; share, SHARE_OF's shares of the still window's
# load per contact (robot.yaml load_shares), which each run sets at its own (data/frontend.py at_load)
SWEEP_FORCES = {"100_50_100": (100.0, 50.0, 100.0, 15.0), "80_40_80": (80.0, 40.0, 80.0, 15.0), "share": None}
SHARE_OF = "b1"
SWEEP_MOUNTINGS = ("measured", "nominal")  # the dataset's IMU mounting (its overrides), the description's own B
SWEEP_ESTIMATORS = ("hartley_inekf", "bloesch_ekf")
NOISE_OF = "b1"  # the sweep's noise: this robot's calibrated, with the log's robot's prior
TAKES = CONFIGS / "g1_takes.yaml"
NO_TRUTH = ("g1_walk", "g1_run", "g1_tkd_clip1", "g1_side_flip", "g1_double_high_kick", "g1_merge2")


def forces(recording: Recording, trace: fe.FrontendTrace, max_lag: int) -> dict:
    """
    The normal forces with no truth: per foot over the results segment their histogram, its two modes (swing and
    stance) and the valley between them, where the entry and exit forces go (docs/contact.md); the mass the forces carry
    over the still window; and where the log has the robot's own reading, the fit to it per segment, over the samples
    whose every lag tried the front end holds (it starts at the still window's start).
    """
    log, spec = recording.sensors, recording.spec
    seg = segments(spec.evaluation, log.dt)
    a, b = seg[spec.evaluation.results_segment]
    still = slice(*(steps(t, log.dt, f"{spec.name} still_window_s") for t in spec.still_window_s))
    out = {"segment": spec.evaluation.results_segment, "bin_n": FORCE_BIN_N,
           "still_window_mass_kg": float(trace.normal_n[still].sum(axis=1).mean() / 9.81),
           "still_window_n": trace.normal_n[still].mean(axis=0).tolist()}
    for i, name in enumerate(log.robot.contact_names):
        f = trace.normal_n[a:b, i]
        edges = np.arange(np.floor(f.min() / FORCE_BIN_N), np.ceil(f.max() / FORCE_BIN_N) + 1) * FORCE_BIN_N
        counts, _ = np.histogram(f, bins=edges)
        smooth = np.convolve(counts, np.ones(5) / 5, mode="same")
        centres = edges[:-1] + FORCE_BIN_N / 2
        swing = int(np.argmax(np.where(centres < np.median(f), smooth, -1)))
        stance = int(np.argmax(np.where(centres > np.median(f), smooth, -1)))
        valley = swing + int(np.argmin(smooth[swing:stance + 1]))
        floor = smooth[valley]
        plateau = np.flatnonzero(smooth[swing:stance + 1] <= 2.0 * max(floor, 1.0)) + swing
        out[name] = {"percentiles_n": dict(zip(("1", "5", "25", "50", "75", "95", "99"),
                                               np.percentile(f, [1, 5, 25, 50, 75, 95, 99]).round(1).tolist())),
                     "swing_mode_n": float(centres[swing]), "stance_mode_n": float(centres[stance]),
                     "valley_n": float(centres[valley]),
                     "within_twice_the_valley_n": [float(centres[plateau[0]]), float(centres[plateau[-1]])],
                     "histogram": {"edges_n": edges.tolist(), "counts": counts.tolist()}}
    if log.contact_signal is not None:
        held = np.flatnonzero(np.isfinite(trace.normal_n).all(axis=1))
        first, last = int(held[0]) + max_lag, int(held[-1]) + 1 - max_lag
        fits = {}
        for name, (lo, hi) in seg.items():
            lo, hi = max(lo, first), min(hi, last)
            if hi - lo > 2 * max_lag + 1:  # a segment the front end holds, with room for the lags
                fits[name] = cl.force_fit(trace.normal_n, log.contact_signal, slice(lo, hi), max_lag)
        out["against_the_reading"] = fits
    return out


def armature(recording: Recording, margin: int | None, labels: str) -> dict:
    """
    The armature by depth along the contacts' chains (data/frontend.py fit_armature): with labels "frontend" (the
    default: no motion capture) the front end's own fixed point, from none and from twice the robot's, at the margin
    (default four of the observer's time constants) and twice it, over the log after the still window and over the
    trot; with labels "truth" the truth's labels over the trot and each of its thirds. With the robot's values and the
    joints of each depth.
    """
    log, spec = recording.sensors, recording.spec
    sw = still_window(log, spec)
    after = slice(sw.end, log.steps)
    segment = "trot" if "trot" in spec.evaluation.timeline_s else spec.evaluation.results_segment
    a, b = segments(spec.evaluation, log.dt)[segment]
    margin = fe.fit_margin(spec.frontend.gain_per_s, log.dt) if margin is None else margin
    out = {"margin": margin}
    if labels == "truth":
        edges = np.linspace(a, b, 4).round().astype(int)
        windows = {"trot": (a, b), "trot_1": edges[0:2], "trot_2": edges[1:3], "trot_3": edges[2:4]}
        for name, (lo, hi) in windows.items():
            out[name] = fe.fit_armature(log, spec.frontend, sw.accel_scale, labels=recording.truth.contact,
                                        margin=margin, window=slice(int(lo), int(hi))).by_depth
    else:
        twice = {n: 2.0 * v for n, v in spec.frontend.armature_kgm2.items()}
        for m in (margin, 2 * margin):
            for start_name, initial in (("none", None), ("twice_the_robot", twice)):
                fit = fe.fit_armature(log, spec.frontend, sw.accel_scale, margin=m, window=after, initial=initial,
                                      still=still_slice(log, spec))
                out[f"margin_{m}_from_{start_name}"] = {"by_depth": fit.by_depth, "iterations": fit.iterations,
                                                        "converged": fit.converged, "history": fit.history}
        fit = fe.fit_armature(log, spec.frontend, sw.accel_scale, margin=margin, window=slice(a, b),
                              still=still_slice(log, spec))
        out[segment] = {"by_depth": fit.by_depth, "iterations": fit.iterations, "converged": fit.converged}
    depths = fe.joint_depths(fe.frontend_models(log.robot, spec.frontend)[1])
    out["joints_by_depth"] = {d: [log.robot.joint_names[i] for i in joints] for d, joints in depths.items()}
    out["robot"] = {d: spec.frontend.armature_kgm2[log.robot.joint_names[joints[0]]] for d, joints in depths.items()}
    return out


def still_load(recording: Recording) -> float:
    """
    A log's still window's load per contact (data/frontend.py still_load), N: the front end's, from the window's start.
    """
    log, spec = recording.sensors, recording.spec
    window = still_slice(log, spec)
    trace = fe.run_frontend(log, spec.frontend, still_window(log, spec).accel_scale, start=window.start,
                            where=spec.name, still=window)
    return fe.still_load(trace.normal_n, window)


def sweep_recording(dataset: str, offset_m: tuple[float, float, float], mounting: str,
                    forces: tuple[float, ...] | None) -> Recording:
    """
    A log read with another contact point, IMU mounting and front end's forces (SWEEP_POINTS, SWEEP_MOUNTINGS,
    FRONTEND_FORCES in newtons, or None for SHARE_OF's load shares): its store's truth as it is, whose base is in the
    IMU's own axes and does not move with them; its feet, placed at the import's point and mounting, are not read here.
    """
    own = load_recording(dataset)
    rpy = own.spec.imu.mounting_rpy_rad if mounting == "measured" else (0.0, 0.0, 0.0)
    shares = load_robot_settings(SHARE_OF).frontend.load_shares
    frontend = dict(zip(FRONTEND_FORCES, map(float, forces))) if forces is not None else \
        {"load_shares": dict(zip(LOAD_SHARES, shares))}
    spec = load_dataset_spec(dataset, overrides={"imu": {"mounting_rpy_rad": [float(v) for v in rpy]},
                                                 "frontend": frontend})
    base = load_robot(spec.robot, imu_rpy_rad=rpy)
    robot = replace(base, contacts=tuple(replace(c, offset_m=np.asarray(offset_m, dtype=float)) for c in base.contacts))
    return replace(own, sensors=replace(own.sensors, robot=robot), spec=spec)


def _sweep_one(job: dict) -> dict:
    """
    One log under one setting of the sweep: whether its start holds (the online refusal), and with score, each filter's
    numbers over its segments, or the error it stopped with.
    """
    dataset, point, mounting = job["dataset"], job["point"], job["mounting"]
    out = dict(job)
    recording = sweep_recording(dataset, SWEEP_POINTS[point], mounting, job["forces"])
    if job["forces"] is None:  # the shares: the forces at this log's load, at this point and mounting
        load = still_load(recording)
        out["still_load_n"] = load
        at = fe.at_load(recording.spec.frontend, load)
        out["forces"] = [getattr(at, key) for key in FRONTEND_FORCES]
    log, spec = recording.sensors, recording.spec
    inputs = build_inputs(recording)[1]
    window = still_slice(log, spec)
    out["refusal"] = startup_refusal(log.acc[window], log.gyro[window], inputs.contact[window.stop - 1],
                                     inputs.contacts)
    out["stance_share"] = float(inputs.contact[window.stop:].mean())
    if not job["score"]:
        return out
    for name in job["estimators"]:
        config = load_run(f"{dataset}_{name}")
        family = config.settings["family"]
        noise = load_estimation(NOISE_OF, family)
        values = with_noise(load_estimation(spec.robot, family), noise.imu, noise.slip, noise.kinematics)
        try:
            k0, x0, P0 = initial_estimate(config, recording, inputs, values)
            world = start_transform(recording, k0) if config.frame == "origin" and recording.truth is not None else None
            run = run_estimator(build_estimator(config, values), inputs, x0, P0, k0, None, world)
        except Exception as error:  # a run that stops is recorded, never dropped
            out[name] = {"error": f"{type(error).__name__}: {error}"}
            continue
        if recording.truth is not None:
            parts = evaluate(Trajectory.from_arrays(run.arrays()), recording.truth, spec.evaluation, log.dt,
                             inputs.stance)
            out[name] = {part: {"vel_cm_s": 100.0 * parts[part]["vel_body_rmse_norm"],
                                "tilt_deg": parts[part]["tilt_rmse_deg"],
                                "nees_vel": parts[part].get("nees_vel_mean")}
                         for part in ("skill", "stand") if part in parts}
        else:  # the height's least-squares slope over the results segment, cm/s
            a, b = segments(spec.evaluation, log.dt)[spec.evaluation.results_segment]
            rows = slice(max(a - k0, 0), b - k0)
            t, z = np.arange(len(run.p))[rows] * log.dt, run.p[rows, 2]
            finite = bool(np.isfinite(z).all())
            out[name] = {"height_drift_cm_s": 100.0 * float(np.polyfit(t, z, 1)[0]) if finite else None,
                         "finite": finite}
    return out


def sweep_summary(rows: list[dict], estimators: list[str]) -> list[dict]:
    """
    Per setting of the sweep: the refused starts over every log, each filter's errors and its medians over the training
    takes (the skill's and the stance's velocity, the skill's NEES), and its height drift on each log without a truth.
    """
    out = []
    keys = sorted({(r["point"], r["forces_name"], r["mounting"]) for r in rows})
    for point, forces, mounting in keys:
        mine = [r for r in rows if (r["point"], r["forces_name"], r["mounting"]) == (point, forces, mounting)]
        s = {"point": point, "forces": forces, "mounting": mounting,
             "refused": sorted(r["dataset"] for r in mine if r["refusal"])}
        for name in estimators:
            runs = [r for r in mine if name in r]
            s[name] = {"errors": sorted(r["dataset"] for r in runs if "error" in r[name])}
            scored = [r[name] for r in runs if "skill" in r[name]]
            for part, key in (("skill", "vel_cm_s"), ("stand", "vel_cm_s"), ("skill", "nees_vel")):
                values = [x[part][key] for x in scored if part in x and x[part][key] is not None]
                s[name][f"{part}_{key}_median"] = float(np.median(values)) if values else None
            s[name]["height_drift_cm_s"] = {r["dataset"]: r[name].get("height_drift_cm_s") for r in runs
                                            if "height_drift_cm_s" in r[name]}
        out.append(s)
    return out


def sweep(jobs: int, points: list[str], forces: list[str], mountings: list[str], estimators: list[str]) -> dict:
    """
    The sweep over the G1's logs (the module's docstring) for the settings and estimators named, its rows and its
    summary.
    """
    plan = load_yaml(TAKES)
    takes = {f"g1_{bag}_take{i}": b["split"] for bag, b in plan["bags"].items() for i in range(1, len(b["takes"]) + 1)}
    share = load_robot_settings(SHARE_OF).frontend.load_shares
    share_load = still_load(load_recording(SHARE_OF))
    logs = [(d, split == "train") for d, split in takes.items()] + [(d, True) for d in NO_TRUTH]
    todo = [{"dataset": d, "point": p, "forces_name": f, "forces": SWEEP_FORCES[f], "share": share, "mounting": m,
             "score": scored, "estimators": estimators}
            for d, scored in logs for p in points for f in forces for m in mountings]
    spawn = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=jobs, mp_context=spawn) as pool:
        rows = list(pool.map(_sweep_one, todo, chunksize=1))
    return {"share_of": SHARE_OF, "share_load_n": share_load, "share": dict(zip(LOAD_SHARES, share)),
            "noise_of": NOISE_OF, "estimators": estimators, "summary": sweep_summary(rows, estimators), "rows": rows}


def main() -> int:
    """
    Runs one check and writes its result.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("check", choices=CHECKS)
    parser.add_argument("--dataset", default="b1")
    parser.add_argument("--robot", default=None, help="the robot to read the log through (default: the dataset's)")
    parser.add_argument("--fit-margin", type=int, default=None,
                        help="samples from a transition left out of the armature's fit (default: four of the "
                             "observer's time constants)")
    parser.add_argument("--max-lag", type=int, default=10, help="samples of lag the force fit tries")
    parser.add_argument("--labels", choices=("frontend", "truth"), default="frontend",
                        help="whose swing samples the armature is fitted on")
    parser.add_argument("--jobs", type=int, default=20, help="the sweep's worker processes")
    parser.add_argument("--points", nargs="+", choices=list(SWEEP_POINTS), default=list(SWEEP_POINTS))
    parser.add_argument("--forces", nargs="+", choices=list(SWEEP_FORCES), default=list(SWEEP_FORCES))
    parser.add_argument("--mountings", nargs="+", choices=SWEEP_MOUNTINGS, default=list(SWEEP_MOUNTINGS))
    parser.add_argument("--estimators", nargs="+", default=list(SWEEP_ESTIMATORS),
                        help="the runs <log>_<estimator> of configs/runs.yaml the sweep scores")
    args = parser.parse_args()
    if args.check == "sweep":
        record = provenance.start("frontend", "sweep", config=vars(args) | {"offsets_m": SWEEP_POINTS,
                                                                           "forces_n": SWEEP_FORCES},
                                  argv=sys.argv, dataset="g1_takes", robot="g1_29dof")
        out = sweep(args.jobs, args.points, args.forces, args.mountings, args.estimators)
        path = provenance.write_result(provenance.finish(record), {"sweep.json": json.dumps(out, indent=1).encode()})
        print(json.dumps(out["summary"], indent=1)[:20000])
        print(f"results: {path}")
        return 0
    recording = load_recording(args.dataset, args.robot)
    if recording.truth is None and args.check == "armature" and args.labels == "truth":
        raise SystemExit(f"{args.dataset} has no truth's labels to fit the armature on")
    record = provenance.start("frontend", args.check, config=vars(args) | {"frontend": asdict(recording.spec.frontend)},
                              argv=sys.argv, dataset=args.dataset, robot=recording.spec.robot)
    if args.check == "forces":
        sw = still_window(recording.sensors, recording.spec)
        trace = fe.run_frontend(recording.sensors, recording.spec.frontend, sw.accel_scale, start=sw.start,
                                where=args.dataset, still=still_slice(recording.sensors, recording.spec))
        out = forces(recording, trace, args.max_lag)
    else:
        out = armature(recording, args.fit_margin, args.labels)
    path = provenance.write_result(provenance.finish(record),
                                   {f"{args.check}.json": json.dumps(out, indent=1).encode()})
    print(json.dumps(out, indent=1)[:4000])
    print(f"results: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
