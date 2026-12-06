r"""
The results pages' tables and figures, from the runs of the matrix (scripts/run.py) and the calibration's fits
(scripts/train.py): each table into its page, docs/source/results/<page>.md, between "<!-- report: <name> -->" and
"<!-- /report -->", each figure into docs/figures/results_<page>/:

    python scripts/report.py b1 [--runs results/runs/<commit12>]
    python scripts/report.py g1 [--runs results/runs/<commit12>]
    python scripts/report.py calibration [--training results/training/<commit12>]

A run is the newest result of its name under --runs (default: the commit directory written last that holds the page's
runs, B1's or the G1's; for the calibration, B1's fits). A run that failed (scripts/run.py's failure.json) is shown with
its failure and drawn to its last step.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from legged_estimation.data.dataset import load_dataset_spec  # noqa: E402
from legged_estimation.evaluation import metrics  # noqa: E402
from legged_estimation.paths import REPO_ROOT, RESULTS  # noqa: E402

DOCS = REPO_ROOT / "docs"
RESULTS_DOCS = DOCS / "source" / "results"
ESTIMATORS = {"bloesch_ekf": "Bloesch EKF", "hartley_inekf": "Hartley InEKF", "bloesch_mhe_gn": "Bloesch MHE",
              "hartley_inmhe_gn": "Hartley InMHE"}  # the four on the custom kernel, by run suffix
COLOURS = {"bloesch_ekf": "#1f77b4", "hartley_inekf": "#d62728", "bloesch_mhe_gn": "#17becf",
           "hartley_inmhe_gn": "#ff7f0e", "truth": "#000000"}
B1_RUNS = ("bloesch_ekf", "hartley_inekf", "bloesch_mhe_gn", "hartley_inmhe_gn", "bloesch_mhe_gn_p3",
           "hartley_inmhe_gn_p3", "bloesch_mhe_fatrop", "hartley_inmhe_fatrop", "bloesch_mhe_acados",
           "hartley_inmhe_acados", "bloesch_mhe_reference_gn", "hartley_inmhe_reference_gn",
           "bloesch_mhe_reference_gn_n0", "hartley_inmhe_reference_gn_n0", "bloesch_ekf_hand_tuned",
           "hartley_inekf_hand_tuned", "bloesch_mhe_gn_hand_tuned", "hartley_inmhe_gn_hand_tuned",
           "bloesch_ekf_still15", "hartley_inekf_still15", "bloesch_mhe_gn_still15", "hartley_inmhe_gn_still15")
NO_TRUTH = ("g1_walk", "g1_run", "g1_tkd_clip1", "g1_side_flip", "g1_double_high_kick", "g1_merge2")
FIGURE_DPI = 110


class RunResult:
    """
    One run's result directory: its arrays, its numbers and segments where it has a truth, its failure if it failed.
    """

    def __init__(self, path: Path):
        self.path = path
        self.arrays = dict(np.load(path / "trajectory.npz"))

        def read(name: str) -> dict | None:
            return json.loads((path / name).read_text()) if (path / name).exists() else None

        self.numbers, self.segments, self.failure = read("numbers.json"), read("metrics.json"), read("failure.json")
        self.config = json.loads((path / "provenance.json").read_text())["config"]

    @property
    def trajectory(self) -> metrics.Trajectory:
        return metrics.Trajectory.from_arrays(self.arrays)


def newest_runs(runs: Path) -> dict[str, RunResult]:
    """
    Returns the newest result of every run name under a commit's directory of results/runs.
    """
    out: dict[str, Path] = {}
    for d in sorted(p for p in runs.iterdir() if p.is_dir() and (p / "trajectory.npz").exists()):
        out[d.name.split("Z-", 1)[1]] = d  # sorted by UTC, so the last of a name is its newest
    return {name: RunResult(d) for name, d in out.items()}


def newest_commit(kind: str, prefix: str, part: str = "") -> Path:
    """
    Returns the commit directory of results/<kind> written last among those that hold a result named <prefix>...,
    with part in its name: a page is never written from a directory that holds none of its results.
    """
    dirs = [d for d in (RESULTS / kind).iterdir()
            if d.is_dir() and any(r.name.split("Z-", 1)[-1].startswith(prefix) and part in r.name for r in d.iterdir())]
    if not dirs:
        raise SystemExit(f"no results under results/{kind} named {prefix}*{part}*")
    return max(dirs, key=lambda d: d.stat().st_mtime)


def write_table(page: str, name: str, text: str) -> None:
    """
    Writes a table into its page between its markers, which the page must hold.
    """
    path = RESULTS_DOCS / f"{page}.md"
    body = path.read_text()
    pattern = re.compile(rf"(<!-- report: {re.escape(name)} -->\n).*?(<!-- /report -->)", re.S)
    if not pattern.search(body):
        raise SystemExit(f"{path.relative_to(REPO_ROOT)} has no markers for {name}")
    path.write_text(pattern.sub(lambda m: m.group(1) + text.rstrip("\n") + "\n" + m.group(2), body))


def figure_path(page: str, name: str) -> Path:
    out = DOCS / "figures" / page
    out.mkdir(parents=True, exist_ok=True)
    return out / f"{name}.png"


def save(fig: plt.Figure, page: str, name: str) -> None:
    fig.tight_layout()
    fig.savefig(figure_path(page, name), dpi=FIGURE_DPI)
    plt.close(fig)


def cell(value: float | None, digits: int = 2) -> str:
    return "-" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def failure_cell(run: RunResult, dt: float) -> str:
    if run.failure is None:
        return ""
    t = (run.failure["k"]) * dt
    return f"failed at {t:.1f} s ({run.failure['error'].split(':')[0]})"


def b1_table(runs: dict[str, RunResult]) -> str:
    """
    The B1 runs' numbers (evaluation/metrics.py summarize, solver_numbers).
    """
    lines = ["| run | vel all / trot, cm/s | roll / pitch trot, deg | NEES vel | drift, % of distance | yaw, deg | z end, cm "
             "| solver ms p50 / p99 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for suffix in B1_RUNS:
        run = runs.get(f"b1_{suffix}")
        if run is None:
            lines.append(f"| {suffix} | not run | | | | | | |")
            continue
        n = run.numbers or {}
        if not n:
            lines.append(f"| {suffix} | {failure_cell(run, load_dataset_spec('b1').dt_s)} | | | | | | |")
            continue
        solver = f"{cell(n.get('ms'))} / {cell(n.get('ms99'))}" if n.get("ms") is not None else "-"
        lines.append(f"| {suffix} | {cell(n['vel_all'])} / {cell(n['vel_trot'])} | {cell(n['tilt_trot'][0])} / "
                     f"{cell(n['tilt_trot'][1])} | {cell(n['nees_vel'])} | {cell(n['hdrift'])} | {cell(n['yaw'], 1)} "
                     f"| {cell(n['z_end'], 1)} | {solver} |")
    return "\n".join(lines)


def b1_figures(runs: dict[str, RunResult]) -> None:
    """
    B1's trajectory, height, velocity error, tilt error and velocity NEES over the log, the four estimators and the
    truth, the still window shaded.
    """
    from legged_estimation.pipeline import load_recording

    from legged_estimation.data.preprocessing import still_slice

    rec = load_recording("b1")
    truth, spec, dt = rec.truth, rec.spec, rec.sensors.dt
    window = still_slice(rec.sensors, spec)
    still = (window.start * dt, window.stop * dt)  # the start-up still window the runs start from
    four = {s: runs[f"b1_{s}"] for s in ESTIMATORS if f"b1_{s}" in runs}
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.plot(truth.p[:, 0], truth.p[:, 1], color=COLOURS["truth"], lw=1.2, label="motion capture")
    for s, run in four.items():
        ax.plot(run.arrays["p"][:, 0], run.arrays["p"][:, 1], color=COLOURS[s], lw=0.8, label=ESTIMATORS[s])
    ax.set_xlabel("x, m")
    ax.set_ylabel("y, m")
    ax.axis("equal")
    ax.legend(fontsize=8)
    save(fig, "results_b1", "trajectory")
    fig, axes = plt.subplots(4, 1, figsize=(10, 9.5), sharex=True)
    t_truth = np.arange(len(truth.p)) * dt
    axes[0].plot(t_truth, truth.p[:, 2], color=COLOURS["truth"], lw=1.0, label="motion capture")
    for s, run in four.items():
        traj = run.trajectory
        t = (traj.k0 + np.arange(len(traj.p))) * dt
        axes[0].plot(t, traj.p[:, 2], color=COLOURS[s], lw=0.7, label=ESTIMATORS[s])
        e = metrics.body_velocity(traj, truth, dt) - truth.v_b[traj.k0:traj.k0 + len(traj.p)]
        axes[1].plot(t, 100.0 * np.linalg.norm(e, axis=1), color=COLOURS[s], lw=0.5)
        phi = metrics.attitude_error_world(traj.R, truth.R_WB[traj.k0:traj.k0 + len(traj.p)])
        tilt = np.rad2deg(np.linalg.norm(phi[:, :2] - phi[: int(spec.evaluation.tilt_offset_s / dt), :2].mean(0),
                                         axis=1))
        axes[2].plot(t, tilt, color=COLOURS[s], lw=0.5)
        if traj.P_vth is not None:
            _, nees_v = metrics.nees(traj, truth, spec.evaluation, dt, np.zeros(2))
            k = int(1.0 / dt)
            smooth = np.convolve(np.nan_to_num(nees_v), np.ones(k) / k, mode="same")
            axes[3].semilogy(t, smooth, color=COLOURS[s], lw=0.7)
    axes[3].axhline(3.0, color="0.5", lw=0.8, ls="--")
    labels = ("height, m", "velocity error, cm/s", "tilt error, deg", "velocity NEES, 1 s mean")
    for ax, label in zip(axes, labels, strict=True):
        ax.axvspan(*still, color="0.9")
        ax.set_ylabel(label)
    axes[0].legend(fontsize=8, ncol=5)
    axes[-1].set_xlabel("time, s")
    save(fig, "results_b1", "over_the_log")


def take_names(split: str) -> list[str]:
    from legged_estimation.config import load_yaml
    from legged_estimation.paths import CONFIGS

    plan = load_yaml(CONFIGS / "g1_takes.yaml")
    return [f"g1_{bag}_take{i}" for bag, b in plan["bags"].items() if b["split"] == split
            for i in range(1, len(b["takes"]) + 1)]


def g1_tables(runs: dict[str, RunResult]) -> dict[str, str]:
    """
    The G1's tables: per estimator, the takes' medians by split; every take's skill; the logs without a truth.
    """
    splits = {"training": take_names("train"), "held out": take_names("held_out")}
    variants = [(f"{s}{v}", f"{ESTIMATORS[s]}{label}") for s in ESTIMATORS
                for v, label in (("", ""), ("_p3", ", p3"), ("_23dof", ", 23-DoF"))
                if not (v == "_p3" and "mhe" not in s)]
    variants += [(f"{mhe}_{solver}", f"{name}, {solver}") for mhe, name in (("bloesch_mhe", "Bloesch MHE"),
                                                                              ("hartley_inmhe", "Hartley InMHE"))
                 for solver in ("fatrop", "acados")]

    def part(run: RunResult | None, name: str, key: str) -> float | None:
        if run is None or run.segments is None or name not in run.segments:
            return None
        value = run.segments[name][key]
        return 100.0 * value if key.startswith("vel") else value

    def median(values: list) -> float | None:
        values = [v for v in values if v is not None and np.isfinite(v)]
        return float(np.median(values)) if values else None

    summary = ["| estimator | training skill, cm/s | held-out skill | held-out stance | held-out skill NEES "
               "| failed |", "| --- | --- | --- | --- | --- | --- |"]
    for v, label in variants:
        got = {split: [runs.get(f"{take}_{v}") for take in takes] for split, takes in splits.items()}
        failed = sum(1 for takes in got.values() for r in takes if r is not None and r.failure is not None)
        missing = sum(1 for takes in got.values() for r in takes if r is None)
        summary.append(f"| {label} | {cell(median([part(r, 'skill', 'vel_body_rmse_norm') for r in got['training']]))}"
                       f" | {cell(median([part(r, 'skill', 'vel_body_rmse_norm') for r in got['held out']]))}"
                       f" | {cell(median([part(r, 'stand', 'vel_body_rmse_norm') for r in got['held out']]), 3)}"
                       f" | {cell(median([part(r, 'skill', 'nees_vel_mean') for r in got['held out']]), 1)}"
                       f" | {failed}" + (f" ({missing} not run)" if missing else "") + " |")
    takes = ["| take | split | " + " | ".join(ESTIMATORS.values()) + " |", "| --- | --- |" + " --- |" * 4]
    for split, names in splits.items():
        for take in names:
            cells = [cell(part(runs.get(f"{take}_{s}"), "skill", "vel_body_rmse_norm")) for s in ESTIMATORS]
            takes.append(f"| {take.removeprefix('g1_')} | {split} | " + " | ".join(cells) + " |")
    logs = ["| log | " + " | ".join(ESTIMATORS.values()) + " |", "| --- |" + " --- |" * 4]
    for log in NO_TRUTH:
        spec = load_dataset_spec(log)
        a, b = metrics.segments(spec.evaluation, spec.dt_s)[spec.evaluation.results_segment]
        cells = []
        for s in ESTIMATORS:
            run = runs.get(f"{log}_{s}")
            if run is None:
                cells.append("not run")
                continue
            p, k0 = run.arrays["p"], int(run.arrays["k0"])
            rows = slice(max(a - k0, 0), min(b - k0, len(p)))
            t, z = np.arange(len(p))[rows] * spec.dt_s, p[rows, 2]
            drift = 100.0 * float(np.polyfit(t, z, 1)[0]) if len(t) > 1 and np.isfinite(z).all() else None
            cells.append(f"{cell(drift)}" + (f", {failure_cell(run, spec.dt_s)}" if run.failure else ""))
        logs.append(f"| {log.removeprefix('g1_')} | " + " | ".join(cells) + " |")
    return {"g1_summary": "\n".join(summary), "g1_takes": "\n".join(takes), "g1_logs": "\n".join(logs)}


def g1_figures(runs: dict[str, RunResult]) -> None:
    """
    The G1's walk and run over their results segments seen from above and in height, the four estimators, each in its
    own frame from the start.
    """
    for log in ("g1_walk", "g1_run"):
        spec = load_dataset_spec(log)
        a, b = metrics.segments(spec.evaluation, spec.dt_s)[spec.evaluation.results_segment]
        fig, (top, side) = plt.subplots(1, 2, figsize=(11, 4.5))
        for s, label in ESTIMATORS.items():
            run = runs.get(f"{log}_{s}")
            if run is None:
                continue
            p, k0 = run.arrays["p"], int(run.arrays["k0"])
            rows = slice(max(a - k0, 0), min(b - k0, len(p)))
            top.plot(p[rows, 0], p[rows, 1], color=COLOURS[s], lw=0.8, label=label)
            side.plot((k0 + np.arange(len(p))[rows]) * spec.dt_s, p[rows, 2], color=COLOURS[s], lw=0.8)
        top.set_xlabel("x, m")
        top.set_ylabel("y, m")
        top.axis("equal")
        top.legend(fontsize=8)
        side.set_xlabel("time, s")
        side.set_ylabel("height from the start, m")
        save(fig, "results_g1", log.removeprefix("g1_"))


def calibration_figure(training: Path) -> None:
    """
    The newest fit's loss over its steps per (model, route, start): both models, both bad starts, both routes.
    """
    latest: dict[tuple[str, str, str], dict] = {}
    for d in sorted(training.iterdir()):
        h = d / "history.json"
        if not h.exists() or "_fit_" not in d.name or "lbfgs" in d.name:
            continue
        history = json.loads(h.read_text())
        if history.get("route") == "takes":
            continue
        route = "MHE" if history.get("route") == "mhe" else "EKF"
        latest[(history["family"], route, history["start"])] = history
    if not latest:
        raise SystemExit(f"{training} holds no fit of B1's noise: name its directory with --training")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for (family, route, start), history in sorted(latest.items()):
        ax = axes[0 if family == "hartley" else 1]
        ls = "-" if start == "pretuning" else "--"
        ax.semilogy(history["loss"], ls=ls, color="#ff7f0e" if route == "MHE" else "#1f77b4", lw=1.2,
                    label=f"{route}, from {start}")
    for ax, name in zip(axes, ("Hartley", "Bloesch"), strict=True):
        ax.set_title(name)
        ax.set_xlabel("LM step")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("loss")
    save(fig, "results_calibration", "losses")


def main() -> int:
    """
    Writes one page's tables and figures.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("page", choices=("b1", "g1", "calibration"))
    parser.add_argument("--runs", type=Path, default=None, help="a commit's directory of results/runs")
    parser.add_argument("--training", type=Path, default=None, help="a commit's directory of results/training")
    args = parser.parse_args()
    if args.page == "calibration":
        calibration_figure(args.training or newest_commit("training", "b1_", "_fit_"))
        return 0
    runs = newest_runs(args.runs or newest_commit("runs", f"{args.page}_"))
    if args.page == "b1":
        write_table("b1", "b1_runs", b1_table(runs))
        b1_figures(runs)
    else:
        for name, text in g1_tables(runs).items():
            write_table("g1", name, text)
        g1_figures(runs)
    print(f"{args.page}: {len(runs)} runs read")
    return 0


if __name__ == "__main__":
    sys.exit(main())
