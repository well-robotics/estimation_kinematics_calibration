r"""
Runs runs of the matrix (configs/runs.yaml) by name or pattern over their datasets, scores each against the truth where
the dataset has one, and writes the results:

    python scripts/run.py b1_bloesch_ekf b1_hartley_inekf [--jobs 4]
    python scripts/run.py 'g1_*_hartley_inekf' --jobs 8
    python scripts/run.py --list ['b1_*']

results/runs/<commit12>/<UTC>-<name>/ holds trajectory.npz, and with a truth metrics.json (every segment's metrics) and
numbers.json (the headline numbers), beside provenance.json (the effective configuration, the commit, the inputs'
digests). A run whose estimator raises is kept to the step before, with failure.json (the sample and the error), and
scored over what it covers. Each configuration runs in a process of its own, since a process holds at most one native
back-end.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import io
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from legged_estimation import provenance
from legged_estimation.data.dataset import load_dataset_spec
from legged_estimation.pipeline import load_run, load_runs, resolved_solver, run_config, score


def run_one(name: str) -> Path:
    """
    Runs one run of the matrix in this process and writes its result.
    Args:
        - name: the run's name
    Returns:
        - the result directory
    """
    config = load_run(name)
    robot = config.robot or load_dataset_spec(config.dataset).robot
    record = provenance.start("runs", name, config={**asdict(config), **resolved_solver(config)},
                              argv=sys.argv, dataset=config.dataset, robot=robot)
    files = {}
    run, recording, inputs = run_config(config, keep_failure=True)
    if run.failure is not None:
        files["failure.json"] = json.dumps(run.failure, indent=1).encode()
        print(f"{name} failed: {run.failure}")
    if recording.truth is not None and len(run.p) > 0:
        try:
            metrics, numbers = score(run, recording, inputs)
        except (KeyError, ValueError) as error:  # a failed run that ends before a segment the numbers read
            metrics, numbers = None, None
            print(f"{name}: not scored, {type(error).__name__}: {error}")
        if metrics is not None:
            files |= {"metrics.json": json.dumps(metrics, indent=1).encode(),
                      "numbers.json": json.dumps(numbers, indent=1).encode()}
            print(json.dumps(numbers, indent=1))
    record = provenance.finish(record)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **run.arrays())
    return provenance.write_result(record, {"trajectory.npz": buffer.getvalue(), **files})


def select(patterns: list[str]) -> list[str]:
    """
    Returns the runs the names or patterns match, in the matrix's order; a pattern that matches none is refused.
    """
    names = list(load_runs())
    out = []
    for pattern in patterns:
        matched = fnmatch.filter(names, pattern)
        if not matched:
            raise SystemExit(f"no run matches {pattern!r} (scripts/run.py --list)")
        out += [n for n in matched if n not in out]
    return out


def main() -> int:
    """
    Runs the runs on the command line, each in its own process when there are several.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="*", help="run names or patterns of configs/runs.yaml")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--list", action="store_true", help="list the runs the patterns match (default: all)")
    args = parser.parse_args()
    if args.list:
        print("\n".join(select(args.runs or ["*"])))
        return 0
    if not args.runs:
        parser.error("give at least one run name or pattern, or --list")
    names = select(args.runs)
    if len(names) == 1:
        print(f"results: {run_one(names[0])}")
        return 0

    def child(name: str) -> tuple[str, int]:
        return name, subprocess.run([sys.executable, __file__, name]).returncode

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        failed = [n for n, code in pool.map(child, names) if code]
    print("failed:", failed or "none")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
