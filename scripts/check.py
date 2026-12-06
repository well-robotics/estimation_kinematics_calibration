r"""
Runs the tests as separate pytest processes, one per group, so that no process loads two native back-ends (acados ships
its own libblasfeo.so.0, and CasADi's Fatrop plugin links conda's with the same SONAME).

    python scripts/check.py [--slow] [--only core,gn,fatrop,acados,jax] [-- pytest arguments]

Groups: core (no native back-end: the unit tests and the dataset tests), gn, fatrop, acados, and jax (the calibration's
twins, tests/differentiable). Slow tests run only with --slow.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from legged_estimation.paths import REPO_ROOT

GROUPS = {"core": "not (gn or fatrop or acados or jax)", "gn": "gn", "fatrop": "fatrop", "acados": "acados",
          "jax": "jax"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--slow", action="store_true")
    parser.add_argument("--only", default=",".join(GROUPS))
    parser.add_argument("pytest_args", nargs="*")
    args = parser.parse_args()
    groups = [g.strip() for g in args.only.split(",") if g.strip()]
    unknown = [g for g in groups if g not in GROUPS]
    if unknown or not groups:
        raise SystemExit(f"unknown --only group(s) {unknown}; choose from {', '.join(GROUPS)}")
    failed = []
    for group in groups:
        select = GROUPS[group] if args.slow else f"({GROUPS[group]}) and not slow"
        cmd = [sys.executable, "-m", "pytest", "-q", "-m", select, *args.pytest_args]
        print(f"== {group}: {' '.join(cmd[1:])}", flush=True)
        code = subprocess.run(cmd, cwd=REPO_ROOT).returncode
        if code == 5:
            print(f"== {group}: no tests")
        elif code != 0:
            failed.append(group)
    print("== failed groups:", failed or "none")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
