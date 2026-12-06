r"""
What produced a result: one record, written beside every result directory in results/ (runs, training, frontend, g1).

A record holds the command line and the effective configuration; the repository's commit and its uncommitted changes
at the start and at the end; the sha256 of the inputs (the dataset's and the robot's files); the Python environment;
the machine; the C++ kernel's build and the native libraries mapped. A record whose commit or tree changed while it
ran says so (valid false). Results go to results/<kind>/<commit12>/<UTC>-<tag>/, built in a private directory and
renamed into place, never overwritten. Git runs with --no-optional-locks, so reading the state never writes the index.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml

from legged_estimation.digests import NATIVE_PREFIXES, cpp_tree_digest, mapped_libraries, sha256  # noqa: F401
from legged_estimation.paths import DATASETS, REPO_ROOT, RESULTS, ROBOTS, has_source_tree

SCHEMA = 2
GENERATED_PREFIXES = ("liblegged", "libacados_ocp_solver")  # what the build cache made


def git(*args: str) -> str | None:
    """
    Runs a read-only git command in the repository.
    Args:
        - args: the git arguments
    Returns:
        - its standard output, stripped, or None if git fails (no commit yet)
    """
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    try:
        out = subprocess.run(["git", "--no-optional-locks", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                             check=True, env=env)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def tree_state() -> dict:
    """
    Describes the working tree: the commit and every uncommitted change, untracked files included.
    Returns:
        - {"commit", "dirty", "changes"}
    """
    status = git("status", "--porcelain=v1", "--untracked-files=all")
    if status is None:  # git failed: the tree cannot be shown clean
        return {"commit": git("rev-parse", "HEAD"), "dirty": True, "changes": ["git status failed"]}
    changes = [line for line in status.splitlines() if line]
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(changes), "changes": changes}


def input_digests(dataset: str | None = None, robot: str | None = None) -> dict:
    """
    Returns the sha256 of the files a run reads besides the code: the dataset's (its MANIFEST.sha256, which pins the
    store, and its dataset.yaml) and the robot's (its robot.yaml, which pins the URDF's sum, and its estimation.yaml,
    with the one it names as the same_as).
    Args:
        - dataset: a dataset name, or None
        - robot: a robot name, or None
    Returns:
        - path relative to the repository -> sha256
    """
    files = []
    if dataset is not None:
        d = DATASETS / dataset
        files += [d / name for name in ("MANIFEST.sha256", "dataset.yaml")]
    if robot is not None:
        r = ROBOTS / robot
        files += [r / name for name in ("robot.yaml", "estimation.yaml")]
        if (r / "estimation.yaml").exists():
            shared = yaml.safe_load((r / "estimation.yaml").read_text()).get("same_as")
            if shared is not None:
                files.append(ROBOTS / shared / "estimation.yaml")
    out = {}
    for f in files:
        if f.exists():
            try:
                key = str(f.relative_to(REPO_ROOT))
            except ValueError:
                key = str(f)
            out[key] = sha256(f)
    return out


def environment() -> dict:
    """
    Describes the Python environment: the interpreter, the versions of the packages that move numbers, and the
    variables that change numerics.
    """
    distributions = {
        "numpy": ("numpy",),
        "scipy": ("scipy",),
        "casadi": ("casadi",),
        "pinocchio": ("pin", "pinocchio"),
        "jax": ("jax",),
        "jaxlib": ("jaxlib",),
    }
    versions: dict[str, str | None] = {}
    for name, candidates in distributions.items():
        found = None
        for dist in candidates:
            try:
                found = importlib.metadata.version(dist)
                break
            except importlib.metadata.PackageNotFoundError:
                pass
        versions[name] = found
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "ACADOS_SOURCE_DIR", "TERA_PATH")
    return {"python": sys.version, "executable": sys.executable, "prefix": sys.prefix, "versions": versions,
            "variables": {k: os.environ.get(k) for k in keys}}


def machine() -> dict:
    """
    Describes the machine: host, kernel, CPU model and the process's CPU affinity.
    """
    model = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return {"host": platform.node(), "kernel": platform.release(), "arch": platform.machine(), "cpu": model,
            "affinity": affinity}


def native_build() -> dict:
    """
    Describes the installed _gn without loading it: its _gn_build_info.json (None if the module is not built) and the
    digest of the C++ tree now, which must equal the module's.
    """
    spec = importlib.util.find_spec("legged_estimation.inference._gn")
    info = None
    if spec is not None and spec.origin:
        path = Path(spec.origin).with_name("_gn_build_info.json")
        info = json.loads(path.read_text()) if path.exists() else {"missing": str(path)}
    digest = cpp_tree_digest() if has_source_tree() else None
    return {"gn": info, "cpp_tree_digest": digest, "module": spec.origin if spec else None}


def utc_now() -> str:
    """
    Returns the time now, UTC, as the compact stamp of a result directory's name.
    """
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def start(kind: str, tag: str, *, config: Mapping | None, argv: Sequence[str], dataset: str | None = None,
          robot: str | None = None) -> dict:
    """
    Opens a provenance record at the start of a run.
    Args:
        - kind: results/<kind>/, e.g. runs, training, frontend, g1
        - tag: a short name for this result
        - config: the effective configuration, JSON-serializable
        - argv: the command line
        - dataset, robot: names whose input files are digested
    Returns:
        - the record
    """
    return {"schema": SCHEMA, "kind": kind, "tag": tag, "utc_start": utc_now(), "argv": list(argv), "config": config,
            "tree_start": tree_state(), "inputs": input_digests(dataset, robot), "environment": environment(),
            "machine": machine(), "native_build": native_build()}


def finish(record: dict) -> dict:
    """
    Closes a provenance record: the tree state at the end, the native libraries mapped, and whether the record is
    valid (the commit and the tree did not change while it ran).
    """
    end = tree_state()
    begin = record["tree_start"]
    record["utc_end"] = utc_now()
    record["tree_end"] = end
    record["native_libraries"] = mapped_libraries()
    record["native_generated"] = sorted(mapped_libraries(GENERATED_PREFIXES))
    record["valid"] = end["commit"] == begin["commit"] and end["changes"] == begin["changes"]
    return record


def write_result(record: dict, files: Mapping[str, bytes]) -> Path:
    """
    Writes a result directory: the record as provenance.json, with the sum of each given file, and those files, built
    privately and renamed into results/<kind>/<commit12>/<UTC>-<tag>/.
    Args:
        - record: a finished provenance record
        - files: file name -> content
    Returns:
        - the result directory
    """
    record = {**record, "files": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}}
    commit = (record["tree_start"]["commit"] or "nocommit")[:12]
    target = RESULTS / record["kind"] / commit / f"{record['utc_start']}-{record['tag']}"
    if target.exists():
        raise FileExistsError(f"{target} exists; results are never overwritten")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=target.parent))
    try:
        (tmp / "provenance.json").write_text(json.dumps(record, indent=1, sort_keys=True, default=str))
        for name, content in files.items():
            (tmp / name).write_bytes(content)
        os.rename(tmp, target)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return target
