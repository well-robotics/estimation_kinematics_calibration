r"""
What a test needs that this machine may lack, and whether it holds it. A test whose need is missing skips, saying what
is missing (tests/conftest.py pytest_runtest_setup).

    gn       the custom kernel's module, built from this cpp/ tree
    fatrop   conda's CasADi with its Fatrop plugin
    acados   the acados build, acados_template and TERA_PATH
    machine  both: the native layer's tests that build with the real solver builds but load none
    b1       datasets/b1's Zarr store (git lfs pull)
    g1       locally imported BeyondMimic G1 stores (scripts/import_takes.py)
"""

from __future__ import annotations

import functools
import importlib.util
import os
import sys
from pathlib import Path

from legged_estimation import provenance
from legged_estimation.data.dataset import is_lfs_pointer
from legged_estimation.paths import DATASETS, REPO_ROOT, machine

NEEDS = ("gn", "fatrop", "acados", "machine", "b1", "g1")


@functools.cache
def missing(need: str) -> tuple[str, ...]:
    """
    Returns what this machine lacks for a need, empty if it holds everything.
    Args:
        - need: one of NEEDS
    Returns:
        - the missing items, each named as configs/machine.yaml or the environment names it
    """
    if need == "fatrop":
        lib = Path(sys.prefix) / "lib"
        out = [str(lib / name) for name in ("libfatrop.so", "libcasadi_nlpsol_fatrop.so") if not (lib / name).exists()]
    elif need == "acados":
        m = machine()
        out = [] if (m.acados_dir / "BUILD_STAMP").exists() else [f"{m.acados_dir}/BUILD_STAMP"]
        out += [] if importlib.util.find_spec("acados_template") else ["acados_template, importable"]
        tera = os.environ.get("TERA_PATH")
        out += [] if tera and Path(tera).is_file() else ["TERA_PATH, a file (environment.yml)"]
    elif need == "gn":
        native = provenance.native_build()
        gn = native["gn"]
        if gn is None or "missing" in gn:
            out = ["the custom kernel's module legged_estimation.inference._gn (pip install -e .)"]
        elif native["cpp_tree_digest"] is not None and gn.get("cpp_digest") != native["cpp_tree_digest"]:
            out = ["a _gn built from this cpp/ tree (pip install -e .)"]
        else:
            out = []
    elif need == "machine":
        out = list(missing("fatrop")) + list(missing("acados"))
    elif need == "b1":
        attrs = DATASETS / "b1" / "b1.zarr" / ".zattrs"
        out = [] if attrs.exists() and not is_lfs_pointer(attrs) else ["datasets/b1/b1.zarr (git lfs pull)"]
    elif need == "g1":
        has_g1 = DATASETS.is_dir() and any(
            (d / f"{d.name}.zarr" / ".zattrs").exists() and not is_lfs_pointer(d / f"{d.name}.zarr" / ".zattrs")
            for d in DATASETS.glob("g1_*"))
        out = [] if has_g1 else ["datasets/g1_* (scripts/import_takes.py)"]
    else:
        raise ValueError(f"no need {need!r}; the needs are {NEEDS}")
    return tuple(out)


def skip_reason(markers: set[str]) -> str | None:
    """
    Returns why a test with these markers skips on this machine, or None if it runs.
    Args:
        - markers: the test's marker names
    Returns:
        - 'needs <need>: <what is missing>' for its first need this machine lacks, or None
    """
    for need in NEEDS:
        if need in markers and missing(need):
            return f"needs {need}: {', '.join(missing(need)[:3])}" + (" ..." if len(missing(need)) > 3 else "")
    return None


def locked_environment(prefix: Path | None = None, lock: Path | None = None) -> bool:
    """
    Whether this interpreter runs in the locked conda environment: its conda packages are exactly the lock file's.
    Args:
        - prefix: the environment's prefix (default: sys.prefix)
        - lock: the explicit lock file (default: environment.lock.txt)
    Returns:
        - True if every package of the lock is installed and nothing else
    """
    meta = Path(sys.prefix if prefix is None else prefix) / "conda-meta"
    lock = REPO_ROOT / "environment.lock.txt" if lock is None else lock
    if not meta.is_dir() or not lock.exists():
        return False
    installed = {p.stem for p in meta.glob("*.json")}
    wanted = set()
    for line in lock.read_text().splitlines():
        if line.startswith("https://"):
            name = line.split("#", 1)[0].rsplit("/", 1)[-1]
            wanted.add(name.removesuffix(".conda").removesuffix(".tar.bz2"))
    return bool(wanted) and installed == wanted
