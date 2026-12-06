r"""
Where the repository's inputs and outputs are, and where this machine's solver builds are (configs/machine.yaml, each
directory overridable by an environment variable, LEGGED_<NAME>_DIR).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from legged_estimation.config import Reader, load_yaml

_PACKAGE = Path(__file__).resolve().parent
_SHARE = _PACKAGE / "_share"
REPO_ROOT = _PACKAGE.parents[1]
CONFIGS = REPO_ROOT / "configs" if (REPO_ROOT / "configs").is_dir() else _SHARE / "configs"
DATASETS = REPO_ROOT / "datasets"
ROBOTS = REPO_ROOT / "robots" if (REPO_ROOT / "robots").is_dir() else _SHARE / "robots"
DOCS = REPO_ROOT / "docs"
RESULTS = REPO_ROOT / "results"
BUILD = REPO_ROOT / "build"


def has_source_tree() -> bool:
    """
    Whether this package runs from a source checkout (with cpp/ and CMakeLists.txt), as against an installed wheel.
    """
    return (REPO_ROOT / "CMakeLists.txt").is_file() and (REPO_ROOT / "cpp").is_dir()


@dataclass(frozen=True)
class Machine:
    """
    This machine's solver builds (configs/machine.yaml).
    """

    acados_dir: Path


def machine() -> Machine:
    """
    Reads configs/machine.yaml, every key; LEGGED_ACADOS_DIR overrides it.
    """
    r = Reader(load_yaml(CONFIGS / "machine.yaml"), "configs/machine.yaml")
    dirs = {name: Path(os.environ.get(f"LEGGED_{name.upper()}", r.str(name))).expanduser()
            for name in ("acados_dir",)}
    r.done()
    return Machine(**dirs)
