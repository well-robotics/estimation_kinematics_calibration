r"""
A fresh clone of this repository's HEAD, after git lfs pull, holds the dataset snapshot byte for byte
(sha256sum --strict -c MANIFEST.sha256 passes, no symlink) and the robot's meshes as content, not pointers. The clone
goes to a private directory under build/ and is removed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from legged_estimation.data.dataset import is_lfs_pointer
from legged_estimation.paths import BUILD, REPO_ROOT
from bounds import assert_cmp

pytestmark = pytest.mark.b1


def test_a_fresh_clone_reproduces_the_snapshot():
    work = Path(tempfile.mkdtemp(prefix="clone-", dir=BUILD))
    try:
        clone = work / "clone"
        env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
        subprocess.run(["git", "clone", "--quiet", "--no-local", f"file://{REPO_ROOT}", str(clone)], check=True,
                       env=env, capture_output=True)
        subprocess.run(["git", "lfs", "pull"], cwd=clone, check=True, env=env, capture_output=True)
        check = subprocess.run(["sha256sum", "--strict", "-c", "MANIFEST.sha256"], cwd=clone / "datasets" / "b1",
                               env=env, capture_output=True, text=True)
        ok = sum(line.endswith(": OK") for line in check.stdout.splitlines())
        assert_cmp("clone.manifest.ok", ok, 76, "==", note="sha256sum --strict -c MANIFEST.sha256 in a fresh clone")
        assert_cmp("clone.manifest.exit", check.returncode, 0, "==")
        links = [p for p in (clone / "datasets").rglob("*") if p.is_symlink()]
        assert_cmp("clone.datasets.symlinks", len(links), 0, "==")
        meshes = sorted((clone / "robots" / "b1").rglob("*.obj"))
        pointers = [p for p in meshes if is_lfs_pointer(p)]
        assert_cmp("clone.meshes.pointers", len(pointers), 0, "==", note=f"of {len(meshes)} .obj files")
        assert len(meshes) == 5
    finally:
        shutil.rmtree(work)
