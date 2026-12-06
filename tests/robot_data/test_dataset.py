"""
The dataset snapshot is CAEKF's, byte for byte: the manifest itself (its sha256 recorded in SOURCE.md), every file of
it, every array's own sha256, nothing else; and the golden file is the one PROVENANCE.md records.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest
import zarr

from legged_estimation.paths import DATASETS, REPO_ROOT
from bounds import assert_cmp

pytestmark = pytest.mark.b1
OWN = {"dataset.yaml", "SOURCE.md", "MANIFEST.sha256"}


def _recorded(path, label: str) -> str:
    return re.search(rf"{label}[^`]*`([0-9a-f]{{64}})`", path.read_text()).group(1)


def test_the_manifest_and_the_golden_file_are_the_recorded_ones():
    root = DATASETS / "b1"
    manifest = hashlib.sha256((root / "MANIFEST.sha256").read_bytes()).hexdigest()
    assert manifest == _recorded(root / "SOURCE.md", r"\| MANIFEST\.sha256 \| sha256")
    golden = REPO_ROOT / "tests" / "golden"
    assert hashlib.sha256((golden / "official_inekf.npz").read_bytes()).hexdigest() == _recorded(
        golden / "PROVENANCE.md", "- sha256")


def test_manifest_holds_and_nothing_else_is_there():
    root = DATASETS / "b1"
    entries = {}
    for line in (root / "MANIFEST.sha256").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        entries[path.removeprefix("./")] = digest
    bad = [p for p, d in entries.items() if hashlib.sha256((root / p).read_bytes()).hexdigest() != d]
    assert_cmp("dataset.manifest.mismatches", len(bad), 0, "==", f"of {len(entries)} manifest entries")
    files = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() or p.is_symlink()}
    assert not [p for p in root.rglob("*") if p.is_symlink()], "a symlink in the snapshot"
    assert files == set(entries) | OWN, sorted(files ^ (set(entries) | OWN))


def test_every_array_matches_its_recorded_sha256():
    store = zarr.open_group(str(DATASETS / "b1" / "b1.zarr"), mode="r")
    for name, digest in dict(store.attrs["sha256"]).items():
        assert hashlib.sha256(np.ascontiguousarray(store[name][:]).tobytes()).hexdigest() == digest, name

