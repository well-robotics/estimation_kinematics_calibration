r"""
Test infrastructure shared by every layer.

- Markers (pyproject.toml): b1 and g1 (need the datasets' stores), slow, jax, and one native back-end per session: gn,
  fatrop or acados (acados ships its own libblasfeo.so.0, CasADi's Fatrop plugin conda's, with the same SONAME), so
  scripts/check.py runs each in a process of its own. The default run is the fast unit tests.
- A test whose need this machine lacks (tests/portability.py) skips and says what is missing.
- At the start and after collection no native solver library may be mapped yet.
- rng: a generator per test seeded by its node id, so adding or reordering tests cannot move a result past a bound.
"""

from __future__ import annotations

import math
import sys
import zlib

import numpy as np
import pytest

from legged_estimation.digests import mapped_libraries
from legged_estimation.paths import DATASETS, REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))  # the tests of the scripts import them by name
from portability import locked_environment as _locked_environment  # noqa: E402
from portability import skip_reason  # noqa: E402

NATIVE_MARKERS = ("gn", "fatrop", "acados")


def pytest_sessionstart(session):
    if mapped_libraries():
        raise pytest.UsageError(f"native solver libraries mapped before the session: {sorted(mapped_libraries())}")


def pytest_runtest_setup(item):
    reason = skip_reason({m.name for m in item.iter_markers()})
    if reason is not None:
        pytest.skip(reason)


def pytest_collection_finish(session):
    # after -m deselection: session.items holds only the tests that will run
    native = {m for item in session.items for m in NATIVE_MARKERS if item.get_closest_marker(m)}
    if len(native) > 1:
        raise pytest.UsageError(f"one native back-end per session; selected {sorted(native)} (scripts/check.py)")
    if mapped_libraries():
        raise pytest.UsageError(f"collection mapped native solver libraries: {sorted(mapped_libraries())}")


@pytest.fixture(scope="session")
def locked_environment():
    """
    Whether this session runs in the locked conda environment (environment.lock.txt), where bits are reproducible.
    """
    return _locked_environment()


@pytest.fixture
def rng(request) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(request.node.nodeid.encode()))


@pytest.fixture(scope="session")
def b1_recording():
    from legged_estimation.data.dataset import is_lfs_pointer
    from legged_estimation.pipeline import load_recording

    attrs = DATASETS / "b1" / "b1.zarr" / ".zattrs"
    if not attrs.exists() or is_lfs_pointer(attrs):
        pytest.skip("datasets/b1 holds no data here (git lfs pull)")
    return load_recording("b1")


@pytest.fixture(scope="session")
def b1_inputs(b1_recording):
    from legged_estimation.pipeline import build_inputs

    return build_inputs(b1_recording)[1]


def assert_close(actual: np.ndarray, expected: np.ndarray, tol: float, what: str) -> float:
    """
    Asserts max |a - e| / max(1, |e|) <= tol and returns that error.
    """
    err = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected)) / np.maximum(1.0, np.abs(expected)))) \
        if np.size(expected) else 0.0
    assert math.isfinite(err) and err <= tol, f"{what}: {err} > {tol}"
    return err
