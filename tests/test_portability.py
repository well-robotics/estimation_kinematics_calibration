r"""
A test whose need this machine lacks skips with what is missing (tests/portability.py); the locked environment is
exactly the lock file's packages.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

import portability
from legged_estimation.paths import machine


def test_a_test_skips_with_what_this_machine_lacks(monkeypatch):
    monkeypatch.setattr(portability, "missing", lambda need: ("the build",) if need == "fatrop" else ())
    assert portability.skip_reason({"fatrop", "slow"}) == "needs fatrop: the build"
    assert portability.skip_reason({"gn", "b1"}) is None


def test_each_need_names_what_this_machine_lacks(monkeypatch, tmp_path):
    empty = replace(machine(), acados_dir=tmp_path / "acados")
    monkeypatch.setattr(portability, "machine", lambda: empty)
    monkeypatch.setattr(portability, "DATASETS", tmp_path / "datasets")
    monkeypatch.setattr(portability.sys, "prefix", str(tmp_path / "env"))
    monkeypatch.delenv("TERA_PATH", raising=False)
    portability.missing.cache_clear()
    try:
        assert f"{tmp_path / 'env' / 'lib' / 'libfatrop.so'}" in portability.missing("fatrop")
        assert "TERA_PATH, a file (environment.yml)" in portability.missing("acados")
        assert f"{tmp_path / 'acados'}/BUILD_STAMP" in portability.missing("acados")
        assert portability.missing("b1") and "b1.zarr" in portability.missing("b1")[0]
        assert portability.missing("g1") and "g1_*" in portability.missing("g1")[0]
        with pytest.raises(ValueError, match="no need"):
            portability.missing("everything")
    finally:
        portability.missing.cache_clear()


def test_the_locked_environment_is_exactly_the_lock_files_packages(tmp_path):
    lock = tmp_path / "lock.txt"
    lock.write_text("@EXPLICIT\nhttps://x/noarch/a-1.0-h0_0.conda#00\nhttps://x/linux-64/b-2.0-h1_1.tar.bz2#11\n")
    meta = tmp_path / "env" / "conda-meta"
    meta.mkdir(parents=True)
    (meta / "a-1.0-h0_0.json").write_text("{}")
    assert not portability.locked_environment(tmp_path / "env", lock)
    (meta / "b-2.0-h1_1.json").write_text("{}")
    assert portability.locked_environment(tmp_path / "env", lock)
    (meta / "c-3.0-h2_2.json").write_text("{}")
    assert not portability.locked_environment(tmp_path / "env", lock)
    assert not portability.locked_environment(tmp_path / "venv", lock)
