"""
The strict YAML reader and the result writer.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pytest

from legged_estimation import provenance
from legged_estimation.config import Reader, load_yaml
from legged_estimation.paths import BUILD


def _write(tmp_path, text):
    p = tmp_path / "x.yaml"
    p.write_text(text)
    return p


@pytest.mark.parametrize("text,message", [
    ("a: 1.0\na: 2.0\n", "duplicate key"),
    ("a: 1e-3\n", "read as a string"),
    ("a: [1.0, 2e-3]\n", "read as a string"),
    ("b: inf\n", "write YAML's .inf"),
    ("c: '1.5'\n", "read as a string"),
])
def test_refuses_duplicates_and_numbers_read_as_strings(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        load_yaml(_write(tmp_path, text))


def test_reader_takes_every_key_once_with_its_type(tmp_path):
    r = Reader(load_yaml(_write(tmp_path, "f: 1.0e-3\ni: 3\ns: x\nv: [1.0, 2.0, 3.0]\n")), "x")
    assert r.float("f") == 1.0e-3 and r.int("i") == 3 and r.str("s") == "x" and r.floats("v", (3,)).tolist() == [1, 2,
                                                                                                                 3]
    r.done()
    r = Reader({"f": 1, "extra": 2.0}, "x")
    with pytest.raises(ValueError, match="decimal point"):
        r.float("f")
    with pytest.raises(ValueError, match="missing key"):
        r.float("g")
    with pytest.raises(ValueError, match="unknown key"):
        r.done()


@pytest.mark.parametrize("value", [[1.0, 2, 3.0], [1.0, True, 3.0], [1.0, float("nan"), 3.0], [1.0, float("inf"), 3.0],
                                   "1.0", 1.0])
def test_float_lists_take_floats_only(value):
    with pytest.raises(ValueError):
        Reader({"v": value}, "x").floats("v", (3,))


def test_floats_refuse_nan_and_infinity_unless_allowed():
    for v in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            Reader({"f": v}, "x").float("f")
    assert Reader({"f": float("inf")}, "x").float("f", infinite=True) == float("inf")
    with pytest.raises(ValueError, match="finite"):
        Reader({"f": float("nan")}, "x").float("f", infinite=True)


@pytest.fixture
def private_results(monkeypatch):
    target = Path(tempfile.mkdtemp(prefix="test-results-", dir=BUILD))
    monkeypatch.setattr(provenance, "RESULTS", target)
    yield target
    shutil.rmtree(target)


def test_results_are_never_overwritten(private_results):
    record = provenance.finish(provenance.start("unit", "w", config={"a": 1.0}, argv=["x"]))
    out = provenance.write_result(record, {"x.json": b"{}"})
    saved = json.loads((out / "provenance.json").read_text())
    assert saved["tag"] == "w" and out.parent.parent == private_results / "unit"
    assert set(saved["files"]) == {"x.json"}
    with pytest.raises(FileExistsError):
        provenance.write_result(record, {"x.json": b"{}"})


def test_a_failed_git_status_is_not_a_clean_tree(monkeypatch):
    monkeypatch.setattr(provenance, "git", lambda *args: None if args[0] == "status" else "abc")
    state = provenance.tree_state()
    assert state["dirty"] and state["changes"] == ["git status failed"]


def test_a_record_whose_tree_changed_is_invalid(monkeypatch):
    states = iter([{"commit": "abc", "dirty": False, "changes": []}, {"commit": "abc", "dirty": True,
                                                                      "changes": [" M x.py"]}])
    monkeypatch.setattr(provenance, "tree_state", lambda: next(states))
    record = provenance.finish(provenance.start("unit", "t", config=None, argv=[]))
    assert record["valid"] is False


def test_a_record_digests_the_dataset_and_the_robot():
    record = provenance.start("unit", "d", config=None, argv=[], dataset="b1", robot="b1")
    assert "datasets/b1/MANIFEST.sha256" in record["inputs"] and "robots/b1/robot.yaml" in record["inputs"]
    assert record["native_build"]["cpp_tree_digest"] == provenance.cpp_tree_digest()
