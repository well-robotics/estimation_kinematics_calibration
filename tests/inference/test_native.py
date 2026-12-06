r"""
The native layer with no native library: one back-end per process, what it may map (conda's Fatrop and BLASFEO, acados's
own build), the build cache (a hit writes nothing, a miss appears whole, an entry changed after its build is refused)
and the key of a generated acados solver, which must change with what it depends on.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from legged_estimation import provenance
from legged_estimation.inference.native import acados as native_acados
from legged_estimation.inference.native import cache, claim, guard, toolchain
from legged_estimation.paths import machine


def test_a_process_holds_one_back_end(monkeypatch):
    monkeypatch.setattr(claim, "CLAIMED", [])
    claim.claim("fatrop")
    claim.claim("fatrop")
    with pytest.raises(RuntimeError, match="this process runs fatrop"):
        claim.claim("acados")
    assert claim.CLAIMED == ["fatrop"]


def test_what_fatrop_may_map_is_condas_fatrop_and_blasfeo():
    import sys

    paths = sorted(str(p) for p in guard.expected_libraries("fatrop"))
    assert len(paths) == 2 and all(p.startswith(str(Path(sys.prefix).resolve())) for p in paths)
    assert any("libfatrop" in p for p in paths) and any("libblasfeo" in p for p in paths)


def test_a_library_of_another_build_is_refused():
    want = guard.expected_libraries("fatrop")
    assert guard.check_mapped("fatrop", want) == want
    assert guard.check_mapped("fatrop", set()) == set()
    other = {Path("/opt/other-fatrop/lib/libfatrop.so.1.2.0").resolve()}
    with pytest.raises(RuntimeError, match="one back-end per process"):
        guard.check_mapped("fatrop", want | other)
    with pytest.raises(ValueError, match="no libraries are known"):
        guard.expected_libraries("nobody")


@pytest.fixture
def in_tmp(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "BUILD", tmp_path)
    return tmp_path


def _build(calls: list):
    def build(directory: Path) -> dict:
        calls.append(directory)
        (directory / "lib.so").write_text("library")
        return {"made": True}

    return build


def test_a_miss_builds_in_a_private_directory_and_appears_whole(in_tmp):
    calls = []
    target = cache.entry("fatrop", "abc", _build(calls))
    assert target == in_tmp / "cache" / "fatrop" / "abc" and calls[0] != target and calls[0].parent == target.parent
    assert (target / "lib.so").read_text() == "library"
    record = json.loads((target / "BUILD.json").read_text())
    assert record.get("key") == "abc" and record.get("made") is True and sorted(record.get("files", ())) == ["lib.so"]
    assert sorted(p.name for p in target.parent.iterdir()) == ["abc"]


def test_a_hit_writes_nothing(in_tmp):
    calls = []
    target = cache.entry("fatrop", "abc", _build(calls))
    before = {p: p.stat().st_mtime_ns for p in [target, *target.iterdir()]}
    assert cache.entry("fatrop", "abc", _build(calls)) == target
    assert len(calls) == 1 and before == {p: p.stat().st_mtime_ns for p in [target, *target.iterdir()]}


def test_a_failed_build_leaves_nothing(in_tmp):
    def build(directory: Path) -> dict:
        (directory / "half").write_text("half")
        raise ValueError("no compiler")

    with pytest.raises(cache.BuildFailed, match="no compiler"):
        cache.entry("fatrop", "abc", build)
    assert list((in_tmp / "cache" / "fatrop").iterdir()) == []


def test_two_processes_that_build_the_same_entry_both_get_it(in_tmp):
    def build(directory: Path) -> dict:
        winner = directory.parent / "abc"
        winner.mkdir()
        (winner / "theirs").write_text("theirs")
        (winner / "BUILD.json").write_text(json.dumps({"key": "abc", "files": cache._files(winner)}))
        (directory / "mine").write_text("mine")
        return {}

    try:
        target = cache.entry("fatrop", "abc", build)
    except cache.BuildFailed as failure:
        pytest.fail(f"a process that lost the race failed: {failure}")
    assert (target / "theirs").exists() and not (target / "mine").exists()
    assert sorted(p.name for p in target.parent.iterdir()) == ["abc"]


def test_a_rename_that_fails_with_no_entry_is_a_failed_build(in_tmp, monkeypatch):
    def refuse(*_):
        raise OSError("disk")

    monkeypatch.setattr(os, "rename", refuse)
    with pytest.raises(cache.BuildFailed, match="disk"):
        cache.entry("fatrop", "abc", _build([]))
    assert sorted(p.name for p in (in_tmp / "cache" / "fatrop").iterdir()) == []


def test_the_toolchains_identity_does_not_depend_on_the_terminal(monkeypatch):
    """
    GCC wraps its target list to the terminal's width: a prebuilt entry must be found from a terminal of any width.
    """
    monkeypatch.setenv("COLUMNS", "60")
    narrow = toolchain.toolchain_identity()
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("LC_ALL", "POSIX")
    assert toolchain.toolchain_identity() == narrow


def test_a_toolchain_that_cannot_be_read_is_a_failed_build(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(cache.BuildFailed, match="toolchain"):
        toolchain.toolchain_identity()


def test_the_compilers_named_in_the_environment_are_the_ones_read(monkeypatch):
    seen = []

    def run(cmd, **_):
        seen.append(cmd[0])
        return type("Done", (), {"stdout": "a version\n"})()

    monkeypatch.setattr(toolchain.subprocess, "run", run)
    monkeypatch.setenv("CXX", "my-c++")
    monkeypatch.setenv("CC", "my-cc")
    toolchain.toolchain_identity()
    assert seen == ["my-c++", "my-c++", "my-cc", "cmake"]


def test_a_tool_that_fails_is_a_failed_build(in_tmp):
    def build(directory: Path) -> dict:
        raise subprocess.CalledProcessError(1, "readelf")

    with pytest.raises(cache.BuildFailed, match="readelf"):
        cache.entry("fatrop", "abc", build)


@pytest.mark.machine
def test_what_acados_may_map_is_its_own_build():
    names = sorted(p.name for p in guard.expected_libraries("acados"))
    assert names == ["libacados.so", "libblasfeo.so.0.1.4.2", "libhpipm.so"]
    assert all("/acados-v0.6.0/lib/" in str(p) for p in guard.expected_libraries("acados"))
    want = guard.expected_libraries("acados")
    with pytest.raises(RuntimeError, match="one back-end per process"):
        guard.check_mapped("acados", want | guard.expected_libraries("fatrop"))


def test_what_the_cache_generated_is_not_a_solver_build():
    """
    A generated solver is named like acados's own library: it goes in a result's key by its bytes, and the guard does
    not read it as another build.
    """
    generated = "libacados_ocp_solver_legged_hartley_m4_stages.so"
    assert not generated.startswith(provenance.NATIVE_PREFIXES) and generated.startswith(provenance.GENERATED_PREFIXES)
    assert "libacados.so".startswith(provenance.NATIVE_PREFIXES)
    assert not "libacados.so".startswith(provenance.GENERATED_PREFIXES)


class _Ocp:
    def __init__(self, directory: str, text: str = "{}") -> None:
        self.directory, self.text = directory, text
        self.code_gen_options = type("Options", (), {})()

    def make_consistent(self, verbose: bool) -> None:
        pass

    def to_dict(self) -> dict:
        return {"description": self.text, **self.code_gen_options.__dict__}


class _Solver:
    """
    AcadosOcpSolver's two steps, with no compiler: what build does is the test's.
    """

    def __init__(self, build) -> None:
        self._build = build

    def generate(self, ocp, cmake_builder=None, verbose=True) -> None:
        print("generated")
        self.ocp, self.builder = ocp, cmake_builder

    def build(self, directory, with_cython=False, cmake_builder=None, verbose=True) -> None:
        os.chdir(directory)
        print("built")
        self._build(Path(directory), cmake_builder)


class _Builder:
    def __init__(self) -> None:
        self.options_on = ["BUILD_ACADOS_OCP_SOLVER_LIB"]


def _template(monkeypatch, tmp_path, build) -> None:
    (tmp_path / "template" / "c_templates_tera").mkdir(parents=True, exist_ok=True)
    (tmp_path / "template" / "__init__.py").write_text("a template")
    (tmp_path / "template" / "c_templates_tera" / "acados_solver.in.c").write_text("a solver's template")
    stub = type("Module", (), {"__file__": str(tmp_path / "template" / "__init__.py"),
                               "ocp_get_default_cmake_builder": staticmethod(_Builder),
                               "AcadosOcpSolver": _Solver(build), "make_object_json_dumpable": staticmethod(str)})
    monkeypatch.setattr(native_acados, "template", lambda: stub)


def _a_good_build(name: str = "s", flags: str = "-O3 -march=native"):
    def build(directory: Path, builder) -> None:
        (directory / "cmake").mkdir()
        (directory / f"libacados_ocp_solver_{name}.so").write_text("library")
        (directory / "cmake" / "compile_commands.json").write_text(json.dumps([{"file": "a.c",
                                                                                 "command": f"cc -c {flags} a.c"}]))
    return build


def _links(monkeypatch, needed=("libacados.so",)) -> None:
    monkeypatch.setattr(native_acados, "dynamic_section", lambda _: {"needed": list(needed), "runpath": []})


@pytest.mark.machine
def test_a_generated_solver_appears_whole_with_its_record(in_tmp, monkeypatch, capfd):
    def build(directory: Path, builder) -> None:
        _a_good_build()(directory, builder)
        os.write(1, b"a child's output\n")
        os.write(2, b"a child's complaint\n")
        seen.append("built")

    seen = []
    _template(monkeypatch, in_tmp, build)
    _links(monkeypatch)
    here = os.getcwd()
    directory = native_acados.solver_directory("s", "int f;", {"m": 4}, lambda where: _Ocp(where))
    os.write(1, b"after\n")
    os.write(2, b"after, too\n")
    assert seen == ["built"]
    assert directory.parent == in_tmp / "cache" / "acados"
    record = json.loads((directory / "BUILD.json").read_text())
    assert record["name"] == "s" and record["options"] == {"m": 4} and record["needed"] == ["libacados.so"]
    assert record["toolchain"]["cmake"].startswith("cmake version")
    assert not (directory / "cmake").exists() and (directory / "libacados_ocp_solver_s.so").exists()
    log = (directory / "build.log").read_text()
    assert "built" in log and "a child's output" in log and "a child's complaint" in log
    assert os.getcwd() == here
    out, err = capfd.readouterr()
    assert "built" not in out and "a child's output" not in out and "after" in out
    assert "a child's complaint" not in err and "after, too" in err


@pytest.mark.machine
@pytest.mark.parametrize("failure,match", [(SystemExit(1), "template failed"), (RuntimeError("no"), "template failed")])
def test_a_template_that_gives_up_is_a_failed_build_and_leaves_nothing(in_tmp, monkeypatch, failure, match):
    """
    Its builder exits the process when CMake fails.
    """
    def build(directory: Path, builder) -> None:
        raise failure

    _template(monkeypatch, in_tmp, build)
    here = os.getcwd()
    with pytest.raises(cache.BuildFailed, match=match):
        native_acados.solver_directory("s", "int f;", {}, lambda where: _Ocp(where))
    assert os.getcwd() == here and sorted(p.name for p in (in_tmp / "cache" / "acados").iterdir()) == []


@pytest.mark.machine
def test_a_build_with_no_library_is_a_failed_build(in_tmp, monkeypatch):
    def build(directory: Path, builder) -> None:
        print("it printed why")

    _template(monkeypatch, in_tmp, build)
    with pytest.raises(cache.BuildFailed, match="it printed why"):
        native_acados.solver_directory("s", "int f;", {}, lambda where: _Ocp(where))


@pytest.mark.machine
def test_a_build_without_the_flags_is_a_failed_build(in_tmp, monkeypatch):
    _template(monkeypatch, in_tmp, _a_good_build(flags="-O2"))
    _links(monkeypatch)
    with pytest.raises(cache.BuildFailed, match="compiled without"):
        native_acados.solver_directory("s", "int f;", {}, lambda where: _Ocp(where))


@pytest.mark.machine
@pytest.mark.parametrize("needed", [("libm.so.6",), ("libacados.so", "libfatrop.so.1.2.0")])
def test_a_solver_that_links_something_else_is_a_failed_build(in_tmp, monkeypatch, needed):
    _template(monkeypatch, in_tmp, _a_good_build())
    _links(monkeypatch, needed)
    with pytest.raises(cache.BuildFailed, match="links"):
        native_acados.solver_directory("s", "int f;", {}, lambda where: _Ocp(where))


@pytest.mark.machine
def test_the_key_of_a_solver_changes_with_what_it_depends_on(monkeypatch, tmp_path):
    seen = []

    def entry(_backend, key, _build):
        seen.append(key)
        return Path("/nowhere")

    monkeypatch.setattr(native_acados, "entry", entry)
    (tmp_path / "lib").mkdir()
    for name in native_acados.LIBRARIES:
        (tmp_path / "lib" / name).write_text(name)
    (tmp_path / "BUILD_STAMP").write_text("stamp")
    fake = type("Machine", (), {"acados_dir": tmp_path})
    monkeypatch.setattr(native_acados, "machine", lambda: fake)
    _template(monkeypatch, tmp_path, _a_good_build())
    build = lambda code="int f;", text="{}": native_acados.solver_directory("s", code, {}, lambda w: _Ocp(w, text))
    build()
    build()
    assert seen[0] == seen[1]
    build(code="int g;")
    build(text="another option")
    assert len(set(seen)) == 3
    renderer = tmp_path / "t_renderer"
    renderer.write_text("a renderer")
    monkeypatch.setattr(native_acados, "_renderer", lambda: renderer)  # which renderer it may be is tested below
    seen.clear()
    build()
    for path in (tmp_path / "lib" / "libhpipm.so", tmp_path / "BUILD_STAMP", tmp_path / "template" / "__init__.py",
                 tmp_path / "template" / "c_templates_tera" / "acados_solver.in.c", renderer):
        before = path.read_text()
        path.write_text(before + " changed")
        build()
        path.write_text(before)
    build()
    assert seen[-1] == seen[0] and len(set(seen)) == 6
    monkeypatch.setattr(native_acados.ca.CasadiMeta, "version", staticmethod(lambda: "another version"))
    build()
    assert seen[-1] not in seen[:-1]
    monkeypatch.setattr(native_acados, "CMAKE_OPTIONS", "-DANOTHER=ON")
    build()
    assert seen[-1] not in seen[:-1]
    identity = toolchain.toolchain_identity()
    monkeypatch.setattr(native_acados, "toolchain_identity", lambda: {**identity, "cc": "another compiler"})
    build()
    assert seen[-1] not in seen[:-1]
    flags = tmp_path / "flags.cmake"
    flags.write_text('set(LEGGED_NATIVE_FLAGS "-O1" CACHE STRING "")\n')
    monkeypatch.setattr(native_acados, "FLAGS_FILE", flags)
    build()
    assert seen[-1] not in seen[:-1]


@pytest.mark.machine
def test_where_an_entry_lies_is_not_in_its_key(monkeypatch):
    """
    Absolute: the template makes a relative export directory absolute, which would put the working directory in the key
    (the stub here does not, test_the_key_does_not_read_the_working_directory has the real one).
    """
    seen = []

    def make(where):
        seen.append(where)
        return _Ocp(where)

    monkeypatch.setattr(native_acados, "entry", lambda *_: Path("/nowhere"))
    native_acados.solver_directory("s", "int f;", {}, make)
    assert seen == [native_acados.PUBLISHED] and Path(native_acados.PUBLISHED).is_absolute()


def test_loading_claims_the_process_and_checks_the_maps_before_and_after(monkeypatch):
    events = []
    monkeypatch.setattr(native_acados, "claim", lambda b: events.append(("claim", b)))
    monkeypatch.setattr(native_acados, "check_mapped", lambda b: events.append(("check", b)))
    monkeypatch.setattr(native_acados.ctypes, "CDLL",
                        lambda name, mode=0: events.append(("load", Path(name).name, mode)))
    monkeypatch.setattr(native_acados, "_LOADED", [])
    native_acados.load_libraries()
    mode = native_acados.ctypes.RTLD_GLOBAL
    assert events == [("claim", "acados"), ("check", "acados"), ("load", "libblasfeo.so", mode),
                      ("load", "libhpipm.so", mode), ("load", "libacados.so", mode), ("check", "acados")]
    events.clear()
    native_acados.load_libraries()
    assert events == [("claim", "acados"), ("check", "acados"), ("check", "acados")]


def test_a_solver_stays_mapped_after_its_solver_goes(monkeypatch):
    calls = []

    class Library:
        def __init__(self, name: str) -> None:
            calls.append(name)
            self._name = name

    monkeypatch.setattr(native_acados.ctypes, "CDLL", Library)
    monkeypatch.setattr(native_acados, "_LOADED", [])
    native_acados.keep_mapped(Path("/a.so"))
    native_acados.keep_mapped(Path("/a.so"))
    native_acados.keep_mapped(Path("/b.so"))
    assert calls == ["/a.so", "/b.so"] and len(native_acados._LOADED) == 2


@pytest.mark.machine
def test_the_template_is_told_where_acados_is_and_writes_no_bytecode(monkeypatch):
    monkeypatch.setattr(native_acados.sys, "dont_write_bytecode", False)
    monkeypatch.setenv("ACADOS_SOURCE_DIR", "/elsewhere")
    module = native_acados.template()
    assert native_acados.sys.dont_write_bytecode is True
    assert os.environ["ACADOS_SOURCE_DIR"] == str(machine().acados_dir)
    assert not Path(os.environ["TERA_PATH"]).is_relative_to(machine().acados_dir)
    assert module.__name__ == "acados_template"
    assert not provenance.mapped_libraries(("libacados", "libhpipm"))


@pytest.mark.parametrize("renderer", ["/no/such/renderer", "absent", None])
def test_a_template_with_no_copy_of_its_renderer_is_refused(monkeypatch, renderer, tmp_path):
    """
    With no renderer the template would use the one in the acados build and replace it if it failed its version check;
    with a path that holds no file it would download one there. None: no TERA_PATH and no copy in build/tools.
    """
    monkeypatch.delenv("TERA_PATH", raising=False)
    if renderer == "absent":
        renderer = str(native_acados.REPO_ROOT / "build" / "tools" / "no_such_renderer")
        assert not Path(renderer).exists()
    if renderer is None:
        monkeypatch.setattr(native_acados, "REPO_ROOT", tmp_path)
    else:
        monkeypatch.setenv("TERA_PATH", renderer)
    with pytest.raises(ValueError, match="TERA_PATH"):
        native_acados.template()


def _entry_with_sums(in_tmp) -> Path:
    def build(directory: Path) -> dict:
        (directory / "lib.so").write_text("library")
        (directory / "sources").mkdir()
        (directory / "sources" / "a.c").write_text("int a;")
        return {}

    return cache.entry("fatrop", "abc", build)


def _never(_directory):
    raise AssertionError("a hit must not build")


def test_a_published_entry_holds_the_sum_of_every_file(in_tmp):
    target = _entry_with_sums(in_tmp)
    record = json.loads((target / "BUILD.json").read_text())
    assert sorted(record["files"]) == ["lib.so", "sources/a.c"]
    assert cache.entry("fatrop", "abc", _never) == target


@pytest.mark.parametrize("change", ["byte", "removed", "added", "no_sums", "other_key", "not_json", "not_a_record"])
def test_an_entry_that_is_not_what_its_build_left_is_refused(in_tmp, change):
    """
    acados's template rewrites an entry in place when it is let, and a hit would serve what it left.
    """
    target = _entry_with_sums(in_tmp)
    if change == "byte":
        (target / "lib.so").write_text("librarz")
    elif change == "removed":
        (target / "sources" / "a.c").unlink()
    elif change == "added":
        (target / "Makefile").write_text("all:")
    elif change == "not_json":
        (target / "BUILD.json").write_text("{")
    elif change == "not_a_record":
        (target / "BUILD.json").write_text("[]")
    else:
        record = json.loads((target / "BUILD.json").read_text())
        if change == "no_sums":
            del record["files"]
        else:
            record["key"] = "another"
        (target / "BUILD.json").write_text(json.dumps(record))
    with pytest.raises(cache.BuildFailed, match="built again"):
        cache.entry("fatrop", "abc", _never)


def test_the_compile_flags_are_the_one_file_of_every_native_target(monkeypatch, tmp_path):
    assert native_acados.compile_flags() == ("-O3", "-march=native")
    other = tmp_path / "flags.cmake"
    other.write_text('# a comment\nset(LEGGED_NATIVE_FLAGS "-O2;-g" CACHE STRING "")\n')
    monkeypatch.setattr(native_acados, "FLAGS_FILE", other)
    assert native_acados.compile_flags() == ("-O2", "-g")
    other.write_text("# nothing\n")
    with pytest.raises(ValueError, match="LEGGED_NATIVE_FLAGS"):
        native_acados.compile_flags()


@pytest.mark.machine
def test_the_key_does_not_read_the_working_directory(tmp_path, monkeypatch):
    """
    With the real template, which makes a relative export directory absolute: from two places, one description.
    """
    from legged_estimation.inference.acados.stages import make_ocp

    descriptions = []
    for place in (tmp_path / "a", tmp_path / "b"):
        place.mkdir()
        monkeypatch.chdir(place)
        ocp = make_ocp("hartley", 2, True, "s", native_acados.PUBLISHED)
        descriptions.append(native_acados._description(ocp))
    assert descriptions[0] == descriptions[1]
    assert str(tmp_path) not in descriptions[0]


def test_gn_and_fatrop_guards_do_not_read_machine_yaml(monkeypatch):
    def fail():
        raise AssertionError("machine() must not be read for gn or fatrop")

    monkeypatch.setattr(guard, "machine", fail)
    assert guard.expected_libraries("gn") == set()
    assert len(guard.expected_libraries("fatrop")) == 2


def test_failed_claim_releases_and_provenance_environment_reports_versions(monkeypatch):
    monkeypatch.setattr(claim, "CLAIMED", [])
    claim.claim("gn")
    assert claim.CLAIMED == ["gn"]
    claim.release("gn")
    assert claim.CLAIMED == []
    versions = provenance.environment()["versions"]
    assert versions["numpy"] and versions["scipy"] and versions["casadi"] and versions["pinocchio"]
