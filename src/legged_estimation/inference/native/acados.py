r"""
acados in this process: its Python template, its libraries, and a solver generated into the build cache. The template
writes wherever it is told, chdirs, and exits the process when a build fails, so a build runs it in a private directory
with its output kept beside the result, and the entry appears whole or not at all (cache.py). The key is computed before
anything is written, from the stages' generated code, the template's own description of the problem with its expressions
and all its options, the template's files and its renderer, CasADi's version, the CMake options, BUILD_STAMP, the three
libraries' bytes and the toolchain. A published entry is loaded as it is: acados would otherwise compile it again in
place when it finds the options different, at its own -O2.

    build/cache/acados/<key>/    the solver's sources and library, BUILD.json, build.log
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import os
import re
import shutil
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import casadi as ca

from legged_estimation.inference.native.cache import entry
from legged_estimation.inference.native.claim import CLAIMED, claim, release
from legged_estimation.inference.native.guard import check_mapped
from legged_estimation.inference.native.toolchain import CPP_DIR, dynamic_section, toolchain_identity
from legged_estimation.paths import REPO_ROOT, machine

if TYPE_CHECKING:
    from acados_template import AcadosOcp

FLAGS_FILE = CPP_DIR / "flags.cmake"  # the native compile flags, in one place
CMAKE_OPTIONS = "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"  # for the check of what was compiled with what
LIBRARIES = ("libblasfeo.so", "libhpipm.so", "libacados.so")  # in the order they depend on each other
PUBLISHED = "/published"  # the export directory a key is computed with: where an entry lies is not what it is
_LOADED: list[ctypes.CDLL] = []  # they stay mapped


def _renderer() -> Path:
    """
    Returns the template's renderer: TERA_PATH, by default the copy in build/tools (README.md, Install). With none the
    template would use the one in the acados build, and replace it if it failed the template's version check.
    Raises:
        - ValueError: no such file
    """
    renderer = Path(os.environ.get("TERA_PATH") or REPO_ROOT / "build" / "tools" / "t_renderer")
    if not renderer.is_file():
        raise ValueError(f"TERA_PATH must name a copy of acados's t_renderer (README.md, Install), got {renderer}")
    return renderer


def compile_flags() -> tuple[str, ...]:
    """
    Returns the native compile flags, from cpp/flags.cmake.
    Raises:
        - ValueError: a file that does not say them
    """
    found = re.search(r'set\(LEGGED_NATIVE_FLAGS "([^"]+)"', FLAGS_FILE.read_text())
    if found is None:
        raise ValueError(f"{FLAGS_FILE} does not set LEGGED_NATIVE_FLAGS")
    return tuple(found.group(1).split(";"))


def template() -> ModuleType:
    """
    Returns the acados_template module, with what it reads from the environment set and without writing bytecode beside
    its sources in the read-only tree.
    Raises:
        - ValueError: no copy of its renderer
    """
    os.environ["TERA_PATH"] = str(_renderer())
    os.environ["ACADOS_SOURCE_DIR"] = str(machine().acados_dir)
    sys.dont_write_bytecode = True
    import acados_template

    return acados_template


def load_libraries() -> None:
    """
    Claims this process for acados and loads its libraries globally, as a generated solver finds them by name and has no
    path to them; what is mapped is checked before and after.
    """
    fresh = not CLAIMED
    claim("acados")
    try:
        check_mapped("acados")
    except BaseException:
        if fresh:
            release("acados")
        raise
    if not _LOADED:
        directory = machine().acados_dir / "lib"
        handles = [ctypes.CDLL(str(directory / name), mode=ctypes.RTLD_GLOBAL) for name in LIBRARIES]
        _LOADED.extend(handles)
    check_mapped("acados")


def keep_mapped(library: Path) -> None:
    """
    Keeps a generated solver mapped until the process ends: acados closes its own handle when a solver goes, and a
    run's provenance reads what is mapped at its end (provenance.py finish).
    Args:
        - library: the file
    """
    if not any(lib._name == str(library) for lib in _LOADED):
        _LOADED.append(ctypes.CDLL(str(library)))


def _template_digest() -> str:
    """
    Returns the digest of every file of the template, by its path in the template and its bytes.
    """
    root = Path(template().__file__).parent
    h = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            h.update(path.relative_to(root).as_posix().encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def _compiled_with_the_flags(commands: Path) -> None:
    """
    Raises:
        - ValueError: a compile command of the build without the flags
    """
    flags = compile_flags()
    for command in json.loads(commands.read_text()):
        if not all(flag in command["command"].split() for flag in flags):
            raise ValueError(f"{command['file']} was compiled without {flags}: {command['command']}")


@contextlib.contextmanager
def _output_to(log: Path) -> Iterator[None]:
    """
    Sends this process's output, and its children's, to a file: the template prints as it goes, and starts a build of
    its own.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    with open(log, "w") as out, contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        saved = os.dup(1), os.dup(2)
        try:
            os.dup2(out.fileno(), 1)
            os.dup2(out.fileno(), 2)
            yield
        finally:
            out.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])


def _description(ocp: AcadosOcp) -> str:
    """
    Returns all an AcadosOcp tells the code generator, its expressions serialized: dimensions, costs, options, dynamics.
    """
    ocp.code_gen_options.ext_fun_compile_flags = " ".join(compile_flags())
    ocp.make_consistent(verbose=False)
    return json.dumps(ocp.to_dict(), default=template().make_object_json_dumpable, sort_keys=True)


def solver_directory(name: str, code: str, record: Mapping, make_ocp: Callable[[str], object]) -> Path:
    """
    Returns the cache entry of a generated solver, building it on a miss. The key's export directory is a fixed absolute
    path: the template makes a relative one absolute, which would put the working directory in the key.
    Args:
        - name: the solver's name
        - code: the C of its stages, whose text keys it
        - record: what its BUILD.json says it is
        - make_ocp: makes its AcadosOcp, given the directory its code is to be exported to
    Returns:
        - the directory that holds its code and library
    """
    where = machine().acados_dir
    toolchain = toolchain_identity()
    h = hashlib.sha256(code.encode())
    h.update(_description(make_ocp(PUBLISHED)).encode())
    h.update(_template_digest().encode())
    h.update(_renderer().read_bytes())
    h.update(ca.CasadiMeta.version().encode())
    h.update(CMAKE_OPTIONS.encode())
    h.update((where / "BUILD_STAMP").read_bytes())
    for library in LIBRARIES:
        h.update((where / "lib" / library).read_bytes())
    h.update(repr(sorted(toolchain.items())).encode())

    def build(directory: Path) -> dict:
        acados = template()
        log = directory / "build.log"
        ocp = make_ocp(str(directory))
        ocp.code_gen_options.json_file = str(directory / "acados_ocp.json")
        builder = acados.ocp_get_default_cmake_builder()
        builder.additional_cmake_options = CMAKE_OPTIONS
        builder.build_dir = str(directory / "cmake")
        here = os.getcwd()
        try:
            with _output_to(log):
                _description(ocp)
                acados.AcadosOcpSolver.generate(ocp, cmake_builder=builder, verbose=True)
                acados.AcadosOcpSolver.build(str(directory), with_cython=False, cmake_builder=builder, verbose=True)
        except (SystemExit, RuntimeError, TypeError, AttributeError) as failure:
            raise ValueError(f"the template failed ({failure!r}): {log.read_text()[-2000:]}") from failure
        finally:
            os.chdir(here)
        library = directory / f"libacados_ocp_solver_{name}.so"
        if not library.exists():
            raise ValueError(f"the build made no {library.name}: {log.read_text()[-2000:]}")
        _compiled_with_the_flags(directory / "cmake" / "compile_commands.json")
        section = dynamic_section(library)
        if "libacados.so" not in section["needed"] or any(n.startswith("libfatrop") for n in section["needed"]):
            raise ValueError(f"{library.name} links {section['needed']}")
        shutil.rmtree(directory / "cmake")
        return {"name": name, "options": dict(record), "toolchain": toolchain, "compile_flags": list(compile_flags()),
                "casadi": ca.CasadiMeta.version(),
                "renderer_sha256": hashlib.sha256(_renderer().read_bytes()).hexdigest(), **section}

    return entry("acados", h.hexdigest(), build)
