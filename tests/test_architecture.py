r"""
The architecture's rules, read from the source:

- imports point down the layers (lie -> models -> problems -> inference -> estimators; robot, data, simulation are side
  layers; evaluation and pipeline sit on top);
- the core layers do no file input or output (except the native build cache in inference/native);
- no module-level state is rebound (no `global`), and nothing imports CAEKF;
- the code of the core layers names no robot;
- docstrings and comments write formulas in the compact notation: no dollar signs, no aligned environments, none of
  the macros text, mathbf, mathcal, boldsymbol, operatorname and quad, no ampersands or double backslashes; a docstring
  with a backslash is a raw string.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import re
import tokenize
from pathlib import Path

import pytest

from legged_estimation.config import load_yaml
from legged_estimation.paths import REPO_ROOT

SRC = REPO_ROOT / "src" / "legged_estimation"
UTIL = {"config", "paths", "provenance", "digests"}
CORE = ("lie", "models", "problems", "inference", "estimators", "differentiable")
# Longest prefix wins. Values: package-relative module prefixes a module may import.
ALLOWED = {
    "lie": {"lie"},
    "models": {"lie", "models"},
    "problems": {"lie", "models", "problems"},
    "inference": {"problems", "inference"},
    "inference.native": {"inference", "paths", "config", "digests"},
    "estimators": {"lie", "models", "problems", "inference", "estimators"},
    "robot": {"robot"} | UTIL,
    "data": {"data", "robot", "models.sensors"} | UTIL,
    "simulation": {"simulation", "lie", "models"} | UTIL,
    "evaluation": {"lie", "models", "problems", "inference", "estimators", "robot", "data", "simulation",
                   "evaluation"} | UTIL,
    "config": set(),
    "digests": set(),
    "paths": {"config"},
    "provenance": {"paths", "config", "digests"},
    "pipeline": {"lie", "models", "problems", "inference", "estimators", "robot", "data", "simulation",
                 "evaluation"} | UTIL,
    "differentiable": {"models", "differentiable"},
    "online": {"models", "estimators", "robot", "data", "pipeline"} | UTIL,
}
FILE_IO_ALLOWED = ("inference.native",)
FILE_IO_CALLS = {"open", "read_text", "write_text", "read_bytes", "write_bytes", "load", "save", "savez",
                 "savez_compressed", "loadtxt", "savetxt", "fromfile", "tofile", "mkdir", "unlink", "rename"}
FILE_IO_MODULES = {"yaml", "zarr", "pickle", "h5py", "shutil", "tempfile"}


def _modules() -> list[tuple[str, Path]]:
    out = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).with_suffix("")
        parts = [p for p in rel.parts if p != "__init__"]
        out.append((".".join(parts) if parts else "", path))
    return out


def _rule(module: str) -> set[str]:
    best = None
    for prefix in ALLOWED:
        if module == prefix or module.startswith(prefix + "."):
            if best is None or len(prefix) > len(best):
                best = prefix
    if best is None:
        raise AssertionError(f"module {module!r} is in no layer of the architecture table")
    return ALLOWED[best]


def _is_module(dotted: str) -> bool:
    """
    Whether a dotted name under legged_estimation is a module or a package of the source tree.
    """
    parts = dotted.split(".")[1:]
    base = SRC.joinpath(*parts) if parts else SRC
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def _internal_imports(tree: ast.AST, module: str, package: bool) -> list[str]:
    """
    Returns the package modules a module imports, relative to legged_estimation, in every spelling: import a.b,
    from a.b import c (c a module or a name), from a import b, and relative imports.
    Args:
        - tree: the module's syntax tree
        - module: its dotted name relative to legged_estimation ("" for the root)
        - package: whether it is a package's __init__.py
    """
    full = "legged_estimation" + (f".{module}" if module else "")
    anchor = full if package else full.rpartition(".")[0]
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), anchor) if node.level else \
                node.module or ""
            for a in node.names:
                # the root package exports nothing of its own: a name imported from it is a subpackage
                sub = f"{base}.{a.name}"
                found.append(sub if base == "legged_estimation" or _is_module(sub) else base)
    return [m[len("legged_estimation."):] for m in found if m.startswith("legged_estimation.")]


@pytest.mark.parametrize("module,path", _modules(), ids=[m or "__init__" for m, _ in _modules()])
def test_imports_point_down(module, path):
    if module == "":
        return
    allowed = _rule(module)
    for imp in _internal_imports(ast.parse(path.read_text()), module, path.name == "__init__.py"):
        assert any(imp == a or imp.startswith(a + ".") for a in allowed), f"{module} imports {imp}"


@pytest.mark.parametrize("text,violation", [
    ("import legged_estimation.estimators.bloesch_ekf", True),
    ("from legged_estimation import estimators", True),
    ("from ..estimators import bloesch_ekf", True),
    ("from .. import estimators", True),
    ("from legged_estimation.models import sensors", False),
    ("from ..models.sensors import Inputs", False),
])
def test_the_import_rule_sees_every_spelling(text, violation):
    imports = _internal_imports(ast.parse(text), "problems.window", package=False)
    assert any(not any(i == a or i.startswith(a + ".") for a in ALLOWED["problems"]) for i in imports) == violation


def test_core_layers_do_no_file_io():
    for module, path in _modules():
        if not module.startswith(CORE) or module.startswith(FILE_IO_ALLOWED):
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = node.func.id if isinstance(node.func, ast.Name) else (
                    node.func.attr if isinstance(node.func, ast.Attribute) else None)
                assert name not in FILE_IO_CALLS, f"{module}: file I/O call {name}()"
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for n in names:
                    assert n.split(".")[0] not in FILE_IO_MODULES, f"{module} imports {n}"


def test_no_global_state_and_no_caekf():
    for _, path in _modules():
        tree = ast.parse(path.read_text())
        assert not any(isinstance(n, ast.Global) for n in ast.walk(tree)), f"{path}: global statement"
    pattern = re.compile(r"^\s*(import caekf|from caekf)", re.MULTILINE)
    for path in list(SRC.rglob("*.py")) + list((REPO_ROOT / "tests").rglob("*.py")) + \
            list((REPO_ROOT / "scripts").rglob("*.py")):
        assert not pattern.search(path.read_text()), f"{path} imports caekf"


def _strings(path: Path):
    """
    Yields each string constant of a module that is not a docstring, with its line.
    """
    tree = ast.parse(path.read_text())
    documents = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                documents.add(id(first.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in documents:
            yield node.lineno, node.value


def _robot_free_modules() -> list[Path]:
    """
    The code a new robot must not touch: the five core layers, the pipeline, the robot's model, the data layer but its
    adapters (data/<dataset>.py) and the metrics.
    """
    adapters = {"b1.py", "rosbag.py"}
    if (REPO_ROOT / "datasets").is_dir():
        adapters |= {f"{d.name}.py" for d in (REPO_ROOT / "datasets").iterdir() if d.is_dir()}
    paths = [p for layer in CORE for p in sorted((SRC / layer).rglob("*.py"))]
    paths += [SRC / "pipeline.py", *sorted((SRC / "robot").glob("*.py")), SRC / "evaluation" / "metrics.py"]
    return paths + [p for p in sorted((SRC / "data").glob("*.py")) if p.name not in adapters]


def _robot_names() -> set[str]:
    """
    Every name a robot's description gives: its contacts, their frames, its joints and its IMU's frame.
    """
    names = set()
    for path in (REPO_ROOT / "robots").glob("*/robot.yaml"):
        robot = load_yaml(path)
        names |= {robot["imu_frame"], *robot["joint_names"]}
        for contact in robot["contacts"]:
            names |= {contact["name"], contact["frame"], contact["offset_frame"]}
    return names


def test_the_core_layers_name_no_robot():
    """
    A string in their code that names a robot, or one of a robot's contacts, frames or joints, would be a robot's
    constant there. A docstring may cite where a measurement was made, and a name such as G1 in a formula is no string.
    """
    robot = re.compile(r"\b(b1|go2|g1|unitree)\b", re.IGNORECASE)
    names = _robot_names()
    assert {"FR", "FR_foot", "FR_calf", "FR_hip_joint", "imu_link"} <= names
    found = []
    for path in _robot_free_modules():
        for line, value in _strings(path):
            if robot.search(value) or value in names:
                found.append(f"{path.relative_to(SRC)}:{line}: {value!r}")
    assert not found, found


def test_every_function_is_annotated():
    """
    The brief's format rule, the type annotations complete: every argument of every function in src/ and scripts/ but
    self and cls, and every return but __init__'s.
    """
    missing = []
    for top in ("src", "scripts"):
        for path in sorted((REPO_ROOT / top).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    a = node.args
                    names = [x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs)
                             if x.annotation is None and x.arg not in ("self", "cls")]
                    names += [f"*{x.arg}" for x in (a.vararg, a.kwarg) if x is not None and x.annotation is None]
                    if names or (node.returns is None and node.name != "__init__"):
                        missing.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}: {node.name} {names}")
    assert not missing, missing


# what a finite difference is written with: the libraries that take one, and a difference of a function's values over
# a step, forward or central
FINITE_DIFFERENCES = re.compile(r"numdifftools|approx_fprime|check_grad|approx_derivative|findiff|"
                                r"\)\s*-\s*\w+\([^()]*\)\s*\)\s*/\s*\(?\s*(2\s*\*\s*)?(h|eps|delta|step)\b")


# the one place a finite difference may be taken: the checks of the differentiable back-end's derivatives
FD_CHECKS = REPO_ROOT / "tests" / "differentiable"


def test_no_finite_differences():
    """
    No estimator, no calibration and no test takes a finite difference: a Jacobian is checked against CasADi's
    automatic differentiation, pinocchio's, or an exact identity, and the calibration differentiates the JAX twins of
    the filters and the windows (docs/calibration.md). One exception: the tests of the differentiable back-end,
    tests/differentiable/, check its derivatives against finite differences of the numpy estimators as well.
    """
    own = Path(__file__).resolve()
    found = []
    for top in ("src", "tests", "scripts", "cpp"):
        for path in sorted((REPO_ROOT / top).rglob("*")):
            if FD_CHECKS in path.resolve().parents:
                continue
            if path.suffix in (".py", ".hpp", ".cpp") and path.resolve() != own:
                for j, line in enumerate(path.read_text().splitlines(), 1):
                    if FINITE_DIFFERENCES.search(line):
                        found.append(f"{path.relative_to(REPO_ROOT)}:{j}: {line.strip()}")
    assert not found, found
    assert FINITE_DIFFERENCES.search("    J[:, i] = (f(x + h) - f(x)) / h")
    assert FINITE_DIFFERENCES.search("(g(x + d) - g(x - d)) / (2 * eps)")
    assert FINITE_DIFFERENCES.search("from scipy.optimize import approx_fprime")


NOTATION = re.compile(r"\$|\\begin|\\end\{|\\text|\\mathbf|\\mathcal|\\boldsymbol|\\operatorname|\\quad|&|\\\\")


def _docstrings(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and \
                    isinstance(body[0].value.value, str):
                yield body[0].value


@pytest.mark.parametrize("path", sorted(SRC.rglob("*.py")) + sorted((REPO_ROOT / "tests").rglob("*.py")) +
                         sorted((REPO_ROOT / "scripts").rglob("*.py")), ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_docstrings_and_comments_use_the_compact_notation(path):
    text = path.read_text()
    tree = ast.parse(text)
    for node in _docstrings(tree):
        segment = ast.get_source_segment(text, node)
        assert not NOTATION.search(node.value), f"{path}:{node.lineno}: {NOTATION.search(node.value).group()!r}"
        if "\\" in segment:
            assert segment[0] in "rR", f"{path}:{node.lineno}: a docstring with a backslash must be r\"\"\"...\"\"\""
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            assert not NOTATION.search(tok.string), f"{path}:{tok.start[0]}: {tok.string}"
    for number, line in enumerate(text.splitlines(), 1):
        assert len(line) <= 120, f"{path}:{number}: {len(line)} characters, the brief's width is 120"


@pytest.mark.parametrize("path", sorted(p for p in (REPO_ROOT / "cpp").rglob("*") if p.is_file()),
                         ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_the_native_sources_keep_the_width(path):
    for number, line in enumerate(path.read_text().splitlines(), 1):
        assert len(line) <= 120, f"{path}:{number}: {len(line)} characters, the brief's width is 120"
