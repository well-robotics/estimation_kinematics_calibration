r"""
What a generated back-end's build depends on beyond its sources, the toolchain, which enters an acados solver's
build key (inference/native/acados.py), and what a shared library links.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path

from legged_estimation.inference.native.cache import BuildFailed
from legged_estimation.paths import REPO_ROOT

CPP_DIR = REPO_ROOT / "cpp"
COMPILE_ENVIRONMENT = ("CC", "CXX", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS")  # what CMake reads from outside


def toolchain_identity() -> dict:
    """
    Returns what a compiled library depends on beyond its sources: the compiler's and CMake's versions, what
    -march=native resolves to, and the flags the environment hands to CMake. The tools run with no terminal, in a fixed
    width and locale, as GCC wraps its target list to the terminal's width.
    Returns:
        - by name; it enters a build's key and its record
    Raises:
        - BuildFailed: a tool that cannot be run
    """
    plain = {**os.environ, "COLUMNS": "80", "LC_ALL": "C"}

    def output(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL,
                              env=plain).stdout

    cxx, cc = os.environ.get("CXX") or "c++", os.environ.get("CC") or "cc"
    try:
        try:
            target_sha256 = hashlib.sha256(output(cxx, "-march=native", "-Q", "--help=target").encode()).hexdigest()
        except subprocess.CalledProcessError:
            target_sha256 = ""
        return {"c++": output(cxx, "--version").splitlines()[0], "cc": output(cc, "--version").splitlines()[0],
                "cmake": output("cmake", "--version").splitlines()[0], "target_sha256": target_sha256,
                **{name: os.environ.get(name, "") for name in COMPILE_ENVIRONMENT}}
    except (OSError, subprocess.SubprocessError) as failure:
        raise BuildFailed(f"the toolchain cannot be read: {failure}") from failure


def dynamic_section(library: Path) -> dict:
    """
    Returns what a shared library links, from readelf.
    Args:
        - library: the file
    Returns:
        - needed: its NEEDED names; runpath: the directories of its RUNPATH
    """
    text = subprocess.run(["readelf", "-d", str(library)], capture_output=True, text=True, check=True).stdout
    needed = re.findall(r"\(NEEDED\).*\[(.+?)\]", text)
    runpath = re.findall(r"\(RUNPATH\).*\[(.+?)\]", text)
    return {"needed": needed, "runpath": runpath[0].split(":") if runpath else []}

