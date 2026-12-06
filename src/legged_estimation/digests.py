r"""
Digests with no dependency on the rest of the package: a file's sha256, the digest of the C++ tree that
cpp/CMakeLists.txt embeds in _gn, and the native solver libraries mapped into this process. The robot description, the
kernel's loader, the back-end guard and the provenance record all read these, so this module imports nothing of the
package.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# the native solver libraries a back-end maps: BLASFEO and Fatrop (CasADi's plugin), acados and HPIPM
NATIVE_PREFIXES = ("libblasfeo", "libfatrop", "libacados.so", "libhpipm")


def sha256(path: Path) -> str:
    """
    Returns the sha256 of a file's bytes.
    Args:
        - path: the file
    Returns:
        - the hex digest
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cpp_tree_digest() -> str:
    """
    Returns the digest cpp/CMakeLists.txt embeds in _gn: every C++ source and build file, sorted by path relative to the
    repository, one "path sha256" line each.
    """
    files = [p for p in (REPO_ROOT / "cpp").rglob("*")
             if p.is_file() and (p.suffix in (".hpp", ".cpp", ".c", ".cmake") or p.name == "CMakeLists.txt")]
    files.append(REPO_ROOT / "CMakeLists.txt")
    files.sort(key=lambda p: str(p.relative_to(REPO_ROOT)))
    lines = "".join(f"{p.relative_to(REPO_ROOT)} {sha256(p)}\n" for p in files)
    return hashlib.sha256(lines.encode()).hexdigest()


def mapped_libraries(prefixes: Sequence[str] = NATIVE_PREFIXES) -> dict:
    """
    Returns the native solver libraries mapped into this process, from /proc/self/maps.
    Args:
        - prefixes: library name prefixes to report
    Returns:
        - path -> sha256 of each mapped library whose name starts with a prefix
    """
    found = set()
    try:
        for line in Path("/proc/self/maps").read_text().splitlines():
            parts = line.split(None, 5)
            if len(parts) >= 6 and Path(parts[5]).name.startswith(tuple(prefixes)):
                found.add(os.path.realpath(parts[5]))
    except OSError:
        return {}
    return {p: sha256(Path(p)) for p in sorted(found)}
