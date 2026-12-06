r"""
What a back-end may map: a check of /proc/self/maps before and after it loads, so that a process that maps another
back-end's Fatrop, HPIPM or BLASFEO (they share SONAMEs) is refused and not run. Fatrop is conda's, which CasADi's
plugin loads with conda's BLASFEO; acados maps its own build's.
"""

from __future__ import annotations

import sys
from pathlib import Path

from legged_estimation.digests import mapped_libraries
from legged_estimation.paths import machine


def expected_libraries(backend: str) -> set[Path]:
    """
    Returns the native solver libraries a back-end may map.
    Args:
        - backend: fatrop, acados or gn (none: the kernel needs Eigen alone)
    Returns:
        - their resolved paths
    """
    if backend == "fatrop":
        conda = Path(sys.prefix) / "lib"
        return {(conda / "libfatrop.so").resolve(), (conda / "libblasfeo.so").resolve()}
    if backend == "acados":
        m = machine()
        return {(m.acados_dir / "lib" / name).resolve() for name in ("libblasfeo.so", "libhpipm.so", "libacados.so")}
    if backend == "gn":
        return set()
    raise ValueError(f"no libraries are known for the back-end {backend!r}")


def check_mapped(backend: str, mapped: set[Path] | None = None) -> set[Path]:
    """
    Refuses a process that maps a native solver library its back-end may not use.
    Args:
        - backend: the process's back-end
        - mapped: the mapped libraries, by default read from /proc/self/maps
    Returns:
        - what is mapped
    Raises:
        - RuntimeError: a library that is not the back-end's, by path
    """
    found = {Path(p) for p in mapped_libraries()} if mapped is None else mapped
    others = found - expected_libraries(backend)
    if others:
        raise RuntimeError(f"{backend} expects {sorted(map(str, expected_libraries(backend)))}, this process also maps "
                           f"{sorted(map(str, others))}: one back-end per process")
    return found
