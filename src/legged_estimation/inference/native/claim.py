r"""
One native back-end per process: CasADi's Fatrop plugin links conda's BLASFEO, acados ships its own with the same
SONAME, and whichever is mapped first would serve both. A loader claims the process
before it loads anything, and checks what it mapped before and after (guard.py).
"""

from __future__ import annotations

CLAIMED: list[str] = []  # the back-end of this process, at most one entry


def claim(backend: str) -> None:
    """
    Claims this process for a back-end.
    Args:
        - backend: its name, fatrop, acados or gn
    Raises:
        - RuntimeError: another back-end holds the process
    """
    if CLAIMED and CLAIMED[0] != backend:
        raise RuntimeError(f"this process runs {CLAIMED[0]}: {backend} needs a process of its own (their libraries "
                           "share SONAMEs)")
    if not CLAIMED:
        CLAIMED.append(backend)


def release(backend: str) -> None:
    """
    Releases a claim if loading failed before any library of the back-end was mapped.
    Args:
        - backend: its name
    """
    if CLAIMED == [backend]:
        CLAIMED.clear()
